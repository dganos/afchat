"""The real engine: a ctypes binding to `libq4.so`, written against `core/q4.h`.

One `q4_seq` is one slot. What the C interface gives and how the server's interface maps onto it:

  eval    -> q4_eval with Q4_LOGITS_LAST
  step    -> one q4_eval of one token for each listed slot. The C interface has no call that takes several
             sequences, so the batch is a loop here; a batched call can replace the loop without a change
             in the server.
  peek    -> q4_peek with Q4_LOGITS_ALL (the block stays pending in the sequence)
  commit  -> q4_commit
  mark    -> q4_seq_state_save into a buffer that this binding keeps with its token position
  rewind  -> q4_seq_state_load of the newest kept snapshot at or before the position, else q4_seq_reset
  draft   -> empty with the core (it has no draft model); the GPU engine: q4gpu_draft (below)

With `snapshot_mem` > 0 the snapshots are a tree shared by the slots (`server.engine.TreeSnapshots`), and `restore`
goes to the longest prefix of a new prompt that a snapshot holds, also one of another prompt:
  core        a snapshot is the whole state of the sequence (q4_seq_state_save / q4_seq_state_load)
  GPU engine  a snapshot is light (q4gpu_snap_save: the state without the rows of the attention cache, 66.4 MB on
              the real model) plus the cache rows of the tokens since the snapshot it follows in the tree (21,120
              bytes per token on the real model); a restore puts back the rows of the chain that the device does not
              hold and then the light state (q4gpu_snap_load)

The C interface does not know a context size and does not return the tokens of a sequence, so this binding
keeps the token list of each slot and enforces `n_ctx`.

The same binding serves `libq4gpu.so`, the GPU engine behind the same C functions (`gpu/q4g_capi.cpp`). It is
recognized by its extra function `q4gpu_model_load`, which takes the room of a sequence (`n_ctx` here) and the
cache format. The GPU engine holds one sequence state on the device: the slots share it, and a call on another
slot than the last one saves the whole state of that one to host memory and loads the state of this one
(`gpu_swaps`). With one slot nothing is swapped.

GPU engine only:
  drafts       `draft_mode` lookup, mtp, both (and script, for tests): q4gpu_draft_setup, then `draft` is q4gpu_draft
               (the lookup source on the slot's tokens, the model's draft module from `mtp_file`, and the block policy of
               gpu/q4g_decode.h; gpu/q4g_capi.cpp says how they are fed). The engine's q4_peek + q4_commit give the bits
               of single steps, so the tokens the server picks do not depend on the drafts.
  lazy logits  `lazy_logits=True`: eval, step and peek copy no logits; they give `LazyLogits` with the argmax of the
               device (q4gpu_last_call), and the logits of a position are downloaded only when the sampler needs them
               (q4gpu_call_logits). They must be used before the next call of the engine that runs a step.
"""
from __future__ import annotations

import ctypes as C
import os
from typing import Sequence

import numpy as np

from .engine import MAX_DRAFT, EngineError, LazyLogits, SnapshotIndex, TreeSnapshots

Q4_OK = 0
Q4_LOGITS_NONE, Q4_LOGITS_LAST, Q4_LOGITS_ALL = 0, 1, 2
Q4_LOAD_DEFAULT, Q4_LOAD_TABLES_IN_MEMORY = 0, 1

_F32P = C.POINTER(C.c_float)
_I32P = C.POINTER(C.c_int32)

# name -> (result type, argument types), as declared in core/q4.h
_SIGNATURES = {
    "q4_last_error": (C.c_char_p, []),
    "q4_model_load": (C.c_void_p, [C.c_char_p, C.c_char_p, C.c_int32]),
    "q4_model_free": (None, [C.c_void_p]),
    "q4_model_describe": (C.c_int64, [C.c_void_p, C.c_char_p, C.c_uint64]),
    "q4_model_n_vocab": (C.c_int32, [C.c_void_p]),
    "q4_model_state_bytes": (C.c_uint64, [C.c_void_p, C.c_int64]),
    "q4_seq_new": (C.c_void_p, [C.c_void_p]),
    "q4_seq_free": (None, [C.c_void_p]),
    "q4_seq_reset": (None, [C.c_void_p]),
    "q4_seq_n_tokens": (C.c_int64, [C.c_void_p]),
    "q4_seq_set_max_block": (C.c_int, [C.c_void_p, C.c_int32]),
    "q4_eval": (C.c_int, [C.c_void_p, _I32P, C.c_int32, C.c_int32, _F32P]),
    "q4_peek": (C.c_int, [C.c_void_p, _I32P, C.c_int32, C.c_int32, _F32P]),
    "q4_commit": (C.c_int, [C.c_void_p, C.c_int32]),
    "q4_seq_state_bytes": (C.c_uint64, [C.c_void_p]),
    "q4_seq_state_save": (C.c_int64, [C.c_void_p, C.c_void_p, C.c_uint64]),
    "q4_seq_state_load": (C.c_int, [C.c_void_p, C.c_void_p, C.c_uint64]),
}

# A part of a prompt with no LM head when more tokens follow (gpu/q4g_capi.cpp); without it eval_more is eval.
_GPU_MORE_SIGNATURES = {
    "q4gpu_eval_more": (C.c_int, [C.c_void_p, _I32P, C.c_int32, C.c_int32]),
}
# The size of the wide prompt steps (gpu/q4g_capi.cpp); without it the library keeps its own (128 positions).
_GPU_WIDE_SIGNATURES = {
    "q4gpu_set_prompt_block": (C.c_int, [C.c_void_p, C.c_int32]),
}
# The extra functions of libq4gpu.so (gpu/q4g_capi.cpp)
_GPU_SIGNATURES = {
    "q4gpu_model_load": (C.c_void_p, [C.c_char_p, C.c_char_p, C.c_int32, C.c_int32, C.c_int32, C.c_int32]),
    "q4gpu_model_swaps": (None, [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64)]),
}
# The drafts and the device results of the last call (gpu/q4g_capi.cpp); a library without them has no drafts.
_GPU_DRAFT_SIGNATURES = {
    "q4gpu_last_call": (C.c_int64, [C.c_void_p, _I32P, C.c_int32, _I32P]),
    "q4gpu_call_logits": (C.c_int, [C.c_void_p, C.c_int64, C.c_int32, _F32P]),
    "q4gpu_draft_setup": (C.c_int, [C.c_void_p, C.c_int32, C.c_char_p, C.c_int32, C.c_int32, C.c_double,
                                    C.POINTER(C.c_double)]),
    "q4gpu_draft_script": (C.c_int, [C.c_void_p, _I32P, C.c_int64, C.c_int32]),
    "q4gpu_draft": (C.c_int32, [C.c_void_p, C.c_int32, C.c_int32, _I32P]),
    "q4gpu_draft_stats": (C.c_int32, [C.c_void_p, C.POINTER(C.c_int64), C.c_int32]),
}
# The light snapshots of the snapshot tree (gpu/q4g_capi.cpp); a library without them keeps whole states in the tree.
_GPU_SNAP_SIGNATURES = {
    "q4gpu_snap_sizes": (C.c_int, [C.c_void_p, C.c_int64, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64)]),
    "q4gpu_snap_save": (C.c_int, [C.c_void_p, C.c_int64, C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64]),
    "q4gpu_snap_load": (C.c_int, [C.c_void_p, _I32P, C.c_int64, C.c_void_p, C.c_uint64, C.c_int32,
                                  C.POINTER(C.c_void_p), C.POINTER(C.c_uint64), C.POINTER(C.c_int64),
                                  C.POINTER(C.c_int64)]),
}

# Pooled cudaHostAlloc unified-memory buffers for light snapshots and row blocks (gpu/q4g_capi.cpp).
_GPU_SNAP_POOL_SIGNATURES = {
    "q4gpu_snap_buf_alloc": (C.c_void_p, [C.c_void_p, C.c_uint64]),
    "q4gpu_snap_buf_free": (None, [C.c_void_p, C.c_void_p]),
}
_GPU_DRAFT_WINDOW_SIGNATURES = {
    "q4gpu_draft_window": (C.c_int32, [C.c_void_p]),
}


class _PinnedBuf:
    """Host buffer backed by `q4gpu_snap_buf_alloc` on unified memory."""
    __slots__ = ("ptr", "size")

    def __init__(self, ptr: int, size: int) -> None:
        self.ptr = ptr
        self.size = size


def _buf_addr(buf) -> int:
    return buf.ptr if isinstance(buf, _PinnedBuf) else int(buf.ctypes.data)


def _buf_size(buf) -> int:
    return buf.size if isinstance(buf, _PinnedBuf) else int(buf.size)

DRAFT_MODES = {"off": 0, "lookup": 1, "mtp": 2, "both": 3, "script": 4, "dflash2": 5, "dflash2_both": 6}
"""The draft modes of q4gpu_draft_setup. "script" is for tests (`Q4Engine.set_draft_script`)."""

DRAFT_STAT_NAMES = (
    "calls", "draft_steps", "drafts", "verified",
    *(f"tried_{i + 1}" for i in range(MAX_DRAFT)), *(f"right_{i + 1}" for i in range(MAX_DRAFT)),
    "pick_lookup", "pick_module", "pick_script", "module_draft_passes", "module_appends", "module_rows",
    "module_ready", "module_lost", "module_loaded", "module_rows_now", "module_waiting", "module_restored",
)
"""The counters of q4gpu_draft_stats, in its order (gpu/q4g_capi.cpp ST_*)."""


_DLL_DIR_HANDLES: list = []


def resolve_library_path(path: str | None) -> str | None:
    """Resolve `libq4.so` / `libq4gpu.so` / `q4gpu.dll`, handling Windows DLL names and directories."""
    if not path:
        return path
    if os.name == "nt":
        if os.path.isdir(path):
            for name in ("q4gpu.dll", "q4.dll"):
                cand = os.path.join(path, name)
                if os.path.isfile(cand):
                    return cand
        if not os.path.exists(path) and path.endswith(("libq4gpu.so", "libq4.so")):
            dll_name = "q4gpu.dll" if path.endswith("libq4gpu.so") else "q4.dll"
            cand = os.path.join(os.path.dirname(path), dll_name)
            if os.path.isfile(cand):
                return cand
    return path


def _register_win_dll_dirs(lib_path: str) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    dirs: list[str] = []
    lib_dir = os.path.dirname(os.path.abspath(lib_path))
    if os.path.isdir(lib_dir):
        dirs.append(lib_dir)
    # Bundled CUDA runtime DLLs (cudart64_12.dll, cublas64_12.dll, etc.) passed by launcher
    extra_dirs = os.environ.get("ARISTO_DLL_DIRS", "")
    if extra_dirs:
        for d in extra_dirs.split(os.pathsep):
            d = d.strip()
            if d and os.path.isdir(d):
                dirs.append(d)
    # Packaged Electron layout: <resources>/qwen4-lite/server/q4_engine.py -> <resources>/llama
    sibling_llama = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "llama",
    )
    if os.path.isdir(sibling_llama):
        dirs.append(sibling_llama)
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        for sub in ("bin", os.path.join("bin", "x64")):
            d = os.path.join(cuda_path, sub)
            if os.path.isdir(d):
                dirs.append(d)
    seen: set[str] = set()
    for d in dirs:
        norm = os.path.normcase(os.path.abspath(d))
        if norm in seen:
            continue
        seen.add(norm)
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
        except OSError:
            pass


def _load_cdll(path: str):
    resolved = resolve_library_path(path) or path
    _register_win_dll_dirs(resolved)
    return C.CDLL(resolved)


def load_library(path: str):
    """Load `libq4.so` / `libq4gpu.so` (or `q4gpu.dll` on Windows) and declare the functions this binding calls."""
    lib = _load_cdll(path)
    signatures = dict(_SIGNATURES)
    if hasattr(lib, "q4gpu_model_load"):
        signatures.update(_GPU_SIGNATURES)
    if hasattr(lib, "q4gpu_draft"):
        signatures.update(_GPU_DRAFT_SIGNATURES)
    if hasattr(lib, "q4gpu_snap_load"):
        signatures.update(_GPU_SNAP_SIGNATURES)
    if hasattr(lib, "q4gpu_snap_buf_alloc"):
        signatures.update(_GPU_SNAP_POOL_SIGNATURES)
    if hasattr(lib, "q4gpu_draft_window"):
        signatures.update(_GPU_DRAFT_WINDOW_SIGNATURES)
    if hasattr(lib, "q4gpu_eval_more"):
        signatures.update(_GPU_MORE_SIGNATURES)
    if hasattr(lib, "q4gpu_set_prompt_block"):
        signatures.update(_GPU_WIDE_SIGNATURES)
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


def is_gpu_library(path: str) -> bool:
    """True when the library at `path` is the GPU engine (`libq4gpu.so` / `q4gpu.dll`); False otherwise."""
    try:
        return hasattr(_load_cdll(path), "q4gpu_model_load")
    except OSError as exc:
        import logging
        logging.getLogger(__name__).warning("failed to load %s: %s", path, exc)
        return False


class Q4Engine:
    """The model core behind the server's `Engine` interface.

    library           path of `libq4.so`
    weights, tables   the two model files made by `convert/q4convert.py`
    n_ctx             largest number of tokens in one slot (enforced here)
    n_slots           number of sequences that are created
    max_snapshots     state snapshots kept for each slot. One snapshot holds the whole state of the sequence
                      at its position (`q4_seq_state_bytes`). Not used with `snapshot_mem`.
    snapshot_mem      > 0: the snapshot tree (see the module text) with this budget in bytes for all its snapshots
    wide_block        GPU engine: positions of the largest wide prompt step (0 off, else a multiple of 8 in 16..1024);
                      None keeps the library's own (128). The output does not depend on it.
    snapshot_exact    the tree treats two snapshots of the same tokens as equal (`SnapshotTree.exact`): true when
                      the caller reads every prompt in the same blocks, whatever it reuses
    tables_in_memory  load the row tables whole into memory (small models, tests)
    max_block         positions that `q4_eval` works through at once (1..4096); None keeps the core's default.
                      The GPU engine accepts it and keeps its own blocks (up to 8 positions)
    gpu_cache_f32     GPU engine only: the cache of the sparse attention in float32 (default binary16)
    draft_mode        GPU engine only: "off" (default), "lookup", "mtp", "both", "dflash2", "dflash2_both" or
                      "script" (tests); see the module text
    mtp_file          the draft module's file (`q4convert.py --mtp-only`): needed for "mtp" and "both"
    dflash2_file      DFlash2 draft weights file (`q4dflash2.py`): needed for "dflash2" and "dflash2_both"
    draft_max         most drafts per step (1..7)
    draft_block       0: the adaptive block policy; 2..8: blocks of that size whenever there are drafts
    lazy_logits       GPU engine only: `LazyLogits` in place of arrays (see the module text)
    """

    def __init__(self, library: str, weights: str, tables: str, *, n_ctx: int = 16384, n_slots: int = 5,
                 max_snapshots: int = 4, tables_in_memory: bool = False, max_block: int | None = None,
                 gpu_cache_f32: bool = False, draft_mode: str = "off", mtp_file: str | None = None,
                 dflash2_file: str | None = None, draft_max: int = MAX_DRAFT, draft_block: int = 0,
                 lazy_logits: bool = False, snapshot_mem: int = 0, snapshot_exact: bool = True,
                 wide_block: int | None = None):
        self._model = None
        self._seqs: list[int] = []
        self._light_pool: list[np.ndarray] = []
        self.tree: TreeSnapshots | None = None
        self._lib = load_library(library)
        self.gpu = hasattr(self._lib, "q4gpu_model_load")
        if draft_mode not in DRAFT_MODES:
            raise EngineError(f"unknown draft mode {draft_mode!r}")
        if dflash2_file and draft_mode not in ("dflash2", "dflash2_both"):
            raise EngineError("dflash2_file is only used with draft_mode 'dflash2' or 'dflash2_both'")
        if draft_mode in ("dflash2", "dflash2_both"):
            if not dflash2_file:
                raise EngineError(f"draft_mode {draft_mode!r} needs dflash2_file")
            if mtp_file:
                raise EngineError(f"draft_mode {draft_mode!r} does not accept mtp_file")
        has_drafts = hasattr(self._lib, "q4gpu_draft")
        if (draft_mode != "off" or lazy_logits) and not (self.gpu and has_drafts):
            raise EngineError("drafts and lazy logits need the GPU engine (libq4gpu.so with q4gpu_draft)")
        self.draft_mode = draft_mode
        self.lazy = bool(lazy_logits)
        flags = Q4_LOAD_TABLES_IN_MEMORY if tables_in_memory else Q4_LOAD_DEFAULT
        try:
            if self.gpu:
                # The room of the device cache is the context of a slot; block 0: the engine's default.
                self._model = self._lib.q4gpu_model_load(os.fsencode(weights), os.fsencode(tables), flags, n_ctx, 0,
                                                         1 if gpu_cache_f32 else 0)
            else:
                self._model = self._lib.q4_model_load(os.fsencode(weights), os.fsencode(tables), flags)
            if not self._model:
                raise EngineError(f"the model could not be loaded: {self._last_error()}")
            if wide_block is not None and self.gpu and hasattr(self._lib, "q4gpu_set_prompt_block"):
                if self._lib.q4gpu_set_prompt_block(self._model, int(wide_block)) != 0:
                    raise EngineError(f"the wide prompt step could not be set to {wide_block}: {self._last_error()}")
            self.n_vocab = int(self._lib.q4_model_n_vocab(self._model))
            self.n_ctx, self.n_slots = n_ctx, n_slots
            for _ in range(n_slots):
                seq = self._lib.q4_seq_new(self._model)
                if not seq:
                    raise EngineError(f"a sequence could not be created: {self._last_error()}")
                self._seqs.append(seq)
                if max_block is not None:
                    self._check(self._lib.q4_seq_set_max_block(seq, max_block))
            self._tokens: list[list[int]] = [[] for _ in range(n_slots)]
            self._logits: list[np.ndarray | None] = [None] * n_slots
            self._snapshots = [SnapshotIndex(max_snapshots) for _ in range(n_slots)]
            self.light_snapshots = self.gpu and hasattr(self._lib, "q4gpu_snap_load")
            self.pinned_snapshots = self.light_snapshots and hasattr(self._lib, "q4gpu_snap_buf_alloc")
            if snapshot_mem > 0:
                self.tree = TreeSnapshots(n_slots, int(snapshot_mem), self._tree_sizes, self._tree_save, self._tree_load,
                                          self._tree_reset, exact=snapshot_exact)
                if self.pinned_snapshots:
                    self.tree.tree.recycle = self._recycle_pinned
                    self.tree.tree.recycle_rows = self._recycle_pinned
                elif self.light_snapshots:
                    self.tree.tree.recycle = self._recycle_light
            self._pending: list[tuple[list[int], object] | None] = [None] * n_slots
            if draft_mode != "off":
                draft_path = dflash2_file if draft_mode in ("dflash2", "dflash2_both") else mtp_file
                code = self._lib.q4gpu_draft_setup(self._model, DRAFT_MODES[draft_mode],
                                                   os.fsencode(draft_path) if draft_path else None, int(draft_max),
                                                   int(draft_block), -1.0, None)
                if code < 0:
                    raise EngineError(f"the drafts could not be set up: {self._last_error()}")
                if self.tree is not None and hasattr(self._lib, "q4gpu_draft_window"):
                    self.tree.ring_window = max(0, int(self._lib.q4gpu_draft_window(self._model)))
        except BaseException:
            self.close()
            raise

    # ---- helpers -----------------------------------------------------------------------------------------

    def _last_error(self) -> str:
        text = self._lib.q4_last_error()
        return text.decode("utf-8", "replace") if text else ""

    def _check(self, code: int) -> int:
        if code < 0:
            raise EngineError(f"q4 error {int(code)}: {self._last_error()}")
        return int(code)

    def _seq(self, slot: int) -> int:
        if not 0 <= slot < self.n_slots:
            raise EngineError(f"no slot {slot}")
        return self._seqs[slot]

    def _lazy_rows(self, slot: int, n: int) -> list[LazyLogits]:
        """The device results of the last eval (n = 1) or peek (n rows) of the slot, as `LazyLogits`."""
        seq = self._seqs[slot]
        ids = np.zeros(max(n, 1), dtype=np.int32)
        count = C.c_int32(0)
        call = int(self._lib.q4gpu_last_call(seq, ids.ctypes.data_as(_I32P), int(ids.size), C.byref(count)))
        if call <= 0 or count.value != n:
            raise EngineError(f"slot {slot}: the engine has no results of the last call")
        vocab = self.n_vocab

        def fetcher(row: int):
            def fetch() -> np.ndarray:
                out = np.empty(vocab, dtype=np.float32)
                self._check(self._lib.q4gpu_call_logits(seq, call, row, out.ctypes.data_as(_F32P)))
                return out
            return fetch
        return [LazyLogits(int(ids[i]), fetcher(i)) for i in range(n)]

    def draft_stats(self) -> dict[str, int]:
        """The draft counters of the GPU engine (q4gpu_draft_stats; cumulative, but the module's state now).
        Empty without drafts."""
        if self.draft_mode == "off" or not self._model:
            return {}
        out = (C.c_int64 * len(DRAFT_STAT_NAMES))()
        n = int(self._lib.q4gpu_draft_stats(self._model, out, len(DRAFT_STAT_NAMES)))
        return {name: int(out[i]) for i, name in enumerate(DRAFT_STAT_NAMES[:n])}

    def set_draft_script(self, tokens: Sequence[int], wrong_every: int = 0) -> None:
        """TESTS: the expected text of the draft mode "script" (every `wrong_every`-th draft, by a hash of its
        position, is made wrong)."""
        ids = np.ascontiguousarray(list(tokens), dtype=np.int32)
        self._check(self._lib.q4gpu_draft_script(self._model, ids.ctypes.data_as(_I32P), int(ids.size),
                                                 int(wrong_every)))

    def describe(self) -> str:
        """The model's hyper-parameters as text (`q4_model_describe`)."""
        buf = C.create_string_buffer(4096)
        size = int(self._lib.q4_model_describe(self._model, buf, len(buf)))
        if size >= len(buf):                                  # the text is longer: ask again with room for all
            buf = C.create_string_buffer(size + 1)
            self._lib.q4_model_describe(self._model, buf, len(buf))
        return buf.value.decode("utf-8", "replace")

    def snapshot_bytes(self) -> int:
        """Bytes that the kept snapshots of all slots use."""
        if self.tree is not None:
            return self.tree.tree.bytes
        return sum(int(payload.size) for index in self._snapshots for payload in index.payloads())

    def gpu_swaps(self) -> tuple[int, int]:
        """GPU engine: (switches of the device state between two slots, bytes saved and loaded for them)."""
        if not self.gpu:
            return 0, 0
        n, size = C.c_uint64(), C.c_uint64()
        self._lib.q4gpu_model_swaps(self._model, C.byref(n), C.byref(size))
        return int(n.value), int(size.value)

    def pin(self, slot: int) -> None:
        """The snapshot just taken at the slot's position is a prefix that prompts share (`TreeSnapshots.pin`)."""
        if self.tree is not None:
            self.tree.pin(slot, len(self._tokens[slot]))

    def marks(self, slot: int) -> list[int]:
        """Positions of the slot that have a snapshot."""
        if self.tree is not None:
            return self.tree.positions(self._tokens[slot])
        return self._snapshots[slot].positions()

    # ---- the snapshot tree (snapshot_mem > 0) --------------------------------------------------------------

    def restore(self, slot: int, tokens: Sequence[int], n_max: int, live_max: int | None = None) -> int:
        """The slot goes to the longest prefix of `tokens` (at most `n_max` tokens) that it holds or that a
        snapshot holds (`TreeSnapshots.restore`; its own tokens count only up to `live_max`). Returns the position.
        Without the tree: `rewind` to the common prefix."""
        self._seq(slot)
        held = self._tokens[slot]
        if self.tree is None:
            n = 0
            while n < min(len(held), len(tokens)) and held[n] == tokens[n]:
                n += 1
            return self.rewind(slot, min(n, n_max))
        self._pending[slot] = None
        return self.tree.restore(slot, held, list(tokens), n_max, n_max if live_max is None else live_max)

    def snapshot_info(self, slot: int) -> dict:
        """What the last `restore` of the slot did and the tree's size (empty without the tree)."""
        if self.tree is None:
            return {}
        return {**self.tree.last[slot], **self.tree.info()}

    def _tree_sizes(self, slot: int, rows_from: int) -> tuple[int, int]:
        seq = self._seqs[slot]
        if not self.light_snapshots:
            return int(self._lib.q4_seq_state_bytes(seq)), 0
        light, rows = C.c_uint64(), C.c_uint64()
        self._check(self._lib.q4gpu_snap_sizes(seq, int(rows_from), C.byref(light), C.byref(rows)))
        return int(light.value), int(rows.value)

    def _tree_save(self, slot: int, rows_from: int):
        seq = self._seqs[slot]
        if not self.light_snapshots:                         # the whole state, as `mark` without the tree
            size = int(self._lib.q4_seq_state_bytes(seq))
            data = np.empty(size, dtype=np.uint8)
            written = self._check(int(self._lib.q4_seq_state_save(seq, data.ctypes.data_as(C.c_void_p), size)))
            return data[:written], written, None, 0
        n_light, n_rows = self._tree_sizes(slot, rows_from)
        if self.pinned_snapshots:
            light = self._alloc_snap_buf(n_light)
            rows = self._alloc_snap_buf(n_rows) if n_rows > 0 else None
            try:
                self._check(self._lib.q4gpu_snap_save(seq, int(rows_from), light.ptr, n_light,
                                                      rows.ptr if rows is not None else None, n_rows))
            except BaseException:
                self._recycle_pinned(light)
                if rows is not None:
                    self._recycle_pinned(rows)
                raise
            return light, n_light, rows, n_rows
        light = self._pooled_light(n_light)
        rows = np.empty(max(n_rows, 1), dtype=np.uint8)
        self._check(self._lib.q4gpu_snap_save(seq, int(rows_from), light.ctypes.data_as(C.c_void_p), n_light,
                                              rows.ctypes.data_as(C.c_void_p), n_rows))
        return light, n_light, rows[:n_rows], n_rows

    def _alloc_snap_buf(self, size: int) -> _PinnedBuf:
        ptr = self._lib.q4gpu_snap_buf_alloc(self._model, int(size))
        if not ptr:
            raise MemoryError(f"q4gpu_snap_buf_alloc({size}) returned NULL")
        return _PinnedBuf(int(ptr), int(size))

    def _recycle_pinned(self, buf) -> None:
        if isinstance(buf, _PinnedBuf) and buf.ptr and self._model:
            self._lib.q4gpu_snap_buf_free(self._model, buf.ptr)
            buf.ptr = 0

    # A dropped light snapshot gives its buffer back: a fresh 66 MB array costs a page fault per page at the copy.
    def _recycle_light(self, light) -> None:
        base = light.base if isinstance(light, np.ndarray) and light.base is not None else light
        if isinstance(base, np.ndarray) and len(self._light_pool) < 4:
            self._light_pool.append(base)

    def _pooled_light(self, n: int) -> np.ndarray:
        for i, base in enumerate(self._light_pool):
            if base.size >= n:
                del self._light_pool[i]
                return base[:n]
        return np.empty(n, dtype=np.uint8)

    def _tree_load(self, slot: int, node, upload) -> None:
        seq = self._seqs[slot]
        tokens = node.tokens()
        light = node.light
        self._logits[slot] = None
        if not self.light_snapshots:
            code = self._lib.q4_seq_state_load(seq, light.ctypes.data_as(C.c_void_p), light.size)
        else:
            ids = np.ascontiguousarray(tokens, dtype=np.int32)
            n = len(upload)
            ptrs = (C.c_void_p * max(n, 1))(*[0 if u.rows is None else _buf_addr(u.rows) for u in upload])
            sizes = (C.c_uint64 * max(n, 1))(*[u.rows_bytes for u in upload])
            froms = (C.c_int64 * max(n, 1))(*[u.parent.pos for u in upload])
            tos = (C.c_int64 * max(n, 1))(*[u.pos for u in upload])
            code = self._lib.q4gpu_snap_load(seq, ids.ctypes.data_as(_I32P), int(ids.size),
                                             _buf_addr(light), _buf_size(light), n, ptrs, sizes,
                                             froms, tos)
        if code < 0:
            # The sequence is empty now (q4gpu_snap_load) or not defined (q4_seq_state_load): start again from empty.
            message = self._last_error()
            self._lib.q4_seq_reset(seq)
            self._tokens[slot] = []
            self.tree.reset_slot(slot)
            raise EngineError(f"q4 error {int(code)}: {message}")
        self._tokens[slot] = [int(t) for t in tokens]

    def _tree_reset(self, slot: int) -> None:
        self._lib.q4_seq_reset(self._seqs[slot])
        self._tokens[slot] = []
        self._logits[slot] = None

    def drop(self, slot: int) -> None:
        """Reset an idle slot and clear its live tree tracking so the GPU engine skips saving it on switch."""
        seq = self._seq(slot)
        self._lib.q4_seq_reset(seq)
        self._tokens[slot] = []
        self._logits[slot] = None
        self._pending[slot] = None
        if self.tree is not None:
            self.tree.reset_slot(slot)

    # ---- the Engine interface ----------------------------------------------------------------------------

    def tokens(self, slot: int) -> list[int]:
        self._seq(slot)
        return list(self._tokens[slot])

    def rewind(self, slot: int, n_keep: int) -> int:
        seq = self._seq(slot)
        held = self._tokens[slot]
        self._pending[slot] = None
        if n_keep >= len(held):
            return len(held)
        if self.tree is not None:
            return self.tree.restore(slot, held, list(held), max(n_keep, 0), max(n_keep, 0))
        position, payload = self._snapshots[slot].restore(max(n_keep, 0))
        if payload is None:
            self._lib.q4_seq_reset(seq)
            position = 0
        else:
            data = payload                                    # numpy uint8 array made by `mark`
            self._check(self._lib.q4_seq_state_load(seq, data.ctypes.data_as(C.c_void_p), data.size))
        del held[position:]
        self._logits[slot] = None
        return position

    def eval(self, slot: int, tokens: Sequence[int]) -> None:
        seq = self._seq(slot)
        held = self._tokens[slot]
        ids = np.ascontiguousarray(list(tokens), dtype=np.int32)
        if ids.size == 0:
            raise EngineError("eval needs at least one token")
        if len(held) + ids.size > self.n_ctx:
            raise EngineError(f"slot {slot}: {len(held)} + {ids.size} tokens do not fit in {self.n_ctx}")
        self._pending[slot] = None
        if self.lazy:
            out = None
            code = self._lib.q4_eval(seq, ids.ctypes.data_as(_I32P), int(ids.size), Q4_LOGITS_NONE, None)
        else:
            out = np.empty(self.n_vocab, dtype=np.float32)
            code = self._lib.q4_eval(seq, ids.ctypes.data_as(_I32P), int(ids.size), Q4_LOGITS_LAST,
                                     out.ctypes.data_as(_F32P))
        if code < 0:
            # A call with bad arguments changes nothing. After a read error the blocks before the failing one
            # stay appended (see q4.h): follow the core.
            now = int(self._lib.q4_seq_n_tokens(seq))
            if now > len(held):
                held.extend(int(t) for t in ids[: now - len(held)])
                self._logits[slot] = None
            self._check(code)
        held.extend(int(t) for t in ids)
        self._logits[slot] = self._lazy_rows(slot, 1)[0] if self.lazy else out

    def eval_more(self, slot: int, tokens: Sequence[int], next_token: int) -> bool:
        """A part of a prompt when more prompt tokens follow; `next_token` is the first of them (the start of the
        next call on this slot). The GPU engine reads a part of a multiple of 8 tokens with no LM head at all
        (q4gpu_eval_more: all positions in wide steps); the kept state has the bits of `eval`. `logits(slot)` is
        not valid afterwards. Otherwise (another library, another length) this falls back to `eval` and returns
        False."""
        n = len(tokens)
        if not (self.gpu and hasattr(self._lib, "q4gpu_eval_more")) or n == 0 or n % 8:
            self.eval(slot, tokens)
            return False
        seq = self._seq(slot)
        held = self._tokens[slot]
        ids = np.ascontiguousarray(list(tokens), dtype=np.int32)
        if len(held) + ids.size > self.n_ctx:
            raise EngineError(f"slot {slot}: {len(held)} + {ids.size} tokens do not fit in {self.n_ctx}")
        self._pending[slot] = None
        self._logits[slot] = None
        code = self._lib.q4gpu_eval_more(seq, ids.ctypes.data_as(_I32P), int(ids.size), int(next_token))
        if code < 0:
            now = int(self._lib.q4_seq_n_tokens(seq))   # as eval: the blocks before a failing one stay
            if now > len(held):
                held.extend(int(t) for t in ids[: now - len(held)])
            self._check(code)
        held.extend(int(t) for t in ids)
        return True

    def mark(self, slot: int) -> bool:
        seq = self._seq(slot)
        position = len(self._tokens[slot])
        if self.tree is not None:
            return self.tree.mark(slot, self._tokens[slot]) is not None
        if position == 0 or self._snapshots[slot].has(position):
            return False
        size = int(self._lib.q4_seq_state_bytes(seq))
        data = np.empty(size, dtype=np.uint8)
        written = int(self._lib.q4_seq_state_save(seq, data.ctypes.data_as(C.c_void_p), size))
        if written < 0:
            self._check(written)
        return self._snapshots[slot].add(position, data[:written])

    def logits(self, slot: int) -> np.ndarray:
        self._seq(slot)
        out = self._logits[slot]
        if out is None:
            raise EngineError(f"slot {slot} has no logits: call eval first")
        return out

    def step(self, batch: list[tuple[int, int]]) -> list[np.ndarray]:
        slots = [slot for slot, _ in batch]
        if len(set(slots)) != len(slots):
            raise EngineError("a slot is twice in one batch")
        out = []
        for i, (slot, token) in enumerate(batch):
            self.eval(slot, [token])
            row = self._logits[slot]
            if i + 1 < len(batch) and isinstance(row, LazyLogits):
                row.values()                                  # the next eval runs a step: fetch now
            out.append(row)
        return out

    def draft(self, slot: int, anchor_token: int, limit: int = MAX_DRAFT) -> list[int]:
        seq = self._seq(slot)
        limit = min(int(limit), MAX_DRAFT)
        if self.draft_mode == "off" or limit <= 0:
            return []
        out = np.zeros(MAX_DRAFT, dtype=np.int32)
        n = int(self._lib.q4gpu_draft(seq, int(anchor_token), limit, out.ctypes.data_as(_I32P)))
        if n < 0:
            self._check(n)
        return [int(t) for t in out[:n]]

    def peek(self, slot: int, tokens: Sequence[int]) -> np.ndarray:
        seq = self._seq(slot)
        ids = np.ascontiguousarray(list(tokens), dtype=np.int32)
        if ids.size == 0:
            raise EngineError("peek needs at least one token")
        if len(self._tokens[slot]) + ids.size > self.n_ctx:
            raise EngineError(f"slot {slot}: the block does not fit in {self.n_ctx}")
        self._pending[slot] = None
        if self.lazy:
            self._check(self._lib.q4_peek(seq, ids.ctypes.data_as(_I32P), int(ids.size), Q4_LOGITS_NONE, None))
            rows = self._lazy_rows(slot, int(ids.size))
        else:
            rows = np.empty((ids.size, self.n_vocab), dtype=np.float32)
            self._check(self._lib.q4_peek(seq, ids.ctypes.data_as(_I32P), int(ids.size), Q4_LOGITS_ALL,
                                          rows.ctypes.data_as(_F32P)))
        self._pending[slot] = ([int(t) for t in ids], rows)
        return rows

    def commit(self, slot: int, k: int) -> None:
        seq = self._seq(slot)
        pending = self._pending[slot]
        if pending is None:
            raise EngineError(f"slot {slot} has no pending block")
        tokens, rows = pending
        if not 0 <= k <= len(tokens):
            raise EngineError(f"commit of {k} tokens of a block of {len(tokens)}")
        self._pending[slot] = None
        self._check(self._lib.q4_commit(seq, k))
        if k:
            self._tokens[slot].extend(tokens[:k])
            self._logits[slot] = rows[k - 1]

    def close(self) -> None:
        if self.tree is not None:
            for node in self.tree.tree.nodes.values():
                if isinstance(node.light, _PinnedBuf):
                    node.light.ptr = 0
                if isinstance(node.rows, _PinnedBuf):
                    node.rows.ptr = 0
        self._light_pool.clear()
        if self._model and self.draft_mode != "off":
            self._lib.q4gpu_draft_setup(self._model, 0, None, 0, 0, -1.0, None)   # the module goes first
        for seq in self._seqs:
            self._lib.q4_seq_free(seq)
        self._seqs = []
        if self._model:
            self._lib.q4_model_free(self._model)
            self._model = None
