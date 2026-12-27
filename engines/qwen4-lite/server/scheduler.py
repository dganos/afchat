"""The scheduler: one thread owns the engine and serves every slot.

Each turn of the loop does three things:
  1. It gives waiting requests a slot. A request that names a slot (`id_slot`) waits while that slot is
     busy. A request without one gets the free slot whose tokens share the longest prefix with its prompt,
     when that is more than a tenth of the prompt; else an empty slot, else the free slot that was used
     longest ago (llama.cpp `tools/server/server-slot-sched.cpp:314-332` and `343-441`).
  2. It evaluates ONE bounded chunk of ONE prompt (the slots with a prompt take turns), so a long prompt
     does not hold up the slots that generate.
  3. It gives every generating slot its next token: all slots without a draft go into ONE `engine.step`
     call; a slot whose draft proposed tokens goes through `engine.peek` and `engine.commit`.

Prefix reuse, as llama.cpp does it (`tools/server/server-context.cpp:4112-4114`, `4299-4307`): the longest
common prefix of the slot's tokens and the new prompt is kept, but at least one token is evaluated again so
that there are logits. The engine can only go back to a snapshot, so the number that counts is the position
that `engine.rewind` returns: it is `timings.cache_n` and `prompt_progress.cache`. The scheduler asks for a
snapshot (`engine.mark`) at the positions that the prompt names (`Prompt.marks`).

Draft and verify, as llama.cpp's "sample and match" (`common/sampling.cpp:698-730`,
`tools/server/server-context.cpp:609-628`): the last sampled token and up to 7 proposed tokens are checked
in one block; the real sampler walks the positions and stops at the first proposal that it did not pick.
The proposals are limited so that the block fits the context and the token limit.

The last sampled token of a request is never put into the engine. So a slot holds the same tokens after a
request with a draft and after one without.

Reuse through the engine's snapshot tree (`reuse=True`; the engine has `restore`, `server.engine.TreeSnapshots`):
  - A request starts from the longest prefix of its prompt that the slot holds or that any snapshot of the engine
    holds (`engine.restore`), so prompts of several kinds that take turns on one slot each find their own part.
  - The prompt is read in blocks whose ends do not depend on what was reused: chunks end at multiples of
    `prompt_chunk` (a multiple of `align`, the engine's block of 8 positions) and at snapshot points, which are
    multiples of `align` too; only the last chunk of a prompt ends elsewhere. The GPU engine evaluates a chunk in
    blocks of 8 from its start, so every position is read in the same block as when the prompt is read from the
    start, and a snapshot taken at a snapshot point holds the bits of reading from the start.
  - Snapshot points: every multiple of `snapshot_every`, and each mark of the prompt (end of the system turns, start
    of the last user turn, end of the prompt) rounded down to a multiple of `align`.
  - `reuse_generated` False (the default): only positions read this way are reused (the slot's own tokens up to
    `_Slot.canonical`, or a snapshot), so the output of a request has the same bits whatever was cached. True: the
    slot's own tokens count up to their end, as without the tree, and a snapshot is also taken at the end of each
    answer; a prompt that holds an earlier answer then reuses the answer that the engine generated token by token,
    whose bits differ a little (about 1e-7 of the values) from reading the same tokens as a prompt.
"""
from __future__ import annotations

import itertools
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .chatformat import Prompt
from .engine import MAX_DRAFT, Engine, EngineError
from .generation import Generation
from .stats import SlotStats

log = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable ("0"/"false"/"no"/"off" -> False; unset/empty -> default)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


# Adaptive snapshot thresholds (used when Q4_REL_PARTS and Q4_SNAP_ADAPT are enabled):
#   "mid"   after a full part of a read beyond `sys`: kept when at least 1 in 32 is used ("mid1".."mid4").
#   "end"   the end of the prompt: kept when at least 1 in 16 is used.
#   "user"  the start of the last user turn: kept when at least 1 in 2 is used.
# The end of the system turns ("sys") is always a snapshot. Counts are halved at 64 so the rule follows changes.
_SNAP_KEEP = {"mid": 32, "end": 16, "user": 2}      # kept while used * this >= taken
_SNAP_FIRST = 8                                      # snapshots of a kind taken before the rule is applied
_READ_PARTS_LOG = log

_PROMPT, _GENERATING = "prompt", "generating"


@dataclass
class Started:
    """The request has a slot now."""

    slot: int


@dataclass
class Progress:
    """How far the prompt is read (llama.cpp `tools/server/server-context.cpp:2351-2357`): `total` prompt
    tokens, `cache` of them were already in the slot, `processed` are in the slot now."""

    total: int
    cache: int
    processed: int
    time_ms: int


@dataclass
class Pieces:
    """What one sampled token added to the output. `n_decoded`: tokens sampled so far."""

    pieces: list[dict]
    n_decoded: int


@dataclass
class Done:
    """The request ended normally."""

    finish_reason: str
    n_decoded: int
    n_prompt_tokens: int
    n_prompt_cached: int
    timings: dict


@dataclass
class Failed:
    """The request ended with an error (the fields of llama.cpp's error object)."""

    code: int
    message: str
    kind: str
    extra: dict = field(default_factory=dict)


class Task:
    """One request for the scheduler.

    prompt        the rendered prompt
    generation    its generation state
    sink          called with each event, from the engine thread; it must not block
    id_slot       the slot to use, or -1 for any
    cache_prompt  False: nothing of the slot's tokens is reused
    progress      True: `Progress` events are sent while the prompt is read
    info          anything the HTTP layer wants to show for the slot in `GET /slots`
    """

    _ids = itertools.count(1)

    def __init__(self, prompt: Prompt, generation: Generation, sink: Callable[[object], None], *,
                 id_slot: int = -1, cache_prompt: bool = True, progress: bool = False, info: dict | None = None):
        self.id = next(self._ids)
        self.prompt = prompt
        self.generation = generation
        self.sink = sink
        self.id_slot = id_slot
        self.cache_prompt = cache_prompt
        self.progress = progress
        self.info = info or {}
        self.cancelled = threading.Event()
        self.stats = SlotStats()
        self.state = "waiting"
        self.pos = 0                      # prompt tokens that are in the slot
        self.points: set[int] | None = None   # reuse: the snapshot points of the prompt
        self.kinds: dict[int, str] = {}   # reuse: the kind of each snapshot point (adaptive snapshots)
        self.family: int | None = None    # reuse: the family of the prompt (adaptive snapshots)
        self.mids = 0                     # reuse: full parts read after the system turns (adaptive snapshots)
        self.info_reuse: dict = {}        # reuse: what the engine's restore did (for the log)
        self.engine_drafts: dict = {}     # the engine's draft counters at the start (Scheduler.draft_log)
        # Where the time of reading the prompt goes (ms and calls of the engine): the per-request log line.
        self.read_ms = {"restore": 0.0, "eval": 0.0, "eval_more": 0.0, "mark": 0.0, "first_pick": 0.0}
        self.read_calls = {"eval": 0, "eval_more": 0, "mark": 0}


class _Slot:
    def __init__(self, slot_id: int):
        self.id = slot_id
        self.task: Task | None = None
        self.shown: Task | None = None    # the current task, or the one before (for GET /slots)
        self.n_held = 0                   # tokens that the engine holds for the slot
        self.canonical = 0                # reuse: the first tokens of the slot that were read as a prompt in the
                                          # blocks of a read from the start (module text)
        self.pending: int | None = None   # the sampled token that is not in the engine yet
        self.last_used = 0.0


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of the longest common prefix of two token lists."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


class Scheduler:
    """Owns the engine thread.

    make_engine   called once, in the engine thread, to load the engine
    prompt_chunk  most prompt tokens in one `engine.eval` call
    draft         False: `engine.draft` is never called
    draft_log     True: one log line (INFO) per finished request with its draft counters
    similarity    a free slot is chosen for its common prefix only above this share of the prompt
    reuse         use the engine's snapshot tree (`engine.restore`; see the module text). Needs an engine with it
    snapshot_every   reuse: a snapshot at every multiple of this many tokens of a prompt (0: at the marks only)
    align         reuse: the engine's block; chunk ends and snapshot points are multiples of it
    reuse_generated  reuse: also the slot's tokens after a prompt, and a snapshot at the end of each answer

    `ready` is set when the engine is loaded or the load failed (`error` then holds the reason).
    """

    def __init__(self, make_engine: Callable[[], Engine], *, prompt_chunk: int = 128, draft: bool = True,
                 similarity: float = 0.1, draft_log: bool = False, reuse: bool = False, snapshot_every: int = 128,
                 align: int = 8, reuse_generated: bool = False, rel_parts: bool | None = None,
                 burst_slots: bool | None = None, burst_steps: int | None = None):
        if prompt_chunk < 1:
            raise ValueError("prompt_chunk must be at least 1")
        if align < 1 or snapshot_every < 0 or (snapshot_every and snapshot_every % align):
            raise ValueError("align must be at least 1 and snapshot_every a multiple of it (or 0)")
        self._make_engine = make_engine
        self.reuse, self.snapshot_every, self.align = reuse, snapshot_every, align
        self.reuse_generated = reuse_generated
        self._rel_parts = _env_bool("Q4_REL_PARTS", True) if rel_parts is None else bool(rel_parts)
        self._wide_tail = self._rel_parts and _env_bool("Q4G_WIDE_TAIL", True)
        self._mark_min = _env_int("Q4_MARK_MIN", 64)
        self._pin_sys = _env_bool("Q4_PIN_SYS", True)
        self._snap_adapt = self._rel_parts and _env_bool("Q4_SNAP_ADAPT", True)
        self._read_parts = _env_bool("Q4_READ_PARTS", False)
        self._burst_opt = _env_bool("Q4_BURST_SLOTS", True) if burst_slots is None else bool(burst_slots)
        self._burst_explicit = burst_slots is not None
        self._burst_steps = _env_int("Q4_BURST_STEPS", 0) if burst_steps is None else max(0, int(burst_steps))
        self._grammar_jump = _env_bool("Q4_GRAMMAR_JUMP", True)
        self._burst_slots = False
        self._drop_idle_enabled = False
        self._resident_slot: int | None = None
        self._gpu_slot: int | None = None
        self._burst_count = 0
        self._snap_stats: dict[tuple[int, str], list[int]] = {}   # (family, kind) -> [taken, used, skipped]
        self._snap_at: dict[tuple[int, int], str] = {}            # (family, position) -> kind of the snapshot there
        if reuse and prompt_chunk % align:
            prompt_chunk += align - prompt_chunk % align        # chunk ends on the blocks of the engine
        self.prompt_chunk = prompt_chunk
        self.use_draft = draft
        self.draft_log = draft_log
        self.similarity = similarity
        self.engine: Engine | None = None
        self.n_vocab = self.n_ctx = self.n_slots = 0
        self.ready = threading.Event()
        self.error: str | None = None
        self._cond = threading.Condition()
        self._incoming: deque[Task] = deque()
        self._stopping = False
        self._waiting: list[Task] = []
        self._slots: list[_Slot] = []
        self._turn = -1                   # the slot whose prompt was served last
        self._thread = threading.Thread(target=self._main, name="q4-engine", daemon=True)
        self._started = False

    # ---- called from other threads -------------------------------------------------------------------

    def start(self) -> None:
        """Start the engine thread; it loads the engine first. A second call does nothing."""
        with self._cond:
            if self._started:
                return
            self._started = True
        self._thread.start()

    def stop(self) -> None:
        """End the engine thread. Requests that are not finished get a `Failed` event."""
        with self._cond:
            self._stopping = True
            started = self._started
            self._cond.notify_all()
        if started:
            self._thread.join()

    def submit(self, task: Task) -> None:
        with self._cond:
            if self._stopping or self.error is not None:
                raise RuntimeError("the engine is not running")
            self._incoming.append(task)
            self._cond.notify_all()

    def cancel(self, task: Task) -> None:
        """Stop working on a request. Nothing more is sent to its sink. Safe to call at any time."""
        task.cancelled.set()
        with self._cond:
            self._cond.notify_all()

    def n_idle(self) -> int:
        """Slots without a request."""
        return sum(1 for slot in self._slots if slot.task is None)

    def slots_view(self) -> list[dict]:
        """One entry for each slot, with the fields of llama.cpp's `GET /slots`
        (`tools/server/server-context.cpp:842-876`)."""
        out = []
        for slot in self._slots:
            task = slot.task
            entry: dict = {"id": slot.id, "n_ctx": self.n_ctx, "speculative": self.use_draft,
                           "is_processing": task is not None}
            shown = task or slot.shown
            if shown is not None:
                gen = shown.generation
                n_decoded = gen.n_decoded                  # read once: the engine thread changes it
                entry.update({
                    "id_task": shown.id,
                    "n_prompt_tokens": slot.n_held,
                    "n_prompt_tokens_processed": shown.stats.n_prompt_processed,
                    "n_prompt_tokens_cache": shown.stats.n_prompt_cached,
                    "params": shown.info,
                    "next_token": [{"has_next_token": task is not None and gen.stop is None,
                                    "n_remain": -1 if gen.max_tokens < 0 else gen.max_tokens - n_decoded,
                                    "n_decoded": n_decoded}],
                })
            out.append(entry)
        return out

    # ---- the engine thread -----------------------------------------------------------------------------

    def _main(self) -> None:
        try:
            engine = self._make_engine()
            self.n_vocab, self.n_ctx, self.n_slots = engine.n_vocab, engine.n_ctx, engine.n_slots
            if self.reuse and not callable(getattr(engine, "restore", None)):
                engine.close()
                raise EngineError("prefix reuse through snapshots needs an engine with `restore`")
            self._slots = [_Slot(i) for i in range(self.n_slots)]
            self.engine = engine
            self._burst_slots = (self._burst_opt and self.n_slots > 1
                                 and (self._burst_explicit or bool(getattr(engine, "gpu", False))))
            self._drop_idle_enabled = (self.reuse and self.n_slots > 1
                                       and bool(getattr(engine, "gpu", False))
                                       and callable(getattr(engine, "drop", None)))
        except BaseException as err:                       # the load failed: /health reports it
            log.exception("the engine could not be loaded")
            self.error = f"{type(err).__name__}: {err}"
            self.ready.set()
            return
        self.ready.set()
        try:
            while True:
                with self._cond:
                    while not (self._stopping or self._incoming or self._waiting
                               or any(slot.task for slot in self._slots)):
                        self._cond.wait()
                    if self._stopping:
                        break
                    self._waiting.extend(self._incoming)
                    self._incoming.clear()
                if self._burst_slots:
                    worked = self._burst_turn()
                else:
                    self._admit()
                    worked = self._prompt_turn()
                    worked = self._generate_turn() or worked
                if not worked and self._waiting:
                    time.sleep(0.001)                      # only cancelled or blocked requests are left
        except BaseException as err:                       # a bug in this file: do not leave requests hanging
            log.exception("the engine thread failed")
            self.error = f"{type(err).__name__}: {err}"
        finally:
            with self._cond:
                self._stopping = True
                left = self._waiting + list(self._incoming)
                self._incoming.clear()
            for task in left + [slot.task for slot in self._slots if slot.task]:
                self._send(task, Failed(503, "the server is shutting down", "unavailable_error"))
            try:
                engine.close()
            except Exception:
                log.exception("closing the engine failed")

    def _send(self, task: Task, event: object) -> None:
        if task.cancelled.is_set():
            return
        try:
            task.sink(event)
        except Exception:                                  # the receiver is gone
            task.cancelled.set()

    def _release(self, slot: _Slot) -> None:
        slot.shown, slot.task, slot.pending = slot.task, None, None
        slot.last_used = time.monotonic()

    def _fail(self, slot: _Slot, err: BaseException) -> None:
        """An engine or sampling error on this slot: its request ends with an error."""
        task = slot.task
        log.error("slot %d: %s: %s", slot.id, type(err).__name__, err)
        try:
            slot.n_held = len(self.engine.tokens(slot.id))
        except Exception:
            pass
        if task is not None:
            self._send(task, Failed(500, f"{type(err).__name__}: {err}", "server_error"))
        self._release(slot)

    def _dropped(self, slot: _Slot) -> bool:
        """True (and the slot is free again) when the client of the slot's request has gone."""
        if slot.task is not None and slot.task.cancelled.is_set():
            self._release(slot)
            return True
        return False

    # ---- step 1: slots for waiting requests ------------------------------------------------------------

    def _admit(self, limit: int | None = None, *, max_id_slot: int | None = None) -> list[_Slot]:
        admitted: list[_Slot] = []
        still: list[Task] = []
        for task in self._waiting:
            if task.cancelled.is_set():
                continue
            if (limit is not None and len(admitted) >= limit) or (max_id_slot is not None and task.id_slot > max_id_slot):
                still.append(task)
                continue
            slot = self._choose(task)
            if slot is None:
                still.append(task)
                continue
            slot.task = slot.shown = task
            try:
                self._start(slot, task)
                admitted.append(slot)
            except Exception as err:
                self._fail(slot, err)
        self._waiting = still
        return admitted

    def _choose(self, task: Task) -> _Slot | None:
        if task.id_slot >= 0:
            # A slot id past the last slot wraps around (llama.cpp tools/server/server-context.cpp:1805-1807).
            slot = self._slots[task.id_slot % self.n_slots]
            return None if slot.task is not None else slot
        if self._burst_slots and self._resident_slot is not None and self.reuse:
            res = self._slots[self._resident_slot]
            if res.task is None:
                return res
        free = [slot for slot in self._slots if slot.task is None]
        best, best_share = None, self.similarity
        for slot in free:
            if slot.n_held == 0:
                continue
            share = common_prefix(self.engine.tokens(slot.id), task.prompt.tokens) / len(task.prompt.tokens)
            if share > best_share:
                best, best_share = slot, share
        if best is not None or not free:
            return best
        return min(free, key=lambda slot: (slot.n_held != 0, slot.last_used))

    def _use_slot(self, slot_id: int) -> None:
        """When switching a single-device GPU engine to another slot, drop the old idle slot to skip state saving."""
        prev = self._gpu_slot
        if self._drop_idle_enabled and prev is not None and prev != slot_id:
            old = self._slots[prev]
            if old.task is None:
                self.engine.drop(prev)
                old.n_held = 0
                old.canonical = 0
                old.pending = None
        self._gpu_slot = slot_id

    def _start(self, slot: _Slot, task: Task) -> None:
        """Go back to the part of the slot that the new prompt can reuse."""
        self._use_slot(slot.id)
        prompt = task.prompt.tokens
        task.stats.start()
        task.engine_drafts = self._engine_draft_stats()
        if self.reuse:
            self._start_reuse(slot, task)
            return
        held = self.engine.tokens(slot.id)
        n_prefix = common_prefix(held, prompt) if task.cache_prompt else 0
        n_keep = min(n_prefix, len(prompt) - 1)            # at least one token is evaluated: it gives the logits
        t0 = time.perf_counter()
        position = self.engine.rewind(slot.id, n_keep)
        task.read_ms["restore"] += (time.perf_counter() - t0) * 1e3
        if not 0 <= position <= n_keep:
            raise EngineError(f"rewind to {n_keep} returned {position}")
        slot.n_held, slot.pending = position, None
        task.pos = position
        task.stats.n_prompt_cached = position
        task.state = _PROMPT
        if position in task.prompt.marks:
            self._mark(task, slot)
        self._send(task, Started(slot.id))
        self._progress(slot)

    def _start_reuse(self, slot: _Slot, task: Task) -> None:
        """`_start` with the snapshot tree (module text)."""
        prompt = task.prompt.tokens
        n_max = len(prompt) - 1 if task.cache_prompt else 0  # at least one token is evaluated: it gives the logits
        live_max = n_max if self.reuse_generated else slot.canonical
        t0 = time.perf_counter()
        position = self.engine.restore(slot.id, prompt, n_max, live_max)
        task.read_ms["restore"] += (time.perf_counter() - t0) * 1e3
        if not 0 <= position <= n_max:
            raise EngineError(f"restore to at most {n_max} returned {position}")
        self._snap_used(task, position)
        # Snapshots and the slot's canonical tokens are at multiples of the block (or at 0).
        slot.canonical = position if position % self.align == 0 or self._wide_tail else 0
        slot.n_held, slot.pending = position, None
        task.pos = position
        task.stats.n_prompt_cached = position
        task.state = _PROMPT
        info = getattr(self.engine, "snapshot_info", None)
        task.info_reuse = dict(info(slot.id)) if callable(info) else {}
        self._send(task, Started(slot.id))
        self._progress(slot)

    # ---- adaptive snapshots (module constants _SNAP_*) ----------------------------------------------------------

    def _family(self, task: Task) -> int:
        """The family of the task's prompt: its tokens up to the end of the leading system turns (else its first 32)."""
        if task.family is None:
            prompt = task.prompt
            n = next((m for m, kind in sorted(prompt.mark_kinds.items()) if kind == "sys"), 32)
            task.family = hash(tuple(prompt.tokens[:n]))
        return task.family

    def _snap_used(self, task: Task, position: int) -> None:
        """A read starts from `position`: count the kind of the snapshot that was taken there, if this family took one."""
        if not self._snap_adapt or position <= 0:
            return
        family = self._family(task)
        kind = self._snap_at.get((family, position))
        if kind is not None:
            self._snap_stats.setdefault((family, kind), [0, 0, 0])[1] += 1

    def _snap_want(self, task: Task, kind: str) -> bool:
        """Whether a snapshot of this kind is worth taking for the task's family (always, with adaptive snapshots off)."""
        keep = _SNAP_KEEP.get("mid" if kind.startswith("mid") else kind)
        if keep is None or not self._snap_adapt:
            return True
        stats = self._snap_stats.setdefault((self._family(task), kind), [0, 0, 0])
        if stats[0] < _SNAP_FIRST or stats[1] * keep >= stats[0]:
            return True
        stats[2] += 1                                      # skipped; every 16th is taken as a probe
        return stats[2] % 16 == 0

    def _mid_kind(self, task: Task, end: int) -> str:
        """The kind of a snapshot after a full part that ends at `end` (see the module constants)."""
        if end <= next((p for p, kind in task.kinds.items() if kind == "sys"), 0):
            return "mid0"
        task.mids += 1
        return f"mid{min(task.mids, 4)}"

    def _snap_taken(self, task: Task, kind: str, position: int) -> None:
        if not self._snap_adapt:
            return
        family = self._family(task)
        stats = self._snap_stats.setdefault((family, kind), [0, 0, 0])
        stats[0] += 1
        if stats[0] >= 64:
            stats[0], stats[1] = stats[0] // 2, stats[1] // 2
        if len(self._snap_at) > 8192:
            self._snap_at.clear()
        self._snap_at[(family, position)] = kind

    def _snapshot_points(self, prompt: Prompt) -> set[int]:
        """Positions of the prompt after which a snapshot is taken (reuse; module text)."""
        a = self.align
        total = len(prompt.tokens)
        points = {m if self._wide_tail and m == total else m - m % a for m in prompt.marks}
        if self.snapshot_every and not self._rel_parts:
            points.update(range(self.snapshot_every, len(prompt.tokens) + 1, self.snapshot_every))
        points.discard(0)
        return points

    def _prompt_chunk_reuse(self, slot: _Slot) -> None:
        task = slot.task
        prompt = task.prompt
        total = len(prompt.tokens)
        if task.points is None:
            task.points = self._snapshot_points(prompt)
            a = self.align
            task.kinds = {}
            for m, kind in prompt.mark_kinds.items():
                key = m if self._wide_tail and m == total else m - m % a
                if key not in task.kinds or kind == "sys":
                    task.kinds[key] = kind
        points = task.points
        start = task.pos
        if self._rel_parts:
            # Parts of prompt_chunk tokens counted from where the read starts (not from the start of the prompt): a
            # read of n new tokens takes ceil(n / prompt_chunk) parts between two marks, and every part costs the
            # engine one pass over its matrices. A snapshot after every part, when snapshot_every is set.
            end = min(start + self.prompt_chunk, total)
            cuts = [
                p for p in points
                if p > start and (
                    p == total
                    or task.kinds.get(p) == "sys"
                    or (p - start >= self._mark_min and (p - start) % self.align == 0)
                )
            ]
            near = min((p for p in cuts if p < end), default=None)
            if near is not None and task.kinds.get(near) == "user" and not self._snap_want(task, "user"):
                cuts.remove(near)                          # no cut at the start of the last user turn (not used enough)
            end = min([end] + cuts)
            if self.snapshot_every and end < total and end not in points and (end - start if self._wide_tail else end) % self.align == 0:
                kind = self._mid_kind(task, end)
                if kind != "mid0" and self._snap_want(task, kind):
                    points.add(end)
                    task.kinds[end] = kind
        else:
            end = min((start // self.prompt_chunk + 1) * self.prompt_chunk, total)
            end = min([end] + [p for p in points if p > start])
        self._eval_part(slot, prompt.tokens, start, end)
        task.stats.n_prompt_processed += end - start
        task.pos = slot.n_held = end
        if slot.canonical == start and (end % self.align == 0 or self._wide_tail):
            slot.canonical = end                           # read in the blocks of a read from the start
        if end in points and (self.reuse_generated or slot.canonical == end):
            kind = task.kinds.get(end, "mid")
            if kind != "end" or self._snap_want(task, "end"):
                if self._mark(task, slot):
                    if kind == "sys" and self._pin_sys and hasattr(self.engine, "pin"):
                        self.engine.pin(slot.id)           # the end of the system turns: kept after the others
                    self._snap_taken(task, kind, end)
        self._progress(slot)
        if end == total:
            task.state = _GENERATING
            self._first_pick(slot)

    def _eval_part(self, slot: _Slot, tokens: Sequence[int], start: int, end: int) -> None:
        """tokens[start:end] into the slot. A part that is not the last of the prompt goes to `engine.eval_more`
        when the engine has it (no logits: the GPU engine reads it with no LM head); the last part to `eval`."""
        more = getattr(self.engine, "eval_more", None)
        kind = "eval_more" if more is not None and end < len(tokens) else "eval"
        t0 = time.perf_counter()
        if kind == "eval_more":
            if more(slot.id, tokens[start:end], tokens[end]) is False:
                kind = "eval"
        else:
            self.engine.eval(slot.id, tokens[start:end])
        ms = (time.perf_counter() - t0) * 1e3
        slot.task.read_ms[kind] += ms
        slot.task.read_calls[kind] += 1
        if self._read_parts:
            _READ_PARTS_LOG.info("slot %d task %d part: %s %d..%d (%d tokens) %.1f ms", slot.id, slot.task.id, kind,
                                 start, end, end - start, ms)

    def _mark(self, task: Task, slot: _Slot) -> bool:
        """`engine.mark` while the prompt is read, timed for the log line. Returns False only when refused."""
        t0 = time.perf_counter()
        ok = self.engine.mark(slot.id)
        task.read_ms["mark"] += (time.perf_counter() - t0) * 1e3
        task.read_calls["mark"] += 1
        return ok is not False

    def _first_pick(self, slot: _Slot) -> None:
        """The first token after the prompt (the logits fetched and sampled), timed for the log line."""
        t0 = time.perf_counter()
        task = slot.task
        self._sample(slot, self.engine.logits(slot.id))
        task.read_ms["first_pick"] += (time.perf_counter() - t0) * 1e3

    def _progress(self, slot: _Slot) -> None:
        task = slot.task
        if task.progress:
            self._send(task, Progress(total=len(task.prompt.tokens), cache=task.stats.n_prompt_cached,
                                      processed=task.pos, time_ms=task.stats.elapsed_ms()))

    # ---- step 2: one chunk of one prompt ---------------------------------------------------------------

    def _prompt_turn(self) -> bool:
        waiting = [slot for slot in self._slots if slot.task is not None and slot.task.state == _PROMPT]
        if not waiting:
            return False
        slot = next((s for s in waiting if s.id > self._turn), waiting[0])
        self._turn = slot.id
        if self._dropped(slot):
            return True
        try:
            self._prompt_chunk(slot)
        except Exception as err:
            self._fail(slot, err)
        return True

    def _prompt_chunk(self, slot: _Slot) -> None:
        self._use_slot(slot.id)
        if self.reuse:
            self._prompt_chunk_reuse(slot)
            return
        task = slot.task
        prompt = task.prompt
        end = min(task.pos + self.prompt_chunk, len(prompt.tokens))
        mark = next((m for m in prompt.marks if m > task.pos), None)
        if mark is not None and mark < end:
            end = mark                                     # stop at the mark, so the snapshot is exactly there
        self._eval_part(slot, prompt.tokens, task.pos, end)
        task.stats.n_prompt_processed += end - task.pos
        task.pos = slot.n_held = end
        if end in prompt.marks:
            self._mark(task, slot)
        self._progress(slot)
        if end == len(prompt.tokens):
            task.state = _GENERATING
            self._first_pick(slot)

    # ---- step 3: one token for every generating slot ---------------------------------------------------

    def _burst_turn(self) -> bool:
        """Serve one resident slot per burst on single-device multi-slot engines to prevent token-by-token swaps."""
        last = -1 if self._resident_slot is None else self._resident_slot
        res = self._slots[self._resident_slot] if self._resident_slot is not None else None
        if res is not None:
            self._dropped(res)
            if res.task is None:
                self._burst_count = 0
                res = None
        if (res is not None and self._burst_steps > 0 and res.task.state == _GENERATING
                and self._burst_count >= self._burst_steps):
            others = [s for s in self._slots if s is not res and s.task is not None and not self._dropped(s)]
            nxt = next((s for s in others if s.id > res.id), others[0]) if others else None
            if nxt is None and self._waiting:
                admitted = self._admit(limit=1)
                nxt = admitted[0] if admitted else None
            if nxt is not None:
                res = nxt
                self._resident_slot = res.id
            self._burst_count = 0
        if res is None:
            active = [s for s in self._slots if s.task is not None and not self._dropped(s)]
            if not active:
                admitted = self._admit(limit=1)
                if not admitted:
                    return False
                res = admitted[0]
            else:
                res = next((s for s in active if s.id > last), active[0])
            self._resident_slot = res.id
            self._burst_count = 0
        if res.task is None:
            return False
        # Never starve foreground slots (id_slot < 4) behind background tasks (>= 4).
        if res.task.id_slot >= 4:
            fg_active = [s for s in self._slots
                         if s is not res and s.task is not None and not self._dropped(s) and s.task.id_slot < 4]
            nxt = next((s for s in fg_active if s.id > res.id), fg_active[0]) if fg_active else None
            if nxt is None and any(not t.cancelled.is_set() and t.id_slot < 4 for t in self._waiting):
                admitted = self._admit(limit=1, max_id_slot=3)
                nxt = admitted[0] if admitted else None
            if nxt is not None:
                res = nxt
                self._resident_slot = res.id
                self._burst_count = 0
        if res.task.state == _PROMPT:
            try:
                self._prompt_chunk(res)
            except Exception as err:
                self._fail(res, err)
            return True
        self._generate_slots([res])
        self._burst_count += 1
        return True

    def _generate_turn(self) -> bool:
        active = [slot for slot in self._slots
                  if slot.task is not None and slot.task.state == _GENERATING and not self._dropped(slot)]
        if not active:
            return False
        self._generate_slots(active)
        return True

    def _generate_slots(self, active: list[_Slot]) -> None:
        batch: list[_Slot] = []
        for slot in active:
            try:
                self._use_slot(slot.id)
                proposals = self._proposals(slot)
                if proposals:
                    self._verify(slot, proposals)
                else:
                    batch.append(slot)
            except Exception as err:
                self._fail(slot, err)
        if batch:
            try:
                rows = self.engine.step([(slot.id, slot.pending) for slot in batch])
            except Exception as err:
                for slot in batch:
                    self._fail(slot, err)
                return
            for slot, logits in zip(batch, rows):
                slot.task.stats.n_steps += 1
                slot.n_held += 1
                slot.pending = None
                try:
                    self._sample(slot, logits)
                except Exception as err:
                    self._fail(slot, err)

    def _sample(self, slot: _Slot, logits) -> None:
        """Pick the slot's next token from `logits` and send what it adds to the output."""
        task = slot.task
        gen = task.generation
        token, pieces = gen.next_token(logits, slot.n_held)
        task.stats.token()
        if pieces or gen.n_decoded == 1:
            self._send(task, Pieces(pieces, gen.n_decoded))
        if gen.stop is not None:
            self._finish(slot)
        else:
            slot.pending = token

    def _finish(self, slot: _Slot) -> None:
        task = slot.task
        gen = task.generation
        task.state = "done"
        if self.reuse:
            if self.reuse_generated and slot.n_held > len(task.prompt.tokens):
                try:
                    self.engine.mark(slot.id)              # the end of the answer: a next turn may hold it
                except Exception:
                    log.exception("slot %d: the snapshot at the end of the answer failed", slot.id)
            self._log_reuse(slot, task)
        self._log_read(slot, task)
        if self.draft_log:
            self._log_drafts(slot, task)
        self._send(task, Done(finish_reason=gen.finish_reason, n_decoded=gen.n_decoded,
                              n_prompt_tokens=len(task.prompt.tokens),
                              n_prompt_cached=task.stats.n_prompt_cached, timings=task.stats.to_json()))
        self._release(slot)

    def _log_read(self, slot: _Slot, task: Task) -> None:
        """One line per request: where the time of reading the prompt went."""
        ms, calls = task.read_ms, task.read_calls
        log.info("slot %d task %d read: prompt_n %d in %.1f ms (%.1f tokens/s): restore %.1f ms, eval %.1f ms in %d calls, "
                 "eval_more %.1f ms in %d calls, snapshots %.1f ms in %d, first pick %.1f ms", slot.id, task.id,
                 task.stats.n_prompt_processed, task.stats.prompt_ms(),
                 task.stats.n_prompt_processed * 1e3 / task.stats.prompt_ms() if task.stats.prompt_ms() > 0 else 0.0,
                 ms["restore"], ms["eval"], calls["eval"], ms["eval_more"], calls["eval_more"], ms["mark"], calls["mark"],
                 ms["first_pick"])

    def _log_reuse(self, slot: _Slot, task: Task) -> None:
        """One line per request: prompt tokens, how many were reused and from where, and the snapshot tree."""
        reuse = task.info_reuse
        info = getattr(self.engine, "snapshot_info", None)
        now = dict(info(slot.id)) if callable(info) else {}
        mib = 1 << 20
        log.info("slot %d task %d: prompt %d tokens, cache_n %d (%s at %s, rows uploaded %.1f MiB), prompt_n %d; "
                 "snapshots %d of %d nodes, %.1f of %.1f MiB (saved %d, restored %d, dropped %d)",
                 slot.id, task.id, len(task.prompt.tokens), task.stats.n_prompt_cached, reuse.get("source", "?"),
                 reuse.get("pos", task.stats.n_prompt_cached), reuse.get("rows_uploaded", 0) / mib,
                 task.stats.n_prompt_processed, now.get("restorable", 0), now.get("nodes", 0),
                 now.get("bytes", 0) / mib, now.get("budget", 0) / mib, now.get("saved", 0), now.get("restored", 0),
                 now.get("dropped", 0))

    def _engine_draft_stats(self) -> dict:
        stats = getattr(self.engine, "draft_stats", None)
        return stats() if self.draft_log and callable(stats) else {}

    def _log_drafts(self, slot: _Slot, task: Task) -> None:
        """One line with the request's draft counters and how the engine's draft counters moved meanwhile
        (those count every slot)."""
        before, after = task.engine_drafts, self._engine_draft_stats()
        extra = ""
        if after:
            moved = {k: v - before.get(k, 0) for k, v in after.items()}
            extra = (f"; engine: module passes {moved.get('module_draft_passes', 0)} for drafts, "
                     f"{moved.get('module_appends', 0)} for {moved.get('module_rows', 0)} rows, "
                     f"picks lookup {moved.get('pick_lookup', 0)} module {moved.get('pick_module', 0)}, "
                     f"module lost {moved.get('module_lost', 0)} times, restored {moved.get('module_restored', 0)} times, "
                     f"in step now {after.get('module_ready', 0)}")
        log.info("slot %d task %d drafts: %s%s", slot.id, task.id, task.stats.draft_text(), extra)

    def _proposals(self, slot: _Slot) -> list[int]:
        """The draft's proposals for the slot, cut to what fits (llama.cpp `get_n_draft_max`,
        `tools/server/server-context.cpp:609-628`)."""
        if not self.use_draft:
            return []
        gen = slot.task.generation
        room = min(MAX_DRAFT, self.n_ctx - slot.n_held - 2)
        remaining = gen.max_tokens - gen.n_decoded if gen.max_tokens >= 0 else -1
        if remaining > 0:
            room = min(room, remaining - 1)
        if room <= 0:
            return []
        if self._grammar_jump:
            forced = gen.forced_tokens(room)
            if forced:
                return forced
        return list(self.engine.draft(slot.id, slot.pending, room))[:room]

    def _verify(self, slot: _Slot, proposals: list[int]) -> None:
        """Check the pending token and the proposals in one block, and keep what the sampler confirms."""
        task = slot.task
        gen = task.generation
        block = [slot.pending] + proposals
        rows = self.engine.peek(slot.id, block)            # rows[i]: the logits after block[0 .. i]
        task.stats.n_draft_tokens += len(proposals)
        base = slot.n_held
        accepted, pending, right, checked = 0, None, 0, 0
        for i in range(len(block)):
            token, pieces = gen.next_token(rows[i], base + i + 1)
            task.stats.token()
            accepted = i + 1                               # block[0 .. i] are tokens of the output now
            if pieces or gen.n_decoded == 1:
                self._send(task, Pieces(pieces, gen.n_decoded))
            if gen.stop is not None:
                break
            if i + 1 < len(block):
                checked += 1
            if i + 1 < len(block) and block[i + 1] == token:
                task.stats.n_draft_accepted += 1           # the proposal is what the sampler picked
                right += 1
                continue
            pending = token
            break
        self.engine.commit(slot.id, accepted)
        task.stats.block(len(proposals), right, checked)
        slot.n_held, slot.pending = base + accepted, pending
        if gen.stop is not None:
            self._finish(slot)
