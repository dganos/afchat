#!/usr/bin/env python3
"""q4build_lite.py: 20 GB VRAM (`qwen4-lite`) mixed-precision builder and general-domain KL layer ranker.

Builds a `<= 18.25 GiB` `.q4w` weights file for `Qwen4-35B-A3B` so `qwen4-lite` (`ctx=16384` + `DFlash2` +
`WideStep` arena + CUDA context) fits strictly inside a `20,096 MiB` (`19.625 GiB`) VRAM ceiling
(`~19,650 MiB` usable after `~446 MiB` CUDA context):

  1. Computes the exact GPU VRAM budget (`device_weight_bytes`, `device_small_bytes`, `SeqState`, `Step`,
     `WideStep` arena including `q4g_model.cpp`'s `< 600 MiB` headroom `512 -> 256` auto-downsize, `DFlash2`,
     CUDA context, safety margin, and optional `--reserve-mib`) from the `.q4w` container headers without
     loading multi-GB tensor data into host RAM.
  2. Selects the maximum `K` layers whose `layers.<L>.mlp.experts.down_proj` can be upgraded from `i4t` to
     `i8t` (`+128.00 MiB` = `+134,217,728` B per layer on `Qwen4-35B-A3B`; default `20,096 MiB` budget ->
     `K=2` layers -> `18,380.41 MiB` = `17.950 GiB` `.q4w`, keeping `engine + CUDA context <= 19,725-19,796 MiB
     <= 20,096 MiB`) within both `--vram-mib` and `--max-q4w-gib`.
  3. Enforces general-domain calibration hygiene: rejects any token file, reference logits path, or
     ranking file derived from held-out or benchmark evaluation corpora. Only general-domain calibration
     (e.g. `general5050`: bartowski + Wikipedia) is permitted.
  4. Protects against `gptq-awq` (`--up-down-scale`) channel-scale mismatch: when `--gptq-w4` has `up_proj`
     scaled by `s` and `down_proj` scaled by `1/s` (`quant.mode == 'gptq-awq'`) while `--w8` is unscaled
     (`quant.mode != 'gptq-awq'`), upgrading `down_proj` alone would leave an uncancelled `s` factor. For the
     `K` upgraded layers, `q4build_lite.py` pairs `--w8`'s unscaled `i8t` `down_proj` with an unscaled `i4t`
     `gate_up_proj` (byte-copied from `--act-w4` if available, else streamed expert-by-expert from `--w8` into
     `i4t` `clip_ls` at `+0` extra bytes), while keeping `--gptq-w4`'s paired `gptq-awq` weights in all other
     `40 - K` layers. Preserves `pair_id` so `tiles-v1.q4t` stays paired unchanged.
  5. Optional `--rank-kl <out.json>` mode: wraps `q4eval_kl.py` on general-domain calibration tokens to measure
     one-layer-at-a-time `KL(P_bf16 || P_cand)` across all `experts.down_proj` layers on GPU.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Callable
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
for _p in (str(HERE), str(ENGINE_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import q4format as F  # noqa: E402

MIB = float(1 << 20)
GIB = float(1 << 30)
CHUNK_BYTES = 64 << 20

# Baseline 20 GB VRAM slice limits (`20,096 MiB` = `19.625 GiB`):
# Subtracting ~446 MiB CUDA driver/graph primary context leaves ~19,650 MiB usable `cudaMalloc` VRAM.
DEFAULT_VRAM_MIB = 20096.0
DEFAULT_CUDA_CONTEXT_MIB = 446.0
DEFAULT_SAFETY_MARGIN_MIB = 350.0
WIDE_DOWNSIZE_HEADROOM_BYTES = 600 * (1 << 20)

# Engine architecture constants matching gpu/q4g_nodes.h, gpu/q4g_step.h, gpu/q4g_wide.h, gpu/q4g_dflash2.cpp.
STREAMS = 4
TOP_K = 8
MAX_VEC = 8
ARGMAX_MAX_BLOCKS = 64
ATTN_CHUNKS = 32
LIST_INTS = 1 + (MAX_VEC * TOP_K) * (2 + MAX_VEC)
DFLASH2_ATTN_SPLITS = 8
DFLASH2_CTX_CHUNK = 64

# Default general-domain (`general5050`: 50% bartowski English + 50% Hebrew Wikipedia) `down_proj` sensitivity
# order for 40-layer Qwen4-35B-A3B. Grounded strictly in general-domain measurements:
#   - `general5050_heldout_kl_1536` depth-band KL drop per layer: L32..39 (-3.11e-3/layer) >
#     L0..15 (-2.71e-3/layer) > L16..31 (-1.69e-3/layer);
#   - `im-general5050.gguf` `ffn_down_exps` activation outlier ratio (max_col/mean_col) and routed activation
#     energy: L00 (50.8x outlier), L39 (685.3 energy, 25.2x outlier), L38 (229.6 energy, 29.3x outlier),
#     L37 (260.3 energy, 32.6x outlier), L34 (136.7 energy, 24.9x outlier), L36 (210.3 energy), L33 (23.9x).
DEFAULT_GENERAL5050_DOWN_RANKING_40: tuple[int, ...] = (
    39, 38, 37, 0, 34, 36, 33, 35, 32, 31,
    3, 22, 26, 23, 6, 7, 1, 2, 24, 30,
    29, 27, 28, 14, 4, 25, 19, 20, 21, 17,
    15, 5, 18, 11, 8, 13, 16, 10, 9, 12,
)

# Anti-leakage guard: forbidden tokens in calibration/ranking paths or provenance strings.
_FORBIDDEN_LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("benchmark evaluation dataset", re.compile(r"(^|[/\\_\-.])(bench[-_]?data|holdout|eval[-_]?set)([/\\_\-.]|$)", re.IGNORECASE)),
    ("sealed evaluation split", re.compile(r"(^|[/\\_\-.])t[12]-[a-z0-9]", re.IGNORECASE)),
)

_DOWN_PROJ_RE = re.compile(r"^layers\.(\d+)\.mlp\.experts\.down_proj$")
_GATE_UP_PROJ_RE = re.compile(r"^layers\.(\d+)\.mlp\.experts\.gate_up_proj$")


def assert_general_domain_source(label: str, value: str) -> None:
    """Enforce calibration hygiene: raise ValueError if `value` references any benchmark/holdout dataset."""
    for reason, pat in _FORBIDDEN_LEAKAGE_PATTERNS:
        if pat.search(value):
            raise ValueError(
                f"Calibration leakage guard tripped on {label} ({value!r}): matches {reason}. "
                "Use 100% general-domain calibration only (e.g. general5050: bartowski + Wikipedia)."
            )


def load_tokens_any(path: str, max_pos: int | None = None) -> np.ndarray:
    """Load int32 token IDs from `.npy` or whitespace/comma-delimited text after Rule 3 validation."""
    assert_general_domain_source("tokens_file", path)
    if path.endswith(".npy"):
        arr = np.load(path).astype(np.int32).reshape(-1)
        return arr[:max_pos] if max_pos is not None else arr
    import q4eval_kl as KL
    return KL.load_tokens(path, max_pos)


def default_down_ranking(num_layers: int) -> list[int]:
    """Return the default general-domain `down_proj` upgrade order for `num_layers`."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if num_layers == 40:
        return list(DEFAULT_GENERAL5050_DOWN_RANKING_40)
    # Generic fallback for synthetic test models (`num_layers != 40`): late layers + layer 0 first, then descending.
    order: list[int] = []
    for cand in (num_layers - 1, num_layers - 2, num_layers - 3, 0):
        if 0 <= cand < num_layers and cand not in order:
            order.append(cand)
    for cand in range(num_layers - 1, -1, -1):
        if cand not in order:
            order.append(cand)
    return order


def load_kl_ranking(path: str, num_layers: int) -> list[int]:
    """Load a general-domain per-layer `down_proj` ranking JSON file (checked against Rule 3)."""
    assert_general_domain_source("kl_ranking", path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        for meta_key in ("tokens_file", "ref", "calibration", "source", "corpus"):
            if isinstance(data.get(meta_key), str):
                assert_general_domain_source(f"kl_ranking[{meta_key}]", data[meta_key])
        if "ranking" in data and isinstance(data["ranking"], list):
            raw_list = data["ranking"]
        elif "layers" in data and isinstance(data["layers"], list):
            entries = data["layers"]
            if entries and isinstance(entries[0], dict):
                entries = sorted(
                    entries,
                    key=lambda x: (-float(x.get("kl_drop", -float(x.get("mean_kl", 0.0)))), int(x["layer"])),
                )
                raw_list = [int(x["layer"]) for x in entries]
            else:
                raw_list = [int(x) for x in entries]
        else:
            raise ValueError(f"{path}: expected 'ranking' or 'layers' list in JSON object")
    elif isinstance(data, list):
        raw_list = data
    else:
        raise ValueError(f"{path}: unsupported KL ranking JSON structure")

    seen: list[int] = []
    for item in raw_list:
        layer = int(item["layer"]) if isinstance(item, dict) else int(item)
        if not (0 <= layer < num_layers):
            raise ValueError(f"{path}: layer index {layer} out of range 0..{num_layers - 1}")
        if layer not in seen:
            seen.append(layer)
    # Append any omitted layers in default order so every layer has a deterministic rank.
    for layer in default_down_ranking(num_layers):
        if layer not in seen:
            seen.append(layer)
    return seen


def _arena_align(n_bytes: int) -> int:
    return (n_bytes + 255) // 256 * 256


def _wide_arena_bytes(
    *,
    n_pos: int,
    hidden: int,
    rank: int,
    experts: int,
    width: int,
    shared_width: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    dtaps: int,
    a_heads: int,
    a_kv: int,
    a_hd: int,
    rot_half: int,
    idx_heads: int,
    idx_dim: int,
    ratio: int,
    budget_groups: int,
    max_tokens: int,
    n_ple: int,
    ple_dim: int,
    dflash2_taps: int,
) -> tuple[int, int, int]:
    """Exact replica of `compute_wide_arena` + `WideParts` private allocations in `gpu/q4g_wide.cpp`."""
    if n_pos <= 0:
        return 0, 0, 0
    chunks = (n_pos + MAX_VEC - 1) // MAX_VEC
    max_groups = max_tokens // ratio if ratio > 0 else 0
    conv_dim = 2 * hk * dk + hv * dv

    def list_ints(ev: int) -> int:
        max_entries = experts + (n_pos * TOP_K) // ev
        return 1 + max_entries * (2 + ev)

    w_list_ints = max(list_ints(8), list_ints(16), list_ints(32))

    def sz(elem: int, per_pos: int, on_top: int = 0) -> int:
        b = elem * (n_pos * per_pos + on_top)
        return _arena_align(b) if b > 0 else 0

    persist = (
        sz(4, STREAMS)
        + sz(4, hidden)
        + sz(4, hidden)
        + sz(4, TOP_K * hidden)
        + sz(4, hidden)
        + sz(4, TOP_K)
        + sz(4, 1)
    )
    pa = persist + sz(4, STREAMS * hidden) + sz(4, rank) + sz(4, STREAMS) + sz(4, rank) + sz(4, STREAMS * hidden)
    pb = persist + (
        sz(4, conv_dim, max(dtaps - 1, 0) * conv_dim)
        + sz(4, hv * dv)
        + sz(4, hv)
        + sz(4, hv)
        + sz(4, hv * dv)
        + sz(4, hk * dk)
        + sz(4, hk * dk)
        + sz(4, 0, chunks * hk * MAX_VEC * MAX_VEC)
        + sz(4, hv)
        + sz(4, hv)
        + sz(4, hv * dv)
        + sz(4, hv * dv)
    )
    pc = persist + (
        sz(4, 2 * a_heads * a_hd)
        + sz(4, a_kv * a_hd)
        + sz(4, a_kv * a_hd)
        + sz(4, (idx_heads + 1) * idx_dim)
        + sz(4, a_heads * a_hd)
        + sz(4, idx_heads * idx_dim)
        + sz(4, 0, chunks * MAX_VEC * max_groups)
        + sz(4, budget_groups)
        + sz(4, a_heads * a_hd)
    )
    pd = persist + (
        sz(4, experts)
        + sz(4, shared_width)
        + sz(4, shared_width)
        + sz(4, experts)
        + sz(4, TOP_K)
        + sz(4, 0, chunks * LIST_INTS)
        + sz(4, 0, w_list_ints)
        + sz(4, shared_width)
        + sz(4, TOP_K * 2 * width)
        + sz(4, TOP_K * width)
    )
    pe = persist + (
        sz(4, STREAMS * hidden if ple_dim > 0 else 0)
        + sz(4, hidden if ple_dim > 0 else 0)
        + sz(4, STREAMS * hidden if ple_dim > 0 else 0)
    )
    arena = max(pa, pb, pc, pd, pe)

    wide_rope_floats = ((ratio - 1 + MAX_VEC) * 2 * rot_half + 1) if a_heads > 0 else 0
    priv = (
        n_ple * n_pos * ple_dim * 4
        + n_pos * STREAMS * hidden * 4
        + (n_pos * a_kv * 4 if a_heads > 0 else 0)
        + (chunks * 4 * 4 if (a_heads > 0 or ple_dim > 0) else 0)
        + chunks * wide_rope_floats * 4
    )
    aux_wide = n_pos * dflash2_taps * hidden * 4 if dflash2_taps > 0 else 0
    return arena, priv, aux_wide


def estimate_dflash2_bytes(dflash2_qf: F.Q4File, target_vocab: int) -> tuple[int, int]:
    """Compute exact `DFlash2::device_bytes()` and number of tap layers from a `.q4df` header."""
    kv = dflash2_qf.kv
    H = int(kv["dflash2.hidden_size"])
    L = int(kv["dflash2.num_layers"])
    nh = int(kv["dflash2.num_heads"])
    nkv = int(kv["dflash2.num_kv_heads"])
    D = int(kv["dflash2.head_dim"])
    inter = int(kv["dflash2.intermediate_size"])
    win = int(kv["dflash2.sliding_window"])
    B = int(kv["dflash2.block_size"])
    ck = int(kv["dflash2.conv_kernel_size"])
    cg = int(kv["dflash2.conv_group_size"])
    taps = list(kv["dflash2.target_layer_ids"])
    vocab = int(dflash2_qf.tensors["lm_head.weight"].dims[0]) if "lm_head.weight" in dflash2_qf.tensors else target_vocab

    weights_bytes = sum(int(e.data_bytes) for e in dflash2_qf.tensors.values())
    inv_freq_bytes = (D // 2) * 4
    kv_bytes = L * 2 * (win * nkv * D * 2)
    ng = H // cg
    conv_proj_rows = 2 * ck * ng
    q_dim = nh * D
    kv_dim = nkv * D
    max_cols = max(H, q_dim, inter)
    scratch_bytes = (
        4 * (B * H * 4)
        + B * conv_proj_rows * 4
        + B * (ck * ng) * 4
        + B * q_dim * 4
        + 2 * (B * kv_dim * 4)
        + B * q_dim * 4
        + B * nh * DFLASH2_ATTN_SPLITS * (D + 2) * 4
        + 3 * (B * inter * 4)
        + (B - 1) * vocab * 4
        + 2 * (B * max_cols * 4)
        + 2 * (B * 4)
        + (B - 1) * ARGMAX_MAX_BLOCKS * 2 * 4
        + 3 * ((B - 1) * 4)
        + 16
        + 2 * (DFLASH2_CTX_CHUNK * H * 4)
        + 2 * (DFLASH2_CTX_CHUNK * kv_dim * 4)
    )
    return weights_bytes + inv_freq_bytes + kv_bytes + scratch_bytes, len(taps)


@dataclass(frozen=True)
class LiteVramPlan:
    num_layers: int
    selected_layers: list[int]
    base_q4w_bytes: int
    per_layer_delta_bytes: int
    out_q4w_bytes: int
    base_device_weight_bytes: int
    out_device_weight_bytes: int
    device_small_bytes: int
    seq_state_bytes: int
    step_bytes: int
    wide_step_bytes: int
    wide_step_requested_bytes: int
    dflash2_bytes: int
    engine_device_bytes: int
    engine_device_requested_wb_bytes: int
    vram_limit_bytes: int
    cuda_context_bytes: int
    usable_after_ctx_bytes: int
    safety_margin_bytes: int
    reserve_bytes: int
    free_headroom_after_ctx_bytes: int
    max_q4w_bytes: int
    n_ctx: int
    wide_block: int
    effective_wide_block: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["num_i8_down_layers"] = len(self.selected_layers)
        d["out_q4w_mib"] = round(self.out_q4w_bytes / MIB, 3)
        d["out_q4w_gib"] = round(self.out_q4w_bytes / GIB, 4)
        d["engine_device_mib"] = round(self.engine_device_bytes / MIB, 3)
        d["engine_device_requested_wb_mib"] = round(self.engine_device_requested_wb_bytes / MIB, 3)
        d["engine_plus_ctx_mib"] = round((self.engine_device_bytes + self.cuda_context_bytes) / MIB, 3)
        d["engine_plus_ctx_requested_wb_mib"] = round(
            (self.engine_device_requested_wb_bytes + self.cuda_context_bytes) / MIB, 3
        )
        d["engine_device_gib"] = round(self.engine_device_bytes / GIB, 4)
        d["usable_after_ctx_mib"] = round(self.usable_after_ctx_bytes / MIB, 3)
        d["free_headroom_after_ctx_mib"] = round(self.free_headroom_after_ctx_bytes / MIB, 3)
        return d


def plan_lite_budget(
    base_qf: F.Q4File,
    w8_qf: F.Q4File,
    *,
    vram_mib: float = DEFAULT_VRAM_MIB,
    cuda_context_mib: float = DEFAULT_CUDA_CONTEXT_MIB,
    safety_margin_mib: float = DEFAULT_SAFETY_MARGIN_MIB,
    reserve_mib: float = 0.0,
    max_q4w_gib: float = 18.25,
    n_ctx: int = 16384,
    wide_block: int = 512,
    auto_downsize_wide: bool = True,
    cache_f32: bool = False,
    dflash2_qf: F.Q4File | None = None,
    dflash2_mib: float = 401.59,
    ranking: list[int] | None = None,
    num_i8_layers: int | None = None,
    force_layers: bool = False,
) -> LiteVramPlan:
    """Compute exact GPU VRAM breakdown and select the optimal `K` `down_proj` layers to upgrade to `i8t`."""
    if base_qf.kind != F.KIND_WEIGHTS or w8_qf.kind != F.KIND_WEIGHTS:
        raise ValueError("both --gptq-w4 and --w8 must be .q4w weights files")
    if list(base_qf.tensors) != list(w8_qf.tensors):
        raise ValueError("--gptq-w4 and --w8 do not contain identical tensor lists in the same order")

    kv = base_qf.kv
    num_layers = int(kv["num_layers"])
    hidden = int(kv["hidden_size"])
    rank = int(kv["hc.lowrank"])
    vocab = int(kv["vocab_size"])
    experts = int(kv["moe.num_experts"])
    width = int(kv["moe.intermediate_size"])
    shared_width = int(kv["moe.shared_intermediate_size"])
    layer_types = [int(x) for x in kv["layer_types"]]
    n_delta = sum(1 for t in layer_types if t == 0)
    n_attn = sum(1 for t in layer_types if t == 1)

    hk = int(kv["deltanet.num_key_heads"])
    hv = int(kv["deltanet.num_value_heads"])
    dk = int(kv["deltanet.key_head_dim"])
    dv = int(kv["deltanet.value_head_dim"])
    dtaps = int(kv["deltanet.conv_kernel"])

    a_heads = int(kv["attn.num_heads"])
    a_kv = int(kv["attn.num_kv_heads"])
    a_hd = int(kv["attn.head_dim"])
    rot_half = int(kv["rope.rotary_dim"]) // 2
    idx_heads = int(kv["indexer.num_heads"])
    idx_dim = int(kv["indexer.head_dim"])
    ratio = int(kv["indexer.compress_ratio"])
    budget_groups = int(kv["indexer.budget"]) // ratio if ratio > 0 else 0
    max_tokens = ((n_ctx + ratio - 1) // ratio * ratio) if (n_attn > 0 and ratio > 0) else n_ctx

    ple_layers = [int(x) for x in kv.get("ple.layers", [])]
    n_ple = len(ple_layers)
    ple_dim = int(kv.get("ple.embed_dim", 0)) if n_ple > 0 else 0
    ple_taps = int(kv.get("ple.conv_kernel", 0)) if n_ple > 0 else 0
    ple_dil = int(kv.get("ple.conv_dilation", 0)) if n_ple > 0 else 0

    # 1. Separate GPU matrix tensors (`copy_tensor`: 2D/3D i4t/i8t/f16) from 1D/conv small float32 tensors.
    base_dev_weights = 0
    small_floats = 0
    for name, e in base_qf.tensors.items():
        if name.startswith("mtp."):
            continue
        if len(e.dims) >= 2 and not name.endswith("conv1d.weight"):
            base_dev_weights += int(e.data_bytes)
        else:
            small_floats += max(1, int(e.n_values))
    ple_ring_rows = ((ple_taps - 1) * ple_dil + MAX_VEC) if n_ple > 0 else 0
    device_small_bytes = (
        small_floats * 4
        + n_ple * MAX_VEC * ple_dim * 4
        + n_ple * ple_ring_rows * (STREAMS * hidden) * 4
    )

    # 2. DFlash2 draft model + AuxTap device buffers.
    if dflash2_qf is not None:
        dflash2_bytes, dflash2_taps = estimate_dflash2_bytes(dflash2_qf, vocab)
    elif dflash2_mib > 0:
        dflash2_bytes = int(round(dflash2_mib * MIB))
        dflash2_taps = 5 if num_layers >= 37 else 0
    else:
        dflash2_bytes = 0
        dflash2_taps = 0

    # 3. SeqState (`ctx = n_ctx`).
    conv_dim = 2 * hk * dk + hv * dv
    delta_state_bytes = (
        n_delta
        * 4
        * (
            hv * dk * dv
            + (dtaps - 1 + MAX_VEC) * conv_dim
            + MAX_VEC * hv
            + MAX_VEC * (hk * dk)
            + MAX_VEC * (hv * dv)
        )
        if n_delta > 0
        else 0
    )
    val_elem = 4 if cache_f32 else 2
    max_groups = max_tokens // ratio if (n_attn > 0 and ratio > 0) else 0
    attn_state_bytes = (
        n_attn
        * (
            max_tokens * (a_kv * a_hd * val_elem) * 2
            + max_groups * (idx_dim * val_elem)
            + (ratio - 1 + MAX_VEC) * (idx_dim * 4)
        )
        if n_attn > 0
        else 0
    )
    seq_state_bytes = delta_state_bytes + attn_state_bytes

    # 4. Step buffers (`keep_steps[8]` owner + private `h` across shared steps + `aux_step_dev`).
    attn_part_floats = a_heads * ATTN_CHUNKS * (a_hd + 4) if n_attn > 0 else 0
    per_pos_bytes = 4 * (
        3 * (STREAMS * hidden) + 1
        + 3 * rank + 2 * STREAMS + 1 + (STREAMS * hidden)
        + 4 * hidden + 1
        + 3 * (hv * dv) + 2 * hv + 1
        + 2 * experts + 1 + 4 * shared_width + 2 * TOP_K + 1
        + TOP_K * 4 * width + TOP_K
        + TOP_K * hidden + hidden + vocab
        + (
            2 * a_heads * a_hd + 2 * (a_kv * a_hd) + (idx_heads + 1) * idx_dim
            + a_heads * a_hd + idx_heads * idx_dim + max_groups + budget_groups
            + 2 * (a_heads * a_hd) + 1 + attn_part_floats + a_kv
            if n_attn > 0 else 0
        )
        + (ple_dim + 1 + 2 * (STREAMS * hidden) + hidden if n_ple > 0 else 0)
        + 2 * ARGMAX_MAX_BLOCKS + 3
    )
    on_top_bytes = 4 * (
        LIST_INTS
        + (4 if (n_attn > 0 or n_ple > 0) else 0)
        + (((ratio - 1 + MAX_VEC) * 2 * rot_half + 1) if n_attn > 0 else 0)
    )
    step_owner = MAX_VEC * per_pos_bytes + on_top_bytes
    shared_h_positions = 1 + 1 + MAX_VEC + sum(range(1, MAX_VEC + 1)) + 1
    aux_step_bytes = MAX_VEC * dflash2_taps * hidden * 4 if dflash2_taps > 0 else 0
    step_bytes = step_owner + shared_h_positions * (STREAMS * hidden * 4) + aux_step_bytes

    # 5. WideStep arena + private buffers + `aux_wide_dev` (including `q4g_model.cpp`'s `< 600 MiB` headroom
    # auto-downsize `512 -> 256 -> 128`).
    def _wide_total_for(wb_pos: int) -> int:
        wa, wp, wx = _wide_arena_bytes(
            n_pos=wb_pos,
            hidden=hidden,
            rank=rank,
            experts=experts,
            width=width,
            shared_width=shared_width,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            dtaps=dtaps,
            a_heads=a_heads if n_attn > 0 else 0,
            a_kv=a_kv if n_attn > 0 else 0,
            a_hd=a_hd if n_attn > 0 else 0,
            rot_half=rot_half if n_attn > 0 else 0,
            idx_heads=idx_heads if n_attn > 0 else 0,
            idx_dim=idx_dim if n_attn > 0 else 0,
            ratio=ratio if n_attn > 0 else 1,
            budget_groups=budget_groups if n_attn > 0 else 0,
            max_tokens=max_tokens,
            n_ple=n_ple,
            ple_dim=ple_dim,
            dflash2_taps=dflash2_taps,
        )
        return wa + wp + wx

    wide_step_requested_bytes = _wide_total_for(wide_block)

    # 6. Exact per-layer `experts.down_proj` byte delta (`i4t` -> `i8t`).
    deltas = []
    eligible_layers: set[int] = set()
    for layer in range(num_layers):
        tname = f"layers.{layer}.mlp.experts.down_proj"
        ea = base_qf.tensors[tname]
        eb = w8_qf.tensors[tname]
        if ea.dims != eb.dims:
            raise ValueError(f"{tname}: shape mismatch {ea.dims} vs {eb.dims}")
        if eb.encoding != F.ENC_I8T:
            raise ValueError(f"{tname}: expected i8t in --w8, got {F.ENC_NAMES.get(eb.encoding, eb.encoding)}")
        if ea.encoding == F.ENC_I4T:
            deltas.append(int(eb.data_bytes) - int(ea.data_bytes))
            eligible_layers.add(layer)
        elif ea.encoding == F.ENC_I8T:
            deltas.append(0)
        else:
            raise ValueError(f"{tname}: unexpected encoding {F.ENC_NAMES.get(ea.encoding, ea.encoding)} in --gptq-w4")

    nonzero_deltas = [d for d in deltas if d > 0]
    if not nonzero_deltas:
        raise ValueError("--gptq-w4 already has all experts.down_proj tensors in i8t")
    if len(set(nonzero_deltas)) != 1:
        raise ValueError(f"inconsistent down_proj byte deltas across layers: {sorted(set(nonzero_deltas))}")
    per_layer_delta = nonzero_deltas[0]
    file_delta_per_layer = F.align_up(int(w8_qf.tensors["layers.0.mlp.experts.down_proj"].data_bytes), F.ALIGN) - F.align_up(
        int(base_qf.tensors["layers.0.mlp.experts.down_proj"].data_bytes), F.ALIGN
    )

    order = [l for l in (ranking if ranking is not None else default_down_ranking(num_layers)) if l in eligible_layers]

    vram_limit_bytes = int(round(vram_mib * MIB))
    cuda_context_bytes = int(round(cuda_context_mib * MIB))
    safety_margin_bytes = int(round(safety_margin_mib * MIB))
    reserve_bytes = int(round(reserve_mib * MIB))
    max_q4w_bytes = int(round(max_q4w_gib * GIB))
    usable_after_ctx_bytes = vram_limit_bytes - cuda_context_bytes
    engine_ceiling_bytes = usable_after_ctx_bytes - safety_margin_bytes - reserve_bytes

    non_wide_base_bytes = base_dev_weights + device_small_bytes + seq_state_bytes + step_bytes + dflash2_bytes

    def _effective_wb_for_k(k_cand: int) -> tuple[int, int]:
        wb_eff = wide_block
        wb_bytes = wide_step_requested_bytes
        if auto_downsize_wide and wb_eff > 256:
            rem_before_wide = usable_after_ctx_bytes - reserve_bytes - (non_wide_base_bytes + k_cand * per_layer_delta)
            # `q4g_model.cpp` (`prepare_wide_arena`) downsizes `512 -> 256` when remaining headroom after arena < 600 MiB.
            if rem_before_wide - wb_bytes < WIDE_DOWNSIZE_HEADROOM_BYTES:
                wb_eff = 256
                wb_bytes = _wide_total_for(256)
        return wb_eff, wb_bytes

    _, base_wide_bytes = _effective_wb_for_k(0)
    base_engine_bytes = non_wide_base_bytes + base_wide_bytes
    if base_engine_bytes > engine_ceiling_bytes and not force_layers:
        raise ValueError(
            f"base W4 model ({base_engine_bytes / MIB:.1f} MiB engine device alloc) exceeds "
            f"usable VRAM ceiling ({engine_ceiling_bytes / MIB:.1f} MiB; --vram-mib={vram_mib}, "
            f"--cuda-context-mib={cuda_context_mib}, --safety-margin-mib={safety_margin_mib}, "
            f"--reserve-mib={reserve_mib})"
        )

    max_k_file = (
        max(0, (max_q4w_bytes - int(base_qf.file_bytes)) // file_delta_per_layer)
        if file_delta_per_layer > 0
        else len(order)
    )
    max_k_vram = 0
    for k_cand in range(1, len(order) + 1):
        _, wb_b = _effective_wb_for_k(k_cand)
        if non_wide_base_bytes + k_cand * per_layer_delta + wb_b <= engine_ceiling_bytes:
            max_k_vram = k_cand
        else:
            break
    max_k_budget = min(len(order), int(max_k_vram), int(max_k_file))

    if num_i8_layers is not None:
        if num_i8_layers < 0 or num_i8_layers > len(order):
            raise ValueError(f"--num-i8-layers {num_i8_layers} out of range 0..{len(order)}")
        if num_i8_layers > max_k_budget and not force_layers:
            raise ValueError(
                f"requested --num-i8-layers={num_i8_layers} exceeds 20g budget max K={max_k_budget} "
                f"(max_k_vram={max_k_vram}, max_k_file={max_k_file}); pass --force-layers to override"
            )
        k = num_i8_layers
    else:
        k = max_k_budget

    selected = order[:k]
    effective_wide_block, wide_step_bytes = _effective_wb_for_k(k)
    out_q4w_bytes = int(base_qf.file_bytes) + k * file_delta_per_layer
    out_dev_weights = base_dev_weights + k * per_layer_delta
    engine_device_bytes = non_wide_base_bytes + k * per_layer_delta + wide_step_bytes
    engine_device_requested_wb_bytes = non_wide_base_bytes + k * per_layer_delta + wide_step_requested_bytes
    free_headroom_after_ctx = usable_after_ctx_bytes - reserve_bytes - engine_device_bytes

    return LiteVramPlan(
        num_layers=num_layers,
        selected_layers=selected,
        base_q4w_bytes=int(base_qf.file_bytes),
        per_layer_delta_bytes=per_layer_delta,
        out_q4w_bytes=out_q4w_bytes,
        base_device_weight_bytes=base_dev_weights,
        out_device_weight_bytes=out_dev_weights,
        device_small_bytes=device_small_bytes,
        seq_state_bytes=seq_state_bytes,
        step_bytes=step_bytes,
        wide_step_bytes=wide_step_bytes,
        wide_step_requested_bytes=wide_step_requested_bytes,
        dflash2_bytes=dflash2_bytes,
        engine_device_bytes=engine_device_bytes,
        engine_device_requested_wb_bytes=engine_device_requested_wb_bytes,
        vram_limit_bytes=vram_limit_bytes,
        cuda_context_bytes=cuda_context_bytes,
        usable_after_ctx_bytes=usable_after_ctx_bytes,
        safety_margin_bytes=safety_margin_bytes,
        reserve_bytes=reserve_bytes,
        free_headroom_after_ctx_bytes=free_headroom_after_ctx,
        max_q4w_bytes=max_q4w_bytes,
        n_ctx=n_ctx,
        wide_block=wide_block,
        effective_wide_block=effective_wide_block,
    )


def format_budget_table(plan: LiteVramPlan) -> str:
    """Render a concise human-readable MiB/GiB VRAM breakdown table for `plan`."""
    k = len(plan.selected_layers)
    wb_note = (
        f"wb={plan.effective_wide_block:3d} (auto-downsized from {plan.wide_block}; wb={plan.wide_block} is {plan.wide_step_requested_bytes / MIB:.2f} MiB)"
        if plan.effective_wide_block != plan.wide_block
        else f"wb={plan.effective_wide_block:3d}"
    )
    total_with_ctx = plan.engine_device_bytes + plan.cuda_context_bytes
    total_req_wb_with_ctx = plan.engine_device_requested_wb_bytes + plan.cuda_context_bytes
    lines = [
        f"qwen4-lite 20g VRAM plan (ctx={plan.n_ctx}, {wb_note}, K={k}/{plan.num_layers} i8t down_proj):",
        f"  VRAM ceiling                : {plan.vram_limit_bytes / MIB:9.2f} MiB ({plan.vram_limit_bytes / GIB:.3f} GiB)",
        f"  - CUDA driver/graph context : {plan.cuda_context_bytes / MIB:9.2f} MiB",
        f"  = Usable VRAM after context : {plan.usable_after_ctx_bytes / MIB:9.2f} MiB ({plan.usable_after_ctx_bytes / GIB:.3f} GiB)",
        f"  - Co-resident reserve       : {plan.reserve_bytes / MIB:9.2f} MiB",
        f"  - Base W4 GPU matrices      : {plan.base_device_weight_bytes / MIB:9.2f} MiB (.q4w file {plan.base_q4w_bytes / MIB:.2f} MiB = {plan.base_q4w_bytes / GIB:.3f} GiB)",
        f"  + {k:2d}x i8t experts.down_proj : {(k * plan.per_layer_delta_bytes) / MIB:9.2f} MiB (+{plan.per_layer_delta_bytes / MIB:.2f} MiB/layer) -> layers {plan.selected_layers}",
        f"  = Lite .q4w GPU matrices    : {plan.out_device_weight_bytes / MIB:9.2f} MiB (.q4w file {plan.out_q4w_bytes / MIB:.2f} MiB = {plan.out_q4w_bytes / GIB:.3f} GiB, cap {plan.max_q4w_bytes / GIB:.2f} GiB)",
        f"  + Small f32 norms/PLE ring  : {plan.device_small_bytes / MIB:9.2f} MiB",
        f"  + SeqState (ctx={plan.n_ctx:5d})      : {plan.seq_state_bytes / MIB:9.2f} MiB",
        f"  + Step + AuxTap scratch     : {plan.step_bytes / MIB:9.2f} MiB",
        f"  + WideStep arena (wb={plan.effective_wide_block:3d})   : {plan.wide_step_bytes / MIB:9.2f} MiB",
        f"  + DFlash2 draft runtime     : {plan.dflash2_bytes / MIB:9.2f} MiB",
        f"  = Total engine cudaMalloc   : {plan.engine_device_bytes / MIB:9.2f} MiB ({plan.engine_device_bytes / GIB:.3f} GiB; wb={plan.wide_block}: {plan.engine_device_requested_wb_bytes / MIB:.2f} MiB)",
        f"  = Engine + CUDA ctx total   : {total_with_ctx / MIB:9.2f} MiB <= {plan.vram_limit_bytes / MIB:.2f} MiB (wb={plan.wide_block}: {total_req_wb_with_ctx / MIB:.2f} MiB)",
        f"  = Free headroom after ctx   : {plan.free_headroom_after_ctx_bytes / MIB:9.2f} MiB (required safety margin >= {plan.safety_margin_bytes / MIB:.2f} MiB)",
    ]
    return "\n".join(lines)


def _read_single_expert_matrix(qf: F.Q4File, name: str, expert_idx: int = 0) -> np.ndarray:
    """Read and dequantize ONE expert matrix `[rows, cols]` (`< 5 MB`) without loading the full 3D bank."""
    e = qf.tensors[name]
    layout = F.TILES[e.encoding]
    n_mat, rows, cols = F.mat_shape(e.dims)
    if not (0 <= expert_idx < n_mat):
        raise ValueError(f"{name}: expert {expert_idx} out of range 0..{n_mat - 1}")
    stride = int(e.params[1])
    nbytes = F.tile_matrix_bytes(layout, rows, cols)
    with open(qf.path, "rb") as f:
        f.seek(int(e.data_offset) + expert_idx * stride)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(f"{qf.path}: short read on {name} expert {expert_idx}")
    q, sc = F.unpack_tiles(layout, raw, rows, cols)
    return q.astype(np.float32) * np.repeat(sc.astype(np.float32), F.TILE_GROUP, axis=1)


def has_up_down_scale_mismatch(base_qf: F.Q4File, w8_qf: F.Q4File, probe_layer: int = 0) -> bool:
    """Detect whether `base_qf` applied `up -> down` channel scaling (`gptq-awq`) while `w8_qf` did not.

    Checks `quant.mode` metadata first and confirms numerically on expert 0 of `probe_layer` (`< 4 MB` read),
    so even files whose KV block lost `quant.mode` cannot silently suffer an uncancelled `s != 1` channel factor.
    """
    base_mode = base_qf.kv.get("quant.mode")
    w8_mode = w8_qf.kv.get("quant.mode")
    if base_mode == "gptq-awq" and w8_mode != "gptq-awq":
        return True
    if w8_mode == "gptq-awq" and base_mode != "gptq-awq":
        return True

    tname = f"layers.{probe_layer}.mlp.experts.gate_up_proj"
    if tname not in base_qf.tensors or tname not in w8_qf.tensors:
        return False
    gu_a = _read_single_expert_matrix(base_qf, tname, 0)
    gu_b = _read_single_expert_matrix(w8_qf, tname, 0)
    mi = gu_a.shape[0] // 2
    denom_gate = np.sum(gu_b[:mi] ** 2, axis=1)
    denom_up = np.sum(gu_b[mi:] ** 2, axis=1)
    valid_g = denom_gate > 1e-12
    valid_u = denom_up > 1e-12
    if not (valid_g.any() and valid_u.any()):
        return False
    s_gate = np.sum(gu_a[:mi][valid_g] * gu_b[:mi][valid_g], axis=1) / denom_gate[valid_g]
    s_up = np.sum(gu_a[mi:][valid_u] * gu_b[mi:][valid_u], axis=1) / denom_up[valid_u]
    gate_dev = float(np.max(np.abs(s_gate - 1.0)))
    up_dev = float(np.max(np.abs(s_up - 1.0)))
    # In an unscaled pair both gate and up sit within ~5% of 1.0; `up_down_scale` stretches `s_up` across [0.25, 4.0].
    return up_dev > max(0.18, 3.0 * gate_dev)


def _stream_repack_i8t_bank_to_i4t(
    w8_path: str,
    w8_entry: F.TensorEntry,
    out_file,
    out_offset: int,
    expected_i4t_bytes: int,
    i4t_params: list[int],
) -> int:
    """Stream a 3D `i8t` expert bank from `w8_path` one expert at a time, quantizing to `i4t` (`clip_ls`).

    Peak RAM is bounded to one expert matrix (`< 16 MB` on `Qwen4-35B-A3B`), safe on 8 GB hosts.
    Returns the new CRC-32 of the written `i4t` tensor data.
    """
    src_layout = F.TILES[F.ENC_I8T]
    dst_layout = F.TILES[F.ENC_I4T]
    spec = F.QuantSpec(method="clip_ls")
    n_mat, rows, cols = F.mat_shape(w8_entry.dims)
    src_stride = int(w8_entry.params[1])
    src_mat_bytes = F.tile_matrix_bytes(src_layout, rows, cols)

    crc = 0
    written = 0
    out_file.seek(out_offset)
    with open(w8_path, "rb") as sf:
        for m in range(n_mat):
            sf.seek(int(w8_entry.data_offset) + m * src_stride)
            raw = sf.read(src_mat_bytes)
            if len(raw) != src_mat_bytes:
                raise RuntimeError(f"{w8_entry.name}: short read at expert {m}")
            q8, sc8 = F.unpack_tiles(src_layout, raw, rows, cols)
            w_f32 = q8.astype(np.float32) * np.repeat(sc8.astype(np.float32), F.TILE_GROUP, axis=1)

            def read_codes(a: int, b: int, mat: np.ndarray = w_f32):
                s4, q4 = F.quantize_tiles(mat[a:b], dst_layout, spec)
                return q4, s4

            for piece in F.tile_record(dst_layout, rows, cols, i4t_params, read_codes, row_chunk=rows):
                if piece:
                    out_file.write(piece)
                    crc = zlib.crc32(piece, crc)
                    written += len(piece)
    if written != expected_i4t_bytes:
        raise RuntimeError(f"{w8_entry.name}: wrote {written} i4t bytes, expected {expected_i4t_bytes}")
    return crc & 0xFFFFFFFF


def build_lite_q4w(
    gptq_w4_path: str,
    w8_path: str,
    out_path: str,
    selected_layers: list[int],
    *,
    pair_of: str | None = None,
    act_w4_path: str | None = None,
    scale_fix: str = "auto",
) -> dict:
    """Splice `selected_layers`'s `experts.down_proj` at `i8t` from `w8_path` into `gptq_w4_path`.

    `scale_fix`:
      - `"auto"` (default): detects `gptq-awq` (`up_down_scale`) mismatch between `gptq_w4_path` and `w8_path`.
        When mismatched, pairs `w8`'s unscaled `i8t` `down_proj` in each upgraded layer with an unscaled `i4t`
        `gate_up_proj` (byte-copied from `act_w4_path` if supplied, else repacked expert-by-expert from `w8_path`).
      - `"none"`: raw `q4splice` of `down_proj` only (refused if `scale_mismatch` is detected unless forced).
    Preserves `pair_id` with `pair_of` (default: `gptq_w4_path`'s `pair_id`).
    """
    t0 = time.time()
    A = F.Q4File(gptq_w4_path)
    B = F.Q4File(w8_path)
    if A.kind != F.KIND_WEIGHTS or B.kind != F.KIND_WEIGHTS:
        raise ValueError("both --gptq-w4 and --w8 must be weights (.q4w) files")
    if list(A.tensors) != list(B.tensors):
        raise ValueError("the two .q4w files do not hold the same tensors in the same order")

    act_qf: F.Q4File | None = None
    if act_w4_path is not None:
        act_qf = F.Q4File(act_w4_path)
        if act_qf.kind != F.KIND_WEIGHTS or list(act_qf.tensors) != list(A.tensors):
            raise ValueError("--act-w4 must be a .q4w file with the exact same tensor list as --gptq-w4")

    upgraded_set = set(int(l) for l in selected_layers)
    probe_layer = min(upgraded_set) if upgraded_set else 0
    mismatch = bool(upgraded_set) and has_up_down_scale_mismatch(A, B, probe_layer=probe_layer)

    if scale_fix == "none" and mismatch:
        raise ValueError(
            "refusing unsafe raw splice (--scale-fix=none): --gptq-w4 uses up_down_scale ('gptq-awq') while "
            "--w8 is unscaled; splicing down_proj alone corrupts channel scales. Use --scale-fix=auto."
        )

    gu_fix_mode = "none"
    if mismatch and scale_fix == "auto":
        if act_qf is not None:
            if has_up_down_scale_mismatch(act_qf, B, probe_layer=probe_layer):
                raise ValueError("--act-w4 also has an up_down_scale mismatch against --w8; pass an unscaled W4 file")
            gu_fix_mode = "act_w4_splice"
        else:
            gu_fix_mode = "w8_repack_i4t"

    pair = F.Q4File(pair_of).pair_id if pair_of else A.pair_id

    # Plan layout (entries, source paths, source offsets, or repack markers).
    plan: list[tuple[F.TensorEntry, str | None, int, F.TensorEntry | None]] = []
    for name, ea in A.tensors.items():
        m_dn = _DOWN_PROJ_RE.match(name)
        m_gu = _GATE_UP_PROJ_RE.match(name)
        if m_dn and int(m_dn.group(1)) in upgraded_set:
            eb = B.tensors[name]
            if eb.dims != ea.dims or eb.encoding != F.ENC_I8T:
                raise ValueError(f"{name}: invalid --w8 entry (dims={eb.dims}, enc={eb.encoding})")
            ne = F.TensorEntry(name, eb.encoding, eb.dims, list(eb.params), eb.data_bytes, 0, eb.crc32)
            plan.append((ne, B.path, eb.data_offset, None))
        elif m_gu and int(m_gu.group(1)) in upgraded_set and gu_fix_mode != "none":
            if gu_fix_mode == "act_w4_splice":
                assert act_qf is not None
                ec = act_qf.tensors[name]
                if ec.dims != ea.dims or ec.encoding != F.ENC_I4T:
                    raise ValueError(f"{name}: expected i4t in --act-w4, got {F.ENC_NAMES.get(ec.encoding, ec.encoding)}")
                ne = F.TensorEntry(name, ec.encoding, ec.dims, list(ec.params), ec.data_bytes, 0, ec.crc32)
                plan.append((ne, act_qf.path, ec.data_offset, None))
            else:
                eb = B.tensors[name]
                if eb.dims != ea.dims or eb.encoding != F.ENC_I8T:
                    raise ValueError(f"{name}: expected i8t in --w8 for gate_up_proj repack")
                i4_params, i4_bytes = F.encoding_params(F.ENC_I4T, ea.dims, F.TILE_GROUP)
                ne = F.TensorEntry(name, F.ENC_I4T, ea.dims, i4_params, i4_bytes, 0, 0)
                plan.append((ne, None, 0, eb))
        else:
            ne = F.TensorEntry(name, ea.encoding, ea.dims, list(ea.params), ea.data_bytes, 0, ea.crc32)
            plan.append((ne, A.path, ea.data_offset, None))

    entries = [p[0] for p in plan]
    data_offset, file_bytes = F.layout(len(A.kv_raw), entries)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    open_paths = {p[1] for p in plan if p[1] is not None}
    handles = {p: open(p, "rb") for p in open_paths}
    taken_dn = 0
    repacked_gu = 0
    spliced_gu = 0
    try:
        with open(out_path, "wb") as out:
            for e, src_path, src_off, repack_eb in plan:
                if src_path is not None:
                    sf = handles[src_path]
                    sf.seek(src_off)
                    out.seek(e.data_offset)
                    left, crc = int(e.data_bytes), 0
                    while left > 0:
                        buf = sf.read(min(CHUNK_BYTES, left))
                        if not buf:
                            raise RuntimeError(f"{e.name}: unexpected EOF in {src_path}")
                        out.write(buf)
                        crc = zlib.crc32(buf, crc)
                        left -= len(buf)
                    if (crc & 0xFFFFFFFF) != e.crc32:
                        raise RuntimeError(f"{e.name}: CRC mismatch while copying from {src_path}")
                    if src_path == B.path:
                        taken_dn += 1
                    elif act_qf is not None and src_path == act_qf.path:
                        spliced_gu += 1
                else:
                    assert repack_eb is not None
                    e.crc32 = _stream_repack_i8t_bank_to_i4t(
                        B.path, repack_eb, out, e.data_offset, int(e.data_bytes), list(e.params)
                    )
                    repacked_gu += 1

            out.truncate(file_bytes)
            out.seek(0)
            out.write(
                F.pack_header(
                    F.KIND_WEIGHTS,
                    pair,
                    len(A.kv_raw),
                    len(A.kv),
                    entries,
                    data_offset,
                    file_bytes,
                )
            )
            out.write(A.kv_raw)
            out.write(F.pack_table(entries))
    finally:
        for h in handles.values():
            h.close()

    elapsed = time.time() - t0
    return {
        "out": out_path,
        "file_bytes": file_bytes,
        "file_mib": round(file_bytes / MIB, 3),
        "file_gib": round(file_bytes / GIB, 4),
        "pair_id": f"{pair:#x}",
        "selected_layers": list(selected_layers),
        "upgraded_down_proj": taken_dn,
        "scale_mismatch_detected": mismatch,
        "gate_up_scale_fix": gu_fix_mode,
        "spliced_act_gate_up": spliced_gu,
        "repacked_w8_gate_up": repacked_gu,
        "seconds": round(elapsed, 2),
    }


def rank_down_proj_layers_kl(
    gptq_w4_path: str,
    w8_path: str,
    tables_path: str,
    tokens_file: str,
    *,
    ref_logits_path: str,
    library_path: str = "board/build-device/libq4gpu.so",
    act_w4_path: str | None = None,
    max_pos: int | None = None,
    candidate_layers: list[int] | None = None,
    eval_mode: str = "step",
    wide_block: int = 512,
    prefix_wide: int = 0,
    work_dir: str | None = None,
    eval_fn: Callable[[str, str, np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Rank `experts.down_proj` layers one-at-a-time by `KL(P_bf16 || P_cand)` drop on general-domain tokens.

    Enforces Rule 3 on `tokens_file` and `ref_logits_path`. Writes at most ONE temporary `.q4w` trial file at
    a time (`work_dir`), deleting each trial immediately after evaluation so disk space stays bounded.
    """
    import q4eval_kl as KL

    assert_general_domain_source("tokens_file", tokens_file)
    assert_general_domain_source("ref", ref_logits_path)

    tokens = load_tokens_any(tokens_file, max_pos=max_pos)
    ref_logits = np.load(ref_logits_path, mmap_mode="r")
    n_tok = min(len(tokens), len(ref_logits))
    tokens = tokens[:n_tok]
    ref_logits = ref_logits[:n_tok]

    base_qf = F.Q4File(gptq_w4_path)
    num_layers = int(base_qf.kv["num_layers"])
    layers_to_test = (
        list(range(num_layers)) if candidate_layers is None else [int(l) for l in candidate_layers]
    )

    def _run_eval(w_path: str) -> dict:
        if eval_fn is not None:
            cand_logits = eval_fn(w_path, tables_path, tokens)
        else:
            cand_logits = KL.eval_q4_logits(
                library_path,
                w_path,
                tables_path,
                tokens,
                mode=eval_mode,
                wide_block=wide_block,
                prefix_wide=prefix_wide,
            )
        return KL.compute_kl_metrics(ref_logits, cand_logits[:n_tok], tokens=tokens)

    t0 = time.time()
    base_metrics = _run_eval(gptq_w4_path)
    base_kl = float(base_metrics["mean_kl"])
    print(
        f"[rank-kl] baseline ({os.path.basename(gptq_w4_path)}): positions={base_metrics['positions']} "
        f"mean_kl={base_kl:.6f} top1={100.0 * base_metrics['top1_agree']:.2f}% ppl={base_metrics['ppl_cand']}",
        flush=True,
    )

    layer_results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="q4lite_kl_", dir=work_dir) as tmpdir:
        # If `gptq-awq` mismatch requires `w8_repack_i4t` and no `--act-w4` exists, build one temporary
        # unscaled W4 helper for the tested layers once, or let `build_lite_q4w` repack just the 1 trial layer!
        # Notice `build_lite_q4w` with 1 selected layer repacks ONLY that 1 layer's `gate_up_proj`!
        trial_path = os.path.join(tmpdir, "trial_1layer.q4w")
        for layer in layers_to_test:
            tl = time.time()
            build_info = build_lite_q4w(
                gptq_w4_path,
                w8_path,
                trial_path,
                [layer],
                pair_of=tables_path,
                act_w4_path=act_w4_path,
            )
            try:
                m = _run_eval(trial_path)
            finally:
                if os.path.exists(trial_path):
                    os.remove(trial_path)
            mean_kl = float(m["mean_kl"])
            kl_drop = base_kl - mean_kl
            sec = time.time() - tl
            rec = {
                "layer": int(layer),
                "mean_kl": mean_kl,
                "kl_drop": kl_drop,
                "median_kl": float(m["median_kl"]),
                "p95_kl": float(m["p95_kl"]),
                "top1_agree": float(m["top1_agree"]),
                "ppl_cand": m["ppl_cand"],
                "gate_up_scale_fix": build_info["gate_up_scale_fix"],
                "seconds": round(sec, 2),
            }
            layer_results.append(rec)
            print(
                f"[rank-kl] layer {layer:2d}: mean_kl={mean_kl:.6f} (kl_drop={kl_drop:+.6f}) "
                f"top1={100.0 * rec['top1_agree']:.2f}% ({sec:.1f}s)",
                flush=True,
            )

    ranked = sorted(layer_results, key=lambda r: (-r["kl_drop"], r["mean_kl"], r["layer"]))
    ranking = [int(r["layer"]) for r in ranked]
    for fallback_l in default_down_ranking(num_layers):
        if fallback_l not in ranking:
            ranking.append(fallback_l)

    return {
        "calibration": "general-domain-kl",
        "tokens_file": os.path.basename(tokens_file),
        "ref": os.path.basename(ref_logits_path),
        "positions": int(base_metrics["positions"]),
        "baseline": base_metrics,
        "ranking": ranking,
        "layers": ranked,
        "total_seconds": round(time.time() - t0, 2),
    }


def _parse_layer_spec(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        if sep:
            for v in range(int(lo), int(hi) + 1):
                if v not in out:
                    out.append(v)
        else:
            v = int(lo)
            if v not in out:
                out.append(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gptq-w4", required=True, help="base 4-bit .q4w (e.g. tiles-v1-general5050-gptq.q4w)")
    ap.add_argument("--w8", required=True, help="8-bit expert .q4w (e.g. tiles-v1-general5050-all-i8t.q4w)")
    ap.add_argument(
        "--act-w4",
        default=None,
        help="optional unscaled general5050 4-bit .q4w (e.g. tiles-v1-general5050-act.q4w) for instant byte-splice scale matching",
    )
    ap.add_argument("--pair-of", default=None, help="optional .q4t to take pair_id from (default: --gptq-w4 pair_id)")
    ap.add_argument("--out", default=None, help="output lite .q4w path (e.g. tiles-v1-lite-20g.q4w)")
    ap.add_argument("--plan-only", action="store_true", help="print exact MiB VRAM budget plan and exit without writing --out")

    # 20g MIG VRAM budget parameters (H100 80GB `2g.20gb` / `1g.20gb` physical total = 20,096 MiB = 19.625 GiB)
    ap.add_argument(
        "--vram-mib",
        type=float,
        default=DEFAULT_VRAM_MIB,
        help=f"physical H100 20g MIG slice VRAM ceiling in MiB (default: {DEFAULT_VRAM_MIB:.0f})",
    )
    ap.add_argument(
        "--cuda-context-mib",
        type=float,
        default=DEFAULT_CUDA_CONTEXT_MIB,
        help=f"CUDA context overhead in MiB (default: {DEFAULT_CUDA_CONTEXT_MIB:.0f} -> 19650 MiB usable)",
    )
    ap.add_argument(
        "--safety-margin-mib",
        type=float,
        default=DEFAULT_SAFETY_MARGIN_MIB,
        help=f"allocator/graph safety margin in MiB (default: {DEFAULT_SAFETY_MARGIN_MIB:.0f})",
    )
    ap.add_argument("--reserve-mib", type=float, default=0.0, help="extra MiB reserved for co-resident workloads (default: 0)")
    ap.add_argument("--max-q4w-gib", type=float, default=18.25, help="hard ceiling on output .q4w file size in GiB (default: 18.25)")
    ap.add_argument("--ctx", type=int, default=16384, help="target sequence context length for SeqState budget (default: 16384)")
    ap.add_argument("--wide-block", type=int, default=512, help="WideStep prompt_block positions (default: 512)")
    ap.add_argument("--dflash2-file", default=None, help="optional .q4df file to measure exact DFlash2 VRAM")
    ap.add_argument("--dflash2-mib", type=float, default=401.59, help="DFlash2 VRAM in MiB when --dflash2-file is omitted (0 disables)")
    ap.add_argument("--num-i8-layers", type=int, default=None, help="explicit count K of i8t down_proj layers (checked against budget)")
    ap.add_argument("--layers", default=None, help="explicit comma/range list of down_proj layers (e.g. 39,38,37,0)")
    ap.add_argument("--force-layers", action="store_true", help="allow --num-i8-layers / --layers above the computed VRAM budget")
    ap.add_argument("--scale-fix", default="auto", choices=("auto", "none"), help="gptq-awq up/down scale matching mode (default: auto)")
    ap.add_argument("--kl-ranking", default=None, help="general-domain KL ranking JSON (from --rank-kl)")
    ap.add_argument("--report-json", default=None, help="optional path to write JSON build/budget report")

    # --rank-kl mode (general-domain one-layer-at-a-time KL ranker via q4eval_kl.py)
    ap.add_argument("--rank-kl", default=None, help="run general-domain per-layer down_proj KL ranking and save JSON here")
    ap.add_argument("--tokens-file", default=None, help="general-domain calibration tokens (.npy or .txt) for --rank-kl")
    ap.add_argument("--max-pos", type=int, default=None, help="optional max token positions for --rank-kl")
    ap.add_argument("--ref", default=None, help="cached BF16 reference logits (.npy) for --rank-kl")
    ap.add_argument("--src", default=None, help="official BF16 safetensors dir (computes --ref if --ref file does not exist)")
    ap.add_argument("--tables", default=None, help="row-table .q4t path (required for --rank-kl)")
    ap.add_argument("--library", default="board/build-device/libq4gpu.so", help="libq4gpu.so / libq4.so for --rank-kl")
    ap.add_argument("--eval-mode", default="step", choices=("step", "wide"), help="q4eval_kl evaluation mode (default: step)")
    ap.add_argument("--prefix-wide", type=int, default=0, help="prefix tokens evaluated via eval_more in wide mode")
    ap.add_argument("--candidate-layers", default=None, help="optional subset of layers to test in --rank-kl (e.g. 0-3,32-39)")
    ap.add_argument("--work-dir", default=None, help="temporary directory for --rank-kl single-layer .q4w trials")
    args = ap.parse_args(argv)

    base_qf = F.Q4File(args.gptq_w4)
    w8_qf = F.Q4File(args.w8)
    dflash2_qf = F.Q4File(args.dflash2_file) if args.dflash2_file else None
    num_layers = int(base_qf.kv["num_layers"])

    # Auto-detect sibling `tiles-v1-general5050-act.q4w` when `--act-w4` is omitted and sibling exists on disk.
    act_w4_path = args.act_w4
    if act_w4_path is None and args.gptq_w4.endswith("-gptq.q4w"):
        sibling = args.gptq_w4[: -len("-gptq.q4w")] + "-act.q4w"
        if os.path.isfile(sibling):
            act_w4_path = sibling

    kl_report = None
    ranking: list[int] | None = None
    if args.rank_kl:
        if not args.tokens_file or not args.tables:
            ap.error("--rank-kl requires --tokens-file and --tables (plus --ref or --src)")
        assert_general_domain_source("tokens_file", args.tokens_file)
        ref_path = args.ref
        if ref_path is None:
            ap.error("--rank-kl requires --ref (path to existing or to-be-cached BF16 reference logits .npy)")
        assert_general_domain_source("ref", ref_path)
        if not os.path.isfile(ref_path):
            if not args.src:
                ap.error(f"--ref {ref_path!r} does not exist; pass --src <official_bf16_dir> to compute and save it")
            import q4eval_kl as KL
            toks = load_tokens_any(args.tokens_file, max_pos=args.max_pos)
            logits = KL.stream_logits(args.src, None, toks, device="auto", dtype_name="bf16")
            os.makedirs(os.path.dirname(os.path.abspath(ref_path)), exist_ok=True)
            np.save(ref_path, logits.astype(np.float16))
            print(f"[rank-kl] saved BF16 reference logits {logits.shape} -> {ref_path}", flush=True)

        cand_layers = _parse_layer_spec(args.candidate_layers) if args.candidate_layers else None
        kl_report = rank_down_proj_layers_kl(
            args.gptq_w4,
            args.w8,
            args.tables,
            args.tokens_file,
            ref_logits_path=ref_path,
            library_path=args.library,
            act_w4_path=act_w4_path,
            max_pos=args.max_pos,
            candidate_layers=cand_layers,
            eval_mode=args.eval_mode,
            wide_block=args.wide_block,
            prefix_wide=args.prefix_wide,
            work_dir=args.work_dir,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.rank_kl)), exist_ok=True)
        with open(args.rank_kl, "w", encoding="utf-8") as f:
            json.dump(kl_report, f, indent=2)
        print(f"[rank-kl] wrote ranking {kl_report['ranking'][:10]}... -> {args.rank_kl}", flush=True)
        ranking = kl_report["ranking"]
    elif args.kl_ranking:
        ranking = load_kl_ranking(args.kl_ranking, num_layers)

    explicit_layers: list[int] | None = None
    num_i8 = args.num_i8_layers
    if args.layers:
        explicit_layers = _parse_layer_spec(args.layers)
        ranking = explicit_layers + [l for l in default_down_ranking(num_layers) if l not in explicit_layers]
        num_i8 = len(explicit_layers)

    plan = plan_lite_budget(
        base_qf,
        w8_qf,
        vram_mib=args.vram_mib,
        cuda_context_mib=args.cuda_context_mib,
        safety_margin_mib=args.safety_margin_mib,
        reserve_mib=args.reserve_mib,
        max_q4w_gib=args.max_q4w_gib,
        n_ctx=args.ctx,
        wide_block=args.wide_block,
        dflash2_qf=dflash2_qf,
        dflash2_mib=args.dflash2_mib,
        ranking=ranking,
        num_i8_layers=num_i8,
        force_layers=args.force_layers,
    )
    print(format_budget_table(plan), flush=True)

    build_res = None
    if not args.plan_only:
        if not args.out and not args.rank_kl:
            ap.error("provide --out <lite.q4w> (or --plan-only / --rank-kl)")
        if args.out:
            pair_of = args.pair_of or args.tables
            build_res = build_lite_q4w(
                args.gptq_w4,
                args.w8,
                args.out,
                plan.selected_layers,
                pair_of=pair_of,
                act_w4_path=act_w4_path,
                scale_fix=args.scale_fix,
            )
            print(
                f"[build-lite] {build_res['out']}: {build_res['file_mib']:.2f} MiB ({build_res['file_gib']:.3f} GiB), "
                f"{build_res['upgraded_down_proj']} i8t down_proj layers {build_res['selected_layers']}, "
                f"scale_fix={build_res['gate_up_scale_fix']}, pair_id={build_res['pair_id']} ({build_res['seconds']:.1f}s)",
                flush=True,
            )

    if args.report_json:
        report = {"plan": plan.to_dict(), "build": build_res, "kl_ranking": kl_report}
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
