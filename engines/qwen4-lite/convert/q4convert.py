"""Converter: official Qwen4-35B-A3B weights (text model) -> the two engine files (see q4format.py).

Two inputs give byte-identical files for the same weights:

  (a) `convert_state_dict(state_dict, config, ...)`: an in-memory state_dict (torch tensors or numpy arrays)
      of `Qwen4MoeForCausalLM` (names "model.layers...") or of the full model ("model.language_model.layers...").
  (b) `convert_safetensors_dir(directory, ...)`: a directory with the official `*.safetensors` shards and
      `config.json`. Tensors are read through memory maps in row chunks, one tensor at a time, so the peak memory
      does not depend on the size of the checkpoint. A matrix in `i8r` or `i4g` is held quantized until its record
      is complete (the lm_head: about 0.5 GB); a matrix in a tile encoding is written chunk by chunk.

Checkpoint layouts that are understood (both exist in the official code):
  * the n-gram table as shards `...ngram_embedding.shard_<i>.weight`, joined along the rows in numeric order of
    <i> (the official loader does `Concatenate(dim=0)` over the keys in natural order; the official saver does
    `torch.chunk(table, split_ngram_parts)`), or as one tensor `...ngram_embedding.weight`;
  * the expert banks as two tensors per layer, `mlp.experts.gate_up_proj` [experts, 2 * width, hidden] and
    `mlp.experts.down_proj` [experts, hidden, width] (the published checkpoint), or as one tensor per expert,
    `mlp.experts.<e>.gate_proj.weight`, `.up_proj.weight`, `.down_proj.weight` (what `save_pretrained` of the
    official code writes; gate_up_proj[e] is gate_proj over up_proj);
  * convolution kernels as [channels, 1, kernel];
  * names with the prefix `model.language_model.` (full model) or `model.` (text model);
  * a Linear weight that is already quantized to 4 bits in the compressed-tensors "pack-quantized" form
    (`<name>.weight_packed`, `<name>.weight_scale`, `<name>.weight_shape`: see `PackedRef`), as the checkpoint
    ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound has it. Its codes and scales are exactly an `i4t` matrix and are
    written unchanged (no new rounding). A policy that asks for another encoding of such a tensor is refused.

Overlay: a second checkpoint whose tensors replace those of the first one by engine name, for example the 4-bit
experts of the AutoRound checkpoint on top of the official bfloat16 files (`--overlay <dir> --overlay-match
'mlp[.]experts[.]'`). The configuration always comes from the first checkpoint.

The model's own draft module (multi-token prediction, `mtp.*`): `mtp` = "auto" (the default) converts it when the
configuration declares one (`mtp_num_hidden_layers` / `num_mtp_layers` >= 1), "include" requires it, "skip" leaves
it out. Its tensors keep their official names (`mtp.fc_embedding.weight`, `mtp.layers.0.self_attn.q_proj.weight`,
..) and follow the main model's tensors in the weights file; the policy rules that match the equivalent main-model
tensors give their encodings (the layer is a sparse-attention layer; the two input matrices `mtp.fc_*` are the
group `mtp_fc`). `mtp` = "only" writes the draft module alone into one weights file (`<name>.mtp.q4w`, no row-table
file): `convert_mtp_only` / `--mtp-only`. It reads only the shard files that hold `mtp.*` (`mtp_shard_files`).
The tensors of the vision tower (`model.visual.*`) are not converted; the report lists them as skipped.

Command line:
    python q4convert.py --src <dir with safetensors + config.json> --out-weights m.q4w --out-tables m.q4t
                        [--policy <built-in name or policy.json>] [--overlay <dir>] [--overlay-match <regex>]
                        [--mtp auto|include|skip]
    python q4convert.py --src <dir> --mtp-only m.mtp.q4w [--policy ...]     (the draft module alone)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4format as F  # noqa: E402
import q4policy as P  # noqa: E402

CHUNK_VALUES = 1 << 23          # values per processing chunk (bounds the memory of the converter)

LAYER_LINEAR, LAYER_SPARSE = 0, 1


# ----------------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------------

def normalize_config(config) -> dict:
    """Turn the official configuration (object with to_dict(), dict, or dict with "text_config") into the
    engine's hyper-parameters. Defaults are those of `Qwen4MoeTextConfig`."""
    d = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    if "text_config" in d and isinstance(d["text_config"], dict):
        d = d["text_config"]
    g = d.get
    c = {}
    c["vocab_size"] = int(g("vocab_size", 248320))
    c["hidden_size"] = int(g("hidden_size", 2048))
    c["num_layers"] = int(g("num_hidden_layers", 40))
    c["num_heads"] = int(g("num_attention_heads", 16))
    c["num_kv_heads"] = int(g("num_key_value_heads", 2))
    c["head_dim"] = int(g("head_dim") or (c["hidden_size"] // c["num_heads"]))
    c["lin_conv_kernel"] = int(g("linear_conv_kernel_dim", 4))
    c["lin_key_head_dim"] = int(g("linear_key_head_dim", 128))
    c["lin_value_head_dim"] = int(g("linear_value_head_dim", 128))
    c["lin_num_key_heads"] = int(g("linear_num_key_heads", 16))
    c["lin_num_value_heads"] = int(g("linear_num_value_heads", 32))
    c["moe_intermediate"] = int(g("moe_intermediate_size", 512))
    c["shared_intermediate"] = int(g("shared_expert_intermediate_size", 512))
    c["num_experts"] = int(g("num_experts", 512))
    c["top_k"] = int(g("num_experts_per_tok", 10))
    c["norm_topk_prob"] = int(bool(g("norm_topk_prob", True)))
    c["hc_count"] = int(g("hc_count", 4))
    c["hc_lowrank"] = int(g("hc_lowrank", 320))
    c["ple_layers"] = sorted({int(i) - 1 for i in (g("ple_layer_ids") or [])})      # one-based -> layer index
    c["ple_embed_dim"] = int(g("ple_embed_dim") or c["hidden_size"])
    c["ple_conv_kernel"] = int(g("ple_conv_kernel_size", 4))
    c["ngram_size"] = int(g("ngram_size", 3))
    c["heads_per_ngram"] = int(g("heads_per_ngram", 8))
    c["split_ngram_parts"] = int(g("split_ngram_parts", 512))
    c["idx_heads"] = int(g("indexer_n_heads", 4))
    c["idx_kv_heads"] = int(g("indexer_kv_heads", 1))
    c["idx_head_dim"] = int(g("indexer_head_dim", 256))
    c["idx_budget"] = int(g("indexer_budget", 2048))
    c["idx_ratio"] = int(g("indexer_compress_ratio", 4))
    c["rms_norm_eps"] = float(g("rms_norm_eps", 1e-6))

    hidden_act = g("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(f"hidden_act {hidden_act!r} is not supported (the engine implements silu)")
    gate = g("output_gate_type") or hidden_act
    if gate not in ("silu", "sigmoid"):
        raise ValueError(f"output_gate_type {gate!r} is not supported")
    c["lin_output_gate"] = 1 if gate == "sigmoid" else 0

    layer_types = g("layer_types")
    if layer_types is None:
        interval = int(g("full_attention_interval", 4))
        layer_types = ["linear_attention" if (i + 1) % interval else "indexed_attention" for i in range(c["num_layers"])]
    codes = []
    for t in layer_types:
        if t == "linear_attention":
            codes.append(LAYER_LINEAR)
        elif t in ("indexed_attention", "full_attention"):   # the real checkpoint says "full_attention"
            codes.append(LAYER_SPARSE)
        else:
            raise ValueError(f"unsupported layer type {t!r}")
    if len(codes) != c["num_layers"]:
        raise ValueError("layer_types does not have one entry per layer")
    c["layer_types"] = codes

    rope = g("rope_parameters")
    if not isinstance(rope, dict) or "rope_theta" not in rope:
        raise ValueError("the configuration has no rope_parameters.rope_theta")
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"rope_type {rope.get('rope_type')!r} is not supported")
    c["rope_theta"] = float(rope["rope_theta"])
    c["rotary_dim"] = int(c["head_dim"] * float(rope.get("partial_rotary_factor", 1.0)))

    eos = g("eos_token_id")
    eos = eos[0] if isinstance(eos, (list, tuple)) and eos else eos
    bos = g("bos_token_id")
    c["eos_token_id"] = -1 if eos is None else int(eos)
    c["bos_token_id"] = -1 if bos is None else int(bos)

    c.update(_mtp_config(d, c))

    # Checks that the official validate_architecture() also makes, plus what the engine assumes.
    if c["hc_count"] <= 1:
        raise ValueError("hc_count must be > 1")
    if c["idx_kv_heads"] != 1:
        raise ValueError("the sparse-attention indexer needs indexer_kv_heads = 1")
    if c["idx_budget"] % c["idx_ratio"] or c["idx_budget"] <= 0:
        raise ValueError("indexer_budget must be a positive multiple of indexer_compress_ratio")
    if c["rotary_dim"] % 2 or c["rotary_dim"] > c["head_dim"] or c["rotary_dim"] > c["idx_head_dim"]:
        raise ValueError("the rotary dimension must be even and fit the attention head and the indexer head")
    if c["num_heads"] % c["num_kv_heads"] or c["lin_num_value_heads"] % c["lin_num_key_heads"]:
        raise ValueError("the head counts must be multiples of the key head counts")
    if not 0 < c["top_k"] <= c["num_experts"]:
        raise ValueError("num_experts_per_tok must be in [1, num_experts]")
    if c["ple_layers"]:
        heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
        if heads <= 0 or c["ple_embed_dim"] % heads:
            raise ValueError("ple_embed_dim must be a multiple of the number of n-gram heads")
        if c["eos_token_id"] < 0:
            raise ValueError("eos_token_id must be set when n-gram embedding layers are on")
        for i in c["ple_layers"]:
            if not 0 <= i < c["num_layers"] or c["layer_types"][i] != LAYER_LINEAR:
                raise ValueError(f"n-gram embedding layer {i} must be a Gated DeltaNet layer")
    return c


def _mtp_config(d: dict, c: dict) -> dict:
    """The draft module (MTP) that the configuration declares: {"mtp_layers": n, "mtp_problem": text or None}.

    Official config.json (Qwen4-35B-A3B, text_config, lines 79-89): "mtp": {"hybrid": true, "layer_types":
    ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000},
    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false. transformers configuration_qwen4_moe.py
    167-182 names the count `num_mtp_layers` (from `mtp_num_hidden_layers`) and the layer types `mtp_layer_types`.
    The engine implements exactly that form; anything else is a problem that is raised only when the module is
    converted."""
    g = d.get
    sub = g("mtp") if isinstance(g("mtp"), dict) else {}
    n = g("num_mtp_layers")
    if n is None:
        n = g("mtp_num_hidden_layers")
    n = int(n or 0)
    problem = None
    if n:
        types = g("mtp_layer_types") or sub.get("layer_types") or ["indexed_attention"] * n
        theta = sub.get("rope_theta")
        if n != 1:
            problem = f"the draft module has {n} layers; the engine implements one"
        elif any(t not in ("indexed_attention", "full_attention") for t in types) or len(types) != n:
            problem = f"draft module layer types {types!r}: the engine implements one sparse-attention layer"
        elif g("mtp_use_dedicated_embeddings"):
            problem = "mtp_use_dedicated_embeddings is true: the engine shares the main token embedding"
        elif sub.get("mtp_use_hidden_state_from_layer") is not None:
            problem = "mtp.mtp_use_hidden_state_from_layer is set: the engine feeds the streams after the last layer"
        elif theta is not None and float(theta) != c["rope_theta"]:
            problem = f"mtp.rope_theta {theta} differs from the main model's {c['rope_theta']}"
    return {"mtp_layers": n, "mtp_problem": problem}


MTP_MODES = ("auto", "include", "skip", "only")


def mtp_included(c: dict, mode: str) -> bool:
    """Whether a conversion with this `mtp` mode converts the draft module (raises when it must but cannot)."""
    if mode not in MTP_MODES:
        raise ValueError(f"mtp must be one of {MTP_MODES}, not {mode!r}")
    if mode == "skip":
        return False
    if not c["mtp_layers"]:
        if mode == "auto":
            return False
        raise ValueError("the configuration declares no draft module (mtp_num_hidden_layers / num_mtp_layers)")
    if c["mtp_problem"]:
        raise ValueError(c["mtp_problem"] + " (convert with mtp='skip' to leave the draft module out)")
    return True


def rope_inv_freq(theta: float, rotary_dim: int) -> np.ndarray:
    """The inverse frequencies of the rotary embedding, as the official code computes them (float32).

    With torch installed this is the official expression itself; the numpy fallback can differ from it in the last
    bit of some values. The engine reads the values from the file and never recomputes them.
    """
    try:
        import torch
        inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        return inv.numpy().astype(np.float32)
    except ImportError:
        e = np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)
        return (np.float32(1.0) / np.power(np.float32(theta), e)).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------
# Which tensors the engine needs (canonical order = order in the files)
# ----------------------------------------------------------------------------------------------------------------

def _hc_tensors(prefix: str, c: dict, with_inject: bool) -> list:
    hh = c["hc_count"] * c["hidden_size"]
    out = [(prefix + "hc_norm.weight", (hh,)),
           (prefix + "input_mix_weight_down.weight", (c["hc_lowrank"], hh)),
           (prefix + "input_mix_weight_up.weight", (hh, c["hc_lowrank"]))]
    if with_inject:
        out.append((prefix + "block_inject_weight.weight", (c["hc_count"], hh)))
    return out


def _sparse_layer_tensors(p: str, c: dict) -> list:
    """The attention part of a sparse-attention layer (prefix `p`, for example "layers.3.")."""
    H, q, hd = c["hidden_size"], p + "self_attn.", c["head_dim"]
    return [(q + "q_proj.weight", (c["num_heads"] * hd * 2, H)), (q + "k_proj.weight", (c["num_kv_heads"] * hd, H)),
            (q + "v_proj.weight", (c["num_kv_heads"] * hd, H)), (q + "o_proj.weight", (H, c["num_heads"] * hd)),
            (q + "q_norm.weight", (hd,)), (q + "k_norm.weight", (hd,)),
            (q + "indexer.index_qk_proj.weight", ((c["idx_heads"] + c["idx_kv_heads"]) * c["idx_head_dim"], H)),
            (q + "indexer.q_layernorm.weight", (c["idx_head_dim"],)),
            (q + "indexer.k_layernorm.weight", (c["idx_head_dim"],))]


def _moe_tensors(p: str, c: dict) -> list:
    H, q = c["hidden_size"], p + "mlp."
    return [(q + "gate.weight", (c["num_experts"], H)),
            (q + "shared_expert_gate.weight", (1, H)),
            (q + "shared_expert.gate_proj.weight", (c["shared_intermediate"], H)),
            (q + "shared_expert.up_proj.weight", (c["shared_intermediate"], H)),
            (q + "shared_expert.down_proj.weight", (H, c["shared_intermediate"])),
            (q + "experts.gate_up_proj", (c["num_experts"], 2 * c["moe_intermediate"], H)),
            (q + "experts.down_proj", (c["num_experts"], H, c["moe_intermediate"]))]


def expected_mtp_tensors(c: dict) -> list:
    """The draft module (MTP), engine names = official names (official safetensors headers, shards 31-33 of 33:
    31 tensors). Its layer has the names and shapes of a sparse-attention layer of the main model (vLLM
    models/qwen4_exp/nvidia/mtp.py 374-398: `layers[...]` is a decoder layer of the indexed-attention type); its
    final mixer has no inject weight (headers: no `mtp.hyper_connection_mixer.block_inject_weight`)."""
    H, hh = c["hidden_size"], c["hc_count"] * c["hidden_size"]
    out = [("mtp.fc_embedding.weight", (H, H)), ("mtp.fc_hidden.weight", (H, H)),   # mtp.py 232-253
           ("mtp.pre_fc_norm_embedding.weight", (H,)), ("mtp.pre_fc_norm_hidden.weight", (hh,))]   # mtp.py 271-276
    for i in range(c["mtp_layers"]):
        p = f"mtp.layers.{i}."
        out += _hc_tensors(p + "attn_hyper_connection.", c, True) + _sparse_layer_tensors(p, c)
        out += _hc_tensors(p + "mlp_hyper_connection.", c, True) + _moe_tensors(p, c)
    out += _hc_tensors("mtp.hyper_connection_mixer.", c, False)                          # mtp.py 278-290
    return out


def expected_tensors(c: dict, mtp: bool = False) -> tuple[list, list, list]:
    """Return (weights, tables, buffers): lists of (engine name, dims). A dim of None means "any size".
    Convolution kernels are listed with their engine shape [channels, kernel] (the checkpoint has [channels, 1, kernel]).
    mtp: the draft module's tensors follow the LM head."""
    H, hc = c["hidden_size"], c["hc_count"]
    hh = hc * H
    weights, tables, buffers = [], [("embed_tokens.weight", (c["vocab_size"], H))], []
    key_dim = c["lin_num_key_heads"] * c["lin_key_head_dim"]
    val_dim = c["lin_num_value_heads"] * c["lin_value_head_dim"]
    conv_dim = 2 * key_dim + val_dim
    n_heads_ngram = (c["ngram_size"] - 1) * c["heads_per_ngram"]
    for i in range(c["num_layers"]):
        p = f"layers.{i}."
        if i in c["ple_layers"]:
            q = p + "ple."
            buffers += [(q + "ple_embedding.layer_multipliers", (c["ngram_size"],)),
                        (q + "ple_embedding.ngram_heads_vocab_sizes", (n_heads_ngram,)),
                        (q + "ple_embedding.ngram_heads_offsets", (n_heads_ngram,))]
            tables.append((q + "ple_embedding.ngram_embedding.weight", (None, c["ple_embed_dim"] // n_heads_ngram)))
            weights += [(q + "key_proj.weight", (hh, c["ple_embed_dim"])),
                        (q + "value_proj.weight", (H, c["ple_embed_dim"])),
                        (q + "norm_key.weight", (hh,)), (q + "norm_query.weight", (hh,)), (q + "norm_conv.weight", (hh,)),
                        (q + "conv1d.weight", (hh, c["ple_conv_kernel"]))]
        weights += _hc_tensors(p + "attn_hyper_connection.", c, True)
        if c["layer_types"][i] == LAYER_LINEAR:
            q = p + "linear_attn."
            weights += [(q + "in_proj_qkv.weight", (conv_dim, H)), (q + "in_proj_z.weight", (val_dim, H)),
                        (q + "in_proj_b.weight", (c["lin_num_value_heads"], H)),
                        (q + "in_proj_a.weight", (c["lin_num_value_heads"], H)),
                        (q + "conv1d.weight", (conv_dim, c["lin_conv_kernel"])),
                        (q + "A_log", (c["lin_num_value_heads"],)), (q + "dt_bias", (c["lin_num_value_heads"],)),
                        (q + "norm.weight", (c["lin_value_head_dim"],)),
                        (q + "out_proj.weight", (H, val_dim))]
        else:
            weights += _sparse_layer_tensors(p, c)
        weights += _hc_tensors(p + "mlp_hyper_connection.", c, True)
        weights += _moe_tensors(p, c)
    weights += _hc_tensors("hyper_connection_mixer.", c, False)
    weights.append(("lm_head.weight", (c["vocab_size"], H)))
    if mtp:
        weights += expected_mtp_tensors(c)
    return weights, tables, buffers


# ----------------------------------------------------------------------------------------------------------------
# Tensor references: where the values of one engine tensor come from
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CodeInfo:
    """How a checkpoint stores a tensor that is already quantized: integer codes lo .. hi of `bits` bits and one
    scale per (row, `group` columns)."""
    bits: int
    lo: int
    hi: int
    group: int


class TensorRef:
    """A tensor that can be read in slices along its first dimension, as float32.

    A tensor that the checkpoint holds as integer codes and scales has `quant` set (a CodeInfo). It hands out
    the codes and scales themselves with read_codes; it cannot be read as float32."""
    shape: tuple
    dtype: str
    quant = None            # a CodeInfo, or None for a tensor of floating-point values
    problem = None          # a text when the tensor cannot be read at all (a dtype that is not supported)

    def read(self, a: int, b: int) -> np.ndarray:
        raise NotImplementedError

    def read_int(self) -> np.ndarray:
        raise NotImplementedError

    def read_raw(self, a: int, b: int) -> np.ndarray:
        """Rows a .. b - 1 in the stored dtype (no conversion)."""
        raise NotImplementedError

    def read_codes(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Only with `quant`: (codes int8 [b - a, ...], scales float16 [b - a, ...]) along the first dimension."""
        raise NotImplementedError

    def __getitem__(self, s) -> np.ndarray:
        a, b, step = s.indices(self.shape[0])
        if step != 1:
            raise ValueError("only contiguous slices")
        return self.read(a, b)

    @property
    def n_values(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) if len(self.shape) else 1


class ArrayRef(TensorRef):
    """A tensor in memory (a torch tensor or a numpy array). `dtype` is the name that a safetensors file would
    give its type; floating-point values are kept as float32 (exact for 16-bit types)."""

    def __init__(self, array):
        if hasattr(array, "detach"):                  # a torch tensor
            import torch
            t = array.detach().cpu()
            if t.dtype.is_floating_point:
                self.dtype = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float64: "F64"}.get(t.dtype, "F32")
                array = t.to(torch.float32).numpy()
            else:
                array = t.numpy()
                self.dtype = "I32" if array.dtype == np.int32 else "I64"
        else:
            array = np.asarray(array)
            if array.dtype.kind == "f":
                self.dtype = {2: "F16", 8: "F64"}.get(array.dtype.itemsize, "F32")
            else:
                self.dtype = "I32" if array.dtype == np.int32 else "I64"
        self.array = array
        self.shape = tuple(array.shape)

    def read(self, a, b):
        return np.asarray(self.array[a:b], dtype=np.float32)

    def read_int(self):
        return np.asarray(self.array, dtype=np.int64)

    def read_raw(self, a, b):
        x = np.asarray(self.array[a:b])
        return x.astype(np.float16) if self.dtype == "F16" else x


_ST_DTYPES = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64,
              "I32": np.int32, "I8": np.int8}


class MmapRef(TensorRef):
    """A tensor inside a safetensors file, read through a memory map."""

    def __init__(self, path: str, dtype: str, shape, offset: int):
        self.path, self.dtype, self.shape, self.offset = path, dtype, tuple(int(s) for s in shape), int(offset)
        if dtype not in _ST_DTYPES:                    # an error only when the tensor is used (see build_plan)
            self.problem = f"{path}: dtype {dtype} is not supported"

    def _map(self):
        if self.problem:
            raise ValueError(self.problem)
        return np.memmap(self.path, dtype=np.dtype(_ST_DTYPES[self.dtype]).newbyteorder("<"), mode="r",
                         offset=self.offset, shape=self.shape)

    def read_raw(self, a, b):
        m = self._map()
        x = np.array(m[a:b]) if len(self.shape) else np.array(m)
        del m
        return x

    def read(self, a, b):
        x = self.read_raw(a, b)
        if self.dtype == "BF16":                       # bfloat16 = the upper 16 bits of a float32
            return (x.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return x.astype(np.float32)

    def read_int(self):
        if self.dtype not in ("I64", "I32"):
            raise ValueError(f"{self.path}: expected an integer tensor, found {self.dtype}")
        return np.array(self._map()).astype(np.int64)


class HeaderRef(TensorRef):
    """Only name, dtype and shape are known (planning without weights)."""

    def __init__(self, dtype: str, shape):
        self.dtype, self.shape = dtype, tuple(int(s) for s in shape)


class PackedRef(TensorRef):
    """A Linear weight [rows, cols] that a checkpoint holds as 4-bit codes in the compressed-tensors
    "pack-quantized" form (ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound). For the Linear `<name>` the checkpoint has

        <name>.weight_packed   I32 [rows, cols / 8]: 8 unsigned nibbles a word; nibble i (bits 4i .. 4i + 3) is
                               column 8 * word + i; code = nibble - 8, so a code is -8 .. 7
        <name>.weight_scale    F16 [rows, cols / group]: one scale per (row, group of columns)
        <name>.weight_shape    I64 [2] = [rows, cols]

    and no zero point (a `<name>.weight_zero_point` that is all zero is accepted). value = code * scale.
    The three parts are any TensorRefs; codes and scales are handed out as they are (read_codes)."""

    def __init__(self, name: str, packed: TensorRef, scale: TensorRef, shape: TensorRef = None,
                 zero_point: TensorRef = None):
        if packed.problem or scale.problem:
            raise ValueError(f"{name}: {packed.problem or scale.problem}")
        if packed.dtype != "I32" or len(packed.shape) != 2 or scale.dtype != "F16" or len(scale.shape) != 2 or \
                scale.shape[0] != packed.shape[0] or scale.shape[1] <= 0:
            raise ValueError(f"{name}: weight_packed must be I32 [rows, cols / 8] and weight_scale F16 [rows, groups]; "
                             f"found {packed.dtype} {list(packed.shape)} and {scale.dtype} {list(scale.shape)}")
        rows, cols = packed.shape[0], packed.shape[1] * 8
        if cols % scale.shape[1] != 0:
            raise ValueError(f"{name}: {cols} columns do not divide into {scale.shape[1]} scale groups")
        self.name, self.packed, self.scale, self.shape_ref, self.zero_point = name, packed, scale, shape, zero_point
        self.shape, self.dtype = (rows, cols), "I4"
        self.quant = CodeInfo(bits=4, lo=-8, hi=7, group=cols // scale.shape[1])
        self._checked = False

    def _check(self):
        """What needs the data: the stored shape and the zero point."""
        if self._checked:
            return
        if self.shape_ref is not None:
            stored = [int(v) for v in self.shape_ref.read_int().reshape(-1)]
            if stored != list(self.shape):
                raise ValueError(f"{self.name}: weight_shape says {stored}, the packed words hold {list(self.shape)}")
        if self.zero_point is not None and np.any(self.zero_point.read_raw(0, self.zero_point.shape[0])):
            raise ValueError(f"{self.name}: the zero point is not 0; such a tensor does not fit the engine's encodings")
        self._checked = True

    def read_codes(self, a, b):
        self._check()
        words = self.packed.read_raw(a, b).astype("<i4", copy=False).view(np.uint32)
        codes = np.empty(words.shape + (8,), np.int8)
        for i in range(8):
            codes[:, :, i] = ((words >> np.uint32(4 * i)) & np.uint32(15)).astype(np.int8) - 8
        scales = self.scale.read_raw(a, b).astype(np.float16, copy=False)
        if not np.isfinite(scales).all():
            raise ValueError(f"{self.name}: a scale is not finite")
        return codes.reshape(b - a, self.shape[1]), scales

    def read(self, a, b):
        raise ValueError(f"{self.name}: the checkpoint holds this tensor as 4-bit codes; they are stored unchanged "
                         f"(encoding i4t) and are not converted to another encoding")


class CodesRef(TensorRef):
    """A matrix [rows, cols] or a bank [n, rows, cols] given as integer codes and scales in memory: q int8 and
    scales float16 [..., rows, cols / group]; value = code * scale. For a caller that quantizes on its own:
    the codes are written unchanged, which only a tile encoding with these codes can do (see build_plan)."""

    def __init__(self, q, scales, bits: int, lo: int, hi: int):
        q, scales = np.asarray(q), np.asarray(scales)
        if q.dtype != np.int8 or scales.dtype != np.float16 or q.ndim not in (2, 3) or scales.ndim != q.ndim or \
                scales.shape[:-1] != q.shape[:-1] or scales.shape[-1] <= 0 or q.shape[-1] % scales.shape[-1] != 0:
            raise ValueError("CodesRef needs codes int8 [(n,) rows, cols] and scales float16 [(n,) rows, cols / group]")
        self.q, self.scales = q, scales
        self.shape, self.dtype = tuple(q.shape), f"I{bits}"
        self.quant = CodeInfo(bits=bits, lo=lo, hi=hi, group=q.shape[-1] // scales.shape[-1])

    def read_codes(self, a, b):
        return self.q[a:b], self.scales[a:b]

    def read(self, a, b):
        raise ValueError("this tensor is given as integer codes; they are stored unchanged and are not converted "
                         "to another encoding")


def _same_quant(parts, what: str):
    """The common `quant` of the parts of a joined tensor."""
    kinds = {p.quant for p in parts}
    if len(kinds) != 1:
        raise ValueError(f"{what}: some parts are stored as integer codes and others are not, or their code layouts differ")
    return kinds.pop()


def _first_problem(parts):
    return next((p.problem for p in parts if p.problem), None)


class ConcatRef(TensorRef):
    """Tensors concatenated along the first dimension (the shards of an n-gram table)."""

    def __init__(self, parts):
        self.parts = list(parts)
        if _same_quant(self.parts, "table shards") is not None:
            raise ValueError("a table in shards cannot be taken from integer codes")
        tail = self.parts[0].shape[1:]
        if any(p.shape[1:] != tail for p in self.parts):
            raise ValueError("shards with different row shapes")
        self.starts = np.cumsum([0] + [p.shape[0] for p in self.parts])
        self.shape = (int(self.starts[-1]),) + tuple(tail)
        self.dtype = self.parts[0].dtype
        self.problem = _first_problem(self.parts)

    def read(self, a, b):
        out = []
        for i, p in enumerate(self.parts):
            s, e = int(self.starts[i]), int(self.starts[i + 1])
            lo, hi = max(a, s), min(b, e)
            if lo < hi:
                out.append(p.read(lo - s, hi - s))
        if not out:
            return np.zeros((0,) + self.shape[1:], np.float32)
        return out[0] if len(out) == 1 else np.concatenate(out, axis=0)


class SqueezeRef(TensorRef):
    """A convolution kernel [channels, 1, kernel] seen as [channels, kernel]."""

    def __init__(self, ref: TensorRef):
        if len(ref.shape) != 3 or ref.shape[1] != 1 or ref.quant is not None:
            raise ValueError(f"expected a floating-point [channels, 1, kernel] tensor, found {ref.dtype} {ref.shape}")
        self.ref, self.shape, self.dtype = ref, (ref.shape[0], ref.shape[2]), ref.dtype
        self.problem = ref.problem

    def read(self, a, b):
        return self.ref.read(a, b)[:, 0, :]


class StackRef(TensorRef):
    """Tensors of one shape stacked along a new first dimension (one tensor per expert -> an expert bank)."""

    def __init__(self, parts):
        self.parts = list(parts)
        tail = self.parts[0].shape
        if any(p.shape != tail for p in self.parts):
            raise ValueError("experts with different shapes")
        self.shape = (len(self.parts),) + tuple(tail)
        self.dtype = self.parts[0].dtype
        self.quant = _same_quant(self.parts, "experts")
        self.problem = _first_problem(self.parts)

    def read(self, a, b):
        if a >= b:
            return np.zeros((0,) + self.shape[1:], np.float32)
        return np.stack([p.read(0, p.shape[0]) for p in self.parts[a:b]], axis=0)

    def read_codes(self, a, b):
        pairs = [p.read_codes(0, p.shape[0]) for p in self.parts[a:b]]
        return np.stack([q for q, _s in pairs], axis=0), np.stack([s for _q, s in pairs], axis=0)


class JoinRowsRef(TensorRef):
    """Two banks [n, r1, c] and [n, r2, c] joined along the second dimension (gate_proj over up_proj)."""

    def __init__(self, first: TensorRef, second: TensorRef):
        if len(first.shape) != 3 or first.shape[0] != second.shape[0] or first.shape[2] != second.shape[2]:
            raise ValueError(f"cannot join {first.shape} and {second.shape}")
        self.first, self.second = first, second
        self.shape = (first.shape[0], first.shape[1] + second.shape[1], first.shape[2])
        self.dtype = first.dtype
        self.quant = _same_quant([first, second], "gate_proj and up_proj")
        self.problem = _first_problem([first, second])

    def read(self, a, b):
        return np.concatenate([self.first.read(a, b), self.second.read(a, b)], axis=1)

    def read_codes(self, a, b):
        (q1, s1), (q2, s2) = self.first.read_codes(a, b), self.second.read_codes(a, b)
        return np.concatenate([q1, q2], axis=1), np.concatenate([s1, s2], axis=1)


_SHARD_RE = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")
_EXPERT_RE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
_PACKED_RE = re.compile(r"^(.*)\.weight_(packed|scale|shape|zero_point)$")
_BANK_RE = re.compile(r"\.mlp\.experts\.(gate_up_proj|down_proj)$")


def engine_name(hf_name: str):
    """(engine name, shard index or None), or (None, reason) for a tensor that the engine does not use.
    The draft module's tensors (`mtp.*`) keep their names; build_plan decides whether they are converted."""
    if hf_name.startswith("model.visual."):
        return None, "vision"
    name = hf_name
    for prefix in ("model.language_model.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    m = _SHARD_RE.match(name)
    if m:
        return m.group(1) + ".weight", int(m.group(2))
    return name, None


class Source:
    """Engine tensors found in one checkpoint.

    tensors[engine name] -> TensorRef
    errors[engine name]  -> why this tensor cannot be put together from the checkpoint (shards with holes, a
                            packed tensor without its scales, ...). It is raised when a conversion needs the
                            tensor (build_plan), so a checkpoint that is only partly there can still give the
                            tensors that are complete (see `overlay`).
    skipped              -> (official name, reason, number of values) of tensors that the engine does not use
    origin[engine name]  -> "overlay" for a tensor that an overlay put in
    """

    def __init__(self, refs: dict):
        self.tensors: dict[str, TensorRef] = {}
        self.errors: dict[str, str] = {}
        self.skipped: list = []
        self.origin: dict[str, str] = {}

        # 1. Official names -> one entry per tensor: a TensorRef, or a text when its parts do not fit together.
        members: dict = {}
        packed: dict[str, dict[str, TensorRef]] = {}
        for hf_name, ref in refs.items():
            name, extra = engine_name(hf_name)
            m = _PACKED_RE.match(hf_name)
            if name is None:
                if m is None:
                    self.skipped.append((hf_name, extra, ref.n_values))
                elif m.group(2) == "packed":                     # one entry per Linear; a word holds 8 values
                    self.skipped.append((m.group(1) + ".weight", extra, ref.n_values * 8))
            elif m is not None:
                packed.setdefault(m.group(1), {})[m.group(2)] = ref
            else:
                members[hf_name] = ref
        for prefix, parts in packed.items():
            hf_name = prefix + ".weight"
            if hf_name in members:
                members[hf_name] = f"{hf_name}: found both as values and as packed codes"
            elif "packed" not in parts or "scale" not in parts:
                found = ", ".join("weight_" + k for k in sorted(parts))
                members[hf_name] = (f"{hf_name}: a packed tensor needs weight_packed and weight_scale; "
                                    f"the checkpoint has only {found} (is a shard file missing?)")
            else:
                try:
                    members[hf_name] = PackedRef(hf_name, parts["packed"], parts["scale"], parts.get("shape"),
                                                 parts.get("zero_point"))
                except ValueError as e:
                    members[hf_name] = str(e)

        # 2. Engine names; the pieces of the tensors that the engine wants in one piece.
        shards: dict[str, dict[int, object]] = {}
        experts: dict[str, dict[str, dict[int, object]]] = {}
        for hf_name, ref in members.items():
            name, extra = engine_name(hf_name)
            m = _EXPERT_RE.match(name)
            if extra is not None:
                shards.setdefault(name, {})[extra] = ref
            elif m:
                experts.setdefault(m.group(1), {}).setdefault(m.group(3), {})[int(m.group(2))] = ref
            elif isinstance(ref, str):
                self.errors[name] = ref
            else:
                self.tensors[name] = ref
        for name, parts in shards.items():                    # numeric order, as the official loader
            self._add([name], lambda: {name: ConcatRef(self._whole(name, "shard", parts))})
        for prefix, kinds in experts.items():                 # one tensor per expert -> the two banks of the layer
            self._add([prefix + ".gate_up_proj", prefix + ".down_proj"], lambda: self._join_experts(prefix, kinds))
        for name in list(self.tensors):
            if name.endswith("conv1d.weight") and len(self.tensors[name].shape) == 3:
                ref = self.tensors[name]
                self._add([name], lambda: {name: SqueezeRef(ref)}, replace=True)

    def _add(self, names, build, replace: bool = False) -> None:
        """Put engine tensors together; a failure is kept in `errors` for each of `names`."""
        try:
            if not replace:
                both = [n for n in names if n in self.tensors or n in self.errors]
                if both:
                    raise ValueError(f"{both[0]}: found both as one tensor and in pieces (shards, or one tensor per expert)")
            built = build()
        except ValueError as e:
            for n in names:
                self.tensors.pop(n, None)
                self.errors[n] = str(e)
            return
        self.tensors.update(built)

    @staticmethod
    def _whole(what: str, kind: str, parts: dict) -> list:
        """The pieces 0 .. n - 1 in numeric order; an error when a number is missing or a piece is broken."""
        if sorted(parts) != list(range(len(parts))):
            raise ValueError(f"{what}: the {kind} numbers are not 0..{len(parts) - 1}")
        bad = [parts[i] for i in range(len(parts)) if isinstance(parts[i], str)]
        if bad:
            raise ValueError(bad[0] + (f" (and {len(bad) - 1} more {kind}s of {what})" if len(bad) > 1 else ""))
        return [parts[i] for i in range(len(parts))]

    def _join_experts(self, prefix: str, kinds: dict) -> dict:
        if set(kinds) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"{prefix}: per-expert tensors need gate_proj, up_proj and down_proj")
        n = max(len(parts) for parts in kinds.values())
        bank = {}
        for k, parts in kinds.items():
            if len(parts) != n:
                raise ValueError(f"{prefix}: the expert numbers of {k} are not 0..{n - 1}")
            bank[k] = StackRef(self._whole(f"{prefix} {k}", "expert", parts))
        return {prefix + ".gate_up_proj": JoinRowsRef(bank["gate_proj"], bank["up_proj"]),
                prefix + ".down_proj": bank["down_proj"]}

    def overlay(self, other: "Source", match: str = None) -> "Source":
        """A new Source: this one, where every engine tensor of `other` whose name matches the regular expression
        `match` (re.search; default: every tensor of `other`) takes the place of the tensor of the same name.
        A matching tensor that `other` cannot put together is an error of the result, not a silent fall-back."""
        rx = re.compile(match) if match else None
        names = [n for n in list(other.tensors) + list(other.errors) if rx is None or rx.search(n)]
        if not names:
            raise ValueError(f"the overlay has no tensor whose name matches {match!r}")
        out = Source({})
        out.tensors, out.errors, out.origin = dict(self.tensors), dict(self.errors), dict(self.origin)
        out.skipped = list(self.skipped)
        for n in names:
            out.tensors.pop(n, None)
            out.errors.pop(n, None)
            if n in other.tensors:
                out.tensors[n] = other.tensors[n]
            else:
                out.errors[n] = "overlay: " + other.errors[n]
            out.origin[n] = "overlay"
        return out

    @staticmethod
    def from_state_dict(state_dict) -> "Source":
        """Values: torch tensors, numpy arrays, or TensorRefs (for example a CodesRef)."""
        return Source({k: (v if isinstance(v, TensorRef) else ArrayRef(v)) for k, v in state_dict.items()})

    @staticmethod
    def from_safetensors_files(files) -> "Source":
        refs = {}
        for path in files:
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n).decode("utf-8"))
            for k, v in header.items():
                if k.startswith("__"):                          # "__metadata__"
                    continue
                if k in refs:
                    raise ValueError(f"{k} is in more than one shard file")
                refs[k] = MmapRef(path, v["dtype"], v["shape"], 8 + n + int(v["data_offsets"][0]))
        return Source(refs)

    @staticmethod
    def from_safetensors_dir(directory: str) -> "Source":
        files = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no *.safetensors files in {directory}")
        return Source.from_safetensors_files(files)

    @staticmethod
    def from_header_json(paths) -> "Source":
        """From dumps of the JSON headers of safetensors files (names, dtypes, shapes; no weights)."""
        refs = {}
        for path in sorted(paths):
            with open(path, "r", encoding="utf-8") as f:
                header = json.load(f)
            for k, v in header.items():
                if not k.startswith("__"):                      # "__metadata__", "__header_len__"
                    refs[k] = HeaderRef(v["dtype"], v["shape"])
        return Source(refs)


# ----------------------------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------------------------

class Plan:
    def __init__(self):
        self.config: dict = {}
        self.policy: dict = {}
        self.weights: list[F.TensorEntry] = []
        self.tables: list[F.TensorEntry] = []
        self.buffers: list = []                 # (engine name, dims)
        self.skipped: list = []                 # (official name, reason, number of values)
        self.unknown: list = []                 # engine tensors in the checkpoint that the engine does not use
        self.from_overlay: list = []            # names of the planned tensors that an overlay put in
        self.mtp = False                        # the draft module's tensors are planned (after the LM head)
        self.mtp_only = False                   # only the draft module: one weights file, no row tables


def _check_stored_codes(policy: dict, name: str, group: str, enc: int, info: CodeInfo) -> None:
    """A tensor that the checkpoint holds as integer codes is written unchanged or not at all: refuse a policy
    encoding that is not the tile encoding with these codes."""
    what = (f"{name}: the checkpoint holds this tensor as {info.bits}-bit codes {info.lo} .. {info.hi} with one "
            f"scale per (row, {info.group} columns)")
    fits = [t for t in F.TILES.values() if t.bits == info.bits and t.lo <= info.lo and info.hi <= t.hi]
    layout = F.TILES.get(enc)
    if layout is None or layout.bits != info.bits:
        want = f"as {fits[0].name}" if fits and info.group == F.TILE_GROUP else "by no encoding of the engine"
        raise ValueError(f"{what}. Such codes are stored unchanged ({want}), never quantized again; the policy "
                         f"{policy['name']!r} asks for {F.ENC_NAMES[enc]} (group {group!r}). Give the group the "
                         f"matching encoding in the policy, or leave the tensor out of the overlay (--overlay-match).")
    if info.group != F.TILE_GROUP:
        raise ValueError(f"{what}; {layout.name} needs one scale per (row, {F.TILE_GROUP} columns)")
    if info.lo < layout.lo or info.hi > layout.hi:
        raise ValueError(f"{what}; {layout.name} holds the codes {layout.lo} .. {layout.hi} only")


def build_plan(config, policy, source: Source, mtp: str = "auto") -> Plan:
    """Decide the encoding and the size of every tensor. Needs only names and shapes, no weights.
    mtp: "auto" | "include" | "skip" | "only" (see the module docstring)."""
    plan = Plan()
    c = plan.config = normalize_config(config)
    pol = plan.policy = P.load_policy(policy)
    plan.mtp = mtp_included(c, mtp)
    plan.mtp_only = mtp == "only"
    if plan.mtp_only:
        weights, tables, buffers = expected_mtp_tensors(c), [], []
    else:
        weights, tables, buffers = expected_tensors(c, plan.mtp)
    used = set()

    def check(name, dims) -> TensorRef:
        if name in source.errors:
            raise ValueError(source.errors[name])
        if name not in source.tensors:
            raise KeyError(f"the checkpoint has no tensor for {name!r}")
        ref = source.tensors[name]
        if ref.problem:
            raise ValueError(f"{name}: {ref.problem}")
        shape = ref.shape
        ok = len(shape) == len(dims) and all(e is None or int(e) == int(s) for e, s in zip(dims, shape))
        if not ok:
            raise ValueError(f"{name}: the checkpoint has shape {shape}, the configuration needs {dims}")
        used.add(name)
        return ref

    for name, dims in weights:
        ref = check(name, dims)
        group, enc, gsize, quant = P.resolve(pol, name, ref.shape, is_table=False)
        if ref.quant is not None:
            _check_stored_codes(pol, name, group, enc, ref.quant)
        params, nbytes = F.encoding_params(enc, ref.shape, gsize)
        plan.weights.append(F.TensorEntry(name, enc, ref.shape, params, nbytes, group=group, spec=quant,
                                          stored_codes=ref.quant is not None))
    for name, dims in tables:
        ref = check(name, dims)
        if ref.quant is not None:
            raise ValueError(f"{name}: a row table cannot be taken from a checkpoint that holds it as integer codes")
        group, enc, gsize, quant = P.resolve(pol, name, ref.shape, is_table=True)
        params, nbytes = F.row_table_params(enc, ref.shape)
        plan.tables.append(F.TensorEntry(name, enc, ref.shape, params, nbytes, group=group, spec=quant))
    for name, dims in buffers:
        if check(name, dims).quant is not None:
            raise ValueError(f"{name}: expected a tensor of integers, found packed codes")
        plan.buffers.append((name, dims))
    plan.skipped = list(source.skipped)
    if not plan.mtp:                            # the draft module's tensors are left out: listed as skipped
        for name in list(source.tensors) + list(source.errors):
            if name.startswith("mtp."):
                ref = source.tensors.get(name)
                plan.skipped.append((name, "mtp", ref.n_values if ref is not None else 0))
    if plan.mtp_only:                           # the main model's tensors are not wanted here
        plan.unknown = []
    else:
        plan.unknown = sorted(n for n in source.tensors if n not in used and not (n.startswith("mtp.") and not plan.mtp))
    plan.from_overlay = sorted(n for n in used if source.origin.get(n) == "overlay")
    return plan


def build_kv(c: dict, policy_name: str, ple_buffers: dict) -> list:
    """The key-value block of the weights file. `ple_buffers[layer] = (multipliers, head_vocab_sizes, head_offsets)`."""
    I, A, S, D, FA = F.KV_I64, F.KV_I64_ARRAY, F.KV_STR, F.KV_F64, F.KV_F32_ARRAY
    kv = [
        ("format.policy", S, policy_name),
        ("model.arch", S, "qwen4_moe_text"),
        ("vocab_size", I, c["vocab_size"]), ("hidden_size", I, c["hidden_size"]), ("num_layers", I, c["num_layers"]),
        ("layer_types", A, c["layer_types"]),                 # 0 = Gated DeltaNet, 1 = sparse attention
        ("hc.count", I, c["hc_count"]), ("hc.lowrank", I, c["hc_lowrank"]),
        ("attn.num_heads", I, c["num_heads"]), ("attn.num_kv_heads", I, c["num_kv_heads"]),
        ("attn.head_dim", I, c["head_dim"]),
        ("indexer.num_heads", I, c["idx_heads"]), ("indexer.head_dim", I, c["idx_head_dim"]),
        ("indexer.budget", I, c["idx_budget"]), ("indexer.compress_ratio", I, c["idx_ratio"]),
        ("deltanet.conv_kernel", I, c["lin_conv_kernel"]),
        ("deltanet.key_head_dim", I, c["lin_key_head_dim"]), ("deltanet.value_head_dim", I, c["lin_value_head_dim"]),
        ("deltanet.num_key_heads", I, c["lin_num_key_heads"]), ("deltanet.num_value_heads", I, c["lin_num_value_heads"]),
        ("deltanet.output_gate", I, c["lin_output_gate"]),    # 0 = silu, 1 = sigmoid
        ("moe.num_experts", I, c["num_experts"]), ("moe.top_k", I, c["top_k"]),
        ("moe.intermediate_size", I, c["moe_intermediate"]),
        ("moe.shared_intermediate_size", I, c["shared_intermediate"]),
        ("moe.norm_topk_prob", I, c["norm_topk_prob"]),
        ("ple.layers", A, c["ple_layers"]),                   # layer indices (zero-based)
        ("ple.embed_dim", I, c["ple_embed_dim"]), ("ple.conv_kernel", I, c["ple_conv_kernel"]),
        ("ple.conv_dilation", I, c["ngram_size"]),
        ("ple.ngram_size", I, c["ngram_size"]), ("ple.heads_per_ngram", I, c["heads_per_ngram"]),
        ("ple.eos_token_id", I, c["eos_token_id"]),
    ]
    for layer in c["ple_layers"]:
        mult, sizes, offsets = ple_buffers[layer]
        kv += [(f"ple.{layer}.multipliers", A, mult), (f"ple.{layer}.head_vocab_sizes", A, sizes),
               (f"ple.{layer}.head_offsets", A, offsets)]
    kv += [
        ("rms_norm_eps", D, c["rms_norm_eps"]),
        ("rope.theta", D, c["rope_theta"]), ("rope.rotary_dim", I, c["rotary_dim"]),
        ("rope.inv_freq", FA, rope_inv_freq(c["rope_theta"], c["rotary_dim"])),
        ("eos_token_id", I, c["eos_token_id"]), ("bos_token_id", I, c["bos_token_id"]),
    ]
    return kv


def mtp_kv(c: dict) -> list:
    """Keys of the draft module, in the weights file that holds it."""
    return [("mtp.num_layers", F.KV_I64, c["mtp_layers"]),
            ("mtp.layer_types", F.KV_I64_ARRAY, [LAYER_SPARSE] * c["mtp_layers"])]


def mtp_only_kv(c: dict, policy_name: str) -> list:
    """The key-value block of a draft-module-only file (`<name>.mtp.q4w`): the main model's hyper-parameters
    without the n-gram keys (their buffers are in other shard files), so that the engine can check that the file
    fits the main model it is loaded with, then the draft module's keys."""
    kv = [item for item in build_kv(dict(c, ple_layers=[]), policy_name, {}) if not item[0].startswith("ple.")]
    kv = [(k, t, "qwen4_moe_text_mtp" if k == "model.arch" else v) for k, t, v in kv]
    return kv + mtp_kv(c)


def plan_kv(plan: Plan, ple_buffers: dict) -> list:
    c = plan.config
    if plan.mtp_only:
        return mtp_only_kv(c, plan.policy["name"])
    kv = build_kv(c, plan.policy["name"], ple_buffers)
    return kv + (mtp_kv(c) if plan.mtp else [])


# ----------------------------------------------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------------------------------------------

def _row_step(shape) -> int:
    per_row = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    return max(1, CHUNK_VALUES // max(per_row, 1))


def _weight_pieces(entry: F.TensorEntry, ref: TensorRef):
    shape = entry.dims
    if entry.encoding in (F.ENC_F32, F.ENC_F16):
        step = _row_step(shape)
        for a in range(0, shape[0], step):
            yield F.encode_raw(ref.read(a, min(a + step, shape[0])), entry.encoding)
        return
    n_mat, rows, cols = F.mat_shape(shape)
    row_chunk = max(1, CHUNK_VALUES // max(cols, 1))
    layout = F.TILES.get(entry.encoding)
    if entry.stored_codes:                                  # codes and scales of the checkpoint, unchanged
        if layout is None:
            raise ValueError(f"{entry.name}: stored codes can only be written in a tile encoding")
        if len(shape) == 2:
            yield from F.tile_record(layout, rows, cols, entry.params, ref.read_codes, row_chunk)
        else:
            for m in range(n_mat):                          # one expert at a time
                q, s = ref.read_codes(m, m + 1)
                yield from F.tile_record(layout, rows, cols, entry.params,
                                         lambda a, b, q=q[0], s=s[0]: (q[a:b], s[a:b]), row_chunk)
    elif len(shape) == 2:
        if layout is not None:
            yield from F.quantized_tile_record(ref, layout, entry.params, entry.spec, row_chunk)
        else:
            yield from F.encode_matrix_record(ref, entry.encoding, entry.params, entry.spec, row_chunk)
    else:
        for m in range(n_mat):                              # one expert at a time
            mat = ref.read(m, m + 1)[0]
            if layout is not None:
                yield from F.quantized_tile_record(mat, layout, entry.params, entry.spec, row_chunk)
            else:
                yield from F.encode_matrix_record(mat, entry.encoding, entry.params, entry.spec, row_chunk)


def _table_pieces(entry: F.TensorEntry, ref: TensorRef):
    rows = entry.dims[0]
    step = _row_step(entry.dims)
    for a in range(0, rows, step):
        block = ref.read(a, min(a + step, rows))
        if entry.encoding == F.ENC_I8ROW:
            yield F.encode_rows_i8row(block, int(entry.params[0]), entry.spec)
        else:
            yield F.encode_raw(block, entry.encoding)


def convert(source: Source, config, out_weights: str, out_tables: str, policy=None, progress=None,
            mtp: str = "auto") -> dict:
    """Write the two files. Returns the report (see `format_report`)."""
    return write_plan(build_plan(config, policy, source, mtp), source, out_weights, out_tables, progress)


def write_plan(plan: Plan, source: Source, out_weights: str, out_tables: str, progress=None) -> dict:
    """Write the two files of a plan: every planned tensor is read from `source` by its name."""
    if plan.mtp_only:
        raise ValueError("a plan of the draft module alone is written by write_mtp_plan")
    c = plan.config
    ple_buffers = {}
    for layer in c["ple_layers"]:
        q = f"layers.{layer}.ple.ple_embedding."
        mult = source.tensors[q + "layer_multipliers"].read_int()
        sizes = source.tensors[q + "ngram_heads_vocab_sizes"].read_int()
        offsets = source.tensors[q + "ngram_heads_offsets"].read_int()
        table_rows = source.tensors[q + "ngram_embedding.weight"].shape[0]
        if int((offsets + sizes).max()) > table_rows or int(offsets.min()) < 0 or int(sizes.min()) <= 0:
            raise ValueError(f"layer {layer}: the n-gram head ranges do not fit the table of {table_rows} rows")
        ple_buffers[layer] = (mult, sizes, offsets)
    kv = plan_kv(plan, ple_buffers)
    writer = F.Q4PairWriter(out_weights, out_tables, kv, plan.weights, plan.tables)
    try:
        for entry in plan.weights:
            if progress:
                progress(entry)
            writer.write_weight(entry, _weight_pieces(entry, source.tensors[entry.name]))
        for entry in plan.tables:
            if progress:
                progress(entry)
            writer.write_table(entry, _table_pieces(entry, source.tensors[entry.name]))
        pair_id = writer.close()
    except BaseException:
        writer.abort()                  # no half-written files are left behind
        raise
    report = make_report(plan)
    report["pair_id"] = pair_id
    report["weights_file_bytes"] = writer.w.file_bytes
    report["tables_file_bytes"] = writer.t.file_bytes
    return report


def write_mtp_plan(plan: Plan, source: Source, out_path: str, progress=None) -> dict:
    """Write the draft module alone (a plan of build_plan(.., mtp="only")) as one weights file. Its pair_id is
    FNV-1a over its own key-value block and tensor table (no row-table file belongs to it)."""
    if not plan.mtp_only:
        raise ValueError("write_mtp_plan needs a plan made with mtp='only'")
    f = F._OneFile(out_path, F.KIND_WEIGHTS, plan_kv(plan, {}), plan.weights)
    try:
        for entry in plan.weights:
            if progress:
                progress(entry)
            f.write_tensor(entry, _weight_pieces(entry, source.tensors[entry.name]))
        pair_id = F.fnv1a64(f.kv + F.pack_table(f.entries))
        f.finish(pair_id)
    except BaseException:
        f.abort()
        raise
    report = make_report(plan)
    report["pair_id"] = pair_id
    report["weights_file_bytes"] = f.file_bytes
    return report


def mtp_shard_files(directory: str) -> list:
    """The names of the safetensors files of a checkpoint directory that hold tensors `mtp.*`: from
    model.safetensors.index.json when it is there, else from the headers of the files present."""
    index = os.path.join(directory, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        return sorted({v for k, v in weight_map.items() if k.startswith("mtp.")})
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n).decode("utf-8"))
        if any(k.startswith("mtp.") for k in header):
            out.append(os.path.basename(path))
    return out


def mtp_shard_files_from_headers(paths) -> list:
    """The same from dumps of the JSON headers (`<file>.safetensors.header.json`): the shard file names."""
    out = []
    for path in sorted(paths):
        with open(path, "r", encoding="utf-8") as f:
            header = json.load(f)
        if any(k.startswith("mtp.") for k in header):
            name = os.path.basename(path)
            out.append(name[:-len(".header.json")] if name.endswith(".header.json") else name)
    return out


def convert_mtp_only(directory: str, out_path: str, policy=None, config=None, progress=None) -> dict:
    """The draft module of a checkpoint directory alone, into one weights file (`<name>.mtp.q4w`). Reads only the
    shard files that hold `mtp.*` (report["mtp_shards"])."""
    if config is None:
        with open(os.path.join(directory, "config.json"), "r", encoding="utf-8") as f:
            config = json.load(f)
    shards = mtp_shard_files(directory)
    if not shards:
        raise ValueError(f"no safetensors file in {directory} holds tensors mtp.*")
    missing = [s for s in shards if not os.path.exists(os.path.join(directory, s))]
    if missing:
        raise FileNotFoundError(f"the index names shard files that are not in {directory}: {', '.join(missing)}")
    source = Source.from_safetensors_files([os.path.join(directory, s) for s in shards])
    plan = build_plan(config, policy, source, mtp="only")
    report = write_mtp_plan(plan, source, out_path, progress)
    report["mtp_shards"] = shards
    return report


def convert_state_dict(state_dict, config, out_weights: str, out_tables: str, policy=None, overlay=None,
                       overlay_match: str = None, mtp: str = "auto") -> dict:
    """Path (a): an in-memory state_dict plus its configuration. `overlay`: a second state_dict whose tensors
    replace those of the first one (see Source.overlay)."""
    source = Source.from_state_dict(state_dict)
    if overlay is not None:
        source = source.overlay(Source.from_state_dict(overlay), overlay_match)
    return convert(source, config, out_weights, out_tables, policy, mtp=mtp)


def convert_safetensors_dir(directory: str, out_weights: str, out_tables: str, policy=None, config=None,
                            progress=None, overlay: str = None, overlay_match: str = None, mtp: str = "auto") -> dict:
    """Path (b): a directory with the official safetensors shards and config.json. `overlay`: a second directory
    of safetensors files whose tensors replace those of the first one (see Source.overlay); the configuration is
    the one of the first directory."""
    if config is None:
        with open(os.path.join(directory, "config.json"), "r", encoding="utf-8") as f:
            config = json.load(f)
    source = Source.from_safetensors_dir(directory)
    if overlay is not None:
        source = source.overlay(Source.from_safetensors_dir(overlay), overlay_match)
    return convert(source, config, out_weights, out_tables, policy, progress, mtp)


# ----------------------------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------------------------

def plan_file_bytes(plan: Plan, placeholder_buffers: bool = True) -> tuple[int, int]:
    """Exact sizes of the two files of a plan (the key-value block is built with zeros in place of the n-gram
    buffers: its length does not depend on their values)."""
    c = plan.config
    n_heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
    bufs = {layer: ([0] * c["ngram_size"], [0] * n_heads, [0] * n_heads) for layer in c["ple_layers"]}
    kv_bytes = len(F.pack_kv(plan_kv(plan, bufs)))
    _, w_bytes = F.layout(kv_bytes, plan.weights)
    _, t_bytes = F.layout(0, plan.tables)
    return w_bytes, t_bytes


def bytes_per_token(plan: Plan, entry: F.TensorEntry, is_table: bool) -> int:
    """Bytes of this tensor that the engine reads to compute one token.

    Weights file: a tensor is read whole, except an expert bank, of which the `top_k` routed experts are read
    (one matrix record each). Row-table file: one row of the token-embedding table and
    (ngram_size - 1) * heads_per_ngram rows of each n-gram table."""
    c = plan.config
    if is_table:
        rows = 1 if entry.name == "embed_tokens.weight" else (c["ngram_size"] - 1) * c["heads_per_ngram"]
        return rows * int(entry.params[0])
    if _BANK_RE.search(entry.name) and len(entry.dims) == 3:
        return entry.data_bytes // int(entry.dims[0]) * c["top_k"]
    return entry.data_bytes


def make_report(plan: Plan) -> dict:
    groups: dict = {}
    per_token = {"weights": 0, "tables": 0}
    mtp_per_draft = 0                                   # bytes of the draft module read per draft token
    for kind, entries in (("weights", plan.weights), ("tables", plan.tables)):
        for e in entries:
            if e.name.startswith("mtp."):
                mtp_per_draft += bytes_per_token(plan, e, False)
            key = (kind, e.group, F.ENC_NAMES[e.encoding] + (f"/g{e.params[0]}" if e.encoding == F.ENC_I4G else ""))
            g = groups.setdefault(key, {"file": kind, "group": e.group, "encoding": key[2], "tensors": 0,
                                        "values": 0, "bytes": 0, "bytes_per_token": 0, "stored_codes": 0,
                                        "example_shape": tuple(e.dims)})
            g["tensors"] += 1
            g["values"] += e.n_values
            g["bytes"] += e.data_bytes
            if not e.name.startswith("mtp.") or plan.mtp_only:     # the draft module: mtp_bytes_per_draft
                g["bytes_per_token"] += bytes_per_token(plan, e, kind == "tables")
            g["stored_codes"] += int(e.stored_codes)
            if not e.name.startswith("mtp."):
                per_token[kind] += bytes_per_token(plan, e, kind == "tables")
    skipped: dict = {}
    for name, reason, n in plan.skipped:
        s = skipped.setdefault(reason, {"tensors": 0, "values": 0, "names": []})
        s["tensors"] += 1
        s["values"] += n
        s["names"].append(name)
    w_bytes, t_bytes = plan_file_bytes(plan)
    return {
        "policy": plan.policy["name"],
        "groups": list(groups.values()),
        "tensors": [{"file": kind, "name": e.name, "group": e.group, "encoding": F.ENC_NAMES[e.encoding],
                     "dims": tuple(e.dims), "bytes": e.data_bytes, "stored_codes": e.stored_codes}
                    for kind, entries in (("weights", plan.weights), ("tables", plan.tables)) for e in entries],
        "skipped": skipped,
        "unknown": list(plan.unknown),
        "from_overlay": list(plan.from_overlay),
        "weights_file_bytes": w_bytes,
        "tables_file_bytes": t_bytes,
        "weights_values": sum(e.n_values for e in plan.weights),
        "tables_values": sum(e.n_values for e in plan.tables),
        "weights_bytes_per_token": per_token["weights"],
        "tables_bytes_per_token": per_token["tables"],
        "mtp": plan.mtp,
        "mtp_only": plan.mtp_only,
        "mtp_bytes_per_draft": mtp_per_draft,
    }


def format_report(report: dict) -> str:
    lines = [f"policy: {report['policy']}", "",
             f"{'file':<8} {'group':<15} {'encoding':<9} {'tensors':>7} {'values':>16} {'bytes in file':>16} "
             f"{'bits/value':>10} {'bytes read/token':>17}  example shape"]
    for g in report["groups"]:
        bpv = 8.0 * g["bytes"] / max(g["values"], 1)
        lines.append(f"{g['file']:<8} {g['group']:<15} {g['encoding']:<9} {g['tensors']:>7} {g['values']:>16,} "
                     f"{g['bytes']:>16,} {bpv:>10.3f} {g['bytes_per_token']:>17,}  {list(g['example_shape'])}"
                     + (f"  ({g['stored_codes']} with the codes of the checkpoint, unchanged)" if g["stored_codes"] else ""))
    lines.append("")
    for kind in (("weights",) if report.get("mtp_only") else ("weights", "tables")):
        nbytes, nvalues = report[f"{kind}_file_bytes"], report[f"{kind}_values"]
        name = "weights file (.q4w)" if kind == "weights" else "row-table file (.q4t)"
        name = "draft module (.mtp.q4w)" if report.get("mtp_only") else name
        lines.append(f"{name:<22} {nvalues:>16,} values  {nbytes:>16,} bytes = {nbytes / 1e9:8.3f} GB = {nbytes / 2**30:8.3f} GiB")
    lines.append("")
    w_tok, t_tok = report["weights_bytes_per_token"], report["tables_bytes_per_token"]
    if not report.get("mtp_only"):
        lines.append(f"read per generated token: weights file {w_tok:,} bytes = {w_tok / 1e9:.3f} GB "
                     f"(of an expert bank only the routed experts), row-table file {t_tok:,} bytes")
    if report.get("mtp"):
        m = report["mtp_bytes_per_draft"]
        lines.append(f"draft module (mtp.*): {m:,} bytes = {m / 1e9:.4f} GB read per draft token, plus the shared "
                     f"LM head and one row of the token embedding")
    lines.append("")
    if report["from_overlay"]:
        lines.append(f"taken from the overlay: {len(report['from_overlay'])} tensors")
    if report["skipped"]:
        for reason, s in sorted(report["skipped"].items()):
            lines.append(f"skipped ({reason}): {s['tensors']} tensors, {s['values']:,} values")
    else:
        lines.append("skipped: nothing")
    if report["unknown"]:
        lines.append(f"in the checkpoint but not used by the engine: {len(report['unknown'])} tensors: "
                     + ", ".join(report["unknown"][:8]) + (" ..." if len(report["unknown"]) > 8 else ""))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Convert official Qwen4-35B-A3B safetensors to the engine's files.")
    ap.add_argument("--src", required=True, help="directory with *.safetensors and config.json")
    ap.add_argument("--out-weights", default=None, help="output weights file (.q4w)")
    ap.add_argument("--out-tables", default=None, help="output row-table file (.q4t)")
    ap.add_argument("--mtp", default="auto", choices=("auto", "include", "skip"),
                    help="the draft module (mtp.*): auto (default: converted when the configuration declares it), "
                         "include, skip")
    ap.add_argument("--mtp-only", default=None, metavar="OUT.mtp.q4w",
                    help="write only the draft module into this one file (reads only the shards that hold mtp.*)")
    ap.add_argument("--policy", default=None,
                    help=f"an encoding policy: a built-in name ({', '.join(sorted(P.BUILTIN))}) or a JSON file "
                         f"(default: {P.DEFAULT_NAME})")
    ap.add_argument("--overlay", default=None,
                    help="a second directory with *.safetensors; its tensors replace those of --src by name")
    ap.add_argument("--overlay-match", default=None,
                    help="regular expression: only the overlay tensors whose engine name matches are taken "
                         "(example: '\\.mlp\\.experts\\.')")
    ap.add_argument("--list-skipped", action="store_true", help="print the name of every skipped tensor")
    args = ap.parse_args(argv)
    if args.mtp_only is not None:
        if args.out_weights or args.out_tables or args.overlay or args.mtp != "auto":
            ap.error("--mtp-only goes with --src and --policy only")
    elif not args.out_weights or not args.out_tables:
        ap.error("--out-weights and --out-tables are required (or --mtp-only)")

    def progress(entry):
        note = "  (codes of the checkpoint, unchanged)" if entry.stored_codes else ""
        print(f"  {F.ENC_NAMES[entry.encoding]:<6} {entry.name} {list(entry.dims)}{note}", flush=True)

    try:
        if args.mtp_only is not None:
            print("draft module: the shard files that hold mtp.*: " + ", ".join(mtp_shard_files(args.src)), flush=True)
            report = convert_mtp_only(args.src, args.mtp_only, args.policy, progress=progress)
        else:
            report = convert_safetensors_dir(args.src, args.out_weights, args.out_tables, args.policy,
                                             progress=progress, overlay=args.overlay,
                                             overlay_match=args.overlay_match, mtp=args.mtp)
    except (ValueError, KeyError, FileNotFoundError) as e:   # a checkpoint or a policy that cannot be converted
        print(f"error: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 1
    print(format_report(report))
    if args.list_skipped:
        for reason, s in sorted(report["skipped"].items()):
            for name in s["names"]:
                print(f"skipped ({reason}): {name}")
    print(f"pair_id: {report['pair_id']:#018x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
