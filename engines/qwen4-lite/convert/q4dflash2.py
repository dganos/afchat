#!/usr/bin/env python3
"""q4dflash2.py: convert a DFlash2 BF16/FP32 checkpoint (e.g. RadixArk/Qwen4-35B-A3B-Dflash2) to `.q4df`.

Writes a single self-contained Q4 container (`KIND_WEIGHTS`) readable directly by `q4::File::open`:
  - `dflash2.*` KV metadata (with `+1`-adjusted `dflash2.target_layer_ids = [20, 24, 28, 32, 36]`)
  - Linear projections quantized with `q4format.quantize_tiles` as `i8t` (default) or `i4t` (`clip_ls`)
  - Norms and 3D dynamic-conv `base_kernel` (`[2, taps, H]`) stored as `f32`
  - `candidate_selector.*` omitted (`-254 MB`, since Phase-1 CUDA `DFlash2Source` uses raw argmax)

Usage:
  python convert/q4dflash2.py --src ~/.cache/q4dflash2/RadixArk__Qwen4-35B-A3B-Dflash2 \\
      --out weights/q4/dflash2-i8.q4df --format i8t
  python convert/q4dflash2.py --repo RadixArk/Qwen4-35B-A3B-Dflash2 --out weights/q4/dflash2-i8.q4df
  python convert/q4dflash2.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
for _p in (str(HERE), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q4convert as C  # noqa: E402
import q4format as F  # noqa: E402

LINEAR_SUFFIXES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "attention_conv.kernel_projection.weight",
    "mlp_conv.kernel_projection.weight",
)

F32_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "attention_conv.base_kernel",
    "mlp_conv.base_kernel",
)


def _dflash2_meta(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize DFlash2 `config.json` fields and `+1`-adjust `target_layer_ids`."""
    dcfg = cfg["dflash_config"]
    rp = cfg.get("rope_parameters") or {}
    rope_theta = cfg.get("rope_theta", rp.get("rope_theta", 10000000.0))
    target_layers = [int(i) + 1 for i in dcfg["target_layer_ids"]]
    return {
        "hidden_size": int(cfg["hidden_size"]),
        "num_layers": int(cfg["num_hidden_layers"]),
        "num_heads": int(cfg["num_attention_heads"]),
        "num_kv_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]),
        "intermediate_size": int(cfg["intermediate_size"]),
        "sliding_window": int(cfg.get("sliding_window", 2048)),
        "block_size": int(dcfg["block_size"]),
        "mask_token_id": int(dcfg["mask_token_id"]),
        "conv_kernel_size": int(dcfg["conv_kernel_size"]),
        "conv_group_size": int(dcfg["conv_group_size"]),
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "rope_theta": float(rope_theta),
        "target_layer_ids": target_layers,
    }


def build_kv_items(cfg: Mapping[str, Any]) -> list[tuple[str, int, Any]]:
    """Build ordered `(key, kv_type, value)` list for `.q4df` header."""
    m = _dflash2_meta(cfg)
    return [
        ("dflash2.hidden_size", F.KV_I64, m["hidden_size"]),
        ("dflash2.num_layers", F.KV_I64, m["num_layers"]),
        ("dflash2.num_heads", F.KV_I64, m["num_heads"]),
        ("dflash2.num_kv_heads", F.KV_I64, m["num_kv_heads"]),
        ("dflash2.head_dim", F.KV_I64, m["head_dim"]),
        ("dflash2.intermediate_size", F.KV_I64, m["intermediate_size"]),
        ("dflash2.sliding_window", F.KV_I64, m["sliding_window"]),
        ("dflash2.block_size", F.KV_I64, m["block_size"]),
        ("dflash2.mask_token_id", F.KV_I64, m["mask_token_id"]),
        ("dflash2.conv_kernel_size", F.KV_I64, m["conv_kernel_size"]),
        ("dflash2.conv_group_size", F.KV_I64, m["conv_group_size"]),
        ("dflash2.rms_norm_eps", F.KV_F64, m["rms_norm_eps"]),
        ("dflash2.rope_theta", F.KV_F64, m["rope_theta"]),
        ("dflash2.target_layer_ids", F.KV_I64_ARRAY, m["target_layer_ids"]),
    ]


def expected_tensor_specs(
    cfg: Mapping[str, Any],
    fmt: str = "i8t",
    *,
    vocab_size: int | None = None,
) -> list[tuple[str, int, tuple[int, ...]]]:
    """Return ordered `(name, encoding, dims)` specs expected in `.q4df`."""
    if fmt not in ("i8t", "i4t"):
        raise ValueError(f"unsupported DFlash2 format {fmt!r}; expected 'i8t' or 'i4t'")
    enc_lin = F.ENC_I8T if fmt == "i8t" else F.ENC_I4T
    m = _dflash2_meta(cfg)
    H = m["hidden_size"]
    L = m["num_layers"]
    Hq = m["num_heads"]
    Hkv = m["num_kv_heads"]
    D = m["head_dim"]
    FFN = m["intermediate_size"]
    taps = m["conv_kernel_size"]
    gs = m["conv_group_size"]
    if H % gs != 0:
        raise ValueError(f"hidden_size {H} must be divisible by conv_group_size {gs}")
    ng = H // gs
    n_taps = len(m["target_layer_ids"])

    specs: list[tuple[str, int, tuple[int, ...]]] = [
        ("fc.weight", enc_lin, (H, n_taps * H)),
        ("hidden_norm.weight", F.ENC_F32, (H,)),
        ("norm.weight", F.ENC_F32, (H,)),
    ]
    for l in range(L):
        lp = f"layers.{l}."
        specs.extend([
            (lp + "input_layernorm.weight", F.ENC_F32, (H,)),
            (lp + "post_attention_layernorm.weight", F.ENC_F32, (H,)),
            (lp + "self_attn.q_proj.weight", enc_lin, (Hq * D, H)),
            (lp + "self_attn.k_proj.weight", enc_lin, (Hkv * D, H)),
            (lp + "self_attn.v_proj.weight", enc_lin, (Hkv * D, H)),
            (lp + "self_attn.o_proj.weight", enc_lin, (H, Hq * D)),
            (lp + "self_attn.q_norm.weight", F.ENC_F32, (D,)),
            (lp + "self_attn.k_norm.weight", F.ENC_F32, (D,)),
            (lp + "attention_conv.base_kernel", F.ENC_F32, (2, taps, H)),
            (lp + "attention_conv.kernel_projection.weight", enc_lin, (2 * taps * ng, H)),
            (lp + "mlp_conv.base_kernel", F.ENC_F32, (2, taps, H)),
            (lp + "mlp_conv.kernel_projection.weight", enc_lin, (2 * taps * ng, H)),
            (lp + "mlp.gate_proj.weight", enc_lin, (FFN, H)),
            (lp + "mlp.up_proj.weight", enc_lin, (FFN, H)),
            (lp + "mlp.down_proj.weight", enc_lin, (H, FFN)),
        ])
    if vocab_size is not None:
        specs.append(("lm_head.weight", enc_lin, (int(vocab_size), H)))
    return specs


def _tensor_entry(name: str, enc: int, dims: tuple[int, ...]) -> F.TensorEntry:
    params, nbytes = F.encoding_params(enc, dims)
    return F.TensorEntry(name, enc, dims, params, nbytes, 0, 0)


def convert_dflash2_source(
    source: C.Source,
    cfg: Mapping[str, Any],
    out_path: str,
    *,
    fmt: str = "i8t",
    method: str = "clip_ls",
    lm_head_source: C.Source | None = None,
) -> dict[str, Any]:
    """Convert an in-memory or safetensors `C.Source` into `.q4df` at `out_path`."""
    vocab_size: int | None = None
    refs: dict[str, C.TensorRef] = dict(source.tensors)
    if lm_head_source is not None:
        if "lm_head.weight" not in lm_head_source.tensors:
            raise KeyError("missing 'lm_head.weight' in lm_head_source")
        lm_ref = lm_head_source.tensors["lm_head.weight"]
        lm_shape = tuple(int(d) for d in lm_ref.shape)
        if len(lm_shape) != 2 or lm_shape[1] != int(cfg["hidden_size"]):
            raise ValueError(f"lm_head.weight: shape {lm_shape} != (*, {cfg['hidden_size']})")
        vocab_size = lm_shape[0]
        refs["lm_head.weight"] = lm_ref

    specs = expected_tensor_specs(cfg, fmt=fmt, vocab_size=vocab_size)
    missing = [name for name, _, _ in specs if name not in refs]
    if missing:
        raise KeyError(f"missing tensors in DFlash2 source: {missing[:5]}" + (f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""))
    for name, _, dims in specs:
        got_dims = tuple(int(d) for d in refs[name].shape)
        if got_dims != dims:
            raise ValueError(f"{name}: shape {got_dims} != expected {dims}")

    kv_items = build_kv_items(cfg)
    entries = [_tensor_entry(name, enc, dims) for name, enc, dims in specs]
    spec = F.QuantSpec(method=method)

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    writer = F._OneFile(out_path, F.KIND_WEIGHTS, kv_items, entries)
    t0 = time.time()
    try:
        for entry in entries:
            ref = refs[entry.name]
            if entry.encoding == F.ENC_F32:
                arr = np.asarray(ref.read(0, ref.shape[0]), dtype=np.float32)
                writer.write_tensor(entry, [F.encode_raw(arr, F.ENC_F32)])
            else:
                layout = F.TILES[entry.encoding]
                chunk = 4096 if entry.name == "lm_head.weight" else 256
                writer.write_tensor(entry, F.quantized_tile_record(ref, layout, entry.params, spec, row_chunk=chunk))
        pair_id = F.fnv1a64(writer.kv + F.pack_table(writer.entries))
        writer.finish(pair_id)
    except BaseException:
        writer.abort()
        raise

    return {
        "out": out_path,
        "format": fmt,
        "tensors": len(entries),
        "file_bytes": writer.file_bytes,
        "pair_id": pair_id,
        "elapsed_s": time.time() - t0,
    }


def convert_dflash2_dir(
    src_dir: str,
    out_path: str,
    *,
    fmt: str = "i8t",
    method: str = "clip_ls",
    lm_head_from: str | None = None,
) -> dict[str, Any]:
    """Convert a DFlash2 directory (`config.json` + `*.safetensors`) into `.q4df`."""
    with open(os.path.join(src_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    source = C.Source.from_safetensors_dir(src_dir)
    lm_head_source = C.Source.from_safetensors_dir(lm_head_from) if lm_head_from else None
    return convert_dflash2_source(source, cfg, out_path, fmt=fmt, method=method, lm_head_source=lm_head_source)


def _read_q4df_numpy(q4df_path: str) -> tuple[dict[str, Any], dict[str, np.ndarray], F.Q4File]:
    """Read and dequantize `.q4df` into `{name: np.ndarray}` + reconstructed config dict (numpy-only)."""
    qf = F.Q4File(q4df_path)
    if qf.kind != F.KIND_WEIGHTS:
        raise ValueError(f"{q4df_path}: expected KIND_WEIGHTS ({F.KIND_WEIGHTS}), got {qf.kind}")
    bad = qf.verify_crc()
    if bad:
        raise ValueError(f"{q4df_path}: CRC mismatch on {bad}")

    weights = {name: np.ascontiguousarray(qf.dequantize(name)) for name in qf.tensors}
    cfg = {
        "hidden_size": int(qf.kv["dflash2.hidden_size"]),
        "num_hidden_layers": int(qf.kv["dflash2.num_layers"]),
        "num_attention_heads": int(qf.kv["dflash2.num_heads"]),
        "num_key_value_heads": int(qf.kv["dflash2.num_kv_heads"]),
        "head_dim": int(qf.kv["dflash2.head_dim"]),
        "intermediate_size": int(qf.kv["dflash2.intermediate_size"]),
        "sliding_window": int(qf.kv["dflash2.sliding_window"]),
        "rms_norm_eps": float(qf.kv["dflash2.rms_norm_eps"]),
        "rope_theta": float(qf.kv["dflash2.rope_theta"]),
        "is_causal": True,
        "dflash_config": {
            "block_size": int(qf.kv["dflash2.block_size"]),
            # KV stores +1-adjusted tap layer indices; store back minus-1 for HF-style config compatibility.
            "target_layer_ids": [int(x) - 1 for x in qf.kv["dflash2.target_layer_ids"]],
            "mask_token_id": int(qf.kv["dflash2.mask_token_id"]),
            "conv_kernel_size": int(qf.kv["dflash2.conv_kernel_size"]),
            "conv_group_size": int(qf.kv["dflash2.conv_group_size"]),
            "selector_rank": 0,
            "selector_top_k": 1,
        },
    }
    if "lm_head.weight" in qf.tensors:
        cfg["vocab_size"] = int(qf.tensors["lm_head.weight"].dims[0])
    return cfg, weights, qf


def load_dequantized_weights(q4df_path: str, *, device: str = "cpu", dtype_name: str = "f32"):
    """Read and dequantize `.q4df` into `{name: torch.Tensor}` + reconstructed config dict (for testing/eval)."""
    import torch

    cfg, weights_np, qf = _read_q4df_numpy(q4df_path)
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    weights = {name: torch.from_numpy(arr).to(device=device, dtype=dtype) for name, arr in weights_np.items()}
    if "lm_head.weight" in qf.tensors:
        cfg["vocab_size"] = int(qf.tensors["lm_head.weight"].dims[0])
    return cfg, weights, qf


def run_self_test() -> int:
    """Synthetic CPU round-trip conversion + dequantized DFlash2Draft parity self-test."""
    rng = np.random.default_rng(7)
    H, Hq, Hkv, D, FFN, V, B, L = 128, 4, 2, 64, 256, 256, 8, 2
    taps, gs = 2, 16
    ng = H // gs
    cfg = {
        "hidden_size": H,
        "vocab_size": V,
        "num_hidden_layers": L,
        "num_attention_heads": Hq,
        "num_key_value_heads": Hkv,
        "head_dim": D,
        "intermediate_size": FFN,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e7,
        "sliding_window": 32,
        "is_causal": True,
        "dflash_config": {
            "block_size": B,
            "target_layer_ids": [1, 3, 5, 7, 9],
            "mask_token_id": V - 1,
            "conv_kernel_size": taps,
            "conv_group_size": gs,
            "selector_rank": 16,
            "selector_top_k": 4,
        },
    }
    sd = {
        "fc.weight": (rng.standard_normal((H, 5 * H)) * 0.05).astype(np.float32),
        "hidden_norm.weight": np.ones(H, dtype=np.float32),
        "norm.weight": np.ones(H, dtype=np.float32),
        "candidate_selector.hidden_projection.weight": (rng.standard_normal((16, H)) * 0.05).astype(np.float32),
        "candidate_selector.predecessor_codebook": (rng.standard_normal((V, 16)) * 0.05).astype(np.float32),
        "candidate_selector.successor_codebook": (rng.standard_normal((V, 16)) * 0.05).astype(np.float32),
    }
    for l in range(L):
        lp = f"layers.{l}."
        sd[lp + "input_layernorm.weight"] = np.ones(H, dtype=np.float32)
        sd[lp + "post_attention_layernorm.weight"] = np.ones(H, dtype=np.float32)
        sd[lp + "self_attn.q_proj.weight"] = (rng.standard_normal((Hq * D, H)) * 0.05).astype(np.float32)
        sd[lp + "self_attn.k_proj.weight"] = (rng.standard_normal((Hkv * D, H)) * 0.05).astype(np.float32)
        sd[lp + "self_attn.v_proj.weight"] = (rng.standard_normal((Hkv * D, H)) * 0.05).astype(np.float32)
        sd[lp + "self_attn.o_proj.weight"] = (rng.standard_normal((H, Hq * D)) * 0.05).astype(np.float32)
        sd[lp + "self_attn.q_norm.weight"] = np.ones(D, dtype=np.float32)
        sd[lp + "self_attn.k_norm.weight"] = np.ones(D, dtype=np.float32)
        sd[lp + "attention_conv.base_kernel"] = (rng.standard_normal((2, taps, H)) * 0.1).astype(np.float32)
        sd[lp + "attention_conv.kernel_projection.weight"] = (rng.standard_normal((2 * taps * ng, H)) * 0.05).astype(np.float32)
        sd[lp + "mlp_conv.base_kernel"] = (rng.standard_normal((2, taps, H)) * 0.1).astype(np.float32)
        sd[lp + "mlp_conv.kernel_projection.weight"] = (rng.standard_normal((2 * taps * ng, H)) * 0.05).astype(np.float32)
        sd[lp + "mlp.gate_proj.weight"] = (rng.standard_normal((FFN, H)) * 0.05).astype(np.float32)
        sd[lp + "mlp.up_proj.weight"] = (rng.standard_normal((FFN, H)) * 0.05).astype(np.float32)
        sd[lp + "mlp.down_proj.weight"] = (rng.standard_normal((H, FFN)) * 0.05).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="q4df_test_") as tmp:
        out_i8 = os.path.join(tmp, "tiny-i8.q4df")
        info = convert_dflash2_source(C.Source.from_state_dict(sd), cfg, out_i8, fmt="i8t")
        cfg_np, w_np, qf = _read_q4df_numpy(out_i8)
        assert list(qf.kv["dflash2.target_layer_ids"]) == [2, 4, 6, 8, 10]
        assert not any(k.startswith("candidate_selector.") for k in qf.tensors)
        assert np.array_equal(w_np["layers.0.attention_conv.base_kernel"], sd["layers.0.attention_conv.base_kernel"])
        assert float(np.max(np.abs(w_np["fc.weight"] - sd["fc.weight"]))) < 5e-3

        try:
            import torch
            import q4dflash2_spike as SP
        except ImportError:
            print(f"[self-test] PASS (numpy round-trip; torch forward parity skipped): "
                  f"tensors={info['tensors']}, bytes={info['file_bytes']}")
            return 0

        torch.manual_seed(42)
        cfg_q, w_q, _ = load_dequantized_weights(out_i8, device="cpu", dtype_name="f32")
        w_ref = {k: torch.from_numpy(v.copy()) for k, v in sd.items() if not k.startswith("candidate_selector.")}
        d_ref = SP.DFlash2Draft(cfg, w_ref, torch.device("cpu"), torch.float32)
        d_q = SP.DFlash2Draft(cfg_q, w_q, torch.device("cpu"), torch.float32)
        aux = torch.randn(12, 5 * H, dtype=torch.float32) * 0.1
        blk = torch.randn(B, H, dtype=torch.float32) * 0.1
        with torch.no_grad():
            d_ref.append_context(aux, 0)
            d_q.append_context(aux, 0)
            hs_ref = d_ref.forward_block(blk, start_pos=12)
            hs_q = d_q.forward_block(blk, start_pos=12)
        max_diff = float((hs_ref - hs_q).abs().max().item())
        rel_l2 = float((hs_ref - hs_q).norm() / hs_ref.norm())
        cos = float(torch.nn.functional.cosine_similarity(hs_ref.reshape(1, -1), hs_q.reshape(1, -1)).item())
        assert rel_l2 < 0.05 and cos > 0.998 and max_diff < 0.25, (
            f"unexpected i8t round-trip forward drift: rel_l2={rel_l2:.4f}, cos={cos:.5f}, max_diff={max_diff:.4f}"
        )
        print(f"[self-test] PASS: tensors={info['tensors']}, bytes={info['file_bytes']}, "
              f"rel_l2={rel_l2:.5f}, cos={cos:.5f}, max_hs_diff={max_diff:.5f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="Run synthetic CPU round-trip + parity self-test")
    ap.add_argument("--src", default=None, help="Local DFlash2 directory (with config.json + model.safetensors)")
    ap.add_argument("--repo", default="RadixArk/Qwen4-35B-A3B-Dflash2", help="HF repo to download if --src omitted")
    ap.add_argument("--cache-dir", default=None, help="Optional cache directory for HF download")
    ap.add_argument("--out", default=None, help="Output .q4df path")
    ap.add_argument("--format", default="i8t", choices=("i8t", "i4t"), help="Linear quantization encoding (default: i8t)")
    ap.add_argument("--method", default="clip_ls", help="Tile quantization search method (default: clip_ls)")
    ap.add_argument("--lm-head-from", default=None,
                    help="Optional target safetensors dir to quantize and embed `lm_head.weight` as final tensor")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.out:
        ap.error("--out is required unless --self-test is set")

    if args.src:
        src_dir = args.src
    else:
        import q4dflash2_spike as SP
        src_dir = str(SP.resolve_draft_dir(args.repo, None, args.cache_dir))

    res = convert_dflash2_dir(src_dir, args.out, fmt=args.format, method=args.method, lm_head_from=args.lm_head_from)
    print(f"wrote {res['out']}: fmt={res['format']}, tensors={res['tensors']}, "
          f"bytes={res['file_bytes']:,} ({res['file_bytes'] / 1e6:.2f} MB), "
          f"pair_id={res['pair_id']:#x}, {res['elapsed_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
