#!/usr/bin/env python3
"""q4gptq.py: offline GPTQ + exact up_proj->down_proj scaling into `i4t` expert banks.

Streams calibration sequences one layer at a time over `weights/official` BF16 (using a memmap
activation buffer so peak RAM stays under ~10 GB on the 64 GB Orin), accumulates per-expert Hessians
H = X^T X on the active device for `gate_up_proj` and `down_proj`, applies optional exact `up -> down`
activation scaling (clamped in [0.25, 4.0], never touching `gate`), solves Cholesky-damped GPTQ into
`i4t` (batched in PyTorch when running on CUDA/torch), and writes the requantized banks into a copy of
`--base` (preserving `pair_id` so the base `.q4t` stays paired).

    python convert/q4gptq.py --src weights/official --base weights/q4/tiles-v1.q4w \\
        --out weights/q4/tiles-v1-gptq.q4w --tokens-file calib_tokens.npy --up-down-scale
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
for _p in (str(HERE), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q4convert as C  # noqa: E402
import q4eval_kl as KL  # noqa: E402
import q4format as F  # noqa: E402
import q4requant as R  # noqa: E402

G = F.TILE_GROUP


def apply_up_down_scale(
    gu_w: np.ndarray,
    dn_w: np.ndarray,
    act_rms: np.ndarray,
    *,
    power: float = 0.5,
    clamp_range: tuple[float, float] = (0.25, 4.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale ONLY the `up` half of `gate_up_proj` [2*mi, hid] by `s` and `down_proj` [hid, mi] cols by `1/s`.

    Because `act = silu(gate) * up` is linear in `up`, scaling `up` rows by `s` and `down` columns by `1/s`
    is mathematically exact while balancing `down_proj` column magnitudes without altering `fp16` dynamic
    range aggressively (`s` clamped to `[0.25, 4.0]`).
    """
    mi = dn_w.shape[1]
    if gu_w.shape[0] != 2 * mi:
        raise ValueError(f"gate_up rows {gu_w.shape[0]} != 2 * down cols {2 * mi}")
    act_r = np.maximum(np.asarray(act_rms, dtype=np.float32), 1e-6)
    w_r = np.maximum(np.sqrt(np.mean(np.square(dn_w, dtype=np.float32), axis=0)), 1e-6)
    s = (act_r ** power) / (w_r ** (1.0 - power))
    med = float(np.median(s))
    if med > 0:
        s = s / med
    lo, hi = clamp_range
    s = np.clip(s, lo, hi).astype(np.float32)

    gu_scaled = np.array(gu_w, dtype=np.float32, copy=True)
    gu_scaled[mi:, :] *= s[:, None]
    dn_scaled = np.array(dn_w, dtype=np.float32, copy=True)
    dn_scaled /= s[None, :]
    return gu_scaled, dn_scaled, s


def _cholesky_hinv_upper(H: np.ndarray, percdamp: float = 0.01) -> np.ndarray | None:
    """Return upper-triangular Cholesky factor of `(H + damp * I)^{-1}` (float64), or None if singular."""
    cols = H.shape[0]
    Hd = np.array(H, dtype=np.float64, copy=True)
    Hd = 0.5 * (Hd + Hd.T)
    diag = np.diag(Hd)
    dead = diag <= 0
    if dead.all():
        return None
    if dead.any():
        Hd[dead, dead] = 1.0
    mean_diag = float(np.mean(np.maximum(diag, 0.0)))
    for mult in (1.0, 4.0, 16.0, 64.0):
        damp = percdamp * mult * max(mean_diag, 1e-8)
        A = Hd.copy()
        A[np.diag_indices(cols)] += damp
        try:
            L = np.linalg.cholesky(A)
            Linv = np.linalg.solve(L, np.eye(cols, dtype=np.float64))
            Hinv = Linv.T @ Linv
            U = np.linalg.cholesky(Hinv).T
            if np.isfinite(U).all():
                return U
        except np.linalg.LinAlgError:
            continue
    return None


def gptq_quantize_matrix(
    W_in: np.ndarray,
    H: np.ndarray | None,
    layout: F.TileLayout,
    spec: F.QuantSpec,
    *,
    percdamp: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `W_in` [rows, cols] into `i4t`/`i8t` `(scales f16 [rows, cols//128], q i8 [rows, cols])`.

    Uses Cholesky-damped GPTQ column compensation per 128-column scale group, computing each group's
    `clip_ls` scale on the already-compensated group weights right before rounding its columns.
    Falls back to unweighted `F.quantize_tiles` when `H` is None or degenerate.
    """
    rows, cols = W_in.shape
    if cols % G != 0:
        raise ValueError(f"cols {cols} must be a multiple of {G}")
    if H is None:
        return F.quantize_tiles(W_in, layout, spec)

    U = _cholesky_hinv_upper(H, percdamp=percdamp)
    if U is None:
        return F.quantize_tiles(W_in, layout, spec)

    W = np.array(W_in, dtype=np.float32, copy=True)
    n_groups = cols // G
    scales = np.empty((rows, n_groups), dtype=np.float16)
    q_all = np.empty((rows, cols), dtype=np.int8)
    cw_diag = np.maximum(np.diag(H).astype(np.float32), 1e-8)

    for g in range(n_groups):
        c0, c1 = g * G, (g + 1) * G
        Wg = W[:, c0:c1]
        if not np.isfinite(Wg).all():
            return F.quantize_tiles(W_in, layout, spec)
        cw = np.tile(cw_diag[c0:c1], (rows, 1))
        sg, _ = F._search(Wg, layout.lo, layout.hi, spec, np.float16, cw=cw)
        scales[:, g] = sg
        s32 = sg.astype(np.float32)
        zero = s32 == 0
        safe_s = np.where(zero, np.float32(1.0), s32)

        Err = np.zeros((rows, G), dtype=np.float32)
        Ug = U[c0:c1, c0:c1].astype(np.float32)
        for j in range(G):
            col_w = Wg[:, j]
            q = np.rint(col_w / safe_s)
            np.clip(q, layout.lo, layout.hi, out=q)
            q[zero] = 0.0
            q_all[:, c0 + j] = q.astype(np.int8)
            w_hat = q * s32
            d = float(Ug[j, j])
            err = (col_w - w_hat) / d if d != 0.0 else np.zeros(rows, dtype=np.float32)
            Err[:, j] = err
            if j + 1 < G:
                Wg[:, j + 1:] -= err[:, None] * Ug[j, j + 1:][None, :]

        if c1 < cols:
            W[:, c1:] -= Err @ U[c0:c1, c1:].astype(np.float32)

    return scales, q_all


def _search_clip_ls_torch(w, cw, lo: int, hi: int, spec: F.QuantSpec):
    """Exact PyTorch port of `q4format._search(..., np.float16, cw=cw)` operating over [..., G]."""
    import torch
    f16_max = torch.finfo(torch.float16).max
    amax = w.abs().amax(dim=-1)
    hi_f = float(hi)

    sum_dtype = torch.float64 if w.device.type == "cpu" else torch.float32

    def pair(prop):
        s16 = torch.clamp(prop, max=f16_max).to(torch.float16)
        s32 = s16.float()
        zero = s32 == 0
        safe = torch.where(zero, torch.ones_like(s32), s32)
        q = torch.round(w / safe.unsqueeze(-1)).clamp(lo, hi)
        q = torch.where(zero.unsqueeze(-1), torch.zeros_like(q), q)
        d = w - q * s32.unsqueeze(-1)
        err = (cw * d * d).sum(dim=-1, dtype=sum_dtype) if cw is not None else (d * d).sum(dim=-1, dtype=sum_dtype)
        return s16, q, err

    best_s = best_q = best_err = None
    for ratio in spec.ratios():
        s16, q, err = pair((amax * float(ratio)) / hi_f)
        if best_err is None:
            best_s, best_q, best_err = s16, q, err
        else:
            better = err < best_err
            if better.any():
                best_s = torch.where(better, s16, best_s)
                best_q = torch.where(better.unsqueeze(-1), q, best_q)
                best_err = torch.where(better, err, best_err)

    for _ in range(spec.refinements()):
        qf = best_q.float()
        if cw is None:
            num = (w * qf).sum(dim=-1, dtype=sum_dtype)
            den = (qf * qf).sum(dim=-1, dtype=sum_dtype)
        else:
            num = (cw * w * qf).sum(dim=-1, dtype=sum_dtype)
            den = (cw * qf * qf).sum(dim=-1, dtype=sum_dtype)
        some = den > 0
        fitted = torch.where(some, (num / den.clamp(min=1e-30)).float(), best_s.float())
        s16, q, err = pair(fitted)
        better = err < best_err
        if better.any():
            best_s = torch.where(better, s16, best_s)
            best_q = torch.where(better.unsqueeze(-1), q, best_q)
            best_err = torch.where(better, err, best_err)

    return best_s, best_q.to(torch.int8)


def _cholesky_hinv_upper_batch_torch(H_batch, percdamp: float = 0.01):
    """Batched PyTorch Cholesky inverse upper factor on [B, cols, cols] (FP32 on CUDA to avoid sm_87 1/64 FP64)."""
    import torch
    bsz, cols, _ = H_batch.shape
    work_dtype = torch.float64 if H_batch.device.type == "cpu" else torch.float32
    for dt in ((work_dtype,) if work_dtype == torch.float64 else (torch.float32, torch.float64)):
        Hd = 0.5 * (H_batch.to(dt) + H_batch.to(dt).transpose(-1, -2))
        diag = torch.diagonal(Hd, dim1=-2, dim2=-1)
        eye = torch.eye(cols, device=Hd.device, dtype=dt)
        dead = diag <= 0
        if dead.any():
            Hd = Hd + torch.diag_embed(dead.to(dt))
        mean_diag = torch.clamp(diag, min=0.0).mean(dim=-1).clamp(min=1e-8)

        for mult in (1.0, 4.0, 16.0, 64.0):
            damp = (percdamp * mult * mean_diag)[:, None, None] * eye[None]
            try:
                L = torch.linalg.cholesky(Hd + damp)
                Linv = torch.linalg.solve_triangular(L, eye.expand(bsz, cols, cols), upper=False)
                Hinv = Linv.transpose(-1, -2) @ Linv
                U = torch.linalg.cholesky(Hinv).transpose(-1, -2).contiguous()
                if torch.isfinite(U).all():
                    return U.float()
            except RuntimeError:
                continue
    return None


def gptq_quantize_bank_torch(
    W_bank: np.ndarray,
    H_bank,
    active_mask: np.ndarray,
    layout: F.TileLayout,
    spec: F.QuantSpec,
    device: str,
    *,
    percdamp: float = 0.01,
    expert_chunk: int = 64,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Batched PyTorch GPTQ over a 3-D expert bank `[E, rows, cols]` on `device`."""
    import torch
    ne, rows, cols = W_bank.shape
    n_groups = cols // G
    scales_out: list[np.ndarray | None] = [None] * ne
    q_out: list[np.ndarray | None] = [None] * ne

    active_idx = [e for e in range(ne) if active_mask[e]]
    for e in range(ne):
        if not active_mask[e]:
            scales_out[e], q_out[e] = F.quantize_tiles(W_bank[e], layout, spec)

    with torch.no_grad():
        for a in range(0, len(active_idx), expert_chunk):
            ids = active_idx[a:a + expert_chunk]
            bsz = len(ids)
            Wb = torch.from_numpy(np.ascontiguousarray(W_bank[ids], dtype=np.float32)).to(device=device)
            Hb = H_bank[ids].to(device=device, dtype=torch.float32) if torch.is_tensor(H_bank) else torch.from_numpy(np.asarray(H_bank[ids], dtype=np.float32)).to(device=device)
            U = _cholesky_hinv_upper_batch_torch(Hb, percdamp=percdamp)
            if U is None:
                for idx_local, e in enumerate(ids):
                    h_np = Hb[idx_local].cpu().numpy()
                    scales_out[e], q_out[e] = gptq_quantize_matrix(W_bank[e], h_np, layout, spec, percdamp=percdamp)
                continue

            cw_diag = torch.clamp(torch.diagonal(Hb, dim1=-2, dim2=-1), min=1e-8)
            sb = torch.empty((bsz, n_groups, rows), device=device, dtype=torch.float16)
            qb = torch.empty((bsz, rows, cols), device=device, dtype=torch.int8)

            for g in range(n_groups):
                c0, c1 = g * G, (g + 1) * G
                Wg = Wb[:, :, c0:c1]
                cw = cw_diag[:, None, c0:c1].expand(bsz, rows, G)
                sg, _ = _search_clip_ls_torch(Wg, cw, layout.lo, layout.hi, spec)
                sb[:, g, :] = sg
                s32 = sg.float()
                zero = s32 == 0
                safe_s = torch.where(zero, torch.ones_like(s32), s32)

                Err = torch.zeros((bsz, rows, G), device=device, dtype=torch.float32)
                Ug = U[:, c0:c1, c0:c1]
                for j in range(G):
                    col_w = Wg[:, :, j]
                    q = torch.round(col_w / safe_s).clamp(layout.lo, layout.hi)
                    q = torch.where(zero, torch.zeros_like(q), q)
                    qb[:, :, c0 + j] = q.to(torch.int8)
                    d = Ug[:, j, j].unsqueeze(-1)
                    err = torch.where(d != 0.0, (col_w - q * s32) / torch.where(d != 0.0, d, torch.ones_like(d)), torch.zeros_like(col_w))
                    Err[:, :, j] = err
                    if j + 1 < G:
                        Wg[:, :, j + 1:] -= err.unsqueeze(-1) * Ug[:, j, j + 1:].unsqueeze(1)

                if c1 < cols:
                    Wb[:, :, c1:] -= torch.bmm(Err, U[:, c0:c1, c1:])

            sb_np = sb.transpose(1, 2).cpu().numpy()  # [bsz, rows, n_groups]
            qb_np = qb.cpu().numpy()
            for idx_local, e in enumerate(ids):
                if not np.isfinite(sb_np[idx_local]).all():
                    scales_out[e], q_out[e] = F.quantize_tiles(W_bank[e], layout, spec)
                else:
                    scales_out[e], q_out[e] = sb_np[idx_local], qb_np[idx_local]

    return scales_out, q_out  # type: ignore[return-value]


def _write_bank_into_q4w(fd: int, entry: F.TensorEntry, scales_list: list[np.ndarray],
                         q_list: list[np.ndarray]) -> int:
    """Pack and write a 3-D expert bank into `fd` at `entry.data_offset`, returning updated crc32."""
    layout = F.TILES[entry.encoding]
    n_mat, rows, cols = F.mat_shape(entry.dims)
    pos = entry.data_offset
    crc = 0
    for m in range(n_mat):
        def read_codes(a, b, m=m):
            return q_list[m][a:b], scales_list[m][a:b]

        for piece in F.tile_record(layout, rows, cols, entry.params, read_codes, row_chunk=max(16, rows)):
            if piece:
                os.pwrite(fd, piece, pos)
                crc = zlib.crc32(piece, crc)
                pos += len(piece)
    if pos - entry.data_offset != entry.data_bytes:
        raise RuntimeError(f"{entry.name}: wrote {pos - entry.data_offset} != {entry.data_bytes}")
    return crc & 0xFFFFFFFF


def run_gptq(
    src_dir: str | C.Source,
    config: dict | None,
    base_q4w: str,
    out_q4w: str,
    cal_seqs: list[np.ndarray],
    *,
    device: str = "auto",
    dtype_name: str = "bf16",
    up_down_scale: bool = False,
    percdamp: float = 0.01,
    layers_only: set[int] | None = None,
) -> dict:
    """Stream calibration sequences layer-by-layer, compute per-expert Hessians, and write GPTQ `i4t` into `out_q4w`."""
    import shutil
    import torch

    if isinstance(src_dir, C.Source):
        source = src_dir
        if config is None:
            raise ValueError("config is required when passing a Source")
    else:
        source = C.Source.from_safetensors_dir(src_dir)
        if config is None:
            with open(os.path.join(src_dir, "config.json"), "r", encoding="utf-8") as f:
                config = json.load(f)

    c = C.normalize_config(config)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    np_dtype = np.float32  # stored as f32 in temp memmap to stay portable without ml_dtypes

    base = F.Q4File(base_q4w)
    shutil.copyfile(base_q4w, out_q4w)

    hc, hid, eps = c["hc_count"], c["hidden_size"], c["rms_norm_eps"]
    ne, mi = c["num_experts"], c["moe_intermediate"]
    n_seq = len(cal_seqs)
    seq_len = len(cal_seqs[0])
    if any(len(s) != seq_len for s in cal_seqs):
        raise ValueError("all calibration sequences must have identical length")

    inv_freq = torch.from_numpy(C.rope_inv_freq(c["rope_theta"], c["rotary_dim"])).to(device=device, dtype=torch.float32)
    pos_idx = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None]
    angles = pos_idx * inv_freq[None, :]
    cos, sin = torch.cos(angles), torch.sin(angles)

    spec = F.QuantSpec(method="clip_ls")
    layout = F.TILES[F.ENC_I4T]
    fd = os.open(out_q4w, os.O_WRONLY)
    changed = 0

    with tempfile.TemporaryDirectory(prefix="q4gptq_") as tmpdir:
        h_path = os.path.join(tmpdir, "streams.bin")
        h_buf = np.memmap(h_path, dtype=np_dtype, mode="w+", shape=(n_seq, seq_len, hc, hid))
        emb_ref = source.tensors["embed_tokens.weight"]
        for s_i, seq in enumerate(cal_seqs):
            emb = KL._read_rows_from_ref(emb_ref, seq)
            h_buf[s_i] = np.broadcast_to(emb[:, None, :], (seq_len, hc, hid))
        h_buf.flush()

        try:
            for layer in range(c["num_layers"]):
                t0 = time.time()
                p = f"layers.{layer}."
                collect = layers_only is None or layer in layers_only
                H_gu = torch.zeros((ne, hid, hid), device=device, dtype=torch.float32) if collect else None
                H_dn = torch.zeros((ne, mi, mi), device=device, dtype=torch.float32) if collect else None
                act_sum2 = torch.zeros((ne, mi), device=device, dtype=torch.float32) if collect else None
                act_cnt = np.zeros(ne, dtype=np.int64) if collect else None

                def on_moe(_layer_idx, _x, hmid_by_expert):
                    if not collect:
                        return
                    for e, (xe, hm) in hmid_by_expert.items():
                        x_f = xe.float()
                        h_f = hm.float()
                        H_gu[e].addmm_(x_f.t(), x_f)
                        H_dn[e].addmm_(h_f.t(), h_f)
                        act_sum2[e] += (h_f * h_f).sum(dim=0)
                        act_cnt[e] += h_f.shape[0]

                with torch.no_grad():
                    hc_a_n = KL._load_torch_tensor(source.tensors[p + "attn_hyper_connection.hc_norm.weight"], device, dtype, plus_one=True)
                    hc_a_d = KL._load_torch_tensor(source.tensors[p + "attn_hyper_connection.input_mix_weight_down.weight"], device, dtype)
                    hc_a_u = KL._load_torch_tensor(source.tensors[p + "attn_hyper_connection.input_mix_weight_up.weight"], device, dtype)
                    hc_a_i = KL._load_torch_tensor(source.tensors[p + "attn_hyper_connection.block_inject_weight.weight"], device, dtype)
                    hc_m_n = KL._load_torch_tensor(source.tensors[p + "mlp_hyper_connection.hc_norm.weight"], device, dtype, plus_one=True)
                    hc_m_d = KL._load_torch_tensor(source.tensors[p + "mlp_hyper_connection.input_mix_weight_down.weight"], device, dtype)
                    hc_m_u = KL._load_torch_tensor(source.tensors[p + "mlp_hyper_connection.input_mix_weight_up.weight"], device, dtype)
                    hc_m_i = KL._load_torch_tensor(source.tensors[p + "mlp_hyper_connection.block_inject_weight.weight"], device, dtype)

                    for s_i, seq in enumerate(cal_seqs):
                        H = torch.from_numpy(np.array(h_buf[s_i], copy=True)).to(device=device, dtype=dtype)
                        if layer in c["ple_layers"]:
                            H = H + KL._ple_forward(c, source, layer, seq, H, device, dtype)
                        x, inj = KL._hc_read(H, hc_a_n, hc_a_d, hc_a_u, hc_a_i, hc, hid, eps)
                        if c["layer_types"][layer] == C.LAYER_LINEAR:
                            y = KL._deltanet_forward(c, source, layer, x, device, dtype)
                        else:
                            y = KL._sparse_attn_forward(c, source, layer, x, cos, sin, device, dtype)
                        H = H + y.unsqueeze(1) * inj.unsqueeze(-1)
                        x, inj = KL._hc_read(H, hc_m_n, hc_m_d, hc_m_u, hc_m_i, hc, hid, eps)
                        y = KL._moe_forward(c, source, layer, x, device, dtype, on_moe=on_moe)
                        H = H + y.unsqueeze(1) * inj.unsqueeze(-1)
                        h_buf[s_i] = H.float().cpu().numpy()
                h_buf.flush()

                if collect:
                    gu_name = p + "mlp.experts.gate_up_proj"
                    dn_name = p + "mlp.experts.down_proj"
                    gu_bank = np.array(source.tensors[gu_name].read(0, ne), dtype=np.float32, copy=True)
                    dn_bank = np.array(source.tensors[dn_name].read(0, ne), dtype=np.float32, copy=True)
                    active_mask = act_cnt > 0
                    if up_down_scale:
                        sum2_np = act_sum2.cpu().numpy()
                        s_scale = torch.ones((ne, mi), device=device, dtype=torch.float32)
                        for e in range(ne):
                            cnt = act_cnt[e]
                            if cnt > 0:
                                rms = np.sqrt(sum2_np[e] / cnt)
                                gu_bank[e], dn_bank[e], s_vec = apply_up_down_scale(gu_bank[e], dn_bank[e], rms)
                                s_scale[e] = torch.from_numpy(s_vec).to(device=device)
                        H_dn *= s_scale[:, :, None] * s_scale[:, None, :]

                    gu_scales, gu_q = gptq_quantize_bank_torch(
                        gu_bank, H_gu, active_mask, layout, spec, device, percdamp=percdamp,
                    )
                    dn_scales, dn_q = gptq_quantize_bank_torch(
                        dn_bank, H_dn, active_mask, layout, spec, device, percdamp=percdamp,
                    )
                    del gu_bank, dn_bank

                    for tname, sl, ql in ((gu_name, gu_scales, gu_q), (dn_name, dn_scales, dn_q)):
                        entry = base.tensors[tname]
                        if entry.encoding != F.ENC_I4T:
                            raise ValueError(f"{tname}: expected i4t, got {F.ENC_NAMES[entry.encoding]}")
                        crc = _write_bank_into_q4w(fd, entry, sl, ql)
                        changed += int(crc != entry.crc32)
                        entry.crc32 = crc
                    print(f"  layer {layer:2d}: {time.time() - t0:.1f}s (experts active {int(active_mask.sum())}/{ne})", flush=True)

                del H_gu, H_dn, act_sum2, act_cnt
                if device == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
        finally:
            os.close(fd)

    mode_tag = "gptq-awq" if up_down_scale else "gptq"
    R._write_metadata(out_q4w, base, mode_tag, None)
    return {"changed": changed, "mode": mode_tag, "out": out_q4w}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="official BF16 safetensors dir")
    ap.add_argument("--base", required=True, help="base .q4w (tiles-v1.q4w)")
    ap.add_argument("--out", required=True, help="output .q4w")
    ap.add_argument("--tokens-file", required=True, help="calibration token IDs (.npy int32 or whitespace text)")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-seqs", type=int, default=8, help="0 = use all complete sequences")
    ap.add_argument("--up-down-scale", action="store_true", help="apply exact up_proj->down_proj scaling")
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--layers", default=None, help="subset of layers e.g. 0-3 or 5,7")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "f32"))
    args = ap.parse_args(argv)

    if args.tokens_file.endswith(".npy"):
        toks = np.load(args.tokens_file).astype(np.int32).reshape(-1)
    else:
        toks = KL.load_tokens(args.tokens_file)
    n_seq = len(toks) // args.seq_len
    if args.max_seqs > 0:
        n_seq = min(n_seq, args.max_seqs)
    if n_seq < 1:
        raise SystemExit(f"need at least {args.seq_len} tokens, got {len(toks)}")
    seqs = [toks[i * args.seq_len:(i + 1) * args.seq_len] for i in range(n_seq)]

    layers_only = None
    if args.layers:
        layers_only = set()
        for part in args.layers.split(","):
            lo, _, hi = part.partition("-")
            layers_only.update(range(int(lo), int(hi or lo) + 1))

    res = run_gptq(args.src, None, args.base, args.out, seqs, device=args.device, dtype_name=args.dtype,
                   up_down_scale=args.up_down_scale, percdamp=args.percdamp, layers_only=layers_only)
    print(f"{res['out']}: mode={res['mode']}, {res['changed']} expert banks updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
