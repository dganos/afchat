#!/usr/bin/env python3
"""q4eval_kl.py: BF16 KL-divergence, top-1/top-5 agreement, and teacher-forced perplexity evaluator.

Measures `KL(P_bf16 || P_cand)`, top-1/top-5 agreement, and NLL/perplexity against the official BF16
weights (`weights/official`), without loading the whole ~70 GB text model into RAM at once:

  1. Cache the official BF16 reference logits once (streams one layer at a time, ~1.7 GB peak):
       python convert/q4eval_kl.py --ref-save ref.f16.npy --src weights/official \\
           --tokens-file calib_tokens.txt

  2. Evaluate any `.q4w`/`.q4t` candidate against the cached BF16 logits (<15 s via libq4gpu.so):
       python convert/q4eval_kl.py --ref ref.f16.npy --weights weights/q4/tiles-v1-act.q4w \\
           --tables weights/q4/tiles-v1-act.q4t --library board/build-device/libq4gpu.so \\
           --tokens-file calib_tokens.txt --labels calib_labels.txt

  3. Also supports comparing two saved logit files (`--cand-logits B.npy`) or live server (`--url`).
"""
from __future__ import annotations

import argparse
import ctypes as ct
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
for _p in (str(HERE), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q4convert as C  # noqa: E402


def load_tokens(path: str, max_pos: int | None = None) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        toks = [int(x) for x in f.read().replace(",", " ").split()]
    if max_pos is not None:
        toks = toks[:max_pos]
    return np.asarray(toks, dtype=np.int32)


def load_labels(path: str, n: int) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        vals = [int(x) for x in f.read().split()]
    if len(vals) < n:
        raise ValueError(f"{path}: {len(vals)} labels < {n} tokens")
    return np.asarray(vals[:n], dtype=np.int32)


# ----------------------------------------------------------------------------------------------------------------
# Layer-streaming PyTorch BF16/F32 reference runner (matches core/q4_ops.cpp & q4_engine.cpp)
# ----------------------------------------------------------------------------------------------------------------

def _read_rows_from_ref(ref: C.TensorRef, indices: np.ndarray) -> np.ndarray:
    """Read specific rows from a MmapRef, ConcatRef, or ArrayRef without materializing the full table."""
    idx = np.asarray(indices, dtype=np.int64)
    if isinstance(ref, C.MmapRef):
        mm = ref._map()
        raw = np.array(mm[idx])
        del mm
        if ref.dtype == "BF16":
            return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return raw.astype(np.float32)
    if isinstance(ref, C.ConcatRef):
        out = np.empty((len(idx),) + ref.shape[1:], dtype=np.float32)
        for i, part in enumerate(ref.parts):
            s, e = int(ref.starts[i]), int(ref.starts[i + 1])
            mask = (idx >= s) & (idx < e)
            if mask.any():
                out[mask] = _read_rows_from_ref(part, idx[mask] - s)
        return out
    full = ref.read(0, ref.shape[0])
    return full[idx]


def _load_torch_tensor(ref: C.TensorRef, device, dtype, *, plus_one: bool = False):
    import torch
    if not plus_one and isinstance(ref, C.MmapRef) and ref.dtype == "BF16" and str(dtype) == "torch.bfloat16":
        mm = ref._map()
        raw = np.array(mm, copy=True)
        del mm
        return torch.from_numpy(raw).view(torch.bfloat16).to(device=device)
    if len(ref.shape) == 0:
        arr = np.asarray(ref.read(0, 1), dtype=np.float32)
    else:
        arr = np.asarray(ref.read(0, ref.shape[0]), dtype=np.float32)
    if plus_one:
        arr = arr + 1.0
    return torch.from_numpy(arr).to(device=device, dtype=dtype)


def _rms_norm(x, weight, eps: float):
    import torch
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r * weight.float()).to(x.dtype)


def _rope_apply(x, cos, sin):
    """Apply rotary embedding to the first 2 * half dims of x [..., D]."""
    import torch
    half = cos.shape[-1]
    x1 = x[..., :half]
    x2 = x[..., half:2 * half]
    rot1 = x1 * cos - x2 * sin
    rot2 = x2 * cos + x1 * sin
    if x.shape[-1] == 2 * half:
        return torch.cat((rot1, rot2), dim=-1)
    return torch.cat((rot1, rot2, x[..., 2 * half:]), dim=-1)


def _hc_read(H, norm1p, down, up, inject, hc: int, hid: int, eps: float):
    import torch
    import torch.nn.functional as F
    B = H.shape[0]
    normed = _rms_norm(H, norm1p.view(hc, hid), eps)
    flat = normed.reshape(B, hc * hid)
    d = F.silu((flat @ down.t()) / float(hc))
    u = (d @ up.t()).view(B, hc, hid)
    x = (torch.sigmoid(u) * normed).sum(dim=1) / float(hc)
    inj = None
    if inject is not None:
        inj = 2.0 * torch.sigmoid((flat @ inject.t()) / float(hc))
    return x, inj


def _ple_ngram_ids(c: dict, mult: np.ndarray, head_sizes: np.ndarray, head_offsets: np.ndarray,
                    tokens: np.ndarray) -> np.ndarray:
    B = len(tokens)
    ng = c["ngram_size"]
    hpn = c["heads_per_ngram"]
    n_heads = (ng - 1) * hpn
    eos = int(c["eos_token_id"])
    padded = np.concatenate([np.full(ng - 1, eos, dtype=np.int64), tokens.astype(np.int64)])
    ids = np.empty((B, n_heads), dtype=np.int64)
    for b in range(B):
        cur = ng - 1 + b
        shifted = [int(padded[cur])]
        cut = False
        for s in range(1, ng):
            v = int(padded[cur - s])
            if not cut and v == eos:
                cut = True
            shifted.append(eos if cut else v)
        for n in range(2, ng + 1):
            mixed = (np.uint64(shifted[0]) * np.uint64(int(mult[0])))
            for s in range(1, n):
                mixed ^= np.uint64(shifted[s]) * np.uint64(int(mult[s]))
            m = int(mixed.astype(np.int64))
            for j in range(hpn):
                head = (n - 2) * hpn + j
                hs = int(head_sizes[head])
                r = m % hs
                if r < 0:
                    r += hs
                ids[b, head] = r + int(head_offsets[head])
    return ids


def _ple_forward(c: dict, source: C.Source, layer: int, tokens_np: np.ndarray, H, device, dtype):
    import torch
    import torch.nn.functional as F
    B = H.shape[0]
    hc, hid, eps = c["hc_count"], c["hidden_size"], c["rms_norm_eps"]
    hh = hc * hid
    q = f"layers.{layer}.ple."
    mult = source.tensors[q + "ple_embedding.layer_multipliers"].read_int()
    hsizes = source.tensors[q + "ple_embedding.ngram_heads_vocab_sizes"].read_int()
    hoffs = source.tensors[q + "ple_embedding.ngram_heads_offsets"].read_int()
    ids = _ple_ngram_ids(c, mult, hsizes, hoffs, tokens_np)
    emb_np = _read_rows_from_ref(source.tensors[q + "ple_embedding.ngram_embedding.weight"], ids.reshape(-1))
    emb = torch.from_numpy(emb_np).to(device=device, dtype=dtype).reshape(B, c["ple_embed_dim"])

    key_proj = _load_torch_tensor(source.tensors[q + "key_proj.weight"], device, dtype)
    val_proj = _load_torch_tensor(source.tensors[q + "value_proj.weight"], device, dtype)
    norm_key1p = _load_torch_tensor(source.tensors[q + "norm_key.weight"], device, dtype, plus_one=True)
    norm_q1p = _load_torch_tensor(source.tensors[q + "norm_query.weight"], device, dtype, plus_one=True)
    norm_c1p = _load_torch_tensor(source.tensors[q + "norm_conv.weight"], device, dtype, plus_one=True)
    conv_w = _load_torch_tensor(source.tensors[q + "conv1d.weight"], device, dtype)  # [hh, K]

    key = _rms_norm((emb @ key_proj.t()).view(B, hc, hid), norm_key1p.view(hc, hid), eps)
    val = (emb @ val_proj.t()).view(B, 1, hid)
    qn = _rms_norm(H, norm_q1p.view(hc, hid), eps)
    gate_raw = (key.float() * qn.float()).sum(dim=-1) / math.sqrt(hid)
    gate = torch.sign(gate_raw) * torch.sqrt(torch.clamp(torch.abs(gate_raw), min=1e-6))
    sg = torch.sigmoid(gate).to(dtype).unsqueeze(-1)
    ob = sg * val

    cin = _rms_norm(ob, norm_c1p.view(hc, hid), eps).reshape(B, hh).t().unsqueeze(0)  # [1, hh, B]
    K = c["ple_conv_kernel"]
    dil = c["ngram_size"]
    pad = (K - 1) * dil
    cin_pad = F.pad(cin, (pad, 0))
    conv_out = F.conv1d(cin_pad, conv_w.unsqueeze(1), dilation=dil, groups=hh).squeeze(0).t().view(B, hc, hid)
    return ob + F.silu(conv_out)


def _deltanet_forward(c: dict, source: C.Source, layer: int, x, device, dtype):
    import torch
    import torch.nn.functional as F
    B = x.shape[0]
    K = c["lin_conv_kernel"]
    Hk, Hv = c["lin_num_key_heads"], c["lin_num_value_heads"]
    Dk, Dv = c["lin_key_head_dim"], c["lin_value_head_dim"]
    rep = Hv // Hk
    key_dim, val_dim = Hk * Dk, Hv * Dv
    conv_dim = 2 * key_dim + val_dim
    p = f"layers.{layer}.linear_attn."

    w_qkv = _load_torch_tensor(source.tensors[p + "in_proj_qkv.weight"], device, dtype)
    w_z = _load_torch_tensor(source.tensors[p + "in_proj_z.weight"], device, dtype)
    w_b = _load_torch_tensor(source.tensors[p + "in_proj_b.weight"], device, dtype)
    w_a = _load_torch_tensor(source.tensors[p + "in_proj_a.weight"], device, dtype)
    w_conv = _load_torch_tensor(source.tensors[p + "conv1d.weight"], device, dtype)
    A_log = _load_torch_tensor(source.tensors[p + "A_log"], device, torch.float32)
    dt_bias = _load_torch_tensor(source.tensors[p + "dt_bias"], device, torch.float32)
    norm_w = _load_torch_tensor(source.tensors[p + "norm.weight"], device, torch.float32)
    w_out = _load_torch_tensor(source.tensors[p + "out_proj.weight"], device, dtype)

    qkv_in = (x @ w_qkv.t()).t().unsqueeze(0)  # [1, conv_dim, B]
    qkv = F.silu(F.conv1d(F.pad(qkv_in, (K - 1, 0)), w_conv.unsqueeze(1), groups=conv_dim)).squeeze(0).t()
    z = (x @ w_z.t()).view(B, Hv, Dv)
    beta = torch.sigmoid((x @ w_b.t()).float())  # [B, Hv]
    araw = (x @ w_a.t()).float()
    g = -torch.exp(A_log) * F.softplus(araw + dt_bias)
    decay = torch.exp(g)  # [B, Hv]

    q_raw = qkv[:, :key_dim].float().view(B, Hk, Dk)
    k_raw = qkv[:, key_dim:2 * key_dim].float().view(B, Hk, Dk)
    v_raw = qkv[:, 2 * key_dim:].float().view(B, Hv, Dv)
    q = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(Dk)
    k = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
    if rep > 1:
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

    S = torch.zeros((Hv, Dk, Dv), device=device, dtype=torch.float32)
    core = torch.empty((B, Hv, Dv), device=device, dtype=torch.float32)
    for j in range(B):
        aj = decay[j].view(Hv, 1, 1)
        S = S * aj
        kv_mem = torch.einsum("hdv,hd->hv", S, k[j])
        delta_j = (v_raw[j] - kv_mem) * beta[j].view(Hv, 1)
        S = S + torch.einsum("hd,hv->hdv", k[j], delta_j)
        core[j] = torch.einsum("hdv,hd->hv", S, q[j])

    core_normed = _rms_norm(core, norm_w.view(1, 1, Dv), c["rms_norm_eps"])
    gate = torch.sigmoid(z.float()) if c["lin_output_gate"] == 1 else F.silu(z.float())
    out_in = (core_normed * gate).to(dtype).reshape(B, val_dim)
    return out_in @ w_out.t()


def _sparse_attn_forward(c: dict, source: C.Source, layer: int, x, cos, sin, device, dtype):
    import torch
    import torch.nn.functional as F
    B = x.shape[0]
    nh, nkv, hd = c["num_heads"], c["num_kv_heads"], c["head_dim"]
    ih, di = c["idx_heads"], c["idx_head_dim"]
    ratio, budget = c["idx_ratio"], c["idx_budget"]
    eps = c["rms_norm_eps"]
    kv_rep = nh // nkv
    p = f"layers.{layer}.self_attn."

    w_q = _load_torch_tensor(source.tensors[p + "q_proj.weight"], device, dtype)
    w_k = _load_torch_tensor(source.tensors[p + "k_proj.weight"], device, dtype)
    w_v = _load_torch_tensor(source.tensors[p + "v_proj.weight"], device, dtype)
    w_o = _load_torch_tensor(source.tensors[p + "o_proj.weight"], device, dtype)
    qn1p = _load_torch_tensor(source.tensors[p + "q_norm.weight"], device, dtype, plus_one=True)
    kn1p = _load_torch_tensor(source.tensors[p + "k_norm.weight"], device, dtype, plus_one=True)
    w_idx = _load_torch_tensor(source.tensors[p + "indexer.index_qk_proj.weight"], device, dtype)
    iqn1p = _load_torch_tensor(source.tensors[p + "indexer.q_layernorm.weight"], device, dtype, plus_one=True)
    ikn1p = _load_torch_tensor(source.tensors[p + "indexer.k_layernorm.weight"], device, dtype, plus_one=True)

    qg = (x @ w_q.t()).view(B, nh, 2, hd)
    q = _rope_apply(_rms_norm(qg[:, :, 0, :], qn1p, eps), cos[:, None, :], sin[:, None, :]).float()
    gate = qg[:, :, 1, :].float().reshape(B, nh * hd)
    K = _rope_apply(_rms_norm((x @ w_k.t()).view(B, nkv, hd), kn1p, eps), cos[:, None, :], sin[:, None, :]).float()
    V = (x @ w_v.t()).view(B, nkv, hd).float()

    iqk = (x @ w_idx.t()).view(B, ih + 1, di)
    iq = _rope_apply(_rms_norm(iqk[:, :ih, :], iqn1p, eps), cos[:, None, :], sin[:, None, :]).float()
    raw_k = iqk[:, ih, :].float()

    n_groups = B // ratio
    group_keys = None
    if n_groups > 0:
        g_mean = raw_k[:n_groups * ratio].view(n_groups, ratio, di).mean(dim=1)
        g_cos = cos[0:n_groups * ratio:ratio]
        g_sin = sin[0:n_groups * ratio:ratio]
        group_keys = _rope_apply(_rms_norm(g_mean, ikn1p, eps), g_cos, g_sin).float()

    K_rep = K.repeat_interleave(kv_rep, dim=1)  # [B, nh, hd]
    V_rep = V.repeat_interleave(kv_rep, dim=1)
    scale = 1.0 / math.sqrt(hd)
    idx_scale = 1.0 / math.sqrt(di)
    group_budget = budget // ratio

    out = torch.empty((B, nh, hd), device=device, dtype=torch.float32)
    for pos in range(B):
        complete = (pos + 1) // ratio
        if complete > group_budget and group_keys is not None:
            gk = group_keys[:complete]
            sc = F.relu(torch.einsum("hd,gd->hg", iq[pos], gk)).sum(dim=0) * idx_scale
            # Stable descending sort matching core/q4_ops.cpp lowest-index tie break:
            topg = torch.sort(torch.sort(-sc, stable=True).indices[:group_budget]).values
            toks = (topg[:, None] * ratio + torch.arange(ratio, device=device)[None, :]).reshape(-1)
            if complete * ratio <= pos:
                toks = torch.cat([toks, torch.arange(complete * ratio, pos + 1, device=device)])
            Kp = K_rep[toks]  # [L, nh, hd]
            Vp = V_rep[toks]
        else:
            Kp = K_rep[:pos + 1]
            Vp = V_rep[:pos + 1]
        att = torch.einsum("hd,lhd->hl", q[pos], Kp) * scale
        probs = F.softmax(att, dim=-1)
        out[pos] = torch.einsum("hl,lhd->hd", probs, Vp)

    gated = (out.reshape(B, nh * hd) * torch.sigmoid(gate)).to(dtype)
    return gated @ w_o.t()


def _moe_forward(c: dict, source: C.Source, layer: int, x, device, dtype, on_moe: Callable | None = None):
    import torch
    import torch.nn.functional as F
    B, hid = x.shape
    ne, tk = c["num_experts"], c["top_k"]
    mi = c["moe_intermediate"]
    p = f"layers.{layer}.mlp."

    w_router = _load_torch_tensor(source.tensors[p + "gate.weight"], device, dtype)
    w_sg = _load_torch_tensor(source.tensors[p + "shared_expert_gate.weight"], device, dtype)
    w_sh_g = _load_torch_tensor(source.tensors[p + "shared_expert.gate_proj.weight"], device, dtype)
    w_sh_u = _load_torch_tensor(source.tensors[p + "shared_expert.up_proj.weight"], device, dtype)
    w_sh_d = _load_torch_tensor(source.tensors[p + "shared_expert.down_proj.weight"], device, dtype)

    logits_r = (x @ w_router.t()).float()
    probs = F.softmax(logits_r, dim=-1)
    top_w, top_e = torch.topk(probs, tk, dim=-1)
    if c["norm_topk_prob"]:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    # Stream expert banks from source in float/bf16 for only the layer in flight.
    gu_ref = source.tensors[p + "experts.gate_up_proj"]
    dn_ref = source.tensors[p + "experts.down_proj"]
    gu_bank = _load_torch_tensor(gu_ref, device, dtype)
    dn_bank = _load_torch_tensor(dn_ref, device, dtype)

    y = torch.zeros((B, hid), device=device, dtype=torch.float32)
    flat_e = top_e.reshape(-1)
    flat_w = top_w.reshape(-1)
    tok_idx = torch.arange(B, device=device).repeat_interleave(tk)

    active_experts = torch.unique(flat_e).tolist()
    hmid_by_expert = {}
    for e in active_experts:
        mask = flat_e == e
        rows_tok = tok_idx[mask]
        xe = x[rows_tok]  # [n, hid]
        gu_e = (xe @ gu_bank[e].t())  # [n, 2 * mi]
        hmid = F.silu(gu_e[:, :mi].float()) * gu_e[:, mi:].float()
        if on_moe is not None:
            hmid_by_expert[int(e)] = (xe.detach(), hmid.detach())
        oe = (hmid.to(dtype) @ dn_bank[e].t()).float()
        y.index_add_(0, rows_tok, oe * flat_w[mask].unsqueeze(-1))

    if on_moe is not None:
        on_moe(layer, x.detach(), hmid_by_expert)

    sh_mid = F.silu((x @ w_sh_g.t()).float()) * (x @ w_sh_u.t()).float()
    sh_out = (sh_mid.to(dtype) @ w_sh_d.t()).float()
    sh_gate = torch.sigmoid((x @ w_sg.t()).float())
    return (y + sh_gate * sh_out).to(dtype)


def stream_logits(
    src_dir: str | C.Source,
    config: dict | None,
    tokens: np.ndarray,
    *,
    device: str = "auto",
    dtype_name: str = "bf16",
    on_moe: Callable | None = None,
) -> np.ndarray:
    """Run layer-streaming forward pass over `tokens` [B], returning float32 logits [B, vocab]."""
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

    B = len(tokens)
    hc, hid, eps = c["hc_count"], c["hidden_size"], c["rms_norm_eps"]
    inv_freq = torch.from_numpy(C.rope_inv_freq(c["rope_theta"], c["rotary_dim"])).to(device=device, dtype=torch.float32)
    pos = torch.arange(B, device=device, dtype=torch.float32)[:, None]
    angles = pos * inv_freq[None, :]
    cos, sin = torch.cos(angles), torch.sin(angles)

    with torch.no_grad():
        emb_np = _read_rows_from_ref(source.tensors["embed_tokens.weight"], tokens)
        emb = torch.from_numpy(emb_np).to(device=device, dtype=dtype)
        H = emb.unsqueeze(1).expand(B, hc, hid).clone()

        for layer in range(c["num_layers"]):
            p = f"layers.{layer}."
            if layer in c["ple_layers"]:
                H = H + _ple_forward(c, source, layer, tokens, H, device, dtype)

            hc_a_n = _load_torch_tensor(source.tensors[p + "attn_hyper_connection.hc_norm.weight"], device, dtype, plus_one=True)
            hc_a_d = _load_torch_tensor(source.tensors[p + "attn_hyper_connection.input_mix_weight_down.weight"], device, dtype)
            hc_a_u = _load_torch_tensor(source.tensors[p + "attn_hyper_connection.input_mix_weight_up.weight"], device, dtype)
            hc_a_i = _load_torch_tensor(source.tensors[p + "attn_hyper_connection.block_inject_weight.weight"], device, dtype)
            x, inj = _hc_read(H, hc_a_n, hc_a_d, hc_a_u, hc_a_i, hc, hid, eps)
            if c["layer_types"][layer] == C.LAYER_LINEAR:
                y = _deltanet_forward(c, source, layer, x, device, dtype)
            else:
                y = _sparse_attn_forward(c, source, layer, x, cos, sin, device, dtype)
            H = H + y.unsqueeze(1) * inj.unsqueeze(-1)

            hc_m_n = _load_torch_tensor(source.tensors[p + "mlp_hyper_connection.hc_norm.weight"], device, dtype, plus_one=True)
            hc_m_d = _load_torch_tensor(source.tensors[p + "mlp_hyper_connection.input_mix_weight_down.weight"], device, dtype)
            hc_m_u = _load_torch_tensor(source.tensors[p + "mlp_hyper_connection.input_mix_weight_up.weight"], device, dtype)
            hc_m_i = _load_torch_tensor(source.tensors[p + "mlp_hyper_connection.block_inject_weight.weight"], device, dtype)
            x, inj = _hc_read(H, hc_m_n, hc_m_d, hc_m_u, hc_m_i, hc, hid, eps)
            y = _moe_forward(c, source, layer, x, device, dtype, on_moe=on_moe)
            H = H + y.unsqueeze(1) * inj.unsqueeze(-1)

            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        mix_n = _load_torch_tensor(source.tensors["hyper_connection_mixer.hc_norm.weight"], device, dtype, plus_one=True)
        mix_d = _load_torch_tensor(source.tensors["hyper_connection_mixer.input_mix_weight_down.weight"], device, dtype)
        mix_u = _load_torch_tensor(source.tensors["hyper_connection_mixer.input_mix_weight_up.weight"], device, dtype)
        x_final, _ = _hc_read(H, mix_n, mix_d, mix_u, None, hc, hid, eps)
        lm_head = _load_torch_tensor(source.tensors["lm_head.weight"], device, dtype)
        logits = (x_final @ lm_head.t()).float().cpu().numpy()
        return logits


# ----------------------------------------------------------------------------------------------------------------
# Candidate evaluation via Q4Engine (step or wide mode)
# ----------------------------------------------------------------------------------------------------------------

def eval_q4_logits(library: str, weights: str, tables: str, tokens: np.ndarray, *,
                   mode: str = "step", wide_block: int = 512, n_ctx: int = 16384,
                   prefix_wide: int = 0) -> np.ndarray:
    """Evaluate `tokens` through `library` (`libq4gpu.so` or `libq4.so`), returning float32 logits [N, vocab]."""
    from server.q4_engine import Q4_LOGITS_ALL, Q4Engine
    n = len(tokens)
    wb = 0 if mode == "step" else wide_block
    eng = Q4Engine(library, weights, tables, n_ctx=max(n_ctx, n + 64), n_slots=1, wide_block=wb)
    try:
        v = eng.n_vocab
        out = np.empty((n, v), dtype=np.float32)
        seq = eng._seqs[0]
        pos = 0
        if mode == "wide" and prefix_wide > 0 and eng.gpu:
            cut = min(prefix_wide, n - 1)
            cut -= cut % 8
            if cut > 0:
                eng.eval_more(0, tokens[:cut], int(tokens[cut]))
                out[:cut] = np.nan
                pos = cut
        arr = np.ascontiguousarray(tokens[pos:], dtype=np.int32)
        buf = np.empty((len(arr), v), dtype=np.float32)
        rc = eng._lib.q4_eval(seq, arr.ctypes.data_as(ct.POINTER(ct.c_int32)), len(arr),
                              Q4_LOGITS_ALL, buf.ctypes.data_as(ct.POINTER(ct.c_float)))
        if rc < 0:
            eng._check(rc)
        out[pos:] = buf
        return out
    finally:
        eng.close()


# ----------------------------------------------------------------------------------------------------------------
# KL, top-k, and perplexity metrics
# ----------------------------------------------------------------------------------------------------------------

def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(axis=-1, keepdims=True))


def compute_kl_metrics(ref_logits: np.ndarray, cand_logits: np.ndarray,
                       tokens: np.ndarray | None = None,
                       labels: np.ndarray | None = None) -> dict:
    """Compute KL(P_ref || P_cand), top-1/top-5 agreement, and teacher-forced perplexity.

    Positions where `cand_logits` is NaN (e.g. prefix evaluated via `eval_more`) are ignored cleanly.
    """
    ref = np.asarray(ref_logits)
    cand = np.asarray(cand_logits)
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch: ref {ref.shape} vs cand {cand.shape}")

    valid = np.isfinite(cand).all(axis=1) & np.isfinite(ref).all(axis=1)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        raise ValueError("no valid positions to compare")

    # Compute row-by-row chunks in float64 to bound memory for [3000, 248320].
    kls = np.empty(len(idx), dtype=np.float64)
    top1_eq = np.empty(len(idx), dtype=bool)
    top5_eq = np.empty(len(idx), dtype=bool)
    nll_ref = []
    nll_cand = []

    chunk = 128
    for a in range(0, len(idx), chunk):
        rows = idx[a:a + chunk]
        lr = _log_softmax_f64(ref[rows])
        lc = _log_softmax_f64(cand[rows])
        pr = np.exp(lr)
        kls[a:a + len(rows)] = np.maximum(0.0, (pr * (lr - lc)).sum(axis=-1))
        r_top1 = lr.argmax(axis=-1)
        c_top1 = lc.argmax(axis=-1)
        top1_eq[a:a + len(rows)] = (r_top1 == c_top1)
        top5_r = np.argpartition(lr, -5, axis=-1)[:, -5:]
        top5_eq[a:a + len(rows)] = np.any(top5_r == c_top1[:, None], axis=-1)
        if tokens is not None:
            for k, pos in enumerate(rows):
                if pos + 1 < len(tokens):
                    nxt = int(tokens[pos + 1])
                    nll_ref.append(-float(lr[k, nxt]))
                    nll_cand.append(-float(lc[k, nxt]))

    out = {
        "positions": int(len(idx)),
        "mean_kl": float(kls.mean()),
        "median_kl": float(np.median(kls)),
        "p95_kl": float(np.percentile(kls, 95)),
        "max_kl": float(kls.max()),
        "top1_agree": float(top1_eq.mean()),
        "top5_agree": float(top5_eq.mean()),
        "ppl_ref": float(math.exp(sum(nll_ref) / len(nll_ref))) if nll_ref else None,
        "ppl_cand": float(math.exp(sum(nll_cand) / len(nll_cand))) if nll_cand else None,
    }
    if labels is not None:
        lbl = labels[idx]
        by_label = {}
        for val in sorted(set(int(x) for x in lbl)):
            m = lbl == val
            by_label[str(val)] = {
                "positions": int(m.sum()),
                "mean_kl": float(kls[m].mean()),
                "top1_agree": float(top1_eq[m].mean()),
            }
        out["by_label"] = by_label
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens-file", required=True)
    ap.add_argument("--max-pos", type=int, default=None)
    ap.add_argument("--labels", default=None, help="optional per-token integer labels (e.g. labels.txt)")
    ap.add_argument("--ref-save", default=None, help="compute BF16 reference logits from --src and save to .npy")
    ap.add_argument("--src", default=None, help="official BF16 safetensors directory (for --ref-save)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "f32"))
    ap.add_argument("--ref", default=None, help="cached BF16 reference logits (.npy)")
    ap.add_argument("--weights", default=None, help="candidate .q4w")
    ap.add_argument("--tables", default=None, help="candidate .q4t")
    ap.add_argument("--library", default="board/build-device/libq4gpu.so")
    ap.add_argument("--mode", default="step", choices=("step", "wide"))
    ap.add_argument("--wide-block", type=int, default=512)
    ap.add_argument("--prefix-wide", type=int, default=0, help="tokens to evaluate via eval_more before step logits")
    ap.add_argument("--cand-logits", default=None, help="precomputed candidate logits (.npy) instead of running engine")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    tokens = load_tokens(args.tokens_file, args.max_pos)
    if args.ref_save:
        if not args.src:
            ap.error("--ref-save requires --src")
        logits = stream_logits(args.src, None, tokens, device=args.device, dtype_name=args.dtype)
        np.save(args.ref_save, logits.astype(np.float16))
        print(f"saved reference logits {logits.shape} -> {args.ref_save}")
        return 0

    if not args.ref:
        ap.error("provide --ref (or --ref-save)")
    ref_logits = np.load(args.ref, mmap_mode="r")
    if len(ref_logits) < len(tokens):
        tokens = tokens[:len(ref_logits)]
    else:
        ref_logits = ref_logits[:len(tokens)]

    if args.cand_logits:
        cand_logits = np.load(args.cand_logits, mmap_mode="r")[:len(tokens)]
    else:
        if not args.weights or not args.tables:
            ap.error("provide --weights and --tables (or --cand-logits)")
        cand_logits = eval_q4_logits(args.library, args.weights, args.tables, tokens,
                                     mode=args.mode, wide_block=args.wide_block, prefix_wide=args.prefix_wide)

    labels = load_labels(args.labels, len(tokens)) if args.labels else None
    metrics = compute_kl_metrics(ref_logits, cand_logits, tokens=tokens, labels=labels)
    print(f"positions {metrics['positions']}: mean_kl={metrics['mean_kl']:.5f}, median={metrics['median_kl']:.5f}, "
          f"p95={metrics['p95_kl']:.5f}, max={metrics['max_kl']:.4f} | "
          f"top1={100 * metrics['top1_agree']:.2f}%, top5={100 * metrics['top5_agree']:.2f}% | "
          f"ppl ref={metrics['ppl_ref']:.3f} cand={metrics['ppl_cand']:.3f}")
    if "by_label" in metrics:
        for lbl, sub in metrics["by_label"].items():
            print(f"  label={lbl}: n={sub['positions']}, mean_kl={sub['mean_kl']:.5f}, top1={100 * sub['top1_agree']:.2f}%")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
