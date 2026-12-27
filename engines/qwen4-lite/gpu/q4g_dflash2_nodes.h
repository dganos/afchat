// q4g_dflash2_nodes.h: small elementwise/attention/conv CUDA nodes for the DFlash2 block-parallel draft model
// (RadixArk/Qwen4-35B-A3B-Dflash2, no CandidateSelector). Linear projections reuse q4g_fread (LIN_I8T / LIN_I4T).
// Host code only; builds for both device (nvcc) and emulator (-DQ4G_EMU).
#pragma once

#include <cstdint>

#include "q4g_nodes.h"

namespace q4g {

constexpr int DFLASH2_MAX_TAPS = 8;
constexpr int DFLASH2_MAX_HEAD_DIM = 512;
constexpr int DFLASH2_GQA_MAX_HEAD_DIM = 128;
constexpr int DFLASH2_ATTN_SPLITS = 8;

}  // namespace q4g

// Copies x [n_pos][hidden] into aux [n_pos][num_taps][hidden] at slot `slot` (0 .. num_taps - 1).
struct q4g_dflash2_pack_tap_args {
    const float *x;
    float *aux;
    int n_pos, hidden, num_taps, slot;
};

// Plain Qwen3 RMSNorm (w, NOT 1 + w): optional residual add res_out = res_in + x before norming.
struct q4g_dflash2_rmsnorm_args {
    const float *x;        // [n_vec][n]
    const float *res_in;   // nullptr, or [n_vec][n]
    const float *w;        // [n]: plain RMSNorm weight
    float *y;              // [n_vec][n]
    float *res_out;        // nullptr, or [n_vec][n] (may alias res_in; required if res_in != nullptr)
    int n, n_vec;
    float eps;
};

// Grouped dynamic causal conv side-0 (prepare):
//   proj [M][2][taps][G] (G = hidden / group_size), base [2][taps][hidden]
//   y[t][c] = sum_{j=0..taps-1, j <= t % block_size} (base[0][j][c] + proj[t][0][j][g]) * x[t - j][c]
//   d1[t][j][g] = proj[t][1][j][g]
struct q4g_dflash2_conv_prepare_args {
    const float *x;      // [M][hidden]
    const float *proj;   // [M][2 * taps * G]
    const float *base;   // [2][taps][hidden]
    float *y;            // [M][hidden]
    float *d1;           // [M][taps][G]
    int M, hidden, block_size, taps, group_size;
};

// Grouped dynamic causal conv side-1 (finish) fused with residual add + plain RMSNorm:
//   acc[t][c] = sum_{j=0..taps-1, j <= t % block_size} (base[1][j][c] + d1[t][j][g]) * x[t - j][c]
//   s[t][c]   = res_in[t][c] + acc[t][c]  (written to res_out[t][c])
//   y[t][c]   = rmsnorm(s[t], norm_w, eps)
struct q4g_dflash2_conv_finish_args {
    const float *x;        // [M][hidden]
    const float *d1;       // [M][taps][G]
    const float *base;     // [2][taps][hidden] (reads side 1 at offset taps * hidden)
    const float *res_in;   // [M][hidden]
    const float *norm_w;   // [hidden]: plain RMSNorm weight
    float *y;              // [M][hidden]
    float *res_out;        // [M][hidden] (may alias res_in; must be non-null)
    int M, hidden, block_size, taps, group_size;
    float eps;
};

// Per-head plain QK-RMSNorm + NeoX RoPE, optionally storing FP16 K/V into the sliding-window ring cache:
//   - If q != nullptr: normalizes & rotates q [n_pos][n_q_heads][head_dim] in-place.
//   - Normalizes & rotates k [n_pos][n_kv_heads][head_dim] in-place (always).
//   - If kv_k != nullptr: stores FP16 k and v [n_pos][n_kv_heads][head_dim] into ring slot (pos % window).
//   - If pos_dev != nullptr: reads start_pos = pos_dev[0] on device (CUDA-graph safe); else uses start_pos.
struct q4g_dflash2_qk_norm_rope_kv_args {
    float *q;                  // nullptr (context KV-only), or [n_pos][n_q_heads][head_dim] in-place
    float *k;                  // [n_pos][n_kv_heads][head_dim] in-place
    const float *v;            // nullptr (unless kv_v != nullptr), or [n_pos][n_kv_heads][head_dim]
    const float *q_norm_w;     // [head_dim] (required if q != nullptr)
    const float *k_norm_w;     // [head_dim]
    const float *inv_freq;     // [head_dim / 2]
    uint16_t *kv_k;            // nullptr, or [window][n_kv_heads][head_dim] FP16 ring buffer
    uint16_t *kv_v;            // nullptr, or [window][n_kv_heads][head_dim] FP16 ring buffer
    const int64_t *pos_dev;    // nullptr, or device pointer to start_pos
    int64_t start_pos;
    int n_pos, n_q_heads, n_kv_heads, head_dim, window;
    float eps;
};

// Split-K GQA pass 1: cooperative 16-row LDG.E.128 KV tiles into SMEM, 8 warps sharing KV across Q heads.
// Writes partial (m, l, o[head_dim]) into partial [B][n_heads][n_splits][head_dim + 2].
// Requires head_dim <= DFLASH2_GQA_MAX_HEAD_DIM (128) and head_dim % 8 == 0.
struct q4g_dflash2_gqa_split_args {
    const float *q;            // [B][n_heads][head_dim]
    const float *blk_k;        // [B][n_kv_heads][head_dim]
    const float *blk_v;        // [B][n_kv_heads][head_dim]
    const uint16_t *ctx_k;     // [window][n_kv_heads][head_dim] FP16 ring buffer (16B aligned)
    const uint16_t *ctx_v;     // [window][n_kv_heads][head_dim] FP16 ring buffer (16B aligned)
    float *partial;            // [B][n_heads][n_splits][head_dim + 2]
    const int64_t *state_dev;  // nullptr, or device {start_pos, ctx_len}
    int64_t start_pos, ctx_len;
    int B, n_heads, n_kv_heads, head_dim, window, n_splits;
    float scale;               // 1 / sqrtf(head_dim)
};

// Split-K GQA pass 2: exact online-softmax reduction of n_splits partial results into out [B][n_heads][head_dim].
struct q4g_dflash2_gqa_combine_args {
    const float *partial;      // [B][n_heads][n_splits][head_dim + 2]
    float *out;                // [B][n_heads][head_dim]
    int B, n_heads, head_dim, n_splits;
};

// Scalar reference / twin args for causal sliding-window GQA (tests & reference parity).
struct q4g_dflash2_gqa_attn_args {
    const float *q;            // [B][n_heads][head_dim]
    const float *blk_k;        // [B][n_kv_heads][head_dim]
    const float *blk_v;        // [B][n_kv_heads][head_dim]
    const uint16_t *ctx_k;     // [window][n_kv_heads][head_dim] FP16 ring buffer
    const uint16_t *ctx_v;     // [window][n_kv_heads][head_dim] FP16 ring buffer
    float *out;                // [B][n_heads][head_dim]
    const int64_t *state_dev;  // nullptr, or device {start_pos, ctx_len}
    int64_t start_pos, ctx_len;
    int B, n_heads, n_kv_heads, head_dim, window;
    float scale;               // 1 / sqrtf(head_dim)
};

// SwiGLU: out[v][j] = silu(gate[v][j]) * up[v][j]
struct q4g_dflash2_swiglu_args {
    const float *gate;   // [n_vec][n]
    const float *up;     // [n_vec][n]
    float *out;          // [n_vec][n]
    int n, n_vec;
};

namespace q4g {

const char *launch_dflash2_pack_tap(const q4g_dflash2_pack_tap_args &a);
const char *launch_dflash2_rmsnorm(const q4g_dflash2_rmsnorm_args &a);
const char *launch_dflash2_conv_prepare(const q4g_dflash2_conv_prepare_args &a);
const char *launch_dflash2_conv_finish(const q4g_dflash2_conv_finish_args &a);
const char *launch_dflash2_qk_norm_rope_kv(const q4g_dflash2_qk_norm_rope_kv_args &a);
const char *launch_dflash2_gqa_split(const q4g_dflash2_gqa_split_args &a);
const char *launch_dflash2_gqa_combine(const q4g_dflash2_gqa_combine_args &a);
const char *launch_dflash2_swiglu(const q4g_dflash2_swiglu_args &a);

void twin_dflash2_pack_tap(const q4g_dflash2_pack_tap_args &a);
void twin_dflash2_rmsnorm(const q4g_dflash2_rmsnorm_args &a);
void twin_dflash2_conv_prepare(const q4g_dflash2_conv_prepare_args &a);
void twin_dflash2_conv_finish(const q4g_dflash2_conv_finish_args &a);
void twin_dflash2_qk_norm_rope_kv(const q4g_dflash2_qk_norm_rope_kv_args &a);
void twin_dflash2_gqa_attn(const q4g_dflash2_gqa_attn_args &a);
void twin_dflash2_swiglu(const q4g_dflash2_swiglu_args &a);

}  // namespace q4g
