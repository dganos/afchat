// q4g_dflash2.cuh: CUDA/emulator kernels for DFlash2 (q4g_dflash2_nodes.h).
// Compiles cleanly under nvcc (-arch=sm_87 --fmad=false, 0 spill, 0 LDL/STL) and -DQ4G_EMU.
#pragma once

#include <math.h>

#include "q4g_dflash2_nodes.h"
#include "q4g_math.h"
#include "q4g_rt.h"

__device__ __forceinline__ float q4g_df2_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float q4g_df2_block_sum(float v, float *warp_red) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_warps = blockDim.x >> 5;
    v = q4g_df2_warp_sum(v);
    if (lane == 0) warp_red[warp] = v;
    __syncthreads();
    float total = 0.f;
    if (warp == 0) {
        total = lane < n_warps ? warp_red[lane] : 0.f;
        total = q4g_df2_warp_sum(total);
        if (lane == 0) warp_red[0] = total;
    }
    __syncthreads();
    return warp_red[0];
}

__global__ void __launch_bounds__(256) q4g_dflash2_pack_tap_kernel(q4g_dflash2_pack_tap_args a) {
    const int p = blockIdx.x;
    if (p >= a.n_pos) return;
    const float *src = a.x + (size_t)p * a.hidden;
    float *dst = a.aux + ((size_t)p * a.num_taps + a.slot) * a.hidden;
    for (int i = threadIdx.x; i < a.hidden; i += blockDim.x) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) q4g_dflash2_rmsnorm_kernel(q4g_dflash2_rmsnorm_args a) {
    Q4G_SHARED(float, warp_red, 32);
    const int v = blockIdx.x;
    if (v >= a.n_vec) return;
    const size_t off = (size_t)v * a.n;
    const float *x = a.x + off;
    const float *res_in = a.res_in != nullptr ? a.res_in + off : nullptr;
    float *res_out = a.res_out != nullptr ? a.res_out + off : nullptr;
    float *y = a.y + off;

    float sum = 0.f;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) {
        const float s = res_in != nullptr ? (res_in[i] + x[i]) : x[i];
        if (res_out != nullptr) res_out[i] = s;
        sum = fmaf(s, s, sum);
    }
    const float total = q4g_df2_block_sum(sum, warp_red);
    const float r = 1.f / sqrtf(total / (float)a.n + a.eps);
    const float *src = res_out != nullptr ? res_out : x;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) y[i] = (src[i] * r) * a.w[i];
}

__global__ void __launch_bounds__(256) q4g_dflash2_conv_prepare_kernel(q4g_dflash2_conv_prepare_args a) {
    const int t = blockIdx.x;
    if (t >= a.M) return;
    const int H = a.hidden, taps = a.taps, gs = a.group_size, G = H / gs;
    const int pos = t % a.block_size;
    const int tg = taps * G;
    const float *p0 = a.proj + (size_t)t * 2 * tg;
    const float *p1 = p0 + tg;
    float *d1 = a.d1 + (size_t)t * tg;
    for (int idx = threadIdx.x; idx < tg; idx += blockDim.x) d1[idx] = p1[idx];

    float *y = a.y + (size_t)t * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const int g = c / gs;
        float acc = 0.f;
        for (int j = 0; j < taps; ++j) {
            if (j <= pos) {
                const float coef = a.base[(size_t)j * H + c] + p0[(size_t)j * G + g];
                acc = fmaf(coef, a.x[(size_t)(t - j) * H + c], acc);
            }
        }
        y[c] = acc;
    }
}

__global__ void __launch_bounds__(256) q4g_dflash2_conv_finish_kernel(q4g_dflash2_conv_finish_args a) {
    Q4G_SHARED(float, warp_red, 32);
    const int t = blockIdx.x;
    if (t >= a.M) return;
    const int H = a.hidden, taps = a.taps, gs = a.group_size, G = H / gs;
    const int pos = t % a.block_size;
    const float *base1 = a.base + (size_t)taps * H;
    const float *d1 = a.d1 + (size_t)t * taps * G;
    const float *res_in = a.res_in + (size_t)t * H;
    float *res_out = a.res_out + (size_t)t * H;
    float *y = a.y + (size_t)t * H;

    float sum = 0.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const int g = c / gs;
        float acc = 0.f;
        for (int j = 0; j < taps; ++j) {
            if (j <= pos) {
                const float coef = base1[(size_t)j * H + c] + d1[(size_t)j * G + g];
                acc = fmaf(coef, a.x[(size_t)(t - j) * H + c], acc);
            }
        }
        const float s = res_in[c] + acc;
        res_out[c] = s;
        sum = fmaf(s, s, sum);
    }
    const float total = q4g_df2_block_sum(sum, warp_red);
    const float r = 1.f / sqrtf(total / (float)H + a.eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) y[c] = (res_out[c] * r) * a.norm_w[c];
}

// Pure-register Cody-Waite sincos (0 stack, 0 LDL/STL under nvcc --fmad=false; <= 1 ULP for |x| <= 1e6).
__device__ __forceinline__ void q4g_df2_sincos(float x, float &s_out, float &c_out) {
    const float t = x * 0.63661977236758134308f;            // x * (2 / pi)
    const float kf = (t + 12582912.f) - 12582912.f;        // round to nearest even (|t| < 2^22)
    const int k = (int)kf;
    float r = fmaf(-kf, 1.57079637050628662109375f, x);    // pi/2 high
    r = fmaf(-kf, -4.37113900018624283e-8f, r);            // pi/2 mid
    r = fmaf(-kf, 1.1924880638503055e-15f, r);             // pi/2 low
    const float r2 = r * r;
    float sp = 1.f / 362880.f;
    sp = fmaf(sp, r2, -1.f / 5040.f);
    sp = fmaf(sp, r2, 1.f / 120.f);
    sp = fmaf(sp, r2, -1.f / 6.f);
    const float sr = fmaf(r * r2, sp, r);
    float cp = 1.f / 40320.f;
    cp = fmaf(cp, r2, -1.f / 720.f);
    cp = fmaf(cp, r2, 1.f / 24.f);
    cp = fmaf(cp, r2, -0.5f);
    const float cr = fmaf(r2, cp, 1.f);
    const int q = k & 3;
    const float s0 = (q & 1) ? cr : sr;
    const float c0 = (q & 1) ? -sr : cr;
    s_out = (q & 2) ? -s0 : s0;
    c_out = (q & 2) ? -c0 : c0;
}

__global__ void __launch_bounds__(128) q4g_dflash2_qk_norm_rope_kv_kernel(q4g_dflash2_qk_norm_rope_kv_args a) {
    Q4G_SHARED(float, warp_red, 32);
    Q4G_SHARED(float, head_buf, q4g::DFLASH2_MAX_HEAD_DIM);
    const int q_heads = a.q != nullptr ? a.n_q_heads : 0;
    const int total_heads = q_heads + a.n_kv_heads;
    const int p = blockIdx.x / total_heads;
    const int h_idx = blockIdx.x % total_heads;
    if (p >= a.n_pos) return;

    const int D = a.head_dim, half = D >> 1;
    const int64_t start_pos = a.pos_dev != nullptr ? a.pos_dev[0] : a.start_pos;
    const int64_t abs_pos = start_pos + p;
    const bool is_q = h_idx < q_heads;
    const int kv_h = h_idx - q_heads;

    float *vec = is_q ? (a.q + ((size_t)p * a.n_q_heads + h_idx) * D)
                      : (a.k + ((size_t)p * a.n_kv_heads + kv_h) * D);
    const float *nw = is_q ? a.q_norm_w : a.k_norm_w;

    float sum = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = vec[i];
        sum = fmaf(v, v, sum);
    }
    const float total = q4g_df2_block_sum(sum, warp_red);
    const float r = 1.f / sqrtf(total / (float)D + a.eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) head_buf[i] = (vec[i] * r) * nw[i];
    __syncthreads();

    const bool write_ring = (a.n_pos - p) <= a.window;
    const int slot = (write_ring && a.kv_k != nullptr) ? (int)(abs_pos % (int64_t)a.window) : 0;
    const float *v_src = (!is_q && write_ring && a.kv_v != nullptr) ? (a.v + ((size_t)p * a.n_kv_heads + kv_h) * D) : nullptr;
    uint16_t *k_dst = (!is_q && write_ring && a.kv_k != nullptr) ? (a.kv_k + ((size_t)slot * a.n_kv_heads + kv_h) * D) : nullptr;
    uint16_t *v_dst = (!is_q && write_ring && a.kv_v != nullptr) ? (a.kv_v + ((size_t)slot * a.n_kv_heads + kv_h) * D) : nullptr;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float angle = (float)abs_pos * a.inv_freq[i];
        float s = 0.f, c = 0.f;
        q4g_df2_sincos(angle, s, c);
        const float x1 = head_buf[i], x2 = head_buf[i + half];
        const float r1 = (x1 * c) - (x2 * s);
        const float r2 = (x2 * c) + (x1 * s);
        vec[i] = r1;
        vec[i + half] = r2;
        if (k_dst != nullptr) {
            k_dst[i] = __half_as_ushort(__float2half(r1));
            k_dst[i + half] = __half_as_ushort(__float2half(r2));
        }
        if (v_dst != nullptr) {
            v_dst[i] = __half_as_ushort(__float2half(v_src[i]));
            v_dst[i + half] = __half_as_ushort(__float2half(v_src[i + half]));
        }
    }
}

__device__ __forceinline__ float q4g_df2_fast_exp(float x) {
#if defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ void q4g_df2_load_h2(const uint32_t *smem32, int idx, float &lo, float &hi) {
#if defined(__CUDA_ARCH__)
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(smem32 + idx));
    lo = f2.x;
    hi = f2.y;
#else
    const uint32_t w = smem32[idx];
    lo = __half2float(__ushort_as_half((uint16_t)(w & 0xffffu)));
    hi = __half2float(__ushort_as_half((uint16_t)(w >> 16)));
#endif
}

__global__ void __launch_bounds__(256) q4g_dflash2_gqa_split_kernel(q4g_dflash2_gqa_split_args a) {
    Q4G_SHARED(uint4, smem_k, 16 * 16);   // 16 rows x 128 halfs (4096 B)
    Q4G_SHARED(uint4, smem_v, 16 * 16);   // 16 rows x 128 halfs (4096 B)

    const int kv_rep = a.n_heads / a.n_kv_heads;
    const int head_groups = (kv_rep + 7) >> 3;
    const int s = blockIdx.x % a.n_splits;
    int rem = blockIdx.x / a.n_splits;
    const int hg = rem % head_groups;
    rem /= head_groups;
    const int kv_h = rem % a.n_kv_heads;
    const int p = rem / a.n_kv_heads;
    if (p >= a.B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h_local = (hg << 3) + warp;
    const bool active = h_local < kv_rep;
    const int h = kv_h * kv_rep + h_local;

    const int D = a.head_dim;
    const int W = a.window;
    const int d0 = lane << 2;

    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    if (active && d0 < D) {
        const float *q_src = a.q + ((size_t)p * a.n_heads + h) * D + d0;
        q0 = q_src[0] * a.scale;
        q1 = q_src[1] * a.scale;
        q2 = q_src[2] * a.scale;
        q3 = q_src[3] * a.scale;
    }

    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float m = -1e30f;
    float l_sum = 0.f;

    const int64_t start_pos = a.state_dev != nullptr ? a.state_dev[0] : a.start_pos;
    const int64_t ctx_len = a.state_dev != nullptr ? a.state_dev[1] : a.ctx_len;
    const int64_t abs_q = start_pos + p;

    const int64_t avail = ctx_len < (int64_t)W ? ctx_len : (int64_t)W;
    int64_t k_first = start_pos - avail;
    const int64_t win_first = abs_q - (int64_t)W + 1;
    if (win_first > k_first) k_first = win_first;
    if (k_first < 0) k_first = 0;
    const int64_t ctx_keys = start_pos > k_first ? (start_pos - k_first) : 0;

    const int64_t chunk = (ctx_keys + a.n_splits - 1) / a.n_splits;
    const int64_t c_begin = (int64_t)s * chunk;
    int64_t c_end = c_begin + chunk;
    if (c_end > ctx_keys) c_end = ctx_keys;

    const int ld_r = tid >> 4;
    const int ld_v = tid & 15;
    const uint32_t *smem_k32 = reinterpret_cast<const uint32_t *>(smem_k);
    const uint32_t *smem_v32 = reinterpret_cast<const uint32_t *>(smem_v);

    int slot_base = c_begin < c_end ? (int)((k_first + c_begin) % (int64_t)W) : 0;
    for (int64_t t0 = c_begin; t0 < c_end; t0 += 16) {
        const int tile_n = (c_end - t0) < 16 ? (int)(c_end - t0) : 16;
        if (ld_r < tile_n && (ld_v << 3) < D) {
            int sl = slot_base + ld_r;
            while (sl >= W) sl -= W;
            const size_t off = ((size_t)sl * a.n_kv_heads + kv_h) * D + (ld_v << 3);
            smem_k[(ld_r << 4) + ld_v] = q4g_load16(a.ctx_k + off);
            smem_v[(ld_r << 4) + ld_v] = q4g_load16(a.ctx_v + off);
        }
        __syncthreads();

        if (active) {
            float m_tile = m;
            float s_lane = -1e30f;
            for (int r = 0; r < tile_n; ++r) {
                float p_dot = 0.f;
                if (d0 < D) {
                    const int idx32 = (r << 6) + (lane << 1);
                    float k0, k1, k2, k3;
                    q4g_df2_load_h2(smem_k32, idx32, k0, k1);
                    q4g_df2_load_h2(smem_k32, idx32 + 1, k2, k3);
                    p_dot = fmaf(q0, k0, p_dot);
                    p_dot = fmaf(q1, k1, p_dot);
                    p_dot = fmaf(q2, k2, p_dot);
                    p_dot = fmaf(q3, k3, p_dot);
                }
                const float dot = q4g_df2_warp_sum(p_dot);
                if (lane == r) s_lane = dot;
                if (dot > m_tile) m_tile = dot;
            }
            const float alpha = l_sum > 0.f ? q4g_df2_fast_exp(m - m_tile) : 0.f;
            const float w_lane = lane < tile_n ? q4g_df2_fast_exp(s_lane - m_tile) : 0.f;
            const float l_tile = q4g_df2_warp_sum(w_lane);
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            o3 *= alpha;
            l_sum = fmaf(alpha, l_sum, l_tile);
            m = m_tile;
            for (int r = 0; r < tile_n; ++r) {
                const float w_r = __shfl_sync(0xffffffffu, w_lane, r);
                if (d0 < D) {
                    const int idx32 = (r << 6) + (lane << 1);
                    float v0, v1, v2, v3;
                    q4g_df2_load_h2(smem_v32, idx32, v0, v1);
                    q4g_df2_load_h2(smem_v32, idx32 + 1, v2, v3);
                    o0 = fmaf(w_r, v0, o0);
                    o1 = fmaf(w_r, v1, o1);
                    o2 = fmaf(w_r, v2, o2);
                    o3 = fmaf(w_r, v3, o3);
                }
            }
        }
        __syncthreads();
        slot_base += tile_n;
        while (slot_base >= W) slot_base -= W;
    }

    // Causal draft-block keys [0 .. p] in FP32, owned by the final split (s == n_splits - 1).
    if (active && s == a.n_splits - 1) {
        for (int b = 0; b <= p; ++b) {
            const size_t kv_off = ((size_t)b * a.n_kv_heads + kv_h) * D;
            const float *k_row = a.blk_k + kv_off;
            const float *v_row = a.blk_v + kv_off;
            float p_dot = 0.f;
            if (d0 < D) {
                p_dot = fmaf(q0, k_row[d0], p_dot);
                p_dot = fmaf(q1, k_row[d0 + 1], p_dot);
                p_dot = fmaf(q2, k_row[d0 + 2], p_dot);
                p_dot = fmaf(q3, k_row[d0 + 3], p_dot);
            }
            const float dot = q4g_df2_warp_sum(p_dot);
            const float m_new = dot > m ? dot : m;
            const float alpha = l_sum > 0.f ? q4g_df2_fast_exp(m - m_new) : 0.f;
            const float beta = q4g_df2_fast_exp(dot - m_new);
            if (d0 < D) {
                o0 = fmaf(beta, v_row[d0], o0 * alpha);
                o1 = fmaf(beta, v_row[d0 + 1], o1 * alpha);
                o2 = fmaf(beta, v_row[d0 + 2], o2 * alpha);
                o3 = fmaf(beta, v_row[d0 + 3], o3 * alpha);
            }
            l_sum = fmaf(alpha, l_sum, beta);
            m = m_new;
        }
    }

    if (active) {
        float *dst = a.partial + ((((size_t)p * a.n_heads + h) * a.n_splits + s) * (size_t)(D + 2));
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l_sum;
        }
        if (d0 < D) {
            dst[2 + d0] = o0;
            dst[2 + d0 + 1] = o1;
            dst[2 + d0 + 2] = o2;
            dst[2 + d0 + 3] = o3;
        }
    }
}

__global__ void __launch_bounds__(128) q4g_dflash2_gqa_combine_kernel(q4g_dflash2_gqa_combine_args a) {
    const int bh = blockIdx.x;
    if (bh >= a.B * a.n_heads) return;
    const int tid = threadIdx.x;
    const int D = a.head_dim;
    const int stride = D + 2;
    const float *base = a.partial + ((size_t)bh * a.n_splits) * (size_t)stride;

    float m = -1e30f;
    for (int s = 0; s < a.n_splits; ++s) {
        const float ls = base[(size_t)s * stride + 1];
        if (ls > 0.f) {
            const float ms = base[(size_t)s * stride];
            if (ms > m) m = ms;
        }
    }
    float l_tot = 0.f;
    float o_acc = 0.f;
    for (int s = 0; s < a.n_splits; ++s) {
        const float ls = base[(size_t)s * stride + 1];
        if (ls > 0.f) {
            const float ms = base[(size_t)s * stride];
            const float w = q4g_df2_fast_exp(ms - m);
            l_tot = fmaf(w, ls, l_tot);
            if (tid < D) o_acc = fmaf(w, base[(size_t)s * stride + 2 + tid], o_acc);
        }
    }
    if (tid < D) {
        float *out_row = a.out + (size_t)bh * D;
        out_row[tid] = l_tot > 0.f ? (o_acc / l_tot) : 0.f;
    }
}

__global__ void __launch_bounds__(256) q4g_dflash2_swiglu_kernel(q4g_dflash2_swiglu_args a) {
    const int v = blockIdx.x;
    if (v >= a.n_vec) return;
    const size_t off = (size_t)v * a.n;
    const float *g = a.gate + off;
    const float *u = a.up + off;
    float *out = a.out + off;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) out[i] = q4g_silu(g[i]) * u[i];
}
