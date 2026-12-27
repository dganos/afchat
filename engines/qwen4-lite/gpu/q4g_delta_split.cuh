// q4g_delta_split.cuh: the state node of the Gated DeltaNet for a wide step in three launches (launch_delta_keys,
// launch_delta_values, launch_delta_gate, q4g_wide_nodes.h). Kernel file: see q4g_rt.h. Compiled in
// q4g_wide_kernels.cu.
//
// The values are the values of q4g_delta_wide.cuh (one launch): the same float32 operations in the same order for
// every value. Only the work moves:
//   - keys (grid: chunks x Hk, parallel): per chunk and key head the convolution of the queries and keys, their
//     norms, the scaled queries and keys, the products of the chunk (P and R, `pair`), and per position and value
//     head the decay and beta. q4g_delta_wide.cuh computes these in its serial loop over the chunks; here no
//     chunk waits for the one before;
//   - values (grid: Hv x column groups of `cols` columns, one thread per column): the serial part only. S of the
//     thread's column stays in dynamic shared memory (each thread reads and writes only its own column: no
//     barrier for S); per chunk the convolution of v, the reads of S, delta, the unnormalized output o, the update
//     of S. The block first copies the chunk's queries and keys into shared memory (all threads, one round of
//     loads); they are then read four floats per load when Dk is a multiple of 4;
//   - gate (grid: positions x Hv warps, parallel): the norm of the output and the gate.
// The update terms decay, k, delta (q4g_delta_args) end as in q4g_delta_wide.cuh: written by every chunk at the
// position in the chunk, so that the last chunk's values stay (and, for positions after the last chunk's count,
// those of the chunk before it).
#pragma once

#include "q4g_delta.cuh"
#include "q4g_math.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"
#include "q4g_wide_nodes.h"

// Whether chunk c writes the update terms of position p of the chunk (see above).
__device__ __forceinline__ bool q4g_delta_split_writes(int n_pos, int c, int p) {
    const int last = (n_pos - 1) / q4g::MAX_VEC, n_last = n_pos - last * q4g::MAX_VEC;
    return c == last || (c == last - 1 && p >= n_last);
}

// keys: block = chunk * Hk + hk; at least Dk threads (a multiple of 32).
__device__ __forceinline__ void q4g_delta_keys_node(const q4g_delta_split_args &s, int block) {
    constexpr int kDim = q4g::DELTA_MAX_DIM, kVec = q4g::MAX_VEC;
    Q4G_SHARED(float, query, kVec * kDim);   // [position][i]
    Q4G_SHARED(float, key, kVec * kDim);     // [position][i]
    Q4G_SHARED(float, scale, 2 * kVec);      // [2p], [2p + 1]: rq, rk

    const q4g_delta_args &a = s.d;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_threads = blockDim.x, n_warps = n_threads >> 5;
    const int hv = a.sizes.value_heads, hk_all = a.sizes.key_heads, dk = a.sizes.key_dim, dv = a.sizes.value_dim;
    const int rep = hv / hk_all, c = block / hk_all, hk = block % hk_all;
    const int key_all = hk_all * dk, val_all = hv * dv, conv_dim = 2 * key_all + val_all;
    const int first = c * kVec, n = a.n_pos - first < kVec ? a.n_pos - first : kVec;
    const bool key_thread = tid < dk;
    const int q_channel = hk * dk + tid, k_channel = key_all + q_channel;
    const float *rows = a.rows + (size_t)first * conv_dim;

    // decay and beta of the positions of the chunk, for the rep value heads of the key head.
    for (int e = tid; e < n * rep; e += n_threads) {
        const int p = e / rep, h = hk * rep + e % rep;
        const float rate = q4g_exp(a.a_log[h]);
        const float value = q4g_exp(-(rate * q4g_softplus(a.a_raw[(first + p) * hv + h] + a.dt_bias[h])));
        s.decay_all[(size_t)(first + p) * hv + h] = value;
        s.beta_all[(size_t)(first + p) * hv + h] = q4g_sigmoid(a.b_raw[(first + p) * hv + h]);
        if (q4g_delta_split_writes(a.n_pos, c, p)) a.decay[p * hv + h] = value;
    }
    // v of the rep value heads of the key head (channels 2 key_all + hk rep Dv ..): the convolution and SiLU
    for (int e = tid; e < n * rep * dv; e += n_threads) {
        const int p = e / (rep * dv), r = e - p * (rep * dv);
        const int v_channel = 2 * key_all + hk * rep * dv + r;
        float sv = 0.f;
        for (int t = 0; t < a.sizes.taps; ++t)
            sv = fmaf(a.conv_w[(size_t)v_channel * a.sizes.taps + t], rows[(size_t)(p + t) * conv_dim + v_channel], sv);
        s.v_all[(size_t)(first + p) * val_all + hk * rep * dv + r] = q4g_silu(sv);
    }
    if (key_thread)
        for (int p = 0; p < n; ++p) {
            float sq = 0.f, sk = 0.f;
            for (int t = 0; t < a.sizes.taps; ++t) {
                sq = fmaf(a.conv_w[(size_t)q_channel * a.sizes.taps + t], rows[(size_t)(p + t) * conv_dim + q_channel], sq);
                sk = fmaf(a.conv_w[(size_t)k_channel * a.sizes.taps + t], rows[(size_t)(p + t) * conv_dim + k_channel], sk);
            }
            query[p * kDim + tid] = q4g_silu(sq);
            key[p * kDim + tid] = q4g_silu(sk);
        }
    __syncthreads();
    for (int e = warp; e < 2 * n; e += n_warps) {
        const float *v = ((e & 1) != 0 ? key : query) + (e >> 1) * kDim;
        float sum = 0.f;
        for (int i = lane; i < dk; i += 32) sum = fmaf(v[i], v[i], sum);
        sum = q4g_lane_total(sum);
        if (lane == 0) scale[e] = 1.f / sqrtf(sum + 1e-6f);
    }
    __syncthreads();
    if (key_thread) {
        const float divisor = sqrtf((float)dk);
        for (int p = 0; p < n; ++p) {
            const float q = (query[p * kDim + tid] * scale[2 * p]) / divisor;
            const float k = key[p * kDim + tid] * scale[2 * p + 1];
            query[p * kDim + tid] = q;
            key[p * kDim + tid] = k;
            s.qs[(size_t)(first + p) * key_all + hk * dk + tid] = q;
            s.ks[(size_t)(first + p) * key_all + hk * dk + tid] = k;
            if (q4g_delta_split_writes(a.n_pos, c, p)) a.k[(size_t)p * key_all + hk * dk + tid] = k;
        }
    }
    __syncthreads();
    float *pair = s.pair + ((size_t)c * hk_all + hk) * (kVec * kVec);
    for (int e = warp; e < n * n; e += n_warps) {
        const int i = e / n, p = e % n;
        const float *left = key + (i < p ? i : p) * kDim;
        const float *right = i <= p ? query + p * kDim : key + i * kDim;
        float sum = 0.f;
        for (int t = lane; t < dk; t += 32) sum = fmaf(left[t], right[t], sum);
        sum = q4g_lane_total(sum);
        if (lane == 0) pair[i * kVec + p] = sum;
    }
}

// Four floats at p (16-byte aligned): one 16-byte load on the device.
struct q4g_delta_f4 {
    float x, y, z, w;
};
__device__ __forceinline__ q4g_delta_f4 q4g_delta_load4(const float *p) {
#if defined(__CUDACC__)
    const float4 v = *reinterpret_cast<const float4 *>(p);
    return {v.x, v.y, v.z, v.w};
#else
    return {p[0], p[1], p[2], p[3]};
#endif
}
// Copies four floats (16-byte aligned at both ends): one 16-byte load and store on the device.
__device__ __forceinline__ void q4g_delta_copy4(float *to, const float *from) {
#if defined(__CUDACC__)
    *reinterpret_cast<float4 *>(to) = *reinterpret_cast<const float4 *>(from);
#else
    to[0] = from[0];
    to[1] = from[1];
    to[2] = from[2];
    to[3] = from[3];
#endif
}

// values: block = h * groups + g (groups = ceil(Dv / cols)); `cols` threads; column j = g * cols + thread.
// Dynamic shared memory: Dk x cols floats (S), then the scaled queries and keys of the chunk, MAX_VEC x Dk floats
// each, then its products, decay and beta (MAX_VEC^2 + 2 MAX_VEC floats), copied by all threads of the block at the start of each chunk (one round of loads per chunk, then 16-byte
// shared loads that all threads of a warp read at the same address).
__device__ __forceinline__ void q4g_delta_values_node(const q4g_delta_split_args &s, int block) {
    constexpr int kVec = q4g::MAX_VEC;
    Q4G_DYN_SHARED(float, state);   // [i][thread]: S of the thread's column; then qsh, ksh

    const q4g_delta_args &a = s.d;
    const int tid = threadIdx.x, cols = s.cols;
    const int hv = a.sizes.value_heads, hk_all = a.sizes.key_heads, dk = a.sizes.key_dim, dv = a.sizes.value_dim;
    const int groups = (dv + cols - 1) / cols, h = block / groups, g = block % groups;
    const int rep = hv / hk_all, hk = h / rep;
    const int key_all = hk_all * dk, val_all = hv * dv;
    const int j = g * cols + tid;
    const bool active = j < dv;   // every thread takes part in the copies and barriers
    float *qsh = state + (size_t)dk * cols, *ksh = qsh + kVec * dk;   // [position][i]
    float *psh = ksh + kVec * dk, *dsh = psh + kVec * kVec, *bsh = dsh + kVec;   // pair, decay, beta of the chunk
    const bool by4 = (dk & 3) == 0;
    float *s_global = a.s + (size_t)h * dk * dv;

    if (active)
        for (int i = 0; i < dk; ++i) state[i * cols + tid] = s_global[(size_t)i * dv + j];

    for (int first = 0, c = 0; first < a.n_pos; first += kVec, ++c) {
        const int n = a.n_pos - first < kVec ? a.n_pos - first : kVec;
        {
            const float *qg = s.qs + (size_t)first * key_all + hk * dk, *kg = s.ks + (size_t)first * key_all + hk * dk;
            __syncthreads();   // the chunk before has read qsh and ksh
            if (by4) {
                const int per = dk >> 2;
                for (int e = tid; e < n * per; e += cols) {
                    const int p = e / per, i = (e - p * per) << 2;
                    q4g_delta_copy4(qsh + p * dk + i, qg + (size_t)p * key_all + i);
                    q4g_delta_copy4(ksh + p * dk + i, kg + (size_t)p * key_all + i);
                }
            } else {
                for (int e = tid; e < n * dk; e += cols) {
                    const int p = e / dk, i = e - p * dk;
                    qsh[p * dk + i] = qg[(size_t)p * key_all + i];
                    ksh[p * dk + i] = kg[(size_t)p * key_all + i];
                }
            }
            const float *pg = s.pair + ((size_t)c * hk_all + hk) * (kVec * kVec);
            for (int e = tid; e < kVec * kVec; e += cols) psh[e] = pg[e];
            for (int e = tid; e < n; e += cols) {
                dsh[e] = s.decay_all[(size_t)(first + e) * hv + h];
                bsh[e] = s.beta_all[(size_t)(first + e) * hv + h];
            }
            __syncthreads();
        }
        if (!active) continue;
        const float *qs = qsh, *ks = ksh, *pair = psh;
        float v[kVec], decay[kVec], beta[kVec];
        Q4G_UNROLL
        for (int p = 0; p < kVec; ++p) {
            v[p] = decay[p] = beta[p] = 0.f;
            if (p >= n) continue;
            v[p] = s.v_all[(size_t)(first + p) * val_all + h * dv + j];
            decay[p] = dsh[p];
            beta[p] = bsh[p];
        }
        float delta[kVec], from_k[kVec], from_q[kVec], weight[kVec];
        Q4G_UNROLL
        for (int p = 0; p < kVec; ++p) delta[p] = from_k[p] = from_q[p] = weight[p] = 0.f;
        if (by4 && n == kVec) {   // a full chunk: no test per position, so the loads of all positions go first
            for (int i = 0; i < dk; i += 4) {
                const float s0 = state[i * cols + tid], s1 = state[(i + 1) * cols + tid], s2 = state[(i + 2) * cols + tid],
                            s3 = state[(i + 3) * cols + tid];
                q4g_delta_f4 k4[kVec], q4[kVec];
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p) {
                    k4[p] = q4g_delta_load4(ks + p * dk + i);
                    q4[p] = q4g_delta_load4(qs + p * dk + i);
                }
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p) {
                    from_k[p] = fmaf(s0, k4[p].x, from_k[p]);
                    from_k[p] = fmaf(s1, k4[p].y, from_k[p]);
                    from_k[p] = fmaf(s2, k4[p].z, from_k[p]);
                    from_k[p] = fmaf(s3, k4[p].w, from_k[p]);
                    from_q[p] = fmaf(s0, q4[p].x, from_q[p]);
                    from_q[p] = fmaf(s1, q4[p].y, from_q[p]);
                    from_q[p] = fmaf(s2, q4[p].z, from_q[p]);
                    from_q[p] = fmaf(s3, q4[p].w, from_q[p]);
                }
            }
        } else if (by4) {
            for (int i = 0; i < dk; i += 4) {
                const float s0 = state[i * cols + tid], s1 = state[(i + 1) * cols + tid], s2 = state[(i + 2) * cols + tid],
                            s3 = state[(i + 3) * cols + tid];
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p)
                    if (p < n) {
                        const q4g_delta_f4 k4 = q4g_delta_load4(ks + p * dk + i), q4 = q4g_delta_load4(qs + p * dk + i);
                        from_k[p] = fmaf(s0, k4.x, from_k[p]);
                        from_k[p] = fmaf(s1, k4.y, from_k[p]);
                        from_k[p] = fmaf(s2, k4.z, from_k[p]);
                        from_k[p] = fmaf(s3, k4.w, from_k[p]);
                        from_q[p] = fmaf(s0, q4.x, from_q[p]);
                        from_q[p] = fmaf(s1, q4.y, from_q[p]);
                        from_q[p] = fmaf(s2, q4.z, from_q[p]);
                        from_q[p] = fmaf(s3, q4.w, from_q[p]);
                    }
            }
        } else {
            for (int i = 0; i < dk; ++i) {
                const float st = state[i * cols + tid];
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p)
                    if (p < n) {
                        from_k[p] = fmaf(st, ks[p * dk + i], from_k[p]);
                        from_q[p] = fmaf(st, qs[p * dk + i], from_q[p]);
                    }
            }
        }
        float all = 1.f;
        Q4G_UNROLL
        for (int p = 0; p < kVec; ++p) {
            if (p >= n) continue;
            const float factor = decay[p];
            all = p == 0 ? factor : all * factor;
            float mem = all * from_k[p], o = all * from_q[p];
            Q4G_UNROLL
            for (int i = 0; i < p; ++i) {
                weight[i] = weight[i] * factor;
                mem = fmaf(weight[i] * pair[p * kVec + i], delta[i], mem);
                o = fmaf(weight[i] * pair[i * kVec + p], delta[i], o);
            }
            delta[p] = (v[p] - mem) * beta[p];
            weight[p] = 1.f;
            if (q4g_delta_split_writes(a.n_pos, c, p)) a.delta[(size_t)p * val_all + h * dv + j] = delta[p];
            s.o[(size_t)(first + p) * val_all + h * dv + j] = fmaf(pair[p * kVec + p], delta[p], o);
        }
        // keep: the positions of the chunk go into S
        if (by4 && n == kVec) {
            for (int i = 0; i < dk; i += 4) {
                float s0 = state[i * cols + tid], s1 = state[(i + 1) * cols + tid], s2 = state[(i + 2) * cols + tid],
                      s3 = state[(i + 3) * cols + tid];
                q4g_delta_f4 k4[kVec];
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p) k4[p] = q4g_delta_load4(ks + p * dk + i);
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p) {
                    s0 = s0 * decay[p] + k4[p].x * delta[p];
                    s1 = s1 * decay[p] + k4[p].y * delta[p];
                    s2 = s2 * decay[p] + k4[p].z * delta[p];
                    s3 = s3 * decay[p] + k4[p].w * delta[p];
                }
                state[i * cols + tid] = s0;
                state[(i + 1) * cols + tid] = s1;
                state[(i + 2) * cols + tid] = s2;
                state[(i + 3) * cols + tid] = s3;
            }
        } else if (by4) {
            for (int i = 0; i < dk; i += 4) {
                float s0 = state[i * cols + tid], s1 = state[(i + 1) * cols + tid], s2 = state[(i + 2) * cols + tid],
                      s3 = state[(i + 3) * cols + tid];
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p)
                    if (p < n) {
                        const q4g_delta_f4 k4 = q4g_delta_load4(ks + p * dk + i);
                        s0 = s0 * decay[p] + k4.x * delta[p];
                        s1 = s1 * decay[p] + k4.y * delta[p];
                        s2 = s2 * decay[p] + k4.z * delta[p];
                        s3 = s3 * decay[p] + k4.w * delta[p];
                    }
                state[i * cols + tid] = s0;
                state[(i + 1) * cols + tid] = s1;
                state[(i + 2) * cols + tid] = s2;
                state[(i + 3) * cols + tid] = s3;
            }
        } else {
            for (int i = 0; i < dk; ++i) {
                float st = state[i * cols + tid];
                Q4G_UNROLL
                for (int p = 0; p < kVec; ++p)
                    if (p < n) st = st * decay[p] + ks[p * dk + i] * delta[p];
                state[i * cols + tid] = st;
            }
        }
    }
    if (active)
        for (int i = 0; i < dk; ++i) s_global[(size_t)i * dv + j] = state[i * cols + tid];
}

// gate: warp w of block b works on item 8 b + w = position * Hv + h (DELTA_GATE_THREADS threads).
__device__ __forceinline__ void q4g_delta_gate_node(const q4g_delta_split_args &s, int block) {
    const q4g_delta_args &a = s.d;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int hv = a.sizes.value_heads, dv = a.sizes.value_dim, val_all = hv * dv;
    const int item = block * (q4g::DELTA_GATE_THREADS / 32) + warp;
    if (item >= a.n_pos * hv) return;   // the whole warp
    const int pos = item / hv, h = item % hv;
    const float *o = s.o + (size_t)pos * val_all + h * dv;
    float sum = 0.f;
    for (int jj = lane; jj < dv; jj += 32) sum = fmaf(o[jj], o[jj], sum);
    sum = q4g_lane_total(sum);
    const float scale = 1.f / sqrtf(sum / (float)dv + a.eps);
    for (int j = lane; j < dv; j += 32) {
        const size_t at = (size_t)pos * val_all + h * dv + j;
        const float z = a.z[at];
        const float gate = a.gate_sigmoid != 0 ? q4g_sigmoid(z) : q4g_silu(z);
        a.gated[at] = (a.norm_w[j] * (o[j] * scale)) * gate;
    }
}

__global__ void __launch_bounds__(q4g::DELTA_MAX_DIM, 4) q4g_delta_keys_kernel(q4g_delta_split_args s) { q4g_delta_keys_node(s, (int)blockIdx.x); }
__global__ void __launch_bounds__(q4g::DELTA_SPLIT_MAX_COLS, 2) q4g_delta_values_kernel(q4g_delta_split_args s) {
    q4g_delta_values_node(s, (int)blockIdx.x);
}
__global__ void __launch_bounds__(q4g::DELTA_GATE_THREADS, 4) q4g_delta_gate_kernel(q4g_delta_split_args s) { q4g_delta_gate_node(s, (int)blockIdx.x); }
