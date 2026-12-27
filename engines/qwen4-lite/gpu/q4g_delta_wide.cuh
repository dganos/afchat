// q4g_delta_wide.cuh: the state node of the Gated DeltaNet for a wide step (launch_delta_wide, q4g_wide_nodes.h):
// all chunks of MAX_VEC positions of the step, in order, in ONE launch, each chunk kept at once (keep = 1). Kernel
// file: see q4g_rt.h. Compiled in q4g_wide_kernels.cu.
//
// What a chunk computes is what q4g_delta_node (q4g_delta.cuh) computes for it with keep = 1 and sequential = 0:
// the same float32 operations in the same order, for every value. Differences in the work only:
//   - a block works on ONE value head h (grid: Hv blocks; the node of q4g_delta.cuh: one key head and its rep value
//     heads per block). The queries and keys of key head h / rep are computed by each of its rep blocks (the same
//     operations: the same values, written to a.k by each);
//   - S of the head stays in shared memory from the first chunk to the end of the last (Dk x Dv floats, dynamic
//     shared memory), and the vectors of a position (v, the reads P and R, delta, the weights, the outputs) are
//     arrays of MAX_VEC indexed by unrolled loops: registers (the node of q4g_delta.cuh, at 64 registers for 1,024
//     threads, keeps them in local memory);
//   - the rows of the convolution are not moved after a chunk (the node's keep moves the last K - 1 rows to the
//     front of the chunk's window): chunk c reads its window at rows + MAX_VEC c rows, which already holds the
//     K - 1 rows before it. The caller copies the last K - 1 rows of the step (rows + n_pos rows) into the state.
#pragma once

#include "q4g_delta.cuh"
#include "q4g_math.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"

// a: the arguments of the state node for the whole step (n_pos up to WIDE_MAX_POS; z, a_raw, b_raw, gated at
// position 0; rows: the K - 1 kept rows, then the rows of the n_pos positions; keep = 1, sequential = 0).
__device__ __forceinline__ void q4g_delta_wide_node(const q4g_delta_args &a, int block) {
    constexpr int kDim = q4g::DELTA_MAX_DIM, kVec = q4g::MAX_VEC;
    Q4G_SHARED(float, query, kVec * kDim);   // [position][i]
    Q4G_SHARED(float, key, kVec * kDim);     // [position][i]
    Q4G_SHARED(float, out, kVec * kDim);     // [position][j]: o of the head
    Q4G_SHARED(float, pair, kVec * kVec);    // as q4g_delta_node
    Q4G_SHARED(float, decay, kVec);          // [position]
    Q4G_SHARED(float, beta, kVec);           // [position]
    Q4G_SHARED(float, scale, 3 * kVec);      // [2p], [2p + 1]: rq, rk; [2 kVec + p]: r of the output
    Q4G_DYN_SHARED(float, state);            // [i][j]: S of the head

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_threads = blockDim.x, n_warps = n_threads >> 5;
    const int hv = a.sizes.value_heads, hk_all = a.sizes.key_heads, dk = a.sizes.key_dim, dv = a.sizes.value_dim;
    const int rep = hv / hk_all, h = block, hk = h / rep;
    const int key_all = hk_all * dk, val_all = hv * dv, conv_dim = 2 * key_all + val_all;
    const bool key_thread = tid < dk, value_thread = tid < dv;
    const int j = tid;
    const int q_channel = hk * dk + tid, k_channel = key_all + q_channel, v_channel = 2 * key_all + h * dv + j;
    float *s_global = a.s + (size_t)h * dk * dv;

    if (value_thread)
        for (int i = 0; i < dk; ++i) state[i * dv + j] = s_global[(size_t)i * dv + j];
    const float rate = q4g_exp(a.a_log[h]);

    for (int first = 0; first < a.n_pos; first += kVec) {
        const int n = a.n_pos - first < kVec ? a.n_pos - first : kVec;
        const float *rows = a.rows + (size_t)first * conv_dim;
        __syncthreads();   // the chunk before is done with the shared arrays
        // decay and beta of the positions of the chunk; the convolution of the thread's channels.
        for (int p = tid; p < n; p += n_threads) {
            const float value = q4g_exp(-(rate * q4g_softplus(a.a_raw[(first + p) * hv + h] + a.dt_bias[h])));
            decay[p] = value;
            beta[p] = q4g_sigmoid(a.b_raw[(first + p) * hv + h]);
            a.decay[p * hv + h] = value;
        }
        float v[kVec];
        Q4G_UNROLL
        for (int p = 0; p < kVec; ++p) {
            v[p] = 0.f;
            if (p >= n) continue;
            if (key_thread) {
                float sq = 0.f, sk = 0.f;
                for (int t = 0; t < a.sizes.taps; ++t) {
                    sq = fmaf(a.conv_w[(size_t)q_channel * a.sizes.taps + t], rows[(size_t)(p + t) * conv_dim + q_channel], sq);
                    sk = fmaf(a.conv_w[(size_t)k_channel * a.sizes.taps + t], rows[(size_t)(p + t) * conv_dim + k_channel], sk);
                }
                query[p * kDim + tid] = q4g_silu(sq);
                key[p * kDim + tid] = q4g_silu(sk);
            }
            if (value_thread) {
                float sv = 0.f;
                for (int t = 0; t < a.sizes.taps; ++t)
                    sv = fmaf(a.conv_w[(size_t)v_channel * a.sizes.taps + t], rows[(size_t)(p + t) * conv_dim + v_channel], sv);
                v[p] = q4g_silu(sv);
            }
        }
        __syncthreads();
        for (int e = warp; e < 2 * n; e += n_warps) {
            const float *c = ((e & 1) != 0 ? key : query) + (e >> 1) * kDim;
            float sum = 0.f;
            for (int i = lane; i < dk; i += 32) sum = fmaf(c[i], c[i], sum);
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
                a.k[(size_t)p * key_all + hk * dk + tid] = k;
            }
        }
        __syncthreads();
        for (int e = warp; e < n * n; e += n_warps) {
            const int i = e / n, p = e % n;
            const float *left = key + (i < p ? i : p) * kDim;
            const float *right = i <= p ? query + p * kDim : key + i * kDim;
            float sum = 0.f;
            for (int t = lane; t < dk; t += 32) sum = fmaf(left[t], right[t], sum);
            sum = q4g_lane_total(sum);
            if (lane == 0) pair[i * kVec + p] = sum;
        }
        __syncthreads();
        if (value_thread) {
            float delta[kVec], from_k[kVec], from_q[kVec], weight[kVec];
            Q4G_UNROLL
            for (int p = 0; p < kVec; ++p) delta[p] = from_k[p] = from_q[p] = weight[p] = 0.f;
            for (int first_i = 0; first_i < dk; first_i += 8) {
                float st[8];
                Q4G_UNROLL
                for (int u = 0; u < 8; ++u) st[u] = first_i + u < dk ? state[(first_i + u) * dv + j] : 0.f;
                for (int u = 0; u < 8 && first_i + u < dk; ++u)
                    Q4G_UNROLL
                for (int p = 0; p < kVec; ++p)
                    if (p < n) {
                        from_k[p] = fmaf(st[u], key[p * kDim + first_i + u], from_k[p]);
                        from_q[p] = fmaf(st[u], query[p * kDim + first_i + u], from_q[p]);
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
                a.delta[(size_t)p * val_all + h * dv + j] = delta[p];
                out[p * kDim + j] = fmaf(pair[p * kVec + p], delta[p], o);
            }
            // keep: the positions of the chunk go into S (the operations of the commit node)
            for (int first_i = 0; first_i < dk; first_i += 8) {
                float st[8];
                Q4G_UNROLL
                for (int u = 0; u < 8; ++u) st[u] = first_i + u < dk ? state[(first_i + u) * dv + j] : 0.f;
                for (int u = 0; u < 8 && first_i + u < dk; ++u) {
                    Q4G_UNROLL
                    for (int p = 0; p < kVec; ++p)
                        if (p < n) st[u] = st[u] * decay[p] + key[p * kDim + first_i + u] * delta[p];
                    state[(first_i + u) * dv + j] = st[u];
                }
            }
        }
        __syncthreads();
        for (int p = warp; p < n; p += n_warps) {
            const float *o = out + p * kDim;
            float sum = 0.f;
            for (int jj = lane; jj < dv; jj += 32) sum = fmaf(o[jj], o[jj], sum);
            sum = q4g_lane_total(sum);
            if (lane == 0) scale[2 * kVec + p] = 1.f / sqrtf(sum / (float)dv + a.eps);
        }
        __syncthreads();
        if (value_thread)
            for (int p = 0; p < n; ++p) {
                const size_t at = (size_t)(first + p) * val_all + h * dv + j;
                const float z = a.z[at];
                const float gate = a.gate_sigmoid != 0 ? q4g_sigmoid(z) : q4g_silu(z);
                a.gated[at] = (a.norm_w[j] * (out[p * kDim + j] * scale[2 * kVec + p])) * gate;
            }
    }
    if (value_thread)
        for (int i = 0; i < dk; ++i) s_global[(size_t)i * dv + j] = state[i * dv + j];
}

// A block of max(Dk, Dv) threads (rounded up to 32, at most DELTA_MAX_DIM); 2 blocks per multiprocessor.
__global__ void __launch_bounds__(q4g::DELTA_MAX_DIM, 2) q4g_delta_wide_kernel(q4g_delta_args a) { q4g_delta_wide_node(a, (int)blockIdx.x); }
