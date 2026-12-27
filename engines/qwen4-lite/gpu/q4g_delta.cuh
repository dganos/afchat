// q4g_delta.cuh: the nodes of the Gated DeltaNet: the state node of a step and the commit node of the sequence
// state. q4g_nodes.h says what each one computes, in which order of float32 operations, and what its arguments
// are; q4g_nodes_twin.cpp holds the twins. Kernel file: see q4g_rt.h. Rule for memory that several threads of
// a block use: see q4g_planes.cuh.
//
// In both nodes a block works on one key head and on the rep value heads that read it. Thread t of the block
// takes element t of the key head (t < Dk) and column t % Dv of value head t / Dv of the block (t < rep * Dv).
// So every channel of the convolution, and every column of S, belongs to one thread of one block: that thread
// may read it and then write it without a __syncthreads. A lane sum is the work of one warp: the warps of the
// block share the sums of a phase, warp w takes the sums w, w + warps of the block, ..
#pragma once

#include "q4g_math.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"

// The last step of a lane sum: `partial` is the sum of the calling lane's terms.
__device__ __forceinline__ float q4g_lane_total(float partial) {
    for (int o = 16; o > 0; o >>= 1) partial = partial + __shfl_xor_sync(0xffffffffu, partial, o);
    return partial;
}

// What a thread of a block of these nodes works on.
struct q4g_delta_place {
    int hk, rep;                          // the key head of the block; value heads per key head
    int key_all, val_all, conv_dim;
    bool key_thread, value_thread;
    int r, j, h;                          // value thread: value head r of the block, column j; h = hk * rep + r
    int q_channel, k_channel, v_channel;  // the channels of the convolution of the thread
};

__device__ __forceinline__ q4g_delta_place q4g_delta_where(const q4g_delta_sizes &d, int hk) {
    q4g_delta_place w;
    const int tid = threadIdx.x;
    w.hk = hk;
    w.rep = d.value_heads / d.key_heads;
    w.key_all = d.key_heads * d.key_dim;
    w.val_all = d.value_heads * d.value_dim;
    w.conv_dim = 2 * w.key_all + w.val_all;
    w.key_thread = tid < d.key_dim;
    w.value_thread = tid < w.rep * d.value_dim;
    w.r = tid / d.value_dim;
    w.j = tid % d.value_dim;
    w.h = hk * w.rep + w.r;
    w.q_channel = hk * d.key_dim + tid;
    w.k_channel = w.key_all + w.q_channel;
    w.v_channel = 2 * w.key_all + hk * w.rep * d.value_dim + tid;
    return w;
}

// rows[r] = rows[r + count] for r = 0 .. K - 2, in the channels of the calling thread.
__device__ __forceinline__ void q4g_delta_move_rows(float *rows, const q4g_delta_place &w, int taps, int count) {
    for (int r = 0; r + 1 < taps; ++r) {
        float *to = rows + (size_t)r * w.conv_dim;
        const float *from = rows + (size_t)(r + count) * w.conv_dim;
        if (w.key_thread) {
            to[w.q_channel] = from[w.q_channel];
            to[w.k_channel] = from[w.k_channel];
        }
        if (w.value_thread) to[w.v_channel] = from[w.v_channel];
    }
}

// The convolution of channel `channel` at position p of the block, with its SiLU.
__device__ __forceinline__ float q4g_delta_conv(const q4g_delta_args &a, int conv_dim, int p, int channel) {
    const float *w = a.conv_w + (size_t)channel * a.sizes.taps;
    float sum = 0.f;
    for (int t = 0; t < a.sizes.taps; ++t) sum = fmaf(w[t], a.rows[(size_t)(p + t) * conv_dim + channel], sum);
    return q4g_silu(sum);
}

// ---- the state node ----------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_delta_node(const q4g_delta_args &a, int block, int /* n_blocks */) {
    const int kDim = q4g::DELTA_MAX_DIM, kVec = q4g::MAX_VEC, kRep = q4g::DELTA_MAX_REP, kWide = q4g::DELTA_MAX_WIDE;
    Q4G_SHARED(float, query, kVec * kDim);          // [position][i]: cq, then q
    Q4G_SHARED(float, key, kVec * kDim);            // [position][i]: ck, then k
    Q4G_SHARED(float, out, kVec * kWide);           // [position][thread]: o
    Q4G_SHARED(float, pair, kVec * kVec);           // [i][p]: kq(i) of position p for i <= p, kk(p) of position i for i > p
    Q4G_SHARED(float, decay, kVec * kRep);          // [position][value head of the block]
    Q4G_SHARED(float, beta, kVec * kRep);           // [position][value head of the block]
    Q4G_SHARED(float, scale, kVec * (2 + kRep));    // [2 * position], [2 * position + 1]: rq, rk;
                                                    // [2 * kVec + position * kRep + value head of the block]: r of the output

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_threads = blockDim.x, n_warps = n_threads >> 5;
    const int n = a.n_pos, hv = a.sizes.value_heads, dk = a.sizes.key_dim, dv = a.sizes.value_dim;
    const q4g_delta_place w = q4g_delta_where(a.sizes, block);
    const int rep = w.rep;

    // The lines of S that the block reads, into the L2 cache while the phases before the read run: lane l of a
    // warp asks for the rows l, l + 32, .. at its column (the 32 columns of a warp mostly share a line).
    if (a.prefetch_s != 0 && w.value_thread) {
        const float *column = a.s + ((size_t)w.h * dk) * dv + w.j;
        for (int i = lane; i < dk; i += 32) q4g_prefetch_l2(column + (size_t)i * dv);
    }
    // decay and beta of every position and value head of the block; the convolution of the thread's channels.
    for (int e = tid; e < n * rep; e += n_threads) {
        const int p = e / rep, r = e % rep, h = w.hk * rep + r;
        const float rate = q4g_exp(a.a_log[h]);
        const float value = q4g_exp(-(rate * q4g_softplus(a.a_raw[p * hv + h] + a.dt_bias[h])));
        decay[p * kRep + r] = value;
        beta[p * kRep + r] = q4g_sigmoid(a.b_raw[p * hv + h]);
        a.decay[p * hv + h] = value;
    }
    float v[kVec];
    for (int p = 0; p < n; ++p) {
        if (w.key_thread) {
            query[p * kDim + tid] = q4g_delta_conv(a, w.conv_dim, p, w.q_channel);
            key[p * kDim + tid] = q4g_delta_conv(a, w.conv_dim, p, w.k_channel);
        }
        v[p] = w.value_thread ? q4g_delta_conv(a, w.conv_dim, p, w.v_channel) : 0.f;
    }
    if (a.keep != 0) q4g_delta_move_rows(a.rows, w, a.sizes.taps, n);
    __syncthreads();

    // rq and rk of every position: sum 2p is that of the query of position p, sum 2p + 1 that of its key.
    for (int e = warp; e < 2 * n; e += n_warps) {
        const float *c = ((e & 1) != 0 ? key : query) + (e >> 1) * kDim;
        float sum = 0.f;
        for (int i = lane; i < dk; i += 32) sum = fmaf(c[i], c[i], sum);
        sum = q4g_lane_total(sum);
        if (lane == 0) scale[e] = 1.f / sqrtf(sum + 1e-6f);
    }
    __syncthreads();
    if (w.key_thread) {
        const float divisor = sqrtf((float)dk);
        for (int p = 0; p < n; ++p) {
            const float q = (query[p * kDim + tid] * scale[2 * p]) / divisor;
            const float k = key[p * kDim + tid] * scale[2 * p + 1];
            query[p * kDim + tid] = q;
            key[p * kDim + tid] = k;
            a.k[(size_t)p * w.key_all + w.hk * dk + tid] = k;
        }
    }
    __syncthreads();

    // The products of the positions: sum n * i + p.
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

    // Column j of value head h: the read of the state, then the positions in their order.
    if (w.value_thread) {
        float *s = a.s + ((size_t)w.h * dk) * dv + w.j;   // S[h][i][j] is s[i * dv]
        float delta[kVec];
        if (a.sequential != 0) {
            // Position after position, each from S as the positions before it would have kept it (q4g_nodes.h).
            for (int p = 0; p < n; ++p) {
                const float factor = decay[p * kRep + w.r];
                float from_k = 0.f, from_q = 0.f;
                for (int first = 0; first < dk; first += 8) {   // 8 values of the column: their loads first
                    float state[8];
                    for (int u = 0; u < 8; ++u) state[u] = first + u < dk ? s[(size_t)(first + u) * dv] : 0.f;
                    for (int u = 0; u < 8 && first + u < dk; ++u) {
                        float x = state[u];
                        for (int e = 0; e < p; ++e) x = x * decay[e * kRep + w.r] + key[e * kDim + first + u] * delta[e];
                        from_k = fmaf(x, key[p * kDim + first + u], from_k);
                        from_q = fmaf(x, query[p * kDim + first + u], from_q);
                    }
                }
                const float mem = factor * from_k, o = factor * from_q;
                delta[p] = (v[p] - mem) * beta[p * kRep + w.r];
                a.delta[(size_t)p * w.val_all + w.h * dv + w.j] = delta[p];
                out[p * kWide + tid] = fmaf(pair[p * kVec + p], delta[p], o);
            }
        } else {
            float from_k[kVec], from_q[kVec];                 // P and R of every position
            for (int p = 0; p < n; ++p) from_k[p] = from_q[p] = 0.f;
            for (int first = 0; first < dk; first += 8) {   // 8 values of the column: their loads first (q4g_prep.cuh)
                float state[8];
                for (int u = 0; u < 8; ++u) state[u] = first + u < dk ? s[(size_t)(first + u) * dv] : 0.f;
                for (int u = 0; u < 8 && first + u < dk; ++u)
                    for (int p = 0; p < n; ++p) {
                        from_k[p] = fmaf(state[u], key[p * kDim + first + u], from_k[p]);
                        from_q[p] = fmaf(state[u], query[p * kDim + first + u], from_q[p]);
                    }
            }
            float weight[kVec];
            float all = 1.f;
            for (int p = 0; p < n; ++p) {
                const float factor = decay[p * kRep + w.r];
                all = p == 0 ? factor : all * factor;
                float mem = all * from_k[p], o = all * from_q[p];
                for (int i = 0; i < p; ++i) {
                    weight[i] = weight[i] * factor;
                    mem = fmaf(weight[i] * pair[p * kVec + i], delta[i], mem);
                    o = fmaf(weight[i] * pair[i * kVec + p], delta[i], o);
                }
                delta[p] = (v[p] - mem) * beta[p * kRep + w.r];
                weight[p] = 1.f;
                a.delta[(size_t)p * w.val_all + w.h * dv + w.j] = delta[p];
                out[p * kWide + tid] = fmaf(pair[p * kVec + p], delta[p], o);
            }
        }
        if (a.keep != 0)   // the positions of the block go into S: the operations of the commit node
            for (int first = 0; first < dk; first += 8) {
                float state[8];
                for (int u = 0; u < 8; ++u) state[u] = first + u < dk ? s[(size_t)(first + u) * dv] : 0.f;
                for (int u = 0; u < 8 && first + u < dk; ++u) {
                    for (int p = 0; p < n; ++p) state[u] = state[u] * decay[p * kRep + w.r] + key[p * kDim + first + u] * delta[p];
                    s[(size_t)(first + u) * dv] = state[u];
                }
            }
    }
    __syncthreads();

    // The norm of the output of every position and value head of the block: sum rep * p + r; then the gate.
    for (int e = warp; e < n * rep; e += n_warps) {
        const int p = e / rep, r = e % rep;
        const float *o = out + p * kWide + r * dv;
        float sum = 0.f;
        for (int j = lane; j < dv; j += 32) sum = fmaf(o[j], o[j], sum);
        sum = q4g_lane_total(sum);
        if (lane == 0) scale[2 * kVec + p * kRep + r] = 1.f / sqrtf(sum / (float)dv + a.eps);
    }
    __syncthreads();
    if (w.value_thread)
        for (int p = 0; p < n; ++p) {
            const size_t at = (size_t)p * w.val_all + w.h * dv + w.j;
            const float z = a.z[at];
            const float gate = a.gate_sigmoid != 0 ? q4g_sigmoid(z) : q4g_silu(z);
            a.gated[at] = (a.norm_w[w.j] * (out[p * kWide + tid] * scale[2 * kVec + p * kRep + w.r])) * gate;
        }
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_delta_kernel(q4g_delta_args a) { q4g_delta_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- the commit node (and the move of the raw keys of the sparse attention) ------------------------------

__device__ __forceinline__ void q4g_commit_node(const q4g_commit_args &a, int block, int /* n_blocks */) {
    const int kDim = q4g::DELTA_MAX_DIM, kVec = q4g::MAX_VEC;
    Q4G_SHARED(float, key, kVec * kDim);   // [position][i]: k of the key head
    const int tid = threadIdx.x;
    const int delta_blocks = a.n_layers > 0 ? a.n_layers * a.sizes.key_heads : 0;
    if (block >= delta_blocks) {   // the raw keys of a sparse-attention layer: thread c owns column c
        float *raw = a.raw + (size_t)(block - delta_blocks) * a.raw_values;
        for (int c = tid; c < a.raw_dim; c += (int)blockDim.x)
            for (int r = 0; r < a.raw_count; ++r) raw[(size_t)r * a.raw_dim + c] = raw[(size_t)(r + a.raw_from) * a.raw_dim + c];
        return;
    }
    const int hk_all = a.sizes.key_heads, hv = a.sizes.value_heads, dk = a.sizes.key_dim, dv = a.sizes.value_dim;
    const int layer = block / hk_all;
    const q4g_delta_place w = q4g_delta_where(a.sizes, block % hk_all);
    const float *decay = a.decay + (size_t)layer * kVec * hv;
    const float *k = a.k + (size_t)layer * kVec * w.key_all;
    const float *delta = a.delta + (size_t)layer * kVec * w.val_all;

    if (w.key_thread)
        for (int p = 0; p < a.count; ++p) key[p * kDim + tid] = k[(size_t)p * w.key_all + w.hk * dk + tid];
    __syncthreads();
    if (w.value_thread) {
        float *s = a.s + (((size_t)layer * hv + w.h) * dk) * dv + w.j;   // S[h][i][j] of the layer is s[i * dv]
        float factor[kVec], term[kVec];
        for (int p = 0; p < a.count; ++p) {
            factor[p] = decay[p * hv + w.h];
            term[p] = delta[(size_t)p * w.val_all + w.h * dv + w.j];
        }
        for (int first = 0; first < dk; first += 8) {   // 8 values of the column: their loads first (q4g_prep.cuh)
            float state[8];
            for (int u = 0; u < 8; ++u) state[u] = first + u < dk ? s[(size_t)(first + u) * dv] : 0.f;
            for (int u = 0; u < 8 && first + u < dk; ++u) {
                for (int p = 0; p < a.count; ++p) state[u] = state[u] * factor[p] + key[p * kDim + first + u] * term[p];
                s[(size_t)(first + u) * dv] = state[u];
            }
        }
    }
    q4g_delta_move_rows(a.rows + (size_t)layer * (a.sizes.taps - 1 + kVec) * w.conv_dim, w, a.sizes.taps, a.count);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_commit_kernel(q4g_commit_args a) { q4g_commit_node(a, (int)blockIdx.x, (int)gridDim.x); }
