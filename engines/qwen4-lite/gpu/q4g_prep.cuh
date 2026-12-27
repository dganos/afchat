// q4g_prep.cuh: the prep nodes, the hyper-connection write, and the node of the entry point digit_planes.
// q4g_nodes.h says what each node computes, in which order of float32 operations, and what its arguments are;
// q4g_nodes_twin.cpp holds the twins. Kernel file: see q4g_rt.h. Rule for memory that several threads of a
// block use: see q4g_planes.cuh.
//
// In the elementwise work of a node, thread i of the block takes the elements i, i + blockDim.x, .. of the
// block's vector.
//
// Speed: a thread waits for every load from device memory that the next operation needs. So the loads of an
// element (or of the next 8 terms of a sum) are written first, as a group that does not wait for each other,
// and the arithmetic follows in its fixed order; values that all elements share are read once before the loop;
// what several threads read again and again is kept in shared memory. None of this changes a result.
#pragma once

#include "q4g_math.h"
#include "q4g_nodes.h"
#include "q4g_planes.cuh"
#include "q4g_rt.h"

// ---- planes only: the node of the entry point digit_planes -------------------------------------------------
// (q4g_planes_args: q4g_nodes.h)

// Grid: one block per vector. Block: any multiple of 32 threads. Thread i takes the columns i, i + blockDim.x, ..
// for amax.
__device__ __forceinline__ void q4g_planes_node(const q4g_planes_args &a, int block, int /* n_blocks */) {
    const float *x = a.x + (size_t)block * a.cols;
    unsigned int top = 0u;
    for (int j = (int)threadIdx.x; j < a.cols; j += (int)blockDim.x) top = q4g_larger(top, q4g_magnitude(x[j]));
    const q4g_planes_out out = {a.digit_bits == 4 ? a.planes : nullptr, a.digit_bits == 8 ? a.planes : nullptr, a.sx};
    q4g_write_planes(x, a.cols, q4g_block_max(top), out, block);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_planes_kernel(q4g_planes_args a) { q4g_planes_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- the write ---------------------------------------------------------------------------------------------

// The write of position p. Every thread of the block calls it; it holds no collective operation.
__device__ __forceinline__ void q4g_write_position(const q4g_write_args &a, int p) {
    if (a.mode == q4g::WRITE_NONE) return;
    const int hid = a.hid;
    const bool moe = a.mode == q4g::WRITE_MOE;
    float *h = a.h + (size_t)p * q4g::STREAMS * hid, *y = a.y + (size_t)p * hid;
    // The values of the position.
    float inject[q4g::STREAMS], weight[q4g::TOP_K];
    for (int s = 0; s < q4g::STREAMS; ++s) inject[s] = a.inject[(size_t)p * q4g::STREAMS + s];
    for (int slot = 0; slot < q4g::TOP_K; ++slot) weight[slot] = moe ? a.weight[p * q4g::TOP_K + slot] : 0.f;
    const float gate = moe ? q4g_sigmoid(a.gate[p]) : 0.f;
    const float *out = moe ? a.out + (size_t)p * q4g::TOP_K * hid : nullptr;
    const float *shared_out = moe ? a.shared_out + (size_t)p * hid : nullptr;
    // Two elements j of the thread at a time: the loads of both first.
    for (int j0 = (int)threadIdx.x; j0 < hid; j0 += 2 * (int)blockDim.x) {
        float before[2][q4g::STREAMS], o[2][q4g::TOP_K], shared[2], given[2];
        for (int e = 0; e < 2; ++e) {
            const int j = j0 + e * (int)blockDim.x;
            if (j >= hid) continue;
            for (int s = 0; s < q4g::STREAMS; ++s) before[e][s] = h[(size_t)s * hid + j];
            if (moe) {
                for (int slot = 0; slot < q4g::TOP_K; ++slot) o[e][slot] = out[(size_t)slot * hid + j];
                shared[e] = shared_out[j];
            } else {
                given[e] = y[j];
            }
        }
        for (int e = 0; e < 2; ++e) {
            const int j = j0 + e * (int)blockDim.x;
            if (j >= hid) continue;
            float v;
            if (moe) {
                v = 0.f;
                for (int slot = 0; slot < q4g::TOP_K; ++slot) v = fmaf(weight[slot], o[e][slot], v);
                v = fmaf(gate, shared[e], v);
                y[j] = v;
            } else {
                v = given[e];
            }
            for (int s = 0; s < q4g::STREAMS; ++s) h[(size_t)s * hid + j] = fmaf(inject[s], v, before[e][s]);
        }
    }
}

__device__ __forceinline__ void q4g_write_node(const q4g_write_args &a, int block, int /* n_blocks */) {
    q4g_write_position(a, block);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_write_kernel(q4g_write_args a) { q4g_write_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- prep A ------------------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_prep_a_node(const q4g_prep_a_args &a, int block, int /* n_blocks */) {
    Q4G_SHARED(float, rms, q4g::STREAMS);   // r of each stream
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hid = a.write.hid, hh = q4g::STREAMS * hid;
    const float *h = a.write.h + (size_t)block * hh;
    q4g_write_position(a.write, block);
    __syncthreads();
    if (warp < q4g::STREAMS) {   // warp s: the lane sum of the squares of stream s
        const float *stream = h + (size_t)warp * hid;
        float sum = 0.f;
        int j = lane;
        for (; j + 15 * 32 < hid; j += 16 * 32) {   // the next 16 terms of the lane
            float v[16];
            for (int u = 0; u < 16; ++u) v[u] = stream[j + 32 * u];
            for (int u = 0; u < 16; ++u) sum = fmaf(v[u], v[u], sum);
        }
        for (; j < hid; j += 32) sum = fmaf(stream[j], stream[j], sum);
        for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) rms[warp] = 1.f / sqrtf(sum / (float)hid + a.eps);
    }
    __syncthreads();
    float *normed = a.normed + (size_t)block * hh;
    unsigned int top = 0u;
    const int step = (int)blockDim.x;
    for (int i0 = tid; i0 < hh; i0 += 8 * step) {   // 8 elements of the thread at a time: their loads first
        float value[8], weight[8];
        for (int u = 0; u < 8; ++u) {
            const int i = i0 + u * step;
            if (i < hh) {
                value[u] = h[i];
                weight[u] = a.norm1p[i];
            }
        }
        for (int u = 0; u < 8; ++u) {
            const int i = i0 + u * step;
            if (i >= hh) break;
            const float v = (value[u] * rms[i / hid]) * weight[u];
            normed[i] = v;
            top = q4g_larger(top, q4g_magnitude(v));
        }
    }
    q4g_finish_planes(normed, hh, top, a.planes, block);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_prep_a_kernel(q4g_prep_a_args a) { q4g_prep_a_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- prep B ------------------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_prep_b_node(const q4g_prep_b_args &a, int block, int /* n_blocks */) {
    const int tid = threadIdx.x;
    const float *down = a.down + (size_t)block * a.rank;
    float *d = a.d + (size_t)block * a.rank;
    unsigned int top = 0u;
    for (int i = tid; i < a.rank; i += (int)blockDim.x) {
        const float v = q4g_silu(0.25f * down[i]);
        d[i] = v;
        top = q4g_larger(top, q4g_magnitude(v));
    }
    if (a.inject_raw != nullptr && tid < q4g::STREAMS) {
        const size_t at = (size_t)block * q4g::STREAMS + tid;
        a.inject[at] = 2.f * q4g_sigmoid(0.25f * a.inject_raw[at]);
    }
    q4g_finish_planes(d, a.rank, top, a.planes, block);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_prep_b_kernel(q4g_prep_b_args a) { q4g_prep_b_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- prep C ------------------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_prep_c_node(const q4g_prep_c_args &a, int block, int /* n_blocks */) {
    const int hid = a.hid;
    const float *u = a.u + (size_t)block * q4g::STREAMS * hid, *normed = a.normed + (size_t)block * q4g::STREAMS * hid;
    float *x = a.x + (size_t)block * hid;
    unsigned int top = 0u;
    const int step = (int)blockDim.x;
    for (int j0 = (int)threadIdx.x; j0 < hid; j0 += 4 * step) {   // 4 elements of the thread at a time
        float gate[4][q4g::STREAMS], value[4][q4g::STREAMS];
        for (int e = 0; e < 4; ++e) {
            const int j = j0 + e * step;
            if (j >= hid) continue;
            for (int s = 0; s < q4g::STREAMS; ++s) {
                gate[e][s] = u[(size_t)s * hid + j];
                value[e][s] = normed[(size_t)s * hid + j];
            }
        }
        for (int e = 0; e < 4; ++e) {
            const int j = j0 + e * step;
            if (j >= hid) break;
            float acc = 0.f;
            for (int s = 0; s < q4g::STREAMS; ++s) acc = fmaf(q4g_sigmoid(gate[e][s]), value[e][s], acc);
            const float v = 0.25f * acc;
            x[j] = v;
            top = q4g_larger(top, q4g_magnitude(v));
        }
    }
    q4g_finish_planes(x, hid, top, a.planes, block);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_prep_c_kernel(q4g_prep_c_args a) { q4g_prep_c_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- prep D ------------------------------------------------------------------------------------------------

// The router of all positions and the work list: the last block of prep D. Warp p < n_pos computes the
// probabilities of position p (lane l takes the experts l, l + 32, ..). The ranks and the work list are the work
// of all threads of the block: thread t takes the (position, expert) pairs t, t + blockDim.x, .. and the experts
// t, t + blockDim.x, .. The probabilities that the ranks compare are in shared memory.
__device__ __forceinline__ void q4g_route_block(const q4g_prep_d_args &a) {
    // slot_of[expert * MAX_VEC + position]: the slot of the expert at the position, or -1
    Q4G_SHARED(signed char, slot_of, q4g::MAX_EXPERTS * q4g::MAX_VEC);
    Q4G_SHARED(float, prob, q4g::MAX_VEC * q4g::MAX_EXPERTS);   // [position][expert]
    Q4G_SHARED(int, sums, 33);                                  // q4g_block_prefix
    const int tid = threadIdx.x, lane = tid & 31, p = tid >> 5, n_threads = blockDim.x, n = a.experts;
    const bool active = p < a.n_pos;
    for (int i = tid; i < n * q4g::MAX_VEC; i += n_threads) slot_of[i] = -1;
    if (active) {
        const float *logits = a.logits + (size_t)p * n;
        float *probs = a.probs + (size_t)p * n, *mine = prob + p * q4g::MAX_EXPERTS;
        unsigned int key = 0u;
        for (int i = lane; i < n; i += 32) key = q4g_larger(key, q4g_order_key(logits[i]));
        for (int o = 16; o > 0; o >>= 1) key = q4g_larger(key, __shfl_xor_sync(0xffffffffu, key, o));
        const float top = q4g_key_float(key);
        float sum = 0.f;
        for (int i = lane; i < n; i += 32) {
            const float e = q4g_exp(logits[i] - top);
            mine[i] = e;
            sum = sum + e;
        }
        for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, o);
        for (int i = lane; i < n; i += 32) {
            const float value = mine[i] / sum;
            mine[i] = value;
            probs[i] = value;
        }
    }
    __syncthreads();
    // The rank of every expert at every position; the experts of the ranks below TOP_K.
    for (int e = tid; e < a.n_pos * n; e += n_threads) {
        const int q = e / n, i = e - q * n;
        const float *of = prob + q * q4g::MAX_EXPERTS;
        const unsigned int mine = __float_as_uint(of[i]);
        // The count stops early once it reaches TOP_K, tested after every 8 experts: the loads of 8 come first.
        // Past TOP_K its value is not used, so the result is that of a count of all experts.
        int rank = 0;
        for (int k0 = 0; k0 < n && rank < q4g::TOP_K; k0 += 8) {
            unsigned int other[8];
            for (int u = 0; u < 8; ++u) other[u] = k0 + u < n ? __float_as_uint(of[k0 + u]) : 0u;
            for (int u = 0; u < 8; ++u) {
                const int k = k0 + u;
                rank += (k < n && (other[u] > mine || (other[u] == mine && k < i))) ? 1 : 0;
            }
        }
        if (rank < q4g::TOP_K) {
            a.sel[q * q4g::TOP_K + rank] = i;
            slot_of[i * q4g::MAX_VEC + q] = (signed char)rank;
        }
    }
    __syncthreads();
    if (active && lane == 0) {
        const float *of = prob + p * q4g::MAX_EXPERTS;
        int32_t sel[q4g::TOP_K];
        for (int r = 0; r < q4g::TOP_K; ++r) sel[r] = a.sel[p * q4g::TOP_K + r];
        float total = of[sel[0]];
        for (int r = 1; r < q4g::TOP_K; ++r) total = total + of[sel[r]];
        for (int r = 0; r < q4g::TOP_K; ++r) a.weight[p * q4g::TOP_K + r] = of[sel[r]] / total;
    }
    // The work list: the entry of an expert in use is the number of experts in use before it (a prefix sum over
    // the block, in rounds of blockDim.x experts).
    int in_use = 0;   // experts in use before the round
    for (int k0 = 0; k0 < n; k0 += n_threads) {
        const int k = k0 + tid;
        int count = 0;
        if (k < n)
            for (int q = 0; q < a.n_pos; ++q) count += slot_of[k * q4g::MAX_VEC + q] >= 0 ? 1 : 0;
        int round = 0;
        const int index = in_use + q4g_block_prefix(count != 0 ? 1 : 0, sums, &round);
        if (count != 0) {
            int32_t *entry = a.list + 1 + index * q4g::LIST_ENTRY_INTS;
            int at = 2;
            for (int q = 0; q < a.n_pos; ++q) {
                const int slot = slot_of[k * q4g::MAX_VEC + q];
                if (slot >= 0) entry[at++] = q * q4g::TOP_K + slot;
            }
            entry[0] = k;
            entry[1] = at - 2;
        }
        in_use += round;
    }
    if (tid == 0) a.list[0] = in_use;
}

__device__ __forceinline__ void q4g_prep_d_node(const q4g_prep_d_args &a, int block, int /* n_blocks */) {
    if (block == a.n_pos) {
        q4g_route_block(a);
        return;
    }
    const float *gate = a.sh_gate + (size_t)block * a.shared, *up = a.sh_up + (size_t)block * a.shared;
    float *act = a.act + (size_t)block * a.shared;
    unsigned int top = 0u;
    for (int j = (int)threadIdx.x; j < a.shared; j += (int)blockDim.x) {
        const float v = q4g_silu(gate[j]) * up[j];
        act[j] = v;
        top = q4g_larger(top, q4g_magnitude(v));
    }
    q4g_finish_planes(act, a.shared, top, a.planes, block);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_prep_d_kernel(q4g_prep_d_args a) { q4g_prep_d_node(a, (int)blockIdx.x, (int)gridDim.x); }

// Prep D of a wide step (q4g_wide_nodes.h launch_prep_d_wide): a.n_pos positions (up to WIDE_MAX_POS) in one
// launch. Block p < n_pos: the shared expert of position p (the block p of prep D). Block n_pos + c: the router
// block of the chunk c (positions MAX_VEC c .. MAX_VEC c + MAX_VEC - 1, the last chunk with the rest), the arguments
// moved to its first position and its work list at a.list + c * LIST_INTS: what prep D of that chunk computes.
__device__ __forceinline__ void q4g_prep_d_wide_node(const q4g_prep_d_args &a, int block) {
    if (block < a.n_pos) {
        q4g_prep_d_node(a, block, 0);
        return;
    }
    const int c = block - a.n_pos, first = c * q4g::MAX_VEC;
    q4g_prep_d_args b = a;
    b.logits += (size_t)first * a.experts;
    b.probs += (size_t)first * a.experts;
    b.sel += first * q4g::TOP_K;
    b.weight += first * q4g::TOP_K;
    b.list += (size_t)c * q4g::LIST_INTS;
    b.n_pos = a.n_pos - first < q4g::MAX_VEC ? a.n_pos - first : q4g::MAX_VEC;
    q4g_route_block(b);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_prep_d_wide_kernel(q4g_prep_d_args a) { q4g_prep_d_wide_node(a, (int)blockIdx.x); }

// ---- prep E ------------------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_prep_e_node(const q4g_prep_e_args &a, int block, int /* n_blocks */) {
    const float *gu = a.gu + (size_t)block * 2 * a.width;
    float *act = a.act + (size_t)block * a.width;
    unsigned int top = 0u;
    for (int j = (int)threadIdx.x; j < a.width; j += (int)blockDim.x) {
        const float v = q4g_silu(gu[j]) * gu[a.width + j];
        act[j] = v;
        top = q4g_larger(top, q4g_magnitude(v));
    }
    q4g_finish_planes(act, a.width, top, a.planes, block);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_prep_e_kernel(q4g_prep_e_args a) { q4g_prep_e_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- the n-gram layer --------------------------------------------------------------------------------------
// (q4g_ple_gate_args, q4g_ple_conv_args: q4g_nodes.h)

// The lane sum of q4g_nodes.h over the 32 partial sums of a warp.
__device__ __forceinline__ float q4g_warp_total(float sum) {
    for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

// Grid: one block per position. Warp w takes the sums of the norms of key and h (8 of them: w, w + warps, ..),
// then the gate and the norm of o of the streams w, w + warps, ..; then every thread the elements i, i +
// blockDim.x, .. of the gated value and of the ring row.
__device__ __forceinline__ void q4g_ple_gate_node(const q4g_ple_gate_args &a, int block, int /* n_blocks */) {
    // [0, 4): r of the key streams, [4, 8): r of the h streams, [8, 12): the sigmoid of the gate, [12, 16): r of o
    Q4G_SHARED(float, r, 4 * q4g::STREAMS);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_warps = (int)(blockDim.x >> 5);
    const int hid = a.write.hid, hh = q4g::STREAMS * hid;
    const float *h = a.write.h + (size_t)block * hh;
    const float *key = a.key + (size_t)block * hh, *value = a.value + (size_t)block * hid;
    q4g_write_position(a.write, block);
    __syncthreads();
    for (int task = warp; task < 2 * q4g::STREAMS; task += n_warps) {
        const float *v = task < q4g::STREAMS ? key + (size_t)task * hid : h + (size_t)(task - q4g::STREAMS) * hid;
        float sum = 0.f;
        for (int j = lane; j < hid; j += 32) {
            const float e = v[j];
            sum = fmaf(e, e, sum);
        }
        sum = q4g_warp_total(sum);
        if (lane == 0) r[task] = 1.f / sqrtf(sum / (float)hid + a.eps);
    }
    __syncthreads();
    for (int s = warp; s < q4g::STREAMS; s += n_warps) {
        const float rk = r[s], rq = r[q4g::STREAMS + s];
        const float *k = key + (size_t)s * hid, *q = h + (size_t)s * hid;
        const float *nk = a.norm_key + (size_t)s * hid, *nq = a.norm_query + (size_t)s * hid;
        float sum = 0.f;
        for (int j = lane; j < hid; j += 32) {
            const float kn = (k[j] * rk) * nk[j], qn = (q[j] * rq) * nq[j];
            sum = fmaf(kn, qn, sum);
        }
        sum = q4g_warp_total(sum);
        const float g = sum / sqrtf((float)hid);
        const float mag = fabsf(g);
        const float m = sqrtf(mag < 1e-6f ? 1e-6f : mag);
        const float sg = q4g_sigmoid(g > 0.f ? m : (g < 0.f ? -m : 0.f));
        float so = 0.f;
        for (int j = lane; j < hid; j += 32) {
            const float o = sg * value[j];
            so = fmaf(o, o, so);
        }
        so = q4g_warp_total(so);
        if (lane == 0) {
            r[2 * q4g::STREAMS + s] = sg;
            r[3 * q4g::STREAMS + s] = 1.f / sqrtf(so / (float)hid + a.eps);
        }
    }
    __syncthreads();
    const int t = a.info[0] + block;
    float *ring = a.ring + (size_t)(t % a.ring_rows) * hh, *gated = a.gated + (size_t)block * hh;
    for (int i = tid; i < hh; i += (int)blockDim.x) {
        const int s = i / hid, j = i - s * hid;
        const float o = r[2 * q4g::STREAMS + s] * value[j];
        gated[i] = o;
        ring[i] = (o * r[3 * q4g::STREAMS + s]) * a.norm_conv[i];
    }
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_ple_gate_kernel(q4g_ple_gate_args a) { q4g_ple_gate_node(a, (int)blockIdx.x, (int)gridDim.x); }

// Grid: n_pos * (n_blocks / n_pos) blocks; block b: position b / per, channels (b % per) * blockDim.x + thread.
__device__ __forceinline__ void q4g_ple_conv_node(const q4g_ple_conv_args &a, int block, int n_blocks) {
    const int per = n_blocks / a.n_pos, p = block / per;
    const int c = (block - p * per) * (int)blockDim.x + (int)threadIdx.x;
    if (c >= a.width) return;
    const int t = a.info[0] + p;
    float x[q4g::DELTA_MAX_TAPS], w[q4g::DELTA_MAX_TAPS];
    for (int j = 0; j < a.taps; ++j) {   // the loads first
        const int u = t - (a.taps - 1 - j) * a.dilation;
        x[j] = u >= 0 ? a.ring[(size_t)(u % a.ring_rows) * a.width + c] : 0.f;
        w[j] = a.conv_w[(size_t)c * a.taps + j];
    }
    const size_t at = (size_t)p * a.width + c;
    const float gated = a.gated[at], before = a.h[at];
    float s = 0.f;
    for (int j = 0; j < a.taps; ++j) s = s + w[j] * x[j];
    a.h[at] = before + (gated + q4g_silu(s));
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_ple_conv_kernel(q4g_ple_conv_args a) { q4g_ple_conv_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- the argmax node ---------------------------------------------------------------------------------------
// (q4g_argmax_args: q4g_nodes.h)

// (key, index) becomes the better of itself and (k, i): the larger key, or the same key and the lower index.
__device__ __forceinline__ void q4g_argmax_take(unsigned int &key, unsigned int &index, unsigned int k, unsigned int i) {
    if (k > key || (k == key && i < index)) {
        key = k;
        index = i;
    }
}

// A load that does not use the L1 cache: the parts of the other blocks of the launch.
__device__ __forceinline__ unsigned int q4g_load_l2_u32(const uint32_t *p) {
#if defined(__CUDACC__)
    unsigned int v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_global(p)) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void q4g_argmax_node(const q4g_argmax_args &a, int block, int /* n_blocks */) {
    Q4G_SHARED(unsigned int, best, 2 * 32 + 1);   // per warp: key, index; [64]: this block is the last one
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_warps = (int)(blockDim.x >> 5);
    const int p = block / a.blocks, b = block - p * a.blocks;
    const float *x = a.logits + (size_t)p * a.vocab;
    const int lo = b * a.chunk, hi = lo + a.chunk < a.vocab ? lo + a.chunk : a.vocab;
    unsigned int key = 0u, index = 0xffffffffu;
    for (int i0 = lo + tid; i0 < hi; i0 += 4 * (int)blockDim.x) {   // 4 values of the thread at a time: loads first
        float v[4];
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * (int)blockDim.x;
            v[u] = i < hi ? x[i] : 0.f;
        }
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * (int)blockDim.x;
            if (i < hi) q4g_argmax_take(key, index, q4g_argmax_key(v[u]), (unsigned int)i);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned int k = __shfl_xor_sync(0xffffffffu, key, o), i = __shfl_xor_sync(0xffffffffu, index, o);
        q4g_argmax_take(key, index, k, i);
    }
    if (lane == 0) {
        best[2 * warp] = key;
        best[2 * warp + 1] = index;
    }
    __syncthreads();
    uint32_t *part = a.part + (size_t)p * ARGMAX_MAX_BLOCKS * 2;
    if (tid == 0) {
        for (int w = 1; w < n_warps; ++w) q4g_argmax_take(key, index, best[2 * w], best[2 * w + 1]);
        part[2 * b] = key;
        part[2 * b + 1] = index;
    }
    // The last block of the position to finish takes the best of the parts.
    __threadfence();
    __syncthreads();
    if (tid == 0) best[64] = atomicAdd(a.count + p, 1u) + 1u == (unsigned int)a.blocks ? 1u : 0u;
    __syncthreads();
    if (best[64] == 0u || tid != 0) return;
    __threadfence();
    key = 0u;
    index = 0xffffffffu;
    for (int c = 0; c < a.blocks; ++c) q4g_argmax_take(key, index, q4g_load_l2_u32(part + 2 * c), q4g_load_l2_u32(part + 2 * c + 1));
    a.index[p] = (int32_t)index;
    a.value[p] = x[index];
    a.count[p] = 0u;   // for the next launch
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_argmax_kernel(q4g_argmax_args a) { q4g_argmax_node(a, (int)blockIdx.x, (int)gridDim.x); }
