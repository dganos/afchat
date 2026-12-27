// q4g_attn.cuh: the nodes of the Qwen Sparse Attention: prep, score, select and attend. q4g_nodes.h says what
// each one computes, in which order of float32 operations, and what its arguments are; q4g_nodes_twin.cpp holds
// the twins. Kernel file: see q4g_rt.h. Rule for memory that several threads of a block use: see q4g_planes.cuh.
//
// A lane sum is the work of one warp; the warps of a block share the sums of a phase (warp w takes the sums w,
// w + warps of the block, ..), so no result depends on the size of a block. Every node reads pos0 from device
// memory (info[0]): its grid does not depend on the length of the sequence, and blocks without work return.
#pragma once

#include "q4g_math.h"
#include "q4g_nodes.h"
#include "q4g_planes.cuh"
#include "q4g_rt.h"

// The value at index i of a cache array in its format, and the store of v there.
__device__ __forceinline__ float q4g_cache_load(const void *base, size_t i, int format) {
    if (format == q4g::ATTN_F32) return ((const float *)base)[i];
    return __half2float(__ushort_as_half(((const unsigned short *)base)[i]));
}

__device__ __forceinline__ void q4g_cache_store(void *base, size_t i, int format, float v) {
    if (format == q4g::ATTN_F32) ((float *)base)[i] = v;
    else ((unsigned short *)base)[i] = __half_as_ushort(__float2half(v));
}

// The lane sum of the calling warp: `partial` is the sum of the lane's terms.
__device__ __forceinline__ float q4g_attn_lane_total(float partial) {
    for (int o = 16; o > 0; o >>= 1) partial = partial + __shfl_xor_sync(0xffffffffu, partial, o);
    return partial;
}

// Value i of the rotation of the norm of v (q4g_nodes.h): r the factor of the norm, w its weight, cs the row of
// the table of the angles (F cosines, then F sines).
__device__ __forceinline__ float q4g_attn_rotated(const float *v, int i, int F, const float *cs, float r, const float *w) {
    if (i < F) {
        const float a = (v[i] * r) * w[i], b = (v[i + F] * r) * w[i + F];
        return (a * cs[i]) - (b * cs[F + i]);
    }
    if (i < 2 * F) {
        const int j = i - F;
        const float a = (v[j] * r) * w[j], b = (v[i] * r) * w[i];
        return (b * cs[j]) + (a * cs[F + j]);
    }
    return (v[i] * r) * w[i];
}

// ---- prep --------------------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_attn_prep_node(const q4g_attn_prep_args &a, int block, int /* n_blocks */) {
    Q4G_SHARED(float, rms, q4g::ATTN_MAX_NORMS);   // r of every head of the position (block < n_pos), of the mean
    Q4G_SHARED(float, mean, q4g::ATTN_MAX_DIM);    // the mean of the raw keys of a group (block n_pos)
    const q4g_attn_sizes &z = a.sizes;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_threads = blockDim.x, n_warps = n_threads >> 5;
    const int pos0 = a.info[0], R = z.ratio, tail = pos0 % R, base = pos0 - tail, F = z.rot_half;
    const int D = z.head_dim, Di = z.idx_dim, H = z.heads, G = z.kv_heads, Hi = z.idx_heads, kv_dim = G * D;
    const int iqk_row = (Hi + 1) * Di;

    if (block < a.n_pos) {
        const int p = block, t = pos0 + p;
        const float *qg = a.qg + (size_t)p * H * 2 * D, *k_raw = a.k_raw + (size_t)p * kv_dim;
        const float *v_raw = a.v_raw + (size_t)p * kv_dim, *iqk = a.iqk + (size_t)p * iqk_row;
        // The norms: e < H a query head, then the key heads, then the heads of the indexer.
        for (int e = warp; e < H + G + Hi; e += n_warps) {
            const float *v = e < H ? qg + (size_t)e * 2 * D : e < H + G ? k_raw + (size_t)(e - H) * D : iqk + (size_t)(e - H - G) * Di;
            const int n = e < H + G ? D : Di;
            float sum = 0.f;
            for (int i = lane; i < n; i += 32) sum = fmaf(v[i], v[i], sum);
            sum = q4g_attn_lane_total(sum);
            if (lane == 0) rms[e] = 1.f / sqrtf(sum / (float)n + a.eps);
        }
        __syncthreads();
        const float *cs = a.rope + (size_t)(tail + p) * 2 * F;
        for (int e = tid; e < H * D; e += n_threads) {
            const int h = e / D, i = e % D;
            a.q[(size_t)p * H * D + e] = q4g_attn_rotated(qg + (size_t)h * 2 * D, i, F, cs, rms[h], a.q_norm);
        }
        for (int e = tid; e < kv_dim; e += n_threads) {
            const int h = e / D, i = e % D;
            const size_t at = (size_t)t * kv_dim + e;
            q4g_cache_store(a.k_cache, at, a.format, q4g_attn_rotated(k_raw + (size_t)h * D, i, F, cs, rms[H + h], a.k_norm));
            q4g_cache_store(a.v_cache, at, a.format, v_raw[e]);
        }
        for (int e = tid; e < Hi * Di; e += n_threads) {
            const int h = e / Di, i = e % Di;
            a.iq[(size_t)p * Hi * Di + e] = q4g_attn_rotated(iqk + (size_t)h * Di, i, F, cs, rms[H + G + h], a.iq_norm);
        }
        return;
    }

    // Block n_pos: the keys of the groups that become complete in the block, then the raw keys.
    const int g0 = pos0 / R, g1 = (pos0 + a.n_pos) / R;
    for (int g = g0; g < g1; ++g) {
        for (int c = tid; c < Di; c += n_threads) {
            float sum = 0.f;
            for (int r = 0; r < R; ++r) {
                const int u = g * R + r;
                sum = sum + (u < pos0 ? a.raw[(size_t)(u - base) * Di + c] : a.iqk[(size_t)(u - pos0) * iqk_row + (size_t)Hi * Di + c]);
            }
            mean[c] = sum / (float)R;
        }
        __syncthreads();
        if (warp == 0) {
            float sum = 0.f;
            for (int c = lane; c < Di; c += 32) sum = fmaf(mean[c], mean[c], sum);
            sum = q4g_attn_lane_total(sum);
            if (lane == 0) rms[0] = 1.f / sqrtf(sum / (float)Di + a.eps);
        }
        __syncthreads();
        const float *cs = a.rope + (size_t)(g * R - base) * 2 * F;
        for (int c = tid; c < Di; c += n_threads)
            q4g_cache_store(a.group_keys, (size_t)g * Di + c, a.format, q4g_attn_rotated(mean, c, F, cs, rms[0], a.ik_norm));
        __syncthreads();   // mean and rms are written again for the next group
    }
    if (a.keep == 0 || g1 == g0) {
        for (int e = tid; e < a.n_pos * Di; e += n_threads) {
            const int p = e / Di, c = e % Di;
            a.raw[(size_t)(tail + p) * Di + c] = a.iqk[(size_t)p * iqk_row + (size_t)Hi * Di + c];
        }
    } else {
        const int first = g1 * R - pos0, rows = (pos0 + a.n_pos) % R;
        for (int e = tid; e < rows * Di; e += n_threads) {
            const int r = e / Di, c = e % Di;
            a.raw[(size_t)r * Di + c] = a.iqk[(size_t)(first + r) * iqk_row + (size_t)Hi * Di + c];
        }
    }
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_attn_prep_kernel(q4g_attn_prep_args a) { q4g_attn_prep_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- scores ------------------------------------------------------------------------------------------------

// A warp takes two groups at a time: it loads both keys (the values c = lane + 32 kk of a lane) before it
// computes, so that the loads of the two groups are in flight together.
__device__ __forceinline__ void q4g_attn_scores_node(const q4g_attn_scores_args &a, int block, int /* n_blocks */) {
    const q4g_attn_sizes &z = a.sizes;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
    const int pos0 = a.info[0], R = z.ratio, Di = z.idx_dim, Hi = z.idx_heads, max_groups = z.max_tokens / R;
    const int pairs = q4g::ATTN_SCORE_GROUPS / 2, first = block * q4g::ATTN_SCORE_GROUPS;
    const float divisor = sqrtf((float)Di);
    for (int item = warp; item < a.n_pos * pairs; item += n_warps) {   // the same work for all lanes of the warp
        const int p = item / pairs, g = first + 2 * (item % pairs), n = (pos0 + p + 1) / R;
        if (n <= z.budget || g >= n) continue;
        const bool two = g + 1 < n;
        const size_t key0 = (size_t)g * Di, key1 = key0 + Di;
        float k0[8], k1[8];
        for (int kk = 0; kk < 8; ++kk) {
            const int c = lane + 32 * kk;
            k0[kk] = c < Di ? q4g_cache_load(a.group_keys, key0 + c, a.format) : 0.f;
            k1[kk] = c < Di && two ? q4g_cache_load(a.group_keys, key1 + c, a.format) : 0.f;
        }
        const float *q = a.iq + (size_t)p * Hi * Di;
        float s0 = 0.f, s1 = 0.f;
        for (int h = 0; h < Hi; ++h) {
            float sum0 = 0.f, sum1 = 0.f;
            for (int kk = 0; kk < 8; ++kk) {
                const int c = lane + 32 * kk;
                if (c < Di) {
                    const float qv = q[(size_t)h * Di + c];
                    sum0 = fmaf(qv, k0[kk], sum0);
                    sum1 = fmaf(qv, k1[kk], sum1);
                }
            }
            sum0 = q4g_attn_lane_total(sum0);
            sum1 = q4g_attn_lane_total(sum1);
            if (sum0 > 0.f) s0 = s0 + sum0;
            if (sum1 > 0.f) s1 = s1 + sum1;
        }
        if (lane == 0) {
            a.scores[(size_t)p * max_groups + g] = s0 / divisor;
            if (two) a.scores[(size_t)p * max_groups + g + 1] = s1 / divisor;
        }
    }
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_attn_scores_kernel(q4g_attn_scores_args a) { q4g_attn_scores_node(a, (int)blockIdx.x, (int)gridDim.x); }

#if defined(__CUDACC__)
// The score node for all positions of a wide step in ONE launch ("tiled", as llama.cpp's lightning indexer kernel):
// the same values bit for bit as q4g_attn_scores_node (the lane sum is done by one thread in the order of the lanes
// and of the butterfly: 32 partial sums, joined in pairs 16, 8, 4, 2, 1 apart).
//   Grid: ceil(n_pos / 8) * ATTN_TILED_SPLIT blocks of 256 threads. Block (octet o, k): the positions 8 o .. 8 o + 7
//   and the tiles k, k + ATTN_TILED_SPLIT, .. of ATTN_TILED_GROUPS = 64 groups. The queries of the octet go into
//   shared memory once (as float), the keys of a tile once per tile (binary16 -> float; a row takes 129 floats, so
//   the 32 lanes of a warp read 32 different banks). Warp w is position 8 o + w; lane l computes the groups l and
//   l + 32 of the tile together. (The node per chunk: every warp reads its 2 key rows and the 4 queries from
//   global memory again, value by value, for one position.)
// Needs: binary16 keys, Di a multiple of 32 up to 128, Hi <= 4, and attn_scores_wide_prepare() before (49.4 KB of
// dynamic shared memory per block).
namespace q4g {
constexpr int ATTN_TILED_GROUPS = 64, ATTN_TILED_SPLIT = 4, ATTN_TILED_ROW = 129;
constexpr size_t ATTN_TILED_BYTES = (static_cast<size_t>(ATTN_TILED_GROUPS) * ATTN_TILED_ROW + 8 * 4 * 128) * sizeof(float);   // dynamic shared memory
}
__global__ void __launch_bounds__(256) q4g_attn_scores_tiled_kernel(q4g_attn_scores_args a) {
    Q4G_DYN_SHARED(float, kt);   // ATTN_TILED_BYTES: the keys of the tile, then the queries of the octet
    float *const qt = kt + q4g::ATTN_TILED_GROUPS * q4g::ATTN_TILED_ROW;
    constexpr int GT = q4g::ATTN_TILED_GROUPS, SPLIT = q4g::ATTN_TILED_SPLIT, ROW = q4g::ATTN_TILED_ROW;
    const q4g_attn_sizes &z = a.sizes;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, n_threads = blockDim.x;
    const int pos0 = a.info[0], R = z.ratio, Di = z.idx_dim, Hi = z.idx_heads, max_groups = z.max_tokens / R, chunks = Di / 8, terms = Di / 32;
    const int p0 = 8 * ((int)blockIdx.x / SPLIT), k = (int)blockIdx.x % SPLIT;
    const int n_live = a.n_pos - p0 < 8 ? a.n_pos - p0 : 8, n_last = (pos0 + p0 + n_live) / R;   // complete groups of the last position
    if (n_last <= z.budget || k * GT >= n_last) return;
    for (int i = tid; i < n_live * Hi * Di; i += n_threads) qt[i] = a.iq[(size_t)p0 * Hi * Di + i];
    const int p = p0 + w, n = w < n_live ? (pos0 + p + 1) / R : 0;
    const bool selected = n > z.budget;   // the same for all lanes of the warp
    const float divisor = sqrtf((float)Di);
    const float *q = qt + (size_t)w * Hi * Di;
    const float *k0 = kt + (size_t)lane * ROW, *k1 = kt + (size_t)(lane + 32) * ROW;
    const unsigned short *keys = (const unsigned short *)a.group_keys;
    for (int tile = k; tile * GT < n_last; tile += SPLIT) {
        const int g0 = tile * GT;
        __syncthreads();   // the sums of the tile before are over
        for (int i = tid; i < GT * chunks; i += n_threads) {
            const int row = i / chunks, ch = i % chunks;
            if (g0 + row >= n_last) continue;
            const uint4 x = q4g_load16(keys + (size_t)(g0 + row) * Di + 8 * ch);
            const uint32_t word[4] = {x.x, x.y, x.z, x.w};
            float *d = kt + (size_t)row * ROW + 8 * ch;
            Q4G_UNROLL
            for (int u = 0; u < 4; ++u) {
                d[2 * u] = __half2float(__ushort_as_half((unsigned short)(word[u] & 0xffffu)));
                d[2 * u + 1] = __half2float(__ushort_as_half((unsigned short)(word[u] >> 16)));
            }
        }
        __syncthreads();
        if (!selected || g0 >= n) continue;
        float s0 = 0.f, s1 = 0.f;
        for (int h = 0; h < Hi; ++h) {
            const float *qh = q + (size_t)h * Di;
            float st0[6], st1[6];
            Q4G_UNROLL
            for (int i = 0; i < 32; ++i) {   // leaf i of the butterfly: the partial sum of lane l
                const int l = ((i & 1) << 4) | ((i & 2) << 2) | (i & 4) | ((i & 8) >> 2) | ((i & 16) >> 4);
                float x0 = 0.f, x1 = 0.f;
                Q4G_UNROLL
                for (int kk = 0; kk < 4; ++kk) {
                    if (kk >= terms) break;
                    const int c = l + 32 * kk;
                    const float qv = qh[c];
                    x0 = fmaf(qv, k0[c], x0);
                    x1 = fmaf(qv, k1[c], x1);
                }
                int depth = __popc((unsigned int)i);   // the sums that wait: one per set bit of i
                Q4G_UNROLL
                for (int m = i; (m & 1) != 0; m >>= 1) {
                    --depth;
                    x0 = st0[depth] + x0;
                    x1 = st1[depth] + x1;
                }
                st0[depth] = x0, st1[depth] = x1;
            }
            if (st0[0] > 0.f) s0 = s0 + st0[0];
            if (st1[0] > 0.f) s1 = s1 + st1[0];
        }
        float *out = a.scores + (size_t)p * max_groups + g0;
        if (g0 + lane < n) out[lane] = s0 / divisor;
        if (g0 + lane + 32 < n) out[lane + 32] = s1 / divisor;
    }
}
#endif

// ---- select ------------------------------------------------------------------------------------------------

// The keys of the scores are read once into shared memory (the first ATTN_SELECT_KEYS of them). Each pass of
// the radix select counts with one atomic per key, or one per warp when all 32 keys of the warp fall in the
// same bin (the first pass, where most keys share their top byte); warp 0 finds the bin with a scan over lanes.
__device__ __forceinline__ void q4g_attn_select_node(const q4g_attn_select_args &a, int block, int /* n_blocks */) {
    Q4G_SHARED(unsigned int, keys, q4g::ATTN_SELECT_KEYS);
    Q4G_SHARED(unsigned int, hist, 256);
    Q4G_SHARED(int, sums, 33);
    Q4G_SHARED(unsigned int, found, 2);
    const q4g_attn_sizes &z = a.sizes;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_threads = blockDim.x, n_warps = n_threads >> 5;
    const int p = block, pos0 = a.info[0], R = z.ratio, B = z.budget, n = (pos0 + p + 1) / R;
    if (n <= B) return;
    const float *scores = a.scores + (size_t)p * (z.max_tokens / R);
    const int held = n < q4g::ATTN_SELECT_KEYS ? n : q4g::ATTN_SELECT_KEYS;
    for (int i0 = tid; i0 < held; i0 += 4 * n_threads) {   // four loads in flight per thread
        float v[4];
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * n_threads;
            v[u] = i < held ? scores[i] : 0.f;
        }
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * n_threads;
            if (i < held) keys[i] = q4g_score_key(v[u]);
        }
    }
    __syncthreads();
#define Q4G_SELECT_KEY(i) ((i) < held ? keys[i] : q4g_score_key(scores[i]))

    // The B-th largest key, 8 bits at a time from the top: prefix, and how many keys equal to it are taken.
    unsigned int prefix = 0u, remaining = (unsigned int)B;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += n_threads) hist[i] = 0u;
        __syncthreads();
        for (int i0 = warp * 32; i0 < n; i0 += n_warps * 32) {   // the same trips for all lanes of the warp
            const int i = i0 + lane;
            const unsigned int key = i < n ? Q4G_SELECT_KEY(i) : 0u;
            const bool counted = i < n && (shift == 24 || (key >> (shift + 8)) == (prefix >> (shift + 8)));
            const unsigned int bin = (key >> shift) & 255u;
            const unsigned int first_bin = (unsigned int)__shfl_sync(0xffffffffu, (int)bin, 0);
            int same = counted && bin == first_bin ? 1 : 0;
            for (int o = 16; o > 0; o >>= 1) same += __shfl_xor_sync(0xffffffffu, same, o);
            if (same == 32) {
                if (lane == 0) atomicAdd(&hist[first_bin], 32u);
            } else if (counted) {
                atomicAdd(&hist[bin], 1u);
            }
        }
        __syncthreads();
        if (warp == 0) {
            // Lane l holds the bins 255 - 8 l down to 248 - 8 l. The bin: the highest b with (the keys in the bins
            // above b) + hist[b] >= remaining; bin 0 if there is none.
            unsigned int own = 0u;
            for (int u = 0; u < 8; ++u) own += hist[255 - 8 * lane - u];
            unsigned int upto = own;   // the keys in the bins of lanes 0 .. lane
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned int y = (unsigned int)__shfl_sync(0xffffffffu, (int)upto, lane >= o ? lane - o : lane);
                if (lane >= o) upto += y;
            }
            const unsigned int before = upto - own;
            if (before < remaining && remaining <= upto) {
                unsigned int above = before;
                int bin = 255 - 8 * lane;
                for (int u = 0; u < 7 && above + hist[bin] < remaining; ++u) above += hist[bin--];
                found[0] = prefix | ((unsigned int)bin << shift);
                found[1] = remaining - above;
            } else if (lane == 31 && upto < remaining) {   // fewer keys than remaining: not reached
                found[0] = prefix;
                found[1] = remaining - (upto - hist[0]);
            }
        }
        __syncthreads();
        prefix = found[0];
        remaining = found[1];
        __syncthreads();
    }

    // The chosen groups in ascending order: thread i takes a run of consecutive groups.
    const int chunk = (n + n_threads - 1) / n_threads, lo = tid * chunk < n ? tid * chunk : n, hi = lo + chunk < n ? lo + chunk : n;
    int larger = 0, equal = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned int key = Q4G_SELECT_KEY(i);
        larger += key > prefix ? 1 : 0;
        equal += key == prefix ? 1 : 0;
    }
    const int equal_before = q4g_block_prefix(equal, sums);
    int take = (int)remaining - equal_before;
    take = take < 0 ? 0 : take > equal ? equal : take;
    int at = q4g_block_prefix(larger + take, sums);
    int32_t *groups = a.groups + (size_t)p * B;
    for (int i = lo; i < hi; ++i) {
        const unsigned int key = Q4G_SELECT_KEY(i);
        if (key > prefix || (key == prefix && take > 0)) {
            if (key == prefix) --take;
            groups[at++] = i;
        }
    }
#undef Q4G_SELECT_KEY
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_attn_select_kernel(q4g_attn_select_args a) { q4g_attn_select_node(a, (int)blockIdx.x, (int)gridDim.x); }

// ---- attend ------------------------------------------------------------------------------------------------
//
// Block (p, g, c): the chunk c of the tokens of position p, for the rep = H / Hkv query heads of key/value head
// g (q4g_nodes.h). Every row of K and V of the chunk is read once by the block:
//   - the dot products: a warp takes KB tokens at a time and loads their key rows first (lane l: the 8 values
//     8 l .. 8 l + 7, 16 bytes in binary16); then for each head, the run sum of each row;
//   - softmax of the chunk: a warp per head;
//   - the values: a thread per (group of 8 heads, value i), the tokens in ascending order, 8 loads in flight.
// The weights e[j] lie in shared memory as [k][RS] (RS = rep rounded up to 8), so a thread reads the 8 weights of
// a token with two 16-byte loads. The last block of (p, g) adds the records of the chunks (loads through L2).

// Token j of the list of a query (q4g_nodes.h): selected = complete > B.
__device__ __forceinline__ int q4g_attn_token(int j, bool selected, const int32_t *groups, int R, int B, int complete) {
    if (!selected) return j;
    return j < B * R ? groups[j / R] * R + j % R : complete * R + (j - B * R);
}

// The 8 values of the 16-byte word w (binary16) or of the two words w[0], w[1] (float32).
template <bool kF32>
__device__ __forceinline__ void q4g_attn_unpack8(const uint4 *w, float v[8]) {
    if (kF32) {
        v[0] = __uint_as_float(w[0].x), v[1] = __uint_as_float(w[0].y), v[2] = __uint_as_float(w[0].z), v[3] = __uint_as_float(w[0].w);
        v[4] = __uint_as_float(w[1].x), v[5] = __uint_as_float(w[1].y), v[6] = __uint_as_float(w[1].z), v[7] = __uint_as_float(w[1].w);
    } else {
        const unsigned int u[4] = {w[0].x, w[0].y, w[0].z, w[0].w};
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __half2float(__ushort_as_half((unsigned short)(u[i] & 0xffffu)));
            v[2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(u[i] >> 16)));
        }
    }
}

template <bool kF32>
__device__ __forceinline__ float q4g_attn_value(const void *base, size_t i) {
    if (kF32) return ((const float *)base)[i];
    return __half2float(__ushort_as_half(((const unsigned short *)base)[i]));
}

// 8 floats of shared memory at p (16-byte aligned).
__device__ __forceinline__ void q4g_attn_shared8(const float *p, float w[8]) {
#if defined(__CUDACC__)
    const float4 a = ((const float4 *)p)[0], b = ((const float4 *)p)[1];
    w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
#else
    for (int i = 0; i < 8; ++i) w[i] = p[i];
#endif
}

// Loads of what other blocks of the same launch wrote (the records of the chunks): through L2, past the L1
// cache of the multiprocessor.
__device__ __forceinline__ float q4g_attn_load_l2(const float *p) {
#if defined(__CUDACC__)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(__cvta_generic_to_global(p)) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint4 q4g_attn_load16_l2(const float *p) {
#if defined(__CUDACC__)
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(__cvta_generic_to_global(p))
                 : "memory");
    return v;
#else
    uint4 v;
    memcpy(&v, p, sizeof v);
    return v;
#endif
}

// The tensor-core operation on binary16 values with float32 sums: D (16 x 8) = A (16 x 16) B (16 x 8) + D. With
// gid = lane >> 2 and t = lane & 3 (PTX reference, "Matrix Fragments for mma.m16n8k16 with floating point type"):
// a[0] = A[gid][2t, 2t+1], a[1] = A[gid+8][2t, 2t+1], a[2] = A[gid][2t+8, 2t+9], a[3] = A[gid+8][2t+8, 2t+9] (the
// lower column in the low half of the register); b[0] = B[2t, 2t+1][gid], b[1] = B[2t+8, 2t+9][gid];
// d[0] = D[gid][2t], d[1] = D[gid][2t+1], d[2] = D[gid+8][2t], d[3] = D[gid+8][2t+1].
#if defined(__CUDACC__)
__device__ __forceinline__ void q4g_mma_f16_k16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    const float c0 = d[0], c1 = d[1], c2 = d[2], c3 = d[3];
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ uint32_t q4g_attn_half2(float lo, float hi) {
    return (uint32_t)__half_as_ushort(__float2half_rn(lo)) | ((uint32_t)__half_as_ushort(__float2half_rn(hi)) << 16);
}
#endif

template <bool kF32>
__device__ __forceinline__ void q4g_attn_attend_body(const q4g_attn_attend_args &a, int block, float *wt, int *tok, float *total,
                                                     unsigned int *last) {
    constexpr int W = kF32 ? 2 : 1;    // 16-byte words of 8 values
    constexpr int KB = kF32 ? 2 : 4;   // key rows that a warp loads before it computes
    const q4g_attn_sizes &z = a.sizes;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_threads = blockDim.x, n_warps = n_threads >> 5;
    const int H = z.heads, G = z.kv_heads, D = z.head_dim, R = z.ratio, B = z.budget, rep = H / G, kv_dim = G * D;
    const int T = a.chunk, n_chunks = (B * R + R - 1 + T - 1) / T, RS = (rep + 7) & ~7, PS = D + 4;
    const int c = block % n_chunks, g = (block / n_chunks) % G, p = block / n_chunks / G;
    const int pos0 = a.info[0], t = pos0 + p, complete = (t + 1) / R;
    const bool selected = complete > B;
    const int L = selected ? B * R + t + 1 - complete * R : t + 1, j0 = c * T;
    if (j0 >= L) return;
    const int n = L - j0 < T ? L - j0 : T, used = (L + T - 1) / T, h0 = g * rep;
    const int32_t *groups = a.groups + (size_t)p * B;
    const size_t col = (size_t)g * D;
    float *part = a.part + ((size_t)p * H + h0) * q4g::ATTN_CHUNKS * PS;   // record (r, c): part + (r * ATTN_CHUNKS + c) * PS

    for (int k = tid; k < n; k += n_threads) tok[k] = q4g_attn_token(j0 + k, selected, groups, R, B, complete);
    __syncthreads();
    {   // the value rows of the chunk into L2 while the key rows are read
        const int esize = kF32 ? 4 : 2, lines = (D * esize + 127) / 128;
        for (int e = tid; e < n * lines; e += n_threads)
            q4g_prefetch_l2((const char *)a.v_cache + ((size_t)tok[e / lines] * kv_dim + col) * esize + (size_t)(e % lines) * 128);
    }

    // The dot products: wt[k * RS + r] = a[j0 + k] of head h0 + r.
    const bool on = 8 * lane < D;
    const float *q = a.q + ((size_t)p * H + h0) * D + 8 * lane;
    for (int k0 = warp * KB; k0 < n; k0 += n_warps * KB) {   // the same trips for all lanes of the warp
        uint4 raw[KB][W];
        for (int u = 0; u < KB; ++u) {
            const int k = k0 + u;
            if (on && k < n) {
                const size_t at = (size_t)tok[k] * kv_dim + col + 8 * lane;
                for (int w = 0; w < W; ++w)
                    raw[u][w] = kF32 ? q4g_load16((const float *)a.k_cache + at + 4 * w) : q4g_load16((const unsigned short *)a.k_cache + at);
            } else {
                for (int w = 0; w < W; ++w) raw[u][w].x = raw[u][w].y = raw[u][w].z = raw[u][w].w = 0u;
            }
        }
        for (int r = 0; r < rep; ++r) {
            float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (on) {
                const uint4 q01[2] = {q4g_load16(q + (size_t)r * D), q4g_load16(q + (size_t)r * D + 4)};
                q4g_attn_unpack8<true>(q01, qv);
            }
            for (int u = 0; u < KB; ++u) {
                float v[8];
                q4g_attn_unpack8<kF32>(raw[u], v);
                float s = 0.f;
                if (on)
                    for (int i = 0; i < 8; ++i) s = fmaf(qv[i], v[i], s);
                s = q4g_attn_lane_total(s);
                if (lane == 0 && k0 + u < n) wt[(k0 + u) * RS + r] = s * a.scale;
            }
        }
    }
    __syncthreads();

    // Softmax of the chunk, a warp per head: e in place of a; m_c and s_c into the record.
    for (int r = warp; r < rep; r += n_warps) {
        unsigned int top = 0u;
        for (int k = lane; k < n; k += 32) {
            const unsigned int key = q4g_order_key(wt[k * RS + r]);
            top = key > top ? key : top;
        }
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned int other = (unsigned int)__shfl_xor_sync(0xffffffffu, (int)top, o);
            top = other > top ? other : top;
        }
        const float m = q4g_key_float(top);
        float s = 0.f;
        for (int k = lane; k < n; k += 32) {
            const float e = q4g_exp(wt[k * RS + r] - m);
            wt[k * RS + r] = e;
            s = s + e;
        }
        s = q4g_attn_lane_total(s);
        if (lane == 0) {
            float *rec = part + ((size_t)r * q4g::ATTN_CHUNKS + c) * PS;
            rec[D] = m;
            rec[D + 1] = s;
        }
    }
    __syncthreads();

    // The values: o_c[i] of the heads r0 .. r0 + 7.
    const int groups8 = (rep + 7) / 8;
    for (int e = tid; e < groups8 * D; e += n_threads) {
        const int r0 = 8 * (e / D), i = e % D;
        float acc[8];
        for (int r = 0; r < 8; ++r) acc[r] = 0.f;
        int k = 0;
        for (; k + 8 <= n; k += 8) {
            float v[8];
            for (int u = 0; u < 8; ++u) v[u] = q4g_attn_value<kF32>(a.v_cache, (size_t)tok[k + u] * kv_dim + col + i);
            for (int u = 0; u < 8; ++u) {
                float w[8];
                q4g_attn_shared8(wt + (k + u) * RS + r0, w);
                for (int r = 0; r < 8; ++r) acc[r] = fmaf(w[r], v[u], acc[r]);
            }
        }
        for (; k < n; ++k) {
            const float v = q4g_attn_value<kF32>(a.v_cache, (size_t)tok[k] * kv_dim + col + i);
            float w[8];
            q4g_attn_shared8(wt + k * RS + r0, w);
            for (int r = 0; r < 8; ++r) acc[r] = fmaf(w[r], v, acc[r]);
        }
        for (int r = 0; r < 8 && r0 + r < rep; ++r) part[((size_t)(r0 + r) * q4g::ATTN_CHUNKS + c) * PS + i] = acc[r];
    }

    // The last block of (p, g) to finish adds the chunks.
    __threadfence();
    __syncthreads();
    unsigned int *counter = a.count + (size_t)p * G + g;
    if (tid == 0) last[0] = atomicAdd(counter, 1u) + 1u == (unsigned int)used ? 1u : 0u;
    __syncthreads();
    if (last[0] == 0u) return;
    __threadfence();

    float *f = wt;   // f[r * ATTN_CHUNKS + c]
    for (int r = warp; r < rep; r += n_warps) {
        const float *rec = part + ((size_t)r * q4g::ATTN_CHUNKS + lane) * PS;
        const bool has = lane < used;
        const float m = has ? q4g_attn_load_l2(rec + D) : 0.f, s = has ? q4g_attn_load_l2(rec + D + 1) : 0.f;
        unsigned int top = has ? q4g_order_key(m) : 0u;
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned int other = (unsigned int)__shfl_xor_sync(0xffffffffu, (int)top, o);
            top = other > top ? other : top;
        }
        const float big = q4g_key_float(top);
        const float fc = has ? q4g_exp(m - big) : 0.f;
        f[r * q4g::ATTN_CHUNKS + lane] = fc;
        float sum = has ? fmaf(fc, s, 0.f) : 0.f;
        sum = q4g_attn_lane_total(sum);
        if (lane == 0) total[r] = sum;
    }
    if (tid == 0) *counter = 0u;   // for the next launch
    __syncthreads();
    const int D4 = D / 4;
    for (int e = tid; e < rep * D4; e += n_threads) {
        const int r = e / D4, i = (e % D4) * 4, h = h0 + r;
        const float *fr = f + r * q4g::ATTN_CHUNKS, *src = part + (size_t)r * q4g::ATTN_CHUNKS * PS + i;
        float o[4] = {0.f, 0.f, 0.f, 0.f};
        int cc = 0;
        for (; cc + 4 <= used; cc += 4) {
            uint4 v[4];
            for (int u = 0; u < 4; ++u) v[u] = q4g_attn_load16_l2(src + (size_t)(cc + u) * PS);
            for (int u = 0; u < 4; ++u) {
                const float fu = fr[cc + u];
                o[0] = fmaf(fu, __uint_as_float(v[u].x), o[0]);
                o[1] = fmaf(fu, __uint_as_float(v[u].y), o[1]);
                o[2] = fmaf(fu, __uint_as_float(v[u].z), o[2]);
                o[3] = fmaf(fu, __uint_as_float(v[u].w), o[3]);
            }
        }
        for (; cc < used; ++cc) {
            const uint4 v = q4g_attn_load16_l2(src + (size_t)cc * PS);
            const float fu = fr[cc];
            o[0] = fmaf(fu, __uint_as_float(v.x), o[0]);
            o[1] = fmaf(fu, __uint_as_float(v.y), o[1]);
            o[2] = fmaf(fu, __uint_as_float(v.z), o[2]);
            o[3] = fmaf(fu, __uint_as_float(v.w), o[3]);
        }
        const float sum = total[r];
        const float *gate = a.qg + (((size_t)p * H + h) * 2 + 1) * D + i;
        float *out = a.out + ((size_t)p * H + h) * D + i;
        for (int x = 0; x < 4; ++x) out[x] = (o[x] / sum) * q4g_sigmoid(gate[x]);
    }
}

__device__ __forceinline__ void q4g_attn_attend_node(const q4g_attn_attend_args &a, int block, int /* n_blocks */) {
    Q4G_SHARED(uint4, wt4, q4g::ATTN_MAX_CHUNK * 64 / 4);   // the weights [k][RS] (RS <= 64), then f
    Q4G_SHARED(int, tok, q4g::ATTN_MAX_CHUNK);              // the tokens of the chunk
    Q4G_SHARED(float, total, 64);                           // S of every head
    Q4G_SHARED(unsigned int, last, 1);
    float *wt = (float *)wt4;
    if (a.format == q4g::ATTN_F32) q4g_attn_attend_body<true>(a, block, wt, tok, total, last);
    else q4g_attn_attend_body<false>(a, block, wt, tok, total, last);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_attn_attend_kernel(q4g_attn_attend_args a) { q4g_attn_attend_node(a, (int)blockIdx.x, (int)gridDim.x); }
