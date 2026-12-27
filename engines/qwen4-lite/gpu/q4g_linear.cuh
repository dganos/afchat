// q4g_linear.cuh: the linear node: y = W x for the matrices of one launch. The packed integer weights go
// straight into the integer tensor-core operations (the arithmetic lin_tc4 and lin_tc8); binary16 matrices
// use lin_f16. q4g_nodes.h says what the node computes and what its arguments are, q4g_host.h what the entry
// points lin_tc4, lin_tc8 and lin_f16 compute; q4g_twin.h holds the scalar twins. Kernel file: see q4g_rt.h.
//
// Rules of the arithmetic, so that device, emulator and twins give the same bits: every float32 multiply-add is
// an explicit fmaf; float32 sums run in the order written here; nothing else may fuse or reorder (nvcc
// --fmad=false, host compilers -ffp-contract=off).
#pragma once

#include "q4g_host.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"
#include "q4g_tiles.h"

// ---- lin_tc4: i4t weights x PLANES_S4 digits ---------------------------------------------------------------
//
// One group of 128 columns of one tile is two operations q4g_mma_s4_k64, one per block of 64 columns, on the
// same accumulators (zero at the start of the group): A is the block as stored, B[k][p] = digit p of x[c0 + k]
// with c0 the first column of the block. After both, D[row][p] = sum over the group of q[row][c] * digit_p(x[c]).
// Lane (gid, t) supplies column p = gid of B: for block b of the row its registers are the words 8b + t and
// 8b + 4 + t of plane gid. It receives D[gid][2t], D[gid][2t + 1], D[gid + 8][2t], D[gid + 8][2t + 1]: the digit
// positions 2t and 2t + 1 of its rows gid and gid + 8.
//
// The arithmetic of one row r and one vector (twin_lin_tc4), D_g = the D of group g:
//   for each segment s and each t = 0..3:
//       a[t] = 0;  for each group g of the segment, ascending:
//           a[t] = fmaf(float(D_g[r][2t] + 16 * D_g[r][2t + 1]), scale(r, g), a[t])
//           (the integer is at most 17 * 128 * 64 in magnitude, so its float32 value is exact)
//       v[s] = fmaf(65536, fmaf(256, a[3], a[2]), fmaf(256, a[1], a[0]))
//   total = v[0] + v[1] + .. + v[segs - 1], added in this order
//   y = total * sx

// The work of one warp on one segment of one tile. All 32 lanes call it with the same arguments.
//   rec          the i4t record of the first group of the segment; the records of its next groups follow
//   n_groups     groups in the segment
//   planes[m]    vector m < n_vec <= MAX_VEC: address of the word of plane 0 that holds the first column of the
//                segment; the same word of plane p is plane_words words after it, p times
//   acc[m][h]    out, in lane (gid, t): the a[t] above for row gid + 8h of the tile and vector m
// The matrix and the vectors are free per call: a block of a later kernel can pass its own matrix and list.
// Ahead (1 or 2): with 2 the loads of group g + 1 are issued before the operations of group g (the same
// operations in the same order: only the time of the loads changes).
template <int Ahead>
__device__ __forceinline__ void q4g_tc4_segment(const uint8_t *rec, int n_groups, const uint32_t *const *planes,
                                                int n_vec, int plane_words, float (*acc)[2]) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3;
    const size_t lane_word = (size_t)gid * plane_words + t;
    for (int m = 0; m < n_vec; ++m) acc[m][0] = acc[m][1] = 0.f;
    uint32_t next_scales = 0u;
    uint4 next0 = {0u, 0u, 0u, 0u}, next1 = {0u, 0u, 0u, 0u};
    if (Ahead > 1 && n_groups > 0) {
        next_scales = *(const uint32_t *)(rec + 4 * gid);
        next0 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + 16 * lane);
        next1 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
    }
    for (int g = 0; g < n_groups; ++g, rec += q4g::I4T_RECORD_BYTES) {
        uint32_t scales;
        uint4 w0, w1;
        if (Ahead > 1) {
            scales = next_scales, w0 = next0, w1 = next1;
            if (g + 1 < n_groups) {
                const uint8_t *later = rec + q4g::I4T_RECORD_BYTES;
                next_scales = *(const uint32_t *)(later + 4 * gid);
                next0 = q4g_load16(later + q4g::I4T_SCALE_BYTES + 16 * lane);
                next1 = q4g_load16(later + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
            }
        } else {
            scales = *(const uint32_t *)(rec + 4 * gid);
            w0 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + 16 * lane);
            w1 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
        }
        const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
        const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
        const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w}, a1[4] = {w1.x, w1.y, w1.z, w1.w};
        for (int m = 0; m < n_vec; ++m) {
            const uint32_t *words = planes[m] + lane_word + 16 * g;
            const uint32_t b0[2] = {words[0], words[4]}, b1[2] = {words[8], words[12]};
            int d[4] = {0, 0, 0, 0};
            q4g_mma_s4_k64(d, a0, b0);
            q4g_mma_s4_k64(d, a1, b1);
            acc[m][0] = fmaf((float)(d[0] + 16 * d[1]), scale0, acc[m][0]);
            acc[m][1] = fmaf((float)(d[2] + 16 * d[3]), scale1, acc[m][1]);
        }
    }
}

// Joins the four lanes of each row: afterwards acc[m][h] of the lanes with t == 0 is the v[s] above. The
// values in the other lanes have no meaning.
__device__ __forceinline__ void q4g_tc4_join(float (*acc)[2], int n_vec) {
    for (int m = 0; m < n_vec; ++m)
        for (int h = 0; h < 2; ++h) {
            const float pair = fmaf(256.f, __shfl_xor_sync(0xffffffffu, acc[m][h], 1), acc[m][h]);
            acc[m][h] = fmaf(65536.f, __shfl_xor_sync(0xffffffffu, pair, 2), pair);
        }
}

// The partial sums of a block in shared memory: one value per (warp, vector of the block, row of the tile).
__device__ __forceinline__ int q4g_part_index(int warp, int m, int row) { return (warp * q4g::MAX_VEC + m) * 16 + row; }

// v[0] + v[1] + .. + v[segs - 1] of one row and vector; the segments of a tile are consecutive warps.
__device__ __forceinline__ float q4g_sum_segments(const float *partial, int first_warp, int segs, int m, int row) {
    float total = partial[q4g_part_index(first_warp, m, row)];
    for (int s = 1; s < segs; ++s) total = total + partial[q4g_part_index(first_warp + s, m, row)];
    return total;
}

// The vectors of one block of a tiled part: the matrix, how many, and the input and the output of each.
struct q4g_lin_work {
    const uint8_t *tiles;
    int n_vec;
    int in[q4g::MAX_VEC], out[q4g::MAX_VEC];
};

// Block `local_block` of part p (counted from the first block of the part). False: the block has no work, its
// entry is past the end of the work list.
__device__ __forceinline__ bool q4g_lin_block_work(const q4g_lin_part &p, int local_block, q4g_lin_work &work) {
    const int32_t *entry = nullptr;
    work.tiles = (const uint8_t *)p.w;
    work.n_vec = p.n_vec;
    if (p.list != nullptr) {
        const int e = local_block / p.mat_blocks;
        if (e >= p.list[0]) return false;
        entry = p.list + 1 + e * q4g::LIST_ENTRY_INTS;
        work.tiles += (size_t)entry[0] * p.w_stride;
        work.n_vec = entry[1];
    }
    for (int m = 0; m < work.n_vec; ++m) {
        work.out[m] = entry != nullptr ? entry[2 + m] : m;
        work.in[m] = work.out[m] >> p.in_shift;
    }
    return true;
}

// A block of a LIN_I4T part: tiles_per_block * segs warps work. Warp w works on tile
// (local_block % mat_blocks) * tiles_per_block + w / segs of the block's matrix, segment w % segs. A warp past
// that, or past the last tile, only takes part in __syncthreads. Rows past `rows` (the zero rows of the last
// tile) are not written. partial: the shared array of the node. Vecs: 1 when the block has one vector (its
// sums then stay in registers), else MAX_VEC.
template <int Ahead, int Vecs>
__device__ __forceinline__ void q4g_lin_i4t_work(const q4g_lin_part &p, int local_block, const q4g_lin_work &work, float *partial) {
    const int n_vec = Vecs == 1 ? 1 : work.n_vec;
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int seg_shift = 31 - (int)__clz(p.segs);   // segs is a power of two
    const int seg = warp & (p.segs - 1), tile = (local_block % p.mat_blocks) * p.tiles_per_block + (warp >> seg_shift);
    const int n_groups = p.cols / q4g::I4T_GROUP_COLS, seg_groups = n_groups >> seg_shift;
    const bool live = (warp >> seg_shift) < p.tiles_per_block && tile * q4g::TILE_ROWS < p.rows;
    float v[Vecs][2];
    if (live) {
        const uint8_t *rec = work.tiles + ((size_t)tile * n_groups + (size_t)seg * seg_groups) * q4g::I4T_RECORD_BYTES;
        const uint32_t *planes[Vecs];
        for (int m = 0; m < n_vec; ++m)
            planes[m] = (const uint32_t *)p.in + (size_t)work.in[m] * p.cols + seg * seg_groups * 16;
        q4g_tc4_segment<Ahead>(rec, seg_groups, planes, n_vec, p.cols / 8, v);
        q4g_tc4_join(v, n_vec);
    }
    const bool owner = live && t == 0;   // this lane holds the sums of the rows gid and gid + 8, all vectors
    if (p.segs > 1) {
        if (owner)
            for (int m = 0; m < n_vec; ++m)
                for (int h = 0; h < 2; ++h) partial[q4g_part_index(warp, m, gid + 8 * h)] = v[m][h];
        __syncthreads();
    }
    if (owner && seg == 0)
        for (int m = 0; m < n_vec; ++m)
            for (int h = 0; h < 2; ++h) {
                const int row = tile * q4g::TILE_ROWS + gid + 8 * h;
                if (row >= p.rows) continue;
                const float total = p.segs > 1 ? q4g_sum_segments(partial, warp, p.segs, m, gid + 8 * h) : v[m][h];
                p.y[(size_t)work.out[m] * p.rows + row] = total * p.sx[work.in[m]];
            }
}

template <int Ahead>
__device__ __forceinline__ void q4g_lin_i4t_block(const q4g_lin_part &p, int local_block, float *partial) {
    q4g_lin_work work;
    if (!q4g_lin_block_work(p, local_block, work)) return;
    if (work.n_vec == 1) q4g_lin_i4t_work<Ahead, 1>(p, local_block, work, partial);
    else q4g_lin_i4t_work<Ahead, q4g::MAX_VEC>(p, local_block, work, partial);
}

// ---- lin_tc8: i8t weights x PLANES_S8 digits ---------------------------------------------------------------
//
// One operation q4g_mma_s8_k32 works on one block of 32 columns for TWO vectors: the columns 0..3 of B are the
// four digits of the first vector of a pair, the columns 4..7 those of the second:
// B[k][p + 4i] = digit p of x_i[c0 + k]. Lane (gid, t) supplies column gid of B, that is plane gid & 3 of vector
// gid >> 2 of the pair: for block b of the row its registers are the words 8b + t and 8b + 4 + t of that plane.
// It receives the columns 2t and 2t + 1 of its rows gid and gid + 8: the lanes t = 0, 1 hold the digit positions
// (0, 1) and (2, 3) of the first vector, the lanes t = 2, 3 those of the second. The pairs are the vectors
// (0, 1), (2, 3), ..; a last vector without a partner gets columns of zeros as its partner.
// One group of 128 columns of one tile is four operations, one per block, on the same accumulators (zero at the
// start of the group). After them, D[row][p] = sum over the group of q[row][c] * digit_p(x[c]) for each vector
// of the pair: |D| <= 128 * 127 * 128.
//
// The arithmetic of one row r and one vector (twin_lin_tc8), D_g = the D of group g:
//   for each segment s and each t = 0, 1:
//       a[t] = 0;  for each group g of the segment, ascending:
//           a[t] = fmaf(float(D_g[2t] + 256 * D_g[2t + 1]), scale(r, g), a[t])
//           (the integer is at most 257 * 128 * 127 * 128 in magnitude; float() of it rounds to nearest, ties
//           to even)
//       v[s] = fmaf(65536, a[1], a[0])
//   total = v[0] + v[1] + .. + v[segs - 1], added in this order
//   y = total * sx

// The work of one warp on one segment of one tile. All 32 lanes call it with the same arguments.
//   rec          the i8t record of the first group of the segment; the records of its next groups follow
//   n_groups     groups in the segment
//   planes[m]    vector m < n_vec <= MAX_VEC: address of the word of plane 0 that holds the first column of the
//                segment; the same word of plane p is plane_words words after it, p times
//   acc[k][h]    out, in lane (gid, t), for the vector pair k: the a[t & 1] above for row gid + 8h of the tile
//                and vector 2k + (t >> 1)
// The matrix and the vectors are free per call: a block of a later kernel can pass its own matrix and list.
// Ahead: as q4g_tc4_segment.
template <int Ahead>
__device__ __forceinline__ void q4g_tc8_segment(const uint8_t *rec, int n_groups, const uint32_t *const *planes,
                                                int n_vec, int plane_words, float (*acc)[2]) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3;
    const int n_pairs = (n_vec + 1) >> 1;
    const size_t lane_word = (size_t)(gid & 3) * plane_words + t;
    for (int k = 0; k < n_pairs; ++k) acc[k][0] = acc[k][1] = 0.f;
    uint32_t next_scales = 0u;
    uint4 next[4];
    if (Ahead > 1 && n_groups > 0) {
        next_scales = *(const uint32_t *)(rec + 4 * gid);
        for (int b = 0; b < 4; ++b) next[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
    }
    for (int g = 0; g < n_groups; ++g, rec += q4g::I8T_RECORD_BYTES) {
        uint32_t scales;
        uint4 w[4];   // w[b]: the lane's entry of block b
        if (Ahead > 1) {
            scales = next_scales;
            for (int b = 0; b < 4; ++b) w[b] = next[b];
            if (g + 1 < n_groups) {
                const uint8_t *later = rec + q4g::I8T_RECORD_BYTES;
                next_scales = *(const uint32_t *)(later + 4 * gid);
                for (int b = 0; b < 4; ++b) next[b] = q4g_load16(later + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
            }
        } else {
            scales = *(const uint32_t *)(rec + 4 * gid);
            for (int b = 0; b < 4; ++b) w[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
        }
        const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
        const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
        for (int k = 0; k < n_pairs; ++k) {
            const int m = 2 * k + (gid >> 2);
            int d[4] = {0, 0, 0, 0};
            for (int b = 0; b < 4; ++b) {
                const uint32_t a[4] = {w[b].x, w[b].y, w[b].z, w[b].w};
                uint32_t digits[2] = {0u, 0u};
                if (m < n_vec) {
                    const uint32_t *words = planes[m] + lane_word + 32 * g + 8 * b;
                    digits[0] = words[0];
                    digits[1] = words[4];
                }
                q4g_mma_s8_k32(d, a, digits);
            }
            acc[k][0] = fmaf((float)(d[0] + 256 * d[1]), scale0, acc[k][0]);
            acc[k][1] = fmaf((float)(d[2] + 256 * d[3]), scale1, acc[k][1]);
        }
    }
}

// Joins the two lanes of each vector: afterwards acc[k][h] is the v[s] above, in the lanes with t == 0 for the
// first vector of pair k and in the lanes with t == 2 for the second. The other lanes have no meaning.
__device__ __forceinline__ void q4g_tc8_join(float (*acc)[2], int n_pairs) {
    for (int k = 0; k < n_pairs; ++k)
        for (int h = 0; h < 2; ++h) acc[k][h] = fmaf(65536.f, __shfl_xor_sync(0xffffffffu, acc[k][h], 1), acc[k][h]);
}

// A block of a LIN_I8T part: warps, tiles, rows and Vecs as q4g_lin_i4t_work.
template <int Ahead, int Vecs>
__device__ __forceinline__ void q4g_lin_i8t_work(const q4g_lin_part &p, int local_block, const q4g_lin_work &work, float *partial) {
    const int n_vec = Vecs == 1 ? 1 : work.n_vec;
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int seg_shift = 31 - (int)__clz(p.segs);   // segs is a power of two
    const int seg = warp & (p.segs - 1), tile = (local_block % p.mat_blocks) * p.tiles_per_block + (warp >> seg_shift);
    const int n_groups = p.cols / q4g::I8T_GROUP_COLS, seg_groups = n_groups >> seg_shift;
    const int n_pairs = (n_vec + 1) >> 1;
    const bool live = (warp >> seg_shift) < p.tiles_per_block && tile * q4g::TILE_ROWS < p.rows;
    float v[(Vecs + 1) / 2][2];
    if (live) {
        const uint8_t *rec = work.tiles + ((size_t)tile * n_groups + (size_t)seg * seg_groups) * q4g::I8T_RECORD_BYTES;
        const uint32_t *planes[Vecs];
        for (int m = 0; m < n_vec; ++m)
            planes[m] = (const uint32_t *)p.in + (size_t)work.in[m] * p.cols + seg * seg_groups * 32;
        q4g_tc8_segment<Ahead>(rec, seg_groups, planes, n_vec, p.cols / 4, v);
        q4g_tc8_join(v, n_pairs);
    }
    // This lane holds the sums of the rows gid and gid + 8 for vector 2k + (t >> 1) of every pair k.
    const bool owner = live && (t & 1) == 0;
    if (p.segs > 1) {
        if (owner)
            for (int k = 0; k < n_pairs; ++k)
                for (int h = 0; h < 2; ++h)
                    if (2 * k + (t >> 1) < n_vec) partial[q4g_part_index(warp, 2 * k + (t >> 1), gid + 8 * h)] = v[k][h];
        __syncthreads();
    }
    if (owner && seg == 0)
        for (int k = 0; k < n_pairs; ++k)
            for (int h = 0; h < 2; ++h) {
                const int m = 2 * k + (t >> 1), row = tile * q4g::TILE_ROWS + gid + 8 * h;
                if (m >= n_vec || row >= p.rows) continue;
                const float total = p.segs > 1 ? q4g_sum_segments(partial, warp, p.segs, m, gid + 8 * h) : v[k][h];
                p.y[(size_t)work.out[m] * p.rows + row] = total * p.sx[work.in[m]];
            }
}

template <int Ahead>
__device__ __forceinline__ void q4g_lin_i8t_block(const q4g_lin_part &p, int local_block, float *partial) {
    q4g_lin_work work;
    if (!q4g_lin_block_work(p, local_block, work)) return;
    if (work.n_vec == 1) q4g_lin_i8t_work<Ahead, 1>(p, local_block, work, partial);
    else q4g_lin_i8t_work<Ahead, q4g::MAX_VEC>(p, local_block, work, partial);
}

// ---- lin_f16: binary16 weights x float32 activations -------------------------------------------------------
//
// The columns of a row are `segs` segments of cs = ceil(cols / segs) columns: segment s holds the columns
// s * cs .. min((s + 1) * cs, cols) - 1. The arithmetic of one row r and one vector (twin_lin_f16):
//   for each segment s:
//       for each lane l = 0..31:  t[l] = 0;  for c = s * cs + l, s * cs + l + 32, .. in the segment:
//                                     t[l] = fmaf(float(w[r][c]), x[c], t[l])
//       for o = 16, 8, 4, 2, 1:   t[l] = t[l] + t[l xor o], all lanes at once
//       v[s] = t[0]
//   y = v[0] + v[1] + .. + v[segs - 1], added in this order
// With segs = 1 this is one lane sum over the whole row.

// A block of a LIN_F16 part: p.warps warps work (a multiple of segs). Warp i of the part (counted through its
// blocks) works on segment i % segs of the pair i / segs: row pair / n_vec, vector pair % n_vec. So the
// segments of one pair are neighbours in one block, and the pairs of one row are neighbours.
__device__ __forceinline__ void q4g_lin_f16_block(const q4g_lin_part &p, int local_block, float *partial) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, segs = p.segs;
    const long long i = (long long)local_block * p.warps + warp, pair = i / segs;
    const int seg = (int)(i - pair * segs);
    // A whole warp is live or not: no lane is left alone at a shuffle.
    const bool live = warp < p.warps && pair < (long long)p.rows * p.n_vec;
    float s = 0.f;
    if (live) {
        const int row = (int)(pair / p.n_vec), m = (int)(pair % p.n_vec);
        const int cs = (p.cols + segs - 1) / segs, start = seg * cs, end = start + cs < p.cols ? start + cs : p.cols;
        const uint16_t *w = (const uint16_t *)p.w + (size_t)row * p.cols;
        const float *x = (const float *)p.in + (size_t)m * p.cols;
        int c = start + lane;
        for (; c + 7 * 32 < end; c += 8 * 32) {   // the next 8 terms of the lane: their loads first (q4g_prep.cuh)
            uint16_t weight[8];
            float value[8];
            for (int u = 0; u < 8; ++u) {
                weight[u] = w[c + 32 * u];
                value[u] = x[c + 32 * u];
            }
            for (int u = 0; u < 8; ++u) s = fmaf(__half2float(__ushort_as_half(weight[u])), value[u], s);
        }
        for (; c < end; c += 32) s = fmaf(__half2float(__ushort_as_half(w[c])), x[c], s);
        for (int o = 16; o > 0; o >>= 1) s = s + __shfl_xor_sync(0xffffffffu, s, o);
    }
    if (segs > 1) {
        if (live && lane == 0) partial[warp] = s;
        __syncthreads();
    }
    if (live && lane == 0 && seg == 0) {
        float total = s;
        for (int k = 1; k < segs; ++k) total = total + partial[warp + k];
        const int row = (int)(pair / p.n_vec), m = (int)(pair % p.n_vec);
        p.y[(size_t)m * p.rows + row] = total;
    }
}

// ---- the node ----------------------------------------------------------------------------------------------

// Grid: a.n_blocks blocks of a.block_warps warps (lin_finish); a block may have more warps, which then only
// take part in __syncthreads. Block b belongs to the last part whose first_block is not after b. A 16-byte
// entry of a tile is read with q4g_load16 (one global load instruction, LDG.E.128). Ahead: q4g_lin_args::ahead.
template <int Ahead>
__device__ __forceinline__ void q4g_linear_node(const q4g_lin_args &a, int block, int /* n_blocks */) {
    Q4G_SHARED(float, partial, q4g::MAX_BLOCK_WARPS * q4g::MAX_VEC * 16);
    q4g_lin_part p = a.part[0];
    for (int k = 1; k < q4g::LIN_MAX_PARTS; ++k)
        if (k < a.n_parts && block >= a.part[k].first_block) p = a.part[k];
    if (p.kind == q4g::LIN_I4T)
        q4g_lin_i4t_block<Ahead>(p, block - p.first_block, partial);
    else if (p.kind == q4g::LIN_I8T)
        q4g_lin_i8t_block<Ahead>(p, block - p.first_block, partial);
    else
        q4g_lin_f16_block(p, block - p.first_block, partial);
}

// At most MAX_BLOCK_WARPS warps per block, lin_min_blocks(Ahead) blocks of them per multiprocessor: 64
// registers for Ahead = 1, 85 for Ahead = 2 (it holds the loads of two groups; with 64 it spills).
template <int Ahead>
__global__ void __launch_bounds__(q4g::MAX_BLOCK_WARPS * 32, q4g::lin_min_blocks(Ahead)) q4g_linear_kernel(q4g_lin_args a) {
    q4g_linear_node<Ahead>(a, (int)blockIdx.x, (int)gridDim.x);
}

// ---- the prefetch node (q4g_nodes.h) -----------------------------------------------------------------------

// Warp `target` of the linear node: every lane of the calling warp asks for the lines lane, lane + 32, .. of
// the first `bytes` of what that warp reads first.
__device__ __forceinline__ void q4g_prefetch_warp(const q4g_prefetch_args &a, long long target) {
    const q4g_lin_args &lin = a.lin;
    const int lane = threadIdx.x & 31, block = (int)(target / lin.block_warps), warp = (int)(target % lin.block_warps);
    int k = 0;
    for (int i = 1; i < q4g::LIN_MAX_PARTS; ++i)
        if (i < lin.n_parts && block >= lin.part[i].first_block) k = i;
    const q4g_lin_part &p = lin.part[k];
    const int local = block - p.first_block;
    const uint8_t *start;
    long long length;
    if (p.kind == q4g::LIN_F16) {
        const long long i = (long long)local * p.warps + warp, pair = i / p.segs;
        if (warp >= p.warps || pair >= (long long)p.rows * p.n_vec) return;
        const int seg = (int)(i - pair * p.segs), row = (int)(pair / p.n_vec);
        const int cs = (p.cols + p.segs - 1) / p.segs, first = seg * cs;
        if (first >= p.cols) return;
        start = (const uint8_t *)p.w + ((size_t)row * p.cols + first) * sizeof(uint16_t);
        length = (long long)(first + cs < p.cols ? cs : p.cols - first) * (long long)sizeof(uint16_t);
    } else {
        if (p.list != nullptr) {   // a list that does not look like one (not written yet): no prefetch
            if (a.skip_lists != 0 || p.list[0] < 0 || p.list[0] > p.max_entries) return;
            const int e = local / p.mat_blocks;
            if (e < p.list[0] && p.list[1 + e * q4g::LIST_ENTRY_INTS] < 0) return;
        }
        q4g_lin_work work;
        if (!q4g_lin_block_work(p, local, work)) return;
        const int seg_shift = 31 - (int)__clz(p.segs);
        const int seg = warp & (p.segs - 1), tile = (local % p.mat_blocks) * p.tiles_per_block + (warp >> seg_shift);
        if ((warp >> seg_shift) >= p.tiles_per_block || tile * q4g::TILE_ROWS >= p.rows) return;
        const int n_groups = p.cols / q4g::I4T_GROUP_COLS, seg_groups = n_groups >> seg_shift;
        const int record = p.kind == q4g::LIN_I4T ? q4g::I4T_RECORD_BYTES : q4g::I8T_RECORD_BYTES;
        start = work.tiles + ((size_t)tile * n_groups + (size_t)seg * seg_groups) * record;
        length = (long long)seg_groups * record;
    }
    if (length > a.bytes_per_warp) length = a.bytes_per_warp;
    for (long long at = 128LL * lane; at < length; at += 128LL * 32) q4g_prefetch_l2(start + at);
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_prefetch_kernel(q4g_prefetch_args a) {
    const int warps = (int)(gridDim.x * (blockDim.x >> 5));
    const long long total = (long long)a.lin.n_blocks * a.lin.block_warps;
    for (long long t = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); t < total; t += warps) q4g_prefetch_warp(a, t);
}
