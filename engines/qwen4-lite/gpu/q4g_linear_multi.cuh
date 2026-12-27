// q4g_linear_multi.cuh: the linear node for launches whose blocks can have more than one vector
// (q4g_linear_multi_kernel; launch_linear chooses it, q4g_nodes.h LIN_MULTI_*). It computes what
// q4g_linear.cuh computes, bit for bit: the same float32 operations in the same order (lin_tc4, lin_tc8 and
// lin_f16 there). Only the integer sums inside a group are formed in another order, which is exact.
// Kernel file: see q4g_rt.h.
//
// Why a second kernel. In q4g_linear_kernel a block with several vectors runs q4g_tc4_segment / q4g_tc8_segment
// with a run-time vector count: the plane addresses and the sums of the vectors live in local memory (a stack
// frame of 208 bytes: LDL/STL in the loop over the groups), each vector's words of the planes are four 4-byte
// loads per group without a known memory space (LD, not LDG), and the loads of one vector wait for the
// local-memory stores of the one before. Here
//   - the vector count of a block is a template parameter V of a class: 1, 2, 4 (3 or 4 vectors), 8 (5 to 8);
//     the loops over the vectors are unrolled, so sums and offsets stay in registers. Each (kind, class, copy
//     or not) is a __noinline__ function of its own (Q4G_NOINLINE): inlined together they spill. The block's
//     part is copied to shared memory once (a reference to a copy in registers would put it in local memory);
//   - staged parts (q4g_lin_part::stage): at its start the block copies the planes of its vectors into shared
//     memory, in the order of the operand fragments of the tensor-core operation, with 16-byte loads; then one
//     ldmatrix (q4g_ldsm_x4) per vector and group gives a lane all its digits of the group. The first group of
//     weights is asked for before the copy, so the copy overlaps its load;
//   - other parts read the planes from global memory into registers (ld.global, q4g_load4), the loads of up
//     to 4 vectors (2 in the class of 8; i8t: pairs, 2 and 1) before their operations.
// A launch whose blocks all have one vector never comes here (launch_linear runs q4g_linear_kernel).
#pragma once

#include "q4g_linear.cuh"

// ---- the vectors of a block ----------------------------------------------------------------------------------

// True when vector m exists in a block of class V with n_vec vectors (n_vec > V / 2 for V >= 4): known at
// compile time for m <= V / 2.
template <int V>
__device__ __forceinline__ bool q4g_mv_has(int m, int n_vec) {
    return V <= 2 ? m < V : (m < V / 2 + 1 || m < n_vec);
}

// Output and input index of vector m of the block (entry: the entry of the work list, or nullptr).
__device__ __forceinline__ int q4g_mv_out(const int32_t *entry, int m) { return entry != nullptr ? entry[2 + m] : m; }
__device__ __forceinline__ int q4g_mv_in(const q4g_lin_part &p, const int32_t *entry, int m) {
    return q4g_mv_out(entry, m) >> p.in_shift;
}

// ---- the copy of the planes into shared memory ---------------------------------------------------------------
//
// P planes per vector (8: PLANES_S4, 4: PLANES_S8); a plane has Q = 32 / P chunks of 16 bytes (4 words) in a group
// of 128 columns, n_groups * Q chunks in all. Chunk c of plane pl of vector slot m goes to
//   stage[(c * vs + m) * P + pl]
// so that the P (i4t) or 2 x 4 (i8t, a pair of vectors) rows that one ldmatrix matrix needs are 128
// consecutive bytes (no bank conflict). vs: vector slots; a slot m >= n_vec (the missing partner of the last
// vector of an odd count, i8t) holds zeros. 16 * P * n_groups * Q * vs = 4 * cols * vs bytes.
template <int P>
__device__ __forceinline__ void q4g_mv_stage(uint4 *stage, const q4g_lin_part &p, const int32_t *entry, int n_vec, int vs) {
    constexpr int kBatch = 4;   // 16-byte loads of a thread in flight
    constexpr int kShift = P == 8 ? 3 : 2;
    const int plane_words = p.cols / P, per_vec = p.cols / 128 * 32, total = vs * per_vec, step = (int)blockDim.x;
    const uint32_t *in = (const uint32_t *)p.in;
    const q4g_smem_addr base = q4g_smem_address(stage);
    for (int first = (int)threadIdx.x; first < total; first += kBatch * step) {
        uint4 value[kBatch];
        int at[kBatch];
        Q4G_UNROLL
        for (int u = 0; u < kBatch; ++u) {
            const int i = first + u * step;
            at[u] = -1;
            value[u] = uint4{0u, 0u, 0u, 0u};
            if (i < total) {
                const int m = i / per_vec, r = i - m * per_vec, pl = r & (P - 1), c = r >> kShift;
                if (m < n_vec)
                    value[u] = q4g_load16(in + (size_t)q4g_mv_in(p, entry, m) * p.cols + (size_t)pl * plane_words + 4 * c);
                at[u] = (c * vs + m) * P + pl;
            }
        }
        Q4G_UNROLL
        for (int u = 0; u < kBatch; ++u)
            if (at[u] >= 0) q4g_sts16(base + (q4g_smem_addr)at[u] * 16, value[u]);
    }
}

// ---- i4t ------------------------------------------------------------------------------------------------------

// One warp, one segment, planes in shared memory. lane_addr: the lane's row of ldmatrix for vector 0 and the
// first group of the segment: stage + ((g * 4 + lane / 8) * vs * 8 + lane % 8) * 16 bytes (matrix j = lane / 8
// is chunk j of the group; row lane % 8 is plane lane % 8). Then the registers are the words t, 4 + t, 8 + t,
// 12 + t of plane gid in the group: the b of the two operations of q4g_tc4_segment. (scales, w0, w1): the first
// group of the segment, already asked for. acc as q4g_tc4_segment.
template <int Ahead, int V>
__device__ __forceinline__ void q4g_mv_tc4_staged(const uint8_t *rec, int n_groups, q4g_smem_addr lane_addr, int vs, int n_vec,
                                                  uint32_t scales, uint4 w0, uint4 w1, float (&acc)[V][2]) {
    constexpr int C = V < 4 ? V : 4;   // vectors whose ldmatrix go before their operations
    const int lane = threadIdx.x & 31, gid = lane >> 2;
    Q4G_UNROLL
    for (int m = 0; m < V; ++m) acc[m][0] = acc[m][1] = 0.f;
    for (int g = 0; g < n_groups; ++g, rec += q4g::I4T_RECORD_BYTES, lane_addr += (q4g_smem_addr)vs * 512) {
        const bool more = g + 1 < n_groups;
        uint32_t next_scales = 0u;
        uint4 next0 = {0u, 0u, 0u, 0u}, next1 = {0u, 0u, 0u, 0u};
        if (Ahead > 1 && more) {
            const uint8_t *later = rec + q4g::I4T_RECORD_BYTES;
            next_scales = q4g_load4(later + 4 * gid);
            next0 = q4g_load16(later + q4g::I4T_SCALE_BYTES + 16 * lane);
            next1 = q4g_load16(later + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
        }
        const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
        const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
        const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w}, a1[4] = {w1.x, w1.y, w1.z, w1.w};
        Q4G_UNROLL
        for (int m0 = 0; m0 < V; m0 += C) {
            uint32_t b[C][4] = {};
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(m0 + c, n_vec)) q4g_ldsm_x4(b[c], lane_addr + (q4g_smem_addr)(m0 + c) * 128);
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(m0 + c, n_vec)) {
                    const uint32_t b0[2] = {b[c][0], b[c][1]}, b1[2] = {b[c][2], b[c][3]};
                    int d[4] = {0, 0, 0, 0};
                    q4g_mma_s4_k64(d, a0, b0);
                    q4g_mma_s4_k64(d, a1, b1);
                    acc[m0 + c][0] = fmaf((float)(d[0] + 16 * d[1]), scale0, acc[m0 + c][0]);
                    acc[m0 + c][1] = fmaf((float)(d[2] + 16 * d[3]), scale1, acc[m0 + c][1]);
                }
        }
        if (more) {
            if (Ahead > 1) {
                scales = next_scales, w0 = next0, w1 = next1;
            } else {
                const uint8_t *later = rec + q4g::I4T_RECORD_BYTES;
                scales = q4g_load4(later + 4 * gid);
                w0 = q4g_load16(later + q4g::I4T_SCALE_BYTES + 16 * lane);
                w1 = q4g_load16(later + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
            }
        }
    }
}

// One warp, one segment, planes from global memory. off[m]: the word of plane gid of vector m that holds the
// lane's first digits of the segment (vector m's planes + gid * plane_words + t + 16 * first group).
template <int Ahead, int V>
__device__ __forceinline__ void q4g_mv_tc4_regs(const uint8_t *rec, int n_groups, const uint32_t *in, const int (&off)[V], int n_vec,
                                                float (&acc)[V][2]) {
    constexpr int C = V >= 8 ? 2 : (V < 4 ? V : 4);   // fewer loads in flight at 8 vectors: no spill
    const int lane = threadIdx.x & 31, gid = lane >> 2;
    Q4G_UNROLL
    for (int m = 0; m < V; ++m) acc[m][0] = acc[m][1] = 0.f;
    uint32_t next_scales = 0u;
    uint4 next0 = {0u, 0u, 0u, 0u}, next1 = {0u, 0u, 0u, 0u};
    if (Ahead > 1 && n_groups > 0) {
        next_scales = q4g_load4(rec + 4 * gid);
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
                next_scales = q4g_load4(later + 4 * gid);
                next0 = q4g_load16(later + q4g::I4T_SCALE_BYTES + 16 * lane);
                next1 = q4g_load16(later + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
            }
        } else {
            scales = q4g_load4(rec + 4 * gid);
            w0 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + 16 * lane);
            w1 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
        }
        const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
        const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
        const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w}, a1[4] = {w1.x, w1.y, w1.z, w1.w};
        Q4G_UNROLL
        for (int m0 = 0; m0 < V; m0 += C) {
            uint32_t b[C][4] = {};
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(m0 + c, n_vec)) {
                    const uint32_t *words = in + off[m0 + c] + 16 * g;
                    b[c][0] = q4g_load4(words), b[c][1] = q4g_load4(words + 4), b[c][2] = q4g_load4(words + 8), b[c][3] = q4g_load4(words + 12);
                }
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(m0 + c, n_vec)) {
                    const uint32_t b0[2] = {b[c][0], b[c][1]}, b1[2] = {b[c][2], b[c][3]};
                    int d[4] = {0, 0, 0, 0};
                    q4g_mma_s4_k64(d, a0, b0);
                    q4g_mma_s4_k64(d, a1, b1);
                    acc[m0 + c][0] = fmaf((float)(d[0] + 16 * d[1]), scale0, acc[m0 + c][0]);
                    acc[m0 + c][1] = fmaf((float)(d[2] + 16 * d[3]), scale1, acc[m0 + c][1]);
                }
        }
    }
}

// A block of a LIN_I4T part with n_vec vectors of class V (warps, tiles and rows as q4g_lin_i4t_work).
template <int Ahead, int V, bool Staged>
__device__ Q4G_NOINLINE void q4g_mv_i4t_work(const q4g_lin_part &p, int local_block, const uint8_t *tiles, const int32_t *entry,
                                                int n_vec, float *partial, uint4 *stage) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int seg_shift = 31 - (int)__clz(p.segs);
    const int seg = warp & (p.segs - 1), tile = (local_block % p.mat_blocks) * p.tiles_per_block + (warp >> seg_shift);
    const int n_groups = p.cols / q4g::I4T_GROUP_COLS, seg_groups = n_groups >> seg_shift;
    const bool live = (warp >> seg_shift) < p.tiles_per_block && tile * q4g::TILE_ROWS < p.rows;
    const uint8_t *rec = tiles + ((size_t)tile * n_groups + (size_t)seg * seg_groups) * q4g::I4T_RECORD_BYTES;
    float v[V][2];
    Q4G_UNROLL
    for (int m = 0; m < V; ++m) v[m][0] = v[m][1] = 0.f;
    if (Staged) {
        const int vs = n_vec;
        uint32_t scales = 0u;
        uint4 w0 = {0u, 0u, 0u, 0u}, w1 = {0u, 0u, 0u, 0u};
        if (live) {   // the first group's weights are on their way during the copy
            scales = q4g_load4(rec + 4 * gid);
            w0 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + 16 * lane);
            w1 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
        }
        q4g_mv_stage<8>(stage, p, entry, n_vec, vs);
        __syncthreads();
        if (live) {
            const q4g_smem_addr lane_addr = q4g_smem_address(stage) + (q4g_smem_addr)(((lane >> 3) * vs * 8 + (lane & 7)) * 16) +
                                            (q4g_smem_addr)seg * seg_groups * vs * 512;
            q4g_mv_tc4_staged<Ahead, V>(rec, seg_groups, lane_addr, vs, n_vec, scales, w0, w1, v);
        }
    } else if (live) {
        const int plane_words = p.cols / 8;
        int off[V];
        Q4G_UNROLL
        for (int m = 0; m < V; ++m)
            off[m] = q4g_mv_has<V>(m, n_vec) ? q4g_mv_in(p, entry, m) * p.cols + gid * plane_words + t + seg * seg_groups * 16 : 0;
        q4g_mv_tc4_regs<Ahead, V>(rec, seg_groups, (const uint32_t *)p.in, off, n_vec, v);
    }
    if (live) {   // q4g_tc4_join
        Q4G_UNROLL
        for (int m = 0; m < V; ++m) {
            if (!q4g_mv_has<V>(m, n_vec)) continue;
            Q4G_UNROLL
            for (int h = 0; h < 2; ++h) {
                const float pair = fmaf(256.f, __shfl_xor_sync(0xffffffffu, v[m][h], 1), v[m][h]);
                v[m][h] = fmaf(65536.f, __shfl_xor_sync(0xffffffffu, pair, 2), pair);
            }
        }
    }
    const bool owner = live && t == 0;   // this lane holds the sums of the rows gid and gid + 8, all vectors
    if (p.segs > 1) {
        if (owner) {
            Q4G_UNROLL
            for (int m = 0; m < V; ++m) {
                if (!q4g_mv_has<V>(m, n_vec)) continue;
                Q4G_UNROLL
                for (int h = 0; h < 2; ++h) partial[q4g_part_index(warp, m, gid + 8 * h)] = v[m][h];
            }
        }
        __syncthreads();
    }
    if (owner && seg == 0) {
        Q4G_UNROLL
        for (int m = 0; m < V; ++m) {
            if (!q4g_mv_has<V>(m, n_vec)) continue;
            const int out = q4g_mv_out(entry, m);
            const float sx = p.sx[out >> p.in_shift];
            Q4G_UNROLL
            for (int h = 0; h < 2; ++h) {
                const int row = tile * q4g::TILE_ROWS + gid + 8 * h;
                if (row >= p.rows) continue;
                const float total = p.segs > 1 ? q4g_sum_segments(partial, warp, p.segs, m, gid + 8 * h) : v[m][h];
                p.y[(size_t)out * p.rows + row] = total * sx;
            }
        }
    }
}

// ---- i8t ------------------------------------------------------------------------------------------------------

// One warp, one segment, planes in shared memory. lane_addr: stage + ((g * 8 + lane / 8) * vs * 4 + lane % 8) * 16
// bytes for the first group g of the segment and the pair 0: matrix j = lane / 8 is chunk j of the group (+ 4
// for the second ldmatrix, + vs * 256 bytes), row lane % 8 is plane (lane % 8) % 4 of vector 2k + (lane % 8) / 4
// of pair k (+ k * 128 bytes). Lane (gid, t) then holds the words 8b + t and 8b + 4 + t of its plane for the
// blocks b = 0, 1 (first ldmatrix) and 2, 3 (second): the digits of q4g_tc8_segment. A missing partner's slot
// holds zeros. acc as q4g_tc8_segment.
template <int Ahead, int V>
__device__ __forceinline__ void q4g_mv_tc8_staged(const uint8_t *rec, int n_groups, q4g_smem_addr lane_addr, int vs, int n_vec,
                                                  uint32_t scales, const uint4 (&first)[4], float (&acc)[V / 2][2]) {
    constexpr int KP = V / 2, C = KP < 2 ? KP : 2;   // pairs; pairs whose ldmatrix go before their operations
    const int lane = threadIdx.x & 31, gid = lane >> 2;
    uint4 w[4] = {first[0], first[1], first[2], first[3]};
    Q4G_UNROLL
    for (int k = 0; k < KP; ++k) acc[k][0] = acc[k][1] = 0.f;
    for (int g = 0; g < n_groups; ++g, rec += q4g::I8T_RECORD_BYTES, lane_addr += (q4g_smem_addr)vs * 512) {
        const bool more = g + 1 < n_groups;
        uint32_t next_scales = 0u;
        uint4 next[4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
        if (Ahead > 1 && more) {
            const uint8_t *later = rec + q4g::I8T_RECORD_BYTES;
            next_scales = q4g_load4(later + 4 * gid);
            Q4G_UNROLL
            for (int b = 0; b < 4; ++b) next[b] = q4g_load16(later + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
        }
        const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
        const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
        Q4G_UNROLL
        for (int k0 = 0; k0 < KP; k0 += C) {
            uint32_t lo[C][4] = {}, hi[C][4] = {};
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(2 * (k0 + c), n_vec)) {
                    q4g_ldsm_x4(lo[c], lane_addr + (q4g_smem_addr)(k0 + c) * 128);
                    q4g_ldsm_x4(hi[c], lane_addr + (q4g_smem_addr)vs * 256 + (q4g_smem_addr)(k0 + c) * 128);
                }
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(2 * (k0 + c), n_vec)) {
                    int d[4] = {0, 0, 0, 0};
                    const uint32_t a0[4] = {w[0].x, w[0].y, w[0].z, w[0].w}, a1[4] = {w[1].x, w[1].y, w[1].z, w[1].w};
                    const uint32_t a2[4] = {w[2].x, w[2].y, w[2].z, w[2].w}, a3[4] = {w[3].x, w[3].y, w[3].z, w[3].w};
                    const uint32_t d0[2] = {lo[c][0], lo[c][1]}, d1[2] = {lo[c][2], lo[c][3]};
                    const uint32_t d2[2] = {hi[c][0], hi[c][1]}, d3[2] = {hi[c][2], hi[c][3]};
                    q4g_mma_s8_k32(d, a0, d0);
                    q4g_mma_s8_k32(d, a1, d1);
                    q4g_mma_s8_k32(d, a2, d2);
                    q4g_mma_s8_k32(d, a3, d3);
                    acc[k0 + c][0] = fmaf((float)(d[0] + 256 * d[1]), scale0, acc[k0 + c][0]);
                    acc[k0 + c][1] = fmaf((float)(d[2] + 256 * d[3]), scale1, acc[k0 + c][1]);
                }
        }
        if (more) {
            if (Ahead > 1) {
                scales = next_scales;
                Q4G_UNROLL
                for (int b = 0; b < 4; ++b) w[b] = next[b];
            } else {
                const uint8_t *later = rec + q4g::I8T_RECORD_BYTES;
                scales = q4g_load4(later + 4 * gid);
                Q4G_UNROLL
                for (int b = 0; b < 4; ++b) w[b] = q4g_load16(later + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
            }
        }
    }
}

// One warp, one segment, planes from global memory. off[k]: for pair k, the word of plane gid % 4 of vector
// 2k + gid / 4 that holds the lane's first digits of the segment, or -1 when that vector does not exist.
template <int Ahead, int V>
__device__ __forceinline__ void q4g_mv_tc8_regs(const uint8_t *rec, int n_groups, const uint32_t *in, const int (&off)[V / 2], int n_vec,
                                                float (&acc)[V / 2][2]) {
    constexpr int KP = V / 2, C = KP >= 4 ? 1 : (KP < 2 ? KP : 2);   // as q4g_mv_tc4_regs
    const int lane = threadIdx.x & 31, gid = lane >> 2;
    Q4G_UNROLL
    for (int k = 0; k < KP; ++k) acc[k][0] = acc[k][1] = 0.f;
    uint32_t next_scales = 0u;
    uint4 next[4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    if (Ahead > 1 && n_groups > 0) {
        next_scales = q4g_load4(rec + 4 * gid);
        Q4G_UNROLL
        for (int b = 0; b < 4; ++b) next[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
    }
    for (int g = 0; g < n_groups; ++g, rec += q4g::I8T_RECORD_BYTES) {
        uint32_t scales;
        uint4 w[4];
        if (Ahead > 1) {
            scales = next_scales;
            Q4G_UNROLL
            for (int b = 0; b < 4; ++b) w[b] = next[b];
            if (g + 1 < n_groups) {
                const uint8_t *later = rec + q4g::I8T_RECORD_BYTES;
                next_scales = q4g_load4(later + 4 * gid);
                Q4G_UNROLL
                for (int b = 0; b < 4; ++b) next[b] = q4g_load16(later + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
            }
        } else {
            scales = q4g_load4(rec + 4 * gid);
            Q4G_UNROLL
            for (int b = 0; b < 4; ++b) w[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
        }
        const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
        const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
        Q4G_UNROLL
        for (int k0 = 0; k0 < KP; k0 += C) {
            uint32_t digits[C][8] = {};
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(2 * (k0 + c), n_vec) && off[k0 + c] >= 0) {
                    const uint32_t *words = in + off[k0 + c] + 32 * g;
                    Q4G_UNROLL
                    for (int b = 0; b < 4; ++b) digits[c][2 * b] = q4g_load4(words + 8 * b), digits[c][2 * b + 1] = q4g_load4(words + 8 * b + 4);
                }
            Q4G_UNROLL
            for (int c = 0; c < C; ++c)
                if (q4g_mv_has<V>(2 * (k0 + c), n_vec)) {
                    int d[4] = {0, 0, 0, 0};
                    Q4G_UNROLL
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t a[4] = {w[b].x, w[b].y, w[b].z, w[b].w};
                        const uint32_t two[2] = {digits[c][2 * b], digits[c][2 * b + 1]};
                        q4g_mma_s8_k32(d, a, two);
                    }
                    acc[k0 + c][0] = fmaf((float)(d[0] + 256 * d[1]), scale0, acc[k0 + c][0]);
                    acc[k0 + c][1] = fmaf((float)(d[2] + 256 * d[3]), scale1, acc[k0 + c][1]);
                }
        }
    }
}

// A block of a LIN_I8T part with n_vec vectors of class V (V even; warps, tiles and rows as q4g_lin_i8t_work).
template <int Ahead, int V, bool Staged>
__device__ Q4G_NOINLINE void q4g_mv_i8t_work(const q4g_lin_part &p, int local_block, const uint8_t *tiles, const int32_t *entry,
                                                int n_vec, float *partial, uint4 *stage) {
    constexpr int KP = V / 2;
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int seg_shift = 31 - (int)__clz(p.segs);
    const int seg = warp & (p.segs - 1), tile = (local_block % p.mat_blocks) * p.tiles_per_block + (warp >> seg_shift);
    const int n_groups = p.cols / q4g::I8T_GROUP_COLS, seg_groups = n_groups >> seg_shift;
    const bool live = (warp >> seg_shift) < p.tiles_per_block && tile * q4g::TILE_ROWS < p.rows;
    const uint8_t *rec = tiles + ((size_t)tile * n_groups + (size_t)seg * seg_groups) * q4g::I8T_RECORD_BYTES;
    float v[KP][2];
    Q4G_UNROLL
    for (int k = 0; k < KP; ++k) v[k][0] = v[k][1] = 0.f;
    if (Staged) {
        const int vs = (n_vec + 1) & ~1;
        uint32_t scales = 0u;
        uint4 first[4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
        if (live) {   // the first group's weights are on their way during the copy
            scales = q4g_load4(rec + 4 * gid);
            Q4G_UNROLL
            for (int b = 0; b < 4; ++b) first[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
        }
        q4g_mv_stage<4>(stage, p, entry, n_vec, vs);
        __syncthreads();
        if (live) {
            const q4g_smem_addr lane_addr = q4g_smem_address(stage) + (q4g_smem_addr)(((lane >> 3) * vs * 4 + (lane & 7)) * 16) +
                                            (q4g_smem_addr)seg * seg_groups * vs * 512;
            q4g_mv_tc8_staged<Ahead, V>(rec, seg_groups, lane_addr, vs, n_vec, scales, first, v);
        }
    } else if (live) {
        const int plane_words = p.cols / 4;
        int off[KP];
        Q4G_UNROLL
        for (int k = 0; k < KP; ++k) {
            const int m = 2 * k + (gid >> 2);
            off[k] = m < n_vec ? q4g_mv_in(p, entry, m) * p.cols + (gid & 3) * plane_words + t + seg * seg_groups * 32 : -1;
        }
        q4g_mv_tc8_regs<Ahead, V>(rec, seg_groups, (const uint32_t *)p.in, off, n_vec, v);
    }
    if (live) {   // q4g_tc8_join
        Q4G_UNROLL
        for (int k = 0; k < KP; ++k) {
            if (!q4g_mv_has<V>(2 * k, n_vec)) continue;
            Q4G_UNROLL
            for (int h = 0; h < 2; ++h) v[k][h] = fmaf(65536.f, __shfl_xor_sync(0xffffffffu, v[k][h], 1), v[k][h]);
        }
    }
    // This lane holds the sums of the rows gid and gid + 8 for vector 2k + (t >> 1) of every pair k.
    const bool owner = live && (t & 1) == 0;
    if (p.segs > 1) {
        if (owner) {
            Q4G_UNROLL
            for (int k = 0; k < KP; ++k) {
                if (2 * k + (t >> 1) >= n_vec) continue;
                Q4G_UNROLL
                for (int h = 0; h < 2; ++h) partial[q4g_part_index(warp, 2 * k + (t >> 1), gid + 8 * h)] = v[k][h];
            }
        }
        __syncthreads();
    }
    if (owner && seg == 0) {
        Q4G_UNROLL
        for (int k = 0; k < KP; ++k) {
            const int m = 2 * k + (t >> 1);
            if (m >= n_vec) continue;
            const int out = q4g_mv_out(entry, m);
            const float sx = p.sx[out >> p.in_shift];
            Q4G_UNROLL
            for (int h = 0; h < 2; ++h) {
                const int row = tile * q4g::TILE_ROWS + gid + 8 * h;
                if (row >= p.rows) continue;
                const float total = p.segs > 1 ? q4g_sum_segments(partial, warp, p.segs, m, gid + 8 * h) : v[k][h];
                p.y[(size_t)out * p.rows + row] = total * sx;
            }
        }
    }
}

// ---- the node --------------------------------------------------------------------------------------------------

// Grid and blocks as q4g_linear_node. Dynamic shared memory: at least 4 * cols * stage bytes for every part with
// stage > 0 (launch_linear, lin_plan).
template <int Ahead>
__device__ __forceinline__ void q4g_linear_multi_node(const q4g_lin_args &a, int block) {
    Q4G_SHARED(float, partial, q4g::MAX_BLOCK_WARPS * q4g::MAX_VEC * 16);
    Q4G_DYN_SHARED(uint4, stage);
    // The block's part, in shared memory: the functions below take it by reference, and a copy in registers
    // would go to local memory for that.
    Q4G_SHARED(q4g_lin_part, block_part, 1);
    if (threadIdx.x == 0) {
        int which = 0;
        for (int k = 1; k < q4g::LIN_MAX_PARTS; ++k)
            if (k < a.n_parts && block >= a.part[k].first_block) which = k;
        *block_part = a.part[which];
    }
    __syncthreads();
    const q4g_lin_part &p = *block_part;
    const int local = block - p.first_block;
    if (p.kind == q4g::LIN_F16) {
        q4g_lin_f16_block(p, local, partial);
        return;
    }
    const uint8_t *tiles = (const uint8_t *)p.w;
    const int32_t *entry = nullptr;
    int n_vec = p.n_vec;
    if (p.list != nullptr) {
        const int e = local / p.mat_blocks;
        if (e >= p.list[0]) return;
        entry = p.list + 1 + e * q4g::LIST_ENTRY_INTS;
        tiles += (size_t)entry[0] * p.w_stride;
        n_vec = entry[1];
    }
    // Each (kind, class, copy) is a function of its own, so that ptxas gives each its registers alone (inlined
    // together they spill). A block with one vector reads its planes from global memory, and so does a block
    // whose vectors do not fit the copy (an entry with more vectors than the part's max_vec said).
    const bool staged = (p.kind == q4g::LIN_I8T ? (n_vec + 1) & ~1 : n_vec) <= p.stage;
    if (p.kind == q4g::LIN_I4T) {
        if (n_vec == 1) q4g_mv_i4t_work<Ahead, 1, false>(p, local, tiles, entry, n_vec, partial, stage);
        else if (n_vec == 2) {
            if (staged) q4g_mv_i4t_work<Ahead, 2, true>(p, local, tiles, entry, n_vec, partial, stage);
            else q4g_mv_i4t_work<Ahead, 2, false>(p, local, tiles, entry, n_vec, partial, stage);
        } else if (n_vec <= 4) {
            if (staged) q4g_mv_i4t_work<Ahead, 4, true>(p, local, tiles, entry, n_vec, partial, stage);
            else q4g_mv_i4t_work<Ahead, 4, false>(p, local, tiles, entry, n_vec, partial, stage);
        } else {
            if (staged) q4g_mv_i4t_work<Ahead, 8, true>(p, local, tiles, entry, n_vec, partial, stage);
            else q4g_mv_i4t_work<Ahead, 8, false>(p, local, tiles, entry, n_vec, partial, stage);
        }
    } else {
        if (n_vec == 1) q4g_mv_i8t_work<Ahead, 2, false>(p, local, tiles, entry, n_vec, partial, stage);
        else if (n_vec == 2) {
            if (staged) q4g_mv_i8t_work<Ahead, 2, true>(p, local, tiles, entry, n_vec, partial, stage);
            else q4g_mv_i8t_work<Ahead, 2, false>(p, local, tiles, entry, n_vec, partial, stage);
        } else if (n_vec <= 4) {
            if (staged) q4g_mv_i8t_work<Ahead, 4, true>(p, local, tiles, entry, n_vec, partial, stage);
            else q4g_mv_i8t_work<Ahead, 4, false>(p, local, tiles, entry, n_vec, partial, stage);
        } else {
            if (staged) q4g_mv_i8t_work<Ahead, 8, true>(p, local, tiles, entry, n_vec, partial, stage);
            else q4g_mv_i8t_work<Ahead, 8, false>(p, local, tiles, entry, n_vec, partial, stage);
        }
    }
}

// The launch bounds of q4g_linear_kernel: at most MAX_BLOCK_WARPS warps per block, registers for
// lin_min_blocks(Ahead) blocks per multiprocessor (shared memory may allow fewer).
template <int Ahead>
__global__ void __launch_bounds__(q4g::MAX_BLOCK_WARPS * 32, q4g::lin_min_blocks(Ahead)) q4g_linear_multi_kernel(q4g_lin_args a) {
    q4g_linear_multi_node<Ahead>(a, (int)blockIdx.x);
}
