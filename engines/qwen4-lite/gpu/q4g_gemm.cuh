// q4g_gemm.cuh: the matrix node of the wide prompt step (q4g_gemm_args, q4g_wide_nodes.h). Kernel file: see
// q4g_rt.h. Compiled in q4g_wide_kernels.cu.
//
// Why a node of its own. In the node of q4g_wide.cuh a block holds one tile (16 rows) of a matrix with 8 segment
// warps (or 2 to 8 tiles) and 8 vectors: it copies the digit planes of its 8 vectors (4 bytes per column and
// vector) for 16 rows of work, so per (row, vector) it moves 4 * cols / 16 bytes of planes and 0.5 * cols / 8
// bytes of 4-bit weights: the planes are 80 % of the traffic, about 0.6 GB per position over the model (and
// the binary16 rows: 6 bytes per (row, column, vector)). Here a block holds 8 tiles (128 rows, one tile per warp,
// every segment of the row in that warp) and up to 16 vectors, and a binary16 warp 4 rows x 8 vectors: per
// (row, vector) 4 * cols / 128 bytes of planes and 0.5 * cols / 16 bytes of weights.
//
// The arithmetic of each (row, vector) is that of q4g_linear.cuh (lin_tc4, lin_tc8, lin_f16) with the part's segs:
// the same integer operations (exact in any order), then per segment the same fmaf chain over its groups in
// ascending order, the same join, and total = v[0] + v[1] + .. in that order, y = total * sx. So the bits are
// those of the node of q4g_nodes.h and of twin_linear.
#pragma once

#include "q4g_linear_multi.cuh"
#include "q4g_nodes.h"
#include "q4g_rt.h"
#include "q4g_wide_nodes.h"

// ---- the copy of the planes of a chunk of groups into shared memory -----------------------------------------------
//
// As q4g_mv_stage for the groups g0 .. g0 + gc - 1 of the vectors of the block: chunk c (16 bytes) of plane pl of
// slot m, counted from the first group of the chunk, goes to stage[(c * vs + m) * P + pl]. A slot m >= n_vec holds
// zeros. vin[m]: the input vector of slot m.
template <int P>
__device__ __forceinline__ void q4g_gemm_stage(uint4 *stage, const q4g_gemm_part &p, const int *vin, int n_vec, int vs, int g0, int gc) {
    constexpr int kBatch = 4;
    constexpr int kShift = P == 8 ? 3 : 2;
    constexpr int kChunksPerGroup = 32 / P;   // 16-byte chunks of one plane in one group
    const int plane_words = p.cols / P, per_vec = gc * 32, total = vs * per_vec, step = (int)blockDim.x;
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
                    value[u] = q4g_load16(in + (size_t)vin[m] * p.cols + (size_t)pl * plane_words + 4 * (g0 * kChunksPerGroup + c));
                at[u] = (c * vs + m) * P + pl;
            }
        }
        Q4G_UNROLL
        for (int u = 0; u < kBatch; ++u)
            if (at[u] >= 0) q4g_sts16(base + (q4g_smem_addr)at[u] * 16, value[u]);
    }
}

// ---- i4t ------------------------------------------------------------------------------------------------------------

// A block of a LIN_I4T part: row block rb of the matrix at `tiles`, the n_vec (<= V) vectors of vin / vout.
//
// Tiles per warp T (p.tiles, 1 to 4; more than 1 only when the groups of a row fit one chunk): warp w works on the tiles
// GEMM_TILES (T rb + s) + w, s = 0 .. T - 1, one after the other, on the one stage of the block; the weights of the
// next tile's first group are asked for during the last group of a tile.
template <int V>
__device__ Q4G_NOINLINE void q4g_gemm_i4t(const q4g_gemm_part &p, const uint8_t *tiles, int rb, int n_vec, const int *vin,
                                          const int *vout, uint4 *stage) {
    constexpr int C = 4;   // vectors whose ldmatrix go before their operations
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int n_groups = p.cols / q4g::I4T_GROUP_COLS, seg_groups = n_groups / p.segs, T = p.tiles;
    const int tile0 = rb * T * q4g::GEMM_TILES + warp;
    float acc[V][2], tot[V][2];
    Q4G_UNROLL
    for (int m = 0; m < V; ++m) acc[m][0] = acc[m][1] = tot[m][0] = tot[m][1] = 0.f;
    // The weights of the next group, asked for one group ahead.
    uint32_t next_scales = 0u;
    uint4 next0 = {0u, 0u, 0u, 0u}, next1 = {0u, 0u, 0u, 0u};
    if (tile0 * q4g::TILE_ROWS < p.rows) {
        const uint8_t *rec = tiles + (size_t)tile0 * n_groups * q4g::I4T_RECORD_BYTES;
        next_scales = q4g_load4(rec + 4 * gid);
        next0 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + 16 * lane);
        next1 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
    }
    for (int g0 = 0; g0 < n_groups; g0 += q4g::GEMM_CHUNK_GROUPS) {
        const int gc = n_groups - g0 < q4g::GEMM_CHUNK_GROUPS ? n_groups - g0 : q4g::GEMM_CHUNK_GROUPS;
        __syncthreads();   // the chunk before is no longer read
        q4g_gemm_stage<8>(stage, p, vin, n_vec, V, g0, gc);
        __syncthreads();
        for (int sub = 0; sub < T; ++sub) {
        const int tile = tile0 + sub * q4g::GEMM_TILES;
        if (tile * q4g::TILE_ROWS >= p.rows) break;   // the later tiles of the warp too; no barrier follows when T > 1
        const uint8_t *rec = tiles + (size_t)tile * n_groups * q4g::I4T_RECORD_BYTES;
        const bool next_live = sub + 1 < T && (tile + q4g::GEMM_TILES) * q4g::TILE_ROWS < p.rows;
        q4g_smem_addr lane_addr = q4g_smem_address(stage) + (q4g_smem_addr)(((lane >> 3) * V * 8 + (lane & 7)) * 16);
        for (int gl = 0; gl < gc; ++gl, lane_addr += (q4g_smem_addr)V * 512) {
            const int g = g0 + gl;
            const uint32_t scales = next_scales;
            const uint4 w0 = next0, w1 = next1;
            if (g + 1 < n_groups || next_live) {
                const uint8_t *later = g + 1 < n_groups ? rec + (size_t)(g + 1) * q4g::I4T_RECORD_BYTES
                                                        : rec + (size_t)q4g::GEMM_TILES * n_groups * q4g::I4T_RECORD_BYTES;
                next_scales = q4g_load4(later + 4 * gid);
                next0 = q4g_load16(later + q4g::I4T_SCALE_BYTES + 16 * lane);
                next1 = q4g_load16(later + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
            }
            if (g % seg_groups == 0) {
                Q4G_UNROLL
                for (int m = 0; m < V; ++m) acc[m][0] = acc[m][1] = 0.f;
            }
            const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
            const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
            const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w}, a1[4] = {w1.x, w1.y, w1.z, w1.w};
            Q4G_UNROLL
            for (int m0 = 0; m0 < V; m0 += C) {
                uint32_t b[C][4] = {};
                Q4G_UNROLL
                for (int c = 0; c < C; ++c)
                    if (m0 + c < n_vec) q4g_ldsm_x4(b[c], lane_addr + (q4g_smem_addr)(m0 + c) * 128);
                Q4G_UNROLL
                for (int c = 0; c < C; ++c)
                    if (m0 + c < n_vec) {
                        const uint32_t b0[2] = {b[c][0], b[c][1]}, b1[2] = {b[c][2], b[c][3]};
                        int d[4] = {0, 0, 0, 0};
                        q4g_mma_s4_k64(d, a0, b0);
                        q4g_mma_s4_k64(d, a1, b1);
                        acc[m0 + c][0] = fmaf((float)(d[0] + 16 * d[1]), scale0, acc[m0 + c][0]);
                        acc[m0 + c][1] = fmaf((float)(d[2] + 16 * d[3]), scale1, acc[m0 + c][1]);
                    }
            }
            if ((g + 1) % seg_groups == 0) {   // the end of a segment: q4g_tc4_join, then the total
                const bool first_seg = g + 1 == seg_groups;
                Q4G_UNROLL
                for (int m = 0; m < V; ++m) {
                    if (m >= n_vec) continue;
                    Q4G_UNROLL
                    for (int h = 0; h < 2; ++h) {
                        const float pair = fmaf(256.f, __shfl_xor_sync(0xffffffffu, acc[m][h], 1), acc[m][h]);
                        const float v = fmaf(65536.f, __shfl_xor_sync(0xffffffffu, pair, 2), pair);
                        tot[m][h] = first_seg ? v : tot[m][h] + v;
                    }
                }
            }
        }
        if (g0 + gc == n_groups && t == 0) {   // this lane holds the totals of the rows gid and gid + 8, all vectors
            Q4G_UNROLL
            for (int m = 0; m < V; ++m) {
                if (m >= n_vec) continue;
                const float sx = p.sx[vin[m]];
                Q4G_UNROLL
                for (int h = 0; h < 2; ++h) {
                    const int row = tile * q4g::TILE_ROWS + gid + 8 * h;
                    if (row < p.rows) p.y[(size_t)vout[m] * p.rows + row] = tot[m][h] * sx;
                }
            }
        }
        }
    }
}

// ---- i8t ------------------------------------------------------------------------------------------------------------

// A block of a LIN_I8T part (V even): pairs of vectors share an operation (q4g_tc8_segment). CG: groups per chunk
// of the stage (V * 512 * CG bytes <= GEMM_STAGE_BYTES). Tiles per warp as q4g_gemm_i4t.
template <int V, int CG>
__device__ Q4G_NOINLINE void q4g_gemm_i8t(const q4g_gemm_part &p, const uint8_t *tiles, int rb, int n_vec, const int *vin,
                                          const int *vout, uint4 *stage) {
    static_assert(V * 512 * CG <= q4g::GEMM_STAGE_BYTES, "the stage of a chunk must fit GEMM_STAGE_BYTES");
    constexpr int KP = V / 2, C = 2;
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int n_groups = p.cols / q4g::I8T_GROUP_COLS, seg_groups = n_groups / p.segs, T = p.tiles;
    const int tile0 = rb * T * q4g::GEMM_TILES + warp;
    const int n_pairs = (n_vec + 1) >> 1;
    float acc[KP][2], tot[KP][2];
    Q4G_UNROLL
    for (int k = 0; k < KP; ++k) acc[k][0] = acc[k][1] = tot[k][0] = tot[k][1] = 0.f;
    uint32_t next_scales = 0u;
    uint4 next[4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    if (tile0 * q4g::TILE_ROWS < p.rows) {
        const uint8_t *rec = tiles + (size_t)tile0 * n_groups * q4g::I8T_RECORD_BYTES;
        next_scales = q4g_load4(rec + 4 * gid);
        Q4G_UNROLL
        for (int b = 0; b < 4; ++b) next[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
    }
    for (int g0 = 0; g0 < n_groups; g0 += CG) {
        const int gc = n_groups - g0 < CG ? n_groups - g0 : CG;
        __syncthreads();
        q4g_gemm_stage<4>(stage, p, vin, n_vec, V, g0, gc);
        __syncthreads();
        for (int sub = 0; sub < T; ++sub) {
        const int tile = tile0 + sub * q4g::GEMM_TILES;
        if (tile * q4g::TILE_ROWS >= p.rows) break;   // the later tiles of the warp too; no barrier follows when T > 1
        const uint8_t *rec = tiles + (size_t)tile * n_groups * q4g::I8T_RECORD_BYTES;
        const bool next_live = sub + 1 < T && (tile + q4g::GEMM_TILES) * q4g::TILE_ROWS < p.rows;
        q4g_smem_addr lane_addr = q4g_smem_address(stage) + (q4g_smem_addr)(((lane >> 3) * V * 4 + (lane & 7)) * 16);
        for (int gl = 0; gl < gc; ++gl, lane_addr += (q4g_smem_addr)V * 512) {
            const int g = g0 + gl;
            const uint32_t scales = next_scales;
            const uint4 w[4] = {next[0], next[1], next[2], next[3]};
            if (g + 1 < n_groups || next_live) {
                const uint8_t *later = g + 1 < n_groups ? rec + (size_t)(g + 1) * q4g::I8T_RECORD_BYTES
                                                        : rec + (size_t)q4g::GEMM_TILES * n_groups * q4g::I8T_RECORD_BYTES;
                next_scales = q4g_load4(later + 4 * gid);
                Q4G_UNROLL
                for (int b = 0; b < 4; ++b) next[b] = q4g_load16(later + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
            }
            if (g % seg_groups == 0) {
                Q4G_UNROLL
                for (int k = 0; k < KP; ++k) acc[k][0] = acc[k][1] = 0.f;
            }
            const float scale0 = __half2float(__ushort_as_half((unsigned short)(scales & 0xffffu)));
            const float scale1 = __half2float(__ushort_as_half((unsigned short)(scales >> 16)));
            Q4G_UNROLL
            for (int k0 = 0; k0 < KP; k0 += C) {
                uint32_t lo[C][4] = {}, hi[C][4] = {};
                Q4G_UNROLL
                for (int c = 0; c < C; ++c)
                    if (k0 + c < n_pairs) {
                        q4g_ldsm_x4(lo[c], lane_addr + (q4g_smem_addr)(k0 + c) * 128);
                        q4g_ldsm_x4(hi[c], lane_addr + (q4g_smem_addr)V * 256 + (q4g_smem_addr)(k0 + c) * 128);
                    }
                Q4G_UNROLL
                for (int c = 0; c < C; ++c)
                    if (k0 + c < n_pairs) {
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
            if ((g + 1) % seg_groups == 0) {   // q4g_tc8_join, then the total
                const bool first_seg = g + 1 == seg_groups;
                Q4G_UNROLL
                for (int k = 0; k < KP; ++k) {
                    if (k >= n_pairs) continue;
                    Q4G_UNROLL
                    for (int h = 0; h < 2; ++h) {
                        const float v = fmaf(65536.f, __shfl_xor_sync(0xffffffffu, acc[k][h], 1), acc[k][h]);
                        tot[k][h] = first_seg ? v : tot[k][h] + v;
                    }
                }
            }
        }
        if (g0 + gc == n_groups && (t & 1) == 0) {   // the totals of the rows gid and gid + 8 for vector 2k + (t >> 1) of pair k
            Q4G_UNROLL
            for (int k = 0; k < KP; ++k) {
                const int m = 2 * k + (t >> 1);
                if (m >= n_vec) continue;
                const float sx = p.sx[vin[m]];
                Q4G_UNROLL
                for (int h = 0; h < 2; ++h) {
                    const int row = tile * q4g::TILE_ROWS + gid + 8 * h;
                    if (row < p.rows) p.y[(size_t)vout[m] * p.rows + row] = tot[k][h] * sx;
                }
            }
        }
        }
    }
}

// ---- binary16 -------------------------------------------------------------------------------------------------------

// A block of a LIN_F16 part: row block rb, vectors v0 .. v0 + n_vec - 1 (n_vec <= GEMM_F16_VEC). Lane l of warp w
// keeps, for each of its GEMM_F16_ROWS rows and each vector, the lane's partial sum of lin_f16: the columns
// s * cs + l, s * cs + l + 32, .. of segment s in ascending order; then the sum over the lanes (xor 16, 8, 4, 2, 1)
// and the total over the segments in order.
__device__ Q4G_NOINLINE void q4g_gemm_f16(const q4g_gemm_part &p, int rb, int v0, int n_vec) {
    constexpr int R = q4g::GEMM_F16_ROWS, V = q4g::GEMM_F16_VEC;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (rb * q4g::GEMM_WARPS + warp) * R;
    if (row0 >= p.rows) return;   // no collective operation follows that this warp would miss
    const int segs = p.segs, cs = (p.cols + segs - 1) / segs;
    const int n_rows = p.rows - row0 < R ? p.rows - row0 : R;
    const uint16_t *w = (const uint16_t *)p.w + (size_t)row0 * p.cols;
    const float *x = (const float *)p.in + (size_t)v0 * p.cols;
    float tot[R][V];
    for (int s = 0; s < segs; ++s) {
        const int start = s * cs, end = start + cs < p.cols ? start + cs : p.cols;
        float acc[R][V];
        Q4G_UNROLL
        for (int r = 0; r < R; ++r)
            Q4G_UNROLL
        for (int m = 0; m < V; ++m) acc[r][m] = 0.f;
        for (int c = start + lane; c < end; c += 32) {
            float wf[R], xv[V];
            Q4G_UNROLL
            for (int r = 0; r < R; ++r) wf[r] = r < n_rows ? __half2float(__ushort_as_half(w[(size_t)r * p.cols + c])) : 0.f;
            Q4G_UNROLL
            for (int m = 0; m < V; ++m) xv[m] = m < n_vec ? x[(size_t)m * p.cols + c] : 0.f;
            Q4G_UNROLL
            for (int r = 0; r < R; ++r)
                Q4G_UNROLL
            for (int m = 0; m < V; ++m) acc[r][m] = fmaf(wf[r], xv[m], acc[r][m]);
        }
        Q4G_UNROLL
        for (int r = 0; r < R; ++r)
            Q4G_UNROLL
        for (int m = 0; m < V; ++m) {
            float sum = acc[r][m];
            for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, o);
            tot[r][m] = s == 0 ? sum : tot[r][m] + sum;
        }
    }
    if (lane == 0)
        Q4G_UNROLL
    for (int r = 0; r < R; ++r)
        Q4G_UNROLL
    for (int m = 0; m < V; ++m)
        if (r < n_rows && m < n_vec) p.y[(size_t)(v0 + m) * p.rows + row0 + r] = tot[r][m];
}

// ---- the node ---------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_gemm_node(const q4g_gemm_args &a, int block) {
    Q4G_DYN_SHARED(uint4, stage);
    Q4G_SHARED(q4g_gemm_part, block_part, 1);
    Q4G_SHARED(int, vin, q4g::GEMM_VEC_I8);
    Q4G_SHARED(int, vout, q4g::GEMM_VEC_I8);
    Q4G_SHARED(int, info, 4);   // row block, vectors (or -1: no work), first vector (binary16), entry's matrix
    if (threadIdx.x == 0) {
        int which = 0;
        for (int k = 1; k < q4g::LIN_MAX_PARTS; ++k)
            if (k < a.n_parts && block >= a.part[k].first_block) which = k;
        const q4g_gemm_part &p = a.part[which];
        *block_part = p;
        const int local = block - p.first_block;
        int rb, n = 0, v0 = 0, matrix = 0;
        if (p.kind == q4g::LIN_F16) {
            rb = local / p.batches;
            v0 = (local - rb * p.batches) * q4g::GEMM_F16_VEC;
            n = p.n_vec - v0 < q4g::GEMM_F16_VEC ? p.n_vec - v0 : q4g::GEMM_F16_VEC;
        } else if (p.list != nullptr) {
            const int e = local / p.row_blocks;
            rb = local - e * p.row_blocks;
            if (e < p.list[0]) {
                const int32_t *entry = p.list + 1 + (size_t)e * q4g::GEMM_ENTRY_INTS;
                matrix = entry[0];
                n = entry[1];
                for (int m = 0; m < n; ++m) {
                    vout[m] = entry[2 + m];
                    vin[m] = entry[2 + m] >> p.in_shift;
                }
            } else {
                n = -1;
            }
        } else {
            rb = local / p.batches;
            v0 = (local - rb * p.batches) * p.vec;
            n = p.n_vec - v0 < p.vec ? p.n_vec - v0 : p.vec;
            for (int m = 0; m < n; ++m) vin[m] = vout[m] = v0 + m;
        }
        info[0] = rb;
        info[1] = n;
        info[2] = v0;
        info[3] = matrix;
    }
    __syncthreads();
    const q4g_gemm_part &p = *block_part;
    const int rb = info[0], n = info[1];
    if (n < 1) return;   // the whole block: no __syncthreads follows
    if (p.kind == q4g::LIN_F16) {
        q4g_gemm_f16(p, rb, info[2], n);
        return;
    }
    const uint8_t *tiles = (const uint8_t *)p.w + (size_t)info[3] * p.w_stride;
    if (p.kind == q4g::LIN_I4T) {
        if (n <= 4) q4g_gemm_i4t<4>(p, tiles, rb, n, vin, vout, stage);
        else if (n <= 8) q4g_gemm_i4t<8>(p, tiles, rb, n, vin, vout, stage);
        else q4g_gemm_i4t<16>(p, tiles, rb, n, vin, vout, stage);
    } else {
        constexpr int CG = q4g::GEMM_CHUNK_GROUPS, CG24 = q4g::GEMM_STAGE_BYTES / (q4g::GEMM_VEC_I8 * 512);
        if (n <= 4) q4g_gemm_i8t<4, CG>(p, tiles, rb, n, vin, vout, stage);
        else if (n <= 8) q4g_gemm_i8t<8, CG>(p, tiles, rb, n, vin, vout, stage);
        else if (n <= 16) q4g_gemm_i8t<16, CG>(p, tiles, rb, n, vin, vout, stage);
        else q4g_gemm_i8t<q4g::GEMM_VEC_I8, CG24>(p, tiles, rb, n, vin, vout, stage);
    }
}

// 8 warps, 2 blocks per multiprocessor: 128 registers per thread.
__global__ void __launch_bounds__(q4g::GEMM_WARPS * 32, 2) q4g_gemm_kernel(q4g_gemm_args a) { q4g_gemm_node(a, (int)blockIdx.x); }
