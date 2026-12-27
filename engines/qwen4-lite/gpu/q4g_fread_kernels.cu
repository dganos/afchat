// q4g_fread_kernels.cu: the kernels of the float read path (q4g_fread.h): binary16 tensor-core matrix products on
// the float32 activations, with the tile weights (q4g_tiles.h) unpacked to binary16 in registers. Device only (nvcc,
// sm_80 or later); on the emulator q4g_fread.cpp runs the twin in place of these launches.
//
// Fragments (PTX ISA, "mma.m16n8k16", .f16): with gid = lane >> 2 and t = lane & 3,
//   A register 0: row gid, k 2t, 2t+1;  1: row gid + 8, k 2t, 2t+1;  2: row gid, k 2t+8, 2t+9;  3: row gid + 8, k 2t+8, 2t+9
//   B register 0: k 2t, 2t+1, column gid;  1: k 2t+8, 2t+9, column gid
//   D: d0 (row gid, column 2t), d1 (gid, 2t+1), d2 (gid + 8, 2t), d3 (gid + 8, 2t+1)
// The order of k inside one mma does not change the sum, so a k step may take any 16 real columns, if A and B take
// the same ones. A lane's i4t tile entry (q4g_tiles.h) holds row gid at the columns c0 + 8t + e (register 0) and
// c0 + 32 + 8t + e (register 2), e = 0..7, row gid + 8 the same columns (registers 1, 3). k step j = 0..3 of the
// 64 columns at c0 takes, for lane t, the columns {8t + j, 8t + j + 4} (virtual k 2t, 2t+1) and {32 + 8t + j,
// 32 + 8t + j + 4} (virtual k 2t+8, 2t+9): nibbles j and j + 4 of a register, one shift and one lop3 away from a
// binary16 pair. The activations are staged in the same order: each 8 columns as (0, 4, 1, 5, 2, 6, 3, 7), so the
// 16 bytes at column c0 + 8t of a vector's row give the B registers of all 4 k steps. i8t: a register holds 4
// columns (c0 + 4t + e; c0 + 16 + 4t + e for registers 2, 3); k step j = 0, 1 of the 32 columns at c0 takes
// {4t + j, 4t + j + 2} and {16 + 4t + j, 16 + 4t + j + 2} (bytes j and j + 2: one prmt); the activations are
// staged as (0, 2, 1, 3) per 4 columns.
#if !defined(__CUDACC__)
#error "q4g_fread_kernels.cu is device code (nvcc); the emulator uses the twin (q4g_fread.cpp)"
#endif

#include <cuda_fp16.h>

#include "q4g_fread.h"
#include "q4g_rt.h"
#include "q4g_tiles.h"

namespace {

using q4g::FREAD_CHUNK_COLS;

__device__ __forceinline__ void fr_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fr_sub(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// r: an i4t register xor 0x88888888 (nibble e = q_e + 8). The pair (q_j, q_{j+4}) as binary16 (exact).
__device__ __forceinline__ uint32_t fr_nib(uint32_t r, int j) {
    return fr_sub(((r >> (4 * j)) & 0x000f000fu) | 0x64006400u, 0x64086408u);
}

// r: an i8t register xor 0x80808080 (byte e = q_e + 128). sel 0x4240: (q_0, q_2); 0x4341: (q_1, q_3). Exact.
__device__ __forceinline__ uint32_t fr_byte(uint32_t r, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(r), "r"(0x64646464u), "r"(sel));
    return fr_sub(d, 0x64806480u);
}

__device__ __forceinline__ uint32_t fr_pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&h);
}

// The stage: row m (a vector slot) at stage + m * S, the binary16 activations of the columns c0 .. c0 + ccols - 1.
// L == 0 (i4t): each 8 columns as (0, 4, 1, 5, 2, 6, 3, 7); L == 1 (i8t): each 4 as (0, 2, 1, 3); L == 2 (binary16
// weights): in order. Slots count .. slots - 1 get zeros. low: the second term, binary16(x - binary16(x)).
__device__ __forceinline__ float fr_low(float v) { return v - __half2float(__float2half_rn(v)); }
__device__ __forceinline__ float4 fr_low4(float4 a) { return make_float4(fr_low(a.x), fr_low(a.y), fr_low(a.z), fr_low(a.w)); }

template <int L>
__device__ __forceinline__ void fr_stage(uint8_t *stage, int S, const float *x, int cols, const int *vin, int count, int slots, int c0, int ccols,
                                         bool low) {
    constexpr int U = L == 1 ? 4 : 8;   // columns of one store
    const int units = ccols / U, total = slots * units;
    for (int i = (int)threadIdx.x; i < total; i += (int)blockDim.x) {
        const int m = i / units, u = i - m * units;
        if (L != 1) {
            uint4 out = {0u, 0u, 0u, 0u};
            if (m < count) {
                const float4 *src = reinterpret_cast<const float4 *>(x + (size_t)vin[m] * cols + c0 + 8 * u);
                float4 a = src[0], b = src[1];
                if (low) {
                    a = fr_low4(a);
                    b = fr_low4(b);
                }
                if (L == 0) {
                    out.x = fr_pack(a.x, b.x);
                    out.y = fr_pack(a.y, b.y);
                    out.z = fr_pack(a.z, b.z);
                    out.w = fr_pack(a.w, b.w);
                } else {
                    out.x = fr_pack(a.x, a.y);
                    out.y = fr_pack(a.z, a.w);
                    out.z = fr_pack(b.x, b.y);
                    out.w = fr_pack(b.z, b.w);
                }
            }
            *reinterpret_cast<uint4 *>(stage + (size_t)m * S + 16 * u) = out;
        } else {
            uint2 out = {0u, 0u};
            if (m < count) {
                float4 a = *reinterpret_cast<const float4 *>(x + (size_t)vin[m] * cols + c0 + 4 * u);
                if (low) a = fr_low4(a);
                out.x = fr_pack(a.x, a.z);
                out.y = fr_pack(a.y, a.w);
            }
            *reinterpret_cast<uint2 *>(stage + (size_t)m * S + 8 * u) = out;
        }
    }
}

// The weights of one group (128 columns) of a warp's tile: i4t / i8t: the scales and the lane's 2 / 4 entries of
// the record; binary16: rows gid and gid + 8 of the tile, 16 bytes at the columns 128 g + 32 b + 8 t (b = 0..3),
// zeros for rows past the matrix.
template <int L>
struct fr_group {
    uint32_t sc;
    uint4 v[L == 0 ? 2 : (L == 1 ? 4 : 8)];
};

template <int L>
__device__ __forceinline__ void fr_load(fr_group<L> &f, const q4g_fread_part &p, const uint8_t *w, int tile, int g, int lane) {
    const int gid = lane >> 2, t = lane & 3;
    if (L == 2) {
        const int r0 = tile * q4g::TILE_ROWS + gid, r1 = r0 + 8;
        const uint8_t *row0 = w + ((size_t)r0 * p.cols + (size_t)g * q4g::I4T_GROUP_COLS + 8 * t) * 2;
        const uint8_t *row1 = row0 + (size_t)8 * p.cols * 2;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            f.v[2 * b] = r0 < p.rows ? q4g_load16(row0 + 64 * b) : uint4{0u, 0u, 0u, 0u};
            f.v[2 * b + 1] = r1 < p.rows ? q4g_load16(row1 + 64 * b) : uint4{0u, 0u, 0u, 0u};
        }
        f.sc = 0x3c003c00u;   // 1.0, 1.0
    } else {
        constexpr int RB = L == 0 ? q4g::I4T_RECORD_BYTES : q4g::I8T_RECORD_BYTES;
        const int n_groups = p.cols / q4g::I4T_GROUP_COLS;
        const uint8_t *rec = w + ((size_t)tile * n_groups + g) * RB;
        f.sc = q4g_load4(rec + 4 * gid);
#pragma unroll
        for (int i = 0; i < (L == 0 ? 2 : 4); ++i) f.v[i] = q4g_load16(rec + q4g::I4T_SCALE_BYTES + i * q4g::BLOCK_BYTES + 16 * lane);
    }
}

// One block: kw (1 or 4) warps per tile, 8 / kw tiles: warp w works on tile (8 / kw) rb + w / kw, on the groups g
// with g % kw == w % kw; the kw sums of a (row, vector) are added in the order of w % kw at the end. `count`
// vectors (vin: their inputs, vout: their outputs), weights at w.
template <int NT, int L>
__device__ __forceinline__ void fr_block(const q4g_fread_part &p, const uint8_t *w, int rb, int count, const int *vin, const int *vout,
                                         uint8_t *stage, float *red, int vec) {
    const int S = FREAD_CHUNK_COLS * 2 + (L == 1 ? 32 : 64);
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int kw = p.kways, tiles = q4g::FREAD_WARPS / kw, kway = warp % kw;
    const int n_groups = p.cols / q4g::I4T_GROUP_COLS, tile = rb * tiles + warp / kw;
    const bool live = tile * q4g::TILE_ROWS < p.rows;
    const int slots = (count + 7) & ~7;
    float tot[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) tot[n][0] = tot[n][1] = tot[n][2] = tot[n][3] = 0.f;
    fr_group<L> next;
    next.sc = 0u;
    if (live && kway < n_groups) fr_load<L>(next, p, w, tile, kway, lane);
    const int passes = p.split != 0 ? 2 : 1, steps = passes * ((p.cols + FREAD_CHUNK_COLS - 1) / FREAD_CHUNK_COLS);
    for (int s = 0; s < steps; ++s) {   // step s: chunk s / passes, pass s % passes (xh, then xl)
        const int pass = s % passes, c0 = (s / passes) * FREAD_CHUNK_COLS;
        const int ccols = p.cols - c0 < FREAD_CHUNK_COLS ? p.cols - c0 : FREAD_CHUNK_COLS;
        __syncthreads();   // the chunk before is no longer read (and vin / vout are written)
        fr_stage<L>(stage, S, p.x, p.cols, vin, count, slots, c0, ccols, pass == 1);
        __syncthreads();
        if (!live) continue;
        // The second pass of a chunk reads the chunk's groups again (the prefetch of the first pass went on to
        // the next chunk).
        if (pass == 1 && c0 / q4g::I4T_GROUP_COLS + kway < n_groups) fr_load<L>(next, p, w, tile, c0 / q4g::I4T_GROUP_COLS + kway, lane);
        const int gc = ccols / q4g::I4T_GROUP_COLS;
        for (int gl = kway; gl < gc; gl += kw) {
            const int g = c0 / q4g::I4T_GROUP_COLS + gl;
            const fr_group<L> cur = next;
            if (g + kw < n_groups) fr_load<L>(next, p, w, tile, g + kw, lane);
            float acc[NT][4];
#pragma unroll
            for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
            if (L == 0) {
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const uint32_t r0 = cur.v[blk].x ^ 0x88888888u, r1 = cur.v[blk].y ^ 0x88888888u, r2 = cur.v[blk].z ^ 0x88888888u,
                                   r3 = cur.v[blk].w ^ 0x88888888u;
                    uint32_t a[4][4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[j][0] = fr_nib(r0, j);
                        a[j][1] = fr_nib(r1, j);
                        a[j][2] = fr_nib(r2, j);
                        a[j][3] = fr_nib(r3, j);
                    }
                    const uint8_t *col = stage + (size_t)gid * S + 2 * (gl * q4g::I4T_GROUP_COLS + blk * 64 + 8 * t);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (n * 8 >= count) break;
                        const uint8_t *at = col + (size_t)n * 8 * S;
                        const uint4 b0 = *reinterpret_cast<const uint4 *>(at), b1 = *reinterpret_cast<const uint4 *>(at + 64);
                        fr_mma(acc[n], a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b1.x);
                        fr_mma(acc[n], a[1][0], a[1][1], a[1][2], a[1][3], b0.y, b1.y);
                        fr_mma(acc[n], a[2][0], a[2][1], a[2][2], a[2][3], b0.z, b1.z);
                        fr_mma(acc[n], a[3][0], a[3][1], a[3][2], a[3][3], b0.w, b1.w);
                    }
                }
            } else if (L == 1) {
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const uint32_t r0 = cur.v[blk].x ^ 0x80808080u, r1 = cur.v[blk].y ^ 0x80808080u, r2 = cur.v[blk].z ^ 0x80808080u,
                                   r3 = cur.v[blk].w ^ 0x80808080u;
                    uint32_t a[2][4];
                    a[0][0] = fr_byte(r0, 0x4240u);
                    a[0][1] = fr_byte(r1, 0x4240u);
                    a[0][2] = fr_byte(r2, 0x4240u);
                    a[0][3] = fr_byte(r3, 0x4240u);
                    a[1][0] = fr_byte(r0, 0x4341u);
                    a[1][1] = fr_byte(r1, 0x4341u);
                    a[1][2] = fr_byte(r2, 0x4341u);
                    a[1][3] = fr_byte(r3, 0x4341u);
                    const uint8_t *col = stage + (size_t)gid * S + 2 * (gl * q4g::I4T_GROUP_COLS + blk * 32 + 4 * t);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (n * 8 >= count) break;
                        const uint8_t *at = col + (size_t)n * 8 * S;
                        const uint2 b0 = *reinterpret_cast<const uint2 *>(at), b1 = *reinterpret_cast<const uint2 *>(at + 32);
                        fr_mma(acc[n], a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b1.x);
                        fr_mma(acc[n], a[1][0], a[1][1], a[1][2], a[1][3], b0.y, b1.y);
                    }
                }
            } else {
                // binary16 weights: 32 columns per block b; lane t holds the columns 8t .. 8t + 7 of rows gid (v[2b])
                // and gid + 8 (v[2b + 1]); k step j = 0, 1: (8t + 2j, +1) and (8t + 4 + 2j, +1), as the stage.
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const uint4 w0 = cur.v[2 * blk], w1 = cur.v[2 * blk + 1];
                    const uint8_t *col = stage + (size_t)gid * S + 2 * (gl * q4g::I4T_GROUP_COLS + blk * 32 + 8 * t);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (n * 8 >= count) break;
                        const uint4 b = *reinterpret_cast<const uint4 *>(col + (size_t)n * 8 * S);
                        fr_mma(acc[n], w0.x, w1.x, w0.z, w1.z, b.x, b.z);
                        fr_mma(acc[n], w0.y, w1.y, w0.w, w1.w, b.y, b.w);
                    }
                }
            }
            const float s0 = __half2float(__ushort_as_half((unsigned short)(cur.sc & 0xffffu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short)(cur.sc >> 16)));
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                tot[n][0] = fmaf(s0, acc[n][0], tot[n][0]);
                tot[n][1] = fmaf(s0, acc[n][1], tot[n][1]);
                tot[n][2] = fmaf(s1, acc[n][2], tot[n][2]);
                tot[n][3] = fmaf(s1, acc[n][3], tot[n][3]);
            }
        }
    }
    if (kw > 1) {   // the sums of the k ways of a tile, added in the order of the way
        __syncthreads();
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[((warp * NT + n) * 4 + i) * 32 + lane] = tot[n][i];
        __syncthreads();
        if (kway != 0) return;
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sum = tot[n][i];
                for (int k = 1; k < kw; ++k) sum = sum + red[(((warp + k) * NT + n) * 4 + i) * 32 + lane];
                tot[n][i] = sum;
            }
    }
    (void)vec;
    if (!live) return;
    const int r0 = tile * q4g::TILE_ROWS + gid, r1 = r0 + 8;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int v0 = n * 8 + 2 * t, v1 = v0 + 1;
        if (v0 < count) {
            float *y = p.y + (size_t)vout[v0] * p.rows;
            if (r0 < p.rows) y[r0] = tot[n][0];
            if (r1 < p.rows) y[r1] = tot[n][2];
        }
        if (v1 < count) {
            float *y = p.y + (size_t)vout[v1] * p.rows;
            if (r0 < p.rows) y[r0] = tot[n][1];
            if (r1 < p.rows) y[r1] = tot[n][3];
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256) q4g_fread_kernel(q4g_fread_args a) {
    extern __shared__ __align__(16) uint8_t fr_dyn[];
    __shared__ int vin[q4g::FREAD_MAX_VEC], vout[q4g::FREAD_MAX_VEC];
    const int b = (int)blockIdx.x;
    q4g_fread_part p = a.part[0];
#pragma unroll
    for (int k = 1; k < q4g::LIN_MAX_PARTS; ++k)
        if (k < a.n_parts && b >= a.part[k].first_block) p = a.part[k];
    const int local = b - p.first_block;
    int rb, count;
    const uint8_t *w = static_cast<const uint8_t *>(p.w);
    if (p.list != nullptr) {
        const int e = local / p.row_blocks;
        rb = local - e * p.row_blocks;
        if (e >= p.list[0]) return;
        const int32_t *entry = p.list + 1 + (size_t)e * q4g::FREAD_ENTRY_INTS;
        count = entry[1];
        w += (size_t)entry[0] * p.w_stride;
        if ((int)threadIdx.x < count) {
            vin[threadIdx.x] = entry[2 + threadIdx.x] >> p.in_shift;
            vout[threadIdx.x] = entry[2 + threadIdx.x];
        }
    } else {
        rb = local / p.batches;
        const int first = (local - rb * p.batches) * (NT * 8);
        count = p.n_vec - first < NT * 8 ? p.n_vec - first : NT * 8;
        if ((int)threadIdx.x < count) vin[threadIdx.x] = vout[threadIdx.x] = first + (int)threadIdx.x;
    }
    float *red = reinterpret_cast<float *>(fr_dyn);   // overlays stage after final chunk + __syncthreads() (fread_dyn_bytes)
    if (p.kind == q4g::LIN_I4T) fr_block<NT, 0>(p, w, rb, count, vin, vout, fr_dyn, red, NT * 8);
    else if (p.kind == q4g::LIN_I8T) fr_block<NT, 1>(p, w, rb, count, vin, vout, fr_dyn, red, NT * 8);
    else fr_block<NT, 2>(p, w, rb, count, vin, vout, fr_dyn, red, NT * 8);
}

// The dense kernel (q4g_fread.h, "The dense kernel"): a part without a list and without split. Block: row block
// rb = blockIdx / batches, the vectors NT * 8 * (blockIdx % batches) ..; warp w takes the tiles
// (rb * tpw + k) * 8 + w, k = 0 .. tpw - 1, every group in order (the arithmetic of kways 1). The weights of the next
// (group, tile) are loaded while the sums of this one run, as in fr_block.
template <int NT, int L>
__device__ __forceinline__ void fr_acc(float (&acc)[NT][4], const fr_group<L> &cur, const uint8_t *stage, int S, int gl, int gid, int t, int count) {
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    if (L == 0) {
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const uint32_t r0 = cur.v[blk].x ^ 0x88888888u, r1 = cur.v[blk].y ^ 0x88888888u, r2 = cur.v[blk].z ^ 0x88888888u,
                           r3 = cur.v[blk].w ^ 0x88888888u;
            uint32_t a[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j][0] = fr_nib(r0, j);
                a[j][1] = fr_nib(r1, j);
                a[j][2] = fr_nib(r2, j);
                a[j][3] = fr_nib(r3, j);
            }
            const uint8_t *col = stage + (size_t)gid * S + 2 * (gl * q4g::I4T_GROUP_COLS + blk * 64 + 8 * t);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n * 8 >= count) break;
                const uint8_t *at = col + (size_t)n * 8 * S;
                const uint4 b0 = *reinterpret_cast<const uint4 *>(at), b1 = *reinterpret_cast<const uint4 *>(at + 64);
                fr_mma(acc[n], a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b1.x);
                fr_mma(acc[n], a[1][0], a[1][1], a[1][2], a[1][3], b0.y, b1.y);
                fr_mma(acc[n], a[2][0], a[2][1], a[2][2], a[2][3], b0.z, b1.z);
                fr_mma(acc[n], a[3][0], a[3][1], a[3][2], a[3][3], b0.w, b1.w);
            }
        }
    } else if (L == 1) {
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t r0 = cur.v[blk].x ^ 0x80808080u, r1 = cur.v[blk].y ^ 0x80808080u, r2 = cur.v[blk].z ^ 0x80808080u,
                           r3 = cur.v[blk].w ^ 0x80808080u;
            uint32_t a[2][4];
            a[0][0] = fr_byte(r0, 0x4240u);
            a[0][1] = fr_byte(r1, 0x4240u);
            a[0][2] = fr_byte(r2, 0x4240u);
            a[0][3] = fr_byte(r3, 0x4240u);
            a[1][0] = fr_byte(r0, 0x4341u);
            a[1][1] = fr_byte(r1, 0x4341u);
            a[1][2] = fr_byte(r2, 0x4341u);
            a[1][3] = fr_byte(r3, 0x4341u);
            const uint8_t *col = stage + (size_t)gid * S + 2 * (gl * q4g::I4T_GROUP_COLS + blk * 32 + 4 * t);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n * 8 >= count) break;
                const uint8_t *at = col + (size_t)n * 8 * S;
                const uint2 b0 = *reinterpret_cast<const uint2 *>(at), b1 = *reinterpret_cast<const uint2 *>(at + 32);
                fr_mma(acc[n], a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b1.x);
                fr_mma(acc[n], a[1][0], a[1][1], a[1][2], a[1][3], b0.y, b1.y);
            }
        }
    } else {
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const uint4 w0 = cur.v[2 * blk], w1 = cur.v[2 * blk + 1];
            const uint8_t *col = stage + (size_t)gid * S + 2 * (gl * q4g::I4T_GROUP_COLS + blk * 32 + 8 * t);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n * 8 >= count) break;
                const uint4 b = *reinterpret_cast<const uint4 *>(col + (size_t)n * 8 * S);
                fr_mma(acc[n], w0.x, w1.x, w0.z, w1.z, b.x, b.z);
                fr_mma(acc[n], w0.y, w1.y, w0.w, w1.w, b.y, b.w);
            }
        }
    }
}

template <int NT, int L>
__device__ __forceinline__ void fr_dense(const q4g_fread_part &p, uint8_t *stage, int *vin) {
    constexpr int MT = q4g::FREAD_MAX_TPW;
    const int S = FREAD_CHUNK_COLS * 2 + (L == 1 ? 32 : 64);
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rb = (int)blockIdx.x / p.batches, first = ((int)blockIdx.x - rb * p.batches) * (NT * 8);
    const int count = p.n_vec - first < NT * 8 ? p.n_vec - first : NT * 8;
    if ((int)threadIdx.x < count) vin[threadIdx.x] = first + (int)threadIdx.x;
    const uint8_t *w = static_cast<const uint8_t *>(p.w);
    const int T = p.tpw, n_groups = p.cols / q4g::I4T_GROUP_COLS, total = n_groups * T;
    const int tile0 = rb * T * q4g::FREAD_WARPS + warp;   // tile of k: tile0 + 8 k
    const int n_tiles = (p.rows + q4g::TILE_ROWS - 1) / q4g::TILE_ROWS;
    float tot[MT][NT][4];
#pragma unroll
    for (int k = 0; k < MT; ++k)
#pragma unroll
        for (int n = 0; n < NT; ++n) tot[k][n][0] = tot[k][n][1] = tot[k][n][2] = tot[k][n][3] = 0.f;
    fr_group<L> next;
    next.sc = 0u;
    if (tile0 < n_tiles) fr_load<L>(next, p, w, tile0, 0, lane);
    for (int c0 = 0; c0 < p.cols; c0 += FREAD_CHUNK_COLS) {
        const int ccols = p.cols - c0 < FREAD_CHUNK_COLS ? p.cols - c0 : FREAD_CHUNK_COLS;
        __syncthreads();   // the chunk before is no longer read (and vin is written)
        fr_stage<L>(stage, S, p.x, p.cols, vin, count, NT * 8, c0, ccols, false);
        __syncthreads();
        const int gc = ccols / q4g::I4T_GROUP_COLS;
        for (int gl = 0; gl < gc; ++gl) {
            const int g = c0 / q4g::I4T_GROUP_COLS + gl;
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k >= T) break;
                const fr_group<L> cur = next;
                const int idx = g * T + k + 1;   // the next (group, tile)
                if (idx < total) {
                    const int gn = idx / T, kn = idx - gn * T;
                    if (tile0 + 8 * kn < n_tiles) fr_load<L>(next, p, w, tile0 + 8 * kn, gn, lane);
                }
                if (tile0 + 8 * k >= n_tiles) continue;
                float acc[NT][4];
                fr_acc<NT, L>(acc, cur, stage, S, gl, gid, t, count);
                const float s0 = __half2float(__ushort_as_half((unsigned short)(cur.sc & 0xffffu)));
                const float s1 = __half2float(__ushort_as_half((unsigned short)(cur.sc >> 16)));
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    tot[k][n][0] = fmaf(s0, acc[n][0], tot[k][n][0]);
                    tot[k][n][1] = fmaf(s0, acc[n][1], tot[k][n][1]);
                    tot[k][n][2] = fmaf(s1, acc[n][2], tot[k][n][2]);
                    tot[k][n][3] = fmaf(s1, acc[n][3], tot[k][n][3]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < MT; ++k) {
        if (k >= T || tile0 + 8 * k >= n_tiles) break;
        const int r0 = (tile0 + 8 * k) * q4g::TILE_ROWS + gid, r1 = r0 + 8;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int v0 = n * 8 + 2 * t, v1 = v0 + 1;
            if (v0 < count) {
                float *y = p.y + (size_t)(first + v0) * p.rows;
                if (r0 < p.rows) y[r0] = tot[k][n][0];
                if (r1 < p.rows) y[r1] = tot[k][n][2];
            }
            if (v1 < count) {
                float *y = p.y + (size_t)(first + v1) * p.rows;
                if (r0 < p.rows) y[r0] = tot[k][n][1];
                if (r1 < p.rows) y[r1] = tot[k][n][3];
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256) q4g_fread_dense_kernel(q4g_fread_part p) {
    extern __shared__ __align__(16) uint8_t fr_dyn[];
    __shared__ int vin[32];
    if (p.kind == q4g::LIN_I4T) fr_dense<NT, 0>(p, fr_dyn, vin);
    else if (p.kind == q4g::LIN_I8T) fr_dense<NT, 1>(p, fr_dyn, vin);
    else fr_dense<NT, 2>(p, fr_dyn, vin);
}

}  // namespace

namespace q4g {

const char *fread_allow(int vec) {
    // Every instance gets the most its launches use (vec slots of the stage), once, outside a graph record.
    static const bool ok16 = q4g_dyn_shared_allow(q4g_fread_kernel<2>, fread_dyn_bytes(16));
    static const bool ok32 = q4g_dyn_shared_allow(q4g_fread_kernel<4>, fread_dyn_bytes(32));
    static const bool ok64 = q4g_dyn_shared_allow(q4g_fread_kernel<8>, fread_dyn_bytes(64));
    const bool ok = vec == 16 ? ok16 : vec == 32 ? ok32 : ok64;
    return ok ? nullptr : "the device does not allow the shared memory of the float node";
}

const char *launch_fread(const q4g_fread_args &a) {
    if (a.n_blocks + a.dense_blocks < 1) return "fread_finish has not accepted the node";
    for (int k = 0; k < a.n_parts; ++k) {   // the parts of the dense kernel: a launch each
        const q4g_fread_part &p = a.part[k];
        if (p.tpw == 0) continue;
        const size_t bytes = fread_dense_bytes(p.dense_vec);
        const unsigned int nb = static_cast<unsigned int>(p.row_blocks) * static_cast<unsigned int>(p.batches);
        const bool ok = p.dense_vec == 8    ? Q4G_LAUNCH_DYN(q4g_fread_dense_kernel<1>, nb, 256u, bytes, p)
                        : p.dense_vec == 16 ? Q4G_LAUNCH_DYN(q4g_fread_dense_kernel<2>, nb, 256u, bytes, p)
                                            : Q4G_LAUNCH_DYN(q4g_fread_dense_kernel<4>, nb, 256u, bytes, p);
        if (!ok) return "the launch of the dense float kernel failed";
    }
    if (a.n_blocks < 1) return nullptr;
    const int vec = a.vec;
    const size_t dyn = fread_dyn_bytes(vec);
    const unsigned int blocks = static_cast<unsigned int>(a.n_blocks);
    const bool ok = vec == 16   ? Q4G_LAUNCH_DYN(q4g_fread_kernel<2>, blocks, 256u, dyn, a)
                    : vec == 32 ? Q4G_LAUNCH_DYN(q4g_fread_kernel<4>, blocks, 256u, dyn, a)
                                : Q4G_LAUNCH_DYN(q4g_fread_kernel<8>, blocks, 256u, dyn, a);
    return ok ? nullptr : "the launch of the float node failed";
}

}  // namespace q4g
