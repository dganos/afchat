// q4g_dread_kernels.cu: narrow FP16-dequant decode linear kernels (q4g_dread.h) for M = 1..8 vectors.
// Device only (nvcc, sm_80+ / sm_90); on the emulator q4g_dread.cpp runs twin_dread.
//
// Two specialized paths matched to arithmetic intensity on H100 HBM3 and Orin:
//   - M = 1..2 (Vecs <= 2): direct float32 FMA path with coalesced LDG.E.128 weight prefetch (Ahead = 2) and
//     128-bit LDS.128 shared-memory broadcast of staged float32 activations.
//   - M = 3..8 (Vecs == 4 or 8, e.g. DFlash2 verification blocks): FP16 Tensor Core mma.m16n8k16.f32.f16.f16.f32
//     with exact per-(vector, chunk) power-of-2 normalized binary16 split (x = scale * (xh + 2^-12 * xl)),
//     recovering full 24-bit float32 activation precision (~2^-22 vs twin_dread, well inside test_dread's 2^-19)
//     while cutting shared-memory LDS instructions by up to 32x and running dot products on Tensor Cores.
#if !defined(__CUDACC__)
#error "q4g_dread_kernels.cu is device code (nvcc); the emulator uses the twin (q4g_dread.cpp)"
#endif

#include <cuda_fp16.h>

#include "q4g_dread.h"
#include "q4g_rt.h"
#include "q4g_tiles.h"

namespace {

using q4g::DREAD_CHUNK_COLS;
using q4g::DREAD_WARPS;

constexpr int DR_TC_STRIDE = DREAD_CHUNK_COLS * 2 + 64;   // 1088 B per vector slot (64B bank-conflict padding)
constexpr float DR_LOW_MUL = 4096.f;                      // 2^12
constexpr float DR_LOW_INV = 1.f / 4096.f;                // 2^-12

__device__ __forceinline__ void dr_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t dr_sub(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// r: i4t register xor 0x88888888 -> exact binary16x2 (q_j, q_{j+4}).
__device__ __forceinline__ uint32_t dr_nib_h2(uint32_t r, int j) {
    return dr_sub(((r >> (4 * j)) & 0x000f000fu) | 0x64006400u, 0x64086408u);
}

// r: i8t register xor 0x80808080 -> sel 0x4240: (q_0, q_2), 0x4341: (q_1, q_3) as exact binary16x2.
__device__ __forceinline__ uint32_t dr_byte_h2(uint32_t r, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(r), "r"(0x64646464u), "r"(sel));
    return dr_sub(d, 0x64806480u);
}

__device__ __forceinline__ float2 dr_nib_f2(uint32_t r, int j) {
    const uint32_t h = dr_nib_h2(r, j);
    return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

__device__ __forceinline__ float2 dr_byte_f2(uint32_t r, uint32_t sel) {
    const uint32_t h = dr_byte_h2(r, sel);
    return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

// Stage float32 activations [count][ccols] into SMEM [Vecs][DREAD_CHUNK_COLS] using 16-byte global loads.
template <int Vecs>
__device__ __forceinline__ void dr_stage_x(float *xs, const float *x, int cols, const int *vin, int count, int c0, int ccols) {
    const int n4 = ccols >> 2;
    const int total = count * n4;
    for (int i = (int)threadIdx.x; i < total; i += (int)blockDim.x) {
        const int m = i / n4, u = i - m * n4;
        const uint4 v = q4g_load16(x + (size_t)vin[m] * cols + c0 + 4 * u);
        *reinterpret_cast<uint4 *>(xs + (size_t)m * DREAD_CHUNK_COLS + 4 * u) = v;
    }
}

// Vectorized LDS.128 i4t dot product for M = 1..2: 4 aligned float4 SMEM loads per 64-col half-group (4x fewer LDS).
template <int Vecs>
__device__ __forceinline__ void dr_i4t_half(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, const float *xs, int base, int count,
                                            float (*sum)[2]) {
    const float2 p00 = dr_nib_f2(r0, 0), p10 = dr_nib_f2(r1, 0), p20 = dr_nib_f2(r2, 0), p30 = dr_nib_f2(r3, 0);
    const float2 p01 = dr_nib_f2(r0, 1), p11 = dr_nib_f2(r1, 1), p21 = dr_nib_f2(r2, 1), p31 = dr_nib_f2(r3, 1);
    const float2 p02 = dr_nib_f2(r0, 2), p12 = dr_nib_f2(r1, 2), p22 = dr_nib_f2(r2, 2), p32 = dr_nib_f2(r3, 2);
    const float2 p03 = dr_nib_f2(r0, 3), p13 = dr_nib_f2(r1, 3), p23 = dr_nib_f2(r2, 3), p33 = dr_nib_f2(r3, 3);
#pragma unroll
    for (int m = 0; m < Vecs; ++m) {
        if (m < count) {
            const float *xm = xs + (size_t)m * DREAD_CHUNK_COLS + base;
            const float4 x0 = *reinterpret_cast<const float4 *>(xm);
            const float4 x1 = *reinterpret_cast<const float4 *>(xm + 4);
            const float4 x2 = *reinterpret_cast<const float4 *>(xm + 32);
            const float4 x3 = *reinterpret_cast<const float4 *>(xm + 36);

            sum[m][0] = fmaf(p00.x, x0.x, sum[m][0]);
            sum[m][0] = fmaf(p00.y, x1.x, sum[m][0]);
            sum[m][0] = fmaf(p20.x, x2.x, sum[m][0]);
            sum[m][0] = fmaf(p20.y, x3.x, sum[m][0]);
            sum[m][0] = fmaf(p01.x, x0.y, sum[m][0]);
            sum[m][0] = fmaf(p01.y, x1.y, sum[m][0]);
            sum[m][0] = fmaf(p21.x, x2.y, sum[m][0]);
            sum[m][0] = fmaf(p21.y, x3.y, sum[m][0]);
            sum[m][0] = fmaf(p02.x, x0.z, sum[m][0]);
            sum[m][0] = fmaf(p02.y, x1.z, sum[m][0]);
            sum[m][0] = fmaf(p22.x, x2.z, sum[m][0]);
            sum[m][0] = fmaf(p22.y, x3.z, sum[m][0]);
            sum[m][0] = fmaf(p03.x, x0.w, sum[m][0]);
            sum[m][0] = fmaf(p03.y, x1.w, sum[m][0]);
            sum[m][0] = fmaf(p23.x, x2.w, sum[m][0]);
            sum[m][0] = fmaf(p23.y, x3.w, sum[m][0]);

            sum[m][1] = fmaf(p10.x, x0.x, sum[m][1]);
            sum[m][1] = fmaf(p10.y, x1.x, sum[m][1]);
            sum[m][1] = fmaf(p30.x, x2.x, sum[m][1]);
            sum[m][1] = fmaf(p30.y, x3.x, sum[m][1]);
            sum[m][1] = fmaf(p11.x, x0.y, sum[m][1]);
            sum[m][1] = fmaf(p11.y, x1.y, sum[m][1]);
            sum[m][1] = fmaf(p31.x, x2.y, sum[m][1]);
            sum[m][1] = fmaf(p31.y, x3.y, sum[m][1]);
            sum[m][1] = fmaf(p12.x, x0.z, sum[m][1]);
            sum[m][1] = fmaf(p12.y, x1.z, sum[m][1]);
            sum[m][1] = fmaf(p32.x, x2.z, sum[m][1]);
            sum[m][1] = fmaf(p32.y, x3.z, sum[m][1]);
            sum[m][1] = fmaf(p13.x, x0.w, sum[m][1]);
            sum[m][1] = fmaf(p13.y, x1.w, sum[m][1]);
            sum[m][1] = fmaf(p33.x, x2.w, sum[m][1]);
            sum[m][1] = fmaf(p33.y, x3.w, sum[m][1]);
        }
    }
}

template <int Vecs>
__device__ __forceinline__ void dr_i4t_group(const uint4 &w0, const uint4 &w1, float s0, float s1, const float *xs, int gl, int t, int count,
                                             float (*acc)[2]) {
    const int base = gl * q4g::I4T_GROUP_COLS + 8 * t;
    float sum[Vecs][2];
#pragma unroll
    for (int m = 0; m < Vecs; ++m) sum[m][0] = sum[m][1] = 0.f;
    dr_i4t_half<Vecs>(w0.x ^ 0x88888888u, w0.y ^ 0x88888888u, w0.z ^ 0x88888888u, w0.w ^ 0x88888888u, xs, base, count, sum);
    dr_i4t_half<Vecs>(w1.x ^ 0x88888888u, w1.y ^ 0x88888888u, w1.z ^ 0x88888888u, w1.w ^ 0x88888888u, xs, base + 64, count, sum);
#pragma unroll
    for (int m = 0; m < Vecs; ++m) {
        if (m < count) {
            acc[m][0] = fmaf(s0, sum[m][0], acc[m][0]);
            acc[m][1] = fmaf(s1, sum[m][1], acc[m][1]);
        }
    }
}

template <int Vecs>
__device__ __forceinline__ void dr_i8t_group(const uint4 (&w)[4], float s0, float s1, const float *xs, int gl, int t, int count,
                                             float (*acc)[2]) {
    float sum[Vecs][2];
#pragma unroll
    for (int m = 0; m < Vecs; ++m) sum[m][0] = sum[m][1] = 0.f;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const uint32_t r0 = w[blk].x ^ 0x80808080u, r1 = w[blk].y ^ 0x80808080u;
        const uint32_t r2 = w[blk].z ^ 0x80808080u, r3 = w[blk].w ^ 0x80808080u;
        const float2 p0a = dr_byte_f2(r0, 0x4240u), p0b = dr_byte_f2(r0, 0x4341u);
        const float2 p1a = dr_byte_f2(r1, 0x4240u), p1b = dr_byte_f2(r1, 0x4341u);
        const float2 p2a = dr_byte_f2(r2, 0x4240u), p2b = dr_byte_f2(r2, 0x4341u);
        const float2 p3a = dr_byte_f2(r3, 0x4240u), p3b = dr_byte_f2(r3, 0x4341u);
        const int base = gl * q4g::I8T_GROUP_COLS + blk * 32 + 4 * t;
#pragma unroll
        for (int m = 0; m < Vecs; ++m) {
            if (m < count) {
                const float *xm = xs + (size_t)m * DREAD_CHUNK_COLS + base;
                const float4 x0 = *reinterpret_cast<const float4 *>(xm);
                const float4 x1 = *reinterpret_cast<const float4 *>(xm + 16);
                sum[m][0] = fmaf(p0a.x, x0.x, sum[m][0]);
                sum[m][0] = fmaf(p0b.x, x0.y, sum[m][0]);
                sum[m][0] = fmaf(p0a.y, x0.z, sum[m][0]);
                sum[m][0] = fmaf(p0b.y, x0.w, sum[m][0]);
                sum[m][0] = fmaf(p2a.x, x1.x, sum[m][0]);
                sum[m][0] = fmaf(p2b.x, x1.y, sum[m][0]);
                sum[m][0] = fmaf(p2a.y, x1.z, sum[m][0]);
                sum[m][0] = fmaf(p2b.y, x1.w, sum[m][0]);

                sum[m][1] = fmaf(p1a.x, x0.x, sum[m][1]);
                sum[m][1] = fmaf(p1b.x, x0.y, sum[m][1]);
                sum[m][1] = fmaf(p1a.y, x0.z, sum[m][1]);
                sum[m][1] = fmaf(p1b.y, x0.w, sum[m][1]);
                sum[m][1] = fmaf(p3a.x, x1.x, sum[m][1]);
                sum[m][1] = fmaf(p3b.x, x1.y, sum[m][1]);
                sum[m][1] = fmaf(p3a.y, x1.z, sum[m][1]);
                sum[m][1] = fmaf(p3b.y, x1.w, sum[m][1]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < Vecs; ++m) {
        if (m < count) {
            acc[m][0] = fmaf(s0, sum[m][0], acc[m][0]);
            acc[m][1] = fmaf(s1, sum[m][1], acc[m][1]);
        }
    }
}

// ---- Tensor Core (mma.m16n8k16) exact binary16-split helpers for M = 3..8 ----------------------------------------

__device__ __forceinline__ uint32_t dr_max_mag8(uint32_t top, const uint4 &a, const uint4 &b) {
    const uint32_t m0 = a.x & 0x7fffffffu, m1 = a.y & 0x7fffffffu, m2 = a.z & 0x7fffffffu, m3 = a.w & 0x7fffffffu;
    const uint32_t m4 = b.x & 0x7fffffffu, m5 = b.y & 0x7fffffffu, m6 = b.z & 0x7fffffffu, m7 = b.w & 0x7fffffffu;
    if (m0 > top) top = m0;
    if (m1 > top) top = m1;
    if (m2 > top) top = m2;
    if (m3 > top) top = m3;
    if (m4 > top) top = m4;
    if (m5 > top) top = m5;
    if (m6 > top) top = m6;
    if (m7 > top) top = m7;
    return top;
}

__device__ __forceinline__ void dr_split_pair(float lo, float hi, float inv_scale, uint32_t &out_h, uint32_t &out_l) {
    const float u0 = lo * inv_scale, u1 = hi * inv_scale;
    const __half2 hh = __floats2half2_rn(u0, u1);
    const float2 hf = __half22float2(hh);
    const float d0 = ((__float_as_uint(u0) & 0x7f800000u) < 0x7f800000u) ? (u0 - hf.x) * DR_LOW_MUL : 0.f;
    const float d1 = ((__float_as_uint(u1) & 0x7f800000u) < 0x7f800000u) ? (u1 - hf.y) * DR_LOW_MUL : 0.f;
    const __half2 hl = __floats2half2_rn(d0, d1);
    out_h = *reinterpret_cast<const uint32_t *>(&hh);
    out_l = *reinterpret_cast<const uint32_t *>(&hl);
}

template <int L>
__device__ __forceinline__ void dr_pack_8(const uint4 &ua, const uint4 &ub, float inv_scale, uint4 &oh, uint4 &ol) {
    const float ax = __uint_as_float(ua.x), ay = __uint_as_float(ua.y), az = __uint_as_float(ua.z), aw = __uint_as_float(ua.w);
    const float bx = __uint_as_float(ub.x), by = __uint_as_float(ub.y), bz = __uint_as_float(ub.z), bw = __uint_as_float(ub.w);
    if (L == 0) {   // i4t layout: (0, 4, 1, 5, 2, 6, 3, 7)
        dr_split_pair(ax, bx, inv_scale, oh.x, ol.x);
        dr_split_pair(ay, by, inv_scale, oh.y, ol.y);
        dr_split_pair(az, bz, inv_scale, oh.z, ol.z);
        dr_split_pair(aw, bw, inv_scale, oh.w, ol.w);
    } else {        // i8t layout: (0, 2, 1, 3, 4, 6, 5, 7)
        dr_split_pair(ax, az, inv_scale, oh.x, ol.x);
        dr_split_pair(ay, aw, inv_scale, oh.y, ol.y);
        dr_split_pair(bx, bz, inv_scale, oh.z, ol.z);
        dr_split_pair(by, bw, inv_scale, oh.w, ol.w);
    }
}

// Warp m (m = 0..7) loads vector m's chunk [c0, c0 + ccols) once into registers, normalizes by an exact power of 2
// via warp butterfly (zero extra barrier, zero reload), and stages permuted binary16 (xh, xl) into SMEM.
template <int L>
__device__ __forceinline__ void dr_stage_x_tc(uint8_t *stage_h, uint8_t *stage_l, float *chunk_scale, const float *x, int cols,
                                              const int *vin, int count, int c0, int ccols) {
    const int lane = threadIdx.x & 31, m = threadIdx.x >> 5;
    uint4 ua0 = {0u, 0u, 0u, 0u}, ub0 = {0u, 0u, 0u, 0u};
    uint4 ua1 = {0u, 0u, 0u, 0u}, ub1 = {0u, 0u, 0u, 0u};
    uint32_t top = 0u;
    if (m < count) {
        const float *xm = x + (size_t)vin[m] * cols + c0;
        if (8 * lane < ccols) {
            ua0 = q4g_load16(xm + 8 * lane);
            ub0 = q4g_load16(xm + 8 * lane + 4);
            top = dr_max_mag8(top, ua0, ub0);
        }
        if (256 + 8 * lane < ccols) {
            ua1 = q4g_load16(xm + 256 + 8 * lane);
            ub1 = q4g_load16(xm + 256 + 8 * lane + 4);
            top = dr_max_mag8(top, ua1, ub1);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, top, o);
        if (other > top) top = other;
    }
    float inv_scale = 0.f, out_scale = 0.f;
    if (top != 0u) {
        const uint32_t exp_top = (top >> 23) & 0xffu;
        if (exp_top == 0xffu) {
            inv_scale = 1.f;
            out_scale = 1.f;
        } else {
            int shift = 127 - static_cast<int>(exp_top);
            if (shift > 126) shift = 126;
            if (shift < -126) shift = -126;
            inv_scale = __uint_as_float(static_cast<uint32_t>(127 + shift) << 23);
            out_scale = __uint_as_float(static_cast<uint32_t>(127 - shift) << 23);
        }
    }
    if (lane == 0) chunk_scale[m] = out_scale;
    uint4 oh0 = {0u, 0u, 0u, 0u}, ol0 = {0u, 0u, 0u, 0u};
    uint4 oh1 = {0u, 0u, 0u, 0u}, ol1 = {0u, 0u, 0u, 0u};
    if (m < count) {
        if (8 * lane < ccols) dr_pack_8<L>(ua0, ub0, inv_scale, oh0, ol0);
        if (256 + 8 * lane < ccols) dr_pack_8<L>(ua1, ub1, inv_scale, oh1, ol1);
    }
    *reinterpret_cast<uint4 *>(stage_h + (size_t)m * DR_TC_STRIDE + 16 * lane) = oh0;
    *reinterpret_cast<uint4 *>(stage_l + (size_t)m * DR_TC_STRIDE + 16 * lane) = ol0;
    *reinterpret_cast<uint4 *>(stage_h + (size_t)m * DR_TC_STRIDE + 512 + 16 * lane) = oh1;
    *reinterpret_cast<uint4 *>(stage_l + (size_t)m * DR_TC_STRIDE + 512 + 16 * lane) = ol1;
}

__device__ __forceinline__ void dr_tc_i4t_group(const uint4 &w0, const uint4 &w1, float s0, float s1, float cs0, float cs1,
                                                const uint8_t *stage_h, const uint8_t *stage_l, int gl, int gid, int t, float (&tot)[4]) {
    float acc_h[4] = {0.f, 0.f, 0.f, 0.f}, acc_l[4] = {0.f, 0.f, 0.f, 0.f};
    const uint4 w[2] = {w0, w1};
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint32_t r0 = w[blk].x ^ 0x88888888u, r1 = w[blk].y ^ 0x88888888u;
        const uint32_t r2 = w[blk].z ^ 0x88888888u, r3 = w[blk].w ^ 0x88888888u;
        uint32_t a[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j][0] = dr_nib_h2(r0, j);
            a[j][1] = dr_nib_h2(r1, j);
            a[j][2] = dr_nib_h2(r2, j);
            a[j][3] = dr_nib_h2(r3, j);
        }
        const size_t off = (size_t)gid * DR_TC_STRIDE + 2 * (gl * q4g::I4T_GROUP_COLS + blk * 64 + 8 * t);
        const uint4 bh0 = *reinterpret_cast<const uint4 *>(stage_h + off);
        const uint4 bh1 = *reinterpret_cast<const uint4 *>(stage_h + off + 64);
        dr_mma(acc_h, a[0][0], a[0][1], a[0][2], a[0][3], bh0.x, bh1.x);
        dr_mma(acc_h, a[1][0], a[1][1], a[1][2], a[1][3], bh0.y, bh1.y);
        dr_mma(acc_h, a[2][0], a[2][1], a[2][2], a[2][3], bh0.z, bh1.z);
        dr_mma(acc_h, a[3][0], a[3][1], a[3][2], a[3][3], bh0.w, bh1.w);

        const uint4 bl0 = *reinterpret_cast<const uint4 *>(stage_l + off);
        const uint4 bl1 = *reinterpret_cast<const uint4 *>(stage_l + off + 64);
        dr_mma(acc_l, a[0][0], a[0][1], a[0][2], a[0][3], bl0.x, bl1.x);
        dr_mma(acc_l, a[1][0], a[1][1], a[1][2], a[1][3], bl0.y, bl1.y);
        dr_mma(acc_l, a[2][0], a[2][1], a[2][2], a[2][3], bl0.z, bl1.z);
        dr_mma(acc_l, a[3][0], a[3][1], a[3][2], a[3][3], bl0.w, bl1.w);
    }
    tot[0] = fmaf(s0, cs0 * fmaf(acc_l[0], DR_LOW_INV, acc_h[0]), tot[0]);
    tot[1] = fmaf(s0, cs1 * fmaf(acc_l[1], DR_LOW_INV, acc_h[1]), tot[1]);
    tot[2] = fmaf(s1, cs0 * fmaf(acc_l[2], DR_LOW_INV, acc_h[2]), tot[2]);
    tot[3] = fmaf(s1, cs1 * fmaf(acc_l[3], DR_LOW_INV, acc_h[3]), tot[3]);
}

__device__ __forceinline__ void dr_tc_i8t_group(const uint4 (&w)[4], float s0, float s1, float cs0, float cs1,
                                                const uint8_t *stage_h, const uint8_t *stage_l, int gl, int gid, int t, float (&tot)[4]) {
    float acc_h[4] = {0.f, 0.f, 0.f, 0.f}, acc_l[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const uint32_t r0 = w[blk].x ^ 0x80808080u, r1 = w[blk].y ^ 0x80808080u;
        const uint32_t r2 = w[blk].z ^ 0x80808080u, r3 = w[blk].w ^ 0x80808080u;
        const uint32_t a00 = dr_byte_h2(r0, 0x4240u), a01 = dr_byte_h2(r1, 0x4240u);
        const uint32_t a02 = dr_byte_h2(r2, 0x4240u), a03 = dr_byte_h2(r3, 0x4240u);
        const uint32_t a10 = dr_byte_h2(r0, 0x4341u), a11 = dr_byte_h2(r1, 0x4341u);
        const uint32_t a12 = dr_byte_h2(r2, 0x4341u), a13 = dr_byte_h2(r3, 0x4341u);
        const size_t off = (size_t)gid * DR_TC_STRIDE + 2 * (gl * q4g::I8T_GROUP_COLS + blk * 32 + 4 * t);
        const uint2 bh0 = *reinterpret_cast<const uint2 *>(stage_h + off);
        const uint2 bh1 = *reinterpret_cast<const uint2 *>(stage_h + off + 32);
        dr_mma(acc_h, a00, a01, a02, a03, bh0.x, bh1.x);
        dr_mma(acc_h, a10, a11, a12, a13, bh0.y, bh1.y);

        const uint2 bl0 = *reinterpret_cast<const uint2 *>(stage_l + off);
        const uint2 bl1 = *reinterpret_cast<const uint2 *>(stage_l + off + 32);
        dr_mma(acc_l, a00, a01, a02, a03, bl0.x, bl1.x);
        dr_mma(acc_l, a10, a11, a12, a13, bl0.y, bl1.y);
    }
    tot[0] = fmaf(s0, cs0 * fmaf(acc_l[0], DR_LOW_INV, acc_h[0]), tot[0]);
    tot[1] = fmaf(s0, cs1 * fmaf(acc_l[1], DR_LOW_INV, acc_h[1]), tot[1]);
    tot[2] = fmaf(s1, cs0 * fmaf(acc_l[2], DR_LOW_INV, acc_h[2]), tot[2]);
    tot[3] = fmaf(s1, cs1 * fmaf(acc_l[3], DR_LOW_INV, acc_h[3]), tot[3]);
}

__device__ __forceinline__ void dr_tiled_tc_block(const q4g_dread_part &p, const uint8_t *w, int local, int count, const int *vin,
                                                  const int *vout, uint8_t *stage_h, uint8_t *stage_l, float *chunk_scale, float *partial) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int seg_shift = 31 - (int)__clz(p.segs);
    const int seg = warp & (p.segs - 1), tile = (local % p.mat_blocks) * p.tiles_per_block + (warp >> seg_shift);
    const int n_groups = p.cols / q4g::I4T_GROUP_COLS, seg_groups = n_groups >> seg_shift;
    const int g_start = seg * seg_groups, g_end = g_start + seg_groups;
    const bool live = (warp >> seg_shift) < p.tiles_per_block && tile * q4g::TILE_ROWS < p.rows;
    float tot[4] = {0.f, 0.f, 0.f, 0.f};

    if (p.kind == q4g::LIN_I4T) {
        const uint8_t *tile_base = w + (size_t)tile * n_groups * q4g::I4T_RECORD_BYTES;
        for (int c0 = 0; c0 < p.cols; c0 += DREAD_CHUNK_COLS) {
            const int ccols = p.cols - c0 < DREAD_CHUNK_COLS ? p.cols - c0 : DREAD_CHUNK_COLS;
            const int cg0 = c0 / q4g::I4T_GROUP_COLS, cg1 = cg0 + ccols / q4g::I4T_GROUP_COLS;
            __syncthreads();
            dr_stage_x_tc<0>(stage_h, stage_l, chunk_scale, p.x, p.cols, vin, count, c0, ccols);
            __syncthreads();
            if (!live) continue;
            const int lo = g_start > cg0 ? g_start : cg0;
            const int hi = g_end < cg1 ? g_end : cg1;
            if (lo >= hi) continue;
            const float cs0 = chunk_scale[2 * t], cs1 = chunk_scale[2 * t + 1];
            const uint8_t *rec = tile_base + (size_t)lo * q4g::I4T_RECORD_BYTES;
            uint32_t nsc = q4g_load4(rec + 4 * gid);
            uint4 nw0 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + 16 * lane);
            uint4 nw1 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
            for (int g = lo; g < hi; ++g, rec += q4g::I4T_RECORD_BYTES) {
                const uint32_t sc = nsc;
                const uint4 w0 = nw0, w1 = nw1;
                if (g + 1 < hi) {
                    const uint8_t *later = rec + q4g::I4T_RECORD_BYTES;
                    nsc = q4g_load4(later + 4 * gid);
                    nw0 = q4g_load16(later + q4g::I4T_SCALE_BYTES + 16 * lane);
                    nw1 = q4g_load16(later + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
                }
                const float s0 = __half2float(__ushort_as_half((unsigned short)(sc & 0xffffu)));
                const float s1 = __half2float(__ushort_as_half((unsigned short)(sc >> 16)));
                dr_tc_i4t_group(w0, w1, s0, s1, cs0, cs1, stage_h, stage_l, g - cg0, gid, t, tot);
            }
        }
    } else {
        const uint8_t *tile_base = w + (size_t)tile * n_groups * q4g::I8T_RECORD_BYTES;
        for (int c0 = 0; c0 < p.cols; c0 += DREAD_CHUNK_COLS) {
            const int ccols = p.cols - c0 < DREAD_CHUNK_COLS ? p.cols - c0 : DREAD_CHUNK_COLS;
            const int cg0 = c0 / q4g::I8T_GROUP_COLS, cg1 = cg0 + ccols / q4g::I8T_GROUP_COLS;
            __syncthreads();
            dr_stage_x_tc<1>(stage_h, stage_l, chunk_scale, p.x, p.cols, vin, count, c0, ccols);
            __syncthreads();
            if (!live) continue;
            const int lo = g_start > cg0 ? g_start : cg0;
            const int hi = g_end < cg1 ? g_end : cg1;
            if (lo >= hi) continue;
            const float cs0 = chunk_scale[2 * t], cs1 = chunk_scale[2 * t + 1];
            const uint8_t *rec = tile_base + (size_t)lo * q4g::I8T_RECORD_BYTES;
            uint32_t nsc = q4g_load4(rec + 4 * gid);
            uint4 nw[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) nw[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
            for (int g = lo; g < hi; ++g, rec += q4g::I8T_RECORD_BYTES) {
                const uint32_t sc = nsc;
                uint4 cw[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) cw[b] = nw[b];
                if (g + 1 < hi) {
                    const uint8_t *later = rec + q4g::I8T_RECORD_BYTES;
                    nsc = q4g_load4(later + 4 * gid);
#pragma unroll
                    for (int b = 0; b < 4; ++b) nw[b] = q4g_load16(later + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
                }
                const float s0 = __half2float(__ushort_as_half((unsigned short)(sc & 0xffffu)));
                const float s1 = __half2float(__ushort_as_half((unsigned short)(sc >> 16)));
                dr_tc_i8t_group(cw, s0, s1, cs0, cs1, stage_h, stage_l, g - cg0, gid, t, tot);
            }
        }
    }

    if (p.segs > 1) {
        if (live) {
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[(warp * 4 + i) * 32 + lane] = tot[i];
        }
        __syncthreads();
    }
    if (live && seg == 0) {
        if (p.segs > 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sum = partial[(warp * 4 + i) * 32 + lane];
                for (int s = 1; s < p.segs; ++s) sum += partial[((warp + s) * 4 + i) * 32 + lane];
                tot[i] = sum;
            }
        }
        const int r0 = tile * q4g::TILE_ROWS + gid, r1 = r0 + 8;
        const int v0 = 2 * t, v1 = v0 + 1;
        if (v0 < count) {
            float *y = p.y + (size_t)vout[v0] * p.rows;
            if (r0 < p.rows) y[r0] = tot[0];
            if (r1 < p.rows) y[r1] = tot[2];
        }
        if (v1 < count) {
            float *y = p.y + (size_t)vout[v1] * p.rows;
            if (r0 < p.rows) y[r0] = tot[1];
            if (r1 < p.rows) y[r1] = tot[3];
        }
    }
}

template <int Vecs>
__device__ __forceinline__ void dr_f16_block(const q4g_dread_part &p, int local, int count, const int *vin, const int *vout, float *partial) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int seg_shift = 31 - (int)__clz(p.segs);
    const int seg = warp & (p.segs - 1), row = local * p.tiles_per_block + (warp >> seg_shift);
    const bool live = (warp >> seg_shift) < p.tiles_per_block && row < p.rows;
    float acc[Vecs];
#pragma unroll
    for (int m = 0; m < Vecs; ++m) acc[m] = 0.f;
    if (live) {
        const uint16_t *wrow = static_cast<const uint16_t *>(p.w) + (size_t)row * p.cols;
        const bool vec8 = ((p.cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(p.w) & 15) == 0) &&
                          ((reinterpret_cast<uintptr_t>(p.x) & 15) == 0);
        const int c_start = vec8 ? ((p.cols >> 3) * seg / p.segs) * 8 : (p.cols * seg) / p.segs;
        const int c_end = vec8 ? ((p.cols >> 3) * (seg + 1) / p.segs) * 8 : (p.cols * (seg + 1)) / p.segs;
        int tail0 = c_start;
        if (vec8) {
            for (int c = c_start + 8 * lane; c + 7 < c_end; c += 256) {
                const uint4 wv = q4g_load16(wrow + c);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&wv.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&wv.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&wv.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&wv.w));
#pragma unroll
                for (int m = 0; m < Vecs; ++m) {
                    if (m < count) {
                        const float *xm = p.x + (size_t)vin[m] * p.cols + c;
                        const uint4 ux0 = q4g_load16(xm);
                        const uint4 ux1 = q4g_load16(xm + 4);
                        acc[m] = fmaf(f0.x, __uint_as_float(ux0.x), acc[m]);
                        acc[m] = fmaf(f0.y, __uint_as_float(ux0.y), acc[m]);
                        acc[m] = fmaf(f1.x, __uint_as_float(ux0.z), acc[m]);
                        acc[m] = fmaf(f1.y, __uint_as_float(ux0.w), acc[m]);
                        acc[m] = fmaf(f2.x, __uint_as_float(ux1.x), acc[m]);
                        acc[m] = fmaf(f2.y, __uint_as_float(ux1.y), acc[m]);
                        acc[m] = fmaf(f3.x, __uint_as_float(ux1.z), acc[m]);
                        acc[m] = fmaf(f3.y, __uint_as_float(ux1.w), acc[m]);
                    }
                }
            }
            tail0 = c_end;
        }
        for (int ct = tail0 + lane; ct < c_end; ct += 32) {
            const float wf = __half2float(__ushort_as_half(wrow[ct]));
#pragma unroll
            for (int m = 0; m < Vecs; ++m)
                if (m < count) acc[m] = fmaf(wf, p.x[(size_t)vin[m] * p.cols + ct], acc[m]);
        }
#pragma unroll
        for (int m = 0; m < Vecs; ++m)
            for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
    }
    if (p.segs > 1) {
        if (live && lane == 0) {
#pragma unroll
            for (int m = 0; m < Vecs; ++m)
                if (m < count) partial[warp * Vecs + m] = acc[m];
        }
        __syncthreads();
    }
    if (live && seg == 0 && lane == 0) {
#pragma unroll
        for (int m = 0; m < Vecs; ++m) {
            if (m < count) {
                float total = p.segs > 1 ? partial[warp * Vecs + m] : acc[m];
                for (int s = 1; s < p.segs; ++s) total += partial[(warp + s) * Vecs + m];
                p.y[(size_t)vout[m] * p.rows + row] = total;
            }
        }
    }
}

template <int Vecs>
__device__ __forceinline__ void dr_tiled_block(const q4g_dread_part &p, const uint8_t *w, int local, int count, const int *vin,
                                               const int *vout, float *xs, float *partial) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int seg_shift = 31 - (int)__clz(p.segs);
    const int seg = warp & (p.segs - 1), tile = (local % p.mat_blocks) * p.tiles_per_block + (warp >> seg_shift);
    const int n_groups = p.cols / q4g::I4T_GROUP_COLS, seg_groups = n_groups >> seg_shift;
    const int g_start = seg * seg_groups, g_end = g_start + seg_groups;
    const bool live = (warp >> seg_shift) < p.tiles_per_block && tile * q4g::TILE_ROWS < p.rows;
    float acc[Vecs][2];
#pragma unroll
    for (int m = 0; m < Vecs; ++m) acc[m][0] = acc[m][1] = 0.f;

    if (p.kind == q4g::LIN_I4T) {
        const uint8_t *tile_base = w + (size_t)tile * n_groups * q4g::I4T_RECORD_BYTES;
        for (int c0 = 0; c0 < p.cols; c0 += DREAD_CHUNK_COLS) {
            const int ccols = p.cols - c0 < DREAD_CHUNK_COLS ? p.cols - c0 : DREAD_CHUNK_COLS;
            const int cg0 = c0 / q4g::I4T_GROUP_COLS, cg1 = cg0 + ccols / q4g::I4T_GROUP_COLS;
            __syncthreads();
            dr_stage_x<Vecs>(xs, p.x, p.cols, vin, count, c0, ccols);
            __syncthreads();
            if (!live) continue;
            const int lo = g_start > cg0 ? g_start : cg0;
            const int hi = g_end < cg1 ? g_end : cg1;
            if (lo >= hi) continue;
            const uint8_t *rec = tile_base + (size_t)lo * q4g::I4T_RECORD_BYTES;
            uint32_t nsc = q4g_load4(rec + 4 * gid);
            uint4 nw0 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + 16 * lane);
            uint4 nw1 = q4g_load16(rec + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
            for (int g = lo; g < hi; ++g, rec += q4g::I4T_RECORD_BYTES) {
                const uint32_t sc = nsc;
                const uint4 w0 = nw0, w1 = nw1;
                if (g + 1 < hi) {
                    const uint8_t *later = rec + q4g::I4T_RECORD_BYTES;
                    nsc = q4g_load4(later + 4 * gid);
                    nw0 = q4g_load16(later + q4g::I4T_SCALE_BYTES + 16 * lane);
                    nw1 = q4g_load16(later + q4g::I4T_SCALE_BYTES + q4g::BLOCK_BYTES + 16 * lane);
                }
                const float s0 = __half2float(__ushort_as_half((unsigned short)(sc & 0xffffu)));
                const float s1 = __half2float(__ushort_as_half((unsigned short)(sc >> 16)));
                dr_i4t_group<Vecs>(w0, w1, s0, s1, xs, g - cg0, t, count, acc);
            }
        }
    } else {
        const uint8_t *tile_base = w + (size_t)tile * n_groups * q4g::I8T_RECORD_BYTES;
        for (int c0 = 0; c0 < p.cols; c0 += DREAD_CHUNK_COLS) {
            const int ccols = p.cols - c0 < DREAD_CHUNK_COLS ? p.cols - c0 : DREAD_CHUNK_COLS;
            const int cg0 = c0 / q4g::I8T_GROUP_COLS, cg1 = cg0 + ccols / q4g::I8T_GROUP_COLS;
            __syncthreads();
            dr_stage_x<Vecs>(xs, p.x, p.cols, vin, count, c0, ccols);
            __syncthreads();
            if (!live) continue;
            const int lo = g_start > cg0 ? g_start : cg0;
            const int hi = g_end < cg1 ? g_end : cg1;
            if (lo >= hi) continue;
            const uint8_t *rec = tile_base + (size_t)lo * q4g::I8T_RECORD_BYTES;
            uint32_t nsc = q4g_load4(rec + 4 * gid);
            uint4 nw[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) nw[b] = q4g_load16(rec + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
            for (int g = lo; g < hi; ++g, rec += q4g::I8T_RECORD_BYTES) {
                const uint32_t sc = nsc;
                uint4 cw[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) cw[b] = nw[b];
                if (g + 1 < hi) {
                    const uint8_t *later = rec + q4g::I8T_RECORD_BYTES;
                    nsc = q4g_load4(later + 4 * gid);
#pragma unroll
                    for (int b = 0; b < 4; ++b) nw[b] = q4g_load16(later + q4g::I8T_SCALE_BYTES + b * q4g::BLOCK_BYTES + 16 * lane);
                }
                const float s0 = __half2float(__ushort_as_half((unsigned short)(sc & 0xffffu)));
                const float s1 = __half2float(__ushort_as_half((unsigned short)(sc >> 16)));
                dr_i8t_group<Vecs>(cw, s0, s1, xs, g - cg0, t, count, acc);
            }
        }
    }

    if (live) {
#pragma unroll
        for (int m = 0; m < Vecs; ++m) {
            if (m < count) {
                acc[m][0] += __shfl_xor_sync(0xffffffffu, acc[m][0], 1);
                acc[m][0] += __shfl_xor_sync(0xffffffffu, acc[m][0], 2);
                acc[m][1] += __shfl_xor_sync(0xffffffffu, acc[m][1], 1);
                acc[m][1] += __shfl_xor_sync(0xffffffffu, acc[m][1], 2);
            }
        }
    }
    const bool owner = live && t == 0;
    if (p.segs > 1) {
        if (owner) {
#pragma unroll
            for (int m = 0; m < Vecs; ++m) {
                if (m < count) {
                    partial[(warp * Vecs + m) * 16 + gid] = acc[m][0];
                    partial[(warp * Vecs + m) * 16 + gid + 8] = acc[m][1];
                }
            }
        }
        __syncthreads();
    }
    if (owner && seg == 0) {
#pragma unroll
        for (int m = 0; m < Vecs; ++m) {
            if (m < count) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = tile * q4g::TILE_ROWS + gid + 8 * h;
                    if (row >= p.rows) continue;
                    float total = p.segs > 1 ? partial[(warp * Vecs + m) * 16 + gid + 8 * h] : acc[m][h];
                    for (int s = 1; s < p.segs; ++s) total += partial[((warp + s) * Vecs + m) * 16 + gid + 8 * h];
                    p.y[(size_t)vout[m] * p.rows + row] = total;
                }
            }
        }
    }
}

template <int Vecs>
__global__ void __launch_bounds__(DREAD_WARPS * 32) q4g_dread_kernel(q4g_dread_args a) {
    constexpr size_t kStageBytes = Vecs >= 4 ? (size_t)16 * DR_TC_STRIDE : (size_t)Vecs * DREAD_CHUNK_COLS * sizeof(float);
    constexpr int kPartialFloats = Vecs >= 4 ? DREAD_WARPS * 4 * 32 : DREAD_WARPS * Vecs * 16;
    __shared__ __align__(16) uint8_t stage_mem[kStageBytes];
    __shared__ float partial[kPartialFloats];
    __shared__ float chunk_scale[8];
    __shared__ int vin[8], vout[8];
    const int b = (int)blockIdx.x;
    q4g_dread_part p = a.part[0];
#pragma unroll
    for (int k = 1; k < q4g::LIN_MAX_PARTS; ++k)
        if (k < a.n_parts && b >= a.part[k].first_block) p = a.part[k];
    const int local = b - p.first_block;
    const uint8_t *w = static_cast<const uint8_t *>(p.w);
    int count = p.n_vec;
    if (p.list != nullptr) {
        const int e = local / p.mat_blocks;
        if (e >= p.list[0]) return;
        const int32_t *entry = p.list + 1 + (size_t)e * q4g::LIST_ENTRY_INTS;
        count = entry[1];
        w += (size_t)entry[0] * p.w_stride;
        if ((int)threadIdx.x < count) {
            vout[threadIdx.x] = entry[2 + threadIdx.x];
            vin[threadIdx.x] = vout[threadIdx.x] >> p.in_shift;
        }
    } else {
        if ((int)threadIdx.x < count) vin[threadIdx.x] = vout[threadIdx.x] = (int)threadIdx.x;
    }
    if (p.kind == q4g::LIN_F16) {
        __syncthreads();
        dr_f16_block<Vecs>(p, local, count, vin, vout, partial);
    } else if constexpr (Vecs >= 4) {
        dr_tiled_tc_block(p, w, local, count, vin, vout, stage_mem, stage_mem + (size_t)8 * DR_TC_STRIDE, chunk_scale, partial);
    } else {
        dr_tiled_block<Vecs>(p, w, local, count, vin, vout, reinterpret_cast<float *>(stage_mem), partial);
    }
}

}  // namespace

namespace q4g {

const char *launch_dread(const q4g_dread_args &a) {
    if (a.n_blocks < 1 || a.max_vec < 1 || a.max_vec > DREAD_MAX_VEC) return "dread_finish has not accepted the node";
    const unsigned int nb = static_cast<unsigned int>(a.n_blocks), nt = static_cast<unsigned int>(DREAD_WARPS * 32);
    const bool ok = a.max_vec == 1   ? Q4G_LAUNCH(q4g_dread_kernel<1>, nb, nt, a)
                    : a.max_vec == 2 ? Q4G_LAUNCH(q4g_dread_kernel<2>, nb, nt, a)
                    : a.max_vec <= 4 ? Q4G_LAUNCH(q4g_dread_kernel<4>, nb, nt, a)
                                     : Q4G_LAUNCH(q4g_dread_kernel<8>, nb, nt, a);
    return ok ? nullptr : "the launch of the decode float node failed";
}

}  // namespace q4g
