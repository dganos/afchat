// q4g_planes.cuh: activations to digit planes, as device functions that the nodes share (q4g_prep.cuh holds the
// kernels). q4g_host.h defines amax, the empty vector, xi, sx and the layout of the planes; twin_quantize and
// twin_planes (q4g_twin.h) are the scalar twins. Kernel file: see q4g_rt.h.
//
// Shared memory in a node body: a thread may read what another thread wrote (shared or device memory) only
// after a __syncthreads() that follows the write, and may overwrite it only after a __syncthreads() that
// follows the last read. The functions here keep this rule for their own arrays, so a node body may call them
// more than once.
#pragma once

#include "q4g_host.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"

__device__ __forceinline__ unsigned int q4g_larger(unsigned int a, unsigned int b) { return a > b ? a : b; }

// The bit pattern of |v|: the integer whose maximum over a vector is the bit pattern of amax.
__device__ __forceinline__ unsigned int q4g_magnitude(float v) { return __float_as_uint(v) & 0x7fffffffu; }

// The maximum of `value` over all threads of the block. Every thread of the block calls it.
__device__ __forceinline__ unsigned int q4g_block_max(unsigned int value) {
    Q4G_SHARED(unsigned int, warp_max, 32);
    for (int o = 16; o > 0; o >>= 1) value = q4g_larger(value, __shfl_xor_sync(0xffffffffu, value, o));
    __syncthreads();   // no thread still reads the values of an earlier call
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = value;
    __syncthreads();
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) value = q4g_larger(value, warp_max[w]);
    return value;
}

// The words of the planes of one vector x[0 .. n - 1]: thread i of the block writes the words i,
// i + blockDim.x, .. of every plane. digit_bits: 4 (PLANES_S4) or 8 (PLANES_S8).
__device__ __forceinline__ void q4g_write_digits(const float *x, int n, int digit_bits, bool empty, float inv,
                                                 uint32_t *planes) {
    const int digits = 32 / digit_bits;   // digits per word, and digits (planes) per value
    const int n_words = n / digits;
    const unsigned int bias = digit_bits == 4 ? 0x88888888u : 0x80808080u;
    const unsigned int digit_mask = (1u << digit_bits) - 1u;
    const int step = (int)blockDim.x;
    for (int w0 = (int)threadIdx.x; w0 < n_words; w0 += 2 * step) {   // two words of the thread: loads first
        float value[2][8];
        for (int k = 0; k < 2; ++k) {
            const int w = w0 + k * step;
            if (w < n_words)
                for (int e = 0; e < digits; ++e) value[k][e] = x[digits * w + e];
        }
        for (int k = 0; k < 2; ++k) {
            const int w = w0 + k * step;
            if (w >= n_words) break;
            unsigned int word[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};   // word[p]: word w of plane p
            for (int e = 0; e < digits; ++e) {
                const int xi = empty ? 0 : __float2int_rn(value[k][e] * inv);
                const unsigned int u = ((unsigned int)xi + bias) ^ bias;
                for (int p = 0; p < digits; ++p) word[p] |= ((u >> (digit_bits * p)) & digit_mask) << (digit_bits * e);
            }
            for (int p = 0; p < digits; ++p) planes[(size_t)p * n_words + w] = word[p];
        }
    }
}

// The scale and the planes of vector `vector` of `out`, from its n values x and from `top`, the maximum of
// q4g_magnitude over them (the bit pattern of amax). Every thread of the block calls it, after a
// __syncthreads() that follows the last write to x.
__device__ __forceinline__ void q4g_write_planes(const float *x, int n, unsigned int top, const q4g_planes_out &out,
                                                 int vector) {
    const float amax = __uint_as_float(top);
    const bool finite = top != 0u && top < 0x7f800000u;
    const float inv = finite ? q4g::XI_SCALE / amax : 0.f;
    const bool empty = !finite || __float_as_uint(inv) >= 0x7f800000u;
    if (threadIdx.x == 0) out.sx[vector] = empty ? 0.f : amax / q4g::XI_SCALE;
    if (out.s4 != nullptr) q4g_write_digits(x, n, 4, empty, inv, out.s4 + (size_t)vector * n);
    if (out.s8 != nullptr) q4g_write_digits(x, n, 8, empty, inv, out.s8 + (size_t)vector * n);
}

// A prep node ends with this: `top` is the maximum of q4g_magnitude over the values that the calling thread
// wrote to x. Does nothing when the node writes no planes.
__device__ __forceinline__ void q4g_finish_planes(const float *x, int n, unsigned int top, const q4g_planes_out &out,
                                                  int vector) {
    if (out.sx == nullptr) return;
    q4g_write_planes(x, n, q4g_block_max(top), out, vector);
}

// The exclusive prefix sum of v over the threads of the block in thread order (integers: exact); *total (when
// not null) gets the sum over all threads. sums: shared memory of 33 ints. All threads of the block call it.
__device__ __forceinline__ int q4g_block_prefix(int v, int *sums, int *total = nullptr) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_warps = blockDim.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_sync(0xffffffffu, x, lane >= o ? lane - o : lane);
        if (lane >= o) x += y;
    }
    if (lane == 31) sums[warp] = x;
    __syncthreads();
    if (tid == 0) {
        int running = 0;
        for (int w = 0; w < n_warps; ++w) {
            const int part = sums[w];
            sums[w] = running;
            running += part;
        }
        sums[32] = running;
    }
    __syncthreads();
    const int result = sums[warp] + x - v;
    if (total != nullptr) *total = sums[32];
    __syncthreads();   // sums is used again
    return result;
}
