// q4g_mtp.cuh: the kernel of the norm node of the draft module (q4g_mtp_nodes.h says what it computes). Kernel
// file: see q4g_rt.h.
#pragma once

#include "q4g_mtp_nodes.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"

// Grid: one block per vector. Block: a multiple of 32 threads; warp 0 makes r, every thread writes the elements
// i, i + blockDim.x, .. of the vector.
__device__ __forceinline__ void q4g_mtp_norm_node(const q4g_mtp_norm_args &a, int block) {
    Q4G_SHARED(float, r_shared, 1);
    const int tid = threadIdx.x, lane = tid & 31;
    const float *x = a.x + (size_t)block * a.n;
    float *out = a.out + (size_t)block * a.n;
    if (tid < 32) {
        float sum = 0.f;
        for (int j = lane; j < a.n; j += 32) sum = fmaf(x[j], x[j], sum);
        for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) r_shared[0] = 1.f / sqrtf(sum / (float)a.n + a.eps);
    }
    __syncthreads();
    const float r = r_shared[0];
    for (int j = tid; j < a.n; j += (int)blockDim.x) out[j] = (x[j] * r) * a.w1p[j];
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_mtp_norm_kernel(q4g_mtp_norm_args a) {
    q4g_mtp_norm_node(a, (int)blockIdx.x);
}
