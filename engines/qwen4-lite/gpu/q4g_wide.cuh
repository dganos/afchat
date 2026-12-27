// q4g_wide.cuh: the kernels of the wide prompt step (q4g_wide_nodes.h): the wide linear node, the group node and
// the copy node. Kernel file: see q4g_rt.h. Compiled in q4g_wide_kernels.cu, a translation unit apart from
// q4g_host.cu (why: see there).
#pragma once

#include "q4g_linear_multi.cuh"
#include "q4g_nodes.h"
#include "q4g_rt.h"
#include "q4g_wide_nodes.h"

// ---- the wide linear node --------------------------------------------------------------------------------------
//
// q4g_linear_multi_node with one change: a block of a tiled part without a list is block (mb, pass) of the part,
// local block = mb * passes + pass, and works on matrix block mb with the vectors 8 pass .. 8 pass + 7 (its part
// in shared memory has in, sx and y moved to vector 8 pass and n_vec the vectors of the pass). The work of a
// block is then the work of the block mb of q4g_linear_multi_kernel on those vectors: the same functions.
template <int Ahead>
__device__ __forceinline__ void q4g_linear_wide_node(const q4g_lin_args &a, int block) {
    Q4G_SHARED(float, partial, q4g::MAX_BLOCK_WARPS * q4g::MAX_VEC * 16);
    Q4G_DYN_SHARED(uint4, stage);
    Q4G_SHARED(q4g_lin_part, block_part, 1);
    Q4G_SHARED(int, block_local, 1);
    if (threadIdx.x == 0) {
        int which = 0;
        for (int k = 1; k < q4g::LIN_MAX_PARTS; ++k)
            if (k < a.n_parts && block >= a.part[k].first_block) which = k;
        q4g_lin_part p = a.part[which];
        int local = block - p.first_block;
        if (p.kind != q4g::LIN_F16 && p.list == nullptr) {
            const int passes = (p.n_vec + q4g::MAX_VEC - 1) / q4g::MAX_VEC, mb = local / passes, pass = local - mb * passes;
            p.in = (const uint32_t *)p.in + (size_t)pass * q4g::MAX_VEC * p.cols;
            p.sx += pass * q4g::MAX_VEC;
            p.y += (size_t)pass * q4g::MAX_VEC * p.rows;
            p.n_vec = p.n_vec - pass * q4g::MAX_VEC < q4g::MAX_VEC ? p.n_vec - pass * q4g::MAX_VEC : q4g::MAX_VEC;
            local = mb;
        }
        *block_part = p;
        *block_local = local;
    }
    __syncthreads();
    const q4g_lin_part &p = *block_part;
    const int local = *block_local;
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

// The launch bounds of q4g_linear_multi_kernel.
template <int Ahead>
__global__ void __launch_bounds__(q4g::MAX_BLOCK_WARPS * 32, q4g::lin_min_blocks(Ahead)) q4g_linear_wide_kernel(q4g_lin_args a) {
    q4g_linear_wide_node<Ahead>(a, (int)blockIdx.x);
}

// ---- the group node ----------------------------------------------------------------------------------------------
//
// Thread e counts the vectors of expert e (a pass over sel in shared memory: every lane reads the same word, a
// broadcast), the number of its entries goes through an inclusive scan over the threads (Hillis and Steele, two
// arrays), then thread e writes its entries with a second pass over sel. No atomic operation: the list is the
// same at every run.
__device__ __forceinline__ void q4g_group_node(const q4g_group_args &a) {
    Q4G_SHARED(int16_t, sel, q4g::WIDE_MAX_POS * q4g::TOP_K);   // expert numbers: 16 bits, so 2,048 positions fit the 48 KB
    Q4G_SHARED(int32_t, scan, 2 * q4g::MAX_EXPERTS);
    const int tid = (int)threadIdx.x, n_threads = (int)blockDim.x, n_vec = a.n_pos * q4g::TOP_K;
    for (int i = tid; i < n_vec; i += n_threads) sel[i] = (int16_t)a.sel[i];
    __syncthreads();
    const bool mine = tid < a.experts;
    int count = 0;
    if (mine)
        for (int v = 0; v < n_vec; ++v) count += sel[v] == tid ? 1 : 0;
    const int ev = a.gemm == 2 ? q4g::FREAD_ENTRY_VEC : a.gemm != 0 ? q4g::GEMM_ENTRY_VEC : q4g::MAX_VEC;
    const int ei = a.gemm == 2 ? q4g::FREAD_ENTRY_INTS : a.gemm != 0 ? q4g::GEMM_ENTRY_INTS : q4g::LIST_ENTRY_INTS;
    const int entries = (count + ev - 1) / ev;
    int32_t *now = scan, *next = scan + q4g::MAX_EXPERTS;
    now[tid] = entries;
    __syncthreads();
    for (int step = 1; step < n_threads; step <<= 1) {
        int v = now[tid];
        if (tid >= step) v += now[tid - step];
        next[tid] = v;
        __syncthreads();
        int32_t *t = now;
        now = next;
        next = t;
    }
    const int first = now[tid] - entries;
    if (tid == 0) a.list[0] = now[n_threads - 1];
    if (mine && count > 0) {
        int k = 0;
        for (int v = 0; v < n_vec; ++v) {
            if (sel[v] != tid) continue;
            int32_t *e = a.list + 1 + (size_t)(first + k / ev) * ei;
            const int slot = k % ev;
            if (slot == 0) {
                e[0] = tid;
                e[1] = count - k < ev ? count - k : ev;
            }
            e[2 + slot] = v;
            ++k;
        }
    }
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_group_kernel(q4g_group_args a) { q4g_group_node(a); }

// ---- the copy node -----------------------------------------------------------------------------------------------

__device__ __forceinline__ void q4g_copy_node(const q4g_copy_args &a, int block) {
    const long long i = (long long)block * blockDim.x + threadIdx.x;
    if (i < a.count) a.dst[i] = a.src[i];
}

__global__ void __launch_bounds__(q4g::NODE_MAX_THREADS) q4g_copy_kernel(q4g_copy_args a) { q4g_copy_node(a, (int)blockIdx.x); }
