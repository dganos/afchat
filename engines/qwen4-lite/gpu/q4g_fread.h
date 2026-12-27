// q4g_fread.h: the FLOAT prompt-reading path ("read path float"): the linear nodes of the wide prompt step
// (q4g_wide.h) as binary16 tensor-core matrix products (mma.m16n8k16, HMMA on sm_87) on the float32 activations,
// with the 4-bit / 8-bit tile weights (q4g_tiles.h) unpacked to binary16 inside the kernel. No digit planes.
//
// This path does NOT give the bits of the steps of 8 (the integer path does): the activations are rounded to
// binary16 (11 significant bits) before the products. STATUS.md "Float read path" gives the measured tolerance
// on the real model. The weights stay exact: q (4 or 8 bits) is exact in binary16, the products q * x are exact in
// the float32 sums of the tensor core, and the scale of a (row, group of 128 columns) multiplies the group's sum
// in float32 (fmaf), as in the integer path.
//
// The arithmetic of y[v][r] (part with rows R, cols K, n_groups = K / 128):
//   xh[c] = binary16(x[vin][c]) (round to nearest even)
//   for g = 0 .. n_groups - 1:  s_g = sum over the 128 columns c of the group of q[r][c] * xh[c]   (tensor core,
//                               float32 sums in an order that the hardware chooses)
//                               y = fmaf(scale[r][g], s_g, y)     (y starts at 0, groups ascending)
// With kways K > 1 (dense parts with few blocks): y_k is that chain over the groups g with g % K == k, and
// y = ((y_0 + y_1) + y_2) + y_3. LIN_F16 parts: q is the binary16 weight and the scale is 1.
// With split 1: xl[c] = binary16(x[vin][c] - xh[c]); for each chunk of 4 groups, the chain takes the groups of
// the chunk with xh, then the same groups with xl (y = fmaf(scale, s_g(xl), y) after the xh terms of the chunk).
// twin_fread computes s_g in double and rounds it to float32: kernel and twin differ by the order of the sums of
// s_g only (test_fread checks |kernel - twin| <= 2^-20 * sum |q * scale * xh| + 1e-30 per (row, vector)).
//
// Work split. A block has FREAD_WARPS warps (256 threads); warp w takes tile 8 rb + w (16 rows). Dense part
// (no list): blocks row_blocks x batches, batch b = vectors vec * b .. (vec = 16, 32 or 64 per args.vec); the
// batches of one row block are neighbours in the grid (they read the same weights: L2 hits). Part with a list
// (the work list of the float node, entries of FREAD_ENTRY_VEC vectors, q4g_wide_nodes.h): blocks max_entries x
// row_blocks, entry e = blocks e * row_blocks ..; entries past list[0] return at once. A block copies the
// binary16 activations of its vectors into shared memory FREAD_CHUNK_COLS columns at a time (permuted so that
// one 16- or 8-byte load gives a lane its B fragments) and runs the mma of all its vectors on each weight load.
#pragma once

#include <cstddef>
#include <cstdint>

#include "q4g_nodes.h"
#include "q4g_wide_nodes.h"

namespace q4g {

constexpr int FREAD_WARPS = 8;
constexpr int FREAD_CHUNK_COLS = 512;   // columns of the activations staged at a time (4 groups)
constexpr int FREAD_MAX_VEC = 64;       // most vectors of a dense batch
// Dynamic shared memory of a block of `vec` vectors: a row of FREAD_CHUNK_COLS binary16 values and 64 bytes of
// padding per vector (the padding puts the rows of neighbouring lanes on other banks).
inline size_t fread_stage_bytes(int vec) { return static_cast<size_t>(vec) * (FREAD_CHUNK_COLS * 2 + 64); }
// The whole dynamic shared memory of a block: the k-ways reduction (`vec * 512` B) runs strictly after the last
// chunk read of `stage` (`vec * 1088` B) across a __syncthreads() barrier, so `red` overlays `stage` in place
// (68 KB max at vec=64, fitting 99 KB/block GPUs like sm_89 L4 as well as sm_87 Orin and sm_90 Hopper).
inline size_t fread_dyn_bytes(int vec) { return fread_stage_bytes(vec); }
// A dense part gets FREAD_KWAYS warps per tile (2 tiles per block) when it would have fewer than this many blocks
// with one warp per tile and has at least 8 groups (hc.down 256 x 8192, the router 256 x 2048, ...). Not at 64
// blocks: delta.out / attn.o (2048 x 4096 at vec 32, 64 blocks) took 0.55 ms per layer with k ways (each block
// stages all of x for a quarter of the work) against 0.33 ms without (board, 128 positions).
constexpr int FREAD_KWAYS = 4;
constexpr int FREAD_FEW_BLOCKS = 64;
// MIG / multi-SM scaling: at least FREAD_FEW_BLOCKS (64 on 16-SM Orin / 1g.20gb), and at least 2 blocks per SM
// on larger slices (2g.20gb ~32 SMs -> 64, 3g.20gb ~42 SMs -> 84, full H100 132 SMs -> 264); Q4G_FREAD_FEW_BLOCKS overrides.
int fread_few_blocks();
// The dense kernel (q4g_fread_dense_kernel): every part without a list and without split. A warp takes `tpw` tiles
// (1, 2 or 4), so a block takes 8 * tpw tiles of a batch of 8, 16 or 32 vectors and stages the batch's activations
// ONCE for all of them. Before, a block had 8 tiles (2 with k ways) and every row block of a batch staged the same
// activations again: hc.down (256 x 8192) read x 8 times, delta.lin_in (12.6k x 2048) 99 times, 5 to 8 times the
// bytes of the weights. tpw by the rows: 4 from 64 tiles (1,024 rows), 2 from 9 tiles, else 1; vectors per block 16,
// or 8 when the part would have fewer than FREAD_FEW_BLOCKS blocks. The arithmetic is that of kways 1. Each such
// part is a launch of its own, before the launch of the parts with a list.
// Measured (board, bench of 512 positions, 2026-12-12): with 32 vectors per block the kernel is faster on the parts
// of many rows (delta.lin_in 133 to 108 ms, lin_qkv 35 to 30, lin_up 15 to 12) and slower on the parts of few rows
// (hc.down + inject 19 to 25 ms, the router 19 to 22); 16 vectors per block were slower everywhere. So the kernel
// takes the parts of at least 64 tiles, 32 vectors per block; the others keep fr_block and its k ways.
// Variables: Q4G_FREAD_TILES (0: no dense kernel, the kernels as before; 1, 2, 4: the most tiles per warp; default
// 4), Q4G_FREAD_DENSE_VEC (8, 16 or 32: vectors per block of every dense part; default 32), Q4G_FREAD_DENSE_MIN
// (the fewest tiles of a part that the dense kernel takes; default 64), Q4G_FREAD_DENSE_MIN_VEC (the fewest vectors
// of a part of more than 512 columns that it takes; default 384: at 256 positions and fewer delta.lin_in and lin_qkv
// were slower with it, 46 to 51 ms and 12.4 to 13.2 ms at 256).
constexpr int FREAD_MAX_TPW = 4;
inline size_t fread_dense_bytes(int vec) { return static_cast<size_t>(vec) * (FREAD_CHUNK_COLS * 2 + 64); }

}  // namespace q4g

struct q4g_fread_part {
    int kind;              // LIN_I4T, LIN_I8T, or LIN_F16 (binary16 weights, rows x cols row-major; no list)
    int rows, cols;        // cols a multiple of 128
    const void *w;         // tile data (matrix 0 with a list), or the binary16 matrix; address a multiple of 16
    size_t w_stride;       // with a list: bytes from one expert's matrix to the next
    const float *x;        // [..][cols] float32 activations, address a multiple of 16
    float *y;              // [..][rows]
    const int32_t *list;   // nullptr, or the list of the float node (FREAD_ENTRY_INTS per entry)
    int in_shift;          // with a list: input v >> in_shift, output v
    int n_vec;             // without a list: vectors 0 .. n_vec - 1
    int max_entries;       // with a list: entries the grid has blocks for
    int row_blocks, batches, first_block;   // set by fread_finish
    int kways;             // set by fread_finish: warps per tile, 1 or FREAD_KWAYS (see the arithmetic above)
    int tpw;               // set by fread_finish: 0, or the tiles per warp of the dense kernel (1, 2, 4); the part
                           // then has no blocks in the launch of the other parts (row_blocks x batches of its own)
    int dense_vec;         // set by fread_finish with tpw: vectors per block (8, 16 or 32)
    int split;             // 0, or 1: x as two binary16 terms (xh + xl, xl = binary16(x - xh)); each chunk of 512
                           // columns runs twice (xh, then xl) into the same chain of groups: about 22 significant
                           // bits of x, twice the tensor-core work (see "split" in the arithmetic above)
};

struct q4g_fread_args {
    q4g_fread_part part[q4g::LIN_MAX_PARTS];
    int n_parts;
    int vec;               // vectors of a dense batch: 16, 32 or 64 (0: 32). Entries of a list have up to FREAD_ENTRY_VEC.
    int n_blocks;          // set by fread_finish: the blocks of the parts with tpw 0 (may be 0)
    int dense_blocks;      // set by fread_finish: the blocks of the parts of the dense kernel (their own launches)
};

namespace q4g {

// Checks the parts, sets row_blocks, batches, first_block, n_blocks. nullptr or why not.
const char *fread_finish(q4g_fread_args &a);
// The launch (device: q4g_fread_kernels.cu; emulator: runs twin_fread on the same memory).
const char *launch_fread(const q4g_fread_args &a);
// Allows the dynamic shared memory of the kernel for `vec` (fread_finish calls it, outside a graph record).
const char *fread_allow(int vec);
void twin_fread(const q4g_fread_args &a);
// A float part from a tiled part of q4g_nodes.h (kind, sizes, weights, list, y) and its float32 input x.
q4g_fread_part fread_part_of(const q4g_lin_part &p, const float *x, int n_vec, int max_entries);

}  // namespace q4g
