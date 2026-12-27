// q4g_dread.h: narrow FP16-dequant decode linear node (M = 1..MAX_VEC positions) reading float32 activations
// directly against i4t / i8t tile weights (q4g_tiles.h) and binary16 matrices without digit planes.
//
// Arithmetic of y[vout][r] (tiled part, rows R, cols K = 128 * n_groups):
//   for each segment s of seg_groups groups (warp-split K):
//       for each lane t = 0..3 (quarter of 128 cols):
//           acc_t = 0;  for g in segment s:
//               s_gt = sum over lane t's 32 cols of q[r][c] * x[vin][c]   (float32 fmaf; q exact from i4t/i8t)
//               acc_t = fmaf(scale[r][g], s_gt, acc_t)
//       v[s] = sum_{t=0..3} acc_t   (warp butterfly)
//   y[vout][r] = v[0] + v[1] + .. + v[segs - 1]
// For LIN_F16: q is binary16 weight converted to float32, scale = 1.
//
// Opt-in via Q4G_DECODE_PATH=float|1 (default: int). Zero weight repacking; exact i4t/i8t coalesced LDG.E.128.
#pragma once

#include <cstddef>
#include <cstdint>

#include "q4g_nodes.h"

namespace q4g {

constexpr int DREAD_WARPS = 8;          // 256 threads per block
constexpr int DREAD_CHUNK_COLS = 512;   // 4 groups staged in SMEM at a time (float32: 2 KB per vector)
constexpr int DREAD_MAX_VEC = MAX_VEC;  // 8

// True when narrow float decode is enabled: auto-enabled on Hopper (sm_90, cc_major >= 9) unless overridden by
// Q4G_DECODE_PATH=int|0 (or Q4G_READ_PATH=int|0 when Q4G_DECODE_PATH is unset); opt-in via Q4G_DECODE_PATH=float|1 on sm_87.
bool decode_float_default();

// MIG / multi-SM work split for a dread tiled matrix of `n_tiles` tiles and `n_groups` 128-col groups across
// `est_matrices` active matrices on a device/slice with `sm_count` multiprocessors (16, 32, 42, 132, ...).
WorkSplit dread_split(int n_tiles, int n_groups, int sm_count, int est_matrices = 1);

}  // namespace q4g

struct q4g_dread_part {
    int kind;              // LIN_I4T, LIN_I8T, or LIN_F16
    int rows, cols;        // tiled: cols a multiple of 128; f16: cols >= 1
    const void *w;         // tile data (matrix 0 with a list) or row-major binary16; 16-byte aligned for tiled
    size_t w_stride;       // with a list: bytes from one expert's matrix to the next
    const float *x;        // [..][cols] float32 activations (16-byte aligned for tiled)
    float *y;              // [..][rows] float32 outputs
    const int32_t *list;   // nullptr, or Step's work list (LIST_ENTRY_INTS per entry)
    int in_shift;          // with a list: input index = out >> in_shift
    int n_vec;             // without a list: 1..DREAD_MAX_VEC
    int max_entries;       // with a list: entries the grid has blocks for
    int max_vec;           // with a list: upper bound on vectors per entry (1..DREAD_MAX_VEC)
    int tiles_per_block;   // set by dread_finish
    int segs;              // set by dread_finish (power of two in 1..DREAD_WARPS)
    int mat_blocks;        // set by dread_finish
    int first_block;       // set by dread_finish
};

struct q4g_dread_args {
    q4g_dread_part part[q4g::LIN_MAX_PARTS];
    int n_parts;
    int n_blocks;          // set by dread_finish
    int max_vec;           // set by dread_finish: max vectors per block across all parts (1..DREAD_MAX_VEC)
};

namespace q4g {

q4g_dread_part dread_part_of(const q4g_lin_part &p, const float *x);
const char *dread_finish(q4g_dread_args &a);
const char *launch_dread(const q4g_dread_args &a);
void twin_dread(const q4g_dread_args &a);

}  // namespace q4g
