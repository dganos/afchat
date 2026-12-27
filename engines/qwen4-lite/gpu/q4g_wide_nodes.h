// q4g_wide_nodes.h: the nodes of the wide prompt step (q4g_wide.h): their arguments and their launches. The
// kernels are in q4g_wide.cuh (compiled inside q4g_host.cu, as every kernel of this folder), the launches at the
// end of q4g_host.cu, the twins in q4g_wide.cpp.
//
// What is new is only the size of the launches: up to WIDE_MAX_POS positions instead of MAX_VEC. Every node
// computes for a position (and for a pair (row, vector) of a matrix) the float32 operations of the node of
// q4g_nodes.h in their order: the same bits.
#pragma once

#include <cstdint>

#include "q4g_nodes.h"

namespace q4g {

// Positions of a wide step. A build may set Q4G_WIDE_MAX_POS (both compilers; a multiple of 8): every part of a prompt
// costs one pass over all expert matrices (about 100 ms on the real model), so fewer, larger parts read faster; the
// buffers of the step grow with it.
#if !defined(Q4G_WIDE_MAX_POS)
#define Q4G_WIDE_MAX_POS 1024
#endif
constexpr int WIDE_MAX_POS = Q4G_WIDE_MAX_POS;

// The work list of a wide step: the layout of q4g_nodes.h (list[0] = entries; entry i = {expert, count, v[0 ..
// count - 1]}, LIST_ENTRY_INTS ints), with more entries: an expert with more than MAX_VEC vectors gets several
// entries of at most MAX_VEC vectors, one after the other (v ascending over the entries of an expert; the experts in
// ascending order). The most entries for n positions: n + min(experts, TOP_K * n) (sum of ceil(count / 8) over the
// experts in use, count summing to TOP_K * n).
inline int wide_list_entries(int n_pos, int experts) { return n_pos + (experts < TOP_K * n_pos ? experts : TOP_K * n_pos); }
inline int wide_list_ints(int n_pos, int experts) { return 1 + wide_list_entries(n_pos, experts) * LIST_ENTRY_INTS; }

// ---- the matrix node of the wide step (q4g_gemm.cuh) and the float read path (q4g_fread.h) -----------------------
// The integer matrix node (q4g_gemm.cuh) takes entries of GEMM_ENTRY_VEC = 16 vectors (GEMM_ENTRY_INTS = 18 ints).
// The float read path (q4g_fread.h) uses its own entry width FREAD_ENTRY_VEC (default 32; 16, 32 or 64) so both
// paths stay safe in one build. A build passing -DQ4G_GEMM_ENTRY_VEC=32 sets FREAD_ENTRY_VEC without breaking
// q4g_gemm.cuh.
constexpr int GEMM_ENTRY_VEC = 16;
constexpr int GEMM_ENTRY_INTS = 2 + GEMM_ENTRY_VEC;
inline int gemm_list_entries(int n_pos, int experts) {
    return (TOP_K * n_pos) / GEMM_ENTRY_VEC + 1 + (experts < TOP_K * n_pos ? experts : TOP_K * n_pos);
}
inline int gemm_list_ints(int n_pos, int experts) { return 1 + gemm_list_entries(n_pos, experts) * GEMM_ENTRY_INTS; }

#if !defined(Q4G_FREAD_ENTRY_VEC)
#if defined(Q4G_GEMM_ENTRY_VEC)
#define Q4G_FREAD_ENTRY_VEC Q4G_GEMM_ENTRY_VEC
#else
#define Q4G_FREAD_ENTRY_VEC 32
#endif
#endif
constexpr int FREAD_ENTRY_VEC = Q4G_FREAD_ENTRY_VEC;
static_assert(FREAD_ENTRY_VEC == 16 || FREAD_ENTRY_VEC == 32 || FREAD_ENTRY_VEC == 64,
              "Q4G_FREAD_ENTRY_VEC must be 16, 32 or 64");
constexpr int FREAD_ENTRY_INTS = 2 + FREAD_ENTRY_VEC;
inline int fread_list_entries(int n_pos, int experts) {
    return (TOP_K * n_pos) / FREAD_ENTRY_VEC + 1 + (experts < TOP_K * n_pos ? experts : TOP_K * n_pos);
}
inline int fread_list_ints(int n_pos, int experts) { return 1 + fread_list_entries(n_pos, experts) * FREAD_ENTRY_INTS; }

constexpr int GEMM_WARPS = 8;          // warps of a block of the matrix node
constexpr int GEMM_TILES = GEMM_WARPS; // tiles of a block of a tiled part: warp w takes tile w (16 rows)
constexpr int GEMM_VEC = 16;           // most vectors of a block of a tiled part
constexpr int GEMM_VEC_I8 = 24;        // the same for a LIN_I8T part without a list when q4g_gemm_args::vec_i8 is 24
constexpr int GEMM_CHUNK_GROUPS = 8;   // scale groups (128 columns) of the planes that a block holds in shared memory
constexpr int GEMM_F16_ROWS = 4;       // rows of a warp of a binary16 part
constexpr int GEMM_F16_VEC = 8;        // vectors of a block of a binary16 part
// Dynamic shared memory of a block with a tiled part: GEMM_VEC vectors x 512 bytes per group.
constexpr int GEMM_STAGE_BYTES = GEMM_VEC * 512 * GEMM_CHUNK_GROUPS;
// The dynamic shared memory that the wide Gated DeltaNet state node may use: S of one head, key_dim x value_dim
// floats at most (launch_delta_wide).
constexpr int DELTA_WIDE_DYN_BYTES = 4 * DELTA_MAX_DIM * DELTA_MAX_DIM;
// The state node in three launches (q4g_delta_split.cuh): value columns per block of the values kernel (32, or
// DELTA_SPLIT_MAX_COLS: one value head per block), its most dynamic shared memory (S of the block's columns, the
// queries and keys of a chunk, the products, decay and beta of a chunk) and the threads of the gate kernel.
constexpr int DELTA_SPLIT_MAX_COLS = DELTA_MAX_DIM;
constexpr int DELTA_SPLIT_DYN_BYTES = 4 * (DELTA_MAX_DIM * (DELTA_MAX_DIM + 2 * MAX_VEC) + MAX_VEC * MAX_VEC + 2 * MAX_VEC);
constexpr int DELTA_GATE_THREADS = 256;

}  // namespace q4g

// The state node of a wide step in three launches (q4g_delta_split.cuh). d: the arguments of launch_delta_wide.
// The buffers between the launches (of the step, n_pos positions from position 0):
struct q4g_delta_split_args {
    q4g_delta_args d;
    int cols;            // value columns per block of the values kernel: 32 or DELTA_SPLIT_MAX_COLS
    float *qs;           // [n_pos][key_all]  the queries, scaled (q / |q| / sqrt(Dk))
    float *ks;           // [n_pos][key_all]  the keys, scaled (k / |k|)
    float *pair;         // [chunks][Hk][MAX_VEC][MAX_VEC]  the products of a chunk, as `pair` of q4g_delta_wide.cuh
    float *decay_all;    // [n_pos][Hv]
    float *beta_all;     // [n_pos][Hv]
    float *o;            // [n_pos][val_all]  the output before its norm and the gate
    float *v_all;        // [n_pos][val_all]  v after the convolution and SiLU (written by the keys kernel)
};

// The matrix node of the wide step: y = W x for every matrix of the node and ALL vectors of the step, a block
// working on one block of rows and up to GEMM_VEC (tiled) or GEMM_F16_VEC (binary16) vectors, so that a weight
// is read from memory once per GEMM_VEC vectors and the digit planes of a vector once per 128 rows (the node of
// q4g_wide.cuh reads them once per 16 rows: see STATUS.md, "where a pass of 8 spends its time").
//
// The arithmetic of every (row, vector) is that of lin_tc4 / lin_tc8 / lin_f16 (q4g_linear.cuh) with the part's
// segs: the same float32 operations in the same order, so the same bits as the node of q4g_nodes.h and as
// twin_linear. A warp computes all segments of its row one after the other and adds v[s] to the total in the
// order s = 0, 1, .. (the order of q4g_sum_segments).
//
// Tiled part (LIN_I4T, LIN_I8T): blocks row_blocks x batches, row block rb = tiles GEMM_TILES rb .. (warp w tile
// GEMM_TILES rb + w); without a list batch b = vectors GEMM_VEC b .. (block rb * batches + b), with a list batch e =
// entry e of the list (block e * row_blocks + rb; entries past list[0] do nothing). The block copies the planes
// of its vectors into shared memory, GEMM_CHUNK_GROUPS groups at a time (the layout of q4g_mv_stage).
// Binary16 part: blocks row_blocks x batches, row block rb = rows GEMM_WARPS * GEMM_F16_ROWS * rb .. (warp w the
// GEMM_F16_ROWS rows from GEMM_WARPS * GEMM_F16_ROWS * rb + GEMM_F16_ROWS * w), batch b = vectors GEMM_F16_VEC b ..
struct q4g_gemm_part {
    int kind;              // LIN_I4T, LIN_I8T, LIN_F16
    int rows, cols;
    const void *w;         // as q4g_lin_part
    size_t w_stride;       // with a list
    const void *in;        // as q4g_lin_part (planes, or float32 for LIN_F16)
    const float *sx;       // tiled kinds
    float *y;              // [..][rows]
    const int32_t *list;   // nullptr, or a list of GEMM_ENTRY_VEC (tiled kinds only)
    int in_shift;          // with a list: input v >> in_shift, output v
    int n_vec;             // without a list: vectors 0 .. n_vec - 1 (1 .. WIDE_MAX_POS * TOP_K)
    int max_entries;       // with a list: entries the grid has blocks for
    int segs;              // the segments of the arithmetic (tiled: WorkSplit::segs; binary16: lin_f16's segs)
    int row_blocks, batches, first_block;   // set by gemm_finish
    int vec;               // set by gemm_finish: vectors per batch of a tiled part without a list
    int tiles;             // set by gemm_finish: tiles per warp of a tiled part (1 to 4: see q4g_gemm_args)
};

struct q4g_gemm_args {
    q4g_gemm_part part[q4g::LIN_MAX_PARTS];
    int n_parts;
    int n_blocks;          // set by gemm_finish
    int tiled;             // set by gemm_finish: 1 when a part is tiled (the launch gets GEMM_STAGE_BYTES)
    // Options (no change of a value; inputs of gemm_finish):
    //   vec_i8: 0 or 16: a LIN_I8T part without a list has batches of GEMM_VEC vectors; 24: of GEMM_VEC_I8 (the
    //           block's chunk of the stage then holds 5 groups instead of GEMM_CHUNK_GROUPS; 32 vectors would
    //           spill registers at 2 blocks per SM);
    //   tiles_per_warp: 1 (or 0); 2 to 4: a tiled part whose scale groups fit one chunk of the stage (cols up to
    //           1,024, or 640 for LIN_I8T with vec_i8 24) gets row blocks of tiles_per_warp * GEMM_TILES tiles, a warp works on
    //           that many tiles one after the other on the one stage of its block (fewer blocks and stages).
    int vec_i8;
    int tiles_per_warp;
};

namespace q4g {
// Checks the parts, sets row_blocks, batches, first_block, n_blocks and tiled. nullptr or why not.
const char *gemm_finish(q4g_gemm_args &a);
const char *launch_gemm(const q4g_gemm_args &a);
void twin_gemm(const q4g_gemm_args &a);
// A part from a part of q4g_nodes.h (lin_tiled_part / lin_f16_part): kind, sizes, memory, segs; n_vec as given.
q4g_gemm_part gemm_part_of(const q4g_lin_part &p, int n_vec);
}  // namespace q4g

// The group node: the wide work list from the experts of every position.
//   sel [n_pos][TOP_K] (prep D of every chunk); vector v = TOP_K * position + slot
//   for every expert e in ascending order that some v names: its vectors in ascending order, cut into entries of
//   MAX_VEC (the last one with the rest). list[0] = the number of entries. Ints of entries after list[0] and slots
//   after the count of an entry are not written.
// Grid: one block of block_threads threads, block_threads >= experts (thread e counts expert e).
struct q4g_group_args {
    const int32_t *sel;
    int n_pos;          // 1 .. WIDE_MAX_POS
    int experts;        // TOP_K .. MAX_EXPERTS
    int32_t *list;      // [wide_list_ints(n_pos, experts)], or with gemm [gemm_list_ints(n_pos, experts)]
    int gemm;           // 0: entries of MAX_VEC (LIST_ENTRY_INTS); 1: entries of GEMM_ENTRY_VEC (GEMM_ENTRY_INTS);
                        // 2: entries of FREAD_ENTRY_VEC (FREAD_ENTRY_INTS, the float read path)
};

// The copy node: dst[i] = src[i] for i < count (float32 bit patterns). Grid: ceil(count / block_threads) blocks.
struct q4g_copy_args {
    const float *src;
    float *dst;
    long long count;
};

namespace q4g {

// The wide linear node: a q4g_lin_args whose parts are
//   tiled (LIN_I4T, LIN_I8T) without a list: n_vec 1 .. WIDE_MAX_POS vectors; the blocks of the part are
//     mat_blocks x passes, pass j the vectors 8 j .. 8 j + 7, the passes of one group of tiles next to each other
//     (they read the same weights at about the same time: once from memory, then from the L2 cache);
//   tiled with a list (the wide work list): max_entries up to wide_list_entries(WIDE_MAX_POS, MAX_EXPERTS);
//     max_vec 0 or MAX_VEC;
//   binary16 (LIN_F16): as in q4g_nodes.h (any n_vec).
// A block computes what the block of q4g_linear_multi_kernel computes for its matrix and its (at most MAX_VEC)
// vectors, with the same functions: the same bits as lin_tc4 / lin_tc8 / lin_f16 for every (row, vector).
// lin_finish_wide checks the parts and sets mat_blocks, first_block, block_warps and n_blocks.
const char *lin_finish_wide(q4g_lin_args &a);
const char *launch_linear_wide(const q4g_lin_args &a);
void twin_linear_wide(const q4g_lin_args &a);
// The blocks of a tiled part without a list in a wide node: mat_blocks x passes.
inline int wide_passes(int n_vec) { return (n_vec + MAX_VEC - 1) / MAX_VEC; }

const char *launch_group(const q4g_group_args &a, int block_threads);
void twin_group(const q4g_group_args &a);
const char *launch_copy(const q4g_copy_args &a, int block_threads);
void twin_copy(const q4g_copy_args &a);

// The prep nodes and the write of q4g_nodes.h for 1 .. WIDE_MAX_POS positions: the same kernels (one block per
// position, prep E one per vector), whose launches in q4g_nodes.h stop at MAX_VEC. The twins of q4g_nodes.h
// serve any count.
const char *launch_write_wide(const q4g_write_args &a, int block_threads);
const char *launch_prep_a_wide(const q4g_prep_a_args &a, int block_threads);
const char *launch_prep_b_wide(const q4g_prep_b_args &a, int block_threads);
const char *launch_prep_c_wide(const q4g_prep_c_args &a, int block_threads);
const char *launch_prep_e_wide(const q4g_prep_e_args &a, int block_threads);
// Prep D of 1 .. WIDE_MAX_POS positions in one launch: per chunk of MAX_VEC positions (the last with the rest) what
// launch_prep_d computes for that chunk; the work list of chunk c at list + c * LIST_INTS (list: wide_chunks(n_pos) *
// LIST_INTS ints). block_threads as launch_prep_d for min(n_pos, MAX_VEC) positions.
const char *launch_prep_d_wide(const q4g_prep_d_args &a, int block_threads);
// The attend node for n_pos = 1 .. WIDE_MAX_POS positions after pos0 = info[0].
// transposed 8 (device only; default): the BITS OF transposed 4 in one kernel (q4g_attn_fused8_kernel, head_dim 256;
// other sizes fall back to transposed 4, or 0).
// transposed 4 (device only; NOT the bits of form 0): 3-kernel dense attention of q4g_attn_dense.cuh; needs
// attn_dense_prepare before any graph record.
// transposed 0: q4g_attn_attend_kernel (bit-exact with Step / twin_attn_attend).
const char *launch_attn_attend_wide(const q4g_attn_attend_args &a, int block_threads, int transposed = 0);
bool attn_form8_available(const q4g_attn_sizes &sizes, int format);
const char *attn_dense_prepare(const q4g_attn_sizes &sizes, int format);
void attn_dense_free();
void twin_prep_d_wide(const q4g_prep_d_args &a);
// The state node of a Gated DeltaNet layer for all chunks of MAX_VEC positions of a wide step in one launch
// (q4g_delta_wide.cuh): a.n_pos 1 .. WIDE_MAX_POS, z / a_raw / b_raw / gated at position 0, rows = the K - 1 kept
// rows and then the rows of the n_pos positions, keep 1, sequential 0. Every value as launch_delta on the chunks
// one after the other with keep 1, but the rows of the convolution are not moved: afterwards the last K - 1 rows
// of the step are at rows + n_pos * conv_dim. Grid: one block per value head; Dk x Dv floats of dynamic shared memory.
const char *launch_delta_wide(const q4g_delta_args &a);
void twin_delta_wide(const q4g_delta_args &a);
// The same node in three launches (q4g_delta_split.cuh, q4g_delta_split_args): keys (grid: chunks x Hk, parallel),
// values (grid: Hv x ceil(Dv / cols), the serial part), gate (grid: n_pos x Hv warps, parallel). After the three,
// every value of launch_delta_wide is the same (the same bits); the buffers of q4g_delta_split_args hold more.
const char *launch_delta_keys(const q4g_delta_split_args &a);
const char *launch_delta_values(const q4g_delta_split_args &a);
const char *launch_delta_gate(const q4g_delta_split_args &a);
void twin_delta_keys(const q4g_delta_split_args &a);
void twin_delta_values(const q4g_delta_split_args &a);
void twin_delta_gate(const q4g_delta_split_args &a);

}  // namespace q4g
