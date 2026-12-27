// q4g_nodes.h: the nodes of a decoding step: what each one computes, in which order of float32 operations, and
// its arguments. Plain C++: any translation unit may include it.
//
// A step works on a block of n_pos positions (1 .. MAX_VEC). A node is ONE kernel launch on device memory; there
// is no host work between two nodes. The kinds:
//   linear node   y = W x for up to LIN_MAX_PARTS matrices in one grid; raw float32 results, no other math
//   prep node     what lies between two linear nodes: elementwise functions, reductions, and the digit planes
//                 of the input of the next linear node
//   state node    the Gated DeltaNet between its linear nodes: it reads the state of the sequence
//   commit node   after a step: the state of the sequence takes in the positions of the block that are kept
// The body of every node is a device function of (arguments, block index, block count) that does not read
// blockIdx or gridDim (q4g_linear.cuh, q4g_prep.cuh, q4g_delta.cuh); its kernel is a one-line wrapper.
//
// Every node has a twin (twin_*, q4g_nodes_twin.cpp): a plain host loop over the SAME argument struct, with the
// pointers into host memory. It reads the packed weights a tile at a time. Kernel and twin give the same bits
// as long as the results are finite (a NaN is a NaN on both sides, payload bits unspecified).
//
// Rules of the arithmetic: only operations that IEEE 754 fixes, in the order written in this file: float32 add,
// multiply, divide, sqrtf, explicit fmaf, the functions of q4g_math.h. Nothing may fuse or reorder.
//   lane sum   the float32 sum of n terms: 32 partial sums, s[l] = the terms l, l + 32, l + 64, .. added in
//              ascending order to 0; then s[l] = s[l] + s[l xor o] for all l at once, for o = 16, 8, 4, 2, 1;
//              the sum is s[0]. One warp computes it: it does not depend on the size of a block.
//   maximum    always a maximum of integers (bit patterns), which has no order.
// The result of a position does not depend on n_pos, on the other positions of the block, or on its place in
// the block. The state node is the exception: there a position depends on the positions before it.
//
// Per-position arrays are written [n_pos][..]; streams: H and its relatives are [n_pos][STREAMS][hid].
#pragma once

#include <cstddef>
#include <cstdint>

#include "q4g_host.h"

namespace q4g {

constexpr int STREAMS = 4;          // residual streams of the model; the nodes serve no other number
constexpr int TOP_K = 8;            // experts of a position
constexpr int MAX_EXPERTS = 1024;   // experts of a layer (shared memory of prep D)
// Most threads of a block of a node launched alone (prep, write, planes, linear, state and commit nodes). Every
// such kernel is compiled with __launch_bounds__(NODE_MAX_THREADS): at most 65,536 / 1024 = 64 registers per
// thread, so every thread count up to this one can launch (tools/check_sass.sh checks the register counts).
constexpr int NODE_MAX_THREADS = 1024;
// Blocks of MAX_BLOCK_WARPS warps of the linear kernel q4g_linear_kernel<ahead> that one multiprocessor holds
// at once: the second number of its __launch_bounds__ (65,536 / (256 * blocks) registers per thread).
// On Hopper (sm_90), s4 -> 2x m16n8k32.s8 unpacking uses ~84-100 registers across 8 vectors (avoiding re-unpack
// per vector), so 2 blocks of 256 threads per SM (128 registers/thread, matching q4g_gemm_kernel) eliminates all spills.
constexpr int LIN_MIN_BLOCKS_AHEAD1 = 4, LIN_MIN_BLOCKS_AHEAD2 = 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
constexpr int lin_min_blocks(int) { return 2; }
#else
constexpr int lin_min_blocks(int ahead) { return ahead == 2 ? LIN_MIN_BLOCKS_AHEAD2 : LIN_MIN_BLOCKS_AHEAD1; }
#endif

// The work list of the expert nodes: LIST_INTS int32 values, written by prep D.
//   list[0]                          n: how many distinct experts the positions of the block use
//   list[1 + LIST_ENTRY_INTS * i]    entry i < n, the experts in ascending order: {expert, count, v[0 .. count - 1]}
//                                    with v = TOP_K * position + slot for every position that uses the expert,
//                                    the positions in ascending order (count <= n_pos <= MAX_VEC)
// The values after entry n - 1, and after the last v of an entry, are not written.
constexpr int LIST_ENTRY_INTS = 2 + MAX_VEC;
constexpr int LIST_MAX_ENTRIES = MAX_VEC * TOP_K;
constexpr int LIST_INTS = 1 + LIST_MAX_ENTRIES * LIST_ENTRY_INTS;

constexpr int LIN_MAX_PARTS = 4;
constexpr int LIN_I4T = 0, LIN_I8T = 1, LIN_F16 = 2;   // q4g_lin_part::kind

constexpr int WRITE_NONE = 0, WRITE_Y = 1, WRITE_MOE = 2;   // q4g_write_args::mode

constexpr int DELTA_MAX_DIM = 128;    // values of a key head and of a value head of the Gated DeltaNet
constexpr int DELTA_MAX_REP = 8;      // value heads that read one key head
constexpr int DELTA_MAX_WIDE = 512;   // values of the value heads of one key head together
constexpr int DELTA_MAX_TAPS = 8;     // taps of its convolution

constexpr int ATTN_MAX_DIM = 256;       // values of a head of the sparse attention and of a head of its indexer
constexpr int ATTN_MAX_NORMS = 64;      // query heads + key/value heads + indexer heads
constexpr int ATTN_MAX_RATIO = 8;       // tokens of a group of the indexer
constexpr int ATTN_MAX_SPAN = 2052;     // tokens that one query attends to: budget * ratio + ratio - 1 at most
constexpr int ATTN_SCORE_GROUPS = 32;   // groups of a block of the score node
constexpr int ATTN_SELECT_KEYS = 8192;  // keys of the scores that the select node holds in shared memory
constexpr int ATTN_WIDE_THREADS = 256;  // most threads of a block of the wide attend kernel (q4g_attn.cuh)
constexpr int ATTN_CHUNKS = 32;         // most blocks of the attend node per position and key/value head
constexpr int ATTN_MAX_CHUNK = 96;      // most tokens of such a block (>= ATTN_MAX_SPAN / ATTN_CHUNKS)
constexpr int ATTN_MIN_CHUNK = 8;       // the default chunk is at least min(span, ATTN_MIN_CHUNK) tokens
constexpr int ATTN_F16 = 0, ATTN_F32 = 1;   // formats of the cache: binary16 (the default), float32

}  // namespace q4g

// ---- linear node -------------------------------------------------------------------------------------------
//
// One part is one matrix, or (with a work list) one matrix per list entry. The arithmetic of a row is that of
// lin_tc4 (LIN_I4T), lin_tc8 (LIN_I8T) or lin_f16 (LIN_F16), see q4g_linear.cuh; `segs` belongs to it.
//
// Without a list the part computes the vectors 0 .. n_vec - 1: input m, output m. With a list it computes, for
// every entry {matrix, count, v[..]}, the vectors v[0 .. count - 1] against matrix `matrix`: input v >> in_shift,
// output v. An expert is read once for all of its positions.
struct q4g_lin_part {
    int kind;
    int rows, cols;        // of one matrix. Tiled kinds: cols a multiple of 128
    const void *w;         // LIN_I4T, LIN_I8T: tile data of matrix 0, address a multiple of 16
                           // LIN_F16: [rows][cols] binary16 bit patterns
    size_t w_stride;       // with a list: bytes from the data of one matrix to the next, a multiple of 16
    const void *in;        // LIN_I4T: [..][cols] words of PLANES_S4;  LIN_I8T: [..][cols] words of PLANES_S8
                           // LIN_F16: [..][cols] float32
    const float *sx;       // tiled kinds: [..] the scales of the planes
    float *y;              // [..][rows]
    const int32_t *list;   // nullptr, or the work list (tiled kinds only)
    int in_shift;          // with a list, see above; 0 without
    int n_vec;             // without a list: the number of vectors, 1 .. MAX_VEC (LIN_F16: any positive number)
    int max_entries;       // with a list: the entries that the grid has blocks for, 1 .. LIST_MAX_ENTRIES
    int segs, tiles_per_block;   // tiled kinds: the WorkSplit of q4g_host.h. LIN_F16: segs is the number of
                                 // column segments of a row (1 .. 32), see q4g_linear.cuh
    int warps;             // LIN_F16: warps of a block that work, one (row, vector, segment) each; 1 .. MAX_BLOCK_WARPS, a
                           // multiple of segs
    int mat_blocks;        // set by lin_finish: blocks of one matrix
    int first_block;       // set by lin_finish: the part owns the blocks first_block ..; the blocks of entry e
                           // of a list are first_block + e * mat_blocks ..
    // Added fields (zero from lin_tiled_part and lin_f16_part):
    int max_vec;           // with a list: the most vectors that an entry can have (its `count`), 1 .. MAX_VEC; 0
                           // means MAX_VEC. It chooses the kernel (launch_linear), not the result.
    int stage;             // set by launch_linear for the kernel: the vector slots of the copy of the planes into
                           // shared memory (LIN_MULTI_*); a block with more than one vector and at most this many
                           // slots (i8t: the count rounded up to even) copies its planes first. 0: no copy
};

struct q4g_lin_args {
    q4g_lin_part part[q4g::LIN_MAX_PARTS];
    int n_parts;
    int block_warps;   // set by lin_finish: warps of a block, the largest need of a part
    int n_blocks;      // set by lin_finish: blocks of the launch
    int ahead;         // groups of weights that a warp of a tiled part has asked for before it computes one: 1 or 2
                       // (0 means 1). It changes the speed, not the result.
    // Added fields; both change the speed, not the result (0: the process default, lin_multi_default):
    int multi;         // how a block of a tiled part with more than one vector works: LIN_MULTI_* below
    int stage_kb;      // LIN_MULTI_AUTO: a part copies its planes into shared memory when the copy of a block
                       // (vectors x cols x 4 bytes) is at most this many KB, 1 .. Q4G_DYN_SHARED_MAX / 1024
};

namespace q4g {
// q4g_lin_args::multi. A launch whose blocks all have one vector (every part without a list has n_vec 1, every
// part with a list has max_vec 1) runs the kernel of one vector (q4g_linear_kernel), whatever `multi` says.
//   LIN_MULTI_AUTO     the vectors' planes in shared memory when the copy fits stage_kb, else in registers
//   LIN_MULTI_LEGACY   the kernel q4g_linear_kernel for every launch (the code before the multi-vector kernel)
//   LIN_MULTI_REGS     q4g_linear_multi_kernel, every vector's planes read from global memory into registers
//   LIN_MULTI_SHARED   q4g_linear_multi_kernel, every tiled part copies its planes into shared memory when the
//                      copy fits Q4G_DYN_SHARED_MAX, else registers
constexpr int LIN_MULTI_AUTO = 1, LIN_MULTI_LEGACY = 2, LIN_MULTI_REGS = 3, LIN_MULTI_SHARED = 4;
constexpr int LIN_STAGE_KB_DEFAULT = 64;
}  // namespace q4g

// ---- prep nodes --------------------------------------------------------------------------------------------

// Where a prep node puts the digit planes (q4g_host.h) of a result vector of n values: vector v goes to the
// words [v][n] of s4 (PLANES_S4) and of s8 (PLANES_S8) and to sx[v]. A null s4 or s8 is not written; a null sx
// means no planes at all.
struct q4g_planes_out {
    uint32_t *s4;
    uint32_t *s8;
    float *sx;
};

// The end of the operation before a hyper-connection read: the output y of the operation goes into the
// residual streams. It runs at the start of the next prep A, or as a node of its own (launch_write).
//   WRITE_MOE first makes y of the mixture of experts, for every j < hid:
//       v = 0;  for slot = 0 .. 7:  v = fmaf(weight[p][slot], out[p][slot][j], v)
//       y[p][j] = fmaf(q4g_sigmoid(gate[p]), shared_out[p][j], v)
//   WRITE_Y takes y[p] as it is.
//   Both:  for s = 0 .. 3:  h[p][s][j] = fmaf(inject[p][s], y[p][j], h[p][s][j])
//   WRITE_NONE does nothing.
// Grid of launch_write: one block per position.
struct q4g_write_args {
    int mode;
    int hid, n_pos;
    float *h;                  // [n_pos][STREAMS][hid]  in and out
    float *y;                  // [n_pos][hid]           in (WRITE_Y), out (WRITE_MOE)
    const float *inject;       // [n_pos][STREAMS]
    const float *weight;       // WRITE_MOE: [n_pos][TOP_K]       weights of the slots
    const float *out;          // WRITE_MOE: [n_pos][TOP_K][hid]  outputs of the experts of the slots
    const float *gate;         // WRITE_MOE: [n_pos]              logit of the shared-expert gate
    const float *shared_out;   // WRITE_MOE: [n_pos][hid]         output of the shared expert
};

// Prep A, the start of a hyper-connection read. After the write (above) of the position:
//   for each stream s:  ms = (lane sum over j of h[s][j] * h[s][j], each term added as fmaf(h, h, sum)) / float(hid)
//                       r = 1 / sqrtf(ms + eps)
//                       normed[s][j] = (h[s][j] * r) * norm1p[s][j]
//   planes of normed[p] (one vector of STREAMS * hid values)
// Grid: one block per position, at least 4 warps (warp s sums stream s).
struct q4g_prep_a_args {
    q4g_write_args write;      // write.h, write.hid and write.n_pos are valid in every mode
    const float *norm1p;       // [STREAMS][hid]
    float *normed;             // [n_pos][STREAMS][hid]
    q4g_planes_out planes;
    float eps;
};

// Prep B, between `down` and `up` of a read:
//   d[p][i] = q4g_silu(0.25f * down[p][i]);  planes of d[p] (rank values)
//   inject[p][s] = 2 * q4g_sigmoid(0.25f * inject_raw[p][s])       (not when inject_raw is null: the final mixer)
// Grid: one block per position.
struct q4g_prep_b_args {
    const float *down;         // [n_pos][rank]  result of the matrix `down`
    float *d;                  // [n_pos][rank]
    q4g_planes_out planes;
    const float *inject_raw;   // [n_pos][STREAMS] result of the matrix `inject`, or nullptr
    float *inject;             // [n_pos][STREAMS]
    int rank, n_pos;
};

// Prep C, the end of a read:
//   acc = 0;  for s = 0 .. 3:  acc = fmaf(q4g_sigmoid(u[p][s][j]), normed[p][s][j], acc)
//   x[p][j] = 0.25f * acc;  planes of x[p] (hid values)
// Grid: one block per position.
struct q4g_prep_c_args {
    const float *u;            // [n_pos][STREAMS][hid]  result of the matrix `up`
    const float *normed;       // [n_pos][STREAMS][hid]
    float *x;                  // [n_pos][hid]
    q4g_planes_out planes;
    int hid, n_pos;
};

// Prep D, after the router and the first matrices of the shared expert.
//   Router of position p:
//     top = the largest logit (the maximum of q4g_order_key)
//     e[i] = q4g_exp(logits[p][i] - top);  sum = lane sum of e;  probs[p][i] = e[i] / sum
//     rank of expert i = how many experts k have bits(probs[k]) > bits(probs[i]), or the same bits and k < i
//     the expert of rank r < TOP_K is sel[p][r]: falling probability, equal probabilities to the LOWER index
//     total = probs[sel 0] + probs[sel 1] + .. + probs[sel 7], added in this order;  weight[p][r] = probs[sel r] / total
//   The work list of all positions (layout above).
//   Shared expert: act[p][j] = q4g_silu(sh_gate[p][j]) * sh_up[p][j];  planes of act[p] (shared values)
// Grid: n_pos + 1 blocks of at least n_pos warps: block p < n_pos is the shared expert of position p, block
// n_pos is the router of all positions (warp p: position p) and the work list.
struct q4g_prep_d_args {
    const float *logits;       // [n_pos][experts]  result of the router matrix
    float *probs;              // [n_pos][experts]
    int32_t *sel;              // [n_pos][TOP_K]
    float *weight;             // [n_pos][TOP_K]
    int32_t *list;             // [LIST_INTS]
    const float *sh_gate;      // [n_pos][shared]   results of the shared expert's `gate` and `up`
    const float *sh_up;        // [n_pos][shared]
    float *act;                // [n_pos][shared]
    q4g_planes_out planes;
    int experts, shared, n_pos;   // TOP_K <= experts <= MAX_EXPERTS
};

// Prep E, between the two halves of the experts. Vector v = TOP_K * position + slot:
//   act[v][j] = q4g_silu(gu[v][j]) * gu[v][width + j];  planes of act[v] (width values): one scale per vector
// Grid: TOP_K * n_pos blocks, one per vector.
struct q4g_prep_e_args {
    const float *gu;           // [TOP_K * n_pos][2 * width]  result of `gate_up`: rows [0, width) gate, then up
    float *act;                // [TOP_K * n_pos][width]
    q4g_planes_out planes;
    int width, n_pos;
};

// The node of the entry point digit_planes (q4g_host.h): the planes of n_vec vectors. Grid: one block per vector.
struct q4g_planes_args {
    const float *x;     // [n_vec][cols]
    uint32_t *planes;   // [n_vec][cols] words
    float *sx;          // [n_vec]
    int cols;
    int digit_bits;     // 4: PLANES_S4, 8: PLANES_S8
    int n_vec;
};

// ---- Gated DeltaNet ----------------------------------------------------------------------------------------
//
// Hk key heads of Dk values and Hv value heads of Dv values; value head h reads key head hk = h / rep, with
// rep = Hv / Hk. key_all = Hk * Dk, val_all = Hv * Dv, conv_dim = 2 * key_all + val_all: the channels of the
// convolution are the queries [0, key_all), the keys [key_all, 2 key_all) and the values [2 key_all, conv_dim).
struct q4g_delta_sizes {
    int key_heads;     // Hk
    int value_heads;   // Hv = rep * Hk, rep in 1 .. DELTA_MAX_REP
    int key_dim;       // Dk: 1 .. DELTA_MAX_DIM
    int value_dim;     // Dv: 1 .. DELTA_MAX_DIM, and rep * Dv at most DELTA_MAX_WIDE
    int taps;          // K, the taps of the causal convolution: 1 .. DELTA_MAX_TAPS
};

// The state of the sequence in one Gated DeltaNet layer, and what a block of n positions adds to it:
//   s      [Hv][Dk][Dv]            the recurrent state S
//   rows   [K - 1 + n][conv_dim]   inputs of the convolution: rows 0 .. K - 2 are the last K - 1 inputs before the
//                                  block (zeros at the start of the sequence); row K - 1 + p is the input of
//                                  position p of the block (the matrix `in_qkv` times x[p])
//   decay  [n][Hv]                 the update terms of position p of the block:
//   k      [n][key_all]                S[h][i][j] <- S[h][i][j] * decay[p][h] + k[p][hk][i] * delta[p][h][j]
//   delta  [n][val_all]
// Keeping the first `count` positions of a block, for every h, i, j:
//   state   w = S[h][i][j];  for p = 0 .. count - 1:  w = w * decay[p][h] + k[p][hk][i] * delta[p][h][j];  S[h][i][j] = w
//           (float32 product, product, sum: the operations of deltanet_apply of ../core, position after position)
//   rows    rows[r] = rows[r + count] for r = 0 .. K - 2: the last K - 1 inputs before the next block
// The commit node does this for the layers of the model; the state node can do it for its own block.

// The state node: the Gated DeltaNet between its first matrices and its last one. The linear node before it
// has written the rows of the block (`in_qkv`), z (`in_z`), a_raw (`in_a`) and b_raw (`in_b`).
// For key head hk, its value heads h, and the positions p = 0, 1, .. in this order:
//   convolution  c(ch) = q4g_silu(sum), with sum = 0;  for t = 0 .. K - 1:  sum = fmaf(conv_w[ch][t], rows[p + t][ch], sum)
//   query, key   cq[i] = c(hk Dk + i),  ck[i] = c(key_all + hk Dk + i)
//                rq = 1 / sqrtf((lane sum over i of cq[i] * cq[i], each term added as fmaf(cq, cq, sum)) + 1e-6f)
//                rk the same from ck
//                q[p][i] = (cq[i] * rq) / sqrtf(float(Dk));   k[p][hk][i] = ck[i] * rk
//   value        v[j] = c(2 key_all + h Dv + j)
//   decay[p][h] = q4g_exp(-(q4g_exp(a_log[h]) * q4g_softplus(a_raw[p][h] + dt_bias[h])))
//   beta = q4g_sigmoid(b_raw[p][h])
//   products with the positions i of the block up to p (lane sums over n < Dk, each term added by fmaf):
//                kq(i) = sum of k[i][n] * q[p][n]  for i <= p;   kk(i) = sum of k[i][n] * k[p][n]  for i < p
//   weights      all = decay[0][h] * decay[1][h] * .. * decay[p][h], multiplied in this order
//                w(i) = decay[i + 1][h] * .. * decay[p][h], multiplied in this order, for i < p;  w(p - 1) = decay[p][h]
//   for every j < Dv:
//     read of the state   P = 0, R = 0;  for i = 0 .. Dk - 1:  P = fmaf(S[h][i][j], k[p][i], P),  R = fmaf(S[h][i][j], q[p][i], R)
//     mem = all * P;  o = all * R
//     for i = 0 .. p - 1:  mem = fmaf(w(i) * kk(i), delta[i][h][j], mem);  o = fmaf(w(i) * kq(i), delta[i][h][j], o)
//     delta[p][h][j] = (v[j] - mem) * beta
//     o[j] = fmaf(kq(p), delta[p][h][j], o)
//   output       r = 1 / sqrtf((lane sum over j of o[j] * o[j], each term added as fmaf(o, o, sum)) / float(Dv) + eps)
//                gated[p][h][j] = (norm_w[j] * (o[j] * r)) * g,  g = q4g_sigmoid(z[p][h][j]) or q4g_silu(z[p][h][j])
// The result of a position depends on the state and on the positions of the block before it, not on the
// positions after it and not on n_pos.
// sequential == 1 (the open steps of q4g::Model with ModelOptions::exact_blocks): the read of the state of position
// p is made from S as single steps would have kept it, and the products with the positions before p are not used:
//   for every j < Dv and i < Dk:  x = S[h][i][j];  for e = 0 .. p - 1:  x = x * decay[e][h] + k[e][hk][i] * delta[e][h][j]
//                                 (the operations of the commit, position after position: S after the positions before p)
//                                 P = fmaf(x, k[p][i], P),  R = fmaf(x, q[p][i], R)   (i = 0 .. Dk - 1 in order)
//   mem = decay[p][h] * P;  o = decay[p][h] * R;  delta[p][h][j] = (v[j] - mem) * beta;  o[j] = fmaf(kq(p), delta[p][h][j], o)
// For p = 0 this is the order above. So position p of a block has the bits of a block of one position after the
// positions before it were kept one by one (with keep == 1 or the commit node): a block of n positions with
// sequential == 1 gives the bits of n steps of one position. It reads S once per position (n times per block).
// With keep == 0 the node only reads s and rows. With keep == 1 it also keeps all n_pos positions of its block
// (the operations above, count = n_pos): the same bits as the node with keep == 0 and then the commit node.
// Grid: one block per key head; block hk works on the value heads hk * rep .. hk * rep + rep - 1. A block has
// at least Dk and rep * Dv threads.
struct q4g_delta_args {
    q4g_delta_sizes sizes;
    int n_pos;
    int gate_sigmoid;          // the gate g: 1 q4g_sigmoid, 0 q4g_silu
    int keep;                  // 1: the positions of the block are kept at once, see above
    int sequential;            // 1: the read of the state position after position, see above (0: the products)
    int prefetch_s;            // 1: every block first asks the L2 cache for the S it reads (changes no result)
    float eps;
    const float *conv_w;       // [conv_dim][K]   weights of the convolution
    const float *a_log;        // [Hv]
    const float *dt_bias;      // [Hv]
    const float *norm_w;       // [Dv]            weight of the norm of the output
    const float *z;            // [n_pos][val_all]  results of the linear node before
    const float *a_raw;        // [n_pos][Hv]
    const float *b_raw;        // [n_pos][Hv]
    float *s;                  // the state of the layer, see above: s and rows are read (written with keep == 1),
    float *rows;               // the update terms are written
    float *decay;
    float *k;
    float *delta;
    float *gated;              // [n_pos][val_all]  the input of the matrix `out`
};

// The commit node: the first `count` positions of the block are kept, in every Gated DeltaNet layer of the
// model. The arrays are those of the state above, one layer after the other, each layer with room for MAX_VEC
// positions: s [layers][Hv][Dk][Dv], rows [layers][K - 1 + MAX_VEC][conv_dim], decay [layers][MAX_VEC][Hv],
// k [layers][MAX_VEC][key_all], delta [layers][MAX_VEC][val_all].
// Grid: Hk blocks per layer; block Hk * layer + hk updates S of the value heads of key head hk of the layer and
// moves the rows of the channels of these heads. A block has at least Dk and rep * Dv threads.
// The same launch moves the raw keys of the sparse-attention layers: in each of attn_layers layers (raw_values
// apart), raw row r = raw row r + raw_from for r = 0 .. raw_count - 1 (the unfinished group after the kept
// positions; nothing when raw_from or raw_count is 0). Grid: n_layers * Hk blocks, then one block per
// sparse-attention layer.
struct q4g_commit_args {
    q4g_delta_sizes sizes;
    int n_layers;              // Gated DeltaNet layers (0: none)
    int count;                 // 1 .. MAX_VEC
    float *s;
    float *rows;
    const float *decay;
    const float *k;
    const float *delta;
    int attn_layers;           // sparse-attention layers (0: none)
    int raw_dim;               // Di: values of a raw row
    size_t raw_values;         // values of the raw keys of one layer
    int raw_from, raw_count;
    float *raw;
};

// ---- Qwen Sparse Attention ---------------------------------------------------------------------------------
//
// Sizes: H query heads and Hkv key/value heads of D values (query head h reads key/value head h / (H / Hkv));
// q_dim = H * D, kv_dim = Hkv * D. The indexer: Hi heads of Di values and one key per token; R tokens make a
// group, and a query attends to the tokens of at most B groups (the budget) and to those of its unfinished
// group. The rotation turns the values [0, 2 * F) of a head (F = rot_half frequencies): with c = cos, s = sin
// of the angle of a frequency,
//   for i < F:  a = v[i], b = v[i + F];  v[i] = (a * c[i]) - (b * s[i]);  v[i + F] = (b * c[i]) + (a * s[i])
// The norm of a head of n values with weight w (1 + the weight of the model):
//   r = 1 / sqrtf((lane sum over i of v[i] * v[i], each term added as fmaf(v, v, sum)) / float(n) + eps)
//   normed[i] = (v[i] * r) * w[i]
//
// The cache of a layer (the state of the sequence, q4g_state.h): K and V [max_tokens][kv_dim], the group keys
// [max_tokens / R][Di], all three in the format of the cache, and the raw keys [R - 1 + MAX_VEC][Di] float32:
// first the tokens of the unfinished group before the block, then the tokens of the block. Format ATTN_F16
// stores a value as binary16 (rounded to nearest, ties to even), ATTN_F32 as it is; a load gives the float32
// value of what is stored.
//
// The block: pos0 tokens are kept before it (info[0] in device memory: the host writes it before the step,
// with the table of the angles); position p of the block is token t = pos0 + p. tail = pos0 % R. The table
// `rope` has a row for every token base .. pos0 + n_pos - 1, base = pos0 - tail: row r is
// [cos of the F angles][sin of the F angles] of token base + r, with angle = float(token) * inv_freq[i] (cos and
// sin of the host, as rope_angles of ../core). The groups that become complete inside the block are
// g0 = pos0 / R .. g1 - 1, g1 = (pos0 + n_pos) / R. complete(p) = (t + 1) / R: the groups whose tokens are all
// at positions <= t.
struct q4g_attn_sizes {
    int heads;        // H
    int kv_heads;     // Hkv; H a multiple of it
    int head_dim;     // D: a multiple of 8 up to ATTN_MAX_DIM
    int rot_half;     // F: 2 F <= D and 2 F <= Di
    int idx_heads;    // Hi; H + Hkv + Hi <= ATTN_MAX_NORMS
    int idx_dim;      // Di: 1 .. ATTN_MAX_DIM
    int ratio;        // R: 1 .. ATTN_MAX_RATIO
    int budget;       // B: groups; B * R + R - 1 <= ATTN_MAX_SPAN
    int max_tokens;   // tokens that the cache holds (kept and the block): a positive multiple of R
};

// The prep node of the sparse attention. The linear node before it has written qg (`q`: per head the query,
// then the gate), k_raw, v_raw and iqk (`idx_qk`: Hi indexer queries, then the raw key). Block p < n_pos,
// token t = pos0 + p, angles of row tail + p:
//   q[p][h] = rotation of the norm of qg[p][h][0 .. D) (weight q_norm), for every query head h
//   K[t][g] = rotation of the norm of k_raw[p][g] (weight k_norm);  V[t] = v_raw[p]: stored in the cache
//   iq[p][h] = rotation of the norm of iqk[p][h] (weight iq_norm), for every indexer head h
// Block n_pos: the groups g0 .. g1 - 1, each in order: for c < Di
//   sum = 0;  for r = 0 .. R - 1:  sum = sum + raw(g R + r)[c];   mean[c] = sum / float(R)
//   where raw(u) is raw row u - base (u < pos0) or the raw key of position u - pos0 of the block (iqk);
//   the group key = rotation (angles of row g R - base) of the norm of mean (weight ik_norm), stored in the
//   cache row g. Then the raw keys: keep == 0: row tail + p = the raw key of position p, for every p;
//   keep == 1 (the block is kept): the raw keys of the unfinished group after the block, rows 0 .. (pos0 +
//   n_pos) % R - 1 (the rows of the block as above when g1 == g0).
// Grid: n_pos + 1 blocks.
struct q4g_attn_prep_args {
    q4g_attn_sizes sizes;
    int n_pos, format, keep;
    float eps;
    const int32_t *info;     // [0]: pos0
    const float *rope;       // the table of the angles, see above
    const float *q_norm;     // [D]
    const float *k_norm;     // [D]
    const float *iq_norm;    // [Di]
    const float *ik_norm;    // [Di]
    const float *qg;         // [n_pos][H][2][D]
    const float *k_raw;      // [n_pos][kv_dim]
    const float *v_raw;      // [n_pos][kv_dim]
    const float *iqk;        // [n_pos][Hi + 1][Di]
    float *q;                // [n_pos][H][D]
    float *iq;               // [n_pos][Hi][Di]
    void *k_cache, *v_cache, *group_keys;   // the cache of the layer
    float *raw;              // [R - 1 + MAX_VEC][Di]
};

// The score node: for every position p with complete(p) > B, the score of every group g < complete(p):
//   s = 0;  for h = 0 .. Hi - 1:  d = lane sum over c of iq[p][h][c] * key[g][c] (each term added by fmaf);
//                                 if d > 0: s = s + d
//   scores[p][g] = s / sqrtf(float(Di))
// Grid: ceil(max_tokens / R / ATTN_SCORE_GROUPS) blocks; block b: the groups b * ATTN_SCORE_GROUPS ..
// (a warp takes two groups at a time and loads both keys before it computes).
struct q4g_attn_scores_args {
    q4g_attn_sizes sizes;
    int n_pos, format;
    const int32_t *info;
    const float *iq;           // [n_pos][Hi][Di]
    const void *group_keys;
    float *scores;             // [n_pos][max_tokens / R]
};

// The select node: for every position p with complete(p) = n > B, the B groups of the highest scores, equal
// scores to the LOWER index, a NaN as the highest score (with +infinity): with key(s) = q4g_order_key of s
// (+infinity for a NaN, +0 for -0), groups[p] = the B indices with the largest keys, ties to the lower index,
// in ascending order. Nothing for a position with n <= B. Grid: n_pos blocks. A block holds the keys of the
// first ATTN_SELECT_KEYS groups in shared memory (it reads the others from `scores` again).
struct q4g_attn_select_args {
    q4g_attn_sizes sizes;
    int n_pos;
    const int32_t *info;
    const float *scores;       // [n_pos][max_tokens / R]
    int32_t *groups;           // [n_pos][B]
};

// The attend node, for position p (token t) and query head h, key/value head g = h / (H / Hkv):
//   the tokens u_0, u_1, .. u_{L-1}: with n = complete(p): n <= B: 0 .. t (L = t + 1); else the R tokens of
//   each group of groups[p] in its order, then n R .. t (L = B R + t + 1 - n R)
//   a[j] = (run sum over i < D of q[p][h][i] * K[u_j][g][i], each term added by fmaf) * scale
//     run sum of n <= 256 terms: s[l] = the terms 8 l .. 8 l + 7 (those < n) added in ascending order to 0, for
//     l < 32; then s[l] = s[l] + s[l xor o] for all l at once, for o = 16, 8, 4, 2, 1; the sum is s[0]
//   The list is cut into chunks of T = chunk tokens: chunk c holds j = c T .. min(L, c T + T) - 1, and there
//   are used = ceil(L / T) of them. For every chunk c (k = j - c T, n_c tokens):
//     m_c = the largest a[j] of the chunk (the maximum of q4g_order_key);  e[j] = q4g_exp(a[j] - m_c)
//     s_c = lane sum over k of e[j] (plain additions)
//     o_c[i] = 0;  for j of the chunk, ascending:  o_c[i] = fmaf(e[j], V[u_j][g][i], o_c[i])
//   Then
//     M = the largest m_c (the maximum of q4g_order_key);  f_c = q4g_exp(m_c - M)
//     S = lane sum over c < used of f_c * s_c (each term added by fmaf)
//     o[i] = 0;  for c = 0 .. used - 1:  o[i] = fmaf(f_c, o_c[i], o[i])
//     out[p][h][i] = (o[i] / S) * q4g_sigmoid(qg[p][h][1][i])          (the gate)
//   The record of chunk c of head h of position p in `part`: [p][h][c] records of D + 4 floats (ATTN_CHUNKS
//   records per head), o_c[0 .. D), m_c, s_c, two floats not written. The result depends on `chunk`, not on
//   the block size.
// Grid: n_pos * Hkv * C blocks with C = attn_chunks(sizes, chunk); block (p * Hkv + g) * C + c computes chunk c
// for the H / Hkv query heads of g (or returns when c >= used) and writes its records; the last of the used
// blocks of (p, g) to finish (a counter in `count`) adds the chunks and writes out, and sets the counter to 0
// again. The counters must be 0 before the launch.
struct q4g_attn_attend_args {
    q4g_attn_sizes sizes;
    int n_pos, format;
    float scale;               // 1 / sqrt(D), rounded from double as the reference does
    const int32_t *info;
    const float *q;            // [n_pos][H][D]
    const float *qg;           // [n_pos][H][2][D]: the gates
    const void *k_cache, *v_cache;
    const int32_t *groups;     // [n_pos][B]
    float *out;                // [n_pos][H][D]
    int chunk;                 // T: 1 .. ATTN_MAX_CHUNK, with attn_chunks(sizes, chunk) <= ATTN_CHUNKS
    float *part;               // [n_pos][attn_part_floats(sizes)]: the records of the chunks
    uint32_t *count;           // [n_pos][Hkv]: the counters, 0 before and after a launch
    int wide_positions;        // launch_attn_attend_wide only: positions per block (0 or 1: one); no change of a value
};

// ---- the n-gram embedding layer ("PLE", ../core op_ple) ------------------------------------------------------
//
// Before its layer, the n-gram layer adds to the residual streams. Its two matrices are a linear node (key_proj
// [STREAMS * hid] and value_proj [hid] of the table rows of the position); the rest is two nodes. The inputs of
// its causal convolution (K taps, dilation dil) live in a ring of `ring` rows of STREAMS * hid values: the input
// of token u is row u % ring. The node reads the inputs of the tokens t - (K - 1 - j) * dil (j = 0 .. K - 1) of
// token t = pos0 + p; the input of a token u < 0 is 0. With ring >= (K - 1) * dil + MAX_VEC a block never reads
// a row that it or a dropped block of the same tokens has written for another token, so nothing moves when
// positions are kept: a commit of k positions only counts them.
// The norm of a stream of hid values v with weight w (1 + the weight of the model):
//   r = 1 / sqrtf((lane sum over j of v[j] * v[j], each term added as fmaf(v, v, sum)) / float(hid) + eps)
//   norm(v)[j] = (v[j] * r) * w[j]

// The gate node: first the pending write (q4g_write_args) of the position, then for every stream s:
//   kn = norm of key[p][s] (weight norm_key[s]);   qn = norm of h[p][s] (weight norm_query[s])
//   g = (lane sum over j of kn[j] * qn[j], each term added as fmaf(kn, qn, sum)) / sqrtf(float(hid))
//   m = sqrtf(a < 1e-6f ? 1e-6f : a) with a = |g|;   g2 = g > 0 ? m : (g < 0 ? -m : 0)
//   o[j] = q4g_sigmoid(g2) * value[p][j];   gated[p][s][j] = o[j]
//   ring row (pos0 + p) % ring, stream s = norm of o (weight norm_conv[s])
// Grid: one block per position.
struct q4g_ple_gate_args {
    q4g_write_args write;      // write.h ([n_pos][STREAMS][hid]), write.hid and write.n_pos are valid in every mode
    const float *key;          // [n_pos][STREAMS][hid]  result of key_proj
    const float *value;        // [n_pos][hid]           result of value_proj
    const float *norm_key;     // [STREAMS][hid]
    const float *norm_query;   // [STREAMS][hid]
    const float *norm_conv;    // [STREAMS][hid]
    float *gated;              // [n_pos][STREAMS][hid]
    float *ring;               // [ring][STREAMS][hid]
    const int32_t *info;       // [0]: pos0
    int ring_rows;
    float eps;
};

// The convolution node: for every position p (token t = pos0 + p) and channel c < STREAMS * hid:
//   s = 0;  for j = 0 .. K - 1:  s = s + conv_w[c][j] * in(t - (K - 1 - j) * dil)[c]      (no fmaf)
//   out = gated[p][c] + q4g_silu(s);   h[p][c] = h[p][c] + out
// Grid: n_pos * ceil(STREAMS * hid / block_threads) blocks; one thread per (position, channel).
struct q4g_ple_conv_args {
    float *h;                  // [n_pos][STREAMS * hid]  in and out
    const float *gated;        // [n_pos][STREAMS * hid]
    const float *ring;         // [ring][STREAMS * hid]
    const float *conv_w;       // [STREAMS * hid][K]
    const int32_t *info;       // [0]: pos0
    int width;                 // STREAMS * hid
    int n_pos, taps, dilation, ring_rows;
};

// ---- the argmax node ---------------------------------------------------------------------------------------
//
// For every position p: the index of the largest logit, as Model::argmax of the host gives it. The order:
// key(v) = 0 for a NaN, else q4g_order_key(v) with -0 taken as +0; the index is the lowest i whose key is the
// largest; value[p] = logits[p][index]. (So a NaN is never chosen unless all are NaN, and equal values go to the
// lowest index, as a scan with `>` from index 0 gives for logits without NaN.)
// Grid: n_pos * blocks; block b of position p takes the logits [b * chunk, min(vocab, (b + 1) * chunk)) and
// writes its best (key, index) to part[p][b]; the last block of p to finish (a counter in `count`) takes the
// best of the parts, writes index and value and sets the counter to 0 again. The counters must be 0 before the
// launch.
constexpr int ARGMAX_MAX_BLOCKS = 64;
struct q4g_argmax_args {
    const float *logits;       // [n_pos][vocab]
    int vocab, n_pos;
    int blocks, chunk;         // blocks * chunk >= vocab, 1 <= blocks <= ARGMAX_MAX_BLOCKS
    uint32_t *part;            // [n_pos][ARGMAX_MAX_BLOCKS][2]: key, index
    uint32_t *count;           // [n_pos]
    int32_t *index;            // [n_pos]
    float *value;              // [n_pos]
};

// ---- the prefetch node ---------------------------------------------------------------------------------------
//
// Asks the L2 cache for the first weights of a later linear node, while a node with few blocks (a prep node,
// the state node) runs on the other multiprocessors: Step launches it on a second stream next to that node
// (q4g_rt.h, q4g_side_fork). It reads and writes nothing; it changes no result. Warp w of the grid takes the
// warps w, w + warps of the grid, .. of the linear node (block b, warp v of the block: number b * block_warps + v)
// and asks for the first `bytes_per_warp` bytes (whole lines of 128 bytes) of the weights that warp reads first:
// its segment of its tile (tiled parts) or its segment of its row (LIN_F16). Parts with a work list: the entry
// of the block as the list says at the time of the prefetch, or nothing when skip_lists is set (the list is
// written by the node that runs next to it).
struct q4g_prefetch_args {
    q4g_lin_args lin;     // after lin_finish
    int bytes_per_warp;   // >= 1
    int skip_lists;       // 1: parts with a work list are left out
};

namespace q4g {

// ---- host side ---------------------------------------------------------------------------------------------
// All pointers of the arguments: DEVICE memory for launch_*, host memory for twin_*. A launch_* function checks
// the arguments, launches one kernel and returns nullptr, or launches nothing and returns a text that says
// what is wrong. block_threads of a prep node is a multiple of 32 up to 1024 and does not change the result.

// A part for one matrix and the vectors 0 .. n_vec - 1.
q4g_lin_part lin_tiled_part(int kind, const uint8_t *tiles, int rows, int cols, const uint32_t *planes, const float *sx,
                            float *y, int n_vec, WorkSplit split);
q4g_lin_part lin_f16_part(const uint16_t *w, int rows, int cols, const float *x, float *y, int n_vec, int warps,
                          int segs = 1);
// The default `segs` of a LIN_F16 part: the largest power of two up to MAX_BLOCK_WARPS that leaves at least 256
// columns in a segment (8 terms per lane, one group of loads), at least 1.
int default_f16_segs(int cols);
// The default `warps` of a LIN_F16 part: as many as give at least 16 blocks, a multiple of segs, at most
// MAX_BLOCK_WARPS (at least segs).
int default_f16_warps(int rows, int n_vec, int segs = 1);
// Checks the parts and sets the fields that say which blocks do what. Call it once, before launch_linear.
// With the default splits a part has at least 16 blocks when its matrix has at least 16 tiles (tiled kinds) or
// at least 16 (row, vector) pairs (LIN_F16).
const char *lin_finish(q4g_lin_args &a);
// Bytes of weights that a part reads: of its matrix, or with a list of each matrix that an entry names.
size_t lin_weight_bytes(const q4g_lin_part &p);

const char *launch_linear(const q4g_lin_args &a);
// The process default of q4g_lin_args::multi and ::stage_kb (when they are 0). At the start: the variables
// Q4G_LIN_MULTI (1 auto, 2 legacy, 3 registers, 4 shared) and Q4G_LIN_STAGE_KB of the environment, read at the
// first launch, else LIN_MULTI_AUTO and LIN_STAGE_KB_DEFAULT. A value of 0 keeps the default it would replace.
void set_lin_multi_default(int multi, int stage_kb);
void lin_multi_default(int &multi, int &stage_kb);
// What launch_linear does with `a` (after lin_finish): 0 the kernel of one vector, 1 the multi-vector kernel;
// dyn_bytes = its dynamic shared memory per block; stage[k] = q4g_lin_part::stage of part k.
int lin_plan(const q4g_lin_args &a, size_t &dyn_bytes, int stage[LIN_MAX_PARTS]);
const char *launch_write(const q4g_write_args &a, int block_threads);
const char *launch_prep_a(const q4g_prep_a_args &a, int block_threads);
const char *launch_prep_b(const q4g_prep_b_args &a, int block_threads);
const char *launch_prep_c(const q4g_prep_c_args &a, int block_threads);
const char *launch_prep_d(const q4g_prep_d_args &a, int block_threads);
const char *launch_prep_e(const q4g_prep_e_args &a, int block_threads);

// nullptr, or why the nodes of the Gated DeltaNet do not serve these sizes.
const char *delta_sizes_error(const q4g_delta_sizes &d);
// The smallest block of the two nodes below: Dk and rep * Dv threads, rounded up to whole warps.
int delta_block_threads(const q4g_delta_sizes &d);
// block_threads of these two: a multiple of 32 in delta_block_threads .. 1024; it does not change the result.
const char *launch_delta(const q4g_delta_args &a, int block_threads);
const char *launch_commit(const q4g_commit_args &a, int block_threads);
// Grid of launch_commit: n_layers * Hk blocks, then attn_layers blocks when the raw keys move.
int commit_blocks(const q4g_commit_args &a);

// nullptr, or why the nodes of the sparse attention do not serve these sizes.
const char *attn_sizes_error(const q4g_attn_sizes &a);
int attn_max_groups(const q4g_attn_sizes &a);   // max_tokens / R (0 for sizes of zeros)
int attn_score_blocks(const q4g_attn_sizes &a);
int attn_span(const q4g_attn_sizes &a);         // B * R + R - 1: the most tokens of a query
// The default chunk of the attend node: max(ceil(span / ATTN_CHUNKS), min(span, ATTN_MIN_CHUNK)).
int attn_default_chunk(const q4g_attn_sizes &a);
int attn_chunks(const q4g_attn_sizes &a, int chunk);   // ceil(span / chunk)
size_t attn_part_floats(const q4g_attn_sizes &a);      // H * ATTN_CHUNKS * (D + 4) (0 for sizes of zeros)
// block_threads of the four nodes: a multiple of 32 up to 1024; it does not change the result.
const char *launch_attn_prep(const q4g_attn_prep_args &a, int block_threads);
const char *launch_attn_scores(const q4g_attn_scores_args &a, int block_threads);
// All positions of a wide step (n_pos up to WIDE_MAX_POS, info of its first chunk, scores [n_pos][max_tokens / R]) in
// one launch: the same values as the launches per chunk of 8.
// attn_scores_wide_prepare(): once before the first launch_attn_scores_wide and outside the record of a graph (it
// allows the shared memory of the tiled kernel; without it the launch takes the kernel per chunk, with any n_pos).
const char *attn_scores_wide_prepare();
const char *launch_attn_scores_wide(const q4g_attn_scores_args &a, int block_threads);
const char *launch_attn_select_wide(const q4g_attn_select_args &a, int block_threads);
const char *launch_attn_select(const q4g_attn_select_args &a, int block_threads);
const char *launch_attn_attend(const q4g_attn_attend_args &a, int block_threads);

// The prefetch node: grid `blocks` blocks of block_threads threads (a multiple of 32 up to 1024).
const char *launch_prefetch(const q4g_prefetch_args &a, int blocks, int block_threads);

// The n-gram layer: block_threads a multiple of 32 up to 1024; it does not change the result.
const char *launch_ple_gate(const q4g_ple_gate_args &a, int block_threads);
const char *launch_ple_conv(const q4g_ple_conv_args &a, int block_threads);
// The rows of the ring that the nodes of the n-gram layer need: (taps - 1) * dilation + MAX_VEC.
int ple_ring_rows(int taps, int dilation);
// The argmax node: block_threads a multiple of 32 up to 1024. argmax_split sets blocks and chunk for a vocabulary.
void argmax_split(int vocab, int &blocks, int &chunk);
const char *launch_argmax(const q4g_argmax_args &a, int block_threads);
// The key of the order of the argmax node (above).
uint32_t argmax_key(float v);

void twin_linear(const q4g_lin_args &a);   // a after lin_finish
void twin_write(const q4g_write_args &a);
void twin_prep_a(const q4g_prep_a_args &a);
void twin_prep_b(const q4g_prep_b_args &a);
void twin_prep_c(const q4g_prep_c_args &a);
void twin_prep_d(const q4g_prep_d_args &a);
void twin_prep_e(const q4g_prep_e_args &a);
void twin_delta(const q4g_delta_args &a);
void twin_commit(const q4g_commit_args &a);
void twin_attn_prep(const q4g_attn_prep_args &a);
void twin_attn_scores(const q4g_attn_scores_args &a);
void twin_attn_select(const q4g_attn_select_args &a);
void twin_attn_attend(const q4g_attn_attend_args &a);
void twin_ple_gate(const q4g_ple_gate_args &a);
void twin_ple_conv(const q4g_ple_conv_args &a);
void twin_argmax(const q4g_argmax_args &a);   // index and value; part and count are not touched

}  // namespace q4g
