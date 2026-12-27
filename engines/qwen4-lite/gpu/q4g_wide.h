// q4g_wide.h: the wide prompt step: a block of up to WIDE_MAX_POS positions that reads each matrix of a layer
// ONCE for all of its positions (the dense matrices) and each expert matrix once for all positions that chose it,
// while the parts that run position after position (the Gated DeltaNet state, the sparse attention and its cache,
// the convolution ring of the n-gram layer) run in chunks of at most MAX_VEC positions, in order, each chunk kept
// at once. Host code only (the nodes: q4g_wide_nodes.h).
//
// The result is that of the step of q4g_step.h run on the same chunks one after the other with keep_block, BIT FOR
// BIT: every node of a position computes the same float32 operations in the same order (q4g_nodes.h: the result of
// a position does not depend on the block, but in the state node and the attention, which run here on the same
// chunks with the same kept state before them). Only the order of the nodes changes: layer by layer for the whole
// block instead of chunk by chunk for all layers. tests/test_wide.cpp checks it.
//
// The nodes of a layer of a wide step (C chunks, B positions):
//   linear nodes        one launch for the B positions (launch_linear_wide, q4g_wide_nodes.h): a tiled matrix is read
//                       once per block of MAX_VEC vectors (the passes run side by side: the L2 cache); an expert
//                       matrix once per entry of at most MAX_VEC vectors (the group node); binary16 rows per vector
//   prep A, B, C, E, the write: one launch for the B positions (the kernels of q4g_prep.cuh: one block per
//                       position or per vector, no state)
//   prep D              per chunk (its router block holds MAX_VEC positions), then the group node: the work list of
//                       the B positions
//   delta.state         per chunk, keep = 1, on the rows of the block in a buffer of the step (q4g_copy_args moves
//                       the kept rows in before the first chunk and out after the last)
//   attn prep, scores, select, attend: per chunk, keep = 1, with the number of kept tokens and the angles of the
//                       chunk (begin_block writes one row per chunk)
//   n-gram gate and convolution: per chunk (the ring has room for MAX_VEC positions after the taps)
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "q4g_nodes.h"
#include "q4g_state.h"
#include "q4g_step.h"
#include "q4g_wide_nodes.h"

namespace q4g {

// The buffers of a wide step: X(type, name, values per position, values on top), as Q4G_STEP_BUFFERS. Split into
// core buffers (always allocated), digit-plane buffers (only for the integer read path), and attn_part (skipped
// when Form 8 handles attention).
#define Q4G_WIDE_CORE_BUFFERS(X)                                                                             \
    X(float, h, q4g::STREAMS * s.hidden, 0)                                                                  \
    X(float, normed, q4g::STREAMS * s.hidden, 0)                                                             \
    X(float, down_raw, s.rank, 0)                                                                            \
    X(float, inject_raw, q4g::STREAMS, 0)                                                                    \
    X(float, d, s.rank, 0)                                                                                   \
    X(float, inject, q4g::STREAMS, 0)                                                                        \
    X(float, u, q4g::STREAMS * s.hidden, 0)                                                                  \
    X(float, x, s.hidden, 0)                                                                                 \
    X(float, y, s.hidden, 0)                                                                                 \
    X(float, delta_rows, q4g::wide_conv_dim(s), (s.delta.taps > 0 ? s.delta.taps - 1 : 0) * q4g::wide_conv_dim(s)) \
    X(float, delta_z, s.delta.value_heads * s.delta.value_dim, 0)                                            \
    X(float, delta_a, s.delta.value_heads, 0)                                                                \
    X(float, delta_b, s.delta.value_heads, 0)                                                                \
    X(float, delta_gated, s.delta.value_heads * s.delta.value_dim, 0)                                        \
    X(float, delta_qs, s.delta.key_heads * s.delta.key_dim, 0)                                               \
    X(float, delta_ks, s.delta.key_heads * s.delta.key_dim, 0)                                               \
    X(float, delta_pair, 0, q4g::wide_chunks(n_pos) * s.delta.key_heads * q4g::MAX_VEC * q4g::MAX_VEC)        \
    X(float, delta_decay_all, s.delta.value_heads, 0)                                                        \
    X(float, delta_beta_all, s.delta.value_heads, 0)                                                         \
    X(float, delta_o, s.delta.value_heads * s.delta.value_dim, 0)                                            \
    X(float, delta_v, s.delta.value_heads * s.delta.value_dim, 0)                                            \
    X(float, router, s.experts, 0)                                                                           \
    X(float, gate, 1, 0)                                                                                     \
    X(float, sh_gate, s.shared_width, 0)                                                                     \
    X(float, sh_up, s.shared_width, 0)                                                                       \
    X(float, probs, s.experts, 0)                                                                            \
    X(int32_t, sel, q4g::TOP_K, 0)                                                                           \
    X(float, weight, q4g::TOP_K, 0)                                                                          \
    X(int32_t, chunk_list, 0, q4g::wide_chunks(n_pos) * q4g::LIST_INTS)                                      \
    X(int32_t, list, 0, q4g::wide_step_list_ints(n_pos, s.experts))                                          \
    X(float, sh_act, s.shared_width, 0)                                                                      \
    X(float, gu, q4g::TOP_K * 2 * s.width, 0)                                                                \
    X(float, act, q4g::TOP_K * s.width, 0)                                                                   \
    X(float, out, q4g::TOP_K * s.hidden, 0)                                                                  \
    X(float, sh_out, s.hidden, 0)                                                                            \
    X(float, attn_qg, 2 * s.attn.heads * s.attn.head_dim, 0)                                                 \
    X(float, attn_k, s.attn.kv_heads * s.attn.head_dim, 0)                                                   \
    X(float, attn_v, s.attn.kv_heads * s.attn.head_dim, 0)                                                   \
    X(float, attn_iqk, (s.attn.idx_heads + 1) * s.attn.idx_dim, 0)                                           \
    X(float, attn_q, s.attn.heads * s.attn.head_dim, 0)                                                      \
    X(float, attn_iq, s.attn.idx_heads * s.attn.idx_dim, 0)                                                  \
    X(float, attn_scores, 0, q4g::wide_chunks(n_pos) * q4g::MAX_VEC * q4g::attn_max_groups(s.attn))          \
    X(int32_t, attn_groups, s.attn.budget, 0)                                                                \
    X(float, attn_out, s.attn.heads * s.attn.head_dim, 0)                                                    \
    X(uint32_t, attn_count, s.attn.heads > 0 ? s.attn.kv_heads : 0, 0)                                       \
    X(int32_t, attn_info, 0, s.attn.heads > 0 || s.ple_dim > 0 ? 4 * q4g::wide_chunks(n_pos) : 0)            \
    X(float, attn_rope, 0, s.attn.heads > 0 ? q4g::wide_chunks(n_pos) * q4g::wide_rope_floats(s) : 0)       \
    X(float, ple_key, s.ple_dim > 0 ? q4g::STREAMS * s.hidden : 0, 0)                                        \
    X(float, ple_value, s.ple_dim > 0 ? s.hidden : 0, 0)                                                     \
    X(float, ple_gated, s.ple_dim > 0 ? q4g::STREAMS * s.hidden : 0, 0)

#define Q4G_WIDE_PLANE_BUFFERS(X)                                                                            \
    X(uint32_t, normed_p8, q4g::STREAMS * s.hidden, 0)                                                       \
    X(float, normed_sx, 1, 0)                                                                                \
    X(uint32_t, d_p8, s.rank, 0)                                                                             \
    X(float, d_sx, 1, 0)                                                                                     \
    X(uint32_t, x_p8, s.hidden, 0)                                                                           \
    X(uint32_t, x_p4, s.hidden, 0)                                                                           \
    X(float, x_sx, 1, 0)                                                                                     \
    X(uint32_t, delta_gated_p8, s.delta.value_heads * s.delta.value_dim, 0)                                  \
    X(float, delta_gated_sx, 1, 0)                                                                           \
    X(uint32_t, sh_act_p8, s.shared_width, 0)                                                                \
    X(float, sh_act_sx, 1, 0)                                                                                \
    X(uint32_t, act_p4, q4g::TOP_K * s.width, 0)                                                             \
    X(float, act_sx, q4g::TOP_K, 0)                                                                          \
    X(uint32_t, attn_out_p8, s.attn.heads * s.attn.head_dim, 0)                                              \
    X(float, attn_out_sx, s.attn.heads > 0 ? 1 : 0, 0)                                                       \
    X(uint32_t, ple_rows_p8, s.ple_dim, 0)                                                                   \
    X(float, ple_rows_sx, s.ple_dim > 0 ? 1 : 0, 0)

#define Q4G_WIDE_ATTN_PART_BUFFERS(X)                                                                        \
    X(float, attn_part, q4g::attn_part_floats(s.attn), 0)

#define Q4G_WIDE_BUFFERS(X)                                                                                  \
    Q4G_WIDE_CORE_BUFFERS(X)                                                                                 \
    Q4G_WIDE_PLANE_BUFFERS(X)                                                                                \
    Q4G_WIDE_ATTN_PART_BUFFERS(X)

inline int wide_conv_dim(const StepShape &s) {
    return 2 * s.delta.key_heads * s.delta.key_dim + s.delta.value_heads * s.delta.value_dim;
}
// The work list of a wide step: room for any layout (q4g_wide_nodes.h: 8, 16 or 32 vectors per entry).
inline int wide_step_list_ints(int n_pos, int experts) {
    const int a = wide_list_ints(n_pos, experts), b = gemm_list_ints(n_pos, experts), c = fread_list_ints(n_pos, experts);
    const int ab = a > b ? a : b;
    return ab > c ? ab : c;
}
inline int wide_chunks(int n_pos) { return (n_pos + MAX_VEC - 1) / MAX_VEC; }
// The table of the angles of one chunk (q4g_attn_prep_args::rope): R - 1 + MAX_VEC rows of 2 F floats, plus one.
inline int wide_rope_floats(const StepShape &s) { return (s.attn.ratio - 1 + MAX_VEC) * 2 * s.attn.rot_half + 1; }

struct WideBuffers {
#define X(type, name, per_position, on_top) type *name;
    Q4G_WIDE_BUFFERS(X)
#undef X
};

// A wide step: n_pos (1 .. WIDE_MAX_POS) positions after the kept sequence of `state`, in chunks of MAX_VEC (the
// last chunk with the rest), kept at once. No final head: the streams of every position are in dev.h after
// add_write (Model reads the last positions with its own steps). The interface follows Step; its nodes are all
// device nodes (no host operation).
class WideStep {
  public:
    // share: nullptr, or a step of the same shape and state with at least n_pos positions whose buffers this step
    // uses (it allocates none; `share` must live longer). twins: false skips host shadow buffers and aliases
    // disjoint phase scratch inside a single arena (`ext_arena` when supplied and large enough, else owned).
    // read_float_override: -1 = auto (Q4G_READ_PATH, default 1 float), 0 = integer, 1 = float.
    WideStep(const StepShape &shape, int n_pos, SeqState *state, const WideStep *share = nullptr, bool twins = true,
             int read_float_override = -1, void *ext_arena = nullptr, size_t ext_arena_bytes = 0);
    ~WideStep();
    // Device bytes needed by the shared phase-aliased scratch arena for (shape, n_pos) when twins == false.
    static size_t shared_arena_bytes(const StepShape &shape, int n_pos);
    WideStep(const WideStep &) = delete;
    WideStep &operator=(const WideStep &) = delete;
    const char *error() const { return error_; }
    bool twins() const { return twins_; }
    int n_pos() const { return n_pos_; }
    int chunks() const { return static_cast<int>(chunks_.size()); }

    const char *add_delta_layer(const LayerWeights &dev, const LayerWeights &host, const DeltaWeights &delta_dev,
                                const DeltaWeights &delta_host);
    const char *add_attn_layer(const LayerWeights &dev, const LayerWeights &host, const AttnWeights &attn_dev,
                               const AttnWeights &attn_host);
    // An n-gram layer before the next layer; dev.rows / host.rows: [n_pos][ple_dim].
    const char *add_ple(const PleWeights &dev, const PleWeights &host);
    // The pending write as a node of its own (afterwards h holds the complete streams).
    const char *add_write();
    // A copy from pinned host memory to device memory in the order of the nodes (as Step::add_upload).
    const char *add_upload(std::string name, void *dev_dst, void *host_dst, const void *pinned_src, size_t bytes);
    // Optional DFlash2 hidden-state tap (as Step::set_aux_tap).
    void set_aux_tap(float *aux_dev, float *aux_host, const std::vector<int> &tap_layers);

    const std::vector<Node> &nodes() const { return nodes_; }
    const char *run_kernels();   // begin_block, the nodes (one CUDA graph when `graph`); does not wait
    const char *run_twins();     // begin_block, every twin in order
    // The positions of every chunk (its pos0, and the angles of its rotation) into attn_info [chunks][4] and
    // attn_rope [chunks][wide_rope_floats] of both memories.
    const char *begin_block();

    WideBuffers dev, host;
    struct Buffer {
        const char *name;
        size_t bytes;
        void *dev, *host;
    };
    const std::vector<Buffer> &buffers() const { return buffers_; }
    size_t owned_device_bytes() const { return owned_dev_bytes_; }
    bool upload();
    // The name of the first buffer whose device bytes are not its host bytes, then of the state of the sequence.
    const char *first_difference();

    // Options as those of Step, read when a node is added (they change no result). The variables Q4G_LIN_AHEAD,
    // Q4G_ATTN_THREADS, Q4G_GRAPH and Q4G_F16_SEGS of the environment set the start values as in Step
    // (Q4G_F16_SEGS changes the order of the binary16 sums: the same value as the steps it is compared with).
    int lin_ahead = 1;
    int lin_multi = 0;
    int lin_stage_kb = 0;
    int attn_threads = 256;
    int f16_segs = 0;
    // 1 (the default): the linear nodes are matrix nodes (q4g_gemm_args: a block holds 128 rows and up to 16
    // vectors) and the expert list has entries of GEMM_ENTRY_VEC; 0: the node of q4g_wide.cuh (passes of 8
    // vectors). The same bits. Variable Q4G_WIDE_GEMM. Read when a node is added.
    int gemm = 1;
    // Forms of the matrix node (no change of a value; bench_step compares them; q4g_gemm_args): gemm_vec_i8 16 or
    // 24 vectors per block of a dense LIN_I8T part (Q4G_WIDE_GEMM_VEC_I8); gemm_tiles 1 to 4 tiles per warp (default 4: lin_down 65.6 to 50.3 ms with 2, 42.8 ms with 4 on the board) for
    // matrices of up to 1,024 columns (Q4G_WIDE_GEMM_TILES).
    int gemm_vec_i8 = 16;
    int gemm_tiles = 4;
    // 1 (the default): prep D of all positions in one launch (launch_prep_d_wide); 0: one launch per chunk. The
    // same bits. Variable Q4G_WIDE_PREP_D.
    int prep_d_wide = 1;
    // 2 (the default): the Gated DeltaNet state in three launches per layer (q4g_delta_split.cuh: keys and products
    // of all chunks in parallel, the serial values kernel with delta_cols value columns per block, 128 (default, one
    // value head) or 32, then the norm and gate of all positions in parallel; board: 34.0 to 24.0 ms at 128
    // positions); 1: all chunks in one launch (launch_delta_wide); 0: one launch per chunk. The same bits.
    // Variables Q4G_WIDE_DELTA and Q4G_WIDE_DELTA_COLS.
    int delta_wide = 2;
    int delta_cols = 128;
    // 1 (the default): the attend node of an attention layer in one launch for all positions (after prep, scores
    // and select of every chunk; launch_attn_attend_wide); 0: one launch per chunk. The same bits (a position reads
    // only the cache rows of its own and earlier tokens, which the later chunks do not change). Q4G_WIDE_ATTEND.
    int attend_wide = 1;
    // The wide attend node's form (Q4G_WIDE_ATTEND_SUM): 0 (exact Form 0), 4 (dense three-kernel Form 4), or 8
    // (default: fused single-kernel Form 8 with Form 4 bits; falls back to Form 4 / Form 0 for shapes it does not fit).
    int attend_sum = 8;
    // 1 (default): the score node and the select node of an attention layer in one launch each for all positions,
    // after the prep of every chunk (launch_attn_scores_wide, launch_attn_select_wide); 0: one launch per chunk.
    // Only with attend_wide. Q4G_WIDE_SCORES.
    int scores_wide = 1;
    int attend_positions = 1;
    // false: an attention layer added from now on has no scores and no select node. Only for a step whose every
    // position has at most `budget` complete groups ((kept tokens + n_pos) / ratio <= budget): the attend node then
    // takes all tokens of every position and never reads the group list (q4g_nodes.h, the attend node). The same
    // values; the caller checks the condition at every run (q4g_model.cpp run_wide).
    bool attn_select = true;
    // The float read path (q4g_fread.h; Q4G_READ_PATH=float|int): 1 (default): the tiled parts of every linear node
    // are float nodes (binary16 tensor-core products on the float32 activations), the digit-plane nodes and buffers
    // are omitted; 0: exact integer path. fread_vec: vectors of a dense batch, 16 / 32 / 64, or 0: chosen per node
    // (q4g_fread.cpp) (Q4G_FREAD_VEC). Read when a node is added.
    int read_float = 1;
    int fread_vec = 0;
    // With read_float: 1 (the default): the binary16 matrices (router, shared gate, inject, in_a / in_b, the indexer)
    // on the tensor core as well; 0: the exact binary16 matrix node of the integer path. Q4G_FREAD_F16.
    int fread_f16 = 1;
    // With read_float: 1: x as two binary16 terms (q4g_fread_part::split; about 22 bits, twice the tensor-core
    // work); 0 (the default): one binary16 term. Q4G_FREAD_SPLIT.
    int fread_split = 0;
    // Ints of one entry of the expert list (dev.list) for the active read path / matrix node.
    int list_entry_ints() const { return read_float != 0 ? FREAD_ENTRY_INTS : gemm != 0 ? GEMM_ENTRY_INTS : LIST_ENTRY_INTS; }
    bool graph = true;
    static constexpr uint32_t kMarker = 0xffc12345u;

    // Bytes of weights that the linear nodes read once (dense matrices; the experts not counted).
    size_t weight_bytes() const;

  private:
    struct Chunk {
        int first, count;
    };
    template <typename Args, typename Launch, typename Twin>
    void add(std::string name, const Args &on_dev, const Args &on_host, Launch launch, Twin twin);
    const char *add_linear(std::string name, q4g_lin_args on_dev, q4g_lin_args on_host);
    const char *add_gemm(std::string name, const q4g_lin_args &lin_dev, const q4g_lin_args &lin_host);
    // The float read path (q4g_fread.cpp).
    const char *add_fread(std::string name, const q4g_lin_args &lin_dev, const q4g_lin_args &lin_host);
    const char *ensure_planes();
    const char *ensure_attn_part();
    q4g_lin_part tiled_part(int kind, const uint8_t *w, int rows, int cols, const uint32_t *planes, const float *sx,
                            const float *x_float, float *y, int n_vec) const;
    const char *add_read(const std::string &name, const HcWeights &on_dev, const HcWeights &on_host, bool x_s8, bool x_s4);
    const char *add_mlp(const std::string &name, const LayerWeights &on_dev, const LayerWeights &on_host);
    const char *add_copy(std::string name, const float *src_dev, float *dst_dev, const float *src_host, float *dst_host, size_t count);
    const char *add_planes(std::string name, const float *x_dev, const float *x_host, int cols, int mode, uint32_t *planes_dev,
                           uint32_t *planes_host, float *sx_dev, float *sx_host, int threads);
    WideBuffers from(const WideBuffers &b, int first) const;
    int threads_for(int values, int least_warps) const;
    q4g_lin_part f16_part(const uint16_t *w, int rows, int cols, const float *x, float *y, int n_vec) const;
    q4g_write_args write_args(const WideBuffers &b, int mode, int count) const;
    const char *prepare_block();
    const char *begin_copies();
    bool uses_positions() const { return begin_pinned_ != nullptr && (n_attn_ > 0 || n_ple_ > 0); }

    StepShape shape_;
    int n_pos_;
    std::vector<Chunk> chunks_;
    const char *error_ = nullptr;
    int pending_ = WRITE_NONE;
    int n_layers_ = 0, n_delta_ = 0, n_attn_ = 0, n_ple_ = 0;
    SeqState *state_;
    void *begin_pinned_ = nullptr;   // [chunks][4] int32 info, then [chunks] tables of the angles
    size_t info_bytes_ = 0, rope_bytes_ = 0;
    std::vector<Node> nodes_;
    q4g_graph *graph_ = nullptr;
    bool graph_made_ = false, begin_in_graph_ = false, launched_ = false;
    int runs_ = 0;   // launches so far: the graph is recorded at the second (Q4G_WIDE_GRAPH_AFTER), a size used once has none
    unsigned long long launch_epoch_ = 0;
    std::vector<Buffer> buffers_;
    std::vector<void *> owned_dev_;
    size_t owned_dev_bytes_ = 0;
    bool owns_ = true;   // false: the buffers are those of the `share` step
    bool twins_ = true;
    bool planes_allocated_ = false;
    bool attn_part_allocated_ = false;
    std::vector<std::unique_ptr<unsigned char[]>> host_memory_;
    float *aux_dev_ = nullptr;
    float *aux_host_ = nullptr;
    std::vector<int> tap_layers_;
};

}  // namespace q4g
