// q4g_step.h: one decoding step of the model as a list of nodes (q4g_nodes.h), and its two executors: the
// kernels on device memory and the twins on host memory. Host code only.
//
// A Step owns the buffers of a block of n_pos positions, each one twice: in device memory and in host memory.
// add_delta_layer, add_attn_layer, add_layer and add_final_head append the nodes of the model's parts in the
// order of the model; the node list is fixed after that. run_kernels launches the list with no host work between two nodes
// (but for the host operation below); run_twins computes the same list with the scalar twins, bit for bit the
// same buffers.
//
// Every part of the model is nodes: the hyper-connection read and write, the Gated DeltaNet, the sparse
// attention, the mixture of experts, the final mixer and the LM head. add_layer, with a host function in the
// place of the operation of the layer, stays as a tool of the tests. README.md says how to add a node.
//
// A step with Gated DeltaNet or sparse-attention layers is bound to the state of one sequence (q4g_state.h):
// the nodes of these layers read the kept state and write the rows, the update terms, the keys and values of
// the block behind it. After the step, SeqState::commit_kernels (or commit_twins) keeps the first k positions
// of the block. A step made with keep_block keeps all positions of its block itself, in its state nodes: no
// commit follows it. The sparse attention reads the number of kept tokens and a table of the angles of the
// rotation from device memory: begin_block writes them (run_kernels and run_twins call it first).
//
// The nodes of a layer, in order ("L3." and so on before each name):
//   attn.prep_a           the pending write of the layer before; norm of H; planes
//   attn.lin_down_inject  matrices `down` and `inject` of the first read
//   attn.prep_b           d and inject
//   attn.lin_up           matrix `up`
//   attn.prep_c           x
//   then, in a Gated DeltaNet layer:
//     delta.lin_in        matrices `in_qkv` (into the rows of the state), `in_z`, `in_a`, `in_b`
//     delta.state         the state node: the input of the last matrix for every position; the update terms
//     delta.planes        planes of that input
//     delta.lin_out       matrix `out`: y
//   or, in a sparse-attention layer:
//     attn.lin_qkv        matrices `q` (queries and gates), `k`, `v`, `idx_qk` (indexer queries and raw key)
//     attn.prep           norms and rotation; keys and values into the cache; the keys of the groups that
//                         become complete; the raw keys
//     attn.scores         the scores of the groups (positions with more complete groups than the budget)
//     attn.select         the groups of the highest scores
//     attn.attend         the attention of every query head, the gate
//     attn.planes         planes of its result
//     attn.lin_o          matrix `o`: y
//   or, in a layer with a host function (a tool of the tests):
//     attn.operation      the host function: y from x
//   mlp.prep_a            the write of y; norm of H; planes
//   mlp.lin_down_inject, mlp.prep_b, mlp.lin_up, mlp.prep_c      the second read; x with both kinds of planes
//   moe.lin_route_shared  router, gate of the shared expert, `gate` and `up` of the shared expert
//   moe.prep_d            routing, work list, activation of the shared expert
//   moe.lin_gate_up       `gate_up` of every expert in use
//   moe.prep_e            activations of the experts
//   moe.lin_down          `down` of every expert in use, `down` of the shared expert
// The write of the mixture of experts stays pending: the first node of the next layer or of the final head
// does it, or add_write makes it a node.
// The nodes of the final head: head.prep_a, head.lin_down, head.prep_b, head.lin_up, head.prep_c,
// head.lin_lm_head.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "q4g_nodes.h"
#include "q4g_state.h"

struct q4g_graph;   // q4g_rt.h

namespace q4g {

struct StepShape {
    int hidden;         // values of one residual stream
    int streams;        // residual streams: STREAMS, nothing else
    int rank;           // rank of the hyper-connections
    int experts;        // TOP_K .. MAX_EXPERTS
    int top_k;          // experts of a position: TOP_K, nothing else. Their weights are renormalised over the top_k.
    int width;          // inner width of an expert
    int shared_width;   // inner width of the shared expert
    int vocab;
    float eps;          // of the RMS norm
    q4g_delta_sizes delta;   // the Gated DeltaNet; all zero in a shape without such layers
    int gate_sigmoid;   // the gate of its output: 1 sigmoid(z), 0 silu(z)
    q4g_attn_sizes attn{};   // the sparse attention; all zero in a shape without such layers
    const float *inv_freq = nullptr;   // its rotation: attn.rot_half frequencies in host memory (as Hparams::inv_freq)
    int ple_dim = 0;         // the n-gram layers: values of the table rows of a position (0: no such layers)
    int ple_taps = 0;        // their convolution: taps and dilation
    int ple_dilation = 0;
};
// hidden, rank, width, shared_width and delta.value_heads * delta.value_dim are multiples of 128: each is the
// column count of a matrix in tiles.

// nullptr, or why the nodes do not serve this shape and block size.
const char *check_shape(const StepShape &shape, int n_pos);

// Weights as the nodes read them. Tile data (q4g_tiles.h) starts at a multiple of 16 bytes.
struct HcWeights {
    const float *norm1p;      // float32 [STREAMS][hidden]: 1 + the weight of the norm
    const uint8_t *down;      // i8t, rank x (STREAMS * hidden)
    const uint16_t *inject;   // binary16 [STREAMS][STREAMS * hidden]; nullptr in the final mixer
    const uint8_t *up;        // i8t, (STREAMS * hidden) x rank
};

struct MoeWeights {
    const uint16_t *router;        // binary16 [experts][hidden]
    const uint16_t *shared_gate;   // binary16 [hidden]
    const uint8_t *sh_gate;        // i8t, shared_width x hidden
    const uint8_t *sh_up;          // i8t, shared_width x hidden
    const uint8_t *sh_down;        // i8t, hidden x shared_width
    const uint8_t *gate_up;        // i4t (or i8t: gate_up_i8), one matrix (2 * width) x hidden per expert: rows [0, width) gate, then up
    const uint8_t *down;           // i4t (or i8t: down_i8), one matrix hidden x width per expert
    size_t gate_up_stride;         // bytes from the matrix of an expert to that of the next one
    size_t down_stride;
    bool gate_up_i8 = false;       // the bank `gate_up` is i8t (a layer whose policy gives the expert gate_up matrices 8 bits)
    bool down_i8 = false;          // the bank `down` is i8t (a file whose policy gives the expert down matrices 8 bits)
};

struct LayerWeights {
    HcWeights attn_hc, mlp_hc;
    MoeWeights moe;
};

// The Gated DeltaNet of a layer. key_all, val_all, conv_dim, Hv, Dv, K: see q4g_nodes.h.
struct DeltaWeights {
    const uint8_t *in_qkv;    // i8t, conv_dim x hidden
    const uint8_t *in_z;      // i8t, val_all x hidden
    const uint16_t *in_a;     // binary16 [Hv][hidden]
    const uint16_t *in_b;     // binary16 [Hv][hidden]
    const uint8_t *out;       // i8t, hidden x val_all
    const float *conv;        // float32 [conv_dim][K]
    const float *a_log;       // float32 [Hv]
    const float *dt_bias;     // float32 [Hv]
    const float *norm_w;      // float32 [Dv]
};

// The sparse attention of a layer. q_dim, kv_dim, Hi, Di: see q4g_nodes.h.
struct AttnWeights {
    const uint8_t *q;          // i8t, (2 * q_dim) x hidden: per head the query rows, then the gate rows
    const uint8_t *k;          // i8t, kv_dim x hidden
    const uint8_t *v;          // i8t, kv_dim x hidden
    const uint16_t *idx_qk;    // binary16 [(Hi + 1) * Di][hidden]: the queries of the indexer, then its key
    const uint8_t *o;          // i8t, hidden x q_dim
    const float *q_norm1p;     // float32 [D]: 1 + the weight of the norm
    const float *k_norm1p;     // float32 [D]
    const float *iq_norm1p;    // float32 [Di]
    const float *ik_norm1p;    // float32 [Di]
};

struct HeadWeights {
    HcWeights mixer;
    const uint8_t *lm_head;   // i8t, vocab x hidden
};

// An n-gram layer (q4g_nodes.h). The caller owns `rows` and `ring` (in the memory of the side: device or host).
struct PleWeights {
    const uint8_t *key_proj;      // i8t, (STREAMS * hidden) x ple_dim
    const uint8_t *value_proj;    // i8t, hidden x ple_dim
    const float *norm_key1p;      // float32 [STREAMS][hidden]: 1 + the weight of the norm
    const float *norm_query1p;    // float32 [STREAMS][hidden]
    const float *norm_conv1p;     // float32 [STREAMS][hidden]
    const float *conv;            // float32 [STREAMS * hidden][ple_taps]
    const float *rows;            // [n_pos][ple_dim]: the table rows of the positions of the block (input)
    float *ring;                  // [ple_ring_rows][STREAMS * hidden]: the inputs of the convolution; zeros (or
                                  // anything) at the start of a sequence: rows of tokens < 0 are never read
};

// The buffers of a step: X(type, name, values per position, values on top). `s` is the StepShape.
//   h                         the residual streams [STREAMS][hidden]: the state that the caller sets and the
//                             writes update
//   normed, down_raw, inject_raw, d, inject, u, x, y              a hyper-connection read (q4g_nodes.h) and the
//                             output y of the operation; *_p8, *_p4: PLANES_S8, PLANES_S4; *_sx: their scale
//   delta_z, delta_a, delta_b                                     results of delta.lin_in ([Hv][Dv], [Hv], [Hv])
//   delta_gated                                                   result of delta.state: the input of `out`
//   router, gate, sh_gate, sh_up                                  results of moe.lin_route_shared
//   probs, sel, weight, list, sh_act                              results of moe.prep_d
//   gu, act                                                       experts: [TOP_K][..] per position
//   out, sh_out                                                   results of moe.lin_down
//   logits                                                        [vocab]
//   attn_qg, attn_k, attn_v, attn_iqk                             results of attn.lin_qkv
//   attn_q, attn_iq                                               queries after norm and rotation
//   attn_scores, attn_groups                                      results of attn.scores and attn.select
//   attn_out, attn_out_p8, attn_out_sx                            result of attn.attend: the input of `o`
//   attn_part, attn_count                                         attn.attend: the records of its chunks and its
//                                                                 counters (0 between launches)
//   attn_info, attn_rope                                          pos0 and the table of the angles (begin_block);
//                                                                 attn_info also for the n-gram layers
//   ple_rows_p8, ple_rows_sx, ple_key, ple_value, ple_gated       an n-gram layer: planes of its table rows, the
//                                                                 results of its matrices, the gated value
//   argmax_part, argmax_count, argmax_index, argmax_value         the argmax node: its parts and counters (0
//                                                                 between launches), the index and the logit
#define Q4G_STEP_BUFFERS(X)                                                                                  \
    X(float, h, q4g::STREAMS * s.hidden, 0)                                                                  \
    X(float, normed, q4g::STREAMS * s.hidden, 0)                                                             \
    X(uint32_t, normed_p8, q4g::STREAMS * s.hidden, 0)                                                       \
    X(float, normed_sx, 1, 0)                                                                                \
    X(float, down_raw, s.rank, 0)                                                                            \
    X(float, inject_raw, q4g::STREAMS, 0)                                                                    \
    X(float, d, s.rank, 0)                                                                                   \
    X(uint32_t, d_p8, s.rank, 0)                                                                             \
    X(float, d_sx, 1, 0)                                                                                     \
    X(float, inject, q4g::STREAMS, 0)                                                                        \
    X(float, u, q4g::STREAMS * s.hidden, 0)                                                                  \
    X(float, x, s.hidden, 0)                                                                                 \
    X(uint32_t, x_p8, s.hidden, 0)                                                                           \
    X(uint32_t, x_p4, s.hidden, 0)                                                                           \
    X(float, x_sx, 1, 0)                                                                                     \
    X(float, y, s.hidden, 0)                                                                                 \
    X(float, delta_z, s.delta.value_heads * s.delta.value_dim, 0)                                            \
    X(float, delta_a, s.delta.value_heads, 0)                                                                \
    X(float, delta_b, s.delta.value_heads, 0)                                                                \
    X(float, delta_gated, s.delta.value_heads * s.delta.value_dim, 0)                                        \
    X(uint32_t, delta_gated_p8, s.delta.value_heads * s.delta.value_dim, 0)                                  \
    X(float, delta_gated_sx, 1, 0)                                                                           \
    X(float, router, s.experts, 0)                                                                           \
    X(float, gate, 1, 0)                                                                                     \
    X(float, sh_gate, s.shared_width, 0)                                                                     \
    X(float, sh_up, s.shared_width, 0)                                                                       \
    X(float, probs, s.experts, 0)                                                                            \
    X(int32_t, sel, q4g::TOP_K, 0)                                                                           \
    X(float, weight, q4g::TOP_K, 0)                                                                          \
    X(int32_t, list, 0, q4g::LIST_INTS)                                                                      \
    X(float, sh_act, s.shared_width, 0)                                                                      \
    X(uint32_t, sh_act_p8, s.shared_width, 0)                                                                \
    X(float, sh_act_sx, 1, 0)                                                                                \
    X(float, gu, q4g::TOP_K * 2 * s.width, 0)                                                                \
    X(float, act, q4g::TOP_K * s.width, 0)                                                                   \
    X(uint32_t, act_p4, q4g::TOP_K * s.width, 0)                                                             \
    X(float, act_sx, q4g::TOP_K, 0)                                                                          \
    X(float, out, q4g::TOP_K * s.hidden, 0)                                                                  \
    X(float, sh_out, s.hidden, 0)                                                                            \
    X(float, logits, s.vocab, 0)                                                                             \
    X(float, attn_qg, 2 * s.attn.heads * s.attn.head_dim, 0)                                                 \
    X(float, attn_k, s.attn.kv_heads * s.attn.head_dim, 0)                                                   \
    X(float, attn_v, s.attn.kv_heads * s.attn.head_dim, 0)                                                   \
    X(float, attn_iqk, (s.attn.idx_heads + 1) * s.attn.idx_dim, 0)                                           \
    X(float, attn_q, s.attn.heads * s.attn.head_dim, 0)                                                      \
    X(float, attn_iq, s.attn.idx_heads * s.attn.idx_dim, 0)                                                  \
    X(float, attn_scores, q4g::attn_max_groups(s.attn), 0)                                                   \
    X(int32_t, attn_groups, s.attn.budget, 0)                                                                \
    X(float, attn_out, s.attn.heads * s.attn.head_dim, 0)                                                    \
    X(uint32_t, attn_out_p8, s.attn.heads * s.attn.head_dim, 0)                                              \
    X(float, attn_out_sx, s.attn.heads > 0 ? 1 : 0, 0)                                                       \
    X(float, attn_part, q4g::attn_part_floats(s.attn), 0)                                                    \
    X(uint32_t, attn_count, s.attn.heads > 0 ? s.attn.kv_heads : 0, 0)                                       \
    X(int32_t, attn_info, 0, s.attn.heads > 0 || s.ple_dim > 0 ? 4 : 0)                                      \
    X(float, attn_rope, 0, s.attn.heads > 0 ? (s.attn.ratio - 1 + q4g::MAX_VEC) * 2 * s.attn.rot_half + 1 : 0)   \
    X(uint32_t, ple_rows_p8, s.ple_dim, 0)                                                                   \
    X(float, ple_rows_sx, s.ple_dim > 0 ? 1 : 0, 0)                                                          \
    X(float, ple_key, s.ple_dim > 0 ? q4g::STREAMS * s.hidden : 0, 0)                                        \
    X(float, ple_value, s.ple_dim > 0 ? s.hidden : 0, 0)                                                     \
    X(float, ple_gated, s.ple_dim > 0 ? q4g::STREAMS * s.hidden : 0, 0)                                      \
    X(uint32_t, argmax_part, 2 * ARGMAX_MAX_BLOCKS, 0)                                                       \
    X(uint32_t, argmax_count, 1, 0)                                                                          \
    X(int32_t, argmax_index, 1, 0)                                                                           \
    X(float, argmax_value, 1, 0)

struct StepBuffers {
#define X(type, name, per_position, on_top) type *name;
    Q4G_STEP_BUFFERS(X)
#undef X
};

// The operation of a layer between its two reads, on the host: y [n_pos][hidden] from x [n_pos][hidden].
using HostOperation = std::function<void(int n_pos, int hidden, const float *x, float *y)>;

struct Node {
    std::string name;
    std::function<const char *()> kernel;   // the node on the device buffers, then `after`: nullptr, or what went
                                            // wrong
    std::function<void()> twin;             // the same work on the host buffers
    int blocks = 0;                         // blocks of the launch (0: not noted)
    size_t weight_bytes = 0;                // bytes of weights read, without the experts
    size_t expert_bytes = 0;                // linear nodes: bytes of weights read per expert in use
    size_t state_bytes = 0;                 // the state node: bytes of the state of the sequence read (S and the
                                            // rows of the convolution)
    std::function<const char *()> launch;   // the launch alone, without `after` (what a graph records); empty for
                                            // a host operation
    std::function<void()> after;            // host bookkeeping after the launch (the state of the sequence learns
                                            // that a state node has run); may be empty
    bool host = false;                      // a host operation: not in a graph
    bool linear = false;                    // a linear node; then `lin` holds its device arguments
    q4g_lin_args lin = {};
    bool writes_list = false;               // the node writes a work list (prep D)
    bool prefetch = false;                  // in launches(): the launch starts with a prefetch node (q4g_nodes.h)
                                            // for the next linear node, on the second stream
};

class Step {
  public:
    // Allocates the buffers. In both memories every buffer starts as the bytes of kMarker. `state`: the state
    // of the sequence that the Gated DeltaNet layers of the step work on, with the sizes of shape.delta; it must
    // live as long as the step. A step without Gated DeltaNet layers needs none. keep_block: the state nodes
    // keep all n_pos positions of the block (the same bits as SeqState::commit_kernels(n_pos) after the step).
    Step(const StepShape &shape, int n_pos, SeqState *state = nullptr, bool keep_block = false, bool twins = true,
         const Step *share = nullptr, bool share_logits = true);
    ~Step();
    Step(const Step &) = delete;
    Step &operator=(const Step &) = delete;

    // nullptr, or why the step cannot be used (the shape is refused, no memory). Then no node can be added.
    const char *error() const { return error_; }
    bool twins() const { return twins_; }
    int n_pos() const { return n_pos_; }

    // Each add_* appends nodes and returns nullptr, or appends nothing useful and returns what is wrong.
    // `dev` holds the weights in device memory, `host` the same bytes in host memory (for the twins).
    // A layer with the Gated DeltaNet: nodes only. The i-th such layer of the step uses layer i of the state.
    const char *add_delta_layer(const LayerWeights &dev, const LayerWeights &host, const DeltaWeights &delta_dev,
                                const DeltaWeights &delta_host);
    // A layer with the sparse attention: nodes only. The i-th such layer of the step uses the cache of layer i
    // of the state.
    const char *add_attn_layer(const LayerWeights &dev, const LayerWeights &host, const AttnWeights &attn_dev,
                               const AttnWeights &attn_host);
    // A layer whose operation between the two reads is a host function (a tool of the tests).
    const char *add_layer(const LayerWeights &dev, const LayerWeights &host, HostOperation attention);
    // The final mixer and the LM head for the positions first .. first + count - 1: logits[first ..]. A pending
    // write is done for these positions only.
    const char *add_final_head(const HeadWeights &dev, const HeadWeights &host, int first, int count);
    // The pending write as a node of its own.
    const char *add_write();
    // An n-gram layer before the next layer (q4g_nodes.h): the planes of its rows, its two matrices, the gate
    // node (which does the pending write first) and the convolution node, which adds to h. Needs the state of a
    // sequence (pos0) and shape.ple_dim > 0.
    const char *add_ple(const PleWeights &dev, const PleWeights &host);
    // The argmax node over the logits of the positions first .. first + count - 1: argmax_index[first ..] and
    // argmax_value[first ..].
    const char *add_argmax(int first, int count);
    // A copy node: `bytes` from pinned host memory (q4g_host_alloc) to device memory, in the order of the nodes
    // (inside a graph, each replay copies what the pinned memory holds then). Its twin copies them to host_dst
    // (nullptr: nothing).
    const char *add_upload(std::string name, void *dev_dst, void *host_dst, const void *pinned_src, size_t bytes);
    // A copy node from device memory to pinned host memory; its twin copies host_src.
    const char *add_download(std::string name, void *pinned_dst, const void *dev_src, const void *host_src, size_t bytes);
    // Optional DFlash2 hidden-state tap: copies dev.x ([n_pos][hidden]) after attn.prep_c into
    // aux_dev[(p * tap_layers.size() + slot) * hidden] at each layer index in tap_layers.
    void set_aux_tap(float *aux_dev, float *aux_host, const std::vector<int> &tap_layers);

    // The nodes in the order of the model, one launch each when they run alone.
    const std::vector<Node> &nodes() const { return nodes_; }
    // What run_kernels launches: the nodes, one launch each, with the prefetch nodes that the options below ask
    // for. Made again when a node was added or an option changed.
    const std::vector<Node> &launches();
    const char *run_kernels();   // begin_block, every launch in order; nullptr, or the text of the first launch
                                 // that failed. It does not wait for the device: the launches (and the copies
                                 // of begin_block, inside the first graph) are queued on the stream.
    const char *run_twins();     // begin_block, every twin in order
    // The number of kept tokens of the state (pos0) and the angles of the rotation of the positions of the
    // block, into attn_info and attn_rope of both memories (each from the tokens of its own memory). Call it
    // before nodes of the sparse attention or of the n-gram layers run one by one. nullptr, or what is wrong
    // (the cache is full). The device side goes through pinned memory and copies in the order of the stream
    // (no wait; it waits only when an earlier copy of this step may still be pending).
    const char *begin_block();

    StepBuffers dev, host;
    struct Buffer {
        const char *name;
        size_t bytes;
        void *dev, *host;
    };
    const std::vector<Buffer> &buffers() const { return buffers_; }
    size_t owned_device_bytes() const { return owned_dev_bytes_; }
    bool upload();                      // every host buffer to the device
    // The name of the first buffer, or array of the state of the sequence, whose device bytes are not its host
    // bytes (nullptr: none), or "download failed".
    const char *first_difference();

    int prep_threads = 0;               // threads of a block of the prep nodes added from now on; 0: chosen per
                                        // node from the number of values that a block works on (at most 2 per
                                        // thread, up to 1024 threads). The variable Q4G_PREP_THREADS of the
                                        // environment sets the start value.
    int delta_threads = 0;              // threads of a block of the state nodes added from now on; 0: the smallest
                                        // block (delta_block_threads)
    int attn_threads = 256;             // threads of a block of the nodes of the sparse attention added from now on
                                        // (a multiple of 32 up to 1024; the select node takes 4 times as many, at
                                        // most 1024). Variable Q4G_ATTN_THREADS.
    int f16_segs = 0;                   // column segments of the binary16 matrices of the nodes added from now on
                                        // (q4g_linear.cuh); 0: default_f16_segs of the column count. It changes
                                        // the order of the sums. Variable Q4G_F16_SEGS.

    bool state_prefetch = false;        // q4g_delta_args::prefetch_s of the state nodes added from now on.
                                        // Variable Q4G_STATE_PREFETCH (1: on).
    bool delta_sequential = false;      // q4g_delta_args::sequential of the state nodes added from now on (q4g_nodes.h:
                                        // position p of the block gets the bits of single steps).
    int lin_ahead = 1;                  // q4g_lin_args::ahead of the linear nodes added from now on (1 or 2).
                                        // It changes no result. Variable Q4G_LIN_AHEAD.
    int lin_multi = 0;                  // q4g_lin_args::multi of the linear nodes added from now on (0: the
                                        // process default, LIN_MULTI_AUTO unless set_lin_multi_default or the
                                        // variable Q4G_LIN_MULTI says otherwise). It changes no result.
    int lin_stage_kb = 0;               // q4g_lin_args::stage_kb of those nodes (0: the process default, 64
                                        // unless set_lin_multi_default or the variable Q4G_LIN_STAGE_KB says
                                        // otherwise).

    // The launches. These options change no result; they are read when launches() is made.
    int l2_prefetch_kb = 0;             // > 0: the first of the nodes between two linear nodes (a prep node, the
                                        // state node, ..) starts a prefetch node that asks the L2 cache for
                                        // about this many KB of the weights of the next linear node, spread over
                                        // its warps (at least one line of 128 bytes per warp). Variable
                                        // Q4G_L2_PREFETCH_KB.
    int prefetch_blocks = 16;           // the grid of a prefetch node (blocks of 256 threads). Variable
                                        // Q4G_PREFETCH_BLOCKS.
    bool graph = true;                  // run_kernels launches the parts of launches() between host operations
                                        // as CUDA graphs, recorded at the first run (nothing on the emulator).
                                        // Variable Q4G_GRAPH (0: off).

    // Opt-in narrow FP16-dequant decode path (q4g_dread.h; Q4G_DECODE_PATH=float|1): 1 skips digit planes and runs
    // launch_dread on float32 activations; 0 (default) uses exact integer IMMA + digit planes. Read when adding nodes.
    int decode_float = 0;

    static constexpr uint32_t kMarker = 0xffc12345u;   // a NaN as float32, a negative number as int32

  private:
    struct GraphPart {
        size_t first, end;   // launches first .. end - 1
        q4g_graph *graph;
    };
    void drop_launches();
    const char *make_graphs();
    const char *prepare_block();   // begin_block without the copies to the device
    bool uses_positions() const { return begin_pinned_ != nullptr && (n_attn_ > 0 || n_ple_ > 0); }
    const char *begin_copies();    // the copies of begin_block to the device
    template <typename Args, typename Launch, typename Twin>
    void add(std::string name, const Args &on_dev, const Args &on_host, Launch launch, Twin twin);
    const char *add_linear(std::string name, q4g_lin_args on_dev, q4g_lin_args on_host);
    const char *add_dread(std::string name, const q4g_lin_args &lin_dev, const q4g_lin_args &lin_host);
    q4g_lin_part tiled_part(int kind, const uint8_t *w, int rows, int cols, const uint32_t *planes, const float *sx,
                            const float *x_float, float *y, int n_vec) const;
    const char *add_read(const std::string &name, const HcWeights &on_dev, const HcWeights &on_host, int first, int count,
                         bool x_s8, bool x_s4);
    const char *add_mlp(const std::string &name, const LayerWeights &on_dev, const LayerWeights &on_host);
    StepBuffers from(const StepBuffers &b, int first) const;
    int threads_for(int values, int least_warps) const;
    q4g_lin_part f16_part(const uint16_t *w, int rows, int cols, const float *x, float *y, int n_vec) const;
    q4g_write_args write_args(const StepBuffers &b, int mode, int count) const;

    StepShape shape_;
    int n_pos_;
    const char *error_ = nullptr;
    int pending_ = WRITE_NONE;   // the write that the next prep A does
    int n_layers_ = 0;
    SeqState *state_;
    bool keep_block_;
    bool twins_ = true;
    bool owns_ = true;
    std::vector<void *> owned_dev_;   // device allocations owned by this Step (all buffers when owns_, else only private ones)
    size_t owned_dev_bytes_ = 0;
    int n_delta_ = 0;            // Gated DeltaNet layers so far
    int n_attn_ = 0;             // sparse-attention layers so far
    int n_ple_ = 0;              // n-gram layers so far
    void *begin_pinned_ = nullptr;   // begin_block: attn_info (16 bytes), then attn_rope, in pinned memory
    size_t rope_bytes_ = 0;
    bool begin_in_graph_ = false;    // the copies of begin_block are the first nodes of the first graph
    bool launched_ = false;          // copies of begin_pinned_ may be pending until q4g_sync_epoch passes launch_epoch_
    unsigned long long launch_epoch_ = 0;
    std::vector<Node> nodes_;
    std::vector<Node> launches_;
    std::vector<long long> launches_key_;   // what launches_ was made for
    const char *launches_error_ = nullptr;
    std::vector<GraphPart> graphs_;
    bool graphs_made_ = false;
    std::vector<Buffer> buffers_;
    std::vector<std::unique_ptr<unsigned char[]>> host_memory_;
    float *aux_dev_ = nullptr;
    float *aux_host_ = nullptr;
    std::vector<int> tap_layers_;
};

}  // namespace q4g
