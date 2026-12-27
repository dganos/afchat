// q4g_model.h: the whole model on the GPU path, from the two converted files (.q4w weights, .q4t row tables).
// Host code only. Builds for the device (nvcc objects + g++) and for the emulator (-DQ4G_EMU).
//
// Model::load
//   - opens both files with the reader of ../core (q4::Model::load): the hyper-parameters, the layer order
//     (layer_types), the tensor table, and the small tensors decoded to float32 (norm weights, convolution
//     kernels, A_log, dt_bias). That reader maps the weights file; only the pages of the small tensors are
//     touched there. The row-table file stays on the drive: rows are read with pread when a token needs them;
//   - copies every matrix that a node reads to device memory (q4g_dev_alloc: cudaMalloc, never managed memory),
//     one tensor at a time, in pieces of ModelOptions::chunk_bytes read with pread. The only host copy is the
//     piece in flight. With drop_file_cache the pages of each piece leave the page cache after the copy;
//   - copies the small float32 tensors to device memory;
//   - builds the state of the sequence (q4g::SeqState) and the steps (q4g::Step, q4g_step.h) that eval uses
//     (blocks of 1 and of ModelOptions::block positions that keep their block); the steps of eval_block are
//     built at their first use.
// The tensors must have the encodings that the nodes read (policy tiles-v1 of ../convert): i4t for the expert
// banks, i8t for the other matrices, binary16 for the hyper-connection inject, the router, the shared-expert
// gate, the Gated DeltaNet a and b and the indexer. load refuses another encoding and names the tensor. The model
// must have 4 residual streams, 8 experts per position, routing weights renormalised over them, and the sizes
// that q4g::check_shape accepts.
//
// The decoding step (the default path): ONE q4g::Step per block size for all layers, ONE q4g::SeqState. Per
// block, on the host: the hash of the n-gram layers and the table rows (pread: the embedding rows and
// ngram_heads rows per position and n-gram layer, all asked for at once with posix_fadvise WILLNEED, then read by
// the caller or by ModelOptions::read_threads threads), decoded into pinned memory, the embedding row copied into
// the 4 streams there; then begin_block (the positions, into pinned memory) and one CUDA graph per block: copies
// of the streams, the rows and the positions to the device, the nodes of all layers (an n-gram layer is 4 nodes:
// the planes of its rows, key_proj and value_proj, the gate node with norms, gate and the input of the
// convolution, and the convolution node that adds to the streams; the inputs of its convolution stay in a ring in
// device memory), the final head of every position of the block, the argmax node, and the copy of the token ids
// to pinned memory; then ONE wait. The logits go down only when asked for.
// host_operations() lists this work with its sizes.
//
// Model::eval appends tokens to the sequence (steps that keep their block: blocks of ModelOptions::block
// positions while that many are left, then one position at a time) and gives the argmax and, on request, the
// logits after the last token. Every step of eval but the last one runs without the final head and the argmax
// (steps "fill": the head touches no state, so the bits of the state and of the last logits do not change; it
// saves the 516 MB output matrix and the head of every position of a prompt block). eval_block runs a block of 1..MAX_VEC positions WITHOUT keeping it; commit(k)
// keeps its first k positions (one launch of the commit node; the n-gram ring needs no work). What is
// guaranteed (tests/test_model.cpp checks it):
//   - a position of a block gives the bits that it gives in a block of only the positions up to it (the
//     state node and the attention depend on the positions before a position, not after it);
//   - eval_block of n, then commit(k), then anything, gives the bits of eval_block of the first k tokens, then
//     commit(k), then the same (and commit(n) the bits of eval_block(.., keep = true));
//   - so a draft-and-verify loop gives the bits of a run in which every step was a block of exactly the tokens
//     it kept. It does NOT give the bits of single-token decoding: inside a block the Gated DeltaNet adds the
//     positions as sums of products (q4g_nodes.h), about 1e-7 of the values away from blocks of one; the greedy
//     tokens are the same unless two logits are that close.
//   - with ModelOptions::exact_blocks the steps of eval_block(.., keep = false) read the state position after
//     position (q4g_delta_args::sequential): then eval_block of n, commit(k) gives the bits of eval of the first
//     token, eval of the second, .. of the k-th (each one token), and every logit of position i of the block has
//     the bits that eval of one token gives there. So draft-and-verify gives the bits of single-token decoding.
//     eval_block(.., keep = true) and the blocks of eval keep the products (their bits do not change); with
//     exact_blocks, commit(n) after eval_block(keep = false) is then NOT the bits of eval_block(.., keep = true).
//
// The weights are read by the nodes only: each Step is given the device pointers as its "host" weights too, so
// run_twins must never be called on the steps of a Model (on the emulator both are host memory, but the twins
// are not part of this path).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace q4 {
struct Model;
}

namespace q4g {

struct ModelOptions {
    int max_tokens = 4096;           // tokens that the cache of the sparse attention holds (rounded up to the
                                     // group size); eval refuses tokens that do not fit
    int cache_format = 0;            // ATTN_F16 (0, the default) or ATTN_F32 (1)
    int block = 8;                   // positions of the largest block that eval makes (1..MAX_VEC)
    size_t chunk_bytes = 64u << 20;  // piece of a tensor in host memory while it is copied to the device
    bool drop_file_cache = true;     // drop the pages of the weights file from the page cache after each piece
    bool ple_gpu = true;             // deprecated (n-gram layers always run on the GPU)
    bool legacy = false;             // deprecated (legacy segmented path was removed; true is refused by load)
    bool twins = false;              // allocate host shadow buffers in SeqState/Step/WideStep (tests only)
    int read_threads = 0;            // threads that read table rows besides the caller (0: the caller alone)
    bool read_advise = true;         // posix_fadvise WILLNEED on all rows of a block before they are read
    bool exact_blocks = false;       // the steps of eval_block with keep = false (draft-and-verify) read the state of
                                     // the Gated DeltaNet position after position (q4g_delta_args::sequential): a
                                     // block, then commit(k), gives the bits of k calls of eval of one token each
                                     // (see "What is guaranteed" above). Costs one read of S per position of a block.
    // The wide prompt steps (q4g_wide.h): eval runs the positions that it would run as steps of MAX_VEC without the
    // head (all but the last step of a call) in steps of up to prompt_block positions that read each matrix once
    // per step. 0: off; else a multiple of 8 in 16..512. Only with block = 8.
    // A wide step has any multiple of 8 positions up to prompt_block; all sizes share the buffers of the largest.
    int prompt_block = 128;
    int prompt_min = 16;             // ... when at least this many positions go to such steps (else steps of 8)
    int read_path = -1;              // -1: auto (Q4G_READ_PATH, default 1 float); 0: exact integer path;
                                     // 1: float read path (q4g_fread.h: binary16 tensor-core products)
};

struct ModelInfo {
    double load_seconds = 0;            // Model::load, whole
    uint64_t weight_file_bytes = 0;     // size of the .q4w file
    uint64_t device_weight_bytes = 0;   // device memory of the matrices that load copied
    uint64_t device_small_bytes = 0;    // device memory of the small float32 tensors and the n-gram buffers
    uint64_t device_state_bytes = 0;    // device memory of the state of the sequence (Gated DeltaNet, cache)
    uint64_t device_step_bytes = 0;     // device memory of the buffers of the steps
    uint64_t device_wide_arena_bytes = 0; // device memory of the shared WideStep scratch arena
    uint64_t device_draft_bytes = 0;    // device memory of an attached draft module (DFlash2 / MTP)
    uint64_t vram_free_bytes = 0;       // effective remaining VRAM headroom at last check
    uint64_t vram_total_bytes = 0;      // device total VRAM or Q4G_VRAM_LIMIT_MB ceiling
    uint64_t host_state_bytes = 0;      // host memory of the mirrors of the state and of the step buffers
    int wide_arena_pos = 0;             // max positions of wide_arena (after any <600 MiB auto-downsize)
    int tensors = 0;                    // tensors copied to the device
    int segments = 0;                   // parts of the layers between two n-gram layers
    int nodes_block1 = 0;               // nodes of the 1-position steps, all segments
    int nodes_blockN = 0;               // nodes of the block steps, all segments (0 when block == 1)
    bool ple_on_gpu = false;            // the matrices of the n-gram layers run on the GPU
};

// The time of the phases of the last eval or eval_block, when profiling is on: (name, milliseconds) in the order
// in which they ran. Host clock, but the phase "gpu" (CUDA events around the launches of the step, on the
// emulator the host clock). Without profiling the list is empty.
using Profile = std::vector<std::pair<std::string, double>>;

class Model {
  public:
    // nullptr and `err` when the files cannot be used.
    static std::unique_ptr<Model> load(const std::string &weights_path, const std::string &tables_path,
                                       const ModelOptions &options, std::string &err);
    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    int vocab() const;
    int n_layers() const;
    int64_t tokens() const;          // tokens of the sequence
    const ModelInfo &info() const;
    const q4::Model &core() const;   // the hyper-parameters and the host-side weights (../core)

    // The empty sequence. nullptr, or what went wrong.
    const char *reset();
    // Appends n >= 1 tokens. logits: nullptr or vocab() floats, the logits after the last token. next: nullptr,
    // or the argmax of these logits (the argmax node; argmax() of the host on the logits gives the same). nullptr,
    // or what went wrong (then the sequence is not defined: reset it). A call with a token out of range or more
    // tokens than the cache holds, or while a block is pending, changes nothing.
    const char *eval(const int32_t *tokens, int n, float *logits, int32_t *next = nullptr);
    // Appends n tokens, n a multiple of MAX_VEC, when more tokens follow: no step runs the LM head (all n positions
    // in wide steps when they are on, else in steps of `block` positions without the head). next: the token that
    // the caller appends after these (the first token of its next call); the draft module gets it as the token
    // after the last position. The state gets the bits that eval of the same tokens gives (eval runs the last step
    // with the head; the head changes no state). last_rows() etc. keep what they were. Not on the legacy path.
    const char *eval_more(const int32_t *tokens, int n, int32_t next);

    // A block of n = 1..MAX_VEC tokens after the kept sequence, in one step. argmax_out[i] (n values): the argmax
    // of the logits after token i. logits: nullptr or n * vocab() floats. keep: the block is kept at once (the
    // step that keeps its block); else it stays pending until commit. Refused while a block is pending.
    const char *eval_block(const int32_t *tokens, int n, int32_t *argmax_out, bool keep = false, float *logits = nullptr);
    // Keeps the first k = 0..n positions of the pending block and drops the rest (k = 0: drops it).
    const char *commit(int k);
    int pending() const;   // positions of the pending block (0: none)
    // The last step that ran the head (the last block of eval, or eval_block): last_rows() positions (0: none since the
    // last reset or load_state), the argmax after each (last_argmax), and the logits of position i downloaded on
    // request (last_logits: vocab() floats). Valid until the next eval or eval_block (commit keeps them).
    int last_rows() const;
    int32_t last_argmax(int i) const;
    const char *last_logits(int i, float *out) const;

    // The draft module (q4g_mtp.h, MtpSource). rows(h_dev, next_tokens, n) after every block that the model keeps
    // (eval, eval_block with keep, commit(k > 0)): h_dev the streams before the final mixer of the n kept positions
    // ([n][STREAMS * hidden], device memory, valid until the next step), next_tokens the token after each of them
    // (the next token of the block, or the argmax after the last kept position, or for a block of a prompt without
    // the head the first token of the next block). head: false for exactly those blocks of a prompt without the
    // head (every block of eval but its last), so the module can skip its own head there too (Mtp::append). cut(t)
    // when the kept count goes back or is set (reset: 0, restore of a snapshot, load_state). An error of either is
    // returned by the call that caused it. Empty: none.
    struct KeptRowsHook {
        std::function<const char *(const float *h_dev, const int32_t *next_tokens, int n, bool head)> rows;
        std::function<const char *(int64_t t)> cut;
    };
    void set_kept_rows_hook(KeptRowsHook hook);
    // Target hidden-state tap for DFlash2 (q4g_dflash2.h): captures dev.x ([n][hidden]) right after attn.prep_c at
    // every layer in `tap_layers` (packed as [n][tap_layers.size()][hidden] in device memory) and delivers it via
    // `rows(aux_dev, n)` on every kept block (eval, eval_more, eval_block(keep=true), commit(k > 0)). Empty: off.
    struct AuxTapHook {
        std::vector<int> tap_layers;
        std::function<const char *(const float *aux_dev, int n)> rows;
        std::function<const char *(int64_t t)> cut;
    };
    void set_aux_tap_hook(AuxTapHook hook);
    // Reads one embedding row (`token` in 0..vocab()-1) into `out_host` ([hidden] float32).
    const char *embed_row(int32_t token, float *out_host) const;
    // The LM head in device memory (i8t), for a draft module that shares it (MtpOptions::lm_head_dev); nullptr on the
    // legacy path.
    const uint8_t *lm_head_dev() const;
    // Shared phase-aliased WideStep scratch arena for MtpOptions::shared_wide_arena (nullptr / 0 when twins are on or
    // wide steps are disabled). Owned by Model and freed on ~Model (Mtp must be destroyed before Model).
    void *wide_arena_dev() const;
    size_t wide_arena_bytes() const;

    // Strict 20GB MIG VRAM budget guard & diagnostics (Q4G_VRAM_LIMIT_MB + cudaMemGetInfo):
    //   set_draft_device_bytes: accounts attached draft module (DFlash2 / MTP) bytes against the VRAM budget.
    //   check_vram_limit: false + `err` when Q4G_VRAM_LIMIT_MB is exceeded.
    //   prepare_wide_arena: sizes & allocates wide_arena, auto-downsizing 512 -> 256 -> 128 when headroom < 600 MiB.
    //   vram_summary / log_vram: one-line VRAM breakdown (weights, small, state, step/wide_arena, dflash2, free/total MiB).
    void set_draft_device_bytes(uint64_t bytes);
    bool check_vram_limit(std::string &err) const;
    void prepare_wide_arena();
    std::string vram_summary(const char *stage = "load") const;
    void log_vram(const char *stage = "load") const;

    // The largest wide prompt step (ModelOptions::prompt_block) from now on; 0 turns them off. prompt_block(): what
    // eval uses (0 when off, on the legacy path or with block != 8).
    const char *set_prompt_block(int positions);
    int prompt_block() const;

    // The highest logit; equal values to the lowest index; a NaN is never chosen unless all are NaN (the order
    // of the argmax node, q4g_nodes.h).
    static int argmax(const float *logits, int n);

    // ---- the reuse of a prefix (not on the legacy path) ----
    // The token ids of the kept sequence since the last reset or load_state.
    const std::vector<int32_t> &history() const;
    // The whole kept state as bytes: a header (magic, version, the sizes of the model, the cache format), the
    // token ids, the context of the n-gram hash, the rings of the n-gram convolutions, then the snapshot of the
    // SeqState (Gated DeltaNet S and convolution rows, the kept rows of the cache), then the in-memory snapshots
    // (set_snapshots; light, so about 2.2 MB per Gated DeltaNet layer each on the real model). Refused while a
    // block is pending. load_state puts all of it back (the cache must have room for its tokens), the snapshots
    // included; the sequence then goes on with the bits it would have had without the save and the load, and
    // eval_prefix can cut back to a snapshot of the file.
    const char *save_state(std::vector<uint8_t> &out) const;
    const char *load_state(const std::vector<uint8_t> &in);
    const char *save_state_file(const std::string &path) const;
    const char *load_state_file(const std::string &path);
    // In-memory snapshots: after a kept step that ends at a token count that is a multiple of `every` (a multiple
    // of ModelOptions::block; 0: none, the default), a light snapshot (SeqState, with_cache_rows = false, plus the
    // n-gram rings and hash context): about 2.2 MB per Gated DeltaNet layer on the real model, nothing per token.
    // At most `keep` of them; when one more comes, the one whose loss leaves the smallest gap goes (never the
    // newest). A snapshot at T stays usable while the cache holds the same first T tokens: a restore to T' drops
    // those above T', reset drops all, load_state puts those of the file in their place.
    const char *set_snapshots(int every, int keep);
    int snapshots() const;   // how many are kept now
    // The longest common prefix of two token lists.
    static int common_prefix(const int32_t *a, int na, const int32_t *b, int nb);
    // eval of the WHOLE sequence `tokens` (n >= 1), reusing what is kept: when the kept sequence (history()) is a
    // prefix of `tokens` and shorter than n, only the rest is evaluated; otherwise the sequence is cut back to the
    // largest in-memory snapshot T with T <= common_prefix(history, tokens) and T < n (or reset when there is
    // none) and tokens[T..n) is evaluated. reused: nullptr or the tokens not evaluated again. The result has the
    // bits of eval(tokens[T..n)) right after a sequence that reached T as this one did (the same blocks); after a
    // reset that is the bits of eval(tokens) when T is a multiple of ModelOptions::block and the first T tokens
    // were one eval call.
    const char *eval_prefix(const int32_t *tokens, int n, float *logits, int32_t *next, int *reused = nullptr);

    // Light snapshots that the caller keeps (the server's snapshot tree, q4g_capi.cpp q4gpu_snap_*). save_light: the
    // kept state at tokens() without the cache rows (a header with the token count, the context of the n-gram hash,
    // the n-gram rings, SeqState::save_dev(.., false)); light_bytes() is its size now. save_cache_rows: the cache rows of
    // the tokens [from, to), to <= tokens() (SeqState::cache_rows_bytes). load_cache_rows puts such rows back in their
    // place; load_light then makes `tokens` (n = the count of the snapshot) the kept sequence. The caller makes sure that
    // the cache holds the rows of these tokens when it calls load_light (rows saved along the same path, or the rows of
    // the kept sequence where it equals `tokens`); the sequence then goes on with the bits it had when the snapshot was
    // saved. Refused while a block is pending. load_light drops the in-memory snapshots of set_snapshots.
    size_t light_bytes() const;
    const char *save_light(std::vector<uint8_t> &out) const;
    // save_light into `out` (cap >= light_bytes()): the state is downloaded into a pinned staging buffer that the
    // model keeps, then copied once. The same bytes as save_light.
    const char *save_light_into(uint8_t *out, size_t cap) const;
    size_t cache_rows_bytes(int64_t from, int64_t to) const;
    const char *save_cache_rows(int64_t from, int64_t to, uint8_t *out) const;
    const char *load_cache_rows(int64_t from, int64_t to, const uint8_t *in, size_t n);
    const char *load_light(const uint8_t *in, size_t n, const int32_t *tokens, int64_t n_tokens);

    // Profiling: the phases of every later call (profile()). It adds CUDA events around the launches.
    void set_profile(bool on);
    const Profile &profile() const;
    // What runs on the host per block, one line each, with its size.
    std::vector<std::string> host_operations() const;

    struct Impl;

  private:
    Model();
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4g
