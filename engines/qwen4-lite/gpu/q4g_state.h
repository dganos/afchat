// q4g_state.h: the state of one sequence: what the model keeps from the positions before the block of a step.
// Host code only.
//
// A SeqState owns every array twice: in device memory, where the kernels of a step and of the commit work, and
// in host memory (the mirror), where the twins work. The two are two runs of the same sequence: no function
// copies between them but upload().
//
// Every array is "what is kept" followed by "what the pending block added", as in ../core/q4_state.h. A step
// only reads the kept part and writes the rows and the update terms of its block behind it. A commit keeps the
// first k positions of that block: one launch for all layers. Nothing is rewound for the positions that are
// dropped. A step can also keep its whole block at once (Step, keep_block): then there is no pending block and
// no commit.
//
// It holds the state of the Gated DeltaNet layers and the cache of the sparse-attention layers (q4g_nodes.h says
// what the arrays are). The state of the n-gram layer (the inputs of its convolution and the last tokens for its
// hash) would be more fields of StateShape, more arrays, one more kind of block in the launch of the commit, and
// one more part of a snapshot.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "q4g_nodes.h"

namespace q4g {

struct StateShape {
    q4g_delta_sizes delta;   // the sizes of every Gated DeltaNet layer
    int delta_layers;        // how many the model has (0: none)
    q4g_attn_sizes attn{};   // the sizes of every sparse-attention layer
    int attn_layers = 0;     // how many the model has (0: none)
    int cache_format = ATTN_F16;   // ATTN_F16 (the default) or ATTN_F32: keys, values and group keys of the cache
};

// The arrays of the Gated DeltaNet layers, layer after layer, each layer with room for MAX_VEC positions
// (q4g_commit_args): s [layers][Hv][Dk][Dv], rows [layers][K - 1 + MAX_VEC][conv_dim],
// decay [layers][MAX_VEC][Hv], k [layers][MAX_VEC][Hk * Dk], delta [layers][MAX_VEC][Hv * Dv].
struct StateBuffers {
    float *s;
    float *rows;
    float *decay;
    float *k;
    float *delta;
};

// The cache of the sparse-attention layers, layer after layer: k and v [layers][max_tokens][kv_dim], group_keys
// [layers][max_tokens / R][Di] in the format of the cache (binary16 bit patterns or float32), raw
// [layers][R - 1 + MAX_VEC][Di] float32.
struct AttnBuffers {
    void *k, *v, *group_keys;
    float *raw;
};

class SeqState {
  public:
    // The empty sequence: S and the kept rows are zero. What belongs to a pending block starts as the bytes
    // of kMarker (when twins is true; when false, no host mirror is allocated and device memory is zeroed).
    explicit SeqState(const StateShape &shape, bool twins = true);
    ~SeqState();
    SeqState(const SeqState &) = delete;
    SeqState &operator=(const SeqState &) = delete;

    // nullptr, or why the state cannot be used (the sizes are refused, no memory).
    const char *error() const { return error_; }
    const StateShape &shape() const { return shape_; }
    bool twins() const { return twins_; }

    StateBuffers dev, host;
    // The arrays of Gated DeltaNet layer `layer`, as the nodes of that layer take them.
    StateBuffers layer(const StateBuffers &all, int layer) const;
    AttnBuffers attn_dev, attn_host;
    // The cache of sparse-attention layer `layer`.
    AttnBuffers attn_layer(const AttnBuffers &all, int layer) const;

    // The empty sequence again, in both memories. False: the upload failed.
    bool reset();

    // The tokens that are kept, and the positions of the pending block (0: none; -1: the layers do not hold
    // the same block), in device memory (on_device) or in the mirror.
    int64_t tokens(bool on_device) const { return side_[on_device ? 0 : 1].tokens; }
    int pending(bool on_device) const;
    // Sets the number of kept tokens in both memories and drops a pending block: for tests and benchmarks that
    // fill the arrays themselves. False when the cache cannot hold that many tokens.
    bool set_tokens(int64_t tokens);

    // The nodes of a step call this: the state node of Gated DeltaNet layer `layer` (0 ..), or the prep node of
    // sparse-attention layer `layer - delta_layers`, has run on a block of n_pos positions, in device memory or
    // in the mirror. kept: the node kept the positions itself.
    void block_done(bool on_device, int layer, int n_pos, bool kept);

    // Keeps the first k positions of the pending block and drops the rest: S of every layer gets the update
    // terms of these positions, one after the other, and the kept rows move forward by k; in the cache, the keys,
    // values and group keys just grow, and the raw keys of the unfinished group move forward. 0 <= k <= the
    // positions of the pending block. k = 0 launches nothing and changes no array. commit_kernels is one launch
    // on device memory, commit_twins the same work on the mirror. nullptr, or what went wrong (then nothing was
    // launched and the block stays pending).
    const char *commit_kernels(int k);
    const char *commit_twins(int k);
    int commit_threads;   // threads of a block of the commit launch; does not change the result

    // A snapshot is the kept state as plain bytes: the number of tokens (int64), then for every Gated DeltaNet
    // layer in order S [Hv][Dk][Dv] and the last K - 1 inputs of the convolution [K - 1][conv_dim], float32;
    // then for every sparse-attention layer the kept rows of k, v and the group keys (in the format of the
    // cache) and the raw keys of the unfinished group (float32). A pending block is not part of it. load_*
    // replaces the kept state and drops a pending block; false: the snapshot does not have the size of this
    // state with its number of tokens, or a copy from or to the device failed (then the state is not defined).
    //
    // with_cache_rows = false gives a light snapshot: the same, without the rows of the cache that grow by token or
    // by complete group (k, v, group keys); the raw keys of the unfinished group stay in it. Those rows are only
    // ever appended once kept: a light snapshot taken at T tokens, loaded while the device cache still holds the
    // same first T tokens (the sequence went on from there, or was cut back to at least T), gives the state of T
    // tokens. q4g::Model keeps such snapshots for the reuse of a prefix (q4g_model.h).
    size_t snapshot_bytes(int64_t tokens, bool with_cache_rows = true, bool s_bf16 = false) const;
    size_t snapshot_bytes() const { return snapshot_bytes(tokens(true)); }
    bool save_dev(std::vector<uint8_t> &snapshot, bool with_cache_rows = true, bool s_bf16 = false) const;
    // save_dev into `out` (snapshot_bytes(tokens(true), with_cache_rows, s_bf16) bytes; pinned memory makes the copies fast).
    bool save_dev_into(uint8_t *out, bool with_cache_rows = true, bool s_bf16 = false) const;
    bool load_dev(const std::vector<uint8_t> &snapshot, bool with_cache_rows = true, bool s_bf16 = false);
    void save_host(std::vector<uint8_t> &snapshot) const;
    bool load_host(const std::vector<uint8_t> &snapshot);
    // load_dev of a snapshot given as bytes (n bytes at p).
    bool load_dev(const uint8_t *p, size_t n, bool with_cache_rows, bool s_bf16 = false);

    // The rows of the cache that a light snapshot leaves out, for the tokens [from, to): per sparse-attention layer
    // the rows of k and v of these tokens, then the group keys of the groups that are complete at `to` and were not
    // at `from` (rows from / R .. to / R). Device memory. A caller that keeps light snapshots at T1 < T2 < .. of one
    // sequence keeps the rows [0, T1), [T1, T2), ..; uploaded in place of the rows of another sequence, they make
    // the cache hold the first T tokens of that sequence again, and a light snapshot at T can then be loaded.
    size_t cache_rows_bytes(int64_t from, int64_t to) const;
    bool save_cache_rows(int64_t from, int64_t to, uint8_t *out) const;
    bool load_cache_rows(int64_t from, int64_t to, const uint8_t *in);

    struct Array {
        const char *name;
        size_t per_layer;   // values of one layer
        size_t kept;        // of these, the first `kept` are the state of the sequence
        float *dev, *host;
    };
    const std::vector<Array> &arrays() const { return arrays_; }   // of the Gated DeltaNet layers
    // The arrays of the cache: per layer `rows` rows of row_bytes; the kept rows of `tokens` kept tokens are
    // kept_rows(tokens).
    struct CacheArray {
        const char *name;
        size_t row_bytes, rows;
        int grows;   // 0: a row per token; 1: a row per complete group; 2: the rows of the unfinished group
        void *dev, *host;
        size_t kept_rows(int64_t tokens, int ratio) const;
    };
    const std::vector<CacheArray> &cache_arrays() const { return cache_; }
    bool upload();                    // every array of the mirror to the device
    const char *first_difference();   // the name of the first array whose device bytes are not those of the mirror
                                      // (nullptr: none), or "download failed"

    static constexpr uint32_t kMarker = 0xffc12345u;   // a NaN as float32

  private:
    struct Side {                     // the bookkeeping of one memory
        int64_t tokens = 0;
        std::vector<int> pending;     // per layer: positions of the pending block
        std::vector<int> kept;        // per layer: positions that the layer has kept and others have not yet
    };
    q4g_commit_args commit_args(const StateBuffers &b, int k) const;
    const char *commit(bool on_device, int k);
    template <typename Copy>
    bool each_kept(int64_t tokens, Copy copy, bool with_cache_rows = true, bool s_bf16 = false) const;
    template <typename Copy>
    bool each_row_range(int64_t from, int64_t to, Copy copy) const;
    float *ensure_s_stage(size_t floats) const;
    mutable float *s_bf16_stage_ = nullptr;
    mutable size_t s_bf16_stage_floats_ = 0;

    StateShape shape_;
    bool twins_ = true;
    const char *error_ = nullptr;
    Side side_[2];                    // 0: device memory, 1: the mirror
    std::vector<Array> arrays_;
    std::vector<CacheArray> cache_;
    std::vector<std::unique_ptr<float[]>> host_memory_;
};

}  // namespace q4g
