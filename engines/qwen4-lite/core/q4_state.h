// q4_state.h: the state of one sequence, and its bookkeeping (no model math here).
//
// Every array is "what is kept" followed by "what the pending block added". A block of B positions is computed
// against the kept part, which it only reads, and writes its B rows behind it (prepare + the operations of
// q4_ops). commit(k) then keeps the first k positions of the block:
//   - arrays that grow by one row per token (keys, values) simply become k rows longer,
//   - sliding windows (convolution inputs, n-gram context, raw keys of the unfinished group) move forward by k,
//   - the recurrent state of a Gated DeltaNet layer gets the update terms of the k positions applied in order.
// Nothing is copied or rewound for the positions that are dropped.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "q4_model.h"

namespace q4 {

struct LinState {                    // Gated DeltaNet layer
    std::vector<float> S;            // [Hv, Dk, Dv]             recurrent state (kept)
    std::vector<float> conv;         // [(K-1) + pending, conv_dim]   last K-1 convolution inputs, then the block's
    std::vector<float> decay;        // [pending, Hv]            update terms of the pending block
    std::vector<float> k;            // [pending, Hk * Dk]
    std::vector<float> delta;        // [pending, Hv * Dv]
};

struct SparseState {                 // Qwen Sparse Attention layer
    std::vector<float> K, V;         // [n_tokens + pending, n_kv_heads * head_dim]
    std::vector<float> group_keys;   // [(n_tokens + pending) / ratio, idx_head_dim]
    std::vector<float> raw_keys;     // [n_tokens % ratio + pending, idx_head_dim]
};

struct PleState {                    // n-gram embedding layer
    std::vector<float> conv;         // [ple_hist + pending, hc * hidden]
};

struct SeqState {
    int64_t n_tokens = 0;            // tokens kept (= the position of the next token)
    int pending = 0;                 // positions of the pending block (0: none)
    std::vector<int32_t> ctx;        // [ngram_ctx + pending] the last ngram_ctx tokens (EOS before the start), then
                                     // the block's tokens; empty when the model has no n-gram embedding
    std::vector<LinState> lin;       // one entry per layer; used for the Gated DeltaNet layers
    std::vector<SparseState> sparse; // one entry per layer; used for the sparse attention layers
    std::vector<PleState> ple;       // one entry per n-gram embedding layer

    // The empty sequence.
    void reset(const Hparams &hp);
    // Drops a pending block and makes room for a block of B positions.
    void prepare(const Hparams &hp, int B);
    // Keeps the first k positions of the pending block (0 <= k <= pending) and drops the rest.
    void commit(const Hparams &hp, int k);
};

// Size of a snapshot of a sequence with n_tokens tokens.
uint64_t state_bytes(const Hparams &hp, int64_t n_tokens);
// Writes the kept state (a pending block is not part of it). `written` gets the number of bytes.
bool state_save(const Model &m, const SeqState &st, uint8_t *buf, uint64_t cap, uint64_t &written, std::string &err);
// Replaces the state by a snapshot. On failure the state is unchanged.
bool state_load(const Model &m, SeqState &st, const uint8_t *buf, uint64_t size, std::string &err);

}  // namespace q4
