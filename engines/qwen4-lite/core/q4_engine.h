// q4_engine.h: one forward pass of the model over a block of positions.
//
// forward_block strings the operations of q4_ops together in the order of the official model. It reads the
// row tables through the model's RowSource objects and hands the state arrays of q4_state to the operations.
// It is the only code path: q4_eval commits every block right away, q4_peek leaves the block pending.
#pragma once

#include <cstdint>
#include <string>

#include "q4_model.h"
#include "q4_state.h"

namespace q4 {

struct BlockRequest {
    const int32_t *tokens = nullptr;       // [B] token ids, each in [0, vocab)
    int B = 0;
    int logits_first = 0;                  // logits are computed for the block rows logits_first ..
    int logits_count = 0;                  //   logits_first + logits_count - 1 (0: no logits)
    float *logits = nullptr;               // [logits_count, vocab]
    int n_taps = 0;                        // hidden vectors to copy out:
    const int32_t *tap_layers = nullptr;   //   [n_taps] layer indices: the residual streams after that layer
    float *const *tap_out = nullptr;       //   [n_taps] pointers to [B, hc * hidden]
};

// Computes the block against the kept state of `st` and leaves it pending there (st.pending == B). The kept
// state is not changed. Returns false (and `err`) when a row table cannot be read; no block is pending then.
bool forward_block(const Model &m, SeqState &st, const BlockRequest &rq, std::string &err);

}  // namespace q4
