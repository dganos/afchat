// q4_ops.h: the model math of the processor reference path.
//
// One function per operation of the model. Every function works on a block of B consecutive positions and has
// a tensor-in / tensor-out contract (plain float32 arrays, row-major, shapes given in the comments), because
// each one gets a CUDA twin later. No function here opens a file, reads a row table, or owns state:
//   - weights come in as the structs of q4_model.h,
//   - state comes in as arrays whose "before the block" part is only read; what a block adds is written to the
//     rows after that part, so the caller decides later how many of the B positions it keeps (q4_state),
//   - a block of B positions gives the same result as B blocks of one position, up to float32 rounding.
//
// Shapes use: hid = hidden, hc = number of residual streams, hh = hc * hid.
#pragma once

#include <cstdint>

#include "q4_model.h"

namespace q4 {

// ---- hyper-connections (gated residual) -----------------------------------------------------------------

// Read: the hc residual streams -> the input of a sub-block, and the weights for writing its output back.
//   H      in  [B, hh]   residual streams
//   x      out [B, hid]  mean over the streams of sigmoid(up(silu(down(n) / hc))) * n, with n = grouped RMS norm of H
//   inject out [B, hc]   2 * sigmoid(inject(n) / hc); pass nullptr for the final mixer (it has no inject weights)
void op_hc_read(const Hparams &hp, const HcW &w, int B, const float *H, float *x, float *inject);

// Write: H[b, s, :] += inject[b, s] * y[b, :].
//   y in [B, hid], inject in [B, hc], H in/out [B, hh]
void op_hc_write(const Hparams &hp, int B, const float *y, const float *inject, float *H);

// ---- Gated DeltaNet sub-block ---------------------------------------------------------------------------

struct DeltaBlock {
    const float *S;   // in      [Hv, Dk, Dv]            recurrent state before the block (never written)
    float *conv;      // in/out  [(K-1) + B, conv_dim]   rows 0..K-2: the last K-1 inputs of the convolution before
                      //                                 the block (zeros at the sequence start); rows K-1..: written,
                      //                                 the inputs of the block
    float *decay;     // out     [B, Hv]                 update terms of each position: S <- decay * S + k (x) delta
    float *k;         // out     [B, Hk * Dk]
    float *delta;     // out     [B, Hv * Dv]
};
//   x in [B, hid], y out [B, hid]
void op_deltanet(const Hparams &hp, const DeltaW &w, int B, const float *x, const DeltaBlock &io, float *y);

// The state update of one position: S[h, i, v] = decay[h] * S[h, i, v] + k[h / (Hv / Hk), i] * delta[h, v].
//   decay in [Hv], k in [Hk * Dk], delta in [Hv * Dv], S in/out [Hv, Dk, Dv]
void deltanet_apply(const Hparams &hp, const float *decay, const float *k, const float *delta, float *S);

// ---- Qwen Sparse Attention sub-block --------------------------------------------------------------------

struct SparseBlock {
    int64_t pos0;        // number of positions before the block (= position of the first block token)
    float *K, *V;        // in/out [pos0 + B, n_kv_heads * head_dim]   keys (normed, rotated) and values per token;
                         //                                            rows < pos0 are read, rows pos0.. are written
    float *group_keys;   // in/out [(pos0 + B) / ratio, idx_head_dim]  indexer key of each complete group of `ratio`
                         //                                            tokens; rows < pos0 / ratio are read, the rest written
    float *raw_keys;     // in/out [pos0 % ratio + B, idx_head_dim]    raw indexer keys: first the tokens of the
                         //                                            unfinished group before the block (read), then
                         //                                            the block tokens (written)
};
//   x in [B, hid], y out [B, hid]
void op_sparse_attn(const Hparams &hp, const AttnW &w, int B, const float *x, const SparseBlock &io, float *y);

// Indexer score of every group for one query: scores[g] = sum over indexer heads of relu(q[h] . key[g]) / sqrt(dim).
//   q in [idx_heads, idx_head_dim], group_keys in [n_groups, idx_head_dim], scores out [n_groups]
void indexer_scores(const Hparams &hp, const float *q, const float *group_keys, int64_t n_groups, float *scores);

// The k highest scores of n; equal scores go to the LOWEST index (the stable rule). Writes the chosen indices in
// ascending index order and returns how many (min(k, n)).
int64_t stable_topk(const float *scores, int64_t n, int64_t k, int64_t *out);

// ---- mixture-of-experts sub-block -----------------------------------------------------------------------

// Router: softmax over the experts, top_k by probability (ties to the lowest index), weights renormalized over
// the top_k when hp.norm_topk.
//   x in [B, hid], experts out [B, top_k] (by falling probability), weights out [B, top_k]
void moe_route(const Hparams &hp, const MoeW &w, int B, const float *x, int32_t *experts, float *weights);
// y[b] = sum over the top_k slots s, in slot order, of weights[b, s] * down[e](silu(gate[e] x[b]) * up[e] x[b]) with
// e = experts[b, s]. (The official default implementation also sums in slot order.)
//   x in [B, hid], y out [B, hid]
void moe_experts(const Hparams &hp, const MoeW &w, int B, const float *x, const int32_t *experts, const float *weights,
                 float *y);
// y[b] += sigmoid(shared_gate . x[b]) * down(silu(gate x[b]) * up x[b]).
void moe_shared(const Hparams &hp, const MoeW &w, int B, const float *x, float *y);
// The whole sub-block: route, experts, shared expert.  x in [B, hid], y out [B, hid]
void op_moe(const Hparams &hp, const MoeW &w, int B, const float *x, float *y);

// ---- n-gram embedding ("PLE") ---------------------------------------------------------------------------

// Rows of the n-gram table for each block token (integer math only).
//   tokens in  [ngram_ctx + B]   the last ngram_ctx tokens before the block (EOS before the sequence start), then
//                                the block tokens
//   ids    out [B, ngram_heads]  absolute row of each head
void ple_ngram_ids(const Hparams &hp, const PleW &w, const int32_t *tokens, int B, int64_t *ids);

//   emb  in     [B, ple_dim]            the table rows of each token, heads concatenated
//   H    in     [B, hh]                 residual streams (the query of the gate)
//   conv in/out [ple_hist + B, hh]      inputs of the dilated convolution: rows < ple_hist are the last inputs before
//                                       the block (zeros at the sequence start), the rows of the block are written
//   out  out    [B, hh]                 what the layer adds to the residual streams
void op_ple(const Hparams &hp, const PleW &w, int B, const float *emb, const float *H, float *conv, float *out);

// ---- final mixer + LM head ------------------------------------------------------------------------------

//   H in [B, hh], logits out [B, vocab]
void op_final_head(const Hparams &hp, const HcW &mixer, const MatView &lm_head, int B, const float *H, float *logits);

}  // namespace q4
