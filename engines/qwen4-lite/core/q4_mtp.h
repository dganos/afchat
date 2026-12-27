// q4_mtp.h: the model's own draft module (multi-token prediction, "MTP"), processor reference.
//
// Sources (read only; nothing of them ran here). "mtp.py" = vLLM models/qwen4_exp/nvidia/mtp.py at commit
// 65f7fda; "spec/" = vLLM v1/worker/gpu/spec_decode/ at the same commit; "config.json" = the official
// Qwen4-35B-A3B config.json; "headers" = the saved safetensors headers of the official checkpoint.
//
// The module (31 tensors mtp.*, 858,624,768 weights: headers):
//   - two input norms: pre_fc_norm_embedding over the hidden size, pre_fc_norm_hidden over hc * hidden
//     (mtp.py 271-276); the hidden norm is ONE RMS norm over all hc * hidden values of a position
//     (vllm/kernels/triton/fused_pre_fc_norms.py 105-111, called at mtp.py 355-361); both Gemma style,
//     x * rsqrt(mean(x^2) + eps) * (1 + w) (fused_pre_fc_norms.py 9-15), eps = rms_norm_eps (mtp.py 271-276);
//   - fc_embedding on the normed token embedding (mtp.py 363), fc_hidden on each of the hc normed streams with
//     one weight shared by the streams (mtp.py 232-235, 369-371); the embedding branch is added to every stream
//     (mtp.py 372 prev_block_output, 389-398 prev_injection = None; models/qwen4_exp/nvidia/hyperconnection.py
//     300-307: "A missing injection applies the block output to every stream with unit weight"). So the input
//     streams of the layer are
//         H0[s] = fc_hidden(norm_h(h)[s]) + fc_embedding(norm_e(embed(token)))      s = 0 .. hc - 1
//   - one decoder layer of the sparse-attention type (mtp.py 254-261 layer_type "indexed_attention"; config.json
//     79-89 "layer_types": ["full_attention"], "num_hidden_layers": 1), without n-gram embedding (sglang
//     models/qwen4_exp_mtp.py 46-49; the headers have no mtp.*ple* tensor): the same operations as a sparse layer
//     of the main model (q4_engine.cpp), with its own attention cache (keys, values, group keys);
//   - a final mixer without inject weight (mtp.py 278-290, use_combine=False); its output goes through the main
//     model's LM head (mtp.py 503-505); the token embedding is the main model's (mtp.py 330-334; config.json 89
//     "mtp_use_dedicated_embeddings": false).
//   The streams after the layer (before the mixer) are the "hidden" input of the next draft step (mtp.py
//   404-420: multi_hidden for the next step, sample_hidden for the LM head).
//
// Rows and positions (vLLM target_dependent_ar speculator):
//   - row p of the module is computed from the main model's streams at position p (after its last layer,
//     before its final mixer: models/qwen4_exp/nvidia/model.py 573-590, 726-757, 1028-1029) and the token at
//     position p + 1 (spec/target_dependent_ar/speculator.py 351-355, 482-492: the input ids are the target's
//     shifted by one, the last row gets the next sampled token), with position id p (speculator.py 494-499:
//     positions copied from the target);
//   - every kept position of the main model gets its row, the prompt included (speculator.py 370-372: a pass
//     "only keeps the drafter KV in sync"); rows of rejected drafts are dropped (speculator.py 473:
//     query_len -= num_rejected);
//   - draft step 1 samples from the row of the last kept position; step k >= 2 runs the same layer on the
//     streams of step k - 1 (speculator.py 667-676 copies the draft's hidden; mtp.py 374 and 389: the same layer for
//     every step when there is one) and the previous draft token, at the next position id (speculator.py 612-615,
//     683-688: position + 1 per step; autoregressive/speculator.py 114 advance_draft_positions). Those rows
//     are temporary: the next verified block writes the real rows in their place (here: draft() leaves the state
//     as it found it).
//   - the selection of the sparse attention is made again at every draft step: vLLM shares the step-0
//     selection only when the configuration sets index_share_for_mtp_iteration (spec/mtp/speculator.py 31-39,
//     getattr default False); the official config.json has no such key. NOTE: sglang configs/qwen4_exp.py
//     40, 83-84 defaults the same key to True. The sources disagree; this reference follows vLLM.
//   - greedy: a draft is the argmax of the logits, ties to the lowest token id.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "q4_model.h"
#include "q4_state.h"

namespace q4 {

struct MtpW {
    MatView fc_emb, fc_hidden;                     // [hidden, hidden] each
    std::vector<float> norm_emb1p, norm_hidden1p;  // 1 + weight: [hidden], [hc * hidden]
    LayerW layer;                                  // type LAYER_SPARSE, no n-gram embedding
    HcW mixer;                                     // no inject weight
};

struct MtpModel {
    const Model *main = nullptr;   // shares its token embedding and LM head
    Hparams hp;                    // the main model's, with one sparse layer and no n-gram embedding
    MtpW w;
    std::unique_ptr<File> file;    // set when loaded from a separate file (<name>.mtp.q4w)

    // path empty: the main model's weights file (converted with the draft module). Otherwise a file written by
    // q4convert.py --mtp-only; its hyper-parameters must be those of the main model.
    static std::unique_ptr<MtpModel> load(const Model &main, const std::string &path, std::string &err);
};

// The state of the module for one sequence. Invariant of a decoder: rows == the main model's kept tokens.
struct MtpSeq {
    SeqState st;                   // n_tokens = rows kept
    std::vector<float> last;       // [hc * hidden] streams after the layer of the last kept row (empty: none)
    void reset(const MtpModel &m);
};

// Appends rows: row p from hidden[i] (the main model's streams at position p = st.n_tokens + i, before its final
// mixer) and next_tokens[i] (the token at p + 1), for i < n, and keeps them. logits: nullptr or [vocab], the
// logits of the module after the last row (its draft 1).
bool mtp_append(const MtpModel &m, MtpSeq &s, const float *hidden, const int32_t *next_tokens, int n, float *logits,
                std::string &err);

// k >= 1 greedy drafts after the last kept row: drafts[0] from that row, drafts[j] from a temporary row at
// position st.n_tokens + j - 1. logits: nullptr or [k, vocab]. The state is unchanged afterwards (the temporary
// rows are dropped). Needs at least one kept row.
bool mtp_draft(const MtpModel &m, MtpSeq &s, int k, int32_t *drafts, float *logits, std::string &err);

// The streams after the layer for a block of B rows, kept or not decided by the caller (s.st.pending = B after
// it): exposed for the tests of the GPU step. emb_tokens [B]: the token of each row; hidden [B, hh]; out [B, hh];
// logits nullptr or [B, vocab].
bool mtp_forward_block(const MtpModel &m, SeqState &st, int B, const float *hidden, const int32_t *emb_tokens, float *out,
                       float *logits, std::string &err);

// The argmax of n values, ties to the lowest index.
int32_t argmax_lowest(const float *v, int n);

// Snapshot of the state (for tests): rows, keys, values, group keys, raw keys, last streams.
std::vector<uint8_t> mtp_state_bytes(const MtpModel &m, const MtpSeq &s);

}  // namespace q4
