// q4_engine.cpp: the forward pass over a block (Qwen4MoeTextModel.forward and Qwen4MoeTextDecoderLayer.forward).
#include "q4_engine.h"

#include <cstring>
#include <vector>

#include "q4_ops.h"

namespace q4 {

bool forward_block(const Model &m, SeqState &st, const BlockRequest &rq, std::string &err) {
    const Hparams &hp = m.hp;
    const int B = rq.B;
    const size_t nB = static_cast<size_t>(B), hid = static_cast<size_t>(hp.hidden), hh = static_cast<size_t>(hp.hh());

    st.prepare(hp, B);

    // Token embedding, copied into each of the hc residual streams.
    std::vector<int64_t> rows(nB);
    for (size_t b = 0; b < nB; ++b) rows[b] = rq.tokens[b];
    std::vector<float> emb(nB * hid), H(nB * hh), x(nB * hid), y(nB * hid), inject(nB * static_cast<size_t>(hp.hc));
    if (!m.embed().read_rows(rows.data(), B, emb.data(), err)) return false;
    for (size_t b = 0; b < nB; ++b)
        for (int s = 0; s < hp.hc; ++s)
            std::memcpy(H.data() + b * hh + static_cast<size_t>(s) * hid, emb.data() + b * hid, hid * sizeof(float));

    if (!m.ples.empty())
        std::memcpy(st.ctx.data() + hp.ngram_ctx(), rq.tokens, nB * sizeof(int32_t));

    std::vector<int64_t> ids;
    std::vector<float> ple_emb, ple_out;
    for (int i = 0; i < hp.n_layers; ++i) {
        const LayerW &lw = m.layers[static_cast<size_t>(i)];

        if (lw.ple >= 0) {                                   // n-gram embedding, added to the streams
            const PleW &pw = m.ples[static_cast<size_t>(lw.ple)];
            const int n_heads = hp.ngram_heads();
            ids.resize(nB * static_cast<size_t>(n_heads));
            ple_emb.resize(nB * static_cast<size_t>(hp.ple_dim));
            ple_out.resize(nB * hh);
            ple_ngram_ids(hp, pw, st.ctx.data(), B, ids.data());
            if (!pw.table->read_rows(ids.data(), B * n_heads, ple_emb.data(), err)) return false;
            op_ple(hp, pw, B, ple_emb.data(), H.data(), st.ple[static_cast<size_t>(lw.ple)].conv.data(), ple_out.data());
            for (size_t j = 0; j < nB * hh; ++j) H[j] += ple_out[j];
        }

        op_hc_read(hp, lw.attn_hc, B, H.data(), x.data(), inject.data());
        if (lw.type == LAYER_LINEAR) {
            LinState &l = st.lin[static_cast<size_t>(i)];
            const DeltaBlock io{l.S.data(), l.conv.data(), l.decay.data(), l.k.data(), l.delta.data()};
            op_deltanet(hp, lw.lin, B, x.data(), io, y.data());
        } else {
            SparseState &s = st.sparse[static_cast<size_t>(i)];
            const SparseBlock io{st.n_tokens, s.K.data(), s.V.data(), s.group_keys.data(), s.raw_keys.data()};
            op_sparse_attn(hp, lw.att, B, x.data(), io, y.data());
        }
        op_hc_write(hp, B, y.data(), inject.data(), H.data());

        op_hc_read(hp, lw.mlp_hc, B, H.data(), x.data(), inject.data());
        op_moe(hp, lw.moe, B, x.data(), y.data());
        op_hc_write(hp, B, y.data(), inject.data(), H.data());

        for (int t = 0; t < rq.n_taps; ++t)
            if (rq.tap_layers[t] == i) std::memcpy(rq.tap_out[t], H.data(), nB * hh * sizeof(float));
    }

    if (rq.logits_count > 0)
        op_final_head(hp, m.mixer, m.lm_head, rq.logits_count, H.data() + static_cast<size_t>(rq.logits_first) * hh, rq.logits);

    st.pending = B;
    return true;
}

}  // namespace q4
