// q4_mtp.cpp: the draft module (q4_mtp.h says what it computes and where each step comes from).
#include "q4_mtp.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "q4_ops.h"

namespace q4 {

namespace {

// The keys of the weights file that must be equal in a separate draft-module file and in the main model's file:
// every hyper-parameter that the module's operations use.
const char *const kSameInt[] = {"vocab_size", "hidden_size", "hc.count", "hc.lowrank", "attn.num_heads",
                                "attn.num_kv_heads", "attn.head_dim", "indexer.num_heads", "indexer.head_dim",
                                "indexer.budget", "indexer.compress_ratio", "moe.num_experts", "moe.top_k",
                                "moe.intermediate_size", "moe.shared_intermediate_size", "moe.norm_topk_prob",
                                "rope.rotary_dim"};

bool same_keys(const File &a, const File &b, std::string &err) {
    for (const char *key : kSameInt) {
        int64_t x = 0, y = 0;
        if (!a.get_int(key, x) || !b.get_int(key, y) || x != y) {
            err = std::string("the draft-module file does not fit the model: key '") + key + "' differs or is missing";
            return false;
        }
    }
    double ea = 0, eb = 0;
    std::vector<float> fa, fb;
    if (!a.get_float("rms_norm_eps", ea) || !b.get_float("rms_norm_eps", eb) || ea != eb ||
        !a.get_float_array("rope.inv_freq", fa) || !b.get_float_array("rope.inv_freq", fb) || fa != fb) {
        err = "the draft-module file does not fit the model: rms_norm_eps or rope.inv_freq differs or is missing";
        return false;
    }
    return true;
}

// Gemma RMS norm of n values (fused_pre_fc_norms.py 9-15): out = (x * rsqrt(mean(x^2) + eps)) * w1p.
void norm(const float *x, const float *w1p, size_t n, float eps, float *out) {
    const float ms = dot(x, x, n) / static_cast<float>(n);
    const float r = 1.0f / std::sqrt(ms + eps);
    for (size_t j = 0; j < n; ++j) out[j] = (x[j] * r) * w1p[j];
}

// Drops the rows above n0 of a state that has only sparse layers (the temporary rows of draft()); raw: the raw
// keys of the unfinished group at n0, saved before.
void cut_back(const Hparams &hp, SeqState &st, int64_t n0, const std::vector<float> &raw) {
    const size_t n = static_cast<size_t>(n0), kv = static_cast<size_t>(hp.n_kv_heads) * static_cast<size_t>(hp.head_dim);
    const size_t di = static_cast<size_t>(hp.idx_head_dim), ratio = static_cast<size_t>(hp.idx_ratio);
    st.n_tokens = n0;
    st.pending = 0;
    for (SparseState &s : st.sparse) {
        s.K.resize(n * kv);
        s.V.resize(n * kv);
        s.group_keys.resize(n / ratio * di);
        s.raw_keys = raw;
    }
}

}  // namespace

std::unique_ptr<MtpModel> MtpModel::load(const Model &main, const std::string &path, std::string &err) {
    std::unique_ptr<MtpModel> m(new MtpModel());
    m->main = &main;
    const File *f = main.weights_file.get();
    if (!path.empty()) {
        m->file = File::open(path, KIND_WEIGHTS, true, err);
        if (!m->file) return nullptr;
        if (!same_keys(*m->file, *main.weights_file, err)) return nullptr;
        f = m->file.get();
    }
    int64_t layers = 0;
    std::vector<int64_t> types;
    if (!f->get_int("mtp.num_layers", layers)) {
        err = path.empty() ? "the weights file holds no draft module (convert with q4convert.py --mtp include, or "
                             "give the file of q4convert.py --mtp-only)"
                           : "the file holds no draft module (no key mtp.num_layers)";
        return nullptr;
    }
    // config.json 79-89: one layer of the attention type.
    if (layers != 1 || !f->get_int_array("mtp.layer_types", types) || types.size() != 1 || types[0] != LAYER_SPARSE) {
        err = "the draft module is not one sparse-attention layer; the engine implements only that";
        return nullptr;
    }
    Hparams &hp = m->hp;
    hp = main.hp;
    hp.n_layers = 1;
    hp.layer_type.assign(1, LAYER_SPARSE);
    hp.ple_layers.clear();   // sglang models/qwen4_exp_mtp.py 46-49: no n-gram embedding in the module

    const uint64_t H = static_cast<uint64_t>(hp.hidden), hh = static_cast<uint64_t>(hp.hh());
    MtpW &w = m->w;
    if (!bind_matrix(*f, "mtp.fc_embedding.weight", {H, H}, w.fc_emb, err) ||
        !bind_matrix(*f, "mtp.fc_hidden.weight", {H, H}, w.fc_hidden, err) ||
        !bind_vector(*f, "mtp.pre_fc_norm_embedding.weight", {H}, w.norm_emb1p, true, err) ||
        !bind_vector(*f, "mtp.pre_fc_norm_hidden.weight", {hh}, w.norm_hidden1p, true, err) ||
        !bind_sparse_layer(*f, hp, "mtp.layers.0.", w.layer, err) ||
        !bind_hc(*f, hp, "mtp.hyper_connection_mixer.", false, w.mixer, err))
        return nullptr;
    return m;
}

void MtpSeq::reset(const MtpModel &m) {
    st.reset(m.hp);
    last.clear();
}

int32_t argmax_lowest(const float *v, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; ++i)
        if (v[i] > v[best]) best = i;
    return best;
}

bool mtp_forward_block(const MtpModel &m, SeqState &st, int B, const float *hidden, const int32_t *emb_tokens, float *out,
                       float *logits, std::string &err) {
    const Hparams &hp = m.hp;
    const MtpW &w = m.w;
    const size_t nB = static_cast<size_t>(B), hid = static_cast<size_t>(hp.hidden), hh = static_cast<size_t>(hp.hh());
    const int hc = hp.hc;

    st.prepare(hp, B);

    // The token embedding of the main model (mtp.py 330-334).
    std::vector<int64_t> rows(nB);
    for (size_t b = 0; b < nB; ++b) rows[b] = emb_tokens[b];
    std::vector<float> emb(nB * hid), en(nB * hid), e(nB * hid), hn(nB * hh), x(nB * hid), y(nB * hid),
        inject(nB * static_cast<size_t>(hc));
    if (!m.main->embed().read_rows(rows.data(), B, emb.data(), err)) return false;

    // The two input norms (mtp.py 355-361; fused_pre_fc_norms.py 105-111: the hidden norm over all hh values).
    for (size_t b = 0; b < nB; ++b) {
        norm(emb.data() + b * hid, w.norm_emb1p.data(), hid, hp.eps, en.data() + b * hid);
        norm(hidden + b * hh, w.norm_hidden1p.data(), hh, hp.eps, hn.data() + b * hh);
    }
    // Embedding branch (mtp.py 363); fc_hidden on each stream (mtp.py 369-371); the sum (mtp.py 372, 389-398).
    linear(w.fc_emb, 0, B, en.data(), hid, e.data(), hid);
    float *H = out;
    linear(w.fc_hidden, 0, B * hc, hn.data(), hid, H, hid);   // row (b, s) of hn is stream s of position b
    for (size_t b = 0; b < nB; ++b)
        for (int s = 0; s < hc; ++s) {
            float *h = H + b * hh + static_cast<size_t>(s) * hid;
            const float *eb = e.data() + b * hid;
            for (size_t j = 0; j < hid; ++j) h[j] = h[j] + eb[j];
        }

    // The decoder layer: the order of q4_engine.cpp for a sparse layer.
    const LayerW &lw = w.layer;
    SparseState &ss = st.sparse[0];
    op_hc_read(hp, lw.attn_hc, B, H, x.data(), inject.data());
    const SparseBlock io{st.n_tokens, ss.K.data(), ss.V.data(), ss.group_keys.data(), ss.raw_keys.data()};
    op_sparse_attn(hp, lw.att, B, x.data(), io, y.data());
    op_hc_write(hp, B, y.data(), inject.data(), H);
    op_hc_read(hp, lw.mlp_hc, B, H, x.data(), inject.data());
    op_moe(hp, lw.moe, B, x.data(), y.data());
    op_hc_write(hp, B, y.data(), inject.data(), H);

    // The module's final mixer, then the main model's LM head (mtp.py 404-420, 503-505).
    if (logits) op_final_head(hp, w.mixer, m.main->lm_head, B, H, logits);
    st.pending = B;
    return true;
}

bool mtp_append(const MtpModel &m, MtpSeq &s, const float *hidden, const int32_t *next_tokens, int n, float *logits,
                std::string &err) {
    const Hparams &hp = m.hp;
    const size_t hh = static_cast<size_t>(hp.hh()), vocab = static_cast<size_t>(hp.vocab);
    const int kBlock = 64;
    std::vector<float> out, lg;
    for (int done = 0; done < n;) {
        const int B = std::min(kBlock, n - done);
        const bool last_block = done + B == n;
        out.resize(static_cast<size_t>(B) * hh);
        if (logits && last_block) lg.resize(static_cast<size_t>(B) * vocab);
        if (!mtp_forward_block(m, s.st, B, hidden + static_cast<size_t>(done) * hh, next_tokens + done, out.data(),
                               logits && last_block ? lg.data() : nullptr, err)) {
            s.st.pending = 0;
            return false;
        }
        s.st.commit(hp, B);
        s.last.assign(out.end() - static_cast<std::ptrdiff_t>(hh), out.end());
        if (logits && last_block) std::memcpy(logits, lg.data() + static_cast<size_t>(B - 1) * vocab, vocab * sizeof(float));
        done += B;
    }
    return true;
}

bool mtp_draft(const MtpModel &m, MtpSeq &s, int k, int32_t *drafts, float *logits, std::string &err) {
    const Hparams &hp = m.hp;
    const size_t hh = static_cast<size_t>(hp.hh()), vocab = static_cast<size_t>(hp.vocab);
    if (k < 1 || s.last.size() != hh) {
        err = "draft needs k >= 1 and at least one kept row";
        return false;
    }
    std::vector<float> lg(vocab), streams = s.last, next(hh);
    // Draft 1: the head on the streams of the last kept row.
    op_final_head(hp, m.w.mixer, m.main->lm_head, 1, streams.data(), lg.data());
    drafts[0] = argmax_lowest(lg.data(), hp.vocab);
    if (logits) std::memcpy(logits, lg.data(), vocab * sizeof(float));
    if (k == 1) return true;

    const int64_t n0 = s.st.n_tokens;
    const std::vector<float> raw = s.st.sparse[0].raw_keys;   // the unfinished group at n0 (pending = 0)
    bool ok = true;
    for (int j = 1; j < k && ok; ++j) {
        // A temporary row at position n0 + j - 1: the previous step's streams and its draft.
        ok = mtp_forward_block(m, s.st, 1, streams.data(), drafts + j - 1, next.data(), lg.data(), err);
        if (!ok) break;
        s.st.commit(hp, 1);
        drafts[j] = argmax_lowest(lg.data(), hp.vocab);
        if (logits) std::memcpy(logits + static_cast<size_t>(j) * vocab, lg.data(), vocab * sizeof(float));
        streams.swap(next);
    }
    cut_back(hp, s.st, n0, raw);
    return ok;
}

std::vector<uint8_t> mtp_state_bytes(const MtpModel &m, const MtpSeq &s) {
    const Hparams &hp = m.hp;
    const size_t n = static_cast<size_t>(s.st.n_tokens), kv = static_cast<size_t>(hp.n_kv_heads) * static_cast<size_t>(hp.head_dim);
    const size_t di = static_cast<size_t>(hp.idx_head_dim), ratio = static_cast<size_t>(hp.idx_ratio);
    const SparseState &ss = s.st.sparse[0];
    std::vector<uint8_t> out(sizeof(int64_t));
    std::memcpy(out.data(), &s.st.n_tokens, sizeof(int64_t));
    auto put = [&](const std::vector<float> &v, size_t count) {
        const size_t at = out.size();
        out.resize(at + count * sizeof(float));
        if (count) std::memcpy(out.data() + at, v.data(), count * sizeof(float));
    };
    put(ss.K, n * kv);
    put(ss.V, n * kv);
    put(ss.group_keys, n / ratio * di);
    put(ss.raw_keys, n % ratio * di);
    put(s.last, s.last.size());
    return out;
}

}  // namespace q4
