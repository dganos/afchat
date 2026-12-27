// q4_api.cpp: the C interface (q4.h) on top of the model, the state and the forward pass.
#include "q4.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "q4_engine.h"
#include "q4_model.h"
#include "q4_mtp.h"
#include "q4_state.h"

struct q4_model {
    std::unique_ptr<q4::Model> m;
};

struct q4_seq {
    const q4::Model *m = nullptr;
    q4::SeqState st;
    int32_t max_block = 32;
    std::vector<int32_t> tap_ids;                // as the caller gave them
    std::vector<int32_t> tap_layers;             // the layer each one means
    std::vector<std::vector<float>> tap_data;    // per tap: [tap_rows, hc * hidden]
    int32_t tap_rows = 0;
};

struct q4_mtp {
    std::unique_ptr<q4::MtpModel> m;
};

struct q4_mtp_seq {
    const q4::MtpModel *m = nullptr;
    q4::MtpSeq s;
};

namespace {

thread_local std::string g_err;

int fail(int code, const std::string &msg) {
    g_err = msg;
    return code;
}

// No C++ exception may cross the C boundary.
template <typename F> auto guarded(F &&f, decltype(f()) on_error) -> decltype(f()) {
    try {
        return f();
    } catch (const std::exception &e) {
        g_err = std::string("internal error: ") + e.what();
    } catch (...) {
        g_err = "internal error";
    }
    return on_error;
}

// q4_eval and q4_peek: the same forward pass; q4_eval keeps every block at once.
int run_tokens(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t mode, float *logits, bool keep) {
    if (!seq || !tokens || n < 1) return fail(Q4_ERR_ARG, "bad argument: a sequence and at least one token are needed");
    if (mode != Q4_LOGITS_NONE && mode != Q4_LOGITS_LAST && mode != Q4_LOGITS_ALL)
        return fail(Q4_ERR_ARG, "bad argument: unknown logits mode");
    if (mode != Q4_LOGITS_NONE && !logits) return fail(Q4_ERR_ARG, "bad argument: logits is NULL");
    const q4::Model &m = *seq->m;
    const q4::Hparams &hp = m.hp;
    for (int32_t i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= hp.vocab)
            return fail(Q4_ERR_ARG, "token " + std::to_string(tokens[i]) + " is outside the vocabulary");

    const size_t hh = static_cast<size_t>(hp.hh()), vocab = static_cast<size_t>(hp.vocab);
    seq->tap_rows = 0;
    for (std::vector<float> &t : seq->tap_data) t.resize(static_cast<size_t>(n) * hh);
    std::vector<float *> tap_ptr(seq->tap_data.size());

    const int32_t step = keep ? seq->max_block : n;
    for (int32_t done = 0; done < n;) {
        const int32_t B = std::min(step, n - done);
        q4::BlockRequest rq;
        rq.tokens = tokens + done;
        rq.B = B;
        if (mode == Q4_LOGITS_ALL) {
            rq.logits_first = 0, rq.logits_count = B, rq.logits = logits + static_cast<size_t>(done) * vocab;
        } else if (mode == Q4_LOGITS_LAST && done + B == n) {
            rq.logits_first = B - 1, rq.logits_count = 1, rq.logits = logits;
        }
        for (size_t t = 0; t < tap_ptr.size(); ++t) tap_ptr[t] = seq->tap_data[t].data() + static_cast<size_t>(done) * hh;
        rq.n_taps = static_cast<int>(tap_ptr.size());
        rq.tap_layers = seq->tap_layers.data();
        rq.tap_out = tap_ptr.data();
        std::string err;
        if (!q4::forward_block(m, seq->st, rq, err)) return fail(Q4_ERR_IO, err);
        if (keep) seq->st.commit(hp, B);
        done += B;
    }
    seq->tap_rows = n;
    return Q4_OK;
}

}  // namespace

extern "C" {

const char *q4_last_error(void) { return g_err.c_str(); }

int q4_files_verify(const char *weights_path, const char *tables_path) {
    return guarded(
        [&]() -> int {
            if (!weights_path || !tables_path) return fail(Q4_ERR_ARG, "bad argument: a path is NULL");
            std::string err;
            std::unique_ptr<q4::File> w = q4::File::open(weights_path, q4::KIND_WEIGHTS, false, err);
            if (!w) return fail(Q4_ERR_FORMAT, err);
            std::unique_ptr<q4::File> t = q4::File::open(tables_path, q4::KIND_TABLES, false, err);
            if (!t) return fail(Q4_ERR_FORMAT, err);
            if (w->pair_id != t->pair_id)
                return fail(Q4_ERR_FORMAT, "the weights file and the row-table file are not from the same conversion");
            if (!w->verify(err) || !t->verify(err)) return fail(Q4_ERR_FORMAT, err);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- model ---- */

q4_model *q4_model_load(const char *weights_path, const char *tables_path, int32_t flags) {
    return guarded(
        [&]() -> q4_model * {
            if (!weights_path || !tables_path || (flags & ~Q4_LOAD_TABLES_IN_MEMORY) != 0) {
                g_err = "bad argument: a path is NULL or a flag is unknown";
                return nullptr;
            }
            std::string err;
            std::unique_ptr<q4::Model> m =
                q4::Model::load(weights_path, tables_path, (flags & Q4_LOAD_TABLES_IN_MEMORY) != 0, err);
            if (!m) {
                g_err = err;
                return nullptr;
            }
            q4_model *out = new q4_model();
            out->m = std::move(m);
            return out;
        },
        static_cast<q4_model *>(nullptr));
}

void q4_model_free(q4_model *model) { delete model; }

int64_t q4_model_describe(const q4_model *model, char *buf, uint64_t cap) {
    return guarded(
        [&]() -> int64_t {
            if (!model) return fail(Q4_ERR_ARG, "bad argument: model is NULL");
            const q4::Hparams &hp = model->m->hp;
            int n_sparse = 0;
            for (int t : hp.layer_type) n_sparse += t == q4::LAYER_SPARSE;
            std::ostringstream o;
            o << "vocab " << hp.vocab << ", hidden " << hp.hidden << ", layers " << hp.n_layers << " (" << n_sparse
              << " sparse attention, " << hp.n_layers - n_sparse << " Gated DeltaNet)\n";
            o << "residual streams " << hp.hc << " (low rank " << hp.hc_lowrank << ")\n";
            o << "sparse attention: heads " << hp.n_heads << ", kv heads " << hp.n_kv_heads << ", head dim " << hp.head_dim
              << ", rotary dim " << hp.rotary_dim << "\n";
            o << "indexer: heads " << hp.idx_heads << ", head dim " << hp.idx_head_dim << ", budget " << hp.idx_budget
              << " tokens, group size " << hp.idx_ratio << "\n";
            o << "Gated DeltaNet: key heads " << hp.lin_hk << " x " << hp.lin_dk << ", value heads " << hp.lin_hv << " x "
              << hp.lin_dv << ", conv kernel " << hp.lin_conv_k << ", output gate "
              << (hp.lin_gate_sigmoid ? "sigmoid" : "silu") << "\n";
            o << "experts " << hp.n_experts << " (top " << hp.top_k << ", width " << hp.moe_inter << "), shared expert width "
              << hp.shared_inter << ", renormalize " << hp.norm_topk << "\n";
            o << "n-gram embedding at layers [";
            for (size_t i = 0; i < hp.ple_layers.size(); ++i) o << (i ? ", " : "") << hp.ple_layers[i];
            o << "]";
            if (!hp.ple_layers.empty())
                o << ": n-gram size " << hp.ngram_size << ", heads " << hp.ngram_heads() << " x " << model->m->ples[0].head_dim
                  << ", conv kernel " << hp.ple_conv_k << " dilation " << hp.ple_dilation << ", EOS " << hp.ple_eos;
            o << "\n";
            o << "row tables:";
            for (const auto &t : model->m->tables) o << " [" << t->n_rows << " x " << t->dim << "]";
            o << "\n";
            o << "state bytes: " << q4::state_bytes(hp, 0) << " + " << q4::state_bytes(hp, 1024) - q4::state_bytes(hp, 0)
              << " per 1024 tokens\n";
            const std::string s = o.str();
            if (buf && cap > 0) {
                const size_t n = std::min<size_t>(s.size(), static_cast<size_t>(cap - 1));
                std::memcpy(buf, s.data(), n);
                buf[n] = '\0';
            }
            return static_cast<int64_t>(s.size());
        },
        static_cast<int64_t>(Q4_ERR_INTERNAL));
}

int32_t q4_model_n_vocab(const q4_model *model) { return model ? model->m->hp.vocab : 0; }
int32_t q4_model_n_hidden(const q4_model *model) { return model ? model->m->hp.hidden : 0; }
int32_t q4_model_n_layers(const q4_model *model) { return model ? model->m->hp.n_layers : 0; }
int32_t q4_model_hc_count(const q4_model *model) { return model ? model->m->hp.hc : 0; }

uint64_t q4_model_state_bytes(const q4_model *model, int64_t n_tokens) {
    return model ? q4::state_bytes(model->m->hp, n_tokens) : 0;
}

int32_t q4_model_n_tables(const q4_model *model) { return model ? static_cast<int32_t>(model->m->tables.size()) : 0; }

int64_t q4_model_table_rows(const q4_model *model, int32_t table) {
    if (!model || table < 0 || table >= static_cast<int32_t>(model->m->tables.size())) return 0;
    return model->m->tables[static_cast<size_t>(table)]->n_rows;
}

int32_t q4_model_table_dim(const q4_model *model, int32_t table) {
    if (!model || table < 0 || table >= static_cast<int32_t>(model->m->tables.size())) return 0;
    return model->m->tables[static_cast<size_t>(table)]->dim;
}

int q4_model_read_rows(const q4_model *model, int32_t table, const int64_t *rows, int32_t n, float *out) {
    return guarded(
        [&]() -> int {
            if (!model || table < 0 || table >= static_cast<int32_t>(model->m->tables.size()) || n < 0 ||
                (n > 0 && (!rows || !out)))
                return fail(Q4_ERR_ARG, "bad argument for q4_model_read_rows");
            const q4::RowSource &src = *model->m->tables[static_cast<size_t>(table)];
            for (int32_t i = 0; i < n; ++i)
                if (rows[i] < 0 || rows[i] >= src.n_rows)
                    return fail(Q4_ERR_ARG, "row " + std::to_string(rows[i]) + " is outside the table");
            std::string err;
            if (!src.read_rows(rows, n, out, err)) return fail(Q4_ERR_IO, err);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

void q4_model_table_io(const q4_model *model, uint64_t *n_reads, uint64_t *n_bytes) {
    if (n_reads) *n_reads = model ? model->m->table_io.reads.load() : 0;
    if (n_bytes) *n_bytes = model ? model->m->table_io.bytes.load() : 0;
}

uint64_t q4_model_tensor_size(const q4_model *model, const char *name) {
    if (!model || !name) return 0;
    return guarded(
        [&]() -> uint64_t {
            const q4::TensorEntry *e = model->m->weights_file->find(name);
            if (!e) return 0;
            uint64_t n = 1;
            for (uint64_t d : e->dims) n *= d;
            return n;
        },
        uint64_t(0));
}

int q4_model_tensor_decode(const q4_model *model, const char *name, float *out, uint64_t cap) {
    return guarded(
        [&]() -> int {
            if (!model || !name || !out) return fail(Q4_ERR_ARG, "bad argument for q4_model_tensor_decode");
            const q4::File &f = *model->m->weights_file;
            const q4::TensorEntry *e = f.find(name);
            if (!e) return fail(Q4_ERR_ARG, std::string("the weights file has no tensor '") + name + "'");
            q4::MatView v;
            std::string err;
            if (!q4::make_view(f, *e, v, err)) return fail(Q4_ERR_FORMAT, err);
            if (cap < v.n_mat * v.rows * v.cols) return fail(Q4_ERR_ARG, "the buffer is too small for the tensor");
            std::vector<float> scratch(static_cast<size_t>(v.cols));
            for (uint64_t m = 0; m < v.n_mat; ++m)
                for (uint64_t r = 0; r < v.rows; ++r)
                    std::memcpy(out + (m * v.rows + r) * v.cols, v.row(m, r, scratch.data()),
                                static_cast<size_t>(v.cols) * sizeof(float));
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- sequence ---- */

q4_seq *q4_seq_new(const q4_model *model) {
    return guarded(
        [&]() -> q4_seq * {
            if (!model) {
                g_err = "bad argument: model is NULL";
                return nullptr;
            }
            std::unique_ptr<q4_seq> s(new q4_seq());
            s->m = model->m.get();
            s->st.reset(s->m->hp);
            return s.release();
        },
        static_cast<q4_seq *>(nullptr));
}

void q4_seq_free(q4_seq *seq) { delete seq; }

void q4_seq_reset(q4_seq *seq) {
    if (!seq) return;
    guarded(
        [&]() -> int {
            seq->st.reset(seq->m->hp);
            seq->tap_rows = 0;
            return 0;
        },
        0);
}

int64_t q4_seq_n_tokens(const q4_seq *seq) { return seq ? seq->st.n_tokens : 0; }

int q4_seq_set_max_block(q4_seq *seq, int32_t max_block) {
    if (!seq || max_block < 1 || max_block > 4096) return fail(Q4_ERR_ARG, "bad argument: max_block must be 1..4096");
    seq->max_block = max_block;
    return Q4_OK;
}

int q4_eval(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t logits_mode, float *logits) {
    return guarded([&]() -> int { return run_tokens(seq, tokens, n, logits_mode, logits, true); }, Q4_ERR_INTERNAL);
}

int q4_peek(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t logits_mode, float *logits) {
    return guarded([&]() -> int { return run_tokens(seq, tokens, n, logits_mode, logits, false); }, Q4_ERR_INTERNAL);
}

int q4_commit(q4_seq *seq, int32_t k) {
    return guarded(
        [&]() -> int {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            if (seq->st.pending == 0) return fail(Q4_ERR_STATE, "q4_commit without a pending q4_peek block");
            if (k < 0 || k > seq->st.pending)
                return fail(Q4_ERR_ARG, "k must be between 0 and the " + std::to_string(seq->st.pending) + " pending tokens");
            seq->st.commit(seq->m->hp, k);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- state snapshot ---- */

uint64_t q4_seq_state_bytes(const q4_seq *seq) { return seq ? q4::state_bytes(seq->m->hp, seq->st.n_tokens) : 0; }

int64_t q4_seq_state_save(const q4_seq *seq, void *buf, uint64_t cap) {
    return guarded(
        [&]() -> int64_t {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            std::string err;
            uint64_t written = 0;
            if (!q4::state_save(*seq->m, seq->st, static_cast<uint8_t *>(buf), cap, written, err)) return fail(Q4_ERR_ARG, err);
            return static_cast<int64_t>(written);
        },
        static_cast<int64_t>(Q4_ERR_INTERNAL));
}

int q4_seq_state_load(q4_seq *seq, const void *buf, uint64_t size) {
    return guarded(
        [&]() -> int {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            std::string err;
            if (!q4::state_load(*seq->m, seq->st, static_cast<const uint8_t *>(buf), size, err)) return fail(Q4_ERR_STATE, err);
            seq->tap_rows = 0;
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- hidden vectors ---- */

int q4_seq_set_taps(q4_seq *seq, const int32_t *taps, int32_t n) {
    return guarded(
        [&]() -> int {
            if (!seq || n < 0 || (n > 0 && !taps)) return fail(Q4_ERR_ARG, "bad argument for q4_seq_set_taps");
            const int n_layers = seq->m->hp.n_layers;
            std::vector<int32_t> ids, layers;
            for (int32_t i = 0; i < n; ++i) {
                const int32_t layer = taps[i] == Q4_TAP_FINAL_RESIDUAL ? n_layers - 1 : taps[i];
                if (layer < 0 || layer >= n_layers) return fail(Q4_ERR_ARG, "tap " + std::to_string(taps[i]) + " is not a layer");
                if (std::find(layers.begin(), layers.end(), layer) != layers.end()) continue;   // the same layer twice
                ids.push_back(taps[i]);
                layers.push_back(layer);
            }
            seq->tap_ids = std::move(ids);
            seq->tap_layers = std::move(layers);
            seq->tap_data.assign(seq->tap_layers.size(), std::vector<float>());
            seq->tap_rows = 0;
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

int32_t q4_seq_tap_rows(const q4_seq *seq) { return seq ? seq->tap_rows : 0; }

int q4_seq_get_tap(const q4_seq *seq, int32_t tap, float *out, uint64_t cap) {
    return guarded(
        [&]() -> int {
            if (!seq || !out) return fail(Q4_ERR_ARG, "bad argument for q4_seq_get_tap");
            const int n_layers = seq->m->hp.n_layers;
            const int32_t layer = tap == Q4_TAP_FINAL_RESIDUAL ? n_layers - 1 : tap;
            const auto it = std::find(seq->tap_layers.begin(), seq->tap_layers.end(), layer);
            if (it == seq->tap_layers.end()) return fail(Q4_ERR_STATE, "this tap was not chosen with q4_seq_set_taps");
            if (seq->tap_rows == 0) return fail(Q4_ERR_STATE, "no block has been evaluated since the taps were chosen");
            const size_t n = static_cast<size_t>(seq->tap_rows) * static_cast<size_t>(seq->m->hp.hh());
            if (cap < n) return fail(Q4_ERR_ARG, "the buffer is too small for the tap");
            std::memcpy(out, seq->tap_data[static_cast<size_t>(it - seq->tap_layers.begin())].data(), n * sizeof(float));
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- the draft module ---- */

q4_mtp *q4_mtp_load(const q4_model *model, const char *mtp_path) {
    return guarded(
        [&]() -> q4_mtp * {
            if (!model) {
                g_err = "bad argument: model is NULL";
                return nullptr;
            }
            std::string err;
            std::unique_ptr<q4::MtpModel> m = q4::MtpModel::load(*model->m, mtp_path ? mtp_path : "", err);
            if (!m) {
                g_err = err;
                return nullptr;
            }
            q4_mtp *out = new q4_mtp();
            out->m = std::move(m);
            return out;
        },
        static_cast<q4_mtp *>(nullptr));
}

void q4_mtp_free(q4_mtp *mtp) { delete mtp; }

q4_mtp_seq *q4_mtp_seq_new(const q4_mtp *mtp) {
    return guarded(
        [&]() -> q4_mtp_seq * {
            if (!mtp) {
                g_err = "bad argument: mtp is NULL";
                return nullptr;
            }
            std::unique_ptr<q4_mtp_seq> s(new q4_mtp_seq());
            s->m = mtp->m.get();
            s->s.reset(*s->m);
            return s.release();
        },
        static_cast<q4_mtp_seq *>(nullptr));
}

void q4_mtp_seq_free(q4_mtp_seq *seq) { delete seq; }

void q4_mtp_seq_reset(q4_mtp_seq *seq) {
    if (!seq) return;
    guarded(
        [&]() -> int {
            seq->s.reset(*seq->m);
            return 0;
        },
        0);
}

int64_t q4_mtp_seq_n_rows(const q4_mtp_seq *seq) { return seq ? seq->s.st.n_tokens : 0; }

int q4_mtp_append(q4_mtp_seq *seq, const float *hidden, const int32_t *next_tokens, int32_t n, float *logits) {
    return guarded(
        [&]() -> int {
            if (!seq || !hidden || !next_tokens || n < 1) return fail(Q4_ERR_ARG, "bad argument for q4_mtp_append");
            for (int32_t i = 0; i < n; ++i)
                if (next_tokens[i] < 0 || next_tokens[i] >= seq->m->hp.vocab)
                    return fail(Q4_ERR_ARG, "token " + std::to_string(next_tokens[i]) + " is outside the vocabulary");
            std::string err;
            if (!q4::mtp_append(*seq->m, seq->s, hidden, next_tokens, n, logits, err)) return fail(Q4_ERR_IO, err);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

int q4_mtp_draft(q4_mtp_seq *seq, int32_t k, int32_t *drafts, float *logits) {
    return guarded(
        [&]() -> int {
            if (!seq || !drafts || k < 1) return fail(Q4_ERR_ARG, "bad argument for q4_mtp_draft");
            if (seq->s.st.n_tokens == 0) return fail(Q4_ERR_STATE, "q4_mtp_draft needs at least one row (q4_mtp_append)");
            std::string err;
            if (!q4::mtp_draft(*seq->m, seq->s, k, drafts, logits, err)) return fail(Q4_ERR_IO, err);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

int64_t q4_mtp_seq_state_save(const q4_mtp_seq *seq, void *buf, uint64_t cap) {
    return guarded(
        [&]() -> int64_t {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            const std::vector<uint8_t> bytes = q4::mtp_state_bytes(*seq->m, seq->s);
            if (buf && cap >= bytes.size()) std::memcpy(buf, bytes.data(), bytes.size());
            return static_cast<int64_t>(bytes.size());
        },
        static_cast<int64_t>(Q4_ERR_INTERNAL));
}

}  // extern "C"
