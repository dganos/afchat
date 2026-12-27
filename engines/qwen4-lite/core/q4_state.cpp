// q4_state.cpp: bookkeeping of a sequence's state and the snapshot format.
//
// Snapshot layout (little-endian, no padding):
//   header, 40 bytes: "Q4STATE\0", u32 version (1), u32 reserved (0), u64 pair_id of the model files,
//                     i64 n_tokens, u64 total bytes of the snapshot
//   i32 x ngram_ctx                      the last tokens for the n-gram hash   (only when the model has an n-gram
//                                        embedding)
//   per n-gram embedding layer:          f32 x ple_hist * hc * hidden          inputs of its convolution
//   per layer, in layer order:
//     Gated DeltaNet:                    f32 x Hv * Dk * Dv                    recurrent state
//                                        f32 x (K-1) * conv_dim                inputs of its convolution
//     sparse attention:                  f32 x n_tokens * n_kv_heads * head_dim   keys
//                                        f32 x n_tokens * n_kv_heads * head_dim   values
//                                        f32 x (n_tokens / ratio) * idx_head_dim  group keys of the indexer
//                                        f32 x (n_tokens % ratio) * idx_head_dim  raw keys of the unfinished group
#include "q4_state.h"

#include <cstring>

#include "q4_ops.h"

namespace q4 {

namespace {

const char kMagic[8] = {'Q', '4', 'S', 'T', 'A', 'T', 'E', '\0'};
const uint32_t kVersion = 1;
const uint64_t kHeaderBytes = 40;

struct Dims {
    size_t hh, conv_dim, key_dim, val_dim, s_size, lin_hist, kv_dim, di, ple_hist_values, ctx;
    size_t Hv;
    int ratio;
};

Dims dims_of(const Hparams &hp) {
    Dims d;
    d.hh = static_cast<size_t>(hp.hh());
    d.conv_dim = static_cast<size_t>(hp.lin_conv_dim());
    d.key_dim = static_cast<size_t>(hp.lin_key_dim());
    d.val_dim = static_cast<size_t>(hp.lin_val_dim());
    d.Hv = static_cast<size_t>(hp.lin_hv);
    d.s_size = d.Hv * static_cast<size_t>(hp.lin_dk) * static_cast<size_t>(hp.lin_dv);
    d.lin_hist = static_cast<size_t>(hp.lin_conv_k - 1) * d.conv_dim;
    d.kv_dim = static_cast<size_t>(hp.n_kv_heads) * static_cast<size_t>(hp.head_dim);
    d.di = static_cast<size_t>(hp.idx_head_dim);
    const bool has_ple = !hp.ple_layers.empty();
    d.ple_hist_values = has_ple ? static_cast<size_t>(hp.ple_hist()) * d.hh : 0;
    d.ctx = has_ple ? static_cast<size_t>(hp.ngram_ctx()) : 0;
    d.ratio = hp.idx_ratio;
    return d;
}

struct Writer {
    uint8_t *p;
    void put(const void *src, size_t n) {
        if (n) std::memcpy(p, src, n);
        p += n;
    }
    void floats(const std::vector<float> &v, size_t n) { put(v.data(), n * sizeof(float)); }
};

struct Reader {
    const uint8_t *p;
    void get(void *dst, size_t n) {
        if (n) std::memcpy(dst, p, n);
        p += n;
    }
    void floats(std::vector<float> &v, size_t n) {
        v.resize(n);
        get(v.data(), n * sizeof(float));
    }
};

}  // namespace

void SeqState::reset(const Hparams &hp) {
    const Dims d = dims_of(hp);
    n_tokens = 0;
    pending = 0;
    const size_t nl = static_cast<size_t>(hp.n_layers);
    lin.assign(nl, LinState());
    sparse.assign(nl, SparseState());
    ple.assign(hp.ple_layers.size(), PleState());
    for (size_t i = 0; i < nl; ++i) {
        if (hp.layer_type[i] != LAYER_LINEAR) continue;
        lin[i].S.assign(d.s_size, 0.0f);          // the official code starts from a zero state
        lin[i].conv.assign(d.lin_hist, 0.0f);     // and zero padding in front of the convolutions
    }
    for (PleState &p : ple) p.conv.assign(d.ple_hist_values, 0.0f);
    ctx.assign(d.ctx, static_cast<int32_t>(hp.ple_eos));   // "before the sequence start" reads as EOS
}

void SeqState::prepare(const Hparams &hp, int B) {
    const Dims d = dims_of(hp);
    const size_t nB = static_cast<size_t>(B), nt = static_cast<size_t>(n_tokens);
    pending = 0;
    if (!hp.ple_layers.empty()) ctx.resize(d.ctx + nB);
    for (PleState &p : ple) p.conv.resize(d.ple_hist_values + nB * d.hh);
    for (size_t i = 0; i < lin.size(); ++i) {
        if (hp.layer_type[i] == LAYER_LINEAR) {
            LinState &l = lin[i];
            l.conv.resize(d.lin_hist + nB * d.conv_dim);
            l.decay.resize(nB * d.Hv);
            l.k.resize(nB * d.key_dim);
            l.delta.resize(nB * d.val_dim);
        } else {
            SparseState &s = sparse[i];
            s.K.resize((nt + nB) * d.kv_dim);
            s.V.resize((nt + nB) * d.kv_dim);
            s.group_keys.resize((nt + nB) / static_cast<size_t>(d.ratio) * d.di);
            s.raw_keys.resize((nt % static_cast<size_t>(d.ratio) + nB) * d.di);
        }
    }
}

void SeqState::commit(const Hparams &hp, int k) {
    if (k > pending) k = pending;
    if (k > 0) {
        const Dims d = dims_of(hp);
        const size_t nk = static_cast<size_t>(k);
        if (d.ctx) std::memmove(ctx.data(), ctx.data() + nk, d.ctx * sizeof(int32_t));
        for (PleState &p : ple)
            if (d.ple_hist_values) std::memmove(p.conv.data(), p.conv.data() + nk * d.hh, d.ple_hist_values * sizeof(float));
        for (size_t i = 0; i < lin.size(); ++i) {
            if (hp.layer_type[i] == LAYER_LINEAR) {
                LinState &l = lin[i];
                for (size_t j = 0; j < nk; ++j)
                    deltanet_apply(hp, l.decay.data() + j * d.Hv, l.k.data() + j * d.key_dim, l.delta.data() + j * d.val_dim,
                                   l.S.data());
                if (d.lin_hist) std::memmove(l.conv.data(), l.conv.data() + nk * d.conv_dim, d.lin_hist * sizeof(float));
            } else {
                // Keys, values and group keys already stand at their final rows. The raw keys of the group that
                // is unfinished after the k tokens move to the front.
                SparseState &s = sparse[i];
                const size_t ratio = static_cast<size_t>(d.ratio);
                const size_t old_tail = static_cast<size_t>(n_tokens) % ratio;
                const size_t new_tail = (static_cast<size_t>(n_tokens) + nk) % ratio;
                const size_t from = old_tail + nk - new_tail;
                if (new_tail && from)
                    std::memmove(s.raw_keys.data(), s.raw_keys.data() + from * d.di, new_tail * d.di * sizeof(float));
            }
        }
        n_tokens += k;
    }
    pending = 0;
}

uint64_t state_bytes(const Hparams &hp, int64_t n_tokens) {
    if (n_tokens < 0) return 0;
    const Dims d = dims_of(hp);
    const uint64_t n = static_cast<uint64_t>(n_tokens), ratio = static_cast<uint64_t>(d.ratio);
    uint64_t total = kHeaderBytes + d.ctx * sizeof(int32_t);
    total += static_cast<uint64_t>(hp.ple_layers.size()) * d.ple_hist_values * sizeof(float);
    for (int t : hp.layer_type) {
        if (t == LAYER_LINEAR)
            total += (static_cast<uint64_t>(d.s_size) + d.lin_hist) * sizeof(float);
        else
            total += (2 * n * d.kv_dim + (n / ratio) * d.di + (n % ratio) * d.di) * sizeof(float);
    }
    return total;
}

bool state_save(const Model &m, const SeqState &st, uint8_t *buf, uint64_t cap, uint64_t &written, std::string &err) {
    const Hparams &hp = m.hp;
    const Dims d = dims_of(hp);
    const uint64_t total = state_bytes(hp, st.n_tokens);
    if (!buf || cap < total) {
        err = "the buffer is too small for the snapshot (" + std::to_string(total) + " bytes are needed)";
        return false;
    }
    const size_t n = static_cast<size_t>(st.n_tokens), ratio = static_cast<size_t>(d.ratio);
    Writer w{buf};
    const uint32_t version = kVersion, reserved = 0;
    const int64_t n_tokens = st.n_tokens;
    w.put(kMagic, 8);
    w.put(&version, 4);
    w.put(&reserved, 4);
    w.put(&m.pair_id, 8);
    w.put(&n_tokens, 8);
    w.put(&total, 8);
    w.put(st.ctx.data(), d.ctx * sizeof(int32_t));
    for (const PleState &p : st.ple) w.floats(p.conv, d.ple_hist_values);
    for (size_t i = 0; i < st.lin.size(); ++i) {
        if (hp.layer_type[i] == LAYER_LINEAR) {
            w.floats(st.lin[i].S, d.s_size);
            w.floats(st.lin[i].conv, d.lin_hist);
        } else {
            const SparseState &s = st.sparse[i];
            w.floats(s.K, n * d.kv_dim);
            w.floats(s.V, n * d.kv_dim);
            w.floats(s.group_keys, n / ratio * d.di);
            w.floats(s.raw_keys, n % ratio * d.di);
        }
    }
    written = static_cast<uint64_t>(w.p - buf);
    if (written != total) {
        err = "internal error: snapshot size mismatch";
        return false;
    }
    return true;
}

bool state_load(const Model &m, SeqState &st, const uint8_t *buf, uint64_t size, std::string &err) {
    const Hparams &hp = m.hp;
    const Dims d = dims_of(hp);
    if (!buf || size < kHeaderBytes || std::memcmp(buf, kMagic, 8) != 0) {
        err = "not a Q4 state snapshot";
        return false;
    }
    Reader r{buf + 8};
    uint32_t version = 0, reserved = 0;
    uint64_t pair_id = 0, total = 0;
    int64_t n_tokens = 0;
    r.get(&version, 4);
    r.get(&reserved, 4);
    r.get(&pair_id, 8);
    r.get(&n_tokens, 8);
    r.get(&total, 8);
    if (version != kVersion) {
        err = "unsupported snapshot version " + std::to_string(version);
        return false;
    }
    if (pair_id != m.pair_id) {
        err = "the snapshot was made with other model files";
        return false;
    }
    // Every token takes room in the snapshot (keys and values of each sparse layer). A token count that the
    // buffer cannot hold is refused before a size is computed from it, so that size cannot wrap around.
    uint64_t per_token = 0;
    for (int t : hp.layer_type)
        if (t != LAYER_LINEAR) per_token += 2 * static_cast<uint64_t>(d.kv_dim) * sizeof(float);
    if (n_tokens < 0 || n_tokens > (int64_t(1) << 40) || (per_token != 0 && static_cast<uint64_t>(n_tokens) > size / per_token) ||
        state_bytes(hp, n_tokens) != total || size < total) {
        err = "the snapshot is truncated or damaged";
        return false;
    }
    const size_t n = static_cast<size_t>(n_tokens), ratio = static_cast<size_t>(d.ratio);
    SeqState fresh;
    fresh.reset(hp);
    fresh.n_tokens = n_tokens;
    r.get(fresh.ctx.data(), d.ctx * sizeof(int32_t));
    for (PleState &p : fresh.ple) r.floats(p.conv, d.ple_hist_values);
    for (size_t i = 0; i < fresh.lin.size(); ++i) {
        if (hp.layer_type[i] == LAYER_LINEAR) {
            r.floats(fresh.lin[i].S, d.s_size);
            r.floats(fresh.lin[i].conv, d.lin_hist);
        } else {
            SparseState &s = fresh.sparse[i];
            r.floats(s.K, n * d.kv_dim);
            r.floats(s.V, n * d.kv_dim);
            r.floats(s.group_keys, n / ratio * d.di);
            r.floats(s.raw_keys, n % ratio * d.di);
        }
    }
    st = std::move(fresh);
    return true;
}

}  // namespace q4
