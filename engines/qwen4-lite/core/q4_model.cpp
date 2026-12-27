// q4_model.cpp: loads the two files and binds the tensor names to the weights of each operation.
#include "q4_model.h"

#include <algorithm>

namespace q4 {

namespace {

struct Loader {
    const File &f;
    std::string &err;
    bool ok = true;

    bool fail(const std::string &msg) {
        if (ok) err = msg;
        ok = false;
        return false;
    }

    int geti(const std::string &key) {
        int64_t v = 0;
        if (!f.get_int(key, v)) {
            fail("the weights file has no integer key '" + key + "'");
            return 0;
        }
        if (v < INT32_MIN || v > INT32_MAX) {
            fail("key '" + key + "' is out of range");
            return 0;
        }
        return static_cast<int>(v);
    }

    const TensorEntry *entry(const std::string &name, std::initializer_list<uint64_t> dims) {
        const TensorEntry *e = f.find(name);
        if (!e) {
            fail("the weights file has no tensor '" + name + "'");
            return nullptr;
        }
        if (e->dims.size() != dims.size() || !std::equal(dims.begin(), dims.end(), e->dims.begin())) {
            std::string have, want;
            for (uint64_t d : e->dims) have += (have.empty() ? "" : "x") + std::to_string(d);
            for (uint64_t d : dims) want += (want.empty() ? "" : "x") + std::to_string(d);
            fail("tensor '" + name + "' has shape " + have + ", the hyper-parameters need " + want);
            return nullptr;
        }
        return e;
    }

    // A matrix (2-D) or a bank of matrices (3-D) that stays encoded.
    void mat(const std::string &name, std::initializer_list<uint64_t> dims, MatView &v) {
        if (!ok) return;
        const TensorEntry *e = entry(name, dims);
        if (!e) return;
        std::string msg;
        if (!make_view(f, *e, v, msg)) fail(msg);
    }

    // A small tensor that is decoded to float32 at load time. plus_one adds 1 (RMS norm weights are stored as
    // "weight", the norm multiplies by 1 + weight).
    void vec(const std::string &name, std::initializer_list<uint64_t> dims, std::vector<float> &out, bool plus_one) {
        if (!ok) return;
        const TensorEntry *e = entry(name, dims);
        if (!e) return;
        MatView v;
        std::string msg;
        if (!make_view(f, *e, v, msg)) {
            fail(msg);
            return;
        }
        decode_all(v, out);
        if (plus_one)
            for (float &x : out) x = 1.0f + x;
    }

    void hc(const std::string &prefix, const Hparams &hp, bool with_inject, HcW &w) {
        const uint64_t hh = static_cast<uint64_t>(hp.hh());
        vec(prefix + "hc_norm.weight", {hh}, w.norm1p, true);
        mat(prefix + "input_mix_weight_down.weight", {static_cast<uint64_t>(hp.hc_lowrank), hh}, w.down);
        mat(prefix + "input_mix_weight_up.weight", {hh, static_cast<uint64_t>(hp.hc_lowrank)}, w.up);
        if (with_inject) mat(prefix + "block_inject_weight.weight", {static_cast<uint64_t>(hp.hc), hh}, w.inject);
    }

    // The attention part of a sparse-attention layer; q = "<layer prefix>self_attn.".
    void attn(const std::string &q, const Hparams &hp, AttnW &w) {
        const uint64_t H = static_cast<uint64_t>(hp.hidden);
        const uint64_t hd = static_cast<uint64_t>(hp.head_dim), nh = static_cast<uint64_t>(hp.n_heads);
        const uint64_t nkv = static_cast<uint64_t>(hp.n_kv_heads), di = static_cast<uint64_t>(hp.idx_head_dim);
        mat(q + "q_proj.weight", {nh * hd * 2, H}, w.q);
        mat(q + "k_proj.weight", {nkv * hd, H}, w.k);
        mat(q + "v_proj.weight", {nkv * hd, H}, w.v);
        mat(q + "o_proj.weight", {H, nh * hd}, w.o);
        vec(q + "q_norm.weight", {hd}, w.q_norm1p, true);
        vec(q + "k_norm.weight", {hd}, w.k_norm1p, true);
        mat(q + "indexer.index_qk_proj.weight", {(static_cast<uint64_t>(hp.idx_heads) + 1) * di, H}, w.idx_qk);
        vec(q + "indexer.q_layernorm.weight", {di}, w.idx_q_norm1p, true);
        vec(q + "indexer.k_layernorm.weight", {di}, w.idx_k_norm1p, true);
    }

    // The mixture of experts of a layer; q = "<layer prefix>mlp.".
    void moe(const std::string &q, const Hparams &hp, MoeW &w) {
        const uint64_t H = static_cast<uint64_t>(hp.hidden);
        const uint64_t ne = static_cast<uint64_t>(hp.n_experts), mi = static_cast<uint64_t>(hp.moe_inter);
        const uint64_t si = static_cast<uint64_t>(hp.shared_inter);
        mat(q + "gate.weight", {ne, H}, w.router);
        mat(q + "shared_expert_gate.weight", {1, H}, w.shared_gate);
        mat(q + "shared_expert.gate_proj.weight", {si, H}, w.sh_gate);
        mat(q + "shared_expert.up_proj.weight", {si, H}, w.sh_up);
        mat(q + "shared_expert.down_proj.weight", {H, si}, w.sh_down);
        mat(q + "experts.gate_up_proj", {ne, 2 * mi, H}, w.gate_up);
        mat(q + "experts.down_proj", {ne, H, mi}, w.down);
    }
};

bool positive(std::initializer_list<int> values) {
    for (int v : values)
        if (v <= 0) return false;
    return true;
}

}  // namespace

std::unique_ptr<Model> Model::load(const std::string &weights_path, const std::string &tables_path,
                                   bool tables_in_memory, std::string &err) {
    std::unique_ptr<Model> m(new Model());
    m->weights_file = File::open(weights_path, KIND_WEIGHTS, true, err);
    if (!m->weights_file) return nullptr;
    m->tables_file = File::open(tables_path, KIND_TABLES, false, err);
    if (!m->tables_file) return nullptr;
    if (m->weights_file->pair_id != m->tables_file->pair_id) {
        err = "the weights file and the row-table file are not from the same conversion (pair_id differs)";
        return nullptr;
    }
    m->pair_id = m->weights_file->pair_id;

    const File &f = *m->weights_file;
    Loader L{f, err};
    Hparams &hp = m->hp;

    // ---- hyper-parameters ----
    hp.vocab = L.geti("vocab_size");
    hp.hidden = L.geti("hidden_size");
    hp.n_layers = L.geti("num_layers");
    hp.hc = L.geti("hc.count");
    hp.hc_lowrank = L.geti("hc.lowrank");
    hp.n_heads = L.geti("attn.num_heads");
    hp.n_kv_heads = L.geti("attn.num_kv_heads");
    hp.head_dim = L.geti("attn.head_dim");
    hp.idx_heads = L.geti("indexer.num_heads");
    hp.idx_head_dim = L.geti("indexer.head_dim");
    hp.idx_budget = L.geti("indexer.budget");
    hp.idx_ratio = L.geti("indexer.compress_ratio");
    hp.lin_conv_k = L.geti("deltanet.conv_kernel");
    hp.lin_dk = L.geti("deltanet.key_head_dim");
    hp.lin_dv = L.geti("deltanet.value_head_dim");
    hp.lin_hk = L.geti("deltanet.num_key_heads");
    hp.lin_hv = L.geti("deltanet.num_value_heads");
    hp.lin_gate_sigmoid = L.geti("deltanet.output_gate");
    hp.n_experts = L.geti("moe.num_experts");
    hp.top_k = L.geti("moe.top_k");
    hp.moe_inter = L.geti("moe.intermediate_size");
    hp.shared_inter = L.geti("moe.shared_intermediate_size");
    hp.norm_topk = L.geti("moe.norm_topk_prob");
    hp.ple_dim = L.geti("ple.embed_dim");
    hp.ple_conv_k = L.geti("ple.conv_kernel");
    hp.ple_dilation = L.geti("ple.conv_dilation");
    hp.ngram_size = L.geti("ple.ngram_size");
    hp.heads_per_ngram = L.geti("ple.heads_per_ngram");
    hp.ple_eos = L.geti("ple.eos_token_id");
    hp.rotary_dim = L.geti("rope.rotary_dim");
    if (!L.ok) return nullptr;

    double eps = 0;
    std::vector<int64_t> layer_types, ple_layers;
    if (!f.get_float("rms_norm_eps", eps) || !f.get_int_array("layer_types", layer_types) ||
        !f.get_int_array("ple.layers", ple_layers) || !f.get_float_array("rope.inv_freq", hp.inv_freq)) {
        err = "the weights file lacks rms_norm_eps, layer_types, ple.layers or rope.inv_freq";
        return nullptr;
    }
    hp.eps = static_cast<float>(eps);

    if (!positive({hp.vocab, hp.hidden, hp.n_layers, hp.hc_lowrank, hp.n_heads, hp.n_kv_heads, hp.head_dim, hp.idx_heads,
                   hp.idx_head_dim, hp.idx_budget, hp.idx_ratio, hp.lin_conv_k, hp.lin_dk, hp.lin_dv, hp.lin_hk, hp.lin_hv,
                   hp.n_experts, hp.top_k, hp.moe_inter, hp.shared_inter}) ||
        hp.hc < 2 || hp.n_heads % hp.n_kv_heads != 0 || hp.lin_hv % hp.lin_hk != 0 || hp.top_k > hp.n_experts ||
        hp.idx_budget % hp.idx_ratio != 0 || hp.rotary_dim < 0 || hp.rotary_dim % 2 != 0 || hp.rotary_dim > hp.head_dim ||
        hp.rotary_dim > hp.idx_head_dim || static_cast<int>(hp.inv_freq.size()) != hp.rotary_dim / 2 ||
        static_cast<int>(layer_types.size()) != hp.n_layers || (hp.lin_gate_sigmoid != 0 && hp.lin_gate_sigmoid != 1)) {
        err = "the hyper-parameters in the weights file are not consistent";
        return nullptr;
    }
    // Upper bounds, far above the real model, that keep every derived size inside int whatever numbers a damaged
    // file holds (the shapes of the tensors are checked against the hyper-parameters below).
    const int kDim = 1 << 16, kCount = 1 << 12;
    if (hp.vocab > (1 << 30) || hp.hidden > kDim || hp.n_layers > kCount || hp.hc > 64 || hp.hc_lowrank > kDim ||
        hp.n_heads > kCount || hp.n_kv_heads > kCount || hp.head_dim > kDim || hp.idx_heads > kCount ||
        hp.idx_head_dim > kDim || hp.idx_ratio > kDim || hp.lin_conv_k > kCount || hp.lin_dk > kDim || hp.lin_dv > kDim ||
        hp.lin_hk > kCount || hp.lin_hv > kCount || hp.n_experts > (1 << 20) || hp.moe_inter > kDim ||
        hp.shared_inter > kDim) {
        err = "a hyper-parameter in the weights file is out of range";
        return nullptr;
    }
    for (int64_t t : layer_types) {
        if (t != LAYER_LINEAR && t != LAYER_SPARSE) {
            err = "unknown layer type in the weights file";
            return nullptr;
        }
        hp.layer_type.push_back(static_cast<int>(t));
    }
    for (int64_t l : ple_layers) {
        if (l < 0 || l >= hp.n_layers || hp.layer_type[static_cast<size_t>(l)] != LAYER_LINEAR ||
            (!hp.ple_layers.empty() && l <= hp.ple_layers.back())) {
            err = "bad n-gram embedding layer list in the weights file";
            return nullptr;
        }
        hp.ple_layers.push_back(static_cast<int>(l));
    }
    if (!hp.ple_layers.empty()) {
        if (!positive({hp.ple_dim, hp.ple_conv_k, hp.ple_dilation, hp.heads_per_ngram}) || hp.ngram_size < 2 ||
            hp.ngram_size > 64 || hp.heads_per_ngram > kCount || hp.ple_dim > (1 << 20) || hp.ple_conv_k > kCount ||
            hp.ple_dilation > kCount || hp.ple_dim % hp.ngram_heads() != 0 || hp.ple_eos < 0 || hp.ple_eos >= hp.vocab) {
            err = "the n-gram embedding hyper-parameters in the weights file are not consistent";
            return nullptr;
        }
    }

    // ---- row tables ----
    const File &tf = *m->tables_file;
    auto open_table = [&](const std::string &name, uint64_t rows_min, uint64_t rows_exact, uint64_t dim) -> const RowSource * {
        const TensorEntry *e = tf.find(name);
        if (!e) {
            err = "the row-table file has no table '" + name + "'";
            return nullptr;
        }
        if (e->dims.size() != 2 || e->dims[1] != dim || e->dims[0] < rows_min || (rows_exact && e->dims[0] != rows_exact)) {
            err = "table '" + name + "' does not have the shape that the hyper-parameters need";
            return nullptr;
        }
        std::unique_ptr<RowSource> src = tables_in_memory ? make_memory_source(tf, *e, &m->table_io, err)
                                                           : make_pread_source(tf, *e, &m->table_io, err);
        if (!src) return nullptr;
        m->tables.push_back(std::move(src));
        return m->tables.back().get();
    };
    if (!open_table("embed_tokens.weight", 0, static_cast<uint64_t>(hp.vocab), static_cast<uint64_t>(hp.hidden))) return nullptr;

    // ---- weights ----
    const uint64_t H = static_cast<uint64_t>(hp.hidden), hh = static_cast<uint64_t>(hp.hh());
    m->layers.resize(static_cast<size_t>(hp.n_layers));
    for (int i = 0; i < hp.n_layers && L.ok; ++i) {
        LayerW &lw = m->layers[static_cast<size_t>(i)];
        lw.type = hp.layer_type[static_cast<size_t>(i)];
        const std::string p = "layers." + std::to_string(i) + ".";

        if (std::find(hp.ple_layers.begin(), hp.ple_layers.end(), i) != hp.ple_layers.end()) {
            lw.ple = static_cast<int>(m->ples.size());
            m->ples.emplace_back();
            PleW &pw = m->ples.back();
            pw.layer = i;
            const std::string q = p + "ple.";
            const uint64_t n_heads = static_cast<uint64_t>(hp.ngram_heads());
            pw.head_dim = hp.ple_dim / hp.ngram_heads();
            const std::string kq = "ple." + std::to_string(i) + ".";
            if (!f.get_int_array(kq + "multipliers", pw.mult) || !f.get_int_array(kq + "head_vocab_sizes", pw.head_size) ||
                !f.get_int_array(kq + "head_offsets", pw.head_offset) || pw.mult.size() != static_cast<size_t>(hp.ngram_size) ||
                pw.head_size.size() != n_heads || pw.head_offset.size() != n_heads) {
                err = "the weights file lacks the n-gram hash constants of layer " + std::to_string(i);
                return nullptr;
            }
            uint64_t rows_min = 0;
            for (size_t h = 0; h < n_heads; ++h) {
                if (pw.head_size[h] <= 0 || pw.head_offset[h] < 0) {
                    err = "bad n-gram head range in layer " + std::to_string(i);
                    return nullptr;
                }
                rows_min = std::max(rows_min, static_cast<uint64_t>(pw.head_offset[h]) + static_cast<uint64_t>(pw.head_size[h]));
            }
            pw.table = open_table(q + "ple_embedding.ngram_embedding.weight", rows_min, 0, static_cast<uint64_t>(pw.head_dim));
            if (!pw.table) return nullptr;
            L.mat(q + "key_proj.weight", {hh, static_cast<uint64_t>(hp.ple_dim)}, pw.key_proj);
            L.mat(q + "value_proj.weight", {H, static_cast<uint64_t>(hp.ple_dim)}, pw.value_proj);
            L.vec(q + "norm_key.weight", {hh}, pw.norm_key1p, true);
            L.vec(q + "norm_query.weight", {hh}, pw.norm_query1p, true);
            L.vec(q + "norm_conv.weight", {hh}, pw.norm_conv1p, true);
            L.vec(q + "conv1d.weight", {hh, static_cast<uint64_t>(hp.ple_conv_k)}, pw.conv, false);
        }

        L.hc(p + "attn_hyper_connection.", hp, true, lw.attn_hc);
        if (lw.type == LAYER_LINEAR) {
            const std::string q = p + "linear_attn.";
            const uint64_t conv_dim = static_cast<uint64_t>(hp.lin_conv_dim()), val_dim = static_cast<uint64_t>(hp.lin_val_dim());
            const uint64_t hv = static_cast<uint64_t>(hp.lin_hv);
            L.mat(q + "in_proj_qkv.weight", {conv_dim, H}, lw.lin.in_qkv);
            L.mat(q + "in_proj_z.weight", {val_dim, H}, lw.lin.in_z);
            L.mat(q + "in_proj_b.weight", {hv, H}, lw.lin.in_b);
            L.mat(q + "in_proj_a.weight", {hv, H}, lw.lin.in_a);
            L.vec(q + "conv1d.weight", {conv_dim, static_cast<uint64_t>(hp.lin_conv_k)}, lw.lin.conv, false);
            L.vec(q + "A_log", {hv}, lw.lin.A_log, false);
            L.vec(q + "dt_bias", {hv}, lw.lin.dt_bias, false);
            L.vec(q + "norm.weight", {static_cast<uint64_t>(hp.lin_dv)}, lw.lin.norm_w, false);
            L.mat(q + "out_proj.weight", {H, val_dim}, lw.lin.out);
        } else {
            L.attn(p + "self_attn.", hp, lw.att);
        }
        L.hc(p + "mlp_hyper_connection.", hp, true, lw.mlp_hc);
        L.moe(p + "mlp.", hp, lw.moe);
    }
    L.hc("hyper_connection_mixer.", hp, false, m->mixer);
    L.mat("lm_head.weight", {static_cast<uint64_t>(hp.vocab), H}, m->lm_head);
    if (!L.ok) return nullptr;
    return m;
}

bool bind_sparse_layer(const File &f, const Hparams &hp, const std::string &prefix, LayerW &lw, std::string &err) {
    Loader L{f, err};
    lw.type = LAYER_SPARSE;
    lw.ple = -1;
    L.hc(prefix + "attn_hyper_connection.", hp, true, lw.attn_hc);
    L.attn(prefix + "self_attn.", hp, lw.att);
    L.hc(prefix + "mlp_hyper_connection.", hp, true, lw.mlp_hc);
    L.moe(prefix + "mlp.", hp, lw.moe);
    return L.ok;
}

bool bind_hc(const File &f, const Hparams &hp, const std::string &prefix, bool with_inject, HcW &w, std::string &err) {
    Loader L{f, err};
    L.hc(prefix, hp, with_inject, w);
    return L.ok;
}

bool bind_matrix(const File &f, const std::string &name, std::initializer_list<uint64_t> dims, MatView &v, std::string &err) {
    Loader L{f, err};
    L.mat(name, dims, v);
    return L.ok;
}

bool bind_vector(const File &f, const std::string &name, std::initializer_list<uint64_t> dims, std::vector<float> &out,
                 bool plus_one, std::string &err) {
    Loader L{f, err};
    L.vec(name, dims, out, plus_one);
    return L.ok;
}

}  // namespace q4
