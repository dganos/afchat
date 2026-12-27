// q4_model.h: the loaded model: hyper-parameters and the weights of every operation.
// Loading and name binding only; the math is in q4_ops.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "q4_file.h"
#include "q4_rowtable.h"
#include "q4_tensor.h"

namespace q4 {

enum : int { LAYER_LINEAR = 0, LAYER_SPARSE = 1 };   // Gated DeltaNet / Qwen Sparse Attention

struct Hparams {
    int vocab = 0, hidden = 0, n_layers = 0;
    std::vector<int> layer_type;
    int hc = 0, hc_lowrank = 0;                                   // residual streams
    int n_heads = 0, n_kv_heads = 0, head_dim = 0;                // sparse attention
    int idx_heads = 0, idx_head_dim = 0, idx_budget = 0, idx_ratio = 0;   // its indexer
    int lin_conv_k = 0, lin_dk = 0, lin_dv = 0, lin_hk = 0, lin_hv = 0, lin_gate_sigmoid = 0;   // Gated DeltaNet
    int n_experts = 0, top_k = 0, moe_inter = 0, shared_inter = 0, norm_topk = 1;                // mixture of experts
    std::vector<int> ple_layers;                                  // layer indices with an n-gram embedding
    int ple_dim = 0, ple_conv_k = 0, ple_dilation = 0, ngram_size = 0, heads_per_ngram = 0, ple_eos = 0;
    float eps = 1e-6f;                                            // of every RMS norm
    int rotary_dim = 0;
    std::vector<float> inv_freq;                                  // rotary_dim / 2 values

    int hh() const { return hc * hidden; }                        // width of the residual streams
    int lin_key_dim() const { return lin_hk * lin_dk; }
    int lin_val_dim() const { return lin_hv * lin_dv; }
    int lin_conv_dim() const { return 2 * lin_key_dim() + lin_val_dim(); }
    int ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int ngram_ctx() const { return ngram_size > 0 ? ngram_size - 1 : 0; }   // tokens of context for the hash
    int ple_hist() const { return (ple_conv_k - 1) * ple_dilation; }        // past inputs the convolution needs
};

// Gated residual ("hyper-connection") module. norm1p = 1 + hc_norm.weight.
struct HcW {
    std::vector<float> norm1p;      // [hc * hidden]
    MatView down, up, inject;       // [lowrank, hc*hidden], [hc*hidden, lowrank], [hc, hc*hidden] (not in the final mixer)
};

struct DeltaW {
    MatView in_qkv, in_z, in_b, in_a, out;
    std::vector<float> conv;        // [conv_dim, K]
    std::vector<float> A_log, dt_bias, norm_w;   // [Hv], [Hv], [Dv]
};

struct AttnW {
    MatView q, k, v, o, idx_qk;
    std::vector<float> q_norm1p, k_norm1p, idx_q_norm1p, idx_k_norm1p;
};

struct MoeW {
    MatView router, shared_gate, sh_gate, sh_up, sh_down, gate_up, down;
};

struct PleW {
    int layer = -1;
    MatView key_proj, value_proj;
    std::vector<float> norm_key1p, norm_query1p, norm_conv1p;   // [hc * hidden] each
    std::vector<float> conv;                                    // [hc * hidden, K]
    std::vector<int64_t> mult, head_size, head_offset;          // hash constants
    const RowSource *table = nullptr;
    int head_dim = 0;                                           // values per table row
};

struct LayerW {
    int type = LAYER_LINEAR;
    int ple = -1;                   // index into Model::ples, or -1
    HcW attn_hc, mlp_hc;
    DeltaW lin;                     // type == LAYER_LINEAR
    AttnW att;                      // type == LAYER_SPARSE
    MoeW moe;
};

struct Model {
    Hparams hp;
    std::vector<LayerW> layers;
    std::vector<PleW> ples;
    HcW mixer;
    MatView lm_head;
    std::vector<std::unique_ptr<RowSource>> tables;   // 0 = token embedding, then the n-gram tables in layer order
    RowIoStats table_io;
    uint64_t pair_id = 0;
    std::unique_ptr<File> weights_file, tables_file;

    const RowSource &embed() const { return *tables[0]; }

    static std::unique_ptr<Model> load(const std::string &weights_path, const std::string &tables_path,
                                       bool tables_in_memory, std::string &err);
};

// Name binding for other modules made of the same parts (the draft module, q4_mtp): the tensors "<prefix>..."
// of a sparse-attention decoder layer (the names and checks of Model::load), of a gated residual module, of one
// matrix, of one small vector (decoded to float32; plus_one: 1 + value, for RMS norm weights). false + err when a
// tensor is missing or has another shape.
bool bind_sparse_layer(const File &f, const Hparams &hp, const std::string &prefix, LayerW &lw, std::string &err);
bool bind_hc(const File &f, const Hparams &hp, const std::string &prefix, bool with_inject, HcW &w, std::string &err);
bool bind_matrix(const File &f, const std::string &name, std::initializer_list<uint64_t> dims, MatView &v, std::string &err);
bool bind_vector(const File &f, const std::string &name, std::initializer_list<uint64_t> dims, std::vector<float> &out,
                 bool plus_one, std::string &err);

}  // namespace q4
