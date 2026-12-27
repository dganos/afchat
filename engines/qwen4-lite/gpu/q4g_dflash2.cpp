// q4g_dflash2.cpp: DFlash2 twins, runtime, DraftSource adapter, and snapshot part (q4g_dflash2.h).
#include "q4g_dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "q4_file.h"
#include "q4_model.h"
#include "q4g_dflash2_nodes.h"
#include "q4g_fread.h"
#include "q4g_host.h"
#include "q4g_math.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"
#include "q4g_tiles.h"
#include "q4g_twin.h"

namespace q4g {

// ---- scalar twins of the DFlash2 kernels (q4g_dflash2_nodes.h; twin_dflash2_pack_tap is in q4g_nodes_twin.cpp) ----

void twin_dflash2_rmsnorm(const q4g_dflash2_rmsnorm_args &a) {
    for (int v = 0; v < a.n_vec; ++v) {
        const size_t off = static_cast<size_t>(v) * a.n;
        double sum = 0.0;
        for (int i = 0; i < a.n; ++i) {
            const float s = a.res_in != nullptr ? (a.res_in[off + i] + a.x[off + i]) : a.x[off + i];
            if (a.res_out != nullptr) a.res_out[off + i] = s;
            sum += static_cast<double>(s) * static_cast<double>(s);
        }
        const float r = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(a.n)) + a.eps);
        const float *src = a.res_out != nullptr ? (a.res_out + off) : (a.x + off);
        for (int i = 0; i < a.n; ++i) a.y[off + i] = (src[i] * r) * a.w[i];
    }
}

void twin_dflash2_conv_prepare(const q4g_dflash2_conv_prepare_args &a) {
    const int H = a.hidden, taps = a.taps, gs = a.group_size, G = H / gs, tg = taps * G;
    for (int t = 0; t < a.M; ++t) {
        const int pos = t % a.block_size;
        const float *p0 = a.proj + static_cast<size_t>(t) * 2 * tg;
        const float *p1 = p0 + tg;
        std::memcpy(a.d1 + static_cast<size_t>(t) * tg, p1, static_cast<size_t>(tg) * sizeof(float));
        float *y = a.y + static_cast<size_t>(t) * H;
        for (int c = 0; c < H; ++c) {
            const int g = c / gs;
            float acc = 0.f;
            for (int j = 0; j < taps; ++j) {
                if (j <= pos) {
                    const float coef = a.base[static_cast<size_t>(j) * H + c] + p0[static_cast<size_t>(j) * G + g];
                    acc = std::fma(coef, a.x[static_cast<size_t>(t - j) * H + c], acc);
                }
            }
            y[c] = acc;
        }
    }
}

void twin_dflash2_conv_finish(const q4g_dflash2_conv_finish_args &a) {
    const int H = a.hidden, taps = a.taps, gs = a.group_size, G = H / gs;
    const float *base1 = a.base + static_cast<size_t>(taps) * H;
    for (int t = 0; t < a.M; ++t) {
        const int pos = t % a.block_size;
        const float *d1 = a.d1 + static_cast<size_t>(t) * taps * G;
        const float *res_in = a.res_in + static_cast<size_t>(t) * H;
        float *res_out = a.res_out + static_cast<size_t>(t) * H;
        float *y = a.y + static_cast<size_t>(t) * H;
        double sum = 0.0;
        for (int c = 0; c < H; ++c) {
            const int g = c / gs;
            float acc = 0.f;
            for (int j = 0; j < taps; ++j) {
                if (j <= pos) {
                    const float coef = base1[static_cast<size_t>(j) * H + c] + d1[static_cast<size_t>(j) * G + g];
                    acc = std::fma(coef, a.x[static_cast<size_t>(t - j) * H + c], acc);
                }
            }
            const float s = res_in[c] + acc;
            res_out[c] = s;
            sum += static_cast<double>(s) * static_cast<double>(s);
        }
        const float r = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(H)) + a.eps);
        for (int c = 0; c < H; ++c) y[c] = (res_out[c] * r) * a.norm_w[c];
    }
}

void twin_dflash2_qk_norm_rope_kv(const q4g_dflash2_qk_norm_rope_kv_args &a) {
    const int D = a.head_dim, half = D >> 1;
    const int64_t start_pos = a.pos_dev != nullptr ? a.pos_dev[0] : a.start_pos;
    std::vector<float> buf(static_cast<size_t>(D));
    for (int p = 0; p < a.n_pos; ++p) {
        const int64_t abs_pos = start_pos + p;
        if (a.q != nullptr) {
            for (int h = 0; h < a.n_q_heads; ++h) {
                float *vec = a.q + ((static_cast<size_t>(p) * a.n_q_heads + h) * D);
                double sum = 0.0;
                for (int i = 0; i < D; ++i) sum += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
                const float r = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(D)) + a.eps);
                for (int i = 0; i < D; ++i) buf[static_cast<size_t>(i)] = (vec[i] * r) * a.q_norm_w[i];
                for (int i = 0; i < half; ++i) {
                    const float ang = static_cast<float>(abs_pos) * a.inv_freq[i];
                    const float c = std::cos(ang), s = std::sin(ang);
                    const float x1 = buf[static_cast<size_t>(i)], x2 = buf[static_cast<size_t>(i + half)];
                    vec[i] = x1 * c - x2 * s;
                    vec[i + half] = x2 * c + x1 * s;
                }
            }
        }
        const int slot = a.kv_k != nullptr ? static_cast<int>(abs_pos % static_cast<int64_t>(a.window)) : 0;
        for (int h = 0; h < a.n_kv_heads; ++h) {
            float *vec = a.k + ((static_cast<size_t>(p) * a.n_kv_heads + h) * D);
            double sum = 0.0;
            for (int i = 0; i < D; ++i) sum += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
            const float r = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(D)) + a.eps);
            for (int i = 0; i < D; ++i) buf[static_cast<size_t>(i)] = (vec[i] * r) * a.k_norm_w[i];
            const float *v_src = a.kv_v != nullptr ? (a.v + ((static_cast<size_t>(p) * a.n_kv_heads + h) * D)) : nullptr;
            uint16_t *k_dst = a.kv_k != nullptr ? (a.kv_k + ((static_cast<size_t>(slot) * a.n_kv_heads + h) * D)) : nullptr;
            uint16_t *v_dst = a.kv_v != nullptr ? (a.kv_v + ((static_cast<size_t>(slot) * a.n_kv_heads + h) * D)) : nullptr;
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(abs_pos) * a.inv_freq[i];
                const float c = std::cos(ang), s = std::sin(ang);
                const float x1 = buf[static_cast<size_t>(i)], x2 = buf[static_cast<size_t>(i + half)];
                const float r1 = x1 * c - x2 * s, r2 = x2 * c + x1 * s;
                vec[i] = r1;
                vec[i + half] = r2;
                if (k_dst != nullptr) {
                    k_dst[i] = float_to_half(r1);
                    k_dst[i + half] = float_to_half(r2);
                }
                if (v_dst != nullptr) {
                    v_dst[i] = float_to_half(v_src[i]);
                    v_dst[i + half] = float_to_half(v_src[i + half]);
                }
            }
        }
    }
}

void twin_dflash2_gqa_attn(const q4g_dflash2_gqa_attn_args &a) {
    const int D = a.head_dim;
    const int64_t start_pos = a.state_dev != nullptr ? a.state_dev[0] : a.start_pos;
    const int64_t ctx_len = a.state_dev != nullptr ? a.state_dev[1] : a.ctx_len;
    const int64_t avail = std::min<int64_t>(ctx_len, a.window);
    std::vector<float> o(static_cast<size_t>(D));
    for (int p = 0; p < a.B; ++p) {
        const int64_t abs_q = start_pos + p;
        int64_t k_first = std::max<int64_t>(0, std::max<int64_t>(start_pos - avail, abs_q - a.window + 1));
        for (int h = 0; h < a.n_heads; ++h) {
            const int kv_h = h / (a.n_heads / a.n_kv_heads);
            const float *q = a.q + ((static_cast<size_t>(p) * a.n_heads + h) * D);
            std::fill(o.begin(), o.end(), 0.f);
            float m = -1e30f, l = 0.f;
            for (int64_t abs_k = k_first; abs_k < start_pos; ++abs_k) {
                const int slot = static_cast<int>(abs_k % static_cast<int64_t>(a.window));
                const size_t off = ((static_cast<size_t>(slot) * a.n_kv_heads + kv_h) * D);
                float dot = 0.f;
                for (int i = 0; i < D; ++i) dot = std::fma(q[i] * a.scale, half_to_float(a.ctx_k[off + i]), dot);
                const float mn = std::max(m, dot);
                const float al = l > 0.f ? q4g_exp(m - mn) : 0.f;
                const float be = q4g_exp(dot - mn);
                for (int i = 0; i < D; ++i) o[static_cast<size_t>(i)] = std::fma(be, half_to_float(a.ctx_v[off + i]), o[static_cast<size_t>(i)] * al);
                l = std::fma(al, l, be);
                m = mn;
            }
            for (int b = 0; b <= p; ++b) {
                const size_t off = ((static_cast<size_t>(b) * a.n_kv_heads + kv_h) * D);
                float dot = 0.f;
                for (int i = 0; i < D; ++i) dot = std::fma(q[i] * a.scale, a.blk_k[off + i], dot);
                const float mn = std::max(m, dot);
                const float al = l > 0.f ? q4g_exp(m - mn) : 0.f;
                const float be = q4g_exp(dot - mn);
                for (int i = 0; i < D; ++i) o[static_cast<size_t>(i)] = std::fma(be, a.blk_v[off + i], o[static_cast<size_t>(i)] * al);
                l = std::fma(al, l, be);
                m = mn;
            }
            float *out = a.out + ((static_cast<size_t>(p) * a.n_heads + h) * D);
            const float inv = l > 0.f ? (1.f / l) : 0.f;
            for (int i = 0; i < D; ++i) out[i] = o[static_cast<size_t>(i)] * inv;
        }
    }
}

void twin_dflash2_swiglu(const q4g_dflash2_swiglu_args &a) {
    for (int v = 0; v < a.n_vec; ++v) {
        const size_t off = static_cast<size_t>(v) * a.n;
        for (int i = 0; i < a.n; ++i) a.out[off + i] = q4g_silu(a.gate[off + i]) * a.up[off + i];
    }
}

// ---- DFlash2 runtime ---------------------------------------------------------------------------------------------

namespace {

constexpr int kCtxChunk = 64;

struct TiledMat {
    const uint8_t *dev = nullptr;
    int kind = LIN_I8T;   // LIN_I8T or LIN_I4T
    int rows = 0, cols = 0;
};

struct LayerW {
    const float *input_ln = nullptr;
    const float *post_ln = nullptr;
    const float *q_norm = nullptr;
    const float *k_norm = nullptr;
    const float *attn_conv_base = nullptr;
    const float *mlp_conv_base = nullptr;
    TiledMat q_proj, k_proj, v_proj, o_proj;
    TiledMat attn_conv_proj, mlp_conv_proj;
    TiledMat gate_proj, up_proj, down_proj;
};

q4g_fread_part make_fpart(const TiledMat &m, const float *x, float *y, int n_vec) {
    q4g_fread_part p = {};
    p.kind = m.kind;
    p.rows = m.rows;
    p.cols = m.cols;
    p.w = m.dev;
    p.x = x;
    p.y = y;
    p.n_vec = n_vec;
    return p;
}

template <typename T>
void put_pod(std::vector<uint8_t> &out, const T &v) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

}  // namespace

struct DFlash2::Impl {
    const q4::Model *main = nullptr;
    DFlash2Config cfg;
    DFlash2Options opt;
    int vocab = 0;
    size_t dev_bytes = 0;
    int64_t rows = 0;   // -1: out of step
    std::vector<void *> dev_allocs;

    // Weights
    TiledMat fc;
    TiledMat lm_head_mat;   // embedded lm_head.weight (i4t/i8t) if present in .q4df, else shared options.lm_head_dev (i8t)
    const float *hidden_norm = nullptr;
    const float *final_norm = nullptr;
    const float *inv_freq = nullptr;
    std::vector<LayerW> layers;

    // Sliding-window FP16 KV ring cache: [num_layers][sliding_window][num_kv_heads][head_dim]
    std::vector<uint16_t *> kv_k, kv_v;
    size_t layer_kv_elems = 0;   // sliding_window * num_kv_heads * head_dim

    // Draft scratch (block_size = B)
    float *embed_dev = nullptr;
    float *h_a = nullptr, *h_b = nullptr, *res = nullptr;
    float *conv_proj = nullptr, *conv_d1 = nullptr;
    float *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr, *attn_out = nullptr;
    float *attn_partial = nullptr;   // [B][n_heads][DFLASH2_ATTN_SPLITS][head_dim + 2]
    float *mlp_gate = nullptr, *mlp_up = nullptr, *mlp_mid = nullptr;
    float *logits_dev = nullptr;
    uint32_t *planes_p8 = nullptr, *planes_p4 = nullptr;
    float *sx_p8 = nullptr, *sx_p4 = nullptr;
    uint32_t *argmax_part = nullptr, *argmax_count = nullptr;
    int32_t *argmax_index = nullptr;
    float *argmax_value = nullptr;
    int64_t *state_dev = nullptr;       // {start_pos, ctx_len}
    float *embed_pinned = nullptr;      // [B][H]
    int64_t *state_pinned = nullptr;    // [2]
    int32_t *argmax_pinned = nullptr;   // [B - 1]
    std::vector<float> mask_embed;      // [H]

    // Context-append scratch (chunked up to kCtxChunk)
    float *ctx_proj = nullptr;    // [kCtxChunk][H]
    float *ctx_h = nullptr;       // [kCtxChunk][H]
    float *ctx_k = nullptr;       // [kCtxChunk][kv_dim]
    float *ctx_v = nullptr;       // [kCtxChunk][kv_dim]

    // Pre-validated linear args for draft(): either HMMA fread(vec=16) or narrow IMMA int (Q4G_DFLASH2_LIN=fread|int).
    bool use_fread = false;
    struct LinNode {
        q4g_lin_args a = {};
        bool need_s8 = false;
        bool need_s4 = false;
    };
    struct DraftLayerArgs {
        LinNode attn_conv_proj;
        LinNode qkv_proj;
        LinNode o_proj;
        LinNode mlp_conv_proj;
        LinNode gate_up_proj;
        LinNode down_proj;
        q4g_fread_args f_attn_conv_proj = {};
        q4g_fread_args f_qkv_proj = {};
        q4g_fread_args f_o_proj = {};
        q4g_fread_args f_mlp_conv_proj = {};
        q4g_fread_args f_gate_up_proj = {};
        q4g_fread_args f_down_proj = {};
    };
    std::vector<DraftLayerArgs> draft_args;
    LinNode lm_head_node;
    q4g_fread_args f_lm_head_args = {};
    int argmax_blocks = 0, argmax_chunk = 0;
    q4g_graph *draft_graph = nullptr;
    bool draft_graph_tried = false;

    // Optional per-phase profiler (Q4G_DFLASH2_PROFILE=1; off by default -> zero overhead)
    bool profile = false;
    q4g_marks *prof_marks = nullptr;
    std::vector<int> prof_cat;   // interval i category: 0=embed_h2d 1=layers_lin 2=layers_gqa 3=layers_small 4=lm_head 5=argmax_d2h

    uint8_t *pool_cur = nullptr;
    size_t pool_rem = 0;
    size_t pool_planned_rem = 0;

    static size_t align256(size_t n) {
        const size_t b = std::max<size_t>(n, 1);
        return (b + 255u) & ~size_t(255u);
    }

    void reserve_pool(size_t total_bytes) {
        if (total_bytes == 0) return;
        const size_t aligned = align256(total_bytes);
        pool_planned_rem = aligned;
        void *p = q4g_dev_alloc(aligned);
        if (p != nullptr) {
            dev_allocs.push_back(p);
            pool_cur = static_cast<uint8_t *>(p);
            pool_rem = aligned;
        }
    }

    void *alloc(size_t bytes) {
        const size_t aligned = align256(bytes);
        if (aligned <= pool_rem) {
            void *p = pool_cur;
            pool_cur += aligned;
            pool_rem -= aligned;
            pool_planned_rem = pool_planned_rem >= aligned ? (pool_planned_rem - aligned) : 0;
            dev_bytes += bytes;
            return p;
        }
        static constexpr size_t kSlabBytes = size_t(64) << 20;
        size_t slab_bytes = aligned;
        if (pool_planned_rem > aligned) {
            slab_bytes = std::max(aligned, std::min(kSlabBytes, pool_planned_rem));
        }
        void *slab = q4g_dev_alloc(slab_bytes);
        if (slab == nullptr && slab_bytes > aligned) {
            slab_bytes = aligned;
            slab = q4g_dev_alloc(slab_bytes);
        }
        if (slab == nullptr) return nullptr;
        dev_allocs.push_back(slab);
        uint8_t *base = static_cast<uint8_t *>(slab);
        pool_cur = base + aligned;
        pool_rem = slab_bytes - aligned;
        pool_planned_rem = pool_planned_rem >= aligned ? (pool_planned_rem - aligned) : 0;
        dev_bytes += bytes;
        return base;
    }

    ~Impl() {
        if (draft_graph != nullptr) q4g_graph_free(draft_graph);
        if (prof_marks != nullptr) q4g_marks_free(prof_marks);
        for (void *p : dev_allocs) q4g_dev_free(p);
        q4g_host_free(embed_pinned);
        q4g_host_free(state_pinned);
        q4g_host_free(argmax_pinned);
    }

    const char *run_lin(const float *x, int n_vec, int cols, const LinNode &node) {
        if (node.need_s8) {
            if (const char *e = digit_planes(x, n_vec, cols, PLANES_S8, planes_p8, sx_p8,
                                             default_planes_block_threads(cols, PLANES_S8)))
                return e;
        }
        if (node.need_s4) {
            if (const char *e = digit_planes(x, n_vec, cols, PLANES_S4, planes_p4, sx_p4,
                                             default_planes_block_threads(cols, PLANES_S4)))
                return e;
        }
        return launch_linear(node.a);
    }

    const char *launch_draft_body() {
        const int B = cfg.block_size, H = cfg.hidden_size, D = cfg.head_dim;
        const int q_dim = cfg.num_heads * D;
        const int taps = cfg.conv_kernel_size, gs = cfg.conv_group_size;
        const float eps = static_cast<float>(cfg.rms_norm_eps);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        int mi = 0;
        const auto mark = [&](int cat) {
            if (prof_marks == nullptr) return;
            q4g_marks_set(prof_marks, mi++);
            if (cat >= 0) prof_cat.push_back(cat);
        };
        if (prof_marks != nullptr) {
            prof_cat.clear();
            mark(-1);
        }

        if (!q4g_copy_to_dev_async(embed_dev, embed_pinned, static_cast<size_t>(B) * H * sizeof(float)))
            return "dflash2: embed upload failed";
        if (!q4g_copy_to_dev_async(state_dev, state_pinned, 2 * sizeof(int64_t)))
            return "dflash2: state upload failed";

        // Layer 0 initial residual = embed_dev, input_layernorm(embed_dev) -> h_a.
        if (!q4g_dev_copy(res, embed_dev, static_cast<size_t>(B) * H * sizeof(float)))
            return "dflash2: residual init copy failed";
        {
            q4g_dflash2_rmsnorm_args rn = {embed_dev, nullptr, layers[0].input_ln, h_a, nullptr, H, B, eps};
            if (const char *e = launch_dflash2_rmsnorm(rn)) return e;
        }
        mark(0);   // embed_h2d

        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerW &lw = layers[static_cast<size_t>(l)];
            const DraftLayerArgs &da = draft_args[static_cast<size_t>(l)];

            // Attention conv prepare: h_a -> h_b, conv_d1
            if (const char *e = use_fread ? launch_fread(da.f_attn_conv_proj) : run_lin(h_a, B, H, da.attn_conv_proj)) return e;
            mark(1);
            {
                q4g_dflash2_conv_prepare_args cp = {h_a, conv_proj, lw.attn_conv_base, h_b, conv_d1, B, H, B, taps, gs};
                if (const char *e = launch_dflash2_conv_prepare(cp)) return e;
            }
            mark(3);
            // QKV proj (3 parts sharing 1 input) + QK norm/RoPE + Split-K GQA + o_proj
            if (const char *e = use_fread ? launch_fread(da.f_qkv_proj) : run_lin(h_b, B, H, da.qkv_proj)) return e;
            mark(1);
            {
                q4g_dflash2_qk_norm_rope_kv_args qk = {q_buf, k_buf, nullptr, lw.q_norm, lw.k_norm, inv_freq,
                                                       nullptr, nullptr, state_dev, 0, B, cfg.num_heads,
                                                       cfg.num_kv_heads, D, cfg.sliding_window, eps};
                if (const char *e = launch_dflash2_qk_norm_rope_kv(qk)) return e;
            }
            mark(3);
            {
                q4g_dflash2_gqa_split_args gs_a = {q_buf, k_buf, v_buf, kv_k[static_cast<size_t>(l)],
                                                   kv_v[static_cast<size_t>(l)], attn_partial, state_dev, 0, 0, B,
                                                   cfg.num_heads, cfg.num_kv_heads, D, cfg.sliding_window,
                                                   DFLASH2_ATTN_SPLITS, scale};
                if (const char *e = launch_dflash2_gqa_split(gs_a)) return e;
                q4g_dflash2_gqa_combine_args gc_a = {attn_partial, attn_out, B, cfg.num_heads, D, DFLASH2_ATTN_SPLITS};
                if (const char *e = launch_dflash2_gqa_combine(gc_a)) return e;
            }
            mark(2);
            if (const char *e = use_fread ? launch_fread(da.f_o_proj) : run_lin(attn_out, B, q_dim, da.o_proj)) return e;
            mark(1);

            // Attention conv finish + residual add + post_attention_layernorm -> h_a
            {
                q4g_dflash2_conv_finish_args cf = {h_b, conv_d1, lw.attn_conv_base, res, lw.post_ln, h_a, res, B, H, B, taps, gs, eps};
                if (const char *e = launch_dflash2_conv_finish(cf)) return e;
            }
            mark(3);

            // MLP conv prepare: h_a -> h_b, conv_d1
            if (const char *e = use_fread ? launch_fread(da.f_mlp_conv_proj) : run_lin(h_a, B, H, da.mlp_conv_proj)) return e;
            mark(1);
            {
                q4g_dflash2_conv_prepare_args cp = {h_a, conv_proj, lw.mlp_conv_base, h_b, conv_d1, B, H, B, taps, gs};
                if (const char *e = launch_dflash2_conv_prepare(cp)) return e;
            }
            mark(3);
            // SwiGLU MLP: gate_up_proj (2 parts sharing 1 input) -> swiglu -> down_proj -> h_b
            if (const char *e = use_fread ? launch_fread(da.f_gate_up_proj) : run_lin(h_b, B, H, da.gate_up_proj)) return e;
            mark(1);
            {
                q4g_dflash2_swiglu_args sg = {mlp_gate, mlp_up, mlp_mid, cfg.intermediate_size, B};
                if (const char *e = launch_dflash2_swiglu(sg)) return e;
            }
            mark(3);
            if (const char *e = use_fread ? launch_fread(da.f_down_proj) : run_lin(mlp_mid, B, cfg.intermediate_size, da.down_proj)) return e;
            mark(1);

            // MLP conv finish + residual add + (next layer input_ln OR final_norm) -> h_a
            const float *next_nw = (l + 1 < cfg.num_layers) ? layers[static_cast<size_t>(l + 1)].input_ln : final_norm;
            {
                q4g_dflash2_conv_finish_args cf = {h_b, conv_d1, lw.mlp_conv_base, res, next_nw, h_a, res, B, H, B, taps, gs, eps};
                if (const char *e = launch_dflash2_conv_finish(cf)) return e;
            }
            mark(3);
        }

        // LM head (embedded i4t/i8t if present in .q4df, else shared target i8t) over draft slots 1 .. B - 1 + argmax
        if (const char *e = use_fread ? launch_fread(f_lm_head_args) : run_lin(h_a + H, B - 1, H, lm_head_node)) return e;
        mark(4);
        {
            q4g_argmax_args aa = {logits_dev, vocab, B - 1, argmax_blocks, argmax_chunk, argmax_part,
                                  argmax_count, argmax_index, argmax_value};
            if (const char *e = launch_argmax(aa, 256)) return e;
        }
        if (!q4g_copy_to_host_async(argmax_pinned, argmax_index, static_cast<size_t>(B - 1) * sizeof(int32_t)))
            return "dflash2: argmax download failed";
        mark(5);
        return nullptr;
    }
};

DFlash2::DFlash2() : impl_(new Impl) {}
DFlash2::~DFlash2() = default;

const DFlash2Config &DFlash2::config() const { return impl_->cfg; }
const std::vector<int> &DFlash2::target_layer_ids() const { return impl_->cfg.target_layer_ids; }
int DFlash2::vocab() const { return impl_->vocab; }
int DFlash2::block_size() const { return impl_->cfg.block_size; }
int DFlash2::sliding_window() const { return impl_->cfg.sliding_window; }
size_t DFlash2::row_bytes() const {
    const DFlash2Config &c = impl_->cfg;
    return static_cast<size_t>(c.num_layers) * 2 * static_cast<size_t>(c.num_kv_heads) * static_cast<size_t>(c.head_dim) *
           sizeof(uint16_t);
}
size_t DFlash2::device_bytes() const { return impl_->dev_bytes; }
int64_t DFlash2::rows() const { return impl_->rows; }

std::unique_ptr<DFlash2> DFlash2::load(const q4::Model &main, const std::string &path,
                                       const DFlash2Options &options, std::string &err) {
    err.clear();
    std::unique_ptr<q4::File> file = q4::File::open(path, q4::KIND_WEIGHTS, true, err);
    if (!file) return nullptr;
    const bool has_embedded_lm_head = file->find("lm_head.weight") != nullptr;
    if (!has_embedded_lm_head && options.lm_head_dev == nullptr) {
        err = "DFlash2 requires shared target lm_head_dev (or embedded lm_head.weight in .q4df)";
        return nullptr;
    }

    std::unique_ptr<DFlash2> df(new DFlash2());
    Impl &I = *df->impl_;
    I.main = &main;
    I.opt = options;
    if (const char *ge = std::getenv("Q4G_GRAPH")) {
        if (std::strcmp(ge, "0") == 0) I.opt.graph = false;
    }
    if (const char *pe = std::getenv("Q4G_DFLASH2_PROFILE")) {
        if (pe[0] != '\0' && std::strcmp(pe, "0") != 0) {
            I.profile = true;
            I.opt.graph = false;
        }
    }
    I.vocab = options.vocab > 0 ? options.vocab : main.hp.vocab;

    DFlash2Config &c = I.cfg;
    const auto req_i64 = [&](const char *k, int &out) -> bool {
        int64_t v = 0;
        if (!file->get_int(k, v) || v <= 0) {
            err = std::string("missing or invalid KV key '") + k + "'";
            return false;
        }
        out = static_cast<int>(v);
        return true;
    };
    int64_t mask_v = -1;
    if (!req_i64("dflash2.hidden_size", c.hidden_size) || !req_i64("dflash2.num_layers", c.num_layers) ||
        !req_i64("dflash2.num_heads", c.num_heads) || !req_i64("dflash2.num_kv_heads", c.num_kv_heads) ||
        !req_i64("dflash2.head_dim", c.head_dim) || !req_i64("dflash2.intermediate_size", c.intermediate_size) ||
        !req_i64("dflash2.sliding_window", c.sliding_window) || !req_i64("dflash2.block_size", c.block_size) ||
        !file->get_int("dflash2.mask_token_id", mask_v) || mask_v < 0 ||
        !req_i64("dflash2.conv_kernel_size", c.conv_kernel_size) ||
        !req_i64("dflash2.conv_group_size", c.conv_group_size))
        return nullptr;
    c.mask_token_id = static_cast<int32_t>(mask_v);
    if (!file->get_float("dflash2.rms_norm_eps", c.rms_norm_eps) || !file->get_float("dflash2.rope_theta", c.rope_theta)) {
        err = "missing dflash2.rms_norm_eps or dflash2.rope_theta";
        return nullptr;
    }
    std::vector<int64_t> taps64;
    if (!file->get_int_array("dflash2.target_layer_ids", taps64) || taps64.empty() ||
        taps64.size() > static_cast<size_t>(DFLASH2_MAX_TAPS)) {
        err = "missing or invalid dflash2.target_layer_ids";
        return nullptr;
    }
    for (int64_t lid : taps64) {
        if (lid < 0 || lid >= main.hp.n_layers) {
            err = "dflash2.target_layer_ids out of target layer range";
            return nullptr;
        }
        c.target_layer_ids.push_back(static_cast<int>(lid));
    }
    if (c.hidden_size != main.hp.hidden || c.hidden_size % I4T_GROUP_COLS != 0 ||
        c.block_size < 2 || c.block_size > MAX_VEC || c.sliding_window < c.block_size ||
        c.head_dim < 8 || (c.head_dim & 7) != 0 || c.head_dim > DFLASH2_GQA_MAX_HEAD_DIM ||
        c.num_heads % c.num_kv_heads != 0 ||
        c.hidden_size % c.conv_group_size != 0 || c.mask_token_id < 0 || c.mask_token_id >= I.vocab) {
        err = "unsupported DFlash2 dimensions or mismatch with target model";
        return nullptr;
    }

    const auto upload_f32 = [&](const std::string &name, size_t want_elems) -> const float * {
        if (!err.empty()) return nullptr;
        const q4::TensorEntry *e = file->find(name);
        if (e == nullptr) {
            err = "missing tensor '" + name + "'";
            return nullptr;
        }
        if (e->encoding != q4::ENC_F32) {
            err = "tensor '" + name + "' must be f32";
            return nullptr;
        }
        size_t got = 1;
        for (uint64_t d : e->dims) got *= static_cast<size_t>(d);
        if (got != want_elems || e->data_bytes != want_elems * sizeof(float)) {
            err = "tensor '" + name + "' has unexpected size";
            return nullptr;
        }
        float *dev = static_cast<float *>(I.alloc(e->data_bytes));
        if (dev == nullptr || !q4g_dev_upload(dev, file->data(*e), e->data_bytes)) {
            err = "device alloc/upload failed for '" + name + "'";
            return nullptr;
        }
        return dev;
    };

    const auto upload_tiled = [&](const std::string &name, int rows, int cols) -> TiledMat {
        TiledMat m;
        if (!err.empty()) return m;
        const q4::TensorEntry *e = file->find(name);
        if (e == nullptr) {
            err = "missing tensor '" + name + "'";
            return m;
        }
        if (e->encoding != q4::ENC_I8T && e->encoding != q4::ENC_I4T) {
            err = "tensor '" + name + "' must be i8t or i4t";
            return m;
        }
        if (e->dims.size() != 2 || static_cast<int>(e->dims[0]) != rows || static_cast<int>(e->dims[1]) != cols) {
            err = "tensor '" + name + "' shape mismatch";
            return m;
        }
        const size_t raw_bytes = e->encoding == q4::ENC_I4T ? i4t_bytes(rows, cols) : i8t_bytes(rows, cols);
        if (raw_bytes == 0 || e->data_bytes < raw_bytes) {
            err = "tensor '" + name + "' tile bytes mismatch";
            return m;
        }
        uint8_t *dev = static_cast<uint8_t *>(I.alloc(e->data_bytes));
        if (dev == nullptr || !q4g_dev_upload(dev, file->data(*e), e->data_bytes)) {
            err = "device alloc/upload failed for '" + name + "'";
            return m;
        }
        m.dev = dev;
        m.kind = e->encoding == q4::ENC_I4T ? LIN_I4T : LIN_I8T;
        m.rows = rows;
        m.cols = cols;
        return m;
    };

    const int H = c.hidden_size, D = c.head_dim, q_dim = c.num_heads * D, kv_dim = c.num_kv_heads * D;
    const int num_taps = static_cast<int>(c.target_layer_ids.size());
    const int ng = H / c.conv_group_size, conv_proj_rows = 2 * c.conv_kernel_size * ng;

    // Pre-reserve one contiguous 256B-aligned device pool for all DFlash2 weights, KV rings, and scratch buffers
    // so Hopper/Ada 2 MiB HBM pages do not waste ~150+ MiB across ~95 small allocations.
    {
        size_t df_pool_need = 0;
        for (const q4::TensorEntry &e : file->tensors) {
            if (!has_embedded_lm_head && e.name == "lm_head.weight") continue;
            df_pool_need += Impl::align256(static_cast<size_t>(e.data_bytes));
        }
        df_pool_need += Impl::align256(static_cast<size_t>(D / 2) * sizeof(float));
        const size_t kv_b = static_cast<size_t>(c.sliding_window) * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
        df_pool_need += static_cast<size_t>(2 * c.num_layers) * Impl::align256(kv_b);
        const int B_sz = c.block_size;
        const int max_cols_sz = std::max(H, std::max(q_dim, c.intermediate_size));
        for (size_t sz : {
                 static_cast<size_t>(B_sz) * H * sizeof(float),
                 static_cast<size_t>(B_sz) * H * sizeof(float),
                 static_cast<size_t>(B_sz) * H * sizeof(float),
                 static_cast<size_t>(B_sz) * H * sizeof(float),
                 static_cast<size_t>(B_sz) * conv_proj_rows * sizeof(float),
                 static_cast<size_t>(B_sz) * c.conv_kernel_size * ng * sizeof(float),
                 static_cast<size_t>(B_sz) * q_dim * sizeof(float),
                 static_cast<size_t>(B_sz) * kv_dim * sizeof(float),
                 static_cast<size_t>(B_sz) * kv_dim * sizeof(float),
                 static_cast<size_t>(B_sz) * q_dim * sizeof(float),
                 static_cast<size_t>(B_sz) * c.num_heads * DFLASH2_ATTN_SPLITS * (D + 2) * sizeof(float),
                 static_cast<size_t>(B_sz) * c.intermediate_size * sizeof(float),
                 static_cast<size_t>(B_sz) * c.intermediate_size * sizeof(float),
                 static_cast<size_t>(B_sz) * c.intermediate_size * sizeof(float),
                 static_cast<size_t>(B_sz - 1) * I.vocab * sizeof(float),
                 static_cast<size_t>(B_sz) * max_cols_sz * sizeof(uint32_t),
                 static_cast<size_t>(B_sz) * max_cols_sz * sizeof(uint32_t),
                 static_cast<size_t>(B_sz) * sizeof(float),
                 static_cast<size_t>(B_sz) * sizeof(float),
                 static_cast<size_t>(B_sz - 1) * ARGMAX_MAX_BLOCKS * 2 * sizeof(uint32_t),
                 static_cast<size_t>(B_sz - 1) * sizeof(uint32_t),
                 static_cast<size_t>(B_sz - 1) * sizeof(int32_t),
                 static_cast<size_t>(B_sz - 1) * sizeof(float),
                 2 * sizeof(int64_t),
                 static_cast<size_t>(kCtxChunk) * H * sizeof(float),
                 static_cast<size_t>(kCtxChunk) * H * sizeof(float),
                 static_cast<size_t>(kCtxChunk) * kv_dim * sizeof(float),
                 static_cast<size_t>(kCtxChunk) * kv_dim * sizeof(float),
             }) {
            df_pool_need += Impl::align256(sz);
        }
        I.reserve_pool(df_pool_need);
    }

    I.fc = upload_tiled("fc.weight", H, num_taps * H);
    I.hidden_norm = upload_f32("hidden_norm.weight", static_cast<size_t>(H));
    I.final_norm = upload_f32("norm.weight", static_cast<size_t>(H));
    I.layers.resize(static_cast<size_t>(c.num_layers));
    for (int l = 0; l < c.num_layers && err.empty(); ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        LayerW &lw = I.layers[static_cast<size_t>(l)];
        lw.input_ln = upload_f32(lp + "input_layernorm.weight", static_cast<size_t>(H));
        lw.post_ln = upload_f32(lp + "post_attention_layernorm.weight", static_cast<size_t>(H));
        lw.q_norm = upload_f32(lp + "self_attn.q_norm.weight", static_cast<size_t>(D));
        lw.k_norm = upload_f32(lp + "self_attn.k_norm.weight", static_cast<size_t>(D));
        lw.attn_conv_base = upload_f32(lp + "attention_conv.base_kernel", static_cast<size_t>(2 * c.conv_kernel_size) * H);
        lw.mlp_conv_base = upload_f32(lp + "mlp_conv.base_kernel", static_cast<size_t>(2 * c.conv_kernel_size) * H);
        lw.q_proj = upload_tiled(lp + "self_attn.q_proj.weight", q_dim, H);
        lw.k_proj = upload_tiled(lp + "self_attn.k_proj.weight", kv_dim, H);
        lw.v_proj = upload_tiled(lp + "self_attn.v_proj.weight", kv_dim, H);
        lw.o_proj = upload_tiled(lp + "self_attn.o_proj.weight", H, q_dim);
        lw.attn_conv_proj = upload_tiled(lp + "attention_conv.kernel_projection.weight", conv_proj_rows, H);
        lw.mlp_conv_proj = upload_tiled(lp + "mlp_conv.kernel_projection.weight", conv_proj_rows, H);
        lw.gate_proj = upload_tiled(lp + "mlp.gate_proj.weight", c.intermediate_size, H);
        lw.up_proj = upload_tiled(lp + "mlp.up_proj.weight", c.intermediate_size, H);
        lw.down_proj = upload_tiled(lp + "mlp.down_proj.weight", H, c.intermediate_size);
    }
    if (has_embedded_lm_head) {
        I.lm_head_mat = upload_tiled("lm_head.weight", I.vocab, H);
    } else {
        I.lm_head_mat = {options.lm_head_dev, LIN_I8T, I.vocab, H};
    }
    if (!err.empty()) return nullptr;

    // Select draft linear kernel path: Q4G_DFLASH2_LIN=fread|int (default: fread when i4t weights/lm_head are present,
    // avoiding 8-plane bit-serial PLANES_S4; int when all layers + lm_head are i8t).
    bool any_i4 = I.lm_head_mat.kind == LIN_I4T;
    for (int l = 0; l < c.num_layers && !any_i4; ++l) {
        const LayerW &lw = I.layers[static_cast<size_t>(l)];
        any_i4 = lw.q_proj.kind == LIN_I4T || lw.k_proj.kind == LIN_I4T || lw.v_proj.kind == LIN_I4T ||
                 lw.o_proj.kind == LIN_I4T || lw.attn_conv_proj.kind == LIN_I4T || lw.mlp_conv_proj.kind == LIN_I4T ||
                 lw.gate_proj.kind == LIN_I4T || lw.up_proj.kind == LIN_I4T || lw.down_proj.kind == LIN_I4T;
    }
    I.use_fread = any_i4;
    if (const char *le = std::getenv("Q4G_DFLASH2_LIN")) {
        if (std::strcmp(le, "fread") == 0) I.use_fread = true;
        else if (std::strcmp(le, "int") == 0) I.use_fread = false;
    }

    // Precompute NeoX RoPE inv_freq [D / 2].
    const int half = D / 2;
    std::vector<float> inv_h(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i)
        inv_h[static_cast<size_t>(i)] = static_cast<float>(1.0 / std::pow(c.rope_theta, static_cast<double>(2 * i) / D));
    float *inv_dev = static_cast<float *>(I.alloc(inv_h.size() * sizeof(float)));
    if (inv_dev == nullptr || !q4g_dev_upload(inv_dev, inv_h.data(), inv_h.size() * sizeof(float))) {
        err = "no device memory for inv_freq";
        return nullptr;
    }
    I.inv_freq = inv_dev;

    // Sliding-window FP16 KV ring cache.
    I.layer_kv_elems = static_cast<size_t>(c.sliding_window) * static_cast<size_t>(kv_dim);
    I.kv_k.resize(static_cast<size_t>(c.num_layers), nullptr);
    I.kv_v.resize(static_cast<size_t>(c.num_layers), nullptr);
    for (int l = 0; l < c.num_layers; ++l) {
        I.kv_k[static_cast<size_t>(l)] = static_cast<uint16_t *>(I.alloc(I.layer_kv_elems * sizeof(uint16_t)));
        I.kv_v[static_cast<size_t>(l)] = static_cast<uint16_t *>(I.alloc(I.layer_kv_elems * sizeof(uint16_t)));
        if (I.kv_k[static_cast<size_t>(l)] == nullptr || I.kv_v[static_cast<size_t>(l)] == nullptr) {
            err = "no device memory for DFlash2 KV cache";
            return nullptr;
        }
    }

    // Draft & context scratch buffers.
    const int B = c.block_size;
    const int max_cols = std::max(H, std::max(q_dim, c.intermediate_size));
    I.embed_dev = static_cast<float *>(I.alloc(static_cast<size_t>(B) * H * sizeof(float)));
    I.h_a = static_cast<float *>(I.alloc(static_cast<size_t>(B) * H * sizeof(float)));
    I.h_b = static_cast<float *>(I.alloc(static_cast<size_t>(B) * H * sizeof(float)));
    I.res = static_cast<float *>(I.alloc(static_cast<size_t>(B) * H * sizeof(float)));
    I.conv_proj = static_cast<float *>(I.alloc(static_cast<size_t>(B) * conv_proj_rows * sizeof(float)));
    I.conv_d1 = static_cast<float *>(I.alloc(static_cast<size_t>(B) * c.conv_kernel_size * ng * sizeof(float)));
    I.q_buf = static_cast<float *>(I.alloc(static_cast<size_t>(B) * q_dim * sizeof(float)));
    I.k_buf = static_cast<float *>(I.alloc(static_cast<size_t>(B) * kv_dim * sizeof(float)));
    I.v_buf = static_cast<float *>(I.alloc(static_cast<size_t>(B) * kv_dim * sizeof(float)));
    I.attn_out = static_cast<float *>(I.alloc(static_cast<size_t>(B) * q_dim * sizeof(float)));
    I.attn_partial = static_cast<float *>(I.alloc(static_cast<size_t>(B) * c.num_heads * DFLASH2_ATTN_SPLITS * (D + 2) * sizeof(float)));
    I.mlp_gate = static_cast<float *>(I.alloc(static_cast<size_t>(B) * c.intermediate_size * sizeof(float)));
    I.mlp_up = static_cast<float *>(I.alloc(static_cast<size_t>(B) * c.intermediate_size * sizeof(float)));
    I.mlp_mid = static_cast<float *>(I.alloc(static_cast<size_t>(B) * c.intermediate_size * sizeof(float)));
    I.logits_dev = static_cast<float *>(I.alloc(static_cast<size_t>(B - 1) * I.vocab * sizeof(float)));
    I.planes_p8 = static_cast<uint32_t *>(I.alloc(static_cast<size_t>(B) * max_cols * sizeof(uint32_t)));
    I.planes_p4 = static_cast<uint32_t *>(I.alloc(static_cast<size_t>(B) * max_cols * sizeof(uint32_t)));
    I.sx_p8 = static_cast<float *>(I.alloc(static_cast<size_t>(B) * sizeof(float)));
    I.sx_p4 = static_cast<float *>(I.alloc(static_cast<size_t>(B) * sizeof(float)));
    I.argmax_part = static_cast<uint32_t *>(I.alloc(static_cast<size_t>(B - 1) * ARGMAX_MAX_BLOCKS * 2 * sizeof(uint32_t)));
    I.argmax_count = static_cast<uint32_t *>(I.alloc(static_cast<size_t>(B - 1) * sizeof(uint32_t)));
    I.argmax_index = static_cast<int32_t *>(I.alloc(static_cast<size_t>(B - 1) * sizeof(int32_t)));
    I.argmax_value = static_cast<float *>(I.alloc(static_cast<size_t>(B - 1) * sizeof(float)));
    I.state_dev = static_cast<int64_t *>(I.alloc(2 * sizeof(int64_t)));
    I.ctx_proj = static_cast<float *>(I.alloc(static_cast<size_t>(kCtxChunk) * H * sizeof(float)));
    I.ctx_h = static_cast<float *>(I.alloc(static_cast<size_t>(kCtxChunk) * H * sizeof(float)));
    I.ctx_k = static_cast<float *>(I.alloc(static_cast<size_t>(kCtxChunk) * kv_dim * sizeof(float)));
    I.ctx_v = static_cast<float *>(I.alloc(static_cast<size_t>(kCtxChunk) * kv_dim * sizeof(float)));
    I.embed_pinned = static_cast<float *>(q4g_host_alloc(static_cast<size_t>(B) * H * sizeof(float)));
    I.state_pinned = static_cast<int64_t *>(q4g_host_alloc(2 * sizeof(int64_t)));
    I.argmax_pinned = static_cast<int32_t *>(q4g_host_alloc(static_cast<size_t>(B - 1) * sizeof(int32_t)));
    if (!I.embed_dev || !I.h_a || !I.h_b || !I.res || !I.conv_proj || !I.conv_d1 || !I.q_buf || !I.k_buf || !I.v_buf ||
        !I.attn_out || !I.attn_partial || !I.mlp_gate || !I.mlp_up || !I.mlp_mid || !I.logits_dev ||
        !I.planes_p8 || !I.planes_p4 || !I.sx_p8 || !I.sx_p4 ||
        !I.argmax_part || !I.argmax_count || !I.argmax_index || !I.argmax_value || !I.state_dev ||
        !I.ctx_proj || !I.ctx_h || !I.ctx_k || !I.ctx_v ||
        !I.embed_pinned || !I.state_pinned || !I.argmax_pinned) {
        err = "no device or pinned host memory for DFlash2 scratch";
        return nullptr;
    }
    if (I.profile) {
        const int n_marks = 4 + c.num_layers * 13;
        I.prof_marks = q4g_marks_new(n_marks);
        if (I.prof_marks == nullptr) {
            err = "allocating DFlash2 profile marks failed";
            return nullptr;
        }
    }
    if (!q4g_dev_zero(I.argmax_count, static_cast<size_t>(B - 1) * sizeof(uint32_t))) {
        err = "zeroing DFlash2 argmax_count failed";
        return nullptr;
    }

    // Pre-read mask token embedding and populate slots 1 .. B - 1 of embed_pinned.
    I.mask_embed.resize(static_cast<size_t>(H));
    const int64_t mask_row = static_cast<int64_t>(c.mask_token_id);
    if (!main.embed().read_rows(&mask_row, 1, I.mask_embed.data(), err)) {
        err = "reading DFlash2 mask token embedding failed: " + err;
        return nullptr;
    }
    for (int p = 1; p < B; ++p)
        std::memcpy(I.embed_pinned + static_cast<size_t>(p) * H, I.mask_embed.data(), static_cast<size_t>(H) * sizeof(float));

    // Pre-build & validate active draft linear args outside CUDA graph capture (fread_allow / allow_multi_shared).
    I.draft_args.resize(static_cast<size_t>(c.num_layers));
    if (I.use_fread) {
        const auto finish_fr = [&](q4g_fread_args &a) -> bool {
            if (const char *e = fread_finish(a)) {
                err = std::string("DFlash2 fread_finish: ") + e;
                return false;
            }
            return true;
        };
        for (int l = 0; l < c.num_layers; ++l) {
            const LayerW &lw = I.layers[static_cast<size_t>(l)];
            Impl::DraftLayerArgs &da = I.draft_args[static_cast<size_t>(l)];
            da.f_attn_conv_proj.vec = 16;
            da.f_attn_conv_proj.part[da.f_attn_conv_proj.n_parts++] = make_fpart(lw.attn_conv_proj, I.h_a, I.conv_proj, B);

            da.f_qkv_proj.vec = 16;
            da.f_qkv_proj.part[da.f_qkv_proj.n_parts++] = make_fpart(lw.q_proj, I.h_b, I.q_buf, B);
            da.f_qkv_proj.part[da.f_qkv_proj.n_parts++] = make_fpart(lw.k_proj, I.h_b, I.k_buf, B);
            da.f_qkv_proj.part[da.f_qkv_proj.n_parts++] = make_fpart(lw.v_proj, I.h_b, I.v_buf, B);

            da.f_o_proj.vec = 16;
            da.f_o_proj.part[da.f_o_proj.n_parts++] = make_fpart(lw.o_proj, I.attn_out, I.h_b, B);

            da.f_mlp_conv_proj.vec = 16;
            da.f_mlp_conv_proj.part[da.f_mlp_conv_proj.n_parts++] = make_fpart(lw.mlp_conv_proj, I.h_a, I.conv_proj, B);

            da.f_gate_up_proj.vec = 16;
            da.f_gate_up_proj.part[da.f_gate_up_proj.n_parts++] = make_fpart(lw.gate_proj, I.h_b, I.mlp_gate, B);
            da.f_gate_up_proj.part[da.f_gate_up_proj.n_parts++] = make_fpart(lw.up_proj, I.h_b, I.mlp_up, B);

            da.f_down_proj.vec = 16;
            da.f_down_proj.part[da.f_down_proj.n_parts++] = make_fpart(lw.down_proj, I.mlp_mid, I.h_b, B);

            if (!finish_fr(da.f_attn_conv_proj) || !finish_fr(da.f_qkv_proj) || !finish_fr(da.f_o_proj) ||
                !finish_fr(da.f_mlp_conv_proj) || !finish_fr(da.f_gate_up_proj) || !finish_fr(da.f_down_proj))
                return nullptr;
        }
        I.f_lm_head_args.vec = 16;
        I.f_lm_head_args.part[I.f_lm_head_args.n_parts++] = make_fpart(I.lm_head_mat, I.h_a + H, I.logits_dev, B - 1);
        if (!finish_fr(I.f_lm_head_args)) return nullptr;
        if (const char *e = fread_allow(16)) {
            err = std::string("DFlash2 fread_allow(16): ") + e;
            return nullptr;
        }
    } else {
        const auto add_lpart = [&](Impl::LinNode &node, const TiledMat &m, float *y, int n_vec) {
            const bool is4 = m.kind == LIN_I4T;
            node.need_s4 = node.need_s4 || is4;
            node.need_s8 = node.need_s8 || !is4;
            const WorkSplit sp = default_split(tile_count(m.rows), m.cols / I4T_GROUP_COLS);
            node.a.part[node.a.n_parts++] = lin_tiled_part(m.kind, m.dev, m.rows, m.cols, is4 ? I.planes_p4 : I.planes_p8,
                                                           is4 ? I.sx_p4 : I.sx_p8, y, n_vec, sp);
        };
        const auto finish_lin = [&](Impl::LinNode &node) -> bool {
            node.a.ahead = 1;
            node.a.multi = 0;
            node.a.stage_kb = 0;
            if (const char *e = lin_finish(node.a)) {
                err = std::string("DFlash2 lin_finish: ") + e;
                return false;
            }
            return true;
        };
        for (int l = 0; l < c.num_layers; ++l) {
            const LayerW &lw = I.layers[static_cast<size_t>(l)];
            Impl::DraftLayerArgs &da = I.draft_args[static_cast<size_t>(l)];
            add_lpart(da.attn_conv_proj, lw.attn_conv_proj, I.conv_proj, B);
            add_lpart(da.qkv_proj, lw.q_proj, I.q_buf, B);
            add_lpart(da.qkv_proj, lw.k_proj, I.k_buf, B);
            add_lpart(da.qkv_proj, lw.v_proj, I.v_buf, B);
            add_lpart(da.o_proj, lw.o_proj, I.h_b, B);
            add_lpart(da.mlp_conv_proj, lw.mlp_conv_proj, I.conv_proj, B);
            add_lpart(da.gate_up_proj, lw.gate_proj, I.mlp_gate, B);
            add_lpart(da.gate_up_proj, lw.up_proj, I.mlp_up, B);
            add_lpart(da.down_proj, lw.down_proj, I.h_b, B);

            if (!finish_lin(da.attn_conv_proj) || !finish_lin(da.qkv_proj) || !finish_lin(da.o_proj) ||
                !finish_lin(da.mlp_conv_proj) || !finish_lin(da.gate_up_proj) || !finish_lin(da.down_proj))
                return nullptr;
        }
        add_lpart(I.lm_head_node, I.lm_head_mat, I.logits_dev, B - 1);
        if (!finish_lin(I.lm_head_node)) return nullptr;
    }
    argmax_split(I.vocab, I.argmax_blocks, I.argmax_chunk);
    if (const char *e = fread_allow(32)) {
        err = std::string("DFlash2 fread_allow(32): ") + e;
        return nullptr;
    }
    if (const char *e = df->reset()) {
        err = e;
        return nullptr;
    }
    return df;
}

const char *DFlash2::reset() {
    Impl &I = *impl_;
    for (int l = 0; l < I.cfg.num_layers; ++l) {
        if (!q4g_dev_zero(I.kv_k[static_cast<size_t>(l)], I.layer_kv_elems * sizeof(uint16_t)) ||
            !q4g_dev_zero(I.kv_v[static_cast<size_t>(l)], I.layer_kv_elems * sizeof(uint16_t)))
            return "dflash2: reset zeroing KV cache failed";
    }
    I.rows = 0;
    return nullptr;
}

const char *DFlash2::truncate(int64_t t) {
    Impl &I = *impl_;
    if (t == 0) return reset();
    if (t == I.rows) return nullptr;
    // If rewinding within the currently live ring window [max(0, rows - W), rows], rows [max(0, t - W), t) are
    // still intact in the ring iff (t - W) >= (rows - W) (which never holds when t < rows and rows > W); when
    // rows <= sliding_window, all rows [0, t) are still untouched in slots [0, t)!
    if (t > 0 && t < I.rows && I.rows <= I.cfg.sliding_window) {
        I.rows = t;
        return nullptr;
    }
    I.rows = -1;
    return nullptr;
}

const char *DFlash2::append_context(const float *aux_dev, int n) {
    Impl &I = *impl_;
    if (aux_dev == nullptr || n < 1) return "dflash2: append_context needs aux_dev and n >= 1";
    if (I.rows < 0) return "dflash2: out of step (reset or restore first)";
    const DFlash2Config &c = I.cfg;
    const int H = c.hidden_size, num_taps = static_cast<int>(c.target_layer_ids.size());
    const float eps = static_cast<float>(c.rms_norm_eps);

    const int skip = n > c.sliding_window ? (n - c.sliding_window) : 0;
    I.rows += skip;
    int done = skip;
    while (done < n) {
        const int chunk = std::min(n - done, kCtxChunk);
        const float *aux_slice = aux_dev + static_cast<size_t>(done) * static_cast<size_t>(num_taps) * H;

        // 1. Project [chunk, num_taps * H] -> [chunk, H] and plain RMSNorm(hidden_norm).
        q4g_fread_args fc_a = {};
        fc_a.vec = chunk <= 16 ? 16 : 32;
        fc_a.part[fc_a.n_parts++] = make_fpart(I.fc, aux_slice, I.ctx_proj, chunk);
        if (const char *e = fread_finish(fc_a)) return e;
        if (const char *e = launch_fread(fc_a)) return e;
        {
            q4g_dflash2_rmsnorm_args rn = {I.ctx_proj, nullptr, I.hidden_norm, I.ctx_h, nullptr, H, chunk, eps};
            if (const char *e = launch_dflash2_rmsnorm(rn)) return e;
        }

        // 2. Per-layer k_proj + v_proj + k_norm + NeoX RoPE -> ring buffer at [rows .. rows + chunk).
        for (int l = 0; l < c.num_layers; ++l) {
            const LayerW &lw = I.layers[static_cast<size_t>(l)];
            q4g_fread_args kv_a = {};
            kv_a.vec = chunk <= 16 ? 16 : 32;
            kv_a.part[kv_a.n_parts++] = make_fpart(lw.k_proj, I.ctx_h, I.ctx_k, chunk);
            kv_a.part[kv_a.n_parts++] = make_fpart(lw.v_proj, I.ctx_h, I.ctx_v, chunk);
            if (const char *e = fread_finish(kv_a)) return e;
            if (const char *e = launch_fread(kv_a)) return e;
            q4g_dflash2_qk_norm_rope_kv_args qk = {nullptr, I.ctx_k, I.ctx_v, nullptr, lw.k_norm, I.inv_freq,
                                                   I.kv_k[static_cast<size_t>(l)], I.kv_v[static_cast<size_t>(l)],
                                                   nullptr, I.rows, chunk, 0, c.num_kv_heads, c.head_dim,
                                                   c.sliding_window, eps};
            if (const char *e = launch_dflash2_qk_norm_rope_kv(qk)) return e;
        }
        I.rows += chunk;
        done += chunk;
    }
    if (!q4g_stream_wait()) return "dflash2: append_context stream wait failed";
    return nullptr;
}

const char *DFlash2::draft(int32_t anchor, int k, int32_t *drafts) {
    Impl &I = *impl_;
    const int max_k = I.cfg.block_size - 1;
    if (drafts == nullptr || k < 1 || k > max_k) return "dflash2: draft needs 1 .. block_size - 1 and output buffer";
    if (I.rows < 0) return "dflash2: out of step";
    if (anchor < 0 || anchor >= I.vocab) return "dflash2: anchor token out of range";

    // Read anchor embedding row into embed_pinned[0] (slots 1..B-1 already hold mask_embed).
    const int64_t row = static_cast<int64_t>(anchor);
    std::string err;
    if (!I.main->embed().read_rows(&row, 1, I.embed_pinned, err)) return "dflash2: anchor embedding read failed";
    I.state_pinned[0] = I.rows;
    I.state_pinned[1] = I.rows;

    if (I.opt.graph && !I.draft_graph_tried) {
        I.draft_graph_tried = true;
        if (q4g_graph_begin()) {
            const char *e = I.launch_draft_body();
            q4g_graph *g = q4g_graph_end();
            if (e != nullptr || g == nullptr) {
                if (g != nullptr) q4g_graph_free(g);
                return e != nullptr ? e : "dflash2: graph capture failed";
            }
            I.draft_graph = g;
        }
    }
    if (I.draft_graph != nullptr) {
        if (!q4g_graph_run(I.draft_graph)) return "dflash2: graph run failed";
    } else {
        if (const char *e = I.launch_draft_body()) return e;
    }
    if (I.prof_marks != nullptr) {
        std::vector<float> ms(I.prof_cat.size(), 0.f);
        if (!q4g_marks_read(I.prof_marks, ms.data())) return "dflash2: profile marks read failed";
        double cat[6] = {};
        double total = 0.0;
        for (size_t i = 0; i < I.prof_cat.size(); ++i) {
            const int c = I.prof_cat[i];
            if (c >= 0 && c < 6) cat[c] += static_cast<double>(ms[i]);
            total += static_cast<double>(ms[i]);
        }
        std::fprintf(stderr,
                     "[dflash2-profile] rows=%lld total=%.3f ms (embed_h2d=%.3f layers_lin=%.3f layers_gqa=%.3f "
                     "layers_small=%.3f lm_head=%.3f argmax_d2h=%.3f)\n",
                     static_cast<long long>(I.rows), total, cat[0], cat[1], cat[2], cat[3], cat[4], cat[5]);
    } else {
        if (!q4g_stream_wait()) return "dflash2: draft wait failed";
    }
    for (int i = 0; i < k; ++i) drafts[i] = I.argmax_pinned[i];
    return nullptr;
}

// ---- DFlash2 snapshots (ring-aware) ------------------------------------------------------------------------------

size_t DFlash2::cache_rows_bytes(int64_t from, int64_t to) const {
    if (from < 0 || to <= from) return 0;
    return static_cast<size_t>(to - from) * row_bytes();
}

const char *DFlash2::save_cache_rows(int64_t from, int64_t to, uint8_t *out) const {
    const Impl &I = *impl_;
    if (I.rows < 0 || from < 0 || to < from || to > I.rows) return "dflash2: save_cache_rows range invalid";
    const int64_t live_from = std::max<int64_t>(0, I.rows - I.cfg.sliding_window);
    if (from < live_from) return "dflash2: requested cache rows were evicted from sliding window";
    const int64_t count = to - from;
    if (count == 0) return nullptr;
    if (out == nullptr) return "dflash2: save_cache_rows null buffer";

    const int W = I.cfg.sliding_window;
    const size_t kv_row_bytes = static_cast<size_t>(I.cfg.num_kv_heads) * static_cast<size_t>(I.cfg.head_dim) * sizeof(uint16_t);
    const int start_slot = static_cast<int>(from % static_cast<int64_t>(W));
    const int first_n = static_cast<int>(std::min<int64_t>(count, W - start_slot));
    const int second_n = static_cast<int>(count) - first_n;

    uint8_t *dst = out;
    for (int l = 0; l < I.cfg.num_layers; ++l) {
        const uint16_t *kbase = I.kv_k[static_cast<size_t>(l)];
        const uint16_t *vbase = I.kv_v[static_cast<size_t>(l)];
        const size_t b1 = static_cast<size_t>(first_n) * kv_row_bytes;
        const size_t b2 = static_cast<size_t>(second_n) * kv_row_bytes;
        const size_t off1 = static_cast<size_t>(start_slot) * kv_row_bytes;
        if (!q4g_dev_download(dst, reinterpret_cast<const uint8_t *>(kbase) + off1, b1)) return "dflash2: download K failed";
        dst += b1;
        if (b2 > 0) {
            if (!q4g_dev_download(dst, reinterpret_cast<const uint8_t *>(kbase), b2)) return "dflash2: download K wrap failed";
            dst += b2;
        }
        if (!q4g_dev_download(dst, reinterpret_cast<const uint8_t *>(vbase) + off1, b1)) return "dflash2: download V failed";
        dst += b1;
        if (b2 > 0) {
            if (!q4g_dev_download(dst, reinterpret_cast<const uint8_t *>(vbase), b2)) return "dflash2: download V wrap failed";
            dst += b2;
        }
    }
    return nullptr;
}

const char *DFlash2::load_cache_rows(int64_t from, int64_t to, const uint8_t *in) {
    return load_cache_rows_slice(from, to, from, to, in);
}

const char *DFlash2::load_cache_rows_slice(int64_t block_from, int64_t block_to, int64_t use_from, int64_t use_to, const uint8_t *in) {
    Impl &I = *impl_;
    if (block_from < 0 || block_to < block_from || use_from < block_from || use_to < use_from || use_to > block_to)
        return "dflash2: load_cache_rows_slice range invalid";
    const int64_t count = use_to - use_from;
    if (count == 0) return nullptr;
    if (in == nullptr || count > I.cfg.sliding_window) return "dflash2: load_cache_rows bad input or exceeds window";

    const int W = I.cfg.sliding_window;
    const int64_t total_rows = block_to - block_from;
    const int64_t off_rows = use_from - block_from;
    const size_t kv_row_bytes = static_cast<size_t>(I.cfg.num_kv_heads) * static_cast<size_t>(I.cfg.head_dim) * sizeof(uint16_t);
    const size_t layer_stride = static_cast<size_t>(total_rows) * kv_row_bytes;
    const int start_slot = static_cast<int>(use_from % static_cast<int64_t>(W));
    const int first_n = static_cast<int>(std::min<int64_t>(count, W - start_slot));
    const int second_n = static_cast<int>(count) - first_n;
    const size_t b1 = static_cast<size_t>(first_n) * kv_row_bytes;
    const size_t b2 = static_cast<size_t>(second_n) * kv_row_bytes;
    const size_t off1 = static_cast<size_t>(start_slot) * kv_row_bytes;
    const size_t row_off = static_cast<size_t>(off_rows) * kv_row_bytes;

    for (int l = 0; l < I.cfg.num_layers; ++l) {
        uint16_t *kbase = I.kv_k[static_cast<size_t>(l)];
        uint16_t *vbase = I.kv_v[static_cast<size_t>(l)];
        const uint8_t *ksrc = in + static_cast<size_t>(2 * l) * layer_stride + row_off;
        const uint8_t *vsrc = in + static_cast<size_t>(2 * l + 1) * layer_stride + row_off;
        if (!q4g_dev_upload(reinterpret_cast<uint8_t *>(kbase) + off1, ksrc, b1)) return "dflash2: upload K failed";
        if (b2 > 0 && !q4g_dev_upload(reinterpret_cast<uint8_t *>(kbase), ksrc + b1, b2)) return "dflash2: upload K wrap failed";
        if (!q4g_dev_upload(reinterpret_cast<uint8_t *>(vbase) + off1, vsrc, b1)) return "dflash2: upload V failed";
        if (b2 > 0 && !q4g_dev_upload(reinterpret_cast<uint8_t *>(vbase), vsrc + b1, b2)) return "dflash2: upload V wrap failed";
    }
    return nullptr;
}

size_t DFlash2::light_bytes(bool with_cache_rows) const {
    const Impl &I = *impl_;
    if (I.rows < 0) return 0;
    if (!with_cache_rows) return sizeof(int64_t);
    const int64_t live_from = std::max<int64_t>(0, I.rows - I.cfg.sliding_window);
    return sizeof(int64_t) + cache_rows_bytes(live_from, I.rows);
}

const char *DFlash2::save_light(std::vector<uint8_t> &out, bool with_cache_rows) const {
    const Impl &I = *impl_;
    if (I.rows < 0) return "dflash2: out of step";
    const size_t total = light_bytes(with_cache_rows);
    out.resize(total);
    std::memcpy(out.data(), &I.rows, sizeof(int64_t));
    if (with_cache_rows && total > sizeof(int64_t)) {
        const int64_t live_from = std::max<int64_t>(0, I.rows - I.cfg.sliding_window);
        if (const char *e = save_cache_rows(live_from, I.rows, out.data() + sizeof(int64_t))) return e;
    }
    return nullptr;
}

const char *DFlash2::load_light(const uint8_t *in, size_t n, bool with_cache_rows) {
    Impl &I = *impl_;
    if (in == nullptr || n < sizeof(int64_t)) {
        I.rows = -1;
        return "dflash2: light snapshot truncated";
    }
    int64_t r = -1;
    std::memcpy(&r, in, sizeof(int64_t));
    if (r < 0) {
        I.rows = -1;
        return "dflash2: negative row count in light snapshot";
    }
    const int64_t live_from = std::max<int64_t>(0, r - I.cfg.sliding_window);
    const size_t want = sizeof(int64_t) + (with_cache_rows ? cache_rows_bytes(live_from, r) : 0);
    if (n != want) {
        I.rows = -1;
        return "dflash2: light snapshot size mismatch";
    }
    if (with_cache_rows && want > sizeof(int64_t)) {
        if (const char *e = load_cache_rows(live_from, r, in + sizeof(int64_t))) {
            I.rows = -1;
            return e;
        }
    }
    I.rows = r;
    return nullptr;
}

// ---- DFlash2Source -----------------------------------------------------------------------------------------------

const char *DFlash2Source::append(const int32_t *tokens, int n) {
    if (n > 0 && tokens != nullptr) anchor_ = tokens[n - 1];
    text_ += n;
    return nullptr;
}

bool DFlash2Source::available() const {
    return df_ != nullptr && df_->rows() >= 1 && df_->rows() == text_ - 1 && anchor_ >= 0;
}

void DFlash2Source::propose(int max, Drafts &out) {
    out.n = 0;
    out.key = -1;
    const int k = std::min(std::min(max, max_), df_ != nullptr ? (df_->block_size() - 1) : MAX_DRAFTS);
    if (k < 1) return;
    if (!available()) {
        ++failures_;
        return;
    }
    if (const char *e = df_->draft(anchor_, k, out.token)) {
        ++failures_;
        error_ = e;
        return;
    }
    out.n = k;
    for (int i = 0; i < k; ++i) out.q[i] = -1.0f;
    ++proposals_;
    ++passes_;
}

void DFlash2Source::plan(int max, DraftPlan &out) {
    out = DraftPlan();
    const int lim = df_ != nullptr ? (df_->block_size() - 1) : MAX_DRAFTS;
    out.max = std::max(0, std::min(std::min(max, max_), lim));
    if (!available() || out.max < 1) return;
    // One parallel pass produces all k drafts: draft 0 pays pass_ms_, drafts 1..k-1 are free.
    out.cost_ms[0] = std::max(pass_ms_, 0.0);
    for (int i = 1; i < out.max; ++i) out.cost_ms[i] = 0.0;
}

// ---- DFlash2KnownRows & DFlash2Part ------------------------------------------------------------------------------

void DFlash2KnownRows::set(const int32_t *tokens, int64_t n_tokens, int64_t rows) {
    if (tokens == nullptr || n_tokens < 0 || rows < 0) {
        clear();
        return;
    }
    const int64_t keep = std::min(n_tokens, rows);
    tokens_.assign(tokens, tokens + keep);
    rows_ = keep;
}

void DFlash2KnownRows::valid_range(const int32_t *tokens, int64_t n, int window, int64_t &lo, int64_t &hi) const {
    lo = 0;
    hi = 0;
    if (tokens == nullptr || n <= 0 || rows_ <= 0 || window <= 0) return;
    const int64_t live_lo = std::max<int64_t>(0, rows_ - window);
    int64_t lcp = 0;
    const int64_t lim = std::min<int64_t>(n, static_cast<int64_t>(tokens_.size()));
    while (lcp < lim && tokens_[static_cast<size_t>(lcp)] == tokens[lcp]) ++lcp;
    if (lcp <= live_lo) return;
    lo = live_lo;
    hi = lcp;
}

namespace {
struct DfLightHead {
    uint64_t magic;
    int64_t t;
    int64_t rows;
    uint32_t whole;
    uint32_t pad;
    uint64_t state_bytes;
};
struct DfRowsHead {
    uint64_t magic;
    int64_t dfrom;
    int64_t dto;
    uint64_t bytes;
};
}  // namespace

bool DFlash2Part::can_save(const DFlash2 &df, int64_t t) { return t >= 0 && df.rows() == t; }

size_t DFlash2Part::light_bytes(const DFlash2 &df, bool whole) {
    return sizeof(DfLightHead) + df.light_bytes(whole) + kTailBytes;
}

const char *DFlash2Part::save_light(const DFlash2 &df, int64_t t, bool whole, std::vector<uint8_t> &out) {
    if (!can_save(df, t)) return "dflash2: out of step";
    std::vector<uint8_t> state;
    if (const char *e = df.save_light(state, whole)) return e;
    DfLightHead h = {kLight, t, df.rows(), whole ? 1u : 0u, 0u, static_cast<uint64_t>(state.size())};
    const size_t before = out.size();
    put_pod(out, h);
    out.insert(out.end(), state.begin(), state.end());
    const uint64_t part_bytes = static_cast<uint64_t>(out.size() - before);
    put_pod(out, part_bytes);
    put_pod(out, kTail);
    return nullptr;
}

int64_t DFlash2Part::rows_from(const DFlash2 &df, int64_t from) {
    const int64_t r = df.rows();
    if (r <= 0) return 0;
    const int64_t live_lo = std::max<int64_t>(0, r - df.sliding_window());
    return std::min(r, std::max(from, live_lo));
}

size_t DFlash2Part::rows_bytes(const DFlash2 &df, int64_t from) {
    const int64_t r = df.rows();
    if (r < 0) return 0;
    const int64_t dfrom = rows_from(df, from);
    return sizeof(DfRowsHead) + df.cache_rows_bytes(dfrom, r);
}

const char *DFlash2Part::save_rows(const DFlash2 &df, int64_t from, uint8_t *out) {
    const int64_t r = df.rows();
    if (r < 0 || out == nullptr) return "dflash2: cannot save rows";
    const int64_t dfrom = rows_from(df, from);
    const size_t bytes = df.cache_rows_bytes(dfrom, r);
    DfRowsHead h = {kRows, dfrom, r, static_cast<uint64_t>(bytes)};
    std::memcpy(out, &h, sizeof h);
    if (bytes > 0)
        if (const char *e = df.save_cache_rows(dfrom, r, out + sizeof h)) return e;
    return nullptr;
}

void DFlash2Part::split(const uint8_t *p, size_t n, size_t &main_n, const uint8_t *&part, size_t &part_n) {
    main_n = n;
    part = nullptr;
    part_n = 0;
    if (p == nullptr || n < kTailBytes + sizeof(DfLightHead)) return;
    uint64_t tail[2];
    std::memcpy(tail, p + n - kTailBytes, sizeof tail);
    if (tail[1] != kTail || tail[0] < sizeof(DfLightHead) || tail[0] > n - kTailBytes) return;
    const uint8_t *q = p + n - kTailBytes - tail[0];
    uint64_t magic = 0;
    std::memcpy(&magic, q, sizeof magic);
    if (magic != kLight) return;
    main_n = n - kTailBytes - static_cast<size_t>(tail[0]);
    part = q;
    part_n = static_cast<size_t>(tail[0]);
}

bool DFlash2Part::restore(DFlash2 &df, const int32_t *tokens, int64_t t, const uint8_t *light, size_t light_n,
                          const std::vector<Block> &rows, DFlash2KnownRows &known, std::string &why) {
    const int W = df.sliding_window();
    const int64_t need_lo = std::max<int64_t>(0, t - W);
    int64_t have_lo = 0, have_hi = 0;
    known.valid_range(tokens, t, W, have_lo, have_hi);

    // Collect intervals covered in the ring after uploading row blocks.
    std::vector<std::pair<int64_t, int64_t>> intervals;
    if (have_hi > have_lo) intervals.emplace_back(have_lo, have_hi);

    bool rows_ok = true;
    for (const Block &b : rows) {
        if (b.p == nullptr || b.n < sizeof(DfRowsHead)) {
            rows_ok = false;
            why = "dflash2 rows part truncated";
            continue;
        }
        DfRowsHead h;
        std::memcpy(&h, b.p, sizeof h);
        if (h.magic != kRows || h.dfrom < 0 || h.dto < h.dfrom || h.dto > t ||
            sizeof(DfRowsHead) + static_cast<size_t>(h.bytes) != b.n) {
            rows_ok = false;
            why = "dflash2 rows part corrupt";
            continue;
        }
        // Only upload the portion falling inside the live window [need_lo, t).
        const int64_t u_lo = std::max(h.dfrom, need_lo);
        const int64_t u_hi = h.dto;
        if (u_hi > u_lo) {
            if (static_cast<size_t>(h.dto - h.dfrom) * df.row_bytes() != static_cast<size_t>(h.bytes)) {
                rows_ok = false;
                why = "dflash2 rows part byte mismatch";
                continue;
            }
            if (const char *e = df.load_cache_rows_slice(h.dfrom, h.dto, u_lo, u_hi, b.p + sizeof h)) {
                rows_ok = false;
                why = e;
                continue;
            }
            intervals.emplace_back(u_lo, u_hi);
        }
    }

    if (light == nullptr || light_n < sizeof(DfLightHead)) {
        known.clear();
        why = "no dflash2 light part";
        return false;
    }
    DfLightHead lh;
    std::memcpy(&lh, light, sizeof lh);
    if (lh.magic != kLight || lh.t != t || lh.rows != t ||
        sizeof(DfLightHead) + static_cast<size_t>(lh.state_bytes) != light_n) {
        known.clear();
        why = "dflash2 light part mismatch";
        return false;
    }

    const bool whole = lh.whole != 0;
    if (!whole) {
        if (!rows_ok) {
            known.clear();
            return false;
        }
        // Verify intervals fully cover [need_lo, t).
        std::sort(intervals.begin(), intervals.end());
        int64_t cover = need_lo;
        for (const auto &iv : intervals) {
            if (iv.second <= cover) continue;
            if (iv.first > cover) break;
            cover = iv.second;
        }
        if (cover < t) {
            known.clear();
            why = "dflash2 missing live KV window rows";
            return false;
        }
    }
    if (const char *e = df.load_light(light + sizeof lh, static_cast<size_t>(lh.state_bytes), whole)) {
        known.clear();
        why = e;
        return false;
    }
    known.set(tokens, t, t);
    return true;
}

}  // namespace q4g
