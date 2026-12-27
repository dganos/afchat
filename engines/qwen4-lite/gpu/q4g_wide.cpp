// q4g_wide.cpp: the twins of the wide nodes (q4g_wide_nodes.h) and the wide prompt step (q4g_wide.h).
#include "q4g_wide.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "q4g_dflash2_nodes.h"
#include "q4g_math.h"
#include "q4g_rt.h"
#include "q4g_tiles.h"
#include "q4g_twin.h"

namespace q4g {

// ---- the twins of the wide nodes ---------------------------------------------------------------------------------

void twin_linear_wide(const q4g_lin_args &a) {
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_lin_part &p = a.part[k];
        q4g_lin_args one = {};
        one.n_parts = 1;
        if (p.kind == LIN_F16 || p.list != nullptr) {
            one.part[0] = p;
            twin_linear(one);
            continue;
        }
        // A tiled part without a list: blocks of MAX_VEC vectors, as the passes of the kernel.
        for (int first = 0; first < p.n_vec; first += MAX_VEC) {
            q4g_lin_part q = p;
            q.in = static_cast<const uint32_t *>(p.in) + static_cast<size_t>(first) * p.cols;
            q.sx = p.sx + first;
            q.y = p.y + static_cast<size_t>(first) * p.rows;
            q.n_vec = std::min(MAX_VEC, p.n_vec - first);
            one.part[0] = q;
            twin_linear(one);
        }
    }
}

// The matrix node computes for every (row, vector) the arithmetic of lin_tc4 / lin_tc8 / lin_f16 with the part's
// segs (q4g_gemm.cuh): its twin is twin_linear on the same matrices and vectors, in pieces of at most MAX_VEC.
void twin_gemm(const q4g_gemm_args &a) {
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_gemm_part &g = a.part[k];
        q4g_lin_part p = {};
        p.kind = g.kind;
        p.rows = g.rows;
        p.cols = g.cols;
        p.w = g.w;
        p.w_stride = g.w_stride;
        p.in = g.in;
        p.sx = g.sx;
        p.y = g.y;
        p.segs = g.segs;
        p.tiles_per_block = 1;
        q4g_lin_args one = {};
        one.n_parts = 1;
        if (g.kind == LIN_F16) {
            p.n_vec = g.n_vec;
            one.part[0] = p;
            twin_linear(one);
            continue;
        }
        if (g.list == nullptr) {
            for (int first = 0; first < g.n_vec; first += MAX_VEC) {
                q4g_lin_part q = p;
                q.in = static_cast<const uint32_t *>(g.in) + static_cast<size_t>(first) * g.cols;
                q.sx = g.sx + first;
                q.y = g.y + static_cast<size_t>(first) * g.rows;
                q.n_vec = std::min(MAX_VEC, g.n_vec - first);
                one.part[0] = q;
                twin_linear(one);
            }
            continue;
        }
        // The entries of the list in pieces of MAX_VEC vectors: a list of q4g_nodes.h.
        std::vector<int32_t> list(1, 0);
        for (int e = 0; e < g.list[0]; ++e) {
            const int32_t *entry = g.list + 1 + static_cast<size_t>(e) * GEMM_ENTRY_INTS;
            for (int first = 0; first < entry[1]; first += MAX_VEC) {
                const int count = std::min(MAX_VEC, entry[1] - first);
                list.push_back(entry[0]);
                list.push_back(count);
                for (int m = 0; m < MAX_VEC; ++m) list.push_back(m < count ? entry[2 + first + m] : 0);
                ++list[0];
            }
        }
        p.list = list.data();
        p.in_shift = g.in_shift;
        one.part[0] = p;
        twin_linear(one);
    }
}

void twin_group(const q4g_group_args &a) {
    const int n_vec = a.n_pos * TOP_K;
    std::vector<int> count(static_cast<size_t>(a.experts), 0);
    for (int v = 0; v < n_vec; ++v)
        if (a.sel[v] >= 0 && a.sel[v] < a.experts) ++count[static_cast<size_t>(a.sel[v])];
    const int ev = a.gemm == 2 ? FREAD_ENTRY_VEC : a.gemm != 0 ? GEMM_ENTRY_VEC : MAX_VEC;
    const int ei = a.gemm == 2 ? FREAD_ENTRY_INTS : a.gemm != 0 ? GEMM_ENTRY_INTS : LIST_ENTRY_INTS;
    int total = 0;
    for (int e = 0; e < a.experts; ++e) {
        const int c = count[static_cast<size_t>(e)];
        int k = 0;
        for (int v = 0; v < n_vec && c > 0; ++v) {
            if (a.sel[v] != e) continue;
            int32_t *entry = a.list + 1 + static_cast<size_t>(total + k / ev) * ei;
            const int slot = k % ev;
            if (slot == 0) {
                entry[0] = e;
                entry[1] = std::min(ev, c - k);
            }
            entry[2 + slot] = v;
            ++k;
        }
        total += (c + ev - 1) / ev;
    }
    a.list[0] = total;
}

void twin_prep_d_wide(const q4g_prep_d_args &a) {
    for (int c = 0, first = 0; first < a.n_pos; ++c, first += MAX_VEC) {
        q4g_prep_d_args b = a;
        b.logits += static_cast<size_t>(first) * a.experts;
        b.probs += static_cast<size_t>(first) * a.experts;
        b.sel += first * TOP_K;
        b.weight += first * TOP_K;
        b.list += static_cast<size_t>(c) * LIST_INTS;
        b.sh_gate += static_cast<size_t>(first) * a.shared;
        b.sh_up += static_cast<size_t>(first) * a.shared;
        b.act += static_cast<size_t>(first) * a.shared;
        if (b.planes.s4 != nullptr) b.planes.s4 += static_cast<size_t>(first) * a.shared;
        if (b.planes.s8 != nullptr) b.planes.s8 += static_cast<size_t>(first) * a.shared;
        if (b.planes.sx != nullptr) b.planes.sx += first;
        b.n_pos = std::min(MAX_VEC, a.n_pos - first);
        twin_prep_d(b);
    }
}

void twin_delta_wide(const q4g_delta_args &a) {
    const q4g_delta_sizes &d = a.sizes;
    const size_t conv_dim = 2 * static_cast<size_t>(d.key_heads) * d.key_dim + static_cast<size_t>(d.value_heads) * d.value_dim;
    const size_t val_all = static_cast<size_t>(d.value_heads) * d.value_dim;
    std::vector<float> window;
    for (int first = 0; first < a.n_pos; first += MAX_VEC) {
        const int m = std::min(MAX_VEC, a.n_pos - first);
        // The window of the chunk in a copy: twin_delta's keep moves rows there, the kernel moves none.
        window.assign(a.rows + first * conv_dim, a.rows + (first + d.taps - 1 + m) * conv_dim);
        q4g_delta_args b = a;
        b.n_pos = m;
        b.z += first * val_all;
        b.a_raw += static_cast<size_t>(first) * d.value_heads;
        b.b_raw += static_cast<size_t>(first) * d.value_heads;
        b.gated += first * val_all;
        b.rows = window.data();
        twin_delta(b);
    }
}

// ---- the state node in three launches (q4g_delta_split.cuh) ----

namespace {

// The lane sum of q4g_lane_total over n terms (as lane_sum of q4g_nodes_twin.cpp).
template <typename Add>
float split_lane_sum(int n, Add add) {
    float s[32];
    for (int l = 0; l < 32; ++l) {
        s[l] = 0.f;
        for (int i = l; i < n; i += 32) s[l] = add(i, s[l]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = s[l] + s[l ^ o];
        std::memcpy(s, next, sizeof s);
    }
    return s[0];
}

bool split_writes(int n_pos, int c, int p) {
    const int last = (n_pos - 1) / MAX_VEC, n_last = n_pos - last * MAX_VEC;
    return c == last || (c == last - 1 && p >= n_last);
}

}  // namespace

void twin_delta_keys(const q4g_delta_split_args &s) {
    const q4g_delta_args &a = s.d;
    const q4g_delta_sizes &d = a.sizes;
    const int hv = d.value_heads, hk_all = d.key_heads, dk = d.key_dim, rep = hv / hk_all, taps = d.taps;
    const size_t key_all = static_cast<size_t>(hk_all) * dk, conv_dim = 2 * key_all + static_cast<size_t>(hv) * d.value_dim;
    const float divisor = sqrtf(static_cast<float>(dk));
    std::vector<float> q(static_cast<size_t>(MAX_VEC) * dk), k(q.size());
    for (int c = 0; c * MAX_VEC < a.n_pos; ++c) {
        const int first = c * MAX_VEC, n = std::min(MAX_VEC, a.n_pos - first);
        const float *rows = a.rows + first * conv_dim;
        for (int hk = 0; hk < hk_all; ++hk) {
            for (int p = 0; p < n; ++p)
                for (int r = 0; r < rep; ++r) {
                    const int h = hk * rep + r;
                    const size_t at = static_cast<size_t>(first + p) * hv + h;
                    const float rate = q4g_exp(a.a_log[h]);
                    const float value = q4g_exp(-(rate * q4g_softplus(a.a_raw[at] + a.dt_bias[h])));
                    s.decay_all[at] = value;
                    s.beta_all[at] = q4g_sigmoid(a.b_raw[at]);
                    if (split_writes(a.n_pos, c, p)) a.decay[p * hv + h] = value;
                }
            for (int p = 0; p < n; ++p) {
                float *qp = &q[static_cast<size_t>(p) * dk], *kp = &k[static_cast<size_t>(p) * dk];
                for (int i = 0; i < dk; ++i) {
                    const size_t qc = static_cast<size_t>(hk) * dk + i, kc = key_all + qc;
                    float sq = 0.f, sk = 0.f;
                    for (int t = 0; t < taps; ++t) {
                        sq = std::fmaf(a.conv_w[qc * taps + t], rows[(p + t) * conv_dim + qc], sq);
                        sk = std::fmaf(a.conv_w[kc * taps + t], rows[(p + t) * conv_dim + kc], sk);
                    }
                    qp[i] = q4g_silu(sq);
                    kp[i] = q4g_silu(sk);
                }
                const float rq = 1.f / sqrtf(split_lane_sum(dk, [qp](int i, float sum) { return std::fmaf(qp[i], qp[i], sum); }) + 1e-6f);
                const float rk = 1.f / sqrtf(split_lane_sum(dk, [kp](int i, float sum) { return std::fmaf(kp[i], kp[i], sum); }) + 1e-6f);
                for (int i = 0; i < dk; ++i) {
                    qp[i] = (qp[i] * rq) / divisor;
                    kp[i] = kp[i] * rk;
                }
                for (int r = 0; r < rep * d.value_dim; ++r) {   // v of the rep value heads of the key head
                    const size_t vc = 2 * key_all + static_cast<size_t>(hk) * rep * d.value_dim + r;
                    float sv = 0.f;
                    for (int t = 0; t < taps; ++t) sv = std::fmaf(a.conv_w[vc * taps + t], rows[(p + t) * conv_dim + vc], sv);
                    s.v_all[(first + p) * (conv_dim - 2 * key_all) + static_cast<size_t>(hk) * rep * d.value_dim + r] = q4g_silu(sv);
                }
                std::memcpy(s.qs + (first + p) * key_all + hk * dk, qp, dk * sizeof(float));
                std::memcpy(s.ks + (first + p) * key_all + hk * dk, kp, dk * sizeof(float));
                if (split_writes(a.n_pos, c, p)) std::memcpy(a.k + p * key_all + hk * dk, kp, dk * sizeof(float));
            }
            float *pair = s.pair + (static_cast<size_t>(c) * hk_all + hk) * (MAX_VEC * MAX_VEC);
            for (int i = 0; i < n; ++i)
                for (int p = 0; p < n; ++p) {
                    const float *left = &k[static_cast<size_t>(std::min(i, p)) * dk];
                    const float *right = i <= p ? &q[static_cast<size_t>(p) * dk] : &k[static_cast<size_t>(i) * dk];
                    pair[i * MAX_VEC + p] = split_lane_sum(dk, [left, right](int t, float sum) { return std::fmaf(left[t], right[t], sum); });
                }
        }
    }
}

void twin_delta_values(const q4g_delta_split_args &s) {
    const q4g_delta_args &a = s.d;
    const q4g_delta_sizes &d = a.sizes;
    const int hv = d.value_heads, hk_all = d.key_heads, dk = d.key_dim, dv = d.value_dim, rep = hv / hk_all;
    const size_t key_all = static_cast<size_t>(hk_all) * dk, val_all = static_cast<size_t>(hv) * dv;
    std::vector<float> st(static_cast<size_t>(dk));
    for (int h = 0; h < hv; ++h) {
        const int hk = h / rep;
        float *s_global = a.s + static_cast<size_t>(h) * dk * dv;
        for (int j = 0; j < dv; ++j) {   // a column: what one thread of the kernel computes
            for (int i = 0; i < dk; ++i) st[static_cast<size_t>(i)] = s_global[static_cast<size_t>(i) * dv + j];
            for (int c = 0; c * MAX_VEC < a.n_pos; ++c) {
                const int first = c * MAX_VEC, n = std::min(MAX_VEC, a.n_pos - first);
                const float *qs = s.qs + first * key_all + hk * dk, *ks = s.ks + first * key_all + hk * dk;
                const float *pair = s.pair + (static_cast<size_t>(c) * hk_all + hk) * (MAX_VEC * MAX_VEC);
                float v[MAX_VEC], decay[MAX_VEC], beta[MAX_VEC], delta[MAX_VEC], from_k[MAX_VEC], from_q[MAX_VEC], weight[MAX_VEC];
                for (int p = 0; p < n; ++p) {
                    decay[p] = s.decay_all[static_cast<size_t>(first + p) * hv + h];
                    beta[p] = s.beta_all[static_cast<size_t>(first + p) * hv + h];
                    v[p] = s.v_all[(first + p) * val_all + static_cast<size_t>(h) * dv + j];
                    from_k[p] = from_q[p] = weight[p] = delta[p] = 0.f;
                }
                for (int i = 0; i < dk; ++i)
                    for (int p = 0; p < n; ++p) {
                        from_k[p] = std::fmaf(st[static_cast<size_t>(i)], ks[p * key_all + i], from_k[p]);
                        from_q[p] = std::fmaf(st[static_cast<size_t>(i)], qs[p * key_all + i], from_q[p]);
                    }
                float all = 1.f;
                for (int p = 0; p < n; ++p) {
                    const float factor = decay[p];
                    all = p == 0 ? factor : all * factor;
                    float mem = all * from_k[p], o = all * from_q[p];
                    for (int i = 0; i < p; ++i) {
                        weight[i] = weight[i] * factor;
                        mem = std::fmaf(weight[i] * pair[p * MAX_VEC + i], delta[i], mem);
                        o = std::fmaf(weight[i] * pair[i * MAX_VEC + p], delta[i], o);
                    }
                    delta[p] = (v[p] - mem) * beta[p];
                    weight[p] = 1.f;
                    if (split_writes(a.n_pos, c, p)) a.delta[p * val_all + static_cast<size_t>(h) * dv + j] = delta[p];
                    s.o[(first + p) * val_all + static_cast<size_t>(h) * dv + j] = std::fmaf(pair[p * MAX_VEC + p], delta[p], o);
                }
                for (int i = 0; i < dk; ++i) {
                    float x = st[static_cast<size_t>(i)];
                    for (int p = 0; p < n; ++p) x = x * decay[p] + ks[p * key_all + i] * delta[p];
                    st[static_cast<size_t>(i)] = x;
                }
            }
            for (int i = 0; i < dk; ++i) s_global[static_cast<size_t>(i) * dv + j] = st[static_cast<size_t>(i)];
        }
    }
}

void twin_delta_gate(const q4g_delta_split_args &s) {
    const q4g_delta_args &a = s.d;
    const int hv = a.sizes.value_heads, dv = a.sizes.value_dim;
    const size_t val_all = static_cast<size_t>(hv) * dv;
    for (int pos = 0; pos < a.n_pos; ++pos)
        for (int h = 0; h < hv; ++h) {
            const float *o = s.o + pos * val_all + static_cast<size_t>(h) * dv;
            const float sum = split_lane_sum(dv, [o](int j, float t) { return std::fmaf(o[j], o[j], t); });
            const float scale = 1.f / sqrtf(sum / static_cast<float>(dv) + a.eps);
            for (int j = 0; j < dv; ++j) {
                const size_t at = pos * val_all + static_cast<size_t>(h) * dv + j;
                const float gate = a.gate_sigmoid != 0 ? q4g_sigmoid(a.z[at]) : q4g_silu(a.z[at]);
                a.gated[at] = (a.norm_w[j] * (o[j] * scale)) * gate;
            }
        }
}

void twin_copy(const q4g_copy_args &a) {
    for (long long i = 0; i < a.count; ++i) a.dst[i] = a.src[i];
}

// ---- the wide step -----------------------------------------------------------------------------------------------

namespace {

constexpr int kSlotShift = 3;   // a vector of a work list is TOP_K * position + slot
static_assert(TOP_K == 1 << kSlotShift, "the work list holds TOP_K * position + slot");

WorkSplit split_of(int rows, int cols) { return default_split(tile_count(rows), cols / I4T_GROUP_COLS); }

int env_int(const char *name, int fallback) {
    const char *text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char *end = nullptr;
    const long value = std::strtol(text, &end, 10);
    return *end == '\0' && value >= -1000000 && value <= 1000000 ? static_cast<int>(value) : fallback;
}

Node make_node(std::string name, std::function<const char *()> kernel, std::function<void()> twin) {
    Node node;
    node.name = std::move(name);
    node.kernel = std::move(kernel);
    node.twin = std::move(twin);
    node.launch = node.kernel;
    return node;
}

bool has_delta(const StepShape &s) {
    const q4g_delta_sizes &d = s.delta;
    return d.key_heads != 0 || d.value_heads != 0 || d.key_dim != 0 || d.value_dim != 0 || d.taps != 0;
}

bool has_attn(const StepShape &s) {
    const q4g_attn_sizes &z = s.attn;
    return z.heads != 0 || z.kv_heads != 0 || z.head_dim != 0 || z.rot_half != 0 || z.idx_heads != 0 || z.idx_dim != 0 ||
           z.ratio != 0 || z.budget != 0 || z.max_tokens != 0;
}

bool same_attn(const q4g_attn_sizes &a, const q4g_attn_sizes &b) {
    return a.heads == b.heads && a.kv_heads == b.kv_heads && a.head_dim == b.head_dim && a.rot_half == b.rot_half &&
           a.idx_heads == b.idx_heads && a.idx_dim == b.idx_dim && a.ratio == b.ratio && a.budget == b.budget &&
           a.max_tokens == b.max_tokens;
}

std::string chunk_name(const std::string &name, int c) { return name + ".c" + std::to_string(c); }

constexpr size_t kArenaAlign = 256;
size_t arena_align(size_t n) { return (n + kArenaAlign - 1) & ~(kArenaAlign - 1); }

// Phase-aliased device scratch layout for non-twins WideStep. Private buffers (`h`, `attn_count`, `attn_info`,
// `attn_rope`) stay outside the arena so an external arena can be shared across Model and Mtp while keeping
// Model's dev.h untouched during Mtp::append.
struct WideArenaLayout {
    size_t total = 0;
    // Persistent across phases (offset 0..phase_base):
    size_t inject = SIZE_MAX, x = SIZE_MAX;
    // Disjoint pending-write union (WRITE_Y vs WRITE_MOE):
    size_t y = SIZE_MAX;
    size_t out = SIZE_MAX, sh_out = SIZE_MAX, weight = SIZE_MAX, gate = SIZE_MAX;
    // Phase A (HC read):
    size_t normed = SIZE_MAX, down_raw = SIZE_MAX, inject_raw = SIZE_MAX, d = SIZE_MAX, u = SIZE_MAX;
    // Phase B (Gated DeltaNet):
    size_t delta_rows = SIZE_MAX, delta_z = SIZE_MAX, delta_a = SIZE_MAX, delta_b = SIZE_MAX, delta_gated = SIZE_MAX;
    size_t delta_qs = SIZE_MAX, delta_ks = SIZE_MAX, delta_pair = SIZE_MAX, delta_decay_all = SIZE_MAX, delta_beta_all = SIZE_MAX;
    size_t delta_o = SIZE_MAX, delta_v = SIZE_MAX;
    // Phase C (Sparse attention):
    size_t attn_qg = SIZE_MAX, attn_k = SIZE_MAX, attn_v = SIZE_MAX, attn_iqk = SIZE_MAX, attn_q = SIZE_MAX, attn_iq = SIZE_MAX;
    size_t attn_scores = SIZE_MAX, attn_groups = SIZE_MAX, attn_out = SIZE_MAX;
    // Phase D (MoE pre-write):
    size_t router = SIZE_MAX, sh_gate = SIZE_MAX, sh_up = SIZE_MAX, probs = SIZE_MAX, sel = SIZE_MAX;
    size_t chunk_list = SIZE_MAX, list = SIZE_MAX, sh_act = SIZE_MAX, gu = SIZE_MAX, act = SIZE_MAX;
    // Phase E (PLE n-gram):
    size_t ple_key = SIZE_MAX, ple_value = SIZE_MAX, ple_gated = SIZE_MAX;
};

WideArenaLayout compute_wide_arena(const StepShape &s, int n_pos) {
    WideArenaLayout L;
    const auto sz = [&](size_t elem, size_t per_pos, size_t on_top) -> size_t {
        return elem * (static_cast<size_t>(n_pos) * per_pos + on_top);
    };
    const auto place = [&](size_t &cursor, size_t bytes) -> size_t {
        if (bytes == 0) return SIZE_MAX;
        const size_t off = cursor;
        cursor += arena_align(bytes);
        return off;
    };
    size_t persist = 0;
    L.inject = place(persist, sz(sizeof(float), STREAMS, 0));
    L.x = place(persist, sz(sizeof(float), static_cast<size_t>(s.hidden), 0));
    // q4g_write_position(WRITE_MOE) writes y[p] while concurrent blocks read out[p']; keep y disjoint from out/sh_out/weight/gate.
    L.y = place(persist, sz(sizeof(float), static_cast<size_t>(s.hidden), 0));
    L.out = place(persist, sz(sizeof(float), static_cast<size_t>(TOP_K) * s.hidden, 0));
    L.sh_out = place(persist, sz(sizeof(float), static_cast<size_t>(s.hidden), 0));
    L.weight = place(persist, sz(sizeof(float), TOP_K, 0));
    L.gate = place(persist, sz(sizeof(float), 1, 0));
    const size_t phase_base = persist;

    // Phase A (HC read)
    size_t pa = phase_base;
    L.normed = place(pa, sz(sizeof(float), static_cast<size_t>(STREAMS) * s.hidden, 0));
    L.down_raw = place(pa, sz(sizeof(float), static_cast<size_t>(s.rank), 0));
    L.inject_raw = place(pa, sz(sizeof(float), STREAMS, 0));
    L.d = place(pa, sz(sizeof(float), static_cast<size_t>(s.rank), 0));
    L.u = place(pa, sz(sizeof(float), static_cast<size_t>(STREAMS) * s.hidden, 0));

    // Phase B (Gated DeltaNet)
    size_t pb = phase_base;
    const size_t cdim = static_cast<size_t>(wide_conv_dim(s));
    const size_t val_all = static_cast<size_t>(s.delta.value_heads) * s.delta.value_dim;
    const size_t key_all = static_cast<size_t>(s.delta.key_heads) * s.delta.key_dim;
    L.delta_rows = place(pb, sz(sizeof(float), cdim, static_cast<size_t>(s.delta.taps > 0 ? s.delta.taps - 1 : 0) * cdim));
    L.delta_z = place(pb, sz(sizeof(float), val_all, 0));
    L.delta_a = place(pb, sz(sizeof(float), static_cast<size_t>(s.delta.value_heads), 0));
    L.delta_b = place(pb, sz(sizeof(float), static_cast<size_t>(s.delta.value_heads), 0));
    L.delta_gated = place(pb, sz(sizeof(float), val_all, 0));
    L.delta_qs = place(pb, sz(sizeof(float), key_all, 0));
    L.delta_ks = place(pb, sz(sizeof(float), key_all, 0));
    L.delta_pair = place(pb, sz(sizeof(float), 0, static_cast<size_t>(wide_chunks(n_pos)) * s.delta.key_heads * MAX_VEC * MAX_VEC));
    L.delta_decay_all = place(pb, sz(sizeof(float), static_cast<size_t>(s.delta.value_heads), 0));
    L.delta_beta_all = place(pb, sz(sizeof(float), static_cast<size_t>(s.delta.value_heads), 0));
    L.delta_o = place(pb, sz(sizeof(float), val_all, 0));
    L.delta_v = place(pb, sz(sizeof(float), val_all, 0));

    // Phase C (Sparse attention)
    size_t pc = phase_base;
    const size_t q_dim = static_cast<size_t>(s.attn.heads) * s.attn.head_dim;
    const size_t kv_dim = static_cast<size_t>(s.attn.kv_heads) * s.attn.head_dim;
    L.attn_qg = place(pc, sz(sizeof(float), 2 * q_dim, 0));
    L.attn_k = place(pc, sz(sizeof(float), kv_dim, 0));
    L.attn_v = place(pc, sz(sizeof(float), kv_dim, 0));
    L.attn_iqk = place(pc, sz(sizeof(float), static_cast<size_t>(s.attn.idx_heads + 1) * s.attn.idx_dim, 0));
    L.attn_q = place(pc, sz(sizeof(float), q_dim, 0));
    L.attn_iq = place(pc, sz(sizeof(float), static_cast<size_t>(s.attn.idx_heads) * s.attn.idx_dim, 0));
    L.attn_scores = place(pc, sz(sizeof(float), 0, static_cast<size_t>(wide_chunks(n_pos)) * MAX_VEC * attn_max_groups(s.attn)));
    L.attn_groups = place(pc, sz(sizeof(int32_t), static_cast<size_t>(s.attn.budget), 0));
    L.attn_out = place(pc, sz(sizeof(float), q_dim, 0));

    // Phase D (MoE pre-write)
    size_t pd = phase_base;
    L.router = place(pd, sz(sizeof(float), static_cast<size_t>(s.experts), 0));
    L.sh_gate = place(pd, sz(sizeof(float), static_cast<size_t>(s.shared_width), 0));
    L.sh_up = place(pd, sz(sizeof(float), static_cast<size_t>(s.shared_width), 0));
    L.probs = place(pd, sz(sizeof(float), static_cast<size_t>(s.experts), 0));
    L.sel = place(pd, sz(sizeof(int32_t), TOP_K, 0));
    L.chunk_list = place(pd, sz(sizeof(int32_t), 0, static_cast<size_t>(wide_chunks(n_pos)) * LIST_INTS));
    L.list = place(pd, sz(sizeof(int32_t), 0, static_cast<size_t>(wide_step_list_ints(n_pos, s.experts))));
    L.sh_act = place(pd, sz(sizeof(float), static_cast<size_t>(s.shared_width), 0));
    L.gu = place(pd, sz(sizeof(float), static_cast<size_t>(TOP_K) * 2 * s.width, 0));
    L.act = place(pd, sz(sizeof(float), static_cast<size_t>(TOP_K) * s.width, 0));

    // Phase E (PLE n-gram)
    size_t pe = phase_base;
    L.ple_key = place(pe, sz(sizeof(float), s.ple_dim > 0 ? static_cast<size_t>(STREAMS) * s.hidden : 0, 0));
    L.ple_value = place(pe, sz(sizeof(float), s.ple_dim > 0 ? static_cast<size_t>(s.hidden) : 0, 0));
    L.ple_gated = place(pe, sz(sizeof(float), s.ple_dim > 0 ? static_cast<size_t>(STREAMS) * s.hidden : 0, 0));

    L.total = std::max(pa, std::max(pb, std::max(pc, std::max(pd, pe))));
    return L;
}

}  // namespace

size_t WideStep::shared_arena_bytes(const StepShape &shape, int n_pos) {
    if (n_pos < 1 || n_pos > WIDE_MAX_POS) return 0;
    return compute_wide_arena(shape, n_pos).total;
}

WideStep::WideStep(const StepShape &shape, int n_pos, SeqState *state, const WideStep *share, bool twins, int read_float_override,
                   void *ext_arena, size_t ext_arena_bytes)
    : dev{}, host{}, shape_(shape), n_pos_(n_pos), state_(state), twins_(twins) {
    if (n_pos < 1 || n_pos > WIDE_MAX_POS) error_ = "a wide step has 1..WIDE_MAX_POS positions";
    if (error_ == nullptr) error_ = check_shape(shape, MAX_VEC);
    if (error_ == nullptr && state == nullptr && (has_delta(shape) || has_attn(shape) || shape.ple_dim > 0))
        error_ = "a wide step needs the state of a sequence";
    if (error_ == nullptr && state != nullptr) {
        const q4g_delta_sizes &a = shape.delta, &b = state->shape().delta;
        if (state->error() != nullptr) error_ = state->error();
        else if (twins && !state->twins()) error_ = "a wide step with twins needs a sequence state with twins";
        else if (state->shape().delta_layers > 0 &&
                 (a.key_heads != b.key_heads || a.value_heads != b.value_heads || a.key_dim != b.key_dim || a.value_dim != b.value_dim ||
                  a.taps != b.taps))
            error_ = "the state of the sequence does not have the Gated DeltaNet sizes of the shape";
        else if (state->shape().attn_layers > 0 && !same_attn(shape.attn, state->shape().attn))
            error_ = "the state of the sequence does not have the sparse-attention sizes of the shape";
    }
    if (error_ == nullptr && share != nullptr) {
        if (share->error_ != nullptr || share->n_pos_ < n_pos || share->state_ != state || share->owns_ == false ||
            (twins && !share->twins_) || share->shape_.hidden != shape.hidden || share->shape_.experts != shape.experts ||
            share->shape_.width != shape.width || share->shape_.shared_width != shape.shared_width ||
            share->shape_.delta.value_heads != shape.delta.value_heads || !same_attn(share->shape_.attn, shape.attn) ||
            share->shape_.ple_dim != shape.ple_dim)
            error_ = "the shared step is not a working step of the same shape and state with as many positions";
    }
    if (error_ != nullptr) return;
    lin_ahead = env_int("Q4G_LIN_AHEAD", lin_ahead);
    attn_threads = env_int("Q4G_ATTN_THREADS", attn_threads);
    graph = env_int("Q4G_GRAPH", graph ? 1 : 0) != 0;
    f16_segs = env_int("Q4G_F16_SEGS", f16_segs);
    gemm = env_int("Q4G_WIDE_GEMM", gemm) != 0 ? 1 : 0;
    prep_d_wide = env_int("Q4G_WIDE_PREP_D", prep_d_wide) != 0 ? 1 : 0;
    gemm_vec_i8 = env_int("Q4G_WIDE_GEMM_VEC_I8", gemm_vec_i8) == GEMM_VEC_I8 ? GEMM_VEC_I8 : GEMM_VEC;
    gemm_tiles = std::max(1, std::min(4, env_int("Q4G_WIDE_GEMM_TILES", gemm_tiles)));
    delta_wide = std::max(0, std::min(2, env_int("Q4G_WIDE_DELTA", delta_wide)));
    delta_cols = env_int("Q4G_WIDE_DELTA_COLS", delta_cols) > 32 ? DELTA_SPLIT_MAX_COLS : 32;
    attend_wide = env_int("Q4G_WIDE_ATTEND", attend_wide) != 0 ? 1 : 0;
    const int sum_env = env_int("Q4G_WIDE_ATTEND_SUM", attend_sum);
    attend_sum = sum_env == 8 ? 8 : (sum_env == 4 || sum_env == 5) ? 4 : 0;
    attend_positions = std::max(1, std::min(MAX_VEC, env_int("Q4G_WIDE_ATTEND_POS", attend_positions)));
    scores_wide = env_int("Q4G_WIDE_SCORES", scores_wide) != 0 ? 1 : 0;
    if (read_float_override >= 0) {
        read_float = read_float_override != 0 ? 1 : 0;
    } else if (const char *path = std::getenv("Q4G_READ_PATH")) {
        if (std::strcmp(path, "int") == 0 || std::strcmp(path, "0") == 0) read_float = 0;
        else if (std::strcmp(path, "float") == 0 || std::strcmp(path, "1") == 0) read_float = 1;
    }
    fread_vec = env_int("Q4G_FREAD_VEC", fread_vec);
    fread_f16 = env_int("Q4G_FREAD_F16", fread_f16) != 0 ? 1 : 0;
    fread_split = env_int("Q4G_FREAD_SPLIT", fread_split) != 0 ? 1 : 0;
    for (int first = 0; first < n_pos; first += MAX_VEC) chunks_.push_back({first, std::min(MAX_VEC, n_pos - first)});
    const StepShape &s = shape_;
    owns_ = share == nullptr;
    const bool want_planes = share != nullptr ? share->planes_allocated_ : (read_float == 0);
    const bool form8_default =
        attend_wide != 0 && attend_sum == 8 && state_ != nullptr && attn_form8_available(shape_.attn, state_->shape().cache_format);
    const bool want_attn_part = share != nullptr ? share->attn_part_allocated_ : !form8_default;
    const bool use_arena = owns_ && !twins_;
    uint8_t *arena_base = nullptr;
    WideArenaLayout arena_layout;
    if (use_arena) {
        arena_layout = compute_wide_arena(s, n_pos);
        if (arena_layout.total > 0) {
            if (ext_arena != nullptr && ext_arena_bytes >= arena_layout.total) {
                arena_base = static_cast<uint8_t *>(ext_arena);
            } else {
                arena_base = static_cast<uint8_t *>(q4g_dev_alloc(arena_layout.total));
                if (arena_base == nullptr) {
                    error_ = "no device memory for the scratch arena of the wide step";
                    return;
                }
                owned_dev_.push_back(arena_base);
                owned_dev_bytes_ += arena_layout.total;
                if (!q4g_dev_zero(arena_base, arena_layout.total)) {
                    error_ = "zeroing the scratch arena of the wide step failed";
                    return;
                }
            }
        }
    }
    const auto alloc_priv = [&](void *&dst, const char *name, size_t bytes) -> bool {
        if (bytes == 0) return true;
        dst = q4g_dev_alloc(bytes);
        if (dst == nullptr) {
            error_ = "no device memory for the buffers of the wide step";
            return false;
        }
        owned_dev_.push_back(dst);
        owned_dev_bytes_ += bytes;
        if (!q4g_dev_zero(dst, bytes)) {
            error_ = "zeroing the buffers of the wide step failed";
            return false;
        }
        buffers_.push_back({name, bytes, dst, nullptr});
        return true;
    };
#define X(type, name, per_position, on_top)                                                                  \
    {                                                                                                        \
        const size_t bytes = sizeof(type) * (static_cast<size_t>(n_pos) * (per_position) + (on_top));        \
        if (bytes != 0 && share != nullptr) {                                                                \
            host.name = twins_ ? share->host.name : nullptr;                                                 \
            dev.name = share->dev.name;                                                                      \
            buffers_.push_back({#name, bytes, dev.name, host.name});                                         \
        } else if (bytes != 0) {                                                                             \
            if (twins_) {                                                                                    \
                host_memory_.emplace_back(new unsigned char[bytes]);                                         \
                host.name = reinterpret_cast<type *>(host_memory_.back().get());                             \
            }                                                                                                \
            dev.name = static_cast<type *>(q4g_dev_alloc(bytes));                                            \
            if (dev.name != nullptr) {                                                                       \
                owned_dev_.push_back(dev.name);                                                              \
                owned_dev_bytes_ += bytes;                                                                   \
            }                                                                                                \
            buffers_.push_back({#name, bytes, dev.name, host.name});                                         \
        }                                                                                                    \
    }
    if (use_arena) {
        void *p = nullptr;
#define PRIV(type, name, per_position, on_top)                                                               \
        {                                                                                                    \
            const size_t bytes = sizeof(type) * (static_cast<size_t>(n_pos) * (per_position) + (on_top));    \
            p = nullptr;                                                                                     \
            if (!alloc_priv(p, #name, bytes)) return;                                                        \
            dev.name = static_cast<type *>(p);                                                               \
        }
#define SLICE(type, name, per_position, on_top)                                                              \
        {                                                                                                    \
            const size_t bytes = sizeof(type) * (static_cast<size_t>(n_pos) * (per_position) + (on_top));    \
            if (bytes != 0) {                                                                                \
                dev.name = reinterpret_cast<type *>(arena_base + arena_layout.name);                         \
                buffers_.push_back({#name, bytes, dev.name, nullptr});                                       \
            }                                                                                                \
        }
        PRIV(float, h, q4g::STREAMS * s.hidden, 0)
        PRIV(uint32_t, attn_count, s.attn.heads > 0 ? s.attn.kv_heads : 0, 0)
        PRIV(int32_t, attn_info, 0, s.attn.heads > 0 || s.ple_dim > 0 ? 4 * q4g::wide_chunks(n_pos) : 0)
        PRIV(float, attn_rope, 0, s.attn.heads > 0 ? q4g::wide_chunks(n_pos) * q4g::wide_rope_floats(s) : 0)
        SLICE(float, normed, q4g::STREAMS * s.hidden, 0)
        SLICE(float, down_raw, s.rank, 0)
        SLICE(float, inject_raw, q4g::STREAMS, 0)
        SLICE(float, d, s.rank, 0)
        SLICE(float, inject, q4g::STREAMS, 0)
        SLICE(float, u, q4g::STREAMS * s.hidden, 0)
        SLICE(float, x, s.hidden, 0)
        SLICE(float, y, s.hidden, 0)
        SLICE(float, delta_rows, q4g::wide_conv_dim(s), (s.delta.taps > 0 ? s.delta.taps - 1 : 0) * q4g::wide_conv_dim(s))
        SLICE(float, delta_z, s.delta.value_heads * s.delta.value_dim, 0)
        SLICE(float, delta_a, s.delta.value_heads, 0)
        SLICE(float, delta_b, s.delta.value_heads, 0)
        SLICE(float, delta_gated, s.delta.value_heads * s.delta.value_dim, 0)
        SLICE(float, delta_qs, s.delta.key_heads * s.delta.key_dim, 0)
        SLICE(float, delta_ks, s.delta.key_heads * s.delta.key_dim, 0)
        SLICE(float, delta_pair, 0, q4g::wide_chunks(n_pos) * s.delta.key_heads * q4g::MAX_VEC * q4g::MAX_VEC)
        SLICE(float, delta_decay_all, s.delta.value_heads, 0)
        SLICE(float, delta_beta_all, s.delta.value_heads, 0)
        SLICE(float, delta_o, s.delta.value_heads * s.delta.value_dim, 0)
        SLICE(float, delta_v, s.delta.value_heads * s.delta.value_dim, 0)
        SLICE(float, router, s.experts, 0)
        SLICE(float, gate, 1, 0)
        SLICE(float, sh_gate, s.shared_width, 0)
        SLICE(float, sh_up, s.shared_width, 0)
        SLICE(float, probs, s.experts, 0)
        SLICE(int32_t, sel, q4g::TOP_K, 0)
        SLICE(float, weight, q4g::TOP_K, 0)
        SLICE(int32_t, chunk_list, 0, q4g::wide_chunks(n_pos) * q4g::LIST_INTS)
        SLICE(int32_t, list, 0, q4g::wide_step_list_ints(n_pos, s.experts))
        SLICE(float, sh_act, s.shared_width, 0)
        SLICE(float, gu, q4g::TOP_K * 2 * s.width, 0)
        SLICE(float, act, q4g::TOP_K * s.width, 0)
        SLICE(float, out, q4g::TOP_K * s.hidden, 0)
        SLICE(float, sh_out, s.hidden, 0)
        SLICE(float, attn_qg, 2 * s.attn.heads * s.attn.head_dim, 0)
        SLICE(float, attn_k, s.attn.kv_heads * s.attn.head_dim, 0)
        SLICE(float, attn_v, s.attn.kv_heads * s.attn.head_dim, 0)
        SLICE(float, attn_iqk, (s.attn.idx_heads + 1) * s.attn.idx_dim, 0)
        SLICE(float, attn_q, s.attn.heads * s.attn.head_dim, 0)
        SLICE(float, attn_iq, s.attn.idx_heads * s.attn.idx_dim, 0)
        SLICE(float, attn_scores, 0, q4g::wide_chunks(n_pos) * q4g::MAX_VEC * q4g::attn_max_groups(s.attn))
        SLICE(int32_t, attn_groups, s.attn.budget, 0)
        SLICE(float, attn_out, s.attn.heads * s.attn.head_dim, 0)
        SLICE(float, ple_key, s.ple_dim > 0 ? q4g::STREAMS * s.hidden : 0, 0)
        SLICE(float, ple_value, s.ple_dim > 0 ? s.hidden : 0, 0)
        SLICE(float, ple_gated, s.ple_dim > 0 ? q4g::STREAMS * s.hidden : 0, 0)
#undef PRIV
#undef SLICE
    } else {
        Q4G_WIDE_CORE_BUFFERS(X)
    }
    const size_t extra_start = buffers_.size();
    if (want_planes) {
        Q4G_WIDE_PLANE_BUFFERS(X)
        planes_allocated_ = true;
    }
    if (want_attn_part) {
        Q4G_WIDE_ATTN_PART_BUFFERS(X)
        attn_part_allocated_ = true;
    }
#undef X
    const uint32_t marker = kMarker;
    for (size_t i = use_arena ? extra_start : 0; i < buffers_.size(); ++i) {
        const Buffer &b = buffers_[i];
        if (!owns_) break;   // the buffers of `share`: filled and uploaded when it was made
        if (b.dev == nullptr) {
            error_ = "no device memory for the buffers of the wide step";
            return;
        }
        if (twins_) {
            for (size_t o = 0; o < b.bytes; o += sizeof marker) std::memcpy(static_cast<uint8_t *>(b.host) + o, &marker, sizeof marker);
        } else if (!q4g_dev_zero(b.dev, b.bytes)) {
            error_ = "zeroing the buffers of the wide step failed";
            return;
        }
    }
    if (owns_ && twins_) {
        if (host.attn_count != nullptr)
            std::memset(host.attn_count, 0, sizeof(uint32_t) * static_cast<size_t>(n_pos) * static_cast<size_t>(s.attn.kv_heads));
        if (!upload()) error_ = "the upload of the buffers failed";
    }
    if (error_ == nullptr && dev.attn_info != nullptr) {
        info_bytes_ = 4 * sizeof(int32_t) * chunks_.size();
        rope_bytes_ = dev.attn_rope != nullptr ? sizeof(float) * static_cast<size_t>(wide_rope_floats(s)) * chunks_.size() : 0;
        begin_pinned_ = q4g_host_alloc(info_bytes_ + rope_bytes_);
        if (begin_pinned_ == nullptr) error_ = "no pinned host memory for the positions of a block";
    }
}

const char *WideStep::ensure_planes() {
    if (planes_allocated_) return nullptr;
    if (!owns_) return "cannot allocate digit-plane buffers on a shared wide step";
    const StepShape &s = shape_;
    const int n_pos = n_pos_;
    const size_t start = buffers_.size();
    const uint32_t marker = kMarker;
#define X(type, name, per_position, on_top)                                                                  \
    {                                                                                                        \
        const size_t bytes = sizeof(type) * (static_cast<size_t>(n_pos) * (per_position) + (on_top));        \
        if (bytes != 0) {                                                                                    \
            if (twins_) {                                                                                    \
                host_memory_.emplace_back(new unsigned char[bytes]);                                         \
                host.name = reinterpret_cast<type *>(host_memory_.back().get());                             \
            }                                                                                                \
            dev.name = static_cast<type *>(q4g_dev_alloc(bytes));                                            \
            if (dev.name != nullptr) {                                                                       \
                owned_dev_.push_back(dev.name);                                                              \
                owned_dev_bytes_ += bytes;                                                                   \
            }                                                                                                \
            buffers_.push_back({#name, bytes, dev.name, host.name});                                         \
        }                                                                                                    \
    }
    Q4G_WIDE_PLANE_BUFFERS(X)
#undef X
    for (size_t i = start; i < buffers_.size(); ++i) {
        const Buffer &b = buffers_[i];
        if (b.dev == nullptr) return "no device memory for the digit-plane buffers of the wide step";
        if (twins_) {
            for (size_t o = 0; o < b.bytes; o += sizeof marker) std::memcpy(static_cast<uint8_t *>(b.host) + o, &marker, sizeof marker);
            if (!q4g_dev_upload(b.dev, b.host, b.bytes)) return "the upload of the digit-plane buffers failed";
        } else if (!q4g_dev_zero(b.dev, b.bytes)) {
            return "zeroing the digit-plane buffers of the wide step failed";
        }
    }
    planes_allocated_ = true;
    return nullptr;
}

const char *WideStep::ensure_attn_part() {
    if (attn_part_allocated_) return nullptr;
    if (!owns_) return "cannot allocate attn_part on a shared wide step";
    const StepShape &s = shape_;
    const int n_pos = n_pos_;
    const size_t start = buffers_.size();
    const uint32_t marker = kMarker;
#define X(type, name, per_position, on_top)                                                                  \
    {                                                                                                        \
        const size_t bytes = sizeof(type) * (static_cast<size_t>(n_pos) * (per_position) + (on_top));        \
        if (bytes != 0) {                                                                                    \
            if (twins_) {                                                                                    \
                host_memory_.emplace_back(new unsigned char[bytes]);                                         \
                host.name = reinterpret_cast<type *>(host_memory_.back().get());                             \
            }                                                                                                \
            dev.name = static_cast<type *>(q4g_dev_alloc(bytes));                                            \
            if (dev.name != nullptr) {                                                                       \
                owned_dev_.push_back(dev.name);                                                              \
                owned_dev_bytes_ += bytes;                                                                   \
            }                                                                                                \
            buffers_.push_back({#name, bytes, dev.name, host.name});                                         \
        }                                                                                                    \
    }
    Q4G_WIDE_ATTN_PART_BUFFERS(X)
#undef X
    for (size_t i = start; i < buffers_.size(); ++i) {
        const Buffer &b = buffers_[i];
        if (b.dev == nullptr) return "no device memory for attn_part of the wide step";
        if (twins_) {
            for (size_t o = 0; o < b.bytes; o += sizeof marker) std::memcpy(static_cast<uint8_t *>(b.host) + o, &marker, sizeof marker);
            if (!q4g_dev_upload(b.dev, b.host, b.bytes)) return "the upload of attn_part failed";
        } else if (!q4g_dev_zero(b.dev, b.bytes)) {
            return "zeroing attn_part of the wide step failed";
        }
    }
    attn_part_allocated_ = true;
    return nullptr;
}

WideStep::~WideStep() {
    if (graph_ != nullptr) q4g_graph_free(graph_);
    for (void *p : owned_dev_) q4g_dev_free(p);
    q4g_host_free(begin_pinned_);
}

bool WideStep::upload() {
    if (!twins_) return false;
    for (const Buffer &b : buffers_)
        if (!q4g_dev_upload(b.dev, b.host, b.bytes)) return false;
    return true;
}

const char *WideStep::first_difference() {
    if (!twins_) return "twins are disabled";
    std::vector<uint8_t> on_dev;
    for (const Buffer &b : buffers_) {
        on_dev.resize(b.bytes);
        if (!q4g_dev_download(on_dev.data(), b.dev, b.bytes)) return "download failed";
        if (std::memcmp(on_dev.data(), b.host, b.bytes) != 0) return b.name;
    }
    return state_ != nullptr ? state_->first_difference() : nullptr;
}

size_t WideStep::weight_bytes() const {
    size_t total = 0;
    for (const Node &node : nodes_) total += node.weight_bytes;
    return total;
}

const char *WideStep::prepare_block() {
    if (error_ != nullptr) return error_;
    if (!uses_positions()) return nullptr;
    if (launched_ && q4g_sync_epoch() == launch_epoch_ && !q4g_stream_wait()) return "the wait for the device failed";
    launched_ = false;
    const q4g_attn_sizes &z = shape_.attn;
    const int F = z.rot_half, rope_floats = dev.attn_rope != nullptr ? wide_rope_floats(shape_) : 0;
    std::vector<int32_t> info(4 * chunks_.size(), 0);
    std::vector<float> table(static_cast<size_t>(rope_floats) * chunks_.size(), 0.f);
    for (const bool on_device : {true, false}) {
        if (!on_device && !twins_) continue;
        const int64_t tokens = state_->tokens(on_device);
        if (n_attn_ > 0 && tokens + n_pos_ > z.max_tokens) return "the cache of the sequence has no room for the block";
        if (tokens + n_pos_ > 0x7fffffff) return "the sequence is too long";
        std::fill(table.begin(), table.end(), 0.f);
        for (size_t c = 0; c < chunks_.size(); ++c) {
            const int64_t pos0 = tokens + chunks_[c].first;
            info[4 * c] = static_cast<int32_t>(pos0);
            if (n_attn_ == 0) continue;
            // The table of the chunk as Step::prepare_block writes it for a block at pos0.
            float *t = table.data() + c * static_cast<size_t>(rope_floats);
            const int tail = static_cast<int>(pos0 % z.ratio), rows = tail + chunks_[c].count;
            const int64_t base = pos0 - tail;
            for (int r = 0; r < rows; ++r) {
                const float p = static_cast<float>(base + r);
                for (int i = 0; i < F; ++i) {
                    const float angle = p * shape_.inv_freq[i];
                    t[static_cast<size_t>(r) * 2 * F + i] = std::cos(angle);
                    t[static_cast<size_t>(r) * 2 * F + F + i] = std::sin(angle);
                }
            }
        }
        if (on_device) {
            uint8_t *to = static_cast<uint8_t *>(begin_pinned_);
            std::memcpy(to, info.data(), info_bytes_);
            if (rope_bytes_ > 0) std::memcpy(to + info_bytes_, table.data(), rope_bytes_);
        } else {
            std::memcpy(host.attn_info, info.data(), info_bytes_);
            if (rope_bytes_ > 0) std::memcpy(host.attn_rope, table.data(), rope_bytes_);
        }
    }
    return nullptr;
}

const char *WideStep::begin_copies() {
    if (!uses_positions()) return nullptr;
    const uint8_t *from = static_cast<const uint8_t *>(begin_pinned_);
    if (!q4g_copy_to_dev_async(dev.attn_info, from, info_bytes_) ||
        (rope_bytes_ > 0 && !q4g_copy_to_dev_async(dev.attn_rope, from + info_bytes_, rope_bytes_)))
        return "the copy of the positions to the device failed";
    return nullptr;
}

const char *WideStep::begin_block() {
    if (const char *error = prepare_block()) return error;
    if (const char *error = begin_copies()) return error;
    launched_ = uses_positions();
    launch_epoch_ = q4g_sync_epoch();
    return nullptr;
}

const char *WideStep::run_kernels() {
    if (error_ != nullptr) return error_;
    if (const char *error = prepare_block()) return error;
    static const int graph_after = std::getenv("Q4G_WIDE_GRAPH_AFTER") != nullptr ? std::atoi(std::getenv("Q4G_WIDE_GRAPH_AFTER")) : 2;
    ++runs_;
    if (graph && !graph_made_ && runs_ >= graph_after) {
        graph_made_ = true;
        if (q4g_graph_begin()) {   // the copies of begin_block, then every node: one graph
            const char *error = begin_copies();
            for (size_t k = 0; error == nullptr && k < nodes_.size(); ++k) error = nodes_[k].launch();
            q4g_graph *g = q4g_graph_end();
            if (error != nullptr || g == nullptr) {
                q4g_graph_free(g);
                graph_made_ = false;
                return error != nullptr ? error : "the record of a graph failed";
            }
            graph_ = g;
            begin_in_graph_ = true;
            if (std::getenv("Q4G_MEM_PROBE") != nullptr) {   // the resident memory of the process after the record
                long pages = 0, resident = 0;
                if (FILE *f = std::fopen("/proc/self/statm", "r")) {
                    if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) resident = 0;
                    std::fclose(f);
                }
                std::fprintf(stderr, "mem_probe graph of the wide step of %d positions recorded (%zu nodes); resident %.1f MB\n",
                             n_pos_, nodes_.size(), resident * 4096.0 / 1048576.0);
            }
        }
    }
    launched_ = uses_positions();
    launch_epoch_ = q4g_sync_epoch();
    // Q4G_WIDE_PROBE: the nodes one after another with a time mark before each (no graph), one wait at the end, and
    // the time per kind of node on stderr. For measurements only: the step waits for the device.
    static const bool probe = std::getenv("Q4G_WIDE_PROBE") != nullptr;
    if (probe) {
        q4g_marks *marks = q4g_marks_new(static_cast<int>(nodes_.size()) + 1);
        if (marks == nullptr) return "no time marks for the probe of the wide step";
        // Q4G_WIDE_PROBE=union: after the select nodes of a layer, the picked groups of every position are read back
        // and the union of each block of 8 positions is counted (the times are then not those of a plain step).
        static const bool probe_union = std::strcmp(std::getenv("Q4G_WIDE_PROBE"), "union") == 0;
        const long long probe_pos0 = state_ != nullptr ? static_cast<long long>(state_->tokens(true)) : 0;
        const std::string last_select = scores_wide != 0 && attend_wide != 0 ? std::string(".attn.select") : ".attn.select.c" + std::to_string(chunks_.size() - 1);
        const char *error = begin_copies();
        for (size_t k = 0; error == nullptr && k < nodes_.size(); ++k) {
            q4g_marks_set(marks, static_cast<int>(k));
            error = nodes_[k].kernel();
            const std::string &nm = nodes_[k].name;
            if (error == nullptr && probe_union && nm.size() > last_select.size() &&
                nm.compare(nm.size() - last_select.size(), last_select.size(), last_select) == 0) {
                const int B = shape_.attn.budget, R = shape_.attn.ratio;
                std::vector<int32_t> groups(static_cast<size_t>(n_pos_) * static_cast<size_t>(B));
                if (!q4g_dev_download(groups.data(), dev.attn_groups, groups.size() * sizeof(int32_t))) return "the download of the picked groups failed";
                std::vector<uint8_t> seen;
                double sum_union = 0, sum_complete = 0, sum_overlap = 0;
                int blocks = 0, pairs = 0, min_union = 1 << 30, max_union = 0;
                for (int p0 = 0; p0 + 8 <= n_pos_; p0 += 8) {
                    const long long complete0 = (probe_pos0 + p0 + 1) / R;
                    if (complete0 <= B) continue;
                    seen.assign(static_cast<size_t>(complete0 + 8), 0);
                    int uni = 0;
                    for (int p = p0; p < p0 + 8; ++p) {
                        const int32_t *g = groups.data() + static_cast<size_t>(p) * static_cast<size_t>(B);
                        int common = 0;
                        for (int i = 0; i < B; ++i) {
                            if (g[i] < 0 || g[i] >= complete0) continue;
                            if (p > p0 && seen[static_cast<size_t>(g[i])] & 2) ++common;
                            if (!(seen[static_cast<size_t>(g[i])] & 1)) ++uni;
                            seen[static_cast<size_t>(g[i])] |= 1;
                        }
                        if (p > p0) { sum_overlap += static_cast<double>(common) / B; ++pairs; }
                        for (size_t i = 0; i < seen.size(); ++i) seen[i] &= 1;   // bit 2: the picks of the position before
                        for (int i = 0; i < B; ++i)
                            if (g[i] >= 0 && g[i] < complete0) seen[static_cast<size_t>(g[i])] |= 2;
                    }
                    sum_union += uni; sum_complete += static_cast<double>(complete0); ++blocks;
                    min_union = std::min(min_union, uni); max_union = std::max(max_union, uni);
                }
                if (blocks > 0)
                    std::fprintf(stderr, "wide_probe_union %s pos0 %lld: %d blocks of 8 positions; union of picked groups mean %.1f (min %d, max %d) of "
                                 "complete groups mean %.1f (budget %d): %.3f of the context; picks shared with the position before: %.3f\n",
                                 nm.c_str(), probe_pos0, blocks, sum_union / blocks, min_union, max_union, sum_complete / blocks, B,
                                 sum_union / sum_complete, pairs > 0 ? sum_overlap / pairs : 0.0);
            }
        }
        std::vector<float> between(nodes_.size(), 0.f);
        if (error == nullptr && (!q4g_marks_set(marks, static_cast<int>(nodes_.size())) || !q4g_marks_read(marks, between.data())))
            error = "a time mark of the probe failed";
        q4g_marks_free(marks);
        if (error != nullptr) return error;
        std::vector<std::pair<std::string, std::pair<double, int>>> kinds;
        double total = 0;
        for (size_t k = 0; k < nodes_.size(); ++k) {
            std::string name = nodes_[k].name;
            if (name.size() > 1 && name[0] == 'L' && name[1] >= '0' && name[1] <= '9') name = name.substr(name.find('.') + 1);
            const size_t c = name.rfind(".c");
            if (c != std::string::npos && c + 2 < name.size() && name[c + 2] >= '0' && name[c + 2] <= '9') name = name.substr(0, c);
            size_t at = 0;
            while (at < kinds.size() && kinds[at].first != name) ++at;
            if (at == kinds.size()) kinds.push_back({name, {0.0, 0}});
            kinds[at].second.first += between[k];
            kinds[at].second.second += 1;
            total += between[k];
        }
        std::fprintf(stderr, "wide_probe step positions %d tokens_before %lld nodes %zu total_ms %.2f\n", n_pos_, probe_pos0,
                     nodes_.size(), total);
        for (const auto &kv : kinds)
            std::fprintf(stderr, "wide_probe_node %-28s %9.3f ms %5d\n", kv.first.c_str(), kv.second.first, kv.second.second);
        return nullptr;   // kernel() of a node has already done what follows its launch
    }
    if (graph && graph_ != nullptr) {
        if (!q4g_graph_run(graph_)) return "the launch of a graph failed";
        for (const Node &node : nodes_)
            if (node.after) node.after();
        return nullptr;
    }
    if (const char *error = begin_copies()) return error;
    for (const Node &node : nodes_)
        if (const char *error = node.kernel()) return error;
    return nullptr;
}

const char *WideStep::run_twins() {
    if (!twins_) return "twins are disabled";
    if (const char *error = prepare_block()) return error;
    if (const char *error = begin_copies()) return error;
    launched_ = uses_positions();
    launch_epoch_ = q4g_sync_epoch();
    for (const Node &node : nodes_) node.twin();
    return nullptr;
}

int WideStep::threads_for(int values, int least_warps) const {
    const int wanted = (values / 2 + 31) / 32 * 32, least = 32 * least_warps;
    return wanted < least ? least : wanted > 1024 ? 1024 : wanted;
}

WideBuffers WideStep::from(const WideBuffers &b, int first) const {
    const StepShape &s = shape_;
    const int n_pos = n_pos_;
    (void)n_pos;
    WideBuffers moved = b;
#define X(type, name, per_position, on_top) moved.name = b.name != nullptr ? b.name + static_cast<size_t>(first) * (per_position) : nullptr;
    Q4G_WIDE_BUFFERS(X)
#undef X
    return moved;
}

template <typename Args, typename Launch, typename Twin>
void WideStep::add(std::string name, const Args &on_dev, const Args &on_host, Launch launch, Twin twin) {
    nodes_.push_back(make_node(std::move(name), [=]() -> const char * { return launch(on_dev); }, [=] { twin(on_host); }));
}

q4g_lin_part WideStep::f16_part(const uint16_t *w, int rows, int cols, const float *x, float *y, int n_vec) const {
    const int segs = f16_segs > 0 ? f16_segs : default_f16_segs(cols);
    return lin_f16_part(w, rows, cols, x, y, n_vec, default_f16_warps(rows, n_vec, segs), segs);
}

q4g_lin_part WideStep::tiled_part(int kind, const uint8_t *w, int rows, int cols, const uint32_t *planes, const float *sx,
                                  const float *x_float, float *y, int n_vec) const {
    q4g_lin_part p = lin_tiled_part(kind, w, rows, cols, planes, sx, y, n_vec, split_of(rows, cols));
    if (read_float != 0) {
        p.in = x_float;
        p.sx = nullptr;
    }
    return p;
}

const char *WideStep::add_linear(std::string name, q4g_lin_args on_dev, q4g_lin_args on_host) {
    if (read_float != 0) return add_fread(std::move(name), on_dev, on_host);
    if (gemm != 0) return add_gemm(std::move(name), on_dev, on_host);
    on_dev.ahead = lin_ahead;
    on_dev.multi = lin_multi;
    on_dev.stage_kb = lin_stage_kb;
    if (const char *error = lin_finish_wide(on_dev)) return error;
    on_host.block_warps = on_dev.block_warps;
    on_host.n_blocks = on_dev.n_blocks;
    for (int k = 0; k < on_dev.n_parts; ++k) {
        on_host.part[k].mat_blocks = on_dev.part[k].mat_blocks;
        on_host.part[k].first_block = on_dev.part[k].first_block;
    }
    add(std::move(name), on_dev, on_host, launch_linear_wide, twin_linear_wide);
    Node &node = nodes_.back();
    node.blocks = on_dev.n_blocks;
    node.linear = true;
    node.lin = on_dev;
    for (int k = 0; k < on_dev.n_parts; ++k)
        (on_dev.part[k].list != nullptr ? node.expert_bytes : node.weight_bytes) += lin_weight_bytes(on_dev.part[k]);
    return nullptr;
}

// The linear node as a matrix node (q4g_gemm_args): the same parts, the list with entries of GEMM_ENTRY_VEC.
const char *WideStep::add_gemm(std::string name, const q4g_lin_args &lin_dev, const q4g_lin_args &lin_host) {
    q4g_gemm_args on_dev = {}, on_host = {};
    on_dev.n_parts = on_host.n_parts = lin_dev.n_parts;
    const int entries = gemm_list_entries(n_pos_, shape_.experts);
    size_t weight = 0, expert = 0;
    for (int k = 0; k < lin_dev.n_parts; ++k) {
        on_dev.part[k] = gemm_part_of(lin_dev.part[k], lin_dev.part[k].n_vec);
        on_host.part[k] = gemm_part_of(lin_host.part[k], lin_host.part[k].n_vec);
        if (lin_dev.part[k].list != nullptr) on_dev.part[k].max_entries = on_host.part[k].max_entries = entries;
        (lin_dev.part[k].list != nullptr ? expert : weight) += lin_weight_bytes(lin_dev.part[k]);
    }
    on_dev.vec_i8 = on_host.vec_i8 = gemm_vec_i8;
    on_dev.tiles_per_warp = on_host.tiles_per_warp = gemm_tiles;
    if (const char *error = gemm_finish(on_dev)) return error;
    for (int k = 0; k < on_dev.n_parts; ++k) {
        on_host.part[k].vec = on_dev.part[k].vec;
        on_host.part[k].tiles = on_dev.part[k].tiles;
        on_host.part[k].row_blocks = on_dev.part[k].row_blocks;
        on_host.part[k].batches = on_dev.part[k].batches;
        on_host.part[k].first_block = on_dev.part[k].first_block;
    }
    on_host.n_blocks = on_dev.n_blocks;
    on_host.tiled = on_dev.tiled;
    add(std::move(name), on_dev, on_host, launch_gemm, twin_gemm);
    Node &node = nodes_.back();
    node.blocks = on_dev.n_blocks;
    node.weight_bytes = weight;
    node.expert_bytes = expert;
    return nullptr;
}

const char *WideStep::add_copy(std::string name, const float *src_dev, float *dst_dev, const float *src_host, float *dst_host,
                               size_t count) {
    const q4g_copy_args on_dev = {src_dev, dst_dev, static_cast<long long>(count)}, on_host = {src_host, dst_host, static_cast<long long>(count)};
    add(std::move(name), on_dev, on_host, [](const q4g_copy_args &a) { return launch_copy(a, 256); }, twin_copy);
    return nullptr;
}

const char *WideStep::add_planes(std::string name, const float *x_dev, const float *x_host, int cols, int mode, uint32_t *planes_dev,
                                 uint32_t *planes_host, float *sx_dev, float *sx_host, int threads) {
    if (read_float != 0) return nullptr;   // the float read path reads the float32 vector
    const int n = n_pos_;
    nodes_.push_back(make_node(std::move(name),
                               [=]() -> const char * { return digit_planes(x_dev, n, cols, mode, planes_dev, sx_dev, threads); },
                               [=] {
                                   if (x_host != nullptr) twin_digit_planes(x_host, n, cols, mode, planes_host, sx_host);
                               }));
    nodes_.back().blocks = n;
    return nullptr;
}

q4g_write_args WideStep::write_args(const WideBuffers &b, int mode, int count) const {
    q4g_write_args a = {};
    a.mode = mode;
    a.hid = shape_.hidden;
    a.n_pos = count;
    a.h = b.h;
    a.y = b.y;
    a.inject = b.inject;
    a.weight = b.weight;
    a.out = b.out;
    a.gate = b.gate;
    a.shared_out = b.sh_out;
    return a;
}

// The five nodes of a hyper-connection read of all positions (Step::add_read). Its prep A does the pending write.
const char *WideStep::add_read(const std::string &name, const HcWeights &on_dev, const HcWeights &on_host, bool x_s8, bool x_s4) {
    if (read_float == 0)
        if (const char *error = ensure_planes()) return error;
    const int hid = shape_.hidden, hh = STREAMS * hid, rank = shape_.rank, n = n_pos_;
    const int threads_a = threads_for(hh, STREAMS), threads_b = threads_for(rank, 1), threads_c = threads_for(hid, 1);
    const int mode = pending_;
    pending_ = WRITE_NONE;

    const auto prep_a = [&](const WideBuffers &b, const HcWeights &w) {
        q4g_prep_a_args a = {};
        a.write = write_args(b, mode, n);
        a.norm1p = w.norm1p;
        a.normed = b.normed;
        a.planes = read_float != 0 ? q4g_planes_out{nullptr, nullptr, nullptr} : q4g_planes_out{nullptr, b.normed_p8, b.normed_sx};   // float path: no planes
        a.eps = shape_.eps;
        return a;
    };
    add(name + ".prep_a", prep_a(dev, on_dev), prep_a(host, on_host),
        [threads_a](const q4g_prep_a_args &a) { return launch_prep_a_wide(a, threads_a); }, twin_prep_a);

    const auto lin_down = [&](const WideBuffers &b, const HcWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.down, rank, hh, b.normed_p8, b.normed_sx, b.normed, b.down_raw, n);
        if (w.inject != nullptr) a.part[a.n_parts++] = f16_part(w.inject, STREAMS, hh, b.normed, b.inject_raw, n);
        return a;
    };
    const bool with_inject = on_dev.inject != nullptr;
    if (const char *error = add_linear(name + (with_inject ? ".lin_down_inject" : ".lin_down"), lin_down(dev, on_dev), lin_down(host, on_host)))
        return error;

    const auto prep_b = [&](const WideBuffers &b) {
        return q4g_prep_b_args{b.down_raw, b.d, read_float != 0 ? q4g_planes_out{nullptr, nullptr, nullptr} : q4g_planes_out{nullptr, b.d_p8, b.d_sx}, with_inject ? b.inject_raw : nullptr, b.inject, rank, n};
    };
    add(name + ".prep_b", prep_b(dev), prep_b(host), [threads_b](const q4g_prep_b_args &a) { return launch_prep_b_wide(a, threads_b); },
        twin_prep_b);

    const auto lin_up = [&](const WideBuffers &b, const HcWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.up, hh, rank, b.d_p8, b.d_sx, b.d, b.u, n);
        return a;
    };
    if (const char *error = add_linear(name + ".lin_up", lin_up(dev, on_dev), lin_up(host, on_host))) return error;

    const auto prep_c = [&](const WideBuffers &b) {
        const bool planes = x_s8 || x_s4;
        return q4g_prep_c_args{b.u, b.normed, b.x, {x_s4 && read_float == 0 ? b.x_p4 : nullptr, x_s8 && read_float == 0 ? b.x_p8 : nullptr, planes && read_float == 0 ? b.x_sx : nullptr}, hid, n};
    };
    add(name + ".prep_c", prep_c(dev), prep_c(host), [threads_c](const q4g_prep_c_args &a) { return launch_prep_c_wide(a, threads_c); },
        twin_prep_c);
    return nullptr;
}

void WideStep::set_aux_tap(float *aux_dev, float *aux_host, const std::vector<int> &tap_layers) {
    aux_dev_ = aux_dev;
    aux_host_ = aux_host;
    tap_layers_ = tap_layers;
}

const char *WideStep::add_delta_layer(const LayerWeights &on_dev, const LayerWeights &on_host, const DeltaWeights &delta_dev,
                                      const DeltaWeights &delta_host) {
    if (error_ != nullptr) return error_;
    if (state_ == nullptr || !has_delta(shape_)) return "a Gated DeltaNet layer needs the state of a sequence and the sizes of the shape";
    if (n_delta_ >= state_->shape().delta_layers) return "the state of the sequence has no further Gated DeltaNet layer";
    const StepShape &s = shape_;
    const q4g_delta_sizes &d = s.delta;
    const int hid = s.hidden, n = n_pos_, hv = d.value_heads, key_all = d.key_heads * d.key_dim, val_all = hv * d.value_dim;
    const int conv_dim = 2 * key_all + val_all, layer = n_delta_, K = d.taps;
    const int threads = delta_block_threads(d), planes_threads = threads_for(val_all, 1);
    const std::string name = "L" + std::to_string(n_layers_++);
    ++n_delta_;

    if (const char *error = add_read(name + ".attn", on_dev.attn_hc, on_host.attn_hc, true, false)) return error;
    if (aux_dev_ != nullptr && !tap_layers_.empty()) {
        const int layer_idx = n_layers_ - 1;
        for (int slot = 0; slot < static_cast<int>(tap_layers_.size()); ++slot) {
            if (tap_layers_[static_cast<size_t>(slot)] == layer_idx) {
                const q4g_dflash2_pack_tap_args td = {dev.x, aux_dev_, n, hid, static_cast<int>(tap_layers_.size()), slot};
                const q4g_dflash2_pack_tap_args th = {host.x, aux_host_, n, hid, static_cast<int>(tap_layers_.size()), slot};
                add(name + ".attn.aux_tap", td, th, launch_dflash2_pack_tap, twin_dflash2_pack_tap);
                break;
            }
        }
    }

    const StateBuffers state_dev = state_->layer(state_->dev, layer), state_host = state_->layer(state_->host, layer);
    const size_t kept_rows = static_cast<size_t>(K - 1) * conv_dim;
    // The kept rows of the convolution in front of the rows of the block.
    if (kept_rows > 0) add_copy(name + ".delta.rows_in", state_dev.rows, dev.delta_rows, state_host.rows, host.delta_rows, kept_rows);

    const auto lin_in = [&](const WideBuffers &b, const DeltaWeights &w) {
        q4g_lin_args a = {};
        float *rows_dst = b.delta_rows != nullptr ? b.delta_rows + kept_rows : nullptr;
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.in_qkv, conv_dim, hid, b.x_p8, b.x_sx, b.x, rows_dst, n);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.in_z, val_all, hid, b.x_p8, b.x_sx, b.x, b.delta_z, n);
        a.part[a.n_parts++] = f16_part(w.in_a, hv, hid, b.x, b.delta_a, n);
        a.part[a.n_parts++] = f16_part(w.in_b, hv, hid, b.x, b.delta_b, n);
        return a;
    };
    if (const char *error = add_linear(name + ".delta.lin_in", lin_in(dev, delta_dev), lin_in(host, delta_host))) return error;

    const auto state_node = [&](const WideBuffers &all, const StateBuffers &st, const DeltaWeights &w, int first, int m) {
        const WideBuffers b = from(all, first);
        q4g_delta_args a = {};
        a.sizes = d;
        a.n_pos = m;
        a.gate_sigmoid = s.gate_sigmoid;
        a.keep = 1;
        a.prefetch_s = 0;
        a.eps = s.eps;
        a.conv_w = w.conv;
        a.a_log = w.a_log;
        a.dt_bias = w.dt_bias;
        a.norm_w = w.norm_w;
        a.z = b.delta_z;
        a.a_raw = b.delta_a;
        a.b_raw = b.delta_b;
        a.s = st.s;
        a.rows = all.delta_rows != nullptr ? all.delta_rows + static_cast<size_t>(first) * conv_dim : nullptr;
        a.decay = st.decay;
        a.k = st.k;
        a.delta = st.delta;
        a.gated = b.delta_gated;
        return a;
    };
    SeqState *state = state_;
    std::vector<int> counts;
    for (const Chunk &c : chunks_) counts.push_back(c.count);
    if (delta_wide == 2) {
        // Three launches (q4g_delta_split.cuh): keys and products, the serial values kernel, the norm and the gate.
        const auto split = [&](const WideBuffers &b, const StateBuffers &st, const DeltaWeights &w) {
            q4g_delta_split_args a = {};
            a.d = state_node(b, st, w, 0, n);
            a.cols = delta_cols > 32 ? DELTA_SPLIT_MAX_COLS : 32;
            a.qs = b.delta_qs;
            a.ks = b.delta_ks;
            a.pair = b.delta_pair;
            a.decay_all = b.delta_decay_all;
            a.beta_all = b.delta_beta_all;
            a.o = b.delta_o;
            a.v_all = b.delta_v;
            return a;
        };
        const q4g_delta_split_args on_dev_args = split(dev, state_dev, delta_dev), on_host_args = split(host, state_host, delta_host);
        Node keys = make_node(name + ".delta.keys", [=] { return launch_delta_keys(on_dev_args); }, [=] { twin_delta_keys(on_host_args); });
        keys.blocks = wide_chunks(n) * d.key_heads;
        nodes_.push_back(std::move(keys));
        Node node = make_node(name + ".delta.state", nullptr, [=] {
            twin_delta_values(on_host_args);
            for (int m : counts) state->block_done(false, layer, m, true);
        });
        node.blocks = d.value_heads * ((d.value_dim + on_dev_args.cols - 1) / on_dev_args.cols);
        node.launch = [=]() -> const char * { return launch_delta_values(on_dev_args); };
        node.after = [=] {
            for (int m : counts) state->block_done(true, layer, m, true);
        };
        node.kernel = [launch = node.launch, after = node.after]() -> const char * {
            if (const char *error = launch()) return error;
            after();
            return nullptr;
        };
        nodes_.push_back(std::move(node));
        Node gate = make_node(name + ".delta.gate", [=] { return launch_delta_gate(on_dev_args); }, [=] { twin_delta_gate(on_host_args); });
        gate.blocks = (n * d.value_heads + DELTA_GATE_THREADS / 32 - 1) / (DELTA_GATE_THREADS / 32);
        nodes_.push_back(std::move(gate));
    } else if (delta_wide != 0) {
        // All chunks in one launch (q4g_delta_wide.cuh); the rows are not moved, the last K - 1 are at n_pos.
        const q4g_delta_args on_dev_args = state_node(dev, state_dev, delta_dev, 0, n), on_host_args = state_node(host, state_host, delta_host, 0, n);
        Node node = make_node(name + ".delta.state", nullptr, [=] {
            twin_delta_wide(on_host_args);
            for (int m : counts) state->block_done(false, layer, m, true);
        });
        node.blocks = d.value_heads;
        node.launch = [=]() -> const char * { return launch_delta_wide(on_dev_args); };
        node.after = [=] {
            for (int m : counts) state->block_done(true, layer, m, true);
        };
        node.kernel = [launch = node.launch, after = node.after]() -> const char * {
            if (const char *error = launch()) return error;
            after();
            return nullptr;
        };
        nodes_.push_back(std::move(node));
    } else {
        // The state node per chunk, on the rows of the chunk: its kept rows are the last K - 1 rows before it (moved
        // there by the node of the chunk before, keep = 1).
        for (size_t c = 0; c < chunks_.size(); ++c) {
            const int first = chunks_[c].first, m = chunks_[c].count;
            const q4g_delta_args on_dev_args = state_node(dev, state_dev, delta_dev, first, m),
                                 on_host_args = state_node(host, state_host, delta_host, first, m);
            Node node = make_node(chunk_name(name + ".delta.state", static_cast<int>(c)), nullptr, [=] {
                twin_delta(on_host_args);
                state->block_done(false, layer, m, true);
            });
            node.blocks = d.key_heads;
            node.launch = [=]() -> const char * { return launch_delta(on_dev_args, threads); };
            node.after = [=] { state->block_done(true, layer, m, true); };
            node.kernel = [launch = node.launch, after = node.after]() -> const char * {
                if (const char *error = launch()) return error;
                after();
                return nullptr;
            };
            nodes_.push_back(std::move(node));
        }
    }
    if (kept_rows > 0) {
        const size_t last = static_cast<size_t>(delta_wide != 0 ? n : chunks_.back().first) * conv_dim;
        add_copy(name + ".delta.rows_out", dev.delta_rows + last, state_dev.rows,
                 host.delta_rows != nullptr ? host.delta_rows + last : nullptr, state_host.rows, kept_rows);
    }

    add_planes(name + ".delta.planes", dev.delta_gated, host.delta_gated, val_all, PLANES_S8, dev.delta_gated_p8, host.delta_gated_p8,
               dev.delta_gated_sx, host.delta_gated_sx, planes_threads);

    const auto lin_out = [&](const WideBuffers &b, const DeltaWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.out, hid, val_all, b.delta_gated_p8, b.delta_gated_sx, b.delta_gated, b.y, n);
        return a;
    };
    if (const char *error = add_linear(name + ".delta.lin_out", lin_out(dev, delta_dev), lin_out(host, delta_host))) return error;
    pending_ = WRITE_Y;
    return add_mlp(name, on_dev, on_host);
}

const char *WideStep::add_attn_layer(const LayerWeights &on_dev, const LayerWeights &on_host, const AttnWeights &attn_dev,
                                     const AttnWeights &attn_host) {
    if (error_ != nullptr) return error_;
    if (state_ == nullptr || !has_attn(shape_)) return "a sparse-attention layer needs the state of a sequence and the sizes of the shape";
    if (n_attn_ >= state_->shape().attn_layers) return "the state of the sequence has no further sparse-attention layer";
    if (attn_threads % 32 != 0 || attn_threads < 32 || attn_threads > NODE_MAX_THREADS) return "attn_threads must be a multiple of 32 in 32..1024";
    const StepShape &s = shape_;
    const q4g_attn_sizes &z = s.attn;
    const int hid = s.hidden, n = n_pos_, D = z.head_dim, q_dim = z.heads * D, kv_dim = z.kv_heads * D;
    const int iqk_rows = (z.idx_heads + 1) * z.idx_dim, layer = n_attn_, state_layer = state_->shape().delta_layers + layer;
    const int threads = attn_threads, format = state_->shape().cache_format, rope_floats = wide_rope_floats(s);
    const std::string name = "L" + std::to_string(n_layers_++);
    ++n_attn_;

    if (const char *error = add_read(name + ".attn", on_dev.attn_hc, on_host.attn_hc, true, false)) return error;
    if (aux_dev_ != nullptr && !tap_layers_.empty()) {
        const int layer_idx = n_layers_ - 1;
        for (int slot = 0; slot < static_cast<int>(tap_layers_.size()); ++slot) {
            if (tap_layers_[static_cast<size_t>(slot)] == layer_idx) {
                const q4g_dflash2_pack_tap_args td = {dev.x, aux_dev_, n, hid, static_cast<int>(tap_layers_.size()), slot};
                const q4g_dflash2_pack_tap_args th = {host.x, aux_host_, n, hid, static_cast<int>(tap_layers_.size()), slot};
                add(name + ".attn.aux_tap", td, th, launch_dflash2_pack_tap, twin_dflash2_pack_tap);
                break;
            }
        }
    }

    const auto lin_qkv = [&](const WideBuffers &b, const AttnWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.q, 2 * q_dim, hid, b.x_p8, b.x_sx, b.x, b.attn_qg, n);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.k, kv_dim, hid, b.x_p8, b.x_sx, b.x, b.attn_k, n);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.v, kv_dim, hid, b.x_p8, b.x_sx, b.x, b.attn_v, n);
        a.part[a.n_parts++] = f16_part(w.idx_qk, iqk_rows, hid, b.x, b.attn_iqk, n);
        return a;
    };
    if (const char *error = add_linear(name + ".attn.lin_qkv", lin_qkv(dev, attn_dev), lin_qkv(host, attn_host))) return error;

    const bool form8_attn = attend_wide != 0 && attend_sum == 8 && attn_form8_available(z, format);
    if (!form8_attn)
        if (const char *error = ensure_attn_part()) return error;

    const AttnBuffers cache_dev = state_->attn_layer(state_->attn_dev, layer), cache_host = state_->attn_layer(state_->attn_host, layer);
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const int chunk = attn_default_chunk(z), select_threads = std::min(4 * threads, NODE_MAX_THREADS);
    // The four nodes of the attention per chunk of positions, in the order of Step: prep (keeps the chunk), scores,
    // select, attend. The scratch of scores, groups and attend is that of one chunk.
    // scores and select once for all positions: only with the wide attend node (the attend node per chunk reads the
    // groups of its chunk before the next chunk's prep)
    const bool scores_once = scores_wide != 0 && attend_wide != 0;
    for (size_t c = 0; c < chunks_.size(); ++c) {
        const int first = chunks_[c].first, m = chunks_[c].count;
        const auto prep = [&](const WideBuffers &all, const AttnBuffers &cache, const AttnWeights &w) {
            const WideBuffers b = from(all, first);
            q4g_attn_prep_args a = {};
            a.sizes = z;
            a.n_pos = m;
            a.format = format;
            a.keep = 1;
            a.eps = s.eps;
            a.info = all.attn_info != nullptr ? all.attn_info + 4 * c : nullptr;
            a.rope = all.attn_rope != nullptr ? all.attn_rope + c * static_cast<size_t>(rope_floats) : nullptr;
            a.q_norm = w.q_norm1p;
            a.k_norm = w.k_norm1p;
            a.iq_norm = w.iq_norm1p;
            a.ik_norm = w.ik_norm1p;
            a.qg = b.attn_qg;
            a.k_raw = b.attn_k;
            a.v_raw = b.attn_v;
            a.iqk = b.attn_iqk;
            a.q = b.attn_q;
            a.iq = b.attn_iq;
            a.k_cache = cache.k;
            a.v_cache = cache.v;
            a.group_keys = cache.group_keys;
            a.raw = cache.raw;
            return a;
        };
        {
            const q4g_attn_prep_args on_dev_args = prep(dev, cache_dev, attn_dev), on_host_args = prep(host, cache_host, attn_host);
            SeqState *state = state_;
            Node node = make_node(chunk_name(name + ".attn.prep", static_cast<int>(c)), nullptr, [=] {
                twin_attn_prep(on_host_args);
                state->block_done(false, state_layer, m, true);
            });
            node.blocks = m + 1;
            node.launch = [=]() -> const char * { return launch_attn_prep(on_dev_args, threads); };
            node.after = [=] { state->block_done(true, state_layer, m, true); };
            node.kernel = [launch = node.launch, after = node.after]() -> const char * {
                if (const char *error = launch()) return error;
                after();
                return nullptr;
            };
            nodes_.push_back(std::move(node));
        }
        const auto scores = [&](const WideBuffers &all, const AttnBuffers &cache) {
            const WideBuffers b = from(all, first);
            return q4g_attn_scores_args{z, m, format, all.attn_info != nullptr ? all.attn_info + 4 * c : nullptr, b.attn_iq, cache.group_keys,
                                        all.attn_scores};
        };
        if (attn_select && !scores_once)
            add(chunk_name(name + ".attn.scores", static_cast<int>(c)), scores(dev, cache_dev), scores(host, cache_host),
                [threads](const q4g_attn_scores_args &a) { return launch_attn_scores(a, threads); }, twin_attn_scores);
        const auto select = [&](const WideBuffers &all) {
            return q4g_attn_select_args{z, m, all.attn_info != nullptr ? all.attn_info + 4 * c : nullptr, all.attn_scores,
                                        from(all, first).attn_groups};
        };
        if (attn_select && !scores_once)
            add(chunk_name(name + ".attn.select", static_cast<int>(c)), select(dev), select(host),
                [select_threads](const q4g_attn_select_args &a) { return launch_attn_select(a, select_threads); }, twin_attn_select);
        if (attend_wide) continue;
        const auto attend = [&](const WideBuffers &all, const AttnBuffers &cache) {
            const WideBuffers b = from(all, first);
            return q4g_attn_attend_args{z,     m,          format,     scale,          all.attn_info != nullptr ? all.attn_info + 4 * c : nullptr,
                                        b.attn_q, b.attn_qg, cache.k, cache.v, b.attn_groups, b.attn_out, chunk, b.attn_part, b.attn_count, 0};
        };
        add(chunk_name(name + ".attn.attend", static_cast<int>(c)), attend(dev, cache_dev), attend(host, cache_host),
            [threads](const q4g_attn_attend_args &a) { return launch_attn_attend(a, threads); }, twin_attn_attend);
    }
    if (attn_select && scores_once) {   // all positions at once, after the prep of every chunk: info of chunk 0
        if (const char *error = attn_scores_wide_prepare()) return error;
        const auto scores = [&](const WideBuffers &all, const AttnBuffers &cache) {
            return q4g_attn_scores_args{z, n, format, all.attn_info, all.attn_iq, cache.group_keys, all.attn_scores};
        };
        add(name + ".attn.scores", scores(dev, cache_dev), scores(host, cache_host),
            [threads](const q4g_attn_scores_args &a) { return launch_attn_scores_wide(a, threads); }, twin_attn_scores);
        const auto select = [&](const WideBuffers &all) { return q4g_attn_select_args{z, n, all.attn_info, all.attn_scores, all.attn_groups}; };
        add(name + ".attn.select", select(dev), select(host),
            [select_threads](const q4g_attn_select_args &a) { return launch_attn_select_wide(a, select_threads); }, twin_attn_select);
    }
    if (attend_wide) {   // all positions at once: info of chunk 0 (pos0 of the step; chunk c starts at pos0 + 8 c)
        const auto attend = [&](const WideBuffers &all, const AttnBuffers &cache) {
            return q4g_attn_attend_args{z,       n,          format,         scale,      all.attn_info, all.attn_q, all.attn_qg, cache.k,
                                        cache.v, all.attn_groups, all.attn_out, chunk, all.attn_part, all.attn_count,
                                        std::max(1, std::min(MAX_VEC, attend_positions))};
        };
        const int wide_threads = std::min(threads, ATTN_WIDE_THREADS), sum = attend_sum;
        if (sum == 4 || (sum == 8 && !form8_attn))   // Form 4 scratch only when Form 4 actually runs (never under Form 8)
            if (const char *error = attn_dense_prepare(z, format)) return error;
        add(name + ".attn.attend", attend(dev, cache_dev), attend(host, cache_host),
            [wide_threads, sum](const q4g_attn_attend_args &a) { return launch_attn_attend_wide(a, wide_threads, sum); }, twin_attn_attend);
    }

    add_planes(name + ".attn.planes", dev.attn_out, host.attn_out, q_dim, PLANES_S8, dev.attn_out_p8, host.attn_out_p8, dev.attn_out_sx,
               host.attn_out_sx, threads_for(q_dim, 1));

    const auto lin_o = [&](const WideBuffers &b, const AttnWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.o, hid, q_dim, b.attn_out_p8, b.attn_out_sx, b.attn_out, b.y, n);
        return a;
    };
    if (const char *error = add_linear(name + ".attn.lin_o", lin_o(dev, attn_dev), lin_o(host, attn_host))) return error;
    pending_ = WRITE_Y;
    return add_mlp(name, on_dev, on_host);
}

const char *WideStep::add_mlp(const std::string &name, const LayerWeights &on_dev, const LayerWeights &on_host) {
    const StepShape &s = shape_;
    const int hid = s.hidden, n = n_pos_, threads_e = threads_for(s.width, 1);
    if (const char *error = add_read(name + ".mlp", on_dev.mlp_hc, on_host.mlp_hc, true, true)) return error;

    const auto route = [&](const WideBuffers &b, const MoeWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = f16_part(w.router, s.experts, hid, b.x, b.router, n);
        a.part[a.n_parts++] = f16_part(w.shared_gate, 1, hid, b.x, b.gate, n);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.sh_gate, s.shared_width, hid, b.x_p8, b.x_sx, b.x, b.sh_gate, n);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.sh_up, s.shared_width, hid, b.x_p8, b.x_sx, b.x, b.sh_up, n);
        return a;
    };
    if (const char *error = add_linear(name + ".moe.lin_route_shared", route(dev, on_dev.moe), route(host, on_host.moe))) return error;

    // Prep D: one launch for all positions (one router block per chunk of MAX_VEC; its own work list of the chunk
    // goes to chunk_list, unused here), or per chunk (prep_d_wide = 0).
    if (prep_d_wide != 0) {
        const int m = std::min(MAX_VEC, n);
        const int threads_d = threads_for(std::max(s.shared_width, s.experts * m), m);
        const auto prep_d = [&](const WideBuffers &b) {
            return q4g_prep_d_args{b.router, b.probs, b.sel, b.weight, b.chunk_list, b.sh_gate, b.sh_up, b.sh_act,
                                   {nullptr, read_float != 0 ? nullptr : b.sh_act_p8, read_float != 0 ? nullptr : b.sh_act_sx}, s.experts, s.shared_width, n};
        };
        add(name + ".moe.prep_d", prep_d(dev), prep_d(host), [threads_d](const q4g_prep_d_args &a) { return launch_prep_d_wide(a, threads_d); },
            twin_prep_d_wide);
        nodes_.back().blocks = n + static_cast<int>(chunks_.size());
    } else {
        for (size_t c = 0; c < chunks_.size(); ++c) {
            const int first = chunks_[c].first, m = chunks_[c].count;
            const int threads_d = threads_for(std::max(s.shared_width, s.experts * m), m);
            const auto prep_d = [&](const WideBuffers &all) {
                const WideBuffers b = from(all, first);
                return q4g_prep_d_args{b.router, b.probs, b.sel, b.weight, all.chunk_list, b.sh_gate, b.sh_up, b.sh_act,
                                       {nullptr, read_float != 0 ? nullptr : b.sh_act_p8, read_float != 0 ? nullptr : b.sh_act_sx}, s.experts, s.shared_width, m};
            };
            add(chunk_name(name + ".moe.prep_d", static_cast<int>(c)), prep_d(dev), prep_d(host),
                [threads_d](const q4g_prep_d_args &a) { return launch_prep_d(a, threads_d); }, twin_prep_d);
        }
    }
    {
        const int threads_g = std::max(32, (s.experts + 31) / 32 * 32);
        const int list_gemm = read_float != 0 ? 2 : gemm;
        const auto group = [&](const WideBuffers &b) { return q4g_group_args{b.sel, n, s.experts, b.list, list_gemm}; };
        add(name + ".moe.group", group(dev), group(host), [threads_g](const q4g_group_args &a) { return launch_group(a, threads_g); },
            twin_group);
        nodes_.back().writes_list = true;
    }

    const auto expert_part = [&](const uint8_t *w, size_t stride, int rows, int cols, const uint32_t *planes, const float *sx,
                                 const float *x_float, float *y, const int32_t *list, int in_shift, int kind = LIN_I4T) {
        q4g_lin_part p = tiled_part(kind, w, rows, cols, planes, sx, x_float, y, 0);
        p.w_stride = stride;
        p.list = list;
        p.in_shift = in_shift;
        p.max_entries = wide_list_entries(n, s.experts);
        p.max_vec = MAX_VEC;
        return p;
    };
    const auto gate_up = [&](const WideBuffers &b, const MoeWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = expert_part(w.gate_up, w.gate_up_stride, 2 * s.width, hid,
                                          w.gate_up_i8 ? b.x_p8 : b.x_p4, b.x_sx, b.x, b.gu, b.list, kSlotShift,
                                          w.gate_up_i8 ? LIN_I8T : LIN_I4T);
        return a;
    };
    if (const char *error = add_linear(name + ".moe.lin_gate_up", gate_up(dev, on_dev.moe), gate_up(host, on_host.moe))) return error;

    const auto prep_e = [&](const WideBuffers &b) { return q4g_prep_e_args{b.gu, b.act, {read_float != 0 || on_dev.moe.down_i8 ? nullptr : b.act_p4, read_float == 0 && on_dev.moe.down_i8 ? b.act_p4 : nullptr, read_float != 0 ? nullptr : b.act_sx}, s.width, n}; };
    add(name + ".moe.prep_e", prep_e(dev), prep_e(host), [threads_e](const q4g_prep_e_args &a) { return launch_prep_e_wide(a, threads_e); },
        twin_prep_e);

    const auto down = [&](const WideBuffers &b, const MoeWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = expert_part(w.down, w.down_stride, hid, s.width, b.act_p4, b.act_sx, b.act, b.out, b.list, 0,
                                          w.down_i8 ? LIN_I8T : LIN_I4T);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.sh_down, hid, s.shared_width, b.sh_act_p8, b.sh_act_sx, b.sh_act, b.sh_out, n);
        return a;
    };
    if (const char *error = add_linear(name + ".moe.lin_down", down(dev, on_dev.moe), down(host, on_host.moe))) return error;
    pending_ = WRITE_MOE;
    return nullptr;
}

const char *WideStep::add_write() {
    if (error_ != nullptr) return error_;
    if (pending_ == WRITE_NONE) return "no write is pending";
    const int threads = threads_for(shape_.hidden, 1);
    add("write", write_args(dev, pending_, n_pos_), write_args(host, pending_, n_pos_),
        [threads](const q4g_write_args &a) { return launch_write_wide(a, threads); }, twin_write);
    pending_ = WRITE_NONE;
    return nullptr;
}

const char *WideStep::add_ple(const PleWeights &on_dev, const PleWeights &on_host) {
    if (error_ != nullptr) return error_;
    const StepShape &s = shape_;
    if (state_ == nullptr || s.ple_dim <= 0) return "an n-gram layer needs the state of a sequence and shape.ple_dim";
    if (on_dev.rows == nullptr || on_dev.ring == nullptr) return "an n-gram layer needs its rows and its ring";
    const int hid = s.hidden, hh = STREAMS * hid, n = n_pos_, cols = s.ple_dim;
    const int ring_rows = ple_ring_rows(s.ple_taps, s.ple_dilation);
    const std::string name = "L" + std::to_string(n_layers_) + ".ple";
    ++n_ple_;
    if (read_float == 0)
        if (const char *error = ensure_planes()) return error;

    add_planes(name + ".planes", on_dev.rows, on_host.rows, cols, PLANES_S8, dev.ple_rows_p8, host.ple_rows_p8, dev.ple_rows_sx,
               host.ple_rows_sx, default_planes_block_threads(cols, PLANES_S8));
    const auto lin = [&](const WideBuffers &b, const PleWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.key_proj, hh, cols, b.ple_rows_p8, b.ple_rows_sx, w.rows, b.ple_key, n);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.value_proj, hid, cols, b.ple_rows_p8, b.ple_rows_sx, w.rows, b.ple_value, n);
        return a;
    };
    if (const char *error = add_linear(name + ".lin", lin(dev, on_dev), lin(host, on_host))) return error;

    const int mode = pending_;
    pending_ = WRITE_NONE;
    const int threads_gate = threads_for(hh, 2 * STREAMS), threads_conv = 256;
    // The gate and the convolution per chunk: the ring holds the inputs of MAX_VEC positions after the taps.
    for (size_t c = 0; c < chunks_.size(); ++c) {
        const int first = chunks_[c].first, m = chunks_[c].count;
        const auto gate = [&](const WideBuffers &all, const PleWeights &w) {
            const WideBuffers b = from(all, first);
            q4g_ple_gate_args a = {};
            a.write = write_args(b, mode, m);
            a.key = b.ple_key;
            a.value = b.ple_value;
            a.norm_key = w.norm_key1p;
            a.norm_query = w.norm_query1p;
            a.norm_conv = w.norm_conv1p;
            a.gated = b.ple_gated;
            a.ring = w.ring;
            a.info = all.attn_info != nullptr ? all.attn_info + 4 * c : nullptr;
            a.ring_rows = ring_rows;
            a.eps = s.eps;
            return a;
        };
        add(chunk_name(name + ".gate", static_cast<int>(c)), gate(dev, on_dev), gate(host, on_host),
            [threads_gate](const q4g_ple_gate_args &a) { return launch_ple_gate(a, threads_gate); }, twin_ple_gate);
        const auto conv = [&](const WideBuffers &all, const PleWeights &w) {
            const WideBuffers b = from(all, first);
            return q4g_ple_conv_args{b.h, b.ple_gated, w.ring, w.conv, all.attn_info != nullptr ? all.attn_info + 4 * c : nullptr,
                                     hh, m, s.ple_taps, s.ple_dilation, ring_rows};
        };
        add(chunk_name(name + ".conv", static_cast<int>(c)), conv(dev, on_dev), conv(host, on_host),
            [threads_conv](const q4g_ple_conv_args &a) { return launch_ple_conv(a, threads_conv); }, twin_ple_conv);
    }
    return nullptr;
}

const char *WideStep::add_upload(std::string name, void *dev_dst, void *host_dst, const void *pinned_src, size_t bytes) {
    if (error_ != nullptr) return error_;
    if (dev_dst == nullptr || pinned_src == nullptr || bytes == 0) return "a copy needs its memory and at least one byte";
    nodes_.push_back(make_node(std::move(name),
                               [=]() -> const char * {
                                   return q4g_copy_to_dev_async(dev_dst, pinned_src, bytes) ? nullptr : "the copy to the device failed";
                               },
                               [=] {
                                   if (host_dst != nullptr) std::memcpy(host_dst, pinned_src, bytes);
                               }));
    return nullptr;
}

}  // namespace q4g
