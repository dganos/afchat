// q4_ops.cpp: the model math of the processor reference path (contracts in q4_ops.h).
//
// The specification is the official implementation (transformers, modeling_qwen4_moe.py); each function names
// the class or function it mirrors. All arithmetic is float32. Sums of products go through q4::dot, whose
// association is fixed, so the results do not depend on the compiler's vectorization.
#include "q4_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace q4 {

namespace {

inline float sigmoidf(float v) { return 1.0f / (1.0f + std::exp(-v)); }
inline float siluf(float v) { return v * sigmoidf(v); }
// torch.nn.functional.softplus with its defaults (beta 1, threshold 20).
inline float softplusf(float v) { return v > 20.0f ? v : std::log1p(std::exp(v)); }

// Qwen4MoeTextRMSNorm over n_groups chunks of `size` values: out = in * rsqrt(mean(in^2) + eps) * w1p, with
// w1p = 1 + weight. w1p has n_groups * size values, or `size` values when shared_w (one weight for every chunk).
// in == out is allowed.
void rms_norm(const float *in, const float *w1p, bool shared_w, int n_groups, int size, float eps, float *out) {
    const size_t n = static_cast<size_t>(size);
    for (int g = 0; g < n_groups; ++g) {
        const float *v = in + static_cast<size_t>(g) * n;
        const float ms = dot(v, v, n) / static_cast<float>(size);
        const float r = 1.0f / std::sqrt(ms + eps);
        const float *wg = shared_w ? w1p : w1p + static_cast<size_t>(g) * n;
        float *o = out + static_cast<size_t>(g) * n;
        for (size_t j = 0; j < n; ++j) o[j] = (v[j] * r) * wg[j];
    }
}

// cos and sin of position * inv_freq (Qwen4MoeTextRotaryEmbedding; with text only the three position axes are
// equal, so the interleaving of the axes changes nothing).
void rope_angles(const Hparams &hp, int64_t pos, float *cosv, float *sinv) {
    const float p = static_cast<float>(pos);
    const size_t half = hp.inv_freq.size();
    for (size_t i = 0; i < half; ++i) {
        const float a = p * hp.inv_freq[i];
        cosv[i] = std::cos(a);
        sinv[i] = std::sin(a);
    }
}

// apply_rotary_pos_emb on the first 2 * half values of v; the rest stays.
inline void rope_apply(float *v, const float *cosv, const float *sinv, size_t half) {
    for (size_t i = 0; i < half; ++i) {
        const float a = v[i], b = v[i + half];
        v[i] = a * cosv[i] - b * sinv[i];
        v[i + half] = b * cosv[i] + a * sinv[i];
    }
}

}  // namespace

// ---- hyper-connections ----------------------------------------------------------------------------------
// Qwen4MoeTextGatedResidual.forward

void op_hc_read(const Hparams &hp, const HcW &w, int B, const float *H, float *x, float *inject) {
    const int hid = hp.hidden, hc = hp.hc, lr = hp.hc_lowrank;
    const size_t hh = static_cast<size_t>(hp.hh());
    const float fhc = static_cast<float>(hc);
    std::vector<float> normed(static_cast<size_t>(B) * hh), d(static_cast<size_t>(B) * lr), u(static_cast<size_t>(B) * hh);

    for (int b = 0; b < B; ++b) rms_norm(H + b * hh, w.norm1p.data(), false, hc, hid, hp.eps, normed.data() + b * hh);
    linear(w.down, 0, B, normed.data(), hh, d.data(), static_cast<size_t>(lr));
    for (float &v : d) v = siluf(v / fhc);
    linear(w.up, 0, B, d.data(), static_cast<size_t>(lr), u.data(), hh);
    for (int b = 0; b < B; ++b) {
        const float *ub = u.data() + b * hh, *nb = normed.data() + b * hh;
        float *xb = x + static_cast<size_t>(b) * hid;
        for (int j = 0; j < hid; ++j) {
            float s = 0.0f;
            for (int st = 0; st < hc; ++st) s += sigmoidf(ub[st * hid + j]) * nb[st * hid + j];
            xb[j] = s / fhc;
        }
    }
    if (inject) {
        linear(w.inject, 0, B, normed.data(), hh, inject, static_cast<size_t>(hc));
        for (size_t i = 0, n = static_cast<size_t>(B) * hc; i < n; ++i) inject[i] = 2.0f * sigmoidf(inject[i] / fhc);
    }
}

void op_hc_write(const Hparams &hp, int B, const float *y, const float *inject, float *H) {
    const int hid = hp.hidden, hc = hp.hc;
    for (int b = 0; b < B; ++b) {
        const float *yb = y + static_cast<size_t>(b) * hid;
        for (int st = 0; st < hc; ++st) {
            const float wgt = inject[static_cast<size_t>(b) * hc + st];
            float *h = H + (static_cast<size_t>(b) * hc + st) * hid;
            for (int j = 0; j < hid; ++j) h[j] += yb[j] * wgt;
        }
    }
}

// ---- Gated DeltaNet -------------------------------------------------------------------------------------
// Qwen4MoeTextGatedDeltaNet.forward with torch_recurrent_gated_delta_rule.
//
// The official code walks the positions one by one and rewrites the state at each. Here the state is read only:
// with a_j = exp(g_j) and S0 the state before the block, the state after position j is
//     S_j = (a_1 .. a_j) S0 + sum over i <= j of (a_{i+1} .. a_j) k_i (x) delta_i
// so what a position reads from the state is a read of S0 plus terms of the earlier positions of the block:
//     kv_mem_j = (a_1..a_j) S0^T k_j + sum_{i<j} (a_{i+1}..a_j) (k_i . k_j) delta_i
//     delta_j  = (v_j - kv_mem_j) * beta_j
//     out_j    = (a_1..a_j) S0^T q_j + sum_{i<j} (a_{i+1}..a_j) (k_i . q_j) delta_i + (k_j . q_j) delta_j
// The block returns (a_j, k_j, delta_j) for each position; deltanet_apply applies them to the state for the
// positions that are kept.

void op_deltanet(const Hparams &hp, const DeltaW &w, int B, const float *x, const DeltaBlock &io, float *y) {
    const int hid = hp.hidden, K = hp.lin_conv_k, Hk = hp.lin_hk, Hv = hp.lin_hv, Dk = hp.lin_dk, Dv = hp.lin_dv;
    const int rep = Hv / Hk;
    const size_t key_dim = static_cast<size_t>(Hk) * Dk, val_dim = static_cast<size_t>(Hv) * Dv;
    const size_t conv_dim = 2 * key_dim + val_dim;
    const size_t nB = static_cast<size_t>(B);

    float *conv_in = io.conv + static_cast<size_t>(K - 1) * conv_dim;
    std::vector<float> z(nB * val_dim), beta(nB * Hv), araw(nB * Hv), qkv(nB * conv_dim);
    linear(w.in_qkv, 0, B, x, static_cast<size_t>(hid), conv_in, conv_dim);
    linear(w.in_z, 0, B, x, static_cast<size_t>(hid), z.data(), val_dim);
    linear(w.in_b, 0, B, x, static_cast<size_t>(hid), beta.data(), static_cast<size_t>(Hv));
    linear(w.in_a, 0, B, x, static_cast<size_t>(hid), araw.data(), static_cast<size_t>(Hv));

    // Causal depthwise convolution over the positions, then SiLU: out[t] = silu(sum_j w[j] * in[t - (K-1-j)]).
    for (size_t b = 0; b < nB; ++b) {
        float *o = qkv.data() + b * conv_dim;
        for (size_t c = 0; c < conv_dim; ++c) {
            const float *wc = w.conv.data() + c * static_cast<size_t>(K);
            float s = 0.0f;
            for (int j = 0; j < K; ++j) s += wc[j] * io.conv[(b + static_cast<size_t>(j)) * conv_dim + c];
            o[c] = siluf(s);
        }
    }

    // Queries and keys: L2 norm per head (eps 1e-6 inside the root); queries also divided by sqrt(Dk).
    const float q_div = std::sqrt(static_cast<float>(Dk));
    std::vector<float> q(nB * key_dim);
    for (size_t b = 0; b < nB; ++b) {
        const float *src_q = qkv.data() + b * conv_dim, *src_k = src_q + key_dim;
        for (int h = 0; h < Hk; ++h) {
            const float *sq = src_q + static_cast<size_t>(h) * Dk, *sk = src_k + static_cast<size_t>(h) * Dk;
            float *dq = q.data() + b * key_dim + static_cast<size_t>(h) * Dk;
            float *dk = io.k + b * key_dim + static_cast<size_t>(h) * Dk;
            const float rq = 1.0f / std::sqrt(dot(sq, sq, static_cast<size_t>(Dk)) + 1e-6f);
            const float rk = 1.0f / std::sqrt(dot(sk, sk, static_cast<size_t>(Dk)) + 1e-6f);
            for (int i = 0; i < Dk; ++i) {
                dq[i] = (sq[i] * rq) / q_div;
                dk[i] = sk[i] * rk;
            }
        }
        for (int h = 0; h < Hv; ++h) {
            const float g = -std::exp(w.A_log[static_cast<size_t>(h)]) *
                            softplusf(araw[b * Hv + h] + w.dt_bias[static_cast<size_t>(h)]);
            io.decay[b * Hv + h] = std::exp(g);
            beta[b * Hv + h] = sigmoidf(beta[b * Hv + h]);
        }
    }

    // Products between the positions of the block, per key head: kk[i, j] = k_i . k_j, kq[i, j] = k_i . q_j (i <= j).
    std::vector<float> kk(static_cast<size_t>(Hk) * nB * nB), kq(static_cast<size_t>(Hk) * nB * nB);
    for (int h = 0; h < Hk; ++h) {
        for (size_t i = 0; i < nB; ++i) {
            const float *ki = io.k + i * key_dim + static_cast<size_t>(h) * Dk;
            for (size_t j = i; j < nB; ++j) {
                const size_t at = (static_cast<size_t>(h) * nB + i) * nB + j;
                kk[at] = dot(ki, io.k + j * key_dim + static_cast<size_t>(h) * Dk, static_cast<size_t>(Dk));
                kq[at] = dot(ki, q.data() + j * key_dim + static_cast<size_t>(h) * Dk, static_cast<size_t>(Dk));
            }
        }
    }

    std::vector<float> core(nB * val_dim), P(nB * Dv), R(nB * Dv), wgt(nB), kv_mem(static_cast<size_t>(Dv));
    for (int h = 0; h < Hv; ++h) {
        const int hk = h / rep;                                           // the key head this value head reads
        const float *S = io.S + static_cast<size_t>(h) * Dk * Dv;
        // What each position reads from the state before the block: P_j = S0^T k_j, R_j = S0^T q_j.
        std::fill(P.begin(), P.end(), 0.0f);
        std::fill(R.begin(), R.end(), 0.0f);
        for (size_t j = 0; j < nB; ++j) {
            const float *kj = io.k + j * key_dim + static_cast<size_t>(hk) * Dk;
            const float *qj = q.data() + j * key_dim + static_cast<size_t>(hk) * Dk;
            float *Pj = P.data() + j * Dv, *Rj = R.data() + j * Dv;
            for (int i = 0; i < Dk; ++i) {
                const float *Si = S + static_cast<size_t>(i) * Dv;
                const float ki = kj[i], qi = qj[i];
                for (int v = 0; v < Dv; ++v) {
                    Pj[v] += Si[v] * ki;
                    Rj[v] += Si[v] * qi;
                }
            }
        }
        float acum = 1.0f;                                                // a_1 .. a_j
        for (size_t j = 0; j < nB; ++j) {
            const float a = io.decay[j * Hv + h], bt = beta[j * Hv + h];
            acum = j == 0 ? a : acum * a;
            for (size_t i = 0; i < j; ++i) wgt[i] *= a;                    // a_{i+1} .. a_j
            const float *vj = qkv.data() + j * conv_dim + 2 * key_dim + static_cast<size_t>(h) * Dv;
            const float *Pj = P.data() + j * Dv, *Rj = R.data() + j * Dv;
            float *dj = io.delta + j * val_dim + static_cast<size_t>(h) * Dv;
            float *oj = core.data() + j * val_dim + static_cast<size_t>(h) * Dv;
            for (int v = 0; v < Dv; ++v) {
                kv_mem[static_cast<size_t>(v)] = acum * Pj[v];
                oj[v] = acum * Rj[v];
            }
            for (size_t i = 0; i < j; ++i) {
                const size_t at = (static_cast<size_t>(hk) * nB + i) * nB + j;
                const float ck = wgt[i] * kk[at], cq = wgt[i] * kq[at];
                const float *di = io.delta + i * val_dim + static_cast<size_t>(h) * Dv;
                for (int v = 0; v < Dv; ++v) {
                    kv_mem[static_cast<size_t>(v)] += ck * di[v];
                    oj[v] += cq * di[v];
                }
            }
            const float cqq = kq[(static_cast<size_t>(hk) * nB + j) * nB + j];
            for (int v = 0; v < Dv; ++v) {
                dj[v] = (vj[v] - kv_mem[static_cast<size_t>(v)]) * bt;
                oj[v] += cqq * dj[v];
            }
            wgt[j] = 1.0f;
        }
    }

    // Qwen4MoeTextRMSNormGated per value head (plain weight, gate through sigmoid or SiLU), then out_proj.
    for (size_t b = 0; b < nB; ++b) {
        for (int h = 0; h < Hv; ++h) {
            float *c = core.data() + b * val_dim + static_cast<size_t>(h) * Dv;
            const float *zz = z.data() + b * val_dim + static_cast<size_t>(h) * Dv;
            const float var = dot(c, c, static_cast<size_t>(Dv)) / static_cast<float>(Dv);
            const float r = 1.0f / std::sqrt(var + hp.eps);
            for (int v = 0; v < Dv; ++v) {
                const float gate = hp.lin_gate_sigmoid ? sigmoidf(zz[v]) : siluf(zz[v]);
                c[v] = (w.norm_w[static_cast<size_t>(v)] * (c[v] * r)) * gate;
            }
        }
    }
    linear(w.out, 0, B, core.data(), val_dim, y, static_cast<size_t>(hid));
}

void deltanet_apply(const Hparams &hp, const float *decay, const float *k, const float *delta, float *S) {
    const int Hk = hp.lin_hk, Hv = hp.lin_hv, Dk = hp.lin_dk, Dv = hp.lin_dv, rep = Hv / Hk;
    for (int h = 0; h < Hv; ++h) {
        const float a = decay[h];
        const float *kh = k + static_cast<size_t>(h / rep) * Dk;
        const float *dh = delta + static_cast<size_t>(h) * Dv;
        float *Sh = S + static_cast<size_t>(h) * Dk * Dv;
        for (int i = 0; i < Dk; ++i) {
            float *Si = Sh + static_cast<size_t>(i) * Dv;
            const float ki = kh[i];
            for (int v = 0; v < Dv; ++v) Si[v] = Si[v] * a + ki * dh[v];
        }
    }
}

// ---- Qwen Sparse Attention ------------------------------------------------------------------------------
// Qwen4MoeTextAttention.forward, Qwen4MoeTextQSAIndexer.forward, select_compression_indices and
// select_topk_indices(deterministic=True).

void indexer_scores(const Hparams &hp, const float *q, const float *group_keys, int64_t n_groups, float *scores) {
    const size_t di = static_cast<size_t>(hp.idx_head_dim);
    const float div = std::sqrt(static_cast<float>(hp.idx_head_dim));
    for (int64_t g = 0; g < n_groups; ++g) {
        const float *key = group_keys + static_cast<size_t>(g) * di;
        float s = 0.0f;
        for (int h = 0; h < hp.idx_heads; ++h) {
            const float d = dot(q + static_cast<size_t>(h) * di, key, di);
            if (d > 0.0f) s += d;                                         // relu
        }
        scores[g] = s / div;
    }
}

int64_t stable_topk(const float *scores, int64_t n, int64_t k, int64_t *out) {
    if (k > n) k = n;
    if (k <= 0) return 0;
    std::vector<int64_t> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), int64_t(0));
    if (k < n) {
        // A stable sort by falling score: among equal scores the lower index comes first. NaN counts as the
        // highest score, as in torch.sort.
        auto key = [scores](int64_t i) {
            const float s = scores[i];
            return std::isnan(s) ? std::numeric_limits<float>::infinity() : s;
        };
        auto before = [&key](int64_t a, int64_t b) {
            const float sa = key(a), sb = key(b);
            return sa > sb || (sa == sb && a < b);
        };
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), before);
        std::sort(idx.begin(), idx.begin() + k);
    }
    std::copy(idx.begin(), idx.begin() + k, out);
    return k;
}

void op_sparse_attn(const Hparams &hp, const AttnW &w, int B, const float *x, const SparseBlock &io, float *y) {
    const int hid = hp.hidden, nh = hp.n_heads, nkv = hp.n_kv_heads, hd = hp.head_dim;
    const int ih = hp.idx_heads, ratio = hp.idx_ratio;
    const size_t di = static_cast<size_t>(hp.idx_head_dim), shd = static_cast<size_t>(hd);
    const size_t kv_dim = static_cast<size_t>(nkv) * shd, q_dim = static_cast<size_t>(nh) * shd;
    const size_t half = hp.inv_freq.size();
    const size_t nB = static_cast<size_t>(B);
    const int64_t pos0 = io.pos0;
    const int kv_rep = nh / nkv;

    // Rotation angles of each block position.
    std::vector<float> cosv(nB * half), sinv(nB * half);
    for (size_t b = 0; b < nB; ++b)
        rope_angles(hp, pos0 + static_cast<int64_t>(b), cosv.data() + b * half, sinv.data() + b * half);

    // Queries and output gates: q_proj gives, per head, [query (hd) | gate (hd)].
    std::vector<float> qg(nB * q_dim * 2), q(nB * q_dim), gate(nB * q_dim);
    linear(w.q, 0, B, x, static_cast<size_t>(hid), qg.data(), q_dim * 2);
    for (size_t b = 0; b < nB; ++b) {
        for (int h = 0; h < nh; ++h) {
            const float *src = qg.data() + (b * nh + static_cast<size_t>(h)) * 2 * shd;
            float *qh = q.data() + (b * nh + static_cast<size_t>(h)) * shd;
            rms_norm(src, w.q_norm1p.data(), true, 1, hd, hp.eps, qh);
            rope_apply(qh, cosv.data() + b * half, sinv.data() + b * half, half);
            std::memcpy(gate.data() + (b * nh + static_cast<size_t>(h)) * shd, src + shd, shd * sizeof(float));
        }
    }

    // Keys (RMS norm per head, then rotation) and values of the block tokens, written after the stored ones.
    float *Kb = io.K + static_cast<size_t>(pos0) * kv_dim, *Vb = io.V + static_cast<size_t>(pos0) * kv_dim;
    linear(w.k, 0, B, x, static_cast<size_t>(hid), Kb, kv_dim);
    linear(w.v, 0, B, x, static_cast<size_t>(hid), Vb, kv_dim);
    for (size_t b = 0; b < nB; ++b) {
        for (int h = 0; h < nkv; ++h) {
            float *kh = Kb + b * kv_dim + static_cast<size_t>(h) * shd;
            rms_norm(kh, w.k_norm1p.data(), true, 1, hd, hp.eps, kh);
            rope_apply(kh, cosv.data() + b * half, sinv.data() + b * half, half);
        }
    }

    // Indexer: per token ih queries (RMS norm, rotation) and one raw key.
    const size_t n_tail = static_cast<size_t>(pos0 % ratio);
    std::vector<float> iqk(nB * (static_cast<size_t>(ih) + 1) * di), iq(nB * ih * di);
    linear(w.idx_qk, 0, B, x, static_cast<size_t>(hid), iqk.data(), (static_cast<size_t>(ih) + 1) * di);
    for (size_t b = 0; b < nB; ++b) {
        const float *src = iqk.data() + b * (static_cast<size_t>(ih) + 1) * di;
        for (int h = 0; h < ih; ++h) {
            float *dst = iq.data() + (b * ih + static_cast<size_t>(h)) * di;
            rms_norm(src + static_cast<size_t>(h) * di, w.idx_q_norm1p.data(), true, 1, hp.idx_head_dim, hp.eps, dst);
            rope_apply(dst, cosv.data() + b * half, sinv.data() + b * half, half);
        }
        std::memcpy(io.raw_keys + (n_tail + b) * di, src + static_cast<size_t>(ih) * di, di * sizeof(float));
    }

    // Keys of the groups that become complete inside the block: mean of the raw keys of the group's tokens,
    // RMS norm, rotation at the position of the group's first token.
    const int64_t g0 = pos0 / ratio, g1 = (pos0 + B) / ratio;
    {
        std::vector<float> mean(di), gcos(half), gsin(half);
        for (int64_t g = g0; g < g1; ++g) {
            const float *rows = io.raw_keys + static_cast<size_t>(g - g0) * ratio * di;   // row 0 = token g0 * ratio
            for (size_t c = 0; c < di; ++c) {
                float s = 0.0f;
                for (int r = 0; r < ratio; ++r) s += rows[static_cast<size_t>(r) * di + c];
                mean[c] = s / static_cast<float>(ratio);
            }
            float *gk = io.group_keys + static_cast<size_t>(g) * di;
            rms_norm(mean.data(), w.idx_k_norm1p.data(), true, 1, hp.idx_head_dim, hp.eps, gk);
            rope_angles(hp, g * ratio, gcos.data(), gsin.data());
            rope_apply(gk, gcos.data(), gsin.data(), half);
        }
    }

    // Per query: choose the groups, then attend to their tokens and to the tokens of the unfinished group.
    const int64_t group_budget = hp.idx_budget / ratio;
    const float scaling = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    std::vector<float> scores, att, out(nB * q_dim);
    std::vector<int64_t> groups, toks;
    for (size_t b = 0; b < nB; ++b) {
        const int64_t p = pos0 + static_cast<int64_t>(b);
        const int64_t complete = (p + 1) / ratio;       // groups whose tokens are all at positions <= p
        groups.resize(static_cast<size_t>(std::min(group_budget, complete)));
        if (complete > group_budget) {
            scores.resize(static_cast<size_t>(complete));
            indexer_scores(hp, iq.data() + b * ih * di, io.group_keys, complete, scores.data());
            stable_topk(scores.data(), complete, group_budget, groups.data());
        } else {
            std::iota(groups.begin(), groups.end(), int64_t(0));   // every complete group fits in the budget
        }
        toks.clear();
        for (int64_t g : groups)
            for (int r = 0; r < ratio; ++r) toks.push_back(g * ratio + r);
        for (int64_t t = complete * ratio; t <= p; ++t) toks.push_back(t);   // the unfinished group, the query included

        att.resize(toks.size());
        for (int h = 0; h < nh; ++h) {
            const size_t kvh = static_cast<size_t>(h / kv_rep) * shd;
            const float *qh = q.data() + (b * nh + static_cast<size_t>(h)) * shd;
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < toks.size(); ++j) {
                att[j] = dot(qh, io.K + static_cast<size_t>(toks[j]) * kv_dim + kvh, shd) * scaling;
                if (att[j] > mx) mx = att[j];
            }
            float sum = 0.0f;
            for (size_t j = 0; j < toks.size(); ++j) {
                att[j] = std::exp(att[j] - mx);
                sum += att[j];
            }
            float *oh = out.data() + (b * nh + static_cast<size_t>(h)) * shd;
            std::fill(oh, oh + shd, 0.0f);
            for (size_t j = 0; j < toks.size(); ++j) {
                const float wj = att[j] / sum;
                const float *vj = io.V + static_cast<size_t>(toks[j]) * kv_dim + kvh;
                for (size_t d = 0; d < shd; ++d) oh[d] += wj * vj[d];
            }
        }
    }

    for (size_t i = 0; i < out.size(); ++i) out[i] *= sigmoidf(gate[i]);
    linear(w.o, 0, B, out.data(), q_dim, y, static_cast<size_t>(hid));
}

// ---- mixture of experts ---------------------------------------------------------------------------------
// Qwen4MoeTextTopKRouter, Qwen4MoeTextExperts, Qwen4MoeTextSparseMoeBlock

void moe_route(const Hparams &hp, const MoeW &w, int B, const float *x, int32_t *experts, float *weights) {
    const int ne = hp.n_experts, tk = hp.top_k;
    std::vector<float> probs(static_cast<size_t>(B) * ne);
    std::vector<int32_t> idx(static_cast<size_t>(ne));
    linear(w.router, 0, B, x, static_cast<size_t>(hp.hidden), probs.data(), static_cast<size_t>(ne));
    for (int b = 0; b < B; ++b) {
        float *p = probs.data() + static_cast<size_t>(b) * ne;
        float mx = p[0];
        for (int e = 1; e < ne; ++e) mx = std::max(mx, p[e]);
        float sum = 0.0f;
        for (int e = 0; e < ne; ++e) {
            p[e] = std::exp(p[e] - mx);
            sum += p[e];
        }
        for (int e = 0; e < ne; ++e) p[e] /= sum;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + tk, idx.end(),
                          [p](int32_t a, int32_t c) { return p[a] > p[c] || (p[a] == p[c] && a < c); });
        float total = 0.0f;
        for (int s = 0; s < tk; ++s) {
            experts[static_cast<size_t>(b) * tk + s] = idx[static_cast<size_t>(s)];
            weights[static_cast<size_t>(b) * tk + s] = p[idx[static_cast<size_t>(s)]];
            total += p[idx[static_cast<size_t>(s)]];
        }
        if (hp.norm_topk)
            for (int s = 0; s < tk; ++s) weights[static_cast<size_t>(b) * tk + s] /= total;
    }
}

void moe_experts(const Hparams &hp, const MoeW &w, int B, const float *x, const int32_t *experts, const float *weights,
                 float *y) {
    const int ne = hp.n_experts, tk = hp.top_k;
    const size_t hid = static_cast<size_t>(hp.hidden), mi = static_cast<size_t>(hp.moe_inter);
    const size_t n_pairs = static_cast<size_t>(B) * static_cast<size_t>(tk);

    // The (token, slot) pairs of each expert: every expert runs once, on all of its tokens.
    std::vector<int> start(static_cast<size_t>(ne) + 1, 0);
    for (size_t i = 0; i < n_pairs; ++i) ++start[static_cast<size_t>(experts[i]) + 1];
    for (int e = 0; e < ne; ++e) start[static_cast<size_t>(e) + 1] += start[static_cast<size_t>(e)];
    std::vector<int> fill(start.begin(), start.end() - 1), pair(n_pairs);
    for (size_t i = 0; i < n_pairs; ++i) pair[static_cast<size_t>(fill[static_cast<size_t>(experts[i])]++)] = static_cast<int>(i);

    std::vector<float> rows(n_pairs * hid), xs, gu, hmid, o;      // rows[token, slot] = output of that slot's expert
    for (int e = 0; e < ne; ++e) {
        const int n = start[static_cast<size_t>(e) + 1] - start[static_cast<size_t>(e)];
        if (n == 0) continue;
        const int *pe = pair.data() + start[static_cast<size_t>(e)];
        xs.resize(static_cast<size_t>(n) * hid);
        gu.resize(static_cast<size_t>(n) * 2 * mi);
        hmid.resize(static_cast<size_t>(n) * mi);
        o.resize(static_cast<size_t>(n) * hid);
        for (int t = 0; t < n; ++t)
            std::memcpy(xs.data() + static_cast<size_t>(t) * hid, x + static_cast<size_t>(pe[t] / tk) * hid, hid * sizeof(float));
        linear(w.gate_up, static_cast<uint64_t>(e), n, xs.data(), hid, gu.data(), 2 * mi);
        for (int t = 0; t < n; ++t) {
            const float *g = gu.data() + static_cast<size_t>(t) * 2 * mi;   // [gate (mi) | up (mi)]
            float *hm = hmid.data() + static_cast<size_t>(t) * mi;
            for (size_t j = 0; j < mi; ++j) hm[j] = siluf(g[j]) * g[mi + j];
        }
        linear(w.down, static_cast<uint64_t>(e), n, hmid.data(), mi, o.data(), hid);
        for (int t = 0; t < n; ++t)
            std::memcpy(rows.data() + static_cast<size_t>(pe[t]) * hid, o.data() + static_cast<size_t>(t) * hid, hid * sizeof(float));
    }

    // The weighted sum over the slots, in slot order (the official default implementation: _weighted_sum).
    for (int b = 0; b < B; ++b) {
        float *yb = y + static_cast<size_t>(b) * hid;
        for (int s = 0; s < tk; ++s) {
            const float wgt = weights[static_cast<size_t>(b) * tk + s];
            const float *r = rows.data() + (static_cast<size_t>(b) * tk + s) * hid;
            if (s == 0) {
                for (size_t j = 0; j < hid; ++j) yb[j] = r[j] * wgt;
            } else {
                for (size_t j = 0; j < hid; ++j) yb[j] += r[j] * wgt;
            }
        }
    }
}

void moe_shared(const Hparams &hp, const MoeW &w, int B, const float *x, float *y) {
    const size_t hid = static_cast<size_t>(hp.hidden), si = static_cast<size_t>(hp.shared_inter), nB = static_cast<size_t>(B);
    std::vector<float> g(nB * si), u(nB * si), o(nB * hid), sg(nB);
    linear(w.sh_gate, 0, B, x, hid, g.data(), si);
    linear(w.sh_up, 0, B, x, hid, u.data(), si);
    for (size_t i = 0; i < g.size(); ++i) g[i] = siluf(g[i]) * u[i];
    linear(w.sh_down, 0, B, g.data(), si, o.data(), hid);
    linear(w.shared_gate, 0, B, x, hid, sg.data(), 1);
    for (size_t b = 0; b < nB; ++b) {
        const float s = sigmoidf(sg[b]);
        for (size_t j = 0; j < hid; ++j) y[b * hid + j] += s * o[b * hid + j];
    }
}

void op_moe(const Hparams &hp, const MoeW &w, int B, const float *x, float *y) {
    std::vector<int32_t> experts(static_cast<size_t>(B) * hp.top_k);
    std::vector<float> weights(static_cast<size_t>(B) * hp.top_k);
    moe_route(hp, w, B, x, experts.data(), weights.data());
    moe_experts(hp, w, B, x, experts.data(), weights.data(), y);
    moe_shared(hp, w, B, x, y);
}

// ---- n-gram embedding -----------------------------------------------------------------------------------
// Qwen4MoeTextNGramEmbedding.forward (the hash) and Qwen4MoeTextPLELayer.forward

void ple_ngram_ids(const Hparams &hp, const PleW &w, const int32_t *tokens, int B, int64_t *ids) {
    const int ctx = hp.ngram_ctx(), hpn = hp.heads_per_ngram, n_heads = hp.ngram_heads();
    const int64_t eos = hp.ple_eos;
    std::vector<int64_t> shifted(static_cast<size_t>(hp.ngram_size));
    for (int b = 0; b < B; ++b) {
        const int32_t *cur = tokens + ctx + b;
        // shifted[s] = the token s positions back; from the first EOS on the way back (or the sequence start,
        // which the context holds as EOS) everything further back reads as EOS.
        shifted[0] = cur[0];
        bool cut = false;
        for (int s = 1; s < hp.ngram_size; ++s) {
            if (!cut && cur[-s] == eos) cut = true;
            shifted[static_cast<size_t>(s)] = cut ? eos : cur[-s];
        }
        for (int n = 2; n <= hp.ngram_size; ++n) {
            // 64-bit wrapping products, XOR, then the non-negative remainder by the (prime) head size.
            uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(w.mult[0]);
            for (int s = 1; s < n; ++s)
                mixed ^= static_cast<uint64_t>(shifted[static_cast<size_t>(s)]) * static_cast<uint64_t>(w.mult[static_cast<size_t>(s)]);
            const int64_t m = static_cast<int64_t>(mixed);
            for (int j = 0; j < hpn; ++j) {
                const size_t head = static_cast<size_t>((n - 2) * hpn + j);
                int64_t r = m % w.head_size[head];
                if (r < 0) r += w.head_size[head];
                ids[static_cast<size_t>(b) * n_heads + head] = r + w.head_offset[head];
            }
        }
    }
}

void op_ple(const Hparams &hp, const PleW &w, int B, const float *emb, const float *H, float *conv, float *out) {
    const int hid = hp.hidden, hc = hp.hc, K = hp.ple_conv_k, dil = hp.ple_dilation;
    const size_t hh = static_cast<size_t>(hp.hh()), pd = static_cast<size_t>(hp.ple_dim), nB = static_cast<size_t>(B);
    const size_t shid = static_cast<size_t>(hid);
    const float gate_div = std::sqrt(static_cast<float>(hid));
    float *cin = conv + static_cast<size_t>(hp.ple_hist()) * hh;

    std::vector<float> key(nB * hh), value(nB * shid), qn(hh);
    linear(w.key_proj, 0, B, emb, pd, key.data(), hh);
    linear(w.value_proj, 0, B, emb, pd, value.data(), shid);
    for (size_t b = 0; b < nB; ++b) {
        float *kb = key.data() + b * hh, *ob = out + b * hh;
        const float *vb = value.data() + b * shid;
        rms_norm(kb, w.norm_key1p.data(), false, hc, hid, hp.eps, kb);
        rms_norm(H + b * hh, w.norm_query1p.data(), false, hc, hid, hp.eps, qn.data());
        for (int st = 0; st < hc; ++st) {
            float gate = dot(kb + static_cast<size_t>(st) * shid, qn.data() + static_cast<size_t>(st) * shid, shid) / gate_div;
            const float mag = std::sqrt(std::max(std::fabs(gate), 1e-6f));
            gate = gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f);         // sqrt(max(|g|, 1e-6)) * sign(g)
            const float sg = sigmoidf(gate);
            float *os = ob + static_cast<size_t>(st) * shid;
            for (size_t j = 0; j < shid; ++j) os[j] = sg * vb[j];           // the gated value
        }
        rms_norm(ob, w.norm_conv1p.data(), false, hc, hid, hp.eps, cin + b * hh);   // input of the convolution
    }
    // Dilated causal depthwise convolution over the positions, SiLU, added to the gated value:
    // conv_out[t] = sum_j w[j] * in[t - (K-1-j) * dilation].
    for (size_t b = 0; b < nB; ++b) {
        float *ob = out + b * hh;
        for (size_t c = 0; c < hh; ++c) {
            const float *wc = w.conv.data() + c * static_cast<size_t>(K);
            float s = 0.0f;
            for (int j = 0; j < K; ++j) s += wc[j] * conv[(b + static_cast<size_t>(j) * dil) * hh + c];
            ob[c] += siluf(s);
        }
    }
}

// ---- final mixer + LM head ------------------------------------------------------------------------------

void op_final_head(const Hparams &hp, const HcW &mixer, const MatView &lm_head, int B, const float *H, float *logits) {
    std::vector<float> x(static_cast<size_t>(B) * hp.hidden);
    op_hc_read(hp, mixer, B, H, x.data(), nullptr);
    linear(lm_head, 0, B, x.data(), static_cast<size_t>(hp.hidden), logits, static_cast<size_t>(hp.vocab));
}

}  // namespace q4
