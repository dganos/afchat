// q4g_nodes_twin.cpp: the twins of the nodes of q4g_nodes.h: plain host loops over the argument structs of the
// kernels, with the pointers into host memory. A twin states the arithmetic of its node operation by operation;
// the node (on the device or on the emulator) must give the same bits. Build with -ffp-contract=off.
// The weights of a tiled matrix are read from the packed bytes, one tile (16 rows) at a time.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "q4g_dflash2_nodes.h"
#include "q4g_math.h"
#include "q4g_nodes.h"
#include "q4g_tiles.h"
#include "q4g_twin.h"

namespace q4g {
namespace {

// The lane sum of q4g_nodes.h over n terms: add(i, s) gives the partial sum s with term i added.
template <typename Add>
float lane_sum(int n, Add add) {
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

// The run sum of q4g_nodes.h (the attend node) over n <= 256 terms: lane l adds the terms 8 l .. 8 l + 7.
template <typename Add>
float run_sum(int n, Add add) {
    float s[32];
    for (int l = 0; l < 32; ++l) {
        s[l] = 0.f;
        for (int i = 8 * l; i < 8 * l + 8 && i < n; ++i) s[l] = add(i, s[l]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = s[l] + s[l ^ o];
        std::memcpy(s, next, sizeof s);
    }
    return s[0];
}

// The scale and the planes of vector `vector` of `out` from its n values x.
void write_planes(const float *x, int n, const q4g_planes_out &out, int vector) {
    if (out.sx == nullptr) return;
    std::vector<int32_t> xi(static_cast<size_t>(n));
    twin_quantize(x, n, xi.data(), &out.sx[vector]);
    if (out.s4 != nullptr) twin_planes(xi.data(), n, PLANES_S4, out.s4 + static_cast<size_t>(vector) * n);
    if (out.s8 != nullptr) twin_planes(xi.data(), n, PLANES_S8, out.s8 + static_cast<size_t>(vector) * n);
}

// One matrix of a tiled part against n_vec vectors: vector m reads input in[m] and writes output out[m].
void tiled_matrix(const q4g_lin_part &p, const uint8_t *tiles, int n_vec, const int *in, const int *out) {
    const bool four = p.kind == LIN_I4T;
    const int mode = four ? PLANES_S4 : PLANES_S8, n_groups = p.cols / I4T_GROUP_COLS;
    const size_t cols = static_cast<size_t>(p.cols);
    const size_t tile_bytes = static_cast<size_t>(n_groups) * (four ? I4T_RECORD_BYTES : I8T_RECORD_BYTES);
    std::vector<int32_t> xi(n_vec * cols);
    std::vector<float> sx(static_cast<size_t>(n_vec)), y(static_cast<size_t>(n_vec) * TILE_ROWS);
    for (int m = 0; m < n_vec; ++m) {
        twin_unplanes(static_cast<const uint32_t *>(p.in) + in[m] * cols, p.cols, mode, &xi[m * cols]);
        sx[static_cast<size_t>(m)] = p.sx[in[m]];
    }
    std::vector<int8_t> q(TILE_ROWS * cols);
    std::vector<uint16_t> scales(static_cast<size_t>(TILE_ROWS) * n_groups);
    for (int T = 0; T < tile_count(p.rows); ++T) {
        const int rows = std::min(TILE_ROWS, p.rows - TILE_ROWS * T);
        const uint8_t *data = tiles + T * tile_bytes;
        if (four) {
            unpack_i4t(data, rows, p.cols, q.data(), scales.data());
            twin_lin_tc4(q.data(), scales.data(), rows, p.cols, xi.data(), sx.data(), n_vec, p.segs, y.data());
        } else {
            unpack_i8t(data, rows, p.cols, q.data(), scales.data());
            twin_lin_tc8(q.data(), scales.data(), rows, p.cols, xi.data(), sx.data(), n_vec, p.segs, y.data());
        }
        for (int m = 0; m < n_vec; ++m)
            std::memcpy(p.y + static_cast<size_t>(out[m]) * p.rows + TILE_ROWS * T, &y[static_cast<size_t>(m) * rows],
                        rows * sizeof(float));
    }
}

}  // namespace

void twin_linear(const q4g_lin_args &a) {
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_lin_part &p = a.part[k];
        if (p.kind == LIN_F16) {
            twin_lin_f16(static_cast<const uint16_t *>(p.w), p.rows, p.cols, static_cast<const float *>(p.in), p.n_vec, p.y, p.segs);
            continue;
        }
        int in[MAX_VEC], out[MAX_VEC];
        if (p.list == nullptr) {
            for (int m = 0; m < p.n_vec; ++m) in[m] = out[m] = m;
            tiled_matrix(p, static_cast<const uint8_t *>(p.w), p.n_vec, in, out);
            continue;
        }
        for (int e = 0; e < p.list[0]; ++e) {
            const int32_t *entry = p.list + 1 + e * LIST_ENTRY_INTS;
            for (int m = 0; m < entry[1]; ++m) {
                out[m] = entry[2 + m];
                in[m] = out[m] >> p.in_shift;
            }
            tiled_matrix(p, static_cast<const uint8_t *>(p.w) + entry[0] * p.w_stride, entry[1], in, out);
        }
    }
}

void twin_write(const q4g_write_args &a) {
    if (a.mode == WRITE_NONE) return;
    const size_t hid = static_cast<size_t>(a.hid);
    for (int p = 0; p < a.n_pos; ++p) {
        float *y = a.y + p * hid;
        if (a.mode == WRITE_MOE) {
            const float gate = q4g_sigmoid(a.gate[p]);
            for (size_t j = 0; j < hid; ++j) {
                float v = 0.f;
                for (int slot = 0; slot < TOP_K; ++slot)
                    v = std::fmaf(a.weight[p * TOP_K + slot], a.out[(static_cast<size_t>(p) * TOP_K + slot) * hid + j], v);
                y[j] = std::fmaf(gate, a.shared_out[p * hid + j], v);
            }
        }
        for (int s = 0; s < STREAMS; ++s) {
            float *h = a.h + (static_cast<size_t>(p) * STREAMS + s) * hid;
            for (size_t j = 0; j < hid; ++j) h[j] = std::fmaf(a.inject[p * STREAMS + s], y[j], h[j]);
        }
    }
}

void twin_prep_a(const q4g_prep_a_args &a) {
    twin_write(a.write);
    const int hid = a.write.hid, hh = STREAMS * hid;
    for (int p = 0; p < a.write.n_pos; ++p) {
        float *normed = a.normed + static_cast<size_t>(p) * hh;
        for (int s = 0; s < STREAMS; ++s) {
            const float *h = a.write.h + (static_cast<size_t>(p) * STREAMS + s) * hid;
            const float ms = lane_sum(hid, [h](int j, float sum) { return std::fmaf(h[j], h[j], sum); }) / static_cast<float>(hid);
            const float r = 1.f / sqrtf(ms + a.eps);
            for (int j = 0; j < hid; ++j) normed[s * hid + j] = (h[j] * r) * a.norm1p[s * hid + j];
        }
        write_planes(normed, hh, a.planes, p);
    }
}

void twin_prep_b(const q4g_prep_b_args &a) {
    for (int p = 0; p < a.n_pos; ++p) {
        const float *down = a.down + static_cast<size_t>(p) * a.rank;
        float *d = a.d + static_cast<size_t>(p) * a.rank;
        for (int i = 0; i < a.rank; ++i) d[i] = q4g_silu(0.25f * down[i]);
        write_planes(d, a.rank, a.planes, p);
        if (a.inject_raw != nullptr)
            for (int s = 0; s < STREAMS; ++s)
                a.inject[p * STREAMS + s] = 2.f * q4g_sigmoid(0.25f * a.inject_raw[p * STREAMS + s]);
    }
}

void twin_prep_c(const q4g_prep_c_args &a) {
    const size_t hid = static_cast<size_t>(a.hid);
    for (int p = 0; p < a.n_pos; ++p) {
        const float *u = a.u + p * STREAMS * hid, *normed = a.normed + p * STREAMS * hid;
        float *x = a.x + p * hid;
        for (size_t j = 0; j < hid; ++j) {
            float acc = 0.f;
            for (int s = 0; s < STREAMS; ++s) acc = std::fmaf(q4g_sigmoid(u[s * hid + j]), normed[s * hid + j], acc);
            x[j] = 0.25f * acc;
        }
        write_planes(x, a.hid, a.planes, p);
    }
}

void twin_prep_d(const q4g_prep_d_args &a) {
    const int n = a.experts;
    std::vector<int> slot_of(static_cast<size_t>(n) * a.n_pos, -1);   // [expert][position]
    for (int p = 0; p < a.n_pos; ++p) {
        const float *logits = a.logits + static_cast<size_t>(p) * n;
        float *probs = a.probs + static_cast<size_t>(p) * n;
        uint32_t key = 0;
        for (int i = 0; i < n; ++i) key = std::max(key, q4g_order_key(logits[i]));
        const float top = q4g_key_float(key);
        for (int i = 0; i < n; ++i) probs[i] = q4g_exp(logits[i] - top);
        const float sum = lane_sum(n, [probs](int i, float s) { return s + probs[i]; });
        for (int i = 0; i < n; ++i) probs[i] = probs[i] / sum;

        int32_t *sel = a.sel + p * TOP_K;
        for (int i = 0; i < n; ++i) {
            const uint32_t mine = q4g_float_bits(probs[i]);
            int rank = 0;
            for (int k = 0; k < n; ++k) {
                const uint32_t other = q4g_float_bits(probs[k]);
                rank += (other > mine || (other == mine && k < i)) ? 1 : 0;
            }
            if (rank < TOP_K) {
                sel[rank] = i;
                slot_of[static_cast<size_t>(i) * a.n_pos + p] = rank;
            }
        }
        float total = probs[sel[0]];
        for (int r = 1; r < TOP_K; ++r) total = total + probs[sel[r]];
        for (int r = 0; r < TOP_K; ++r) a.weight[p * TOP_K + r] = probs[sel[r]] / total;
    }

    int n_entries = 0;
    for (int e = 0; e < n; ++e) {
        int32_t *entry = a.list + 1 + n_entries * LIST_ENTRY_INTS;
        int count = 0;
        for (int p = 0; p < a.n_pos; ++p) {
            const int slot = slot_of[static_cast<size_t>(e) * a.n_pos + p];
            if (slot < 0) continue;
            if (count == 0) entry[0] = e;
            entry[2 + count++] = p * TOP_K + slot;
        }
        if (count == 0) continue;
        entry[1] = count;
        ++n_entries;
    }
    a.list[0] = n_entries;

    for (int p = 0; p < a.n_pos; ++p) {
        const float *gate = a.sh_gate + static_cast<size_t>(p) * a.shared, *up = a.sh_up + static_cast<size_t>(p) * a.shared;
        float *act = a.act + static_cast<size_t>(p) * a.shared;
        for (int j = 0; j < a.shared; ++j) act[j] = q4g_silu(gate[j]) * up[j];
        write_planes(act, a.shared, a.planes, p);
    }
}

void twin_prep_e(const q4g_prep_e_args &a) {
    for (int v = 0; v < TOP_K * a.n_pos; ++v) {
        const float *gu = a.gu + static_cast<size_t>(v) * 2 * a.width;
        float *act = a.act + static_cast<size_t>(v) * a.width;
        for (int j = 0; j < a.width; ++j) act[j] = q4g_silu(gu[j]) * gu[a.width + j];
        write_planes(act, a.width, a.planes, v);
    }
}

namespace {

// Keeps the first `count` positions of a block in one layer: s [Hv][Dk][Dv], rows [..][conv_dim], and the
// update terms decay [..][Hv], k [..][key_all], delta [..][val_all] (q4g_nodes.h).
void keep_positions(const q4g_delta_sizes &d, int count, float *s, float *rows, const float *decay, const float *k, const float *delta) {
    const int hv = d.value_heads, dk = d.key_dim, dv = d.value_dim, rep = hv / d.key_heads;
    const size_t key_all = static_cast<size_t>(d.key_heads) * dk, val_all = static_cast<size_t>(hv) * dv;
    const size_t conv_dim = 2 * key_all + val_all;
    for (int p = 0; p < count; ++p)   // position after position
        for (int h = 0; h < hv; ++h)
            for (int i = 0; i < dk; ++i) {
                const float ki = k[p * key_all + (h / rep) * dk + i];
                float *row = s + (static_cast<size_t>(h) * dk + i) * dv;
                for (int j = 0; j < dv; ++j) row[j] = row[j] * decay[p * hv + h] + ki * delta[p * val_all + h * dv + j];
            }
    if (d.taps > 1) std::memmove(rows, rows + count * conv_dim, (d.taps - 1) * conv_dim * sizeof(float));
}

}  // namespace

void twin_delta(const q4g_delta_args &a) {
    const int n = a.n_pos, hv = a.sizes.value_heads, dk = a.sizes.key_dim, dv = a.sizes.value_dim, taps = a.sizes.taps;
    const int rep = hv / a.sizes.key_heads;
    const size_t key_all = static_cast<size_t>(a.sizes.key_heads) * dk, val_all = static_cast<size_t>(hv) * dv;
    const size_t conv_dim = 2 * key_all + val_all;
    // The convolution of a channel at position p, with its SiLU.
    const auto conv = [&](int p, size_t channel) {
        float sum = 0.f;
        for (int t = 0; t < taps; ++t) sum = std::fmaf(a.conv_w[channel * taps + t], a.rows[(p + t) * conv_dim + channel], sum);
        return q4g_silu(sum);
    };
    const float divisor = sqrtf(static_cast<float>(dk));
    std::vector<float> q(static_cast<size_t>(n) * dk), k(q.size()), delta(static_cast<size_t>(n) * dv), o(static_cast<size_t>(dv));
    for (int hk = 0; hk < a.sizes.key_heads; ++hk) {
        // Queries and keys of the key head, and their products.
        float kq[MAX_VEC][MAX_VEC], kk[MAX_VEC][MAX_VEC];
        for (int p = 0; p < n; ++p) {
            float *qp = &q[static_cast<size_t>(p) * dk], *kp = &k[static_cast<size_t>(p) * dk];
            for (int i = 0; i < dk; ++i) {
                qp[i] = conv(p, hk * dk + i);
                kp[i] = conv(p, key_all + hk * dk + i);
            }
            const float rq = 1.f / sqrtf(lane_sum(dk, [qp](int i, float sum) { return std::fmaf(qp[i], qp[i], sum); }) + 1e-6f);
            const float rk = 1.f / sqrtf(lane_sum(dk, [kp](int i, float sum) { return std::fmaf(kp[i], kp[i], sum); }) + 1e-6f);
            for (int i = 0; i < dk; ++i) {
                qp[i] = (qp[i] * rq) / divisor;
                kp[i] = kp[i] * rk;
            }
            std::memcpy(a.k + p * key_all + hk * dk, kp, dk * sizeof(float));
            for (int i = 0; i <= p; ++i) {
                const float *ki = &k[static_cast<size_t>(i) * dk];
                kq[i][p] = lane_sum(dk, [ki, qp](int t, float sum) { return std::fmaf(ki[t], qp[t], sum); });
                if (i < p) kk[i][p] = lane_sum(dk, [ki, kp](int t, float sum) { return std::fmaf(ki[t], kp[t], sum); });
            }
        }
        for (int h = hk * rep; h < (hk + 1) * rep; ++h) {
            const float *s = a.s + static_cast<size_t>(h) * dk * dv;
            float decay[MAX_VEC], weight[MAX_VEC];
            float all = 1.f;
            for (int p = 0; p < n; ++p) {
                const float *qp = &q[static_cast<size_t>(p) * dk], *kp = &k[static_cast<size_t>(p) * dk];
                decay[p] = q4g_exp(-(q4g_exp(a.a_log[h]) * q4g_softplus(a.a_raw[p * hv + h] + a.dt_bias[h])));
                a.decay[p * hv + h] = decay[p];
                const float beta = q4g_sigmoid(a.b_raw[p * hv + h]);
                all = p == 0 ? decay[0] : all * decay[p];
                for (int i = 0; i < p; ++i) weight[i] = weight[i] * decay[p];
                weight[p] = 1.f;
                float *dp = &delta[static_cast<size_t>(p) * dv];
                for (int j = 0; j < dv; ++j) {
                    float from_k = 0.f, from_q = 0.f;   // the read of the state: P and R
                    for (int i = 0; i < dk; ++i) {
                        float state = s[static_cast<size_t>(i) * dv + j];
                        if (a.sequential != 0)   // S after the positions before p, as the commit keeps them
                            for (int e = 0; e < p; ++e)
                                state = state * decay[e] + k[static_cast<size_t>(e) * dk + i] * delta[static_cast<size_t>(e) * dv + j];
                        from_k = std::fmaf(state, kp[i], from_k);
                        from_q = std::fmaf(state, qp[i], from_q);
                    }
                    float mem, out;
                    if (a.sequential != 0) {
                        mem = decay[p] * from_k;
                        out = decay[p] * from_q;
                    } else {
                        mem = all * from_k;
                        out = all * from_q;
                        for (int i = 0; i < p; ++i) {
                            const float di = delta[static_cast<size_t>(i) * dv + j];
                            mem = std::fmaf(weight[i] * kk[i][p], di, mem);
                            out = std::fmaf(weight[i] * kq[i][p], di, out);
                        }
                    }
                    dp[j] = (conv(p, 2 * key_all + h * dv + j) - mem) * beta;
                    o[static_cast<size_t>(j)] = std::fmaf(kq[p][p], dp[j], out);
                }
                std::memcpy(a.delta + p * val_all + h * dv, dp, dv * sizeof(float));
                const float mean = lane_sum(dv, [&o](int j, float sum) { return std::fmaf(o[j], o[j], sum); }) / static_cast<float>(dv);
                const float r = 1.f / sqrtf(mean + a.eps);
                for (int j = 0; j < dv; ++j) {
                    const size_t at = p * val_all + h * dv + j;
                    const float gate = a.gate_sigmoid != 0 ? q4g_sigmoid(a.z[at]) : q4g_silu(a.z[at]);
                    a.gated[at] = (a.norm_w[j] * (o[static_cast<size_t>(j)] * r)) * gate;
                }
            }
        }
    }
    if (a.keep != 0) keep_positions(a.sizes, n, a.s, a.rows, a.decay, a.k, a.delta);
}

void twin_commit(const q4g_commit_args &a) {
    if (a.n_layers > 0) {
        const q4g_delta_sizes &d = a.sizes;
        const size_t hv = static_cast<size_t>(d.value_heads), key_all = static_cast<size_t>(d.key_heads) * d.key_dim;
        const size_t val_all = hv * d.value_dim, conv_dim = 2 * key_all + val_all, kept_rows = static_cast<size_t>(d.taps) - 1;
        for (size_t layer = 0; layer < static_cast<size_t>(a.n_layers); ++layer)
            keep_positions(d, a.count, a.s + layer * hv * d.key_dim * d.value_dim, a.rows + layer * (kept_rows + MAX_VEC) * conv_dim,
                           a.decay + layer * MAX_VEC * hv, a.k + layer * MAX_VEC * key_all, a.delta + layer * MAX_VEC * val_all);
    }
    if (a.attn_layers > 0 && a.raw_from > 0)
        for (size_t layer = 0; layer < static_cast<size_t>(a.attn_layers); ++layer) {
            float *raw = a.raw + layer * a.raw_values;
            for (int r = 0; r < a.raw_count; ++r)
                std::memmove(raw + static_cast<size_t>(r) * a.raw_dim, raw + static_cast<size_t>(r + a.raw_from) * a.raw_dim,
                             static_cast<size_t>(a.raw_dim) * sizeof(float));
        }
}

// ---- sparse attention --------------------------------------------------------------------------------------

namespace {

float cache_load(const void *base, size_t i, int format) {
    if (format == ATTN_F32) return static_cast<const float *>(base)[i];
    return half_to_float(static_cast<const uint16_t *>(base)[i]);
}

void cache_store(void *base, size_t i, int format, float v) {
    if (format == ATTN_F32) static_cast<float *>(base)[i] = v;
    else static_cast<uint16_t *>(base)[i] = float_to_half(v);
}

// The factor of the norm of the n values v (q4g_nodes.h).
float norm_factor(const float *v, int n, float eps) {
    const float sum = lane_sum(n, [&](int i, float s) { return std::fmaf(v[i], v[i], s); });
    return 1.f / std::sqrt(sum / static_cast<float>(n) + eps);
}

// out[0 .. n) = the rotation (table row cs: F cosines, F sines) of the norm of v with factor r and weight w.
void rotated(const float *v, int n, int F, const float *cs, float r, const float *w, float *out) {
    std::vector<float> normed(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) normed[static_cast<size_t>(i)] = (v[i] * r) * w[i];
    for (int i = 0; i < n; ++i) out[i] = normed[static_cast<size_t>(i)];
    for (int i = 0; i < F; ++i) {
        const float a = normed[static_cast<size_t>(i)], b = normed[static_cast<size_t>(i + F)];
        out[i] = (a * cs[i]) - (b * cs[F + i]);
        out[i + F] = (b * cs[i]) + (a * cs[F + i]);
    }
}

}  // namespace

void twin_attn_prep(const q4g_attn_prep_args &a) {
    const q4g_attn_sizes &z = a.sizes;
    const int pos0 = a.info[0], R = z.ratio, tail = pos0 % R, base = pos0 - tail, F = z.rot_half;
    const int D = z.head_dim, Di = z.idx_dim, H = z.heads, G = z.kv_heads, Hi = z.idx_heads, kv_dim = G * D;
    const size_t iqk_row = static_cast<size_t>(Hi + 1) * Di;
    std::vector<float> out(static_cast<size_t>(std::max(D, Di)));
    for (int p = 0; p < a.n_pos; ++p) {
        const size_t t = static_cast<size_t>(pos0 + p);
        const float *qg = a.qg + static_cast<size_t>(p) * H * 2 * D, *k_raw = a.k_raw + static_cast<size_t>(p) * kv_dim;
        const float *v_raw = a.v_raw + static_cast<size_t>(p) * kv_dim, *iqk = a.iqk + p * iqk_row;
        const float *cs = a.rope + static_cast<size_t>(tail + p) * 2 * F;
        for (int h = 0; h < H; ++h) {
            const float *v = qg + static_cast<size_t>(h) * 2 * D;
            rotated(v, D, F, cs, norm_factor(v, D, a.eps), a.q_norm, a.q + (static_cast<size_t>(p) * H + h) * D);
        }
        for (int h = 0; h < G; ++h) {
            const float *v = k_raw + static_cast<size_t>(h) * D;
            rotated(v, D, F, cs, norm_factor(v, D, a.eps), a.k_norm, out.data());
            for (int i = 0; i < D; ++i) cache_store(a.k_cache, t * kv_dim + static_cast<size_t>(h) * D + i, a.format, out[static_cast<size_t>(i)]);
        }
        for (int e = 0; e < kv_dim; ++e) cache_store(a.v_cache, t * kv_dim + e, a.format, v_raw[e]);
        for (int h = 0; h < Hi; ++h) {
            const float *v = iqk + static_cast<size_t>(h) * Di;
            rotated(v, Di, F, cs, norm_factor(v, Di, a.eps), a.iq_norm, a.iq + (static_cast<size_t>(p) * Hi + h) * Di);
        }
    }
    const int g0 = pos0 / R, g1 = (pos0 + a.n_pos) / R;
    std::vector<float> mean(static_cast<size_t>(Di));
    for (int g = g0; g < g1; ++g) {
        for (int c = 0; c < Di; ++c) {
            float sum = 0.f;
            for (int r = 0; r < R; ++r) {
                const int u = g * R + r;
                sum = sum + (u < pos0 ? a.raw[static_cast<size_t>(u - base) * Di + c] : a.iqk[(u - pos0) * iqk_row + static_cast<size_t>(Hi) * Di + c]);
            }
            mean[static_cast<size_t>(c)] = sum / static_cast<float>(R);
        }
        rotated(mean.data(), Di, F, a.rope + static_cast<size_t>(g * R - base) * 2 * F, norm_factor(mean.data(), Di, a.eps), a.ik_norm,
                out.data());
        for (int c = 0; c < Di; ++c) cache_store(a.group_keys, static_cast<size_t>(g) * Di + c, a.format, out[static_cast<size_t>(c)]);
    }
    const auto raw_key = [&](int p) { return a.iqk + p * iqk_row + static_cast<size_t>(Hi) * Di; };
    if (a.keep == 0 || g1 == g0) {
        for (int p = 0; p < a.n_pos; ++p) std::memcpy(a.raw + static_cast<size_t>(tail + p) * Di, raw_key(p), static_cast<size_t>(Di) * sizeof(float));
    } else {
        const int first = g1 * R - pos0, rows = (pos0 + a.n_pos) % R;
        for (int r = 0; r < rows; ++r) std::memcpy(a.raw + static_cast<size_t>(r) * Di, raw_key(first + r), static_cast<size_t>(Di) * sizeof(float));
    }
}

void twin_attn_scores(const q4g_attn_scores_args &a) {
    const q4g_attn_sizes &z = a.sizes;
    const int pos0 = a.info[0], R = z.ratio, Di = z.idx_dim, Hi = z.idx_heads, max_groups = z.max_tokens / R;
    const float divisor = std::sqrt(static_cast<float>(Di));
    for (int p = 0; p < a.n_pos; ++p) {
        const int n = (pos0 + p + 1) / R;
        if (n <= z.budget) continue;
        const float *q = a.iq + static_cast<size_t>(p) * Hi * Di;
        for (int g = 0; g < n; ++g) {
            const size_t key = static_cast<size_t>(g) * Di;
            float s = 0.f;
            for (int h = 0; h < Hi; ++h) {
                const float d = lane_sum(Di, [&](int c, float sum) {
                    return std::fmaf(q[static_cast<size_t>(h) * Di + c], cache_load(a.group_keys, key + c, a.format), sum);
                });
                if (d > 0.f) s = s + d;
            }
            a.scores[static_cast<size_t>(p) * max_groups + g] = s / divisor;
        }
    }
}

void twin_attn_select(const q4g_attn_select_args &a) {
    const q4g_attn_sizes &z = a.sizes;
    const int pos0 = a.info[0], R = z.ratio, B = z.budget;
    for (int p = 0; p < a.n_pos; ++p) {
        const int n = (pos0 + p + 1) / R;
        if (n <= B) continue;
        const float *scores = a.scores + static_cast<size_t>(p) * (z.max_tokens / R);
        std::vector<int32_t> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
        std::stable_sort(order.begin(), order.end(),
                         [&](int32_t x, int32_t y) { return q4g_score_key(scores[x]) > q4g_score_key(scores[y]); });
        std::sort(order.begin(), order.begin() + B);
        std::copy(order.begin(), order.begin() + B, a.groups + static_cast<size_t>(p) * B);
    }
}

void twin_attn_attend(const q4g_attn_attend_args &a) {
    const q4g_attn_sizes &z = a.sizes;
    const int H = z.heads, D = z.head_dim, R = z.ratio, B = z.budget, kv_dim = z.kv_heads * D, pos0 = a.info[0];
    const int rep = H / z.kv_heads, T = a.chunk, PS = D + 4;
    std::vector<float> e, f;
    std::vector<size_t> rows;
    for (int p = 0; p < a.n_pos; ++p) {
        const int t = pos0 + p, complete = (t + 1) / R;
        const bool selected = complete > B;
        const int L = selected ? B * R + t + 1 - complete * R : t + 1, used = (L + T - 1) / T;
        const int32_t *groups = a.groups + static_cast<size_t>(p) * B;
        rows.resize(static_cast<size_t>(L));
        for (int j = 0; j < L; ++j) {
            const int u = !selected ? j : j < B * R ? groups[j / R] * R + j % R : complete * R + (j - B * R);
            rows[static_cast<size_t>(j)] = static_cast<size_t>(u) * kv_dim;
        }
        for (int h = 0; h < H; ++h) {
            const size_t col = static_cast<size_t>(h / rep) * D;
            const float *q = a.q + (static_cast<size_t>(p) * H + h) * D;
            float *part = a.part + (static_cast<size_t>(p) * H + h) * ATTN_CHUNKS * PS;   // record c: part + c * PS
            for (int c = 0; c < used; ++c) {
                const int j0 = c * T, n = std::min(T, L - j0);
                e.resize(static_cast<size_t>(n));
                for (int k = 0; k < n; ++k) {
                    const size_t row = rows[static_cast<size_t>(j0 + k)] + col;
                    e[static_cast<size_t>(k)] =
                        run_sum(D, [&](int i, float s) { return std::fmaf(q[i], cache_load(a.k_cache, row + i, a.format), s); }) * a.scale;
                }
                uint32_t top = 0u;
                for (float v : e) top = std::max(top, q4g_order_key(v));
                const float m = q4g_key_float(top);
                for (float &v : e) v = q4g_exp(v - m);
                float *rec = part + static_cast<size_t>(c) * PS;
                for (int i = 0; i < D; ++i) {
                    float o = 0.f;
                    for (int k = 0; k < n; ++k)
                        o = std::fmaf(e[static_cast<size_t>(k)], cache_load(a.v_cache, rows[static_cast<size_t>(j0 + k)] + col + i, a.format), o);
                    rec[i] = o;
                }
                rec[D] = m;
                rec[D + 1] = lane_sum(n, [&](int k, float s) { return s + e[static_cast<size_t>(k)]; });
            }
            uint32_t top = 0u;
            for (int c = 0; c < used; ++c) top = std::max(top, q4g_order_key(part[static_cast<size_t>(c) * PS + D]));
            const float big = q4g_key_float(top);
            f.resize(static_cast<size_t>(used));
            for (int c = 0; c < used; ++c) f[static_cast<size_t>(c)] = q4g_exp(part[static_cast<size_t>(c) * PS + D] - big);
            const float sum = lane_sum(used, [&](int c, float s) { return std::fmaf(f[static_cast<size_t>(c)], part[static_cast<size_t>(c) * PS + D + 1], s); });
            const float *gate = a.qg + ((static_cast<size_t>(p) * H + h) * 2 + 1) * D;
            float *out = a.out + (static_cast<size_t>(p) * H + h) * D;
            for (int i = 0; i < D; ++i) {
                float o = 0.f;
                for (int c = 0; c < used; ++c) o = std::fmaf(f[static_cast<size_t>(c)], part[static_cast<size_t>(c) * PS + i], o);
                out[i] = (o / sum) * q4g_sigmoid(gate[i]);
            }
        }
    }
}

// ---- the n-gram layer --------------------------------------------------------------------------------------

void twin_ple_gate(const q4g_ple_gate_args &a) {
    twin_write(a.write);
    const int hid = a.write.hid, hh = STREAMS * hid;
    const auto r_of = [&](const float *v) {
        const float ms = lane_sum(hid, [v](int j, float sum) { return std::fmaf(v[j], v[j], sum); }) / static_cast<float>(hid);
        return 1.f / sqrtf(ms + a.eps);
    };
    for (int p = 0; p < a.write.n_pos; ++p) {
        const float *h = a.write.h + static_cast<size_t>(p) * hh, *key = a.key + static_cast<size_t>(p) * hh;
        const float *value = a.value + static_cast<size_t>(p) * hid;
        float *gated = a.gated + static_cast<size_t>(p) * hh;
        float *ring = a.ring + static_cast<size_t>((a.info[0] + p) % a.ring_rows) * hh;
        for (int s = 0; s < STREAMS; ++s) {
            const float *k = key + s * hid, *q = h + s * hid, *nk = a.norm_key + s * hid, *nq = a.norm_query + s * hid;
            const float rk = r_of(k), rq = r_of(q);
            const float g = lane_sum(hid, [&](int j, float sum) { return std::fmaf((k[j] * rk) * nk[j], (q[j] * rq) * nq[j], sum); }) /
                            sqrtf(static_cast<float>(hid));
            const float mag = std::fabs(g);
            const float m = sqrtf(mag < 1e-6f ? 1e-6f : mag);
            const float sg = q4g_sigmoid(g > 0.f ? m : (g < 0.f ? -m : 0.f));
            float *o = gated + s * hid;
            for (int j = 0; j < hid; ++j) o[j] = sg * value[j];
            const float ro = r_of(o);
            for (int j = 0; j < hid; ++j) ring[s * hid + j] = (o[j] * ro) * a.norm_conv[s * hid + j];
        }
    }
}

void twin_ple_conv(const q4g_ple_conv_args &a) {
    const size_t width = static_cast<size_t>(a.width);
    for (int p = 0; p < a.n_pos; ++p) {
        const int t = a.info[0] + p;
        for (size_t c = 0; c < width; ++c) {
            float s = 0.f;
            for (int j = 0; j < a.taps; ++j) {
                const int u = t - (a.taps - 1 - j) * a.dilation;
                const float x = u >= 0 ? a.ring[static_cast<size_t>(u % a.ring_rows) * width + c] : 0.f;
                s = s + a.conv_w[c * a.taps + j] * x;
            }
            float &h = a.h[p * width + c];
            h = h + (a.gated[p * width + c] + q4g_silu(s));
        }
    }
}

// ---- the argmax node ---------------------------------------------------------------------------------------

void twin_argmax(const q4g_argmax_args &a) {
    for (int p = 0; p < a.n_pos; ++p) {
        const float *x = a.logits + static_cast<size_t>(p) * a.vocab;
        int best = 0;
        uint32_t key = q4g_argmax_key(x[0]);
        for (int i = 1; i < a.vocab; ++i) {
            const uint32_t k = q4g_argmax_key(x[i]);
            if (k > key) {
                key = k;
                best = i;
            }
        }
        a.index[p] = best;
        a.value[p] = x[best];
    }
}

void twin_dflash2_pack_tap(const q4g_dflash2_pack_tap_args &a) {
    if (a.x == nullptr || a.aux == nullptr) return;
    for (int p = 0; p < a.n_pos; ++p) {
        std::memcpy(a.aux + ((static_cast<size_t>(p) * a.num_taps + a.slot) * a.hidden),
                    a.x + static_cast<size_t>(p) * a.hidden, static_cast<size_t>(a.hidden) * sizeof(float));
    }
}

}  // namespace q4g
