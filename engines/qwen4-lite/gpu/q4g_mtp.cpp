// q4g_mtp.cpp: the draft module on the GPU nodes (q4g_mtp.h), the twin of its norm node, and MtpSource. The order of
// the work is that of core/q4_mtp.cpp mtp_forward_block, mtp_append and mtp_draft; the citations of the wiring are in
// core/q4_mtp.h and repeated here where a line of code follows one.
#include "q4g_mtp.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>

#include "q4_model.h"
#include "q4_mtp.h"
#include "q4g_dread.h"
#include "q4g_fread.h"
#include "q4g_host.h"
#include "q4g_mtp_nodes.h"
#include "q4g_rt.h"
#include "q4g_tiles.h"
#include "q4g_twin.h"
#include "q4g_wide.h"

namespace q4g {

// ---- the twin of the norm node (q4g_mtp_nodes.h) ----

void twin_mtp_norm(const q4g_mtp_norm_args &a) {
    const size_t n = static_cast<size_t>(a.n);
    for (int v = 0; v < a.n_vec; ++v) {
        const float *x = a.x + static_cast<size_t>(v) * n;
        float *out = a.out + static_cast<size_t>(v) * n;
        float lane[32];
        for (int l = 0; l < 32; ++l) {
            float sum = 0.f;
            for (size_t j = static_cast<size_t>(l); j < n; j += 32) sum = std::fmaf(x[j], x[j], sum);
            lane[l] = sum;
        }
        for (int o = 16; o > 0; o >>= 1) {   // the butterfly of __shfl_xor_sync: every lane adds its partner's sum
            float next[32];
            for (int l = 0; l < 32; ++l) next[l] = lane[l] + lane[l ^ o];
            std::memcpy(lane, next, sizeof lane);
        }
        const float r = 1.f / std::sqrt(lane[0] / static_cast<float>(a.n) + a.eps);
        for (size_t j = 0; j < n; ++j) out[j] = (x[j] * r) * a.w1p[j];
    }
}

namespace {

constexpr int kNormThreads = 256;
constexpr int kWriteThreads = 256;

// A buffer in device memory and, with twins, its host mirror.
struct Twin {
    void *dev = nullptr, *host = nullptr;
    size_t bytes = 0;
    const char *name = "";
};

}  // namespace

struct Mtp::Impl {
    const q4::Model *main = nullptr;
    std::unique_ptr<q4::MtpModel> m;
    MtpOptions opt;
    StepShape shape{};
    int hid = 0, hh = 0, vocab = 0;
    size_t device_bytes = 0;
    std::vector<void *> dev_blocks;
    std::vector<std::unique_ptr<unsigned char[]>> host_blocks;

    // weights: device and host (the host side points into the mapped file and the core vectors)
    LayerWeights layer_d{}, layer_h{};
    AttnWeights attn_d{}, attn_h{};
    HeadWeights head_d{}, head_h{};
    const uint8_t *fc_emb_d = nullptr, *fc_hidden_d = nullptr;
    const float *norm_e_d = nullptr, *norm_h_d = nullptr;
    WorkSplit split{};
    std::vector<int8_t> fc_emb_q, fc_hidden_q;        // twins: the unpacked matrices
    std::vector<uint16_t> fc_emb_s, fc_hidden_s;

    // the fuse buffers, MAX_VEC rows each
    Twin emb, en, en_p8, en_sx, hn, hn_p8, hn_sx, e, ones;
    std::vector<Twin *> twins_list;
    std::vector<float> emb_rows;     // host staging of the embedding rows
    std::vector<int32_t> xi;         // twins: the integers of a vector

    std::unique_ptr<SeqState> state;
    std::unique_ptr<Step> keep_steps[MAX_VEC + 1];   // append with the head
    std::unique_ptr<Step> fill_steps[MAX_VEC + 1];   // append without the head (Mtp::append, head = false)
    std::unique_ptr<Step> draft_step;
    // Rows without the head in wide passes (q4g_wide.h; append): the step of WIDE_MAX_POS rows owns the buffers.
    std::unique_ptr<WideStep> wide_owner;
    std::vector<std::pair<int, std::unique_ptr<WideStep>>> wide_steps;
    bool wide_off = false;           // a wide step could not be built: blocks of MAX_VEC from then on
    int32_t *argmax_pinned = nullptr;

    int64_t rows = 0;                // -1: out of step until reset
    int32_t draft1 = -1;
    bool head_ready = false;         // the last append ran the head: draft1 and the logits of last_pos are valid
    Step *last_step = nullptr;       // the step and position of the last kept row
    int last_pos = 0;
    std::vector<uint8_t> snap_dev, snap_host;
    std::string err_text;

    ~Impl() {
        draft_step.reset();
        for (auto &s : fill_steps) s.reset();
        for (int i = 0; i < MAX_VEC; ++i) keep_steps[i].reset();
        keep_steps[MAX_VEC].reset();
        wide_steps.clear();
        wide_owner.reset();
        state.reset();
        for (void *p : dev_blocks) q4g_dev_free(p);
        q4g_host_free(argmax_pinned);
    }

    void *alloc(size_t bytes) {
        void *p = q4g_dev_alloc(std::max<size_t>(bytes, 4));
        if (p != nullptr) {
            dev_blocks.push_back(p);
            device_bytes += bytes;
        }
        return p;
    }
    bool make(Twin &t, const char *name, size_t bytes) {
        t.name = name;
        t.bytes = bytes;
        t.dev = alloc(bytes);
        if (t.dev == nullptr) return false;
        const std::vector<unsigned char> zeros(bytes, 0);   // both sides start equal
        if (!q4g_dev_upload(t.dev, zeros.data(), bytes)) return false;
        if (opt.twins) {
            host_blocks.emplace_back(new unsigned char[bytes]());
            t.host = host_blocks.back().get();
        }
        twins_list.push_back(&t);
        return true;
    }
    template <typename T> T *d(const Twin &t) const { return static_cast<T *>(t.dev); }
    template <typename T> T *h(const Twin &t) const { return static_cast<T *>(t.host); }

    // A tensor of the file whole into device memory; the host side is its bytes in the mapped file.
    const uint8_t *upload(const std::string &name, const q4::MatView &v, size_t bytes, std::string &err) {
        if (!err.empty()) return nullptr;
        if (!v.valid() || bytes == 0) {
            err = "tensor '" + name + "' is missing or empty";
            return nullptr;
        }
        uint8_t *p = static_cast<uint8_t *>(alloc(bytes));
        if (p == nullptr || !q4g_dev_upload(p, v.base, bytes)) {
            err = "no device memory for tensor '" + name + "', or its upload failed";
            return nullptr;
        }
        return p;
    }
    const uint8_t *tiles(const std::string &name, const q4::MatView &v, uint8_t enc, std::string &err) {
        if (!err.empty()) return nullptr;
        if (v.enc != enc) {
            err = "tensor '" + name + "' is not " + q4::encoding_name(enc) + " (the GPU nodes read policy tiles-v1)";
            return nullptr;
        }
        const size_t one = enc == q4::ENC_I4T ? i4t_bytes(static_cast<int>(v.rows), static_cast<int>(v.cols))
                                              : i8t_bytes(static_cast<int>(v.rows), static_cast<int>(v.cols));
        if (one == 0 || v.mat_stride != (one + 63) / 64 * 64) {   // q4_tensor.cpp: records padded to 64 bytes
            err = "tensor '" + name + "': its tile records do not have the size of q4g_tiles.h";
            return nullptr;
        }
        return upload(name, v, static_cast<size_t>(v.mat_stride * v.n_mat), err);
    }
    const uint16_t *half(const std::string &name, const q4::MatView &v, std::string &err) {
        if (!err.empty()) return nullptr;
        if (v.enc != q4::ENC_F16 || v.n_mat != 1) {
            err = "tensor '" + name + "' is not binary16 (policy tiles-v1)";
            return nullptr;
        }
        return reinterpret_cast<const uint16_t *>(upload(name, v, static_cast<size_t>(v.rows * v.cols * 2), err));
    }
    const float *floats(const std::vector<float> &v, std::string &err) {
        if (!err.empty()) return nullptr;
        float *p = static_cast<float *>(alloc(v.size() * sizeof(float)));
        if (p == nullptr || !q4g_dev_upload(p, v.data(), v.size() * sizeof(float))) {
            err = "no device memory for a small tensor, or its upload failed";
            return nullptr;
        }
        return p;
    }
    void hc(const std::string &p, const q4::HcW &w, bool inject, HcWeights &dw, HcWeights &hw, std::string &err) {
        dw.norm1p = floats(w.norm1p, err);
        dw.down = tiles(p + "input_mix_weight_down.weight", w.down, q4::ENC_I8T, err);
        dw.up = tiles(p + "input_mix_weight_up.weight", w.up, q4::ENC_I8T, err);
        dw.inject = inject ? half(p + "block_inject_weight.weight", w.inject, err) : nullptr;
        hw = {w.norm1p.data(), w.down.base, inject ? reinterpret_cast<const uint16_t *>(w.inject.base) : nullptr, w.up.base};
    }

    const char *fail(const std::string &e) {
        err_text = e;
        return err_text.c_str();
    }

    Step *step_for(int n, bool for_draft, std::string &err, bool head = true);
    const char *pass(Step &st, int B, const float *hid_dev, const float *hid_host, const int32_t *tokens, int32_t *argmax);
    WideStep *wide_for(int n, std::string &err);
    const char *pass_wide(WideStep &ws, int n, const float *hid_dev, const int32_t *tokens);
    // The fuse of a wide pass on the float read path (q4g_fread.h): buffers of kMtpWidePos rows, made at the first use.
    float *emb_w = nullptr, *en_w = nullptr, *e_w = nullptr, *hn_w = nullptr, *ones_w = nullptr;
    int fuse_float = -1;             // -1: not decided yet; 0: the fuse of pass() chunk by chunk; 1: the float fuse
    std::vector<float> emb_rows_w;
    std::vector<int64_t> ids_w;
    double probe_ms[4] = {0, 0, 0, 0};
    double probe_fuse_ms = 0;
    long probe_n = 0, probe_rows = 0;
    bool fuse_float_on();
    const char *fuse_wide_float(WideStep &ws, int n, const float *hid_dev, const int32_t *tokens);
};

// The draft module's wide passes stay at 512 rows at most (its buffers: 0.9 GB at 512) when the model's steps are larger.
constexpr int kMtpWidePos = WIDE_MAX_POS < 512 ? WIDE_MAX_POS : 512;

// The wide step of n rows (a multiple of MAX_VEC up to kMtpWidePos): the decoder layer and the write, no head. Its
// rows are those of steps of MAX_VEC with keep_block, bit for bit (q4g_wide.h).
WideStep *Mtp::Impl::wide_for(int n, std::string &err) {
    const auto build = [&](int rows_n, const WideStep *share) -> std::unique_ptr<WideStep> {
        void *ext_arena = share == nullptr ? opt.shared_wide_arena : nullptr;
        const size_t ext_bytes = share == nullptr ? opt.shared_wide_arena_bytes : 0;
        std::unique_ptr<WideStep> st(new WideStep(shape, rows_n, state.get(), share, opt.twins, opt.read_path, ext_arena, ext_bytes));
        const char *e = st->error();
        if (e == nullptr) e = st->add_attn_layer(layer_d, layer_d, attn_d, attn_d);
        if (e == nullptr) e = st->add_write();
        if (e != nullptr) {
            err = std::string("the draft module's wide step of ") + std::to_string(rows_n) + " rows: " + e;
            return nullptr;
        }
        return st;
    };
    if (!wide_owner) {
        wide_owner = build(kMtpWidePos, nullptr);
        if (!wide_owner) return nullptr;
        device_bytes += wide_owner->owned_device_bytes();
    }
    if (n == wide_owner->n_pos()) return wide_owner.get();
    for (auto &entry : wide_steps)
        if (entry.first == n) return entry.second.get();
    std::unique_ptr<WideStep> st = build(n, wide_owner.get());
    if (!st) return nullptr;
    wide_steps.emplace_back(n, std::move(st));
    return wide_steps.back().second.get();
}

// The float fuse is on by default when twins are off and the read path is float (default); Q4G_MTP_FUSE=int|0,
// opt.read_path=0, or Q4G_READ_PATH=int|0 selects the exact integer fuse.
bool Mtp::Impl::fuse_float_on() {
    if (fuse_float >= 0) return fuse_float == 1;
    fuse_float = 0;
    if (opt.twins) return false;
    bool want = true;
    if (const char *fuse = std::getenv("Q4G_MTP_FUSE")) {
        want = std::strcmp(fuse, "int") != 0 && std::strcmp(fuse, "0") != 0;
    } else if (opt.read_path >= 0) {
        want = opt.read_path != 0;
    } else if (const char *path = std::getenv("Q4G_READ_PATH")) {
        want = std::strcmp(path, "int") != 0 && std::strcmp(path, "0") != 0;
    }
    if (!want) return false;
    const size_t W = static_cast<size_t>(kMtpWidePos), H = static_cast<size_t>(hid), HH = static_cast<size_t>(hh);
    emb_w = static_cast<float *>(alloc(W * H * 4));
    en_w = static_cast<float *>(alloc(W * H * 4));
    e_w = static_cast<float *>(alloc(W * H * 4));
    hn_w = static_cast<float *>(alloc(W * HH * 4));
    ones_w = static_cast<float *>(alloc(W * STREAMS * 4));
    if (emb_w == nullptr || en_w == nullptr || e_w == nullptr || hn_w == nullptr || ones_w == nullptr) return false;
    const std::vector<float> ones_host(W * STREAMS, 1.f);
    if (!q4g_dev_upload(ones_w, ones_host.data(), ones_host.size() * 4)) return false;
    emb_rows_w.resize(W * H);
    ids_w.resize(W);
    fuse_float = 1;
    return true;
}

// The fuse of n rows in one piece: the two norms, the two matrices as one float node (fc_embedding n vectors,
// fc_hidden n * STREAMS vectors into the streams of the wide step), then the write of the embedding term. Before,
// a pass of 512 rows made 64 chunks of 5 integer launches each, and each launch read its matrix again.
const char *Mtp::Impl::fuse_wide_float(WideStep &ws, int n, const float *hid_dev, const int32_t *tokens) {
    const q4::Hparams &hp = m->hp;
    const size_t H = static_cast<size_t>(hid), N = static_cast<size_t>(n);
    std::string err;
    for (size_t b = 0; b < N; ++b) {
        if (tokens[b] < 0 || tokens[b] >= vocab) return "a token id is out of range";
        ids_w[b] = tokens[b];
    }
    if (!main->embed().read_rows(ids_w.data(), n, emb_rows_w.data(), err)) return fail(err);
    if (!q4g_dev_upload(emb_w, emb_rows_w.data(), N * H * sizeof(float))) return "the upload of the embedding rows failed";
    const q4g_mtp_norm_args ne_d = {emb_w, norm_e_d, en_w, hid, n, hp.eps};
    const q4g_mtp_norm_args nh_d = {hid_dev, norm_h_d, hn_w, hh, n, hp.eps};
    const char *e = launch_mtp_norm(ne_d, kNormThreads);
    if (e == nullptr) e = launch_mtp_norm(nh_d, kNormThreads);
    q4g_fread_args fa = {};
    q4g_fread_part &pe = fa.part[0], &ph = fa.part[1];
    pe.kind = LIN_I8T;
    pe.rows = hid;
    pe.cols = hid;
    pe.w = fc_emb_d;
    pe.x = en_w;
    pe.y = e_w;
    pe.n_vec = n;
    ph = pe;
    ph.w = fc_hidden_d;
    ph.x = hn_w;
    ph.y = ws.dev.h;
    ph.n_vec = n * STREAMS;
    fa.n_parts = 2;
    fa.vec = 32;
    if (e == nullptr) e = fread_finish(fa);
    if (e == nullptr) e = launch_fread(fa);
    q4g_write_args w = {};
    w.mode = WRITE_Y;
    w.hid = hid;
    w.n_pos = n;
    w.h = ws.dev.h;
    w.y = e_w;
    w.inject = ones_w;
    if (e == nullptr) e = launch_write_wide(w, kWriteThreads);
    return e;
}

// One wide pass over n rows without the head: the fuse (the float fuse in one piece, or that of pass() chunk by
// chunk) into the streams of the wide step, then the step. Device side only (no twins).
const char *Mtp::Impl::pass_wide(WideStep &ws, int n, const float *hid_dev, const int32_t *tokens) {
    const q4::Hparams &hp = m->hp;
    const size_t H = static_cast<size_t>(hid), HH = static_cast<size_t>(hh);
    const int pt = default_planes_block_threads(hid, PLANES_S8);
    std::string err;
    const bool float_fuse = fuse_float_on();
    if (float_fuse)
        if (const char *e = fuse_wide_float(ws, n, hid_dev, tokens)) return e;
    for (int c0 = 0; c0 < n && !float_fuse; c0 += MAX_VEC) {
        const int B = std::min(MAX_VEC, n - c0);
        const size_t nB = static_cast<size_t>(B);
        std::vector<int64_t> ids(nB);
        for (size_t b = 0; b < nB; ++b) {
            const int32_t t = tokens[static_cast<size_t>(c0) + b];
            if (t < 0 || t >= vocab) return "a token id is out of range";
            ids[b] = t;
        }
        if (!main->embed().read_rows(ids.data(), B, emb_rows.data(), err)) return fail(err);
        if (!q4g_dev_upload(emb.dev, emb_rows.data(), nB * H * sizeof(float))) return "the upload of the embedding rows failed";
        const float *hid_c = hid_dev + static_cast<size_t>(c0) * HH;
        float *h_out = ws.dev.h + static_cast<size_t>(c0) * HH;
        const q4g_mtp_norm_args ne_d = {d<float>(emb), norm_e_d, d<float>(en), hid, B, hp.eps};
        const q4g_mtp_norm_args nh_d = {hid_c, norm_h_d, d<float>(hn), hh, B, hp.eps};
        const char *e = launch_mtp_norm(ne_d, kNormThreads);
        if (e == nullptr) e = digit_planes(d<float>(en), B, hid, PLANES_S8, d<uint32_t>(en_p8), d<float>(en_sx), pt);
        if (e == nullptr) e = lin_tc8(fc_emb_d, hid, hid, d<uint32_t>(en_p8), d<float>(en_sx), B, d<float>(this->e), split);
        if (e == nullptr) e = launch_mtp_norm(nh_d, kNormThreads);
        const int n_vec = B * STREAMS;
        if (e == nullptr) e = digit_planes(d<float>(hn), n_vec, hid, PLANES_S8, d<uint32_t>(hn_p8), d<float>(hn_sx), pt);
        for (int v0 = 0; v0 < n_vec && e == nullptr; v0 += MAX_VEC)
            e = lin_tc8(fc_hidden_d, hid, hid, d<uint32_t>(hn_p8) + static_cast<size_t>(v0) * H, d<float>(hn_sx) + v0,
                        std::min(MAX_VEC, n_vec - v0), h_out + static_cast<size_t>(v0) * H, split);
        q4g_write_args w = {};
        w.mode = WRITE_Y;
        w.hid = hid;
        w.n_pos = B;
        w.h = h_out;
        w.y = d<float>(this->e);
        w.inject = d<float>(ones);
        if (e == nullptr) e = launch_write(w, kWriteThreads);
        if (e != nullptr) return e;
    }
    // Q4G_MTP_PROBE: the time of the fuse and of the wide step of each pass (a wait after each; a measurement aid).
    static const bool probe = std::getenv("Q4G_MTP_PROBE") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (probe && !q4g_stream_wait()) return "the wait for the device failed";
    const auto t1 = std::chrono::steady_clock::now();
    if (const char *e = ws.run_kernels()) return e;
    if (!q4g_stream_wait()) return "the wait for the device failed";
    if (probe)
        std::fprintf(stderr, "mtp_probe pass of %d rows at %lld: fuse (launched before, waited) %.2f ms, wide step %.2f ms\n", n,
                     static_cast<long long>(rows), std::chrono::duration<double, std::milli>(t1 - t0).count(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
    return nullptr;
}

Step *Mtp::Impl::step_for(int n, bool for_draft, std::string &err, bool head) {
    std::unique_ptr<Step> &slot = for_draft ? draft_step : head ? keep_steps[n] : fill_steps[n];
    if (slot) return slot.get();
    // keep_block: the state nodes keep every row of the block (core/q4_mtp.cpp mtp_append: each row is kept; draft():
    // the temporary rows are kept, then cut back). Share scratch buffers from keep_steps[MAX_VEC] when twins are off;
    // keep dev.h private on every Step and dev.logits private on draft_step so Mtp::draft never clobbers last_step.
    const Step *owner = keep_steps[MAX_VEC].get();
    const Step *share = (!opt.twins && owner != nullptr && n <= owner->n_pos()) ? owner : nullptr;
    const bool share_logits = !for_draft;
    std::unique_ptr<Step> st(new Step(shape, n, state.get(), true, opt.twins, share, share_logits));
    const char *e = st->error();
    if (e == nullptr) e = st->add_attn_layer(layer_d, opt.twins ? layer_h : layer_d, attn_d, opt.twins ? attn_h : attn_d);
    // The complete streams after the layer stay in dev.h: the input of the next draft (mtp.py 404-420: the mixer
    // reads the streams, the streams go on).
    if (e == nullptr) e = st->add_write();
    // The module's final mixer and the main LM head (mtp.py 404-420, 503-505) for the last row only. A step without
    // the head (append, head = false) ends here: the mixer and the head read dev.h and write only logits and the
    // argmax, so the cache, the state and dev.h get the same bits with and without them.
    if (e == nullptr && head) e = st->add_final_head(head_d, opt.twins ? head_h : head_d, n - 1, 1);
    if (e == nullptr && head) e = st->add_argmax(n - 1, 1);
    if (e == nullptr && head)
        e = st->add_download("mtp.argmax", argmax_pinned, st->dev.argmax_index + (n - 1),
                             opt.twins ? st->host.argmax_index + (n - 1) : nullptr, sizeof(int32_t));
    if (e != nullptr) {
        err = std::string("the draft module's step of ") + std::to_string(n) + " rows: " + e;
        return nullptr;
    }
    device_bytes += st->owned_device_bytes();
    slot = std::move(st);
    return slot.get();
}

// One pass over B rows on step st (core/q4_mtp.cpp mtp_forward_block): fuse, then the step. argmax: the argmax
// after the last row (device side); nullptr for a step without the head.
const char *Mtp::Impl::pass(Step &st, int B, const float *hid_dev, const float *hid_host, const int32_t *tokens,
                            int32_t *argmax) {
    const q4::Hparams &hp = m->hp;
    const size_t nB = static_cast<size_t>(B), H = static_cast<size_t>(hid), HH = static_cast<size_t>(hh);
    std::string err;
    // Q4G_MTP_PROBE in the environment: every 100 passes one line on stderr with the ms of the parts of a pass.
    static const bool probe = std::getenv("Q4G_MTP_PROBE") != nullptr;
    using clk = std::chrono::steady_clock;
    const auto since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    clk::time_point p_t = clk::now();
    // The token embedding of the main model (mtp.py 330-334).
    std::vector<int64_t> ids(nB);
    for (size_t b = 0; b < nB; ++b) {
        if (tokens[b] < 0 || tokens[b] >= vocab) return "a token id is out of range";
        ids[b] = tokens[b];
    }
    if (!main->embed().read_rows(ids.data(), B, emb_rows.data(), err)) return fail(err);
    if (probe) probe_ms[0] += since(p_t), p_t = clk::now();
    if (!q4g_dev_upload(emb.dev, emb_rows.data(), nB * H * sizeof(float))) return "the upload of the embedding rows failed";
    if (probe) probe_ms[1] += since(p_t), p_t = clk::now();

    // The two input norms (mtp.py 355-361; fused_pre_fc_norms.py 105-111: the hidden norm over all hh values).
    const q4g_mtp_norm_args ne_d = {d<float>(emb), norm_e_d, d<float>(en), hid, B, hp.eps};
    const q4g_mtp_norm_args nh_d = {hid_dev, norm_h_d, d<float>(hn), hh, B, hp.eps};
    const int n_vec = B * STREAMS;
    const char *e = launch_mtp_norm(ne_d, kNormThreads);
    if (st.decode_float != 0 && !opt.twins) {
        if (e == nullptr) e = launch_mtp_norm(nh_d, kNormThreads);
        // Narrow float decode path: fuse fc_emb (B vectors) + fc_hidden (first up to DREAD_MAX_VEC vectors) into one
        // launch_dread with float32 activations, skipping digit planes on en and hn.
        q4g_dread_args da = {};
        q4g_dread_part &pe = da.part[0], &ph = da.part[1];
        pe.kind = LIN_I8T;
        pe.rows = hid;
        pe.cols = hid;
        pe.w = fc_emb_d;
        pe.x = d<float>(en);
        pe.y = d<float>(this->e);
        pe.n_vec = B;
        const int first_h = std::min(DREAD_MAX_VEC, n_vec);
        ph = pe;
        ph.w = fc_hidden_d;
        ph.x = d<float>(hn);
        ph.y = st.dev.h;
        ph.n_vec = first_h;
        da.n_parts = 2;
        if (e == nullptr) e = dread_finish(da);
        if (e == nullptr) e = launch_dread(da);
        for (int v0 = first_h; v0 < n_vec && e == nullptr; v0 += DREAD_MAX_VEC) {
            q4g_dread_args rem = {};
            rem.n_parts = 1;
            rem.part[0] = ph;
            rem.part[0].x = d<float>(hn) + static_cast<size_t>(v0) * H;
            rem.part[0].y = st.dev.h + static_cast<size_t>(v0) * H;
            rem.part[0].n_vec = std::min(DREAD_MAX_VEC, n_vec - v0);
            e = dread_finish(rem);
            if (e == nullptr) e = launch_dread(rem);
        }
    } else {
        const int pt = default_planes_block_threads(hid, PLANES_S8);
        if (e == nullptr) e = digit_planes(d<float>(en), B, hid, PLANES_S8, d<uint32_t>(en_p8), d<float>(en_sx), pt);
        // Embedding branch (mtp.py 363).
        if (e == nullptr) e = lin_tc8(fc_emb_d, hid, hid, d<uint32_t>(en_p8), d<float>(en_sx), B, d<float>(this->e), split);
        if (e == nullptr) e = launch_mtp_norm(nh_d, kNormThreads);
        // fc_hidden on each stream (mtp.py 369-371): vector (b, s) of hn is stream s of row b, its result row (b, s) of h.
        if (e == nullptr) e = digit_planes(d<float>(hn), n_vec, hid, PLANES_S8, d<uint32_t>(hn_p8), d<float>(hn_sx), pt);
        for (int v0 = 0; v0 < n_vec && e == nullptr; v0 += MAX_VEC)
            e = lin_tc8(fc_hidden_d, hid, hid, d<uint32_t>(hn_p8) + static_cast<size_t>(v0) * H, d<float>(hn_sx) + v0,
                        std::min(MAX_VEC, n_vec - v0), st.dev.h + static_cast<size_t>(v0) * H, split);
    }
    // The sum (mtp.py 372, 389-398): h[b][s] += e[b], as the write node with inject 1 (fmaf(1, e, h) = h + e).
    q4g_write_args w = {};
    w.mode = WRITE_Y;
    w.hid = hid;
    w.n_pos = B;
    w.h = st.dev.h;
    w.y = d<float>(this->e);
    w.inject = d<float>(ones);
    if (e == nullptr) e = launch_write(w, kWriteThreads);
    if (probe && e == nullptr) {   // the fuse part alone: a wait here only with the probe
        (void)q4g_stream_wait();
        probe_fuse_ms += since(p_t);
        p_t = clk::now();
    }
    // The decoder layer, the write, the mixer and LM head, the argmax.
    if (e == nullptr) e = st.run_kernels();
    if (e != nullptr) return e;
    if (probe) probe_ms[2] += since(p_t), p_t = clk::now();
    if (!q4g_stream_wait()) return "the wait for the device failed";
    if (probe) {
        probe_ms[3] += since(p_t);
        probe_rows += B;
        if (++probe_n % 100 == 0) {
            std::fprintf(stderr, "mtp_probe 100 passes, %ld rows, rows now %lld: embed rows %.1f ms, upload (waits for the stream) %.1f, fuse (with its wait) %.1f, layer launches %.1f, layer wait %.1f\n",
                         probe_rows, static_cast<long long>(rows), probe_ms[0], probe_ms[1], probe_fuse_ms, probe_ms[2], probe_ms[3]);
            probe_fuse_ms = 0;
            probe_ms[0] = probe_ms[1] = probe_ms[2] = probe_ms[3] = 0;
            probe_rows = 0;
        }
    }
    if (argmax != nullptr) *argmax = *argmax_pinned;

    if (opt.twins) {
        std::memcpy(h<float>(emb), emb_rows.data(), nB * H * sizeof(float));
        twin_mtp_norm({h<float>(emb), m->w.norm_emb1p.data(), h<float>(en), hid, B, hp.eps});
        twin_digit_planes(h<float>(en), B, hid, PLANES_S8, h<uint32_t>(en_p8), h<float>(en_sx));
        float sx = 0.f;
        for (size_t b = 0; b < nB; ++b) {
            twin_quantize(h<float>(en) + b * H, hid, xi.data() + b * H, &sx);
        }
        twin_lin_tc8(fc_emb_q.data(), fc_emb_s.data(), hid, hid, xi.data(), h<float>(en_sx), B, split.segs, h<float>(this->e));
        twin_mtp_norm({hid_host, m->w.norm_hidden1p.data(), h<float>(hn), hh, B, hp.eps});
        twin_digit_planes(h<float>(hn), n_vec, hid, PLANES_S8, h<uint32_t>(hn_p8), h<float>(hn_sx));
        for (int v = 0; v < n_vec; ++v) twin_quantize(h<float>(hn) + static_cast<size_t>(v) * H, hid, xi.data() + static_cast<size_t>(v) * H, &sx);
        twin_lin_tc8(fc_hidden_q.data(), fc_hidden_s.data(), hid, hid, xi.data(), h<float>(hn_sx), n_vec, split.segs, st.host.h);
        q4g_write_args wh = w;
        wh.h = st.host.h;
        wh.y = h<float>(this->e);
        wh.inject = h<float>(ones);
        twin_write(wh);
        if (const char *te = st.run_twins()) return te;
        // begin_block of run_twins wrote the device's attn_info and attn_rope again from the device's count, which the
        // kernels had moved on; once more from the counts of both sides, now equal, so that the two memories can be
        // compared (the next pass writes them again; an error here, a full cache, changes nothing).
        (void)st.begin_block();
    }
    (void)HH;
    return nullptr;
}

Mtp::Mtp() : impl_(new Impl) {}
Mtp::~Mtp() = default;

std::unique_ptr<Mtp> Mtp::load(const q4::Model &main, const std::string &mtp_path, const MtpOptions &options, std::string &err) {
    std::unique_ptr<Mtp> mtp(new Mtp());
    Impl &I = *mtp->impl_;
    I.main = &main;
    I.opt = options;
    if (I.opt.max_tokens < 1 || (I.opt.cache_format != ATTN_F16 && I.opt.cache_format != ATTN_F32)) {
        err = "bad options: max_tokens must be positive, cache_format 0 or 1";
        return nullptr;
    }
    I.m = q4::MtpModel::load(main, mtp_path, err);
    if (!I.m) return nullptr;
    const q4::Hparams &hp = I.m->hp;
    const q4::MtpW &w = I.m->w;
    if (hp.hc != STREAMS || hp.top_k != TOP_K || hp.norm_topk != 1) {
        err = "the GPU path serves models with 4 residual streams and 8 experts per position, routing weights renormalised";
        return nullptr;
    }
    I.hid = hp.hidden;
    I.hh = hp.hh();
    I.vocab = hp.vocab;
    // The shape of the nodes: that of the main model's sparse-attention layers (q4g_model.cpp Model::load), with no
    // Gated DeltaNet and no n-gram layer (core/q4_mtp.h: one sparse layer, no n-gram embedding).
    StepShape &s = I.shape;
    s.hidden = hp.hidden;
    s.streams = hp.hc;
    s.rank = hp.hc_lowrank;
    s.experts = hp.n_experts;
    s.top_k = hp.top_k;
    s.width = hp.moe_inter;
    s.shared_width = hp.shared_inter;
    s.vocab = hp.vocab;
    s.eps = hp.eps;
    s.delta = {0, 0, 0, 0, 0};
    s.gate_sigmoid = 0;
    const int R = hp.idx_ratio;
    if (R < 1) {
        err = "the model has no indexer group size";
        return nullptr;
    }
    const int max_tokens = (I.opt.max_tokens + R - 1) / R * R;
    s.attn = {hp.n_heads, hp.n_kv_heads, hp.head_dim, hp.rotary_dim / 2, hp.idx_heads, hp.idx_head_dim, R, hp.idx_budget / R, max_tokens};
    s.inv_freq = hp.inv_freq.data();
    if (const char *e = check_shape(s, MAX_VEC)) {
        err = std::string("the GPU nodes do not serve the draft module: ") + e;
        return nullptr;
    }
    if (hp.hidden % 128 != 0) {
        err = "the draft module's fc matrices need hidden to be a multiple of 128 (i8t)";
        return nullptr;
    }

    // ---- the weights ----
    err.clear();
    const q4::LayerW &lw = w.layer;
    const std::string p = "mtp.layers.0.";
    I.hc(p + "attn_hyper_connection.", lw.attn_hc, true, I.layer_d.attn_hc, I.layer_h.attn_hc, err);
    {
        const std::string q = p + "self_attn.";
        AttnWeights &a = I.attn_d;
        a.q = I.tiles(q + "q_proj.weight", lw.att.q, q4::ENC_I8T, err);
        a.k = I.tiles(q + "k_proj.weight", lw.att.k, q4::ENC_I8T, err);
        a.v = I.tiles(q + "v_proj.weight", lw.att.v, q4::ENC_I8T, err);
        a.idx_qk = I.half(q + "indexer.index_qk_proj.weight", lw.att.idx_qk, err);
        a.o = I.tiles(q + "o_proj.weight", lw.att.o, q4::ENC_I8T, err);
        a.q_norm1p = I.floats(lw.att.q_norm1p, err);
        a.k_norm1p = I.floats(lw.att.k_norm1p, err);
        a.iq_norm1p = I.floats(lw.att.idx_q_norm1p, err);
        a.ik_norm1p = I.floats(lw.att.idx_k_norm1p, err);
        I.attn_h = {lw.att.q.base, lw.att.k.base, lw.att.v.base, reinterpret_cast<const uint16_t *>(lw.att.idx_qk.base),
                    lw.att.o.base, lw.att.q_norm1p.data(), lw.att.k_norm1p.data(), lw.att.idx_q_norm1p.data(),
                    lw.att.idx_k_norm1p.data()};
    }
    I.hc(p + "mlp_hyper_connection.", lw.mlp_hc, true, I.layer_d.mlp_hc, I.layer_h.mlp_hc, err);
    {
        const std::string q = p + "mlp.";
        MoeWeights &m = I.layer_d.moe;
        m.router = I.half(q + "gate.weight", lw.moe.router, err);
        m.shared_gate = I.half(q + "shared_expert_gate.weight", lw.moe.shared_gate, err);
        m.sh_gate = I.tiles(q + "shared_expert.gate_proj.weight", lw.moe.sh_gate, q4::ENC_I8T, err);
        m.sh_up = I.tiles(q + "shared_expert.up_proj.weight", lw.moe.sh_up, q4::ENC_I8T, err);
        m.sh_down = I.tiles(q + "shared_expert.down_proj.weight", lw.moe.sh_down, q4::ENC_I8T, err);
        m.gate_up = I.tiles(q + "experts.gate_up_proj", lw.moe.gate_up, q4::ENC_I4T, err);
        const bool down_i8 = lw.moe.down.enc == q4::ENC_I8T;
        m.down = I.tiles(q + "experts.down_proj", lw.moe.down, down_i8 ? q4::ENC_I8T : q4::ENC_I4T, err);
        m.gate_up_stride = static_cast<size_t>(lw.moe.gate_up.mat_stride);
        m.down_stride = static_cast<size_t>(lw.moe.down.mat_stride);
        m.down_i8 = down_i8;
        I.layer_h.moe = {reinterpret_cast<const uint16_t *>(lw.moe.router.base),
                         reinterpret_cast<const uint16_t *>(lw.moe.shared_gate.base),
                         lw.moe.sh_gate.base, lw.moe.sh_up.base, lw.moe.sh_down.base, lw.moe.gate_up.base, lw.moe.down.base,
                         m.gate_up_stride, m.down_stride, down_i8};
    }
    // The module's final mixer (mtp.py 404-420) and the main model's LM head (mtp.py 503-505: shared).
    I.hc("mtp.hyper_connection_mixer.", w.mixer, false, I.head_d.mixer, I.head_h.mixer, err);
    if (I.opt.lm_head_dev != nullptr) {
        if (err.empty() && main.lm_head.enc != q4::ENC_I8T) err = "the main LM head is not i8t (policy tiles-v1)";
        I.head_d.lm_head = I.opt.lm_head_dev;
    } else {
        I.head_d.lm_head = I.tiles("lm_head.weight", main.lm_head, q4::ENC_I8T, err);
    }
    I.head_h.lm_head = main.lm_head.base;
    // fc_embedding, fc_hidden (mtp.py 363, 369-371): i8t under tiles-v1 (convert/q4policy.py, group mtp_fc).
    I.fc_emb_d = I.tiles("mtp.fc_embedding.weight", w.fc_emb, q4::ENC_I8T, err);
    I.fc_hidden_d = I.tiles("mtp.fc_hidden.weight", w.fc_hidden, q4::ENC_I8T, err);
    I.norm_e_d = I.floats(w.norm_emb1p, err);
    I.norm_h_d = I.floats(w.norm_hidden1p, err);
    if (!err.empty()) return nullptr;
    I.split = default_split(I.hid / 16, I.hid / 128);
    if (I.opt.twins) {
        const size_t n = static_cast<size_t>(I.hid) * static_cast<size_t>(I.hid), g = n / 128;
        I.fc_emb_q.resize(n);
        I.fc_hidden_q.resize(n);
        I.fc_emb_s.resize(g);
        I.fc_hidden_s.resize(g);
        const char *e = unpack_i8t(w.fc_emb.base, I.hid, I.hid, I.fc_emb_q.data(), I.fc_emb_s.data());
        if (e == nullptr) e = unpack_i8t(w.fc_hidden.base, I.hid, I.hid, I.fc_hidden_q.data(), I.fc_hidden_s.data());
        if (e != nullptr) {
            err = std::string("the fc matrices of the draft module: ") + e;
            return nullptr;
        }
    }

    // ---- the buffers, the state, the steps ----
    const size_t H = static_cast<size_t>(I.hid), HH = static_cast<size_t>(I.hh), V = MAX_VEC;
    bool ok = I.make(I.emb, "mtp.emb", V * H * 4) && I.make(I.en, "mtp.en", V * H * 4) &&
              I.make(I.en_p8, "mtp.en_p8", V * H * 4) && I.make(I.en_sx, "mtp.en_sx", V * 4) &&
              I.make(I.hn, "mtp.hn", V * HH * 4) && I.make(I.hn_p8, "mtp.hn_p8", V * HH * 4) &&
              I.make(I.hn_sx, "mtp.hn_sx", V * STREAMS * 4) && I.make(I.e, "mtp.e", V * H * 4) &&
              I.make(I.ones, "mtp.ones", V * STREAMS * 4);
    I.argmax_pinned = static_cast<int32_t *>(q4g_host_alloc(sizeof(int32_t)));
    if (!ok || I.argmax_pinned == nullptr) {
        err = "no memory for the buffers of the draft module";
        return nullptr;
    }
    const std::vector<float> ones(V * STREAMS, 1.f);
    if (!q4g_dev_upload(I.ones.dev, ones.data(), ones.size() * 4)) {
        err = "an upload failed";
        return nullptr;
    }
    if (I.opt.twins) std::memcpy(I.ones.host, ones.data(), ones.size() * 4);
    I.emb_rows.resize(V * H);
    I.xi.resize(V * HH);
    StateShape ss = {};
    ss.delta = s.delta;
    ss.delta_layers = 0;
    ss.attn = s.attn;
    ss.attn_layers = 1;
    ss.cache_format = I.opt.cache_format;
    I.state.reset(new SeqState(ss, I.opt.twins));
    if (I.state->error() != nullptr) {
        err = std::string("the state of the draft module: ") + I.state->error();
        return nullptr;
    }
    for (const SeqState::CacheArray &a : I.state->cache_arrays()) I.device_bytes += a.rows * a.row_bytes;
    // Build MAX_VEC first so keep_steps[MAX_VEC] owns the shared Step scratch buffers when twins are off.
    for (int n : {MAX_VEC, 1})
        if (I.step_for(n, false, err) == nullptr) return nullptr;
    if (I.step_for(1, true, err) == nullptr) return nullptr;
    return mtp;
}

const q4::MtpModel &Mtp::core() const { return *impl_->m; }
int Mtp::vocab() const { return impl_->vocab; }
int Mtp::hh() const { return impl_->hh; }
size_t Mtp::device_bytes() const { return impl_->device_bytes; }
int64_t Mtp::rows() const { return impl_->rows; }

const char *Mtp::reset() {
    Impl &I = *impl_;
    if (!I.state->reset()) return "the reset of the draft module's state failed";
    I.rows = 0;
    I.draft1 = -1;
    I.head_ready = false;
    I.last_step = nullptr;
    return nullptr;
}

const char *Mtp::truncate(int64_t t) {
    Impl &I = *impl_;
    if (t == I.rows) return nullptr;
    // The streams of row t - 1 are gone, so draft 1 cannot be made again: out of step until reset (MtpSource then
    // proposes nothing).
    I.rows = -1;
    I.head_ready = false;
    I.last_step = nullptr;
    return nullptr;
}

bool Mtp::draft_ready() const { return impl_->rows >= 1 && impl_->head_ready && impl_->last_step != nullptr; }

const char *Mtp::append(const float *hidden_dev, const float *hidden_host, const int32_t *next_tokens, int n, bool head) {
    Impl &I = *impl_;
    if (I.rows < 0) return "the draft module is out of step with the model (truncate): reset it";
    if (hidden_dev == nullptr || next_tokens == nullptr || n < 1 || (I.opt.twins && hidden_host == nullptr))
        return "append needs the streams and the next tokens of at least one row";
    if (I.rows + n > I.shape.attn.max_tokens) return "the cache of the draft module has no room for these rows";
    const size_t HH = static_cast<size_t>(I.hh);
    // Q4G_MTP_WIDE=0 in the environment: rows without the head in blocks of MAX_VEC, as before the wide passes.
    static const bool wide_on = std::getenv("Q4G_MTP_WIDE") == nullptr || std::string(std::getenv("Q4G_MTP_WIDE")) != "0";
    for (int done = 0; done < n;) {
        // Rows without the head: wide passes of up to WIDE_MAX_POS rows (the layer reads its matrices once a pass).
        if (!head && wide_on && !I.wide_off && !I.opt.twins && n - done >= 2 * MAX_VEC) {
            const int W = std::min((n - done) / MAX_VEC * MAX_VEC, static_cast<int>(kMtpWidePos));
            std::string err;
            WideStep *ws = I.wide_for(W, err);
            if (ws == nullptr) {
                std::fprintf(stderr, "draft module: no wide passes (%s)\n", err.c_str());
                I.wide_off = true;
                continue;
            }
            I.head_ready = false;
            I.draft1 = -1;
            I.last_step = nullptr;
            if (const char *e = I.pass_wide(*ws, W, hidden_dev + static_cast<size_t>(done) * HH, next_tokens + done)) {
                I.rows = -1;   // the state may hold part of the rows
                return e;
            }
            I.rows += W;
            done += W;
            continue;
        }
        const int B = std::min(MAX_VEC, n - done);
        // Only the last block of a call with head = true needs the head (draft 1 after the last row).
        const bool with_head = head && done + B == n;
        std::string err;
        Step *st = I.step_for(B, false, err, with_head);
        if (st == nullptr) return I.fail(err);
        I.head_ready = false;
        if (const char *e = I.pass(*st, B, hidden_dev + static_cast<size_t>(done) * HH,
                                   I.opt.twins ? hidden_host + static_cast<size_t>(done) * HH : nullptr, next_tokens + done,
                                   with_head ? &I.draft1 : nullptr)) {
            I.rows = -1;   // the state may hold part of the block
            return e;
        }
        I.head_ready = with_head;
        if (!with_head) I.draft1 = -1;
        I.rows += B;
        I.last_step = st;
        I.last_pos = B - 1;
        done += B;
    }
    return nullptr;
}

const char *Mtp::draft(int k, int32_t *drafts, float *logits) {
    Impl &I = *impl_;
    if (k < 1 || k > MAX_DRAFTS || drafts == nullptr) return "draft needs 1 <= k <= MAX_DRAFTS";
    if (I.rows < 1 || I.last_step == nullptr) return "draft needs at least one kept row";
    if (!I.head_ready) return "draft needs the head after the last kept row: the last append was made with head = false";
    const size_t HH = static_cast<size_t>(I.hh), V = static_cast<size_t>(I.vocab);
    // Draft 1: the head after the last kept row (core/q4_mtp.cpp mtp_draft; speculator.py 351-355, 370-372).
    drafts[0] = I.draft1;
    if (logits != nullptr &&
        !q4g_dev_download(logits, I.last_step->dev.logits + static_cast<size_t>(I.last_pos) * V, V * sizeof(float)))
        return "the download of the logits failed";
    if (k == 1) return nullptr;
    // Drafts 2 .. k: temporary rows, each from the streams after the row before and the draft before
    // (speculator.py 482-492, 494-499; core/q4_mtp.h "Draft steps"), then the state of before.
    if (!I.state->save_dev(I.snap_dev, false)) return "the snapshot of the draft module's state failed";
    if (I.opt.twins) I.state->save_host(I.snap_host);
    Step &st = *I.draft_step;
    const float *prev_d = I.last_step->dev.h + static_cast<size_t>(I.last_pos) * HH;
    const float *prev_h = I.opt.twins ? I.last_step->host.h + static_cast<size_t>(I.last_pos) * HH : nullptr;
    const char *e = nullptr;
    for (int j = 1; j < k && e == nullptr; ++j) {
        e = I.pass(st, 1, prev_d, prev_h, drafts + j - 1, drafts + j);
        if (e == nullptr && logits != nullptr && !q4g_dev_download(logits + static_cast<size_t>(j) * V, st.dev.logits, V * sizeof(float)))
            e = "the download of the logits failed";
        prev_d = st.dev.h;
        prev_h = I.opt.twins ? st.host.h : nullptr;
    }
    if (!I.state->load_dev(I.snap_dev, false)) return "the draft module's state cannot be put back";
    if (I.opt.twins && !I.state->load_host(I.snap_host)) return "the draft module's mirror cannot be put back";
    return e;
}

bool Mtp::last_streams(std::vector<float> &out) const {
    const Impl &I = *impl_;
    if (I.last_step == nullptr) return false;
    out.resize(static_cast<size_t>(I.hh));
    return q4g_dev_download(out.data(), I.last_step->dev.h + static_cast<size_t>(I.last_pos) * I.hh, out.size() * sizeof(float));
}

const char *Mtp::check() {
    Impl &I = *impl_;
    if (!I.opt.twins) return "check needs MtpOptions::twins";
    std::vector<unsigned char> buf;
    for (const Twin *t : I.twins_list) {
        buf.resize(t->bytes);
        if (!q4g_dev_download(buf.data(), t->dev, t->bytes)) return "download failed";
        if (std::memcmp(buf.data(), t->host, t->bytes) != 0) return t->name;
    }
    // Every buffer of the steps but argmax_part: the partial results of the argmax kernel, which its twin does not
    // make (twin_argmax scans the logits at once; q4g_nodes_twin.cpp), so Step::first_difference is not used here.
    const auto step_diff = [&buf](const Step &st) -> const char * {
        for (const Step::Buffer &b : st.buffers()) {
            if (std::strcmp(b.name, "argmax_part") == 0) continue;
            buf.resize(b.bytes);
            if (!q4g_dev_download(buf.data(), b.dev, b.bytes)) return "download failed";
            if (std::memcmp(buf.data(), b.host, b.bytes) != 0) return b.name;
        }
        return nullptr;
    };
    for (auto *steps : {I.keep_steps, I.fill_steps})
        for (int n = 0; n <= MAX_VEC; ++n)
            if (steps[n])
                if (const char *e = step_diff(*steps[n])) return e;
    if (const char *e = step_diff(*I.draft_step)) return e;
    return I.state->first_difference();
}

bool Mtp::state_bytes(std::vector<uint8_t> &out) const { return impl_->state->save_dev(out, true); }

size_t Mtp::light_bytes(bool with_cache_rows) const {
    const Impl &I = *impl_;
    return I.rows < 0 ? 0 : I.state->snapshot_bytes(I.rows, with_cache_rows);
}

const char *Mtp::save_light(std::vector<uint8_t> &out, bool with_cache_rows) const {
    const Impl &I = *impl_;
    if (I.rows < 0) return "the draft module is out of step: no state to save";
    if (I.state->tokens(true) != I.rows) return "the draft module's state does not hold its rows";
    if (!I.state->save_dev(out, with_cache_rows)) return "the download of the draft module's state failed";
    return nullptr;
}

const char *Mtp::load_light(const uint8_t *in, size_t n, bool with_cache_rows) {
    Impl &I = *impl_;
    I.rows = -1;
    I.head_ready = false;
    I.last_step = nullptr;
    I.draft1 = -1;
    if (I.opt.twins) return "the snapshots of the draft module are not made with twins";
    if (!I.state->load_dev(in, n, with_cache_rows)) return "the draft module's state does not fit (or its upload failed)";
    I.rows = I.state->tokens(true);
    return nullptr;
}

size_t Mtp::cache_rows_bytes(int64_t from, int64_t to) const { return impl_->state->cache_rows_bytes(from, to); }

const char *Mtp::save_cache_rows(int64_t from, int64_t to, uint8_t *out) const {
    const Impl &I = *impl_;
    if (from < 0 || to < from || to > I.rows) return "the draft module does not hold these rows";
    if (to > from && !I.state->save_cache_rows(from, to, out)) return "the download of the draft module's rows failed";
    return nullptr;
}

const char *Mtp::load_cache_rows(int64_t from, int64_t to, const uint8_t *in) {
    Impl &I = *impl_;
    if (I.opt.twins) return "the snapshots of the draft module are not made with twins";
    if (from < 0 || to < from || to > I.shape.attn.max_tokens) return "these rows do not fit the draft module's cache";
    // Rows at or above rows() are not part of the state; rows below it are the caller's business (load_light follows).
    if (to > from && !I.state->load_cache_rows(from, to, in)) return "the upload of the draft module's rows failed";
    return nullptr;
}

// ---- the module in the snapshots of the main model ----

void MtpKnownRows::set(const int32_t *tokens, int64_t n_tokens, int64_t rows) {
    rows_ = std::max<int64_t>(0, std::min(rows, n_tokens - 1));
    tokens_.assign(tokens, tokens + std::max<int64_t>(0, std::min(n_tokens, rows_ + 1)));
}

int64_t MtpKnownRows::valid_for(const int32_t *tokens, int64_t n) const {
    const int64_t m = std::min<int64_t>(n, static_cast<int64_t>(tokens_.size()));
    int64_t same = 0;
    while (same < m && tokens_[static_cast<size_t>(same)] == tokens[same]) ++same;
    return std::max<int64_t>(0, std::min(rows_, same - 1));   // row i needs the tokens [0, i + 2)
}

namespace {

// The header of a light part (MtpPart, q4g_mtp.h): fixed layout, no padding.
struct LightHead {
    uint64_t magic;
    int64_t t, rows;
    int32_t waiting, whole, hh, unused;
    int32_t next[MAX_VEC];
    uint64_t state_bytes;
};
static_assert(sizeof(LightHead) == 8 + 16 + 16 + 4 * MAX_VEC + 8, "LightHead has padding");

struct RowsHead {
    uint64_t magic;
    int64_t from, to;
    uint64_t bytes;
};
static_assert(sizeof(RowsHead) == 32, "RowsHead has padding");

}  // namespace

bool MtpPart::can_save(const Mtp &mtp, int64_t t, const MtpWaiting &w) {
    return w.n >= 1 && w.n <= MAX_VEC && w.streams_dev != nullptr && mtp.rows() >= 0 && mtp.rows() + w.n == t;
}

size_t MtpPart::light_bytes(const Mtp &mtp, const MtpWaiting &w, bool whole) {
    return sizeof(LightHead) + static_cast<size_t>(w.n) * static_cast<size_t>(mtp.hh()) * sizeof(float) +
           mtp.light_bytes(whole) + kTailBytes;
}

const char *MtpPart::save_light(const Mtp &mtp, int64_t t, const MtpWaiting &w, bool whole, std::vector<uint8_t> &out) {
    if (!can_save(mtp, t, w)) return "the draft module is not in step with the model";
    LightHead h = {};
    h.magic = kLight;
    h.t = t;
    h.rows = mtp.rows();
    h.waiting = w.n;
    h.whole = whole ? 1 : 0;
    h.hh = mtp.hh();
    for (int i = 0; i + 1 < w.n; ++i) h.next[i] = w.next[i];
    std::vector<uint8_t> state;
    if (const char *e = mtp.save_light(state, whole)) return e;
    h.state_bytes = state.size();
    const size_t streams = static_cast<size_t>(w.n) * static_cast<size_t>(h.hh) * sizeof(float);
    const size_t start = out.size(), part = sizeof h + streams + state.size();
    out.resize(start + part + kTailBytes);
    uint8_t *p = out.data() + start;
    std::memcpy(p, &h, sizeof h);
    if (!q4g_dev_download(p + sizeof h, w.streams_dev, streams)) {
        out.resize(start);
        return "the download of the waiting rows of the draft module failed";
    }
    std::memcpy(p + sizeof h + streams, state.data(), state.size());
    const uint64_t tail[2] = {static_cast<uint64_t>(part), kTail};
    std::memcpy(p + part, tail, sizeof tail);
    return nullptr;
}

int64_t MtpPart::rows_from(const Mtp &mtp, int64_t from) {
    return std::max<int64_t>(0, std::min<int64_t>(from - MAX_VEC, mtp.rows()));
}

size_t MtpPart::rows_bytes(const Mtp &mtp, int64_t from) {
    if (mtp.rows() < 0) return 0;
    return sizeof(RowsHead) + mtp.cache_rows_bytes(rows_from(mtp, from), mtp.rows());
}

const char *MtpPart::save_rows(const Mtp &mtp, int64_t from, uint8_t *out) {
    if (mtp.rows() < 0) return "the draft module is out of step: no rows to save";
    RowsHead h = {kRows, rows_from(mtp, from), mtp.rows(), 0};
    h.bytes = mtp.cache_rows_bytes(h.from, h.to);
    std::memcpy(out, &h, sizeof h);
    return mtp.save_cache_rows(h.from, h.to, out + sizeof h);
}

void MtpPart::split(const uint8_t *p, size_t n, size_t &main_n, const uint8_t *&part, size_t &part_n) {
    main_n = n;
    part = nullptr;
    part_n = 0;
    if (p == nullptr || n < kTailBytes + sizeof(LightHead)) return;
    uint64_t tail[2];
    std::memcpy(tail, p + n - kTailBytes, sizeof tail);
    if (tail[1] != kTail || tail[0] < sizeof(LightHead) || tail[0] > n - kTailBytes) return;
    const uint8_t *q = p + n - kTailBytes - tail[0];
    uint64_t magic;
    std::memcpy(&magic, q, sizeof magic);
    if (magic != kLight) return;
    main_n = n - kTailBytes - static_cast<size_t>(tail[0]);
    part = q;
    part_n = static_cast<size_t>(tail[0]);
}

bool MtpPart::restore(Mtp &mtp, const int32_t *tokens, int64_t t, const uint8_t *light, size_t light_n,
                      const std::vector<Block> &rows, MtpKnownRows &known, MtpWaiting &w, std::string &why) {
    w.n = 0;
    // The rows the cache holds for these tokens, then the row parts: the rows [0, have) are those of the tokens.
    int64_t have = known.valid_for(tokens, t);
    std::vector<std::pair<int64_t, int64_t>> got;
    bool rows_ok = true;
    for (const Block &b : rows) {
        RowsHead h;
        if (b.p == nullptr || b.n < sizeof h) continue;
        std::memcpy(&h, b.p, sizeof h);
        if (h.magic != kRows || h.from < 0 || h.to < h.from || h.to > t || h.bytes != b.n - sizeof h ||
            h.bytes != mtp.cache_rows_bytes(h.from, h.to)) {
            why = "a row part of the draft module does not fit";
            continue;
        }
        if (mtp.load_cache_rows(h.from, h.to, b.p + sizeof h) != nullptr) {
            rows_ok = false;   // the cache is not defined now
            break;
        }
        got.emplace_back(h.from, h.to);
    }
    if (!rows_ok) {
        known.clear();
        why = "the upload of the draft module's rows failed";
        return false;
    }
    std::sort(got.begin(), got.end());
    for (const auto &r : got)
        if (r.first <= have) have = std::max(have, r.second);
    known.set(tokens, t, have);

    if (light == nullptr) {
        if (why.empty()) why = "the snapshot has no state of the draft module";
        return false;
    }
    LightHead h;
    if (light_n < sizeof h) {
        why = "the draft module's part is cut short";
        return false;
    }
    std::memcpy(&h, light, sizeof h);
    const size_t streams = h.waiting >= 1 && h.waiting <= MAX_VEC && h.hh == mtp.hh()
                               ? static_cast<size_t>(h.waiting) * static_cast<size_t>(h.hh) * sizeof(float) : 0;
    if (h.magic != kLight || streams == 0 || h.t != t || h.rows != t - h.waiting ||
        light_n != sizeof h + streams + h.state_bytes) {
        why = "the draft module's part does not fit this model or these tokens";
        return false;
    }
    if (h.whole == 0 && have < h.rows) {
        why = "the draft module's cache does not hold the rows of the snapshot";
        return false;
    }
    if (const char *e = mtp.load_light(light + sizeof h + streams, static_cast<size_t>(h.state_bytes), h.whole != 0)) {
        if (h.whole != 0) known.clear();
        why = e;
        return false;
    }
    if (mtp.rows() != h.rows || !q4g_dev_upload(w.streams_dev, light + sizeof h, streams)) {
        mtp.truncate(-1);
        why = "the waiting rows of the draft module cannot be put back";
        return false;
    }
    w.n = h.waiting;
    for (int i = 0; i < MAX_VEC; ++i) w.next[i] = i + 1 < w.n ? h.next[i] : 0;
    known.set(tokens, t, h.rows);
    return true;
}

// ---- MtpSource ----

const char *MtpSource::append(const int32_t * /* tokens */, int n) {
    text_ += n;
    return nullptr;
}

bool MtpSource::available() const {
    return mtp_ != nullptr && mtp_->rows() >= 1 && mtp_->rows() == text_ - 1 && mtp_->draft_ready();
}

void MtpSource::propose(int max, Drafts &out) {
    out.n = 0;
    out.key = -1;
    const int k = std::min(std::min(max, max_), MAX_DRAFTS);
    if (k < 1) return;
    if (!available()) {
        ++failures_;
        return;
    }
    if (const char *e = mtp_->draft(k, out.token)) {
        ++failures_;
        error_ = e;
        return;
    }
    out.n = k;
    for (int i = 0; i < k; ++i) out.q[i] = -1.f;
    ++proposals_;
    passes_ += k - 1;
}

void MtpSource::plan(int max, DraftPlan &out) {
    out = DraftPlan();
    out.max = std::max(0, std::min(std::min(max, max_), MAX_DRAFTS));
    if (!available()) return;   // free: propose() gives no drafts (and counts the failure)
    for (int i = 1; i < out.max; ++i) out.cost_ms[i] = std::max(pass_ms_, 0.0);
}

// ---- CombinedSource ----

CombinedSource::CombinedSource(LookupSource &lookup, DraftSource &module, const CombinedOptions &o)
    : lookup_(lookup), module_(module), opt_(o) {
    counts_.prior_q = o.prior_q;
    counts_.prior_weight = o.prior_weight;
    counts_.decay = o.decay;
}

void CombinedSource::reset() {
    lookup_.reset();
    module_.reset();
    counts_.clear();
    for (Pending &p : pending_) p.active = false;
    next_pending_ = 0;
    text_ = 0;
    for (int64_t &c : picks_) c = 0;
    last_ = NONE;
    planned_ = false;
}

void CombinedSource::restart() {
    lookup_.reset();
    module_.reset();
    for (Pending &p : pending_) p.active = false;
    next_pending_ = 0;
    text_ = 0;
    last_ = NONE;
    planned_ = false;
}

const char *CombinedSource::append(const int32_t *tokens, int n) {
    // The module's proposals against the text (as LookupSource::score): position i of a proposal is scored when
    // the drafts before it were right.
    for (int j = 0; j < n; ++j) {
        const int64_t p = text_ + j;
        for (Pending &q : pending_) {
            if (!q.active) continue;
            const int64_t i = p - q.start;
            if (i < 0 || i >= q.n) {
                q.active = false;
                continue;
            }
            if (q.token[i] != tokens[j]) {
                counts_.record(q.n, static_cast<int>(i));
                q.active = false;
            } else if (i + 1 == q.n) {
                counts_.record(q.n, q.n);
                q.active = false;
            }
        }
    }
    text_ += n;
    planned_ = false;
    if (const char *e = lookup_.append(tokens, n)) return e;
    return module_.append(tokens, n);
}

bool CombinedSource::take_module(Drafts &out) {
    if (out.n <= 0) return false;
    out.key = 0;
    for (int i = 0; i < out.n; ++i) out.q[i] = opt_.give_q ? static_cast<float>(counts_.q(i)) : -1.0f;
    Pending &p = pending_[next_pending_];
    next_pending_ = (next_pending_ + 1) % MAX_VEC;
    p.start = text_;
    p.n = out.n;
    for (int i = 0; i < out.n; ++i) p.token[i] = out.token[i];
    p.active = true;
    return true;
}

void CombinedSource::plan(int max, DraftPlan &out) {
    out = DraftPlan();
    planned_ = false;
    if (max < 1) return;
    lookup_.propose(max, plan_look_);
    const bool trust_lookup = plan_look_.n > 0 && (opt_.threshold < 0 || plan_look_.q[0] > opt_.threshold);
    Pick pick = trust_lookup ? LOOKUP : NONE;
    if (!trust_lookup) {
        if (module_.available()) {
            pick = MODULE;
            module_.plan(max, out);
            for (int i = 0; i < out.max; ++i) out.q[i] = opt_.give_q ? static_cast<float>(counts_.q(i)) : -1.0f;
        } else {
            Drafts none;
            module_.propose(max, none);   // unavailable: no work, counts the failure as propose() did
            pick = plan_look_.n > 0 ? LOOKUP : NONE;
        }
    }
    if (pick == LOOKUP) {
        out.max = plan_look_.n;
        for (int i = 0; i < plan_look_.n; ++i) out.q[i] = plan_look_.q[i];
    }
    planned_ = true;
    plan_text_ = text_;
    plan_pick_ = pick;
    last_ = pick;
    ++picks_[pick];
}

void CombinedSource::propose(int max, Drafts &out) {
    out.n = 0;
    out.key = -1;
    if (planned_ && plan_text_ == text_) {   // the choice of plan()
        planned_ = false;
        if (max < 1) return;
        if (plan_pick_ == MODULE) {
            module_.propose(max, out);
            if (take_module(out)) return;
            // The module failed: the lookup drafts, if any (the pick moves with it).
            --picks_[MODULE];
            last_ = plan_look_.n > 0 ? LOOKUP : NONE;
            ++picks_[last_];
            out.n = 0;
            out.key = -1;
        }
        if (plan_look_.n > 0) {
            out = plan_look_;
            out.n = std::min(out.n, max);
        }
        return;
    }
    planned_ = false;
    last_ = NONE;
    if (max < 1) return;
    Drafts look;
    lookup_.propose(max, look);
    const bool trust_lookup = look.n > 0 && (opt_.threshold < 0 || look.q[0] > opt_.threshold);
    if (!trust_lookup) {
        module_.propose(max, out);
        if (take_module(out)) {
            last_ = MODULE;
            ++picks_[MODULE];
            return;
        }
    }
    if (look.n > 0) {   // trusted, or the module had none
        out = look;
        last_ = LOOKUP;
    }
    ++picks_[last_];
}

}  // namespace q4g
