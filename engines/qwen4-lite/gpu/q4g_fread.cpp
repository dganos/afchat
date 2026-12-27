// q4g_fread.cpp: the float read path (q4g_fread.h): the checks of a node, its twin, its node in the wide step
// (WideStep::add_fread), and on the emulator the launch (it runs the twin: the device kernels are nvcc only).
#include "q4g_fread.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "q4g_rt.h"
#include "q4g_tiles.h"
#include "q4g_twin.h"
#include "q4g_wide.h"

namespace q4g {

q4g_fread_part fread_part_of(const q4g_lin_part &p, const float *x, int n_vec, int max_entries) {
    q4g_fread_part f = {};
    f.kind = p.kind;
    f.rows = p.rows;
    f.cols = p.cols;
    f.w = p.w;
    f.w_stride = p.w_stride;
    f.x = x;
    f.y = p.y;
    f.list = p.list;
    f.in_shift = p.in_shift;
    f.n_vec = n_vec;
    f.max_entries = max_entries;
    return f;
}

namespace {
int env_or(const char *name, int otherwise) {
    const char *e = std::getenv(name);
    return e != nullptr ? std::atoi(e) : otherwise;
}
// Q4G_FREAD_TILES: the most tiles per warp of the dense kernel (0: no dense kernel).
int dense_tiles() {
    static const int v = [] {
        const int n = env_or("Q4G_FREAD_TILES", FREAD_MAX_TPW);
        return n >= 4 ? 4 : n >= 2 ? 2 : n == 1 ? 1 : 0;
    }();
    return v;
}
// Q4G_FREAD_DENSE_VEC: vectors per block of every dense part (0: by the number of blocks).
int dense_vec() {
    static const int v = [] {
        const int n = env_or("Q4G_FREAD_DENSE_VEC", 0);
        return n == 8 || n == 16 || n == 32 ? n : 0;
    }();
    return v;
}
// Q4G_FREAD_DENSE_MIN: the fewest tiles of a part that the dense kernel takes.
int dense_min_tiles() {
    static const int v = std::max(1, env_or("Q4G_FREAD_DENSE_MIN", 64));
    return v;
}
// Q4G_FREAD_DENSE_MIN_VEC: the fewest vectors of a part of more than 512 columns that the dense kernel takes.
int dense_min_vec() {
    static const int v = std::max(1, env_or("Q4G_FREAD_DENSE_MIN_VEC", 384));
    return v;
}
}  // namespace

int fread_few_blocks() {
    if (const char *e = std::getenv("Q4G_FREAD_FEW_BLOCKS")) {
        const int v = std::atoi(e);
        if (v >= 1) return v;
    }
    return std::max(FREAD_FEW_BLOCKS, 2 * q4g_sm_count());
}

const char *fread_finish(q4g_fread_args &a) {
    if (a.n_parts < 1 || a.n_parts > LIN_MAX_PARTS) return "a float node has 1..LIN_MAX_PARTS parts";
    if (a.vec == 0) a.vec = 32;
    if (a.vec != 16 && a.vec != 32 && a.vec != 64) return "vec must be 16, 32 or 64";
    long long blocks = 0, dense_blocks = 0;
    for (int k = 0; k < a.n_parts; ++k) {
        q4g_fread_part &p = a.part[k];
        p.tpw = 0;
        p.dense_vec = 0;
        if (p.kind != LIN_I4T && p.kind != LIN_I8T && p.kind != LIN_F16) return "a float part is LIN_I4T, LIN_I8T or LIN_F16";
        if (p.kind == LIN_F16 && p.list != nullptr) return "a binary16 part cannot have a work list";
        if (p.w == nullptr || p.x == nullptr || p.y == nullptr) return "a float part needs its weights, x and y";
        if (p.rows < 1 || p.cols < I4T_GROUP_COLS || p.cols % I4T_GROUP_COLS != 0) return "cols must be a positive multiple of 128";
        if (reinterpret_cast<uintptr_t>(p.w) % 16 != 0 || reinterpret_cast<uintptr_t>(p.x) % 16 != 0)
            return "the tile data and x must start at a multiple of 16 bytes";
        p.kways = 1;
        p.row_blocks = (tile_count(p.rows) + FREAD_WARPS - 1) / FREAD_WARPS;
        const int few_blocks = fread_few_blocks();
        if (p.list == nullptr && p.n_vec >= 1 && p.cols / I4T_GROUP_COLS >= 8 &&
            static_cast<long long>(p.row_blocks) * ((p.n_vec + a.vec - 1) / a.vec) < few_blocks) {
            p.kways = FREAD_KWAYS;
            const int tiles = FREAD_WARPS / FREAD_KWAYS;
            p.row_blocks = (tile_count(p.rows) + tiles - 1) / tiles;
        }
        if (p.list != nullptr) {
            if (a.vec < FREAD_ENTRY_VEC) return "vec must be at least FREAD_ENTRY_VEC for a part with a work list";
            if (p.max_entries < 1 || p.max_entries > fread_list_entries(WIDE_MAX_POS, MAX_EXPERTS))
                return "max_entries must be in 1..fread_list_entries(WIDE_MAX_POS, MAX_EXPERTS)";
            if (p.in_shift < 0 || p.in_shift > 16) return "in_shift must be in 0..16";
            if (p.w_stride % 16 != 0) return "w_stride must be a multiple of 16";
            p.batches = p.max_entries;
        } else {
            if (p.n_vec < 1 || p.n_vec > WIDE_MAX_POS * TOP_K || p.in_shift != 0) return "n_vec must be in 1..WIDE_MAX_POS * TOP_K";
            p.batches = (p.n_vec + a.vec - 1) / a.vec;
        }
        p.first_block = static_cast<int>(blocks);
        // The dense kernel for a part of at least dense_min_tiles() tiles (measured, bench of 512 positions: parts of
        // few rows, the `down` and `inject` matrices and the router, are faster with the blocks of fr_block).
        // And only with many vectors or few columns (bench, 256 / 104 / 32 positions: delta.lin_in and lin_qkv are
        // slower with it under 512 positions; lin_up, 8192 x 256, is faster at every size).
        if (p.list == nullptr && p.split == 0 && dense_tiles() != 0 && tile_count(p.rows) >= dense_min_tiles() &&
            (p.n_vec >= dense_min_vec() || p.cols <= 512)) {
            const int tiles = tile_count(p.rows);
            int tpw = tiles >= 64 ? 4 : tiles > FREAD_WARPS ? 2 : 1;
            if (tpw > dense_tiles()) tpw = dense_tiles();
            p.dense_vec = dense_vec() != 0 ? dense_vec() : 32;
            p.batches = (p.n_vec + p.dense_vec - 1) / p.dense_vec;
            const int sm = q4g_sm_count();
            while (tpw > 1 &&
                   static_cast<long long>((tiles + FREAD_WARPS * tpw - 1) / (FREAD_WARPS * tpw)) * p.batches < sm)
                tpw /= 2;
            p.tpw = tpw;
            p.kways = 1;
            p.row_blocks = (tiles + FREAD_WARPS * tpw - 1) / (FREAD_WARPS * tpw);
            dense_blocks += static_cast<long long>(p.row_blocks) * p.batches;
            if (dense_blocks > 0x7fffffffLL) return "too many blocks for one launch";
            continue;   // no blocks in the launch of the other parts
        }
        blocks += static_cast<long long>(p.row_blocks) * p.batches;
        if (blocks > 0x7fffffffLL) return "too many blocks for one launch";
    }
    a.n_blocks = static_cast<int>(blocks);
    a.dense_blocks = static_cast<int>(dense_blocks);
    return fread_allow(a.vec);
}

namespace {

float half_round(float v) { return q4g::half_to_float(q4g::float_to_half(v)); }

// One vector of a part: y[vout][r] for the rows of the matrix (q: the weights as floats, scales: binary16 per
// (row, group); for LIN_F16 q holds the binary16 values and every scale is 1).
void twin_rows(const q4g_fread_part &p, const std::vector<float> &q, const std::vector<uint16_t> &scales, int vin, int vout) {
    const int n_groups = p.cols / I4T_GROUP_COLS, kw = p.kways > 1 ? p.kways : 1;
    const int passes = p.split != 0 ? 2 : 1, chunk_groups = FREAD_CHUNK_COLS / I4T_GROUP_COLS;
    std::vector<float> xs[2];
    for (int ps = 0; ps < passes; ++ps) xs[ps].resize(static_cast<size_t>(p.cols));
    for (int c = 0; c < p.cols; ++c) {
        const float v = p.x[static_cast<size_t>(vin) * p.cols + c], h = half_round(v);
        xs[0][static_cast<size_t>(c)] = h;
        if (passes == 2) xs[1][static_cast<size_t>(c)] = half_round(v - h);
    }
    for (int r = 0; r < p.rows; ++r) {
        float y = 0.f;
        for (int k = 0; k < kw; ++k) {
            float part = 0.f;
            for (int g0 = 0; g0 < n_groups; g0 += chunk_groups)   // chunks of 4 groups: xh, then xl
                for (int ps = 0; ps < passes; ++ps)
                    for (int g = g0; g < g0 + chunk_groups && g < n_groups; ++g) {
                        if (g % kw != k) continue;
                        double s = 0.0;
                        for (int c = g * I4T_GROUP_COLS; c < (g + 1) * I4T_GROUP_COLS; ++c)
                            s += static_cast<double>(q[static_cast<size_t>(r) * p.cols + c]) * static_cast<double>(xs[ps][static_cast<size_t>(c)]);
                        const float scale = p.kind == LIN_F16 ? 1.f : half_to_float(scales[static_cast<size_t>(r) * n_groups + g]);
                        part = std::fmaf(scale, static_cast<float>(s), part);
                    }
            y = k == 0 ? part : y + part;
        }
        p.y[static_cast<size_t>(vout) * p.rows + r] = y;
    }
}

void unpack(const q4g_fread_part &p, const uint8_t *w, std::vector<float> &q, std::vector<uint16_t> &scales) {
    const size_t n = static_cast<size_t>(p.rows) * p.cols;
    q.resize(n);
    if (p.kind == LIN_F16) {
        const uint16_t *h = reinterpret_cast<const uint16_t *>(w);
        for (size_t i = 0; i < n; ++i) q[i] = half_to_float(h[i]);
        return;
    }
    std::vector<int8_t> qi(n);
    scales.resize(static_cast<size_t>(p.rows) * (p.cols / I4T_GROUP_COLS));
    (p.kind == LIN_I4T ? unpack_i4t : unpack_i8t)(w, p.rows, p.cols, qi.data(), scales.data());
    for (size_t i = 0; i < n; ++i) q[i] = qi[i];
}

}  // namespace

void twin_fread(const q4g_fread_args &a) {
    std::vector<float> q;
    std::vector<uint16_t> scales;
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_fread_part &p = a.part[k];
        const uint8_t *w = static_cast<const uint8_t *>(p.w);
        if (p.list == nullptr) {
            unpack(p, w, q, scales);
            for (int v = 0; v < p.n_vec; ++v) twin_rows(p, q, scales, v, v);
            continue;
        }
        int last = -1;
        for (int e = 0; e < p.list[0] && e < p.max_entries; ++e) {
            const int32_t *entry = p.list + 1 + static_cast<size_t>(e) * FREAD_ENTRY_INTS;
            if (entry[0] != last) unpack(p, w + static_cast<size_t>(entry[0]) * p.w_stride, q, scales);
            last = entry[0];
            for (int m = 0; m < entry[1]; ++m) twin_rows(p, q, scales, entry[2 + m] >> p.in_shift, entry[2 + m]);
        }
    }
}

#if defined(Q4G_EMU)
const char *fread_allow(int) { return nullptr; }
const char *launch_fread(const q4g_fread_args &a) {
    if (a.n_blocks + a.dense_blocks < 1) return "fread_finish has not accepted the node";
    twin_fread(a);
    return nullptr;
}
#endif

// ---- the float node of the wide step -------------------------------------------------------------------------------

// The linear node of the float path: the tiled parts as one float node (q4g_fread_args) on the float32 vectors;
// the binary16 parts (when fread_f16 == 0) as a matrix node of their own (launch_gemm: exact, as the integer path).
// One Node, one or two launches.
const char *WideStep::add_fread(std::string name, const q4g_lin_args &lin_dev, const q4g_lin_args &lin_host) {
    q4g_fread_args fd = {}, fh = {};
    q4g_gemm_args gd = {}, gh = {};
    const int entries = fread_list_entries(n_pos_, shape_.experts);
    size_t weight = 0, expert = 0;
    for (int k = 0; k < lin_dev.n_parts; ++k) {
        const q4g_lin_part &pd = lin_dev.part[k], &ph = lin_host.part[k];
        (pd.list != nullptr ? expert : weight) += lin_weight_bytes(pd);
        if (pd.kind == LIN_F16 && fread_f16 != 0) {   // binary16 weights on the tensor core too (x rounded to binary16)
            fd.part[fd.n_parts++] = fread_part_of(pd, static_cast<const float *>(pd.in), pd.n_vec, 0);
            if (twins_) fh.part[fh.n_parts++] = fread_part_of(ph, static_cast<const float *>(ph.in), ph.n_vec, 0);
            continue;
        }
        if (pd.kind == LIN_F16) {
            gd.part[gd.n_parts++] = gemm_part_of(pd, pd.n_vec);
            if (twins_) gh.part[gh.n_parts++] = gemm_part_of(ph, ph.n_vec);
            continue;
        }
        const float *xd = static_cast<const float *>(pd.in), *xh = static_cast<const float *>(ph.in);
        if (xd == nullptr || (twins_ && xh == nullptr)) return "the float read path needs a float32 input for every part";
        const int max_entries = pd.list != nullptr ? entries : 0;
        fd.part[fd.n_parts++] = fread_part_of(pd, xd, pd.n_vec, max_entries);
        if (twins_) fh.part[fh.n_parts++] = fread_part_of(ph, xh, ph.n_vec, max_entries);
    }
    // Vectors of a dense batch: fread_vec, or 0: by the board measurement (STATUS.md "Float read path"): 32 for a node
    // with a dense part of at least 1,024 rows and 4,096 columns (delta.lin_out, attn.lin_o), else 16.
    int vec = fread_vec;
    if (vec == 0) {
        vec = 16;
        for (int k = 0; k < fd.n_parts; ++k)
            if (fd.part[k].list == nullptr && fd.part[k].kind != LIN_F16 && fd.part[k].rows >= 1024 && fd.part[k].cols >= 4096) vec = 32;
    }
    for (int k = 0; k < fd.n_parts; ++k)   // a block takes a whole entry of the list
        if (fd.part[k].list != nullptr && vec < FREAD_ENTRY_VEC) vec = FREAD_ENTRY_VEC;
    fd.vec = fh.vec = vec;
    for (int k = 0; k < fd.n_parts; ++k) {
        fd.part[k].split = fread_split != 0 ? 1 : 0;
        if (twins_) fh.part[k].split = fd.part[k].split;
    }
    if (fd.n_parts > 0) {
        if (const char *error = fread_finish(fd)) return error;
        if (twins_)
            if (const char *error = fread_finish(fh)) return error;
    }
    if (gd.n_parts > 0) {
        if (const char *error = gemm_finish(gd)) return error;
        if (twins_) {
            // The host parts keep their own memory; the layout comes from gd.
            for (int k = 0; k < gd.n_parts; ++k) {
                gh.part[k].vec = gd.part[k].vec;
                gh.part[k].tiles = gd.part[k].tiles;
                gh.part[k].row_blocks = gd.part[k].row_blocks;
                gh.part[k].batches = gd.part[k].batches;
                gh.part[k].first_block = gd.part[k].first_block;
            }
            gh.n_blocks = gd.n_blocks;
            gh.tiled = gd.tiled;
        }
    }
    const bool with_f = fd.n_parts > 0, with_g = gd.n_parts > 0;
    nodes_.push_back(Node());
    Node &node = nodes_.back();
    node.name = std::move(name);
    node.kernel = [=]() -> const char * {
        if (with_f)
            if (const char *error = launch_fread(fd)) return error;
        if (with_g)
            if (const char *error = launch_gemm(gd)) return error;
        return nullptr;
    };
    node.launch = node.kernel;
    node.twin = [=] {
        if (with_f) twin_fread(fh);
        if (with_g) twin_gemm(gh);
    };
    node.blocks = (with_f ? fd.n_blocks + fd.dense_blocks : 0) + (with_g ? gd.n_blocks : 0);
    node.weight_bytes = weight;
    node.expert_bytes = expert;
    return nullptr;
}

}  // namespace q4g
