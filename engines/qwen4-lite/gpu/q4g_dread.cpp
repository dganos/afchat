// q4g_dread.cpp: host validation, scalar twin, Step::add_dread, and emulator launch for q4g_dread.h.
#include "q4g_dread.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "q4g_rt.h"
#include "q4g_step.h"
#include "q4g_tiles.h"
#include "q4g_twin.h"

namespace q4g {

bool decode_float_default() {
    const char *e = std::getenv("Q4G_DECODE_PATH");
    if (e != nullptr && *e != '\0') {
        if (std::strcmp(e, "int") == 0 || std::strcmp(e, "0") == 0) return false;
        return std::strcmp(e, "float") == 0 || std::strcmp(e, "1") == 0;
    }
    if (const char *r = std::getenv("Q4G_READ_PATH")) {
        if (std::strcmp(r, "int") == 0 || std::strcmp(r, "0") == 0) return false;
    }
    return q4g_cc_major() >= 9;
}

WorkSplit dread_split(int n_tiles, int n_groups, int sm_count, int est_matrices) {
    const int sm = sm_count > 0 ? sm_count : 16;
    const int est = est_matrices > 1 ? est_matrices : 1;
    const long long target_blocks = sm <= 16 ? 4LL * sm : 2LL * sm;
    int segs = 1;
    while (2 * segs <= DREAD_WARPS && n_groups % (2 * segs) == 0) {
        const int tpb = std::max(1, std::min(n_tiles, DREAD_WARPS / segs));
        const long long total_blocks = static_cast<long long>((n_tiles + tpb - 1) / tpb) * est;
        if (total_blocks >= target_blocks) break;
        if (total_blocks >= sm && (n_groups / (2 * segs)) < DREAD_CHUNK_COLS / I4T_GROUP_COLS) break;
        segs *= 2;
    }
    const int tpb = std::max(1, std::min(n_tiles, DREAD_WARPS / segs));
    return {segs, tpb};
}

q4g_dread_part dread_part_of(const q4g_lin_part &p, const float *x) {
    q4g_dread_part d = {};
    d.kind = p.kind;
    d.rows = p.rows;
    d.cols = p.cols;
    d.w = p.w;
    d.w_stride = p.w_stride;
    d.x = x;
    d.y = p.y;
    d.list = p.list;
    d.in_shift = p.in_shift;
    d.n_vec = p.n_vec;
    d.max_entries = p.max_entries;
    d.max_vec = p.list != nullptr ? (p.max_vec > 0 ? p.max_vec : MAX_VEC) : p.n_vec;
    return d;
}

const char *dread_finish(q4g_dread_args &a) {
    if (a.n_parts < 1 || a.n_parts > LIN_MAX_PARTS) return "a decode float node has 1..LIN_MAX_PARTS parts";
    long long blocks = 0;
    int max_vec = 0;
    for (int k = 0; k < a.n_parts; ++k) {
        q4g_dread_part &p = a.part[k];
        if (p.kind != LIN_I4T && p.kind != LIN_I8T && p.kind != LIN_F16) return "a decode float part is LIN_I4T, LIN_I8T or LIN_F16";
        if (p.w == nullptr || p.x == nullptr || p.y == nullptr) return "a decode float part needs its weights, x and y";
        if (p.rows < 1 || p.cols < 1) return "rows and cols must be positive";
        if (p.kind == LIN_F16) {
            if (p.list != nullptr) return "a binary16 part cannot have a work list";
            if (p.n_vec < 1 || p.n_vec > DREAD_MAX_VEC) return "n_vec must be in 1..DREAD_MAX_VEC";
            const int segs = std::min(DREAD_WARPS, default_f16_segs(p.cols));
            p.segs = segs;
            p.tiles_per_block = DREAD_WARPS / segs;
            p.mat_blocks = (p.rows + p.tiles_per_block - 1) / p.tiles_per_block;
            p.first_block = static_cast<int>(blocks);
            blocks += p.mat_blocks;
            max_vec = std::max(max_vec, p.n_vec);
        } else {
            if (p.cols % I4T_GROUP_COLS != 0) return "cols of a tiled part must be a multiple of 128";
            if (reinterpret_cast<uintptr_t>(p.w) % 16 != 0 || reinterpret_cast<uintptr_t>(p.x) % 16 != 0)
                return "tile data and x must start at a multiple of 16 bytes";
            const int tiles = tile_count(p.rows), n_groups = p.cols / I4T_GROUP_COLS;
            int est_matrices = 1;
            if (p.list != nullptr) {
                if (p.max_entries < 1 || p.max_entries > MAX_EXPERTS) return "max_entries must be in 1..MAX_EXPERTS";
                if (p.max_vec < 1 || p.max_vec > DREAD_MAX_VEC) return "max_vec must be in 1..DREAD_MAX_VEC";
                if (p.in_shift < 0 || p.in_shift > 16) return "in_shift must be in 0..16";
                if (p.w_stride % 16 != 0) return "w_stride must be a multiple of 16";
                est_matrices = std::min(p.max_entries, TOP_K + (p.max_entries > TOP_K ? (p.max_entries - TOP_K) / 3 : 0));
            } else {
                if (p.n_vec < 1 || p.n_vec > DREAD_MAX_VEC || p.in_shift != 0) return "n_vec must be in 1..DREAD_MAX_VEC";
            }
            const WorkSplit sp = dread_split(tiles, n_groups, q4g_sm_count(), est_matrices);
            p.segs = sp.segs;
            p.tiles_per_block = sp.tiles_per_block;
            p.mat_blocks = (tiles + p.tiles_per_block - 1) / p.tiles_per_block;
            p.first_block = static_cast<int>(blocks);
            if (p.list != nullptr) {
                blocks += static_cast<long long>(p.mat_blocks) * p.max_entries;
                max_vec = std::max(max_vec, p.max_vec);
            } else {
                blocks += p.mat_blocks;
                max_vec = std::max(max_vec, p.n_vec);
            }
        }
        if (blocks > 0x7fffffffLL) return "too many blocks for one launch";
    }
    a.n_blocks = static_cast<int>(blocks);
    a.max_vec = max_vec;
    return nullptr;
}

namespace {

void unpack_dread(const q4g_dread_part &p, const uint8_t *w, std::vector<float> &q, std::vector<uint16_t> &scales) {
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
    for (size_t i = 0; i < n; ++i) q[i] = static_cast<float>(qi[i]);
}

void twin_dread_vec(const q4g_dread_part &p, const std::vector<float> &q, const std::vector<uint16_t> &scales, int vin, int vout) {
    const float *x = p.x + static_cast<size_t>(vin) * p.cols;
    float *y = p.y + static_cast<size_t>(vout) * p.rows;
    if (p.kind == LIN_F16) {
        for (int r = 0; r < p.rows; ++r) {
            double s = 0.0;
            const float *qr = q.data() + static_cast<size_t>(r) * p.cols;
            for (int c = 0; c < p.cols; ++c) s += static_cast<double>(qr[c]) * static_cast<double>(x[c]);
            y[r] = static_cast<float>(s);
        }
        return;
    }
    const int n_groups = p.cols / I4T_GROUP_COLS;
    for (int r = 0; r < p.rows; ++r) {
        double acc = 0.0;
        const float *qr = q.data() + static_cast<size_t>(r) * p.cols;
        const uint16_t *sr = scales.data() + static_cast<size_t>(r) * n_groups;
        for (int g = 0; g < n_groups; ++g) {
            double gs = 0.0;
            for (int c = g * I4T_GROUP_COLS; c < (g + 1) * I4T_GROUP_COLS; ++c)
                gs += static_cast<double>(qr[c]) * static_cast<double>(x[c]);
            acc += static_cast<double>(half_to_float(sr[g])) * gs;
        }
        y[r] = static_cast<float>(acc);
    }
}

}  // namespace

void twin_dread(const q4g_dread_args &a) {
    std::vector<float> q;
    std::vector<uint16_t> scales;
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_dread_part &p = a.part[k];
        const uint8_t *w = static_cast<const uint8_t *>(p.w);
        if (p.list == nullptr) {
            unpack_dread(p, w, q, scales);
            for (int v = 0; v < p.n_vec; ++v) twin_dread_vec(p, q, scales, v, v);
            continue;
        }
        int last = -1;
        for (int e = 0; e < p.list[0] && e < p.max_entries; ++e) {
            const int32_t *entry = p.list + 1 + static_cast<size_t>(e) * LIST_ENTRY_INTS;
            if (entry[0] != last) unpack_dread(p, w + static_cast<size_t>(entry[0]) * p.w_stride, q, scales);
            last = entry[0];
            for (int m = 0; m < entry[1]; ++m) twin_dread_vec(p, q, scales, entry[2 + m] >> p.in_shift, entry[2 + m]);
        }
    }
}

#if defined(Q4G_EMU)
const char *launch_dread(const q4g_dread_args &a) {
    if (a.n_blocks < 1 || a.max_vec < 1 || a.max_vec > DREAD_MAX_VEC) return "dread_finish has not accepted the node";
    twin_dread(a);
    return nullptr;
}
#endif

// ---- the narrow float decode node of Step --------------------------------------------------------------------------

const char *Step::add_dread(std::string name, const q4g_lin_args &lin_dev, const q4g_lin_args &lin_host) {
    q4g_dread_args dd = {}, dh = {};
    dd.n_parts = lin_dev.n_parts;
    if (twins_) dh.n_parts = lin_host.n_parts;
    size_t weight = 0, expert = 0;
    for (int k = 0; k < lin_dev.n_parts; ++k) {
        const q4g_lin_part &pd = lin_dev.part[k], &ph = lin_host.part[k];
        (pd.list != nullptr ? expert : weight) += lin_weight_bytes(pd);
        const float *xd = static_cast<const float *>(pd.in), *xh = static_cast<const float *>(ph.in);
        if (xd == nullptr || (twins_ && xh == nullptr)) return "the float decode path needs a float32 input for every part";
        dd.part[k] = dread_part_of(pd, xd);
        if (twins_) dh.part[k] = dread_part_of(ph, xh);
    }
    if (const char *error = dread_finish(dd)) return error;
    if (twins_)
        if (const char *error = dread_finish(dh)) return error;
    nodes_.push_back(Node());
    Node &node = nodes_.back();
    node.name = std::move(name);
    node.kernel = [=]() -> const char * { return launch_dread(dd); };
    node.launch = node.kernel;
    node.twin = [=] { twin_dread(dh); };
    node.blocks = dd.n_blocks;
    node.weight_bytes = weight;
    node.expert_bytes = expert;
    return nullptr;
}

}  // namespace q4g
