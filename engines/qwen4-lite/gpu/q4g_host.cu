// q4g_host.cu: the entry points of q4g_host.h and the launches of the nodes of q4g_nodes.h: argument checks
// and launches. This is the one translation unit that holds the kernels: nvcc compiles it for the device, a
// host compiler with -DQ4G_EMU for the emulator.
#include "q4g_host.h"

#include <cstdlib>

#include "q4g_attn.cuh"
#include "q4g_attn_dense.cuh"
#include "q4g_delta.cuh"
#include "q4g_linear.cuh"
#include "q4g_linear_multi.cuh"
#include "q4g_nodes.h"
#include "q4g_planes.cuh"
#include "q4g_prep.cuh"
#include "q4g_wide_nodes.h"

namespace q4g {
namespace {

const int kWarpTarget = 512;   // default_split: warps of one matrix
const int kMinBlocks = 16;     // default_split, default_f16_warps: one block per multiprocessor of the Orin
const int kMaxRows = 1 << 30;  // keeps 16 * tile inside int in the kernels

const char *const kNull = "a pointer is null";
const char *const kLaunch = "the launch failed";

bool power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }

bool block_ok(int block_threads, int min_warps) {
    return block_threads % 32 == 0 && block_threads >= 32 * min_warps && block_threads <= NODE_MAX_THREADS;
}

// The planes of a vector of n values: with a scale there is at least one kind, and n fits the words of each.
const char *check_planes(const q4g_planes_out &out, int n) {
    if (out.sx == nullptr) return out.s4 == nullptr && out.s8 == nullptr ? nullptr : "planes without a scale";
    if (out.s4 == nullptr && out.s8 == nullptr) return "a scale without planes";
    if ((out.s4 != nullptr && n % 8 != 0) || n % 4 != 0)
        return "a vector with planes must have a multiple of 8 (PLANES_S4) or 4 (PLANES_S8) values";
    return nullptr;
}

bool positions_ok(int n_pos) { return n_pos >= 1 && n_pos <= MAX_VEC; }

// The multi-vector kernels may get more than 48 KB of dynamic shared memory: allowed once, on the first
// lin_finish (host code, before any record of a graph that launches them).
void allow_multi_shared() {
    static const bool done = q4g_dyn_shared_allow(q4g_linear_multi_kernel<1>, q4g_dyn_shared_max()) &&
                             q4g_dyn_shared_allow(q4g_linear_multi_kernel<2>, q4g_dyn_shared_max());
    (void)done;
}

const char *check_write(const q4g_write_args &a) {
    if (a.mode != WRITE_NONE && a.mode != WRITE_Y && a.mode != WRITE_MOE) return "unknown write mode";
    if (a.hid < 1 || !positions_ok(a.n_pos)) return "hid must be positive and n_pos in 1..MAX_VEC";
    if (a.h == nullptr) return kNull;
    if (a.mode != WRITE_NONE && (a.y == nullptr || a.inject == nullptr)) return kNull;
    if (a.mode == WRITE_MOE && (a.weight == nullptr || a.out == nullptr || a.gate == nullptr || a.shared_out == nullptr))
        return kNull;
    return nullptr;
}

template <typename Args>
const char *launch(void (*kernel)(Args), int blocks, int block_threads, const Args &a) {
    return Q4G_LAUNCH(kernel, static_cast<unsigned int>(blocks), static_cast<unsigned int>(block_threads), a) ? nullptr : kLaunch;
}

}  // namespace

// ---- digit planes ------------------------------------------------------------------------------------------

int default_planes_block_threads(int cols, int mode) {
    const int words = cols / (mode == PLANES_S4 ? 8 : 4);
    const int threads = (words + 31) / 32 * 32;
    return threads < 32 ? 32 : threads > 256 ? 256 : threads;
}

const char *digit_planes(const float *x, int n_vec, int cols, int mode, uint32_t *planes, float *sx,
                         int block_threads) {
    if (x == nullptr || planes == nullptr || sx == nullptr) return kNull;
    if (mode != PLANES_S4 && mode != PLANES_S8) return "mode must be PLANES_S4 or PLANES_S8";
    const int digit_bits = mode == PLANES_S4 ? 4 : 8;
    if (n_vec < 1 || cols < 1 || cols % (32 / digit_bits) != 0)
        return "n_vec must be positive and cols a positive multiple of 8 (PLANES_S4) or 4 (PLANES_S8)";
    if (!block_ok(block_threads, 1)) return "block_threads must be a multiple of 32 in 32..1024";
    const q4g_planes_args a = {x, planes, sx, cols, digit_bits, n_vec};
    return launch(q4g_planes_kernel, n_vec, block_threads, a);
}

// ---- linear node -------------------------------------------------------------------------------------------

WorkSplit default_split(int n_tiles, int n_groups) {
    WorkSplit split = {1, 1};
    while (2 * split.segs <= MAX_BLOCK_WARPS && n_groups % (2 * split.segs) == 0 &&
           n_tiles * 2 * split.segs <= kWarpTarget)
        split.segs *= 2;
    const int most = MAX_BLOCK_WARPS / split.segs, wanted = n_tiles / kMinBlocks;
    split.tiles_per_block = wanted < 1 ? 1 : wanted > most ? most : wanted;
    return split;
}

int default_f16_segs(int cols) {
    int segs = 1;
    while (2 * segs <= MAX_BLOCK_WARPS && cols / (2 * segs) >= 256) segs *= 2;
    return segs;
}

int default_f16_warps(int rows, int n_vec, int segs) {
    const long long wanted = static_cast<long long>(rows) * n_vec * segs / kMinBlocks;
    const int most = MAX_BLOCK_WARPS / segs * segs;
    const int warps = wanted < segs ? segs : wanted > most ? most : static_cast<int>(wanted) / segs * segs;
    return warps < segs ? segs : warps;
}

q4g_lin_part lin_tiled_part(int kind, const uint8_t *tiles, int rows, int cols, const uint32_t *planes, const float *sx,
                            float *y, int n_vec, WorkSplit split) {
    q4g_lin_part p = {};
    p.kind = kind;
    p.rows = rows;
    p.cols = cols;
    p.w = tiles;
    p.in = planes;
    p.sx = sx;
    p.y = y;
    p.n_vec = n_vec;
    p.segs = split.segs;
    p.tiles_per_block = split.tiles_per_block;
    return p;
}

q4g_lin_part lin_f16_part(const uint16_t *w, int rows, int cols, const float *x, float *y, int n_vec, int warps,
                          int segs) {
    q4g_lin_part p = {};
    p.kind = LIN_F16;
    p.rows = rows;
    p.cols = cols;
    p.w = w;
    p.in = x;
    p.y = y;
    p.n_vec = n_vec;
    p.warps = warps;
    p.segs = segs;
    return p;
}

size_t lin_weight_bytes(const q4g_lin_part &p) {
    if (p.kind == LIN_F16) return static_cast<size_t>(p.rows) * p.cols * sizeof(uint16_t);
    return p.kind == LIN_I4T ? i4t_bytes(p.rows, p.cols) : i8t_bytes(p.rows, p.cols);
}

const char *lin_finish(q4g_lin_args &a) {
    if (a.n_parts < 1 || a.n_parts > LIN_MAX_PARTS) return "a linear node has 1..LIN_MAX_PARTS parts";
    long long blocks = 0;
    int warps = 1;
    for (int k = 0; k < a.n_parts; ++k) {
        q4g_lin_part &p = a.part[k];
        if (p.w == nullptr || p.in == nullptr || p.y == nullptr) return kNull;
        if (p.rows < 1 || p.cols < 1) return "rows and cols must be positive";
        long long part_blocks;
        if (p.kind == LIN_F16) {
            if (p.list != nullptr) return "a binary16 part cannot have a work list";
            if (p.n_vec < 1) return "n_vec must be positive";
            if (p.warps < 1 || p.warps > MAX_BLOCK_WARPS) return "warps must be in 1..MAX_BLOCK_WARPS (the launch bound of the linear kernel)";
            if (p.segs < 1 || p.segs > MAX_BLOCK_WARPS || p.warps % p.segs != 0) return "segs of a binary16 part must be in 1..MAX_BLOCK_WARPS and divide warps";
            part_blocks = (static_cast<long long>(p.rows) * p.n_vec * p.segs + p.warps - 1) / p.warps;
            if (part_blocks > 0x7fffffffLL) return "rows * n_vec is too large for one launch";
            warps = warps > p.warps ? warps : p.warps;
        } else if (p.kind == LIN_I4T || p.kind == LIN_I8T) {
            if (p.cols % I4T_GROUP_COLS != 0) return "cols of a matrix in tiles must be a multiple of 128";
            if (p.sx == nullptr) return kNull;
            if (reinterpret_cast<uintptr_t>(p.w) % 16 != 0) return "the tile data must start at a multiple of 16 bytes";
            if (p.rows > kMaxRows) return "rows must be at most 2^30";
            if (!power_of_two(p.segs) || (p.cols / I4T_GROUP_COLS) % p.segs != 0)
                return "segs must be a power of two that divides the scale groups of a row";
            if (p.tiles_per_block < 1 || p.segs > MAX_BLOCK_WARPS / p.tiles_per_block)
                return "tiles_per_block must be positive and tiles_per_block * segs at most MAX_BLOCK_WARPS";
            if (p.list != nullptr) {
                if (p.max_entries < 1 || p.max_entries > LIST_MAX_ENTRIES) return "max_entries must be in 1..LIST_MAX_ENTRIES";
                if (p.in_shift < 0 || p.in_shift > 16) return "in_shift must be in 0..16";
                if (p.w_stride % 16 != 0 || p.w_stride < lin_weight_bytes(p))
                    return "w_stride must be a multiple of 16 and at least the bytes of one matrix";
            } else if (p.n_vec < 1 || p.n_vec > MAX_VEC || p.in_shift != 0) {
                return "n_vec must be in 1..MAX_VEC";
            }
            p.mat_blocks = (tile_count(p.rows) + p.tiles_per_block - 1) / p.tiles_per_block;
            part_blocks = static_cast<long long>(p.mat_blocks) * (p.list != nullptr ? p.max_entries : 1);
            warps = warps > p.tiles_per_block * p.segs ? warps : p.tiles_per_block * p.segs;
        } else {
            return "unknown kind of a part";
        }
        if (p.kind == LIN_F16) p.mat_blocks = static_cast<int>(part_blocks);
        p.first_block = static_cast<int>(blocks);
        blocks += part_blocks;
        if (blocks > 0x7fffffffLL) return "too many blocks for one launch";
    }
    if (a.ahead < 0 || a.ahead > 2) return "ahead must be 0, 1 or 2";
    if (a.multi < 0 || a.multi > LIN_MULTI_SHARED) return "multi must be 0 or a LIN_MULTI_* value";
    if (a.stage_kb < 0 || a.stage_kb > static_cast<int>(q4g_dyn_shared_max() / 1024))
        return "stage_kb must be in 0..q4g_dyn_shared_max() / 1024";
    for (int k = 0; k < a.n_parts; ++k)
        if (a.part[k].max_vec < 0 || a.part[k].max_vec > MAX_VEC) return "max_vec must be in 0..MAX_VEC";
    a.block_warps = warps;
    a.n_blocks = static_cast<int>(blocks);
    allow_multi_shared();
    return nullptr;
}

namespace {

int g_multi = 0, g_stage_kb = 0;   // the process defaults; 0 until set or read from the environment

void read_multi_defaults() {
    if (g_multi == 0) {
        const char *text = std::getenv("Q4G_LIN_MULTI");
        const int v = text != nullptr ? std::atoi(text) : 0;
        g_multi = v >= LIN_MULTI_AUTO && v <= LIN_MULTI_SHARED ? v : LIN_MULTI_AUTO;
    }
    if (g_stage_kb == 0) {
        const char *text = std::getenv("Q4G_LIN_STAGE_KB");
        const int v = text != nullptr ? std::atoi(text) : 0;
        const int max_kb = static_cast<int>(q4g_dyn_shared_max() / 1024);
        const int def_kb = q4g_cc_major() >= 9 ? 128 : LIN_STAGE_KB_DEFAULT;
        g_stage_kb = v >= 1 && v <= max_kb ? v : (def_kb <= max_kb ? def_kb : LIN_STAGE_KB_DEFAULT);
    }
}

}  // namespace

void set_lin_multi_default(int multi, int stage_kb) {
    read_multi_defaults();
    if (multi >= LIN_MULTI_AUTO && multi <= LIN_MULTI_SHARED) g_multi = multi;
    if (stage_kb >= 1 && stage_kb <= static_cast<int>(q4g_dyn_shared_max() / 1024)) g_stage_kb = stage_kb;
}

void lin_multi_default(int &multi, int &stage_kb) {
    read_multi_defaults();
    multi = g_multi;
    stage_kb = g_stage_kb;
}

int lin_plan(const q4g_lin_args &a, size_t &dyn_bytes, int stage[LIN_MAX_PARTS]) {
    int multi = a.multi, stage_kb = a.stage_kb, most = 1;
    {
        int dm, dk;
        lin_multi_default(dm, dk);
        if (multi == 0) multi = dm;
        if (stage_kb == 0) stage_kb = dk;
    }
    dyn_bytes = 0;
    for (int k = 0; k < LIN_MAX_PARTS; ++k) stage[k] = 0;
    // The most vectors of a block of each part.
    int vecs[LIN_MAX_PARTS] = {0, 0, 0, 0};
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_lin_part &p = a.part[k];
        if (p.kind == LIN_F16) continue;
        vecs[k] = p.list != nullptr ? (p.max_vec > 0 ? p.max_vec : MAX_VEC) : p.n_vec;
        most = vecs[k] > most ? vecs[k] : most;
    }
    if (most == 1 || multi == LIN_MULTI_LEGACY) return 0;
    const size_t cap = multi == LIN_MULTI_REGS     ? 0
                       : multi == LIN_MULTI_SHARED ? q4g_dyn_shared_max()
                                                   : static_cast<size_t>(stage_kb) * 1024;
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_lin_part &p = a.part[k];
        if (vecs[k] < 2) continue;
        const int slots = p.kind == LIN_I8T ? (vecs[k] + 1) / 2 * 2 : vecs[k];
        const size_t bytes = static_cast<size_t>(slots) * p.cols * 4;
        if (bytes <= cap && reinterpret_cast<uintptr_t>(p.in) % 16 == 0) {
            stage[k] = slots;
            dyn_bytes = bytes > dyn_bytes ? bytes : dyn_bytes;
        }
    }
    return 1;
}

const char *launch_linear(const q4g_lin_args &a) {
    if (a.n_blocks < 1 || a.block_warps < 1) return "lin_finish has not accepted the node";
    size_t dyn_bytes = 0;
    int stage[LIN_MAX_PARTS];
    if (lin_plan(a, dyn_bytes, stage) == 0) {
        if (a.ahead == 2) return launch(q4g_linear_kernel<2>, a.n_blocks, a.block_warps * 32, a);
        return launch(q4g_linear_kernel<1>, a.n_blocks, a.block_warps * 32, a);
    }
    q4g_lin_args b = a;
    for (int k = 0; k < LIN_MAX_PARTS; ++k) b.part[k].stage = stage[k];
    const unsigned int blocks = static_cast<unsigned int>(b.n_blocks), threads = static_cast<unsigned int>(b.block_warps * 32);
    const bool ok = b.ahead == 2 ? Q4G_LAUNCH_DYN(q4g_linear_multi_kernel<2>, blocks, threads, dyn_bytes, b)
                                 : Q4G_LAUNCH_DYN(q4g_linear_multi_kernel<1>, blocks, threads, dyn_bytes, b);
    return ok ? nullptr : kLaunch;
}

namespace {

const char *launch_one_part(const q4g_lin_part &part) {
    q4g_lin_args a = {};
    a.part[0] = part;
    a.n_parts = 1;
    if (const char *error = lin_finish(a)) return error;
    return launch_linear(a);
}

}  // namespace

const char *lin_tc4(const uint8_t *tiles, int rows, int cols, const uint32_t *planes, const float *sx, int n_vec,
                    float *y, WorkSplit split) {
    return launch_one_part(lin_tiled_part(LIN_I4T, tiles, rows, cols, planes, sx, y, n_vec, split));
}

const char *lin_tc8(const uint8_t *tiles, int rows, int cols, const uint32_t *planes, const float *sx, int n_vec,
                    float *y, WorkSplit split) {
    return launch_one_part(lin_tiled_part(LIN_I8T, tiles, rows, cols, planes, sx, y, n_vec, split));
}

const char *lin_f16(const uint16_t *w, int rows, int cols, const float *x, int n_vec, float *y, int warps_per_block,
                    int segs) {
    return launch_one_part(lin_f16_part(w, rows, cols, x, y, n_vec, warps_per_block, segs));
}

// ---- prep nodes --------------------------------------------------------------------------------------------

namespace {

const char *const kBlock = "block_threads must be a multiple of 32 in 32..1024";

const char *check_write_node(const q4g_write_args &a, int block_threads) {
    if (const char *error = check_write(a)) return error;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

const char *check_prep_a(const q4g_prep_a_args &a, int block_threads) {
    if (const char *error = check_write(a.write)) return error;
    if (a.norm1p == nullptr || a.normed == nullptr) return kNull;
    if (const char *error = check_planes(a.planes, STREAMS * a.write.hid)) return error;
    return block_ok(block_threads, STREAMS) ? nullptr : "block_threads of prep A must be a multiple of 32 in 128..1024";
}

const char *check_prep_b(const q4g_prep_b_args &a, int block_threads) {
    if (a.down == nullptr || a.d == nullptr || (a.inject_raw != nullptr && a.inject == nullptr)) return kNull;
    if (a.rank < 1 || !positions_ok(a.n_pos)) return "rank must be positive and n_pos in 1..MAX_VEC";
    if (const char *error = check_planes(a.planes, a.rank)) return error;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

const char *check_prep_c(const q4g_prep_c_args &a, int block_threads) {
    if (a.u == nullptr || a.normed == nullptr || a.x == nullptr) return kNull;
    if (a.hid < 1 || !positions_ok(a.n_pos)) return "hid must be positive and n_pos in 1..MAX_VEC";
    if (const char *error = check_planes(a.planes, a.hid)) return error;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

const char *check_prep_d(const q4g_prep_d_args &a, int block_threads) {
    if (a.logits == nullptr || a.probs == nullptr || a.sel == nullptr || a.weight == nullptr || a.list == nullptr ||
        a.sh_gate == nullptr || a.sh_up == nullptr || a.act == nullptr)
        return kNull;
    if (a.experts < TOP_K || a.experts > MAX_EXPERTS) return "experts must be in TOP_K..MAX_EXPERTS";
    if (a.shared < 1 || !positions_ok(a.n_pos)) return "shared must be positive and n_pos in 1..MAX_VEC";
    if (const char *error = check_planes(a.planes, a.shared)) return error;
    return block_ok(block_threads, a.n_pos) ? nullptr : "block_threads of prep D must be a multiple of 32 in 32 * n_pos..1024";
}

const char *check_prep_e(const q4g_prep_e_args &a, int block_threads) {
    if (a.gu == nullptr || a.act == nullptr) return kNull;
    if (a.width < 1 || !positions_ok(a.n_pos)) return "width must be positive and n_pos in 1..MAX_VEC";
    if (const char *error = check_planes(a.planes, a.width)) return error;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

}  // namespace

const char *launch_write(const q4g_write_args &a, int block_threads) {
    if (const char *error = check_write_node(a, block_threads)) return error;
    return launch(q4g_write_kernel, a.n_pos, block_threads, a);
}

const char *launch_prep_a(const q4g_prep_a_args &a, int block_threads) {
    if (const char *error = check_prep_a(a, block_threads)) return error;
    return launch(q4g_prep_a_kernel, a.write.n_pos, block_threads, a);
}

const char *launch_prep_b(const q4g_prep_b_args &a, int block_threads) {
    if (const char *error = check_prep_b(a, block_threads)) return error;
    return launch(q4g_prep_b_kernel, a.n_pos, block_threads, a);
}

const char *launch_prep_c(const q4g_prep_c_args &a, int block_threads) {
    if (const char *error = check_prep_c(a, block_threads)) return error;
    return launch(q4g_prep_c_kernel, a.n_pos, block_threads, a);
}

const char *launch_prep_d(const q4g_prep_d_args &a, int block_threads) {
    if (const char *error = check_prep_d(a, block_threads)) return error;
    return launch(q4g_prep_d_kernel, a.n_pos + 1, block_threads, a);
}

const char *launch_prep_e(const q4g_prep_e_args &a, int block_threads) {
    if (const char *error = check_prep_e(a, block_threads)) return error;
    return launch(q4g_prep_e_kernel, TOP_K * a.n_pos, block_threads, a);
}

// ---- Gated DeltaNet ----------------------------------------------------------------------------------------

const char *delta_sizes_error(const q4g_delta_sizes &d) {
    if (d.key_heads < 1 || d.value_heads < d.key_heads || d.value_heads % d.key_heads != 0 ||
        d.value_heads / d.key_heads > DELTA_MAX_REP)
        return "value_heads must be key_heads times 1..DELTA_MAX_REP";
    if (d.key_heads > (1 << 20)) return "key_heads must be at most 2^20";
    if (d.key_dim < 1 || d.key_dim > DELTA_MAX_DIM || d.value_dim < 1 || d.value_dim > DELTA_MAX_DIM)
        return "key_dim and value_dim must be in 1..DELTA_MAX_DIM";
    if (d.value_heads / d.key_heads * d.value_dim > DELTA_MAX_WIDE)
        return "the value heads of one key head must have at most DELTA_MAX_WIDE values together";
    if (d.taps < 1 || d.taps > DELTA_MAX_TAPS) return "taps must be in 1..DELTA_MAX_TAPS";
    return nullptr;
}

int delta_block_threads(const q4g_delta_sizes &d) {
    const int wide = d.value_heads / d.key_heads * d.value_dim, most = d.key_dim > wide ? d.key_dim : wide;
    return (most + 31) / 32 * 32;
}

namespace {

const char *const kDeltaBlock = "block_threads of a Gated DeltaNet node must be a multiple of 32 in delta_block_threads..1024";

bool delta_block_ok(const q4g_delta_sizes &d, int block_threads) {
    return block_ok(block_threads, 1) && block_threads >= delta_block_threads(d);
}

}  // namespace

namespace {

const char *check_delta(const q4g_delta_args &a, int block_threads) {
    if (const char *error = delta_sizes_error(a.sizes)) return error;
    if (!positions_ok(a.n_pos)) return "n_pos must be in 1..MAX_VEC";
    if (a.gate_sigmoid != 0 && a.gate_sigmoid != 1) return "gate_sigmoid must be 0 or 1";
    if (a.keep != 0 && a.keep != 1) return "keep must be 0 or 1";
    if (!(a.eps >= 0.f)) return "eps must not be negative";
    if (a.conv_w == nullptr || a.a_log == nullptr || a.dt_bias == nullptr || a.norm_w == nullptr || a.z == nullptr ||
        a.a_raw == nullptr || a.b_raw == nullptr || a.s == nullptr || a.rows == nullptr || a.decay == nullptr || a.k == nullptr ||
        a.delta == nullptr || a.gated == nullptr)
        return kNull;
    return delta_block_ok(a.sizes, block_threads) ? nullptr : kDeltaBlock;
}

}  // namespace

const char *launch_delta(const q4g_delta_args &a, int block_threads) {
    if (const char *error = check_delta(a, block_threads)) return error;
    return launch(q4g_delta_kernel, a.sizes.key_heads, block_threads, a);
}

int commit_blocks(const q4g_commit_args &a) {
    const bool raw = a.attn_layers > 0 && a.raw_from > 0 && a.raw_count > 0;
    return (a.n_layers > 0 ? a.n_layers * a.sizes.key_heads : 0) + (raw ? a.attn_layers : 0);
}

const char *launch_commit(const q4g_commit_args &a, int block_threads) {
    if (a.n_layers < 0 || a.attn_layers < 0) return "n_layers and attn_layers must not be negative";
    if (a.n_layers > 0) {
        if (const char *error = delta_sizes_error(a.sizes)) return error;
        if (a.n_layers > 0x7fffffff / a.sizes.key_heads) return "at most 2^31 - 1 key heads in all";
        if (a.s == nullptr || a.rows == nullptr || a.decay == nullptr || a.k == nullptr || a.delta == nullptr) return kNull;
        if (!delta_block_ok(a.sizes, block_threads)) return kDeltaBlock;
    }
    if (a.attn_layers > 0) {
        if (a.raw == nullptr) return kNull;
        if (a.raw_dim < 1 || a.raw_from < 0 || a.raw_count < 0 ||
            static_cast<size_t>(a.raw_from + a.raw_count) * a.raw_dim > a.raw_values)
            return "the raw keys to move do not lie in the rows of a layer";
    }
    if (!positions_ok(a.count)) return "count must be in 1..MAX_VEC";
    if (!block_ok(block_threads, 1)) return kBlock;
    const int blocks = commit_blocks(a);
    return blocks == 0 ? nullptr : launch(q4g_commit_kernel, blocks, block_threads, a);
}

// ---- sparse attention --------------------------------------------------------------------------------------

const char *attn_sizes_error(const q4g_attn_sizes &z) {
    if (z.heads < 1 || z.kv_heads < 1 || z.heads % z.kv_heads != 0) return "heads must be a positive multiple of kv_heads";
    if (z.head_dim < 1 || z.head_dim > ATTN_MAX_DIM || z.idx_dim < 1 || z.idx_dim > ATTN_MAX_DIM)
        return "head_dim and idx_dim must be in 1..ATTN_MAX_DIM";
    if (z.head_dim % 8 != 0) return "head_dim must be a multiple of 8";
    if (z.idx_heads < 1 || z.heads + z.kv_heads + z.idx_heads > ATTN_MAX_NORMS)
        return "idx_heads must be positive, and heads + kv_heads + idx_heads at most ATTN_MAX_NORMS";
    if (z.rot_half < 0 || 2 * z.rot_half > z.head_dim || 2 * z.rot_half > z.idx_dim)
        return "rot_half must be in 0..min(head_dim, idx_dim) / 2";
    if (z.ratio < 1 || z.ratio > ATTN_MAX_RATIO) return "ratio must be in 1..ATTN_MAX_RATIO";
    if (z.budget < 1 || z.budget > (ATTN_MAX_SPAN - z.ratio + 1) / z.ratio) return "budget * ratio + ratio - 1 must be at most ATTN_MAX_SPAN";
    if (z.max_tokens < z.ratio || z.max_tokens % z.ratio != 0 || z.max_tokens > (1 << 26))
        return "max_tokens must be a positive multiple of ratio, at most 2^26";
    return nullptr;
}

int attn_max_groups(const q4g_attn_sizes &z) { return z.ratio > 0 ? z.max_tokens / z.ratio : 0; }

int attn_score_blocks(const q4g_attn_sizes &z) { return (attn_max_groups(z) + ATTN_SCORE_GROUPS - 1) / ATTN_SCORE_GROUPS; }

int attn_span(const q4g_attn_sizes &z) { return z.budget * z.ratio + z.ratio - 1; }

int attn_default_chunk(const q4g_attn_sizes &z) {
    const int span = attn_span(z), spread = (span + ATTN_CHUNKS - 1) / ATTN_CHUNKS, least = span < ATTN_MIN_CHUNK ? span : ATTN_MIN_CHUNK;
    return spread > least ? spread : least;
}

int attn_chunks(const q4g_attn_sizes &z, int chunk) { return chunk > 0 ? (attn_span(z) + chunk - 1) / chunk : 0; }

size_t attn_part_floats(const q4g_attn_sizes &z) {
    return z.heads > 0 ? static_cast<size_t>(z.heads) * ATTN_CHUNKS * (static_cast<size_t>(z.head_dim) + 4) : 0;
}

namespace {

bool format_ok(int format) { return format == ATTN_F16 || format == ATTN_F32; }

const char *check_attn_prep(const q4g_attn_prep_args &a, int block_threads) {
    if (const char *error = attn_sizes_error(a.sizes)) return error;
    if (!positions_ok(a.n_pos) || !format_ok(a.format) || (a.keep != 0 && a.keep != 1) || !(a.eps >= 0.f))
        return "n_pos in 1..MAX_VEC, a format of the cache, keep 0 or 1 and eps >= 0";
    if (a.info == nullptr || a.rope == nullptr || a.q_norm == nullptr || a.k_norm == nullptr || a.iq_norm == nullptr ||
        a.ik_norm == nullptr || a.qg == nullptr || a.k_raw == nullptr || a.v_raw == nullptr || a.iqk == nullptr || a.q == nullptr ||
        a.iq == nullptr || a.k_cache == nullptr || a.v_cache == nullptr || a.group_keys == nullptr || a.raw == nullptr)
        return kNull;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

const char *check_attn_scores(const q4g_attn_scores_args &a, int block_threads) {
    if (const char *error = attn_sizes_error(a.sizes)) return error;
    if (!positions_ok(a.n_pos) || !format_ok(a.format)) return "n_pos in 1..MAX_VEC and a format of the cache";
    if (a.info == nullptr || a.iq == nullptr || a.group_keys == nullptr || a.scores == nullptr) return kNull;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

const char *check_attn_select(const q4g_attn_select_args &a, int block_threads) {
    if (const char *error = attn_sizes_error(a.sizes)) return error;
    if (!positions_ok(a.n_pos)) return "n_pos must be in 1..MAX_VEC";
    if (a.info == nullptr || a.scores == nullptr || a.groups == nullptr) return kNull;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

const char *check_attn_attend(const q4g_attn_attend_args &a, int block_threads, int most = MAX_VEC, bool need_part = true) {
    if (const char *error = attn_sizes_error(a.sizes)) return error;
    if (a.n_pos < 1 || a.n_pos > most || !format_ok(a.format)) return "n_pos in 1..MAX_VEC (wide: WIDE_MAX_POS) and a format of the cache";
    if (a.chunk < 1 || a.chunk > ATTN_MAX_CHUNK || attn_chunks(a.sizes, a.chunk) > ATTN_CHUNKS)
        return "chunk must be in 1..ATTN_MAX_CHUNK, with at most ATTN_CHUNKS chunks of the span";
    if (a.info == nullptr || a.q == nullptr || a.qg == nullptr || a.k_cache == nullptr || a.v_cache == nullptr ||
        a.groups == nullptr || a.out == nullptr || (need_part && a.part == nullptr) || a.count == nullptr)
        return kNull;
    return block_ok(block_threads, 1) ? nullptr : kBlock;
}

}  // namespace

const char *launch_attn_prep(const q4g_attn_prep_args &a, int block_threads) {
    if (const char *error = check_attn_prep(a, block_threads)) return error;
    return launch(q4g_attn_prep_kernel, a.n_pos + 1, block_threads, a);
}

const char *launch_attn_scores(const q4g_attn_scores_args &a, int block_threads) {
    if (const char *error = check_attn_scores(a, block_threads)) return error;
    return launch(q4g_attn_scores_kernel, attn_score_blocks(a.sizes), block_threads, a);
}

const char *launch_attn_select(const q4g_attn_select_args &a, int block_threads) {
    if (const char *error = check_attn_select(a, block_threads)) return error;
    return launch(q4g_attn_select_kernel, a.n_pos, block_threads, a);
}

// The score node and the select node for all positions of a wide step in one launch each (info of chunk 0, the
// scores of all positions): the same values as the launches per chunk.
#if defined(__CUDACC__)
namespace {
bool g_scores_tiled = false;   // attn_scores_wide_prepare has allowed the shared memory of the tiled kernel
}
#endif

const char *attn_scores_wide_prepare() {
#if defined(__CUDACC__)
    static const bool ok = q4g_dyn_shared_allow(q4g_attn_scores_tiled_kernel, ATTN_TILED_BYTES);   // once, outside a graph record
    g_scores_tiled = ok;
    return ok ? nullptr : "the device does not allow the shared memory of the tiled score node";
#else
    return nullptr;
#endif
}

const char *launch_attn_scores_wide(const q4g_attn_scores_args &a, int block_threads) {
    if (const char *error = attn_sizes_error(a.sizes)) return error;
    if (a.n_pos < 1 || a.n_pos > WIDE_MAX_POS || !format_ok(a.format)) return "n_pos in 1..WIDE_MAX_POS and a format of the cache";
    if (a.info == nullptr || a.iq == nullptr || a.group_keys == nullptr || a.scores == nullptr) return kNull;
    if (!block_ok(block_threads, 1)) return kBlock;
#if defined(__CUDACC__)
    if (g_scores_tiled && a.format == ATTN_F16 && a.sizes.idx_dim % 32 == 0 && a.sizes.idx_dim <= 128 && a.sizes.idx_heads <= 4)
        return Q4G_LAUNCH_DYN(q4g_attn_scores_tiled_kernel, static_cast<unsigned int>((a.n_pos + 7) / 8 * ATTN_TILED_SPLIT), 256u, ATTN_TILED_BYTES, a)
                   ? nullptr
                   : kLaunch;
#endif
    return launch(q4g_attn_scores_kernel, attn_score_blocks(a.sizes), block_threads, a);   // the kernel per chunk takes any n_pos
}

const char *launch_attn_select_wide(const q4g_attn_select_args &a, int block_threads) {
    if (const char *error = attn_sizes_error(a.sizes)) return error;
    if (a.n_pos < 1 || a.n_pos > WIDE_MAX_POS) return "n_pos must be in 1..WIDE_MAX_POS";
    if (a.info == nullptr || a.scores == nullptr || a.groups == nullptr) return kNull;
    if (!block_ok(block_threads, 1)) return kBlock;
    return launch(q4g_attn_select_kernel, a.n_pos, block_threads, a);
}

const char *launch_attn_attend(const q4g_attn_attend_args &a, int block_threads) {
    if (const char *error = check_attn_attend(a, block_threads)) return error;
    return launch(q4g_attn_attend_kernel, a.n_pos * a.sizes.kv_heads * attn_chunks(a.sizes, a.chunk), block_threads, a);
}

#if defined(__CUDACC__)
namespace {
float *g_dense_s = nullptr, *g_dense_sum = nullptr;
unsigned short *g_dense_e = nullptr;
int g_dense_pad = 0, g_dense_kv_heads = 0, g_dense_heads = 0, g_dense_pass = 0;
// Positions of one pass of the three kernels (Q4G_DENSE_PASS, a multiple of 8, default ATTN_DENSE_PASS).
int dense_pass() {
    static const int v = [] {
        const char *e = std::getenv("Q4G_DENSE_PASS");
        int n = e != nullptr ? std::atoi(e) : ATTN_DENSE_PASS;
        n = n / 8 * 8;
        return n < 8 ? 8 : n > WIDE_MAX_POS ? WIDE_MAX_POS : n;
    }();
    return v;
}
bool attn_fused_fits(const q4g_attn_sizes &z, int format) {
    return format == ATTN_F16 && z.kv_heads > 0 && z.heads == 8 * z.kv_heads && z.head_dim == 256 &&
           z.max_tokens <= ATTN_DENSE_MAX_TOKENS && z.max_tokens / z.ratio <= ATTN_FUSED_GROUPS && 32 % z.ratio == 0;
}
bool attn_dense_fits(const q4g_attn_sizes &z, int format) {
    return format == ATTN_F16 && z.kv_heads > 0 && z.heads == 8 * z.kv_heads && z.head_dim % 32 == 0 && z.head_dim <= 256 &&
           z.max_tokens <= ATTN_DENSE_MAX_TOKENS;
}
}  // namespace
#endif

bool attn_form8_allow() {
#if defined(__CUDACC__)
    static const bool ok = q4g_dyn_shared_allow(q4g_attn_fused8_kernel, ATTN_F8_DYN_BYTES);
    return ok;
#else
    return false;
#endif
}

bool attn_form8_available(const q4g_attn_sizes &z, int format) {
#if defined(__CUDACC__)
    return attn_fused_fits(z, format) && attn_form8_allow();
#else
    (void)z, (void)format;
    return false;
#endif
}

void attn_dense_free() {
#if defined(__CUDACC__)
    if (g_dense_s == nullptr && g_dense_e == nullptr && g_dense_sum == nullptr) return;
    (void)q4g_stream_wait();
    q4g_dev_free(g_dense_s), q4g_dev_free(g_dense_e), q4g_dev_free(g_dense_sum);
    g_dense_s = nullptr, g_dense_e = nullptr, g_dense_sum = nullptr;
    g_dense_pad = g_dense_kv_heads = g_dense_heads = g_dense_pass = 0;
#endif
}

const char *attn_dense_prepare(const q4g_attn_sizes &z, int format) {
#if defined(__CUDACC__)
    if (!attn_dense_fits(z, format)) return nullptr;   // the node as it is
    const int tpad = (z.max_tokens + 31) & ~31, pass = dense_pass();
    if (tpad <= g_dense_pad && z.kv_heads <= g_dense_kv_heads && z.heads <= g_dense_heads && pass <= g_dense_pass) return nullptr;
    const int want_pad = tpad > g_dense_pad ? tpad : g_dense_pad;
    const int want_kv = z.kv_heads > g_dense_kv_heads ? z.kv_heads : g_dense_kv_heads;
    const int want_h = z.heads > g_dense_heads ? z.heads : g_dense_heads;
    const int want_pass = pass > g_dense_pass ? pass : g_dense_pass;
    attn_dense_free();
    g_dense_s = static_cast<float *>(q4g_dev_alloc(static_cast<size_t>(want_pass) * want_kv * want_pad * 8 * sizeof(float)));
    g_dense_e = static_cast<unsigned short *>(q4g_dev_alloc(static_cast<size_t>(want_pass) * want_h * want_pad * sizeof(unsigned short)));
    g_dense_sum = static_cast<float *>(q4g_dev_alloc(static_cast<size_t>(want_pass) * want_h * sizeof(float)));
    if (g_dense_s == nullptr || g_dense_e == nullptr || g_dense_sum == nullptr) {
        attn_dense_free();
        return "no device memory for the scratch of the dense attention";
    }
    g_dense_pad = want_pad;
    g_dense_kv_heads = want_kv;
    g_dense_heads = want_h;
    g_dense_pass = want_pass;
    return nullptr;
#else
    (void)z, (void)format;
    return nullptr;
#endif
}

const char *launch_attn_attend_wide(const q4g_attn_attend_args &a, int block_threads, int transposed) {
    if (block_threads > ATTN_WIDE_THREADS) return "the wide attend node takes at most ATTN_WIDE_THREADS threads";
    if (a.wide_positions < 0 || a.wide_positions > MAX_VEC) return "wide_positions must be in 0..MAX_VEC";
#if defined(__CUDACC__)
    if (transposed == 8 && attn_fused_fits(a.sizes, a.format) && attn_form8_allow()) {   // form 8: the bits of form 4 in one kernel
        if (const char *error = check_attn_attend(a, block_threads, WIDE_MAX_POS, false)) return error;
        return Q4G_LAUNCH_DYN(q4g_attn_fused8_kernel, static_cast<unsigned int>(a.sizes.kv_heads * ((a.n_pos + 7) / 8)),
                              256u, ATTN_F8_DYN_BYTES, a)
                   ? nullptr
                   : kLaunch;
    }
    if (transposed == 8) transposed = 4;                           // sizes it does not take: form 4
    if (transposed == 4 && attn_dense_fits(a.sizes, a.format) && g_dense_pad >= ((a.sizes.max_tokens + 31) & ~31) &&
        g_dense_kv_heads >= a.sizes.kv_heads && g_dense_heads >= a.sizes.heads && g_dense_pass >= dense_pass()) {
        if (const char *error = check_attn_attend(a, block_threads, WIDE_MAX_POS, false)) return error;
        // form 4: the dense attention on the tensor cores (q4g_attn_dense.cuh); else form 0
        // in passes of ATTN_DENSE_PASS positions, so the scratch is that of one pass
        const int G = a.sizes.kv_heads;
        const int pass = dense_pass();
        for (int p0 = 0; p0 < a.n_pos; p0 += pass) {
            const q4g_attn_dense_args x{a, g_dense_s, g_dense_e, g_dense_sum, g_dense_pad, p0};
            const int m = a.n_pos - p0 < pass ? a.n_pos - p0 : pass, octets = (m + 7) / 8;
            if (const char *error = launch(q4g_attn_dense_scores_kernel, G * octets, 256, x)) return error;
            if (const char *error = launch(q4g_attn_dense_softmax_kernel, G * m, 256, x)) return error;
            if (const char *error = launch(q4g_attn_dense_values_kernel, G * octets, 256, x)) return error;
        }
        return nullptr;
    }
#endif
    (void)transposed;
    if (const char *error = check_attn_attend(a, block_threads, WIDE_MAX_POS, true)) return error;
    return launch(q4g_attn_attend_kernel, a.n_pos * a.sizes.kv_heads * attn_chunks(a.sizes, a.chunk), block_threads, a);
}

// ---- the prefetch node --------------------------------------------------------------------------------------

const char *launch_prefetch(const q4g_prefetch_args &a, int blocks, int block_threads) {
    if (a.lin.n_blocks < 1 || a.lin.block_warps < 1) return "lin_finish has not accepted the linear node";
    if (a.bytes_per_warp < 1) return "bytes_per_warp must be positive";
    if (blocks < 1) return "a prefetch needs at least one block";
    if (!block_ok(block_threads, 1)) return kBlock;
    return launch(q4g_prefetch_kernel, blocks, block_threads, a);
}

// ---- the n-gram layer ---------------------------------------------------------------------------------------

int ple_ring_rows(int taps, int dilation) { return (taps - 1) * dilation + MAX_VEC; }

const char *launch_ple_gate(const q4g_ple_gate_args &a, int block_threads) {
    if (const char *error = check_write(a.write)) return error;
    if (a.key == nullptr || a.value == nullptr || a.norm_key == nullptr || a.norm_query == nullptr || a.norm_conv == nullptr ||
        a.gated == nullptr || a.ring == nullptr || a.info == nullptr)
        return kNull;
    if (a.ring_rows < MAX_VEC) return "the ring of the n-gram layer needs at least MAX_VEC rows";
    if (!block_ok(block_threads, 1)) return kBlock;
    return launch(q4g_ple_gate_kernel, a.write.n_pos, block_threads, a);
}

const char *launch_ple_conv(const q4g_ple_conv_args &a, int block_threads) {
    if (a.h == nullptr || a.gated == nullptr || a.ring == nullptr || a.conv_w == nullptr || a.info == nullptr) return kNull;
    if (a.width < 1 || !positions_ok(a.n_pos)) return "width must be positive and n_pos in 1..MAX_VEC";
    if (a.taps < 1 || a.taps > DELTA_MAX_TAPS || a.dilation < 1) return "taps must be in 1..DELTA_MAX_TAPS and dilation positive";
    if (a.ring_rows < ple_ring_rows(a.taps, a.dilation)) return "the ring of the n-gram layer is too short for its convolution";
    if (!block_ok(block_threads, 1)) return kBlock;
    const int per = (a.width + block_threads - 1) / block_threads;
    return launch(q4g_ple_conv_kernel, a.n_pos * per, block_threads, a);
}

// ---- the argmax node ---------------------------------------------------------------------------------------

void argmax_split(int vocab, int &blocks, int &chunk) {
    blocks = (vocab + 4095) / 4096;
    blocks = blocks < 1 ? 1 : blocks > ARGMAX_MAX_BLOCKS ? ARGMAX_MAX_BLOCKS : blocks;
    chunk = (vocab + blocks - 1) / blocks;
}

uint32_t argmax_key(float v) { return q4g_argmax_key(v); }

const char *launch_argmax(const q4g_argmax_args &a, int block_threads) {
    if (a.logits == nullptr || a.part == nullptr || a.count == nullptr || a.index == nullptr || a.value == nullptr) return kNull;
    if (a.vocab < 1 || !positions_ok(a.n_pos)) return "vocab must be positive and n_pos in 1..MAX_VEC";
    if (a.blocks < 1 || a.blocks > ARGMAX_MAX_BLOCKS || a.chunk < 1 || static_cast<long long>(a.blocks) * a.chunk < a.vocab)
        return "the blocks of the argmax node must cover the vocabulary (1..ARGMAX_MAX_BLOCKS blocks)";
    if (!block_ok(block_threads, 1)) return kBlock;
    return launch(q4g_argmax_kernel, a.n_pos * a.blocks, block_threads, a);
}

// ---- the wide prompt step (q4g_wide_nodes.h) ------------------------------------------------------------------

namespace {

bool wide_positions_ok(int n_pos) { return n_pos >= 1 && n_pos <= WIDE_MAX_POS; }
const char *const kWidePositions = "n_pos must be in 1..WIDE_MAX_POS";

}  // namespace

// lin_finish_wide, launch_linear_wide, launch_group, launch_copy: q4g_wide_kernels.cu (a translation unit of its own).

// The prep launches: the checks of q4g_nodes.h on the arguments of one position, then all positions.
const char *launch_write_wide(const q4g_write_args &a, int block_threads) {
    if (!wide_positions_ok(a.n_pos)) return kWidePositions;
    q4g_write_args one = a;
    one.n_pos = 1;
    if (const char *error = check_write_node(one, block_threads)) return error;
    return launch(q4g_write_kernel, a.n_pos, block_threads, a);
}

const char *launch_prep_a_wide(const q4g_prep_a_args &a, int block_threads) {
    if (!wide_positions_ok(a.write.n_pos)) return kWidePositions;
    q4g_prep_a_args one = a;
    one.write.n_pos = 1;
    if (const char *error = check_prep_a(one, block_threads)) return error;
    return launch(q4g_prep_a_kernel, a.write.n_pos, block_threads, a);
}

const char *launch_prep_b_wide(const q4g_prep_b_args &a, int block_threads) {
    if (!wide_positions_ok(a.n_pos)) return kWidePositions;
    q4g_prep_b_args one = a;
    one.n_pos = 1;
    if (const char *error = check_prep_b(one, block_threads)) return error;
    return launch(q4g_prep_b_kernel, a.n_pos, block_threads, a);
}

const char *launch_prep_c_wide(const q4g_prep_c_args &a, int block_threads) {
    if (!wide_positions_ok(a.n_pos)) return kWidePositions;
    q4g_prep_c_args one = a;
    one.n_pos = 1;
    if (const char *error = check_prep_c(one, block_threads)) return error;
    return launch(q4g_prep_c_kernel, a.n_pos, block_threads, a);
}

const char *launch_prep_d_wide(const q4g_prep_d_args &a, int block_threads) {
    if (!wide_positions_ok(a.n_pos)) return kWidePositions;
    q4g_prep_d_args one = a;
    one.n_pos = a.n_pos < MAX_VEC ? a.n_pos : MAX_VEC;
    if (const char *error = check_prep_d(one, block_threads)) return error;
    const int chunks = (a.n_pos + MAX_VEC - 1) / MAX_VEC;
    return launch(q4g_prep_d_wide_kernel, a.n_pos + chunks, block_threads, a);
}

const char *launch_prep_e_wide(const q4g_prep_e_args &a, int block_threads) {
    if (!wide_positions_ok(a.n_pos)) return kWidePositions;
    q4g_prep_e_args one = a;
    one.n_pos = 1;
    if (const char *error = check_prep_e(one, block_threads)) return error;
    return launch(q4g_prep_e_kernel, TOP_K * a.n_pos, block_threads, a);
}

}  // namespace q4g
