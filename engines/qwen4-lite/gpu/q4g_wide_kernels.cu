// q4g_wide_kernels.cu: the launches of the kernels of the wide prompt step (q4g_wide.cuh, q4g_wide_nodes.h): the
// wide linear node, the group node, the copy node. A kernel translation unit of its own, beside q4g_host.cu: nvcc
// compiles it for the device, a host compiler with -DQ4G_EMU for the emulator. (The prep launches of the wide step
// run the kernels of q4g_prep.cuh and are in q4g_host.cu.)
//
// Why apart from q4g_host.cu: the wide linear kernel calls the __noinline__ work functions of q4g_linear_multi.cuh.
// In one translation unit with q4g_linear_multi_kernel, ptxas compiles those functions once for both kernels and
// the register allocation changed (local memory in a loop with tensor-core operations, tools/check_sass.sh): the
// multi-vector kernel of the steps of 8 would have run that code. Here the wide kernel has its own copy.
//
// q4g_linear.cuh (included through q4g_linear_multi.cuh) defines q4g_prefetch_kernel, a kernel that is not a
// template; q4g_host.cu defines it too. Its copy in this unit gets another name (unused) so that the two units link.
// The same for q4g_delta_kernel and q4g_commit_kernel of q4g_delta.cuh (included through q4g_delta_wide.cuh).
#define q4g_prefetch_kernel q4g_prefetch_kernel_wide_unit_unused
#include "q4g_wide.cuh"
#include "q4g_gemm.cuh"
#define q4g_delta_kernel q4g_delta_kernel_wide_unit_unused
#define q4g_commit_kernel q4g_commit_kernel_wide_unit_unused
#include "q4g_delta_wide.cuh"
#include "q4g_delta_split.cuh"
#undef q4g_commit_kernel
#undef q4g_delta_kernel
#undef q4g_prefetch_kernel

#include "q4g_host.h"
#include "q4g_nodes.h"
#include "q4g_wide_nodes.h"

namespace q4g {
namespace {

const char *const kNull = "a pointer is null";
const char *const kLaunch = "the launch failed";

bool block_ok(int block_threads) { return block_threads % 32 == 0 && block_threads >= 32 && block_threads <= NODE_MAX_THREADS; }

void allow_wide_shared() {
    static const bool done = q4g_dyn_shared_allow(q4g_linear_wide_kernel<1>, Q4G_DYN_SHARED_MAX) &&
                             q4g_dyn_shared_allow(q4g_linear_wide_kernel<2>, Q4G_DYN_SHARED_MAX);
    (void)done;
}

// The arguments as the kernels of a block of at most MAX_VEC vectors see them: tiled parts without a list with
// n_vec min(n_vec, MAX_VEC), parts with a list with max_entries at most LIST_MAX_ENTRIES (for lin_finish and
// lin_plan, which check and plan one block).
q4g_lin_args one_block_view(const q4g_lin_args &a) {
    q4g_lin_args b = a;
    for (int k = 0; k < b.n_parts && k < LIN_MAX_PARTS; ++k) {
        q4g_lin_part &p = b.part[k];
        if (p.kind == LIN_F16) continue;
        if (p.list == nullptr) {
            if (p.n_vec > MAX_VEC) p.n_vec = MAX_VEC;
        } else {
            if (p.max_entries > LIST_MAX_ENTRIES) p.max_entries = LIST_MAX_ENTRIES;
            if (p.max_vec == 0) p.max_vec = MAX_VEC;
        }
    }
    return b;
}

}  // namespace

const char *lin_finish_wide(q4g_lin_args &a) {
    if (a.n_parts < 1 || a.n_parts > LIN_MAX_PARTS) return "a linear node has 1..LIN_MAX_PARTS parts";
    for (int k = 0; k < a.n_parts; ++k) {
        const q4g_lin_part &p = a.part[k];
        if (p.kind == LIN_F16) continue;
        if (p.list == nullptr && (p.n_vec < 1 || p.n_vec > WIDE_MAX_POS)) return "n_vec of a wide tiled part must be in 1..WIDE_MAX_POS";
        if (p.list != nullptr && (p.max_entries < 1 || p.max_entries > wide_list_entries(WIDE_MAX_POS, MAX_EXPERTS)))
            return "max_entries of a wide part must be in 1..wide_list_entries(WIDE_MAX_POS, MAX_EXPERTS)";
        if (p.list != nullptr && p.max_vec != 0 && p.max_vec != MAX_VEC) return "max_vec of a wide part with a list must be 0 or MAX_VEC";
    }
    // Every other check, and mat_blocks and the warps, as for a node of one block per matrix block.
    q4g_lin_args b = one_block_view(a);
    if (const char *error = lin_finish(b)) return error;
    long long blocks = 0;
    for (int k = 0; k < a.n_parts; ++k) {
        q4g_lin_part &p = a.part[k];
        p.mat_blocks = b.part[k].mat_blocks;
        long long part_blocks = p.mat_blocks;
        if (p.kind != LIN_F16) part_blocks *= p.list != nullptr ? p.max_entries : wide_passes(p.n_vec);
        p.first_block = static_cast<int>(blocks);
        blocks += part_blocks;
        if (blocks > 0x7fffffffLL) return "too many blocks for one launch";
    }
    a.block_warps = b.block_warps;
    a.n_blocks = static_cast<int>(blocks);
    allow_wide_shared();
    return nullptr;
}

const char *launch_linear_wide(const q4g_lin_args &a) {
    if (a.n_blocks < 1 || a.block_warps < 1) return "lin_finish_wide has not accepted the node";
    size_t dyn_bytes = 0;
    int stage[LIN_MAX_PARTS];
    q4g_lin_args b = a;
    if (lin_plan(one_block_view(a), dyn_bytes, stage) == 0) {
        dyn_bytes = 0;
        for (int k = 0; k < LIN_MAX_PARTS; ++k) stage[k] = 0;
    }
    for (int k = 0; k < LIN_MAX_PARTS; ++k) b.part[k].stage = stage[k];
    const unsigned int blocks = static_cast<unsigned int>(b.n_blocks), threads = static_cast<unsigned int>(b.block_warps * 32);
    const bool ok = b.ahead == 2 ? Q4G_LAUNCH_DYN(q4g_linear_wide_kernel<2>, blocks, threads, dyn_bytes, b)
                                 : Q4G_LAUNCH_DYN(q4g_linear_wide_kernel<1>, blocks, threads, dyn_bytes, b);
    return ok ? nullptr : kLaunch;
}

q4g_gemm_part gemm_part_of(const q4g_lin_part &p, int n_vec) {
    q4g_gemm_part g = {};
    g.kind = p.kind;
    g.rows = p.rows;
    g.cols = p.cols;
    g.w = p.w;
    g.w_stride = p.w_stride;
    g.in = p.in;
    g.sx = p.sx;
    g.y = p.y;
    g.list = p.list;
    g.in_shift = p.in_shift;
    g.n_vec = n_vec;
    g.max_entries = p.max_entries;
    g.segs = p.segs;
    return g;
}

const char *gemm_finish(q4g_gemm_args &a) {
    if (a.n_parts < 1 || a.n_parts > LIN_MAX_PARTS) return "a matrix node has 1..LIN_MAX_PARTS parts";
    long long blocks = 0;
    a.tiled = 0;
    for (int k = 0; k < a.n_parts; ++k) {
        q4g_gemm_part &p = a.part[k];
        if (p.w == nullptr || p.in == nullptr || p.y == nullptr) return kNull;
        if (p.rows < 1 || p.cols < 1) return "rows and cols must be positive";
        if (p.kind == LIN_F16) {
            if (p.list != nullptr) return "a binary16 part cannot have a work list";
            if (p.n_vec < 1) return "n_vec must be positive";
            if (p.segs < 1 || p.segs > 32) return "segs of a binary16 part must be in 1..32";
            p.row_blocks = (p.rows + GEMM_WARPS * GEMM_F16_ROWS - 1) / (GEMM_WARPS * GEMM_F16_ROWS);
            p.batches = (p.n_vec + GEMM_F16_VEC - 1) / GEMM_F16_VEC;
        } else if (p.kind == LIN_I4T || p.kind == LIN_I8T) {
            const int n_groups = p.cols / I4T_GROUP_COLS;
            if (p.cols % I4T_GROUP_COLS != 0) return "cols of a matrix in tiles must be a multiple of 128";
            if (p.sx == nullptr) return kNull;
            if (reinterpret_cast<uintptr_t>(p.w) % 16 != 0 || reinterpret_cast<uintptr_t>(p.in) % 16 != 0)
                return "the tile data and the planes must start at a multiple of 16 bytes";
            if (p.segs < 1 || (p.segs & (p.segs - 1)) != 0 || n_groups % p.segs != 0)
                return "segs must be a power of two that divides the scale groups of a row";
            if (a.vec_i8 != 0 && a.vec_i8 != GEMM_VEC && a.vec_i8 != GEMM_VEC_I8) return "vec_i8 must be 0, GEMM_VEC or GEMM_VEC_I8";
            if (a.tiles_per_warp < 0 || a.tiles_per_warp > 4) return "tiles_per_warp must be in 0..4";
            p.vec = p.kind == LIN_I8T && p.list == nullptr && a.vec_i8 == GEMM_VEC_I8 ? GEMM_VEC_I8 : GEMM_VEC;
            // groups of one chunk of the stage for the largest block of the part
            const int chunk = p.vec == GEMM_VEC_I8 ? GEMM_STAGE_BYTES / (GEMM_VEC_I8 * 512) : GEMM_CHUNK_GROUPS;
            p.tiles = a.tiles_per_warp >= 2 && n_groups <= chunk ? a.tiles_per_warp : 1;
            p.row_blocks = (tile_count(p.rows) + GEMM_TILES * p.tiles - 1) / (GEMM_TILES * p.tiles);
            if (p.list != nullptr) {
                static_assert(GEMM_ENTRY_VEC <= GEMM_VEC, "gemm list entries must fit GEMM_VEC");
                if (p.vec < GEMM_ENTRY_VEC) return "vec must be at least GEMM_ENTRY_VEC for a part with a work list";
                if (p.max_entries < 1 || p.max_entries > gemm_list_entries(WIDE_MAX_POS, MAX_EXPERTS))
                    return "max_entries must be in 1..gemm_list_entries(WIDE_MAX_POS, MAX_EXPERTS)";
                if (p.in_shift < 0 || p.in_shift > 16) return "in_shift must be in 0..16";
                if (p.w_stride % 16 != 0) return "w_stride must be a multiple of 16";
                p.batches = p.max_entries;
            } else {
                if (p.n_vec < 1 || p.n_vec > WIDE_MAX_POS * TOP_K || p.in_shift != 0) return "n_vec must be in 1..WIDE_MAX_POS * TOP_K";
                p.batches = (p.n_vec + p.vec - 1) / p.vec;
            }
            a.tiled = 1;
        } else {
            return "unknown kind of a part";
        }
        p.first_block = static_cast<int>(blocks);
        blocks += static_cast<long long>(p.row_blocks) * p.batches;
        if (blocks > 0x7fffffffLL) return "too many blocks for one launch";
    }
    a.n_blocks = static_cast<int>(blocks);
    static const bool allowed = q4g_dyn_shared_allow(q4g_gemm_kernel, GEMM_STAGE_BYTES);
    if (!allowed) return "the device does not allow the shared memory of the matrix node";
    return nullptr;
}

const char *launch_gemm(const q4g_gemm_args &a) {
    if (a.n_blocks < 1) return "gemm_finish has not accepted the node";
    const size_t dyn_bytes = a.tiled != 0 ? static_cast<size_t>(GEMM_STAGE_BYTES) : 0;
    return Q4G_LAUNCH_DYN(q4g_gemm_kernel, static_cast<unsigned int>(a.n_blocks), static_cast<unsigned int>(GEMM_WARPS * 32), dyn_bytes, a)
               ? nullptr
               : kLaunch;
}

int delta_wide_threads(const q4g_delta_sizes &d) {
    const int most = d.key_dim > d.value_dim ? d.key_dim : d.value_dim;
    return (most + 31) / 32 * 32;
}

const char *launch_delta_wide(const q4g_delta_args &a) {
    const q4g_delta_sizes &d = a.sizes;
    if (a.n_pos < 1 || a.n_pos > WIDE_MAX_POS) return "n_pos must be in 1..WIDE_MAX_POS";
    if (a.keep != 1 || a.sequential != 0) return "the wide state node keeps every chunk (keep 1) and reads S with the products (sequential 0)";
    if (d.key_heads < 1 || d.value_heads % d.key_heads != 0 || d.key_dim < 1 || d.key_dim > DELTA_MAX_DIM || d.value_dim < 1 ||
        d.value_dim > DELTA_MAX_DIM || d.taps < 1 || d.taps > DELTA_MAX_TAPS)
        return "the sizes of the Gated DeltaNet do not fit the wide state node";
    if (a.conv_w == nullptr || a.a_log == nullptr || a.dt_bias == nullptr || a.norm_w == nullptr || a.z == nullptr || a.a_raw == nullptr ||
        a.b_raw == nullptr || a.s == nullptr || a.rows == nullptr || a.decay == nullptr || a.k == nullptr || a.delta == nullptr ||
        a.gated == nullptr)
        return kNull;
    static const bool allowed = q4g_dyn_shared_allow(q4g_delta_wide_kernel, DELTA_WIDE_DYN_BYTES);
    if (!allowed) return "the device does not allow the shared memory of the wide state node";
    const size_t dyn_bytes = sizeof(float) * static_cast<size_t>(d.key_dim) * d.value_dim;   // <= DELTA_WIDE_DYN_BYTES
    return Q4G_LAUNCH_DYN(q4g_delta_wide_kernel, static_cast<unsigned int>(d.value_heads), static_cast<unsigned int>(delta_wide_threads(d)),
                          dyn_bytes, a)
               ? nullptr
               : kLaunch;
}

namespace {

const char *delta_split_refusal(const q4g_delta_split_args &s) {
    const q4g_delta_args &a = s.d;
    const q4g_delta_sizes &d = a.sizes;
    if (a.n_pos < 1 || a.n_pos > WIDE_MAX_POS) return "n_pos must be in 1..WIDE_MAX_POS";
    if (a.keep != 1 || a.sequential != 0) return "the wide state node keeps every chunk (keep 1) and reads S with the products (sequential 0)";
    if (d.key_heads < 1 || d.value_heads % d.key_heads != 0 || d.key_dim < 1 || d.key_dim > DELTA_MAX_DIM || d.value_dim < 1 ||
        d.value_dim > DELTA_MAX_DIM || d.taps < 1 || d.taps > DELTA_MAX_TAPS)
        return "the sizes of the Gated DeltaNet do not fit the wide state node";
    if (s.cols != 32 && s.cols != DELTA_SPLIT_MAX_COLS) return "cols of the split state node must be 32 or DELTA_SPLIT_MAX_COLS";
    if (a.conv_w == nullptr || a.a_log == nullptr || a.dt_bias == nullptr || a.norm_w == nullptr || a.z == nullptr || a.a_raw == nullptr ||
        a.b_raw == nullptr || a.s == nullptr || a.rows == nullptr || a.decay == nullptr || a.k == nullptr || a.delta == nullptr ||
        a.gated == nullptr || s.qs == nullptr || s.ks == nullptr || s.pair == nullptr || s.decay_all == nullptr || s.beta_all == nullptr ||
        s.o == nullptr || s.v_all == nullptr)
        return kNull;
    // float4 loads of qs and ks (Dk a multiple of 4): 16-byte aligned rows
    if ((d.key_dim & 3) == 0 && ((reinterpret_cast<uintptr_t>(s.qs) | reinterpret_cast<uintptr_t>(s.ks)) & 15) != 0)
        return "qs and ks of the split state node must be 16-byte aligned";
    return nullptr;
}

}  // namespace

const char *launch_delta_keys(const q4g_delta_split_args &a) {
    if (const char *refusal = delta_split_refusal(a)) return refusal;
    const unsigned int chunks = static_cast<unsigned int>((a.d.n_pos + MAX_VEC - 1) / MAX_VEC);
    const unsigned int threads = static_cast<unsigned int>((a.d.sizes.key_dim + 31) / 32 * 32);
    return Q4G_LAUNCH(q4g_delta_keys_kernel, chunks * static_cast<unsigned int>(a.d.sizes.key_heads), threads, a) ? nullptr : kLaunch;
}

const char *launch_delta_values(const q4g_delta_split_args &a) {
    if (const char *refusal = delta_split_refusal(a)) return refusal;
    const q4g_delta_sizes &d = a.d.sizes;
    const unsigned int groups = static_cast<unsigned int>((d.value_dim + a.cols - 1) / a.cols);
    const size_t dyn_bytes = sizeof(float) * (static_cast<size_t>(d.key_dim) * (a.cols + 2 * MAX_VEC) + MAX_VEC * MAX_VEC + 2 * MAX_VEC);
    static const bool allowed = q4g_dyn_shared_allow(q4g_delta_values_kernel, DELTA_SPLIT_DYN_BYTES);
    if (!allowed) return "the device does not allow the shared memory of the values kernel";
    return Q4G_LAUNCH_DYN(q4g_delta_values_kernel, static_cast<unsigned int>(d.value_heads) * groups, static_cast<unsigned int>(a.cols), dyn_bytes, a)
               ? nullptr
               : kLaunch;
}

const char *launch_delta_gate(const q4g_delta_split_args &a) {
    if (const char *refusal = delta_split_refusal(a)) return refusal;
    constexpr int per_block = DELTA_GATE_THREADS / 32;
    const int items = a.d.n_pos * a.d.sizes.value_heads;
    return Q4G_LAUNCH(q4g_delta_gate_kernel, static_cast<unsigned int>((items + per_block - 1) / per_block), static_cast<unsigned int>(DELTA_GATE_THREADS), a)
               ? nullptr
               : kLaunch;
}

const char *launch_group(const q4g_group_args &a, int block_threads) {
    if (a.sel == nullptr || a.list == nullptr) return kNull;
    if (a.n_pos < 1 || a.n_pos > WIDE_MAX_POS) return "n_pos must be in 1..WIDE_MAX_POS";
    if (a.experts < TOP_K || a.experts > MAX_EXPERTS) return "experts must be in TOP_K..MAX_EXPERTS";
    if (!block_ok(block_threads) || block_threads < a.experts) return "block_threads of the group node must be a multiple of 32 in experts..1024";
    return Q4G_LAUNCH(q4g_group_kernel, 1u, static_cast<unsigned int>(block_threads), a) ? nullptr : kLaunch;
}

const char *launch_copy(const q4g_copy_args &a, int block_threads) {
    if (a.src == nullptr || a.dst == nullptr) return kNull;
    if (a.count < 1) return "a copy needs at least one value";
    if (!block_ok(block_threads)) return "block_threads must be a multiple of 32 in 32..1024";
    const long long blocks = (a.count + block_threads - 1) / block_threads;
    if (blocks > 0x7fffffffLL) return "too many values for one copy";
    return Q4G_LAUNCH(q4g_copy_kernel, static_cast<unsigned int>(blocks), static_cast<unsigned int>(block_threads), a) ? nullptr : kLaunch;
}

}  // namespace q4g
