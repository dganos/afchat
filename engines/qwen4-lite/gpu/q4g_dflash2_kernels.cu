// q4g_dflash2_kernels.cu: host launch wrappers for the DFlash2 CUDA/emulator kernels (q4g_dflash2.cuh).
#include "q4g_dflash2.cuh"
#include "q4g_dflash2_nodes.h"

namespace q4g {

const char *launch_dflash2_pack_tap(const q4g_dflash2_pack_tap_args &a) {
    if (a.x == nullptr || a.aux == nullptr) return "pack_tap: null pointer";
    if (a.n_pos < 1 || a.hidden < 1 || a.num_taps < 1 || a.slot < 0 || a.slot >= a.num_taps)
        return "pack_tap: invalid dimensions";
    return Q4G_LAUNCH(q4g_dflash2_pack_tap_kernel, static_cast<unsigned int>(a.n_pos), 256u, a)
               ? nullptr
               : "pack_tap launch failed";
}

const char *launch_dflash2_rmsnorm(const q4g_dflash2_rmsnorm_args &a) {
    if (a.x == nullptr || a.w == nullptr || a.y == nullptr) return "rmsnorm: null pointer";
    if (a.res_in != nullptr && a.res_out == nullptr) return "rmsnorm: res_in requires res_out";
    if (a.n < 1 || a.n_vec < 1) return "rmsnorm: invalid dimensions";
    return Q4G_LAUNCH(q4g_dflash2_rmsnorm_kernel, static_cast<unsigned int>(a.n_vec), 256u, a)
               ? nullptr
               : "rmsnorm launch failed";
}

const char *launch_dflash2_conv_prepare(const q4g_dflash2_conv_prepare_args &a) {
    if (a.x == nullptr || a.proj == nullptr || a.base == nullptr || a.y == nullptr || a.d1 == nullptr)
        return "conv_prepare: null pointer";
    if (a.M < 1 || a.hidden < 1 || a.block_size < 1 || a.taps < 1 || a.group_size < 1 || a.hidden % a.group_size != 0)
        return "conv_prepare: invalid dimensions";
    return Q4G_LAUNCH(q4g_dflash2_conv_prepare_kernel, static_cast<unsigned int>(a.M), 256u, a)
               ? nullptr
               : "conv_prepare launch failed";
}

const char *launch_dflash2_conv_finish(const q4g_dflash2_conv_finish_args &a) {
    if (a.x == nullptr || a.d1 == nullptr || a.base == nullptr || a.res_in == nullptr || a.norm_w == nullptr ||
        a.y == nullptr || a.res_out == nullptr)
        return "conv_finish: null pointer";
    if (a.M < 1 || a.hidden < 1 || a.block_size < 1 || a.taps < 1 || a.group_size < 1 || a.hidden % a.group_size != 0)
        return "conv_finish: invalid dimensions";
    return Q4G_LAUNCH(q4g_dflash2_conv_finish_kernel, static_cast<unsigned int>(a.M), 256u, a)
               ? nullptr
               : "conv_finish launch failed";
}

const char *launch_dflash2_qk_norm_rope_kv(const q4g_dflash2_qk_norm_rope_kv_args &a) {
    if (a.k == nullptr || a.k_norm_w == nullptr || a.inv_freq == nullptr) return "qk_norm_rope_kv: null pointer";
    if (a.q != nullptr && (a.q_norm_w == nullptr || a.n_q_heads < 1)) return "qk_norm_rope_kv: q requires q_norm_w and n_q_heads";
    if (a.kv_k != nullptr && (a.kv_v == nullptr || a.v == nullptr || a.window < 1))
        return "qk_norm_rope_kv: kv write requires kv_v, v and window >= 1";
    if (a.n_pos < 1 || a.n_kv_heads < 1 || a.head_dim < 2 || (a.head_dim & 1) != 0 || a.head_dim > DFLASH2_MAX_HEAD_DIM)
        return "qk_norm_rope_kv: invalid dimensions";
    const unsigned int heads = static_cast<unsigned int>((a.q != nullptr ? a.n_q_heads : 0) + a.n_kv_heads);
    return Q4G_LAUNCH(q4g_dflash2_qk_norm_rope_kv_kernel, static_cast<unsigned int>(a.n_pos) * heads, 128u, a)
               ? nullptr
               : "qk_norm_rope_kv launch failed";
}

const char *launch_dflash2_gqa_split(const q4g_dflash2_gqa_split_args &a) {
    if (a.q == nullptr || a.blk_k == nullptr || a.blk_v == nullptr || a.partial == nullptr)
        return "gqa_split: null pointer";
    if (a.B < 1 || a.n_heads < 1 || a.n_kv_heads < 1 || a.n_heads % a.n_kv_heads != 0 ||
        a.head_dim < 8 || (a.head_dim & 7) != 0 || a.head_dim > DFLASH2_GQA_MAX_HEAD_DIM ||
        a.window < 1 || a.n_splits < 1)
        return "gqa_split: invalid dimensions";
    const int kv_rep = a.n_heads / a.n_kv_heads;
    const int head_groups = (kv_rep + 7) >> 3;
    const unsigned int grid = static_cast<unsigned int>(a.B * a.n_kv_heads * head_groups * a.n_splits);
    return Q4G_LAUNCH(q4g_dflash2_gqa_split_kernel, grid, 256u, a)
               ? nullptr
               : "gqa_split launch failed";
}

const char *launch_dflash2_gqa_combine(const q4g_dflash2_gqa_combine_args &a) {
    if (a.partial == nullptr || a.out == nullptr) return "gqa_combine: null pointer";
    if (a.B < 1 || a.n_heads < 1 || a.head_dim < 1 || a.head_dim > DFLASH2_GQA_MAX_HEAD_DIM || a.n_splits < 1)
        return "gqa_combine: invalid dimensions";
    return Q4G_LAUNCH(q4g_dflash2_gqa_combine_kernel, static_cast<unsigned int>(a.B * a.n_heads), 128u, a)
               ? nullptr
               : "gqa_combine launch failed";
}

const char *launch_dflash2_swiglu(const q4g_dflash2_swiglu_args &a) {
    if (a.gate == nullptr || a.up == nullptr || a.out == nullptr) return "swiglu: null pointer";
    if (a.n < 1 || a.n_vec < 1) return "swiglu: invalid dimensions";
    return Q4G_LAUNCH(q4g_dflash2_swiglu_kernel, static_cast<unsigned int>(a.n_vec), 256u, a)
               ? nullptr
               : "swiglu launch failed";
}

}  // namespace q4g
