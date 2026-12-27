// q4g_mtp_nodes.h: the one node that the draft module (MTP, core/q4_mtp.h) needs beyond the nodes of the main
// model: the RMS norm of a whole vector (its input norm of the 4 residual streams is ONE norm over all
// STREAMS * hidden values: vllm-65f7fda vllm/kernels/triton/fused_pre_fc_norms.py 105-111, see core/q4_mtp.h).
// The other work of the module uses entry points that exist: digit_planes and lin_tc8 (q4g_host.h), the write
// node (launch_write, q4g_nodes.h) and the nodes of a Step (q4g_step.h). Host code only.
#pragma once

// For each vector v < n_vec (one block each):
//   sum = lane sum over j < n of x[v][j] * x[v][j], each term added as fmaf(x, x, sum) by lane j % 32, the 32
//         lane sums then added by the butterfly sum = sum + __shfl_xor_sync(.., sum, o), o = 16, 8, 4, 2, 1
//         (warp 0 of the block)
//   r = 1 / sqrtf(sum / float(n) + eps)
//   out[v][j] = (x[v][j] * r) * w1p[j]
// the order of core/q4_mtp.cpp norm() up to the order of the sum. x and out may not overlap.
struct q4g_mtp_norm_args {
    const float *x;     // [n_vec][n]
    const float *w1p;   // [n]: 1 + the weight of the norm
    float *out;         // [n_vec][n]
    int n, n_vec;
    float eps;
};

namespace q4g {

const char *launch_mtp_norm(const q4g_mtp_norm_args &a, int block_threads);   // block_threads: does not change the result
void twin_mtp_norm(const q4g_mtp_norm_args &a);

}  // namespace q4g
