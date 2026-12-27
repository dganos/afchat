// q4g_mtp_kernels.cu: the launch of the norm node of the draft module (q4g_mtp_nodes.h). A kernel translation unit of
// its own, beside q4g_host.cu: nvcc compiles it for the device, a host compiler with -DQ4G_EMU for the emulator.
// Its twin is in q4g_mtp.cpp.
#include "q4g_mtp.cuh"
#include "q4g_mtp_nodes.h"

namespace q4g {

const char *launch_mtp_norm(const q4g_mtp_norm_args &a, int block_threads) {
    if (a.x == nullptr || a.w1p == nullptr || a.out == nullptr) return "a pointer is null";
    if (a.n < 1 || a.n_vec < 1) return "the norm needs n >= 1 and n_vec >= 1";
    if (block_threads % 32 != 0 || block_threads < 32 || block_threads > NODE_MAX_THREADS)
        return "block_threads of the norm must be a multiple of 32 in 32..1024";
    return Q4G_LAUNCH(q4g_mtp_norm_kernel, static_cast<unsigned int>(a.n_vec), static_cast<unsigned int>(block_threads), a)
               ? nullptr
               : "the launch failed";
}

}  // namespace q4g
