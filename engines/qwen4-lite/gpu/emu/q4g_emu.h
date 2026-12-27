// emu/q4g_emu.h: the processor side of q4g_rt.h. It gives kernel files the CUDA names that they use and runs
// the kernels on one OS thread. Include q4g_rt.h, not this file.
//
// Execution model
//   A launch runs its thread blocks one after another. Inside a block every GPU thread is a fiber (ucontext).
//   A fiber runs until it returns or reaches a collective operation:
//     warp level:   q4g_mma_s4_k64, q4g_mma_s8_k32, __shfl_sync, __shfl_xor_sync, __shfl_down_sync
//     block level:  __syncthreads
//   A warp-level operation is carried out when all 32 lanes of the warp wait at it. __syncthreads lets the
//   block continue when all its threads wait at it.
//   A fiber has a stack of 64 KB above a guard page: a kernel whose local variables need more ends in a
//   segmentation fault.
//
// What the emulator refuses (it prints where every lane is and calls abort):
//   - the lanes of a warp wait at different operations or at different call sites (a call site is the source
//     file and line of the call);
//   - a lane has returned, or waits at __syncthreads, while other lanes of its warp wait at a warp-level
//     operation;
//   - threads of a block wait at different __syncthreads call sites, or a thread has returned while others
//     wait at __syncthreads (the device lets returned threads pass; the emulator is stricter on purpose);
//   - a shuffle whose mask is not 0xffffffff;
//   - more than 48 KB of Q4G_SHARED arrays in one block (the limit of static shared memory on the device);
//   - a collective operation or Q4G_SHARED outside a kernel, and a launch from inside a kernel.
//
// Not emulated: grids and blocks with more than one dimension, timing, caches.
// The emulator is not re-entrant: one launch at a time, always from the same OS thread.
#pragma once

#if !defined(Q4G_EMU) || defined(__CUDACC__)
#error "emu/q4g_emu.h is for builds with Q4G_EMU and a host compiler; include q4g_rt.h"
#endif

#include <math.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define __global__
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)

// ---- built-in variables and types --------------------------------------------------------------------------

struct q4g_emu_index {
    unsigned int x;
};
extern q4g_emu_index threadIdx, blockIdx, blockDim, gridDim;   // of the fiber that runs now

struct alignas(16) uint4 {
    unsigned int x, y, z, w;
};

struct __half {
    _Float16 value;
};

inline float __half2float(__half h) { return static_cast<float>(h.value); }                // exact
inline __half __float2half(float f) { return __half{static_cast<_Float16>(f)}; }           // to nearest, ties to even
inline __half __ushort_as_half(unsigned short bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof h);
    return h;
}
inline unsigned short __half_as_ushort(__half h) {
    unsigned short bits;
    std::memcpy(&bits, &h, sizeof bits);
    return bits;
}

inline unsigned int __float_as_uint(float f) {
    unsigned int bits;
    std::memcpy(&bits, &f, sizeof bits);
    return bits;
}
inline float __uint_as_float(unsigned int bits) {
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// float -> int, to nearest with ties to even. As PTX cvt.rni.s32.f32: NaN gives 0, values outside the range
// of int give INT_MIN / INT_MAX. (nearbyintf follows the rounding mode, which stays at its default.)
inline int __float2int_rn(float f) {
    if (f != f) return 0;
    if (f >= 2147483648.0f) return INT_MAX;
    if (f <= -2147483648.0f) return INT_MIN;
    return static_cast<int>(nearbyintf(f));
}

inline int __popc(unsigned int x) { return __builtin_popcount(x); }
inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz(static_cast<unsigned int>(x)); }

// ---- collective operations ---------------------------------------------------------------------------------

namespace q4g_emu {

// Where a collective operation was called. As a default argument it names the caller's file and line.
struct Site {
    const char *file;
    int line;
    explicit Site(const char *f = __builtin_FILE(), int l = __builtin_LINE()) : file(f), line(l) {}
};

enum ShuffleMode { SHUFFLE_IDX, SHUFFLE_XOR, SHUFFLE_DOWN };

void mma_s4_k64(int *d, const uint32_t *a, const uint32_t *b, Site site);
void mma_s8_k32(int *d, const uint32_t *a, const uint32_t *b, Site site);
uint32_t shuffle(ShuffleMode mode, unsigned int mask, uint32_t value, uint32_t arg, Site site);
void sync_threads(Site site);
void *shared_array(const void *tag, size_t bytes, size_t align);
void *dynamic_shared();
bool launch_raw(void (*entry)(void *), void *call, const char *kernel_name, unsigned int grid_blocks,
                unsigned int block_threads, size_t dyn_bytes = 0);

inline uint32_t bits_of(int v) { return static_cast<uint32_t>(v); }
inline uint32_t bits_of(unsigned int v) { return v; }
inline uint32_t bits_of(float v) { return __float_as_uint(v); }
inline void from_bits(uint32_t bits, int &v) { v = static_cast<int>(bits); }
inline void from_bits(uint32_t bits, unsigned int &v) { v = bits; }
inline void from_bits(uint32_t bits, float &v) { v = __uint_as_float(bits); }

template <typename T, typename Arg>
inline T shuffle_as(ShuffleMode mode, unsigned int mask, T var, Arg arg, Site site) {
    T out;
    from_bits(shuffle(mode, mask, bits_of(var), static_cast<uint32_t>(arg), site), out);
    return out;
}

}  // namespace q4g_emu

// The integer tensor-core operations: D = A * B + D for one warp. Register layouts: see q4g_rt.h.
inline void q4g_mma_s4_k64(int d[4], const uint32_t a[4], const uint32_t b[2],
                           q4g_emu::Site site = q4g_emu::Site()) {
    q4g_emu::mma_s4_k64(d, a, b, site);
}
inline void q4g_mma_s8_k32(int d[4], const uint32_t a[4], const uint32_t b[2],
                           q4g_emu::Site site = q4g_emu::Site()) {
    q4g_emu::mma_s8_k32(d, a, b, site);
}

// Shuffles as PTX shfl.sync with the whole warp as one segment. The lane reads `var` of the source lane j:
//   __shfl_sync       j = srcLane mod 32
//   __shfl_xor_sync   j = lane xor (laneMask mod 32)
//   __shfl_down_sync  j = lane + (delta mod 32); a lane with j > 31 gets its own `var` back
#define Q4G_EMU_SHUFFLE(name, mode, arg_type)                                                                \
    inline int name(unsigned int mask, int var, arg_type arg, q4g_emu::Site site = q4g_emu::Site()) {        \
        return q4g_emu::shuffle_as(mode, mask, var, arg, site);                                              \
    }                                                                                                        \
    inline unsigned int name(unsigned int mask, unsigned int var, arg_type arg,                              \
                             q4g_emu::Site site = q4g_emu::Site()) {                                         \
        return q4g_emu::shuffle_as(mode, mask, var, arg, site);                                              \
    }                                                                                                        \
    inline float name(unsigned int mask, float var, arg_type arg, q4g_emu::Site site = q4g_emu::Site()) {    \
        return q4g_emu::shuffle_as(mode, mask, var, arg, site);                                              \
    }
Q4G_EMU_SHUFFLE(__shfl_sync, q4g_emu::SHUFFLE_IDX, int)
Q4G_EMU_SHUFFLE(__shfl_xor_sync, q4g_emu::SHUFFLE_XOR, int)
Q4G_EMU_SHUFFLE(__shfl_down_sync, q4g_emu::SHUFFLE_DOWN, unsigned int)
#undef Q4G_EMU_SHUFFLE

inline void __syncthreads(q4g_emu::Site site = q4g_emu::Site()) { q4g_emu::sync_threads(site); }

// ---- global memory between blocks ------------------------------------------------------------------------
// All fibers run on one OS thread and a fiber is only left at a collective operation: an atomic operation is a
// plain read and write, a fence has nothing to order.

inline uint4 q4g_load16(const void *p) { return *static_cast<const uint4 *>(p); }
inline uint32_t q4g_load4(const void *p) { return *static_cast<const uint32_t *>(p); }
inline unsigned int atomicAdd(unsigned int *address, unsigned int value) {
    const unsigned int old = *address;
    *address = old + value;
    return old;
}
inline void __threadfence() {}
inline void q4g_prefetch_l2(const void *) {}

namespace q4g_emu {
[[noreturn]] void stalled_wait(unsigned int value, unsigned int target, Site site);
[[noreturn]] void misaligned_row(uintptr_t row, Site site);
}
// The blocks of a launch run one after another: a block that would have to wait for another block can never
// see the wait end. That is an error of the kernel (its blocks do not take their work in the order in which
// they start), and the emulator stops.
inline void q4g_wait_at_least(const unsigned int *counter, unsigned int target, unsigned int /* poll_ns */,
                              q4g_emu::Site site = q4g_emu::Site()) {
    if (*counter < target) q4g_emu::stalled_wait(*counter, target, site);
}

// One array per thread block, shared by its threads. At the start of every block its bytes are 0xff (a float
// reads as NaN), so that a kernel that reads before it writes does not give the right result by accident.
#define Q4G_SHARED(type, name, count)                                                                        \
    static const char name##_q4g_tag = 0;                                                                    \
    type *const name = static_cast<type *>(q4g_emu::shared_array(&name##_q4g_tag, sizeof(type) * (count), alignof(type)))

// The dynamic shared memory of the block (Q4G_LAUNCH_DYN): its bytes are 0xff at the start of every block, as
// those of a Q4G_SHARED array. Static and dynamic together may not pass the 163 KB of a block of the Orin.
#define Q4G_DYN_SHARED(type, name) type *const name = static_cast<type *>(q4g_emu::dynamic_shared())

typedef uintptr_t q4g_smem_addr;
inline q4g_smem_addr q4g_smem_address(const void *p) { return reinterpret_cast<uintptr_t>(p); }
inline void q4g_sts16(q4g_smem_addr addr, uint4 v) { std::memcpy(reinterpret_cast<void *>(addr), &v, sizeof v); }
#define Q4G_NOINLINE

// ldmatrix .x4 .b16 as eight shuffles of the row addresses (a warp-level operation: all lanes at one call).
inline void q4g_ldsm_x4(uint32_t r[4], q4g_smem_addr addr, q4g_emu::Site site = q4g_emu::Site()) {
    const unsigned int lane = threadIdx.x & 31u;
    const uint64_t a = addr;
    for (unsigned int j = 0; j < 4; ++j) {
        const unsigned int from = 8u * j + lane / 4u;
        const uint64_t lo = q4g_emu::shuffle(q4g_emu::SHUFFLE_IDX, 0xffffffffu, static_cast<uint32_t>(a), from, site);
        const uint64_t hi = q4g_emu::shuffle(q4g_emu::SHUFFLE_IDX, 0xffffffffu, static_cast<uint32_t>(a >> 32), from, site);
        const uintptr_t row = static_cast<uintptr_t>(lo | (hi << 32));
        if (row % 16 != 0) q4g_emu::misaligned_row(row, site);
        std::memcpy(&r[j], reinterpret_cast<const unsigned char *>(row) + 4u * (lane % 4u), sizeof(uint32_t));
    }
}

// ---- launch ------------------------------------------------------------------------------------------------

namespace q4g_emu {

// The order in which a launch runs its blocks and, inside a block, its threads. The result of a kernel without
// a data race does not depend on it.
struct Schedule {
    bool reverse_blocks = false;    // run the blocks from the last to the first
    bool reverse_threads = false;   // run the threads of a block in descending order
    unsigned int rotate = 0;        // start every pass over the threads at thread (rotate mod block size)
    // false: all warps advance together, from one collective operation to the next.
    // true: one warp at a time runs on, through its warp-level operations, until all its lanes wait at
    // __syncthreads or have returned; then the next warp in the order above. This shows a thread that reads
    // what another warp overwrites later without a __syncthreads between the read and the write.
    bool warp_ahead = false;
};
void set_schedule(const Schedule &schedule);

// Runs kernel(args) for every thread of grid_blocks blocks of block_threads threads. Returns false, and runs
// nothing, when grid_blocks is 0 or block_threads is not a multiple of 32 in 32..1024.
template <typename Args>
bool launch(void (*kernel)(Args), const char *kernel_name, unsigned int grid_blocks, unsigned int block_threads,
            const Args &args, size_t dyn_bytes = 0) {
    static_assert(std::is_trivially_copyable<Args>::value, "a kernel takes one trivially copyable struct");
    struct Call {
        void (*kernel)(Args);
        Args args;
    } call = {kernel, args};
    return launch_raw(
        [](void *p) {
            Call *c = static_cast<Call *>(p);
            c->kernel(c->args);
        },
        &call, kernel_name, grid_blocks, block_threads, dyn_bytes);
}

}  // namespace q4g_emu

#define Q4G_LAUNCH(kernel, grid_blocks, block_threads, args)                                                 \
    q4g_emu::launch(kernel, #kernel, grid_blocks, block_threads, args)
#define Q4G_LAUNCH_DYN(kernel, grid_blocks, block_threads, dyn_bytes, args)                                  \
    q4g_emu::launch(kernel, #kernel, grid_blocks, block_threads, args, dyn_bytes)

template <typename Args>
bool q4g_dyn_shared_allow(void (*)(Args), size_t bytes) {
    return bytes <= Q4G_DYN_SHARED_MAX;
}
