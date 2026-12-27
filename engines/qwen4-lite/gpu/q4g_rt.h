// q4g_rt.h: the layer that lets one kernel source run on two targets.
//
// Kernel files (*.cuh) are ordinary per-thread CUDA code. They compile unchanged
//   - with nvcc (__CUDACC__): real __global__ kernels; the tensor-core operations are inline PTX;
//   - with a host compiler when Q4G_EMU is defined: against the emulator in emu/ (one fiber per GPU thread).
// A translation unit compiled with neither sees the host part only (device memory).
//
// What a kernel file may use; it means the same on both targets:
//   threadIdx.x, blockIdx.x, blockDim.x, gridDim.x      grids and blocks have one dimension
//   uint4 (16 bytes, aligned to 16), __half, __half2float, __float2half, __ushort_as_half, __half_as_ushort
//   __float_as_uint, __uint_as_float, __float2int_rn, fmaf, __popc, __clz
//   __shfl_sync, __shfl_xor_sync, __shfl_down_sync      on int, unsigned int and float, mask 0xffffffff, no width
//   __syncthreads()
//   Q4G_SHARED(type, name, count)                       `name` points to `count` elements, one array per block,
//                                                       not initialised; use it as a pointer (no sizeof)
//   q4g_mma_s4_k64(d, a, b), q4g_mma_s8_k32(d, a, b)    the integer tensor-core operations, see below
//   q4g_load16(p)                                       the 16 bytes at p (global memory, aligned to 16) as a
//                                                       uint4, with one global load instruction whatever the
//                                                       compiler knows about p; for data that no kernel writes
//   q4g_load4(p)                                        the same for the 4 bytes at p (aligned to 4) as a uint32_t
//   atomicAdd(unsigned int *, unsigned int), __threadfence()
//   q4g_wait_at_least(counter, target, poll_ns)         waits until the unsigned int at `counter` (global memory)
//                                                       is at least `target`; poll_ns: pause between two reads
//                                                       (0: none). On the emulator, where blocks run one after
//                                                       another, a wait that is not over at once aborts: the
//                                                       block would wait for a block that runs after it.
//   q4g_prefetch_l2(p)                                  asks for the 128 bytes around p in the L2 cache; nothing
//                                                       on the emulator
//   Q4G_DYN_SHARED(type, name)                          `name` points to the dynamic shared memory of the block:
//                                                       the bytes that Q4G_LAUNCH_DYN gave the launch, aligned to
//                                                       16, not initialised. One such array per kernel.
//   q4g_smem_addr, q4g_smem_address(p)                  the address of p (in shared memory) as an integer that
//                                                       byte offsets may be added to
//   q4g_sts16(addr, v)                                  stores the uint4 v at addr (shared memory, aligned to 16)
//   Q4G_NOINLINE                                        a __device__ function that keeps its own registers (not
//                                                       inlined into the kernel: ptxas allocates them alone)
//   q4g_ldsm_x4(r, addr)                                ldmatrix .x4 .b16 (a warp-level operation): lane L gives
//                                                       the address of row L % 8 of matrix L / 8, 16 bytes each,
//                                                       aligned to 16, in shared memory; lane L receives in r[j]
//                                                       the 32-bit word L % 4 of row L / 4 of matrix j
// A kernel is `__global__ void name(Args a)` with one trivially copyable struct; every other device function
// is `__device__ __forceinline__`. A block has a multiple of 32 threads, so every warp is complete. A collective
// operation (mma, shuffle, __syncthreads) must be reached by all lanes of the warp (all threads of the block
// for __syncthreads) at the same call; the emulator aborts when a kernel breaks this.
//
// Host code launches with
//   bool ok = Q4G_LAUNCH(kernel, grid_blocks, block_threads, args);
// which is kernel<<<grid_blocks, block_threads, 0, q4g_cuda_stream>>>(args) on the device (the launch is
// asynchronous there) and a complete run of the kernel on the emulator. It returns false and launches nothing
// when grid_blocks is 0 or block_threads is not a multiple of 32 in 32..1024.
//   bool ok = Q4G_LAUNCH_DYN(kernel, grid_blocks, block_threads, dyn_bytes, args);
// is the same with dyn_bytes of dynamic shared memory per block (at most Q4G_DYN_SHARED_MAX). A kernel that
// may get more than 48 KB needs q4g_dyn_shared_allow(kernel, bytes) once on the host before (outside the record
// of a graph); on the emulator it only checks bytes <= Q4G_DYN_SHARED_MAX.
//
// The tensor-core operations: D = A * B + D for one warp, signed integers, 32-bit sums that wrap on overflow.
// With gid = lane >> 2 and t = lane & 3 (NVIDIA PTX reference, "Matrix Fragments for mma.m16n8k64" and
// "... mma.m16n8k32"):
//   q4g_mma_s4_k64   A 16 x 64 and B 64 x 8 of 4-bit elements; element e of a register is its bits [4e, 4e + 3]
//     a[0]: A[gid][8t + e]          a[1]: A[gid + 8][8t + e]
//     a[2]: A[gid][32 + 8t + e]     a[3]: A[gid + 8][32 + 8t + e]
//     b[0]: B[8t + e][gid]          b[1]: B[32 + 8t + e][gid]
//   q4g_mma_s8_k32   A 16 x 32 and B 32 x 8 of 8-bit elements; element e of a register is its byte e
//     a[0]: A[gid][4t + e]          a[1]: A[gid + 8][4t + e]
//     a[2]: A[gid][16 + 4t + e]     a[3]: A[gid + 8][16 + 4t + e]
//     b[0]: B[4t + e][gid]          b[1]: B[16 + 4t + e][gid]
//   both
//     d[0]: D[gid][2t]   d[1]: D[gid][2t + 1]   d[2]: D[gid + 8][2t]   d[3]: D[gid + 8][2t + 1]
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) && defined(Q4G_EMU)
#error "Q4G_EMU selects the emulator; do not define it for nvcc"
#endif

// ---- host part: device memory ------------------------------------------------------------------------------
// On the device: cudaMalloc memory (q4g_rt_cuda.cu). On the emulator: heap memory aligned to 64 bytes.

void *q4g_dev_alloc(size_t bytes);   // nullptr when there is no memory
void q4g_dev_free(void *p);
// Host to device and device to host. Both wait for the kernels launched before them.
bool q4g_dev_upload(void *dev, const void *host, size_t bytes);
bool q4g_dev_download(void *host, const void *dev, size_t bytes);
// Device to device, on q4g_cuda_stream after the launches before it; the host does not wait. Emulator: a memcpy.
bool q4g_dev_copy(void *to, const void *from, size_t bytes);
// Zeroes `bytes` of device memory (waits for the stream first, as upload/download).
bool q4g_dev_zero(void *dev, size_t bytes);

// ---- host part: copies in the order of the launches, one wait ----------------------------------------------
// Pinned host memory (cudaHostAlloc on the device, aligned heap memory on the emulator): the only host memory
// that q4g_copy_*_async may name. nullptr when there is no memory.
void *q4g_host_alloc(size_t bytes);
void q4g_host_free(void *p);
// A copy on q4g_cuda_stream, after the launches before it and before those after it; the host does not wait.
// Inside the record of a graph the copy becomes a node of the graph: each replay copies the bytes that the
// pinned memory holds when the replay reaches it. The host must not change pinned memory that a copy still has
// to read (wait first). On the emulator: a memcpy at once.
bool q4g_copy_to_dev_async(void *dev, const void *pinned, size_t bytes);
bool q4g_copy_to_host_async(void *pinned, const void *dev, size_t bytes);
// Waits until every launch and copy on q4g_cuda_stream has ended. Nothing on the emulator.
bool q4g_stream_wait();
// The number of waits for the whole stream so far (q4g_stream_wait, q4g_dev_upload, q4g_dev_download): a
// caller that notes it after its launches knows that they have ended once the number has grown.
unsigned long long q4g_sync_epoch();
// How the host waits for the device: 0 the CUDA default (auto), 1 spin, 2 yield, 3 block on an event of the
// operating system. Call it before any other function of this layer (it sets the flags of the device before
// the CUDA context exists). False when the device refuses. Does nothing on the emulator.
bool q4g_set_wait_mode(int mode);

// ---- host part: cached device attributes (MIG slice / GPU auto-tuner) --------------------------------------
struct q4g_device_props {
    int sm_count;               // multiprocessors of the active device or MIG slice (Orin / 1g.20gb / emu: 16)
    int cc_major;               // compute capability major (Orin sm_87: 8; Hopper sm_90: 9)
    int cc_minor;               // compute capability minor (Orin sm_87: 7; Hopper sm_90: 0)
    size_t l2_bytes;            // L2 cache capacity in bytes
    size_t max_smem_per_block;  // max opt-in shared memory per block (static + dynamic) in bytes
};
#if defined(Q4G_EMU)
inline const q4g_device_props &q4g_device_info() {
    static const q4g_device_props info = [] {
        q4g_device_props p = {16, 8, 7, 4u * 1024u * 1024u, 163u * 1024u};
        if (const char *e = std::getenv("Q4G_SM_COUNT")) {
            const int v = std::atoi(e);
            if (v > 0 && v <= 1024) p.sm_count = v;
        }
        return p;
    }();
    return info;
}
#else
const q4g_device_props &q4g_device_info();
#endif
inline int q4g_sm_count() { return q4g_device_info().sm_count; }
inline int q4g_cc_major() { return q4g_device_info().cc_major; }
inline size_t q4g_l2_bytes() { return q4g_device_info().l2_bytes; }
inline size_t q4g_max_smem_per_block() { return q4g_device_info().max_smem_per_block; }

// ---- host part: graphs of launches -------------------------------------------------------------------------
// On the device: a CUDA graph. The launches between q4g_graph_begin and q4g_graph_end are recorded, not run
// (stream capture on q4g_cuda_stream, which q4g_graph_begin makes a stream of its own if it is the default
// stream); q4g_graph_run runs the recorded launches again, as they were recorded (the same arguments). On the
// emulator there are no graphs: q4g_graph_begin returns false and the caller launches as usual.
struct q4g_graph;
bool q4g_graph_begin();                                // false: no graphs here, or the capture cannot start
q4g_graph *q4g_graph_end();                            // the graph, or nullptr when the capture failed
bool q4g_graph_run(q4g_graph *graph);                  // asynchronous, as a launch
void q4g_graph_free(q4g_graph *graph);

// ---- host part: a second stream ---------------------------------------------------------------------------
// On the device: q4g_side_fork makes the launches after it go to a second stream (made at the first call),
// which first waits for everything launched before on q4g_cuda_stream; q4g_side_back sends the launches after it
// to q4g_cuda_stream again and notes the end of the second stream's launches so far; q4g_side_join makes
// q4g_cuda_stream wait for that end. So the launches between fork and back run next to those on q4g_cuda_stream
// up to the join. Works inside the record of a graph (the graph gets the two branches). On the emulator the
// three do nothing (launches run at once) and return true.
bool q4g_side_fork();
bool q4g_side_back();
bool q4g_side_join();

// ---- host part: time marks between launches ----------------------------------------------------------------
// On the device: CUDA events recorded on q4g_cuda_stream, so a mark lies between the launches before and after
// it in the stream. On the emulator (launches run at once): the host clock.
struct q4g_marks;
q4g_marks *q4g_marks_new(int count);                   // nullptr when there are no events
bool q4g_marks_set(q4g_marks *marks, int i);           // mark i, 0 <= i < count
// Waits for the last mark; ms[i] = milliseconds from mark i to mark i + 1, i < count - 1.
bool q4g_marks_read(q4g_marks *marks, float *ms);
void q4g_marks_free(q4g_marks *marks);

// ---- kernel part -------------------------------------------------------------------------------------------

// The baseline dynamic shared memory of a block that Q4G_LAUNCH_DYN gives on every target (the Orin, sm_87: at
// most 163 KB of shared memory per block, static and dynamic together). Hopper (sm_90) allows 227 KB opt-in per
// block; q4g_dyn_shared_max() scales up to Q4G_DYN_SHARED_MAX_SM90 at run time when the device supports it.
constexpr size_t Q4G_DYN_SHARED_MAX = 152 * 1024;
constexpr size_t Q4G_DYN_SHARED_MAX_SM90 = 216 * 1024;

inline size_t q4g_dyn_shared_max() {
#if defined(Q4G_EMU)
    return Q4G_DYN_SHARED_MAX;
#else
    const size_t optin = q4g_max_smem_per_block();
    // Leave 11 KB for static shared memory + reserved overhead:
    //   sm_89 (L4, 99 KB opt-in)    ->  88 KB
    //   sm_87 (Orin, 163 KB opt-in) -> 152 KB (Q4G_DYN_SHARED_MAX)
    //   sm_90 (H100, 227 KB opt-in) -> 216 KB (Q4G_DYN_SHARED_MAX_SM90)
    if (optin <= 11u * 1024u) return 48u * 1024u;
    const size_t room = (optin - 11u * 1024u) & ~size_t(1023);
    return room > Q4G_DYN_SHARED_MAX_SM90 ? Q4G_DYN_SHARED_MAX_SM90 : room;
#endif
}

#if defined(__CUDACC__)
#define Q4G_HOST_DEV __host__ __device__ __forceinline__
#else
#define Q4G_HOST_DEV inline
#endif

// Unpacks 4 signed two's-complement nibbles [-8, 7] of `v` into 4 signed two's-complement bytes [-8, 7]:
//   even: byte j = nibble 2j   (bits [8j .. 8j+3]),   j = 0..3
//   odd:  byte j = nibble 2j+1 (bits [8j+4 .. 8j+7]), j = 0..3
// For each nibble r in [0, 15], m = r ^ 8 lies in [0, 15]; m + 0x78 lies in [0x78, 0x87] (never carries across
// byte boundaries), and (m + 0x78) ^ 0x80 gives r (for r <= 7) or 256 + r - 16 (for r >= 8), the exact int8_t.
Q4G_HOST_DEV uint32_t q4g_s4_to_s8_even(uint32_t v) {
    const uint32_t m = (v & 0x0f0f0f0fu) ^ 0x08080808u;
    return (m + 0x78787878u) ^ 0x80808080u;
}

Q4G_HOST_DEV uint32_t q4g_s4_to_s8_odd(uint32_t v) {
    const uint32_t m = ((v >> 4) & 0x0f0f0f0fu) ^ 0x08080808u;
    return (m + 0x78787878u) ^ 0x80808080u;
}

// Q4G_UNROLL before a loop with a trip count known at compile time: nvcc unrolls it fully (so that arrays
// indexed by its counter stay in registers); nothing for a host compiler.
#if defined(__CUDACC__)
#define Q4G_UNROLL _Pragma("unroll")
#else
#define Q4G_UNROLL
#endif

#if defined(__CUDACC__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <type_traits>

// The stream of every launch and of q4g_dev_download. Null (the default stream) until host code sets it.
extern cudaStream_t q4g_cuda_stream;

#define Q4G_SHARED(type, name, count) __shared__ type name[count]

__device__ __forceinline__ void q4g_mma_s8_k32(int d[4], const uint32_t a[4], const uint32_t b[2]) {
    const int c0 = d[0], c1 = d[1], c2 = d[2], c3 = d[3];
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void q4g_mma_s4_k64(int d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Hopper (sm_90) removed .s4 mma.m16n8k64. In m16n8k64, lane (gid, t) holds k = 8t + e (a[0,1], b[0]) and
    // k = 32 + 8t + e (a[2,3], b[1]), independent of gid. Unpacking even nibbles (e = 2j -> m16n8k32 k' = 4t + j
    // and 16 + 4t + j) and odd nibbles (e = 2j + 1) bijects k = 0..63 onto two native m16n8k32.s8 instructions
    // with identical 32-bit two's-complement wrap-around sums.
    const uint32_t ae[4] = {q4g_s4_to_s8_even(a[0]), q4g_s4_to_s8_even(a[1]), q4g_s4_to_s8_even(a[2]), q4g_s4_to_s8_even(a[3])};
    const uint32_t be[2] = {q4g_s4_to_s8_even(b[0]), q4g_s4_to_s8_even(b[1])};
    q4g_mma_s8_k32(d, ae, be);
    const uint32_t ao[4] = {q4g_s4_to_s8_odd(a[0]), q4g_s4_to_s8_odd(a[1]), q4g_s4_to_s8_odd(a[2]), q4g_s4_to_s8_odd(a[3])};
    const uint32_t bo[2] = {q4g_s4_to_s8_odd(b[0]), q4g_s4_to_s8_odd(b[1])};
    q4g_mma_s8_k32(d, ao, bo);
#else
    const int c0 = d[0], c1 = d[1], c2 = d[2], c3 = d[3];
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#endif
}

__device__ __forceinline__ uint4 q4g_load16(const void *p) {
    uint4 v;
    asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(__cvta_generic_to_global(p)));
    return v;
}

__device__ __forceinline__ uint32_t q4g_load4(const void *p) {
    uint32_t v;
    asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_global(p)));
    return v;
}

__device__ __forceinline__ void q4g_wait_at_least(const unsigned int *counter, unsigned int target, unsigned int poll_ns) {
    while (*(const volatile unsigned int *)counter < target)
        if (poll_ns != 0u) __nanosleep(poll_ns);
}

__device__ __forceinline__ void q4g_prefetch_l2(const void *p) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(__cvta_generic_to_global(p)));
}

template <typename Args>
bool q4g_cuda_launch(void (*kernel)(Args), unsigned int grid_blocks, unsigned int block_threads, const Args &args) {
    static_assert(std::is_trivially_copyable<Args>::value, "a kernel takes one trivially copyable struct");
    if (grid_blocks == 0 || block_threads == 0 || block_threads % 32 != 0 || block_threads > 1024) {
        std::fprintf(stderr, "q4g launch refused: grid %u, threads %u\n", grid_blocks, block_threads);
        return false;
    }
    kernel<<<grid_blocks, block_threads, 0, q4g_cuda_stream>>>(args);
    const cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess)
        std::fprintf(stderr, "q4g launch failed: %s (grid %u, threads %u, args %zu bytes)\n",
                     cudaGetErrorString(launch_error), grid_blocks, block_threads, sizeof(Args));
    return launch_error == cudaSuccess;
}

#define Q4G_LAUNCH(kernel, grid_blocks, block_threads, args)                                                 \
    q4g_cuda_launch(kernel, grid_blocks, block_threads, args)

#define Q4G_DYN_SHARED(type, name)                                                                           \
    extern __shared__ __align__(16) unsigned char q4g_dyn_shared_bytes[];                                    \
    type *const name = reinterpret_cast<type *>(q4g_dyn_shared_bytes)

typedef uint32_t q4g_smem_addr;

__device__ __forceinline__ q4g_smem_addr q4g_smem_address(const void *p) {
    return static_cast<q4g_smem_addr>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void q4g_ldsm_x4(uint32_t r[4], q4g_smem_addr addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void q4g_sts16(q4g_smem_addr addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// ldmatrix .x4 .trans .b16: the addresses as q4g_ldsm_x4; lane L receives in r[j] the values 2 (L % 4) and
// 2 (L % 4) + 1 of COLUMN L / 4 of matrix j (rows of 8 binary16 values).
__device__ __forceinline__ void q4g_ldsm_x4_trans(uint32_t r[4], q4g_smem_addr addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Asynchronous copy of the 16 bytes at p (global memory, aligned to 16) to addr (shared memory, aligned to 16): the
// thread goes on at once. q4g_cp_async_wait() waits for the copies that the calling thread has started; another
// thread may read the bytes only after that wait and a __syncthreads.
__device__ __forceinline__ void q4g_cp_async16(q4g_smem_addr addr, const void *p) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(__cvta_generic_to_global(p)) : "memory");
}
__device__ __forceinline__ void q4g_cp_async_wait() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

#define Q4G_NOINLINE __noinline__

// Allows `bytes` (the most that its launches use, at most q4g_dyn_shared_max()) of dynamic shared memory for
// `kernel`. Refuses (false, and nothing is set, so no error stays behind for the next launch to report) when the
// kernel's static shared memory plus `bytes` is more than the device allows per block (sm_87: 163 KB; sm_90: 227 KB):
// cudaFuncSetAttribute would fail with "invalid argument". check_sass.sh checks the same sum without a device.
template <typename Args>
bool q4g_dyn_shared_allow(void (*kernel)(Args), size_t bytes) {
    // Callers that pass Q4G_DYN_SHARED_MAX (e.g. q4g_wide_kernels.cu) ask for the device's largest staging cap;
    // clamp to q4g_dyn_shared_max() on 99 KB/block GPUs (sm_86 / sm_89 L4) while refusing oversized fixed requests.
    const size_t cap = q4g_dyn_shared_max();
    if (bytes == Q4G_DYN_SHARED_MAX && cap < bytes) bytes = cap;
    cudaFuncAttributes attr{};
    int device = 0, optin = 0;
    const size_t hard_cap = cap > Q4G_DYN_SHARED_MAX ? cap : (optin > 0 ? static_cast<size_t>(optin) : Q4G_DYN_SHARED_MAX);
    (void)hard_cap;
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess || cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess ||
        bytes > (cap > Q4G_DYN_SHARED_MAX ? cap : Q4G_DYN_SHARED_MAX) ||
        attr.sharedSizeBytes + bytes > static_cast<size_t>(optin)) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "q4g: %zu bytes of dynamic shared memory refused: static %zu, device limit per block %d\n", bytes,
                     static_cast<size_t>(attr.sharedSizeBytes), optin);
        return false;
    }
    const cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "q4g: cudaFuncSetAttribute failed: %s\n", cudaGetErrorString(error));
    }
    return error == cudaSuccess;
}

template <typename Args>
bool q4g_cuda_launch_dyn(void (*kernel)(Args), unsigned int grid_blocks, unsigned int block_threads, size_t dyn_bytes,
                         const Args &args) {
    static_assert(std::is_trivially_copyable<Args>::value, "a kernel takes one trivially copyable struct");
    if (grid_blocks == 0 || block_threads == 0 || block_threads % 32 != 0 || block_threads > 1024 ||
        dyn_bytes > q4g_max_smem_per_block()) {
        std::fprintf(stderr, "q4g launch refused: grid %u, threads %u, dynamic shared %zu\n", grid_blocks, block_threads, dyn_bytes);
        return false;
    }
    kernel<<<grid_blocks, block_threads, dyn_bytes, q4g_cuda_stream>>>(args);
    const cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess)
        std::fprintf(stderr, "q4g launch failed: %s (grid %u, threads %u, dynamic shared %zu, args %zu bytes)\n",
                     cudaGetErrorString(launch_error), grid_blocks, block_threads, dyn_bytes, sizeof(Args));
    return launch_error == cudaSuccess;
}

#define Q4G_LAUNCH_DYN(kernel, grid_blocks, block_threads, dyn_bytes, args)                                  \
    q4g_cuda_launch_dyn(kernel, grid_blocks, block_threads, dyn_bytes, args)

#elif defined(Q4G_EMU)

#include "emu/q4g_emu.h"

#endif
