// emu/q4g_emu.cpp: the fibers, the scheduler and the collective operations of the emulator (see q4g_emu.h).
#include "../q4g_rt.h"

#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#include <sanitizer/common_interface_defs.h>
#endif

q4g_emu_index threadIdx, blockIdx, blockDim, gridDim;

namespace q4g_emu {
namespace {

const size_t kStackBytes = 64 * 1024;        // per fiber; a multiple of every usual page size
const size_t kSharedLimit = 48 * 1024;       // static shared memory of one block on the device
const size_t kBlockSharedLimit = 163 * 1024; // static and dynamic shared memory of one block of the Orin
const unsigned int kMaxBlockThreads = 1024;

enum State { READY, WAIT_WARP, WAIT_BLOCK, DONE };
enum Op { OP_MMA_S4, OP_MMA_S8, OP_SHUFFLE, OP_SYNC };

// A stack that execution can switch to: a fiber, or the stack of the thread that called the launch.
struct Context {
    ucontext_t uc;
    const void *stack_bottom = nullptr;   // the address sanitizer wants to know the stack it switches to
    size_t stack_size = 0;
    void *fake_stack = nullptr;
};

struct Fiber {
    Context ctx;
    State state = DONE;
    // The collective operation that the fiber waits at.
    Op op = OP_SYNC;
    Site site;
    int *d = nullptr;                // mma: the lane's registers
    const uint32_t *a = nullptr;
    const uint32_t *b = nullptr;
    ShuffleMode mode = SHUFFLE_IDX;  // shuffle: `value` goes in and the received value comes back in it
    uint32_t value = 0, arg = 0;
};

struct SharedArray {
    const void *tag;
    void *mem;
    size_t bytes;
};

struct Emulator {
    Schedule schedule;
    bool running = false;
    const char *kernel_name = "";
    void (*entry)(void *) = nullptr;
    void *call = nullptr;
    unsigned int n_threads = 0;
    std::vector<Fiber> fibers;           // index = threadIdx.x
    std::vector<unsigned int> order;     // the thread indices in the order of a pass
    unsigned int pos = 0;                // position in `order` of the fiber that runs
    unsigned int pass_warp = 0;          // Schedule::warp_ahead: the warp whose fibers run in this pass
    Context scheduler;
    bool left_scheduler = false;         // the last switch started in the scheduler
    char *stacks = nullptr;              // n_stacks slots of one guard page and kStackBytes
    size_t n_stacks = 0, page = 0;
    std::vector<SharedArray> shared;
    size_t shared_bytes = 0;
    void *dyn = nullptr;                 // the dynamic shared memory of a block (Q4G_LAUNCH_DYN)
    size_t dyn_bytes = 0;
};
Emulator g;

[[noreturn]] void fatal(const std::string &text) {
    std::fprintf(stderr, "q4g_emu: %s\n", text.c_str());
    std::fflush(stderr);
    std::abort();
}

const char *op_name(const Fiber &f) {
    switch (f.op) {
        case OP_MMA_S4: return "q4g_mma_s4_k64";
        case OP_MMA_S8: return "q4g_mma_s8_k32";
        case OP_SHUFFLE:
            return f.mode == SHUFFLE_IDX ? "__shfl_sync" : f.mode == SHUFFLE_XOR ? "__shfl_xor_sync" : "__shfl_down_sync";
        case OP_SYNC: return "__syncthreads";
    }
    return "?";
}

std::string where(const Fiber &f) {
    if (f.state == DONE) return "returned";
    return std::string(op_name(f)) + " at " + f.site.file + ":" + std::to_string(f.site.line);
}

bool same_operation(const Fiber &x, const Fiber &y) {
    return x.op == y.op && (x.op != OP_SHUFFLE || x.mode == y.mode) && x.site.line == y.site.line &&
           std::strcmp(x.site.file, y.site.file) == 0;
}

// "what: 0-15, 20" for every distinct place of the fibers first..first+count-1; indices are printed from 0.
std::string places(unsigned int first, unsigned int count, const char *what) {
    std::vector<std::string> text(count);
    for (unsigned int i = 0; i < count; ++i) text[i] = where(g.fibers[first + i]);
    std::string out;
    std::vector<bool> printed(count, false);
    for (unsigned int i = 0; i < count; ++i) {
        if (printed[i]) continue;
        out += std::string("\n  ") + what + " ";
        bool first_range = true;
        for (unsigned int j = i; j < count; ++j) {
            if (printed[j] || text[j] != text[i]) continue;
            unsigned int end = j;
            while (end + 1 < count && text[end + 1] == text[i]) ++end;
            for (unsigned int k = j; k <= end; ++k) printed[k] = true;
            out += (first_range ? "" : ", ") + std::to_string(j) + (end > j ? "-" + std::to_string(end) : "");
            first_range = false;
            j = end;
        }
        out += ": " + text[i];
    }
    return out;
}

std::string block_name() {
    return std::string("kernel ") + g.kernel_name + ", block " + std::to_string(blockIdx.x);
}

// ---- stacks and switches -----------------------------------------------------------------------------------

char *stack_of(unsigned int thread) { return g.stacks + thread * (g.page + kStackBytes) + g.page; }

void reserve_stacks(size_t count) {
    if (count <= g.n_stacks) return;
    if (g.stacks != nullptr) munmap(g.stacks, g.n_stacks * (g.page + kStackBytes));
    g.page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void *mem = mmap(nullptr, count * (g.page + kStackBytes), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (mem == MAP_FAILED) fatal("no memory for the fiber stacks");
    g.stacks = static_cast<char *>(mem);
    g.n_stacks = count;
    for (size_t i = 0; i < count; ++i)   // a stack overflow hits the guard page below the stack
        mprotect(g.stacks + i * (g.page + kStackBytes), g.page, PROT_NONE);
}

// Leaves the context `from` and continues `to`. Returns when something switches back to `from`.
// `from_ends`: `from` is a fiber that has returned from its kernel and is never continued.
void switch_context(Context &from, Context &to, bool from_ends) {
    g.left_scheduler = &from == &g.scheduler;
#if defined(__SANITIZE_ADDRESS__)
    __sanitizer_start_switch_fiber(from_ends ? nullptr : &from.fake_stack, to.stack_bottom, to.stack_size);
#else
    (void)from_ends;
#endif
    swapcontext(&from.uc, &to.uc);
#if defined(__SANITIZE_ADDRESS__)
    __sanitizer_finish_switch_fiber(from.fake_stack, nullptr, nullptr);
#endif
}

// True when the fiber of `thread` can run in the pass that is under way.
bool runs_in_pass(unsigned int thread) {
    return g.fibers[thread].state == READY && (!g.schedule.warp_ahead || thread / 32 == g.pass_warp);
}

// The running fiber stops (it waits or has returned): the next ready fiber of the pass continues, or the
// scheduler when the pass is over.
void leave(bool finished) {
    Fiber &self = g.fibers[threadIdx.x];
    Context *to = &g.scheduler;
    for (unsigned int next = g.pos + 1; next < g.n_threads; ++next) {
        const unsigned int thread = g.order[next];
        if (runs_in_pass(thread)) {
            g.pos = next;
            threadIdx.x = thread;
            to = &g.fibers[thread].ctx;
            break;
        }
    }
    switch_context(self.ctx, *to, finished);
}

void fiber_main() {
#if defined(__SANITIZE_ADDRESS__)
    const void *bottom = nullptr;
    size_t size = 0;
    __sanitizer_finish_switch_fiber(nullptr, &bottom, &size);
    if (g.left_scheduler) {   // the stack of the launching thread, for the switches back to it
        g.scheduler.stack_bottom = bottom;
        g.scheduler.stack_size = size;
    }
#endif
    g.entry(g.call);
    g.fibers[threadIdx.x].state = DONE;
    leave(true);
    std::abort();   // a fiber that has returned is never continued
}

void start_fiber(unsigned int thread) {
    Fiber &f = g.fibers[thread];
    f.state = READY;
    f.ctx.stack_bottom = stack_of(thread);
    f.ctx.stack_size = kStackBytes;
    f.ctx.fake_stack = nullptr;
#if defined(__SANITIZE_ADDRESS__)
    __asan_unpoison_memory_region(stack_of(thread), kStackBytes);   // marks left by the stack's last fiber
#endif
    getcontext(&f.ctx.uc);
    f.ctx.uc.uc_stack.ss_sp = stack_of(thread);
    f.ctx.uc.uc_stack.ss_size = kStackBytes;
    f.ctx.uc.uc_link = nullptr;
    makecontext(&f.ctx.uc, fiber_main, 0);
}

// ---- collective operations ---------------------------------------------------------------------------------

// Element e of a register: a two's complement number of `bits` bits at bit position bits * e.
inline int element(uint32_t reg, int e, int bits) {
    const int v = static_cast<int>((reg >> (bits * e)) & ((1u << bits) - 1u));
    return v >= (1 << (bits - 1)) ? v - (1 << bits) : v;
}

// D = A * B + D for one warp, from the registers of its 32 lanes. bits = 4: A is 16 x 64, B is 64 x 8 (PTX shape
// m16n8k64); bits = 8: A is 16 x 32, B is 32 x 8 (m16n8k32). A register holds n = 32 / bits elements, K = 8 n.
// With gid = lane >> 2 and t = lane & 3 (PTX reference, "Matrix Fragments for mma.m16n8k64 / mma.m16n8k32"):
//   a[r], element e:  A[gid + 8 (r & 1)][(K / 2) (r >> 1) + n t + e]
//   b[r], element e:  B[(K / 2) r + n t + e][gid]
//   d[i]:             D[gid + 8 (i >> 1)][2 t + (i & 1)]
// The 32-bit accumulators wrap on overflow (the operation is used without .satfinite).
void run_mma(Fiber *lanes, int bits) {
    const int n = 32 / bits, K = 8 * n;
    int8_t A[16][64];
    int8_t Bt[8][64];   // Bt[column][row]
    for (int lane = 0; lane < 32; ++lane) {
        const int gid = lane >> 2, t = lane & 3;
        for (int r = 0; r < 4; ++r)
            for (int e = 0; e < n; ++e)
                A[gid + 8 * (r & 1)][(K / 2) * (r >> 1) + n * t + e] =
                    static_cast<int8_t>(element(lanes[lane].a[r], e, bits));
        for (int r = 0; r < 2; ++r)
            for (int e = 0; e < n; ++e)
                Bt[gid][(K / 2) * r + n * t + e] = static_cast<int8_t>(element(lanes[lane].b[r], e, bits));
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int gid = lane >> 2, t = lane & 3;
        for (int i = 0; i < 4; ++i) {
            const int8_t *row = A[gid + 8 * (i >> 1)];
            const int8_t *col = Bt[2 * t + (i & 1)];
            int32_t dot = 0;   // at most 64 products of magnitude <= 2^14: no overflow here
            for (int k = 0; k < K; ++k) dot += row[k] * col[k];
            lanes[lane].d[i] = static_cast<int>(static_cast<uint32_t>(lanes[lane].d[i]) + static_cast<uint32_t>(dot));
        }
    }
}

// PTX shfl.sync with segment mask 0 and clamp 31: only the low five bits of `arg` count.
void run_shuffle(Fiber *lanes) {
    uint32_t in[32];
    for (int lane = 0; lane < 32; ++lane) in[lane] = lanes[lane].value;
    for (int lane = 0; lane < 32; ++lane) {
        const int b = static_cast<int>(lanes[lane].arg & 31u);
        int j = lane;
        switch (lanes[lane].mode) {
            case SHUFFLE_IDX: j = b; break;
            case SHUFFLE_XOR: j = lane ^ b; break;
            case SHUFFLE_DOWN: j = lane + b <= 31 ? lane + b : lane; break;
        }
        lanes[lane].value = in[j];
    }
}

// Called after a pass. Carries out the pending warp-level operations, or lets the block pass a __syncthreads
// that all its threads wait at, and returns true; returns false when every thread of the block has returned.
bool resolve() {
    bool warp_operation = false;
    for (unsigned int w = 0; w < g.n_threads / 32; ++w) {
        Fiber *lanes = &g.fibers[32 * w];
        int at_warp_operation = 0;
        const Fiber *one = nullptr;
        for (int lane = 0; lane < 32; ++lane)
            if (lanes[lane].state == WAIT_WARP) {
                ++at_warp_operation;
                one = &lanes[lane];
            }
        if (at_warp_operation == 0) continue;
        bool agree = at_warp_operation == 32;
        for (int lane = 0; agree && lane < 32; ++lane) agree = same_operation(lanes[lane], *one);
        if (!agree)
            fatal(block_name() + ", warp " + std::to_string(w) +
                  ": the lanes are not at the same collective operation" + places(32 * w, 32, "lanes"));
        switch (one->op) {
            case OP_MMA_S4: run_mma(lanes, 4); break;
            case OP_MMA_S8: run_mma(lanes, 8); break;
            case OP_SHUFFLE: run_shuffle(lanes); break;
            case OP_SYNC: break;
        }
        for (int lane = 0; lane < 32; ++lane) lanes[lane].state = READY;
        warp_operation = true;
    }
    if (warp_operation) return true;
    for (const Fiber &f : g.fibers)
        if (f.state == READY) return true;   // Schedule::warp_ahead: the pass of another warp comes first

    // Every thread has returned or waits at __syncthreads.
    unsigned int at_barrier = 0;
    const Fiber *one = nullptr;
    for (const Fiber &f : g.fibers)
        if (f.state == WAIT_BLOCK) {
            ++at_barrier;
            one = &f;
        }
    if (at_barrier == 0) return false;
    bool agree = at_barrier == g.n_threads;
    for (unsigned int i = 0; agree && i < g.n_threads; ++i) agree = same_operation(g.fibers[i], *one);
    if (!agree)
        fatal(block_name() + ": the threads are not at the same __syncthreads" + places(0, g.n_threads, "threads"));
    for (Fiber &f : g.fibers) f.state = READY;
    return true;
}

void run_block(unsigned int block) {
    blockIdx.x = block;
    for (const SharedArray &s : g.shared) std::memset(s.mem, 0xff, s.bytes);
    if (g.dyn != nullptr) std::memset(g.dyn, 0xff, g.dyn_bytes);
    for (unsigned int i = 0; i < g.n_threads; ++i) start_fiber(i);
    do {
        // One pass: every ready fiber (with Schedule::warp_ahead: of the warp of the first one) runs, in the
        // order of the schedule, until it waits or returns.
        for (unsigned int first = 0; first < g.n_threads; ++first) {
            const unsigned int thread = g.order[first];
            if (g.fibers[thread].state == READY) {
                g.pass_warp = thread / 32;
                g.pos = first;
                threadIdx.x = thread;
                switch_context(g.scheduler, g.fibers[thread].ctx, false);
                break;
            }
        }
    } while (resolve());
}

// The fiber that runs waits at a collective operation.
Fiber &waiting_fiber(Op op, Site site, const char *name) {
    if (!g.running) fatal(std::string(name) + " outside a kernel");
    Fiber &f = g.fibers[threadIdx.x];
    f.op = op;
    f.site = site;
    f.state = op == OP_SYNC ? WAIT_BLOCK : WAIT_WARP;
    return f;
}

void mma(Op op, const char *name, int *d, const uint32_t *a, const uint32_t *b, Site site) {
    Fiber &f = waiting_fiber(op, site, name);
    f.d = d;
    f.a = a;
    f.b = b;
    leave(false);
}

}  // namespace

void mma_s4_k64(int *d, const uint32_t *a, const uint32_t *b, Site site) {
    mma(OP_MMA_S4, "q4g_mma_s4_k64", d, a, b, site);
}

void mma_s8_k32(int *d, const uint32_t *a, const uint32_t *b, Site site) {
    mma(OP_MMA_S8, "q4g_mma_s8_k32", d, a, b, site);
}

uint32_t shuffle(ShuffleMode mode, unsigned int mask, uint32_t value, uint32_t arg, Site site) {
    Fiber &f = waiting_fiber(OP_SHUFFLE, site, "a shuffle");
    f.mode = mode;
    if (mask != 0xffffffffu)
        fatal(block_name() + ", thread " + std::to_string(threadIdx.x) + ": " + where(f) +
              ": only the mask 0xffffffff is emulated");
    f.value = value;
    f.arg = arg;
    leave(false);
    return f.value;
}

void sync_threads(Site site) {
    waiting_fiber(OP_SYNC, site, "__syncthreads");
    leave(false);
}

void *shared_array(const void *tag, size_t bytes, size_t align) {
    if (!g.running) fatal("Q4G_SHARED outside a kernel");
    for (const SharedArray &s : g.shared)
        if (s.tag == tag) return s.mem;
    if (g.shared_bytes + bytes > kSharedLimit)
        fatal(block_name() + ": more than 48 KB of Q4G_SHARED arrays in a block");
    if (g.shared_bytes + bytes + g.dyn_bytes > kBlockSharedLimit)
        fatal(block_name() + ": more than 163 KB of static and dynamic shared memory in a block");
    if (align < 16) align = 16;
    void *mem = std::aligned_alloc(align, (bytes + align - 1) / align * align);
    if (mem == nullptr) fatal("no memory for a Q4G_SHARED array");
    std::memset(mem, 0xff, bytes);
    g.shared.push_back({tag, mem, bytes});
    g.shared_bytes += bytes;
    return mem;
}

void *dynamic_shared() {
    if (!g.running) fatal("Q4G_DYN_SHARED outside a kernel");
    return g.dyn;
}

void misaligned_row(uintptr_t row, Site site) {
    fatal(block_name() + ", thread " + std::to_string(threadIdx.x) + ": q4g_ldsm_x4 at " + site.file + ":" +
          std::to_string(site.line) + ": a row address " + std::to_string(row) + " is not a multiple of 16");
}

void stalled_wait(unsigned int value, unsigned int target, Site site) {
    fatal(block_name() + ", thread " + std::to_string(threadIdx.x) + ": q4g_wait_at_least at " + site.file + ":" +
          std::to_string(site.line) + " waits for " + std::to_string(target) + " and finds " + std::to_string(value) +
          ": the block waits for a block that has not run");
}

void set_schedule(const Schedule &schedule) {
    if (g.running) fatal("set_schedule inside a kernel");
    g.schedule = schedule;
}

bool launch_raw(void (*entry)(void *), void *call, const char *kernel_name, unsigned int grid_blocks,
                unsigned int block_threads, size_t dyn_bytes) {
    if (g.running) fatal(std::string("kernel ") + g.kernel_name + " launched kernel " + kernel_name);
    if (grid_blocks == 0 || block_threads == 0 || block_threads % 32 != 0 || block_threads > kMaxBlockThreads ||
        dyn_bytes > Q4G_DYN_SHARED_MAX)
        return false;
    g.dyn_bytes = dyn_bytes;
    g.dyn = nullptr;
    if (dyn_bytes > 0) {
        g.dyn = std::aligned_alloc(16, (dyn_bytes + 15) / 16 * 16);
        if (g.dyn == nullptr) fatal("no memory for the dynamic shared memory of a block");
    }
    g.running = true;
    g.kernel_name = kernel_name;
    g.entry = entry;
    g.call = call;
    g.n_threads = block_threads;
    gridDim.x = grid_blocks;
    blockDim.x = block_threads;
    reserve_stacks(block_threads);
    g.fibers.resize(block_threads);
    g.order.resize(block_threads);
    const unsigned int rotate = g.schedule.rotate % block_threads;
    for (unsigned int i = 0; i < block_threads; ++i)
        g.order[i] = g.schedule.reverse_threads ? (rotate + block_threads - i) % block_threads
                                                : (rotate + i) % block_threads;
    for (unsigned int i = 0; i < grid_blocks; ++i)
        run_block(g.schedule.reverse_blocks ? grid_blocks - 1 - i : i);
    for (const SharedArray &s : g.shared) std::free(s.mem);
    g.shared.clear();
    g.shared_bytes = 0;
    std::free(g.dyn);
    g.dyn = nullptr;
    g.dyn_bytes = 0;
    g.running = false;
    return true;
}

}  // namespace q4g_emu

// ---- device memory (host part of q4g_rt.h): plain aligned heap memory --------------------------------------

void *q4g_dev_alloc(size_t bytes) {
    const size_t align = 64;
    return std::aligned_alloc(align, (bytes + align - 1) / align * align);
}

void q4g_dev_free(void *p) { std::free(p); }

namespace {
unsigned long long g_sync_epoch = 0;   // q4g_sync_epoch
}

bool q4g_dev_upload(void *dev, const void *host, size_t bytes) {
    ++g_sync_epoch;
    std::memcpy(dev, host, bytes);
    return true;
}

bool q4g_dev_download(void *host, const void *dev, size_t bytes) {
    ++g_sync_epoch;
    std::memcpy(host, dev, bytes);
    return true;
}

bool q4g_dev_copy(void *to, const void *from, size_t bytes) {
    std::memmove(to, from, bytes);
    return true;
}

bool q4g_dev_zero(void *dev, size_t bytes) {
    ++g_sync_epoch;
    if (bytes > 0) std::memset(dev, 0, bytes);
    return true;
}

// ---- copies and waits (host part of q4g_rt.h): launches run at once, so a copy is a memcpy -----------------

void *q4g_host_alloc(size_t bytes) { return q4g_dev_alloc(bytes); }
void q4g_host_free(void *p) { std::free(p); }

bool q4g_copy_to_dev_async(void *dev, const void *pinned, size_t bytes) {
    std::memcpy(dev, pinned, bytes);
    return true;
}

bool q4g_copy_to_host_async(void *pinned, const void *dev, size_t bytes) {
    std::memcpy(pinned, dev, bytes);
    return true;
}

bool q4g_stream_wait() {
    ++g_sync_epoch;
    return true;
}

unsigned long long q4g_sync_epoch() { return g_sync_epoch; }

bool q4g_set_wait_mode(int mode) { return mode >= 0 && mode <= 3; }

// ---- graphs (host part of q4g_rt.h): none on the emulator --------------------------------------------------

// Launches run at once: one stream is all there is.
bool q4g_side_fork() { return true; }
bool q4g_side_back() { return true; }
bool q4g_side_join() { return true; }

bool q4g_graph_begin() { return false; }
q4g_graph *q4g_graph_end() { return nullptr; }
bool q4g_graph_run(q4g_graph *) { return false; }
void q4g_graph_free(q4g_graph *) {}

// ---- time marks (host part of q4g_rt.h): the host clock ----------------------------------------------------

struct q4g_marks {
    std::vector<std::chrono::steady_clock::time_point> at;
};

q4g_marks *q4g_marks_new(int count) { return count < 2 ? nullptr : new q4g_marks{std::vector<std::chrono::steady_clock::time_point>(static_cast<size_t>(count))}; }

bool q4g_marks_set(q4g_marks *marks, int i) {
    if (marks == nullptr || i < 0 || static_cast<size_t>(i) >= marks->at.size()) return false;
    marks->at[static_cast<size_t>(i)] = std::chrono::steady_clock::now();
    return true;
}

bool q4g_marks_read(q4g_marks *marks, float *ms) {
    if (marks == nullptr) return false;
    for (size_t i = 0; i + 1 < marks->at.size(); ++i)
        ms[i] = std::chrono::duration<float, std::milli>(marks->at[i + 1] - marks->at[i]).count();
    return true;
}

void q4g_marks_free(q4g_marks *marks) { delete marks; }
