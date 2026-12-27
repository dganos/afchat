// q4g_rt_cuda.cu: the host part of q4g_rt.h on the device: device memory, the stream of the launches, graphs and
// time marks.
// Only nvcc compiles this file; the emulator has its own definitions in emu/q4g_emu.cpp.
#include "q4g_rt.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#if !defined(__CUDACC__)
#error "q4g_rt_cuda.cu is for nvcc"
#endif

cudaStream_t q4g_cuda_stream = nullptr;

namespace {
// Q4G_MEM_PROBE=1: every allocation of 16 MB or more goes to stderr with the running totals (device, pinned).
size_t g_dev_total = 0, g_host_total = 0;
void mem_probe(const char *kind, size_t bytes) {
    static const bool on = std::getenv("Q4G_MEM_PROBE") != nullptr;
    if (on && bytes >= (16u << 20))
        std::fprintf(stderr, "mem_probe %s %.1f MB; totals: device %.1f MB, pinned %.1f MB\n", kind, bytes / 1048576.0,
                     g_dev_total / 1048576.0, g_host_total / 1048576.0);
}
}  // namespace

void *q4g_dev_alloc(size_t bytes) {
    void *p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    g_dev_total += bytes;
    mem_probe("device", bytes);
    return p;
}

void q4g_dev_free(void *p) { cudaFree(p); }

namespace {
unsigned long long g_sync_epoch = 0;   // q4g_sync_epoch
}

bool q4g_dev_upload(void *dev, const void *host, size_t bytes) {
    const bool ok = cudaStreamSynchronize(q4g_cuda_stream) == cudaSuccess;
    if (ok) ++g_sync_epoch;
    return ok && cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool q4g_dev_download(void *host, const void *dev, size_t bytes) {
    const bool ok = cudaStreamSynchronize(q4g_cuda_stream) == cudaSuccess;
    if (ok) ++g_sync_epoch;
    return ok && cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool q4g_dev_copy(void *to, const void *from, size_t bytes) {
    return cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, q4g_cuda_stream) == cudaSuccess;
}

bool q4g_dev_zero(void *dev, size_t bytes) {
    if (bytes == 0) return true;
    const bool ok = cudaStreamSynchronize(q4g_cuda_stream) == cudaSuccess;
    if (ok) ++g_sync_epoch;
    return ok && cudaMemset(dev, 0, bytes) == cudaSuccess;
}

// ---- copies in the order of the launches, one wait ---------------------------------------------------------

void *q4g_host_alloc(size_t bytes) {
    void *p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    g_host_total += bytes;
    mem_probe("pinned", bytes);
    return p;
}

void q4g_host_free(void *p) {
    if (p != nullptr) cudaFreeHost(p);
}

bool q4g_copy_to_dev_async(void *dev, const void *pinned, size_t bytes) {
    return cudaMemcpyAsync(dev, pinned, bytes, cudaMemcpyHostToDevice, q4g_cuda_stream) == cudaSuccess;
}

bool q4g_copy_to_host_async(void *pinned, const void *dev, size_t bytes) {
    return cudaMemcpyAsync(pinned, dev, bytes, cudaMemcpyDeviceToHost, q4g_cuda_stream) == cudaSuccess;
}

bool q4g_stream_wait() {
    if (cudaStreamSynchronize(q4g_cuda_stream) != cudaSuccess) return false;
    ++g_sync_epoch;
    return true;
}

unsigned long long q4g_sync_epoch() { return g_sync_epoch; }

bool q4g_set_wait_mode(int mode) {
    unsigned int flags = cudaDeviceScheduleAuto;
    switch (mode) {
        case 0: flags = cudaDeviceScheduleAuto; break;
        case 1: flags = cudaDeviceScheduleSpin; break;
        case 2: flags = cudaDeviceScheduleYield; break;
        case 3: flags = cudaDeviceScheduleBlockingSync; break;
        default: return false;
    }
    if (cudaSetDeviceFlags(flags) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

// ---- cached device attributes (MIG slice / GPU auto-tuner) ------------------------------------------------

const q4g_device_props &q4g_device_info() {
    static const q4g_device_props info = [] {
        q4g_device_props p = {16, 8, 7, 4u * 1024u * 1024u, 163u * 1024u};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
        }
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) p.sm_count = v;
        else (void)cudaGetLastError();
        if (cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && v > 0) p.cc_major = v;
        else (void)cudaGetLastError();
        if (cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && v >= 0) p.cc_minor = v;
        else (void)cudaGetLastError();
        if (cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev) == cudaSuccess && v > 0) p.l2_bytes = static_cast<size_t>(v);
        else (void)cudaGetLastError();
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && v > 0)
            p.max_smem_per_block = static_cast<size_t>(v);
        else (void)cudaGetLastError();
        if (const char *e = std::getenv("Q4G_SM_COUNT")) {
            const int ov = std::atoi(e);
            if (ov > 0 && ov <= 1024) p.sm_count = ov;
        }
        return p;
    }();
    return info;
}

// ---- graphs ------------------------------------------------------------------------------------------------

struct q4g_graph {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
};

bool q4g_graph_begin() {
    if (q4g_cuda_stream == nullptr && cudaStreamCreate(&q4g_cuda_stream) != cudaSuccess) {
        q4g_cuda_stream = nullptr;
        return false;
    }
    return cudaStreamBeginCapture(q4g_cuda_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
}

q4g_graph *q4g_graph_end() {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(q4g_cuda_stream, &graph) != cudaSuccess || graph == nullptr) {
        cudaGetLastError();
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        cudaGetLastError();
        return nullptr;
    }
    return new q4g_graph{graph, exec};
}

bool q4g_graph_run(q4g_graph *g) { return g != nullptr && cudaGraphLaunch(g->exec, q4g_cuda_stream) == cudaSuccess; }

void q4g_graph_free(q4g_graph *g) {
    if (g == nullptr) return;
    cudaGraphExecDestroy(g->exec);
    cudaGraphDestroy(g->graph);
    delete g;
}

// ---- the second stream ------------------------------------------------------------------------------------

namespace {
cudaStream_t g_main = nullptr, g_side = nullptr;
cudaEvent_t g_fork = nullptr, g_join = nullptr;
bool g_on_side = false;
}  // namespace

bool q4g_side_fork() {
    if (g_on_side) return false;
    if (g_side == nullptr) {
        if (cudaStreamCreateWithFlags(&g_side, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_join, cudaEventDisableTiming) != cudaSuccess)
            return false;
    }
    if (cudaEventRecord(g_fork, q4g_cuda_stream) != cudaSuccess || cudaStreamWaitEvent(g_side, g_fork, 0) != cudaSuccess) return false;
    g_main = q4g_cuda_stream;
    q4g_cuda_stream = g_side;
    g_on_side = true;
    return true;
}

bool q4g_side_back() {
    if (!g_on_side) return false;
    q4g_cuda_stream = g_main;
    g_on_side = false;
    return cudaEventRecord(g_join, g_side) == cudaSuccess;
}

bool q4g_side_join() { return g_join != nullptr && cudaStreamWaitEvent(q4g_cuda_stream, g_join, 0) == cudaSuccess; }

// ---- time marks --------------------------------------------------------------------------------------------

struct q4g_marks {
    std::vector<cudaEvent_t> events;
};

q4g_marks *q4g_marks_new(int count) {
    if (count < 2) return nullptr;
    q4g_marks *marks = new q4g_marks;
    for (int i = 0; i < count; ++i) {
        cudaEvent_t event = nullptr;
        if (cudaEventCreate(&event) != cudaSuccess) {
            q4g_marks_free(marks);
            return nullptr;
        }
        marks->events.push_back(event);
    }
    return marks;
}

bool q4g_marks_set(q4g_marks *marks, int i) {
    if (marks == nullptr || i < 0 || static_cast<size_t>(i) >= marks->events.size()) return false;
    return cudaEventRecord(marks->events[static_cast<size_t>(i)], q4g_cuda_stream) == cudaSuccess;
}

bool q4g_marks_read(q4g_marks *marks, float *ms) {
    if (marks == nullptr || cudaEventSynchronize(marks->events.back()) != cudaSuccess) return false;
    for (size_t i = 0; i + 1 < marks->events.size(); ++i)
        if (cudaEventElapsedTime(&ms[i], marks->events[i], marks->events[i + 1]) != cudaSuccess) return false;
    return true;
}

void q4g_marks_free(q4g_marks *marks) {
    if (marks == nullptr) return;
    for (cudaEvent_t event : marks->events) cudaEventDestroy(event);
    delete marks;
}
