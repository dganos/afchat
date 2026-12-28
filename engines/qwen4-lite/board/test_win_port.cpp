// test_win_port.cpp: lightweight verification harness for q4gpu.dll (Win32) / libq4gpu.so (Linux).
// Tests:
//   1. Synthetic Q4 container creation + q4::File::open + CRC-32 verify().
//   2. Positioned read_at() via ReadFile(OVERLAPPED)/pread across 4 concurrent threads (RowSource pread-only).
//   3. File mapping via CreateFileMappingW/MapViewOfFile (or POSIX mmap) via RowSource mmap.
//   4. host_mem_available_bytes() sanity.
//   5. Dynamic loading of q4gpu.dll / libq4gpu.so and symbol lookup of all 33 C API functions + safe null-arg check.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#  include <unistd.h>
#endif

#include <cuda_runtime.h>

#include "q4.h"
#include "q4_file.h"
#include "q4_rowtable.h"

namespace {

template <typename T>
void push_val(std::vector<uint8_t> &buf, T v) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

bool write_synthetic_q4t(const std::string &path, int rows, int cols, uint32_t &out_crc) {
    const uint64_t row_bytes = 4 + ((static_cast<uint64_t>(cols) + 3) / 4) * 4;
    std::vector<uint8_t> data(static_cast<size_t>(rows) * static_cast<size_t>(row_bytes), 0);
    for (int r = 0; r < rows; ++r) {
        uint8_t *dst = data.data() + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
        const float scale = 0.5f * static_cast<float>(r + 1);
        std::memcpy(dst, &scale, 4);
        int8_t *q = reinterpret_cast<int8_t *>(dst + 4);
        for (int c = 0; c < cols; ++c) {
            q[c] = static_cast<int8_t>(((r * 7 + c * 3) % 21) - 10);
        }
    }
    out_crc = q4::crc32_update(0, data.data(), data.size());

    const std::string tname = "embed_tokens.weight";
    std::vector<uint8_t> tbl;
    push_val<uint16_t>(tbl, static_cast<uint16_t>(tname.size()));
    tbl.insert(tbl.end(), tname.begin(), tname.end());
    push_val<uint8_t>(tbl, q4::ENC_I8ROW);
    push_val<uint8_t>(tbl, 2);
    push_val<uint16_t>(tbl, 0);
    push_val<uint32_t>(tbl, out_crc);
    push_val<uint64_t>(tbl, static_cast<uint64_t>(rows));
    push_val<uint64_t>(tbl, static_cast<uint64_t>(cols));
    const uint64_t data_offset = 4096;
    push_val<uint64_t>(tbl, data_offset);
    push_val<uint64_t>(tbl, static_cast<uint64_t>(data.size()));
    push_val<uint64_t>(tbl, row_bytes);
    push_val<uint64_t>(tbl, 0);
    push_val<uint64_t>(tbl, 0);
    push_val<uint64_t>(tbl, 0);

    const uint64_t kv_offset = 128;
    const uint64_t table_offset = 128;
    const uint64_t table_bytes = static_cast<uint64_t>(tbl.size());
    const uint64_t file_bytes = data_offset + static_cast<uint64_t>(data.size());

    std::vector<uint8_t> head(128, 0);
    const char magic[8] = {'Q', '4', 'E', 'N', 'G', 'I', 'N', 'E'};
    std::memcpy(head.data(), magic, 8);
    auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(head.data() + off, &v, 4); };
    auto put_u64 = [&](size_t off, uint64_t v) { std::memcpy(head.data() + off, &v, 8); };
    put_u32(8, 1);
    put_u32(12, q4::KIND_TABLES);
    put_u64(16, 0x1122334455667788ull);
    put_u64(24, kv_offset);
    put_u64(32, 0);
    put_u32(40, 0);
    put_u32(44, 1);
    put_u64(48, table_offset);
    put_u64(56, table_bytes);
    put_u64(64, data_offset);
    put_u64(72, file_bytes);

    std::vector<uint8_t> file(static_cast<size_t>(file_bytes), 0);
    std::memcpy(file.data(), head.data(), head.size());
    std::memcpy(file.data() + table_offset, tbl.data(), tbl.size());
    std::memcpy(file.data() + data_offset, data.data(), data.size());

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char *>(file.data()), static_cast<std::streamsize>(file.size()));
    return static_cast<bool>(out);
}

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);        \
            return 1;                                                              \
        }                                                                          \
    } while (0)

}  // namespace

int main(int argc, char **argv) {
    const std::string dll_path = argc > 1 ? argv[1] :
#if defined(_WIN32)
        "q4gpu.dll";
#else
        "libq4gpu.so";
#endif

    // 1. Host RAM check
    const int64_t avail = q4::host_mem_available_bytes();
    std::printf("host_mem_available_bytes = %lld (%.2f GiB)\n",
                static_cast<long long>(avail), static_cast<double>(avail) / 1073741824.0);
    CHECK(avail > 0, "host_mem_available_bytes should be positive");

    // 2. Synthetic .q4t file creation + File::open + CRC verify
    const int kRows = 64;
    const int kCols = 16;
    const std::string tmp_path = "test_win_port_fixture.q4t";
    uint32_t expected_crc = 0;
    CHECK(write_synthetic_q4t(tmp_path, kRows, kCols, expected_crc), "write synthetic q4t");

    std::string err;
    std::unique_ptr<q4::File> f = q4::File::open(tmp_path, q4::KIND_TABLES, false, err);
    CHECK(f != nullptr, ("File::open failed: " + err).c_str());
    CHECK(f->verify(err), ("File::verify failed: " + err).c_str());
    const q4::TensorEntry *e = f->find("embed_tokens.weight");
    CHECK(e != nullptr, "find embed_tokens.weight");

    // 3. Concurrent positioned reads (ReadFile OVERLAPPED on Win32 / pread on POSIX)
    q4::RowIoStats io_stats;
    std::unique_ptr<q4::RowSource> pread_src = q4::make_pread_only_source(*f, *e, &io_stats, err);
    CHECK(pread_src != nullptr, ("make_pread_only_source failed: " + err).c_str());
    std::vector<std::thread> workers;
    int bad_threads = 0;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            std::string terr;
            const int64_t r[2] = {t * 7 + 1, t * 7 + 5};
            std::vector<float> out(2 * kCols, 0.0f);
            if (!pread_src->read_rows(r, 2, out.data(), terr)) {
                ++bad_threads;
                return;
            }
            for (int i = 0; i < 2; ++i) {
                const float scale = 0.5f * static_cast<float>(r[i] + 1);
                for (int c = 0; c < kCols; ++c) {
                    const float want = static_cast<float>(((r[i] * 7 + c * 3) % 21) - 10) * scale;
                    if (std::fabs(out[i * kCols + c] - want) > 1e-6f) {
                        ++bad_threads;
                        return;
                    }
                }
            }
        });
    }
    for (auto &th : workers) th.join();
    CHECK(bad_threads == 0, "concurrent positioned RowSource reads failed");

    // 4. Memory-mapped RowSource (CreateFileMappingW + MapViewOfFile on Win32)
    std::unique_ptr<q4::RowSource> mmap_src = q4::make_mmap_source(*f, *e, &io_stats, err, true);
    CHECK(mmap_src != nullptr, ("make_mmap_source failed: " + err).c_str());
    CHECK(mmap_src->is_mmap(), "mmap_src->is_mmap() should be true");
    {
        const int64_t r[2] = {0, 63};
        std::vector<float> out(2 * kCols, 0.0f);
        CHECK(mmap_src->read_rows(r, 2, out.data(), err), ("mmap read_rows failed: " + err).c_str());
        const float want = static_cast<float>(((63 * 7 + 5 * 3) % 21) - 10) * (0.5f * 64.0f);
        CHECK(std::fabs(out[kCols + 5] - want) < 1e-6f, "mmap decoded value mismatch");
    }
    f.reset();
    std::remove(tmp_path.c_str());

    // 5. Dynamic load of q4gpu.dll / libq4gpu.so and verify all 33 C-API exports
    static const char *const kSymbols[] = {
        "q4_last_error", "q4_files_verify", "q4_model_load", "q4_model_free",
        "q4_model_describe", "q4_model_n_vocab", "q4_model_state_bytes",
        "q4_seq_new", "q4_seq_free", "q4_seq_reset", "q4_seq_n_tokens",
        "q4_seq_set_max_block", "q4_eval", "q4_peek", "q4_commit",
        "q4_seq_state_bytes", "q4_seq_state_save", "q4_seq_state_load",
        "q4gpu_model_load", "q4gpu_model_swaps", "q4gpu_last_call", "q4gpu_call_logits",
        "q4gpu_eval_more", "q4gpu_set_prompt_block", "q4gpu_draft_setup", "q4gpu_draft_script",
        "q4gpu_draft", "q4gpu_draft_stats", "q4gpu_draft_window",
        "q4gpu_snap_sizes", "q4gpu_snap_save", "q4gpu_snap_load",
        "q4gpu_snap_buf_alloc", "q4gpu_snap_buf_free",
    };

#if defined(_WIN32)
    HMODULE lib = ::LoadLibraryA(dll_path.c_str());
    CHECK(lib != nullptr, ("LoadLibraryA failed for " + dll_path).c_str());
    for (const char *sym : kSymbols) {
        FARPROC p = ::GetProcAddress(lib, sym);
        CHECK(p != nullptr, (std::string("missing exported symbol: ") + sym).c_str());
    }
    using LoadFn = q4_model *(*)(const char *, const char *, int32_t, int32_t, int32_t, int32_t);
    using ErrFn = const char *(*)();
    auto load_fn = reinterpret_cast<LoadFn>(::GetProcAddress(lib, "q4gpu_model_load"));
    auto err_fn = reinterpret_cast<ErrFn>(::GetProcAddress(lib, "q4_last_error"));
    CHECK(load_fn(nullptr, nullptr, 0, 1024, 0, 0) == nullptr, "null path should fail cleanly");
    CHECK(err_fn() != nullptr && std::strlen(err_fn()) > 0, "q4_last_error should be populated");
    ::FreeLibrary(lib);
#else
    void *lib = ::dlopen(dll_path.c_str(), RTLD_NOW);
    CHECK(lib != nullptr, ("dlopen failed: " + std::string(::dlerror() ? ::dlerror() : "")).c_str());
    for (const char *sym : kSymbols) {
        void *p = ::dlsym(lib, sym);
        CHECK(p != nullptr, (std::string("missing exported symbol: ") + sym).c_str());
    }
    using LoadFn = q4_model *(*)(const char *, const char *, int32_t, int32_t, int32_t, int32_t);
    using ErrFn = const char *(*)();
    auto load_fn = reinterpret_cast<LoadFn>(::dlsym(lib, "q4gpu_model_load"));
    auto err_fn = reinterpret_cast<ErrFn>(::dlsym(lib, "q4_last_error"));
    CHECK(load_fn(nullptr, nullptr, 0, 1024, 0, 0) == nullptr, "null path should fail cleanly");
    CHECK(err_fn() != nullptr && std::strlen(err_fn()) > 0, "q4_last_error should be populated");
    ::dlclose(lib);
#endif

    // 6. Optional CUDA runtime device check
    int dev_count = 0;
    cudaError_t cerr = ::cudaGetDeviceCount(&dev_count);
    std::printf("cudaGetDeviceCount: rc=%d (%s), count=%d\n",
                static_cast<int>(cerr), ::cudaGetErrorString(cerr), dev_count);

    std::printf("PASS: test_win_port (all %zu C-API symbols, Win32/POSIX pread+mmap+CRC verified)\n",
                sizeof(kSymbols) / sizeof(kSymbols[0]));
    return 0;
}
