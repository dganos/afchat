// q4_rowtable.h: access to row tables (token-embedding table, n-gram tables).
//
// The model math asks a RowSource for rows and does not know where they come from. The default source reads
// each row from the row-table file with pread, so the file is never loaded whole. A cache or asynchronous
// reads can be added later as another RowSource without touching the callers.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "q4_file.h"

namespace q4 {

struct RowIoStats {
    std::atomic<uint64_t> reads{0};   // number of read calls on the row-table file
    std::atomic<uint64_t> bytes{0};   // bytes read from the row-table file
};

class RowSource {
public:
    virtual ~RowSource() = default;
    // Decodes rows[0..n) to float32: row i goes to out + i * dim. False (and `err`) on a row index out of
    // range or a read error.
    virtual bool read_rows(const int64_t *rows, int n, float *out, std::string &err) const = 0;
    // Tells the source that these rows will be read soon (a hint: the pread source asks the kernel to start
    // reading their pages, posix_fadvise WILLNEED, without waiting; the mmap source prefetches cache lines
    // with zero syscalls). Rows out of range are ignored.
    virtual void will_need(const int64_t * /* rows */, int /* n */) const {}
    // True when rows are decoded directly from a read-only host-RAM mmap of `.q4t` (zero pread syscalls, 0 B VRAM).
    virtual bool is_mmap() const { return false; }

    int64_t n_rows = 0;
    int dim = 0;
};

// Whether Q4_MMAP_TABLES is active (1: explicit mmap; 0: explicit pread; unset: auto-enabled on x86_64 Linux
// when /proc/meminfo MemAvailable >= 48 GB, never on unified-memory aarch64).
bool mmap_tables_enabled();
// Whether Q4_POPULATE_TABLES=1 is active (madvise MADV_WILLNEED + sequential Host-RAM warmup at 0 B VRAM).
bool populate_tables_enabled();

// Rows are read on demand: via zero-syscall read-only mmap when mmap_tables_enabled() is true, else pread.
std::unique_ptr<RowSource> make_pread_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err);
// Explicit pread-only row source (ignores Q4_MMAP_TABLES; used when Q4_MMAP_TABLES=0 or comparing pread vs mmap).
std::unique_ptr<RowSource> make_pread_only_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err);
// Explicit zero-VRAM, zero-syscall read-only mmap row source over `.q4t`.
std::unique_ptr<RowSource> make_mmap_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err,
                                            bool populate = false);
// The whole table is read into memory once (small models and tests).
std::unique_ptr<RowSource> make_memory_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err);

}  // namespace q4
