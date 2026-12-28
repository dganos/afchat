// q4_rowtable.cpp: row tables of the row-table file (specification: convert/q4format.py, section 4).
#include "q4_rowtable.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#  if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#    include <xmmintrin.h>
#  endif
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

#include "q4_tensor.h"

namespace q4 {

namespace {

struct Layout {
    uint8_t enc = 0;
    uint64_t offset = 0;
    uint64_t row_bytes = 0;
    int64_t n_rows = 0;
    int dim = 0;
};

bool layout_of(const TensorEntry &e, Layout &l, std::string &err) {
    if (e.dims.size() != 2) {
        err = e.name + ": a row table must have 2 dimensions";
        return false;
    }
    l.enc = e.encoding;
    l.offset = e.data_offset;
    l.row_bytes = e.params[0];
    uint64_t need = 0;
    switch (e.encoding) {
    case ENC_F32: need = e.dims[1] * 4; break;
    case ENC_F16: need = e.dims[1] * 2; break;
    case ENC_I8ROW: need = 4 + (e.dims[1] + 3) / 4 * 4; break;
    default:
        err = e.name + ": encoding " + std::string(encoding_name(e.encoding) ? encoding_name(e.encoding) : "?") + " (id " +
              std::to_string(e.encoding) + ") is not a row-table encoding";
        return false;
    }
    // Checked by division, so that the numbers of a damaged table cannot overflow.
    if (e.dims[1] == 0 || e.dims[1] > (uint64_t(1) << 30) || l.row_bytes != need ||
        e.data_bytes % l.row_bytes != 0 || e.data_bytes / l.row_bytes != e.dims[0]) {
        err = e.name + ": the sizes in the tensor table do not fit a row table";
        return false;
    }
    l.n_rows = static_cast<int64_t>(e.dims[0]);
    l.dim = static_cast<int>(e.dims[1]);
    return true;
}

// One row record -> dim floats.
void decode_record(const Layout &l, const uint8_t *rec, float *out) {
    switch (l.enc) {
    case ENC_F32:
        std::memcpy(out, rec, static_cast<size_t>(l.dim) * 4);
        break;
    case ENC_F16:
        decode_f16(rec, static_cast<size_t>(l.dim), out);
        break;
    default: {   // ENC_I8ROW: [float32 scale][dim x int8]
        float scale;
        std::memcpy(&scale, rec, 4);
        const int8_t *q = reinterpret_cast<const int8_t *>(rec + 4);
        for (int c = 0; c < l.dim; ++c) out[c] = static_cast<float>(q[c]) * scale;
    }
    }
}

bool pread_exact(const File &file, uint8_t *buf, size_t n, uint64_t off, RowIoStats *stats) {
    if (!file.read_at(off, buf, n)) return false;
    if (stats) {
        stats->reads.fetch_add(1, std::memory_order_relaxed);
        stats->bytes.fetch_add(n, std::memory_order_relaxed);
    }
    return true;
}

class PreadSource final : public RowSource {
public:
    PreadSource(const File *file, const Layout &l, std::string name, RowIoStats *stats)
        : file_(file), l_(l), name_(std::move(name)), stats_(stats) {
        n_rows = l.n_rows;
        dim = l.dim;
    }
    bool read_rows(const int64_t *rows, int n, float *out, std::string &err) const override {
        if (n < 0 || (n > 0 && (!rows || !out))) {
            err = name_ + ": invalid row read arguments";
            return false;
        }
        thread_local std::vector<uint8_t> rec;
        if (rec.size() < static_cast<size_t>(l_.row_bytes)) rec.resize(static_cast<size_t>(l_.row_bytes));
        for (int i = 0; i < n; ++i) {
            if (rows[i] < 0 || rows[i] >= l_.n_rows) {
                err = name_ + ": row " + std::to_string(rows[i]) + " is out of range";
                return false;
            }
            const uint64_t off = l_.offset + static_cast<uint64_t>(rows[i]) * l_.row_bytes;
            if (!pread_exact(*file_, rec.data(), static_cast<size_t>(l_.row_bytes), off, stats_)) {
                err = name_ + ": cannot read row " + std::to_string(rows[i]);
                return false;
            }
            decode_record(l_, rec.data(), out + static_cast<size_t>(i) * static_cast<size_t>(dim));
        }
        return true;
    }
    void will_need(const int64_t *rows, int n) const override {
#if !defined(_WIN32) && defined(POSIX_FADV_WILLNEED)
        for (int i = 0; i < n; ++i)
            if (rows[i] >= 0 && rows[i] < l_.n_rows)
                (void)::posix_fadvise(file_->fd(), static_cast<off_t>(l_.offset + static_cast<uint64_t>(rows[i]) * l_.row_bytes),
                                      static_cast<off_t>(l_.row_bytes), POSIX_FADV_WILLNEED);
#else
        (void)rows;
        (void)n;
#endif
    }

private:
    const File *file_;
    Layout l_;
    std::string name_;
    RowIoStats *stats_;
};

class MemorySource final : public RowSource {
public:
    MemorySource(const Layout &l, std::string name, std::vector<uint8_t> data)
        : l_(l), name_(std::move(name)), data_(std::move(data)) {
        n_rows = l.n_rows;
        dim = l.dim;
    }
    bool read_rows(const int64_t *rows, int n, float *out, std::string &err) const override {
        for (int i = 0; i < n; ++i) {
            if (rows[i] < 0 || rows[i] >= l_.n_rows) {
                err = name_ + ": row " + std::to_string(rows[i]) + " is out of range";
                return false;
            }
            decode_record(l_, data_.data() + static_cast<uint64_t>(rows[i]) * l_.row_bytes,
                          out + static_cast<size_t>(i) * static_cast<size_t>(dim));
        }
        return true;
    }

private:
    Layout l_;
    std::string name_;
    std::vector<uint8_t> data_;
};

class MmapSource final : public RowSource {
public:
    MmapSource(const uint8_t *base, const Layout &l, std::string name, RowIoStats *stats)
        : base_(base), l_(l), name_(std::move(name)), stats_(stats) {
        n_rows = l.n_rows;
        dim = l.dim;
    }
    bool is_mmap() const override { return true; }
    bool read_rows(const int64_t *rows, int n, float *out, std::string &err) const override {
        if (n < 0 || (n > 0 && (!rows || !out))) {
            err = name_ + ": invalid row read arguments";
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (rows[i] < 0 || rows[i] >= l_.n_rows) {
                if (stats_ && i > 0) {
                    stats_->reads.fetch_add(static_cast<uint64_t>(i), std::memory_order_relaxed);
                    stats_->bytes.fetch_add(static_cast<uint64_t>(i) * l_.row_bytes, std::memory_order_relaxed);
                }
                err = name_ + ": row " + std::to_string(rows[i]) + " is out of range";
                return false;
            }
            decode_record(l_, base_ + static_cast<uint64_t>(rows[i]) * l_.row_bytes,
                          out + static_cast<size_t>(i) * static_cast<size_t>(dim));
        }
        if (stats_ && n > 0) {
            stats_->reads.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
            stats_->bytes.fetch_add(static_cast<uint64_t>(n) * l_.row_bytes, std::memory_order_relaxed);
        }
        return true;
    }
    void will_need(const int64_t *rows, int n) const override {
        if (!rows || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            if (rows[i] >= 0 && rows[i] < l_.n_rows) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(base_ + static_cast<uint64_t>(rows[i]) * l_.row_bytes, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                _mm_prefetch(reinterpret_cast<const char *>(base_ + static_cast<uint64_t>(rows[i]) * l_.row_bytes), _MM_HINT_T0);
#endif
            }
        }
    }

private:
    const uint8_t *base_;
    Layout l_;
    std::string name_;
    RowIoStats *stats_;
};

int env_tristate(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v) return -1;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
        std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "ON") == 0)
        return 1;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "OFF") == 0)
        return 0;
    return -1;
}

}  // namespace

bool mmap_tables_enabled() {
    const int tri = env_tristate("Q4_MMAP_TABLES");
    if (tri >= 0) return tri == 1;
#if (defined(__linux__) || defined(_WIN32)) && (defined(__x86_64__) || defined(_M_X64))
    const int64_t avail = host_mem_available_bytes();
    return avail >= int64_t(48) * 1000 * 1000 * 1000;
#else
    return false;
#endif
}

bool populate_tables_enabled() {
    return env_tristate("Q4_POPULATE_TABLES") == 1;
}

std::unique_ptr<RowSource> make_pread_only_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err) {
    Layout l;
    if (!layout_of(e, l, err)) return nullptr;
    if (e.data_offset > file.file_bytes || e.data_bytes > file.file_bytes - e.data_offset) {
        err = e.name + ": row table lies outside the file";
        return nullptr;
    }
    return std::unique_ptr<RowSource>(new PreadSource(&file, l, e.name, stats));
}

std::unique_ptr<RowSource> make_mmap_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err,
                                            bool populate) {
    Layout l;
    if (!layout_of(e, l, err)) return nullptr;
    if (e.data_offset > file.file_bytes || e.data_bytes > file.file_bytes - e.data_offset) {
        err = e.name + ": row table lies outside the file";
        return nullptr;
    }
    if (!file.ensure_mapped(populate, err)) return nullptr;
    const uint8_t *base = file.data(e);
    if (!base) {
        err = e.name + ": mapped row table data is out of bounds";
        return nullptr;
    }
    return std::unique_ptr<RowSource>(new MmapSource(base, l, e.name, stats));
}

std::unique_ptr<RowSource> make_pread_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err) {
    if (mmap_tables_enabled()) return make_mmap_source(file, e, stats, err, populate_tables_enabled());
    return make_pread_only_source(file, e, stats, err);
}

std::unique_ptr<RowSource> make_memory_source(const File &file, const TensorEntry &e, RowIoStats *stats, std::string &err) {
    Layout l;
    if (!layout_of(e, l, err)) return nullptr;
    std::vector<uint8_t> data(static_cast<size_t>(e.data_bytes));
    const size_t step = size_t(1) << 26;
    for (size_t pos = 0; pos < data.size(); pos += step) {
        const size_t n = data.size() - pos < step ? data.size() - pos : step;
        if (!pread_exact(file, data.data() + pos, n, e.data_offset + pos, stats)) {
            err = e.name + ": cannot read the table";
            return nullptr;
        }
    }
    return std::unique_ptr<RowSource>(new MemorySource(l, e.name, std::move(data)));
}

}  // namespace q4
