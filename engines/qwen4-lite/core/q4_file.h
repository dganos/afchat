// q4_file.h: reader of the Q4 container (the format is specified in convert/q4format.py).
// File loading only: no model math here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace q4 {

enum : uint8_t { ENC_F32 = 0, ENC_F16 = 1, ENC_I8R = 2, ENC_I4G = 3, ENC_I8ROW = 4, ENC_I4T = 5, ENC_I8T = 6 };
enum : uint32_t { KIND_WEIGHTS = 1, KIND_TABLES = 2 };
enum : uint8_t { KV_I64 = 1, KV_F64 = 2, KV_I64_ARRAY = 3, KV_F32_ARRAY = 4, KV_STR = 5 };

struct KvValue {
    uint8_t type = 0;
    std::vector<int64_t> i;   // KV_I64 (one value), KV_I64_ARRAY
    std::vector<double> f;    // KV_F64 (one value)
    std::vector<float> f32;   // KV_F32_ARRAY
    std::string s;            // KV_STR
};

// A tile encoding (format section 4.5): signed codes of `bits` bits with one binary16 scale per (row, 128
// columns), in tile records of 16 rows x 128 columns. The rest of the layout follows from `bits`.
struct TileLayout {
    uint8_t enc;
    const char *name;
    uint32_t bits;                                               // bits per code: 4 or 8
    uint32_t n_blocks() const { return bits / 2; }               // blocks of 512 bytes in a record
    uint32_t block_cols() const { return 256 / bits; }           // columns of a block
    uint32_t reg_cols() const { return 32 / bits; }              // codes in a register of 4 bytes
    uint32_t record_bytes() const { return kScaleBytes + kBlockBytes * n_blocks(); }

    static constexpr uint32_t kRows = 16, kGroup = 128, kScaleBytes = 32, kBlockBytes = 512;
};

// The layout of a tile encoding, or null when `enc` is not one. A further tile encoding with this record layout
// is one more line in the table of q4_file.cpp.
const TileLayout *tile_layout(uint8_t enc);
// The name of an encoding id ("f32", "i4t", ...), or null for an id that this reader does not know.
const char *encoding_name(uint8_t enc);

struct TensorEntry {
    std::string name;
    uint8_t encoding = 0;
    std::vector<uint64_t> dims;
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    uint32_t crc32 = 0;
    uint64_t params[4] = {0, 0, 0, 0};
};

class File {
public:
    // Opens `path`, checks the header and parses the key-value block and the tensor table.
    // map_data = true maps the whole file read-only (weights file); false keeps only the descriptor
    // (row-table file: rows are read with pread). Returns null and sets `err` on failure.
    static std::unique_ptr<File> open(const std::string &path, uint32_t kind, bool map_data, std::string &err);
    ~File();
    File(const File &) = delete;
    File &operator=(const File &) = delete;

    const TensorEntry *find(const std::string &name) const;
    // Ensures the whole file is mapped read-only in host virtual memory (PROT_READ, MAP_PRIVATE, 0 B VRAM).
    // Safe to call concurrently on a File opened with map_data = false (e.g. .q4t under Q4_MMAP_TABLES=1).
    // When `populate` is true, issues madvise(MADV_WILLNEED) and sequentially faults pages into Host RAM.
    bool ensure_mapped(bool populate, std::string &err) const;
    bool is_mapped() const;
    // Pointer to the data of a tensor (only when mapped; bounds-checked against map_len_).
    const uint8_t *data(const TensorEntry &e) const;
    // Thread-safe positioned read of `n` bytes starting at `offset` (pread on POSIX, OVERLAPPED ReadFile on Win32).
    bool read_at(uint64_t offset, void *buf, size_t n) const;
#if !defined(_WIN32)
    int fd() const { return fd_; }
#endif
    const std::string &path() const { return path_; }
    // Reads the data of every tensor and compares its CRC-32 with the tensor table.
    bool verify(std::string &err) const;

    // Typed access to the key-value block; `false` when the key is missing or has another type.
    bool get_int(const std::string &key, int64_t &out) const;
    bool get_float(const std::string &key, double &out) const;
    bool get_int_array(const std::string &key, std::vector<int64_t> &out) const;
    bool get_float_array(const std::string &key, std::vector<float> &out) const;

    uint32_t kind = 0;
    uint64_t pair_id = 0;
    uint64_t file_bytes = 0;
    std::map<std::string, KvValue> kv;
    std::vector<TensorEntry> tensors;

private:
    File() = default;
    std::string path_;
#if defined(_WIN32)
    void *handle_ = nullptr;
    mutable void *map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    mutable std::mutex map_mu_;
    mutable void *map_ = nullptr;
    mutable size_t map_len_ = 0;
    mutable bool populated_ = false;
    std::map<std::string, size_t> index_;
};

// Available host RAM in bytes (/proc/meminfo MemAvailable on Linux, GlobalMemoryStatusEx on Windows), or -1.
int64_t host_mem_available_bytes();

// CRC-32 (the zlib polynomial) of a byte range; `crc` is the value so far (0 at the start).
uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t n);

}  // namespace q4
