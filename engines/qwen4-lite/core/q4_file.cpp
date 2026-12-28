// q4_file.cpp: reader of the Q4 container (specification: convert/q4format.py).
#include "q4_file.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace q4 {

namespace {

const char kMagic[8] = {'Q', '4', 'E', 'N', 'G', 'I', 'N', 'E'};
const uint32_t kVersion = 1;
const size_t kHeaderBytes = 128;
const uint64_t kAlign = 4096;

// The container is little-endian and so is every machine this engine targets (x86-64, aarch64).
bool host_is_little_endian() {
    const uint16_t one = 1;
    uint8_t first;
    std::memcpy(&first, &one, 1);
    return first == 1;
}

// The tile encodings of the format (section 4.5). One more encoding with 4-bit or 8-bit codes in this record layout
// is one more line here; another record content (for example an offset per group) also needs its decode in
// MatView::row (q4_tensor.cpp).
const TileLayout kTiles[] = {
    {ENC_I4T, "i4t", 4},
    {ENC_I8T, "i8t", 8},
};

// Bounds-checked reader over a byte buffer.
struct Cursor {
    const uint8_t *p;
    size_t n;
    size_t pos = 0;
    bool ok = true;

    template <typename T> T get() {
        T v{};
        if (!ok || n - pos < sizeof(T)) {
            ok = false;
            return v;
        }
        std::memcpy(&v, p + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    const uint8_t *bytes(size_t count) {
        if (!ok || n - pos < count) {
            ok = false;
            return nullptr;
        }
        const uint8_t *r = p + pos;
        pos += count;
        return r;
    }
};

#if defined(_WIN32)
struct WinEvent {
    HANDLE h = nullptr;
    WinEvent() { h = ::CreateEventW(nullptr, TRUE, FALSE, nullptr); }
    ~WinEvent() {
        if (h) ::CloseHandle(h);
    }
};

std::string win32_err_string(DWORD code) {
    char *msg = nullptr;
    DWORD n = ::FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), reinterpret_cast<LPSTR>(&msg), 0, nullptr);
    std::string out = n && msg ? std::string(msg, n) : ("Win32 error " + std::to_string(code));
    if (msg) ::LocalFree(msg);
    while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

std::wstring utf8_to_wide(const std::string &s) {
    if (s.empty()) return std::wstring();
    int len = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (len <= 0) {
        cp = CP_ACP;
        flags = 0;
        len = ::MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), nullptr, 0);
    }
    if (len <= 0) return std::wstring();
    std::wstring w(static_cast<size_t>(len), L'\0');
    ::MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), &w[0], len);
    return w;
}

bool win32_pread_all(void *handle, void *buf, size_t n, uint64_t off) {
    if (!handle || handle == INVALID_HANDLE_VALUE) return false;
    thread_local WinEvent ev;
    if (!ev.h) return false;
    uint8_t *p = static_cast<uint8_t *>(buf);
    while (n > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(n, size_t(1) << 28));
        ::ResetEvent(ev.h);
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off & 0xffffffffull);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        ov.hEvent = ev.h;
        DWORD got = 0;
        BOOL ok = ::ReadFile(static_cast<HANDLE>(handle), p, chunk, &got, &ov);
        if (!ok) {
            if (::GetLastError() != ERROR_IO_PENDING) return false;
            if (!::GetOverlappedResult(static_cast<HANDLE>(handle), &ov, &got, TRUE)) return false;
        }
        if (got == 0) return false;
        p += got;
        n -= static_cast<size_t>(got);
        off += static_cast<uint64_t>(got);
    }
    return true;
}
#else
bool pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
        off += static_cast<uint64_t>(r);
    }
    return true;
}
#endif

}  // namespace

namespace {
struct Crc32Table {
    uint32_t t[256];
    Crc32Table() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
    }
};
}  // namespace

const TileLayout *tile_layout(uint8_t enc) {
    for (const TileLayout &t : kTiles)
        if (t.enc == enc) return &t;
    return nullptr;
}

const char *encoding_name(uint8_t enc) {
    switch (enc) {
    case ENC_F32: return "f32";
    case ENC_F16: return "f16";
    case ENC_I8R: return "i8r";
    case ENC_I4G: return "i4g";
    case ENC_I8ROW: return "i8row";
    default: break;
    }
    const TileLayout *t = tile_layout(enc);
    return t ? t->name : nullptr;
}

int64_t host_mem_available_bytes() {
#if defined(__linux__)
    FILE *f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    }
    std::fclose(f);
    return kb >= 0 ? static_cast<int64_t>(kb) * 1024 : -1;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!::GlobalMemoryStatusEx(&ms)) return -1;
    return static_cast<int64_t>(ms.ullAvailPhys);
#else
    return -1;
#endif
}

uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t n) {
    static const Crc32Table table;   // initialized once, thread-safe
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table.t[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

std::unique_ptr<File> File::open(const std::string &path, uint32_t kind, bool map_data, std::string &err) {
    if (!host_is_little_endian()) {
        err = "this build needs a little-endian machine";
        return nullptr;
    }
    std::unique_ptr<File> f(new File());
    f->path_ = path;
#if defined(_WIN32)
    const std::wstring wpath = utf8_to_wide(path);
    HANDLE hnd = ::CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
    if (hnd == INVALID_HANDLE_VALUE) {
        err = path + ": " + win32_err_string(::GetLastError());
        return nullptr;
    }
    f->handle_ = hnd;
    LARGE_INTEGER fsz{};
    if (!::GetFileSizeEx(hnd, &fsz) || fsz.QuadPart < 0) {
        err = path + ": " + win32_err_string(::GetLastError());
        return nullptr;
    }
    const uint64_t actual = static_cast<uint64_t>(fsz.QuadPart);
#else
    f->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f->fd_ < 0) {
        err = path + ": " + std::strerror(errno);
        return nullptr;
    }
    struct stat st;
    if (::fstat(f->fd_, &st) != 0) {
        err = path + ": " + std::strerror(errno);
        return nullptr;
    }
    if (st.st_size < 0) {
        err = path + ": negative file size";
        return nullptr;
    }
    const uint64_t actual = static_cast<uint64_t>(st.st_size);
#endif

    uint8_t head[kHeaderBytes];
    if (actual < kHeaderBytes || !f->read_at(0, head, kHeaderBytes)) {
        err = path + ": too short for a Q4 container";
        return nullptr;
    }
    if (std::memcmp(head, kMagic, 8) != 0) {
        err = path + ": not a Q4 container (bad magic)";
        return nullptr;
    }
    Cursor h{head, kHeaderBytes};
    h.pos = 8;
    const uint32_t version = h.get<uint32_t>();
    f->kind = h.get<uint32_t>();
    f->pair_id = h.get<uint64_t>();
    const uint64_t kv_offset = h.get<uint64_t>();
    const uint64_t kv_bytes = h.get<uint64_t>();
    const uint32_t kv_count = h.get<uint32_t>();
    const uint32_t tensor_count = h.get<uint32_t>();
    const uint64_t table_offset = h.get<uint64_t>();
    const uint64_t table_bytes = h.get<uint64_t>();
    const uint64_t data_offset = h.get<uint64_t>();
    f->file_bytes = h.get<uint64_t>();
    if (version != kVersion) {
        err = path + ": container version " + std::to_string(version) + " is not supported";
        return nullptr;
    }
    if (f->kind != kind) {
        err = path + ": wrong kind of file (" + std::string(kind == KIND_WEIGHTS ? "a weights file" : "a row-table file") +
              " is needed)";
        return nullptr;
    }
    // Both block sizes are checked against the file size first, so that the sums below cannot wrap around.
    if (f->file_bytes != actual || kv_offset != kHeaderBytes || kv_bytes > actual || table_bytes > actual ||
        table_offset != kv_offset + kv_bytes || data_offset % kAlign != 0 || table_offset + table_bytes > data_offset ||
        data_offset > actual) {
        err = path + ": the header does not fit the file (truncated or damaged)";
        return nullptr;
    }

    std::vector<uint8_t> meta(static_cast<size_t>(kv_bytes + table_bytes));
    if (!meta.empty() && !f->read_at(kv_offset, meta.data(), meta.size())) {
        err = path + ": cannot read the key-value block and the tensor table";
        return nullptr;
    }

    Cursor c{meta.data(), static_cast<size_t>(kv_bytes)};
    for (uint32_t i = 0; i < kv_count; ++i) {
        const uint16_t klen = c.get<uint16_t>();
        const uint8_t *kp = c.bytes(klen);
        KvValue v;
        v.type = c.get<uint8_t>();
        const uint32_t count = c.get<uint32_t>();
        if (!c.ok) break;
        std::string key(reinterpret_cast<const char *>(kp), klen);
        const size_t left = c.n - c.pos;
        switch (v.type) {
        case KV_I64:
        case KV_I64_ARRAY:
            if (count > left / 8 || (v.type == KV_I64 && count != 1)) { c.ok = false; break; }
            v.i.resize(count);
            for (uint32_t j = 0; j < count; ++j) v.i[j] = c.get<int64_t>();
            break;
        case KV_F64:
            if (count != 1 || left < 8) { c.ok = false; break; }
            v.f.push_back(c.get<double>());
            break;
        case KV_F32_ARRAY:
            if (count > left / 4) { c.ok = false; break; }
            v.f32.resize(count);
            for (uint32_t j = 0; j < count; ++j) v.f32[j] = c.get<float>();
            break;
        case KV_STR: {
            const uint8_t *sp = c.bytes(count);
            if (sp) v.s.assign(reinterpret_cast<const char *>(sp), count);
            break;
        }
        default:
            err = path + ": key " + key + " has the unknown type " + std::to_string(v.type);
            return nullptr;
        }
        if (!c.ok) break;
        f->kv[key] = std::move(v);
    }
    if (!c.ok || c.pos != kv_bytes) {
        err = path + ": the key-value block is damaged";
        return nullptr;
    }

    Cursor t{meta.data() + kv_bytes, static_cast<size_t>(table_bytes)};
    for (uint32_t i = 0; i < tensor_count; ++i) {
        TensorEntry e;
        const uint16_t nlen = t.get<uint16_t>();
        const uint8_t *np = t.bytes(nlen);
        e.encoding = t.get<uint8_t>();
        const uint8_t n_dims = t.get<uint8_t>();
        t.get<uint16_t>();
        e.crc32 = t.get<uint32_t>();
        if (!t.ok || n_dims < 1 || n_dims > 3) {
            t.ok = false;
            break;
        }
        e.name.assign(reinterpret_cast<const char *>(np), nlen);
        for (uint8_t d = 0; d < n_dims; ++d) e.dims.push_back(t.get<uint64_t>());
        e.data_offset = t.get<uint64_t>();
        e.data_bytes = t.get<uint64_t>();
        for (int k = 0; k < 4; ++k) e.params[k] = t.get<uint64_t>();
        if (!t.ok) break;
        // A file from a newer converter can hold an encoding that this reader cannot decode: refuse the whole
        // file here, by name, before anything is computed with it (format section 7).
        if (!encoding_name(e.encoding)) {
            err = path + ": tensor " + e.name + " has the encoding id " + std::to_string(e.encoding) +
                  ", which this reader does not know";
            return nullptr;
        }
        if (e.data_offset % kAlign != 0 || e.data_offset < data_offset || e.data_offset > actual ||
            e.data_bytes > actual - e.data_offset) {
            err = path + ": tensor " + e.name + " lies outside the file";
            return nullptr;
        }
        f->index_[e.name] = f->tensors.size();
        f->tensors.push_back(std::move(e));
    }
    if (!t.ok || t.pos != table_bytes) {
        err = path + ": the tensor table is damaged";
        return nullptr;
    }

    if (map_data && !f->ensure_mapped(false, err)) return nullptr;
    return f;
}

bool File::read_at(uint64_t offset, void *buf, size_t n) const {
    if (n == 0) return true;
    if (buf == nullptr) return false;
#if defined(_WIN32)
    return win32_pread_all(handle_, buf, n, offset);
#else
    return pread_all(fd_, buf, n, offset);
#endif
}

bool File::ensure_mapped(bool populate, std::string &err) const {
    std::lock_guard<std::mutex> lock(map_mu_);
    if (!map_) {
#if defined(_WIN32)
        if (!handle_ || handle_ == INVALID_HANDLE_VALUE || file_bytes == 0 ||
            file_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            err = path_ + ": file size cannot be mapped";
            return false;
        }
        const size_t len = static_cast<size_t>(file_bytes);
        HANDLE mh = ::CreateFileMappingW(static_cast<HANDLE>(handle_), nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) {
            err = path_ + ": CreateFileMappingW failed: " + win32_err_string(::GetLastError());
            return false;
        }
        void *m = ::MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!m) {
            const DWORD code = ::GetLastError();
            ::CloseHandle(mh);
            err = path_ + ": MapViewOfFile failed: " + win32_err_string(code);
            return false;
        }
        map_handle_ = mh;
        map_ = m;
        map_len_ = len;
#else
        if (fd_ < 0 || file_bytes == 0 || file_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            err = path_ + ": file size cannot be mapped";
            return false;
        }
        const size_t len = static_cast<size_t>(file_bytes);
        void *m = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (m == MAP_FAILED) {
            err = path_ + ": mmap failed: " + std::strerror(errno);
            return false;
        }
        map_ = m;
        map_len_ = len;
#endif
    }
    if (populate && !populated_) {
        populated_ = true;
        const int64_t avail = host_mem_available_bytes();
        const uint64_t guard = uint64_t(2) << 30;
        if (avail > 0 && file_bytes >= (uint64_t(1) << 30) && static_cast<uint64_t>(avail) < file_bytes + guard) {
            std::fprintf(stderr,
                         "[qwen4-lite tables] skipping Q4_POPULATE_TABLES warmup for %s (%.2f GiB > MemAvailable %.2f GiB - 2 GiB)\n",
                         path_.c_str(), static_cast<double>(file_bytes) / 1073741824.0,
                         static_cast<double>(avail) / 1073741824.0);
            return true;
        }
#if defined(MADV_WILLNEED)
        (void)::madvise(map_, map_len_, MADV_WILLNEED);
#elif defined(POSIX_MADV_WILLNEED)
        (void)::posix_madvise(map_, map_len_, POSIX_MADV_WILLNEED);
#endif
        const uint8_t *base = static_cast<const uint8_t *>(map_);
        const size_t len = map_len_;
        const unsigned int n_workers = len >= (size_t(64) << 20) ? 4u : 1u;
        auto touch_range = [base](size_t begin, size_t end) {
            uint64_t acc = 0;
            for (size_t off = begin; off < end; off += 4096) acc += base[off];
            if (end > begin) acc += base[end - 1];
            volatile uint64_t sink = acc;
            (void)sink;
        };
        if (n_workers == 1u) {
            touch_range(0, len);
        } else {
            const size_t slice = ((len / n_workers) + 4095u) & ~size_t(4095u);
            std::vector<std::thread> threads;
            threads.reserve(n_workers);
            for (unsigned int w = 0; w < n_workers; ++w) {
                const size_t b = std::min(len, static_cast<size_t>(w) * slice);
                const size_t e = (w + 1u == n_workers) ? len : std::min(len, b + slice);
                if (b < e) threads.emplace_back(touch_range, b, e);
            }
            for (std::thread &th : threads) th.join();
        }
    }
    return true;
}

bool File::is_mapped() const {
    std::lock_guard<std::mutex> lock(map_mu_);
    return map_ != nullptr;
}

File::~File() {
#if defined(_WIN32)
    if (map_) ::UnmapViewOfFile(map_);
    if (map_handle_) ::CloseHandle(static_cast<HANDLE>(map_handle_));
    if (handle_ && handle_ != INVALID_HANDLE_VALUE) ::CloseHandle(static_cast<HANDLE>(handle_));
#else
    if (map_) ::munmap(map_, map_len_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

bool File::verify(std::string &err) const {
    std::vector<uint8_t> buf(size_t(1) << 22);
    for (const TensorEntry &e : tensors) {
        uint32_t crc = 0;
        for (uint64_t done = 0; done < e.data_bytes;) {
            const size_t n = static_cast<size_t>(e.data_bytes - done < buf.size() ? e.data_bytes - done : buf.size());
            if (!read_at(e.data_offset + done, buf.data(), n)) {
                err = path_ + ": cannot read tensor " + e.name;
                return false;
            }
            crc = crc32_update(crc, buf.data(), n);
            done += n;
        }
        if (crc != e.crc32) {
            err = path_ + ": tensor " + e.name + " is damaged (CRC-32 mismatch)";
            return false;
        }
    }
    return true;
}

const TensorEntry *File::find(const std::string &name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors[it->second];
}

const uint8_t *File::data(const TensorEntry &e) const {
    std::lock_guard<std::mutex> lock(map_mu_);
    if (!map_ || e.data_offset > map_len_ || e.data_bytes > map_len_ - e.data_offset) return nullptr;
    return static_cast<const uint8_t *>(map_) + e.data_offset;
}

bool File::get_int(const std::string &key, int64_t &out) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.type != KV_I64 || it->second.i.size() != 1) return false;
    out = it->second.i[0];
    return true;
}

bool File::get_float(const std::string &key, double &out) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.type != KV_F64 || it->second.f.size() != 1) return false;
    out = it->second.f[0];
    return true;
}

bool File::get_int_array(const std::string &key, std::vector<int64_t> &out) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.type != KV_I64_ARRAY) return false;
    out = it->second.i;
    return true;
}

bool File::get_float_array(const std::string &key, std::vector<float> &out) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.type != KV_F32_ARRAY) return false;
    out = it->second.f32;
    return true;
}

}  // namespace q4
