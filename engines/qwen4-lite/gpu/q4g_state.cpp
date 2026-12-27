// q4g_state.cpp: the state of one sequence (see q4g_state.h).
#include "q4g_state.h"

#include <algorithm>
#include <cstring>

#include "q4g_rt.h"

namespace q4g {
namespace {

const char *const kCommitRange = "a commit keeps 0 .. n positions of the pending block of n positions";
const char *const kCommitLayers = "the layers of the state do not hold the same pending block";

size_t bytes_of(size_t values) { return values * sizeof(float); }

// Round-to-nearest-even FP32 <-> BF16 for host-only DeltaNet S snapshot compression.
inline uint16_t float_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_float(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x;
}

}  // namespace

size_t SeqState::CacheArray::kept_rows(int64_t tokens, int ratio) const {
    const size_t t = static_cast<size_t>(tokens), r = static_cast<size_t>(ratio);
    return grows == 0 ? t : grows == 1 ? t / r : t % r;
}

SeqState::SeqState(const StateShape &shape, bool twins)
    : dev{}, host{}, attn_dev{}, attn_host{}, commit_threads(32), shape_(shape), twins_(twins) {
    const q4g_delta_sizes &d = shape.delta;
    const q4g_attn_sizes &z = shape.attn;
    if (shape.delta_layers < 0 || shape.attn_layers < 0 || shape.delta_layers + shape.attn_layers < 1)
        error_ = "the state needs at least one layer";
    if (error_ == nullptr && shape.delta_layers > 0) {
        error_ = delta_sizes_error(d);
        if (error_ == nullptr && shape.delta_layers > 0x7fffffff / d.key_heads) error_ = "at most 2^31 - 1 key heads in all";
    }
    if (error_ == nullptr && shape.attn_layers > 0) {
        error_ = attn_sizes_error(z);
        if (error_ == nullptr && shape.cache_format != ATTN_F16 && shape.cache_format != ATTN_F32)
            error_ = "cache_format must be ATTN_F16 or ATTN_F32";
    }
    if (error_ != nullptr) return;
    if (shape.delta_layers > 0) commit_threads = delta_block_threads(d);
    const size_t layers = static_cast<size_t>(shape.delta_layers + shape.attn_layers);
    for (Side &side : side_) {
        side.pending.assign(layers, 0);
        side.kept.assign(layers, 0);
    }

    if (shape.delta_layers > 0) {
        const size_t hv = static_cast<size_t>(d.value_heads), key_all = static_cast<size_t>(d.key_heads) * d.key_dim;
        const size_t val_all = hv * d.value_dim, conv_dim = 2 * key_all + val_all, kept_rows = static_cast<size_t>(d.taps) - 1;
        arrays_ = {{"state.s", hv * d.key_dim * d.value_dim, hv * d.key_dim * d.value_dim, nullptr, nullptr},
                   {"state.rows", (kept_rows + MAX_VEC) * conv_dim, kept_rows * conv_dim, nullptr, nullptr},
                   {"state.decay", MAX_VEC * hv, 0, nullptr, nullptr},
                   {"state.k", MAX_VEC * key_all, 0, nullptr, nullptr},
                   {"state.delta", MAX_VEC * val_all, 0, nullptr, nullptr}};
        for (Array &a : arrays_) {
            const size_t values = static_cast<size_t>(shape.delta_layers) * a.per_layer;
            if (twins_) {
                host_memory_.emplace_back(new float[values]);
                a.host = host_memory_.back().get();
            }
            a.dev = static_cast<float *>(q4g_dev_alloc(bytes_of(values)));
            if (a.dev == nullptr) error_ = "no device memory for the state of the sequence";
        }
        dev = {arrays_[0].dev, arrays_[1].dev, arrays_[2].dev, arrays_[3].dev, arrays_[4].dev};
        host = {arrays_[0].host, arrays_[1].host, arrays_[2].host, arrays_[3].host, arrays_[4].host};
    }
    if (shape.attn_layers > 0) {
        const size_t value = shape.cache_format == ATTN_F32 ? sizeof(float) : sizeof(uint16_t);
        const size_t kv_dim = static_cast<size_t>(z.kv_heads) * z.head_dim, di = static_cast<size_t>(z.idx_dim);
        cache_ = {{"cache.k", kv_dim * value, static_cast<size_t>(z.max_tokens), 0, nullptr, nullptr},
                  {"cache.v", kv_dim * value, static_cast<size_t>(z.max_tokens), 0, nullptr, nullptr},
                  {"cache.group_keys", di * value, static_cast<size_t>(attn_max_groups(z)), 1, nullptr, nullptr},
                  {"cache.raw", di * sizeof(float), static_cast<size_t>(z.ratio - 1 + MAX_VEC), 2, nullptr, nullptr}};
        for (CacheArray &a : cache_) {
            const size_t bytes = static_cast<size_t>(shape.attn_layers) * a.rows * a.row_bytes;
            if (twins_) {
                host_memory_.emplace_back(new float[(bytes + sizeof(float) - 1) / sizeof(float)]);
                a.host = host_memory_.back().get();
            }
            a.dev = q4g_dev_alloc(bytes);
            if (a.dev == nullptr) error_ = "no device memory for the cache of the sequence";
        }
        attn_dev = {cache_[0].dev, cache_[1].dev, cache_[2].dev, static_cast<float *>(cache_[3].dev)};
        attn_host = {cache_[0].host, cache_[1].host, cache_[2].host, static_cast<float *>(cache_[3].host)};
    }
    if (error_ == nullptr && !reset()) error_ = "the upload of the state failed";
}

SeqState::~SeqState() {
    for (const Array &a : arrays_) q4g_dev_free(a.dev);
    for (const CacheArray &a : cache_) q4g_dev_free(a.dev);
    if (s_bf16_stage_ != nullptr) q4g_host_free(s_bf16_stage_);
}

float *SeqState::ensure_s_stage(size_t floats) const {
    if (s_bf16_stage_floats_ >= floats && s_bf16_stage_ != nullptr) return s_bf16_stage_;
    if (s_bf16_stage_ != nullptr) {
        q4g_host_free(s_bf16_stage_);
        s_bf16_stage_ = nullptr;
        s_bf16_stage_floats_ = 0;
    }
    if (floats == 0) return nullptr;
    s_bf16_stage_ = static_cast<float *>(q4g_host_alloc(bytes_of(floats)));
    if (s_bf16_stage_ != nullptr) s_bf16_stage_floats_ = floats;
    return s_bf16_stage_;
}

AttnBuffers SeqState::attn_layer(const AttnBuffers &all, int layer) const {
    const size_t at = static_cast<size_t>(layer);
    const auto move = [&](void *p, const CacheArray &a) -> void * {
        return p != nullptr ? static_cast<void *>(static_cast<uint8_t *>(p) + at * a.rows * a.row_bytes) : nullptr;
    };
    return {move(all.k, cache_[0]), move(all.v, cache_[1]), move(all.group_keys, cache_[2]), static_cast<float *>(move(all.raw, cache_[3]))};
}

StateBuffers SeqState::layer(const StateBuffers &all, int layer) const {
    const size_t at = static_cast<size_t>(layer);
    const auto move = [&](float *p, const Array &a) -> float * { return p != nullptr ? p + at * a.per_layer : nullptr; };
    return {move(all.s, arrays_[0]), move(all.rows, arrays_[1]), move(all.decay, arrays_[2]), move(all.k, arrays_[3]),
            move(all.delta, arrays_[4])};
}

bool SeqState::reset() {
    for (Side &side : side_) {
        side.tokens = 0;
        std::fill(side.pending.begin(), side.pending.end(), 0);
        std::fill(side.kept.begin(), side.kept.end(), 0);
    }
    if (!twins_) {
        for (const Array &a : arrays_)
            if (!q4g_dev_zero(a.dev, bytes_of(static_cast<size_t>(shape_.delta_layers) * a.per_layer))) return false;
        for (const CacheArray &a : cache_)
            if (!q4g_dev_zero(a.dev, static_cast<size_t>(shape_.attn_layers) * a.rows * a.row_bytes)) return false;
        return true;
    }
    const uint32_t marker = kMarker;
    for (const Array &a : arrays_)
        for (int layer = 0; layer < shape_.delta_layers; ++layer) {
            float *values = a.host + static_cast<size_t>(layer) * a.per_layer;
            std::fill(values, values + a.kept, 0.f);
            for (size_t i = a.kept; i < a.per_layer; ++i) std::memcpy(&values[i], &marker, sizeof marker);
        }
    for (const CacheArray &a : cache_) {   // nothing is kept: every byte is a marker
        const size_t bytes = static_cast<size_t>(shape_.attn_layers) * a.rows * a.row_bytes;
        for (size_t i = 0; i + sizeof marker <= bytes; i += sizeof marker) std::memcpy(static_cast<uint8_t *>(a.host) + i, &marker, sizeof marker);
    }
    return upload();
}

int SeqState::pending(bool on_device) const {
    const std::vector<int> &pending = side_[on_device ? 0 : 1].pending;
    if (pending.empty()) return 0;
    for (int n : pending)
        if (n != pending[0]) return -1;
    return pending[0];
}

bool SeqState::set_tokens(int64_t tokens) {
    if (error_ != nullptr || tokens < 0 || (shape_.attn_layers > 0 && tokens > shape_.attn.max_tokens)) return false;
    for (Side &side : side_) {
        side.tokens = tokens;
        std::fill(side.pending.begin(), side.pending.end(), 0);
        std::fill(side.kept.begin(), side.kept.end(), 0);
    }
    return true;
}

void SeqState::block_done(bool on_device, int layer, int n_pos, bool kept) {
    Side &side = side_[on_device ? 0 : 1];
    if (layer < 0 || layer >= shape_.delta_layers + shape_.attn_layers) return;
    const size_t at = static_cast<size_t>(layer);
    if (!kept) {
        side.pending[at] = n_pos;
        return;
    }
    // The tokens of the sequence are the positions that every layer has kept.
    side.pending[at] = 0;
    side.kept[at] += n_pos;
    const int all = *std::min_element(side.kept.begin(), side.kept.end());
    for (int &n : side.kept) n -= all;
    side.tokens += all;
}

q4g_commit_args SeqState::commit_args(const StateBuffers &b, int k) const {
    q4g_commit_args a = {shape_.delta, shape_.delta_layers, k, b.s, b.rows, b.decay, b.k, b.delta, 0, 0, 0, 0, 0, nullptr};
    return a;
}

const char *SeqState::commit(bool on_device, int k) {
    if (error_ != nullptr) return error_;
    Side &side = side_[on_device ? 0 : 1];
    const int n = pending(on_device);
    if (n < 0) return kCommitLayers;
    if (k < 0 || k > n) return kCommitRange;
    if (k > 0) {
        q4g_commit_args a = commit_args(on_device ? dev : host, k);
        if (shape_.attn_layers > 0) {   // the raw keys of the unfinished group after the kept positions
            const int64_t ratio = shape_.attn.ratio, before = side.tokens, after = side.tokens + k;
            a.attn_layers = shape_.attn_layers;
            a.raw_dim = shape_.attn.idx_dim;
            a.raw_values = cache_[3].rows * static_cast<size_t>(shape_.attn.idx_dim);
            a.raw_from = static_cast<int>((after / ratio - before / ratio) * ratio);
            a.raw_count = static_cast<int>(after % ratio);
            a.raw = on_device ? attn_dev.raw : attn_host.raw;
        }
        if (on_device) {
            if (const char *error = launch_commit(a, commit_threads)) return error;
        } else {
            twin_commit(a);
        }
    }
    std::fill(side.pending.begin(), side.pending.end(), 0);
    side.tokens += k;
    return nullptr;
}

const char *SeqState::commit_kernels(int k) { return commit(true, k); }
const char *SeqState::commit_twins(int k) { return twins_ ? commit(false, k) : "no host mirror (twins disabled)"; }

// ---- snapshots ---------------------------------------------------------------------------------------------

// copy(device array, host array, byte offset of the part in the array, dev_bytes, snap_bytes, is_bf16, offset in the
// snapshot) for every kept part of a state with `tokens` tokens, in the order of the snapshot.
template <typename Copy>
bool SeqState::each_kept(int64_t tokens, Copy copy, bool with_cache_rows, bool s_bf16) const {
    size_t at = sizeof(int64_t);
    for (int layer = 0; layer < shape_.delta_layers; ++layer)
        for (size_t idx = 0; idx < arrays_.size(); ++idx) {
            const Array &a = arrays_[idx];
            if (a.kept == 0) continue;
            const bool bf16 = s_bf16 && idx == 0;   // arrays_[0] is state.s
            const size_t dev_bytes = bytes_of(a.kept);
            const size_t snap_bytes = bf16 ? a.kept * sizeof(uint16_t) : dev_bytes;
            if (!copy(static_cast<uint8_t *>(static_cast<void *>(a.dev)), static_cast<uint8_t *>(static_cast<void *>(a.host)),
                      bytes_of(static_cast<size_t>(layer) * a.per_layer), dev_bytes, snap_bytes, bf16, at))
                return false;
            at += snap_bytes;
        }
    for (int layer = 0; layer < shape_.attn_layers; ++layer)
        for (const CacheArray &a : cache_) {
            const size_t bytes = a.kept_rows(tokens, shape_.attn.ratio) * a.row_bytes;
            if (bytes == 0 || (!with_cache_rows && a.grows != 2)) continue;
            if (!copy(static_cast<uint8_t *>(a.dev), static_cast<uint8_t *>(a.host), static_cast<size_t>(layer) * a.rows * a.row_bytes, bytes,
                      bytes, false, at))
                return false;
            at += bytes;
        }
    return true;
}

size_t SeqState::snapshot_bytes(int64_t tokens, bool with_cache_rows, bool s_bf16) const {
    size_t total = sizeof(int64_t);
    each_kept(
        tokens,
        [&](uint8_t *, uint8_t *, size_t, size_t, size_t snap_bytes, bool, size_t) {
            total += snap_bytes;
            return true;
        },
        with_cache_rows, s_bf16);
    return total;
}

bool SeqState::save_dev(std::vector<uint8_t> &snapshot, bool with_cache_rows, bool s_bf16) const {
    const int64_t tokens = side_[0].tokens;
    snapshot.resize(snapshot_bytes(tokens, with_cache_rows, s_bf16));
    return save_dev_into(snapshot.data(), with_cache_rows, s_bf16);
}

bool SeqState::save_dev_into(uint8_t *out, bool with_cache_rows, bool s_bf16) const {
    const int64_t tokens = side_[0].tokens;
    std::memcpy(out, &tokens, sizeof(int64_t));
    return each_kept(
        tokens,
        [&](uint8_t *dev_array, uint8_t *, size_t first, size_t dev_bytes, size_t snap_bytes, bool bf16, size_t at) {
            if (!bf16) return q4g_dev_download(out + at, dev_array + first, dev_bytes);
            const size_t floats = dev_bytes / sizeof(float);
            float *stage = ensure_s_stage(floats);
            if (stage == nullptr || !q4g_dev_download(stage, dev_array + first, dev_bytes)) return false;
            uint16_t *dst = reinterpret_cast<uint16_t *>(out + at);
            for (size_t i = 0; i < floats; ++i) dst[i] = float_to_bf16(stage[i]);
            (void)snap_bytes;
            return true;
        },
        with_cache_rows, s_bf16);
}

void SeqState::save_host(std::vector<uint8_t> &snapshot) const {
    if (!twins_) {
        snapshot.clear();
        return;
    }
    const int64_t tokens = side_[1].tokens;
    snapshot.resize(snapshot_bytes(tokens));
    std::memcpy(snapshot.data(), &tokens, sizeof(int64_t));
    each_kept(tokens, [&](uint8_t *, uint8_t *host_array, size_t first, size_t dev_bytes, size_t, bool, size_t at) {
        std::memcpy(snapshot.data() + at, host_array + first, dev_bytes);
        return true;
    });
}

namespace {

// The tokens of a snapshot, or -1 when it is shorter than its count.
int64_t snapshot_tokens(const std::vector<uint8_t> &snapshot) {
    if (snapshot.size() < sizeof(int64_t)) return -1;
    int64_t tokens;
    std::memcpy(&tokens, snapshot.data(), sizeof tokens);
    return tokens;
}

}  // namespace

bool SeqState::load_dev(const std::vector<uint8_t> &snapshot, bool with_cache_rows, bool s_bf16) {
    return load_dev(snapshot.data(), snapshot.size(), with_cache_rows, s_bf16);
}

bool SeqState::load_dev(const uint8_t *p, size_t n, bool with_cache_rows, bool s_bf16) {
    int64_t tokens = -1;
    if (p != nullptr && n >= sizeof(int64_t)) std::memcpy(&tokens, p, sizeof tokens);
    if (error_ != nullptr || tokens < 0 || (shape_.attn_layers > 0 && tokens > shape_.attn.max_tokens) ||
        n != snapshot_bytes(tokens, with_cache_rows, s_bf16))
        return false;
    Side &side = side_[0];
    side.tokens = tokens;
    std::fill(side.pending.begin(), side.pending.end(), 0);
    std::fill(side.kept.begin(), side.kept.end(), 0);
    return each_kept(
        tokens,
        [&](uint8_t *dev_array, uint8_t *, size_t first, size_t dev_bytes, size_t snap_bytes, bool bf16, size_t at) {
            if (!bf16) return q4g_dev_upload(dev_array + first, p + at, dev_bytes);
            const size_t floats = dev_bytes / sizeof(float);
            float *stage = ensure_s_stage(floats);
            if (stage == nullptr) return false;
            const uint16_t *src = reinterpret_cast<const uint16_t *>(p + at);
            for (size_t i = 0; i < floats; ++i) stage[i] = bf16_to_float(src[i]);
            (void)snap_bytes;
            return q4g_dev_upload(dev_array + first, stage, dev_bytes);
        },
        with_cache_rows, s_bf16);
}

// copy(device array, byte offset of the rows in the array, bytes, offset in the buffer) for the rows of the cache of
// the tokens [from, to) (cache_rows_bytes), layer after layer.
template <typename Copy>
bool SeqState::each_row_range(int64_t from, int64_t to, Copy copy) const {
    size_t at = 0;
    for (int layer = 0; layer < shape_.attn_layers; ++layer)
        for (const CacheArray &a : cache_) {
            if (a.grows == 2) continue;   // the raw keys of the unfinished group: part of the light snapshot
            const size_t r0 = a.kept_rows(from, shape_.attn.ratio), r1 = a.kept_rows(to, shape_.attn.ratio);
            if (r1 <= r0) continue;
            const size_t bytes = (r1 - r0) * a.row_bytes;
            if (!copy(static_cast<uint8_t *>(a.dev), static_cast<size_t>(layer) * a.rows * a.row_bytes + r0 * a.row_bytes, bytes, at))
                return false;
            at += bytes;
        }
    return true;
}

size_t SeqState::cache_rows_bytes(int64_t from, int64_t to) const {
    size_t total = 0;
    if (from < 0 || to < from) return 0;
    each_row_range(from, to, [&](uint8_t *, size_t, size_t bytes, size_t) {
        total += bytes;
        return true;
    });
    return total;
}

bool SeqState::save_cache_rows(int64_t from, int64_t to, uint8_t *out) const {
    if (error_ != nullptr || from < 0 || to < from || (shape_.attn_layers > 0 && to > shape_.attn.max_tokens)) return false;
    return each_row_range(from, to, [&](uint8_t *dev_array, size_t first, size_t bytes, size_t at) {
        return q4g_dev_download(out + at, dev_array + first, bytes);
    });
}

bool SeqState::load_cache_rows(int64_t from, int64_t to, const uint8_t *in) {
    if (error_ != nullptr || from < 0 || to < from || (shape_.attn_layers > 0 && to > shape_.attn.max_tokens)) return false;
    return each_row_range(from, to, [&](uint8_t *dev_array, size_t first, size_t bytes, size_t at) {
        return q4g_dev_upload(dev_array + first, in + at, bytes);
    });
}

bool SeqState::load_host(const std::vector<uint8_t> &snapshot) {
    if (!twins_) return false;
    const int64_t tokens = snapshot_tokens(snapshot);
    if (error_ != nullptr || tokens < 0 || (shape_.attn_layers > 0 && tokens > shape_.attn.max_tokens) ||
        snapshot.size() != snapshot_bytes(tokens))
        return false;
    Side &side = side_[1];
    side.tokens = tokens;
    std::fill(side.pending.begin(), side.pending.end(), 0);
    std::fill(side.kept.begin(), side.kept.end(), 0);
    return each_kept(tokens, [&](uint8_t *, uint8_t *host_array, size_t first, size_t dev_bytes, size_t, bool, size_t at) {
        std::memcpy(host_array + first, snapshot.data() + at, dev_bytes);
        return true;
    });
}

// ---- the two memories --------------------------------------------------------------------------------------

bool SeqState::upload() {
    if (!twins_) return false;
    for (const Array &a : arrays_)
        if (!q4g_dev_upload(a.dev, a.host, bytes_of(static_cast<size_t>(shape_.delta_layers) * a.per_layer))) return false;
    for (const CacheArray &a : cache_)
        if (!q4g_dev_upload(a.dev, a.host, static_cast<size_t>(shape_.attn_layers) * a.rows * a.row_bytes)) return false;
    return true;
}

const char *SeqState::first_difference() {
    if (!twins_) return "no host mirror (twins disabled)";
    std::vector<uint8_t> on_dev;
    for (const Array &a : arrays_) {
        const size_t bytes = bytes_of(static_cast<size_t>(shape_.delta_layers) * a.per_layer);
        on_dev.resize(bytes);
        if (!q4g_dev_download(on_dev.data(), a.dev, bytes)) return "download failed";
        if (std::memcmp(on_dev.data(), a.host, bytes) != 0) return a.name;
    }
    for (const CacheArray &a : cache_) {
        const size_t bytes = static_cast<size_t>(shape_.attn_layers) * a.rows * a.row_bytes;
        on_dev.resize(bytes);
        if (!q4g_dev_download(on_dev.data(), a.dev, bytes)) return "download failed";
        if (std::memcmp(on_dev.data(), a.host, bytes) != 0) return a.name;
    }
    return nullptr;
}

}  // namespace q4g
