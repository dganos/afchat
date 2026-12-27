// q4g_dflash2.h: DFlash2 block-parallel speculative draft runtime (RadixArk/Qwen4-35B-A3B-Dflash2, no
// CandidateSelector), DraftSource adapter, and snapshot tree part (DFlash2Part).
// Host code only; builds for both device (nvcc objects + g++) and emulator (-DQ4G_EMU).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "q4g_decode.h"

namespace q4 {
struct Model;
}  // namespace q4

namespace q4g {

struct DFlash2Options {
    // Shared target LM head (i8t, [vocab x hidden]) in device memory from Model::lm_head_dev().
    // Must outlive DFlash2. Required (non-null).
    const uint8_t *lm_head_dev = nullptr;
    int vocab = 0;            // <= 0: main.hp.vocab
    bool graph = true;        // capture draft() forward pass + lm_head + argmax as a CUDA graph
};

struct DFlash2Config {
    int hidden_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    int sliding_window = 0;
    int block_size = 0;
    int32_t mask_token_id = 0;
    int conv_kernel_size = 0;
    int conv_group_size = 0;
    double rms_norm_eps = 1e-6;
    double rope_theta = 1e7;
    std::vector<int> target_layer_ids;   // +1-adjusted tap layers (e.g. [20, 24, 28, 32, 36])
};

class DFlash2 {
  public:
    // Load a .q4df weights file (convert/q4dflash2.py) paired with target `main` (kept alive by caller).
    static std::unique_ptr<DFlash2> load(const q4::Model &main, const std::string &path,
                                         const DFlash2Options &options, std::string &err);
    ~DFlash2();
    DFlash2(const DFlash2 &) = delete;
    DFlash2 &operator=(const DFlash2 &) = delete;

    const DFlash2Config &config() const;
    const std::vector<int> &target_layer_ids() const;
    int vocab() const;
    int block_size() const;
    int sliding_window() const;
    size_t row_bytes() const;       // bytes per token of FP16 draft KV across all layers (5,120 B on real model)
    size_t device_bytes() const;    // weights (excl. shared lm_head) + KV cache + scratch

    // Reset context length to 0 (no rows).
    const char *reset();
    // Committed target context rows (== main model tokens() when in step; -1 when out of step).
    int64_t rows() const;
    // Mark out of step when main model truncates/rewinds without DFlash2Part restore (t == 0 resets cleanly).
    const char *truncate(int64_t t);

    // Append n >= 1 committed target aux hidden vectors from device memory: aux_dev [n][num_taps][hidden] float32.
    // Synchronizes stream before returning so caller may immediately reuse aux_dev.
    const char *append_context(const float *aux_dev, int n);

    // Draft k (1 .. block_size - 1) greedy tokens after `anchor` using committed context [0 .. rows()).
    // Does not mutate committed KV cache (rows() unchanged).
    const char *draft(int32_t anchor, int k, int32_t *drafts);

    // ---- snapshots (ring-aware; live window is [max(0, rows() - sliding_window()), rows())) ----
    size_t light_bytes(bool with_cache_rows = false) const;
    const char *save_light(std::vector<uint8_t> &out, bool with_cache_rows = false) const;
    const char *load_light(const uint8_t *in, size_t n, bool with_cache_rows = false);

    // Cache rows for token range [from, to): clamps to [max(0, from), to); caller ensures [from, to) is live in ring.
    size_t cache_rows_bytes(int64_t from, int64_t to) const;
    const char *save_cache_rows(int64_t from, int64_t to, uint8_t *out) const;
    const char *load_cache_rows(int64_t from, int64_t to, const uint8_t *in);
    const char *load_cache_rows_slice(int64_t block_from, int64_t block_to, int64_t use_from, int64_t use_to, const uint8_t *in);

    struct Impl;

  private:
    DFlash2();
    std::unique_ptr<Impl> impl_;
};

// DraftSource adapter for DFlash2 (q4g_decode.h).
// Unlike MTP, DFlash2 has zero waiting rows (rows() == main tokens()) and produces all k <= 7 drafts in one parallel
// pass: plan() sets cost_ms[0] = pass_ms and cost_ms[1..k-1] = 0.0.
class DFlash2Source : public DraftSource {
  public:
    static constexpr double kBoardPassMs = 5.23;
    explicit DFlash2Source(DFlash2 *df, int max_drafts = MAX_DRAFTS, double pass_ms = kBoardPassMs)
        : df_(df), max_(max_drafts), pass_ms_(pass_ms) {}
    void reset() override {
        text_ = 0;
        anchor_ = -1;
    }
    const char *append(const int32_t *tokens, int n) override;
    void propose(int max, Drafts &out) override;
    void plan(int max, DraftPlan &out) override;
    bool available() const override;
    int64_t failures() const { return failures_; }
    int64_t proposals() const { return proposals_; }
    int64_t passes() const { return passes_; }
    double pass_ms() const { return pass_ms_; }
    const std::string &last_error() const { return error_; }

  private:
    DFlash2 *df_;
    int max_;
    double pass_ms_;
    int64_t text_ = 0, failures_ = 0, proposals_ = 0, passes_ = 0;
    int32_t anchor_ = -1;
    std::string error_;
};

// Tracks which prefix token KV rows currently reside in the DFlash2 sliding-window ring cache.
class DFlash2KnownRows {
  public:
    void clear() {
        tokens_.clear();
        rows_ = 0;
    }
    void set(const int32_t *tokens, int64_t n_tokens, int64_t rows);
    // Live range [lo, hi) of token positions currently valid in the ring for `tokens[0 .. n)` (hi <= n).
    void valid_range(const int32_t *tokens, int64_t n, int window, int64_t &lo, int64_t &hi) const;
    int64_t rows() const { return rows_; }

  private:
    std::vector<int32_t> tokens_;
    int64_t rows_ = 0;
};

// DFlash2 snapshot serialization for SnapshotTree & sequence swaps (mirrors MtpPart, distinct magic tags).
// Handles ring wraparound cleanly: only live rows in [max(0, t - sliding_window), t) are required or saved.
class DFlash2Part {
  public:
    static constexpr uint64_t kLight = 0x3130504c464434ull;   // "4DFLP01" (little-endian + NUL)
    static constexpr uint64_t kRows = 0x31305052464434ull;    // "4DFRP01"
    static constexpr uint64_t kTail = 0x31305054464434ull;    // "4DFTP01"
    static constexpr size_t kTailBytes = 16;

    static bool can_save(const DFlash2 &df, int64_t t);
    static size_t light_bytes(const DFlash2 &df, bool whole);
    static const char *save_light(const DFlash2 &df, int64_t t, bool whole, std::vector<uint8_t> &out);
    static int64_t rows_from(const DFlash2 &df, int64_t from);
    static size_t rows_bytes(const DFlash2 &df, int64_t from);
    static const char *save_rows(const DFlash2 &df, int64_t from, uint8_t *out);
    static void split(const uint8_t *p, size_t n, size_t &main_n, const uint8_t *&part, size_t &part_n);

    struct Block {
        const uint8_t *p;
        size_t n;
    };
    static bool restore(DFlash2 &df, const int32_t *tokens, int64_t t, const uint8_t *light, size_t light_n,
                        const std::vector<Block> &rows, DFlash2KnownRows &known, std::string &why);
};

}  // namespace q4g
