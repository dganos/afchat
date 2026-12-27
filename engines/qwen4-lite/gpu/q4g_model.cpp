// q4g_model.cpp: the whole model on the GPU path from the converted files (q4g_model.h).
#include "q4g_model.h"

#include <fcntl.h>
#include <unistd.h>

#if !defined(Q4G_EMU)
#if defined(__has_include) && __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define Q4G_HAVE_CUDA_RUNTIME_H 1
#else
#include <dlfcn.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

#include "q4_model.h"
#include "q4_ops.h"
#include "q4_tensor.h"
#include "q4g_host.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"
#include "q4g_state.h"
#include "q4g_step.h"
#include "q4g_tiles.h"
#include "q4g_wide.h"

namespace q4g {

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool query_cuda_mem_info(uint64_t &free_bytes, uint64_t &total_bytes) {
    free_bytes = 0;
    total_bytes = 0;
#if defined(Q4G_EMU)
    return false;
#elif defined(Q4G_HAVE_CUDA_RUNTIME_H)
    size_t fb = 0, tb = 0;
    if (::cudaMemGetInfo(&fb, &tb) != cudaSuccess || tb == 0) {
        (void)::cudaGetLastError();
        return false;
    }
    free_bytes = static_cast<uint64_t>(fb);
    total_bytes = static_cast<uint64_t>(tb);
    return true;
#else
    using Fn = int (*)(size_t *, size_t *);
    static Fn fn = reinterpret_cast<Fn>(::dlsym(RTLD_DEFAULT, "cudaMemGetInfo"));
    if (fn == nullptr) return false;
    size_t fb = 0, tb = 0;
    if (fn(&fb, &tb) != 0 || tb == 0) return false;
    free_bytes = static_cast<uint64_t>(fb);
    total_bytes = static_cast<uint64_t>(tb);
    return true;
#endif
}

uint64_t parse_vram_limit_bytes() {
    const char *v = std::getenv("Q4G_VRAM_LIMIT_MB");
    if (!v || !*v) return 0;
    char *end = nullptr;
    const double mb = std::strtod(v, &end);
    if (end == v || (*end != '\0' && *end != ' ') || !(mb > 0.0) || !std::isfinite(mb)) return 0;
    return static_cast<uint64_t>(mb * 1048576.0);
}

bool vram_log_enabled(uint64_t limit_bytes) {
#if !defined(Q4G_EMU)
    (void)limit_bytes;
    return true;
#else
    if (limit_bytes > 0 || std::getenv("Q4G_MEM_PROBE") != nullptr) return true;
    const char *v = std::getenv("Q4G_VRAM_LOG");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
#endif
}

// The phases of a call, when profiling is on: each mark closes the phase that ran since the mark before.
struct Phases {
    Profile *out = nullptr;   // nullptr: profiling is off
    std::chrono::steady_clock::time_point last;
    void start(Profile *profile) {
        out = profile;
        if (out == nullptr) return;
        out->clear();
        last = std::chrono::steady_clock::now();
    }
    void mark(const std::string &name) {
        if (out == nullptr) return;
        const auto now = std::chrono::steady_clock::now();
        out->emplace_back(name, std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
    }
    void add(const std::string &name, double ms) {
        if (out != nullptr) out->emplace_back(name, ms);
    }
};

// One table row to read: row `row` of `source`, decoded to `out`.
struct RowRead {
    const q4::RowSource *source;
    int64_t row;
    float *out;
};

// Reads the rows of a block: first the hint for all of them (posix_fadvise WILLNEED: the drive gets all reads at
// once), then the reads, by the caller alone or by the caller and `threads` threads that wait for work.
class RowReader {
  public:
    RowReader(int threads, bool advise) : advise_(advise) {
        for (int i = 0; i < threads; ++i) workers_.emplace_back([this] { serve(); });
    }
    ~RowReader() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread &t : workers_) t.join();
    }
    // False when a row cannot be read.
    bool read(const std::vector<RowRead> &job) {
        if (advise_)
            for (const RowRead &r : job) r.source->will_need(&r.row, 1);
        failed_ = false;
        if (workers_.empty() || job.size() < 2) {
            for (const RowRead &r : job) one(r);
            return !failed_;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            job_ = &job;
            next_ = 0;
            done_ = 0;
            ++generation_;
        }
        cv_.notify_all();
        work(job);
        while (done_.load() < job.size()) std::this_thread::yield();
        {
            std::lock_guard<std::mutex> lock(mu_);
            job_ = nullptr;   // no worker takes this job from now on
        }
        while (active_.load() != 0) std::this_thread::yield();   // and none is still inside it
        return !failed_;
    }

  private:
    void one(const RowRead &r) {
        std::string err;
        if (!r.source->read_rows(&r.row, 1, r.out, err)) failed_ = true;
    }
    void work(const std::vector<RowRead> &job) {
        for (size_t i = next_++; i < job.size(); i = next_++) {
            one(job[i]);
            ++done_;
        }
    }
    void serve() {
        uint64_t seen = 0;
        for (;;) {
            const std::vector<RowRead> *job = nullptr;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return stop_ || (generation_ != seen && job_ != nullptr); });
                if (stop_) return;
                seen = generation_;
                job = job_;
                ++active_;
            }
            work(*job);
            --active_;
        }
    }
    bool advise_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    const std::vector<RowRead> *job_ = nullptr;
    uint64_t generation_ = 0;
    bool stop_ = false;
    std::atomic<size_t> next_{0}, done_{0};
    std::atomic<int> active_{0};
    std::atomic<bool> failed_{false};
};

}  // namespace

// The wide prompt steps (q4g_wide.h) of the model: built at their first use, one per size; their pinned inputs.
struct WideParts {
    std::unique_ptr<WideStep> owner;   // the step of the largest size: its buffers serve the steps of every size
    // (key, step) with the owner's buffers, the last used at the back; key = 2 * positions + (1: with the scores and
    // select nodes of the attention). At most `cap` of them: the one used longest ago goes (its graph with it).
    std::vector<std::pair<int, std::unique_ptr<WideStep>>> steps;
    bool owner_select = true;       // the owner has the scores and select nodes
    size_t cap = 8;
    float *h_pinned = nullptr;      // [prompt_block][hh]: the streams of the positions
    float *rows_pinned = nullptr;   // [n-gram layers][prompt_block][ple_dim]
    float *rows_dev = nullptr;      // the same in device memory
    int most = 0;                   // positions that the buffers above hold
    ~WideParts() {
        steps.clear();
        owner.reset();
        q4g_host_free(h_pinned);
        q4g_host_free(rows_pinned);
        q4g_dev_free(rows_dev);
    }
};

struct Model::Impl {
    std::unique_ptr<q4::Model> m;
    ModelOptions opt;
    ModelInfo info;
    StepShape shape{};
    std::vector<void *> dev_blocks;   // every device allocation of the weights and the n-gram buffers
    std::vector<LayerWeights> layers;
    std::vector<DeltaWeights> deltas;
    std::vector<AttnWeights> attns;
    HeadWeights head = {};
    std::vector<int32_t> ctx;          // [ngram_ctx + MAX_VEC]: the last ngram_ctx tokens, then the block
    int64_t n_tokens = 0;
    std::vector<uint8_t> chunk;
    bool profiling = false;
    Profile profile;
    std::unique_ptr<RowReader> reader;

    // ---- the path of one step for all layers ----
    std::unique_ptr<SeqState> state;
    std::vector<PleWeights> ple_w;     // per n-gram layer, device memory (rows and ring included)
    std::vector<int> ple_of_layer;     // per layer: the index of its n-gram layer, or -1
    std::unique_ptr<Step> keep_steps[MAX_VEC + 1], open_steps[MAX_VEC + 1];
    std::unique_ptr<Step> fill_steps[MAX_VEC + 1];   // kept, without the final head and the argmax
    float *h_pinned = nullptr;         // [MAX_VEC][hh]: the streams of the block (the embedding row 4 times)
    float *rows_pinned = nullptr;      // [n-gram layers][MAX_VEC][ple_dim]
    int32_t *out_pinned = nullptr;     // [MAX_VEC]: the argmax of every position
    float *rows_dev = nullptr;         // [n-gram layers][MAX_VEC][ple_dim]
    std::vector<int32_t> pending_tokens;   // the block of the last eval_block, while it is pending
    std::vector<int32_t> history;          // the token ids of the kept sequence
    KeptRowsHook hook;                     // the draft module (set_kept_rows_hook)
    AuxTapHook aux_hook;                   // DFlash2 target hidden-state tap (set_aux_tap_hook)
    float *aux_step_dev = nullptr;         // [MAX_VEC][tap_layers][hidden] device buffer
    size_t aux_step_cap = 0;
    float *aux_wide_dev = nullptr;         // [wide->most][tap_layers][hidden] device buffer
    size_t aux_wide_cap = 0;
    std::vector<int32_t> pending_argmax;   // the argmax of every position of the pending block
    Step *last_head = nullptr;             // the last step that ran the head (Model::last_rows)
    int last_head_n = 0;
    std::vector<int32_t> last_head_argmax;
    int32_t fill_next = -1;                // eval: the token after a block of the prompt without the head
    // A light snapshot at t tokens (q4g_model.h, set_snapshots): the SeqState without the growing cache rows,
    // the n-gram rings, the context of the hash.
    struct Snap {
        int64_t t = 0;
        std::vector<uint8_t> state;
        std::vector<float> rings;
        std::vector<int32_t> ctx;
    };
    std::vector<Snap> snaps;               // in the order of t
    int snap_every = 0, snap_keep = 0;
    q4g_marks *marks = nullptr;        // profiling: the launches of a step
    mutable uint8_t *light_stage = nullptr;
    mutable size_t light_stage_cap = 0;
    mutable void *wide_arena = nullptr;
    mutable size_t wide_arena_cap = 0;
    mutable int wide_arena_max_pos = 0;
    mutable int wide_max_cap = WIDE_MAX_POS;
    mutable size_t wide_rows_dev_bytes = 0;
    mutable bool wide_arena_borrowed = false;
    bool wide_arena_counted = false;
    bool snap_s_bf16 = false;
    uint64_t vram_limit_bytes = 0;
    uint64_t hw_free_at_start = 0;
    uint64_t hw_total_at_start = 0;
    bool have_hw_at_start = false;
    bool vram_limit_tripped = false;

    static constexpr uint64_t kTightHeadroomBytes = uint64_t(600) << 20;   // 600 MiB tight MIG slice threshold

    uint64_t step_only_device_bytes() const {
        const uint64_t arena_in_step = (wide_arena_counted && wide_arena_cap <= info.device_step_bytes) ? wide_arena_cap : 0;
        return (info.device_step_bytes - arena_in_step) + aux_step_cap;
    }

    uint64_t wide_only_device_bytes() const {
        return wide_arena_cap + wide_rows_dev_bytes + aux_wide_cap;
    }

    uint64_t engine_device_bytes() const {
        return info.device_weight_bytes + info.device_small_bytes + info.device_state_bytes +
               step_only_device_bytes() + wide_only_device_bytes() + info.device_draft_bytes;
    }

    uint64_t cuda_ctx_overhead_bytes() const {
        if (!have_hw_at_start || hw_total_at_start < hw_free_at_start) return 0;
        const uint64_t pre_used = hw_total_at_start - hw_free_at_start;
        // On a clean GPU or MIG slice, pre_used is this process's CUDA primary context (~170-450 MiB).
        // When a co-resident process or ballast helper holds >= 2 GiB, cap attributed context overhead at 250 MiB
        // (hw_free_at_start is queried after primary context creation and delta_hw tracks subsequent fatbin/graph growth).
        return pre_used < (uint64_t(2) << 30) ? pre_used : (uint64_t(250) << 20);
    }

    uint64_t used_against_limit_bytes(uint64_t hw_free_now, bool have_hw) const {
        const uint64_t eng = engine_device_bytes();
        if (!have_hw || !have_hw_at_start) return eng;
        const uint64_t delta_hw = hw_free_at_start > hw_free_now ? (hw_free_at_start - hw_free_now) : 0;
        return std::max(eng, delta_hw) + cuda_ctx_overhead_bytes();
    }

    bool effective_headroom(uint64_t &headroom, uint64_t &hw_free, uint64_t &hw_total) const {
        const bool have_hw = query_cuda_mem_info(hw_free, hw_total);
        bool bounded = false;
        uint64_t best = std::numeric_limits<uint64_t>::max();
        if (have_hw) {
            best = std::min(best, hw_free);
            bounded = true;
        }
        if (vram_limit_bytes > 0) {
            const uint64_t used = used_against_limit_bytes(hw_free, have_hw);
            const uint64_t soft_free = vram_limit_bytes > used ? (vram_limit_bytes - used) : 0;
            best = std::min(best, soft_free);
            bounded = true;
        }
        headroom = bounded ? best : 0;
        return bounded;
    }

    void refresh_vram_info() {
        uint64_t headroom = 0, hw_free = 0, hw_total = 0;
        const bool bounded = effective_headroom(headroom, hw_free, hw_total);
        info.device_wide_arena_bytes = wide_arena_cap;
        info.wide_arena_pos = wide_arena_max_pos;
        info.vram_free_bytes = bounded ? headroom : 0;
        if (vram_limit_bytes > 0 && hw_total > 0) info.vram_total_bytes = std::min(vram_limit_bytes, hw_total);
        else if (vram_limit_bytes > 0) info.vram_total_bytes = vram_limit_bytes;
        else info.vram_total_bytes = hw_total;
    }

    bool check_vram_budget(std::string &err) const {
        if (vram_limit_bytes == 0) return true;
        uint64_t hw_free = 0, hw_total = 0;
        const bool have_hw = query_cuda_mem_info(hw_free, hw_total);
        const uint64_t used = used_against_limit_bytes(hw_free, have_hw);
        if (used > vram_limit_bytes) {
            char buf[192];
            std::snprintf(buf, sizeof buf,
                          "VRAM budget exceeded: %.1f MiB used > Q4G_VRAM_LIMIT_MB=%.1f MiB",
                          static_cast<double>(used) / 1048576.0, static_cast<double>(vram_limit_bytes) / 1048576.0);
            err = buf;
            return false;
        }
        return true;
    }

    uint64_t estimate_wide_total_bytes(int pos) const {
        if (pos <= 0 || !m) return 0;
        const size_t arena_b = WideStep::shared_arena_bytes(shape, pos);
        const size_t rows_b = ple_w.size() * static_cast<size_t>(pos) * static_cast<size_t>(m->hp.ple_dim) * sizeof(float);
        const size_t priv_b = static_cast<size_t>(pos) * static_cast<size_t>(m->hp.hh()) * sizeof(float) + (size_t(2) << 20);
        const size_t taps = !aux_hook.tap_layers.empty() ? aux_hook.tap_layers.size() : size_t(0);
        const size_t aux_b = taps * static_cast<size_t>(pos) * static_cast<size_t>(m->hp.hidden) * sizeof(float);
        return static_cast<uint64_t>(arena_b + rows_b + priv_b + aux_b);
    }

    void ensure_wide_arena(int need_pos = 0) {
        if (opt.twins || opt.block != MAX_VEC || prompt_block <= 0) return;
        const int desired = std::min(WIDE_MAX_POS, std::max(need_pos, std::max(prompt_block, std::min(WIDE_MAX_POS, 512))));
        const size_t desired_bytes = WideStep::shared_arena_bytes(shape, desired);
        if (desired_bytes == 0) return;
        if (wide_arena != nullptr && (wide_arena_cap >= desired_bytes || wide_arena_borrowed || desired >= wide_max_cap) &&
            need_pos <= wide_arena_max_pos)
            return;

        uint64_t headroom = 0, hw_free = 0, hw_total = 0;
        const bool bounded = effective_headroom(headroom, hw_free, hw_total);
        // Reclaimable wide allocations already included in current VRAM usage.
        const uint64_t owned_wide = (wide && wide->owner) ? wide->owner->owned_device_bytes() : 0;
        const uint64_t avail_for_wide = bounded ? (headroom + wide_only_device_bytes() + owned_wide) : 0;

        int target = desired;
        if (bounded) {
            // Auto-downsize 512 -> 256 -> 128 when remaining VRAM headroom is tight (< 600 MiB) or cannot fit 512
            // with safety margin for WideStep buffers + CUDA graph instantiation.
            const int cands[] = {512, 256, 128, 64, 32, 16};
            int picked = 0;
            for (int c : cands) {
                if (c > desired) continue;
                if (c > 256 && avail_for_wide < kTightHeadroomBytes) continue;
                const uint64_t margin = c >= 256 ? (uint64_t(48) << 20) : (uint64_t(16) << 20);
                if (estimate_wide_total_bytes(c) + margin <= avail_for_wide) {
                    picked = c;
                    break;
                }
            }
            if (picked == 0 && estimate_wide_total_bytes(128) <= avail_for_wide) picked = std::min(desired, 128);
            target = picked;
        }

        if (wide_arena != nullptr && !wide_arena_borrowed) {
            if (wide_arena_counted && info.device_step_bytes >= wide_arena_cap) {
                info.device_step_bytes -= wide_arena_cap;
                wide_arena_counted = false;
            }
            q4g_dev_free(wide_arena);
            wide_arena = nullptr;
            wide_arena_cap = 0;
            wide_arena_max_pos = 0;
        }

        const int fallbacks[] = {target, 256, 128, 64, 32, 16};
        int allocated_pos = 0;
        for (int cand : fallbacks) {
            if (cand <= 0 || cand > target) continue;
            if (cand < 2 * MAX_VEC) continue;
            const size_t bytes = WideStep::shared_arena_bytes(shape, cand);
            if (bytes == 0) continue;
            if (vram_limit_bytes > 0) {
                uint64_t hf = 0, ht = 0;
                const bool hh = query_cuda_mem_info(hf, ht);
                const uint64_t used = used_against_limit_bytes(hf, hh);
                if (bytes > vram_limit_bytes || used > vram_limit_bytes - bytes) continue;
            }
            void *p = q4g_dev_alloc(bytes);
            if (p == nullptr) continue;
            if (!q4g_dev_zero(p, bytes)) {
                q4g_dev_free(p);
                continue;
            }
            wide_arena = p;
            wide_arena_cap = bytes;
            wide_arena_max_pos = cand;
            allocated_pos = cand;
            break;
        }

        if (allocated_pos == 0) {
            // Even 16-pos wide arena could not fit: disable wide prompt steps cleanly so Step(8) runs without OOM.
            wide_max_cap = 0;
            prompt_block = 0;
            refresh_vram_info();
            if (vram_log_enabled(vram_limit_bytes)) {
                std::fprintf(stderr,
                             "[qwen4-lite vram] wide_arena disabled -> fallback block=%d (remaining headroom %.1f MiB)\n",
                             opt.block, static_cast<double>(avail_for_wide) / 1048576.0);
            }
            return;
        }

        if (allocated_pos < desired) {
            wide_max_cap = allocated_pos;
            if (prompt_block > allocated_pos) prompt_block = allocated_pos;
            if (vram_log_enabled(vram_limit_bytes)) {
                std::fprintf(stderr,
                             "[qwen4-lite vram] tight VRAM headroom (%.1f MiB): auto-downsized wide_arena %d -> %d positions (%.1f MiB, prompt_block=%d)\n",
                             static_cast<double>(avail_for_wide) / 1048576.0, desired, allocated_pos,
                             static_cast<double>(wide_arena_cap) / 1048576.0, prompt_block);
            }
        }
        refresh_vram_info();
    }

    ~Impl() {
        join_ahead();
        wide.reset();
        head_step.reset();
        for (auto &step : open_steps) step.reset();
        for (auto &step : fill_steps) step.reset();
        for (int i = 0; i <= MAX_VEC; ++i)
            if (i != opt.block) keep_steps[i].reset();
        keep_steps[opt.block].reset();
        state.reset();   // steps and states before the weights and pinned buffers they point to
        q4g_dev_free(aux_step_dev);
        q4g_dev_free(aux_wide_dev);
        q4g_dev_free(wide_arena);
        for (void *p : dev_blocks) q4g_dev_free(p);
        q4g_host_free(h_pinned);
        q4g_host_free(rows_pinned);
        q4g_host_free(out_pinned);
        q4g_host_free(light_stage);
        q4g_marks_free(marks);
    }

    uint8_t *pool_cur = nullptr;
    size_t pool_rem = 0;
    size_t pool_planned_rem = 0;

    static size_t align256(size_t n) {
        const size_t b = std::max<size_t>(n, 1);
        return (b + 255u) & ~size_t(255u);
    }

    bool reserve_pool(size_t total_bytes, std::string &err) {
        if (total_bytes == 0) return true;
        const size_t aligned = align256(total_bytes);
        if (vram_limit_bytes > 0) {
            uint64_t hw_free = 0, hw_total = 0;
            const bool have_hw = query_cuda_mem_info(hw_free, hw_total);
            const uint64_t used = used_against_limit_bytes(hw_free, have_hw);
            if (aligned > vram_limit_bytes || used > vram_limit_bytes - aligned) {
                vram_limit_tripped = true;
                err = "VRAM budget exceeded (Q4G_VRAM_LIMIT_MB=" + std::to_string(vram_limit_bytes / 1048576) +
                      " MiB) while reserving contiguous weight pool (" + std::to_string(aligned / 1048576) + " MiB)";
                return false;
            }
        }
        pool_planned_rem = aligned;
        void *p = q4g_dev_alloc(aligned);
        if (p != nullptr) {
            dev_blocks.push_back(p);
            pool_cur = static_cast<uint8_t *>(p);
            pool_rem = aligned;
        }
        return true;
    }

    void *alloc(size_t bytes, uint64_t &counter) {
        const size_t aligned = align256(bytes);
        if (vram_limit_bytes > 0) {
            const uint64_t logical_used = engine_device_bytes() + cuda_ctx_overhead_bytes();
            if (bytes > vram_limit_bytes || logical_used > vram_limit_bytes - bytes) {
                vram_limit_tripped = true;
                return nullptr;
            }
        }
        if (aligned <= pool_rem) {
            void *p = pool_cur;
            pool_cur += aligned;
            pool_rem -= aligned;
            pool_planned_rem = pool_planned_rem >= aligned ? (pool_planned_rem - aligned) : 0;
            counter += bytes;
            return p;
        }
        // Fallback when contiguous multi-GiB pool falls back to slabs: 512 MiB slabs + exact-sized tail slab.
        static constexpr size_t kSlabBytes = size_t(512) << 20;
        size_t slab_bytes = aligned;
        if (pool_planned_rem > aligned) {
            slab_bytes = std::max(aligned, std::min(kSlabBytes, pool_planned_rem));
        }
        if (vram_limit_bytes > 0) {
            uint64_t hw_free = 0, hw_total = 0;
            const bool have_hw = query_cuda_mem_info(hw_free, hw_total);
            const uint64_t used = used_against_limit_bytes(hw_free, have_hw);
            if (slab_bytes > vram_limit_bytes || used > vram_limit_bytes - slab_bytes) {
                if (slab_bytes > aligned && aligned <= vram_limit_bytes && used <= vram_limit_bytes - aligned) {
                    slab_bytes = aligned;
                } else {
                    vram_limit_tripped = true;
                    return nullptr;
                }
            }
        }
        void *slab = q4g_dev_alloc(slab_bytes);
        if (slab == nullptr && slab_bytes > aligned) {
            slab_bytes = aligned;
            slab = q4g_dev_alloc(slab_bytes);
        }
        if (slab == nullptr) return nullptr;
        dev_blocks.push_back(slab);
        uint8_t *base = static_cast<uint8_t *>(slab);
        pool_cur = base + aligned;
        pool_rem = slab_bytes - aligned;
        pool_planned_rem = pool_planned_rem >= aligned ? (pool_planned_rem - aligned) : 0;
        counter += bytes;
        return base;
    }

    // A tensor of the weights file, whole, into device memory: pread in pieces, one upload per piece.
    const uint8_t *copy_tensor(const std::string &name, const q4::MatView &v, std::string &err) {
        const q4::File &f = *m->weights_file;
        const q4::TensorEntry *e = f.find(name);
        if (e == nullptr) {
            err = "the weights file has no tensor '" + name + "'";
            return nullptr;
        }
        if (v.base != f.data(*e)) {
            err = "tensor '" + name + "': its view does not start at its data";
            return nullptr;
        }
        uint8_t *dev = static_cast<uint8_t *>(alloc(e->data_bytes, info.device_weight_bytes));
        if (dev == nullptr) {
            if (vram_limit_tripped) {
                err = "VRAM budget exceeded (Q4G_VRAM_LIMIT_MB=" + std::to_string(vram_limit_bytes / 1048576) +
                      " MiB) while allocating tensor '" + name + "' (" + std::to_string(e->data_bytes) + " bytes)";
            } else {
                err = "no device memory for tensor '" + name + "' (" + std::to_string(e->data_bytes) + " bytes)";
            }
            return nullptr;
        }
        if (chunk.size() < opt.chunk_bytes) chunk.resize(opt.chunk_bytes);
        for (uint64_t done = 0; done < e->data_bytes;) {
            const size_t piece = static_cast<size_t>(std::min<uint64_t>(opt.chunk_bytes, e->data_bytes - done));
            const off_t at = static_cast<off_t>(e->data_offset + done);
            for (size_t got = 0; got < piece;) {
                const ssize_t r = ::pread(f.fd(), chunk.data() + got, piece - got, at + static_cast<off_t>(got));
                if (r <= 0) {
                    err = "the read of tensor '" + name + "' from the weights file failed";
                    return nullptr;
                }
                got += static_cast<size_t>(r);
            }
            if (!q4g_dev_upload(dev + done, chunk.data(), piece)) {
                err = "the upload of tensor '" + name + "' failed";
                return nullptr;
            }
#if defined(POSIX_FADV_DONTNEED)
            if (opt.drop_file_cache) (void)::posix_fadvise(f.fd(), at, static_cast<off_t>(piece), POSIX_FADV_DONTNEED);
#endif
            done += piece;
        }
        ++info.tensors;
        return dev;
    }

    // A tiled matrix (or bank) of the encoding that the node reads.
    const uint8_t *tiles(const std::string &name, const q4::MatView &v, uint8_t enc, std::string &err) {
        if (!err.empty()) return nullptr;
        if (v.enc != enc) {
            err = "tensor '" + name + "' has encoding " + std::string(q4::encoding_name(v.enc) ? q4::encoding_name(v.enc) : "?") +
                  "; the nodes read " + q4::encoding_name(enc) + " (policy tiles-v1)";
            return nullptr;
        }
        const size_t bytes = enc == q4::ENC_I4T ? i4t_bytes(static_cast<int>(v.rows), static_cast<int>(v.cols))
                                                : i8t_bytes(static_cast<int>(v.rows), static_cast<int>(v.cols));
        // A matrix record of the file is the tile data, padded to a multiple of 64 bytes (q4_tensor.cpp).
        if (bytes == 0 || v.mat_stride != (bytes + 63) / 64 * 64) {
            err = "tensor '" + name + "': its tile records do not have the size of q4g_tiles.h";
            return nullptr;
        }
        return copy_tensor(name, v, err);
    }
    const uint16_t *half(const std::string &name, const q4::MatView &v, std::string &err) {
        if (!err.empty()) return nullptr;
        if (v.enc != q4::ENC_F16 || v.n_mat != 1) {
            err = "tensor '" + name + "' has encoding " + std::string(q4::encoding_name(v.enc) ? q4::encoding_name(v.enc) : "?") +
                  "; the nodes read binary16 (f16, policy tiles-v1)";
            return nullptr;
        }
        return reinterpret_cast<const uint16_t *>(copy_tensor(name, v, err));
    }
    const float *floats(const std::vector<float> &v, std::string &err) {
        if (!err.empty()) return nullptr;
        const size_t bytes = std::max<size_t>(v.size(), 1) * sizeof(float);
        float *dev = static_cast<float *>(alloc(bytes, info.device_small_bytes));
        if (dev == nullptr || !q4g_dev_upload(dev, v.data(), v.size() * sizeof(float))) {
            err = vram_limit_tripped
                      ? ("VRAM budget exceeded (Q4G_VRAM_LIMIT_MB=" + std::to_string(vram_limit_bytes / 1048576) +
                         " MiB) while allocating a small tensor")
                      : "no device memory for a small tensor, or its upload failed";
            return nullptr;
        }
        return dev;
    }

    HcWeights hc(const std::string &p, const q4::HcW &w, bool inject, std::string &err) {
        HcWeights h = {};
        h.norm1p = floats(w.norm1p, err);
        h.down = tiles(p + "input_mix_weight_down.weight", w.down, q4::ENC_I8T, err);
        h.up = tiles(p + "input_mix_weight_up.weight", w.up, q4::ENC_I8T, err);
        h.inject = inject ? half(p + "block_inject_weight.weight", w.inject, err) : nullptr;
        return h;
    }

    const char *check_tokens(const int32_t *tokens, int n) const {
        if (tokens == nullptr || n < 1) return "at least one token is needed";
        for (int i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= m->hp.vocab) return "a token id is out of range";
        if (shape.attn.heads > 0 && n_tokens + n > shape.attn.max_tokens) return "the cache of the sequence has no room for these tokens";
        if (!pending_tokens.empty()) return "a block is pending: commit it first (commit(0) drops it)";
        return nullptr;
    }

    // The path of one step. head = false: a kept step without the final head, the argmax and its download.
    Step *step_for(int n, bool keep, std::string &err, bool with_head = true);
    const char *run(const int32_t *tok, int n, bool keep, int32_t *argmax_out, float *logits, bool all_logits,
                    bool with_head = true);
    // The prefix: the rings of the n-gram layers (device) to and from host memory, a snapshot after a step.
    size_t ring_floats() const {
        return static_cast<size_t>(ple_ring_rows(m->hp.ple_conv_k, m->hp.ple_dilation)) * static_cast<size_t>(m->hp.hh());
    }
    bool rings_down(std::vector<float> &out) const {
        out.resize(ple_w.size() * ring_floats());
        for (size_t p = 0; p < ple_w.size(); ++p)
            if (!q4g_dev_download(out.data() + p * ring_floats(), ple_w[p].ring, ring_floats() * sizeof(float))) return false;
        return true;
    }
    bool rings_up(const float *in) {
        for (size_t p = 0; p < ple_w.size(); ++p)
            if (!q4g_dev_upload(ple_w[p].ring, in + p * ring_floats(), ring_floats() * sizeof(float))) return false;
        return true;
    }
    const char *kept_tokens(const int32_t *tok, int k);   // history, snapshot
    const char *restore(const Snap &snap);
    // The wide prompt steps (ModelOptions::prompt_block): eval_wide runs the positions of `tokens` from i that the
    // path of blocks of MAX_VEC would run as steps without the head, in wide steps, and moves i past them.
    std::unique_ptr<WideParts> wide;
    int prompt_block = 0;   // ModelOptions::prompt_block, or what set_prompt_block set
    // select: with the scores and select nodes of the attention (needed when a position of the step has more than
    // `budget` complete groups; see WideStep::attn_select).
    WideStep *wide_for(int n, bool select, std::string &err);
    bool wide_select = true;   // false: every wide step has those nodes (Q4G_WIDE_SELECT=always)
    // head: the final head of the LAST position after the step (head_only), its argmax into *next_out and its logits
    // into `logits` (either may be nullptr); last_head is then the head step (one row).
    const char *run_wide(const int32_t *tok, int n, int32_t next_after, bool head = false, float *logits = nullptr,
                         int32_t *next_out = nullptr);
    // The end of a prompt in ONE wide step with the head of its last position (Model::eval), instead of a wide step
    // of the multiple of MAX_VEC and a step of the last 1..MAX_VEC positions with the head. Q4G_WIDE_TAIL=0: off.
    bool wide_tail = true;
    // Q4G_ROWS_AHEAD=1: the table rows of the wide step AFTER the one that runs are read by a thread while the device
    // computes (the same rows; a step whose tokens or n-gram context are not the announced ones reads its own).
    // The caller announces the next block in ahead_tok / ahead_n before run_wide, which takes the announcement.
    struct RowsAhead {
        std::thread worker;
        bool running = false, ok = false;
        std::vector<int32_t> context;   // the ngram_ctx tokens before the block, then its tokens
        std::vector<float> h, rows;     // [n][hidden]; [n-gram layers][n][ple_dim]
        int n = 0;
    };
    RowsAhead ahead;
    bool rows_ahead = true;
    const int32_t *ahead_tok = nullptr, *tail_tok = nullptr;   // tail_tok: the block after the last one of eval_wide
    int ahead_n = 0, tail_n = 0;
    void join_ahead() {
        if (ahead.worker.joinable()) ahead.worker.join();
        ahead.running = false;
    }
    void start_ahead(const int32_t *before, const int32_t *tok, int n);
    std::unique_ptr<Step> head_step;   // the final head and the argmax alone, one position: its h is copied in
    Step *head_only(std::string &err);
    // W: the end of the positions that run without the head (a multiple of MAX_VEC); after: the token after W.
    const char *eval_wide(const int32_t *tokens, int W, int32_t after, int &i);
    const char *build_wide(int n, bool select, const WideStep *share, std::unique_ptr<WideStep> &out, std::string &err);
};

Model::Model() : impl_(new Impl) {}
Model::~Model() = default;

int Model::vocab() const { return impl_->m->hp.vocab; }
int Model::n_layers() const { return impl_->m->hp.n_layers; }
int64_t Model::tokens() const { return impl_->n_tokens; }
const ModelInfo &Model::info() const { return impl_->info; }
const q4::Model &Model::core() const { return *impl_->m; }
int Model::pending() const { return static_cast<int>(impl_->pending_tokens.size()); }
void Model::set_profile(bool on) {
    impl_->profiling = on;
    if (!on) impl_->profile.clear();
    if (on && impl_->marks == nullptr) impl_->marks = q4g_marks_new(2);
}
const Profile &Model::profile() const { return impl_->profile; }

namespace {

#define Q4G_STR_INNER(x) #x
#define Q4G_STR(x) Q4G_STR_INNER(x)

// ModelOptions::prompt_block: 0, or a multiple of MAX_VEC in 2 * MAX_VEC .. WIDE_MAX_POS.
const char *prompt_block_error(int positions) {
    if (positions == 0) return nullptr;
    if (positions < 2 * MAX_VEC || positions > WIDE_MAX_POS || positions % MAX_VEC != 0)
        return "prompt_block must be 0 or a multiple of 8 in 16.." Q4G_STR(Q4G_WIDE_MAX_POS);
    return nullptr;
}

}  // namespace

std::unique_ptr<Model> Model::load(const std::string &weights_path, const std::string &tables_path, const ModelOptions &options,
                                   std::string &err) {
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<Model> model(new Model());
    Impl &I = *model->impl_;
    I.opt = options;
    if (I.opt.legacy) {
        err = "bad options: legacy segmented path was removed";
        return nullptr;
    }
    if (I.opt.block < 1 || I.opt.block > MAX_VEC || I.opt.max_tokens < 1 || I.opt.chunk_bytes < 4096 ||
        (I.opt.cache_format != ATTN_F16 && I.opt.cache_format != ATTN_F32) || I.opt.read_threads < 0 || I.opt.read_threads > 64) {
        err = "bad options: block must be 1..8, max_tokens positive, chunk_bytes at least 4096, cache_format 0 or 1, read_threads 0..64";
        return nullptr;
    }
    if (const char *e = prompt_block_error(I.opt.prompt_block)) {
        err = std::string("bad options: ") + e;
        return nullptr;
    }
    I.prompt_block = I.opt.prompt_block;
    I.vram_limit_bytes = parse_vram_limit_bytes();
    I.have_hw_at_start = query_cuda_mem_info(I.hw_free_at_start, I.hw_total_at_start);
    if (const char *v = std::getenv("Q4G_WIDE_TAIL")) I.wide_tail = std::string(v) != "0";
    if (const char *v = std::getenv("Q4G_ROWS_AHEAD")) I.rows_ahead = std::string(v) != "0";
    if (const char *v = std::getenv("Q4G_WIDE_SELECT")) I.wide_select = std::string(v) != "always";
    if (const char *v = std::getenv("Q4G_SNAP_S_BF16")) I.snap_s_bf16 = v[0] != '\0' && std::string(v) != "0";
    I.m = q4::Model::load(weights_path, tables_path, false, err);
    if (!I.m) return nullptr;
    const q4::Model &m = *I.m;
    const q4::Hparams &hp = m.hp;
    I.info.weight_file_bytes = m.weights_file->file_bytes;

    // ---- the shape of the nodes ----
    if (hp.hc != STREAMS || hp.top_k != TOP_K || hp.norm_topk != 1) {
        err = "the GPU path serves models with 4 residual streams and 8 experts per position, routing weights renormalised";
        return nullptr;
    }
    int n_delta = 0, n_attn = 0;
    for (int t : hp.layer_type) (t == q4::LAYER_LINEAR ? n_delta : n_attn) += 1;
    StepShape &s = I.shape;
    s.hidden = hp.hidden;
    s.streams = hp.hc;
    s.rank = hp.hc_lowrank;
    s.experts = hp.n_experts;
    s.top_k = hp.top_k;
    s.width = hp.moe_inter;
    s.shared_width = hp.shared_inter;
    s.vocab = hp.vocab;
    s.eps = hp.eps;
    if (n_delta > 0) {
        s.delta = {hp.lin_hk, hp.lin_hv, hp.lin_dk, hp.lin_dv, hp.lin_conv_k};
        s.gate_sigmoid = hp.lin_gate_sigmoid;
    } else {
        s.delta = {0, 0, 0, 0, 0};
        s.gate_sigmoid = 0;
    }
    if (n_attn > 0) {
        const int R = hp.idx_ratio;
        const int max_tokens = (I.opt.max_tokens + R - 1) / R * R;
        s.attn = {hp.n_heads, hp.n_kv_heads, hp.head_dim, hp.rotary_dim / 2, hp.idx_heads, hp.idx_head_dim, R, hp.idx_budget / R, max_tokens};
        s.inv_freq = hp.inv_freq.data();
    }
    if (!m.ples.empty()) {
        s.ple_dim = hp.ple_dim;
        s.ple_taps = hp.ple_conv_k;
        s.ple_dilation = hp.ple_dilation;
    }
    if (const char *error = check_shape(s, I.opt.block)) {
        err = std::string("the GPU nodes do not serve this model: ") + error;
        return nullptr;
    }

    // ---- pre-reserve one contiguous 256B-aligned device pool for all weights & small tensors ----
    // Eliminates ~660 MiB of 2 MiB physical HBM3 page-tail rounding across ~650+ i8t/f16/f32 tensors on Hopper/Ada.
    {
        const size_t hh_sz = static_cast<size_t>(hp.hh());
        const size_t n_ple_sz = m.ples.size(), pdim_sz = static_cast<size_t>(hp.ple_dim);
        size_t pool_need = 0;
        const auto add_mat = [&](const q4::MatView &v) {
            pool_need += Impl::align256(static_cast<size_t>(v.n_mat) * static_cast<size_t>(v.mat_stride));
        };
        const auto add_vec = [&](const std::vector<float> &v) {
            pool_need += Impl::align256(std::max<size_t>(v.size(), 1) * sizeof(float));
        };
        const auto add_hc = [&](const q4::HcW &w, bool inject) {
            add_vec(w.norm1p);
            add_mat(w.down);
            add_mat(w.up);
            if (inject) add_mat(w.inject);
        };
        for (int i = 0; i < hp.n_layers; ++i) {
            const q4::LayerW &lw = m.layers[static_cast<size_t>(i)];
            add_hc(lw.attn_hc, true);
            if (lw.type == q4::LAYER_LINEAR) {
                add_mat(lw.lin.in_qkv);
                add_mat(lw.lin.in_z);
                add_mat(lw.lin.in_a);
                add_mat(lw.lin.in_b);
                add_mat(lw.lin.out);
                add_vec(lw.lin.conv);
                add_vec(lw.lin.A_log);
                add_vec(lw.lin.dt_bias);
                add_vec(lw.lin.norm_w);
            } else {
                add_mat(lw.att.q);
                add_mat(lw.att.k);
                add_mat(lw.att.v);
                add_mat(lw.att.idx_qk);
                add_mat(lw.att.o);
                add_vec(lw.att.q_norm1p);
                add_vec(lw.att.k_norm1p);
                add_vec(lw.att.idx_q_norm1p);
                add_vec(lw.att.idx_k_norm1p);
            }
            add_hc(lw.mlp_hc, true);
            add_mat(lw.moe.router);
            add_mat(lw.moe.shared_gate);
            add_mat(lw.moe.sh_gate);
            add_mat(lw.moe.sh_up);
            add_mat(lw.moe.sh_down);
            add_mat(lw.moe.gate_up);
            add_mat(lw.moe.down);
        }
        add_hc(m.mixer, false);
        add_mat(m.lm_head);
        if (n_ple_sz > 0) {
            pool_need += Impl::align256(n_ple_sz * MAX_VEC * pdim_sz * sizeof(float));
        }
        const size_t ring_sz = std::max<size_t>(static_cast<size_t>(ple_ring_rows(hp.ple_conv_k, hp.ple_dilation)) * hh_sz, 1);
        for (size_t p = 0; p < n_ple_sz; ++p) {
            const q4::PleW &pw = m.ples[p];
            add_mat(pw.key_proj);
            add_mat(pw.value_proj);
            add_vec(pw.norm_key1p);
            add_vec(pw.norm_query1p);
            add_vec(pw.norm_conv1p);
            add_vec(pw.conv);
            pool_need += Impl::align256(ring_sz * sizeof(float));
        }
        if (!I.reserve_pool(pool_need, err)) return nullptr;
    }

    // ---- the weights, layer by layer ----
    I.layers.assign(static_cast<size_t>(hp.n_layers), LayerWeights{});
    I.deltas.assign(static_cast<size_t>(hp.n_layers), DeltaWeights{});
    I.attns.assign(static_cast<size_t>(hp.n_layers), AttnWeights{});
    err.clear();
    for (int i = 0; i < hp.n_layers && err.empty(); ++i) {
        const q4::LayerW &lw = m.layers[static_cast<size_t>(i)];
        const std::string p = "layers." + std::to_string(i) + ".";
        LayerWeights &L = I.layers[static_cast<size_t>(i)];
        L.attn_hc = I.hc(p + "attn_hyper_connection.", lw.attn_hc, true, err);
        if (lw.type == q4::LAYER_LINEAR) {
            const std::string q = p + "linear_attn.";
            DeltaWeights &d = I.deltas[static_cast<size_t>(i)];
            d.in_qkv = I.tiles(q + "in_proj_qkv.weight", lw.lin.in_qkv, q4::ENC_I8T, err);
            d.in_z = I.tiles(q + "in_proj_z.weight", lw.lin.in_z, q4::ENC_I8T, err);
            d.in_a = I.half(q + "in_proj_a.weight", lw.lin.in_a, err);
            d.in_b = I.half(q + "in_proj_b.weight", lw.lin.in_b, err);
            d.out = I.tiles(q + "out_proj.weight", lw.lin.out, q4::ENC_I8T, err);
            d.conv = I.floats(lw.lin.conv, err);
            d.a_log = I.floats(lw.lin.A_log, err);
            d.dt_bias = I.floats(lw.lin.dt_bias, err);
            d.norm_w = I.floats(lw.lin.norm_w, err);
        } else {
            const std::string q = p + "self_attn.";
            AttnWeights &a = I.attns[static_cast<size_t>(i)];
            a.q = I.tiles(q + "q_proj.weight", lw.att.q, q4::ENC_I8T, err);
            a.k = I.tiles(q + "k_proj.weight", lw.att.k, q4::ENC_I8T, err);
            a.v = I.tiles(q + "v_proj.weight", lw.att.v, q4::ENC_I8T, err);
            a.idx_qk = I.half(q + "indexer.index_qk_proj.weight", lw.att.idx_qk, err);
            a.o = I.tiles(q + "o_proj.weight", lw.att.o, q4::ENC_I8T, err);
            a.q_norm1p = I.floats(lw.att.q_norm1p, err);
            a.k_norm1p = I.floats(lw.att.k_norm1p, err);
            a.iq_norm1p = I.floats(lw.att.idx_q_norm1p, err);
            a.ik_norm1p = I.floats(lw.att.idx_k_norm1p, err);
        }
        L.mlp_hc = I.hc(p + "mlp_hyper_connection.", lw.mlp_hc, true, err);
        const std::string q = p + "mlp.";
        MoeWeights &w = L.moe;
        w.router = I.half(q + "gate.weight", lw.moe.router, err);
        w.shared_gate = I.half(q + "shared_expert_gate.weight", lw.moe.shared_gate, err);
        w.sh_gate = I.tiles(q + "shared_expert.gate_proj.weight", lw.moe.sh_gate, q4::ENC_I8T, err);
        w.sh_up = I.tiles(q + "shared_expert.up_proj.weight", lw.moe.sh_up, q4::ENC_I8T, err);
        w.sh_down = I.tiles(q + "shared_expert.down_proj.weight", lw.moe.sh_down, q4::ENC_I8T, err);
        w.gate_up_i8 = lw.moe.gate_up.enc == q4::ENC_I8T;   // the file decides per layer: i4t or i8t
        w.gate_up = I.tiles(q + "experts.gate_up_proj", lw.moe.gate_up, w.gate_up_i8 ? q4::ENC_I8T : q4::ENC_I4T, err);
        w.down_i8 = lw.moe.down.enc == q4::ENC_I8T;   // the file decides: i4t (tiles-v1) or i8t
        w.down = I.tiles(q + "experts.down_proj", lw.moe.down, w.down_i8 ? q4::ENC_I8T : q4::ENC_I4T, err);
        w.gate_up_stride = static_cast<size_t>(lw.moe.gate_up.mat_stride);
        w.down_stride = static_cast<size_t>(lw.moe.down.mat_stride);
    }
    if (err.empty()) {
        I.head.mixer = I.hc("hyper_connection_mixer.", m.mixer, false, err);
        I.head.lm_head = I.tiles("lm_head.weight", m.lm_head, q4::ENC_I8T, err);
    }
    if (!err.empty()) return nullptr;
    I.ctx.assign(static_cast<size_t>(hp.ngram_ctx()) + MAX_VEC, static_cast<int32_t>(hp.ple_eos));
    I.reader.reset(new RowReader(I.opt.read_threads, I.opt.read_advise));

    // ---- the n-gram layers: their weights, rows and rings ----
    const size_t hh = static_cast<size_t>(hp.hh()), n_ple = m.ples.size(), pdim = static_cast<size_t>(hp.ple_dim);
    I.ple_of_layer.assign(static_cast<size_t>(hp.n_layers), -1);
    I.ple_w.assign(n_ple, PleWeights{});
    if (n_ple > 0) {
        I.rows_dev = static_cast<float *>(I.alloc(n_ple * MAX_VEC * pdim * sizeof(float), I.info.device_small_bytes));
        I.rows_pinned = static_cast<float *>(q4g_host_alloc(n_ple * MAX_VEC * pdim * sizeof(float)));
        if (I.rows_dev == nullptr || I.rows_pinned == nullptr) {
            err = "no memory for the rows of the n-gram layers";
            return nullptr;
        }
        std::memset(I.rows_pinned, 0, n_ple * MAX_VEC * pdim * sizeof(float));
    }
    for (size_t p = 0; p < n_ple; ++p) {
        const q4::PleW &pw = m.ples[p];
        const std::string q = "layers." + std::to_string(pw.layer) + ".ple.";
        if (pw.key_proj.enc != q4::ENC_I8T || pw.value_proj.enc != q4::ENC_I8T) {
            err = "the n-gram layer " + std::to_string(pw.layer) + " has matrices that are not i8t (policy tiles-v1)";
            return nullptr;
        }
        PleWeights &w = I.ple_w[p];
        w.key_proj = I.tiles(q + "key_proj.weight", pw.key_proj, q4::ENC_I8T, err);
        w.value_proj = I.tiles(q + "value_proj.weight", pw.value_proj, q4::ENC_I8T, err);
        w.norm_key1p = I.floats(pw.norm_key1p, err);
        w.norm_query1p = I.floats(pw.norm_query1p, err);
        w.norm_conv1p = I.floats(pw.norm_conv1p, err);
        w.conv = I.floats(pw.conv, err);
        w.rows = I.rows_dev + p * MAX_VEC * pdim;
        const std::vector<float> zeros(static_cast<size_t>(ple_ring_rows(hp.ple_conv_k, hp.ple_dilation)) * hh, 0.f);
        w.ring = const_cast<float *>(I.floats(zeros, err));
        if (!err.empty()) return nullptr;
        I.ple_of_layer[static_cast<size_t>(pw.layer)] = static_cast<int>(p);
    }
    I.info.ple_on_gpu = n_ple > 0;
    std::vector<uint8_t>().swap(I.chunk);   // the last piece in host memory goes

    // ---- the state, the pinned buffers, the steps of eval ----
    StateShape ss = {};
    ss.delta = s.delta;
    ss.delta_layers = n_delta;
    ss.attn = s.attn;
    ss.attn_layers = n_attn;
    ss.cache_format = I.opt.cache_format;
    I.state.reset(new SeqState(ss, I.opt.twins));
    if (I.state->error() != nullptr) {
        err = std::string("the state of the sequence: ") + I.state->error();
        return nullptr;
    }
    for (const SeqState::Array &a : I.state->arrays()) {
        const uint64_t bytes = static_cast<uint64_t>(a.per_layer) * n_delta * sizeof(float);
        I.info.device_state_bytes += bytes;
        if (I.opt.twins) I.info.host_state_bytes += bytes;
    }
    for (const SeqState::CacheArray &a : I.state->cache_arrays()) {
        const uint64_t bytes = static_cast<uint64_t>(a.rows) * a.row_bytes * n_attn;
        I.info.device_state_bytes += bytes;
        if (I.opt.twins) I.info.host_state_bytes += bytes;
    }
    I.h_pinned = static_cast<float *>(q4g_host_alloc(MAX_VEC * hh * sizeof(float)));
    I.out_pinned = static_cast<int32_t *>(q4g_host_alloc(MAX_VEC * sizeof(int32_t)));
    if (I.h_pinned == nullptr || I.out_pinned == nullptr) {
        err = "no pinned host memory for the inputs and outputs of a block";
        return nullptr;
    }
    I.info.segments = 1;
    // Build opt.block first so keep_steps[opt.block] owns the shared Step scratch buffers when twins are off.
    for (int n : {I.opt.block, 1}) {
        Step *step = I.step_for(n, true, err);
        if (step == nullptr) return nullptr;
        (n == 1 ? I.info.nodes_block1 : I.info.nodes_blockN) = static_cast<int>(step->nodes().size());
    }
    // The steps of a prompt without the head (Model::eval), built now so that the first prompt does not wait.
    for (int n : {1, I.opt.block})
        if (I.step_for(n, true, err, false) == nullptr) return nullptr;
    if (!I.check_vram_budget(err)) return nullptr;
    if (I.opt.block == 1) I.info.nodes_blockN = 0;
    I.info.load_seconds = seconds_since(t0);
    I.refresh_vram_info();
    model->log_vram("load");
    return model;
}

// The step of n positions (keep: it keeps its block), built at its first use: copies of the streams and of the
// rows, the layers with their n-gram layers, the final head of every position, the argmax, the copy of the ids.
Step *Model::Impl::step_for(int n, bool keep, std::string &err, bool with_head) {
    if (!with_head && !keep) {
        err = "a step without the head keeps its block";
        return nullptr;
    }
    std::unique_ptr<Step> &slot = !with_head ? fill_steps[n] : keep ? keep_steps[n] : open_steps[n];
    if (slot) return slot.get();
    const q4::Hparams &hp = m->hp;
    const size_t hh = static_cast<size_t>(hp.hh()), pdim = static_cast<size_t>(hp.ple_dim), nn = static_cast<size_t>(n);
    const Step *owner = keep_steps[opt.block].get();
    const Step *share = (!opt.twins && owner != nullptr && n <= owner->n_pos()) ? owner : nullptr;
    std::unique_ptr<Step> step(new Step(shape, n, state.get(), keep, opt.twins, share, true));
    // The open steps of draft-and-verify read the state position after position (ModelOptions::exact_blocks).
    if (opt.exact_blocks && !keep && with_head) step->delta_sequential = true;
    if (aux_step_dev != nullptr && !aux_hook.tap_layers.empty())
        step->set_aux_tap(aux_step_dev, nullptr, aux_hook.tap_layers);
    const char *error = step->error();
    if (error == nullptr) error = step->add_upload("in.h", step->dev.h, nullptr, h_pinned, nn * hh * sizeof(float));
    for (size_t p = 0; p < ple_w.size() && error == nullptr; ++p)
        error = step->add_upload("in.rows", rows_dev + p * MAX_VEC * pdim, nullptr, rows_pinned + p * MAX_VEC * pdim, nn * pdim * sizeof(float));
    for (int i = 0; i < hp.n_layers && error == nullptr; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (ple_of_layer[k] >= 0) {
            const PleWeights &w = ple_w[static_cast<size_t>(ple_of_layer[k])];
            error = step->add_ple(w, w);
            if (error != nullptr) break;
        }
        // The weights of the nodes are device memory; the twins are never run (q4g_model.h).
        error = hp.layer_type[k] == q4::LAYER_LINEAR ? step->add_delta_layer(layers[k], layers[k], deltas[k], deltas[k])
                                                     : step->add_attn_layer(layers[k], layers[k], attns[k], attns[k]);
    }
    if (error == nullptr && !with_head) error = step->add_write();   // dev.h: the complete streams (the draft module)
    if (error == nullptr && with_head) error = step->add_final_head(this->head, this->head, 0, n);
    if (error == nullptr && with_head) error = step->add_argmax(0, n);
    if (error == nullptr && with_head)
        error = step->add_download("out.argmax", out_pinned, step->dev.argmax_index, nullptr, nn * sizeof(int32_t));
    if (error != nullptr) {
        err = std::string("the step of ") + std::to_string(n) + " position" + (n == 1 ? "" : "s") + (keep ? " (kept)" : "") +
              (with_head ? "" : " (no head)") + ": " + error;
        return nullptr;
    }
    info.device_step_bytes += step->owned_device_bytes();
    if (opt.twins)
        for (const Step::Buffer &b : step->buffers()) info.host_state_bytes += b.bytes;
    slot = std::move(step);
    return slot.get();
}

// One block on the step of n positions: rows, launch, one wait.
const char *Model::Impl::run(const int32_t *tok, int n, bool keep, int32_t *argmax_out, float *logits, bool all_logits,
                             bool with_head) {
    Phases ph;
    ph.start(profiling ? &profile : nullptr);
    std::string err;
    Step *step = step_for(n, keep, err, with_head);
    if (step == nullptr) {
        static thread_local std::string kept_error;
        kept_error = err;
        return kept_error.c_str();
    }
    ph.mark("step");
    const q4::Hparams &hp = m->hp;
    const size_t hh = static_cast<size_t>(hp.hh()), hid = static_cast<size_t>(hp.hidden), nn = static_cast<size_t>(n);
    const size_t pdim = static_cast<size_t>(hp.ple_dim), c = static_cast<size_t>(hp.ngram_ctx());
    // The rows: the embedding row of a token into stream 0 of its position, the rows of the n-gram layers.
    std::vector<RowRead> job;
    for (size_t b = 0; b < nn; ++b) job.push_back({&m->embed(), tok[b], h_pinned + b * hh});
    if (!m->ples.empty()) {
        std::memcpy(ctx.data() + c, tok, nn * sizeof(int32_t));
        const int n_heads = hp.ngram_heads();
        std::vector<int64_t> ids(nn * static_cast<size_t>(n_heads));
        for (size_t p = 0; p < m->ples.size(); ++p) {
            const q4::PleW &pw = m->ples[p];
            q4::ple_ngram_ids(hp, pw, ctx.data(), n, ids.data());
            float *rows = rows_pinned + p * MAX_VEC * pdim;
            for (size_t i = 0; i < ids.size(); ++i) job.push_back({pw.table, ids[i], rows + i * static_cast<size_t>(pw.head_dim)});
        }
    }
    ph.mark("hash");
    if (!reader->read(job)) return "a table row cannot be read";
    ph.mark("rows");
    for (size_t b = 0; b < nn; ++b)
        for (int st = 1; st < hp.hc; ++st) std::memcpy(h_pinned + b * hh + static_cast<size_t>(st) * hid, h_pinned + b * hh, hid * sizeof(float));
    ph.mark("stage");
    if (profiling) q4g_marks_set(marks, 0);
    if (const char *e = step->run_kernels()) return e;
    if (profiling) q4g_marks_set(marks, 1);
    ph.mark("launch");
    if (!q4g_stream_wait()) return "the wait for the device failed";
    ph.mark("wait");
    if (profiling) {
        float ms = 0;
        if (marks != nullptr && q4g_marks_read(marks, &ms)) ph.add("gpu", ms);
    }
    if (with_head) {
        std::memcpy(argmax_out, out_pinned, nn * sizeof(int32_t));
        last_head = step;
        last_head_n = n;
        last_head_argmax.assign(out_pinned, out_pinned + n);
    }
    if (logits != nullptr && with_head) {
        const size_t V = static_cast<size_t>(hp.vocab), first = all_logits ? 0 : nn - 1;
        if (!q4g_dev_download(logits, step->dev.logits + first * V, (nn - first) * V * sizeof(float))) return "the download of the logits failed";
        ph.mark("logits");
    }
    if (keep) {
        if (!m->ples.empty()) std::memmove(ctx.data(), ctx.data() + nn, c * sizeof(int32_t));
        n_tokens += n;
        if (const char *e = kept_tokens(tok, n)) return e;
        if (hook.rows) {   // the draft module: rows of the kept positions (q4g_mtp.h)
            int32_t next[MAX_VEC];
            for (int i = 0; i + 1 < n; ++i) next[i] = tok[i + 1];
            next[n - 1] = with_head ? out_pinned[n - 1] : fill_next;
            if (const char *e = hook.rows(step->dev.h, next, n, with_head)) return e;
        }
        if (aux_hook.rows && aux_step_dev != nullptr) {
            if (const char *e = aux_hook.rows(aux_step_dev, n)) return e;
        }
    } else {
        pending_tokens.assign(tok, tok + n);
        pending_argmax.assign(out_pinned, out_pinned + n);
    }
    ph.mark("finish");
    return nullptr;
}

// After the sequence kept k more tokens (n_tokens and ctx already moved): the history, and a light snapshot when
// the count reached a multiple of snap_every.
const char *Model::Impl::kept_tokens(const int32_t *tok, int k) {
    history.insert(history.end(), tok, tok + k);
    if (snap_every <= 0 || k == 0 || n_tokens % snap_every != 0) return nullptr;
    if (!snaps.empty() && snaps.back().t >= n_tokens) return nullptr;
    Snap snap;
    snap.t = n_tokens;
    if (!state->save_dev(snap.state, false) || !rings_down(snap.rings)) return "a snapshot of the state failed";
    snap.ctx.assign(ctx.begin(), ctx.begin() + m->hp.ngram_ctx());
    snaps.push_back(std::move(snap));
    while (static_cast<int>(snaps.size()) > snap_keep) {
        // The snapshot whose loss leaves the smallest gap; never the newest.
        size_t drop = 0;
        int64_t best = -1;
        for (size_t i = 0; i + 1 < snaps.size(); ++i) {
            const int64_t gap = snaps[i + 1].t - (i == 0 ? 0 : snaps[i - 1].t);
            if (best < 0 || gap < best) {
                best = gap;
                drop = i;
            }
        }
        snaps.erase(snaps.begin() + static_cast<std::ptrdiff_t>(drop));
    }
    return nullptr;
}

// The sequence back to a light snapshot: its tokens are a prefix of the kept ones and the cache still holds them.
const char *Model::Impl::restore(const Snap &snap) {
    const int64_t t = snap.t;
    if (t > n_tokens || !pending_tokens.empty()) return "a snapshot after the kept sequence cannot be restored";
    if (!state->load_dev(snap.state, false) || !rings_up(snap.rings.data())) return "the restore of a snapshot failed";
    std::copy(snap.ctx.begin(), snap.ctx.end(), ctx.begin());
    n_tokens = t;
    last_head = nullptr;
    last_head_n = 0;
    history.resize(static_cast<size_t>(t));
    while (!snaps.empty() && snaps.back().t > t) snaps.pop_back();
    if (hook.cut)
        if (const char *e = hook.cut(t)) return e;
    if (aux_hook.cut)
        if (const char *e = aux_hook.cut(t)) return e;
    return nullptr;
}

const char *Model::reset() {
    Impl &I = *impl_;
    I.join_ahead();
    if (!I.state->reset()) return "the reset of the state of the sequence failed";
    // The rings: rows of tokens < 0 are never read; zeros anyway, so that a reset sequence has the bytes of
    // a new one.
    const q4::Hparams &hp = I.m->hp;
    const std::vector<float> zeros(static_cast<size_t>(ple_ring_rows(hp.ple_conv_k, hp.ple_dilation)) * hp.hh(), 0.f);
    for (const PleWeights &w : I.ple_w)
        if (!q4g_dev_upload(w.ring, zeros.data(), zeros.size() * sizeof(float))) return "the reset of the n-gram rings failed";
    std::fill(I.ctx.begin(), I.ctx.end(), static_cast<int32_t>(I.m->hp.ple_eos));
    I.last_head = nullptr;
    I.last_head_n = 0;
    I.n_tokens = 0;
    I.pending_tokens.clear();
    I.history.clear();
    I.snaps.clear();
    if (I.hook.cut)
        if (const char *e = I.hook.cut(0)) return e;
    if (I.aux_hook.cut)
        if (const char *e = I.aux_hook.cut(0)) return e;
    return nullptr;
}

void Model::set_kept_rows_hook(KeptRowsHook hook) { impl_->hook = std::move(hook); }

void Model::set_aux_tap_hook(AuxTapHook hook) {
    Impl &I = *impl_;
    const bool same_taps = I.aux_hook.tap_layers == hook.tap_layers &&
                           ((bool)I.aux_hook.rows == (bool)hook.rows);
    I.aux_hook = std::move(hook);
    if (same_taps) return;
    // Rebuild cached steps so aux_tap nodes are added (or removed) cleanly.
    I.join_ahead();
    I.wide.reset();
    I.wide_rows_dev_bytes = 0;
    I.wide_arena_counted = false;
    I.head_step.reset();
    for (auto &step : I.open_steps) step.reset();
    for (auto &step : I.fill_steps) step.reset();
    for (int i = 0; i <= MAX_VEC; ++i)
        if (i != I.opt.block) I.keep_steps[i].reset();
    I.keep_steps[I.opt.block].reset();
    I.info.device_step_bytes = 0;
    I.last_head = nullptr;
    I.last_head_n = 0;
    if (!I.aux_hook.tap_layers.empty() && I.aux_hook.rows) {
        const size_t need = static_cast<size_t>(MAX_VEC) * I.aux_hook.tap_layers.size() * static_cast<size_t>(I.m->hp.hidden) * sizeof(float);
        if (I.aux_step_cap < need) {
            q4g_dev_free(I.aux_step_dev);
            I.aux_step_dev = static_cast<float *>(q4g_dev_alloc(need));
            I.aux_step_cap = I.aux_step_dev != nullptr ? need : 0;
        }
    } else {
        q4g_dev_free(I.aux_step_dev);
        I.aux_step_dev = nullptr;
        I.aux_step_cap = 0;
        q4g_dev_free(I.aux_wide_dev);
        I.aux_wide_dev = nullptr;
        I.aux_wide_cap = 0;
    }
    // Keep keep_steps[opt.block] built first so smaller steps share its buffers.
    std::string err;
    (void)I.step_for(I.opt.block, true, err);
}

const char *Model::embed_row(int32_t token, float *out_host) const {
    const Impl &I = *impl_;
    if (out_host == nullptr || token < 0 || token >= I.m->hp.vocab) return "embed_row: bad token or output";
    const int64_t row = static_cast<int64_t>(token);
    std::string err;
    if (!I.m->embed().read_rows(&row, 1, out_host, err)) return "embed_row: read failed";
    return nullptr;
}
const uint8_t *Model::lm_head_dev() const { return impl_->head.lm_head; }
void *Model::wide_arena_dev() const {
    const_cast<Impl &>(*impl_).ensure_wide_arena();
    if (impl_->wide_arena != nullptr) impl_->wide_arena_borrowed = true;
    return impl_->wide_arena;
}
size_t Model::wide_arena_bytes() const {
    const_cast<Impl &>(*impl_).ensure_wide_arena();
    return impl_->wide_arena_cap;
}

void Model::set_draft_device_bytes(uint64_t bytes) {
    impl_->info.device_draft_bytes = bytes;
    impl_->refresh_vram_info();
}

bool Model::check_vram_limit(std::string &err) const {
    return impl_->check_vram_budget(err);
}

void Model::prepare_wide_arena() {
    impl_->ensure_wide_arena(impl_->prompt_block);
    impl_->refresh_vram_info();
}

std::string Model::vram_summary(const char *stage) const {
    const Impl &I = *impl_;
    uint64_t headroom = 0, hw_free = 0, hw_total = 0;
    const bool have_hw = query_cuda_mem_info(hw_free, hw_total);
    const bool bounded = I.effective_headroom(headroom, hw_free, hw_total);
    const auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };
    const uint64_t step_b = I.step_only_device_bytes();
    const uint64_t wide_b = I.wide_only_device_bytes();
    const uint64_t total_disp = (I.vram_limit_bytes > 0 && hw_total > 0) ? std::min(I.vram_limit_bytes, hw_total)
                                : (I.vram_limit_bytes > 0)               ? I.vram_limit_bytes
                                                                         : hw_total;
    char buf[512];
    int n = std::snprintf(buf, sizeof buf,
                          "[qwen4-lite vram] %s: weights=%.1f MiB small=%.1f MiB state=%.1f MiB step/wide_arena=%.1f/%.1f MiB",
                          stage ? stage : "load", mib(I.info.device_weight_bytes), mib(I.info.device_small_bytes),
                          mib(I.info.device_state_bytes), mib(step_b), mib(wide_b));
    if (I.wide_arena_max_pos > 0 && n > 0 && static_cast<size_t>(n) < sizeof buf) {
        n += std::snprintf(buf + n, sizeof buf - static_cast<size_t>(n), " (wide_pos=%d)", I.wide_arena_max_pos);
    }
    if (n > 0 && static_cast<size_t>(n) < sizeof buf) {
        n += std::snprintf(buf + n, sizeof buf - static_cast<size_t>(n), " dflash2=%.1f MiB",
                           mib(I.info.device_draft_bytes));
    }
    if (bounded && n > 0 && static_cast<size_t>(n) < sizeof buf) {
        n += std::snprintf(buf + n, sizeof buf - static_cast<size_t>(n), " free/total=%.1f/%.1f MiB",
                           mib(headroom), mib(total_disp));
        if (I.vram_limit_bytes > 0 && have_hw) {
            (void)std::snprintf(buf + n, sizeof buf - static_cast<size_t>(n), " (hw=%.1f/%.1f MiB, limit=%.1f MiB)",
                                mib(hw_free), mib(hw_total), mib(I.vram_limit_bytes));
        } else if (I.vram_limit_bytes > 0) {
            (void)std::snprintf(buf + n, sizeof buf - static_cast<size_t>(n), " (limit=%.1f MiB)", mib(I.vram_limit_bytes));
        }
    } else if (n > 0 && static_cast<size_t>(n) < sizeof buf) {
        (void)std::snprintf(buf + n, sizeof buf - static_cast<size_t>(n), " free/total=emu/unbounded");
    }
    return std::string(buf);
}

void Model::log_vram(const char *stage) const {
    if (!vram_log_enabled(impl_->vram_limit_bytes)) return;
    const std::string line = vram_summary(stage);
    std::fprintf(stderr, "%s\n", line.c_str());
}

const char *Model::eval(const int32_t *tokens, int n, float *logits, int32_t *next) {
    Impl &I = *impl_;
    if (const char *error = I.check_tokens(tokens, n)) return error;
    int32_t ids[MAX_VEC];
    int i = 0;
    int W = (n - 1) / MAX_VEC * MAX_VEC;   // the positions before the last step (with the head)
    if (!I.opt.twins && I.opt.block == MAX_VEC && I.prompt_block > 0 && I.wide_arena == nullptr &&
        n >= std::max(I.opt.prompt_min, 2 * MAX_VEC)) {
        I.ensure_wide_arena(I.prompt_block);
    }
    // The wide tail: the last positions (up to prompt_block of them, any count) in one wide step that ends with the
    // head of the last position. Not with the snapshots of set_snapshots (they fall at multiples inside a step).
    const bool tail = I.wide_tail && I.opt.block == MAX_VEC && I.prompt_block > 0 && I.snap_every <= 0 &&
                      n >= std::max(I.opt.prompt_min, 2 * MAX_VEC);
    if (tail) {
        const int last = (n - 1) % I.prompt_block + 1;   // the positions of the last wide step
        const int full = n - last;                        // a multiple of prompt_block: full wide steps
        // A last step of up to MAX_VEC positions after full wide steps stays the step of run() with the head.
        if (full == 0 || last > MAX_VEC) {
            if (full > 0) {
                I.tail_tok = tokens + full, I.tail_n = last;   // the block after the full steps: its rows can be read ahead
                const char *error = I.eval_wide(tokens, full, tokens[full], i);
                I.tail_tok = nullptr, I.tail_n = 0;
                if (error != nullptr) return error;
            }
            if (i != full) return "the wide steps before the tail did not run";
            int32_t id = -1;
            if (const char *error = I.run_wide(tokens + full, last, -1, true, logits, &id)) return error;
            if (next != nullptr) *next = id;
            return nullptr;
        }
    }
    if (const char *error = I.eval_wide(tokens, W, W < n ? tokens[W] : -1, i)) return error;   // in wide steps, when on
    for (; i < n;) {
        // The last positions of a prompt that do not fill a block go in one step of their own size (a block of 1
        // to 7), not one position at a time: for 7 positions about 75 ms instead of 7 steps of 27 ms.
        const int m = n - i >= I.opt.block ? I.opt.block : I.opt.block == MAX_VEC ? n - i : 1;
        const bool last = i + m == n;
        // Only the last step needs the head: the others are steps without it (the same state bits).
        I.fill_next = last ? -1 : tokens[i + m];
        if (const char *error = I.run(tokens + i, m, true, ids, last ? logits : nullptr, false, last)) return error;
        if (last && next != nullptr) *next = ids[m - 1];
        i += m;
    }
    return nullptr;
}

const char *Model::eval_more(const int32_t *tokens, int n, int32_t next) {
    Impl &I = *impl_;
    if (n < MAX_VEC || n % MAX_VEC != 0) return "eval_more takes a multiple of MAX_VEC tokens";
    if (next < 0 || next >= vocab()) return "the next token of eval_more is outside the vocabulary";
    if (const char *error = I.check_tokens(tokens, n)) return error;
    int32_t ids[MAX_VEC];
    int i = 0;
    if (const char *error = I.eval_wide(tokens, n, next, i)) return error;   // in wide steps, when on
    for (; i < n;) {   // as eval, every step without the head (n is a multiple of block when block divides 8)
        const int m = n - i >= I.opt.block ? I.opt.block : 1;
        I.fill_next = i + m < n ? tokens[i + m] : next;
        if (const char *error = I.run(tokens + i, m, true, ids, nullptr, false, false)) return error;
        i += m;
    }
    return nullptr;
}

const char *Model::eval_block(const int32_t *tokens, int n, int32_t *argmax_out, bool keep, float *logits) {
    Impl &I = *impl_;
    if (n < 1 || n > MAX_VEC) return "a block has 1..MAX_VEC tokens";
    if (argmax_out == nullptr) return "eval_block needs argmax_out";
    if (const char *error = I.check_tokens(tokens, n)) return error;
    return I.run(tokens, n, keep, argmax_out, logits, true);
}

int Model::last_rows() const { return impl_->last_head != nullptr ? impl_->last_head_n : 0; }

int32_t Model::last_argmax(int i) const {
    const Impl &I = *impl_;
    return I.last_head != nullptr && i >= 0 && i < I.last_head_n ? I.last_head_argmax[static_cast<size_t>(i)] : -1;
}

const char *Model::last_logits(int i, float *out) const {
    const Impl &I = *impl_;
    if (I.last_head == nullptr || i < 0 || i >= I.last_head_n || out == nullptr) return "no logits of that position";
    const size_t V = static_cast<size_t>(I.m->hp.vocab);
    if (!q4g_dev_download(out, I.last_head->dev.logits + static_cast<size_t>(i) * V, V * sizeof(float)))
        return "the download of the logits failed";
    return nullptr;
}

const char *Model::commit(int k) {
    Impl &I = *impl_;
    const int n = static_cast<int>(I.pending_tokens.size());
    if (n == 0) return "no block is pending";
    if (k < 0 || k > n) return "commit keeps 0 .. n positions of the pending block";
    if (const char *error = I.state->commit_kernels(k)) return error;
    const q4::Hparams &hp = I.m->hp;
    if (!I.m->ples.empty() && k > 0) {
        // The context of the hash: the last ngram_ctx tokens of (context, the first k tokens of the block).
        const size_t c = static_cast<size_t>(hp.ngram_ctx());
        std::memcpy(I.ctx.data() + c, I.pending_tokens.data(), static_cast<size_t>(k) * sizeof(int32_t));
        std::memmove(I.ctx.data(), I.ctx.data() + k, c * sizeof(int32_t));
    }
    I.n_tokens += k;
    std::vector<int32_t> kept(I.pending_tokens.begin(), I.pending_tokens.begin() + k);
    I.pending_tokens.clear();
    if (const char *e = I.kept_tokens(kept.data(), k)) return e;
    if (k > 0 && I.hook.rows) {   // the draft module: rows of the kept positions of the open step (q4g_mtp.h)
        int32_t next[MAX_VEC];
        for (int i = 0; i + 1 < k; ++i) next[i] = kept[static_cast<size_t>(i) + 1];
        next[k - 1] = I.pending_argmax[static_cast<size_t>(k) - 1];
        if (const char *e = I.hook.rows(I.open_steps[n]->dev.h, next, k, true)) return e;
    }
    if (k > 0 && I.aux_hook.rows && I.aux_step_dev != nullptr) {
        if (const char *e = I.aux_hook.rows(I.aux_step_dev, k)) return e;
    }
    return nullptr;
}

// ---- the reuse of a prefix -------------------------------------------------------------------------------------

namespace {

constexpr char kStateMagic[8] = {'Q', '4', 'G', 'S', 'T', 'A', 'T', 'E'};
constexpr uint32_t kStateVersion = 1;

// What a state file must match: the sizes of the model, the cache format, the size of the weights file.
std::vector<int64_t> state_fingerprint(const q4::Hparams &hp, const StepShape &shape, int cache_format, uint64_t file_bytes,
                                       size_t n_ple, size_t ring_floats) {
    return {hp.vocab,
            hp.hidden,
            hp.n_layers,
            hp.hc,
            static_cast<int64_t>(n_ple),
            hp.ngram_ctx(),
            static_cast<int64_t>(ring_floats),
            shape.delta.key_heads,
            shape.delta.value_heads,
            shape.delta.key_dim,
            shape.delta.value_dim,
            shape.delta.taps,
            shape.attn.kv_heads,
            shape.attn.head_dim,
            shape.attn.idx_dim,
            shape.attn.ratio,
            cache_format,
            static_cast<int64_t>(file_bytes)};
}

template <typename T>
void put(std::vector<uint8_t> &out, const T *v, size_t count) {
    const uint8_t *b = reinterpret_cast<const uint8_t *>(v);
    out.insert(out.end(), b, b + count * sizeof(T));
}

struct Reader {
    const std::vector<uint8_t> &in;
    size_t at = 0;
    template <typename T>
    bool get(T *v, size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) return false;
        const size_t bytes = count * sizeof(T);
        if (in.size() - at < bytes) return false;
        std::memcpy(v, in.data() + at, bytes);
        at += bytes;
        return true;
    }
};

}  // namespace

const std::vector<int32_t> &Model::history() const { return impl_->history; }

int Model::snapshots() const { return static_cast<int>(impl_->snaps.size()); }

const char *Model::set_snapshots(int every, int keep) {
    Impl &I = *impl_;
    if (every < 0 || (every > 0 && (every % I.opt.block != 0 || keep < 1))) return "snapshots: every is 0 or a multiple of the block, keep >= 1";
    I.snap_every = every;
    I.snap_keep = keep;
    while (static_cast<int>(I.snaps.size()) > std::max(keep, 0)) I.snaps.erase(I.snaps.begin());
    return nullptr;
}

int Model::common_prefix(const int32_t *a, int na, const int32_t *b, int nb) {
    int i = 0;
    while (i < na && i < nb && a[i] == b[i]) ++i;
    return i;
}

const char *Model::save_state(std::vector<uint8_t> &out) const {
    const Impl &I = *impl_;
    if (!I.pending_tokens.empty()) return "a block is pending: commit it first";
    const q4::Hparams &hp = I.m->hp;
    const std::vector<int64_t> fp = state_fingerprint(hp, I.shape, I.opt.cache_format, I.info.weight_file_bytes, I.ple_w.size(), I.ring_floats());
    std::vector<uint8_t> snap;
    std::vector<float> rings;
    if (!I.state->save_dev(snap) || !I.rings_down(rings)) return "the download of the state failed";
    out.clear();
    out.reserve(snap.size() + rings.size() * sizeof(float) + I.history.size() * sizeof(int32_t) + 256);
    put(out, kStateMagic, sizeof kStateMagic);
    put(out, &kStateVersion, 1);
    const uint32_t n_fp = static_cast<uint32_t>(fp.size());
    put(out, &n_fp, 1);
    put(out, fp.data(), fp.size());
    const int64_t t = I.n_tokens;
    put(out, &t, 1);
    put(out, I.history.data(), I.history.size());
    put(out, I.ctx.data(), static_cast<size_t>(hp.ngram_ctx()));
    put(out, rings.data(), rings.size());
    const uint64_t n_snap = snap.size();
    put(out, &n_snap, 1);
    put(out, snap.data(), snap.size());
    // The in-memory snapshots (light: their cache rows are those of the state above).
    const uint32_t n_snaps = static_cast<uint32_t>(I.snaps.size());
    put(out, &n_snaps, 1);
    for (const Impl::Snap &sn : I.snaps) {
        const uint64_t n_bytes = sn.state.size();
        put(out, &sn.t, 1);
        put(out, &n_bytes, 1);
        put(out, sn.state.data(), sn.state.size());
        put(out, sn.rings.data(), sn.rings.size());
        put(out, sn.ctx.data(), sn.ctx.size());
    }
    return nullptr;
}

const char *Model::load_state(const std::vector<uint8_t> &in) {
    Impl &I = *impl_;
    I.join_ahead();
    if (!I.pending_tokens.empty()) return "a block is pending: commit it first";
    const q4::Hparams &hp = I.m->hp;
    const std::vector<int64_t> fp = state_fingerprint(hp, I.shape, I.opt.cache_format, I.info.weight_file_bytes, I.ple_w.size(), I.ring_floats());
    Reader r{in};
    char magic[8];
    uint32_t version = 0, n_fp = 0;
    if (!r.get(magic, 8) || std::memcmp(magic, kStateMagic, 8) != 0 || !r.get(&version, 1) || version != kStateVersion)
        return "not a state file of this version";
    std::vector<int64_t> file_fp;
    if (!r.get(&n_fp, 1) || n_fp != fp.size()) return "the state was saved by another model or another cache format";
    file_fp.resize(n_fp);
    if (!r.get(file_fp.data(), n_fp) || file_fp != fp) return "the state was saved by another model or another cache format";
    int64_t t = -1;
    if (!r.get(&t, 1) || t < 0 || (I.shape.attn.heads > 0 && t > I.shape.attn.max_tokens) ||
        static_cast<uint64_t>(t) > (in.size() - r.at) / sizeof(int32_t))
        return "the state has more tokens than the cache holds";
    std::vector<int32_t> history(static_cast<size_t>(t)), ctx(static_cast<size_t>(hp.ngram_ctx()));
    std::vector<float> rings(I.ple_w.size() * I.ring_floats());
    uint64_t n_snap = 0;
    if (!r.get(history.data(), history.size()) || !r.get(ctx.data(), ctx.size()) || !r.get(rings.data(), rings.size()) ||
        !r.get(&n_snap, 1) || n_snap > in.size() - r.at)
        return "the state file is cut short";
    const std::vector<uint8_t> snap(in.begin() + static_cast<std::ptrdiff_t>(r.at), in.begin() + static_cast<std::ptrdiff_t>(r.at + n_snap));
    r.at += static_cast<size_t>(n_snap);
    uint32_t n_snaps = 0;
    if (!r.get(&n_snaps, 1) || n_snaps > (in.size() - r.at) / (2 * sizeof(uint64_t))) return "the state file is cut short";
    std::vector<Impl::Snap> snaps(n_snaps);
    int64_t last = 0;
    for (Impl::Snap &sn : snaps) {
        uint64_t n_bytes = 0;
        if (!r.get(&sn.t, 1) || sn.t <= last || sn.t > t || !r.get(&n_bytes, 1) || n_bytes > in.size() - r.at ||
            n_bytes != I.state->snapshot_bytes(sn.t, false))
            return "a snapshot of the state file is cut short or does not fit";
        last = sn.t;
        sn.state.assign(in.begin() + static_cast<std::ptrdiff_t>(r.at), in.begin() + static_cast<std::ptrdiff_t>(r.at + n_bytes));
        r.at += static_cast<size_t>(n_bytes);
        sn.rings.resize(rings.size());
        sn.ctx.resize(ctx.size());
        if (!r.get(sn.rings.data(), sn.rings.size()) || !r.get(sn.ctx.data(), sn.ctx.size())) return "a snapshot of the state file is cut short";
    }
    if (r.at != in.size()) return "the state file is too long";
    if (!I.state->load_dev(snap) || I.state->tokens(true) != t) return "the state does not fit this model (or the upload failed)";
    if (!I.rings_up(rings.data())) return "the upload of the n-gram rings failed";
    std::copy(ctx.begin(), ctx.end(), I.ctx.begin());
    I.n_tokens = t;
    I.last_head = nullptr;
    I.last_head_n = 0;
    I.history = std::move(history);
    I.snaps = std::move(snaps);
    if (I.hook.cut)
        if (const char *e = I.hook.cut(t)) return e;
    if (I.aux_hook.cut)
        if (const char *e = I.aux_hook.cut(t)) return e;
    return nullptr;
}

const char *Model::save_state_file(const std::string &path) const {
    std::vector<uint8_t> bytes;
    if (const char *e = save_state(bytes)) return e;
    FILE *f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return "the state file cannot be opened for writing";
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (std::fclose(f) != 0 || !ok) return "the state file cannot be written";
    return nullptr;
}

const char *Model::load_state_file(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return "the state file cannot be opened";
    std::vector<uint8_t> bytes;
    uint8_t buf[1 << 16];
    size_t got;
    while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) bytes.insert(bytes.end(), buf, buf + got);
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) return "the state file cannot be read";
    return load_state(bytes);
}

const char *Model::eval_prefix(const int32_t *tokens, int n, float *logits, int32_t *next, int *reused) {
    Impl &I = *impl_;
    if (tokens == nullptr || n < 1) return "at least one token is needed";
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= I.m->hp.vocab) return "a token id is out of range";
    if (I.shape.attn.heads > 0 && n > I.shape.attn.max_tokens) return "the cache of the sequence has no room for these tokens";
    if (!I.pending_tokens.empty()) return "a block is pending: commit it first (commit(0) drops it)";
    const int kept = static_cast<int>(I.history.size());
    const int L = common_prefix(I.history.data(), kept, tokens, n);
    int t = 0;
    if (L == kept && L < n) {
        t = L;   // the kept sequence is a prefix: go on from it
    } else {
        const Impl::Snap *best = nullptr;
        for (const Impl::Snap &snap : I.snaps)
            if (snap.t <= L && snap.t < n && (best == nullptr || snap.t > best->t)) best = &snap;
        if (best != nullptr) {
            t = static_cast<int>(best->t);
            // restore drops the snapshots above it (pop_back): `best` stays where it is.
            if (const char *e = I.restore(*best)) return e;
        } else {
            if (const char *e = reset()) return e;
        }
    }
    if (reused != nullptr) *reused = t;
    return eval(tokens + t, n - t, logits, next);
}

// ---- light snapshots kept by the caller (q4g_model.h) -----------------------------------------------------------

namespace {
constexpr char kLightMagic[8] = {'Q', '4', 'G', 'L', 'I', 'G', 'H', 'T'};
constexpr char kLightMagicBf16[8] = {'Q', '4', 'G', 'L', 'B', 'F', '1', '6'};
}

size_t Model::light_bytes() const {
    const Impl &I = *impl_;
    return sizeof kLightMagic + sizeof(int64_t) + static_cast<size_t>(I.m->hp.ngram_ctx()) * sizeof(int32_t) +
           I.ple_w.size() * I.ring_floats() * sizeof(float) + I.state->snapshot_bytes(I.n_tokens, false, I.snap_s_bf16);
}

const char *Model::save_light(std::vector<uint8_t> &out) const {
    const Impl &I = *impl_;
    if (!I.pending_tokens.empty()) return "a block is pending: commit it first";
    std::vector<uint8_t> snap;
    std::vector<float> rings;
    if (!I.state->save_dev(snap, false, I.snap_s_bf16) || !I.rings_down(rings)) return "the download of the state failed";
    out.clear();
    out.reserve(light_bytes());
    put(out, I.snap_s_bf16 ? kLightMagicBf16 : kLightMagic, sizeof kLightMagic);
    put(out, &I.n_tokens, 1);
    put(out, I.ctx.data(), static_cast<size_t>(I.m->hp.ngram_ctx()));
    put(out, rings.data(), rings.size());
    put(out, snap.data(), snap.size());
    return nullptr;
}

const char *Model::save_light_into(uint8_t *out, size_t cap) const {
    const Impl &I = *impl_;
    if (!I.pending_tokens.empty()) return "a block is pending: commit it first";
    const size_t total = light_bytes();
    if (out == nullptr || cap < total) return "the buffer is too small for the light snapshot";
    if (I.light_stage_cap < total) {
        if (I.light_stage != nullptr) q4g_host_free(I.light_stage);
        I.light_stage = static_cast<uint8_t *>(q4g_host_alloc(total));
        I.light_stage_cap = I.light_stage != nullptr ? total : 0;
        if (I.light_stage == nullptr) return "no pinned memory for the light snapshot";
    }
    uint8_t *stage = I.light_stage;
    size_t at = 0;
    std::memcpy(stage + at, I.snap_s_bf16 ? kLightMagicBf16 : kLightMagic, sizeof kLightMagic);
    at += sizeof kLightMagic;
    std::memcpy(stage + at, &I.n_tokens, sizeof(int64_t));
    at += sizeof(int64_t);
    const size_t ctx_bytes = static_cast<size_t>(I.m->hp.ngram_ctx()) * sizeof(int32_t);
    std::memcpy(stage + at, I.ctx.data(), ctx_bytes);
    at += ctx_bytes;
    const size_t ring_bytes = I.ring_floats() * sizeof(float);
    for (size_t p = 0; p < I.ple_w.size(); ++p, at += ring_bytes)
        if (!q4g_dev_download(stage + at, I.ple_w[p].ring, ring_bytes)) return "the download of the state failed";
    if (!I.state->save_dev_into(stage + at, false, I.snap_s_bf16)) return "the download of the state failed";
    std::memcpy(out, stage, total);
    return nullptr;
}

size_t Model::cache_rows_bytes(int64_t from, int64_t to) const {
    return impl_->state->cache_rows_bytes(from, to);
}

const char *Model::save_cache_rows(int64_t from, int64_t to, uint8_t *out) const {
    const Impl &I = *impl_;
    if (from < 0 || to < from || to > I.n_tokens) return "the rows asked for are not kept";
    if (to > from && out == nullptr) return "no buffer for the rows";
    if (!I.state->save_cache_rows(from, to, out)) return "the download of the cache rows failed";
    return nullptr;
}

const char *Model::load_cache_rows(int64_t from, int64_t to, const uint8_t *in, size_t n) {
    Impl &I = *impl_;
    if (!I.pending_tokens.empty()) return "a block is pending: commit it first (commit(0) drops it)";
    if (from < 0 || to < from || (I.shape.attn.heads > 0 && to > I.shape.attn.max_tokens)) return "the rows do not fit the cache";
    if (n != I.state->cache_rows_bytes(from, to) || (n > 0 && in == nullptr)) return "the cache rows have the wrong size";
    // Rows at or above the kept count are not part of the state: no change of the kept sequence. Rows below it are
    // the caller's business (load_light follows).
    if (!I.state->load_cache_rows(from, to, in)) return "the upload of the cache rows failed";
    return nullptr;
}

const char *Model::load_light(const uint8_t *in, size_t n, const int32_t *tokens, int64_t n_tokens) {
    Impl &I = *impl_;
    I.join_ahead();
    if (!I.pending_tokens.empty()) return "a block is pending: commit it first (commit(0) drops it)";
    const q4::Hparams &hp = I.m->hp;
    const size_t c = static_cast<size_t>(hp.ngram_ctx()), ring_values = I.ple_w.size() * I.ring_floats();
    const size_t head = sizeof kLightMagic + sizeof(int64_t) + c * sizeof(int32_t) + ring_values * sizeof(float);
    if (in == nullptr || n < head) return "not a light snapshot";
    const bool s_bf16 = std::memcmp(in, kLightMagicBf16, sizeof kLightMagicBf16) == 0;
    if (!s_bf16 && std::memcmp(in, kLightMagic, sizeof kLightMagic) != 0) return "not a light snapshot";
    int64_t t = -1;
    std::memcpy(&t, in + sizeof kLightMagic, sizeof t);
    if (t != n_tokens || t < 0 || (t > 0 && tokens == nullptr)) return "the light snapshot is not of these tokens";
    if (I.shape.attn.heads > 0 && t > I.shape.attn.max_tokens) return "the light snapshot has more tokens than the cache holds";
    for (int64_t i = 0; i < t; ++i)
        if (tokens[i] < 0 || tokens[i] >= hp.vocab) return "a token id is out of range";
    const uint8_t *state = in + head;
    if (n - head != I.state->snapshot_bytes(t, false, s_bf16)) return "the light snapshot does not fit this model";
    std::vector<float> rings(ring_values);
    std::memcpy(I.ctx.data(), in + sizeof kLightMagic + sizeof(int64_t), c * sizeof(int32_t));
    std::memcpy(rings.data(), in + sizeof kLightMagic + sizeof(int64_t) + c * sizeof(int32_t), ring_values * sizeof(float));
    if (!I.state->load_dev(state, n - head, false, s_bf16) || !I.rings_up(rings.data())) {
        // The state is not defined now: the empty sequence.
        reset();
        return "the upload of a light snapshot failed";
    }
    I.n_tokens = t;
    I.last_head = nullptr;
    I.last_head_n = 0;
    I.history.assign(tokens, tokens + t);
    I.snaps.clear();
    if (I.hook.cut)
        if (const char *e = I.hook.cut(t)) return e;
    if (I.aux_hook.cut)
        if (const char *e = I.aux_hook.cut(t)) return e;
    return nullptr;
}

// ---- helpers ---------------------------------------------------------------------------------------------------

int Model::argmax(const float *logits, int n) {
    int best = 0;
    uint32_t key = argmax_key(logits[0]);
    for (int i = 1; i < n; ++i) {
        const uint32_t k = argmax_key(logits[i]);
        if (k > key) {
            key = k;
            best = i;
        }
    }
    return best;
}

std::vector<std::string> Model::host_operations() const {
    const Impl &I = *impl_;
    const q4::Hparams &hp = I.m->hp;
    const size_t hh = static_cast<size_t>(hp.hh());
    std::vector<std::string> out;
    const bool mmap_rows = I.m->embed().is_mmap();
    out.push_back("rows: per position 1 embedding row of " + std::to_string(I.m->embed().dim) + " values and, per n-gram layer (" +
                  std::to_string(I.m->ples.size()) + "), the hash and " + std::to_string(hp.ngram_heads()) +
                  (mmap_rows ? " rows; host-RAM mmap (0 B VRAM, zero syscalls) by "
                             : std::string(" rows; posix_fadvise WILLNEED ") + (I.opt.read_advise ? "on" : "off") +
                                   " for all of them, then pread by ") +
                  std::to_string(1 + I.opt.read_threads) + " thread(s), decoded into pinned memory; the embedding row 4 times");
    out.push_back("begin_block: the positions (and the angles of the rotation) into pinned memory");
    out.push_back("one graph per block: copies of the streams (n x " + std::to_string(hh) + " floats), the rows and the positions; " +
                  std::to_string(I.info.nodes_block1) + " nodes for one position (n-gram layers: 4 nodes each on the GPU); "
                  "the argmax node; the copy of n token ids; ONE wait");
    out.push_back("logits: downloaded only when asked for");
    return out;
}

// ---- the wide prompt steps (q4g_wide.h) ----------------------------------------------------------------------------

const char *Model::set_prompt_block(int positions) {
    if (const char *e = prompt_block_error(positions)) return e;
    if (positions > 0 && impl_->wide_max_cap == 0) {
        impl_->prompt_block = 0;
        return nullptr;
    }
    impl_->prompt_block = (positions > 0 && positions > impl_->wide_max_cap) ? impl_->wide_max_cap : positions;
    return nullptr;
}

int Model::prompt_block() const { return impl_->opt.block != MAX_VEC ? 0 : impl_->prompt_block; }

// The final head alone: the final mixer and the LM head of one position whose streams are copied into dev.h, the
// argmax and its download (the nodes of the last position of a step with the head, q4g_step.h add_final_head).
Step *Model::Impl::head_only(std::string &err) {
    if (head_step) return head_step.get();
    const Step *owner = keep_steps[opt.block].get();
    const Step *share = (!opt.twins && owner != nullptr && owner->n_pos() >= 1) ? owner : nullptr;
    std::unique_ptr<Step> step(new Step(shape, 1, state.get(), false, opt.twins, share, true));
    const char *error = step->error();
    if (error == nullptr) error = step->add_final_head(this->head, this->head, 0, 1);
    if (error == nullptr) error = step->add_argmax(0, 1);
    if (error == nullptr) error = step->add_download("out.argmax", out_pinned, step->dev.argmax_index, nullptr, sizeof(int32_t));
    if (error != nullptr) {
        err = std::string("the head step: ") + error;
        return nullptr;
    }
    info.device_step_bytes += step->owned_device_bytes();
    if (opt.twins)
        for (const Step::Buffer &b : step->buffers()) info.host_state_bytes += b.bytes;
    head_step = std::move(step);
    return head_step.get();
}

// The wide step of n positions, built at its first use: the copies of the streams and of the rows, the layers with
// their n-gram layers (the rows of the wide buffers), the write. No head. The first one built has max(n,
// prompt_block) positions and owns the buffers; the steps of the other sizes use them (WideStep `share`).
WideStep *Model::Impl::wide_for(int n, bool select, std::string &err) {
    if (!wide) {
        wide.reset(new WideParts());
        if (const char *cap_env = std::getenv("Q4G_WIDE_GRAPH_CAP")) {
            const int v = std::atoi(cap_env);
            if (v >= 1 && v <= 128) wide->cap = static_cast<size_t>(v);
        }
    }
    WideParts &w = *wide;
    if (w.owner && w.owner->n_pos() < n) {   // prompt_block grew: new buffers for the larger size
        info.device_step_bytes -= w.owner->owned_device_bytes();
        if (opt.twins)
            for (const WideStep::Buffer &b : w.owner->buffers()) info.host_state_bytes -= b.bytes;
        w.steps.clear();
        w.owner.reset();
        if (wide_arena_counted && !wide_arena_borrowed) {
            info.device_step_bytes -= wide_arena_cap;
            wide_arena_counted = false;
        }
    }
    if (!w.owner) {
        if (!opt.twins) ensure_wide_arena(std::max(n, prompt_block));
        if (wide_max_cap == 0 || n > wide_max_cap) {
            err = "wide step size exceeds VRAM-capped wide_arena capacity";
            return nullptr;
        }
        const int most = std::min(wide_max_cap, std::max(n, prompt_block));
        w.owner_select = select;
        if (const char *e = build_wide(most, select, nullptr, w.owner, err)) {
            (void)e;
            w.owner.reset();
            return nullptr;
        }
        info.device_step_bytes += w.owner->owned_device_bytes();
        if (wide_arena != nullptr && !wide_arena_counted) {
            info.device_step_bytes += wide_arena_cap;
            wide_arena_counted = true;
        }
        refresh_vram_info();
        if (opt.twins)
            for (const WideStep::Buffer &b : w.owner->buffers()) info.host_state_bytes += b.bytes;
    }
    if (w.owner->n_pos() == n && w.owner_select == select) return w.owner.get();
    const int key = 2 * n + (select ? 1 : 0);
    for (size_t k = 0; k < w.steps.size(); ++k)
        if (w.steps[k].first == key) {
            std::rotate(w.steps.begin() + static_cast<std::ptrdiff_t>(k), w.steps.begin() + static_cast<std::ptrdiff_t>(k) + 1, w.steps.end());
            return w.steps.back().second.get();
        }
    std::unique_ptr<WideStep> step;
    if (build_wide(n, select, w.owner.get(), step, err) != nullptr) return nullptr;
    if (w.steps.size() >= w.cap) {   // no launch of the dropped step is pending: every run waits for the device
        if (!q4g_stream_wait()) {
            err = "the wait for the device failed";
            return nullptr;
        }
        w.steps.erase(w.steps.begin());
    }
    w.steps.emplace_back(key, std::move(step));
    return w.steps.back().second.get();
}

// A wide step of n positions (share: nullptr, or the step whose buffers it uses). nullptr, or `err` (also returned).
const char *Model::Impl::build_wide(int n, bool select, const WideStep *share, std::unique_ptr<WideStep> &out, std::string &err) {
    WideParts &w = *wide;
    const q4::Hparams &hp = m->hp;
    const size_t hh = static_cast<size_t>(hp.hh()), pdim = static_cast<size_t>(hp.ple_dim), nn = static_cast<size_t>(n);
    if (share == nullptr && w.h_pinned != nullptr && w.most < n) {
        q4g_host_free(w.h_pinned);
        q4g_host_free(w.rows_pinned);
        q4g_dev_free(w.rows_dev);
        w.h_pinned = nullptr;
        w.rows_pinned = nullptr;
        w.rows_dev = nullptr;
        wide_rows_dev_bytes = 0;
        w.most = 0;
    }
    if (!opt.twins && share == nullptr) ensure_wide_arena(n);
    if (w.h_pinned == nullptr) {
        w.most = std::min(wide_max_cap > 0 ? wide_max_cap : WIDE_MAX_POS, std::max(n, prompt_block));
        const size_t cap = static_cast<size_t>(w.most);
        w.h_pinned = static_cast<float *>(q4g_host_alloc(cap * hh * sizeof(float)));
        if (!ple_w.empty()) {
            const size_t rbytes = ple_w.size() * cap * pdim * sizeof(float);
            w.rows_pinned = static_cast<float *>(q4g_host_alloc(rbytes));
            w.rows_dev = static_cast<float *>(q4g_dev_alloc(rbytes));
            if (w.rows_dev != nullptr) wide_rows_dev_bytes = rbytes;
        }
        if (w.h_pinned == nullptr || (!ple_w.empty() && (w.rows_pinned == nullptr || w.rows_dev == nullptr))) {
            err = "no memory for the inputs of the wide prompt steps";
            return err.c_str();
        }
        if (w.rows_pinned != nullptr) std::memset(w.rows_pinned, 0, ple_w.size() * cap * pdim * sizeof(float));
    }
    const size_t most = static_cast<size_t>(w.most);
    const bool mem_probe = std::getenv("Q4G_MEM_PROBE") != nullptr;
    const auto resident_mb = [] {
        long pages = 0, resident = 0;
        if (FILE *f = std::fopen("/proc/self/statm", "r")) {
            if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) resident = 0;
            std::fclose(f);
        }
        return resident * 4096.0 / 1048576.0;
    };
    const double resident_before = mem_probe ? resident_mb() : 0.0;
    if (share == nullptr && !opt.twins) ensure_wide_arena(n);
    std::unique_ptr<WideStep> step(new WideStep(shape, n, state.get(), share, opt.twins, opt.read_path,
                                                share == nullptr ? wide_arena : nullptr,
                                                share == nullptr ? wide_arena_cap : 0));
    step->attn_select = select;
    // Record a CUDA graph only for full prompt_block (and 512-pos) chunks: tail sizes run rarely, cost 15-45 MB per
    // graph, and give under 1 % speedup on a wide step (STATUS.md, Q4G_GRAPH=0).
    if (n != prompt_block && n != 512) step->graph = false;
    if (aux_hook.rows && !aux_hook.tap_layers.empty()) {
        const size_t need = most * aux_hook.tap_layers.size() * static_cast<size_t>(hp.hidden) * sizeof(float);
        if (aux_wide_cap < need) {
            q4g_dev_free(aux_wide_dev);
            aux_wide_dev = static_cast<float *>(q4g_dev_alloc(need));
            aux_wide_cap = aux_wide_dev != nullptr ? need : 0;
        }
        if (aux_wide_dev == nullptr) {
            err = "no device memory for the DFlash2 wide tap buffer";
            return err.c_str();
        }
        step->set_aux_tap(aux_wide_dev, nullptr, aux_hook.tap_layers);
    }
    const char *error = step->error();
    if (error == nullptr) error = step->add_upload("in.h", step->dev.h, nullptr, w.h_pinned, nn * hh * sizeof(float));
    for (size_t p = 0; p < ple_w.size() && error == nullptr; ++p)
        error = step->add_upload("in.rows", w.rows_dev + p * most * pdim, nullptr, w.rows_pinned + p * most * pdim, nn * pdim * sizeof(float));
    for (int i = 0; i < hp.n_layers && error == nullptr; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (ple_of_layer[k] >= 0) {
            const size_t p = static_cast<size_t>(ple_of_layer[k]);
            PleWeights pw = ple_w[p];
            pw.rows = w.rows_dev + p * most * pdim;
            error = step->add_ple(pw, pw);
            if (error != nullptr) break;
        }
        error = hp.layer_type[k] == q4::LAYER_LINEAR ? step->add_delta_layer(layers[k], layers[k], deltas[k], deltas[k])
                                                     : step->add_attn_layer(layers[k], layers[k], attns[k], attns[k]);
    }
    if (error == nullptr) error = step->add_write();   // dev.h: the complete streams (the draft module)
    if (error != nullptr) {
        err = std::string("the wide step of ") + std::to_string(n) + " positions: " + error;
        return err.c_str();
    }
    out = std::move(step);
    if (mem_probe)   // the resident memory of the process around the build of a step
        std::fprintf(stderr, "mem_probe wide step of %d positions built; resident %.1f MB, the build added %.1f MB\n", n,
                     resident_mb(), resident_mb() - resident_before);
    return nullptr;
}

// Starts the thread that reads the table rows of the block `tok` (n tokens; `before`: the ngram_ctx tokens before
// it) into `ahead`. The tokens are copied here; the thread touches only `ahead`, the model's tables and their files.
void Model::Impl::start_ahead(const int32_t *before, const int32_t *tok, int n) {
    join_ahead();
    const q4::Hparams &hp = m->hp;
    const size_t c = static_cast<size_t>(hp.ngram_ctx()), nn = static_cast<size_t>(n), hid = static_cast<size_t>(hp.hidden);
    const size_t pdim = static_cast<size_t>(hp.ple_dim);
    ahead.context.assign(before, before + c);
    ahead.context.insert(ahead.context.end(), tok, tok + n);
    ahead.n = n;
    ahead.ok = false;
    ahead.h.resize(nn * hid);
    ahead.rows.resize(m->ples.size() * nn * pdim);
    const bool advise = opt.read_advise;
    ahead.worker = std::thread([this, c, nn, hid, pdim, n, advise] {
        const q4::Hparams &hp = m->hp;
        std::vector<RowRead> job;
        const int32_t *tok = ahead.context.data() + c;
        for (size_t b = 0; b < nn; ++b) job.push_back({&m->embed(), tok[b], ahead.h.data() + b * hid});
        if (!m->ples.empty()) {
            const int n_heads = hp.ngram_heads();
            std::vector<int64_t> ids(nn * static_cast<size_t>(n_heads));
            for (size_t p = 0; p < m->ples.size(); ++p) {
                const q4::PleW &pw = m->ples[p];
                q4::ple_ngram_ids(hp, pw, ahead.context.data(), n, ids.data());
                float *rows = ahead.rows.data() + p * nn * pdim;
                for (size_t i = 0; i < ids.size(); ++i) job.push_back({pw.table, ids[i], rows + i * static_cast<size_t>(pw.head_dim)});
            }
        }
        if (advise)
            for (const RowRead &r : job) r.source->will_need(&r.row, 1);
        bool ok = true;
        std::string err;
        for (const RowRead &r : job) ok = r.source->read_rows(&r.row, 1, r.out, err) && ok;
        ahead.ok = ok;
    });
    ahead.running = true;
}

// A wide step of n positions that keeps them: rows, launch, one wait, then what run() does after a kept step
// without the head, chunk by chunk for the draft module (next_after: the token after the last position).
const char *Model::Impl::run_wide(const int32_t *tok, int n, int32_t next_after, bool head, float *logits, int32_t *next_out) {
    Phases ph;
    ph.start(profiling ? &profile : nullptr);
    std::string err;
    // Q4G_WIDE_HOST_PROBE: the wall time of the phases of this wide step on stderr (measurements only).
    static const bool host_probe = std::getenv("Q4G_WIDE_HOST_PROBE") != nullptr;
    const auto probe_now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double probe_t[8] = {0};
    if (host_probe) probe_t[0] = probe_now();
    // The scores and select nodes only when a position of the step has more than `budget` complete groups.
    const bool select = !wide_select || shape.attn.heads <= 0 || shape.attn.ratio <= 0 ||
                        (n_tokens + n) / shape.attn.ratio > shape.attn.budget;
    WideStep *step = wide_for(n, select, err);
    if (step == nullptr) {
        static thread_local std::string kept_error;
        kept_error = err;
        return kept_error.c_str();
    }
    Step *hs = nullptr;
    if (head) {
        hs = head_only(err);
        if (hs == nullptr) {
            static thread_local std::string head_error;
            head_error = err;
            return head_error.c_str();
        }
    }
    ph.mark("wide.step");
    if (host_probe) probe_t[1] = probe_now();
    const q4::Hparams &hp = m->hp;
    const size_t hh = static_cast<size_t>(hp.hh()), hid = static_cast<size_t>(hp.hidden), nn = static_cast<size_t>(n);
    const size_t pdim = static_cast<size_t>(hp.ple_dim), c = static_cast<size_t>(hp.ngram_ctx()), most = static_cast<size_t>(wide->most);
    const int32_t *const next_tok = ahead_tok;   // the announced block after this step
    const int next_n = ahead_n;
    ahead_tok = nullptr, ahead_n = 0;
    std::vector<RowRead> job;
    std::vector<int32_t> context;   // the last ngram_ctx tokens, then the n tokens
    context.assign(ctx.begin(), ctx.begin() + static_cast<std::ptrdiff_t>(c));
    context.insert(context.end(), tok, tok + n);
    bool have_rows = false;   // the rows of this step were read ahead
    if (ahead.running) {
        join_ahead();
        have_rows = ahead.ok && ahead.n == n && ahead.context == context;
    }
    if (have_rows) {
        for (size_t b = 0; b < nn; ++b) std::memcpy(wide->h_pinned + b * hh, ahead.h.data() + b * hid, hid * sizeof(float));
        for (size_t p = 0; p < m->ples.size(); ++p)
            std::memcpy(wide->rows_pinned + p * most * pdim, ahead.rows.data() + p * nn * pdim, nn * pdim * sizeof(float));
    }
    for (size_t b = 0; b < nn && !have_rows; ++b) job.push_back({&m->embed(), tok[b], wide->h_pinned + b * hh});
    if (!m->ples.empty() && !have_rows) {
        const int n_heads = hp.ngram_heads();
        std::vector<int64_t> ids(nn * static_cast<size_t>(n_heads));
        for (size_t p = 0; p < m->ples.size(); ++p) {
            const q4::PleW &pw = m->ples[p];
            q4::ple_ngram_ids(hp, pw, context.data(), n, ids.data());
            float *rows = wide->rows_pinned + p * most * pdim;
            for (size_t i = 0; i < ids.size(); ++i) job.push_back({pw.table, ids[i], rows + i * static_cast<size_t>(pw.head_dim)});
        }
    }
    ph.mark("wide.hash");
    if (!job.empty() && !reader->read(job)) return "a table row cannot be read";
    ph.mark("wide.rows");
    if (host_probe) probe_t[2] = probe_now();
    for (size_t b = 0; b < nn; ++b)
        for (int st = 1; st < hp.hc; ++st)
            std::memcpy(wide->h_pinned + b * hh + static_cast<size_t>(st) * hid, wide->h_pinned + b * hh, hid * sizeof(float));
    ph.mark("wide.stage");
    if (host_probe) probe_t[3] = probe_now();
    if (profiling) q4g_marks_set(marks, 0);
    if (const char *e = step->run_kernels()) return e;
    if (hs != nullptr) {   // in the order of the stream: the streams of the last position, then the head step
        if (!q4g_dev_copy(hs->dev.h, step->dev.h + (nn - 1) * hh, hh * sizeof(float))) return "the copy of the last streams failed";
        if (const char *e = hs->run_kernels()) return e;
    }
    if (profiling) q4g_marks_set(marks, 1);
    if (rows_ahead && next_tok != nullptr && next_n > 0) start_ahead(context.data() + nn, next_tok, next_n);   // while the device computes
    ph.mark("wide.launch");
    if (host_probe) probe_t[4] = probe_now();
    if (!q4g_stream_wait()) return "the wait for the device failed";
    ph.mark("wide.wait");
    if (host_probe) probe_t[5] = probe_now();
    if (hs != nullptr) {
        last_head = hs;
        last_head_n = 1;
        last_head_argmax.assign(out_pinned, out_pinned + 1);
        if (next_out != nullptr) *next_out = out_pinned[0];
        if (logits != nullptr &&
            !q4g_dev_download(logits, hs->dev.logits, static_cast<size_t>(hp.vocab) * sizeof(float)))
            return "the download of the logits failed";
    }
    if (profiling) {
        float ms = 0;
        if (marks != nullptr && q4g_marks_read(marks, &ms)) ph.add("wide.gpu", ms);
    }
    if (!m->ples.empty() && c > 0) std::memcpy(ctx.data(), context.data() + nn, c * sizeof(int32_t));
    // Chunk by chunk, as the steps of MAX_VEC: the kept count, the history, then the draft module's rows of the
    // chunk (q4g_mtp.h; its hook checks that the rows end at the kept count). A snapshot can only fall at the end
    // of the step (eval_wide cuts the steps there), where the state is that of the whole step.
    for (int first = 0; first < n; first += MAX_VEC) {
        const int k = std::min(MAX_VEC, n - first);
        n_tokens += k;
        if (const char *e = kept_tokens(tok + first, k)) return e;
    }
    // The draft module's rows: all but the last chunk in one piece (the module reads them in wide passes of its
    // own, q4g_mtp.cpp append), then the last chunk, which ends at the kept count.
    if (hook.rows) {
        std::vector<int32_t> next(nn);
        for (int i = 0; i < n; ++i) next[static_cast<size_t>(i)] = i + 1 < n ? tok[i + 1] : next_after;
        const int lead = n > MAX_VEC ? (n - 1) / MAX_VEC * MAX_VEC : 0;
        if (lead > 0)
            if (const char *e = hook.rows(step->dev.h, next.data(), lead, false)) return e;
        if (hs != nullptr) next[nn - 1] = out_pinned[0];   // as run(): the argmax after the last kept position
        if (const char *e = hook.rows(step->dev.h + static_cast<size_t>(lead) * hh, next.data() + lead, n - lead, hs != nullptr)) return e;
    }
    if (aux_hook.rows && aux_wide_dev != nullptr) {
        if (const char *e = aux_hook.rows(aux_wide_dev, n)) return e;
    }
    ph.mark("wide.finish");
    if (host_probe) probe_t[6] = probe_now();
    if (host_probe)
        std::fprintf(stderr, "wide_host_probe positions %d tokens_after %lld select %d: build %.2f hash+rows %.2f stage %.2f launch %.2f wait %.2f finish %.2f total %.2f ms\n",
                     n, static_cast<long long>(n_tokens), select ? 1 : 0, probe_t[1] - probe_t[0], probe_t[2] - probe_t[1], probe_t[3] - probe_t[2],
                     probe_t[4] - probe_t[3], probe_t[5] - probe_t[4], probe_t[6] - probe_t[5], probe_t[6] - probe_t[0]);
    return nullptr;
}

// The positions i .. W - 1 (W a multiple of MAX_VEC; the token after W: `after`) that eval runs as steps of
// MAX_VEC without the head, in wide steps of any multiple of MAX_VEC up to prompt_block positions, ending where a
// step of MAX_VEC would have ended at a snapshot (set_snapshots); a piece of MAX_VEC uses the step of run(). The
// bits are those of the steps of MAX_VEC (q4g_wide.h). Does nothing when the wide steps are off or fewer than
// prompt_min positions remain.
const char *Model::Impl::eval_wide(const int32_t *tokens, int W, int32_t after, int &i) {
    if (opt.block != MAX_VEC || prompt_block <= 0) return nullptr;
    if (W - i < std::max(opt.prompt_min, 2 * MAX_VEC)) return nullptr;
    if (!opt.twins && wide_arena == nullptr) {
        ensure_wide_arena(prompt_block);
        if (prompt_block <= 0) return nullptr;
    }
    int32_t ids[MAX_VEC];
    while (i < W) {
        int size = std::min(W - i, prompt_block);
        if (snap_every > 0)
            for (int k = MAX_VEC; k <= size; k += MAX_VEC)
                if ((n_tokens + k) % snap_every == 0) {
                    size = k;
                    break;
                }
        const int32_t next = i + size < W ? tokens[i + size] : after;
        if (size == MAX_VEC) {
            fill_next = next;
            if (const char *error = run(tokens + i, MAX_VEC, true, ids, nullptr, false, false)) return error;
        } else {
            if (rows_ahead) {   // the block after this one, when it will be a wide step too: its rows are read meanwhile
                const int j = i + size;
                int after_size = std::min(W - j, prompt_block);
                if (snap_every > 0)
                    for (int k = MAX_VEC; k <= after_size; k += MAX_VEC)
                        if ((n_tokens + size + k) % snap_every == 0) {
                            after_size = k;
                            break;
                        }
                if (j < W && after_size > MAX_VEC) ahead_tok = tokens + j, ahead_n = after_size;
                else if (j >= W && tail_tok != nullptr) ahead_tok = tail_tok, ahead_n = tail_n;
                else ahead_tok = nullptr, ahead_n = 0;
            }
            if (const char *error = run_wide(tokens + i, size, next)) return error;
        }
        i += size;
    }
    return nullptr;
}

}  // namespace q4g
