// q4g_capi.cpp: the C interface of ../core/q4.h on the GPU engine (q4g::Model), built as libq4gpu.so. The server
// (../server/q4_engine.py) loads it in place of libq4.so; the functions and their meaning are those of q4.h.
//
// What the GPU engine changes:
//   - One q4g::Model holds the weights and ONE sequence state in device memory. Several q4_seq of one model share
//     the weights: the sequence that a call names becomes the "resident" one. When another sequence was resident,
//     its whole state is saved to host memory first (q4g::Model::save_state) and the named one is put back
//     (load_state, or reset for an empty sequence); a pending q4_peek block of the named sequence is evaluated again
//     (the same block on the same state: the same bits). With one sequence nothing is ever swapped. A switch costs a
//     download and an upload of the whole state (q4gpu_model_swaps counts them and their bytes).
//   - q4_eval: the steps of q4g::Model::eval (blocks of ModelOptions::block positions, then single ones; every step
//     but the last without the LM head); one graph and one wait per step. Q4_LOGITS_LAST copies the logits of the
//     last position to the caller; Q4_LOGITS_NONE copies nothing (the last step still runs the head and the argmax
//     on the device). Q4_LOGITS_ALL: kept blocks with the head (eval_block with keep), the same split into blocks,
//     the logits of every position copied.
//   - q4gpu_eval_more (extra): a part of a prompt with no head when more tokens follow (below).
//   - q4_peek takes 1..MAX_VEC (8) tokens; more: Q4_ERR_ARG ("not supported by the GPU engine").
//   - q4_seq_set_max_block is accepted and has no effect: the blocks are those of ModelOptions::block (q4.h: the
//     result does not depend on the block size beyond float32 rounding).
//   - Q4_LOAD_TABLES_IN_MEMORY is accepted and has no effect: the GPU engine reads table rows with pread.
//   - A sequence holds at most ModelOptions::max_tokens tokens (q4gpu_model_load; q4_model_load: 4096); more is
//     Q4_ERR_ARG and changes nothing.
//   - The bytes of q4_seq_state_save are those of q4g::Model::save_state (not the format of libq4).
//   - Not supported (an error code, NULL or 0, and q4_last_error says so): taps, the draft module of q4.h (q4_mtp_*),
//     q4_model_state_bytes, q4_model_tensor_size and q4_model_tensor_decode.
//   - The model is loaded with ModelOptions::exact_blocks: a q4_peek block, then q4_commit(k), gives the bits of k calls
//     of q4_eval of one token each, and row i of the logits of q4_peek has the bits that q4_eval of one token gives
//     there (q4g_model.h). So draft-and-verify on this interface gives the bits of decoding one token at a time.
//
// Extra functions (q4gpu_*, below): the load with the options of the GPU engine, the swap counters, the device results
// of the last call (argmax of every position; logits of one position on request), the drafts, and light snapshots that
// the caller keeps (q4gpu_snap_*: the state without the cache rows, plus the cache rows of a range of tokens; the
// server's snapshot tree, ../server/engine.py SnapshotTree).
//
// Drafts (q4gpu_draft_setup, q4gpu_draft; the sources and the policy of q4g_decode.h and q4g_mtp.h):
//   - lookup: q4g::LookupSource on the text of the sequence: its kept tokens and the anchor (the next token, chosen by
//     the caller and not yet kept). The text is compared with the kept tokens at every call: when they went back
//     (reset, a state load, another sequence) the source starts again from the kept tokens.
//   - mtp: the model's draft module (q4g::Mtp from the file of `q4convert.py --mtp-only`), fed by the model's kept-rows
//     hook: one row per kept position from the streams before the final mixer and the token after it. The last
//     position of a block that ran the head waits (its streams copied aside) until the token after it is known: the
//     anchor of the next q4gpu_draft (then with the module's head: draft 1 is ready), or the first token of the next
//     kept block. So the module's rows hold the tokens the caller chose, also where they are not the argmax (grammar,
//     sampling). Snapshots carry the module's state (q4g::MtpPart, q4g_mtp.h): q4gpu_snap_save appends its light part
//     and its cache rows to those of the model, q4_seq_state_save and the swap of sequences its whole state; a restore
//     (q4gpu_snap_load, q4_seq_state_load, the swap back) puts the module back in step at once when the module's cache
//     then holds every row of the snapshot. Otherwise (a snapshot saved while the module was out of step or while no
//     row waited, rows missing), or when the anchor is not the token a waiting row was given, the module is out of
//     step and gives no drafts until the sequence is reset (t = 0: the module is reset with it) or a restore with its
//     part; the lookup source then gives the drafts.
//   - both: q4g::CombinedSource (the lookup drafts when their confidence is above 0.5, else the module's); mtp is
//     CombinedSource with the module first (the lookup drafts only when the module has none).
//   - script (tests): drafts from a given token list (the expected text), with every `wrong_every`-th draft made wrong
//     (by a hash of the position).
//   The number of drafts: q4g::BlockPolicy with the cost table (choose_drafts before a costly source proposes, choose
//   after a free one), limited by the caller's max. q4_commit after a q4_peek of [anchor, drafts] tells the policy how
//   many were right (accepted = k - 1).
//
// Device results of the last call (q4gpu_last_call, q4gpu_call_logits): q4_eval and q4_peek leave the argmax of every
// position with the head (q4_eval: its last token; q4_peek: every token) and the logits in device memory; a caller that
// passes Q4_LOGITS_NONE can read the argmax and download the logits of single positions. They stay valid until the next
// call that runs a step of the model (any q4_eval or q4_peek, a swap of sequences, a reset or state load).
#define Q4_BUILD 1
#include "q4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "q4_file.h"
#include "q4_model.h"
#include "q4g_decode.h"
#include "q4g_dflash2.h"
#include "q4g_host.h"
#include "q4g_model.h"
#include "q4g_mtp.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"

namespace {
struct Drafting;
}

struct q4_model {
    std::unique_ptr<q4g::Model> m;
    q4g::ModelOptions opt;
    q4_seq *resident = nullptr;   // the sequence whose state is in the q4g::Model (nullptr: none)
    uint64_t swaps = 0, swap_bytes = 0;
    uint64_t runs = 0;            // calls that ran a step of the model (the id of the device results, q4gpu_last_call)
    std::unique_ptr<Drafting> draft;
    // Pinned unified-memory host buffers for snapshots (light and row blocks), kept alive across reuse and freed in ~q4_model().
    std::unordered_map<void *, size_t> snap_live;
    std::vector<std::pair<void *, size_t>> snap_free;
    ~q4_model();
};

struct q4_seq {
    q4_model *model = nullptr;
    bool empty = true;                    // when not resident: the empty sequence (`saved` is not used)
    std::vector<uint8_t> saved;           // when not resident and not empty: save_state of the sequence
    int64_t n_tokens = 0;                 // kept tokens, also while not resident
    std::vector<int32_t> pending;         // the tokens of a pending q4_peek block
    uint64_t generation = 0;              // changes with every change of the kept state
    uint64_t bytes_generation = ~uint64_t(0);
    std::vector<uint8_t> bytes;           // save_state of the resident sequence at bytes_generation
    uint64_t last_call = 0;               // q4_model::runs after the last q4_eval / q4_peek of this sequence (0: none)
    int32_t last_rows = 0, last_first = 0;   // its positions with results, and the first of them in Model::last_rows
};

// ---- drafts -------------------------------------------------------------------------------------------------------

enum { DRAFT_OFF = 0, DRAFT_LOOKUP = 1, DRAFT_MTP = 2, DRAFT_BOTH = 3, DRAFT_SCRIPT = 4, DRAFT_DFLASH2 = 5, DRAFT_DFLASH2_BOTH = 6 };

// The indices of q4gpu_draft_stats.
enum {
    ST_CALLS = 0,            // q4gpu_draft calls with max >= 1
    ST_DRAFT_STEPS = 1,      // of these, calls that gave at least one draft
    ST_DRAFTS = 2,           // drafts given
    ST_VERIFIED = 3,         // q4_commit after a q4_peek of [anchor, the drafts given]
    ST_TRIED = 4,            // 4 .. 10: drafts verified at position i (the drafts before it right)
    ST_RIGHT = 11,           // 11 .. 17: of these, right (by the commit: accepted = k - 1)
    ST_PICK_LOOKUP = 18,     // calls whose drafts came from the lookup source
    ST_PICK_MODULE = 19,     //  .. from the draft module
    ST_PICK_SCRIPT = 20,     //  .. from the script
    ST_MODULE_DRAFT_PASSES = 21,   // module passes for drafts 2.. (MtpSource::passes)
    ST_MODULE_APPENDS = 22,  // module passes that appended kept rows
    ST_MODULE_ROWS = 23,     // rows appended
    ST_MODULE_READY = 24,    // 1: the module is loaded and in step with the resident sequence (now)
    ST_MODULE_LOST = 25,     // times the module fell out of step (state load, snapshot, swap, a failed pass)
    ST_MODULE_LOADED = 26,   // 1: a module is loaded
    ST_MODULE_NOW_ROWS = 27, // the module's rows now (-1: out of step)
    ST_MODULE_WAITING = 28,  // rows that wait for their next token now
    ST_MODULE_RESTORED = 29, // restores (snapshot, state load, swap) that put the module back in step
    ST_COUNT = 30
};

namespace {

// Drafts from a known text (tests): the tokens that follow the current text in `ref`, while the text is a prefix of it.
class ScriptSource : public q4g::DraftSource {
  public:
    std::vector<int32_t> ref;
    int wrong_every = 0;
    int32_t vocab = 1;
    void reset() override { text_.clear(); }
    const char *append(const int32_t *tokens, int n) override {
        text_.insert(text_.end(), tokens, tokens + n);
        return nullptr;
    }
    void propose(int max, q4g::Drafts &out) override {
        out.n = 0;
        out.key = -1;
        const size_t L = text_.size();
        if (L > ref.size() || !std::equal(text_.begin(), text_.end(), ref.begin())) return;
        for (int i = 0; i < max && i < q4g::MAX_DRAFTS && L + static_cast<size_t>(i) < ref.size(); ++i) {
            int32_t t = ref[L + static_cast<size_t>(i)];
            const uint64_t h = (static_cast<uint64_t>(L) + static_cast<uint64_t>(i)) * 0x9e3779b97f4a7c15ull;
            if (wrong_every > 0 && (h >> 33) % static_cast<uint64_t>(wrong_every) == 0) t = (t + 1) % vocab;
            out.token[out.n] = t;
            out.q[out.n] = -1.f;
            ++out.n;
        }
    }

  private:
    std::vector<int32_t> text_;
};

struct Drafting {
    int mode = DRAFT_OFF;
    int max_drafts = q4g::MAX_DRAFTS;
    std::unique_ptr<q4g::Mtp> mtp;
    std::unique_ptr<q4g::DFlash2> dflash2;
    std::unique_ptr<q4g::LookupSource> lookup;
    std::unique_ptr<q4g::MtpSource> msrc;
    std::unique_ptr<q4g::DFlash2Source> dfsrc;
    std::unique_ptr<q4g::CombinedSource> both;
    ScriptSource script;
    q4g::DraftSource *src = nullptr;
    std::unique_ptr<q4g::BlockPolicy> policy;
    std::vector<int32_t> text;              // what src was fed since its last reset

    // The module's rows (see the head of this file).
    bool mod_ok = false;                    // in step with the model's kept tokens
    float *held_dev = nullptr;              // [MAX_VEC][hh]: the streams of the rows that wait for their next token
    int held_n = 0;                         // rows that wait (the last one waits for its token)
    int32_t held_next[q4g::MAX_VEC] = {};   // the next tokens of the waiting rows but the last
    bool flushed = false;                   // the module holds a row for every kept token; the next kept token must be
    int32_t flushed_token = -1;             // flushed_token
    bool flushed_head = false;              // and the last append ran the head (draft 1 is ready)

    // The last q4gpu_draft that gave drafts: its block, for the policy at the q4_commit.
    q4_seq *wait_seq = nullptr;
    std::vector<int32_t> wait_block;
    double wait_ms = 0;
    int64_t stats[ST_COUNT] = {};

    ~Drafting() {
        if (held_dev != nullptr) q4g_dev_free(held_dev);
    }

    void lose() {
        if (mod_ok) ++stats[ST_MODULE_LOST];
        mod_ok = false;
        held_n = 0;
        flushed = false;
    }

    // The waiting rows get their last token y (head: the module's head runs, draft 1 is ready). False: out of step.
    bool flush(int32_t y, bool head) {
        if (!mod_ok) return false;
        if (held_n > 0) {
            int32_t next[q4g::MAX_VEC];
            for (int i = 0; i + 1 < held_n; ++i) next[i] = held_next[i];
            next[held_n - 1] = y;
            const int n = held_n;
            held_n = 0;
            if (mtp->append(held_dev, nullptr, next, n, head) != nullptr) {
                lose();
                return false;
            }
            ++stats[ST_MODULE_APPENDS];
            stats[ST_MODULE_ROWS] += n;
            flushed = true;
            flushed_token = y;
            flushed_head = head;
            return true;
        }
        if (flushed && flushed_token != y) {
            lose();
            return false;
        }
        return true;
    }

    // Model::KeptRowsHook::rows: n kept positions from P, the position after the module's rows and the waiting ones.
    // P + n is the model's kept count, or less: a wide prompt step keeps all its positions first and then gives their
    // rows in pieces of MAX_VEC (q4g_model.cpp, the wide step); the tokens after each row tell where they are.
    const char *rows(q4g::Model &m, const float *h_dev, const int32_t *next, int n, bool head) {
        if (!mod_ok) return nullptr;   // the module never fails the model's call
        const std::vector<int32_t> &hist = m.history();
        const int64_t T = m.tokens(), P = mtp->rows() < 0 ? -1 : mtp->rows() + held_n;
        bool at = P >= 0 && P + n <= T && static_cast<int64_t>(hist.size()) == T;
        for (int i = 0; at && i + 1 < n; ++i) at = next[i] == hist[static_cast<size_t>(P + i + 1)];
        if (!at) {
            lose();
            return nullptr;
        }
        if (P > 0 && !flush(m.history()[static_cast<size_t>(P)], false)) return nullptr;
        if (mtp->rows() != P) {
            lose();
            return nullptr;
        }
        // A prompt block without the head: the token after its last position is known (next[n - 1]). The last piece of
        // a call (P + n == T) waits all the same: a snapshot taken after the call then holds the module's state
        // (MtpPart needs waiting rows), and the token after it is the choice of whoever continues from the snapshot.
        if (!head && P + n < T) {
            if (mtp->append(h_dev, nullptr, next, n, false) != nullptr) {
                lose();
                return nullptr;
            }
            ++stats[ST_MODULE_APPENDS];
            stats[ST_MODULE_ROWS] += n;
            flushed = true;
            flushed_token = next[n - 1];
            flushed_head = false;
            return nullptr;
        }
        // The rows wait: the token after the last one is the caller's choice (not the argmax next[n - 1]).
        const size_t hh = static_cast<size_t>(mtp->hh());
        if (!q4g_dev_copy(held_dev, h_dev, static_cast<size_t>(n) * hh * sizeof(float))) {
            lose();
            return nullptr;
        }
        for (int i = 0; i + 1 < n; ++i) held_next[i] = next[i];
        held_n = n;
        flushed = false;
        return nullptr;
    }

    // Model::KeptRowsHook::cut: the kept count went back or was set to t.
    const char *cut(int64_t t) {
        held_n = 0;
        flushed = false;
        if (t == 0) {
            const bool was = mod_ok;
            mod_ok = mtp->reset() == nullptr;
            known.clear();   // the module's rows start again at row 0
            if (was && !mod_ok) ++stats[ST_MODULE_LOST];
        } else {
            if (restoring) mod_ok = false;   // restored() decides (and counts a loss)
            else {
                lose();
                known.clear();
            }
            mtp->truncate(t);   // rows() -1: out of step until a reset or a restore with the module's part
        }
        return nullptr;
    }

    // Model::AuxTapHook::rows (DFlash2): zero waiting rows, append committed target taps directly.
    const char *aux_rows(const float *aux_dev, int n) {
        if (!mod_ok || !dflash2) return nullptr;
        if (dflash2->append_context(aux_dev, n) != nullptr) {
            lose();
            return nullptr;
        }
        ++stats[ST_MODULE_APPENDS];
        stats[ST_MODULE_ROWS] += n;
        return nullptr;
    }

    // Model::AuxTapHook::cut (DFlash2): reset on t == 0, truncate/mark out of step on t > 0.
    const char *df_cut(int64_t t) {
        if (!dflash2) return nullptr;
        if (t == 0) {
            const bool was = mod_ok;
            mod_ok = dflash2->reset() == nullptr;
            df_known.clear();
            if (was && !mod_ok) ++stats[ST_MODULE_LOST];
        } else {
            if (restoring) mod_ok = false;
            else {
                lose();
                df_known.clear();
            }
            dflash2->truncate(t);
        }
        return nullptr;
    }

    // ---- the module in snapshots (q4g::MtpPart or q4g::DFlash2Part): saved with the main model's, back in step at a restore ----
    q4g::MtpKnownRows known;   // the module's cache rows that belong to which tokens (while out of step)
    q4g::DFlash2KnownRows df_known;
    bool restoring = false;    // a restore of the main model runs (cut() leaves the decision to restored())
    bool was_ok = false;

    q4g::MtpWaiting waiting() const {
        q4g::MtpWaiting w;
        w.n = held_n;
        for (int i = 0; i + 1 < held_n; ++i) w.next[i] = held_next[i];
        w.streams_dev = held_dev;
        return w;
    }
    bool has_module() const { return mtp != nullptr || dflash2 != nullptr; }
    // The module's state at the model's kept count t can go into a snapshot.
    bool can_keep(int64_t t) const {
        if (!mod_ok) return false;
        if (mtp) return q4g::MtpPart::can_save(*mtp, t, waiting());
        if (dflash2) return q4g::DFlash2Part::can_save(*dflash2, t);
        return false;
    }
    size_t light_part_bytes(int64_t t, bool whole) const {
        if (!can_keep(t)) return 0;
        if (mtp) return q4g::MtpPart::light_bytes(*mtp, waiting(), whole);
        return q4g::DFlash2Part::light_bytes(*dflash2, whole);
    }
    size_t rows_part_bytes(int64_t t, int64_t from) const {
        if (!can_keep(t)) return 0;
        if (mtp) return q4g::MtpPart::rows_bytes(*mtp, from);
        return q4g::DFlash2Part::rows_bytes(*dflash2, from);
    }
    const char *save_light_part(int64_t t, bool whole, std::vector<uint8_t> &out) const {
        if (mtp) return q4g::MtpPart::save_light(*mtp, t, waiting(), whole, out);
        return q4g::DFlash2Part::save_light(*dflash2, t, whole, out);
    }
    const char *save_rows_part(int64_t from, uint8_t *out) const {
        if (mtp) return q4g::MtpPart::save_rows(*mtp, from, out);
        return q4g::DFlash2Part::save_rows(*dflash2, from, out);
    }
    // Before the main model goes to another state: which module rows the cache holds now.
    void begin_restore(const q4g::Model &m) {
        was_ok = mod_ok;
        restoring = true;
        if (mtp && mod_ok && mtp->rows() >= 0) {
            const std::vector<int32_t> &h = m.history();
            if (flushed && held_n == 0 && mtp->rows() == static_cast<int64_t>(h.size())) {
                std::vector<int32_t> text(h);
                text.push_back(flushed_token);
                known.set(text.data(), static_cast<int64_t>(text.size()), mtp->rows());
            } else {
                known.set(h.data(), static_cast<int64_t>(h.size()), mtp->rows());
            }
        } else if (dflash2 && mod_ok && dflash2->rows() >= 0) {
            const std::vector<int32_t> &h = m.history();
            df_known.set(h.data(), static_cast<int64_t>(h.size()), dflash2->rows());
        }
    }
    // After the main model went to its new state (ok: it did): the module back in step from its parts.
    void restored(q4g::Model &m, bool ok, const uint8_t *light, size_t light_n, const std::vector<q4g::MtpPart::Block> &rows) {
        restoring = false;
        const int64_t t = m.tokens();
        if (!ok || t == 0) {   // t == 0: cut(0) reset the module (in step)
            if (!ok) {
                known.clear();
                df_known.clear();
            }
            if (was_ok && !mod_ok) ++stats[ST_MODULE_LOST];
            return;
        }
        if (dflash2) {
            std::vector<q4g::DFlash2Part::Block> dblocks;
            dblocks.reserve(rows.size());
            for (const q4g::MtpPart::Block &b : rows) dblocks.push_back({b.p, b.n});
            std::string why;
            if (q4g::DFlash2Part::restore(*dflash2, m.history().data(), t, light, light_n, dblocks, df_known, why)) {
                mod_ok = true;
                ++stats[ST_MODULE_RESTORED];
            } else {
                mod_ok = false;
                dflash2->truncate(-1);
                if (was_ok) ++stats[ST_MODULE_LOST];
            }
            return;
        }
        q4g::MtpWaiting w;
        w.streams_dev = held_dev;
        std::string why;
        if (q4g::MtpPart::restore(*mtp, m.history().data(), t, light, light_n, rows, known, w, why)) {
            mod_ok = true;
            held_n = w.n;
            for (int i = 0; i < q4g::MAX_VEC; ++i) held_next[i] = w.next[i];
            flushed = false;
            ++stats[ST_MODULE_RESTORED];
        } else {
            mod_ok = false;
            held_n = 0;
            flushed = false;
            mtp->truncate(-1);   // rows() -1 (cut(t) leaves rows() when it was t): no stale draft 1
            if (was_ok) ++stats[ST_MODULE_LOST];
        }
    }

    // The source's text becomes the kept tokens and the anchor.
    const char *sync(const std::vector<int32_t> &kept, int32_t anchor) {
        const size_t want = kept.size() + 1;
        bool prefix = text.size() <= want;
        for (size_t i = 0; prefix && i < text.size(); ++i) prefix = text[i] == (i < kept.size() ? kept[i] : anchor);
        if (!prefix) {
            if (src == both.get()) both->restart();   // the module's counts stay
            else src->reset();
            text.clear();
        }
        std::vector<int32_t> add;
        for (size_t i = text.size(); i < want; ++i) add.push_back(i < kept.size() ? kept[i] : anchor);
        if (add.empty()) return nullptr;
        if (const char *e = src->append(add.data(), static_cast<int>(add.size()))) {
            src->reset();
            text.clear();
            return e;
        }
        text.insert(text.end(), add.begin(), add.end());
        return nullptr;
    }
};

}  // namespace

q4_model::~q4_model() {
    if (m && draft) {
        m->set_kept_rows_hook(q4g::Model::KeptRowsHook());
        m->set_aux_tap_hook(q4g::Model::AuxTapHook());
        m->set_draft_device_bytes(0);
    }
    draft.reset();
    m.reset();
    snap_free.clear();
    for (const auto &kv : snap_live) q4g_host_free(kv.first);
    snap_live.clear();
}

namespace {

thread_local std::string g_err;

int fail(int code, const std::string &msg) {
    g_err = msg;
    return code;
}

template <typename F> auto guarded(F &&f, decltype(f()) on_error) -> decltype(f()) {
    try {
        return f();
    } catch (const std::exception &e) {
        g_err = std::string("internal error: ") + e.what();
    } catch (...) {
        g_err = "internal error";
    }
    return on_error;
}

std::string not_supported(const char *what) { return std::string(what) + ": not supported by the GPU engine"; }

// The error of a q4g::Model call: no room in the cache is a bad argument; a table row that cannot be read is an
// I/O error; the rest is an error of the engine.
int model_error(const char *e) {
    const std::string s(e);
    if (s.find("no room") != std::string::npos) return fail(Q4_ERR_ARG, s);
    if (s.find("row cannot be read") != std::string::npos) return fail(Q4_ERR_IO, s);
    return fail(Q4_ERR_INTERNAL, s);
}

// Helper for boolean debug probes (unset/empty/"0"/"false"/"no"/"off" -> false).
bool env_flag(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "no") != 0 && std::strcmp(v, "off") != 0;
}

// The draft module's part (q4g::MtpPart or q4g::DFlash2Part, whole) appended to the bytes of a whole state now.
void keep_module(q4_model &M, std::vector<uint8_t> &state) {
    Drafting *D = M.draft.get();
    const int64_t t = M.m->tokens();
    if (D != nullptr && D->can_keep(t)) (void)D->save_light_part(t, true, state);
}

// Splits either an MtpPart or a DFlash2Part tail off `data[0..size)`.
void split_module_part(const uint8_t *data, size_t size, size_t &main_n, const uint8_t *&part, size_t &part_n) {
    q4g::MtpPart::split(data, size, main_n, part, part_n);
    if (part == nullptr) q4g::DFlash2Part::split(data, size, main_n, part, part_n);
}

// load_state of bytes that may end with the draft module's part (taken off a local slice without mutating the
// caller's buffer); the module is then back in step from it.
const char *load_state_and_module(q4_model &M, const uint8_t *data, size_t size) {
    size_t main_n = size, part_n = 0;
    const uint8_t *part = nullptr;
    split_module_part(data, size, main_n, part, part_n);
    const std::vector<uint8_t> main_bytes(data, data + main_n);
    const std::vector<uint8_t> module(part, part + part_n);
    Drafting *D = M.draft && M.draft->has_module() ? M.draft.get() : nullptr;
    if (D) D->begin_restore(*M.m);
    const char *e = M.m->load_state(main_bytes);
    if (D) D->restored(*M.m, e == nullptr, part ? module.data() : nullptr, module.size(), {});
    return e;
}

// The model's sequence state becomes that of `seq`. When `restore_pending` is false (caller is about to drop or
// replace pending), skip re-evaluating `seq->pending` on the device. Q4_OK, or an error code (the text in g_err).
int make_resident(q4_seq *seq, bool restore_pending = true) {
    q4_model &M = *seq->model;
    if (M.resident == seq) return Q4_OK;
    q4g::Model &m = *M.m;
    if (q4_seq *old = M.resident) {
        if (old->n_tokens == 0 && old->pending.empty() && m.tokens() == 0 && m.pending() == 0) {
            old->empty = true;
            std::vector<uint8_t>().swap(old->saved);
            M.resident = nullptr;
        } else {
            // A pending block is not part of a state: drop it on the device; its tokens stay with the sequence.
            if (m.pending() > 0)
                if (const char *e = m.commit(0)) return fail(Q4_ERR_INTERNAL, std::string("swap: ") + e);
            if (const char *e = m.save_state(old->saved)) return fail(Q4_ERR_INTERNAL, std::string("swap: save: ") + e);
            keep_module(M, old->saved);
            old->empty = false;
            M.swap_bytes += old->saved.size();
            M.resident = nullptr;
        }
    }
    if (seq->empty) {
        if (const char *e = m.reset()) return fail(Q4_ERR_INTERNAL, std::string("swap: reset: ") + e);
    } else {
        M.swap_bytes += seq->saved.size();
        if (const char *e = load_state_and_module(M, seq->saved.data(), seq->saved.size())) {
            if (std::string(e).find("upload") != std::string::npos) {
                m.reset();
                seq->n_tokens = 0;
                seq->empty = true;
                std::vector<uint8_t>().swap(seq->saved);
            }
            return fail(Q4_ERR_INTERNAL, std::string("swap: load: ") + e);
        }
        std::vector<uint8_t>().swap(seq->saved);
    }
    ++M.swaps;
    ++M.runs;
    M.resident = seq;
    if (restore_pending && !seq->pending.empty()) {
        int32_t argmax[q4g::MAX_VEC];
        if (const char *e = m.eval_block(seq->pending.data(), static_cast<int>(seq->pending.size()), argmax, false)) {
            seq->pending.clear();
            return fail(Q4_ERR_INTERNAL, std::string("swap: the pending block: ") + e);
        }
    }
    return Q4_OK;
}

// Drops the pending block of `seq`, which is resident.
int drop_pending(q4_seq *seq) {
    q4g::Model &m = *seq->model->m;
    seq->pending.clear();
    if (m.pending() > 0)
        if (const char *e = m.commit(0)) return fail(Q4_ERR_INTERNAL, e);
    return Q4_OK;
}

int check_call(const q4_seq *seq, const int32_t *tokens, int32_t n, int32_t mode, const float *logits) {
    if (!seq || !tokens || n < 1) return fail(Q4_ERR_ARG, "bad argument: a sequence and at least one token are needed");
    if (mode != Q4_LOGITS_NONE && mode != Q4_LOGITS_LAST && mode != Q4_LOGITS_ALL)
        return fail(Q4_ERR_ARG, "bad argument: unknown logits mode");
    if (mode != Q4_LOGITS_NONE && !logits) return fail(Q4_ERR_ARG, "bad argument: logits is NULL");
    const int32_t vocab = seq->model->m->vocab();
    for (int32_t i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= vocab)
            return fail(Q4_ERR_ARG, "token " + std::to_string(tokens[i]) + " is outside the vocabulary");
    if (seq->n_tokens + n > seq->model->opt.max_tokens)
        return fail(Q4_ERR_ARG, "the cache of the sequence has no room for these tokens (" + std::to_string(seq->n_tokens) +
                                    " + " + std::to_string(n) + " > " + std::to_string(seq->model->opt.max_tokens) + ")");
    return Q4_OK;
}

int run_eval(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t mode, float *logits) {
    if (int rc = check_call(seq, tokens, n, mode, logits)) return rc;
    if (int rc = make_resident(seq, false)) return rc;
    if (int rc = drop_pending(seq)) return rc;
    q4g::Model &m = *seq->model->m;
    const char *e = nullptr;
    if (mode == Q4_LOGITS_ALL) {
        const size_t V = static_cast<size_t>(m.vocab());
        const int B = seq->model->opt.block;
        int32_t argmax[q4g::MAX_VEC];
        for (int32_t i = 0; i < n && e == nullptr;) {
            const int k = n - i >= B ? B : 1;
            e = m.eval_block(tokens + i, k, argmax, true, logits + static_cast<size_t>(i) * V);
            if (e == nullptr) i += k;
        }
    } else {
        int32_t next = 0;
        e = m.eval(tokens, n, mode == Q4_LOGITS_LAST ? logits : nullptr, &next);
    }
    seq->n_tokens = m.tokens();
    ++seq->generation;
    seq->last_call = ++seq->model->runs;
    seq->last_rows = e == nullptr && m.last_rows() > 0 ? 1 : 0;
    seq->last_first = m.last_rows() - 1;
    if (Drafting *D = seq->model->draft.get()) {   // a plain step after a draft: nothing was verified
        D->wait_seq = nullptr;
        D->wait_block.clear();
    }
    return e ? model_error(e) : Q4_OK;
}

int run_peek(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t mode, float *logits) {
    if (int rc = check_call(seq, tokens, n, mode, logits)) return rc;
    if (n > q4g::MAX_VEC)
        return fail(Q4_ERR_ARG, "a q4_peek block of " + std::to_string(n) + " tokens (more than " +
                                    std::to_string(q4g::MAX_VEC) + "): " + not_supported("q4_peek"));
    if (int rc = make_resident(seq, false)) return rc;
    if (int rc = drop_pending(seq)) return rc;
    q4g::Model &m = *seq->model->m;
    int32_t argmax[q4g::MAX_VEC];
    const char *e = nullptr;
    if (mode == Q4_LOGITS_ALL) {
        e = m.eval_block(tokens, n, argmax, false, logits);
    } else if (mode == Q4_LOGITS_LAST) {
        std::vector<float> all(static_cast<size_t>(n) * static_cast<size_t>(m.vocab()));
        e = m.eval_block(tokens, n, argmax, false, all.data());
        if (e == nullptr)
            std::memcpy(logits, all.data() + static_cast<size_t>(n - 1) * m.vocab(), static_cast<size_t>(m.vocab()) * sizeof(float));
    } else {
        e = m.eval_block(tokens, n, argmax, false, nullptr);
    }
    seq->last_call = ++seq->model->runs;
    seq->last_rows = 0;
    if (e) return model_error(e);
    seq->pending.assign(tokens, tokens + n);
    seq->last_rows = n;
    seq->last_first = 0;
    return Q4_OK;
}

q4_model *load_model(const char *weights_path, const char *tables_path, int32_t flags, const q4g::ModelOptions &opt) {
    if (!weights_path || !tables_path || (flags & ~Q4_LOAD_TABLES_IN_MEMORY) != 0) {
        g_err = "bad argument: a path is NULL or a flag is unknown";
        return nullptr;
    }
    std::string err;
    q4g::ModelOptions o = opt;
    o.exact_blocks = true;   // q4_peek + q4_commit: the bits of single tokens (the head of this file)
    std::unique_ptr<q4g::Model> m = q4g::Model::load(weights_path, tables_path, o, err);
    if (!m) {
        g_err = err.empty() ? "the model could not be loaded" : err;
        return nullptr;
    }
    q4_model *out = new q4_model();
    out->m = std::move(m);
    out->opt = o;
    return out;
}

}  // namespace

extern "C" {

const char *q4_last_error(void) { return g_err.c_str(); }

int q4_files_verify(const char *weights_path, const char *tables_path) {
    return guarded(
        [&]() -> int {
            if (!weights_path || !tables_path) return fail(Q4_ERR_ARG, "bad argument: a path is NULL");
            std::string err;
            std::unique_ptr<q4::File> w = q4::File::open(weights_path, q4::KIND_WEIGHTS, false, err);
            if (!w) return fail(Q4_ERR_FORMAT, err);
            std::unique_ptr<q4::File> t = q4::File::open(tables_path, q4::KIND_TABLES, false, err);
            if (!t) return fail(Q4_ERR_FORMAT, err);
            if (w->pair_id != t->pair_id)
                return fail(Q4_ERR_FORMAT, "the weights file and the row-table file are not from the same conversion");
            if (!w->verify(err) || !t->verify(err)) return fail(Q4_ERR_FORMAT, err);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- the extra functions of the GPU engine ---- */

// q4_model_load with the options of the GPU engine. max_tokens: tokens one sequence can hold (<= 0: 4096);
// block: positions of the largest prompt block (1..8; <= 0: 8); cache_format: 0 binary16, 1 float32.
Q4_API q4_model *q4gpu_model_load(const char *weights_path, const char *tables_path, int32_t flags, int32_t max_tokens,
                                  int32_t block, int32_t cache_format) {
    return guarded(
        [&]() -> q4_model * {
            q4g::ModelOptions opt;
            if (max_tokens > 0) opt.max_tokens = max_tokens;
            if (block > 0) opt.block = block;
            opt.cache_format = cache_format;
            return load_model(weights_path, tables_path, flags, opt);
        },
        static_cast<q4_model *>(nullptr));
}

// How often the model's sequence state was switched between two q4_seq, and the bytes saved and loaded for it.
Q4_API void q4gpu_model_swaps(const q4_model *model, uint64_t *n_swaps, uint64_t *n_bytes) {
    if (n_swaps) *n_swaps = model ? model->swaps : 0;
    if (n_bytes) *n_bytes = model ? model->swap_bytes : 0;
}

// The device results of the last q4_eval or q4_peek of `seq` (see the head of this file): returns their id (> 0), writes
// the argmax of each position (q4_eval: 1, its last token; q4_peek: n) to argmax (at most cap values) and their count to
// *n_rows. 0 and *n_rows = 0 when there are none (another call ran a step since, or the call failed).
Q4_API int64_t q4gpu_last_call(const q4_seq *seq, int32_t *argmax, int32_t cap, int32_t *n_rows) {
    if (n_rows) *n_rows = 0;
    if (!seq || seq->model->resident != seq || seq->last_call == 0 || seq->last_call != seq->model->runs || seq->last_rows <= 0)
        return 0;
    const q4g::Model &m = *seq->model->m;
    for (int32_t i = 0; i < seq->last_rows && i < cap && argmax; ++i) argmax[i] = m.last_argmax(seq->last_first + i);
    if (n_rows) *n_rows = seq->last_rows;
    return static_cast<int64_t>(seq->last_call);
}

// Row `row` of the logits of the results `call` of q4gpu_last_call (n_vocab floats). Q4_ERR_STATE when they are gone.
Q4_API int q4gpu_call_logits(const q4_seq *seq, int64_t call, int32_t row, float *out) {
    return guarded(
        [&]() -> int {
            if (!seq || !out) return fail(Q4_ERR_ARG, "bad argument for q4gpu_call_logits");
            if (call <= 0 || seq->model->resident != seq || static_cast<uint64_t>(call) != seq->last_call ||
                seq->last_call != seq->model->runs)
                return fail(Q4_ERR_STATE, "the results of that call are gone (another call ran a step of the model)");
            if (row < 0 || row >= seq->last_rows) return fail(Q4_ERR_ARG, "no such row of the call");
            if (const char *e = seq->model->m->last_logits(seq->last_first + row, out)) return fail(Q4_ERR_INTERNAL, e);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

// A part of a prompt when more tokens follow: n tokens (a multiple of 8) kept with no LM head at all (all n
// positions in wide steps, q4g::Model::eval_more). next: the first token of the caller's next call on this sequence
// (the draft module gets it as the token after the last position; another token there only makes worse drafts).
// The kept state has the bits that q4_eval of the same tokens gives. No results for q4gpu_last_call (0 rows): read
// the last part of the prompt with q4_eval. Q4_ERR_ARG when n is not a multiple of 8 (nothing changes then).
Q4_API int q4gpu_eval_more(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t next) {
    return guarded(
        [&]() -> int {
            if (int rc = check_call(seq, tokens, n, Q4_LOGITS_NONE, nullptr)) return rc;
            if (n % q4g::MAX_VEC != 0) return fail(Q4_ERR_ARG, "bad argument: q4gpu_eval_more takes a multiple of 8 tokens");
            if (next < 0 || next >= seq->model->m->vocab()) return fail(Q4_ERR_ARG, "bad argument: next is outside the vocabulary");
            if (int rc = make_resident(seq, false)) return rc;
            if (int rc = drop_pending(seq)) return rc;
            q4g::Model &m = *seq->model->m;
            const char *e = m.eval_more(tokens, n, next);
            seq->n_tokens = m.tokens();
            ++seq->generation;
            seq->last_call = ++seq->model->runs;
            seq->last_rows = 0;
            if (Drafting *D = seq->model->draft.get()) {   // a plain step after a draft: nothing was verified
                D->wait_seq = nullptr;
                D->wait_block.clear();
            }
            return e ? model_error(e) : Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

// The largest wide prompt step of the model from now on (q4g::Model::set_prompt_block): 0 turns the wide steps off,
// else a multiple of 8 in 16..512. The kept state and the output do not depend on it. Q4_OK or Q4_ERR_ARG.
Q4_API int q4gpu_set_prompt_block(q4_model *model, int32_t positions) {
    return guarded(
        [&]() -> int {
            if (!model) return fail(Q4_ERR_ARG, "bad argument: model is NULL");
            if (const char *e = model->m->set_prompt_block(positions)) return fail(Q4_ERR_ARG, e);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

// Drafts for q4gpu_draft (see the head of this file). mode: 0 off, 1 lookup, 2 mtp, 3 both, 4 script (tests).
// mtp_path: the draft module's file (q4convert.py --mtp-only), needed for 2 and 3, optional for 4 (the module is then
// kept in step but not asked; for tests), not allowed for 0 and 1. max_drafts: 1..7 (<= 0: 7). fixed_block: 0 the
// adaptive policy (marginal), 2..8 blocks of that size. mtp_pass_ms: the ms of one module pass for the policy (< 0: the
// board measurement, 3.83). cost_ms: NULL (the board's cost table) or 8 values, ms of a block of 1..8 positions.
// Afterwards the module (if any) is in step only from the next reset of a sequence (its rows start there).
Q4_API int q4gpu_draft_setup(q4_model *model, int32_t mode, const char *mtp_path, int32_t max_drafts, int32_t fixed_block,
                             double mtp_pass_ms, const double *cost_ms) {
    return guarded(
        [&]() -> int {
            if (!model) return fail(Q4_ERR_ARG, "bad argument: model is NULL");
            if (mode < DRAFT_OFF || mode > DRAFT_DFLASH2_BOTH) return fail(Q4_ERR_ARG, "unknown draft mode");
            const bool with_path = mtp_path != nullptr && mtp_path[0] != '\0';
            const bool is_dflash2 = (mode == DRAFT_DFLASH2 || mode == DRAFT_DFLASH2_BOTH);
            if ((mode == DRAFT_MTP || mode == DRAFT_BOTH) && !with_path)
                return fail(Q4_ERR_ARG, "draft modes mtp and both need the draft module's file");
            if (is_dflash2 && !with_path)
                return fail(Q4_ERR_ARG, "draft modes dflash2 and dflash2_both need the DFlash2 .q4df file");
            if ((mode == DRAFT_OFF || mode == DRAFT_LOOKUP) && with_path)
                return fail(Q4_ERR_ARG, "a draft module file is only for the draft modes mtp, both, script, dflash2 and dflash2_both");
            if (fixed_block < 0 || fixed_block == 1 || fixed_block > q4g::MAX_VEC) return fail(Q4_ERR_ARG, "fixed_block must be 0 or 2..8");
            q4g::Model &m = *model->m;
            if (model->draft) {   // a new setup replaces the old one
                m.set_kept_rows_hook(q4g::Model::KeptRowsHook());
                m.set_aux_tap_hook(q4g::Model::AuxTapHook());
                m.set_draft_device_bytes(0);
                model->draft.reset();
            }
            if (mode == DRAFT_OFF) return Q4_OK;
            std::unique_ptr<Drafting> D(new Drafting());
            D->mode = mode;
            D->max_drafts = max_drafts <= 0 ? q4g::MAX_DRAFTS : std::min(max_drafts, q4g::MAX_DRAFTS);
            q4g::PolicyOptions po;
            if (cost_ms != nullptr) {
                for (int n = 1; n <= q4g::MAX_VEC; ++n) po.cost.ms[n] = cost_ms[n - 1];
            } else if (is_dflash2) {
                // Orin Form-8 / float-read eval_block(1..8) medians measured on W4-gen5050 (#320).
                static constexpr double kForm8BlockMs[q4g::MAX_VEC] = {26.12, 31.69, 38.39, 44.09, 52.53, 58.97, 72.77, 81.03};
                for (int n = 1; n <= q4g::MAX_VEC; ++n) po.cost.ms[n] = kForm8BlockMs[n - 1];
            }
            po.max_block = D->max_drafts + 1;
            po.fixed_block = fixed_block;
            if (is_dflash2) {
                po.criterion = q4g::Criterion::ratio;
                po.prior_q = 0.75;
                po.prior_weight = 2.0;
                po.explore_deeper_every = 4;
            }
            if (const char *ce = std::getenv("Q4G_DRAFT_CRITERION")) {
                if (std::strcmp(ce, "ratio") == 0) po.criterion = q4g::Criterion::ratio;
                else if (std::strcmp(ce, "marginal") == 0) po.criterion = q4g::Criterion::marginal;
            }
            D->policy.reset(new q4g::BlockPolicy(po));
            if (const char *e = D->policy->check()) return fail(Q4_ERR_ARG, std::string("the draft policy: ") + e);
            q4g::LookupOptions lo;
            lo.capacity = model->opt.max_tokens + 16;
            lo.max_drafts = D->max_drafts;
            D->lookup.reset(new q4g::LookupSource(lo));
            if (const char *e = D->lookup->check()) return fail(Q4_ERR_ARG, std::string("the lookup source: ") + e);
            if (is_dflash2) {
                q4g::DFlash2Options dfo;
                dfo.lm_head_dev = m.lm_head_dev();
                dfo.vocab = m.vocab();
                std::string err;
                D->dflash2 = q4g::DFlash2::load(m.core(), mtp_path, dfo, err);
                if (!D->dflash2) return fail(Q4_ERR_FORMAT, "the DFlash2 draft model: " + err);
                const double pms = mtp_pass_ms < 0 ? q4g::DFlash2Source::kBoardPassMs : mtp_pass_ms;
                D->dfsrc.reset(new q4g::DFlash2Source(D->dflash2.get(), D->max_drafts, pms));
                q4g::CombinedOptions co;
                co.prior_q = 0.75;
                co.prior_weight = 2.0;
                if (mode == DRAFT_DFLASH2) co.threshold = 2.0;   // DFlash2 first; lookup only if out of step
                else co.threshold = 0.70;                        // keep high-accept DFlash2 ahead of weak 1-tok lookups
                if (mode == DRAFT_DFLASH2_BOTH) {
                    if (const char *te = std::getenv("Q4G_BOTH_THRESHOLD")) {
                        char *end = nullptr;
                        const double v = std::strtod(te, &end);
                        if (end != te && *end == '\0' && std::isfinite(v)) co.threshold = v;
                    }
                }
                D->both.reset(new q4g::CombinedSource(*D->lookup, *D->dfsrc, co));
            } else if (with_path) {
                q4g::MtpOptions mo;
                mo.max_tokens = model->opt.max_tokens;
                mo.cache_format = model->opt.cache_format;
                mo.lm_head_dev = m.lm_head_dev();   // shared, not a second copy
                mo.shared_wide_arena = m.wide_arena_dev();
                mo.shared_wide_arena_bytes = m.wide_arena_bytes();
                std::string err;
                D->mtp = q4g::Mtp::load(m.core(), mtp_path, mo, err);
                if (!D->mtp) return fail(Q4_ERR_FORMAT, "the draft module: " + err);
                D->held_dev = static_cast<float *>(q4g_dev_alloc(static_cast<size_t>(q4g::MAX_VEC) * D->mtp->hh() * sizeof(float)));
                if (D->held_dev == nullptr) return fail(Q4_ERR_INTERNAL, "no device memory for the rows of the draft module");
                D->msrc.reset(new q4g::MtpSource(D->mtp.get(), D->max_drafts, mtp_pass_ms < 0 ? q4g::MtpSource::kBoardPassMs : mtp_pass_ms));
                q4g::CombinedOptions co;
                if (mode == DRAFT_MTP) co.threshold = 2.0;   // the module first; the lookup drafts when it has none
                if (mode == DRAFT_BOTH) {
                    if (const char *te = std::getenv("Q4G_BOTH_THRESHOLD")) {
                        char *end = nullptr;
                        const double v = std::strtod(te, &end);
                        if (end != te && *end == '\0' && std::isfinite(v)) co.threshold = v;
                    }
                }
                D->both.reset(new q4g::CombinedSource(*D->lookup, *D->msrc, co));
            }
            D->script.vocab = m.vocab();
            D->src = mode == DRAFT_LOOKUP ? static_cast<q4g::DraftSource *>(D->lookup.get())
                     : mode == DRAFT_SCRIPT ? static_cast<q4g::DraftSource *>(&D->script)
                                            : static_cast<q4g::DraftSource *>(D->both.get());
            D->src->reset();
            if (D->dflash2) {
                m.set_draft_device_bytes(D->dflash2->device_bytes());
                std::string budget_err;
                if (!m.check_vram_limit(budget_err)) {
                    m.set_draft_device_bytes(0);
                    return fail(Q4_ERR_INTERNAL, budget_err);
                }
                Drafting *d = D.get();
                q4g::Model::AuxTapHook hook;
                hook.tap_layers = D->dflash2->target_layer_ids();
                hook.rows = [d](const float *aux_dev, int n) { return d->aux_rows(aux_dev, n); };
                hook.cut = [d](int64_t t) { return d->df_cut(t); };
                m.set_aux_tap_hook(std::move(hook));
                D->mod_ok = m.tokens() == 0 && m.pending() == 0 && D->dflash2->reset() == nullptr;
                m.prepare_wide_arena();
                m.log_vram("dflash2");
            } else if (D->mtp) {
                const uint64_t held_b = static_cast<uint64_t>(q4g::MAX_VEC) * static_cast<uint64_t>(D->mtp->hh()) * sizeof(float);
                m.set_draft_device_bytes(held_b);
                std::string budget_err;
                if (!m.check_vram_limit(budget_err)) {
                    m.set_draft_device_bytes(0);
                    return fail(Q4_ERR_INTERNAL, budget_err);
                }
                Drafting *d = D.get();
                q4g::Model *mp = &m;
                q4g::Model::KeptRowsHook hook;
                hook.rows = [d, mp](const float *h, const int32_t *next, int n, bool head) { return d->rows(*mp, h, next, n, head); };
                hook.cut = [d](int64_t t) { return d->cut(t); };
                m.set_kept_rows_hook(hook);
                // In step now when the model holds nothing; otherwise from the next reset.
                D->mod_ok = m.tokens() == 0 && m.pending() == 0 && D->mtp->reset() == nullptr;
                m.log_vram("mtp");
            } else {
                m.prepare_wide_arena();
                m.log_vram("lookup");
            }
            model->draft = std::move(D);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

// The expected text of the script mode (tests): tokens [n]; every draft whose position hashes to a multiple of
// wrong_every (> 0) is made wrong (token + 1).
Q4_API int q4gpu_draft_script(q4_model *model, const int32_t *tokens, int64_t n, int32_t wrong_every) {
    if (!model || !model->draft || model->draft->mode != DRAFT_SCRIPT || n < 0 || (n > 0 && !tokens))
        return fail(Q4_ERR_STATE, "q4gpu_draft_script needs the draft mode script");
    Drafting &D = *model->draft;
    D.script.ref.assign(tokens, tokens + n);
    D.script.wrong_every = wrong_every;
    D.src->reset();
    D.text.clear();
    return Q4_OK;
}

// Up to `max` drafts for the tokens after `anchor` (the next token of the sequence, chosen by the caller and not yet kept)
// into out. Returns how many (0 .. min(max, 7)), or an error code. The kept tokens of the sequence do not change; the
// draft module may run (it appends its waiting rows with the anchor, then makes its drafts).
Q4_API int32_t q4gpu_draft(q4_seq *seq, int32_t anchor, int32_t max, int32_t *out) {
    return guarded(
        [&]() -> int32_t {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            q4_model &M = *seq->model;
            Drafting *D = M.draft.get();
            if (D == nullptr) return 0;
            q4g::Model &m = *M.m;
            if (anchor < 0 || anchor >= m.vocab()) return fail(Q4_ERR_ARG, "the anchor is outside the vocabulary");
            max = std::min(max, D->max_drafts);
            if (max <= 0) return 0;
            if (!out) return fail(Q4_ERR_ARG, "bad argument: out is NULL");
            if (int rc = make_resident(seq)) return rc;
            ++D->stats[ST_CALLS];
            D->wait_seq = nullptr;
            D->wait_block.clear();
            if (D->mtp && D->mod_ok) D->flush(anchor, true);
            if (D->sync(m.history(), anchor) != nullptr) return 0;   // the source starts again at the next call
            q4g::DraftPlan plan;
            D->src->plan(max, plan);
            q4g::Drafts d;
            double ms = 0;
            // Q4G_DRAFT_PROBE in the environment: one line per call on stderr (the module's state, the plan, the choice).
            static const bool probe = env_flag("Q4G_DRAFT_PROBE");
            int probe_k = -1;
            if (plan.costly()) {
                const int k = D->policy->choose_drafts(plan, max + 1);
                probe_k = k;
                if (k > 0) D->src->propose(k, d);
                d.n = std::max(0, std::min(d.n, k));
                ms = plan.cost_of(d.n);
            } else {
                D->src->propose(max, d);
                d.n = std::max(0, std::min(d.n, max));
                const int n = D->policy->choose(d, max + 1);
                d.n = std::min(d.n, n - 1);
            }
            if (probe) {
                const long long mod_rows = D->mtp ? static_cast<long long>(D->mtp->rows())
                                                  : D->dflash2 ? static_cast<long long>(D->dflash2->rows()) : -2LL;
                const int mod_ready = (D->mtp && D->mtp->draft_ready()) || (D->dflash2 && D->dflash2->rows() >= 1) ? 1 : 0;
                std::fprintf(stderr,
                             "draft_probe t %lld max %d: mod_ok %d rows %lld held %d flushed %d ready %d, plan max %d costly %d q0 %.3f "
                             "q1 %.3f, k %d, got %d, pick %d, rate %.4f\n",
                             static_cast<long long>(m.tokens()), max, D->mod_ok ? 1 : 0, mod_rows, D->held_n,
                             D->flushed ? 1 : 0, mod_ready, plan.max, plan.costly() ? 1 : 0, plan.q[0], plan.q[1], probe_k, d.n,
                             D->both ? static_cast<int>(D->both->last_pick()) : -1, D->policy->rate());
            }
            if (d.n <= 0) {
                D->policy->observe(1, 0, ms);
                return 0;
            }
            ++D->stats[ST_DRAFT_STEPS];
            D->stats[ST_DRAFTS] += d.n;
            if (D->mode == DRAFT_SCRIPT) ++D->stats[ST_PICK_SCRIPT];
            else if (D->mode == DRAFT_LOOKUP) ++D->stats[ST_PICK_LOOKUP];
            else if (D->both->last_pick() == q4g::CombinedSource::MODULE) ++D->stats[ST_PICK_MODULE];
            else ++D->stats[ST_PICK_LOOKUP];
            D->wait_seq = seq;
            D->wait_block.assign(1, anchor);
            D->wait_block.insert(D->wait_block.end(), d.token, d.token + d.n);
            D->wait_ms = ms;
            std::memcpy(out, d.token, static_cast<size_t>(d.n) * sizeof(int32_t));
            return d.n;
        },
        static_cast<int32_t>(Q4_ERR_INTERNAL));
}

// The draft counters (the ST_* indices above, ST_COUNT values; cumulative since the setup, but the module's state now):
// writes min(cap, ST_COUNT) values, returns ST_COUNT (0 without drafts).
Q4_API int32_t q4gpu_draft_stats(const q4_model *model, int64_t *out, int32_t cap) {
    if (!model || !model->draft) return 0;
    const Drafting &D = *model->draft;
    int64_t v[ST_COUNT];
    std::memcpy(v, D.stats, sizeof v);
    v[ST_MODULE_LOADED] = D.has_module() ? 1 : 0;
    v[ST_MODULE_READY] = D.has_module() && D.mod_ok ? 1 : 0;
    v[ST_MODULE_DRAFT_PASSES] = D.msrc ? D.msrc->passes() : D.dfsrc ? D.dfsrc->passes() : 0;
    v[ST_MODULE_NOW_ROWS] = D.mtp ? D.mtp->rows() : D.dflash2 ? D.dflash2->rows() : 0;
    v[ST_MODULE_WAITING] = D.mtp && D.mod_ok ? D.held_n : 0;
    for (int32_t i = 0; i < cap && i < ST_COUNT && out; ++i) out[i] = v[i];
    return ST_COUNT;
}

// Sliding-window size of the active draft ring cache (DFlash2), or 0 when no sliding-window draft model is loaded.
Q4_API int32_t q4gpu_draft_window(const q4_model *model) {
    if (!model || !model->draft || !model->draft->dflash2) return 0;
    return model->draft->dflash2->sliding_window();
}

/* ---- model ---- */

q4_model *q4_model_load(const char *weights_path, const char *tables_path, int32_t flags) {
    return guarded([&]() -> q4_model * { return load_model(weights_path, tables_path, flags, q4g::ModelOptions()); },
                   static_cast<q4_model *>(nullptr));
}

void q4_model_free(q4_model *model) { delete model; }

int64_t q4_model_describe(const q4_model *model, char *buf, uint64_t cap) {
    return guarded(
        [&]() -> int64_t {
            if (!model) return fail(Q4_ERR_ARG, "bad argument: model is NULL");
            const q4::Hparams &hp = model->m->core().hp;
            const q4g::ModelInfo &info = model->m->info();
            int n_sparse = 0;
            for (int t : hp.layer_type) n_sparse += t == q4::LAYER_SPARSE;
            std::ostringstream o;
            o << "vocab " << hp.vocab << ", hidden " << hp.hidden << ", layers " << hp.n_layers << " (" << n_sparse
              << " sparse attention, " << hp.n_layers - n_sparse << " Gated DeltaNet)\n";
            o << "residual streams " << hp.hc << ", experts " << hp.n_experts << " (top " << hp.top_k << ")\n";
            o << "GPU engine (libq4gpu): blocks of " << model->opt.block << " positions, room for " << model->opt.max_tokens
              << " tokens, cache " << (model->opt.cache_format == q4g::ATTN_F32 ? "float32" : "binary16") << "\n";
            o << "device memory: matrices " << info.device_weight_bytes << " bytes, small tensors " << info.device_small_bytes
              << ", state " << info.device_state_bytes << ", steps " << info.device_step_bytes << "; load "
              << info.load_seconds << " s\n";
            const std::string s = o.str();
            if (buf && cap > 0) {
                const size_t n = std::min<size_t>(s.size(), static_cast<size_t>(cap - 1));
                std::memcpy(buf, s.data(), n);
                buf[n] = '\0';
            }
            return static_cast<int64_t>(s.size());
        },
        static_cast<int64_t>(Q4_ERR_INTERNAL));
}

int32_t q4_model_n_vocab(const q4_model *model) { return model ? model->m->vocab() : 0; }
int32_t q4_model_n_hidden(const q4_model *model) { return model ? model->m->core().hp.hidden : 0; }
int32_t q4_model_n_layers(const q4_model *model) { return model ? model->m->n_layers() : 0; }
int32_t q4_model_hc_count(const q4_model *model) { return model ? model->m->core().hp.hc : 0; }

uint64_t q4_model_state_bytes(const q4_model *, int64_t) {
    g_err = not_supported("q4_model_state_bytes");
    return 0;
}

int32_t q4_model_n_tables(const q4_model *model) {
    return model ? static_cast<int32_t>(model->m->core().tables.size()) : 0;
}

int64_t q4_model_table_rows(const q4_model *model, int32_t table) {
    if (!model || table < 0 || table >= q4_model_n_tables(model)) return 0;
    return model->m->core().tables[static_cast<size_t>(table)]->n_rows;
}

int32_t q4_model_table_dim(const q4_model *model, int32_t table) {
    if (!model || table < 0 || table >= q4_model_n_tables(model)) return 0;
    return model->m->core().tables[static_cast<size_t>(table)]->dim;
}

int q4_model_read_rows(const q4_model *model, int32_t table, const int64_t *rows, int32_t n, float *out) {
    return guarded(
        [&]() -> int {
            if (!model || table < 0 || table >= q4_model_n_tables(model) || n < 0 || (n > 0 && (!rows || !out)))
                return fail(Q4_ERR_ARG, "bad argument for q4_model_read_rows");
            const q4::RowSource &src = *model->m->core().tables[static_cast<size_t>(table)];
            for (int32_t i = 0; i < n; ++i)
                if (rows[i] < 0 || rows[i] >= src.n_rows)
                    return fail(Q4_ERR_ARG, "row " + std::to_string(rows[i]) + " is outside the table");
            std::string err;
            if (!src.read_rows(rows, n, out, err)) return fail(Q4_ERR_IO, err);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

void q4_model_table_io(const q4_model *model, uint64_t *n_reads, uint64_t *n_bytes) {
    if (n_reads) *n_reads = model ? model->m->core().table_io.reads.load() : 0;
    if (n_bytes) *n_bytes = model ? model->m->core().table_io.bytes.load() : 0;
}

uint64_t q4_model_tensor_size(const q4_model *, const char *) {
    g_err = not_supported("q4_model_tensor_size");
    return 0;
}

int q4_model_tensor_decode(const q4_model *, const char *, float *, uint64_t) {
    return fail(Q4_ERR_STATE, not_supported("q4_model_tensor_decode"));
}

/* ---- sequence ---- */

q4_seq *q4_seq_new(const q4_model *model) {
    return guarded(
        [&]() -> q4_seq * {
            if (!model) {
                g_err = "bad argument: model is NULL";
                return nullptr;
            }
            q4_seq *s = new q4_seq();
            s->model = const_cast<q4_model *>(model);   // the swap of the resident state changes the model
            return s;
        },
        static_cast<q4_seq *>(nullptr));
}

void q4_seq_free(q4_seq *seq) {
    if (!seq) return;
    if (seq->model->resident == seq) {
        guarded(
            [&]() -> int {
                drop_pending(seq);
                return 0;
            },
            0);
        seq->model->resident = nullptr;   // the next sequence resets or loads the state
    }
    if (Drafting *D = seq->model->draft.get())
        if (D->wait_seq == seq) {
            D->wait_seq = nullptr;
            D->wait_block.clear();
        }
    delete seq;
}

void q4_seq_reset(q4_seq *seq) {
    if (!seq) return;
    guarded(
        [&]() -> int {
            seq->pending.clear();
            seq->n_tokens = 0;
            ++seq->generation;
            ++seq->model->runs;
            if (seq->model->resident == seq) {
                q4g::Model &m = *seq->model->m;
                if (m.pending() > 0) m.commit(0);
                if (const char *e = m.reset()) {
                    g_err = e;
                    seq->model->resident = nullptr;   // reset again when it is used next
                }
            }
            seq->empty = true;
            std::vector<uint8_t>().swap(seq->saved);
            return 0;
        },
        0);
}

int64_t q4_seq_n_tokens(const q4_seq *seq) { return seq ? seq->n_tokens : 0; }

int q4_seq_set_max_block(q4_seq *seq, int32_t max_block) {
    if (!seq || max_block < 1 || max_block > 4096) return fail(Q4_ERR_ARG, "bad argument: max_block must be 1..4096");
    return Q4_OK;   // no effect: the GPU engine uses the block of its options (see the head of this file)
}

int q4_eval(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t logits_mode, float *logits) {
    return guarded([&]() -> int { return run_eval(seq, tokens, n, logits_mode, logits); }, Q4_ERR_INTERNAL);
}

int q4_peek(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t logits_mode, float *logits) {
    return guarded([&]() -> int { return run_peek(seq, tokens, n, logits_mode, logits); }, Q4_ERR_INTERNAL);
}

int q4_commit(q4_seq *seq, int32_t k) {
    return guarded(
        [&]() -> int {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            const int32_t n = static_cast<int32_t>(seq->pending.size());
            if (n == 0) return fail(Q4_ERR_STATE, "q4_commit without a pending q4_peek block");
            if (k < 0 || k > n) return fail(Q4_ERR_ARG, "k must be between 0 and the " + std::to_string(n) + " pending tokens");
            if (int rc = make_resident(seq, k > 0)) return rc;
            q4g::Model &m = *seq->model->m;
            if (Drafting *D = seq->model->draft.get()) {
                // The block of the last q4gpu_draft: the policy learns how many drafts were right.
                if (D->wait_seq == seq && D->wait_block == seq->pending && k >= 1) {
                    const int nb = static_cast<int>(D->wait_block.size()), accepted = k - 1;
                    D->policy->observe(nb, accepted, D->wait_ms);
                    ++D->stats[ST_VERIFIED];
                    for (int i = 0; i < nb - 1 && i <= accepted; ++i) {
                        ++D->stats[ST_TRIED + i];
                        if (i < accepted) ++D->stats[ST_RIGHT + i];
                    }
                }
                D->wait_seq = nullptr;
                D->wait_block.clear();
            }
            seq->pending.clear();
            const char *e = (k == 0 && m.pending() == 0) ? nullptr : m.commit(k);
            seq->n_tokens = m.tokens();
            if (k > 0) ++seq->generation;
            return e ? model_error(e) : Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- state snapshot ---- */

namespace {

// The bytes of the kept state of `seq` (save_state of q4g::Model). nullptr and g_err when it fails.
const std::vector<uint8_t> *state_of(q4_seq *seq) {
    q4_model &M = *seq->model;
    if (M.resident != seq) {
        if (!seq->empty) return &seq->saved;
        if (make_resident(seq) != Q4_OK) return nullptr;   // the empty state: its bytes from the model
    }
    if (seq->bytes_generation == seq->generation) return &seq->bytes;
    q4g::Model &m = *M.m;
    // save_state refuses a pending block: drop it, save, then evaluate the block again (the same bits).
    const bool had_pending = m.pending() > 0;
    if (had_pending && m.commit(0) != nullptr) {
        g_err = "the pending block cannot be dropped for the snapshot";
        return nullptr;
    }
    const char *e = m.save_state(seq->bytes);
    if (e == nullptr) keep_module(M, seq->bytes);
    if (e == nullptr && had_pending && !seq->pending.empty()) {
        ++M.runs;
        int32_t argmax[q4g::MAX_VEC];
        if (const char *e2 = m.eval_block(seq->pending.data(), static_cast<int>(seq->pending.size()), argmax, false)) {
            seq->pending.clear();
            g_err = std::string("the pending block after the snapshot: ") + e2;
            seq->bytes_generation = ~uint64_t(0);
            return nullptr;
        }
        if (seq->last_call + 1 == M.runs) seq->last_call = M.runs;
    }
    if (e) {
        if (had_pending) seq->pending.clear();
        g_err = e;
        seq->bytes_generation = ~uint64_t(0);
        return nullptr;
    }
    seq->bytes_generation = seq->generation;
    return &seq->bytes;
}

}  // namespace

uint64_t q4_seq_state_bytes(const q4_seq *seq) {
    if (!seq) return 0;
    return guarded(
        [&]() -> uint64_t {
            const std::vector<uint8_t> *b = state_of(const_cast<q4_seq *>(seq));
            return b ? static_cast<uint64_t>(b->size()) : 0;
        },
        uint64_t(0));
}

int64_t q4_seq_state_save(const q4_seq *seq, void *buf, uint64_t cap) {
    return guarded(
        [&]() -> int64_t {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            const std::vector<uint8_t> *b = state_of(const_cast<q4_seq *>(seq));
            if (!b) return Q4_ERR_INTERNAL;
            if (!buf || cap < b->size())
                return fail(Q4_ERR_ARG, "the buffer is too small for the state (" + std::to_string(b->size()) + " bytes)");
            std::memcpy(buf, b->data(), b->size());
            return static_cast<int64_t>(b->size());
        },
        static_cast<int64_t>(Q4_ERR_INTERNAL));
}

int q4_seq_state_load(q4_seq *seq, const void *buf, uint64_t size) {
    return guarded(
        [&]() -> int {
            if (!seq || (!buf && size > 0)) return fail(Q4_ERR_ARG, "bad argument for q4_seq_state_load");
            if (int rc = make_resident(seq, false)) return rc;
            if (int rc = drop_pending(seq)) return rc;
            q4g::Model &m = *seq->model->m;
            const uint8_t *p = static_cast<const uint8_t *>(buf);
            const char *e = load_state_and_module(*seq->model, p, static_cast<size_t>(size));
            ++seq->generation;
            ++seq->model->runs;
            if (e) {
                const std::string why = e;
                // load_state checks the bytes before it changes anything; only a failed upload leaves the state
                // undefined: then the sequence starts again from the empty state.
                if (why.find("upload") != std::string::npos) {
                    m.reset();
                    seq->n_tokens = 0;
                }
                return fail(Q4_ERR_STATE, why);
            }
            seq->n_tokens = m.tokens();
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

/* ---- light snapshots kept by the caller (the server's snapshot tree) ---- */

// The sizes of q4gpu_snap_save now: the light snapshot of the kept state (q4g::Model::save_light) and the cache rows of
// the tokens [rows_from, kept count). Q4_OK or an error code.
Q4_API int q4gpu_snap_sizes(q4_seq *seq, int64_t rows_from, uint64_t *light_size, uint64_t *rows_size) {
    return guarded(
        [&]() -> int {
            if (!seq || !light_size || !rows_size) return fail(Q4_ERR_ARG, "bad argument for q4gpu_snap_sizes");
            if (int rc = make_resident(seq)) return rc;
            q4g::Model &m = *seq->model->m;
            if (rows_from < 0 || rows_from > m.tokens()) return fail(Q4_ERR_ARG, "rows_from is not within the kept tokens");
            const Drafting *D = seq->model->draft.get();
            *light_size = m.light_bytes() + (D ? D->light_part_bytes(m.tokens(), false) : 0);
            *rows_size = m.cache_rows_bytes(rows_from, m.tokens()) + (D ? D->rows_part_bytes(m.tokens(), rows_from) : 0);
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

// Saves the light snapshot of the kept state of `seq` into light (light_cap bytes) and the cache rows of the tokens
// [rows_from, kept count) into rows (rows_cap bytes); the sizes are those of q4gpu_snap_sizes. Refused while a q4_peek
// block is pending (Q4_ERR_STATE). Nothing of the sequence changes.
Q4_API int q4gpu_snap_save(q4_seq *seq, int64_t rows_from, void *light, uint64_t light_cap, void *rows, uint64_t rows_cap) {
    return guarded(
        [&]() -> int {
            if (!seq) return fail(Q4_ERR_ARG, "bad argument: seq is NULL");
            if (!seq->pending.empty()) return fail(Q4_ERR_STATE, "a q4_peek block is pending: commit it first");
            if (int rc = make_resident(seq)) return rc;
            q4g::Model &m = *seq->model->m;
            const int64_t t = m.tokens();
            if (rows_from < 0 || rows_from > t) return fail(Q4_ERR_ARG, "rows_from is not within the kept tokens");
            // The draft module's parts (q4g::MtpPart) follow those of the model when it is in step.
            const Drafting *D = seq->model->draft.get();
            const size_t ml = D ? D->light_part_bytes(t, false) : 0, mr = D ? D->rows_part_bytes(t, rows_from) : 0;
            const size_t nr0 = m.cache_rows_bytes(rows_from, t);
            const size_t nl = m.light_bytes() + ml, nr = nr0 + mr;
            if (!light || light_cap < nl || (nr > 0 && (!rows || rows_cap < nr)))
                return fail(Q4_ERR_ARG, "the buffers are too small for the snapshot (" + std::to_string(nl) + " and " +
                                            std::to_string(nr) + " bytes)");
            // Q4G_SNAP_PROBE in the environment: one line per snapshot on stderr with the sizes and the time of each part.
            static const bool probe = env_flag("Q4G_SNAP_PROBE");
            using clk = std::chrono::steady_clock;
            const auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const clk::time_point p0 = clk::now();
            if (const char *e = m.save_light_into(static_cast<uint8_t *>(light), nl - ml)) return fail(Q4_ERR_INTERNAL, e);
            const clk::time_point p1 = clk::now();
            if (ml > 0) {
                std::vector<uint8_t> out;
                if (const char *e = D->save_light_part(t, false, out)) return fail(Q4_ERR_INTERNAL, e);
                if (out.size() != ml) return fail(Q4_ERR_INTERNAL, "the light snapshot has an unexpected size");
                std::memcpy(static_cast<uint8_t *>(light) + (nl - ml), out.data(), ml);
            }
            const clk::time_point p2 = clk::now();
            if (nr0 > 0)
                if (const char *e = m.save_cache_rows(rows_from, t, static_cast<uint8_t *>(rows))) return fail(Q4_ERR_INTERNAL, e);
            const clk::time_point p3 = clk::now();
            if (mr > 0)
                if (const char *e = D->save_rows_part(rows_from, static_cast<uint8_t *>(rows) + nr0))
                    return fail(Q4_ERR_INTERNAL, e);
            if (probe)
                std::fprintf(stderr,
                             "snap_probe t %lld rows_from %lld: light %zu B %.2f ms, module light %zu B %.2f ms, rows %zu B %.2f ms, "
                             "module rows %zu B %.2f ms\n",
                             static_cast<long long>(t), static_cast<long long>(rows_from), nl - ml, ms(p0, p1), ml, ms(p1, p2), nr0,
                             ms(p2, p3), mr, ms(p3, clk::now()));
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

// The sequence `seq` becomes tokens[0 .. n_tokens) from a light snapshot of q4gpu_snap_save (light, light_size bytes):
// first the n_rows row blocks are put in their place in the cache (block i: the rows of q4gpu_snap_save of the tokens
// [rows_from[i], rows_to[i]) of a sequence whose first rows_to[i] tokens are those of `tokens`), then the light state.
// The caller passes every row block that the cache does not hold for these tokens (the cache holds the rows of the
// sequence's kept tokens, and the rows of a later q4gpu_snap_load, as long as nothing was evaluated over them). A pending
// q4_peek block is dropped. Q4_OK; an error leaves the empty sequence.
Q4_API int q4gpu_snap_load(q4_seq *seq, const int32_t *tokens, int64_t n_tokens, const void *light, uint64_t light_size,
                           int32_t n_rows, const void *const *rows, const uint64_t *rows_size, const int64_t *rows_from,
                           const int64_t *rows_to) {
    return guarded(
        [&]() -> int {
            if (!seq || !light || n_tokens < 0 || (n_tokens > 0 && !tokens) || n_rows < 0 ||
                (n_rows > 0 && (!rows || !rows_size || !rows_from || !rows_to)))
                return fail(Q4_ERR_ARG, "bad argument for q4gpu_snap_load");
            if (n_tokens > seq->model->opt.max_tokens) return fail(Q4_ERR_ARG, "the snapshot has more tokens than a sequence holds");
            for (int32_t i = 0; i < n_rows; ++i)
                if (rows_from[i] < 0 || rows_to[i] < rows_from[i] || rows_to[i] > n_tokens)
                    return fail(Q4_ERR_ARG, "a row block is outside the tokens of the snapshot");
            if (int rc = make_resident(seq, false)) return rc;
            if (int rc = drop_pending(seq)) return rc;
            q4g::Model &m = *seq->model->m;
            ++seq->generation;
            ++seq->model->runs;
            if (Drafting *D = seq->model->draft.get())
                if (D->wait_seq == seq) {
                    D->wait_seq = nullptr;
                    D->wait_block.clear();
                }
            // The draft module's parts (MtpPart or DFlash2Part): after the model's rows of a block, at the end of the light bytes.
            Drafting *D = seq->model->draft && seq->model->draft->has_module() ? seq->model->draft.get() : nullptr;
            std::vector<q4g::MtpPart::Block> module_rows;
            size_t light_n = static_cast<size_t>(light_size), part_n = 0;
            const uint8_t *part = nullptr;
            split_module_part(static_cast<const uint8_t *>(light), light_n, light_n, part, part_n);
            if (D) D->begin_restore(m);
            const char *e = nullptr;
            for (int32_t i = 0; i < n_rows && e == nullptr; ++i) {
                const size_t main_n = m.cache_rows_bytes(rows_from[i], rows_to[i]), n = static_cast<size_t>(rows_size[i]);
                const uint8_t *p = static_cast<const uint8_t *>(rows[i]);
                e = m.load_cache_rows(rows_from[i], rows_to[i], p, n > main_n ? main_n : n);
                if (n > main_n) module_rows.push_back({p + main_n, n - main_n});
            }
            if (e == nullptr) e = m.load_light(static_cast<const uint8_t *>(light), light_n, tokens, n_tokens);
            if (D) D->restored(m, e == nullptr, part, part_n, module_rows);
            if (e != nullptr) {
                const std::string why = e;
                m.reset();
                seq->n_tokens = 0;
                return fail(Q4_ERR_STATE, why);
            }
            seq->n_tokens = m.tokens();
            return Q4_OK;
        },
        Q4_ERR_INTERNAL);
}

// Allocates (or reuses from the model's free list) a pinned host buffer for light snapshots and row blocks.
// On unified-memory Orin, cudaHostAlloc avoids page faults and extra staging copies during save/load.
Q4_API void *q4gpu_snap_buf_alloc(q4_model *model, uint64_t bytes) {
    if (!model) return nullptr;
    const size_t req = std::max<size_t>(static_cast<size_t>(bytes), 1);
    const size_t max_fit = req >= (~size_t(0) >> 1) ? ~size_t(0) : std::max(req * 2, req + (size_t(1) << 20));
    auto best = model->snap_free.end();
    for (auto it = model->snap_free.begin(); it != model->snap_free.end(); ++it) {
        if (it->second >= req && it->second <= max_fit && (best == model->snap_free.end() || it->second < best->second))
            best = it;
    }
    if (best != model->snap_free.end()) {
        void *p = best->first;
        model->snap_free.erase(best);
        return p;
    }
    void *p = q4g_host_alloc(req);
    if (p == nullptr && !model->snap_free.empty()) {
        for (const auto &kv : model->snap_free) {
            model->snap_live.erase(kv.first);
            q4g_host_free(kv.first);
        }
        model->snap_free.clear();
        p = q4g_host_alloc(req);
    }
    if (p == nullptr) return nullptr;
    model->snap_live[p] = req;
    return p;
}

// Returns a pinned snapshot host buffer to the model's free list (up to 64 cached buffers) or frees it.
Q4_API void q4gpu_snap_buf_free(q4_model *model, void *ptr) {
    if (!model || !ptr) return;
    auto it = model->snap_live.find(ptr);
    if (it == model->snap_live.end()) return;
    for (const auto &entry : model->snap_free) {
        if (entry.first == ptr) return;
    }
    static constexpr size_t kSnapFreeCap = 64;
    if (model->snap_free.size() >= kSnapFreeCap) {
        auto victim = model->snap_free.front();
        model->snap_free.erase(model->snap_free.begin());
        model->snap_live.erase(victim.first);
        q4g_host_free(victim.first);
    }
    model->snap_free.push_back({ptr, it->second});
}

/* ---- hidden vectors: not supported ---- */

int q4_seq_set_taps(q4_seq *, const int32_t *, int32_t n) {
    if (n == 0) return Q4_OK;   // switching the recording off is what the engine does anyway
    return fail(Q4_ERR_STATE, not_supported("q4_seq_set_taps"));
}

int32_t q4_seq_tap_rows(const q4_seq *) { return 0; }

int q4_seq_get_tap(const q4_seq *, int32_t, float *, uint64_t) {
    return fail(Q4_ERR_STATE, not_supported("q4_seq_get_tap"));
}

/* ---- the draft module: not supported through this interface ---- */

q4_mtp *q4_mtp_load(const q4_model *, const char *) {
    g_err = not_supported("q4_mtp_load");
    return nullptr;
}
void q4_mtp_free(q4_mtp *) {}
q4_mtp_seq *q4_mtp_seq_new(const q4_mtp *) {
    g_err = not_supported("q4_mtp_seq_new");
    return nullptr;
}
void q4_mtp_seq_free(q4_mtp_seq *) {}
void q4_mtp_seq_reset(q4_mtp_seq *) {}
int64_t q4_mtp_seq_n_rows(const q4_mtp_seq *) { return 0; }
int q4_mtp_append(q4_mtp_seq *, const float *, const int32_t *, int32_t, float *) {
    return fail(Q4_ERR_STATE, not_supported("q4_mtp_append"));
}
int q4_mtp_draft(q4_mtp_seq *, int32_t, int32_t *, float *) { return fail(Q4_ERR_STATE, not_supported("q4_mtp_draft")); }
int64_t q4_mtp_seq_state_save(const q4_mtp_seq *, void *, uint64_t) {
    return fail(Q4_ERR_STATE, not_supported("q4_mtp_seq_state_save"));
}

}  // extern "C"
