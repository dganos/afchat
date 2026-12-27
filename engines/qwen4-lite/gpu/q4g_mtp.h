// q4g_mtp.h: the draft module of the model (MTP, multi-token prediction) on the GPU nodes, and a draft source of
// q4g_decode.h made from it. Host code only; builds for the device and for the emulator. The processor reference
// is core/q4_mtp.h: its header comment holds the wiring of the module with the citations of the sources (vLLM
// 65f7fda models/qwen4_exp/nvidia/mtp.py and the speculator code); this file follows it and cites it.
//
// One pass of the module over a block of B <= MAX_VEC rows (core/q4_mtp.cpp mtp_forward_block):
//   fuse     en = norm_e(embedding row of the token)   hn = norm_h(the main model's streams before its final
//            mixer, ONE norm over STREAMS * hidden values)     q4g_mtp_nodes.h (launch_mtp_norm)
//            planes of en and of every stream of hn (PLANES_S8)                      digit_planes
//            e = fc_embedding(en)     h[s] = fc_hidden(hn[s]) straight into Step::dev.h      lin_tc8 (i8t)
//            h[s] += e                (the write node, WRITE_Y with inject 1: fmaf(1, e, h) = h + e exactly)
//   a Step   add_attn_layer (one sparse-attention layer with its own cache), add_write (so that dev.h holds the
//            complete streams after the layer), add_final_head(B - 1, 1) with the module's mixer and the main
//            model's LM head, add_argmax(B - 1, 1), the download of that argmax
// Row p of the module comes from the main model's streams at position p and the token at p + 1, at position id
// p of the module's own cache (core/q4_mtp.h, "Rows"). append() keeps rows (steps made with keep_block). The argmax
// after the last kept row is draft 1. draft(k) runs drafts 2 .. k as temporary rows of one position each, every
// one from the streams after the row before it and the draft before it, then puts the state back (a light
// snapshot of SeqState: the cache rows below the kept count are never written by a later row), so the state after
// draft() is that before it, whatever the drafts were.
//
// Twins: with MtpOptions::twins, every buffer and the state have a host mirror and every pass also runs the twins
// (the scalar twins of the nodes; twin_mtp_norm, twin_digit_planes, twin_lin_tc8). check() then names the first
// buffer whose device bytes differ from the mirror. Without it the twins never run (the weights of the host side
// are then not needed).
//
// Cost (plain version, no tuning): a pass reads the module's weights (one layer: 8 of 256 experts plus the shared
// expert, attention, two hyper-connection reads, the mixer, fc_embedding and fc_hidden) and the main LM head (shared,
// not copied when MtpOptions::lm_head_dev is given). convert/README.md and the report of the converter give the
// bytes. Every pass waits for the device once (the argmax is needed on the host for the next draft's embedding row).
// append(.., head = false) leaves out the mixer and the LM head (the main model's prompt blocks before the last).
//
// MtpSource (below) is the module as a draft source of q4g_decode.h; CombinedSource takes, per step, the drafts of
// the lookup source or those of the module.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "q4g_decode.h"
#include "q4g_step.h"

namespace q4 {
struct Model;
struct MtpModel;
}  // namespace q4

namespace q4g {

struct MtpOptions {
    int max_tokens = 4096;           // rows of the module's cache (the main model's max_tokens)
    int cache_format = ATTN_F16;     // as ModelOptions::cache_format
    // The main model's LM head (i8t) in device memory, shared with the module; nullptr: the module uploads its
    // own copy (tests; on the board this is 516,505,600 bytes shared from Model::lm_head_dev()).
    const uint8_t *lm_head_dev = nullptr;
    bool twins = false;              // host mirrors and twins (tests)
    int read_path = -1;              // -1: auto (Q4G_READ_PATH, default float); 0: integer; 1: float
    // Optional phase-aliased WideStep scratch arena borrowed from Model::wide_arena_dev() / wide_arena_bytes().
    // Must outlive Mtp; nullptr allocates Mtp's own arena on first wide pass.
    void *shared_wide_arena = nullptr;
    size_t shared_wide_arena_bytes = 0;
};

class Mtp {
  public:
    // The module of `main` (core q4::Model, kept alive by the caller): from `mtp_path` (a <name>.mtp.q4w written by
    // q4convert.py --mtp-only), or from the main weights file when mtp_path is empty. nullptr and err when the file
    // has no module, does not fit the model, or the GPU nodes do not serve it.
    static std::unique_ptr<Mtp> load(const q4::Model &main, const std::string &mtp_path, const MtpOptions &options,
                                     std::string &err);
    ~Mtp();
    Mtp(const Mtp &) = delete;
    Mtp &operator=(const Mtp &) = delete;

    const q4::MtpModel &core() const;
    int vocab() const;
    int hh() const;               // STREAMS * hidden: the values of one row of streams
    size_t device_bytes() const;  // weights (without a shared LM head), state, buffers

    // The empty sequence (no rows). nullptr, or what went wrong.
    const char *reset();
    // Kept rows; -1 after truncate() to a count it cannot restore (then only reset() makes the module usable).
    int64_t rows() const;
    // Appends n >= 1 rows: hidden_dev [n][hh] in device memory (the main model's streams before its final mixer at
    // the positions rows() .., e.g. Step::dev.h of the main step that kept them), next_tokens [n] (the token after
    // each of these positions). hidden_host: the same in host memory, needed with twins (else ignored). The rows are
    // read before this returns (the main model may overwrite them after).
    // head = true: the pass of the last block also runs the module's mixer and the LM head: draft 1 is ready
    // afterwards. head = false: the passes only fill the module's cache and streams (the head reads no state and
    // writes none: the rows, the cache and every later draft have the same bits as with head = true); draft()
    // then refuses until an append with head = true. The main model's prompt blocks before its last one
    // (KeptRowsHook, q4g_model.h) are appended so. Bytes read per pass on the real model (tiles-v1, the plan of
    // convert/q4plan_real.py --mtp-only): the mixer 4,276,224 and the shared LM head 516,505,600 of 585,541,120 for
    // one row; a prompt block of 8 rows reads at most 689,153,536 with the head (64 distinct experts, fc_hidden 4
    // times) and 168,371,712 without it: about 86.1 MB per row with it, 21.0 MB without.
    const char *append(const float *hidden_dev, const float *hidden_host, const int32_t *next_tokens, int n, bool head = true);
    bool draft_ready() const;     // rows() >= 1 and the last append ran the head
    // k (1 .. MAX_DRAFTS) greedy drafts after the last kept row; logits: nullptr or [k][vocab] (device logits). The
    // state is unchanged afterwards. Needs draft_ready().
    const char *draft(int k, int32_t *drafts, float *logits = nullptr);
    // The main model went back to t tokens (a prefix reuse): rows() == t stays; t < rows() with t a multiple of the
    // group size of the indexer cuts back exactly; any other t makes rows() -1.
    const char *truncate(int64_t t);

    // Tests: the streams after the layer of the last kept row ([hh], device side), and the first buffer or state
    // array whose device bytes differ from the host mirror (twins only; nullptr: none).
    bool last_streams(std::vector<float> &out) const;
    const char *check();
    // Tests: the light snapshots of the state, as SeqState::save_dev with all cache rows.
    bool state_bytes(std::vector<uint8_t> &out) const;

    // Snapshots of the module's state, as those of the main model (SeqState::save_dev, cache_rows_bytes; the snapshot
    // tree of the server and the swap of sequences, q4g_capi.cpp, through MtpPart below). save_light: the state at
    // rows() (>= 0) without the cache rows (the row count and the raw keys of the unfinished indexer group), or with
    // all of them (with_cache_rows). load_light makes it the state: rows() becomes its count, and draft 1 is not ready
    // until the next append with the head (the rows that wait for their token are the caller's: MtpPart). A light one
    // needs the cache rows of its rows in place (load_cache_rows, or rows the cache held already). An error leaves the
    // module out of step (rows() -1). Not with twins.
    size_t light_bytes(bool with_cache_rows = false) const;
    const char *save_light(std::vector<uint8_t> &out, bool with_cache_rows = false) const;
    const char *load_light(const uint8_t *in, size_t n, bool with_cache_rows = false);
    size_t cache_rows_bytes(int64_t from, int64_t to) const;   // the cache rows of the rows [from, to)
    const char *save_cache_rows(int64_t from, int64_t to, uint8_t *out) const;   // to <= rows()
    const char *load_cache_rows(int64_t from, int64_t to, const uint8_t *in);

    struct Impl;

  private:
    Mtp();
    std::unique_ptr<Impl> impl_;
};

// A draft source of q4g_decode.h from the module. The module's rows are appended by the main model's hook
// (KeptRowsHook: after every kept block, with that block's streams), not by append() here: append() only
// counts the text. propose() gives drafts only when the module is there and holds exactly one row per kept token
// of the main model (text - 1 rows, q4g_decode.h: the text is the kept tokens and the next token); otherwise none
// (n = 0: the decoder then runs plain steps), so a missing module file or a module that fell behind never changes
// the decoded tokens. q is -1 (the policy's running estimate by position).
// Cost (plan()): draft 1 is free (the argmax of the last append), every later draft one module pass of pass_ms
// (the board measurement of 2026-12-10, STATUS.md: 3.83 ms, by default; run_model gives its own measurement). With
// pass_ms > 0 the decoder asks for the drafts that the policy will verify only (q4g_decode.h, "Costly sources");
// pass_ms = 0: all drafts every step, as before. When the module is unavailable the plan is free (no drafts come).
class MtpSource : public DraftSource {
  public:
    static constexpr double kBoardPassMs = 3.83;
    explicit MtpSource(Mtp *mtp, int max_drafts = MAX_DRAFTS, double pass_ms = kBoardPassMs)
        : mtp_(mtp), max_(max_drafts), pass_ms_(pass_ms) {}
    void reset() override { text_ = 0; }
    const char *append(const int32_t *tokens, int n) override;
    void propose(int max, Drafts &out) override;
    void plan(int max, DraftPlan &out) override;
    bool available() const override;              // the module is there, in step with the text, and draft 1 is ready
    int64_t failures() const { return failures_; }   // proposals that found it unavailable or failed
    int64_t proposals() const { return proposals_; } // proposals that gave drafts
    int64_t passes() const { return passes_; }       // module passes made by them (k - 1 for k drafts)
    double pass_ms() const { return pass_ms_; }
    const std::string &last_error() const { return error_; }

  private:
    Mtp *mtp_;
    int max_;
    double pass_ms_;
    int64_t text_ = 0, failures_ = 0, proposals_ = 0, passes_ = 0;
    std::string error_;
};

// A draft source made of the lookup source (q4g_decode.h) and the module, one of them per step (CombinedSource):
//   - the lookup source proposes first (it costs no GPU work). Its drafts are taken when the confidence of its
//     first draft (Drafts::q[0], the decayed counts of its match length) is above `threshold`, or when the module
//     has no drafts (missing, out of step, failed);
//   - else the module's drafts, with q from the combined source's own counts of the module's drafts by position
//     (every proposal of the module is scored against the text that follows it, as the lookup source does, so
//     the counts do not depend on the policy). The policy's running estimate (BlockPolicy) mixes the outcomes of
//     both sources; these counts keep the module's apart.
// The module does not continue after lookup drafts: its draft j + 1 needs the streams that its own pass of draft
// j made (q4g_mtp.h, draft()); after a lookup token it has no such streams without a pass per lookup token, and
// draft() takes no given tokens. So a step's drafts come from one source.
// Drafts::key: the lookup source's match length (>= 1), 0 for the module, -1 for none.
// plan() makes the choice of the step (it runs the lookup source's proposal) and reports the cost of the source it
// will use: the module's (MtpSource::plan, q from the counts below) or free (the lookup drafts). The propose() after
// it on the same text gives the drafts of that choice (the lookup drafts it already has, or k drafts of the module;
// if the module fails then, the lookup drafts). picks() count the choice of plan(), also when the decoder then asks
// for no drafts. propose() without plan() chooses itself, as before.
struct CombinedOptions {
    double threshold = 0.5;      // the lookup drafts when their q[0] > threshold. 0.5: the prior of the counts
                                 // (a match length with no history has q = 0.5 and does not displace the module;
                                 // one that was right more often than wrong does). < 0: always the lookup
                                 // drafts when there are any; >= 1: only when the module has none
    bool give_q = true;          // q of the module's drafts from the counts below (false: -1, the policy's estimate)
    double prior_q = 0.5, prior_weight = 2.0, decay = 0.98;   // those counts (as AcceptanceByPosition)
};

class CombinedSource : public DraftSource {
  public:
    enum Pick { NONE = 0, LOOKUP = 1, MODULE = 2 };
    // Both sources stay the caller's; they are reset and fed through this one only.
    CombinedSource(LookupSource &lookup, DraftSource &module, const CombinedOptions &o = CombinedOptions());
    void reset() override;
    // A new text (a restore of the sequence to another prefix): reset() but the counts of the module's drafts and
    // picks() stay (they describe the module, not the text).
    void restart();
    const char *append(const int32_t *tokens, int n) override;
    void propose(int max, Drafts &out) override;
    void plan(int max, DraftPlan &out) override;

    Pick last_pick() const { return last_; }
    int64_t picks(Pick p) const { return picks_[p]; }   // proposals (max >= 1) by the source that gave the drafts
    const AcceptanceByPosition &module_counts() const { return counts_; }
    const CombinedOptions &options() const { return opt_; }

  private:
    struct Pending {   // a proposal of the module not yet scored against the text
        int64_t start = 0;
        int n = 0;
        int32_t token[MAX_DRAFTS] = {};
        bool active = false;
    };
    LookupSource &lookup_;
    DraftSource &module_;
    CombinedOptions opt_;
    AcceptanceByPosition counts_;
    Pending pending_[MAX_VEC];
    int next_pending_ = 0;
    int64_t text_ = 0;
    int64_t picks_[3] = {};
    Pick last_ = NONE;
    // The choice of the last plan(), valid for the propose() on the same text.
    bool planned_ = false;
    int64_t plan_text_ = 0;
    Pick plan_pick_ = NONE;
    Drafts plan_look_;
    // The module's drafts (q, pending proposal, pick) once module_ gave them; false: none came.
    bool take_module(Drafts &out);
};

// ---- the module in the snapshots of the main model ----------------------------------------------------------------
// q4g_capi.cpp feeds the module from the main model's kept-rows hook: at a kept count t of the main model the module
// holds rows() = t - w rows, and w rows (1 .. MAX_VEC: those of the last block that ran the head) wait for the token
// after them, their streams kept aside in device memory (MtpWaiting). A snapshot of the main model (the server's
// snapshot tree, a state save, the swap of sequences) carries the module's state as a "part" appended to its bytes,
// so that a restore puts the module back in step at once: its next draft is that of a module that saw every token
// (the same rows in the same blocks, the same bits).
//
//   Light part (after the main model's light snapshot or whole state; MtpPart::split finds it by its tail):
//     header  kLight, t, rows, w, whole, hh, next[MAX_VEC] (the next tokens of the waiting rows but the last), the
//             bytes of the module's state
//     the streams of the waiting rows, float32 [w][hh]
//     the module's state (Mtp::save_light: without the cache rows, or with all of them when whole)
//     tail    the bytes of the part before it (uint64), kTail
//   Rows part (after the main model's cache rows of the tokens [from, t); the main size is known from from and t):
//     header  kRows, mfrom, mto, the bytes of the rows
//     the module's cache rows [mfrom, mto): mfrom = max(0, from - MAX_VEC) (so the rows that waited at the snapshot
//     before are in it), mto = rows() at the snapshot.
// Added bytes on the real model (hh 8,192; one sparse-attention layer, binary16 cache: 2,112 bytes per row; light
// state 8 bytes plus at most 3 raw indexer keys of 512 bytes): light part 104 + 32,768 w + 8 + at most 1,536 bytes
// (w = 8: at most 263,792, 0.4 % of the main light snapshot); rows part 32 + 2,112 bytes per row of [from - MAX_VEC,
// t - w): about 10 % more than the main model's 21,120 per token, plus at most 7 rows of overlap.
//
// A restore needs every cache row of the module below the light part's rows(): those of the rows parts of the
// restore, and those the cache already held for these tokens (MtpKnownRows). When one is missing (a part saved while
// the module was out of step, or none), the module stays out of step (as before: no module drafts, the lookup source
// gives them); the drafts never change the decoded tokens.
struct MtpWaiting {
    int n = 0;                       // rows that wait (0 .. MAX_VEC)
    int32_t next[MAX_VEC] = {};      // the next tokens of the waiting rows but the last
    float *streams_dev = nullptr;    // [MAX_VEC][hh], device memory (the caller's)
};

// Row i of the module holds the main model's streams at position i and the token i + 1: it belongs to the tokens
// [0, i + 2). rows [0, rows) of the module's cache hold those of `tokens`.
class MtpKnownRows {
  public:
    void clear() {
        tokens_.clear();
        rows_ = 0;
    }
    void set(const int32_t *tokens, int64_t n_tokens, int64_t rows);
    // The rows [0, result) of the cache that belong to tokens[0 .. n).
    int64_t valid_for(const int32_t *tokens, int64_t n) const;
    int64_t rows() const { return rows_; }

  private:
    std::vector<int32_t> tokens_;
    int64_t rows_ = 0;
};

class MtpPart {
  public:
    static constexpr uint64_t kLight = 0x3130504c50544d34ull;   // "4MTPLP01"
    static constexpr uint64_t kRows = 0x3130505250544d34ull;    // "4MTPRP01"
    static constexpr uint64_t kTail = 0x3130505450544d34ull;    // "4MTPTP01"
    static constexpr size_t kTailBytes = 16;

    // The module's state at the main model's kept count t can be saved: rows() + w.n == t, 1 <= w.n <= MAX_VEC.
    static bool can_save(const Mtp &mtp, int64_t t, const MtpWaiting &w);
    static size_t light_bytes(const Mtp &mtp, const MtpWaiting &w, bool whole);   // with the tail
    // Appends the light part (with the tail) to out. Needs can_save.
    static const char *save_light(const Mtp &mtp, int64_t t, const MtpWaiting &w, bool whole, std::vector<uint8_t> &out);
    static int64_t rows_from(const Mtp &mtp, int64_t from);
    static size_t rows_bytes(const Mtp &mtp, int64_t from);
    static const char *save_rows(const Mtp &mtp, int64_t from, uint8_t *out);
    // Bytes that may end with a light part: main_n the bytes before it; part, part_n the part without its tail
    // (nullptr, 0: none).
    static void split(const uint8_t *p, size_t n, size_t &main_n, const uint8_t *&part, size_t &part_n);

    // After a restore of the main model to tokens[0 .. t) (t >= 1): the rows parts (pointer, bytes; any number, in
    // any order) go into the module's cache, then the light part (nullptr: none) when the cache holds every row below
    // its rows(); w gets its waiting rows. True: the module is in step. Either way `known` describes the cache rows
    // afterwards. why: the reason when false.
    struct Block {
        const uint8_t *p;
        size_t n;
    };
    static bool restore(Mtp &mtp, const int32_t *tokens, int64_t t, const uint8_t *light, size_t light_n,
                        const std::vector<Block> &rows, MtpKnownRows &known, MtpWaiting &w, std::string &why);
};

}  // namespace q4g
