// q4g_decode.h: draft-and-verify decoding on top of q4g::Model (q4g_model.h), token ids only. Host code only; no
// kernels. Builds for the device and for the emulator.
//
// One decoding step: the next token t is known (the argmax after the kept sequence). A draft source proposes
// d1 .. dk (k <= MAX_DRAFTS) for the tokens after t; the policy picks the block size n (1 .. k + 1); the target
// runs the block [t, d1 .. d(n-1)] (Model::eval_block) and keeps 1 + j positions (Model::commit), where j is the
// number of leading drafts equal to the argmax after the position before them. The step yields 1 + j tokens:
// d1 .. dj and the argmax after the last kept position. With n = 1 the step is Model::eval of one token, the call
// of plain decoding (no block, no commit). So the tokens are those of plain greedy decoding (up to the bits of a
// block against blocks of one, q4g_model.h); tests/test_decode.cpp checks equality on the small model.
//
// The block size (BlockPolicy). Inputs: the cost table cost(n) (ms of one step of n positions; the default is
// the board measurement of 2026-12-10, STATUS.md) and q_i, the probability that draft i is right given that the
// drafts before it are right: from the source (Drafts::q), or, where the source gives none (q < 0), the policy's
// running estimate by draft position (decayed counts of the verified drafts of this source). The expected tokens
// of a block of n are E(n) = 1 + q1 + q1 q2 + .. + q1 .. q(n-1). Criteria:
//   marginal (default)  n maximising E(n) - rate * cost(n), rate = tokens per ms of the run so far (decayed,
//                       never below 1 / cost(1)). This maximises tokens per second over the whole run: a step
//                       takes an extra position only when its expected tokens pay for its time at the run's rate.
//   ratio               n maximising E(n) / cost(n) of this step alone.
//   fixed_block = B     n = min(B, 1 + k): for comparisons.
// With no drafts (no source, or k = 0) n = 1 with no other work.
//
// Costly sources (DraftSource::plan, DraftPlan). A source can report, before it proposes, what each draft costs
// (DraftPlan::cost_ms[i]: the ms that draft i adds when the drafts before it are made; the draft module: 0 for the
// first draft, one module pass for each later one) and the q_i it will give (or none). When any of these costs is
// > 0, the decoder lets the policy choose the number of drafts k BEFORE it asks the source
// (BlockPolicy::choose_drafts: the criteria above with cost(n) + the drafts' cost D(n - 1), D(j) = cost_ms[0] + ..
// + cost_ms[j - 1]; q_i from the plan, else the running estimate), asks for exactly k drafts (none when k = 0) and
// verifies the block [t, d1 .. dk'] with k' <= k the drafts it got. When every cost is 0 (the lookup source, a
// source without plan()), the decoder asks for all drafts and the policy chooses afterwards, as before: the same
// calls and the same decisions bit for bit.
//
// The lookup source (LookupSource): drafts from the text itself (prompt and decided tokens). For each m in
// max_match .. min_match it keeps a hash table: the hash of m consecutive tokens -> the position after their
// most recent (or first) earlier occurrence. A proposal takes the longest m whose last m tokens occurred before
// (verified token by token, so a hash collision gives no draft, never a wrong match) and proposes the tokens that
// followed there; when that continuation reaches the end of the text it repeats with its period (a loop). Its
// confidence: per match length m and draft position i (optionally also per outcome of the first draft of the last
// scored proposal: LookupOptions::split_by_last), decayed counts of how often such drafts were right. Every
// proposal is scored against the tokens that follow it in the text (all its drafts, also those that the policy
// did not put in a block), so the counts do not depend on the policy. O(max_match) per token, no allocation after
// the constructor.
#pragma once

#include <cstdint>
#include <vector>

#include "q4g_nodes.h"

namespace q4g {

class Model;

constexpr int MAX_DRAFTS = MAX_VEC - 1;

// ms of one block step of n = 1 .. MAX_VEC positions (ms[0] is not used).
struct CostTable {
    double ms[MAX_VEC + 1] = {};
    // eval_block of n, then commit(0), real weights, best of 20: STATUS.md 2026-12-10 (commit 1ca40b1).
    static CostTable board_default();
    // Estimated block costs for Q4G_DECODE_PATH=float (narrow FP16-dequant decode; calibrate on Jetson).
    static CostTable board_float_default();
    bool valid() const;   // every ms[1 .. MAX_VEC] > 0
};

// Running estimate of the acceptance of drafts by position: q(i) = P(draft i right | drafts before it right),
// i = 0 .. MAX_DRAFTS - 1 (0 = the first draft). Decayed counts with a prior.
struct AcceptanceByPosition {
    double tried[MAX_DRAFTS] = {};
    double right[MAX_DRAFTS] = {};
    double prior_q = 0.5;        // q of a position with no data
    double prior_weight = 2.0;   // the prior counts as this many tries
    double decay = 0.98;         // all counts times this before each record (1: no decay)
    double q(int i) const;
    // One block: `verified` drafts were checked, the first `accepted` of them right (accepted <= verified).
    void record(int verified, int accepted);
    void clear();
};

struct Drafts {
    int n = 0;                     // 0 .. MAX_DRAFTS
    int32_t token[MAX_DRAFTS] = {};
    float q[MAX_DRAFTS] = {};      // q_i of each draft; < 0: the source gives none
    int key = -1;                  // the source's own tag (LookupSource: the match length), for statistics
};

// What the next proposal of a source costs, known before it is made (DraftSource::plan).
struct DraftPlan {
    int max = 0;                       // drafts the next proposal gives at most (0 .. MAX_DRAFTS)
    double cost_ms[MAX_DRAFTS] = {};   // ms that draft i adds (the drafts before it made); 0: free
    float q[MAX_DRAFTS];               // q_i that the proposal will give; < 0: none (the policy's estimate)
    DraftPlan() {
        for (float &x : q) x = -1.0f;
    }
    bool costly() const;               // some cost_ms[0 .. max) > 0
    double cost_of(int k) const;       // ms of the first k drafts: cost_ms[0] + .. + cost_ms[k - 1]
};

// Proposes drafts for the tokens after the text it was given.
class DraftSource {
  public:
    virtual ~DraftSource() = default;
    virtual void reset() = 0;
    // The text grows by these tokens: the prompt, then every token that decoding decides, in order. nullptr, or
    // what went wrong (then the source is reset).
    virtual const char *append(const int32_t *tokens, int n) = 0;
    // At most `max` drafts (<= MAX_DRAFTS) for the tokens after the text.
    virtual void propose(int max, Drafts &out) = 0;
    // Before propose(): the cost of each draft and the q of the proposal that propose(k), k <= max, will make on
    // the same text. The decoder calls it once per step with the max of that step, then propose() at most once.
    // The default: free drafts, no q (the decoder then asks for `max` drafts, as without plan()).
    virtual void plan(int max, DraftPlan &out) {
        out = DraftPlan();
        out.max = max < 0 ? 0 : max;
    }
    // Whether the source is currently able to propose drafts (used by CombinedSource).
    virtual bool available() const { return true; }
};

enum class Criterion { marginal, ratio };

struct PolicyOptions {
    CostTable cost = CostTable::board_default();
    int max_block = MAX_VEC;          // largest block, 1 .. MAX_VEC
    int fixed_block = 0;              // 0: adaptive; B > 0: n = min(B, 1 + drafts)
    Criterion criterion = Criterion::marginal;
    bool use_source_q = true;         // false: the running estimate also where the source gives q
    double rate_decay = 0.95;         // decay of the running tokens per ms (marginal)
    int explore_every = 16;           // when the running estimate is used and gives n = 1 this many steps in a
                                      // row although drafts exist, one block of 2 (else the estimate could never
                                      // recover); 0: never
    int explore_deeper_every = 16;    // choose_drafts only (costly sources): when the chosen block stops before the
                                      // last draft, one more draft every this many such steps (the positions after
                                      // the block get no data otherwise, and their estimate, the running one or the
                                      // source's own, stays at the prior); 0: never
    double prior_q = 0.5, prior_weight = 2.0, decay = 0.98;   // the running estimate (AcceptanceByPosition)
};

class BlockPolicy {
  public:
    explicit BlockPolicy(const PolicyOptions &o);
    const char *check() const;   // nullptr, or what is wrong with the options
    void reset();
    // n for a block [t, drafts]: 1 .. min(limit, 1 + d.n, max_block). limit >= 1: positions allowed (tokens left).
    int choose(const Drafts &d, int limit);
    // Drafts to ask a costly source for, before it proposes: k = n - 1 for the n (1 .. min(limit, 1 + p.max,
    // max_block)) that the criterion picks with the block cost cost(n) + p.cost_of(n - 1), q_i from p.q (else the
    // running estimate). fixed_block = B: min(B - 1, ..). Exploration as in choose(), and one draft more than the
    // criterion's every explore_deeper_every steps whose next position has only the running estimate.
    int choose_drafts(const DraftPlan &p, int limit);
    // After the step: block of n positions, `accepted` leading drafts right; draft_ms: the time of the drafts
    // (counted in the run's rate).
    void observe(int n, int accepted, double draft_ms = 0);
    double rate() const;                                     // tokens per ms used by marginal
    const AcceptanceByPosition &estimate() const { return est_; }
    const PolicyOptions &options() const { return opt_; }

  private:
    // The best n of 1 .. k + 1 (k >= 1): q[i] of draft i (< 0 or !use_source_q: the estimate), draft_ms: the cost
    // of draft i (nullptr: free).
    int best_block(const float *q, int k, const double *draft_ms);

    PolicyOptions opt_;
    AcceptanceByPosition est_;
    double tok_sum_ = 0, ms_sum_ = 0;
    int since_verified_ = 0, since_deeper_ = 0, since_plan_drafts_ = 0;
};

// What decides the tokens: the model, or (for measurements off the board) a known text.
class Target {
  public:
    virtual ~Target() = default;
    virtual const char *start(const int32_t *prompt, int n, int32_t *next) = 0;   // the empty sequence, then the prompt
    virtual const char *step(int32_t token, int32_t *next) = 0;                   // one token, kept
    virtual const char *block(const int32_t *tokens, int n, int32_t *argmax) = 0; // n tokens, pending
    virtual const char *keep(int k) = 0;                                          // keep k of the pending block
};

// q4g::Model: reset + eval, eval of one token, eval_block (keep = false), commit.
class ModelTarget : public Target {
  public:
    explicit ModelTarget(Model &m) : m_(m) {}
    const char *start(const int32_t *prompt, int n, int32_t *next) override;
    const char *step(int32_t token, int32_t *next) override;
    const char *block(const int32_t *tokens, int n, int32_t *argmax) override;
    const char *keep(int k) override;

  private:
    Model &m_;
};

// Teacher-forced: the argmax after position p of the text is text[p + 1]. The prompt must be text[0 .. n).
// Decoding of g tokens needs n + g <= size.
class TextTarget : public Target {
  public:
    TextTarget(const int32_t *text, int64_t size) : text_(text), size_(size) {}
    const char *start(const int32_t *prompt, int n, int32_t *next) override;
    const char *step(int32_t token, int32_t *next) override;
    const char *block(const int32_t *tokens, int n, int32_t *argmax) override;
    const char *keep(int k) override;
    int64_t position() const { return pos_; }   // tokens fed

  private:
    const int32_t *text_;
    int64_t size_, pos_ = 0;
    int pending_ = 0;
};

struct DecodeStats {
    int steps = 0;                     // decoding steps after the prompt
    int tokens = 0;                    // tokens they yielded
    int64_t drafts_offered = 0;        // drafts proposed by the source (before the policy cut them)
    int costly_steps = 0;              // steps where the source's plan was costly (choose_drafts before propose)
    int64_t drafts_requested = 0;      // in those steps: the drafts asked for (the sum of k)
    double draft_ms = 0;               // the drafts' time by the source's plan (DraftPlan::cost_of of the drafts got)
    int64_t pos_tried[MAX_DRAFTS] = {};   // drafts verified at position i (the drafts before it right)
    int64_t pos_right[MAX_DRAFTS] = {};   // of these, right
    int n_hist[MAX_VEC + 1] = {};      // steps by block size
    double cost_ms = 0;                // the steps' time by the cost table
    double wall_ms = 0;                // host clock over the steps
};

// Called after every step (optional).
class StepObserver {
  public:
    virtual ~StepObserver() = default;
    // fed: tokens of the sequence before the block (t is at position fed); d: the source's drafts; n, accepted.
    virtual void on_step(int64_t fed, const Drafts &d, int n, int accepted) = 0;
};

class Decoder {
  public:
    // source: nullptr = plain decoding. The policy object is kept (its estimate and rate carry over between
    // calls of generate unless reset).
    Decoder(Target &target, DraftSource *source, BlockPolicy &policy) : target_(target), source_(source), policy_(policy) {}
    // Starts a sequence (resets the target and the source) with the prompt, then decodes until `out` holds `gen`
    // tokens (out[0]: the argmax after the prompt). out is cleared; give it capacity gen + MAX_VEC to avoid any
    // allocation. nullptr, or what went wrong.
    const char *generate(const int32_t *prompt, int n_prompt, int gen, std::vector<int32_t> &out, DecodeStats *stats = nullptr,
                         StepObserver *observer = nullptr);

  private:
    Target &target_;
    DraftSource *source_;
    BlockPolicy &policy_;
};

// ---- the lookup source -------------------------------------------------------------------------------------------

enum class LookupSelect {
    longest,         // the longest m with an earlier occurrence
    best_expected,   // among the m with an earlier occurrence, the most expected right drafts by the counts
                     // (ties: the longer m)
};

struct LookupOptions {
    int capacity = 8192;            // tokens of text it holds; append refuses more
    int max_match = 8;              // match lengths max_match .. min_match, 1 <= min <= max <= 16
    int min_match = 2;
    int max_drafts = MAX_DRAFTS;    // 1 .. MAX_DRAFTS
    bool prefer_recent = true;      // the most recent earlier occurrence (false: the first)
    bool periodic = true;           // a continuation that reaches the end of the text repeats with its period
    LookupSelect select = LookupSelect::longest;
    bool give_q = true;             // Drafts::q from the counts (false: q = -1)
    bool split_by_last = false;     // separate counts by whether the first draft of the last scored proposal was
                                    // right (inside a copied stretch or not); false: by match length only
    double prior_q = 0.5, prior_weight = 2.0, decay = 0.98;   // the counts
};

class LookupSource : public DraftSource {
  public:
    explicit LookupSource(const LookupOptions &o);
    const char *check() const;   // nullptr, or what is wrong with the options
    void reset() override;
    const char *append(const int32_t *tokens, int n) override;
    void propose(int max, Drafts &out) override;

    int64_t size() const { return size_; }
    // The position after the chosen earlier occurrence of the last m tokens of the text; -1: none.
    int64_t find(int m) const;
    // The counts of match length m (min_match .. max_match); last: the first draft of the last scored proposal
    // was right (1) or not (0) (always 0 without split_by_last).
    const AcceptanceByPosition &counts(int m, int last) const { return counts_[static_cast<size_t>(bucket(m, last))]; }

  private:
    struct Pending {        // a proposal not yet scored against the text
        int64_t start = 0;  // the text size when it was made
        int n = 0, key = -1;   // key: the bucket of its counts
        int32_t token[MAX_DRAFTS] = {};
        bool active = false;
    };
    int bucket(int m, int last) const { return m + last * (opt_.max_match + 1); }
    uint64_t hash_back(int64_t end, int m) const;   // hash of text[end - m .. end)
    void insert(int m, uint64_t h, int64_t value);
    int64_t lookup(int m, uint64_t h, int64_t end) const;
    void score(int64_t p, int32_t token);

    LookupOptions opt_;
    std::vector<int32_t> text_;
    int64_t size_ = 0;
    size_t mask_ = 0;
    std::vector<std::vector<uint64_t>> keys_;   // [m][slot]
    std::vector<std::vector<int32_t>> vals_;    // [m][slot]: position after the occurrence, -1 empty
    std::vector<AcceptanceByPosition> counts_;  // [bucket(m, last)]
    int last_first_right_ = 0;
    Pending pending_[MAX_VEC];
    int next_pending_ = 0;
};

}  // namespace q4g
