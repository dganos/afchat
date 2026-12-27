// q4g_decode.cpp: draft-and-verify decoding and the lookup source (q4g_decode.h).
#include "q4g_decode.h"

#include <algorithm>
#include <chrono>

#include "q4g_model.h"

namespace q4g {

// ---- cost table, acceptance counts -------------------------------------------------------------------------------

CostTable CostTable::board_default() {
    CostTable c;
    const double ms[MAX_VEC] = {24.96, 31.94, 39.62, 46.24, 55.23, 62.77, 71.95, 79.80};
    for (int n = 1; n <= MAX_VEC; ++n) c.ms[n] = ms[n - 1];
    return c;
}

CostTable CostTable::board_float_default() {
    CostTable c;
    const double ms[MAX_VEC] = {15.0, 19.5, 24.0, 28.5, 34.5, 40.0, 46.0, 52.0};
    for (int n = 1; n <= MAX_VEC; ++n) c.ms[n] = ms[n - 1];
    return c;
}

bool CostTable::valid() const {
    for (int n = 1; n <= MAX_VEC; ++n)
        if (!(ms[n] > 0)) return false;
    return true;
}

double AcceptanceByPosition::q(int i) const {
    if (i < 0 || i >= MAX_DRAFTS) return 0;
    return (right[i] + prior_q * prior_weight) / (tried[i] + prior_weight);
}

void AcceptanceByPosition::record(int verified, int accepted) {
    verified = std::min(std::max(verified, 0), MAX_DRAFTS);
    accepted = std::min(std::max(accepted, 0), verified);
    if (verified == 0) return;
    for (int i = 0; i < MAX_DRAFTS; ++i) {
        tried[i] *= decay;
        right[i] *= decay;
    }
    // Position i is tried when the drafts before it are right: i = 0 .. accepted (the first wrong one included).
    for (int i = 0; i < verified && i <= accepted; ++i) {
        tried[i] += 1;
        if (i < accepted) right[i] += 1;
    }
}

void AcceptanceByPosition::clear() {
    for (int i = 0; i < MAX_DRAFTS; ++i) tried[i] = right[i] = 0;
}

// ---- policy ---------------------------------------------------------------------------------------------------------

BlockPolicy::BlockPolicy(const PolicyOptions &o) : opt_(o) {
    est_.prior_q = o.prior_q;
    est_.prior_weight = o.prior_weight;
    est_.decay = o.decay;
}

const char *BlockPolicy::check() const {
    if (!opt_.cost.valid()) return "the cost table needs ms > 0 for every block size 1..8";
    if (opt_.max_block < 1 || opt_.max_block > MAX_VEC) return "max_block must be 1..8";
    if (opt_.fixed_block < 0 || opt_.fixed_block > MAX_VEC) return "fixed_block must be 0..8";
    if (!(opt_.rate_decay > 0 && opt_.rate_decay <= 1) || !(opt_.decay > 0 && opt_.decay <= 1)) return "decays must be in (0, 1]";
    if (!(opt_.prior_q >= 0 && opt_.prior_q <= 1) || !(opt_.prior_weight > 0)) return "prior_q in [0, 1], prior_weight > 0";
    if (opt_.explore_every < 0 || opt_.explore_deeper_every < 0) return "explore_every and explore_deeper_every must be >= 0";
    return nullptr;
}

void BlockPolicy::reset() {
    est_.clear();
    tok_sum_ = ms_sum_ = 0;
    since_verified_ = since_deeper_ = since_plan_drafts_ = 0;
}

double BlockPolicy::rate() const {
    const double plain = 1.0 / opt_.cost.ms[1];
    if (ms_sum_ <= 0) return plain;
    return std::max(plain, tok_sum_ / ms_sum_);
}

int BlockPolicy::best_block(const float *qs, int k, const double *draft_ms) {
    const double lambda = rate();
    double expected = 1, chain = 1, drafts = 0;
    double best = opt_.criterion == Criterion::marginal ? 1 - lambda * opt_.cost.ms[1] : 1 / opt_.cost.ms[1];
    int best_n = 1;
    bool estimated = false;
    for (int n = 2; n <= k + 1; ++n) {
        const int i = n - 2;
        double q = qs[i];
        if (!opt_.use_source_q || !(q >= 0)) {
            q = est_.q(i);
            estimated = true;
        }
        chain *= std::min(std::max(q, 0.0), 1.0);
        expected += chain;
        // Without draft costs the block cost is cost.ms[n] itself (no addition: the old choices bit for bit).
        double cost = opt_.cost.ms[n];
        if (draft_ms != nullptr) {
            drafts += std::max(draft_ms[i], 0.0);
            cost += drafts;
        }
        const double score = opt_.criterion == Criterion::marginal ? expected - lambda * cost : expected / cost;
        if (score > best) {
            best = score;
            best_n = n;
        }
    }
    if (best_n == 1 && estimated && opt_.explore_every > 0 && ++since_verified_ >= opt_.explore_every) best_n = 2;
    return best_n;
}

int BlockPolicy::choose(const Drafts &d, int limit) {
    const int k = std::min(std::min(d.n, opt_.max_block - 1), limit - 1);
    if (k <= 0) return 1;
    if (opt_.fixed_block > 0) return std::min(opt_.fixed_block, k + 1);
    return best_block(d.q, k, nullptr);
}

int BlockPolicy::choose_drafts(const DraftPlan &p, int limit) {
    const int k = std::min(std::min(std::min(p.max, MAX_DRAFTS), opt_.max_block - 1), limit - 1);
    if (k <= 0) return 0;
    if (opt_.fixed_block > 0) return std::min(opt_.fixed_block, k + 1) - 1;
    int n = best_block(p.q, k, p.cost_ms);
    // A source that gives its own q (the draft module's counts) gets no new data while the choice is n = 1, so a few
    // wrong drafts would switch it off for good: after explore_every such steps in a row, one draft all the same.
    // (best_block explores only where the running estimate is used; steps of other sources do not reset this count.)
    if (n > 1) since_plan_drafts_ = 0;
    else if (opt_.explore_every > 0 && opt_.use_source_q && p.q[0] >= 0 && ++since_plan_drafts_ >= opt_.explore_every) {
        since_plan_drafts_ = 0;
        n = 2;
    }
    if (opt_.explore_deeper_every > 0 && n >= 2 && n < k + 1) {
        // The draft after the block gets no data while the block stops before it, whether its q is the running
        // estimate or the source's own counts (the draft module's: they stay at the prior): one more draft.
        if (++since_deeper_ >= opt_.explore_deeper_every) {
            since_deeper_ = 0;
            ++n;
        }
    }
    return n - 1;
}

void BlockPolicy::observe(int n, int accepted, double draft_ms) {
    if (n > 1) {
        est_.record(n - 1, accepted);
        since_verified_ = 0;
    }
    tok_sum_ = tok_sum_ * opt_.rate_decay + (1 + accepted);
    ms_sum_ = ms_sum_ * opt_.rate_decay + opt_.cost.ms[std::min(std::max(n, 1), MAX_VEC)];
    if (draft_ms > 0) ms_sum_ += draft_ms;
}

// ---- draft plan -----------------------------------------------------------------------------------------------------

bool DraftPlan::costly() const {
    for (int i = 0; i < std::min(max, MAX_DRAFTS); ++i)
        if (cost_ms[i] > 0) return true;
    return false;
}

double DraftPlan::cost_of(int k) const {
    double s = 0;
    for (int i = 0; i < std::min(k, MAX_DRAFTS); ++i) s += std::max(cost_ms[i], 0.0);
    return s;
}

// ---- targets --------------------------------------------------------------------------------------------------------

const char *ModelTarget::start(const int32_t *prompt, int n, int32_t *next) {
    if (const char *e = m_.reset()) return e;
    return m_.eval(prompt, n, nullptr, next);
}
const char *ModelTarget::step(int32_t token, int32_t *next) { return m_.eval(&token, 1, nullptr, next); }
const char *ModelTarget::block(const int32_t *tokens, int n, int32_t *argmax) { return m_.eval_block(tokens, n, argmax, false); }
const char *ModelTarget::keep(int k) { return m_.commit(k); }

const char *TextTarget::start(const int32_t *prompt, int n, int32_t *next) {
    if (n < 1 || n >= size_) return "the prompt must be a proper prefix of the text";
    for (int i = 0; i < n; ++i)
        if (prompt[i] != text_[i]) return "the prompt is not the start of the text";
    pos_ = n;
    pending_ = 0;
    *next = text_[pos_];
    return nullptr;
}
const char *TextTarget::step(int32_t token, int32_t *next) {
    if (pending_ != 0) return "a block is pending";
    if (pos_ + 1 >= size_) return "the end of the text";
    if (token != text_[pos_]) return "the token is not the text's";
    ++pos_;
    *next = text_[pos_];
    return nullptr;
}
const char *TextTarget::block(const int32_t *tokens, int n, int32_t *argmax) {
    if (pending_ != 0) return "a block is pending";
    if (n < 1 || n > MAX_VEC || pos_ + n >= size_) return "the block passes the end of the text";
    if (tokens[0] != text_[pos_]) return "the token is not the text's";
    for (int i = 0; i < n; ++i) argmax[i] = text_[pos_ + 1 + i];
    pending_ = n;
    return nullptr;
}
const char *TextTarget::keep(int k) {
    if (pending_ == 0 || k < 0 || k > pending_) return "bad commit";
    pos_ += k;
    pending_ = 0;
    return nullptr;
}

// ---- decoder --------------------------------------------------------------------------------------------------------

const char *Decoder::generate(const int32_t *prompt, int n_prompt, int gen, std::vector<int32_t> &out, DecodeStats *stats,
                              StepObserver *observer) {
    out.clear();
    if (gen < 1) return "gen must be >= 1";
    if (const char *e = policy_.check()) return e;
    DecodeStats local;
    DecodeStats &st = stats != nullptr ? *stats : local;
    st = DecodeStats();
    int32_t next = -1;
    if (const char *e = target_.start(prompt, n_prompt, &next)) return e;
    out.push_back(next);
    if (source_ != nullptr) {
        source_->reset();
        if (const char *e = source_->append(prompt, n_prompt)) return e;
        if (const char *e = source_->append(&next, 1)) return e;
    }
    const auto t0 = std::chrono::steady_clock::now();
    int64_t fed = n_prompt;
    Drafts d;
    int32_t block[MAX_VEC], ids[MAX_VEC];
    while (static_cast<int>(out.size()) < gen) {
        const int left = gen - static_cast<int>(out.size());
        d.n = 0;
        d.key = -1;
        int n = 1;
        double draft_ms = 0;
        if (source_ == nullptr) {
            n = policy_.choose(d, left);
        } else {
            const int max = std::min(MAX_DRAFTS, left - 1);
            DraftPlan plan;
            source_->plan(max, plan);
            if (plan.costly()) {
                // The number of drafts first, then exactly that many from the source (none: no call).
                const int k = policy_.choose_drafts(plan, left);
                if (k > 0) source_->propose(k, d);
                if (d.n > k) d.n = k;   // never with a source that keeps to its max
                st.drafts_offered += d.n;
                st.drafts_requested += k;
                ++st.costly_steps;
                draft_ms = plan.cost_of(d.n);
                st.draft_ms += draft_ms;
                n = 1 + d.n;
            } else {
                source_->propose(max, d);
                st.drafts_offered += d.n;
                n = policy_.choose(d, left);
            }
        }
        const int32_t t = out.back();
        int accepted = 0;
        if (n == 1) {
            if (const char *e = target_.step(t, &next)) return e;
            out.push_back(next);
            if (source_ != nullptr)
                if (const char *e = source_->append(&next, 1)) return e;
        } else {
            block[0] = t;
            for (int i = 1; i < n; ++i) block[i] = d.token[i - 1];
            if (const char *e = target_.block(block, n, ids)) return e;
            while (accepted + 1 < n && ids[accepted] == block[accepted + 1]) ++accepted;
            if (const char *e = target_.keep(1 + accepted)) return e;
            for (int i = 1; i <= accepted; ++i) out.push_back(block[i]);
            out.push_back(ids[accepted]);
            if (source_ != nullptr)
                if (const char *e = source_->append(out.data() + out.size() - (1 + accepted), 1 + accepted)) return e;
            for (int i = 0; i < n - 1 && i <= accepted; ++i) {
                ++st.pos_tried[i];
                if (i < accepted) ++st.pos_right[i];
            }
        }
        policy_.observe(n, accepted, draft_ms);
        if (observer != nullptr) observer->on_step(fed, d, n, accepted);
        fed += 1 + accepted;
        ++st.steps;
        st.tokens += 1 + accepted;
        ++st.n_hist[n];
        st.cost_ms += policy_.options().cost.ms[n];
    }
    if (static_cast<int>(out.size()) > gen) out.resize(static_cast<size_t>(gen));   // never: n <= left
    st.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return nullptr;
}

// ---- lookup source --------------------------------------------------------------------------------------------------

namespace {

inline uint64_t mix(uint64_t z) {   // splitmix64 finaliser
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// Hash of a token sequence read backwards from its end: h_0 = seed, h_k = mix(h_(k-1) + token(end - k) + golden).
constexpr uint64_t kSeed = 0x6a09e667f3bcc908ull;
inline uint64_t step_hash(uint64_t h, int32_t token) {
    return mix(h + static_cast<uint64_t>(static_cast<uint32_t>(token)) + 0x9e3779b97f4a7c15ull);
}

}  // namespace

LookupSource::LookupSource(const LookupOptions &o) : opt_(o) {
    if (check() != nullptr) return;
    text_.assign(static_cast<size_t>(opt_.capacity), 0);
    size_t slots = 16;
    while (slots < 2 * static_cast<size_t>(opt_.capacity)) slots *= 2;
    mask_ = slots - 1;
    keys_.resize(static_cast<size_t>(opt_.max_match) + 1);
    vals_.resize(static_cast<size_t>(opt_.max_match) + 1);
    counts_.resize(2 * (static_cast<size_t>(opt_.max_match) + 1));
    for (int m = opt_.min_match; m <= opt_.max_match; ++m) {
        keys_[static_cast<size_t>(m)].assign(slots, 0);
        vals_[static_cast<size_t>(m)].assign(slots, -1);
        for (int last = 0; last < 2; ++last) {
            AcceptanceByPosition &c = counts_[static_cast<size_t>(bucket(m, last))];
            c.prior_q = opt_.prior_q;
            c.prior_weight = opt_.prior_weight;
            c.decay = opt_.decay;
        }
    }
}

const char *LookupSource::check() const {
    if (opt_.capacity < 2 || opt_.capacity > (1 << 30)) return "capacity must be 2 .. 2^30";
    if (opt_.min_match < 1 || opt_.max_match < opt_.min_match || opt_.max_match > 16) return "need 1 <= min_match <= max_match <= 16";
    if (opt_.max_drafts < 1 || opt_.max_drafts > MAX_DRAFTS) return "max_drafts must be 1..7";
    if (!(opt_.decay > 0 && opt_.decay <= 1) || !(opt_.prior_q >= 0 && opt_.prior_q <= 1) || !(opt_.prior_weight > 0))
        return "decay in (0, 1], prior_q in [0, 1], prior_weight > 0";
    return nullptr;
}

void LookupSource::reset() {
    size_ = 0;
    for (int m = opt_.min_match; m <= opt_.max_match && check() == nullptr; ++m) {
        std::fill(vals_[static_cast<size_t>(m)].begin(), vals_[static_cast<size_t>(m)].end(), -1);
        counts_[static_cast<size_t>(bucket(m, 0))].clear();
        counts_[static_cast<size_t>(bucket(m, 1))].clear();
    }
    last_first_right_ = 0;
    for (Pending &p : pending_) p.active = false;
    next_pending_ = 0;
}

uint64_t LookupSource::hash_back(int64_t end, int m) const {
    uint64_t h = kSeed;
    for (int k = 1; k <= m; ++k) h = step_hash(h, text_[static_cast<size_t>(end - k)]);
    return h;
}

void LookupSource::insert(int m, uint64_t h, int64_t value) {
    std::vector<uint64_t> &keys = keys_[static_cast<size_t>(m)];
    std::vector<int32_t> &vals = vals_[static_cast<size_t>(m)];
    for (size_t s = static_cast<size_t>(h) & mask_;; s = (s + 1) & mask_) {
        if (vals[s] < 0) {
            keys[s] = h;
            vals[s] = static_cast<int32_t>(value);
            return;
        }
        if (keys[s] == h) {
            if (opt_.prefer_recent) vals[s] = static_cast<int32_t>(value);
            return;
        }
    }
}

int64_t LookupSource::lookup(int m, uint64_t h, int64_t end) const {
    const std::vector<uint64_t> &keys = keys_[static_cast<size_t>(m)];
    const std::vector<int32_t> &vals = vals_[static_cast<size_t>(m)];
    for (size_t s = static_cast<size_t>(h) & mask_; vals[s] >= 0; s = (s + 1) & mask_) {
        if (keys[s] != h) continue;
        const int64_t c = vals[s];
        // The occurrence is text[c - m .. c); it must equal text[end - m .. end) (a collision gives no match).
        for (int k = 1; k <= m; ++k)
            if (text_[static_cast<size_t>(c - k)] != text_[static_cast<size_t>(end - k)]) return -1;
        return c;
    }
    return -1;
}

int64_t LookupSource::find(int m) const {
    if (check() != nullptr || m < opt_.min_match || m > opt_.max_match || size_ < m) return -1;
    return lookup(m, hash_back(size_, m), size_);
}

void LookupSource::score(int64_t p, int32_t token) {
    for (Pending &q : pending_) {
        if (!q.active) continue;
        const int64_t i = p - q.start;
        if (i < 0 || i >= q.n) {
            q.active = false;
            continue;
        }
        if (i == 0) last_first_right_ = q.token[0] == token ? 1 : 0;
        if (q.token[i] != token) {
            counts_[static_cast<size_t>(q.key)].record(q.n, static_cast<int>(i));
            q.active = false;
        } else if (i + 1 == q.n) {
            counts_[static_cast<size_t>(q.key)].record(q.n, q.n);
            q.active = false;
        }
    }
}

const char *LookupSource::append(const int32_t *tokens, int n) {
    if (check() != nullptr) return check();
    if (n < 0 || size_ + n > opt_.capacity) {
        reset();
        return "the lookup source is full (LookupOptions::capacity)";
    }
    for (int j = 0; j < n; ++j) {
        const int64_t p = size_;
        text_[static_cast<size_t>(p)] = tokens[j];
        score(p, tokens[j]);
        // The m tokens before p now have a known continuation (p): insert them for every m.
        uint64_t h = kSeed;
        for (int m = 1; m <= opt_.max_match && m <= p; ++m) {
            h = step_hash(h, text_[static_cast<size_t>(p - m)]);
            if (m >= opt_.min_match) insert(m, h, p);
        }
        size_ = p + 1;
    }
    return nullptr;
}

void LookupSource::propose(int max, Drafts &out) {
    out.n = 0;
    out.key = -1;
    max = std::min(max, opt_.max_drafts);
    if (check() != nullptr || max <= 0) return;
    const int64_t L = size_;
    uint64_t hashes[17];
    uint64_t h = kSeed;
    const int top = static_cast<int>(std::min<int64_t>(opt_.max_match, L));
    for (int m = 1; m <= top; ++m) hashes[m] = h = step_hash(h, text_[static_cast<size_t>(L - m)]);
    double best_score = -1;
    int key = -1;
    for (int m = top; m >= opt_.min_match; --m) {
        const int64_t c = lookup(m, hashes[m], L);
        if (c < 0) continue;
        int32_t tok[MAX_DRAFTS] = {};
        int k = 0;
        for (; k < max; ++k) {
            const int64_t at = c + k;
            if (at < L) tok[k] = text_[static_cast<size_t>(at)];
            else if (opt_.periodic) tok[k] = tok[at - L];   // the continuation repeats with period L - c
            else break;
        }
        if (k == 0) continue;
        const int b = bucket(m, opt_.split_by_last ? last_first_right_ : 0);
        const AcceptanceByPosition &cnt = counts_[static_cast<size_t>(b)];
        double score = 0;
        if (opt_.select == LookupSelect::best_expected) {
            double chain = 1;
            for (int i = 0; i < k; ++i) score += (chain *= cnt.q(i));
        }
        if (out.n == 0 || score > best_score) {   // m descends: ties keep the longer m
            best_score = score;
            out.n = k;
            out.key = m;
            key = b;
            for (int i = 0; i < k; ++i) {
                out.token[i] = tok[i];
                out.q[i] = opt_.give_q ? static_cast<float>(cnt.q(i)) : -1.0f;
            }
        }
        if (opt_.select == LookupSelect::longest) break;
    }
    if (out.n > 0) {
        Pending &p = pending_[next_pending_];
        next_pending_ = (next_pending_ + 1) % MAX_VEC;
        p.start = L;
        p.n = out.n;
        p.key = key;
        for (int i = 0; i < out.n; ++i) p.token[i] = out.token[i];
        p.active = true;
    }
}

}  // namespace q4g
