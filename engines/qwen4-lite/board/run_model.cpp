// run_model.cpp: the whole model on the GPU from the converted files (q4g::Model of ../gpu/q4g_model.h): a prompt
// of token ids, then greedy generation. Token ids in and out only.
//
//   run_model --weights W.q4w --tables W.q4t (--tokens "id id ..." | --tokens-file F) --gen N [--greedy]
//             [--check-ref K] [--block B] [--prompt-block P] [--max-tokens T] [--cache-f32] [--keep-file-cache] [--profile]
//             [--wait auto|spin|yield|block] [--read-threads N] [--no-advise] [--logits] [--legacy [--ple-host]]
//             [--draft-oracle A [--seed S] [--repeat R]]
//             [--draft lookup|mtp|both|dflash2|dflash2_both [--draft-max N] [--cost-table measure|default] [--draft-compare] [--repeat R]
//                                    [--mtp-file M] [--both-threshold Q] [--mtp-pass-ms P] [--dflash2-file F] [--dflash2-pass-ms P]]
//             [--load-state F] [--save-state F] [--snapshot-every N [--snapshot-keep K]] [--then-tokens-file F2 [--check-then]]
//     --tokens "..."     the prompt: token ids separated by spaces or commas
//     --tokens-file F    the prompt from a file (the same format)
//     --gen N            tokens to generate (default 16)
//     --greedy           the highest logit (the only mode; accepted for clarity)
//     --check-ref K      after the GPU run: the processor reference of ../core (C interface q4.h) on the same prompt
//                        and the same first K generated tokens (teacher-forced): whether its next tokens equal the
//                        GPU's, and the largest logit difference. The GPU copy of the weights is freed first: the
//                        reference maps the weights file and reads the pages it needs (about 2.9 GB per token).
//                        Slow: one processor thread for the whole model, of the order of seconds per token.
//     --block B          positions per block for the prompt (1..8, default 8; the rest one position at a time)
//     --read-path R      int (default) or float: the wide prompt steps with the float read path (../gpu/q4g_fread.h,
//                        ModelOptions::read_path; binary16 tensor-core products, a tolerance instead of the bits)
//     --dump-logits F    writes the logits after the prompt (vocab float32 values) to F
//     --prompt-block P   the wide prompt steps (q4g_model.h, ModelOptions::prompt_block; ../gpu/q4g_wide.h): the
//                        prompt positions that would run as blocks of 8 without the head run in steps of up to P
//                        positions that read each matrix once per step (same bits). 0: off (blocks of 8 only); else
//                        a multiple of 8 in 16..256; default 128. Only with --block 8, not with --legacy
//     --max-tokens T     room of the cache of the sparse attention (default 4096, at least prompt + gen)
//     --cache-f32        the cache in float32 (default binary16)
//     --keep-file-cache  do not drop the pages of the weights file from the page cache while they are copied
//     --profile          the time of each phase of a decoding step (Model::profile: hash, rows, stage, launch,
//                        wait, gpu = CUDA events around the graph, ...): best and median over the decoding steps.
//                        Profiling adds 2 CUDA events per step; the step times are printed with it on and off.
//     --wait MODE        how the processor waits for the GPU (cudaSetDeviceFlags): auto (default), spin, yield,
//                        block
//     --read-threads N   threads that read table rows besides the caller (default 0)
//     --no-advise        no posix_fadvise WILLNEED on the rows of a block before they are read
//     --logits           download the logits at every decoding step (default: only the token id, except for the
//                        first K steps of --check-ref, which are left out of the decoding times)
//     --legacy           the path before one step per token (segments at the n-gram layers, argmax on the host)
//     --ple-host         with --legacy: the two matrices of the n-gram layer on the processor
//     --draft-oracle A   multi-token steps with an oracle draft: after the normal run, reset, the same prompt, then
//                        blocks of 8 [t, d1 .. d7] (eval_block, commit of the longest right prefix + 1) where d_i is
//                        the recorded greedy token at that place, made wrong with probability 1 - A (0 <= A <= 1).
//                        Prints the steps, tokens per step, total time, tokens/s against the plain run; whether
//                        the tokens equal the recorded ones; then the time of one block step for n = 1..8
//                        (eval_block of n recorded tokens, then commit(0); best and median of R, --repeat, default 20).
//     --seed S           the seed of the wrong drafts (default 1)
//     --draft lookup     draft-and-verify with the lookup source (../gpu/q4g_decode.h): after the normal run, the
//                        same prompt again, then q4g::Decoder with the adaptive block size (marginal criterion, the
//                        source's confidence). Prints the steps, tokens per step, acceptance by draft position, the
//                        block sizes chosen, the time and tokens/s against the plain run, and whether the tokens
//                        equal the plain run.
//     --draft-max N      drafts per step at most (1..7, default 7)
//     --cost-table T     the block costs of the policy: "default" (the board table of 2026-12-10) or "measure"
//                        (eval_block of n, then commit(0), median of R runs, --repeat, before the draft run)
//     --draft-compare    also the ratio criterion and fixed blocks of 3 and of 8 (same source, same cost table);
//                        with --draft mtp: the ratio criterion and fixed draft counts 1 .. --draft-max (blocks of 2 ..
//                        --draft-max + 1: the acceptance by depth); with --draft both: the ratio criterion
//     --draft mtp        the same with the model's draft module (../gpu/q4g_mtp.h, MtpSource): after the normal run
//                        (its times are those of the model alone) the module is loaded and attached to the model
//                        (Model::set_kept_rows_hook: one module pass per kept block; the prompt blocks before the
//                        last skip the module's head). Prints also: the module's load time and memory; the prompt
//                        and plain decoding again with the module in step and without it (the cost of keeping it in
//                        step); the time of draft(k), k = 1 .. --draft-max, on the state after that run (k - 1
//                        passes, the module's state put back each time; R runs, --repeat); the [draft-mtp] lines of
//                        the lookup mode; how often the module was unavailable
//     --draft both       the lookup source and the module, one per step (q4g::CombinedSource): the lookup drafts
//                        when the confidence of their first draft is above --both-threshold (default 0.5: the prior
//                        of the counts) or the module has none, else the module's. Prints what --draft mtp prints,
//                        the share of steps per source and the acceptance by draft position per source
//     --mtp-file M       the module's file (<name>.mtp.q4w of convert/q4convert.py --mtp-only); default: the weights
//                        file (a conversion with the module)
//     --both-threshold Q the threshold of --draft both (see q4g_mtp.h, CombinedOptions)
//     --mtp-pass-ms P    with --draft mtp|both: the ms of one module pass that the policy counts for every draft after
//                        the first (q4g_mtp.h, MtpSource; q4g_decode.h, "Costly sources": the decoder asks the module
//                        only for the drafts the policy will verify). Default: measured at the start, the median of
//                        draft(--draft-max) divided by its --draft-max - 1 passes (the draft(k) times above; 0 when
//                        --draft-max is 1). P = 0: every step asks for all drafts (the policy chooses afterwards).
//                        Every mode with the module prints the module passes it made
//     --load-state F     before the prompt: the state file F (Model::load_state_file, written by --save-state with the
//                        same files and cache format); the prompt then goes through Model::eval_prefix: only the
//                        tokens after the longest common prefix of the saved tokens and the prompt are evaluated.
//                        Prints the time of the load of the file and the time to the first token with it
//     --save-state F     after the prompt (before the first generated token): the whole state to F; prints its size
//                        and the time of the save
//     --snapshot-every N in-memory snapshots every N tokens (a multiple of --block; Model::set_snapshots), at most K
//                        (--snapshot-keep, default 16); used by --then-tokens-file
//     --then-tokens-file F2  after the generation: a second call with the prompt of F2 through Model::eval_prefix
//                        (the kept sequence = prompt + generated tokens; a snapshot when F2 leaves it). Prints the
//                        tokens reused and evaluated, the time to its first token, tokens/s of the evaluated part
//     --check-then       with --then-tokens-file: also reset and eval of the whole F2: the first token and the
//                        largest logit difference against the reuse (same bits when the reused part was one eval
//                        call that ended at a multiple of --block; else about 1e-7 of the logits, q4g_model.h)
// Prompt reading: every step of an eval but the last runs without the final head (Model::eval, q4g_model.h).
// It prints: the load time, the device memory used and the resident memory of the process after the load, the
// time of the prompt (= time to the first token), the generated token ids, and the time per generated token
// (best and median of the decoding steps; tokens per second from both). Then the work that runs on the host.
// A multi-token step can change a token: a block of n is not bitwise n blocks of 1 (Gated DeltaNet, q4g_model.h).
// It refuses to start (exit 3) when MemAvailable minus the size of the weights file leaves less than 6 GB.
// Exit codes: 0 good, 1 the reference check found other tokens, 2 an error or a bad argument, 3 refused.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#if !defined(Q4G_EMU)
#include <cuda_runtime_api.h>
#endif

#include "q4.h"
#include "q4g_decode.h"
#include "q4g_dflash2.h"
#include "q4g_model.h"
#include "q4g_mtp.h"
#include "q4g_nodes.h"
#include "q4g_rt.h"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

long long meminfo_kb(const char *key) {   // -1 when unreadable
    FILE *f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, key, n) == 0 && line[n] == ':') {
            kb = std::atoll(line + n + 1);
            break;
        }
    std::fclose(f);
    return kb;
}

// VmRSS, VmHWM, RssAnon, RssFile of this process, as one line.
std::string process_memory() {
    FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return "unreadable";
    char line[256];
    std::string out;
    while (std::fgets(line, sizeof line, f))
        for (const char *key : {"VmRSS:", "VmHWM:", "RssAnon:", "RssFile:"})
            if (std::strncmp(line, key, std::strlen(key)) == 0) {
                long long kb = std::atoll(line + std::strlen(key));
                char buf[64];
                std::snprintf(buf, sizeof buf, "%s%s %.1f MB", out.empty() ? "" : ", ", key, kb / 1024.0);
                out += buf;
            }
    std::fclose(f);
    return out;
}

// Bytes of device memory in use on the whole device (-1 on the emulator or when unreadable).
long long device_used_bytes() {
#if defined(Q4G_EMU)
    return -1;
#else
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
    return static_cast<long long>(total_b - free_b);
#endif
}

double gpu_clock_mhz() {   // -1 when unreadable
    FILE *f = std::fopen("/sys/class/devfreq/17000000.gpu/cur_freq", "r");
    if (!f) return -1;
    long long hz = -1;
    if (std::fscanf(f, "%lld", &hz) != 1) hz = -1;
    std::fclose(f);
    return hz < 0 ? -1 : hz / 1e6;
}

bool parse_tokens(const std::string &text, std::vector<int32_t> &out) {
    std::string t = text;
    std::replace(t.begin(), t.end(), ',', ' ');
    std::istringstream in(t);
    std::string word;
    while (in >> word) {
        char *end = nullptr;
        const long v = std::strtol(word.c_str(), &end, 10);
        if (end == word.c_str() || *end != '\0' || v < 0 || v > 0x7fffffff) return false;
        out.push_back(static_cast<int32_t>(v));
    }
    return !out.empty();
}

int usage(const char *argv0) {
    std::printf("usage: %s --weights W.q4w --tables W.q4t (--tokens \"id id ...\" | --tokens-file F) --gen N [--greedy]\n"
                "          [--check-ref K] [--block B] [--prompt-block P] [--read-path int|float] [--dump-logits F] [--max-tokens T] [--cache-f32] [--keep-file-cache] [--profile]\n"
                "          [--wait auto|spin|yield|block] [--read-threads N] [--no-advise] [--logits] [--legacy [--ple-host]]\n"
                "          [--draft-oracle A [--seed S] [--repeat R]]\n"
                "          [--draft lookup|mtp|both|dflash2|dflash2_both [--draft-max N] [--cost-table measure|default] [--draft-compare] [--repeat R]\n"
                "                                   [--mtp-file M] [--both-threshold Q] [--mtp-pass-ms P] [--dflash2-file F] [--dflash2-pass-ms P]]\n"
                "          [--load-state F] [--save-state F] [--snapshot-every N [--snapshot-keep K]] [--then-tokens-file F2 [--check-then]]\n",
                argv0);
    return 2;
}

struct Stats {
    double best = 0, median = 0, mean = 0;
};
Stats stats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double total = 0;
    for (double x : v) total += x;
    s.best = v.front();
    s.median = v[v.size() / 2];
    s.mean = total / static_cast<double>(v.size());
    return s;
}

// Phases of Model::profile over many calls, in the order they first appear.
struct PhaseTimes {
    std::vector<std::pair<std::string, std::vector<double>>> phases;
    void add(const q4g::Profile &p) {
        for (const auto &ph : p) {
            auto it = std::find_if(phases.begin(), phases.end(), [&](const auto &x) { return x.first == ph.first; });
            if (it == phases.end()) {
                phases.push_back({ph.first, {}});
                it = phases.end() - 1;
            }
            it->second.push_back(ph.second);
        }
    }
    void print(const char *tag) const {
        for (const auto &ph : phases) {
            const Stats s = stats(ph.second);
            std::printf("[%s] %-40s best %8.3f ms, median %8.3f ms, mean %8.3f ms (%zu calls)\n", tag, ph.first.c_str(), s.best,
                        s.median, s.mean, ph.second.size());
        }
    }
};

// --draft both: the verified drafts by the source that gave them (Drafts::key of CombinedSource: 0 the module, >= 1
// the lookup source's match length).
struct SourceTally : q4g::StepObserver {
    int64_t tried[2][q4g::MAX_DRAFTS] = {}, right[2][q4g::MAX_DRAFTS] = {};
    void on_step(int64_t, const q4g::Drafts &d, int n, int accepted) override {
        if (d.n == 0 || n < 2) return;
        const int s = d.key == 0 ? 1 : 0;
        for (int i = 0; i < n - 1 && i <= accepted; ++i) {
            ++tried[s][i];
            if (i < accepted) ++right[s][i];
        }
    }
};

std::string ids_text(const std::vector<int32_t> &ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) s += (i ? " " : "") + std::to_string(ids[i]);
    return s;
}

}  // namespace

int main(int argc, char **argv) {
    std::string weights, tables, tokens_text, tokens_file;
    int gen = 16, check_ref = 0, block = 8, max_tokens = 4096;
    bool cache_f32 = false, ple_host = false, keep_cache = false, profile = false, advise = true, all_logits = false, legacy = false;
    int read_threads = 0, wait_mode = 0, repeat = 20;
    double oracle = -1;
    std::string draft, cost_table = "default", mtp_file, dflash2_file;
    double both_threshold = q4g::CombinedOptions().threshold;
    double mtp_pass_ms = -1;       // < 0: measured
    double dflash2_pass_ms = -1;   // < 0: measured
    bool mtp_file_given = false, dflash2_file_given = false, threshold_given = false;
    int draft_max = q4g::MAX_DRAFTS;
    bool draft_compare = false, check_then = false;
    unsigned long long seed = 1;
    std::string load_state, save_state, then_file;
    int snapshot_every = 0, snapshot_keep = 16;
    int prompt_block = q4g::ModelOptions().prompt_block;
    int read_path = 0;          // --read-path float: ModelOptions::read_path 1 (../gpu/q4g_fread.h)
    std::string dump_logits;    // --dump-logits F: the logits after the prompt (float32, vocab values) into F
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--weights" && has) weights = argv[++i];
        else if (a == "--tables" && has) tables = argv[++i];
        else if (a == "--tokens" && has) tokens_text = argv[++i];
        else if (a == "--tokens-file" && has) tokens_file = argv[++i];
        else if (a == "--gen" && has) gen = std::atoi(argv[++i]);
        else if (a == "--check-ref" && has) check_ref = std::atoi(argv[++i]);
        else if (a == "--block" && has) block = std::atoi(argv[++i]);
        else if (a == "--prompt-block" && has) prompt_block = std::atoi(argv[++i]);
        else if (a == "--read-path" && has) {
            const std::string v = argv[++i];
            if (v != "float" && v != "int") return usage(argv[0]);
            read_path = v == "float" ? 1 : 0;
        } else if (a == "--dump-logits" && has) dump_logits = argv[++i];
        else if (a == "--max-tokens" && has) max_tokens = std::atoi(argv[++i]);
        else if (a == "--greedy") {
        } else if (a == "--cache-f32") cache_f32 = true;
        else if (a == "--ple-host") ple_host = true;
        else if (a == "--keep-file-cache") keep_cache = true;
        else if (a == "--profile") profile = true;
        else if (a == "--no-advise") advise = false;
        else if (a == "--logits") all_logits = true;
        else if (a == "--legacy") legacy = true;
        else if (a == "--read-threads" && has) read_threads = std::atoi(argv[++i]);
        else if (a == "--draft-oracle" && has) oracle = std::atof(argv[++i]);
        else if (a == "--seed" && has) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--repeat" && has) repeat = std::atoi(argv[++i]);
        else if (a == "--draft" && has) draft = argv[++i];
        else if (a == "--draft-max" && has) draft_max = std::atoi(argv[++i]);
        else if (a == "--cost-table" && has) cost_table = argv[++i];
        else if (a == "--draft-compare") draft_compare = true;
        else if (a == "--mtp-file" && has) {
            mtp_file = argv[++i];
            mtp_file_given = true;
        } else if (a == "--both-threshold" && has) {
            both_threshold = std::atof(argv[++i]);
            threshold_given = true;
        } else if (a == "--mtp-pass-ms" && has) {
            mtp_pass_ms = std::atof(argv[++i]);
            if (!(mtp_pass_ms >= 0)) return usage(argv[0]);
        } else if (a == "--dflash2-file" && has) {
            dflash2_file = argv[++i];
            dflash2_file_given = true;
        } else if (a == "--dflash2-pass-ms" && has) {
            dflash2_pass_ms = std::atof(argv[++i]);
            if (!(dflash2_pass_ms >= 0)) return usage(argv[0]);
        }
        else if (a == "--load-state" && has) load_state = argv[++i];
        else if (a == "--save-state" && has) save_state = argv[++i];
        else if (a == "--snapshot-every" && has) snapshot_every = std::atoi(argv[++i]);
        else if (a == "--snapshot-keep" && has) snapshot_keep = std::atoi(argv[++i]);
        else if (a == "--then-tokens-file" && has) then_file = argv[++i];
        else if (a == "--check-then") check_then = true;
        else if (a == "--wait" && has) {
            const std::string m = argv[++i];
            wait_mode = m == "auto" ? 0 : m == "spin" ? 1 : m == "yield" ? 2 : m == "block" ? 3 : -1;
            if (wait_mode < 0) return usage(argv[0]);
        }
        else return usage(argv[0]);
    }
    if (!tokens_file.empty()) {
        std::ifstream f(tokens_file);
        if (!f) {
            std::printf("ERROR: cannot read %s\n", tokens_file.c_str());
            return 2;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        tokens_text += " " + ss.str();
    }
    std::vector<int32_t> prompt;
    const bool is_mtp_draft = draft == "mtp" || draft == "both";
    const bool is_df_draft = draft == "dflash2" || draft == "dflash2_both";
    const bool is_both_draft = draft == "both" || draft == "dflash2_both";
    if (weights.empty() || tables.empty() || !parse_tokens(tokens_text, prompt) || gen < 1 || check_ref < 0 ||
        check_ref > gen || block < 1 || block > q4g::MAX_VEC || read_threads < 0 || (ple_host && !legacy) ||
        (oracle >= 0 && (legacy || oracle > 1 || gen < 2)) || repeat < 1 ||
        (!draft.empty() && draft != "lookup" && !is_mtp_draft && !is_df_draft) ||
        (mtp_file_given && !is_mtp_draft) || (threshold_given && !is_both_draft) ||
        (mtp_pass_ms >= 0 && !is_mtp_draft) ||
        (dflash2_file_given && !is_df_draft) || (is_df_draft && dflash2_file.empty()) ||
        (dflash2_pass_ms >= 0 && !is_df_draft) ||
        (!draft.empty() && (legacy || gen < 2)) || draft_max < 1 || draft_max > q4g::MAX_DRAFTS ||
        (cost_table != "default" && cost_table != "measure") || snapshot_every < 0 || snapshot_keep < 1 ||
        (legacy && (!load_state.empty() || !save_state.empty() || snapshot_every > 0 || !then_file.empty())) ||
        (check_then && then_file.empty()))
        return usage(argv[0]);
    std::vector<int32_t> prompt2;
    if (!then_file.empty()) {
        std::ifstream f(then_file);
        std::stringstream ss;
        if (f) ss << f.rdbuf();
        if (!f || !parse_tokens(ss.str(), prompt2)) {
            std::printf("ERROR: cannot read the tokens of %s\n", then_file.c_str());
            return 2;
        }
    }
    // Before any other call of the runtime (cudaSetDeviceFlags).
    if (!q4g_set_wait_mode(wait_mode)) {
        std::printf("ERROR: the wait mode %d cannot be set\n", wait_mode);
        return 2;
    }
    const int needed = std::max(static_cast<int>(prompt.size()) + gen + (oracle >= 0 || !draft.empty() ? q4g::MAX_VEC : 0),
                                static_cast<int>(prompt2.size()));
    max_tokens = std::max(max_tokens, needed);

    // The guard: the weights go to device memory, which is the same memory as the processor's on the Orin.
    struct stat st = {};
    if (::stat(weights.c_str(), &st) != 0) {
        std::printf("ERROR: cannot stat %s\n", weights.c_str());
        return 2;
    }
    const long long file_bytes = static_cast<long long>(st.st_size), keep = 6LL << 30;
    long long need_bytes = file_bytes;
    if (!mtp_file.empty()) {   // the draft module's own file goes to device memory too
        struct stat ms = {};
        if (::stat(mtp_file.c_str(), &ms) != 0) {
            std::printf("ERROR: cannot stat %s\n", mtp_file.c_str());
            return 2;
        }
        need_bytes += static_cast<long long>(ms.st_size);
        std::printf("run_model: draft module file %s, %.2f GB\n", mtp_file.c_str(), ms.st_size / 1e9);
    }
    if (!dflash2_file.empty()) {   // the DFlash2 draft model file goes to device memory too
        struct stat ds = {};
        if (::stat(dflash2_file.c_str(), &ds) != 0) {
            std::printf("ERROR: cannot stat %s\n", dflash2_file.c_str());
            return 2;
        }
        need_bytes += static_cast<long long>(ds.st_size);
        std::printf("run_model: DFlash2 file %s, %.2f GB\n", dflash2_file.c_str(), ds.st_size / 1e9);
    }
    const long long avail = meminfo_kb("MemAvailable") < 0 ? -1 : meminfo_kb("MemAvailable") * 1024;
    std::printf("run_model: %s, %.2f GB; MemAvailable %.2f GB; GPU clock %.1f MHz\n", weights.c_str(), file_bytes / 1e9,
                avail / 1e9, gpu_clock_mhz());
    if (avail < 0 || avail - need_bytes < keep) {
        std::printf("REFUSED: the weights need %.1f MB of device memory, MemAvailable %.1f MB; at least 6144 MB must stay "
                    "available\n",
                    need_bytes / 1048576.0, avail / 1048576.0);
        return 3;
    }

    q4g::ModelOptions o;
    o.block = block;
    o.prompt_block = prompt_block;
    o.read_path = read_path;
    o.max_tokens = max_tokens;
    o.cache_format = cache_f32 ? q4g::ATTN_F32 : q4g::ATTN_F16;
    o.ple_gpu = !ple_host;
    o.legacy = legacy;
    o.read_threads = read_threads;
    o.read_advise = advise;
    o.drop_file_cache = !keep_cache;
    const long long dev_before = device_used_bytes();
    std::string err;
    std::unique_ptr<q4g::Model> model = q4g::Model::load(weights, tables, o, err);
    if (!model) {
        std::printf("ERROR: load: %s\n", err.c_str());
        return 2;
    }
    const q4g::ModelInfo &info = model->info();
    const long long dev_after = device_used_bytes();
    std::printf("[load] %.1f s: %d tensors, matrices %.1f MB, small tensors %.1f MB, state %.1f MB (cache %s, %d tokens), "
                "step buffers %.1f MB; %d segments, %d nodes (1 position) + %d nodes (block of %d); n-gram matrices on the %s; "
                "%s path, wait mode %s, %d reader threads, fadvise %s\n",
                info.load_seconds, info.tensors, info.device_weight_bytes / 1048576.0, info.device_small_bytes / 1048576.0,
                info.device_state_bytes / 1048576.0, cache_f32 ? "float32" : "binary16", max_tokens,
                info.device_step_bytes / 1048576.0, info.segments, info.nodes_block1, info.nodes_blockN, block,
                info.ple_on_gpu ? "GPU" : "host", legacy ? "legacy" : "one-step", 
                wait_mode == 0 ? "auto" : wait_mode == 1 ? "spin" : wait_mode == 2 ? "yield" : "block", read_threads,
                advise ? "on" : "off");
    if (dev_before >= 0 && dev_after >= 0)
        std::printf("[memory] device memory in use: %.1f MB before the load, %.1f MB after (+%.1f MB)\n", dev_before / 1048576.0,
                    dev_after / 1048576.0, (dev_after - dev_before) / 1048576.0);
    std::printf("[memory] process after the load: %s; MemAvailable %.2f GB\n", process_memory().c_str(),
                meminfo_kb("MemAvailable") * 1024 / 1e9);

    const int V = model->vocab();
    std::vector<float> logits(static_cast<size_t>(V));
    std::vector<std::vector<float>> kept_logits;   // the first check_ref logit vectors, for the reference check
    std::vector<int32_t> out;
    if (snapshot_every > 0)
        if (const char *e = model->set_snapshots(snapshot_every, snapshot_keep)) {
            std::printf("ERROR: --snapshot-every: %s\n", e);
            return 2;
        }
    Clock::time_point t0 = Clock::now();
    double state_load_ms = 0;
    if (!load_state.empty()) {
        if (const char *e = model->load_state_file(load_state)) {
            std::printf("ERROR: --load-state %s: %s\n", load_state.c_str(), e);
            return 2;
        }
        state_load_ms = ms_since(t0);
        struct stat sst = {};
        ::stat(load_state.c_str(), &sst);
        std::printf("[state] loaded %s: %lld tokens, %.1f MB, in %.1f ms (%.2f GB/s)\n", load_state.c_str(),
                    static_cast<long long>(model->tokens()), sst.st_size / 1048576.0, state_load_ms,
                    sst.st_size / (state_load_ms * 1e6));
    }
    int32_t next = -1;
    int reused = 0;
    const Clock::time_point t_eval = Clock::now();
    const char *prompt_error = legacy ? model->eval(prompt.data(), static_cast<int>(prompt.size()), logits.data(), &next)
                                      : model->eval_prefix(prompt.data(), static_cast<int>(prompt.size()), logits.data(), &next, &reused);
    if (prompt_error != nullptr) {
        std::printf("ERROR: eval of the prompt: %s\n", prompt_error);
        return 2;
    }
    const double eval_ms = ms_since(t_eval), prompt_ms = ms_since(t0);
    const int evaluated = static_cast<int>(prompt.size()) - reused;
    const int blocks = evaluated / block * (block > 1 ? 1 : 0);
    std::printf("[prompt] %zu tokens (%d reused, %d evaluated: %d block%s of %d, %d single positions) in %.1f ms: time to the "
                "first token; %.1f tokens/s of the evaluated part (%.2f ms per token)\n",
                prompt.size(), reused, evaluated, blocks, blocks == 1 ? "" : "s", block,
                evaluated - blocks * (block > 1 ? block : 0), prompt_ms, evaluated > 0 ? 1000.0 * evaluated / eval_ms : 0.0,
                evaluated > 0 ? eval_ms / evaluated : 0.0);
    std::printf("[prompt] wide prompt steps: %s (positions per step at most %d; --prompt-block)\n",
                model->prompt_block() > 0 ? "on" : "off", model->prompt_block());
    std::printf("[prompt] read path: %s (--read-path)\n", read_path == 1 || (std::getenv("Q4G_READ_PATH") != nullptr &&
                                                                         std::string(std::getenv("Q4G_READ_PATH")) == "float")
                                                            ? "float (binary16 tensor-core products)"
                                                            : "int (the bits of the steps of 8)");
    if (!dump_logits.empty()) {
        FILE *f = std::fopen(dump_logits.c_str(), "wb");
        if (f == nullptr || std::fwrite(logits.data(), sizeof(float), logits.size(), f) != logits.size()) {
            std::printf("ERROR: --dump-logits %s\n", dump_logits.c_str());
            return 2;
        }
        std::fclose(f);
        std::printf("[prompt] logits after the prompt written to %s (%zu float32)\n", dump_logits.c_str(), logits.size());
    }
    if (!load_state.empty())
        std::printf("[prompt] with the state file: load %.1f ms + eval of %d tokens %.1f ms = %.1f ms to the first token\n",
                    state_load_ms, evaluated, eval_ms, prompt_ms);
    if (!save_state.empty()) {
        t0 = Clock::now();
        if (const char *e = model->save_state_file(save_state)) {
            std::printf("ERROR: --save-state %s: %s\n", save_state.c_str(), e);
            return 2;
        }
        const double ms = ms_since(t0);
        struct stat sst = {};
        ::stat(save_state.c_str(), &sst);
        std::printf("[state] saved %s: %lld tokens, %.1f MB (%.1f KB per token over the whole file), in %.1f ms\n",
                    save_state.c_str(), static_cast<long long>(model->tokens()), sst.st_size / 1048576.0,
                    sst.st_size / 1024.0 / std::max<int64_t>(1, model->tokens()), ms);
    }
    // Decoding. Steps that download the logits for --check-ref are left out of the times (unless --logits:
    // then every step downloads them). With --profile, every other step is profiled: the times of both halves.
    std::vector<double> step_ms, step_profiled_ms;
    PhaseTimes phases;
    for (int i = 0; i < gen; ++i) {
        if (next != q4g::Model::argmax(logits.data(), V) && (i < check_ref || all_logits || i == 0)) {
            std::printf("ERROR: the token id of the model %d is not the argmax of its logits %d (step %d)\n", next,
                        q4g::Model::argmax(logits.data(), V), i);
            return 2;
        }
        out.push_back(next);
        if (static_cast<int>(kept_logits.size()) < check_ref) kept_logits.push_back(logits);
        if (i + 1 == gen) break;
        const bool want_logits = all_logits || i + 1 < check_ref;
        const bool profiled = profile && i % 2 == 1;
        model->set_profile(profiled);
        const int32_t token = next;
        t0 = Clock::now();
        if (const char *e = model->eval(&token, 1, want_logits ? logits.data() : nullptr, &next)) {
            std::printf("ERROR: eval of generated token %d: %s\n", i, e);
            return 2;
        }
        const double ms = ms_since(t0);
        if (want_logits && !all_logits) continue;
        (profiled ? step_profiled_ms : step_ms).push_back(ms);
        if (profiled) phases.add(model->profile());
    }
    model->set_profile(false);
    std::printf("[generated] %s\n", ids_text(out).c_str());
    if (!step_ms.empty()) {
        const Stats s = stats(step_ms);
        std::printf("[decode] %zu steps of one token%s: best %.2f ms, median %.2f ms, mean %.2f ms: %.1f tokens/s (best), %.1f "
                    "tokens/s (median); GPU clock %.1f MHz\n",
                    step_ms.size(), all_logits ? " (logits downloaded)" : "", s.best, s.median, s.mean, 1000.0 / s.best,
                    1000.0 / s.median, gpu_clock_mhz());
    }
    if (!step_profiled_ms.empty()) {
        const Stats s = stats(step_profiled_ms);
        std::printf("[profile] %zu profiled steps: best %.2f ms, median %.2f ms, mean %.2f ms\n", step_profiled_ms.size(), s.best,
                    s.median, s.mean);
        phases.print("profile");
    }
    std::printf("[memory] process after the run: %s\n", process_memory().c_str());
    if (!prompt2.empty()) {
        // The second call: the kept sequence is the prompt and the generated tokens but the last one.
        const int kept = static_cast<int>(model->tokens());
        const int common = q4g::Model::common_prefix(model->history().data(), kept, prompt2.data(), static_cast<int>(prompt2.size()));
        std::vector<float> l2(static_cast<size_t>(V));
        int32_t next2 = -1;
        int reused2 = 0;
        t0 = Clock::now();
        if (const char *e = model->eval_prefix(prompt2.data(), static_cast<int>(prompt2.size()), l2.data(), &next2, &reused2)) {
            std::printf("ERROR: eval_prefix of the second prompt: %s\n", e);
            return 2;
        }
        const double ms = ms_since(t0);
        const int ev = static_cast<int>(prompt2.size()) - reused2;
        std::printf("[then] %zu tokens; kept %d, common prefix %d, reused %d (%d snapshots kept), evaluated %d in %.1f ms: time "
                    "to the first token; %.1f tokens/s of the evaluated part; first token %d\n",
                    prompt2.size(), kept, common, reused2, model->snapshots(), ev, ms, ev > 0 ? 1000.0 * ev / ms : 0.0, next2);
        if (check_then) {
            std::vector<float> l3(static_cast<size_t>(V));
            int32_t next3 = -1;
            t0 = Clock::now();
            const char *e = model->reset();
            if (e == nullptr) e = model->eval(prompt2.data(), static_cast<int>(prompt2.size()), l3.data(), &next3);
            if (e != nullptr) {
                std::printf("ERROR: the whole second prompt: %s\n", e);
                return 2;
            }
            const double whole = ms_since(t0);
            double diff = 0, mag = 0;
            for (int j = 0; j < V; ++j) {
                diff = std::max(diff, std::fabs(static_cast<double>(l2[static_cast<size_t>(j)]) - l3[static_cast<size_t>(j)]));
                mag = std::max(mag, std::fabs(static_cast<double>(l3[static_cast<size_t>(j)])));
            }
            std::printf("[then] the whole second prompt from the empty sequence: %.1f ms; first token %d (%s); largest logit "
                        "difference %.4g (%.3g of the largest |logit|)%s\n",
                        whole, next3, next3 == next2 ? "same" : "DIFFERENT", diff, mag > 0 ? diff / mag : 0.0,
                        diff == 0 ? ", same bits" : "");
        }
    }
    for (const std::string &line : model->host_operations()) std::printf("[host] %s\n", line.c_str());

    if (oracle >= 0) {
        // The same prompt again, then blocks of MAX_VEC with drafts from the recorded tokens.
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        std::uniform_int_distribution<int32_t> other(1, V - 1);
        if (const char *e = model->reset()) {
            std::printf("ERROR: reset: %s\n", e);
            return 2;
        }
        int32_t first = -1;
        if (const char *e = model->eval(prompt.data(), static_cast<int>(prompt.size()), nullptr, &first)) {
            std::printf("ERROR: eval of the prompt: %s\n", e);
            return 2;
        }
        std::vector<int32_t> made = {first};
        std::vector<double> block_ms;
        int drafts = 0, right_drafts = 0;
        while (static_cast<int>(made.size()) < gen) {
            const size_t L = made.size();
            int32_t blk[q4g::MAX_VEC], ids[q4g::MAX_VEC];
            blk[0] = made.back();
            for (int i = 1; i < q4g::MAX_VEC; ++i) {
                const size_t at = L - 1 + static_cast<size_t>(i);
                const int32_t right = at < out.size() ? out[at] : 0;
                const bool good = coin(rng) < oracle;
                blk[i] = good ? right : (right + other(rng)) % V;
            }
            t0 = Clock::now();
            const char *e = model->eval_block(blk, q4g::MAX_VEC, ids);
            int j = 0;
            while (e == nullptr && j + 1 < q4g::MAX_VEC && ids[j] == blk[j + 1]) ++j;
            if (e == nullptr) e = model->commit(1 + j);
            block_ms.push_back(ms_since(t0));
            if (e != nullptr) {
                std::printf("ERROR: draft step: %s\n", e);
                return 2;
            }
            drafts += q4g::MAX_VEC - 1;
            right_drafts += j;
            for (int i = 1; i <= j; ++i) made.push_back(blk[i]);
            made.push_back(ids[j]);
        }
        made.resize(static_cast<size_t>(gen));
        int same = 0;
        while (same < gen && made[static_cast<size_t>(same)] == out[static_cast<size_t>(same)]) ++same;
        double total = 0;
        for (double v : block_ms) total += v;
        const Stats plain = stats(step_ms), blocks = stats(block_ms);
        const double plain_total = plain.mean * (gen - 1);
        std::printf("[draft-oracle] A = %.3f, seed %llu: %d tokens after the first in %zu block steps of %d: %.2f tokens per step; "
                    "%d of %d drafts kept\n",
                    oracle, seed, gen - 1, block_ms.size(), q4g::MAX_VEC, (gen - 1) / static_cast<double>(block_ms.size()),
                    right_drafts, drafts);
        std::printf("[draft-oracle] total %.1f ms (block step best %.2f, median %.2f, mean %.2f ms): %.1f tokens/s; plain decoding "
                    "%.1f ms for the same tokens (mean step %.2f ms): %.1f tokens/s; speed-up %.2f\n",
                    total, blocks.best, blocks.median, blocks.mean, 1000.0 * (gen - 1) / total, plain_total, plain.mean,
                    1000.0 / plain.mean, plain_total / total);
        std::printf("[draft-oracle] the tokens equal the plain run: %s (first %d of %d)\n", same == gen ? "yes" : "NO", same, gen);
        // The time of one block step of n positions (eval_block, then commit(0): the sequence does not move).
        for (int n = 1; n <= q4g::MAX_VEC; ++n) {
            std::vector<double> t;
            for (int r = 0; r < repeat + 2; ++r) {
                int32_t ids[q4g::MAX_VEC];
                t0 = Clock::now();
                const char *e = model->eval_block(out.data(), n, ids);
                const double ms = ms_since(t0);
                if (e == nullptr) e = model->commit(0);
                if (e != nullptr) {
                    std::printf("ERROR: block of %d: %s\n", n, e);
                    return 2;
                }
                if (r >= 2) t.push_back(ms);   // the first two build and warm the step
            }
            const Stats s = stats(t);
            std::printf("[block-step] n = %d: best %.2f ms, median %.2f ms, mean %.2f ms (%d runs)\n", n, s.best, s.median, s.mean,
                        repeat);
        }
    }

    if (!draft.empty()) {
        const std::string tag_text = "draft-" + draft;   // [draft-lookup], [draft-mtp], [draft-both]
        const char *tag = tag_text.c_str();
        // The block costs of the policy.
        q4g::CostTable table = q4g::CostTable::board_default();
        if (cost_table == "measure") {
            if (model->tokens() + q4g::MAX_VEC > max_tokens) {
                std::printf("ERROR: no room in the cache to measure the block steps\n");
                return 2;
            }
            for (int n = 1; n <= q4g::MAX_VEC; ++n) {
                std::vector<double> t;
                for (int r = 0; r < repeat + 2; ++r) {
                    int32_t ids[q4g::MAX_VEC];
                    t0 = Clock::now();
                    const char *e = model->eval_block(out.data(), n, ids);
                    if (e == nullptr) e = model->commit(0);
                    const double ms = ms_since(t0);
                    if (e != nullptr) {
                        std::printf("ERROR: block of %d: %s\n", n, e);
                        return 2;
                    }
                    if (r >= 2) t.push_back(ms);
                }
                table.ms[n] = stats(t).median;
            }
        }
        std::printf("[%s] cost table (%s, ms of eval_block of n + commit(0)%s):", tag, cost_table.c_str(),
                    cost_table == "measure" ? ", median" : ", best, 2026-12-10");
        for (int n = 1; n <= q4g::MAX_VEC; ++n) std::printf(" %d: %.2f;", n, table.ms[n]);
        std::printf("\n");
        const Stats plain = stats(step_ms);
        const double plain_total = plain.mean * (gen - 1);

        // The draft module (mtp, both) or DFlash2 (dflash2, dflash2_both): loaded only now, so the plain run above has
        // the times of the model alone.
        std::unique_ptr<q4g::Mtp> mtp;
        std::unique_ptr<q4g::DFlash2> dflash2;
        Stats plain_mod;   // plain decoding with the module in step
        if (is_mtp_draft) {
            q4g::MtpOptions mo;
            mo.max_tokens = max_tokens;
            mo.cache_format = o.cache_format;
            mo.lm_head_dev = model->lm_head_dev();   // shared, not a second copy of 516 MB
            const long long d0 = device_used_bytes();
            t0 = Clock::now();
            mtp = q4g::Mtp::load(model->core(), mtp_file, mo, err);
            const double load_s = ms_since(t0) / 1000.0;
            if (!mtp) {
                std::printf("ERROR: the draft module (%s): %s\n", mtp_file.empty() ? "in the weights file" : mtp_file.c_str(), err.c_str());
                return 2;
            }
            const long long d1 = device_used_bytes();
            std::printf("[%s] module: loaded in %.2f s from %s; its device memory %.1f MB (weights without the shared LM head, "
                        "state of %d tokens, buffers, the steps built so far)",
                        tag, load_s, mtp_file.empty() ? weights.c_str() : mtp_file.c_str(), mtp->device_bytes() / 1048576.0, max_tokens);
            if (d0 >= 0 && d1 >= 0) std::printf("; device memory in use +%.1f MB", (d1 - d0) / 1048576.0);
            std::printf("; process: %s; MemAvailable %.2f GB\n", process_memory().c_str(), meminfo_kb("MemAvailable") * 1024 / 1e9);

            // The prompt and plain decoding again: without the module attached (warm, as the module's run below), then
            // with it in step (one module pass per kept block: the cost of keeping it in step).
            int64_t rows_head = 0, rows_fill = 0;
            const auto plain_run = [&](std::vector<int32_t> &made, double &prompt_run_ms, std::vector<double> &tms) -> const char * {
                made.clear();
                tms.clear();
                int32_t nx = -1;
                Clock::time_point ta = Clock::now();
                const char *e = model->reset();
                if (e == nullptr) e = model->eval(prompt.data(), static_cast<int>(prompt.size()), nullptr, &nx);
                prompt_run_ms = ms_since(ta);
                if (e != nullptr) return e;
                made.push_back(nx);
                while (static_cast<int>(made.size()) < gen) {
                    const int32_t tok = made.back();
                    ta = Clock::now();
                    if ((e = model->eval(&tok, 1, nullptr, &nx)) != nullptr) return e;
                    tms.push_back(ms_since(ta));
                    made.push_back(nx);
                }
                return nullptr;
            };
            std::vector<int32_t> made_a, made_b;
            std::vector<double> ms_a, ms_b;
            double prompt_a = 0, prompt_b = 0;
            if (const char *e = plain_run(made_a, prompt_a, ms_a)) {
                std::printf("ERROR: plain run without the module: %s\n", e);
                return 2;
            }
            q4g::Mtp *mp = mtp.get();
            q4g::Model::KeptRowsHook hook;
            hook.rows = [mp, &rows_head, &rows_fill](const float *h, const int32_t *nx, int n, bool head) {
                (head ? rows_head : rows_fill) += n;
                return mp->append(h, nullptr, nx, n, head);
            };
            hook.cut = [mp](int64_t t) { return t == 0 ? mp->reset() : mp->truncate(t); };
            model->set_kept_rows_hook(hook);
            if (const char *e = plain_run(made_b, prompt_b, ms_b)) {
                std::printf("ERROR: plain run with the module: %s\n", e);
                return 2;
            }
            const Stats pa = stats(ms_a);
            plain_mod = stats(ms_b);
            int same_a = 0, same_b = 0;
            while (same_a < gen && made_a[static_cast<size_t>(same_a)] == out[static_cast<size_t>(same_a)]) ++same_a;
            while (same_b < gen && made_b[static_cast<size_t>(same_b)] == out[static_cast<size_t>(same_b)]) ++same_b;
            std::printf("[%s] prompt of %zu tokens: %.1f ms without the module attached, %.1f ms with it (+%.1f ms; module rows "
                        "appended without its head %lld, with it %lld)\n",
                        tag, prompt.size(), prompt_a, prompt_b, prompt_b - prompt_a, static_cast<long long>(rows_fill),
                        static_cast<long long>(rows_head));
            std::printf("[%s] plain decoding, %zu steps: without the module attached best %.2f, median %.2f, mean %.2f ms (%.1f "
                        "tokens/s, median); with the module in step best %.2f, median %.2f, mean %.2f ms (%.1f tokens/s, "
                        "median); keeping the module in step costs %.2f ms per token (median), %.2f (best); the first run "
                        "above: median %.2f ms\n",
                        tag, ms_b.size(), pa.best, pa.median, pa.mean, 1000.0 / pa.median, plain_mod.best, plain_mod.median,
                        plain_mod.mean, 1000.0 / plain_mod.median, plain_mod.median - pa.median, plain_mod.best - pa.best,
                        plain.median);
            std::printf("[%s] plain runs: the tokens equal the first run: without the module %s, with it %s; module rows %lld = "
                        "kept tokens %lld: %s\n",
                        tag, same_a == gen ? "yes" : "NO", same_b == gen ? "yes" : "NO", static_cast<long long>(mtp->rows()),
                        static_cast<long long>(model->tokens()), mtp->rows() == model->tokens() ? "yes" : "NO");

            // The time of draft(k) on the state after that run: k - 1 module passes (draft 1 comes from the last
            // append), the module's state saved before and put back after (q4g_mtp.h). The model does not move.
            std::vector<int32_t> first(static_cast<size_t>(draft_max));
            if (const char *e = mtp->draft(draft_max, first.data())) {
                std::printf("ERROR: draft(%d): %s\n", draft_max, e);
                return 2;
            }
            bool stable = true;
            double median_max = 0;   // median of draft(draft_max)
            for (int k = 1; k <= draft_max; ++k) {
                std::vector<double> t;
                for (int r = 0; r < repeat + 2; ++r) {
                    int32_t d[q4g::MAX_DRAFTS];
                    t0 = Clock::now();
                    const char *e = mtp->draft(k, d);
                    const double ms = ms_since(t0);
                    if (e != nullptr) {
                        std::printf("ERROR: draft(%d): %s\n", k, e);
                        return 2;
                    }
                    for (int i = 0; i < k; ++i) stable = stable && d[i] == first[static_cast<size_t>(i)];
                    if (r >= 2) t.push_back(ms);
                }
                const Stats s = stats(t);
                if (k == draft_max) median_max = s.median;
                if (k == 1)
                    std::printf("[%s] draft(1): no pass (the argmax of the last append): best %.3f ms, median %.3f ms\n", tag,
                                s.best, s.median);
                else
                    std::printf("[%s] draft(%d): %d pass%s: best %.2f ms, median %.2f ms; per pass best %.2f ms, median %.2f ms "
                                "(with the save and restore of the module's state; %d runs)\n",
                                tag, k, k - 1, k == 2 ? "" : "es", s.best, s.median, s.best / (k - 1), s.median / (k - 1), repeat);
            }
            std::printf("[%s] drafts after the plain run: %s; the same in every call (state put back): %s\n", tag,
                        ids_text(first).c_str(), stable ? "yes" : "NO");
            if (mtp_pass_ms < 0) {
                mtp_pass_ms = draft_max > 1 ? median_max / (draft_max - 1) : 0.0;
                std::printf("[%s] module pass cost for the policy: %.3f ms (measured: median of draft(%d) / %d)\n", tag,
                            mtp_pass_ms, draft_max, std::max(draft_max - 1, 1));
            } else {
                std::printf("[%s] module pass cost for the policy: %.3f ms (--mtp-pass-ms)\n", tag, mtp_pass_ms);
            }
        } else if (is_df_draft) {
            q4g::DFlash2Options dfo;
            dfo.lm_head_dev = model->lm_head_dev();   // shared, not a second copy
            dfo.vocab = model->vocab();
            const long long d0 = device_used_bytes();
            t0 = Clock::now();
            dflash2 = q4g::DFlash2::load(model->core(), dflash2_file, dfo, err);
            const double load_s = ms_since(t0) / 1000.0;
            if (!dflash2) {
                std::printf("ERROR: DFlash2 (%s): %s\n", dflash2_file.c_str(), err.c_str());
                return 2;
            }
            const long long d1 = device_used_bytes();
            std::printf("[%s] dflash2: loaded in %.2f s from %s; its device memory %.1f MB (weights without shared LM head, "
                        "sliding-window KV %d, block %d)",
                        tag, load_s, dflash2_file.c_str(), dflash2->device_bytes() / 1048576.0,
                        dflash2->sliding_window(), dflash2->block_size());
            if (d0 >= 0 && d1 >= 0) std::printf("; device memory in use +%.1f MB", (d1 - d0) / 1048576.0);
            std::printf("; process: %s; MemAvailable %.2f GB\n", process_memory().c_str(), meminfo_kb("MemAvailable") * 1024 / 1e9);

            int64_t df_rows_appended = 0;
            const auto plain_run = [&](std::vector<int32_t> &made, double &prompt_run_ms, std::vector<double> &tms) -> const char * {
                made.clear();
                tms.clear();
                int32_t nx = -1;
                Clock::time_point ta = Clock::now();
                const char *e = model->reset();
                if (e == nullptr) e = model->eval(prompt.data(), static_cast<int>(prompt.size()), nullptr, &nx);
                prompt_run_ms = ms_since(ta);
                if (e != nullptr) return e;
                made.push_back(nx);
                while (static_cast<int>(made.size()) < gen) {
                    const int32_t tok = made.back();
                    ta = Clock::now();
                    if ((e = model->eval(&tok, 1, nullptr, &nx)) != nullptr) return e;
                    tms.push_back(ms_since(ta));
                    made.push_back(nx);
                }
                return nullptr;
            };
            std::vector<int32_t> made_a, made_b;
            std::vector<double> ms_a, ms_b;
            double prompt_a = 0, prompt_b = 0;
            if (const char *e = plain_run(made_a, prompt_a, ms_a)) {
                std::printf("ERROR: plain run without dflash2: %s\n", e);
                return 2;
            }
            q4g::DFlash2 *dfp = dflash2.get();
            q4g::Model::AuxTapHook hook;
            hook.tap_layers = dfp->target_layer_ids();
            hook.rows = [dfp, &df_rows_appended](const float *aux_dev, int n) {
                df_rows_appended += n;
                return dfp->append_context(aux_dev, n);
            };
            hook.cut = [dfp](int64_t t) { return t == 0 ? dfp->reset() : dfp->truncate(t); };
            model->set_aux_tap_hook(std::move(hook));
            if (const char *e = plain_run(made_b, prompt_b, ms_b)) {
                std::printf("ERROR: plain run with dflash2: %s\n", e);
                return 2;
            }
            const Stats pa = stats(ms_a);
            plain_mod = stats(ms_b);
            int same_a = 0, same_b = 0;
            while (same_a < gen && made_a[static_cast<size_t>(same_a)] == out[static_cast<size_t>(same_a)]) ++same_a;
            while (same_b < gen && made_b[static_cast<size_t>(same_b)] == out[static_cast<size_t>(same_b)]) ++same_b;
            std::printf("[%s] prompt of %zu tokens: %.1f ms without dflash2 attached, %.1f ms with it (+%.1f ms; context rows "
                        "appended %lld)\n",
                        tag, prompt.size(), prompt_a, prompt_b, prompt_b - prompt_a, static_cast<long long>(df_rows_appended));
            std::printf("[%s] plain decoding, %zu steps: without dflash2 attached best %.2f, median %.2f, mean %.2f ms (%.1f "
                        "tokens/s, median); with dflash2 in step best %.2f, median %.2f, mean %.2f ms (%.1f tokens/s, "
                        "median); keeping dflash2 in step costs %.2f ms per token (median), %.2f (best); the first run "
                        "above: median %.2f ms\n",
                        tag, ms_b.size(), pa.best, pa.median, pa.mean, 1000.0 / pa.median, plain_mod.best, plain_mod.median,
                        plain_mod.mean, 1000.0 / plain_mod.median, plain_mod.median - pa.median, plain_mod.best - pa.best,
                        plain.median);
            std::printf("[%s] plain runs: the tokens equal the first run: without dflash2 %s, with it %s; dflash2 rows %lld = "
                        "kept tokens %lld: %s\n",
                        tag, same_a == gen ? "yes" : "NO", same_b == gen ? "yes" : "NO", static_cast<long long>(dflash2->rows()),
                        static_cast<long long>(model->tokens()), dflash2->rows() == model->tokens() ? "yes" : "NO");

            const int df_max = std::min(draft_max, dflash2->block_size() - 1);
            const int32_t anchor = made_b.back();
            std::vector<int32_t> first(static_cast<size_t>(df_max));
            if (const char *e = dflash2->draft(anchor, df_max, first.data())) {
                std::printf("ERROR: dflash2 draft(%d): %s\n", df_max, e);
                return 2;
            }
            bool stable = true;
            double median_max = 0;
            for (int k = 1; k <= df_max; ++k) {
                std::vector<double> t;
                for (int r = 0; r < repeat + 2; ++r) {
                    int32_t d[q4g::MAX_DRAFTS];
                    t0 = Clock::now();
                    const char *e = dflash2->draft(anchor, k, d);
                    const double ms = ms_since(t0);
                    if (e != nullptr) {
                        std::printf("ERROR: dflash2 draft(%d): %s\n", k, e);
                        return 2;
                    }
                    for (int i = 0; i < k; ++i) stable = stable && d[i] == first[static_cast<size_t>(i)];
                    if (r >= 2) t.push_back(ms);
                }
                const Stats s = stats(t);
                if (k == df_max) median_max = s.median;
                std::printf("[%s] draft(%d): 1 parallel pass: best %.2f ms, median %.2f ms (%d runs)\n", tag, k, s.best, s.median, repeat);
            }
            std::printf("[%s] drafts after the plain run: %s; the same in every call (KV untouched): %s\n", tag,
                        ids_text(first).c_str(), stable ? "yes" : "NO");
            if (dflash2_pass_ms < 0) {
                dflash2_pass_ms = median_max;
                std::printf("[%s] dflash2 pass cost for the policy: %.3f ms (measured: median of draft(%d))\n", tag,
                            dflash2_pass_ms, df_max);
            } else {
                std::printf("[%s] dflash2 pass cost for the policy: %.3f ms (--dflash2-pass-ms)\n", tag, dflash2_pass_ms);
            }
        }

        struct Pol {
            std::string name;
            int fixed;
            q4g::Criterion crit;
            int drafts;   // drafts per step at most (0: --draft-max)
        };
        std::vector<Pol> pols = {{"adaptive (marginal)", 0, q4g::Criterion::marginal, 0}};
        if (draft_compare) {
            pols.push_back({"adaptive (ratio)", 0, q4g::Criterion::ratio, 0});
            if (draft == "lookup") {
                pols.push_back({"fixed 3", 3, q4g::Criterion::marginal, 0});
                pols.push_back({"fixed 8", 8, q4g::Criterion::marginal, 0});
            } else if (draft == "mtp" || draft == "dflash2") {
                const int lim = dflash2 ? std::min(draft_max, dflash2->block_size() - 1) : draft_max;
                for (int d = 1; d <= lim; ++d)
                    pols.push_back({"fixed " + std::to_string(d) + " draft" + (d > 1 ? "s" : ""), d + 1, q4g::Criterion::marginal, d});
            }
        }
        for (const Pol &pol : pols) {
            const char *pname = pol.name.c_str();
            const int dmax = pol.drafts > 0 ? pol.drafts : draft_max;
            q4g::LookupOptions lo;
            lo.capacity = static_cast<int>(prompt.size()) + gen + 16;
            lo.max_drafts = dmax;
            q4g::LookupSource look(lo);
            q4g::MtpSource ms(mtp.get(), dmax, std::max(mtp_pass_ms, 0.0));
            q4g::DFlash2Source dfs(dflash2.get(), dmax, std::max(dflash2_pass_ms, 0.0));
            q4g::DraftSource &mod_src = is_df_draft ? static_cast<q4g::DraftSource &>(dfs)
                                                    : static_cast<q4g::DraftSource &>(ms);
            q4g::CombinedOptions co;
            co.threshold = both_threshold;
            if (is_df_draft) {
                co.prior_q = 0.75;
                co.prior_weight = 2.0;
            }
            q4g::CombinedSource both(look, mod_src, co);
            q4g::DraftSource *src = draft == "lookup"  ? static_cast<q4g::DraftSource *>(&look)
                                    : draft == "mtp"   ? static_cast<q4g::DraftSource *>(&ms)
                                    : draft == "dflash2" ? static_cast<q4g::DraftSource *>(&dfs)
                                                       : static_cast<q4g::DraftSource *>(&both);
            q4g::PolicyOptions po;
            po.cost = table;
            po.max_block = dmax + 1;
            po.fixed_block = pol.fixed;
            po.criterion = pol.crit;
            if (is_df_draft) {
                po.prior_q = 0.75;
                po.prior_weight = 2.0;
            }
            q4g::BlockPolicy policy(po);
            q4g::ModelTarget target(*model);
            q4g::Decoder dec(target, src, policy);
            std::vector<int32_t> made;
            made.reserve(static_cast<size_t>(gen) + q4g::MAX_VEC);
            q4g::DecodeStats st;
            SourceTally tally;
            if (const char *e = dec.generate(prompt.data(), static_cast<int>(prompt.size()), gen, made, &st, &tally)) {
                std::printf("ERROR: draft %s (%s): %s\n", draft.c_str(), pname, e);
                return 2;
            }
            int same = 0;
            while (same < gen && same < static_cast<int>(made.size()) && made[static_cast<size_t>(same)] == out[static_cast<size_t>(same)]) ++same;
            std::printf("[%s] %s, up to %d drafts: %d tokens after the first in %d steps: %.2f tokens per step; %lld "
                        "drafts offered\n",
                        tag, pname, dmax, st.tokens, st.steps, st.tokens / static_cast<double>(st.steps),
                        static_cast<long long>(st.drafts_offered));
            std::printf("[%s] %s: acceptance by draft position (right/verified):", tag, pname);
            for (int i = 0; i < dmax; ++i)
                std::printf(" %d: %lld/%lld = %.2f;", i + 1, static_cast<long long>(st.pos_right[i]), static_cast<long long>(st.pos_tried[i]),
                            st.pos_tried[i] ? static_cast<double>(st.pos_right[i]) / st.pos_tried[i] : 0.0);
            std::printf("\n[%s] %s: block sizes chosen (n: steps):", tag, pname);
            for (int n = 1; n <= q4g::MAX_VEC; ++n) std::printf(" %d: %d;", n, st.n_hist[n]);
            std::printf("\n[%s] %s: total %.1f ms (by the cost table %.1f ms): %.1f tokens/s; plain decoding %.1f ms for the "
                        "same tokens (mean step %.2f ms): %.1f tokens/s; speed-up %.2f\n",
                        tag, pname, st.wall_ms, st.cost_ms, 1000.0 * st.tokens / st.wall_ms, plain_total, plain.mean, 1000.0 / plain.mean,
                        plain_total / st.wall_ms);
            std::printf("[%s] %s: the tokens equal the plain run: %s (first %d of %d)\n", tag, pname, same == gen ? "yes" : "NO",
                        same, gen);
            if (draft == "lookup") continue;
            const int64_t mod_fail = is_df_draft ? dfs.failures() : ms.failures();
            const std::string &mod_err = is_df_draft ? dfs.last_error() : ms.last_error();
            const int64_t mod_rows = is_df_draft ? dflash2->rows() : mtp->rows();
            const int64_t mod_passes = is_df_draft ? dfs.passes() : ms.passes();
            const int64_t mod_props = is_df_draft ? dfs.proposals() : ms.proposals();
            const double mod_pms = is_df_draft ? dfs.pass_ms() : ms.pass_ms();
            std::printf("[%s] %s: against plain decoding with the module in step (mean step %.2f ms): speed-up %.2f; the module "
                        "was unavailable or failed in %lld proposals%s%s; module rows = kept tokens after the run: %s\n",
                        tag, pname, plain_mod.mean, plain_mod.mean * (gen - 1) / st.wall_ms, static_cast<long long>(mod_fail),
                        mod_err.empty() ? "" : ", last error: ", mod_err.c_str(),
                        mod_rows == model->tokens() ? "yes" : "NO");
            std::printf("[%s] %s: module passes %lld in %lld module proposals (%.2f per step; %.1f ms at %.3f ms per pass); "
                        "steps that chose the draft count first %d, drafts asked for %lld; drafts' time by the plan %.1f ms\n",
                        tag, pname, static_cast<long long>(mod_passes), static_cast<long long>(mod_props),
                        mod_passes / static_cast<double>(std::max(st.steps, 1)), mod_passes * mod_pms, mod_pms,
                        st.costly_steps, static_cast<long long>(st.drafts_requested), st.draft_ms);
            if (!is_both_draft) continue;
            const int64_t pl = both.picks(q4g::CombinedSource::LOOKUP), pm = both.picks(q4g::CombinedSource::MODULE),
                          pn = both.picks(q4g::CombinedSource::NONE), pt = std::max<int64_t>(1, pl + pm + pn);
            std::printf("[%s] %s: steps by source (threshold %.2f on the lookup confidence): lookup %lld (%.1f%%), module %lld "
                        "(%.1f%%), none %lld (%.1f%%)\n",
                        tag, pname, both_threshold, static_cast<long long>(pl), 100.0 * pl / pt, static_cast<long long>(pm),
                        100.0 * pm / pt, static_cast<long long>(pn), 100.0 * pn / pt);
            for (int s = 0; s < 2; ++s) {
                std::printf("[%s] %s: acceptance by draft position, %s drafts (right/verified):", tag, pname, s == 0 ? "lookup" : "module");
                for (int i = 0; i < dmax; ++i)
                    std::printf(" %d: %lld/%lld = %.2f;", i + 1, static_cast<long long>(tally.right[s][i]),
                                static_cast<long long>(tally.tried[s][i]),
                                tally.tried[s][i] ? static_cast<double>(tally.right[s][i]) / tally.tried[s][i] : 0.0);
                std::printf("\n");
            }
        }
        if (mtp) {   // the hook refers to the module: off before the module goes
            model->set_kept_rows_hook(q4g::Model::KeptRowsHook());
            mtp.reset();
        }
        if (dflash2) {
            model->set_aux_tap_hook(q4g::Model::AuxTapHook());
            dflash2.reset();
        }
    }

    if (check_ref == 0) return 0;
    // The reference on the same tokens, teacher-forced: prompt, then the GPU's generated tokens.
    model.reset();   // frees the device copy of the weights before the reference maps the file
    std::printf("[check-ref] the GPU model is freed; MemAvailable %.2f GB; the reference loads\n", meminfo_kb("MemAvailable") * 1024 / 1e9);
    t0 = Clock::now();
    q4_model *ref = q4_model_load(weights.c_str(), tables.c_str(), Q4_LOAD_DEFAULT);
    if (ref == nullptr) {
        std::printf("ERROR: the reference cannot load the files: %s\n", q4_last_error());
        return 2;
    }
    q4_seq *seq = q4_seq_new(ref);
    std::vector<float> ref_logits(static_cast<size_t>(V));
    int same = 0;
    double worst_abs = 0, worst_rel = 0;
    for (int k = 0; k < check_ref; ++k) {
        const Clock::time_point tk = Clock::now();
        const int rc = k == 0 ? q4_eval(seq, prompt.data(), static_cast<int32_t>(prompt.size()), Q4_LOGITS_LAST, ref_logits.data())
                              : q4_eval(seq, &out[static_cast<size_t>(k - 1)], 1, Q4_LOGITS_LAST, ref_logits.data());
        if (rc != Q4_OK) {
            std::printf("ERROR: the reference eval: %s\n", q4_last_error());
            return 2;
        }
        double diff = 0, mag = 0;
        for (int j = 0; j < V; ++j) {
            diff = std::max(diff, std::fabs(static_cast<double>(kept_logits[static_cast<size_t>(k)][static_cast<size_t>(j)]) - ref_logits[static_cast<size_t>(j)]));
            mag = std::max(mag, std::fabs(static_cast<double>(ref_logits[static_cast<size_t>(j)])));
        }
        const int32_t ref_next = q4g::Model::argmax(ref_logits.data(), V);
        same += ref_next == out[static_cast<size_t>(k)] ? 1 : 0;
        worst_abs = std::max(worst_abs, diff);
        worst_rel = std::max(worst_rel, diff / mag);
        std::printf("[check-ref] token %d: GPU %d, reference %d (%s); largest logit difference %.4g (%.3g of the largest |logit|); "
                    "reference step %.1f s; %s\n",
                    k, out[static_cast<size_t>(k)], ref_next, ref_next == out[static_cast<size_t>(k)] ? "same" : "DIFFERENT", diff,
                    diff / mag, ms_since(tk) / 1000.0, process_memory().c_str());
    }
    std::printf("[check-ref] %d of %d tokens equal; largest logit difference %.4g (%.3g of the largest |logit|); reference "
                "total %.1f s\n",
                same, check_ref, worst_abs, worst_rel, ms_since(t0) / 1000.0);
    q4_seq_free(seq);
    q4_model_free(ref);
    return same == check_ref ? 0 : 1;
}
