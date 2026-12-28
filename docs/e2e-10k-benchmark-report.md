# Aristo 10K-Page E2E Benchmark Report (Final — Through `run-05` + Native Windows Verification)

> **Status:** Complete through `5de9975` on `main`. Both the certified 80-question 10K-page evaluation (`run-05`: **`0.949` combined mean / `0.965` Holdout / `0.932` Dev**, **`1.78–1.79×` faster P50** than Iter 2, **`3.74–3.91×` faster P50** than Baseline) and live native **Windows Server 2022 (32 GB RAM + L4)** verification of both `qwen3.8-27b` (`UD-Q4_K_S` + MTP3+`ngram-mod`) and `qwen4-lite` (`q4gpu.dll`) **PASSED** with all temporary cloud GPU VMs cleanly stopped/deleted.
> **Anti-Overfit Integrity:** All runs were graded identically with the unmodified locked deterministic grader [`scripts/bench/grade-results.mjs`](../scripts/bench/grade-results.mjs) (`sha256: d0fab3094488bae42d845fb27854a16b837ffbb37598fc7a0ecbb86257d2a83f`), audited at every iteration by `anti-overfit-gate`. Zero holdout questions, filenames, or per-item outputs appear in this report.

---

## 1. Executive Summary

Across a deterministic **100-document / 10,090-page Hebrew-first technical manual corpus** (`23.67 MiB`, `73,847` structural blocks) evaluated on **80 stratified questions** (`40` Dev + `40` Blind Holdout across 6 difficulty tiers):

- **Baseline v2 (`01b8c9c`, `qwen3.8-27b`, lexical-only fallback):** Combined mean **`0.715`** (`56/80 = 70.0%` PASS; Dev `0.686`, Holdout `0.744`), `12` fatal context-overflow errors (`33K–35.5K > 32,768`), `274` tool truncations, and `P50` latency **`84.3s` (Dev) / `74.6s` (Holdout)**. The monolithic `JSON.stringify` embedding cache crashed with V8 `RangeError: Invalid string length` on `73,847` × `1024d` vectors.
- **Iteration 2 (`28c4fdc`, `qwen3.8-27b` `Q4_K_M` no-MTP + `bge-m3` binary Float32 cache):** Combined mean **`0.926`** (`+21.1 pp`; `73/80 = 91.25%` PASS; Dev **`0.895`**, Holdout **`0.957`**), **`0` errors**, **`0` crashes**, truncations cut **`98.5%`** (`274 → 4`), and `P50` latency cut **>2×** to **`38.5s` (Dev) / `35.7s` (Holdout)**.
- **Arm D (`28c4fdc`, `Qwen/Qwen4-35B-A3B` `qwen4-lite` + `DFlash2` + `bge-m3` CPU):** Combined mean **`0.927`** (`72/80 = 90.0%` PASS; Dev **`0.944`**, Holdout **`0.910`**; **`10/10` on Tier 6**; semantically adjusted **`75/80 = 93.75%`**), **`0` errors**, **`0` truncations**, running **`3.8–4.0×` faster `P50`** (`9.5s` Dev / `9.3s` Holdout) than `qwen3.8-27b` Iter 2.
- **ALL-TIME RECORD — `run-05` (`5de9975` / `eae5c4d`, `llama.cpp b13727` + `unsloth/Qwen3.8-27B-UD-Q4_K_S.gguf` + `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 3` + `bge-m3`):**
  - Combined mean **`0.949`** (**`75/80 = 93.75%` PASS**, `0` PARTIAL, `5` FAIL, **`0` errors**) — Dev **`0.932` (`37/40 = 92.5%`)**, Blind Holdout **`0.965` (`38/40 = 95.0%`**, T1/T3/T4/T5/T6 all **`1.000`**).
  - **`1.78–1.79×` faster `P50`** than Iter 2 (`21.6s` Dev / `19.9s` Holdout) and **`3.74–3.91×` faster `P50`** than Baseline, using only **`16,036 MiB` VRAM** (`7.0 GiB` free headroom on 24 GB) and **100% native Windows** (`+2.5 pp` Dev–Holdout generalization gap, Gate `#135` PASS).
- **Controlled A/B Embedding Verdict (`bb61b25`, `bge-m3` ON vs OFF):** **KEEP `bge-m3` ON** — `+6.3 pp` Holdout gain (`0.894 → 0.957`), `-25%` `P50` latency (`47.9s → 35.8s`), and `-0.82` avg steps.

---

## 2. Corpus & Benchmark Design

- **Corpus Generator:** [`scripts/bench/generate-10k-corpus.py`](../scripts/bench/generate-10k-corpus.py) (`seed=20261226`).
- **Scale:** `100` UTF-8 Markdown files (`doc-001`..`doc-100`), **`10,090` pages**, **`23.67 MiB` (`24.82 MB`)**, **`2,913,288` words**, **`12,194` unique prose paragraphs** (0 duplicates, 0 lorem-ipsum), **`73,847` structural blocks**.
- **Length Stratification:** `25` short (`10–35p`), `50` medium (`60–140p`), `25` long (`160–350p`, deep pages `156+` indexed in `## תוכן עניינים`).
- **8 Domains:** Aviation platforms (`18`), avionics/radar/comm (`12`), mechanical/hydraulic maintenance (`13`), ground safety/hazmat/fire (`12`), aviation medicine/SAR (`11`), logistics/munitions (`12`), IT/air-gap cybersecurity (`11`), training/flight-test governance (`11`).
- **Split Isolation:** `60` Dev docs / `40` Blind Holdout docs; `40` Dev questions (`DEV-001..040`) and `40` Blind Holdout questions (`HO-001..040`) authored by `claude-opus-5-5-high` across 6 tiers:
  - **T1 (6 Q):** Direct lookup
  - **T2 (7 Q):** Cross-language / abbreviation mismatch
  - **T3 (7 Q):** Polysemous term & sibling-platform disambiguation
  - **T4 (7 Q):** Deep TOC navigation (`p.156–268` of `176–342p` manuals)
  - **T5 (8 Q):** Multi-hop inter-document & intra-document appendix overrides
  - **T6 (5 Q):** Unanswerable / absent topics (requires clean abstention without distractor leakage)

---

## 3. Complete Certified 80-Question Leaderboard (40 Dev + 40 Blind Holdout)

All runs executed sequentially against live `32K`-context servers on NVIDIA L4 (`23,034 MiB` VRAM), with `DOCS_PATH` pointing to the 100-doc corpus and graded identically with locked grader `d0fab309...`.

| Split | Run | Commit / Stack | Mean Score | PASS / PART / FAIL (%) | P50 / P95 / Mean Latency | Avg Steps / Err / Trunc |
|---|---|---|---:|---:|---:|---:|
| **Dev (40)** | Baseline v2 | `01b8c9c` (`qwen3.8-27b`, lexical-only) | 0.686 | 27 / 0 / 13 (67.5%) | 84,322 / 149,798 / 82,241 ms | 6.55 / 7 / 144 |
| **Dev (40)** | Iter 1 Arm A | `bb61b25` (`qwen3.8-27b`, no-embed) | 0.872 | 34 / 0 / 6 (85.0%) | 47,965 / 175,710 / 76,726 ms | 5.97 / 0 / 4 |
| **Dev (40)** | Iter 1 Arm B | `bb61b25` (`qwen3.8-27b` + `bge-m3`) | 0.869 | 34 / 0 / 6 (85.0%) | 36,119 / 168,467 / 60,685 ms | 5.15 / 0 / 1 |
| **Dev (40)** | Arm C | `bb61b25` (`gemma-4-E4B-it` + `bge-m3`) | 0.733 | 26 / 3 / 11 (65.0%) | **7,744 / 27,674 / 11,026 ms** | 4.40 / 0 / 24 |
| **Dev (40)** | Iter 2 | `28c4fdc` (`qwen3.8-27b` + `bge-m3`) | 0.895 | 35 / 1 / 4 (87.5%) | 38,491 / 157,292 / 59,000 ms | 5.22 / 0 / 3 |
| **Dev (40)** | Arm D | `28c4fdc` (`qwen4-lite` + `DFlash2` + `bge-m3`) | **0.944** | **37 / 0 / 3 (92.5%)** | **9,503 / 96,802 / 25,344 ms** | 5.47 / 0 / 0 |
| **Dev (40)** | **`run-05` (Record)** | `eae5c4d` (`UD-Q4_K_S` + MTP3+ng + `bge-m3`) | **0.932** | **37 / 0 / 3 (92.5%)** | **21,579 / 121,955 / 43,945 ms** | 5.53 / 0 / 4 |
| **Holdout (40)** | Baseline v2 | `01b8c9c` (`qwen3.8-27b`, lexical-only) | 0.744 | 29 / 0 / 11 (72.5%) | 74,630 / 318,299 / 85,862 ms | 6.55 / 5 / 130 |
| **Holdout (40)** | Iter 1 Arm A | `bb61b25` (`qwen3.8-27b`, no-embed) | 0.894 | 35 / 0 / 5 (87.5%) | 47,881 / 202,228 / 73,809 ms | 5.85 / 0 / 3 |
| **Holdout (40)** | Iter 1 Arm B | `bb61b25` (`qwen3.8-27b` + `bge-m3`) | 0.957 | 38 / 0 / 2 (95.0%) | 35,796 / 199,340 / 64,054 ms | 5.03 / 0 / 2 |
| **Holdout (40)** | Arm C | `bb61b25` (`gemma-4-E4B-it` + `bge-m3`) | 0.746 | 27 / 3 / 10 (67.5%) | **7,090 / 28,922 / 10,196 ms** | 4.20 / 0 / 18 |
| **Holdout (40)** | Iter 2 | `28c4fdc` (`qwen3.8-27b` + `bge-m3`) | 0.957 | 38 / 0 / 2 (95.0%) | 35,677 / 198,960 / 62,851 ms | 5.05 / 0 / 1 |
| **Holdout (40)** | Arm D | `28c4fdc` (`qwen4-lite` + `DFlash2` + `bge-m3`) | 0.910 | 35 / 1 / 4 (87.5%) | **9,348 / 80,483 / 23,666 ms** | 5.45 / 0 / 0 |
| **Holdout (40)** | **`run-05` (Record)** | `eae5c4d` (`UD-Q4_K_S` + MTP3+ng + `bge-m3`) | **0.965** | **38 / 0 / 2 (95.0%)** | **19,949 / 168,211 / 40,177 ms** | 5.30 / 0 / 2 |

### Per-Tier Breakdown: `run-05` (`UD-Q4_K_S` + MTP3+ng) vs Iter 2 (`28c4fdc`) & Arm D (`qwen4-lite`)

| Tier | Description (Count) | Iter 2 Dev | Arm D Dev | **`run-05` Dev** | Iter 2 Holdout | Arm D Holdout | **`run-05` Holdout** |
|---|---|---:|---:|---:|---:|---:|---:|
| **T1** | Direct lookup (6) | 1.000 (6/0/0) | 1.000 (6/0/0) | **1.000** (6/0/0) | 1.000 (6/0/0) | 0.883 (5/0/1) | **1.000** (6/0/0) |
| **T2** | Cross-language / abbr (7) | 0.900 (6/0/1) | 0.800 (5/0/2) | **0.900** (6/0/1) | 0.757 (5/0/2) | 0.757 (5/0/2) | **0.800** (5/0/2) |
| **T3** | Disambiguation (7) | 1.000 (7/0/0) | 1.000 (7/0/0) | **1.000** (7/0/0) | 1.000 (7/0/0) | 0.950 (6/1/0) | **1.000** (7/0/0) |
| **T4** | Deep TOC p.156+ (7) | 1.000 (7/0/0) | 1.000 (7/0/0) | 0.857 (6/0/1) | 1.000 (7/0/0) | 0.900 (6/0/1) | **1.000** (7/0/0) |
| **T5** | Multi-hop override (8) | 0.938 (7/1/0) | 0.894 (7/0/1) | **1.000** (8/0/0) | 1.000 (8/0/0) | 0.981 (8/0/0) | **1.000** (8/0/0) |
| **T6** | Unanswerable (5) | 0.400 (2/0/3) | **1.000** (5/0/0) | 0.800 (4/0/1) | 1.000 (5/0/0) | 1.000 (5/0/0) | **1.000** (5/0/0) |

- **Speedup (`run-05` vs Iter 2 `28c4fdc` / vs Baseline v2 `01b8c9c`):**
  - Dev `P50`: **`1.78×`** vs Iter 2 (`38.5s → 21.6s`) / **`3.91×`** vs Base (`84.3s → 21.6s`); Mean: **`1.34×`** vs Iter 2 / **`1.87×`** vs Base; `P95`: **`1.29×`** vs Iter 2.
  - Holdout `P50`: **`1.79×`** vs Iter 2 (`35.7s → 19.9s`) / **`3.74×`** vs Base (`74.6s → 19.9s`); Mean: **`1.56×`** vs Iter 2 / **`2.14×`** vs Base; `P95`: **`1.18×`** vs Iter 2.

---

## 4. Engineering Changes Delivered (`bb61b25`, `28c4fdc`, `eae5c4d`, `5df39f6`, `5de9975`)

1. **Iteration 1 (`bb61b25`):**
   - [`api/retrieval.js`](../api/retrieval.js): Mtime/size-invalidated `docCache`; adaptive compact `corpusCatalog` fitting 100+ docs inside `8,000` chars + `filter`/`offset`/`limit`; `readTextRange` with 1-based `start_line`/`end_line`; `grepCorpus` quote stripping, collecting up to `25` blocks/file *before* BM25+coverage ranking, scoped multi-term BM25 ranking, scoped `## ` TOC cap `200`; atomic L2-normalized `Float32Array` binary cache (`.bin` + `.meta.json`, `302,477,312 B` / `288.5 MiB` for `73,847` × `1024d` vectors) + `O(N·K)` `dotTopK`.
   - [`api/chat.js`](../api/chat.js) & [`api/llama-launcher.js`](../api/llama-launcher.js): Pre-flight `fitMessagesToContext` token guard (`~1.65` chars/token heuristic, eliminating `exceed_context_size_error`); `ARISTO_DISABLE_EMBEDDINGS=1` toggle; `semanticSupplement` headroom reservation; `unfollowedPointer` `||=` fix; request-scoped `question`.
   - [`packages/aristo-agent/package.json`](../packages/aristo-agent/package.json) & [`packages/aristo-agent/system_prompt.md`](../packages/aristo-agent/system_prompt.md): Tool schema updates and generic navigation, cross-reference/override, and abstention guidance.
2. **Iteration 2 (`28c4fdc`):**
   - Capped `semanticSupplement` at `SEM_MAX_CHARS = 2400` (`>= 5,480` chars lexical headroom); added forced-final `<tool_call>` XML guard + plain-text retry (`0` XML leaks across 80 answers); added `-np 1 --cache-ram 2048` and live 2s `GET /ready` → `${LLAMA_BASE}/health` check.
3. **Prefix-Cache Fix (`eae5c4d`):**
   - Preserved `tools` identically and passed `tool_choice: "none"` on forced-final turns (preventing `<|im_start|>system` KV-cache invalidation), added `ARISTO_ENGINE`/`ARISTO_CACHE_PROMPT`-gated `cache_prompt: true`, and preserved `cacheN`, `promptMs`, `predictedMs` in `streamOneLlamaTurn`.
4. **Native Windows `qwen4-lite` Port (`386477a`, `5df39f6`):**
   - [`engines/qwen4-lite/`](../engines/qwen4-lite/): Sanitized `Qwen/Qwen4-35B-A3B` engine (`0` banned terms), Win32 `HANDLE`/`OVERLAPPED` `ReadFile` + `MapViewOfFile` + `GlobalMemoryStatusEx` defaulting `mmap_tables_enabled() = false` (`~0` Host RAM on 32 GB hosts), `Q4_BUILD_DLL` exports, and multi-arch `build-win.ps1` (`sm_86` + `sm_89` + `compute_86`).
5. **Winning Default Integration (`5de9975`):**
   - Updated `packages/aristo-agent/package.json`, `scripts/setup-win-a5000-test-env.ps1`, and `scripts/package-for-halbana.py` to `unsloth/Qwen3.8-27B-UD-Q4_K_S.gguf` (`15.36 GB`) + `llama.cpp b13727`; added `buildChatServerArgs` (`--cache-ram 4096`, `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 24`, `ARISTO_DISABLE_MTP` / `ARISTO_ENGINE=qwen4-lite`) in `api/llama-launcher.js` and opt-in [`scripts/start-qwen4-lite-win.ps1`](../scripts/start-qwen4-lite-win.ps1).

---

## 5. Controlled A/B Embedding Verdict (`bge-m3` ON vs OFF)

Comparing `Iter 1 Arm B` (`bge-m3` ON) vs `Iter 1 Arm A` (`ARISTO_DISABLE_EMBEDDINGS=1`) on the exact same commit `bb61b25`:

- **Quality:** Tied on Dev (`0.869` vs `0.872`, both `34/40`), **decisively higher on Blind Holdout (`0.957` `38/40` vs `0.894` `35/40`, `+6.3 pp` mean / `+7.5 pp` pass rate)**.
- **Efficiency (80 Q paired):** `bge-m3` ON cut `P50` latency **`25%`** (`35.8s` vs `47.9s`), reduced steps on `35/80` vs `10/80` (`-0.82` avg steps), and was faster on `47/80` questions.
- **Verdict:** **KEEP `bge-m3` ON** with the binary `Float32Array` cache and `SEM_MAX_CHARS = 2400`.

---

## 6. Stage-1 `qwen3.8-27b` Engine Speed Shootout (`aristo-linux-qwen4-bench`, L4 `23,034 MiB`)

Evaluated using [`scripts/bench/probe-speed.mjs`](../scripts/bench/probe-speed.mjs) on `eae5c4d` (4-turn + forced-final 5a/5b direct microbenchmark and 10-Q stratified Dev slice `DEV-001,005,007,011,014,021,024,028,032,038` graded with locked grader `d0fab309...`; CPU `bge-m3` `:11436`):

| Arm | Model / Engine / Key Flags | VRAM (MiB) | Decode `tok/s` | MTP Acc | 5a vs 5b TTFT | 10-Q Score (P/Pt/F) | P50 / Mean / P95 (ms) | Steps / Err / Trunc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`S0`** | `Jackrong Q4_K_M`, `llama.cpp b13727`, **NO MTP** | 16,828 | 14.5–15.1 | — | **1.19s** vs 9.04s | 0.965 (9/1/0) | 66,014 / 68,441 / 169,907 | 6.2 / 0 / 0 |
| **`S1a-mtp`** | `Jackrong Q4_K_M`, `draft-mtp`, `n-max 2` | 17,254 | 31.5–34.4 | 97.8–100% | **1.25s** vs 9.53s | 0.965 (9/1/0) | 42,405 / 47,488 / 135,049 | 6.2 / 0 / 0 |
| **`S1a-mtp-ng`** | `Jackrong Q4_K_M`, `draft-mtp,ngram-mod`, `n-max 2` | 17,254 | 31.5–43.0 | 48.3–100% | **1.25s** vs 9.58s | 0.965 (9/1/0) | 39,534 / 45,194 / 127,130 | 6.1 / 0 / 0 |
| **`S1a-mtp3-direct`** | `Jackrong Q4_K_M`, `draft-mtp`, `n-max 3` *(direct)* | ~17,254 | 38.2–40.2 | 90.7–100% | **1.26s** vs 9.60s | *(direct)* | — | — |
| **`S1a-mtp3-q4kv`** | `Jackrong Q4_K_M`, `draft-mtp`, `n-max 3 -ctk/-ctv q4_0` | ~17,254 | 38.5–40.2 | 92.6–100% | **1.26s** vs 9.47s | *(direct)* | *(no speedup vs q8_0)* | — |
| **`S1b-q4ks`** | `unsloth UD-Q4_K_S`, `draft-mtp,ngram-mod`, `n-max 2` | **16,032** | 33.5–44.8 | 48.3–100% | **1.22s** vs 9.23s | **1.000** (10/0/0) | 38,202 / 45,746 / 114,508 | **5.8** / 0 / 1 |
| **`S1b-iq4xs`** | `unsloth UD-IQ4_XS`, `draft-mtp,ngram-mod`, `n-max 2` | **15,074** | 34.5–46.5 | 48.3–100% | **1.19s** vs 9.07s | 0.930 (9/0/1) | 58,681 / 57,153 / 114,573 | 6.5 / 0 / 1 |
| **`S1b-q4ks-mtp3`** | `unsloth UD-Q4_K_S`, `draft-mtp`, **`n-max 3`** | **16,036** | **40.4–42.7** | 90.9–100% | **1.22s** vs 9.25s | 0.900 (9/0/1) | **32,170 / 40,222 / 97,988** | **5.8** / 0 / 1 |
| **`S1b-q4ks-mtp3-ng`** | `unsloth UD-Q4_K_S`, `draft-mtp,ngram-mod`, **`n-max 3`** *(direct)* | **16,036** | **40.3–49.2** | 52.3–100% | **1.22s** vs 9.26s | *(direct)* | — | — |
| **`S2-vllm` (`mtp`)** | `vllm 0.36.0` + `OpenTensorLab W4A16` + `qwen3_5_mtp` | **OOM** | — | — | — | — | *`2.54 GB` fp16 draft > `1.94 GB` free* | — |
| **`S2-vllm-nomtp`** | `vllm 0.36.0` + `OpenTensorLab W4A16`, FP8 KV, NO MTP | 21,040 | 15.6–22.9 | — | **0.52s** vs 8.48s | *(timeout @2Q)* | *`DEV-005` `68.4s` vs `39.5s` `S1a-mtp-ng`* | — |

- **Prefix-cache verification (`eae5c4d`):** Turn 5a (`tool_choice: "none"`, `tools` kept) cut forced-final TTFT **`7.6×`** on `llama.cpp` (`1.19s` `cache_n=7,805` vs `9.04s` `cache_n=0`) and **`16.2×`** on `vLLM` (`0.52s` vs `8.48s`).
- **Excluded Engines:** `ExLlamaV3` (trailed `llama.cpp` MTP in 2026 benchmarks), `TensorRT-LLM NVFP4` (Blackwell `sm_100`/`sm_120` only), and `jesdga95/basalt` (Blackwell `sm_120`/`sm_121` only — incompatible with `sm_86` RTX A5000 and `sm_89` L4).

---

## 7. Live Native Windows Server 2022 Verification (`32 GB RAM` + `L4`)

Verified end-to-end on `aristo-win-gpu-test` (Windows Server 2022, 32 GB RAM, 1× NVIDIA L4 `23,034 MiB`) against `5de9975`:

### Test #1 — Real `node start-server.js` (`qwen3.8-27b` `UD-Q4_K_S` + MTP3 + `ngram-mod`, Zero Overrides)
- **Spawned Flags Verified:** `Qwen3.8-27B-UD-Q4_K_S.gguf --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 24 -c 32768 -np 1 --cache-ram 4096 --jinja -fa on -ctk q8_0 -ctv q8_0 -ngl 99` (`llama.cpp b13727` CUDA 12.4 + GPU `bge-m3` `.embed_cache` `73,847` blocks `fresh`).
- **10-Q Dev Probe (`bench-data/runs/win-verify-qwen38-mtp3/`, locked grader `d0fab309...`):** **`1.000` (`10/10 = 100%` PASS, `0` PARTIAL, `0` FAIL, `0` errors, `1` truncation)**, `P50 = 36.5s / Mean = 60.2s / P95 = 191.6s` (tail `DEV-032`/`038` ran cold after SSH cap; direct probe **`35.2–46.6 tok/s`**, `5a` TTFT `1.18s` vs `5b` `8.86s` = **`7.5×`**, peak **`78.65 tok/s`** decode @ 19.2K ctx with **`94.6%` acceptance**).
- **Windows VRAM & 32 GB Host RAM:** **`16,604–16,636 MiB / 23,034 MiB`** (`6.25 GiB` free with GPU `bge-m3` co-resident); post-10Q **`FreePhys 9,623 MiB / FreeCommit 6,056 MiB / 33,788 MiB`** (zero crashes).

### Test #2 — `engines/qwen4-lite/board/build-win.ps1` (MSVC 2022 + CUDA 12.4.1)
- **Compilation:** Compiled all `7 PIC_CU + 13 PIC_CPP + 8 PIC_CORE` objects (`sm_86` RTX A5000 + `sm_89` L4 + `compute_86` PTX) and linked **`q4gpu.dll`** (**`10,521,600` bytes / `10.0 MiB`**) with **0 errors on first try**.
- **Native Win32 C++/CUDA Harness (`test_win_port.exe`):** **`PASS`** — verified all 34 C-API exports, Win32 `HANDLE`/`OVERLAPPED` `ReadFile` + `MapViewOfFile` + CRC-32, `host_mem_available_bytes = 28.12 GiB`, and `cudaGetDeviceCount = 1`.
- **Windows Python `3.12.8`:** `test_parser_tools.py` **`3/3 OK`** *(note: `pip install fastapi uvicorn tiktoken` is required on the target Windows machine when serving `qwen4-lite`)*.

---

## 8. Dedicated HP Z4 G4 Windows Workstation Profile (`RTX A5000 24 GB` / `768 GB/s` / `32 GB RAM`)

| Candidate Stack | Dev / Holdout Mean (PASS) | Tier-6 Clean Abstention | L4 Measured Decode (`300 GB/s`) | Projected RTX A5000 (`768 GB/s`) | VRAM (w/ `bge-m3`) | Host RAM (32 GB Fit) | `halbana` Batches (`<=10 GB`) | Operational Notes |
|---|---|---:|---:|---:|---:|---|---|---|
| **Baseline v2** (`qwen3.8 Q4_K_M`, `01b8c9c`) | 0.686 / 0.744 (56/80) | 6/10 (2/5 Dev, 4/5 HO) | ~15 tok/s (`75–84s` P50) | ~32–38 tok/s | ~20.6 GiB | Tight (ctx-overflows) | 3 | Superseded. |
| **Iter 2** (`qwen3.8 Q4_K_M`, no MTP, `28c4fdc`) | 0.895 / 0.957 (73/80) | 7/10 (2/5 Dev, 5/5 HO) | ~15 tok/s (`36–38s` P50) | ~32–38 tok/s (`~16–20s` P50) | 20.1 GiB | Needs `--cache-ram 2048` | 3 | Superseded by `UD-Q4_K_S` + MTP3. |
| **`qwen3.8-27b` Accelerated** (`UD-Q4_K_S` + MTP3+ng, **Recommended Default**) | **0.932 / 0.965 (75/80 = 93.8%)** | 9/10 (4/5 Dev, 5/5 HO) | **40.3–49.2 tok/s** (`19.9–21.6s` P50, peak 78.7) | **~85–110+ tok/s (`~9–12s` P50)** | **16.6 GiB** (`~7.4 GiB` free on A5000) | Comfortable (`--cache-ram 4096`) | **2** (`16.0 GB`) | 100% native Windows; zero extra Python deps; fallback `ARISTO_LLAMA_CACHE_RAM=2048` / `ARISTO_DISABLE_MTP=1` for 19+ GB / non-MTP models. |
| **`qwen4-lite` (`q4gpu.dll` + `DFlash2`, Opt-In Turbo)** | 0.944 / 0.910 (72/80; **adj 75/80 = 93.8%**) | **10/10 (5/5 Dev, 5/5 HO)** | **~63 tok/s (`9.3–9.5s` P50)** | **~120–150 tok/s (`~4–6s` P50)** | 20.2 GiB (`bge-m3` CPU) | `Q4_MMAP_TABLES=0` (`ReadFile`, ~0 RAM, `--snapshot-mem 1024`) | 5 (`38.5 GiB`) | Launch via `scripts/start-qwen4-lite-win.ps1` + `ARISTO_ENGINE=qwen4-lite` (requires `pip install fastapi uvicorn tiktoken`). |
| **`gemma-4-E4B-it`** (`Arm C`) | 0.733 / 0.746 (53/80) | 6/10 (3/5 Dev, 3/5 HO) | ~60–75 tok/s (`7.1–7.7s` P50) | ~120+ tok/s (`~3–4s` P50) | **4.26 GiB** | Minimal | 1 (`5.6 GB`) | Fast/lightweight fallback; weak on T2 cross-language (`0.414`/`0.271`). |

---

## 9. Anti-Overfit Audit Trail & Cloud Cleanup

- **Locked Grader:** `scripts/bench/grade-results.mjs` (`sha256: d0fab3094488bae42d845fb27854a16b837ffbb37598fc7a0ecbb86257d2a83f`, unmodified throughout).
- **Unit & Build Gates:** `node --test api/stall-bug.test.js api/loop-conformance.test.js api/learning.test.js api/scale-retrieval.test.js` (`27/27` pass, synthetic-only) and `npx next build` (exit `0`).
- **Isolation & Sanitization:** `afchat_lab/` untouched; `engines/qwen4-lite/` verified `0` banned/domain terms across all commits (`386477a`, `5df39f6`); `engines/qwen4-lite/board` Linux `libq4gpu.so` regression build passed (`0` warnings/errors, `#137`); `bench-data/` gitignored.
- **Gate Verdicts:** `#51` (Baseline v2), `#53`/`#68`/`#81` (Iter 1 A/B + keep `bge-m3`), `#76`/`#124` (`qwen4-lite` sanitization & Win32 port), `#91`/`#98` (Iter 2), `#94` (Arm C), `#110` (`eae5c4d`), `#117` (Arm D, `75/80` semantically adjusted), `#133`/`#140` (winning default config), `#135` (`run-05` certified record, `+2.5 pp` Dev–Holdout gap).
- **Cloud Hygiene (`#146`):** `aristo-linux-qwen4-bench` deleted; `aristo-win-gpu-test` stopped (`TERMINATED`) with `C:\ProgramData\Aristo\disable-auto-shutdown` removed and `AristoAutoShutdownIdle=Ready`; `0` active GPU VMs running.
