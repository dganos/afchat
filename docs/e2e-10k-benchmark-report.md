# Aristo 10K-Page E2E Benchmark Report (Interim — Through Arm D + Stage-1 S0)

> **Status:** Interim milestone report on `main` (commit `eae5c4d` + harness/report). Phase-2 `qwen3.8-27b` inference-engine speed shootout (`S1a-mtp`, `S1a-mtp-ng`, `S1b-q4ks`, `S1b-iq4xs`, `S2-vllm`) is staged on the preserved `300 GB` SSD of `aristo-linux-qwen4-bench` and awaiting `GPUS_ALL_REGIONS > 1` quota clearance.
> **Anti-Overfit Integrity:** All runs were graded with the unmodified locked deterministic grader [`scripts/bench/grade-results.mjs`](../scripts/bench/grade-results.mjs) (`sha256: d0fab3094488bae42d845fb27854a16b837ffbb37598fc7a0ecbb86257d2a83f`), audited at every iteration by `anti-overfit-gate`. Zero holdout questions, filenames, or per-item outputs appear in this report.

---

## 1. Executive Summary

Across a deterministic **100-document / 10,090-page Hebrew-first technical manual corpus** (`23.67 MiB`, `73,847` structural blocks) evaluated on **80 stratified questions** (`40` Dev + `40` Blind Holdout across 6 difficulty tiers):

- **Baseline (`01b8c9c`, `qwen3.8-27b`, lexical-only fallback):** Combined mean **`0.715`** (`56/80 = 70.0%` PASS; Dev `0.686`, Holdout `0.744`), `12` fatal context-overflow errors (`33K–35.5K > 32,768`), `274` tool truncations, and `P50` latency **`84.3s` (Dev) / `74.6s` (Holdout)**. The monolithic `JSON.stringify` embedding cache crashed with V8 `RangeError: Invalid string length` on `73,847` × `1024d` vectors.
- **Iteration 2 (`28c4fdc`, `qwen3.8-27b` + `bge-m3` binary Float32 cache):** Combined mean **`0.926`** (`+21.1 pp`; `73/80 = 91.25%` PASS; Dev **`0.895`**, Holdout **`0.957`**), **`0` errors**, **`0` crashes**, truncations cut **`98.5%`** (`274 → 4`), and `P50` latency cut **more than 2×** to **`38.5s` (Dev) / `35.7s` (Holdout)**.
- **Arm D (`28c4fdc`, `Qwen/Qwen4-35B-A3B` `qwen4-lite` + `DFlash2` + `bge-m3` CPU):** Combined mean **`0.927`** (`72/80 = 90.0%` PASS; Dev **`0.944`**, Holdout **`0.910`**; **`10/10` on Tier 6**), **`0` errors**, **`0` truncations**, running **`3.8–4.0×` faster `P50`** (`9.5s` Dev / `9.3s` Holdout) than `qwen3.8-27b` Iter 2.
- **Controlled A/B Embedding Verdict (`bb61b25`, `bge-m3` ON vs OFF):** **KEEP `bge-m3` ON** — `+6.3 pp` Holdout gain (`0.894 → 0.957`), `-25%` `P50` latency (`48.0s → 35.8s`), and `-0.82` avg steps.
- **Prefix-Cache Fix (`eae5c4d`, Stage-1 `S0` L4 control):** Preserving the `tools` array with `tool_choice: "none"` on forced-final turns cut forced-final TTFT **`7.6×`** on NVIDIA L4 (`1,191ms` with `cache_n=7,805` vs `9,040ms` with `cache_n=0`).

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

## 3. Full Certified Comparison Table (80 Questions: 40 Dev + 40 Holdout)

All runs executed sequentially against live `32K`-context servers on NVIDIA L4 (`23,034 MiB` VRAM), with `DOCS_PATH` pointing to the 100-doc corpus and graded identically with locked grader `d0fab309...`.

| Split | Run | Commit / Stack | Mean Score | PASS / PART / FAIL (%) | P50 / P95 / Mean Latency | Avg Steps / Err / Trunc |
|---|---|---|---:|---:|---:|---:|
| **Dev (40)** | Baseline v2 | `01b8c9c` (`qwen3.8-27b`, lexical-only) | 0.686 | 27 / 0 / 13 (67.5%) | 84,322 / 149,798 / 82,241 ms | 6.55 / 7 / 144 |
| **Dev (40)** | Iter 1 Arm A | `bb61b25` (`qwen3.8-27b`, no-embed) | 0.872 | 34 / 0 / 6 (85.0%) | 47,965 / 175,710 / 76,726 ms | 5.97 / 0 / 4 |
| **Dev (40)** | Iter 1 Arm B | `bb61b25` (`qwen3.8-27b` + `bge-m3`) | 0.869 | 34 / 0 / 6 (85.0%) | 36,119 / 168,467 / 60,685 ms | 5.15 / 0 / 1 |
| **Dev (40)** | Arm C | `bb61b25` (`gemma-4-E4B-it` + `bge-m3`) | 0.733 | 26 / 3 / 11 (65.0%) | **7,744 / 27,674 / 11,026 ms** | 4.40 / 0 / 24 |
| **Dev (40)** | **Iter 2** | `28c4fdc` (`qwen3.8-27b` + `bge-m3`) | **0.895** | **35 / 1 / 4 (87.5%)** | 38,491 / 157,292 / 59,000 ms | 5.22 / 0 / 3 |
| **Dev (40)** | **Arm D** | `28c4fdc` (`qwen4-lite` + `DFlash2` + `bge-m3`) | **0.944** | **37 / 0 / 3 (92.5%)** | **9,503 / 96,802 / 25,344 ms** | 5.47 / 0 / 0 |
| **Holdout (40)** | Baseline v2 | `01b8c9c` (`qwen3.8-27b`, lexical-only) | 0.744 | 29 / 0 / 11 (72.5%) | 74,630 / 318,299 / 85,862 ms | 6.55 / 5 / 130 |
| **Holdout (40)** | Iter 1 Arm A | `bb61b25` (`qwen3.8-27b`, no-embed) | 0.894 | 35 / 0 / 5 (87.5%) | 47,881 / 202,228 / 73,809 ms | 5.85 / 0 / 3 |
| **Holdout (40)** | Iter 1 Arm B | `bb61b25` (`qwen3.8-27b` + `bge-m3`) | **0.957** | **38 / 0 / 2 (95.0%)** | 35,796 / 199,340 / 64,054 ms | 5.03 / 0 / 2 |
| **Holdout (40)** | Arm C | `bb61b25` (`gemma-4-E4B-it` + `bge-m3`) | 0.746 | 27 / 3 / 10 (67.5%) | **7,090 / 28,922 / 10,196 ms** | 4.20 / 0 / 18 |
| **Holdout (40)** | **Iter 2** | `28c4fdc` (`qwen3.8-27b` + `bge-m3`) | **0.957** | **38 / 0 / 2 (95.0%)** | 35,677 / 198,960 / 62,851 ms | 5.05 / 0 / 1 |
| **Holdout (40)** | **Arm D** | `28c4fdc` (`qwen4-lite` + `DFlash2` + `bge-m3`) | 0.910 | 35 / 1 / 4 (87.5%) | **9,348 / 80,483 / 23,666 ms** | 5.45 / 0 / 0 |

### Per-Tier Breakdown: Iter 2 (`qwen3.8-27b`) vs Arm D (`qwen4-lite`)

| Tier | Description (Count) | Iter 2 Dev (P/Pa/F) | Arm D Dev (P/Pa/F) | Iter 2 Holdout (P/Pa/F) | Arm D Holdout (P/Pa/F) |
|---|---|---:|---:|---:|---:|
| **T1** | Direct lookup (6) | 1.000 (6/0/0) | 1.000 (6/0/0) | 1.000 (6/0/0) | 0.883 (5/0/1) |
| **T2** | Cross-language / abbr (7) | **0.900** (6/0/1) | 0.800 (5/0/2) | 0.757 (5/0/2) | 0.757 (5/0/2) |
| **T3** | Disambiguation (7) | 1.000 (7/0/0) | 1.000 (7/0/0) | **1.000** (7/0/0) | 0.950 (6/1/0) |
| **T4** | Deep TOC p.156+ (7) | 1.000 (7/0/0) | 1.000 (7/0/0) | **1.000** (7/0/0) | 0.900 (6/0/1) |
| **T5** | Multi-hop override (8) | **0.938** (7/1/0) | 0.894 (7/0/1) | **1.000** (8/0/0) | 0.981 (8/0/0) |
| **T6** | Unanswerable (5) | 0.400 (2/0/3) | **1.000** (5/0/0) | **1.000** (5/0/0) | **1.000** (5/0/0) |

---

## 4. Engineering Changes Delivered (`bb61b25`, `28c4fdc`, `eae5c4d`)

1. **Iteration 1 (`bb61b25`):**
   - [`api/retrieval.js`](../api/retrieval.js): Mtime/size-invalidated in-memory `docCache` (caching text, lines, mark-stripped `lowerLines`, title, headings); adaptive compact `corpusCatalog` (`filename — title`) fitting 100+ docs inside `8,000` chars plus `filter` and `offset`/`limit`; `readTextRange` with 1-based `start_line`/`end_line`; `grepCorpus` stripping accidental surrounding quotes, collecting up to `25` blocks/file *before* BM25+coverage ranking (then enforcing per-file diversity cap `3` on emit), scoped multi-term BM25 ranking, and scoped `## ` TOC cap raised to `200`; atomic L2-normalized `Float32Array` binary embedding cache (`.bin` + `.meta.json`) replacing the crashing monolithic JSON cache (`73,847` × `1024d` = `302,477,312 B` / `288.5 MiB`, instant reload) with `O(N·K)` `dotTopK` and lazy formatting.
   - [`api/chat.js`](../api/chat.js) & [`api/llama-launcher.js`](../api/llama-launcher.js): Conservative pre-flight token-budget context guard (`fitMessagesToContext`, `~1.65` chars/token heuristic, pruning older tool results cleanly to eliminate `exceed_context_size_error`); `ARISTO_DISABLE_EMBEDDINGS=1` A/B toggle; `semanticSupplement` headroom reservation; `unfollowedPointer` (`||=`) fix; request-scoped `question`.
   - [`packages/aristo-agent/package.json`](../packages/aristo-agent/package.json) & [`packages/aristo-agent/system_prompt.md`](../packages/aristo-agent/system_prompt.md): Schemas for `filter`/`offset`/`limit` and `start_line`/`end_line`, plus generic navigation, cross-reference/override chasing, and clean abstention rules.
2. **Iteration 2 (`28c4fdc`):**
   - Capped `semanticSupplement` at `SEM_MAX_CHARS = 2400` (`api/chat.js`), freeing `>= 5,480` chars for exact lexical table-row hits (fixing Arm B Tier-2 starvation: Dev T2 jumped `0.800 → 0.900`).
   - Added forced-final raw `<tool_call>` XML guard + plain-text retry + fallback markup strip (`0` XML leaks across 80 answers).
   - Added explicit `-np 1 --cache-ram 2048` (`api/llama-launcher.js`, bounding Windows commit RAM below 32 GB host limits) and live 2s `GET /ready` → `${LLAMA_BASE}/health` check (`0` crashes, `20,118 MiB` VRAM).
3. **Prefix-Cache Fix (`eae5c4d`):**
   - Kept `tools` identical and passed `tool_choice: "none"` on forced-final turns (instead of dropping `tools`, which mutated `<|im_start|>system` at token 0), added `ARISTO_ENGINE`/`ARISTO_CACHE_PROMPT`-gated `cache_prompt: true`, and preserved `cacheN`, `promptMs`, `predictedMs` in `streamOneLlamaTurn`.

---

## 5. Controlled A/B Embedding Verdict (`bge-m3` ON vs OFF)

Comparing `Iter 1 Arm B` (`bge-m3` ON) vs `Iter 1 Arm A` (`ARISTO_DISABLE_EMBEDDINGS=1`) on the exact same commit `bb61b25`:

- **Quality:** Tied on Dev (`0.869` vs `0.872`, both `34/40`), **decisively higher on Blind Holdout (`0.957` `38/40` vs `0.894` `35/40`, `+6.3 pp` mean / `+7.5 pp` pass rate)**.
- **Efficiency (80 Q paired):** `bge-m3` ON cut `P50` latency by **`25%`** (`35.8s` vs `47.9s`), reduced steps on `35/80` vs `10/80` (`-0.82` avg steps), and was faster on `47/80` questions.
- **Indexing & Footprint:** `73,847` blocks indexed in `390s` (`~189 blk/s` on L4 GPU) into a `288.5 MiB` `.bin` cache. Query-time serving runs cleanly on CPU (`-ngl 0 -t 4`, `0 MiB` VRAM) or GPU (`~584–950 MiB` VRAM).
- **Verdict:** **KEEP `bge-m3` ON** with the binary `Float32Array` cache and `SEM_MAX_CHARS = 2400`.

---

## 6. Model & Engine Trade-Off Summary (`gemma-4-E4B-it` vs `qwen3.8-27b` vs `qwen4-lite`)

| Candidate Stack | VRAM (L4 `23 GiB`) | Combined Mean (80 Q) | Combined PASS | P50 Latency (Dev / HO) | Key Strength / Limitation |
|---|---:|---:|---:|---:|---|
| **`gemma-4-E4B-it-Q4_K_M`** (`Arm C`, `llama.cpp`) | **4,264 MiB** | 0.740 | 53/80 (66.3%) | **7.7s / 7.1s** | 5× faster, tiny VRAM, strong T6/T3; collapses on T2 cross-lang (`0.414`/`0.271`). |
| **`qwen3.8-27b-Q4_K_M`** (`Iter 2`, `llama.cpp`, no MTP) | 20,118 MiB | 0.926 | **73/80 (91.3%)** | 38.5s / 35.7s | Highest Holdout (`0.957`, `100%` on T3/T4/T5/T6); slow `~15 tok/s` decode without MTP. |
| **`Qwen4-35B-A3B` `qwen4-lite`** (`Arm D`, `libq4gpu` + `DFlash2`) | 20,178 MiB | **0.927** | 72/80 (90.0%) | **9.5s / 9.3s** | Ties Iter-2 mean, `10/10` T6, `0` trunc, `~63 tok/s` decode (`3.8–4.0×` faster P50); Linux-only POSIX/CUDA engine (`20.15 GiB` `.q4t` host RAM). |

### Arm D (`qwen4-lite`) Semantic Audit Note (`#117`)

Private audit by `anti-overfit-gate` across all 80 Arm D outputs confirmed zero overfitting (`+9.2 pp` raw gap < 12 pp threshold) and identified **3 strict literal-unit false negatives** (e.g. `DEV-029` wrote `85 שניות` instead of `85 שנ'`, plus 2 Holdout items writing valid Hebrew unit synonyms) alongside 1 contrasted T3 `PARTIAL`. Only **4 true retrieval misses** occurred across all 80 questions, giving a semantically adjusted accuracy of **`75/80 (93.75%)`** (Dev `38/40 = 95.0%`, Holdout `37/40 = 92.5%`, Dev–Holdout gap **`+1.6 pp`**).

---

## 7. `qwen3.8-27b` Speed Optimization (In Progress — Awaiting GPU Quota)

### Diagnosed Bottlenecks (`#106`)
1. **Un-accelerated decode (`~14.5–15.1 tok/s` on L4) & missing inline MTP tensors:** Range inspection of `ggml-org/Qwen3.8-27B-GGUF` (`Qwen3.8-27B-Q4_K_M.gguf`, `19.40 GB`) confirmed **`n_tensors=755, has_blk64=False`** (MTP is in a separate `1.68 GB` file), whereas `Jackrong/Qwen3.8-27B-MTP-GGUF` (`16.81 GB`) and `unsloth/Qwen3.8-27B-GGUF` UD quants (`14.35–17.66 GB`) embed all 15 `blk.64.*` MTP tensors (`n_tensors=866`) directly inside one GGUF.
2. **Forced-final KV-cache bust (`tools: undefined`):** Fixed in **`eae5c4d`** via `tool_choice: "none"` with `tools` preserved.

### Stage-1 `S0` Control Result (10-Q Dev Slice, NVIDIA L4, `eae5c4d`)
Evaluated on `DEV-001,005,007,011,014,021,024,028,032,038` using [`scripts/bench/probe-speed.mjs`](../scripts/bench/probe-speed.mjs) (`Jackrong/Qwen3.8-27B-MTP-Q4_K_M.gguf`, **MTP OFF**, `-c 32768 -np 1 --cache-ram 4096 -fa on -ctk q8_0 -ctv q8_0`):
- **Accuracy:** Mean **`0.965`** (`9 PASS / 1 PARTIAL / 0 FAIL`), `0` errors, `0` truncations, `6.2` avg steps.
- **Speed & VRAM:** `16,828 MiB` VRAM, decode **`14.5–15.1 tok/s`**, prefill **`723–804 tok/s`**, E2E `P50 = 66,014 ms` / `Mean = 68,441 ms` / `Max = 169,907 ms`.
- **Prefix-Cache Fix Live Proof:** Direct turn 5a (`tool_choice: "none"`, `tools` kept) hit **`cache_n = 7,805`** with **`1,191 ms`** TTFT vs turn 5b (`tools` dropped) **`cache_n = 0`** with **`9,040 ms`** TTFT (**`7.6×` faster**).

### Queued Stage-1 Matrix (Staged on `aristo-linux-qwen4-bench` 300 GB SSD)
Blocked temporarily by `GPUS_ALL_REGIONS = 1/1` project quota (`#118`); all weights and runtimes remain preserved on disk for immediate execution once quota clears:
- **`S1a-mtp` / `S1a-mtp-ng`:** `llama.cpp b13727` + `Jackrong/Qwen3.8-27B-MTP-Q4_K_M.gguf` (`16.81 GB`) with `--spec-type draft-mtp` and `draft-mtp,ngram-mod`.
- **`S1b-q4ks` / `S1b-iq4xs`:** `unsloth/Qwen3.8-27B-GGUF` `UD-Q4_K_S` (`15.36 GB`) & `UD-IQ4_XS` (`14.35 GB`, both `n_tensors=866` w/ MTP).
- **`S2-vllm`:** `vLLM 0.36.0` + `OpenTensorLab/Qwen3.8-27B-W4A16-AutoRound-GPTQ` (`19.18 GB`, `--language-model-only --kv-cache-dtype fp8 --enable-prefix-caching --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2}' --tool-call-parser qwen3_xml`).
- **Excluded Engines:** `ExLlamaV3` (trailed `llama.cpp` MTP in 2026 benchmarks), `TensorRT-LLM NVFP4` (requires Blackwell `sm_100`/`sm_120`), and `jesdga95/basalt` (Blackwell `sm_120`/`sm_121` only — incompatible with `sm_86` RTX A5000 and `sm_89` L4).

---

## 8. Anti-Overfit Audit Trail & Reproducibility

- **Locked Grader:** `scripts/bench/grade-results.mjs` (`sha256: d0fab3094488bae42d845fb27854a16b837ffbb37598fc7a0ecbb86257d2a83f`).
- **Unit & Build Gates:** `node --test api/stall-bug.test.js api/loop-conformance.test.js api/learning.test.js api/scale-retrieval.test.js` (`27/27` pass, synthetic-only) and `npx next build` (pass).
- **Isolation & Sanitization:** `afchat_lab/` untouched; `engines/qwen4-lite/` verified `0` banned/domain terms (`386477a`); `bench-data/` gitignored.
- **Gate Verdicts:** `#51` (Baseline v2 certified), `#53` (Iter 1 diff approved), `#68` & `#81` (Iter 1 A/B generalization + keep `bge-m3` verdict), `#76` (`qwen4-lite` sanitization approved), `#91` & `#98` (Iter 2 diff & post-eval approved, `-0.4 pp` Dev–Holdout gap), `#94` (Arm C verified), `#110` (`eae5c4d` prefix-cache diff approved), `#117` (Arm D post-eval approved).
