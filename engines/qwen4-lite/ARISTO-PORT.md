# Aristo Integration & Adaptation Plan: `qwen4-lite` (Qwen4-35B-A3B on <= 24 GiB VRAM)

This document details how `engines/qwen4-lite/` works, how it maps onto Aristo's OpenAI-compatible runtime (`api/chat.js` + `packages/aristo-agent/`), exact VRAM/RAM/disk budgets alongside `bge-m3` on a 24 GB NVIDIA L4 (`23,034 MiB`) / RTX A5000 (`24,564 MiB`), Windows Server 2022 blockers, and the execution plan for **Arm D**.

---

## 1. Engine Architecture & Model Quantization Summary

`qwen4-lite` is a purpose-built CUDA/C++17 + Python FastAPI inference engine for **`Qwen/Qwen4-35B-A3B`** (40-layer hybrid MoE: 30 Gated DeltaNet layers + 10 Sparse Attention layers + 256 routed experts top-8 + shared expert + PLE/n-gram row tables, vocab `248,320`).

### Weight & Table Layout (`.q4w` + `.q4t` + `.q4df`)

| Artifact | Format / Precision | Size (Bytes / GiB) | Residency | Purpose |
|---|---|---|---|---|
| `tiles-v1-lite-20g.q4w` | Mixed `i4t` (4.125 bpw) + `i8t` (8.125 bpw) + `f16` + `f32` | `19,273,261,056` B (`18,380.4 MiB` / `17.95 GiB`) | GPU VRAM (contiguous 256B-aligned `cudaMalloc` pool) | 38 layers `i4t` experts (`gptq-awq` scaled) + `K=2` KL-ranked `i8t` `experts.down_proj` layers `[14, 2]` (paired with unscaled `i4t` `gate_up_proj`); all DeltaNet/Attn projections, HC, shared expert, LM head in `i8t`. |
| `tiles-v1.q4t` | `i8row` (int8 + fp32 scale per row) | `21,630,033,920` B (`20,628.0 MiB` / `20.15 GiB`) | **0 B VRAM** — Host NVMe `pread` or Host-RAM `mmap` (`Q4_MMAP_TABLES=1`) | Token embedding table + per-layer PLE/n-gram lookup tables (`4,164` B read per token). |
| `dflash2-i4-lm4.q4df` (optional) | `i4t` (`RadixArk/Qwen4-35B-A3B-Dflash2`) | `400,576,512` B (`382.0 MiB`) | GPU VRAM (`~401.6 MiB` runtime) | Speculative draft model (`--draft dflash2_both`). Can be omitted (`--draft lookup` uses `0 MiB` VRAM). |

### Key Runtime Kernels & `sm_89` (NVIDIA L4) Compatibility

- **Supported GPU architectures:** `sm_80+`, `sm_87`, **`sm_89` (L4 Ada Lovelace)**, `sm_90` (Hopper).
- `gpu/q4g_rt.h` and `gpu/q4g_fread.h` already handle `sm_89`'s `99 KB` per-block opt-in shared memory limit (`q4g_dyn_shared_max()` clamps dynamic staging to `88 KB` on `sm_89`).
- On `sm_89`, `q4g_mma_s4_k64` executes native `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`, `q4g_mma_s8_k32` executes native `m16n8k32.s8`, and `q4g_fread` / `q4g_dread` / `q4g_attn_fused8` execute native `HMMA.16816.F32`.
- **`q4g_attn_fused8_kernel` (Form 8) SMEM on L4:** `42,560` B static + `32,768` B dynamic = `75,328` B (`73.6 KiB`) <= `99 KiB` on `sm_89`.

---

## 2. Context Length (`16K` vs `32K`) & Tool Calling Compatibility with Aristo

### A. Context Length (`32,768` vs `16,384`)

Aristo's `packages/aristo-agent/package.json` configures `context_length: 32768`, and `api/chat.js` budgets prompt pruning (`fitMessagesToContext`) around `ctxLength = 32768` (leaving room for `num_predict = 2048` + `1024` buffer).

| Setting | KV / SeqState VRAM (`ATTN_F16`) | Attention Path Used | Implication for Aristo |
|---|---|---|---|
| `--ctx 16384` | `395.9 MiB` (`65.9 MiB` DeltaNet + `330.0 MiB` Sparse Attn at `21,120 B/tok`) | **Form 8** (`q4g_attn_fused8_kernel`, bit-exact tensor-core fused attention) | Highest prefill throughput; requires passing `ARISTO_CONTEXT_LENGTH=16384` (or setting `context_length: 16384`) for Arm D so `fitMessagesToContext` prunes before 16K. |
| `--ctx 32768` | `725.9 MiB` (`+330.0 MiB` vs 16K) | **Automatic fallback to Form 0** (`q4g_attn_attend_kernel`) | `ATTN_DENSE_MAX_TOKENS = 16384` and `ATTN_FUSED_GROUPS = 4096` in `gpu/q4g_attn_dense.cuh` disable Form 8/Form 4 above 16K (`gpu/q4g_host.cu:629-636`). `q4g_attn_scores_tiled_kernel` and `q4g_attn_select_kernel` (`ATTN_SELECT_KEYS = 8192 = 32768/4`) **do** support 32K natively, so `--ctx 32768` runs cleanly, just with Form 0 attend during long prefill. *(Optional future patch: bumping `ATTN_FUSED_GROUPS = 8192` adds only `4 KB` static SMEM to `q4g_attn_fused8_kernel`, bringing total SMEM to `79,424 B <= 88 KiB` on L4.)* |

### B. OpenAI `/v1/chat/completions` & Aristo Tool Calling

`engines/qwen4-lite/server/` is API-compatible with `api/chat.js` out of the box:

1. **Health & Readiness (`GET /health`):** Returns `503 {"error": ...}` while loading and `200 {"status": "ok"}` once ready (`api/chat.js:1308` polls `${LLAMA_BASE}/health`).
2. **Chat Completions (`POST /v1/chat/completions`):** Supports both `stream: false` (used by `warmUpModel` and router) and `stream: true` SSE with `stream_options: { include_usage: true }`, `timings`, `delta.reasoning_content`, `delta.content`, and streamed `delta.tool_calls` (`index`, `id`, `type: "function"`, `function: { name, arguments }`).
3. **Thinking Toggle (`chat_template_kwargs`):** `api/chat.js:84-88` sends `{ chat_template_kwargs: { enable_thinking: false } }` when `AGENT.runtime.enable_thinking === false`, which `server/params.py:200-206` and `server/chatformat.py` natively support (prefilling `<think></think>`).
4. **Qwen4 Chat Template & Tool Parser (`encoding_qwen4.py` + `server/parser.py`):**
   - `server/chatformat.py` loads `Qwen/Qwen4-35B-A3B`'s official `encoding_qwen4.py` (`--encoder`) and renders OpenAI `tools` (`list_directory`, `search_content`, `read_text_file`), `assistant` messages with `content: null` + `tool_calls`, and `tool` result messages.
   - `server/parser.py` parses `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>` into OpenAI `tool_calls`.
   - **Multi-type `anyOf([string, array])` support (fixed):** `packages/aristo-agent/package.json:138` defines `search_content.parameters.properties.pattern` as `{"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}`. `server/parser.py` (`_schema_types` + `decode_value`) decodes JSON arrays (`'["a", "b"]'`) to `list` while keeping single/numeric strings (`'a'`, `'123'`) as `str` (verified in `server/test_parser_tools.py`).
5. **No domain prompts:** `engines/qwen4-lite/server/` contains zero hardcoded system prompts; it renders strictly whatever `messages` and `tools` Aristo sends.

---

## 3. Exact VRAM & Host RAM Budget on L4 (`23,034 MiB`) / RTX A5000 (`24,564 MiB`)

### GPU VRAM Breakdown (`tiles-v1-lite-20g.q4w`, `K=2`, `ATTN_F16`)

| Component | `ctx=16384` (no DFlash2) | `ctx=16384` (+ DFlash2) | `ctx=32768` (no DFlash2) | `ctx=32768` (+ DFlash2) |
|---|---:|---:|---:|---:|
| Base `W4` matrices + `K=2` `i8t` `down_proj` + norms/PLE | `18,405 MiB` | `18,405 MiB` | `18,405 MiB` | `18,405 MiB` |
| `SeqState` (DeltaNet `65.9` + Attn KV `330`/`660` MiB) | `396 MiB` | `396 MiB` | `726 MiB` | `726 MiB` |
| `Step` + `AuxTap` scratch | `~185 MiB` | `~220 MiB` | `~185 MiB` | `~220 MiB` |
| `WideStep` arena (`wb=256` auto-downsized) | `~65 MiB` | `~65 MiB` | `~75 MiB` | `~75 MiB` |
| `DFlash2` draft model (`dflash2-i4-lm4.q4df`) | `0 MiB` | `402 MiB` | `0 MiB` | `402 MiB` |
| CUDA driver / context / graph overhead | `~450 MiB` | `~450 MiB` | `~450 MiB` | `~450 MiB` |
| **Total `qwen4-lite` VRAM** | **`~19,501 MiB`** | **`~19,938 MiB`** | **`~19,841 MiB`** | **`~20,278 MiB`** |
| **+ `bge-m3` on CPU (`ARISTO_EMBED_GPU_LAYERS=0`)** | **`+0 MiB`** | **`+0 MiB`** | **`+0 MiB`** | **`+0 MiB`** |
| **Remaining on L4 (`23,034 MiB`)** | **`~3,533 MiB`** | **`~3,096 MiB`** | **`~3,193 MiB`** | **`~2,756 MiB`** |
| **+ `bge-m3` on GPU (`ARISTO_EMBED_GPU_LAYERS=99`, `~950 MiB`)** | **`~20,451 MiB`** | **`~20,888 MiB`** | **`~20,791 MiB`** | **`~21,228 MiB`** |
| **Remaining on L4 (`23,034 MiB`) w/ GPU `bge-m3`** | **`~2,583 MiB`** | **`~2,146 MiB`** | **`~2,243 MiB`** | **`~1,806 MiB`** |
| **Remaining on RTX A5000 (`24,564 MiB`) w/ GPU `bge-m3`** | **`~4,113 MiB`** | **`~3,676 MiB`** | **`~3,773 MiB`** | **`~3,336 MiB`** |

**Recommendation for `bge-m3` on L4 (23,034 MiB):**
- Both CPU and GPU `bge-m3` fit alongside `qwen4-lite` on 24 GB L4 (`~1.8–2.6 GiB` headroom even with GPU `bge-m3` at 32K!).
- However, since Aristo's 10K-page corpus pre-computes `.embed_cache_corpus-10k_bge-m3.bin` and only embeds the single user query per turn, running `bge-m3` on **CPU (`ARISTO_EMBED_GPU_LAYERS=0`)** saves `~950 MiB` VRAM and avoids a second CUDA context on the L4 with virtually zero latency penalty.

### Host RAM Warning on 32 GB VM (`aristo-win-gpu-test`)

- `tiles-v1.q4t` is **`20.15 GiB`** (`21.63 GB`).
- With 32 GB Host RAM:
  - `Q4_POPULATE_TABLES=1` should **not** be forced (`core/q4_file.cpp:316` automatically skips pre-faulting when `MemAvailable < file_bytes + 2 GiB`).
  - Set `--snapshot-mem 1024` (or `1536`, NOT `4096`) and keep `Q4_MMAP_TABLES=0` (on-demand `pread` / `ReadFile`) if OS page-cache pressure causes swapping alongside Node.js + `bge-m3` CPU (`~1.5–2.0 GiB`).

---

## 4. Windows Server 2022 (`aristo-win-gpu-test`) Feasibility & Blockers

### Can `engines/qwen4-lite/` compile/run natively on Windows Server 2022 right now?

**No — not without either a Linux environment or a ~150–200 LOC Win32 port.** Detailed findings from inspecting every source file:

1. **POSIX-only host file I/O & memory APIs (hard compile blockers on MSVC):**
   - `core/q4_file.cpp`: uses `<fcntl.h>`, `<sys/mman.h>`, `<sys/stat.h>`, `<unistd.h>`, `::open`, `::fstat`, `::pread`, `::mmap`, `::munmap`, `::madvise`, `/proc/meminfo`.
   - `core/q4_rowtable.cpp`: uses `<fcntl.h>`, `<unistd.h>`, `::pread`, `::posix_fadvise`, `__builtin_prefetch`.
   - `gpu/q4g_model.cpp`: uses `<fcntl.h>`, `<unistd.h>`, `::pread`, `::posix_fadvise`, `/proc/self/statm`.
2. **Missing Windows DLL export macro (`core/q4.h:16-17`):**
   - `#if defined(_WIN32)` defines `Q4_API` as empty instead of `__declspec(dllexport)`/`__declspec(dllimport)`. On Windows, `ctypes.CDLL` in `server/q4_engine.py` would fail to find `q4_*` / `q4gpu_*` symbols unless `Q4_API` exports them.
3. **GCC/Linux build system (`board/Makefile`, `core/CMakeLists.txt`):**
   - Uses bash, `g++`, `-ffp-contract=off`, `-fPIC`, `-fvisibility=hidden`, `-Wl,--no-undefined`, `-ldl -lpthread -lrt`, and produces `.so` instead of `.dll`. (`nvcc` on Windows supports inline PTX and `--fmad=false`, and `q4g_twin.cpp` already guards `_Float16` with `#if defined(__FLT16_MANT_DIG__)`, so the CUDA kernels themselves are portable.)
4. **120 GB Disk Constraint on `aristo-win-gpu-test`:**
   - Full BF16 conversion requires `~70 GB` HF safetensors + `~100 GB` intermediate `.q4w`/`.q4t` files (`~170 GB` peak), which **cannot** fit on the 120 GB disk alongside Windows OS and existing `qwen3.8-27b` + `gemma-4-e4b` GGUFs.

### Comparison vs. Stock `llama.cpp` for `Qwen4-35B-A3B` on 24 GB L4

| Dimension | `qwen4-lite` (`libq4gpu.so`) | Stock `llama.cpp` (`UD-Q4_K_M` GGUF) |
|---|---|---|
| Weight fit in 24 GB L4 | **100% GPU resident** (`17.95 GiB` `.q4w` + `0 B` VRAM `.q4t`) | ~20.5–21.5 GiB GGUF; needs partial CPU offload (`-ngl 36`, `~19.8 GiB` VRAM) or tighter quant |
| Prefill / Decode speed (from 20 GB benchmarks) | **~2.7x faster prefill, ~3.9x faster decode** (`~1,690–1,840` / `~97–124 tok/s` w/ DFlash2 on H100 MIG; `sm_89` L4 scales with 300 GB/s bandwidth) | `~608–680` / `~31 tok/s` on H100 MIG (`-ngl 36`), lower on L4 due to PCIe/CPU expert offload |
| Native Windows Server 2022 readiness | Blocked on POSIX file I/O + DLL export port (or Linux VM) | **Ready immediately** (`llama-server.exe` already deployed) |

---

## 5. Exact Model Download & Conversion Steps (and Disk/Time Estimates)

**Do NOT convert on the 120 GB Windows VM.** Run conversion on a Linux GPU box (e.g., transient L4/A100/H100 cloud instance with >= 250 GB disk and >= 32 GB RAM) and copy only the final 3 model artifacts + 3 tokenizer files (`~38.5 GiB` total).

### Step 1: Download Official Checkpoints & Tokenizer Files
```bash
pip install huggingface_hub hf_transfer torch safetensors numpy tiktoken fastapi uvicorn
export HF_HUB_ENABLE_HF_TRANSFER=1

# 1. Official BF16 weights (~70 GB, ~5-10 min on fast datacenter network)
huggingface-cli download Qwen/Qwen4-35B-A3B \
  --local-dir /data/hf/Qwen4-35B-A3B \
  --include "*.json" "*.safetensors" "*.py" "tiktoken.model" "*.tiktoken"

# 2. DFlash2 draft model (~1.5 GB, ~30s)
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir /data/hf/Qwen4-35B-A3B-Dflash2 \
  --include "*.json" "*.safetensors"
```
*(Save `tiktoken.model`, `tokenizer_config.json`, and `encoding_qwen4.py` from `/data/hf/Qwen4-35B-A3B/` into `/data/qwen4-tok/` for the server.)*

### Step 2: Convert `.q4t`, Base `.q4w`, GPTQ `W4`, `W8`, and `qwen4-lite` (`tiles-v1-lite-20g.q4w`)
*(Requires general-domain calibration tokens `general5050_train48.npy` — 50% bartowski + 50% Wikipedia; if GPTQ is skipped for an initial smoke test, `q4convert.py --policy tiles-v1` directly produces `tiles-v1.q4w` + `tiles-v1.q4t` in ~15–25 min on CPU/GPU.)*

```bash
cd engines/qwen4-lite

# A. Convert DFlash2 draft weights -> dflash2-i4-lm4.q4df (~382 MiB, ~20s)
python3 convert/q4dflash2.py \
  --src /data/hf/Qwen4-35B-A3B-Dflash2 \
  --out /data/q4/dflash2-i4-lm4.q4df \
  --format i4t \
  --lm-head-from /data/hf/Qwen4-35B-A3B

# B. Convert base row tables (tiles-v1.q4t, 20.15 GiB) + fastbase .q4w (~10-20 min)
cat > /tmp/fastbase.json << 'EOF'
{"name": "tiles-v1", "base": "tiles-v1", "groups": {"experts": {"encoding": "i4t", "method": "maxabs"}}}
EOF
python3 convert/q4convert.py \
  --src /data/hf/Qwen4-35B-A3B \
  --out-weights /data/q4/tiles-v1-fastbase.q4w \
  --out-tables /data/q4/tiles-v1.q4t \
  --policy /tmp/fastbase.json \
  --mtp skip

# C. Build GPTQ W4 (general-domain calibration, ~15-30 min on CUDA GPU)
python3 convert/q4gptq.py \
  --src /data/hf/Qwen4-35B-A3B \
  --base /data/q4/tiles-v1-fastbase.q4w \
  --out /data/q4/tiles-v1-general5050-gptq.q4w \
  --tokens-file /data/calib/general5050_train48.npy \
  --seq-len 512 --max-seqs 48 --up-down-scale --percdamp 0.01 \
  --device cuda --dtype bf16

# D. Build all-i8t W8 donor (~15-20 min; or clip_ls GPU quantization)
cat > /tmp/all_i8t.json << 'EOF'
{"name": "all-i8t", "base": "tiles-v1", "groups": {"experts": {"encoding": "i8t", "method": "clip_ls"}}}
EOF
python3 convert/q4convert.py \
  --src /data/hf/Qwen4-35B-A3B \
  --out-weights /data/q4/tiles-v1-general5050-all-i8t.q4w \
  --out-tables /tmp/discard.q4t \
  --policy /tmp/all_i8t.json --mtp skip

# E. Splice K=2 i8t down_proj layers [14, 2] -> tiles-v1-lite-20g.q4w (17.95 GiB, ~30s)
python3 convert/q4build_lite.py \
  --gptq-w4 /data/q4/tiles-v1-general5050-gptq.q4w \
  --w8 /data/q4/tiles-v1-general5050-all-i8t.q4w \
  --pair-of /data/q4/tiles-v1.q4t \
  --dflash2-file /data/q4/dflash2-i4-lm4.q4df \
  --vram-mib 20096 --ctx 16384 --wide-block 512 \
  --out /data/q4/tiles-v1-lite-20g.q4w
```

**Disk & Time Summary:**
- Peak conversion disk: `~175 GB` (keep `>= 250 GB` free); final distributable artifacts: **`38.5 GiB`** (`17.95` + `20.15` + `0.38` GiB).
- End-to-end conversion wall time on an L4/A100/H100 Linux box: **`~45–75 minutes`**.

---

## 6. Exact Arm D Execution Plan (After Arm A & Arm C Finish)

1. **Choose Execution Path (in order of speed/reliability):**
   - **Recommended (Linux L4 / A100 / H100 VM, >= 200 GB disk, >= 32 GB RAM):** Zero C++/CUDA modifications required. Compiles `libq4gpu.so` natively in `< 2 min`, runs `engines/qwen4-lite/server` on `127.0.0.1:11435`, and runs Aristo's Node API (`start-server.js`) + `scripts/bench/run-e2e-bench.mjs` directly against it.
   - **Alternative (Stay on `aristo-win-gpu-test`):** Requires (a) expanding disk from 120 GB to >= 200 GB, and (b) implementing the ~150–200 LOC Win32 port in `core/q4_file.cpp`, `core/q4_rowtable.cpp`, `gpu/q4g_model.cpp`, and `core/q4.h` (`__declspec(dllexport)` + `ReadFile`/`MapViewOfFile`) + building `q4gpu.dll` with MSVC + `nvcc`.
2. **Pre-Arm-D Integration Checklist (in a dedicated PR/commit after gate review):**
   - Multi-type `anyOf([string, array])` parsing in `engines/qwen4-lite/server/parser.py` is already fixed & unit-tested (`server/test_parser_tools.py`).
   - Add an optional `ARISTO_CHAT_SERVER_CMD` / `qwen4-lite` launcher hook in `api/llama-launcher.js` (keeping `qwen3.8-27b` + `llama-server` as the untouched default).
   - Decide context mode: `--ctx 16384` (keeps Form 8 fused attention) with `ARISTO_CONTEXT_LENGTH=16384`, OR `--ctx 32768` (Form 0 fallback, or bump `ATTN_FUSED_GROUPS=8192` in `q4g_attn_dense.cuh`).
3. **Build & Launch Command (Linux L4 `sm_89`):**
   ```bash
   make -C engines/qwen4-lite/board ARCH=sm_89 -j"$(nproc)"

   Q4_MMAP_TABLES=1 Q4_POPULATE_TABLES=0 \
   Q4G_READ_PATH=float Q4G_DECODE_PATH=float \
   Q4G_WIDE_ATTEND_SUM=8 Q4G_WIDE_SCORES=1 Q4G_ROWS_AHEAD=1 \
   Q4_REL_PARTS=1 Q4_BURST_SLOTS=1 \
   python3 -m server \
     --host 127.0.0.1 --port 11435 \
     --alias qwen4-35b-a3b-lite \
     --model-dir /data/qwen4-tok \
     --encoder /data/qwen4-tok/encoding_qwen4.py \
     --library engines/qwen4-lite/board/build-device/libq4gpu.so \
     --weights /data/q4/tiles-v1-lite-20g.q4w \
     --tables /data/q4/tiles-v1.q4t \
     --ctx 32768 --slots 1 \
     --snapshot-mem 1536 --snapshot-every 256 \
     --wide-block 512 --prompt-chunk 256 \
     --draft dflash2_both --dflash2-file /data/q4/dflash2-i4-lm4.q4df
   ```
4. **Run Arm D (`run-03-qwen4-lite`)** with `bge-m3` on CPU (`ARISTO_EMBED_GPU_LAYERS=0`) reusing the pre-built `.embed_cache_corpus-10k_bge-m3.bin` across the 40 Dev + 40 Holdout questions.
