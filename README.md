# Aristo — offline document QA

A fully offline desktop app (Electron + Next.js) that answers questions about
your local documents, in your language (Hebrew-first). It runs **`qwen4-35b-a3b`**
(chat, through the bundled `qwen4-lite` engine) and **`bge-m3`** (embeddings, through a
**bundled, private `llama.cpp`**) locally — no internet, no cloud, no telemetry.
`qwen3.8-27b` and `gemma-4-e4b` can be selected in the app when their files are installed.

## How it works

- **Agentic answering**: the model is never handed your documents wholesale.
  It works with three read-only tools — `list_directory` (a catalog of every
  document's title + section headings), `search_content` (structure-aware
  grep: matches return their whole table/paragraph with a heading breadcrumb,
  ranked by BM25 on wide searches), and `read_text_file` — iterating up to 8
  steps until it can give a grounded answer with a file citation.
- **Chat model**: one model at a time on port `11435`, with OpenAI-compatible tool
  calling. `qwen4-35b-a3b` runs on `engines/qwen4-lite` (bundled Python + `q4gpu.dll`);
  GGUF models (`qwen3.8-27b`, `gemma-4-e4b`) run on the bundled `llama-server`.
- **Semantic supplement (`bge-m3`)**: a dedicated local `llama-server --embedding`
  instance on port `11436` indexes the corpus so searches also surface passages
  that match by *meaning* — e.g. a question wording in Hebrew finding a value
  labeled in English. The index is built explicitly from the Documents panel
  (with progress) and invalidates automatically when documents change.
- **The agent package** (`packages/aristo-agent/`) is the single source of truth
  for the model config, system prompt, tool contracts, runtime knobs, and
  error-recovery policy.

## Repository layout

| Path | What |
|---|---|
| `main.js`, `preload.js` | Electron shell; spawns the bundled `llama-server` instances on private ports |
| `api/llama-launcher.js` | Shared launcher for the chat server (`qwen4-lite` or `llama-server`) and the `bge-m3` embedding server |
| `api/model-catalog.js` | Finds the models in `resources/models`, joins split files and checks their SHA-256 |
| `api/chat.js` | The API server (port 3001): agent loop, tools, embeddings, prompt override, speed check |
| `app/`, `components/` | Next.js UI (chat, documents panel, settings, learning window, logs) |
| `packages/aristo-agent/` | **The agent package** — model id/GGUF filename, prompts, tools, runtime + recovery policy |
| `resources/` | Runtime resources: `documents/`, `models/` (GGUF files), `llama/` (`llama-server` + DLLs) |
| `afchat_lab/` | Benchmark lab |
| `scripts/` | Build + release tooling (see Releasing below) |

## Requirements (development)

- **Node.js ≥ 18**
- **`llama.cpp` runtime + GGUF models staged under `resources/`**:
  - `resources/llama/llama-server` (or `llama-server.exe` + DLLs on Windows; override via `ARISTO_LLAMA_BIN`)
  - `resources/models/qwen3.8-27b-Q4_K_M.gguf` (or any `qwen3.8*.gguf`; override via `ARISTO_MODEL_PATH`)
  - `resources/models/bge-m3-Q8_0.gguf` (or any `bge-m3*.gguf`; override via `ARISTO_EMBED_MODEL_PATH`)

## Running

```bash
npm install
npm run dev        # Next.js dev server + Electron, hot reload
# or
npm start          # production build + Electron
# or headless API + llama-server:
npm run server
```

Startup sequence: bundled `llama-server` chat (`11435`) + embedding (`11436`) →
API server (`3001`) → model warm-up (weights + system/tools prefix; the UI blocks
input until ready) → window.

## Using the app

- Ask questions in the chat; tool badges show the agent working (עיון בתיקייה /
  חיפוש במסמכים / קריאת קובץ). Answers stream live.
- **Documents panel**: upload (`.md`, `.txt`, `.pdf`, `.docx`, and other text
  formats — legacy `.doc` is rejected), delete, and build the **semantic
  index** (status chip: עדכני / דורש בנייה / נבנה…). Grep-based search works
  without the index; semantic matching needs it fresh.
- **Settings**: speed check (tokens/sec gauge), system-prompt editor (runtime
  override of the package prompt), clear history. Context meter supports
  Claude-style compaction of long conversations.

## Configuration

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `DOCS_PATH` | `./resources/documents`; installed app: `%APPDATA%\aristo\documents` | Documents folder. The installed app sets it itself, outside the install folder, so an update keeps the documents |
| `ARISTO_MODELS_DIR` | `./resources/models` | Directory containing GGUF model files |
| `ARISTO_MODEL_PATH` | auto-resolved `qwen3.8*.gguf` | Explicit path to the `qwen3.8` chat GGUF file |
| `ARISTO_EMBED_MODEL_PATH` | auto-resolved `bge-m3*.gguf` | Explicit path to the `bge-m3` embedding GGUF file |
| `ARISTO_LLAMA_BIN` | `./resources/llama/llama-server[.exe]` | Override path to `llama-server` binary |
| `ARISTO_LLAMA_PORT` | `11435` | Private port for the chat `llama-server` |
| `ARISTO_LLAMA_EMBED_PORT` | `11436` | Private port for the embedding `llama-server` |
| `ARISTO_GPU_LAYERS` | `99` | GPU layer offload (`-ngl`) for the chat server |
| `ARISTO_EMBED_GPU_LAYERS` | `0` | GPU layer offload (`-ngl`) for the embedding server |
| `ARISTO_DATA_DIR` | app userData | Writable dir for user edits (e.g. prompt override) |
| `ARISTO_NUM_THREAD` | unset | Optional CPU thread override (`-t`) |
| `ARISTO_KV_CACHE_TYPE` | `f16` on Apple Silicon, `q8_0` elsewhere | KV-cache quantization (`-ctk`/`-ctv`) |
| `ARISTO_LLAMA_IDLE_TIMEOUT_MS` | `1200000` (20 min) | Idle timeout waiting for streamed bytes |

### Changing the prompt / tools / runtime knobs

Edit **the agent package** (`packages/aristo-agent/package.json` +
`system_prompt.md`). The package also carries the error-recovery policy
(empty-turn nudge, refusal-pointer nudge, max-steps final answer), verified by
`api/loop-conformance.test.js` and `api/stall-bug.test.js`.

## Releasing (checklist)

Details: [RELEASE-ASSETS.md](RELEASE-ASSETS.md).

- [ ] Raise `version` in `package.json` and merge to `main` with green tests.
- [ ] Push the tag `v<version>`. The workflow builds and publishes the installer.
- [ ] Run the `Installer smoke test` workflow on the new tag.
- [ ] Pass the manual test in [WINDOWS-VALIDATION.md](WINDOWS-VALIDATION.md) on a machine with a graphics card.
- [ ] Deliver the installer, its `.sha256`, the model packages and `README-ALL-MODELS.txt`.

## Troubleshooting

- **App starts but shows a model error**: check that the model's `batch_NN` folders are in
  `resources/models/<model>`, that the NVIDIA driver is 551.78 or newer, and the
  `Llama Server` tab in the Logs panel.
- **Semantic search unavailable**: ensure `bge-m3-Q8_0.gguf` is in
  `resources/models`, then click build in the Documents panel.
- **Ports in use** (`3000`/`3001`/`11435`/`11436`): kill leftover processes.

## License

Private — not licensed for redistribution.
