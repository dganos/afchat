# Aristo — Windows bundle validation

**Goal:** prove the self-contained production **bundle** runs on a clean Windows box
with **nothing else installed** — no Node.js, no npm, no separately-installed `llama.cpp`.
Production deploys this exact bundle, so the validation must mirror that: extract/install
and run, nothing more.

## What the bundle is
Built by `scripts/build-windows-on-windows.ps1`:
- **`Aristo-Setup-<ver>.exe`** (or **`Aristo-Windows-app.zip`** with `-Portable`) — the packaged app:
  Electron, the API server, and the **bundled `llama.cpp` runtime** (`resources/llama/llama-server.exe` + CUDA/CPU DLLs).
- **GGUF model archive(s)** — `resources/models/` containing `qwen3.8-27b-Q4_K_M.gguf` and `bge-m3-Q8_0.gguf`.

## Sanity check before launching
- `<install>\resources\llama\llama-server.exe` exists alongside its `*.dll` files.
- `<install>\resources\models\` contains the `qwen3.8` `.gguf` file and the `bge-m3` `.gguf` file.

## What "seamless" looks like (verify each)
- The window opens; on startup it shows a loader (**"טוען את המודל…"** with `qwen3.8-27b`)
  with the input disabled while the bundled `llama-server` loads the model, then enables input.
- Upload or place documents in `resources\documents\`, build the semantic index from
  **מסמכים** (Documents), and ask a question → the agent calls `list_directory` / `search_content` /
  `read_text_file` and streams a grounded answer.
- While generating, a live timer ticks; when the answer arrives the elapsed time stays
  **pinned above the answer bubble**.
- Ask a second question → it's fast (the model and system prompt prefix stay cached in `llama-server`).
- The in-app logs panel shows **`Llama Server`** and **`Backend API`** logs (e.g.
  `warmed up model qwen3.8-27b`).
