# server/ - the HTTP interface of the engine

It serves the OpenAI-compatible subset of llama.cpp's `llama-server` interface:
`GET /health`, `GET /props`, `GET /slots`, `POST /tokenize` and
`POST /v1/chat/completions` (with and without a stream). The reference is llama.cpp commit 3a4d30417d94;
each docstring names the source lines that it follows.

## Start

Python packages: fastapi, uvicorn, numpy, tiktoken, xgrammar.

From the engine folder (`engines/qwen4-lite/`):

    python -m server \
        --model-dir <folder with tiktoken.model and tokenizer_config.json> \
        --encoder <the model's official encoding_qwen4.py> \
        --library build/libq4.so --weights <model.q4w> --tables <model.q4t>

- The server does not start without `--encoder`. The code of that file runs inside the server process.
- With the GPU engine (`libq4gpu.so`, the same C functions on `gpu/q4g_model.h`; build it with
  `make -C board -j4 build-device/libq4gpu.so`):

      python -m server \
          --model-dir <folder with tiktoken.model and tokenizer_config.json> \
          --encoder <the model's official encoding_qwen4.py> \
          --library board/build-device/libq4gpu.so --weights <model.q4w> --tables <model.q4t>

  The server finds out that the library is the GPU engine and then starts with 1 slot. The GPU engine holds one
  sequence state on the device: with `--slots N > 1` the slots take turns with it, and every turn of another
  slot saves the whole state of one slot to host memory and loads that of the other. `--ctx` is the room of
  the device cache.
- Drafts (GPU engine only): `--draft lookup` (earlier text), `--draft mtp --mtp-file <model.mtp.q4w>` (the model's
  draft module, from `convert/q4convert.py --mtp-only`), `--draft both`. Each step checks the sampled token and the
  drafts in one block (`q4_peek`); the server walks the rows with its own sampler, grammar and thinking budget and
  keeps the drafts up to the first one it would not have picked (`q4_commit`). The engine gives every row the bits
  of a single step (`ModelOptions::exact_blocks`), so the output, the stream chunks and the usage are those without
  drafts, also with a temperature above 0 (the random numbers are drawn as without drafts). `timings` then has
  `draft_n` and `draft_n_accepted` (as llama.cpp). One log line per request (INFO) gives the steps, tokens per step,
  right/tried drafts by position and the module passes. The draft module stays in step with the slot only while
  the slot goes forward or starts from 0: after a snapshot is loaded (prefix reuse) or another slot ran, the lookup
  drafts are used until the slot starts again from 0.
- Logits (GPU engine): only the device argmax is copied per step; the logits of a position are downloaded only when
  the sampler needs them (a grammar mask, a temperature above 0, a penalty). `--full-logits` copies them every step.
  The one difference: logits with a NaN or all -inf give an error with the full copy, the argmax without it.
- To try the server without the model (TEST ONLY: pseudo-random logits, prompts from the stand-in renderer
  of this package):

      python -m server --model-dir <folder> --engine fake --test-only-standin-renderer

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model-dir` | required | Folder with the model's `tiktoken.model` and `tokenizer_config.json` |
| `--encoder` | none | Path of the model's official chat encoder file `encoding_qwen4.py` |
| `--test-only-standin-renderer` | off | TESTS ONLY: render prompts with `standin_test_only.py` in place of the official encoder |
| `--engine` | `q4` | `q4`: the model core (`libq4.so`) or the GPU engine (`libq4gpu.so`). `fake`: pseudo-random logits |
| `--library` | none | Path of `libq4.so` or `libq4gpu.so` (needed for engine `q4`) |
| `--weights` | none | Weights file made by `convert/q4convert.py` (needed for engine `q4`) |
| `--tables` | none | Row-table file made by `convert/q4convert.py` (needed for engine `q4`) |
| `--host` | `127.0.0.1` | Address to listen on |
| `--port` | `8080` | Port to listen on |
| `--alias` | `qwen4-35b-a3b` | Model name in `/props` and in every answer |
| `--model-path` | value of `--weights` | Model file that `/props` reports |
| `--slots` | `5` (`1` with `libq4gpu.so`) | Number of slots |
| `--ctx` | `16384` | Tokens of context for each slot |
| `--snapshot-mem` | `2048` | MiB for the engine's snapshot tree (prefix reuse, below). `0`: the old per-slot snapshots (`--snapshots`) |
| `--snapshot-every` | `128` | Tree: a snapshot every this many prompt tokens (a multiple of 8), besides the prompt's marks; `0`: the marks only |
| `--reuse-generated` | off | Tree: also reuse the tokens the engine generated (a snapshot at the end of each answer); the output can then depend on what was cached (by about 1e-7 of the values) |
| `--snapshots` | `4` | With `--snapshot-mem 0`: state snapshots that the engine keeps for each slot |
| `--prompt-chunk` | `128` | Most prompt tokens that are evaluated between two generation steps (one chunk of one prompt; slots with a prompt take turns). With the GPU engine every chunk but the last of a prompt goes to `q4gpu_eval_more` (wide steps, no LM head) when its length is a multiple of 8 |
| `--draft` | `off` | GPU engine: `lookup`, `mtp`, `both` or `off` (see Start) |
| `--mtp-file` | none | The draft module's file (`q4convert.py --mtp-only`), for `--draft mtp` and `both` |
| `--draft-max` | `7` | Most drafts per step (1..7) |
| `--draft-block` | `0` | `0`: the engine's adaptive block policy (`gpu/q4g_decode.h`); `2..8`: blocks of that size |
| `--no-draft` | off | Never ask the engine for draft tokens (same as `--draft off`) |
| `--full-logits` | off | GPU engine: copy the full logits of every step to the host |
| `--sse-ping-interval` | `30` | Seconds of silence before a stream sends a ping line; `-1`: no pings |
| `--log-level` | `info` | `debug`, `info`, `warning` or `error` |

Exit codes: 0 after SIGINT or SIGTERM, 1 when the engine cannot be loaded, 2 for start options that cannot
be used.

Prefix reuse with the snapshot tree (default; `server/engine.py` `SnapshotTree`, `TreeSnapshots`; `server/scheduler.py`):
- The model has recurrent state (Gated DeltaNet): a sequence can only go back to a saved snapshot. The engine keeps
  snapshots of all prompts in one tree of token prefixes, shared by the slots. A request starts from the deepest
  snapshot whose tokens are a prefix of its prompt (or from the slot's own tokens), so prompt kinds that take turns
  on one slot each find their own longest part.
- Snapshot points: every `--snapshot-every` prompt tokens, and the end of the system turns, the start of the last
  user turn and the end of the prompt, rounded down to a multiple of 8.
- Same bits whatever was cached: the prompt is read in chunks that end at multiples of `--prompt-chunk` (rounded
  up to a multiple of 8) and at snapshot points, so the GPU engine's blocks of 8 positions are those of a read from
  the start. Without `--reuse-generated`, tokens that the engine generated are not reused (they were evaluated one
  at a time); the next request reads them again from the snapshot at the end of its prompt.
- GPU engine: a snapshot is light (the state without the attention cache rows: 66.4 MB on the real model, computed
  from its sizes) plus the cache rows of the tokens since the snapshot it follows in the tree (21,120 bytes per
  token), so the rows of a shared prefix are stored once. A restore uploads the rows of the chain that the device
  does not hold, then the light state (`q4gpu_snap_load`, `gpu/q4g_capi.cpp`).
- Memory: at most `--snapshot-mem` MiB; when a new snapshot needs room, the least recently used lose their light
  part, and nodes without it and without children go away with their rows.
- Log: one line per request, `slot S task T: prompt N tokens, cache_n C (snapshot|live|empty at P, rows uploaded M
  MiB), prompt_n R; snapshots K of J nodes, X of Y MiB (saved, restored, dropped)`.

## Tests

    cd engines/qwen4-lite
    Q4_MODEL_DIR=<folder with tiktoken.model and tokenizer_config.json> python -I -B -m pytest tests/server

Extra packages: pytest, httpx. `tests/server/pytest.ini` makes the folder its own pytest root, so the setup
of the model-core tests is not loaded.

| Environment variable | Effect |
|---|---|
| `Q4_MODEL_DIR` | The model's tokenizer data. Without it, the tests that need the tokenizer are skipped |
| `Q4_LIB` | Path of `libq4.so` (default `build/libq4.so`). Without the file, the tests of the binding are skipped. It may name `libq4gpu.so` (the emulator build: `cmake -S gpu -B gpu/build && cmake --build gpu/build --target q4gpu`); then set `Q4_TEST_WEIGHTS`, `Q4_TEST_TABLES` to the pair of `gpu/tests/make_model_files.py` |
| `Q4_LIB_CORE`, `Q4_LIB_GPU` | `libq4.so` and `libq4gpu.so` for `test_srv_q4gpu_vs_core.py` (default `build/libq4.so`, `gpu/build/libq4gpu.so`); `Q4_GPU_WEIGHTS`, `Q4_GPU_TABLES`: its model pair (default: made by `gpu/tests/make_model_files.py`). `Q4_LIB_GPU` is also the library of `test_srv_drafts.py` |
| `Q4_MTP_DIR` | For `test_srv_drafts.py`: a folder with `m.q4w`, `m.q4t`, `m.mtp.q4w` of `gpu/tests/make_mtp_files.py` (default: made in a temporary folder) |
| `Q4_TEST_WEIGHTS`, `Q4_TEST_TABLES` | A small pair of engine files for the binding tests. Without them the tests build a tiny random model with `tests/tiny.py` (needs torch and transformers with the model type `qwen4_moe`) |
| `Q4_APP_DIR` | The application folder (`app/`). With it, one test file runs the application's own model client against the server |
| `Q4_RUN_OFFICIAL_ENCODER` | `1`: compare the stand-in renderer and the output parser with the official encoder. This RUNS `encoding_qwen4.py` of `Q4_MODEL_DIR` (or the file named by `Q4_OFFICIAL_ENCODER`). Without it these 17 tests are skipped |
