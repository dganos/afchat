# qwen4-lite

Standalone, isolated inference engine for `Qwen/Qwen4-35B-A3B` targeting <= 24 GiB GPUs (20,096 MiB baseline VRAM budget) with an OpenAI-compatible HTTP server (`GET /health`, `GET /props`, `POST /v1/chat/completions`).

## Layout

- `core/` - C++17 CPU reference implementation, Q4 container reader (`.q4w` / `.q4t`), and row-table `pread` / `mmap` loader (`q4.h`).
- `gpu/` - CUDA kernels (`sm_80+` / `sm_87` / `sm_89` / `sm_90`) and C API (`libq4gpu.so`).
- `board/` - Device `Makefile` and standalone CLI runner (`run_model.cpp`).
- `convert/` - Python converters from Hugging Face safetensors to `.q4w`, `.q4t`, `.q4df` (`q4convert.py`, `q4gptq.py`, `q4build_lite.py`, `q4dflash2.py`).
- `server/` - FastAPI/uvicorn OpenAI-compatible HTTP server with Qwen4 chat template & `<tool_call>` XML parser.
- `ARISTO-PORT.md` - Integration, VRAM budget, Windows/L4 feasibility, and Arm D execution plan for Aristo.

## Quick Build (Linux + CUDA)

```bash
# Example for NVIDIA L4 (sm_89):
make -C engines/qwen4-lite/board ARCH=sm_89 -j"$(nproc)"
```
