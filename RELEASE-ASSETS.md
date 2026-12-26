# Release layout — standalone app + GGUF models (llama.cpp)

One GitHub release carries the Aristo installer (with bundled `llama.cpp`
runtime) plus the two required GGUF model packages.

## Assets to upload

| Asset | Built by | Required? |
|---|---|---|
| `Aristo-Setup-<ver>.exe` | `build-windows-on-windows.ps1 -SkipModels` (on Windows) | ✅ always (Electron + `llama-server.exe` + CUDA DLLs) |
| `Aristo-model-qwen3.8-27b.zip.part*` (+`.sha256`) | `package-model-assets.py` | ✅ always (`qwen3.8-27b` chat GGUF) |
| `Aristo-model-core-embeddings.zip` (+`.sha256`) | `package-model-assets.py` | ✅ always (`bge-m3` embedding GGUF) |

Model zips are STORED (uncompressed — GGUF doesn't compress) and split into
<2 GB `.partNN` files for GitHub's asset limit. The `.sha256` sidecar is the
checksum of the REJOINED zip.

## Operator install steps (put in the release notes)

1. Run `Aristo-Setup-<ver>.exe`.
2. Download `Aristo-model-core-embeddings.zip` and all `Aristo-model-qwen3.8-27b.zip.part*` files.
3. Rejoin the split chat model parts (all parts in one folder):
   - PowerShell / CMD: `cmd /c copy /b Aristo-model-qwen3.8-27b.zip.part* Aristo-model-qwen3.8-27b.zip`
   - (optional) verify: `Get-FileHash Aristo-model-qwen3.8-27b.zip` vs the `.sha256` file
4. Extract both zips **into `<install dir>\resources\models`** (each zip contains
   the `.gguf` file(s) at its root — extract directly, no extra subfolder).
5. Start Aristo. It launches `llama-server` automatically with `qwen3.8-27b` and `bge-m3`.

## Build steps (maintainer)

```bash
# on any machine with the GGUF models in resources/models:
python3 scripts/package-model-assets.py            # qwen3.8-27b + bge-m3 → dist/
# on Windows:
powershell -File scripts\build-windows-on-windows.ps1 -SkipModels
# upload dist/Aristo-Setup-*.exe + dist/Aristo-model-* to the release
```
