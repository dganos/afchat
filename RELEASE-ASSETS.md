# Release layout

One GitHub release per version, tag `v<version>`. The tag starts the
`Build Windows Installer` workflow, which publishes the installer.

| Asset | Built by |
|---|---|
| `Aristo-Setup-<ver>.exe` + `.sha256` | `Build Windows Installer` workflow (`build-windows-on-windows.ps1 -SkipModels`) |
| `qwen4__batch_NN__*` — `qwen4-35b-a3b` (default) | `package-for-halbana.py` |
| `qwen3.8__batch_NN__*` — `qwen3.8-27b` | `package-for-halbana.py --mode gguf` |
| `gemma4__batch_NN__*` — `gemma-4-e4b` | `package-for-halbana.py --mode gguf --chat-file gemma-4-E4B-it-Q4_K_M.gguf` |
| `README-ALL-MODELS.txt` | [docs/release/README-ALL-MODELS.txt](docs/release/README-ALL-MODELS.txt) |

- The installer holds Electron, `llama-server` with the CUDA 12.4 libraries, `qwen4-lite`,
  Python 3.12 with its packages, and the Visual C++ runtime. It holds no models and no documents.
- Every package file is below 2 GB and every batch folder is below 10 GB. The model packages
  change only when a model changes; a new installer version can use the existing ones.
- The same files can be delivered as folders: `models/<model>/batch_NN/<file>`. The installer
  accepts both layouts when they are next to it.
- Never publish two releases with the same version number. The old `aristo-installer-1.2.1`
  release holds a different installer with the same file name as `v1.2.1`.

Before delivery, follow [WINDOWS-VALIDATION.md](WINDOWS-VALIDATION.md).
