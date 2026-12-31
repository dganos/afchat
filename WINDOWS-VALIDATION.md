# Aristo — Windows validation on a clean machine

**Goal:** prove that the exact installer file you deliver runs on a clean, offline Windows
machine with an NVIDIA card. Nothing else is installed there: no Python, no CUDA toolkit,
no Visual C++ runtime, no Node.js.

## What is checked automatically

| Check | Where |
|---|---|
| App logic, model discovery, SHA-256 assembly, crash reporting | `Tests` workflow, `node --test api/*.test.js` |
| Model placement by the installer script (PowerShell 5.1 and 7) | `Tests` workflow, `scripts/restore-halbana.test.ps1` |
| Update from 1.2.1 and 1.2.2 keeps documents and index; an open document stops the update | `Update test` workflow, `scripts/upgrade.test.ps1` |
| Published installer: install, load `q4gpu.dll`, answer with `gemma-4-e4b` on the CPU | `Installer smoke test` workflow |

The cloud machine has no graphics card, so `qwen4-35b-a3b` needs the manual test below.

## Manual test with a graphics card (before each delivery)

**Machine:** Windows 10/11 or Server 2022, NVIDIA 24 GB card, driver 551.78 or newer,
130 GB free on `C:`. Take it off the network after the files are copied.

| # | Do | Pass when |
|---|---|---|
| 1 | `Get-FileHash Aristo-Setup-<ver>.exe` | Equal to the `.sha256` file |
| 2 | Put the installer and the `models` folder on a USB drive, run the installer from there | Install ends with no error message; the files on the USB drive are still there |
| 3 | Look in `%LOCALAPPDATA%\Programs\Aristo\resources\models` | `qwen4`, `qwen3.8`, `gemma4`, with all `batch_NN` folders |
| 4 | Start Aristo | Assembly progress, then `qwen4-35b-a3b` is ready; no DLL error in the log |
| 5 | Add a Hebrew document, build the index | Index status is up to date |
| 6 | Ask a Hebrew question about the document | Correct answer with the file name; at least 20 tokens per second in the speed check |
| 7 | Switch to `qwen3.8-27b`, then `gemma-4-e4b`, then back | Each one becomes ready and answers |
| 8 | Close and open Aristo | Ready with no second assembly |

Write down the installer SHA-256, card, driver version, and the time to ready.
To create a cloud machine: [docs/cloud-a5000-test-env.md](docs/cloud-a5000-test-env.md).
