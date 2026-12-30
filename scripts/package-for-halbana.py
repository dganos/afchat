#!/usr/bin/env python3
"""Prepare Aristo models for air-gap sanitization ("halbana").

Enforces strict transfer constraints:
  - Every single file is strictly <= MAX_FILE_BYTES   (default: 1,900,000,000 B = 1.90 GB < 2 GB)
  - Every batch folder is strictly <= MAX_FOLDER_BYTES (default: 9,600,000,000 B = 9.60 GB < 10 GB)

Modes:
  - qwen4 (DEFAULT): Qwen4-35B-A3B (qwen4-lite) + bge-m3 + optional q4gpu.dll (~5 folders <= 10 GB)
      * resources/models/qwen4/tiles-v1-lite-20g.q4w  (~19.3 GB, split into <= 1.90 GB parts)
      * resources/models/qwen4/tiles-v1.q4t           (~21.6 GB, split into <= 1.90 GB parts)
      * resources/models/qwen4/dflash2-i4-lm4.q4df    (~0.40 GB, optional)
      * resources/models/qwen4/tiktoken.model, tokenizer_config.json, encoding_qwen4.py
      * resources/models/bge-m3-Q8_0.gguf             (~0.64 GB)
      * optional q4gpu.dll (engines/qwen4-lite/board/build-win/q4gpu.dll or --dll)
  - gguf (legacy opt-in): Qwen3.8-27B GGUF + bge-m3-Q8_0.gguf (~2 folders <= 10 GB)

Note: Parts are raw binary slices (not nested zips) so CDR/sanitization scanners
see flat binary chunks with no archive recursion, and PowerShell rejoins them
in seconds with zero extra tools required on the air-gapped Windows box.

Usage:
    python3 scripts/package-for-halbana.py
    python3 scripts/package-for-halbana.py --qwen4-dir /path/to/qwen4 --models-dir resources/models
    python3 scripts/package-for-halbana.py --mode gguf --download
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_PATH = ROOT / "packages" / "aristo-agent" / "package.json"

# Strict decimal limits (safely below both decimal GB and binary GiB caps)
MAX_FILE_BYTES = 1_900_000_000      # 1.90 GB  (< 2 GB / 2,000,000,000 B)
MAX_FOLDER_BYTES = 9_600_000_000    # 9.60 GB  (< 10 GB / 10,000,000,000 B)
HARD_FILE_LIMIT = 2_000_000_000     # 2.00 GB hard assertion
HARD_FOLDER_LIMIT = 10_000_000_000  # 10.00 GB hard assertion

DEFAULT_CHAT_GGUF_URL = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_S.gguf"
DEFAULT_CHAT_GGUF_NAME = "Qwen3.8-27B-UD-Q4_K_S.gguf"
DEFAULT_EMBED_URL = "https://huggingface.co/gpustack/bge-m3-GGUF/resolve/main/bge-m3-Q8_0.gguf"
DEFAULT_DLL_PATH = ROOT / "engines" / "qwen4-lite" / "board" / "build-win" / "q4gpu.dll"
QWEN4_TOKENIZER_FILES = ("tiktoken.model", "tokenizer_config.json", "encoding_qwen4.py")

BUF_SIZE = 8 * 1024 * 1024  # 8 MiB streaming I/O buffer


def fmt_gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def download_resumable(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".downloading")
    print(f"==> Downloading {dest.name} from {url}")
    cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(part), url]
    subprocess.run(cmd, check=True)
    part.rename(dest)
    print(f"    saved {dest} ({fmt_gb(dest.stat().st_size)})")


def resolve_gguf(models_dir: Path, configured_file: str | None, hint: str, exclude_hint: str = "") -> Path | None:
    if not models_dir.exists():
        return None
    if configured_file and configured_file.lower().endswith(".gguf"):
        exact = models_dir / configured_file
        if exact.is_file():
            return exact
    hint_lc = hint.lower()
    excl_lc = exclude_hint.lower()
    for p in sorted(models_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() != ".gguf":
            continue
        lc = p.name.lower()
        if "mmproj" in lc:
            continue
        if excl_lc and excl_lc in lc:
            continue
        if hint_lc in lc:
            return p
    return None


def resolve_by_name_or_ext(directory: Path, configured_name: str | None, ext: str) -> Path | None:
    if not directory or not directory.exists():
        return None
    if configured_name:
        exact = directory / configured_name
        if exact.is_file():
            return exact
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.name.lower().endswith(ext.lower()):
            return p
    return None


def split_and_hash(src: Path, staging_dir: Path, max_chunk: int) -> tuple[str, list[tuple[Path, int, str]]]:
    """Stream-split src into <= max_chunk slices (or copy if already <= max_chunk).

    Returns (full_file_sha256, [(out_path, size, part_sha256), ...]).
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    total = src.stat().st_size
    full_hasher = hashlib.sha256()
    parts: list[tuple[Path, int, str]] = []

    if total <= max_chunk:
        dst = staging_dir / src.name
        part_hasher = hashlib.sha256()
        with src.open("rb") as fin, dst.open("wb") as fout:
            while True:
                buf = fin.read(BUF_SIZE)
                if not buf:
                    break
                fout.write(buf)
                full_hasher.update(buf)
                part_hasher.update(buf)
        parts.append((dst, total, part_hasher.hexdigest()))
        return full_hasher.hexdigest(), parts

    idx = 0
    with src.open("rb") as fin:
        while True:
            part_path = staging_dir / f"{src.name}.part{idx:02d}"
            part_hasher = hashlib.sha256()
            written = 0
            with part_path.open("wb") as fout:
                while written < max_chunk:
                    want = min(BUF_SIZE, max_chunk - written)
                    buf = fin.read(want)
                    if not buf:
                        break
                    fout.write(buf)
                    full_hasher.update(buf)
                    part_hasher.update(buf)
                    written += len(buf)
            if written == 0:
                part_path.unlink(missing_ok=True)
                break
            parts.append((part_path, written, part_hasher.hexdigest()))
            print(f"    {part_path.name}  ({fmt_gb(written)})")
            idx += 1

    return full_hasher.hexdigest(), parts


def write_reassemble_helpers(target_dir: Path, manifest: list[dict], part_hashes: list[tuple[str, str]], mode: str, chat_label: str = "") -> None:
    # 1. SHA256SUMS.txt (full files + every part)
    lines = ["# Full reassembled model/artifact checksums:"]
    for item in manifest:
        sub = f"{item['subdir']}/" if item.get("subdir") else ""
        lines.append(f"{item['sha256']}  {sub}{item['filename']}")
    lines.append("")
    lines.append("# Individual transfer part checksums:")
    for name, digest in part_hashes:
        lines.append(f"{digest}  {name}")
    (target_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. manifest.json (read by reassemble.ps1)
    (target_dir / "manifest.json").write_text(json.dumps({"mode": mode, "models": manifest}, indent=2) + "\n", encoding="utf-8")

    # 3. reassemble.ps1 (100% pure ASCII for Windows PowerShell 5.1 safety)
    ps1 = r'''<#
.SYNOPSIS
  Reassemble sanitized (halbana) Aristo model parts into resources\models and verify SHA-256.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File reassemble.ps1 -TargetDir "C:\Aristo\resources\models"
#>
param(
  [string]$SourceDir = $PSScriptRoot,
  [string]$TargetDir = (Join-Path $PSScriptRoot 'assembled_models')
)
$ErrorActionPreference = 'Stop'

# Collect every file from $SourceDir (and parent folder if launched from inside batch_NN)
$searchRoots = @($SourceDir)
$srcLeaf = Split-Path -Path ($SourceDir.TrimEnd('\','/')) -Leaf
if ($srcLeaf -match '^batch_\d+$') {
  $parentDir = Split-Path -Path ($SourceDir.TrimEnd('\','/')) -Parent
  if ($parentDir -and (Test-Path $parentDir)) { $searchRoots = @($parentDir) }
}
$allFiles = @{}
foreach ($root in $searchRoots) {
  Get-ChildItem -Path $root -Recurse -File | ForEach-Object {
    $allFiles[$_.Name] = $_.FullName
  }
}

$manifestPath = if ($allFiles.ContainsKey('manifest.json')) { $allFiles['manifest.json'] } else { Join-Path $SourceDir 'manifest.json' }
if (-not (Test-Path $manifestPath)) { throw "manifest.json not found under $SourceDir" }
$manifest = Get-Content $manifestPath -Raw | ConvertFrom-Json

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

$hasDll = $false
foreach ($m in $manifest.models) {
  $destDir = if ($m.subdir) { Join-Path $TargetDir $m.subdir } else { $TargetDir }
  New-Item -ItemType Directory -Force -Path $destDir | Out-Null
  $outPath = Join-Path $destDir $m.filename
  if ($m.kind -eq 'dll') { $hasDll = $true }
  Write-Host "==> Assembling $($m.filename) ($($m.parts.Count) file(s)) -> $destDir..." -ForegroundColor Cyan
  $outStream = [System.IO.File]::Open($outPath, [System.IO.FileMode]::Create)
  $buf = New-Object byte[] (8MB)
  try {
    foreach ($partName in $m.parts) {
      if (-not $allFiles.ContainsKey($partName)) {
        throw "Missing part '$partName' - copy all batch_* folders into $SourceDir first."
      }
      Write-Host "    + $partName"
      $inStream = [System.IO.File]::OpenRead($allFiles[$partName])
      try {
        while (($read = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {
          $outStream.Write($buf, 0, $read)
        }
      } finally { $inStream.Dispose() }
    }
  } finally { $outStream.Dispose() }

  Write-Host "    Verifying SHA-256..." -ForegroundColor Yellow
  $got = (Get-FileHash -Path $outPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($got -ne $m.sha256.ToLowerInvariant()) {
    throw "SHA-256 MISMATCH for $($m.filename)! Expected $($m.sha256), got $got"
  }
  Write-Host "    OK: $outPath (SHA-256 verified)" -ForegroundColor Green
}

Write-Host ""
Write-Host "All artifacts assembled & verified in: $TargetDir" -ForegroundColor Green
Write-Host "Place model files into <Aristo install dir>\resources\models (keeping qwen4\ subfolder if present)." -ForegroundColor Cyan
if ($hasDll) {
  Write-Host "Keep the dll\ subfolder too: Aristo finds dll\q4gpu.dll by itself." -ForegroundColor Cyan
}
Write-Host "Then start Aristo." -ForegroundColor Cyan
'''
    (target_dir / "reassemble.ps1").write_text(ps1, encoding="ascii")

    # 4. reassemble.bat (double-click wrapper)
    bat = (
        "@echo off\r\n"
        "setlocal\r\n"
        "echo Reassembling Aristo models and verifying SHA-256...\r\n"
        "powershell -NoProfile -ExecutionPolicy Bypass -File \"%~dp0reassemble.ps1\"\r\n"
        "pause\r\n"
    )
    (target_dir / "reassemble.bat").write_text(bat, encoding="ascii")

    # 5. README-HALBANA.txt
    if chat_label:
        label = f"{chat_label} + bge-m3"
    else:
        label = "qwen4-35b-a3b (qwen4-lite) + bge-m3" if mode == "qwen4" else "qwen3.8-27b (legacy GGUF) + bge-m3"
    readme = (
        f"Aristo — חבילת מודלים להלבנה ({label})\r\n"
        "=============================================================\r\n\r\n"
        "מבנה:\r\n"
        "- כל תיקיית batch_NN קטנה מ-10 GB.\r\n"
        "- כל קובץ בודד קטן מ-2 GB.\r\n\r\n"
        "הוראות לאחר ההלבנה (במחשב ה-Windows המנותק):\r\n"
        "אפשרות א (מומלץ — אוטומטי לגמרי):\r\n"
        "  <Aristo> היא תיקיית ההתקנה. ברירת המחדל: %LOCALAPPDATA%\\Programs\\Aristo\r\n"
        "  העתיקו את כל תיקיות batch_01, batch_02, ... ישירות לתוך:\r\n"
        "    <Aristo>\\resources\\models\\<שם-תיקייה>\\ (למשל resources\\models\\qwen4\\)\r\n"
        "  והפעילו את Aristo! האפליקציה מזהה את כל המודלים המפורקים אוטומטית,\r\n"
        "  מרכיבה ומאמתת SHA-256 ברקע עם מד התקדמות (בלי למחוק את המקור), ומאפשרת\r\n"
        "  לבחור בין כל המודלים הזמינים מהתפריט העליון.\r\n\r\n"
        "אפשרות ב (איחוד ידני):\r\n"
        "1. העתיקו את כל תיקיות batch_01, batch_02, ... לתוך אותה תיקייה (למשל C:\\AristoModels).\r\n"
        "2. הריצו מתוך התיקייה שבה נמצא reassemble.bat:\r\n"
        "     powershell -ExecutionPolicy Bypass -File reassemble.ps1 -SourceDir C:\\AristoModels -TargetDir \"<Aristo>\\resources\\models\"\r\n"
        "   או לחצו פעמיים על reassemble.bat (מאחד לתוך assembled_models ומוודא SHA-256).\r\n"
        "3. השאירו את התיקיות qwen4 ו-dll כמו שהן תחת resources\\models. Aristo מוצא את q4gpu.dll לבד.\r\n"
        "4. הפעילו את Aristo.\r\n\r\n"
        "אין צורך להתקין Python או חבילות Python: הכול כלול במתקין של Aristo.\r\n"
    )
    (target_dir / "README-HALBANA.txt").write_text(readme, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Package Aristo models for sanitization (<=10 GB/folder, <=2 GB/file).")
    ap.add_argument("--mode", choices=("qwen4", "gguf"), default="qwen4", help="Packaging mode: qwen4 (default) or gguf (legacy)")
    ap.add_argument("--models-dir", type=Path, default=Path(os.environ.get("MODELS_DIR", ROOT / "resources" / "models")))
    ap.add_argument("--qwen4-dir", type=Path, default=None, help="Directory holding Qwen4 .q4w/.q4t/.q4df + tokenizer files (default: <models-dir>/qwen4)")
    ap.add_argument("--dll", type=Path, default=None, help="Optional path to Windows q4gpu.dll to include in the bundle")
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "halbana")
    ap.add_argument("--max-file-bytes", type=int, default=MAX_FILE_BYTES)
    ap.add_argument("--max-folder-bytes", type=int, default=MAX_FOLDER_BYTES)
    ap.add_argument("--download", action="store_true", help="Download missing GGUF files (bge-m3, and chat GGUF in --mode gguf) from HF first")
    ap.add_argument("--chat-url", default=DEFAULT_CHAT_GGUF_URL)
    ap.add_argument("--chat-file", default=None, help="Explicit chat GGUF filename in --mode gguf (e.g. gemma-4-E4B-it-Q4_K_M.gguf)")
    ap.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    args = ap.parse_args()

    if args.max_file_bytes > HARD_FILE_LIMIT:
        raise SystemExit(f"--max-file-bytes ({args.max_file_bytes}) exceeds 2 GB hard limit")
    if args.max_folder_bytes > HARD_FOLDER_LIMIT:
        raise SystemExit(f"--max-folder-bytes ({args.max_folder_bytes}) exceeds 10 GB hard limit")

    pkg = json.loads(PKG_PATH.read_text(encoding="utf-8"))
    chat_cfg = pkg.get("model") or {}
    embed_cfg = pkg.get("embed_model") or {}
    embed_name = embed_cfg.get("file", "bge-m3-Q8_0.gguf")

    embed_src = resolve_gguf(args.models_dir, embed_name, embed_cfg.get("id", "bge-m3"))
    if args.download and embed_src is None:
        embed_src = args.models_dir / embed_name
        download_resumable(args.embed_url, embed_src)

    # (kind, src_path, canonical_filename, target_subdir)
    sources: list[tuple[str, Path, str, str]] = []
    chat_label = "qwen4-35b-a3b (qwen4-lite)"

    if args.mode == "qwen4":
        q4_dir = args.qwen4_dir
        if q4_dir is None:
            sub = args.models_dir / "qwen4"
            q4_dir = sub if sub.is_dir() else args.models_dir

        weights_name = chat_cfg.get("weights") or chat_cfg.get("file") or "tiles-v1-lite-20g.q4w"
        if not weights_name.lower().endswith(".q4w"):
            weights_name = "tiles-v1-lite-20g.q4w"
        tables_name = chat_cfg.get("tables") or "tiles-v1.q4t"
        dflash2_name = chat_cfg.get("dflash2") or "dflash2-i4-lm4.q4df"

        weights_src = resolve_by_name_or_ext(q4_dir, weights_name, ".q4w")
        tables_src = resolve_by_name_or_ext(q4_dir, tables_name, ".q4t")
        dflash2_src = resolve_by_name_or_ext(q4_dir, dflash2_name, ".q4df")

        if not weights_src:
            raise SystemExit(f"Qwen4 weights (.q4w) not found in {q4_dir} (expected {weights_name}).")
        if not tables_src:
            raise SystemExit(f"Qwen4 row tables (.q4t) not found in {q4_dir} (expected {tables_name}).")

        sources.append(("weights", weights_src, weights_src.name, "qwen4"))
        sources.append(("tables", tables_src, tables_src.name, "qwen4"))
        if dflash2_src:
            sources.append(("dflash2", dflash2_src, dflash2_src.name, "qwen4"))
        else:
            print(f"WARNING: no .q4df DFlash2 draft model found in {q4_dir}; server will fall back to --draft lookup.")

        for tok_name in QWEN4_TOKENIZER_FILES:
            tok_path = q4_dir / tok_name
            if tok_path.is_file():
                sources.append(("tokenizer", tok_path, tok_name, "qwen4"))
            else:
                print(f"WARNING: tokenizer file missing in {q4_dir}: {tok_name}")

        dll_path = args.dll if args.dll is not None else (DEFAULT_DLL_PATH if DEFAULT_DLL_PATH.is_file() else None)
        if dll_path is not None:
            if not dll_path.is_file():
                raise SystemExit(f"--dll file not found: {dll_path}")
            sources.append(("dll", dll_path, dll_path.name, "dll"))
    else:
        cfg_file = chat_cfg.get("file", "")
        chat_name = args.chat_file if args.chat_file else (cfg_file if cfg_file.lower().endswith(".gguf") else DEFAULT_CHAT_GGUF_NAME)
        hint = Path(chat_name).stem if args.chat_file else "qwen3.8"
        chat_src = resolve_gguf(args.models_dir, chat_name, hint, exclude_hint="bge-m3")
        if args.download and chat_src is None:
            chat_src = args.models_dir / chat_name
            download_resumable(args.chat_url, chat_src)
        if not chat_src:
            raise SystemExit(f"Chat model GGUF not found in {args.models_dir} (expected {chat_name}). Pass --download to fetch it.")
        chat_label = chat_name
        sources.append(("chat", chat_src, chat_name, ""))

    if embed_src:
        sources.append(("embed", embed_src, embed_name, ""))
    else:
        raise SystemExit(f"Embedding model GGUF not found in {args.models_dir} (expected {embed_name}). Pass --download to fetch it.")

    if args.out.exists():
        shutil.rmtree(args.out)
    staging = args.out / "_staging"
    staging.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    all_parts: list[tuple[Path, int, str]] = []

    for kind, src, canonical_name, subdir in sources:
        print(f"==> Processing {kind}: {src.name} ({fmt_gb(src.stat().st_size)})")
        full_sha, parts = split_and_hash(src, staging, args.max_file_bytes)
        renamed_parts: list[tuple[Path, int, str]] = []
        for p, sz, psha in parts:
            if src.name != canonical_name:
                new_name = p.name.replace(src.name, canonical_name, 1)
                new_p = p.with_name(new_name)
                p.rename(new_p)
                p = new_p
            renamed_parts.append((p, sz, psha))
        entry = {
            "kind": kind,
            "filename": canonical_name,
            "size": src.stat().st_size,
            "sha256": full_sha,
            "parts": [p.name for p, _, _ in renamed_parts],
        }
        if subdir:
            entry["subdir"] = subdir
        manifest.append(entry)
        all_parts.extend(renamed_parts)

    # Pack parts into batch_01/, batch_02/, ... strictly <= max_folder_bytes
    batches: list[list[tuple[Path, int, str]]] = []
    cur_batch: list[tuple[Path, int, str]] = []
    cur_size = 0
    for item in all_parts:
        p, sz, psha = item
        if sz > HARD_FILE_LIMIT:
            raise SystemExit(f"BUG: file {p.name} exceeds 2 GB ({sz})")
        if cur_batch and cur_size + sz > args.max_folder_bytes:
            batches.append(cur_batch)
            cur_batch = []
            cur_size = 0
        cur_batch.append(item)
        cur_size += sz
    if cur_batch:
        batches.append(cur_batch)

    # Ensure last batch has >= 1 MB headroom for helper scripts
    if batches:
        last_sz = sum(sz for _, sz, _ in batches[-1])
        if last_sz + 1_000_000 > HARD_FOLDER_LIMIT:
            batches.append([])

    part_hashes = [(p.name, psha) for p, _, psha in all_parts]
    print(f"\n==> Packing into {len(batches)} sanitization batch folder(s) under {args.out}:")
    for idx, batch in enumerate(batches, start=1):
        bdir = args.out / f"batch_{idx:02d}"
        bdir.mkdir(parents=True, exist_ok=True)
        for p, _, _ in batch:
            shutil.move(str(p), str(bdir / p.name))
        if idx == len(batches):
            write_reassemble_helpers(bdir, manifest, part_hashes, args.mode, chat_label=chat_label)

    shutil.rmtree(staging, ignore_errors=True)

    # Strict final verification of EVERY folder and EVERY file
    print("\n==> Final verification (<= 10 GB/folder, <= 2 GB/file):")
    for bdir in sorted(p for p in args.out.iterdir() if p.is_dir()):
        files = sorted(f for f in bdir.iterdir() if f.is_file())
        folder_bytes = sum(f.stat().st_size for f in files)
        assert folder_bytes <= HARD_FOLDER_LIMIT, f"{bdir.name} exceeds 10 GB: {folder_bytes}"
        print(f"  {bdir.name}/  ({fmt_gb(folder_bytes)} total, {len(files)} files)")
        for f in files:
            fsz = f.stat().st_size
            assert fsz <= HARD_FILE_LIMIT, f"{f} exceeds 2 GB: {fsz}"
            print(f"    - {f.name:<44} {fmt_gb(fsz)}")

    print(f"\nOK: Ready for sanitization in {args.out}")


if __name__ == "__main__":
    main()
