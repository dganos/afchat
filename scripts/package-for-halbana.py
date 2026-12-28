#!/usr/bin/env python3
"""Prepare Aristo GGUF models for air-gap sanitization ("הלבנה").

Enforces strict transfer constraints:
  - Every single file is strictly <= MAX_FILE_BYTES   (default: 1,900,000,000 B = 1.90 GB < 2 GB)
  - Every batch folder is strictly <= MAX_FOLDER_BYTES (default: 9,600,000,000 B = 9.60 GB < 10 GB)

Layout produced under OUT_DIR (default: dist/halbana/):
  batch_01/
    Qwen3.8-27B-UD-Q4_K_S.gguf.part00   (1.90 GB)
    Qwen3.8-27B-UD-Q4_K_S.gguf.part01   (1.90 GB)
    ...                                 (total <= 9.60 GB < 10 GB)
  batch_02/
    ...                                 (last chat part + bge-m3-Q8_0.gguf + helper scripts)
    SHA256SUMS.txt                      (SHA-256 of every part AND every reassembled .gguf)
    reassemble.bat                      (double-click on Windows air-gapped box)
    reassemble.ps1                      (rejoins parts, verifies SHA-256, places into resources\\models)
    README-HALBANA.txt

Note: Parts are raw binary slices (not nested zips) so CDR/sanitization scanners
see flat binary chunks with no archive recursion, and `copy /b` / PowerShell
rejoins them in seconds with zero extra tools required on the air-gapped Windows box.

Usage:
    python3 scripts/package-for-halbana.py
    python3 scripts/package-for-halbana.py --download          # download missing GGUFs from HF first
    python3 scripts/package-for-halbana.py --out dist/halbana  # custom output dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_PATH = ROOT / "packages" / "aristo-agent" / "package.json"

# Strict decimal limits (safely below both decimal GB and binary GiB caps)
MAX_FILE_BYTES = 1_900_000_000      # 1.90 GB  (< 2 GB / 2,000,000,000 B)
MAX_FOLDER_BYTES = 9_600_000_000    # 9.60 GB  (< 10 GB / 10,000,000,000 B)
HARD_FILE_LIMIT = 2_000_000_000     # 2.00 GB hard assertion
HARD_FOLDER_LIMIT = 10_000_000_000  # 10.00 GB hard assertion

DEFAULT_CHAT_URL = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_S.gguf"
DEFAULT_EMBED_URL = "https://huggingface.co/gpustack/bge-m3-GGUF/resolve/main/bge-m3-Q8_0.gguf"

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
    if configured_file:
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


def write_reassemble_helpers(target_dir: Path, manifest: list[dict], part_hashes: list[tuple[str, str]]) -> None:
    # 1. SHA256SUMS.txt (full files + every part)
    lines = ["# Full reassembled GGUF checksums:"]
    for item in manifest:
        lines.append(f"{item['sha256']}  {item['filename']}")
    lines.append("")
    lines.append("# Individual transfer part checksums:")
    for name, digest in part_hashes:
        lines.append(f"{digest}  {name}")
    (target_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. manifest.json (read by reassemble.ps1)
    (target_dir / "manifest.json").write_text(json.dumps({"models": manifest}, indent=2) + "\n", encoding="utf-8")

    # 3. reassemble.ps1
    ps1 = r'''<#
.SYNOPSIS
  Reassemble sanitized (halbana) Aristo model parts into resources\models and verify SHA-256.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File reassemble.ps1 -TargetDir "C:\Program Files\Aristo\resources\models"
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

foreach ($m in $manifest.models) {
  $outPath = Join-Path $TargetDir $m.filename
  Write-Host "==> Assembling $($m.filename) ($($m.parts.Count) file(s))..." -ForegroundColor Cyan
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
Write-Host "All models assembled & verified in: $TargetDir" -ForegroundColor Green
Write-Host "Copy them into <Aristo install dir>\resources\models and start Aristo." -ForegroundColor Cyan
'''
    (target_dir / "reassemble.ps1").write_text(ps1, encoding="utf-8")

    # 4. reassemble.bat (double-click wrapper)
    bat = (
        "@echo off\r\n"
        "setlocal\r\n"
        "echo Reassembling Aristo models and verifying SHA-256...\r\n"
        "powershell -NoProfile -ExecutionPolicy Bypass -File \"%~dp0reassemble.ps1\" -SourceDir \"%~dp0\"\r\n"
        "pause\r\n"
    )
    (target_dir / "reassemble.bat").write_text(bat, encoding="utf-8")

    # 5. README-HALBANA.txt
    readme = (
        "Aristo — חבילת מודלים להלבנה (qwen3.8-27b + bge-m3)\r\n"
        "====================================================\r\n\r\n"
        "מבנה:\r\n"
        "- כל תיקיית batch_NN קטנה מ-10 GB.\r\n"
        "- כל קובץ בודד קטן מ-2 GB.\r\n\r\n"
        "הוראות לאחר ההלבנה (במחשב ה-Windows המנותק):\r\n"
        "1. העתיקו את כל תיקיות batch_01, batch_02, ... לתוך אותה תיקייה (למשל C:\\AristoModels).\r\n"
        "2. הריצו מתוך התיקייה שבה נמצא reassemble.bat:\r\n"
        "     powershell -ExecutionPolicy Bypass -File reassemble.ps1 -SourceDir C:\\AristoModels -TargetDir \"<Aristo>\\resources\\models\"\r\n"
        "   או פשוט לחצו פעמיים על reassemble.bat (מאחד לתוך assembled_models ומוודא SHA-256).\r\n"
        "3. הפעילו את Aristo.\r\n"
    )
    (target_dir / "README-HALBANA.txt").write_text(readme, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Package Aristo GGUF models for sanitization (<=10 GB/folder, <=2 GB/file).")
    ap.add_argument("--models-dir", type=Path, default=Path(os.environ.get("MODELS_DIR", ROOT / "resources" / "models")))
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "halbana")
    ap.add_argument("--max-file-bytes", type=int, default=MAX_FILE_BYTES)
    ap.add_argument("--max-folder-bytes", type=int, default=MAX_FOLDER_BYTES)
    ap.add_argument("--download", action="store_true", help="Download missing GGUF files from Hugging Face first")
    ap.add_argument("--chat-url", default=DEFAULT_CHAT_URL)
    ap.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    args = ap.parse_args()

    if args.max_file_bytes > HARD_FILE_LIMIT:
        raise SystemExit(f"--max-file-bytes ({args.max_file_bytes}) exceeds 2 GB hard limit")
    if args.max_folder_bytes > HARD_FOLDER_LIMIT:
        raise SystemExit(f"--max-folder-bytes ({args.max_folder_bytes}) exceeds 10 GB hard limit")

    pkg = json.loads(PKG_PATH.read_text(encoding="utf-8"))
    chat_cfg = pkg.get("model") or {}
    embed_cfg = pkg.get("embed_model") or {}
    chat_name = chat_cfg.get("file", "Qwen3.8-27B-UD-Q4_K_S.gguf")
    embed_name = embed_cfg.get("file", "bge-m3-Q8_0.gguf")

    chat_src = resolve_gguf(args.models_dir, chat_name, "qwen3.8", exclude_hint="bge-m3")
    embed_src = resolve_gguf(args.models_dir, embed_name, embed_cfg.get("id", "bge-m3"))

    if args.download:
        if embed_src is None:
            embed_src = args.models_dir / embed_name
            download_resumable(args.embed_url, embed_src)
        if chat_src is None:
            chat_src = args.models_dir / chat_name
            download_resumable(args.chat_url, chat_src)

    sources: list[tuple[str, Path, str]] = []
    if chat_src:
        sources.append(("chat", chat_src, chat_name))
    else:
        raise SystemExit(f"Chat model GGUF not found in {args.models_dir} (expected {chat_name}). Pass --download to fetch it.")
    if embed_src:
        sources.append(("embed", embed_src, embed_name))
    else:
        raise SystemExit(f"Embedding model GGUF not found in {args.models_dir} (expected {embed_name}). Pass --download to fetch it.")

    if args.out.exists():
        shutil.rmtree(args.out)
    staging = args.out / "_staging"
    staging.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    all_parts: list[tuple[Path, int, str]] = []

    for kind, src, canonical_name in sources:
        print(f"==> Processing {kind} model: {src.name} ({fmt_gb(src.stat().st_size)})")
        # Normalize filename to the canonical name expected by packages/aristo-agent/package.json
        norm_src = src
        full_sha, parts = split_and_hash(norm_src, staging, args.max_file_bytes)
        # Rename parts if source filename differed from canonical_name
        renamed_parts: list[tuple[Path, int, str]] = []
        for p, sz, psha in parts:
            if src.name != canonical_name:
                new_name = p.name.replace(src.name, canonical_name, 1)
                new_p = p.with_name(new_name)
                p.rename(new_p)
                p = new_p
            renamed_parts.append((p, sz, psha))
        manifest.append({
            "kind": kind,
            "filename": canonical_name,
            "size": src.stat().st_size,
            "sha256": full_sha,
            "parts": [p.name for p, _, _ in renamed_parts],
        })
        all_parts.extend(renamed_parts)

    # Pack parts into batch_01/, batch_02/, ... strictly <= max_folder_bytes
    batches: list[list[tuple[Path, int, str]]] = []
    cur_batch: list[tuple[Path, int, str]] = []
    cur_size = 0
    # Reserve 1 MB headroom in the last batch for helper scripts + checksums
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
            write_reassemble_helpers(bdir, manifest, part_hashes)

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
            print(f"    - {f.name:<40} {fmt_gb(fsz)}")

    print(f"\nOK: Ready for sanitization in {args.out}")


if __name__ == "__main__":
    main()
