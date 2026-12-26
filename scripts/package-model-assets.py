#!/usr/bin/env python3
"""Build STANDALONE GGUF model release assets for Aristo (llama.cpp).

Distribution layout: the Aristo installer ships with the bundled llama.cpp
runtime and NO model weights. Two standalone GGUF assets ship on the GitHub
release:
  1. Aristo-model-qwen3.8-27b.zip[.partNN]  — the single chat model (GGUF)
  2. Aristo-model-core-embeddings.zip       — bge-m3 embedding model (GGUF)

Each zip stores the `.gguf` file(s) at its root, so extracting into
`<install dir>/resources/models` installs the model directly.

Usage (from the repo root; GGUF files must be present in MODELS_DIR):
    python3 scripts/package-model-assets.py
    MODELS_DIR=/path/to/gguf-models python3 scripts/package-model-assets.py

Outputs to dist/: Aristo-model-*.zip (+ .sha256 sidecars).
Zips over 1.9 GB are split with `split -b 1900m` into .partNN files (GitHub's
2 GB/asset limit); `cat *.part* > file.zip` (or `cmd /c copy /b ...`) rejoins.
"""

import hashlib
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "resources" / "models"))
DIST = ROOT / "dist"
SPLIT_BYTES = 1900 * 1024 * 1024  # < GitHub's 2 GB asset cap


def resolve_gguf_files(configured_file: str | None, hint: str, exclude_hint: str = "") -> list[Path]:
    """Resolve one GGUF model (including all shards if split) inside MODELS_DIR."""
    if not MODELS_DIR.exists():
        raise SystemExit(f"MODELS_DIR does not exist: {MODELS_DIR}")

    primary: Path | None = None
    if configured_file:
        cand = MODELS_DIR / configured_file
        if cand.is_file():
            primary = cand

    if primary is None:
        hint_lc = hint.lower()
        excl_lc = exclude_hint.lower()
        for p in sorted(MODELS_DIR.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".gguf":
                continue
            name_lc = p.name.lower()
            if "mmproj" in name_lc:
                continue
            if excl_lc and excl_lc in name_lc:
                continue
            shard = re.search(r"-(\d{5})-of-\d{5}\.gguf$", name_lc)
            if shard and shard.group(1) != "00001":
                continue
            if hint_lc in name_lc:
                primary = p
                break

    if primary is None:
        raise SystemExit(
            f"model matching '{configured_file or hint}' not found in {MODELS_DIR}"
        )

    # Include sibling shards if this is a split GGUF (-00001-of-NNNNN.gguf).
    m = re.match(r"^(.*)-\d{5}-of-\d{5}\.gguf$", primary.name, re.IGNORECASE)
    if m:
        prefix = m.group(1).lower() + "-"
        return sorted(
            p for p in MODELS_DIR.iterdir()
            if p.is_file() and p.name.lower().startswith(prefix) and p.suffix.lower() == ".gguf"
        )
    return [primary]


def safe_name(model_id: str) -> str:
    return model_id.replace("/", "_").replace(":", "-")


def build_zip(files: list[Path], out_name: str) -> Path:
    DIST.mkdir(exist_ok=True)
    out = DIST / out_name
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # GGUF is incompressible
        for f in files:
            z.write(f, f.name)
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finalize(out: Path) -> None:
    (out.with_suffix(out.suffix + ".sha256")).write_text(f"{sha256(out)}  {out.name}\n")
    size = out.stat().st_size
    if size > SPLIT_BYTES:
        subprocess.run(["split", "-b", "1900m", str(out), str(out) + ".part"], check=True)
        out.unlink()
        parts = sorted(DIST.glob(out.name + ".part*"))
        print(f"  {out.name}: {size/1e9:.2f} GB → {len(parts)} parts (<2GB each)")
    else:
        print(f"  {out.name}: {size/1e9:.2f} GB")


def main() -> None:
    pkg = json.loads((ROOT / "packages" / "aristo-agent" / "package.json").read_text())
    model_cfg = pkg.get("model") or {}
    embed_cfg = pkg.get("embed_model") or {}
    model_id = model_cfg.get("id", "qwen3.8-27b")
    embed_id = embed_cfg.get("id", "bge-m3")

    print(f"models dir: {MODELS_DIR}")
    print(f"chat model: {model_id} | embed model: {embed_id}")

    try:
        chat_files = resolve_gguf_files(model_cfg.get("file"), "qwen3.8", exclude_hint=embed_id)
        out = build_zip(chat_files, f"Aristo-model-{safe_name(model_id)}.zip")
        finalize(out)
    except SystemExit as e:
        print(f"  SKIP {model_id}: {e}")

    if embed_id:
        try:
            embed_files = resolve_gguf_files(embed_cfg.get("file"), embed_id)
            out = build_zip(embed_files, "Aristo-model-core-embeddings.zip")
            finalize(out)
        except SystemExit as e:
            print(f"  SKIP core ({embed_id}): {e}")

    print("done — upload dist/Aristo-model-* as release assets "
          "(end user: extract into resources\\models)")


if __name__ == "__main__":
    main()
