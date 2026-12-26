#!/usr/bin/env bash
# Build Windows x64 portable bundles of Aristo (llama.cpp + qwen3.8-27b + bge-m3) on macOS.
#
# Outputs (split so model changes don't force re-uploading the whole bundle):
#   dist/Aristo-Windows-app.zip      code + Electron + llama.cpp Windows runtime
#   dist/Aristo-Windows-models.zip   resources/models/*.gguf only
#
# Usage:  ./scripts/build-windows.sh
#         BUILD_FORCE=1 ./scripts/build-windows.sh
#         LLAMA_CUDA=none ./scripts/build-windows.sh     # CPU-only runtime (default: cuda-12.4)
#         LLAMA_TAG=b13712 ./scripts/build-windows.sh    # pin llama.cpp release tag

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STASH="$ROOT/.build-stash"
CACHE_DIR="$ROOT/.build-cache"
APP_HASH_FILE="$CACHE_DIR/win-app.sha256"
MODELS_HASH_FILE="$CACHE_DIR/win-models.sha256"

LLAMA_CUDA="${LLAMA_CUDA:-cuda-12.4}"   # cuda-12.4 | cuda-13.5 | none
LLAMA_TAG="${LLAMA_TAG:-}"

APP_ZIP="$ROOT/dist/Aristo-Windows-app.zip"
MODELS_ZIP="$ROOT/dist/Aristo-Windows-models.zip"
SCRIPT_PATH="scripts/build-windows.sh"

[[ "$(uname)" == "Darwin" ]] || { echo "ERROR: this script must run on macOS." >&2; exit 1; }
mkdir -p "$CACHE_DIR"

resolve_llama_tag() {
  if [[ -n "$LLAMA_TAG" ]]; then echo "$LLAMA_TAG"; return; fi
  curl -fsSL -H "Accept: application/vnd.github+json" -H "User-Agent: aristo-build" \
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" \
    | python3 -c 'import json, re, sys
for r in json.load(sys.stdin):
    if re.match(r"^b\d+$", r.get("tag_name", "")):
        print(r["tag_name"]); sys.exit(0)
sys.exit("Could not find a b-numbered llama.cpp release tag")'
}

# ── Hashes ───────────────────────────────────────────────────────────────────
hash_files() { sort -u | tr '\n' '\0' | xargs -0 shasum -a 256 2>/dev/null | sort | shasum -a 256 | awk '{print $1}'; }

compute_app_hash() {
  local paths=(
    main.js preload.js
    api app components lib packages
    package.json package-lock.json
    next.config.js tailwind.config.js postcss.config.js
    jsconfig.json components.json
    resources/documents
    "$SCRIPT_PATH"
  )
  local existing=()
  local p
  for p in "${paths[@]}"; do [[ -e "$p" ]] && existing+=("$p"); done
  [[ ${#existing[@]} -gt 0 ]] || { echo "EMPTY"; return; }
  find "${existing[@]}" -type f 2>/dev/null | hash_files
}

compute_models_hash() {
  # Name + size of *.gguf files in resources/models (fast, avoids hashing 18 GB).
  find resources/models -maxdepth 1 -type f -name '*.gguf' -exec stat -f '%N:%z' {} + 2>/dev/null | sort | shasum -a 256 | awk '{print $1}'
}

APP_HASH=$(compute_app_hash)
MODELS_HASH=$(compute_models_hash)

is_fresh() {
  local hash_file=$1 expected=$2 zip=$3
  [[ -f "$hash_file" && -f "$zip" && "$expected" == "$(cat "$hash_file")" ]]
}

APP_FRESH=false
MODELS_FRESH=false
is_fresh "$APP_HASH_FILE"    "$APP_HASH"    "$APP_ZIP"    && APP_FRESH=true
is_fresh "$MODELS_HASH_FILE" "$MODELS_HASH" "$MODELS_ZIP" && MODELS_FRESH=true

if [[ "${BUILD_FORCE:-}" == "1" ]]; then
  echo "==> BUILD_FORCE=1 — forcing both rebuilds"
  APP_FRESH=false
  MODELS_FRESH=false
fi

if [[ "$APP_FRESH" == "true" && "$MODELS_FRESH" == "true" ]]; then
  echo "✓ Both bundles up-to-date"
  printf "    %s  (%s)\n" "$APP_ZIP"    "$(du -sh "$APP_ZIP"    | cut -f1)"
  printf "    %s  (%s)\n" "$MODELS_ZIP" "$(du -sh "$MODELS_ZIP" | cut -f1)"
  echo "  Force rebuild with: BUILD_FORCE=1 $0"
  exit 0
fi

TAG=$(resolve_llama_tag)
echo "==> Build plan (llama.cpp $TAG, backend=$LLAMA_CUDA):"
echo "    app    zip: $([ "$APP_FRESH"    = "true" ] && echo "skip (fresh)" || echo "REBUILD")"
echo "    models zip: $([ "$MODELS_FRESH" = "true" ] && echo "skip (fresh)" || echo "REBUILD")"

# ── Cleanup on exit ──────────────────────────────────────────────────────────
restore() {
  local code=$?
  echo
  echo "==> Restoring local state..."
  if [[ -d "$STASH/llama-local" ]]; then
    rm -rf resources/llama
    mv "$STASH/llama-local" resources/llama
  fi
  rm -rf "$STASH"
  if [[ $code -eq 0 ]]; then echo "    done"; else echo "    done (build failed with exit $code)"; fi
}
trap restore EXIT

# ── 1. Stash local macOS llama runtime ───────────────────────────────────────
echo "==> [1/4] Stashing local resources/llama"
mkdir -p "$STASH"
if [[ -d resources/llama ]]; then
  mv resources/llama "$STASH/llama-local"
fi
mkdir -p resources/llama

# ── 2. Fetch Windows llama.cpp runtime ───────────────────────────────────────
echo "==> [2/4] Fetching Windows llama.cpp runtime ($TAG, $LLAMA_CUDA)"
if [[ "$LLAMA_CUDA" == "none" ]]; then
  BIN_ASSET="llama-${TAG}-bin-win-cpu-x64.zip"
else
  BIN_ASSET="llama-${TAG}-bin-win-${LLAMA_CUDA}-x64.zip"
fi
BIN_ZIP="$CACHE_DIR/$BIN_ASSET"
BIN_URL="https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/${BIN_ASSET}"

if [[ -f "$BIN_ZIP" ]] && unzip -t "$BIN_ZIP" >/dev/null 2>&1; then
  echo "    using cached $BIN_ZIP"
else
  echo "    downloading $BIN_URL ..."
  curl -L --fail -o "$BIN_ZIP" "$BIN_URL"
fi
unzip -j -o "$BIN_ZIP" "*llama-server.exe" "*.dll" -d resources/llama/ >/dev/null 2>&1 || true

if [[ "$LLAMA_CUDA" != "none" ]]; then
  CUDART_ASSET="cudart-llama-bin-win-${LLAMA_CUDA}-x64.zip"
  CUDART_ZIP="$CACHE_DIR/${TAG}-${CUDART_ASSET}"
  CUDART_URL="https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/${CUDART_ASSET}"
  if [[ -f "$CUDART_ZIP" ]] && unzip -t "$CUDART_ZIP" >/dev/null 2>&1; then
    echo "    using cached $CUDART_ZIP"
  else
    echo "    downloading $CUDART_URL ..."
    curl -L --fail -o "$CUDART_ZIP" "$CUDART_URL"
  fi
  unzip -j -o "$CUDART_ZIP" "*.dll" -d resources/llama/ >/dev/null 2>&1 || true
fi

[[ -f resources/llama/llama-server.exe ]] \
  || { echo "ERROR: llama-server.exe was not extracted." >&2; exit 1; }
echo "    $(du -sh resources/llama | cut -f1) total, $(ls resources/llama/*.dll 2>/dev/null | wc -l | tr -d ' ') DLLs"

# ── 3. Build win-unpacked ────────────────────────────────────────────────────
echo "==> [3/4] Building win-unpacked (electron-builder --dir)"
rm -rf dist
npx next build >/dev/null 2>&1
npx electron-builder --win --x64 --dir 2>&1 | grep -E "•|warning|error" || true

[[ -d dist/win-unpacked ]] || { echo "ERROR: dist/win-unpacked was not produced." >&2; exit 1; }

# ── 4. Zip selectively ───────────────────────────────────────────────────────
echo "==> [4/4] Creating zip(s)"

if [[ "$APP_FRESH" != "true" ]]; then
  echo "    app zip..."
  rm -f "$APP_ZIP"
  ( cd dist && zip -r0 -q "$(basename "$APP_ZIP")" win-unpacked -x "win-unpacked/resources/models/*" )
  echo "$APP_HASH" > "$APP_HASH_FILE"
  echo "      $(du -sh "$APP_ZIP" | cut -f1)"
fi

if [[ "$MODELS_FRESH" != "true" ]]; then
  echo "    models zip (GGUF)..."
  rm -f "$MODELS_ZIP"
  mkdir -p dist/win-unpacked/resources/models
  cp -f resources/models/*.gguf dist/win-unpacked/resources/models/ 2>/dev/null || true
  ( cd dist && zip -r0 -q "$(basename "$MODELS_ZIP")" win-unpacked/resources/models )
  echo "$MODELS_HASH" > "$MODELS_HASH_FILE"
  echo "      $(du -sh "$MODELS_ZIP" | cut -f1)"
fi

echo
echo "✓ Build complete"
[[ -f "$APP_ZIP"    ]] && echo "  $APP_ZIP    ($(du -sh "$APP_ZIP"    | cut -f1))"
[[ -f "$MODELS_ZIP" ]] && echo "  $MODELS_ZIP ($(du -sh "$MODELS_ZIP" | cut -f1))"
echo
echo "On Windows: extract BOTH zips into the same folder, then run"
echo "            win-unpacked/Aristo.exe"
