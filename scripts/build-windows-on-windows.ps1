<#
.SYNOPSIS
  Build a Windows x64 air-gapped bundle of Aristo, natively ON Windows.

.DESCRIPTION
  Produces (under dist\):
    Aristo-Windows-app.zip      code + Electron + ollama runtime (NO models)
    Aristo-Windows-models.zip   resources\models only
  ...and, when the models zip exceeds GitHub Releases' 2 GB/file limit, splits
  it into Aristo-Windows-models.zip.partNN for upload.

  Why this exists (vs scripts\build-windows.sh): that script is a macOS
  cross-build. On macOS `npm install` only fetches the macOS @napi-rs/canvas
  native binary, so the Windows .exe shipped a Mac binary that Windows can't
  load -> pdf-parse threw at startup -> the API server died -> no window.
  Building natively on Windows makes `npm install` pull
  @napi-rs/canvas-win32-x64-msvc, so PDF support (and the app) actually work.
  No VC++ Redistributable is required on the target: ollama + canvas import
  only the Universal CRT, which ships with Windows 10/11.

  On the TARGET (air-gapped) machine:
    1. extract Aristo-Windows-app.zip into a folder
    2. if the models zip was split: reassemble the parts (see final output),
       then extract Aristo-Windows-models.zip into the SAME folder
    3. run win-unpacked\Aristo.exe

.PARAMETER Force
  Re-zip even if dist\*.zip already exist.

.PARAMETER RefreshOllama
  Re-download the Windows ollama runtime even if it is cached.

.PARAMETER SplitSizeMB
  Max size of each models-zip part. Default 1900 (under GitHub's 2 GB limit).
  Set to 0 to disable splitting.

.PARAMETER OllamaUrl
  Override the ollama Windows runtime URL (pin a version for reproducibility).

.EXAMPLE
  pwsh -File scripts\build-windows-on-windows.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build-windows-on-windows.ps1 -Force
#>
[CmdletBinding()]
param(
  [switch]$Force,
  [switch]$RefreshOllama,
  [switch]$SkipModels, # NEW distribution: installer only — models ship as per-model
                       # release assets built by scripts/package-model-assets.py;
                       # the operator extracts chosen model zip(s) + the core
                       # (bge-m3) zip into resources\models after install.
  [switch]$Portable,   # build portable app+models zips instead of an NSIS installer
  # NVIDIA GPU runtime to ship inside the bundled ollama (lib\ollama\cuda_*).
  # 'cuda_v12' (default) works with older drivers too; 'none' = CPU-only bundle
  # (the old behaviour). AMD ROCm/HIP is never shipped. Both CUDA sets together
  # are ~2 GB, too close to GitHub's 2 GB/file limit for the installer.
  [ValidateSet('none', 'cuda_v12', 'cuda_v13')] [string]$Cuda = 'cuda_v12',
  [int]$SplitSizeMB = 1900,
  [string]$OllamaUrl = 'https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # IWR's progress bar cripples download speed on PS 5.1

# ── Paths ─────────────────────────────────────────────────────────────────────
$Root      = Split-Path -Parent $PSScriptRoot
$Dist      = Join-Path $Root 'dist'
$Unpacked  = Join-Path $Dist 'win-unpacked'
$CacheDir  = Join-Path $Root '.build-cache'
$Resources = Join-Path $Root 'resources'
$ModelsDir = Join-Path $Resources 'models'
$DocsDir   = Join-Path $Resources 'documents'
$OllamaDir = Join-Path $Resources 'ollama'
$PkgDir    = Join-Path $Root 'packages\aristo-agent'
$AppZip    = Join-Path $Dist 'Aristo-Windows-app.zip'
$ModelsZip = Join-Path $Dist 'Aristo-Windows-models.zip'
$OllamaZip = Join-Path $CacheDir 'ollama-windows-amd64.zip'

function Info($m) { Write-Host "==> $m" -ForegroundColor Cyan }
function Ok  ($m) { Write-Host "    $m" -ForegroundColor Green }
function Warn($m) { Write-Host "WARNING: $m" -ForegroundColor Yellow }
function Die ($m) { Write-Host "ERROR: $m" -ForegroundColor Red; exit 1 }

# ── Helpers ───────────────────────────────────────────────────────────────────

# Create a STORED (uncompressed) zip. Store, not deflate: model blobs are
# incompressible gguf, so deflate just burns CPU. Uses .NET ZipArchive directly
# (not Compress-Archive, which throws "Stream was too long" on >2 GB entries);
# ZipArchive enables Zip64 automatically for the multi-GB model blob.
function New-StoredZip {
  param(
    [Parameter(Mandatory)] [string]   $OutFile,
    [Parameter(Mandatory)] [string]   $SourceDir,   # directory to walk
    [string]                          $ArcPrefix,   # path prefix inside the zip
    [string[]]                        $ExcludeDirs = @(),  # absolute paths to skip
    [string[]]                        $IncludeFiles = $null  # if set: zip ONLY these files (under SourceDir)
  )
  Add-Type -AssemblyName System.IO.Compression | Out-Null
  if (Test-Path $OutFile) { Remove-Item $OutFile -Force }
  $src = (Resolve-Path $SourceDir).Path.TrimEnd('\')
  $fs  = [System.IO.File]::Open($OutFile, [System.IO.FileMode]::Create)
  $zip = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create)
  $files = if ($null -ne $IncludeFiles) { $IncludeFiles | ForEach-Object { Get-Item -LiteralPath $_ } }
           else { Get-ChildItem -LiteralPath $src -Recurse -File }
  try {
    $files | ForEach-Object {
      $full = $_.FullName
      foreach ($ex in $ExcludeDirs) {
        if ($full.StartsWith($ex, [System.StringComparison]::OrdinalIgnoreCase)) { return }
      }
      $rel   = $full.Substring($src.Length).TrimStart('\', '/') -replace '\\', '/'
      $entry = if ($ArcPrefix) { "$ArcPrefix/$rel" } else { $rel }
      $e   = $zip.CreateEntry($entry, [System.IO.Compression.CompressionLevel]::NoCompression)
      $out = $e.Open()
      $in  = [System.IO.File]::OpenRead($full)
      try { $in.CopyTo($out, 1MB) } finally { $in.Dispose(); $out.Dispose() }
    }
  } finally { $zip.Dispose(); $fs.Dispose() }
}

# Split a file into zero-padded .partNN chunks for GitHub's 2 GB/file limit.
function Split-IntoParts {
  param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][int]$ChunkMB)
  $chunk = [int64]$ChunkMB * 1MB
  $parts = @()
  $in = [System.IO.File]::OpenRead($Path)
  try {
    $buf = New-Object byte[] (4MB)
    $idx = 0
    while ($true) {
      $partPath = "{0}.part{1:D2}" -f $Path, $idx
      $out = [System.IO.File]::Open($partPath, [System.IO.FileMode]::Create)
      $written = [int64]0
      try {
        while ($written -lt $chunk) {
          $want = [int][math]::Min($buf.Length, $chunk - $written)
          $read = $in.Read($buf, 0, $want)
          if ($read -le 0) { break }
          $out.Write($buf, 0, $read)
          $written += $read
        }
      } finally { $out.Dispose() }
      if ($written -eq 0) { Remove-Item $partPath -Force; break }
      $parts += $partPath
      $idx++
      if ($in.Position -ge $in.Length) { break }
    }
  } finally { $in.Dispose() }
  return $parts
}

function Get-SizeStr($path) {
  if (-not (Test-Path $path)) { return 'missing' }
  $mb = (Get-Item $path).Length / 1MB
  if ($mb -ge 1024) { '{0:N2} GB' -f ($mb / 1024) } else { '{0:N0} MB' -f $mb }
}

# electron-builder downloads a "winCodeSign" helper and extracts it; that archive
# contains macOS symlinks whose extraction on Windows needs admin / Developer Mode
# (else: "Cannot create symbolic link: A required privilege is not held"). We don't
# sign and don't need the darwin/linux parts, so pre-seed the cache WITHOUT them so
# electron-builder finds a complete dir and skips its own (failing) extraction.
# Idempotent and best-effort. Version is pinned by electron-builder; bump if it changes.
function Initialize-WinCodeSignCache {
  param([string]$Version = '2.6.0')
  $cacheRoot = Join-Path $env:LOCALAPPDATA 'electron-builder\Cache\winCodeSign'
  $dst = Join-Path $cacheRoot "winCodeSign-$Version"
  if (Test-Path (Join-Path $dst 'windows-10')) { Ok 'winCodeSign cache already present'; return }
  $z = Join-Path $Root 'node_modules\7zip-bin\win\x64\7za.exe'
  if (-not (Test-Path $z)) { Warn 'bundled 7za not found; skipping winCodeSign pre-seed'; return }
  $arc = Join-Path $cacheRoot "winCodeSign-$Version.7z"
  $url = "https://github.com/electron-userland/electron-builder-binaries/releases/download/winCodeSign-$Version/winCodeSign-$Version.7z"
  try {
    New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
    if (-not (Test-Path $arc)) { Ok 'fetching winCodeSign helper'; Invoke-WebRequest -Uri $url -OutFile $arc }
    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
    & $z x $arc "-o$dst" '-x!darwin' '-x!linux' -y | Out-Null
    if ($LASTEXITCODE -eq 0 -and (Test-Path (Join-Path $dst 'windows-10'))) {
      Ok 'winCodeSign cache seeded (no symlinks)'
    } else {
      Warn 'winCodeSign pre-seed failed; electron-builder will extract it itself (may need admin/Developer Mode).'
    }
  } catch {
    Warn "winCodeSign pre-seed error: $($_.Exception.Message)"
  }
}

# ── Pre-flight ────────────────────────────────────────────────────────────────
if ($env:OS -ne 'Windows_NT') { Die 'This script must run on Windows. For a macOS cross-build use scripts/build-windows.sh.' }
foreach ($exe in 'node', 'npm', 'npx') {
  if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { Die "$exe was not found on PATH." }
}
New-Item -ItemType Directory -Force -Path $CacheDir, $Dist | Out-Null

if (-not $Force -and (Test-Path $AppZip) -and (Test-Path $ModelsZip)) {
  Info 'Bundles already exist (use -Force to rebuild):'
  Ok ("{0}  ({1})" -f $AppZip,    (Get-SizeStr $AppZip))
  Ok ("{0}  ({1})" -f $ModelsZip, (Get-SizeStr $ModelsZip))
  exit 0
}

# Free space (build needs ~15 GB headroom for node_modules + dist + zips).
$drive = (Get-Item $Root).PSDrive
$freeGB = [math]::Floor($drive.Free / 1GB)
if ($freeGB -lt 15) { Warn "only ${freeGB} GB free on $($drive.Name): — build needs ~15 GB headroom." }

# Agent package must exist and be wired into electron-builder "files", or the
# app will boot but every question returns 503 (no fallback by design).
if (-not (Test-Path (Join-Path $PkgDir 'package.json'))) { Die "agent package missing: $PkgDir" }
$buildCfg = (Get-Content (Join-Path $Root 'package.json') -Raw | ConvertFrom-Json).build
if (-not ($buildCfg.files -contains 'packages/**/*')) {
  Die 'package.json build.files is missing "packages/**/*" — the agent package would not be bundled. Add it and re-run.'
}
$pkgJson  = Get-Content (Join-Path $PkgDir 'package.json') -Raw | ConvertFrom-Json
$modelId  = $pkgJson.model.id
# The agent ALSO uses an embedding model (semantic-retrieval supplement) declared in
# the package's `embed_model` block. It is a SECOND model the bundle must ship — the
# app hardcodes nothing, so if it isn't staged the semantic feature silently no-ops.
$embedId  = $pkgJson.embed_model.id

# Confirm a model id has a staged manifest in resources\models; Warn (don't Die) if not.
function Test-ModelStaged {
  param([string]$Id, [string]$Kind)
  if (-not $Id) { return }
  $n, $t = $Id -split ':', 2
  if (-not $t) { $t = 'latest' }
  $mf = Join-Path $ModelsDir ("manifests\registry.ollama.ai\library\{0}\{1}" -f $n, $t)
  if (Test-Path $mf) { Ok ("{0} model staged: {1}" -f $Kind, $Id) }
  else {
    Warn "$Kind model '$Id' not found in resources\models (looked for $mf)."
    Warn "  Stage it with: OLLAMA_MODELS=$ModelsDir ollama pull $Id"
  }
}

# Staged runtime resources (gitignored — must be present locally before building).
if (-not (Test-Path $DocsDir) -or -not (Get-ChildItem $DocsDir -File -Recurse -ErrorAction SilentlyContinue)) {
  Warn "resources\documents is empty — the bundle will ship with NO documents to answer from."
}
if (-not (Test-Path (Join-Path $ModelsDir 'blobs'))) { Die "no model store at $ModelsDir (need blobs\ + manifests\)." }
Test-ModelStaged -Id $modelId -Kind 'agent'       # required: no model => every question 503-degrades
Test-ModelStaged -Id $embedId -Kind 'embedding'   # supplement: missing => semantic retrieval no-ops
# Alternate agentic models (package agentic_models): selectable in the UI — a missing
# one just won't load when picked, but ship what the package declares (NOTE: the Z4
# candidates qwen3:30b-a3b + gemma4:26b-a4b-it-qat add ~35GB to the bundle).
foreach ($altId in @($pkgJson.agentic_models)) {
  if ($altId -and $altId -ne $modelId) { Test-ModelStaged -Id $altId -Kind 'agentic-alt' }
}

# The model store ships ONLY the models the agent package names (model.id,
# embed_model, agentic_models, gpu_model) that are staged locally: their manifests
# plus the blobs those manifests reference. Anything else pulled into
# resources\models (experiments, models dropped from the menu) stays out.
function Get-ModelStoreFiles {
  param([string[]]$Ids)
  $files = New-Object System.Collections.Generic.List[string]
  $seen  = @{}
  foreach ($id in ($Ids | Where-Object { $_ } | Select-Object -Unique)) {
    $n, $t = $id -split ':', 2
    if (-not $t) { $t = 'latest' }
    $mf = Join-Path $ModelsDir ("manifests\registry.ollama.ai\library\{0}\{1}" -f $n, $t)
    if (-not (Test-Path $mf)) { continue }
    $files.Add($mf)
    $m = Get-Content $mf -Raw | ConvertFrom-Json
    foreach ($d in @($m.config.digest) + @($m.layers | ForEach-Object { $_.digest })) {
      if (-not $d -or $seen.ContainsKey($d)) { continue }
      $seen[$d] = $true
      $blob = Join-Path $ModelsDir ("blobs\" + ($d -replace ':', '-'))
      if (-not (Test-Path $blob)) { Die "model '$id': blob $d is missing from resources\models\blobs." }
      $files.Add($blob)
    }
    Ok ("model store: {0}" -f $id)
  }
  return ,$files.ToArray()
}
$shipIds = @($modelId, $embedId) + @($pkgJson.agentic_models) + @($pkgJson.gpu_model.id)

Info "Build plan: model='$modelId', embed='$embedId', gpu='$($pkgJson.gpu_model.id)', cuda='$Cuda', docs='$DocsDir', out='$Dist'"

# ── 1. Windows ollama runtime (CPU-only) ──────────────────────────────────────
Info '[1/5] Preparing Windows ollama runtime'
if ($RefreshOllama -or -not (Test-Path $OllamaZip)) {
  Ok "downloading $OllamaUrl"
  Invoke-WebRequest -Uri $OllamaUrl -OutFile $OllamaZip
} else {
  Ok "using cached $OllamaZip"
}
# Extract ollama.exe, vc_redist, and lib\ollama: the CPU backends always, plus the
# ONE CUDA runtime chosen by -Cuda (so a machine with an NVIDIA GPU, e.g. a 24 GB
# card running the package's gpu_model, uses it). ROCm/HIP and the other CUDA
# set are skipped — GPU blobs are huge.
New-Item -ItemType Directory -Force -Path $OllamaDir | Out-Null
# Drop CUDA sets left from an earlier build with a different -Cuda choice.
Get-ChildItem (Join-Path $OllamaDir 'lib\ollama') -Directory -Filter 'cuda_*' -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -ne $Cuda } | Remove-Item -Recurse -Force
Add-Type -AssemblyName System.IO.Compression.FileSystem | Out-Null
$zip = [System.IO.Compression.ZipFile]::OpenRead($OllamaZip)
try {
  $gpu = @('*cuda*', '*cublas*', '*cudart*', '*rocm*', '*hip*', '*roc*')
  foreach ($e in $zip.Entries) {
    if ($e.FullName.EndsWith('/')) { continue }
    $n = $e.FullName
    $keep = ($n -eq 'ollama.exe') -or ($n -eq 'vc_redist.x64.exe') -or ($n -like 'lib/ollama/*')
    if (-not $keep) { continue }
    $isGpu = $false; foreach ($g in $gpu) { if ($n -like $g) { $isGpu = $true; break } }
    if ($isGpu -and -not ($Cuda -ne 'none' -and $n -like "lib/ollama/$Cuda/*")) { continue }
    $dest = Join-Path $OllamaDir ($n -replace '/', '\')
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dest, $true)
  }
} finally { $zip.Dispose() }
if (-not (Test-Path (Join-Path $OllamaDir 'ollama.exe'))) { Die 'ollama.exe was not extracted — check the runtime URL.' }
Ok ("ollama runtime: {0}" -f (Get-SizeStr (Join-Path $OllamaDir 'ollama.exe')))
if ($Cuda -ne 'none') {
  if (-not (Test-Path (Join-Path $OllamaDir "lib\ollama\$Cuda"))) { Die "-Cuda $Cuda was requested but lib/ollama/$Cuda is not in the ollama zip." }
  Ok "NVIDIA GPU runtime included: $Cuda"
} else { Ok 'CPU-only runtime (no CUDA)' }

# ── 2. Install dependencies (pulls the Windows canvas binary) ──────────────────
Info '[2/5] npm install (fetches @napi-rs/canvas-win32-x64-msvc)'
Push-Location $Root
try {
  npm install --no-audit --no-fund
  if ($LASTEXITCODE -ne 0) { Die 'npm install failed.' }

  # ── 3. Next.js static export + electron-builder (unpacked) ─────────────────
  Info '[3/5] next build'
  npx next build
  if ($LASTEXITCODE -ne 0) { Die 'next build failed.' }

  Initialize-WinCodeSignCache   # avoid the symlink-privilege failure on locked-down Windows
  if (Test-Path $Unpacked) { Remove-Item $Unpacked -Recurse -Force }
  if ($Portable) {
    Info '[4/5] electron-builder --win --x64 --dir (portable)'
    npx electron-builder --win --x64 --dir
  } else {
    Info '[4/5] electron-builder --win --x64 (NSIS installer)'
    Get-ChildItem $Dist -Filter 'Aristo-Setup-*.exe' -ErrorAction SilentlyContinue | Remove-Item -Force
    npx electron-builder --win --x64
  }
  if ($LASTEXITCODE -ne 0) { Die 'electron-builder failed.' }
} finally { Pop-Location }

if (-not (Test-Path $Unpacked)) { Die "dist\win-unpacked was not produced." }

# ── 3b. Regression guards (the two bugs this script exists to prevent) ─────────
Info 'Verifying the bundle'
$canvas = Get-ChildItem -Path (Join-Path $Unpacked 'resources\app.asar.unpacked') -Recurse -Filter 'skia.win32-x64-msvc.node' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $canvas) { Die 'canvas Windows binary (skia.win32-x64-msvc.node) is NOT in the bundle — PDF support and startup would break. Was this built on Windows?' }
Ok "canvas win32 binary present: $($canvas.FullName.Substring($Unpacked.Length+1))"
# Agent package travels inside app.asar; confirm the asar exists and is non-trivial.
$asar = Join-Path $Unpacked 'resources\app.asar'
if (-not (Test-Path $asar)) { Die 'resources\app.asar missing from the bundle.' }
Ok ("app.asar present: {0}" -f (Get-SizeStr $asar))

# ── 4. Zip: app (no models) + models, split models for GitHub ─────────────────
# ---- Package & split for GitHub's 2 GB/file limit ----
if ($Portable) {
  Info '[5/5] Creating portable zip(s)'
  Ok 'app zip (no models)...'
  New-StoredZip -OutFile $AppZip -SourceDir $Unpacked -ArcPrefix 'win-unpacked'
  Ok ("{0}  ({1})" -f (Split-Path $AppZip -Leaf), (Get-SizeStr $AppZip))
  Ok 'models zip...'
  New-StoredZip -OutFile $ModelsZip -SourceDir $ModelsDir -ArcPrefix 'win-unpacked/resources/models' -IncludeFiles (Get-ModelStoreFiles $shipIds)
  Ok ("{0}  ({1})" -f (Split-Path $ModelsZip -Leaf), (Get-SizeStr $ModelsZip))
  $parts = @()
  if ($SplitSizeMB -gt 0 -and (Get-Item $ModelsZip).Length -gt ([int64]$SplitSizeMB * 1MB)) {
    Ok ("splitting models zip into <{0} MB parts..." -f $SplitSizeMB)
    Get-ChildItem -Path $Dist -Filter 'Aristo-Windows-models.zip.part*' -ErrorAction SilentlyContinue | Remove-Item -Force
    $parts = Split-IntoParts -Path $ModelsZip -ChunkMB $SplitSizeMB
    foreach ($p in $parts) { Ok ("  {0}  ({1})" -f (Split-Path $p -Leaf), (Get-SizeStr $p)) }
  }
  Write-Host ''
  Write-Host 'Build complete (portable)' -ForegroundColor Green
  Ok ("{0}  ({1})" -f $AppZip,    (Get-SizeStr $AppZip))
  Ok ("{0}  ({1})" -f $ModelsZip, (Get-SizeStr $ModelsZip))
  Write-Host ''
  Write-Host 'On the target: extract the app zip, (reassemble &) extract the models zip into the SAME folder, then run win-unpacked\Aristo.exe' -ForegroundColor Cyan
}
else {
  Info '[5/5] Building model parts for the installer'
  $setup = Get-ChildItem $Dist -Filter 'Aristo-Setup-*.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $setup) { Die 'NSIS installer (Aristo-Setup-*.exe) was not produced.' }
  Ok ("installer: {0}  ({1})" -f $setup.Name, (Get-SizeStr $setup.FullName))
  if ($SkipModels) {
    Write-Host ''
    Write-Host 'Build complete (installer, NO models — standalone distribution)' -ForegroundColor Green
    Write-Host 'Release / install:' -ForegroundColor Cyan
    Write-Host ("  - Upload {0} plus the per-model assets from scripts/package-model-assets.py" -f $setup.Name)
    Write-Host '    (Aristo-model-<name>.zip[.partNN] + Aristo-model-core-embeddings.zip + .sha256).'
    Write-Host '  - Operator: run the installer, then extract the CORE zip and the chosen'
    Write-Host '    model zip(s) into <install>esources\models and restart Aristo.'
    Write-Host '    The model picker shows all menu models; uninstalled ones are greyed.'
    return
  }
  # Model store -> stored zip (entries: blobs/.., manifests/..), then split into the
  # parts the installer assembles next to itself. Always split so part00 exists.
  Ok 'model zip (store)...'
  New-StoredZip -OutFile $ModelsZip -SourceDir $ModelsDir -ArcPrefix '' -IncludeFiles (Get-ModelStoreFiles $shipIds)
  $chunk = if ($SplitSizeMB -gt 0) { $SplitSizeMB } else { 1900 }
  Ok ("splitting model zip into <{0} MB parts..." -f $chunk)
  Get-ChildItem -Path $Dist -Filter 'Aristo-Windows-models.zip.part*' -ErrorAction SilentlyContinue | Remove-Item -Force
  $parts = Split-IntoParts -Path $ModelsZip -ChunkMB $chunk
  Remove-Item $ModelsZip -Force   # ship only the parts
  foreach ($p in $parts) { Ok ("  {0}  ({1})" -f (Split-Path $p -Leaf), (Get-SizeStr $p)) }
  Write-Host ''
  Write-Host 'Build complete (installer)' -ForegroundColor Green
  Ok ("{0}  ({1})" -f $setup.Name, (Get-SizeStr $setup.FullName))
  Ok ("model parts: {0}" -f $parts.Count)
  Write-Host ''
  Write-Host 'Release / install:' -ForegroundColor Cyan
  Write-Host '  - Upload to the SAME GitHub release:'
  Write-Host ("      {0}" -f $setup.Name)
  Write-Host '      Aristo-Windows-models.zip.part00, .part01, ...'
  Write-Host '  - The user downloads ALL of them into ONE folder and runs the installer.'
  Write-Host '    It assembles the model parts and installs Aristo (model + app) with a'
  Write-Host '    desktop + Start Menu shortcut and an uninstaller.'
}
