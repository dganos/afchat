<#
.SYNOPSIS
  Provision a turnkey Aristo (qwen4-lite + bge-m3) test environment on a
  Windows machine with an NVIDIA RTX A5000 (24 GB VRAM) and 32 GB RAM -
  e.g. an HP Z4 G4 workstation or cloud Windows L4 VM.

.DESCRIPTION
  1. Checks GPU (nvidia-smi), CPU, RAM, disk space (~60 GB recommended), Node.js, and Python 3.10+.
  2. Installs/verifies Python packages required by engines\qwen4-lite\server
     (numpy, fastapi, uvicorn, tiktoken, pydantic).
  3. Downloads ggml-org/llama.cpp Windows runtime into resources\llama\ (for bge-m3 CPU embeddings on :11436)
     and bge-m3-Q8_0.gguf (~635 MB) into resources\models\.
  4. Checks engines\qwen4-lite\board\build-win\q4gpu.dll; if missing and MSVC+CUDA are installed,
     invokes engines\qwen4-lite\board\build-win.ps1 automatically.
  5. Checks resources\models\qwen4\ for .q4w, .q4t, .q4df, and tokenizer files (prints clear instructions if absent).
  6. Installs Node dependencies (npm install), builds the UI (next build), and seeds a sample doc if empty.
  7. Optionally runs the automated end-to-end verification suite (-Verify).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup-win-a5000-test-env.ps1 -Verify
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup-win-a5000-test-env.ps1 -Cuda none -SkipBuild
#>
[CmdletBinding()]
param(
  [ValidateSet('cuda-12.4', 'cuda-13.5', 'none')] [string]$Cuda = 'none',
  [string]$LlamaTag = 'b13727',
  [string]$EmbedModelUrl = 'https://huggingface.co/gpustack/bge-m3-GGUF/resolve/main/bge-m3-Q8_0.gguf',
  [string]$Python = 'python',
  [switch]$RefreshLlama,
  [switch]$SkipModels,
  [switch]$SkipPythonDeps,
  [switch]$SkipDllBuild,
  [switch]$SkipBuild,
  [switch]$Verify
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root       = Split-Path -Parent $PSScriptRoot
$CacheDir   = Join-Path $Root '.build-cache'
$Resources  = Join-Path $Root 'resources'
$LlamaDir   = Join-Path $Resources 'llama'
$ModelsDir  = Join-Path $Resources 'models'
$Qwen4Dir   = Join-Path $ModelsDir 'qwen4'
$DocsDir    = Join-Path $Resources 'documents'
$PkgFile    = Join-Path $Root 'packages\aristo-agent\package.json'
$EngineRoot = Join-Path $Root 'engines\qwen4-lite'
$DllPath    = Join-Path $EngineRoot 'board\build-win\q4gpu.dll'
$BuildWin   = Join-Path $EngineRoot 'board\build-win.ps1'

function Info($m) { Write-Host "==> $m" -ForegroundColor Cyan }
function Ok  ($m) { Write-Host "    $m" -ForegroundColor Green }
function Warn($m) { Write-Host "WARNING: $m" -ForegroundColor Yellow }
function Die ($m) { Write-Host "ERROR: $m" -ForegroundColor Red; exit 1 }

function Get-SizeStr($path) {
  if (-not (Test-Path $path)) { return 'missing' }
  $mb = (Get-Item $path).Length / 1MB
  if ($mb -ge 1024) { '{0:N2} GB' -f ($mb / 1024) } else { '{0:N0} MB' -f $mb }
}

function Resolve-LlamaReleaseTag {
  if ($LlamaTag) { return $LlamaTag }
  $headers = @{ 'User-Agent' = 'aristo-test-env'; Accept = 'application/vnd.github+json' }
  $rels = Invoke-RestMethod -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10' -Headers $headers
  $match = $rels | Where-Object { $_.tag_name -match '^b\d+$' } | Select-Object -First 1
  if (-not $match) { Die 'Could not resolve latest ggml-org/llama.cpp release tag. Pass -LlamaTag explicitly.' }
  return $match.tag_name
}

function Expand-LlamaZip {
  param([string]$ZipPath, [string]$DestDir)
  Add-Type -AssemblyName System.IO.Compression.FileSystem | Out-Null
  $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
  try {
    foreach ($e in $zip.Entries) {
      if ($e.FullName.EndsWith('/')) { continue }
      $leaf = [System.IO.Path]::GetFileName($e.FullName)
      if ($leaf -eq 'llama-server.exe' -or $leaf -like '*.dll') {
        $dest = Join-Path $DestDir $leaf
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dest, $true)
      }
    }
  } finally { $zip.Dispose() }
}

function Download-Resumable {
  param([string]$Url, [string]$OutFile, [string]$Label)
  if (Test-Path $OutFile) {
    $sz = (Get-Item $OutFile).Length
    if ($sz -gt 100MB) {
      Ok "$Label already present ($(Get-SizeStr $OutFile)): $OutFile"
      return
    }
  }
  $curl = Get-Command 'curl.exe' -ErrorAction SilentlyContinue
  $part = "$OutFile.part"
  if ($curl) {
    Ok "downloading $Label via curl.exe (resumable)..."
    $curlArgs = @('-L', '--fail', '--retry', '5', '--retry-delay', '3', '-C', '-', '-o', $part, $Url)
    if ([Console]::IsOutputRedirected) { $curlArgs = @('-sS') + $curlArgs }
    & $curl.Source @curlArgs
    if ($LASTEXITCODE -ne 0) { Die "Download failed for $Url (curl exit $LASTEXITCODE)" }
  } else {
    Ok "downloading $Label via Invoke-WebRequest..."
    Invoke-WebRequest -Uri $Url -OutFile $part
  }
  Move-Item -Force $part $OutFile
  Ok "$Label ready ($(Get-SizeStr $OutFile))"
}

# -- 1. Hardware & toolchain pre-flight ----------------------------------------
Info '[1/7] Checking target hardware (Z4 G4 / RTX A5000 / 32 GB RAM profile)'
if ($env:OS -ne 'Windows_NT') { Die 'This script must run on Windows.' }

$osInfo = Get-CimInstance Win32_OperatingSystem
$cpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1
$ramGB = [math]::Round($osInfo.TotalVisibleMemorySize / 1MB, 1)
$freeGB = [math]::Floor((Get-Item $Root).PSDrive.Free / 1GB)
Ok ("OS:   {0} ({1})" -f $osInfo.Caption, $osInfo.Version)
Ok ("CPU:  {0} ({1} logical cores)" -f $cpuInfo.Name.Trim(), $cpuInfo.NumberOfLogicalProcessors)
Ok ("RAM:  {0} GB | Disk free: {1} GB" -f $ramGB, $freeGB)
if ($freeGB -lt 55) { Warn "Only ${freeGB} GB free - qwen4-lite (.q4w + .q4t + .q4df = ~41 GB) + bge-m3 + node_modules need ~55-65 GB." }
if ($ramGB -le 36) {
  Ok 'RAM <= 36 GB detected: qwen4-lite auto-defaults to Q4_MMAP_TABLES=0, Q4_POPULATE_TABLES=0, --snapshot-mem 1024.'
}

$nvidiaSmiPath = $null
$smiCmd = Get-Command 'nvidia-smi' -ErrorAction SilentlyContinue
if ($smiCmd -and $smiCmd.Source) {
  $nvidiaSmiPath = $smiCmd.Source
} elseif (Test-Path 'C:\Windows\System32\nvidia-smi.exe') {
  $nvidiaSmiPath = 'C:\Windows\System32\nvidia-smi.exe'
} elseif (Test-Path 'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe') {
  $nvidiaSmiPath = 'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'
}
if ($nvidiaSmiPath) {
  $gpuLines = & $nvidiaSmiPath --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null
  foreach ($line in $gpuLines) { Ok "GPU:  $line" }
  $vramRaw = (& $nvidiaSmiPath --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  if ($vramRaw) {
    $vramMB = [int]$vramRaw.Trim()
    if ($vramMB -lt 22000) { Warn "GPU has $([math]::Round($vramMB/1024,1)) GB VRAM (< 22 GB). qwen4-lite needs a 24 GB card (~20.2 GiB w/ DFlash2)." }
  }
} else {
  Warn 'nvidia-smi not found - make sure NVIDIA drivers are installed before testing CUDA inference.'
}

foreach ($exe in 'node', 'npm', 'git', $Python) {
  if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
    Die "$exe was not found on PATH. Install Node.js LTS, Git, and Python 3.10+, reopen PowerShell, and re-run."
  }
}
Ok ("Node: {0} | npm: {1} | Python: {2}" -f (& node -v), (& npm -v), (& $Python --version 2>&1))

New-Item -ItemType Directory -Force -Path $CacheDir, $LlamaDir, $ModelsDir, $Qwen4Dir, $DocsDir | Out-Null
$pkgJson = Get-Content $PkgFile -Raw | ConvertFrom-Json
$embedFile = if ($pkgJson.embed_model.file) { $pkgJson.embed_model.file } else { 'bge-m3-Q8_0.gguf' }

# -- 2. Python dependencies for qwen4-lite server ------------------------------
if (-not $SkipPythonDeps) {
  Info '[2/7] Checking Python packages for qwen4-lite server'
  & $Python -m pip install --upgrade --quiet numpy fastapi uvicorn tiktoken pydantic
  if ($LASTEXITCODE -ne 0) { Die 'pip install for qwen4-lite server failed.' }
  Ok 'Python deps ready: numpy, fastapi, uvicorn, tiktoken, pydantic'
} else {
  Info '[2/7] Skipping Python package install (-SkipPythonDeps)'
}

# -- 3. Build or check q4gpu.dll -----------------------------------------------
Info '[3/7] Checking engines\qwen4-lite\board\build-win\q4gpu.dll'
if (Test-Path $DllPath) {
  Ok ("q4gpu.dll present ({0}): {1}" -f (Get-SizeStr $DllPath), $DllPath)
} elseif ($SkipDllBuild) {
  Warn 'q4gpu.dll missing (-SkipDllBuild set). Copy it from your halbana bundle or run engines\qwen4-lite\board\build-win.ps1.'
} else {
  $hasNvcc = $null -ne (Get-Command 'nvcc' -ErrorAction SilentlyContinue)
  $vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
  if ($hasNvcc -and (Test-Path $vswhere)) {
    Ok 'MSVC + nvcc detected; running build-win.ps1...'
    & powershell -ExecutionPolicy Bypass -File $BuildWin
    if ($LASTEXITCODE -ne 0) { Die 'build-win.ps1 failed.' }
  } else {
    Warn 'q4gpu.dll not found and MSVC/CUDA Toolkit not detected on PATH.'
    Write-Host '    Copy dll\q4gpu.dll from your halbana bundle into engines\qwen4-lite\board\build-win\q4gpu.dll,' -ForegroundColor Yellow
    Write-Host '    OR install VS 2022 Build Tools (VCTools) + CUDA 12.4 Toolkit and run:' -ForegroundColor Yellow
    Write-Host '      powershell -ExecutionPolicy Bypass -File engines\qwen4-lite\board\build-win.ps1' -ForegroundColor Yellow
  }
}

# -- 4. Download llama.cpp Windows runtime (for CPU bge-m3 embeddings) ---------
$tag = Resolve-LlamaReleaseTag
Info "[4/7] Staging llama.cpp $tag ($Cuda) into resources\llama (for bge-m3 embeddings)"
$binAsset = if ($Cuda -eq 'none') { "llama-$tag-bin-win-cpu-x64.zip" } else { "llama-$tag-bin-win-$Cuda-x64.zip" }
$binZip   = Join-Path $CacheDir $binAsset
$binUrl   = "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$binAsset"

if ($RefreshLlama -or -not (Test-Path $binZip)) {
  Ok "downloading $binUrl"
  Invoke-WebRequest -Uri $binUrl -OutFile $binZip
} else {
  Ok "using cached $binZip"
}

if (Test-Path $LlamaDir) { Remove-Item $LlamaDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $LlamaDir | Out-Null
Expand-LlamaZip -ZipPath $binZip -DestDir $LlamaDir

if ($Cuda -ne 'none') {
  $cudartAsset = "cudart-llama-bin-win-$Cuda-x64.zip"
  $cudartZip   = Join-Path $CacheDir "$tag-$cudartAsset"
  $cudartUrl   = "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$cudartAsset"
  if ($RefreshLlama -or -not (Test-Path $cudartZip)) {
    Ok "downloading $cudartUrl"
    Invoke-WebRequest -Uri $cudartUrl -OutFile $cudartZip
  } else {
    Ok "using cached $cudartZip"
  }
  Expand-LlamaZip -ZipPath $cudartZip -DestDir $LlamaDir
}

if (-not (Test-Path (Join-Path $LlamaDir 'llama-server.exe'))) { Die 'llama-server.exe missing after extraction.' }
$dllCount = (Get-ChildItem -Path $LlamaDir -Filter '*.dll' -ErrorAction SilentlyContinue).Count
Ok ("llama-server.exe ready ({0}, {1} DLLs)" -f (Get-SizeStr (Join-Path $LlamaDir 'llama-server.exe')), $dllCount)

# -- 5. Check models (bge-m3 + qwen4-lite artifacts) ---------------------------
if (-not $SkipModels) {
  Info '[5/7] Checking models in resources\models'
  Download-Resumable -Url $EmbedModelUrl -OutFile (Join-Path $ModelsDir $embedFile) -Label 'bge-m3 (embedding)'
} else {
  Info '[5/7] Skipping bge-m3 download (-SkipModels)'
}

$q4Required = @('tiles-v1-lite-20g.q4w', 'tiles-v1.q4t', 'tiktoken.model', 'tokenizer_config.json', 'encoding_qwen4.py')
$q4Optional = @('dflash2-i4-lm4.q4df')
$q4Missing = @()
foreach ($f in $q4Required) {
  $fp = Join-Path $Qwen4Dir $f
  if (Test-Path $fp) {
    Ok ("qwen4/{0}: {1}" -f $f, (Get-SizeStr $fp))
  } else {
    $q4Missing += $f
  }
}
foreach ($f in $q4Optional) {
  $fp = Join-Path $Qwen4Dir $f
  if (Test-Path $fp) {
    Ok ("qwen4/{0}: {1} (DFlash2 enabled)" -f $f, (Get-SizeStr $fp))
  } else {
    Warn "qwen4/$f missing - server will fall back to --draft lookup (slower decode)."
  }
}
if ($q4Missing.Count -gt 0) {
  Warn ("Missing qwen4-lite artifact(s) in {0}: {1}" -f $Qwen4Dir, ($q4Missing -join ', '))
  Write-Host '    Reassemble from your halbana batches:' -ForegroundColor Yellow
  Write-Host ('      powershell -ExecutionPolicy Bypass -File reassemble.ps1 -SourceDir C:\AristoModels -TargetDir "{0}"' -f $ModelsDir) -ForegroundColor Yellow
  Write-Host '    Or convert on a Linux CUDA host using engines\qwen4-lite\ARISTO-PORT.md.' -ForegroundColor Yellow
}

# -- 6. Seed sample doc + npm install + next build -----------------------------
Info '[6/7] Installing Node dependencies and checking resources\documents'
$existingDocs = Get-ChildItem -Path $DocsDir -File -Recurse -ErrorAction SilentlyContinue
if (-not $existingDocs) {
  $sampleDoc = Join-Path $DocsDir 'smoke-helicopter.md'
  $sampleB64 = 'IyDXnteT16jXmdeaINeR15PXmden15Qg4oCUINee16HXldenINeZ16DXqdeV16MgKFVILTYwKQoKIyMg157XnteT15nXnSDXldee16nXp9ec15nXnQp8INek16jXnteY16ggfCDXoteo15ogfAp8LS0tfC0tLXwKfCDXkNeV16jXmiDXm9eV15zXnCAo157XkNejINei15Mg16fXpteUINeW16DXkSkgfCAxOS43NiDXnteY16ggfAp8INee16nXp9ecINeU157XqNeQ15Qg157XqNeR15kgfCA5LDk3OSDXpyLXkiB8Cnwg157XlNeZ16jXldeqINee16jXkdeZ16ogKFZuZSkgfCAxOTMg16fXqdeoIHwKCiMjINee16LXqNeb16og15TXmdeT16jXkNeV15zXmdeqCtec15fXpSDXoteR15XXk9eUINeg15XXnteZ16DXnNeZINeR157XpteR16ggKEFDQ1VNVUxBVE9SKSDXlNeV15AgMywwMDAgUFNJLCDXldec15fXpSDXnteZ16DXmdee15zXmSDXnNeU16DXoteUINeU15XXkCAyLDgwMCBQU0kuCg=='
  [System.IO.File]::WriteAllBytes($sampleDoc, [System.Convert]::FromBase64String($sampleB64))
  Ok "seeded sample Hebrew test document: $sampleDoc"
} else {
  Ok ("found {0} existing document(s) in resources\documents" -f $existingDocs.Count)
}

Push-Location $Root
try {
  npm install --no-audit --no-fund
  if ($LASTEXITCODE -ne 0) { Die 'npm install failed.' }
  if (-not $SkipBuild) {
    Ok 'running next build...'
    npx next build
    if ($LASTEXITCODE -ne 0) { Die 'next build failed.' }
  }
} finally { Pop-Location }

# -- 7. Optional automated E2E verification ------------------------------------
if ($Verify) {
  Info '[7/7] Running automated E2E verification (scripts/verify-a5000-e2e.mjs)'
  Push-Location $Root
  try {
    node scripts/verify-a5000-e2e.mjs
    if ($LASTEXITCODE -ne 0) { Die 'E2E verification failed - see output above.' }
  } finally { Pop-Location }
} else {
  Info '[7/7] Setup complete'
  Write-Host ''
  Write-Host 'Next steps:' -ForegroundColor Green
  Write-Host '  1. Run automated E2E test + GPU tok/s check:' -ForegroundColor Cyan
  Write-Host '       node scripts/verify-a5000-e2e.mjs'
  Write-Host '  2. Launch the desktop app (Electron):' -ForegroundColor Cyan
  Write-Host '       npm start'
  Write-Host '  3. Launch standalone backend (spawns qwen4-lite + CPU bge-m3 automatically):' -ForegroundColor Cyan
  Write-Host '       npm run server'
  Write-Host '  Legacy GGUF fallback (if ever needed):' -ForegroundColor DarkGray
  Write-Host '       set ARISTO_ENGINE=llama'
}
