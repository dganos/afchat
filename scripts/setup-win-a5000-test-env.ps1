<#
.SYNOPSIS
  Provision a turnkey Aristo (llama.cpp + qwen3.8-27b + bge-m3) test environment
  on a Windows machine with an NVIDIA RTX A5000 (24 GB VRAM) - e.g. a cloud VM
  (TensorDock / AirGPU / HOSTKEY / AWS G5) or an HP Z4 G4 workstation.

.DESCRIPTION
  1. Checks GPU (nvidia-smi), CPU, RAM, and free disk space.
  2. Downloads the latest ggml-org/llama.cpp Windows CUDA runtime + cudart DLLs
     into resources\llama\.
  3. Downloads Qwen3.8-27B-UD-Q4_K_S.gguf (~15.4 GB, with inline MTP head) and
     bge-m3-Q8_0.gguf (~635 MB) into resources\models\ using resumable curl.exe.
  4. Installs Node dependencies (`npm install`) and builds the UI (`next build`).
  5. Seeds a sample Hebrew document in resources\documents\ if empty.
  6. Optionally runs the automated end-to-end verification suite (-Verify).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup-win-a5000-test-env.ps1 -Verify
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup-win-a5000-test-env.ps1 -Cuda cuda-12.4 -SkipBuild
#>
[CmdletBinding()]
param(
  [ValidateSet('cuda-12.4', 'cuda-13.5', 'none')] [string]$Cuda = 'cuda-12.4',
  [string]$LlamaTag = 'b13727',
  [string]$ChatModelUrl = 'https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_S.gguf',
  [string]$EmbedModelUrl = 'https://huggingface.co/gpustack/bge-m3-GGUF/resolve/main/bge-m3-Q8_0.gguf',
  [switch]$RefreshLlama,
  [switch]$SkipModels,
  [switch]$SkipBuild,
  [switch]$Verify
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root      = Split-Path -Parent $PSScriptRoot
$CacheDir  = Join-Path $Root '.build-cache'
$Resources = Join-Path $Root 'resources'
$LlamaDir  = Join-Path $Resources 'llama'
$ModelsDir = Join-Path $Resources 'models'
$DocsDir   = Join-Path $Resources 'documents'
$PkgFile   = Join-Path $Root 'packages\aristo-agent\package.json'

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
Info '[1/6] Checking target hardware (Z4 G4 / RTX A5000 profile)'
if ($env:OS -ne 'Windows_NT') { Die 'This script must run on Windows.' }

$osInfo = Get-CimInstance Win32_OperatingSystem
$cpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1
$ramGB = [math]::Round($osInfo.TotalVisibleMemorySize / 1MB, 1)
$freeGB = [math]::Floor((Get-Item $Root).PSDrive.Free / 1GB)
Ok ("OS:   {0} ({1})" -f $osInfo.Caption, $osInfo.Version)
Ok ("CPU:  {0} ({1} logical cores)" -f $cpuInfo.Name.Trim(), $cpuInfo.NumberOfLogicalProcessors)
Ok ("RAM:  {0} GB | Disk free: {1} GB" -f $ramGB, $freeGB)
if ($freeGB -lt 30) { Warn "Only ${freeGB} GB free - Qwen3.8-27B-UD-Q4_K_S (~15.4 GB) + bge-m3 + llama.cpp + node_modules need ~25-35 GB." }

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
    if ($vramMB -lt 22000) { Warn "GPU has $([math]::Round($vramMB/1024,1)) GB VRAM (< 22 GB). Qwen3.8-27B-UD-Q4_K_S needs a 24 GB card for full GPU offload." }
  }
} else {
  Warn 'nvidia-smi not found - make sure NVIDIA drivers are installed before testing CUDA inference.'
}

foreach ($exe in 'node', 'npm', 'git') {
  if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
    Die "$exe was not found on PATH. Install Node.js LTS (https://nodejs.org) and Git, reopen PowerShell, and re-run."
  }
}
Ok ("Node: {0} | npm: {1}" -f (& node -v), (& npm -v))

New-Item -ItemType Directory -Force -Path $CacheDir, $LlamaDir, $ModelsDir, $DocsDir | Out-Null
$pkgJson = Get-Content $PkgFile -Raw | ConvertFrom-Json
$chatFile  = if ($pkgJson.model.file) { $pkgJson.model.file } else { 'Qwen3.8-27B-UD-Q4_K_S.gguf' }
$embedFile = if ($pkgJson.embed_model.file) { $pkgJson.embed_model.file } else { 'bge-m3-Q8_0.gguf' }

# -- 2. Download llama.cpp Windows runtime -------------------------------------
$tag = Resolve-LlamaReleaseTag
Info "[2/6] Staging llama.cpp $tag ($Cuda) into resources\llama"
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

# -- 3. Download GGUF models ---------------------------------------------------
if (-not $SkipModels) {
  Info '[3/6] Staging GGUF models into resources\models'
  Download-Resumable -Url $EmbedModelUrl -OutFile (Join-Path $ModelsDir $embedFile) -Label 'bge-m3 (embedding)'
  Download-Resumable -Url $ChatModelUrl  -OutFile (Join-Path $ModelsDir $chatFile)  -Label 'Qwen3.8-27B (chat)'
} else {
  Info '[3/6] Skipping model downloads (-SkipModels)'
}

# -- 4. Seed sample document if resources\documents is empty -------------------
Info '[4/6] Checking resources\documents'
$existingDocs = Get-ChildItem -Path $DocsDir -File -Recurse -ErrorAction SilentlyContinue
if (-not $existingDocs) {
  $sampleDoc = Join-Path $DocsDir 'smoke-helicopter.md'
  $sampleB64 = 'IyDXnteT16jXmdeaINeR15PXmden15Qg4oCUINee16HXldenINeZ16DXqdeV16MgKFVILTYwKQoKIyMg157XnteT15nXnSDXldee16nXp9ec15nXnQp8INek16jXnteY16ggfCDXoteo15ogfAp8LS0tfC0tLXwKfCDXkNeV16jXmiDXm9eV15zXnCAo157XkNejINei15Mg16fXpteUINeW16DXkSkgfCAxOS43NiDXnteY16ggfAp8INee16nXp9ecINeU157XqNeQ15Qg157XqNeR15kgfCA5LDk3OSDXpyLXkiB8Cnwg157XlNeZ16jXldeqINee16jXkdeZ16ogKFZuZSkgfCAxOTMg16fXqdeoIHwKCiMjINee16LXqNeb16og15TXmdeT16jXkNeV15zXmdeqCtec15fXpSDXoteR15XXk9eUINeg15XXnteZ16DXnNeZINeR157XpteR16ggKEFDQ1VNVUxBVE9SKSDXlNeV15AgMywwMDAgUFNJLCDXldec15fXpSDXnteZ16DXmdee15zXmSDXnNeU16DXoteUINeU15XXkCAyLDgwMCBQU0kuCg=='
  [System.IO.File]::WriteAllBytes($sampleDoc, [System.Convert]::FromBase64String($sampleB64))
  Ok "seeded sample Hebrew test document: $sampleDoc"
} else {
  Ok ("found {0} existing document(s) in resources\documents" -f $existingDocs.Count)
}

# -- 5. Install Node deps + build UI -------------------------------------------
Info '[5/6] Installing Node dependencies'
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

# -- 6. Optional automated E2E verification ------------------------------------
if ($Verify) {
  Info '[6/6] Running automated E2E verification (scripts/verify-a5000-e2e.mjs)'
  Push-Location $Root
  try {
    node scripts/verify-a5000-e2e.mjs
    if ($LASTEXITCODE -ne 0) { Die 'E2E verification failed - see output above.' }
  } finally { Pop-Location }
} else {
  Info '[6/6] Setup complete'
  Write-Host ''
  Write-Host 'Next steps:' -ForegroundColor Green
  Write-Host '  1. Run automated E2E test + GPU tok/s check:' -ForegroundColor Cyan
  Write-Host '       node scripts/verify-a5000-e2e.mjs'
  Write-Host '  2. Launch the desktop app (Electron):' -ForegroundColor Cyan
  Write-Host '       npm start'
  Write-Host '  3. Build the Windows NSIS installer:' -ForegroundColor Cyan
  Write-Host '       powershell -ExecutionPolicy Bypass -File scripts\build-windows-on-windows.ps1 -SkipModels'
  Write-Host '  Fallback for heavier (19+ GB) or non-MTP GGUFs on 32 GB RAM:' -ForegroundColor DarkGray
  Write-Host '       set ARISTO_LLAMA_CACHE_RAM=2048 and/or ARISTO_DISABLE_MTP=1'
}
