<#
.SYNOPSIS
  Opt-in Windows launcher for engines\qwen4-lite\server (q4gpu.dll) on 32 GB RAM + 24 GB VRAM (RTX A5000).
.DESCRIPTION
  Runs engines\qwen4-lite\server\launch.py on 127.0.0.1:11435 with 32 GB RAM safe defaults:
    Q4_MMAP_TABLES=0, Q4_POPULATE_TABLES=0, --snapshot-mem 1024, --ctx 32768, --slots 1,
    --draft dflash2_both (when *.q4df exists) or --draft lookup.
  Pair with Aristo by setting ARISTO_ENGINE=qwen4-lite (which skips llama-chat while keeping CPU bge-m3 on :11436).
#>
[CmdletBinding()]
param(
  [string]$ModelDir = '',
  [string]$Weights = '',
  [string]$Tables = '',
  [string]$DFlash2File = '',
  [string]$Encoder = '',
  [string]$Library = '',
  [string]$Python = 'python',
  [string]$BindHost = '127.0.0.1',
  [int]$Port = 11435,
  [int]$Ctx = 32768,
  [int]$Slots = 1,
  [int]$SnapshotMem = 1024,
  [int]$WideBlock = 512,
  [int]$PromptChunk = 256,
  [string]$Alias = 'qwen4-35b-a3b'
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$EngineRoot = Join-Path $Root 'engines\qwen4-lite'
if (-not $ModelDir) {
  $q4Sub = Join-Path $Root 'resources\models\qwen4'
  $ModelDir = if (Test-Path $q4Sub) { $q4Sub } else { Join-Path $Root 'resources\models' }
}
if (-not (Test-Path $ModelDir)) {
  throw "ModelDir not found: $ModelDir"
}

if (-not $Library) {
  $Library = Join-Path $EngineRoot 'board\build-win\q4gpu.dll'
}
if (-not (Test-Path $Library)) {
  throw "q4gpu.dll not found at $Library. Run engines\qwen4-lite\board\build-win.ps1 first."
}

if (-not $Weights) {
  $w = Get-ChildItem -Path $ModelDir -Filter '*.q4w' -File | Select-Object -First 1
  if ($w) { $Weights = $w.FullName }
}
if (-not $Tables) {
  $t = Get-ChildItem -Path $ModelDir -Filter '*.q4t' -File | Select-Object -First 1
  if ($t) { $Tables = $t.FullName }
}
if (-not $Weights -or -not (Test-Path $Weights)) {
  throw "Weights file (.q4w) not found in $ModelDir. Pass -Weights explicitly."
}
if (-not $Tables -or -not (Test-Path $Tables)) {
  throw "Tables file (.q4t) not found in $ModelDir. Pass -Tables explicitly."
}

if (-not $DFlash2File) {
  $df = Get-ChildItem -Path $ModelDir -Filter '*.q4df' -File | Select-Object -First 1
  if ($df) { $DFlash2File = $df.FullName }
}
if (-not $Encoder) {
  $enc = Join-Path $ModelDir 'encoding_qwen4.py'
  if (Test-Path $enc) { $Encoder = $enc }
}

$env:Q4_MMAP_TABLES = '0'
$env:Q4_POPULATE_TABLES = '0'
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$EngineRoot;$($env:PYTHONPATH)" } else { $EngineRoot }

$argsList = @(
  '-m', 'server',
  '--host', $BindHost,
  '--port', "$Port",
  '--alias', $Alias,
  '--model-dir', $ModelDir,
  '--engine', 'q4',
  '--library', $Library,
  '--weights', $Weights,
  '--tables', $Tables,
  '--slots', "$Slots",
  '--ctx', "$Ctx",
  '--snapshot-mem', "$SnapshotMem",
  '--wide-block', "$WideBlock",
  '--prompt-chunk', "$PromptChunk"
)

if ($Encoder -and (Test-Path $Encoder)) {
  $argsList += @('--encoder', $Encoder)
}

if ($DFlash2File -and (Test-Path $DFlash2File)) {
  $argsList += @('--draft', 'dflash2_both', '--dflash2-file', $DFlash2File)
} else {
  $argsList += @('--draft', 'lookup')
}

Write-Host "[qwen4-lite] Starting server on ${BindHost}:${Port} (ctx=$Ctx, slots=$Slots, snapshot-mem=$SnapshotMem MiB, Q4_MMAP_TABLES=0)"
Push-Location $EngineRoot
try {
  & $Python @argsList
  exit $LASTEXITCODE
} finally {
  Pop-Location
}
