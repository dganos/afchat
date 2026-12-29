<#
.SYNOPSIS
  Restore flat GitHub Release halbana model files into Aristo's nested batch folder layout.

.DESCRIPTION
  Scans -SourceDir for files named:
      <model>__<batch>__<filename>
  where <model> is one of qwen4, qwen3.8, gemma4 and <batch> is batch_NN
  (for example: qwen4__batch_01__tiles-v1-lite-20g.q4w.part00).

  Moves (or copies when -Copy is passed) each matching file into:
      <DestDir>\<model>\<batch>\<filename>
  skipping files whose destination already exists with the same byte size.

.PARAMETER SourceDir
  Folder containing the downloaded flat Release files. Defaults to the folder
  containing this script.

.PARAMETER DestDir
  Destination models root directory. Defaults to <install>\resources\models
  when run from resources\, or <repo>\resources\models when run from scripts\.

.PARAMETER Copy
  Copy files instead of moving them (requires extra disk space).

.PARAMETER Quiet
  Do not print a warning when no matching flat files are found in SourceDir.
#>
[CmdletBinding()]
param(
  [string]$SourceDir = '',
  [string]$DestDir = '',
  [switch]$Copy,
  [switch]$Quiet
)

$ErrorActionPreference = 'Stop'

if (-not $SourceDir) {
  $SourceDir = $PSScriptRoot
}
if (-not $DestDir) {
  $leaf = Split-Path -Leaf $PSScriptRoot
  if ($leaf -ieq 'scripts') {
    $DestDir = Join-Path (Split-Path -Parent $PSScriptRoot) 'resources\models'
  } else {
    $DestDir = Join-Path $PSScriptRoot 'models'
  }
}

if (-not (Test-Path -LiteralPath $SourceDir)) {
  if (-not $Quiet) { Write-Host "Source directory not found: $SourceDir" -ForegroundColor Yellow }
  exit 0
}

$pattern = [regex]::new('^(qwen4|qwen3\.8|gemma4)__(batch_\d+)__(.+)$', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
$files = Get-ChildItem -LiteralPath $SourceDir -File -ErrorAction SilentlyContinue

$matched = 0
$restored = 0
$skipped = 0

foreach ($f in $files) {
  $m = $pattern.Match($f.Name)
  if (-not $m.Success) { continue }
  $matched++

  $modelName = $m.Groups[1].Value.ToLowerInvariant()
  $batchName = $m.Groups[2].Value.ToLowerInvariant()
  $fileName  = $m.Groups[3].Value
  if ($fileName.Contains('\') -or $fileName.Contains('/') -or $fileName -eq '.' -or $fileName -eq '..') {
    continue
  }

  $targetDir = Join-Path (Join-Path $DestDir $modelName) $batchName
  if (-not (Test-Path -LiteralPath $targetDir)) {
    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
  }
  $targetPath = Join-Path $targetDir $fileName

  if (Test-Path -LiteralPath $targetPath) {
    $existing = Get-Item -LiteralPath $targetPath -ErrorAction SilentlyContinue
    if ($existing -and $existing.Length -eq $f.Length) {
      $skipped++
      continue
    }
  }

  if ($Copy) {
    Copy-Item -LiteralPath $f.FullName -Destination $targetPath -Force
  } else {
    Move-Item -LiteralPath $f.FullName -Destination $targetPath -Force
  }
  $restored++
}

if ($matched -eq 0) {
  if (-not $Quiet) {
    Write-Host "No flat halbana model files found in $SourceDir." -ForegroundColor Yellow
  }
  exit 0
}

$verb = if ($Copy) { 'copied' } else { 'moved' }
Write-Host ("Restored {0} halbana file(s) ({1}: {2}, skipped: {3}) -> {4}" -f $matched, $verb, $restored, $skipped, $DestDir) -ForegroundColor Green
exit 0
