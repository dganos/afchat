<#
.SYNOPSIS
  Put Aristo model packages into Aristo's resources\models folder. The source files are never removed.

.DESCRIPTION
  Accepts the model packages in either layout, next to each other or mixed:

    1. Flat GitHub Release files directly in -SourceDir:
         <model>__<batch>__<filename>
         e.g. qwen4__batch_01__tiles-v1-lite-20g.q4w.part00
    2. Package folders:
         <SourceDir>\models\<model>\<batch>\<filename>
         <SourceDir>\<model>\<batch>\<filename>

  <model> is one of qwen4, qwen3.8, gemma4 and <batch> is batch_NN. Each file ends up at:
      <DestDir>\<model>\<batch>\<filename>
  Files whose destination already exists with the same size are skipped.

  On the same NTFS volume the file is hard-linked: instant, and no extra disk space.
  On any other source (USB drive, network share, read-only media) it is copied.

.PARAMETER SourceDir
  Folder containing the packages. Defaults to the folder containing this script.

.PARAMETER DestDir
  Destination models root directory. Defaults to <install>\resources\models
  when run from resources\, or <repo>\resources\models when run from scripts\.

.PARAMETER Copy
  Always copy, even when a hard link is possible (requires extra disk space).

.PARAMETER Quiet
  Do not print a warning when no model files are found in SourceDir.

.NOTES
  Exit codes: 0 = done (or nothing to do), 1 = a file could not be placed, 2 = not enough free disk space.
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
$SourceDir = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $SourceDir).ProviderPath)
$DestDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DestDir)
$destPrefix = $DestDir.TrimEnd('\') + '\'

# -- Collect the files to place ------------------------------------------------
$ignoreCase = [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
$flatRe  = [regex]::new('^(qwen4|qwen3\.8|gemma4)__(batch_\d+)__(.+)$', $ignoreCase)
$modelRe = [regex]::new('^(qwen4|qwen3\.8|gemma4)$', $ignoreCase)
$batchRe = [regex]::new('^batch_\d+$', $ignoreCase)

$jobs = New-Object System.Collections.Generic.List[object]
function Add-Job([System.IO.FileInfo]$File, [string]$Model, [string]$Batch, [string]$Name) {
  $rel = Join-Path (Join-Path $Model.ToLowerInvariant() $Batch.ToLowerInvariant()) $Name
  $script:jobs.Add([pscustomobject]@{ File = $File; Target = (Join-Path $DestDir $rel) })
}

foreach ($f in @(Get-ChildItem -LiteralPath $SourceDir -File)) {
  $m = $flatRe.Match($f.Name)
  if ($m.Success) { Add-Job $f $m.Groups[1].Value $m.Groups[2].Value $m.Groups[3].Value }
}
foreach ($root in @($SourceDir, (Join-Path $SourceDir 'models'))) {
  if (-not (Test-Path -LiteralPath $root -PathType Container)) { continue }
  foreach ($modelDir in @(Get-ChildItem -LiteralPath $root -Directory | Where-Object { $modelRe.IsMatch($_.Name) })) {
    # Never treat the destination itself as a source.
    if (($modelDir.FullName + '\').StartsWith($destPrefix, [System.StringComparison]::OrdinalIgnoreCase)) { continue }
    foreach ($batchDir in @(Get-ChildItem -LiteralPath $modelDir.FullName -Directory | Where-Object { $batchRe.IsMatch($_.Name) })) {
      foreach ($f in @(Get-ChildItem -LiteralPath $batchDir.FullName -File)) {
        Add-Job $f $modelDir.Name $batchDir.Name $f.Name
      }
    }
  }
}

if ($jobs.Count -eq 0) {
  if (-not $Quiet) {
    Write-Host "No Aristo model files found in $SourceDir." -ForegroundColor Yellow
  }
  exit 0
}

# -- Place them ----------------------------------------------------------------
$todo = @($jobs | Where-Object {
  -not ((Test-Path -LiteralPath $_.Target) -and (Get-Item -LiteralPath $_.Target).Length -eq $_.File.Length)
})
$skipped = $jobs.Count - $todo.Count
$linked = 0
$copied = 0
$canLink = -not $Copy
$spaceChecked = $false

for ($i = 0; $i -lt $todo.Count; $i++) {
  $job = $todo[$i]
  $target = $job.Target
  try {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    # A different-size file here is an interrupted copy or an older package.
    if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }

    if ($canLink) {
      try {
        New-Item -ItemType HardLink -Path $target -Value $job.File.FullName | Out-Null
        $linked++
        continue
      } catch {
        # Another volume, or a file system without hard links: copy from here on.
        $canLink = $false
      }
    }

    if (-not $spaceChecked) {
      $spaceChecked = $true
      $need = [int64]0
      for ($k = $i; $k -lt $todo.Count; $k++) { $need += $todo[$k].File.Length }
      $destRoot = [System.IO.Path]::GetPathRoot($DestDir)
      if ($destRoot -match '^[A-Za-z]:') {
        $free = (New-Object System.IO.DriveInfo $destRoot).AvailableFreeSpace
        if ($free -lt $need) {
          Write-Host ("Not enough free disk space on {0}: {1:N1} GB needed, {2:N1} GB free." -f $destRoot, ($need / 1e9), ($free / 1e9)) -ForegroundColor Red
          exit 2
        }
      }
    }

    Write-Host ("[{0}/{1}] copying {2}" -f ($i + 1), $todo.Count, $job.File.Name)
    Copy-Item -LiteralPath $job.File.FullName -Destination $target -Force
    # Files copied from read-only media keep the read-only flag; clear it.
    (Get-Item -LiteralPath $target).IsReadOnly = $false
    $copied++
  } catch {
    Write-Host ("Could not place {0}: {1}" -f $job.File.FullName, $_.Exception.Message) -ForegroundColor Red
    exit 1
  }
}

Write-Host ("Aristo model files: {0} found (linked: {1}, copied: {2}, already there: {3}) -> {4}" -f $jobs.Count, $linked, $copied, $skipped, $DestDir) -ForegroundColor Green
exit 0
