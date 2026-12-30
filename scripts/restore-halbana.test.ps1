# Tests for restore-halbana.ps1. Runs on Windows PowerShell 5.1 (what the installer uses) and PowerShell 7.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\restore-halbana.test.ps1
# Pass -OtherVolume <dir> with a folder on a second drive to cover the copy path across volumes.
param([string]$OtherVolume = '')

$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'restore-halbana.ps1'
$shell = (Get-Process -Id $PID).Path
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ('aristo restore ' + [guid]::NewGuid().ToString('N'))
$failed = 0

function Check([string]$Name, [bool]$Ok) {
  if ($Ok) { Write-Host "ok   - $Name" -ForegroundColor Green }
  else { Write-Host "FAIL - $Name" -ForegroundColor Red; $script:failed++ }
}
function Put([string]$Path, [string]$Text) {
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Path) | Out-Null
  [System.IO.File]::WriteAllText($Path, $Text)
}
function Read([string]$Path) {
  if (Test-Path -LiteralPath $Path) { [System.IO.File]::ReadAllText($Path) } else { $null }
}
function Restore([string[]]$ScriptArgs) {
  & $shell -NoProfile -ExecutionPolicy Bypass -File $script @ScriptArgs | Out-Host
  return $LASTEXITCODE
}

try {
  # 1. Flat files, same volume
  $src = Join-Path $tmp 'flat'; $dst = Join-Path $tmp 'flat-out\models'
  Put "$src\qwen4__batch_01__tiles.q4w.part00" 'W0'
  Put "$src\QWEN3.8__BATCH_02__bge-m3-Q8_0.gguf" 'BGE'
  Put "$src\unknown__batch_01__x.bin" 'no'
  Put "$src\README.txt" 'no'
  $rc = Restore @('-SourceDir', $src, '-DestDir', $dst)
  Check 'flat: exit 0' ($rc -eq 0)
  Check 'flat: files placed' ((Read "$dst\qwen4\batch_01\tiles.q4w.part00") -eq 'W0' -and (Read "$dst\qwen3.8\batch_02\bge-m3-Q8_0.gguf") -eq 'BGE')
  Check 'flat: source files are kept' ((Read "$src\qwen4__batch_01__tiles.q4w.part00") -eq 'W0')
  Check 'flat: other files ignored' (@(Get-ChildItem $dst -Recurse -File).Count -eq 2)
  $rc = Restore @('-SourceDir', $src, '-DestDir', $dst)
  Check 'flat: second run is a no-op' ($rc -eq 0)

  # 2. Interrupted copy: wrong-size target is replaced
  Remove-Item "$dst\qwen4\batch_01\tiles.q4w.part00"
  Put "$dst\qwen4\batch_01\tiles.q4w.part00" 'partial-and-longer'
  $rc = Restore @('-SourceDir', $src, '-DestDir', $dst)
  Check 'wrong-size target replaced' ($rc -eq 0 -and (Read "$dst\qwen4\batch_01\tiles.q4w.part00") -eq 'W0')

  # 3. Package folders: models\<model>\batch_NN and <model>\batch_NN
  $src = Join-Path $tmp 'nested'; $dst = Join-Path $tmp 'nested-out'
  Put "$src\models\qwen4\batch_05\q4gpu.dll" 'DLL'
  Put "$src\models\qwen4\notes\skip.txt" 'no'
  Put "$src\gemma4\batch_01\g.gguf.part00" 'G0'
  $rc = Restore @('-SourceDir', $src, '-DestDir', $dst)
  Check 'folders: files placed' ($rc -eq 0 -and (Read "$dst\qwen4\batch_05\q4gpu.dll") -eq 'DLL' -and (Read "$dst\gemma4\batch_01\g.gguf.part00") -eq 'G0')
  Check 'folders: source files are kept' ((Read "$src\models\qwen4\batch_05\q4gpu.dll") -eq 'DLL')
  Check 'folders: only batch folders' (@(Get-ChildItem $dst -Recurse -File).Count -eq 2)

  # 4. Read-only source files, forced copy
  $src = Join-Path $tmp 'ro'; $dst = Join-Path $tmp 'ro-out'
  Put "$src\gemma4__batch_01__a.gguf" 'A'
  (Get-Item "$src\gemma4__batch_01__a.gguf").IsReadOnly = $true
  $rc = Restore @('-SourceDir', $src, '-DestDir', $dst, '-Copy')
  Check 'read-only: copied and writable' ($rc -eq 0 -and (Read "$dst\gemma4\batch_01\a.gguf") -eq 'A' -and -not (Get-Item "$dst\gemma4\batch_01\a.gguf").IsReadOnly)
  Check 'read-only: source untouched' ((Get-Item "$src\gemma4__batch_01__a.gguf").IsReadOnly)
  (Get-Item "$src\gemma4__batch_01__a.gguf").IsReadOnly = $false

  # 5. Source and destination are the same models folder
  $dst = Join-Path $tmp 'same\models'
  Put "$dst\qwen4\batch_01\w" 'W'
  $rc = Restore @('-SourceDir', (Join-Path $tmp 'same'), '-DestDir', $dst)
  Check 'destination is not its own source' ($rc -eq 0 -and (Read "$dst\qwen4\batch_01\w") -eq 'W')

  # 6. Nothing to do / missing source
  New-Item -ItemType Directory -Force -Path (Join-Path $tmp 'empty') | Out-Null
  Check 'empty source: exit 0' ((Restore @('-SourceDir', (Join-Path $tmp 'empty'), '-DestDir', $dst, '-Quiet')) -eq 0)
  Check 'missing source: exit 0' ((Restore @('-SourceDir', (Join-Path $tmp 'nope'), '-DestDir', $dst, '-Quiet')) -eq 0)

  # 7. A failure is reported: a file blocks the destination folder
  $src = Join-Path $tmp 'flat'; $dst = Join-Path $tmp 'blocked'
  Put $dst 'a file, not a folder'
  Check 'failure: exit 1' ((Restore @('-SourceDir', $src, '-DestDir', $dst)) -eq 1)

  # 8. Another volume: must copy and keep the source
  if ($OtherVolume) {
    $src = Join-Path $OtherVolume ('aristo-src-' + [guid]::NewGuid().ToString('N')); $dst = Join-Path $tmp 'vol-out'
    try {
      Put "$src\models\qwen3.8\batch_01\q.gguf.part00" 'Q0'
      $rc = Restore @('-SourceDir', $src, '-DestDir', $dst)
      Check 'other volume: copied' ($rc -eq 0 -and (Read "$dst\qwen3.8\batch_01\q.gguf.part00") -eq 'Q0')
      Check 'other volume: source kept' ((Read "$src\models\qwen3.8\batch_01\q.gguf.part00") -eq 'Q0')
    } finally { Remove-Item -LiteralPath $src -Recurse -Force -ErrorAction SilentlyContinue }
  }
} finally {
  Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
if ($failed) { Write-Host "$failed check(s) failed" -ForegroundColor Red; exit 1 }
Write-Host 'all checks passed' -ForegroundColor Green
exit 0
