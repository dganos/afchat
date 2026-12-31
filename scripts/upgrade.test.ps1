<#
.SYNOPSIS
  Checks on a real Windows machine that an update keeps the user's documents.

.DESCRIPTION
  Installs an old Aristo, adds documents, builds the index, and updates to a new installer.
  It DELETES the Aristo installation and data of the current user, so run it only on a test machine.
#>
param(
  [Parameter(Mandatory)] [string] $OldInstaller,
  [Parameter(Mandatory)] [string] $NewInstaller,
  [Parameter(Mandatory)] [string] $PackageDir   # folder with the flat gemma4__* model files
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$App  = Join-Path $env:LOCALAPPDATA 'Programs\Aristo'
$Data = Join-Path $env:APPDATA 'aristo'
$Work = Join-Path (Split-Path -Qualifier $PackageDir) '\aristo-upgrade'
$script:failed = 0

function Check([string]$Name, [bool]$Ok) {
  if ($Ok) { Write-Host "  PASS  $Name" } else { Write-Host "::error::FAIL  $Name"; $script:failed++ }
}
function Stage([string]$Name, [string]$Installer) {
  # Hard links, because the 1.2.1 installer moves the model files away from its folder.
  $dir = Join-Path $Work $Name
  New-Item -ItemType Directory -Force $dir | Out-Null
  Copy-Item -LiteralPath $Installer $dir
  Get-ChildItem $PackageDir -File -Filter '*__batch_*' | ForEach-Object {
    New-Item -ItemType HardLink -Path (Join-Path $dir $_.Name) -Target $_.FullName | Out-Null
  }
  Join-Path $dir (Split-Path -Leaf $Installer)
}
function Install([string]$Exe) {
  $p = Start-Process $Exe -ArgumentList '/S' -Wait -PassThru
  Write-Host "installer $(Split-Path -Leaf $Exe): exit $($p.ExitCode)"
  $p.ExitCode
}
function Start-Aristo { Start-Process "$App\Aristo.exe" -RedirectStandardOutput "$Work\aristo.log" -RedirectStandardError "$Work\aristo.err" }
function Stop-Aristo {
  Get-Process Aristo, llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
  Start-Sleep 5
}
function Test-Answer([string]$Name) {
  node "$Root\scripts\verify-a5000-e2e.mjs" --attach --skip-speedtest | Out-Host
  $ok = $LASTEXITCODE -eq 0
  if (-not $ok) { Get-Content "$Work\aristo.log" -Tail 60 -ErrorAction SilentlyContinue | Out-Host }
  Check $Name $ok
}
# Relative path -> content hash + modification time.
function Get-Tree([string]$Dir) {
  $t = [ordered]@{}
  if (Test-Path $Dir) {
    Get-ChildItem $Dir -Recurse -File | Sort-Object FullName | ForEach-Object {
      $t[$_.FullName.Substring($Dir.Length)] = "$((Get-FileHash $_.FullName).Hash) $($_.LastWriteTimeUtc.Ticks)"
    }
  }
  $t | ConvertTo-Json -Compress
}
function Get-Index([string]$Dir) {
  (Get-ChildItem $Dir -Force -File -Filter '.embed_cache_*.bin' | ForEach-Object { "$($_.Name) $((Get-FileHash $_.FullName).Hash) $($_.LastWriteTimeUtc.Ticks)" }) -join ';'
}
function Get-Version { (Get-Item "$App\Aristo.exe").VersionInfo.ProductVersion }

New-Item -ItemType Directory -Force $Work | Out-Null
$oldExe = Stage 'old' $OldInstaller
$newExe = Stage 'new' $NewInstaller

Write-Host "== 1. Old version with documents"
Check 'old version installs' ((Install $oldExe) -eq 0)
$oldVersion = Get-Version
$oldDocs = "$App\resources\documents"
New-Item -ItemType Directory -Force "$oldDocs\נהלים\משנה" | Out-Null
[IO.File]::WriteAllText("$oldDocs\test.md", "# נתוני מסוק לדוגמה`n`nאורך המסוק מאף עד קצה זנב: 12.34 מטר.`n")
[IO.File]::WriteAllText("$oldDocs\נהלים\משנה\נוהל 7.txt", "נוהל בדיקה 7`n")
$before = Get-Tree $oldDocs
Start-Aristo
Test-Answer 'old version answers from the document'
$index = Get-Index "$App\resources"
Check 'old version wrote a search index' ([bool]$index)

Write-Host "== 2. A document is open in another program: the update must stop and change nothing"
$lock = [IO.File]::Open("$oldDocs\test.md", 'Open', 'Read', 'None')
$code = Install $newExe
$lock.Close()
Check 'installer stops with exit code 3' ($code -eq 3)
Check 'old version is still installed' ((Get-Version) -eq $oldVersion)
Check 'documents are unchanged' ((Get-Tree $oldDocs) -eq $before)
Check 'no set-aside folder is left' (-not (Test-Path "$App.documents-*"))

Write-Host "== 3. Update while Aristo is running"
Start-Aristo
Start-Sleep 15
Check 'update succeeds' ((Install $newExe) -eq 0)
Check "version changed from $oldVersion to $(Get-Version)" ((Get-Version) -ne $oldVersion)
Check 'documents are set aside, unchanged' ((Get-Tree "$App.documents-1\documents") -eq $before)
Start-Aristo
$n = 0
while ($n++ -lt 60) { try { $docs = Invoke-RestMethod http://127.0.0.1:3001/documents; break } catch { Start-Sleep 2 } }
Check 'documents are in the data folder, unchanged' ((Get-Tree "$Data\documents") -eq $before)
Check 'set-aside folder is gone' (-not (Test-Path "$App.documents-*"))
Test-Answer 'new version answers from the document'
# The app writes the index file again only when it has to build the index from zero.
Check 'search index was kept and is used' ((Get-Index $Data) -eq $index)

Write-Host "== 4. The same version again, with one more file in the old documents folder"
New-Item -ItemType Directory -Force $oldDocs | Out-Null
[IO.File]::WriteAllText("$oldDocs\by-hand.txt", "by hand`n")
Check 'second update succeeds' ((Install $newExe) -eq 0)
Start-Aristo
$n = 0
while ($n++ -lt 60 -and -not (Test-Path "$Data\documents\by-hand.txt")) { Start-Sleep 2 }
Check 'file from the old folder is imported' (Test-Path "$Data\documents\by-hand.txt")
Remove-Item "$Data\documents\by-hand.txt" -ErrorAction SilentlyContinue
Check 'the other documents are unchanged' ((Get-Tree "$Data\documents") -eq $before)
Stop-Aristo

Write-Host "== 5. Uninstall"
$un = Get-ChildItem $App -Filter 'Uninstall*.exe' | Select-Object -First 1
Start-Process $un.FullName -ArgumentList '/S', '/currentuser' -Wait
$n = 0
while ($n++ -lt 60 -and (Test-Path "$App\Aristo.exe")) { Start-Sleep 2 }
Check 'Aristo is removed' (-not (Test-Path "$App\Aristo.exe"))
Check 'documents are still there' ((Get-Tree "$Data\documents") -eq $before)

if ($script:failed) { Write-Host "$($script:failed) checks failed"; exit 1 }
Write-Host 'All checks passed'
