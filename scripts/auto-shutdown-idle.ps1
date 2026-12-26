<#
.SYNOPSIS
  Shuts down a Windows GPU VM automatically after sustained inactivity (default: 60 minutes).
  Intended to run every 5 minutes via Windows Task Scheduler (SYSTEM account).

.DESCRIPTION
  Considers the VM ACTIVE (and resets the idle clock) when ANY of the following holds:
    1. An active RDP/console session has user input idle time < 5 minutes (via `quser`).
    2. NVIDIA GPU utilization is >= 5% (via `nvidia-smi`).
    3. Total CPU usage is >= 15%.
    4. A long-running setup/build/download tool is active (curl, electron-builder, makensis, msiexec, git).

  Otherwise, if time since last activity >= IdleMinutes (default 60), calls `Stop-Computer -Force`
  so cloud GPU/CPU/RAM billing stops automatically.

  To temporarily pause auto-shutdown without removing the task, create:
    C:\ProgramData\Aristo\disable-auto-shutdown
#>
[CmdletBinding()]
param(
  [int]$IdleMinutes = 60,
  [int]$GpuUtilThreshold = 5,
  [int]$CpuThreshold = 15,
  [switch]$DryRun
)

$ErrorActionPreference = 'Continue'
$StateDir   = 'C:\ProgramData\Aristo'
$StateFile  = Join-Path $StateDir 'last-active.txt'
$LogFile    = Join-Path $StateDir 'auto-shutdown.log'
$PauseFile  = Join-Path $StateDir 'disable-auto-shutdown'

New-Item -ItemType Directory -Force -Path $StateDir | Out-Null

function Write-Log([string]$Msg) {
  $ts = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
  $line = "[$ts] $Msg"
  Add-Content -Path $LogFile -Value $line -Encoding ASCII
  Write-Output $line
}

function Parse-QuserIdleMinutes([string]$IdleField) {
  $s = $IdleField.Trim()
  if ($s -eq '.' -or $s -eq '') { return 0 }
  if ($s -eq 'none') { return 999999 }
  if ($s -match '^(\d+)\+(\d+):(\d+)$') {
    return ([int]$Matches[1] * 1440) + ([int]$Matches[2] * 60) + [int]$Matches[3]
  }
  if ($s -match '^(\d+):(\d+)$') {
    return ([int]$Matches[1] * 60) + [int]$Matches[2]
  }
  if ($s -match '^(\d+)$') {
    return [int]$Matches[1]
  }
  return 0
}

function Get-MinActiveRdpIdleMinutes {
  $quser = 'C:\Windows\System32\quser.exe'
  if (-not (Test-Path $quser)) { return $null }
  $lines = & $quser 2>$null
  if (-not $lines) { return $null }

  $minIdle = $null
  foreach ($line in ($lines | Select-Object -Skip 1)) {
    # Active sessions contain "Active" before the idle time column
    if ($line -match '\s+Active\s+(\S+)\s+\d') {
      $idleMin = Parse-QuserIdleMinutes $Matches[1]
      if ($null -eq $minIdle -or $idleMin -lt $minIdle) {
        $minIdle = $idleMin
      }
    }
  }
  return $minIdle
}

function Get-GpuUtilization {
  $smi = $null
  foreach ($cand in @('C:\Windows\System32\nvidia-smi.exe', 'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe')) {
    if (Test-Path $cand) { $smi = $cand; break }
  }
  if (-not $smi) {
    $cmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { $smi = $cmd.Source }
  }
  if (-not $smi) { return 0 }
  try {
    $raw = (& $smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    if ($raw -and $raw.Trim() -match '^\d+$') { return [int]$raw.Trim() }
  } catch {}
  return 0
}

function Get-CpuUtilization {
  try {
    $c = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Measure-Object -Property LoadPercentage -Average
    if ($c -and $null -ne $c.Average) { return [math]::Round([double]$c.Average, 1) }
  } catch {}
  return 0
}

function Get-ActiveWorkProcesses {
  $watch = @('curl', 'electron-builder', 'makensis', 'msiexec', 'git', 'app-builder')
  $found = @()
  foreach ($name in $watch) {
    $p = Get-Process -Name $name -ErrorAction SilentlyContinue
    if ($p) { $found += $name }
  }
  return $found
}

if (Test-Path $PauseFile) {
  Write-Log "PAUSED: $PauseFile exists; skipping auto-shutdown check."
  exit 0
}

$nowUtc = (Get-Date).ToUniversalTime()

# Ensure state file exists (initialize to boot time or now so we never shut down right after boot)
$lastActiveUtc = $null
if (Test-Path $StateFile) {
  try {
    $rawTs = (Get-Content -Path $StateFile -Raw -ErrorAction Stop).Trim()
    $lastActiveUtc = [DateTime]::Parse($rawTs).ToUniversalTime()
  } catch {}
}

# If VM rebooted more recently than saved last-active timestamp, reset to boot time
try {
  $bootUtc = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToUniversalTime()
  if ($null -eq $lastActiveUtc -or $bootUtc -gt $lastActiveUtc) {
    $lastActiveUtc = $bootUtc
    Set-Content -Path $StateFile -Value $lastActiveUtc.ToString('o') -Encoding ASCII
  }
} catch {
  if ($null -eq $lastActiveUtc) {
    $lastActiveUtc = $nowUtc
    Set-Content -Path $StateFile -Value $lastActiveUtc.ToString('o') -Encoding ASCII
  }
}

$reasons = @()

$rdpIdle = Get-MinActiveRdpIdleMinutes
if ($null -ne $rdpIdle -and $rdpIdle -lt 5) {
  $reasons += "RDP active (idle=${rdpIdle}m)"
}

$gpuUtil = Get-GpuUtilization
if ($gpuUtil -ge $GpuUtilThreshold) {
  $reasons += "GPU=${gpuUtil}%"
}

$cpuUtil = Get-CpuUtilization
if ($cpuUtil -ge $CpuThreshold) {
  $reasons += "CPU=${cpuUtil}%"
}

$workProcs = Get-ActiveWorkProcesses
if ($workProcs.Count -gt 0) {
  $reasons += ("procs=" + ($workProcs -join ','))
}

if ($reasons.Count -gt 0) {
  Set-Content -Path $StateFile -Value $nowUtc.ToString('o') -Encoding ASCII
  Write-Log ("ACTIVE ({0}) - idle timer reset (0/{1}m)" -f ($reasons -join '; '), $IdleMinutes)
  exit 0
}

$idleMins = [math]::Round(($nowUtc - $lastActiveUtc).TotalMinutes, 1)
$rdpDesc = if ($null -eq $rdpIdle) { 'no-active-rdp' } else { "rdp-idle=${rdpIdle}m" }
Write-Log ("IDLE ({0}, GPU={1}%, CPU={2}%) - {3}/{4}m" -f $rdpDesc, $gpuUtil, $cpuUtil, $idleMins, $IdleMinutes)

if ($idleMins -ge $IdleMinutes) {
  if ($DryRun) {
    Write-Log "DRY-RUN: Would shut down now (idle ${idleMins}m >= ${IdleMinutes}m)."
    exit 0
  }
  Write-Log "SHUTDOWN: Idle for ${idleMins}m (>= ${IdleMinutes}m). Executing Stop-Computer -Force..."
  Stop-Computer -Force
}
