<#
.SYNOPSIS
  Installs (or updates) a Windows Scheduled Task that runs scripts\auto-shutdown-idle.ps1
  every 5 minutes as SYSTEM and shuts down the VM after IdleMinutes (default: 60) of inactivity.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\install-auto-shutdown.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\install-auto-shutdown.ps1 -IdleMinutes 45
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\install-auto-shutdown.ps1 -Uninstall
#>
[CmdletBinding()]
param(
  [int]$IdleMinutes = 60,
  [int]$CheckIntervalMinutes = 5,
  [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
$TaskName = 'AristoAutoShutdownIdle'
$ScriptPath = Join-Path $PSScriptRoot 'auto-shutdown-idle.ps1'

if ($Uninstall) {
  if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed scheduled task: $TaskName" -ForegroundColor Green
  } else {
    Write-Host "Scheduled task '$TaskName' was not installed." -ForegroundColor Yellow
  }
  exit 0
}

if (-not (Test-Path $ScriptPath)) {
  throw "Watchdog script not found: $ScriptPath"
}

$argList = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$ScriptPath`" -IdleMinutes $IdleMinutes"
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argList
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
  -RepetitionInterval (New-TimeSpan -Minutes $CheckIntervalMinutes) `
  -RepetitionDuration (New-TimeSpan -Days 3650)
$bootTrigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId 'NT AUTHORITY\SYSTEM' -LogonType ServiceAccount -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $TaskName `
  -Action $action `
  -Trigger @($trigger, $bootTrigger) `
  -Principal $principal `
  -Settings $settings `
  -Description "Auto-shutdown VM after $IdleMinutes minutes of inactivity (RDP, GPU, CPU)" `
  -Force | Out-Null

Write-Host "Installed scheduled task '$TaskName' (checks every ${CheckIntervalMinutes}m, shutdown after ${IdleMinutes}m idle)." -ForegroundColor Green
Write-Host "Log file: C:\ProgramData\Aristo\auto-shutdown.log" -ForegroundColor Cyan
Write-Host "To pause: New-Item -ItemType File -Force C:\ProgramData\Aristo\disable-auto-shutdown" -ForegroundColor Cyan
Write-Host "To remove: powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Uninstall" -ForegroundColor Cyan
