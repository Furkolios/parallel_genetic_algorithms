<#
.SYNOPSIS
  Stop the workers started by start_workers.ps1 (PIDs recorded in .worker_pids).
#>
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root ".worker_pids"
if (-not (Test-Path $pidFile)) { Write-Host "no .worker_pids file; nothing to stop"; exit 0 }
foreach ($line in Get-Content $pidFile) {
    if ($line -match '^\d+$') {
        try { Stop-Process -Id ([int]$line) -Force -ErrorAction Stop; Write-Host "stopped pid $line" }
        catch { Write-Host "pid $line already gone" }
    }
}
Remove-Item $pidFile
