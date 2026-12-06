<#
.SYNOPSIS
  Start N FastAPI GA workers on consecutive ports (default 127.0.0.1:8001-8004).
.EXAMPLE
  .\scripts\start_workers.ps1 -Count 4
  .\scripts\start_workers.ps1 -Count 2 -BindHost 0.0.0.0 -BasePort 8001   # LAN
#>
param(
    [int]$Count = 4,
    [int]$BasePort = 8001,
    [string]$BindHost = "127.0.0.1"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
$logDir = Join-Path $root "worker_logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$pidFile = Join-Path $root ".worker_pids"
# One BLAS/OpenMP thread per worker process (D-019).
$env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
$pids = @()
for ($i = 0; $i -lt $Count; $i++) {
    $port = $BasePort + $i
    $env:PGA_WORKER_ID = "$($env:COMPUTERNAME):$port"
    $p = Start-Process -FilePath $python -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -ArgumentList "-m", "uvicorn", "pga.worker.app:app", "--host", $BindHost, "--port", "$port", "--log-level", "warning" `
        -RedirectStandardOutput (Join-Path $logDir "worker_$port.out.log") -RedirectStandardError (Join-Path $logDir "worker_$port.err.log")
    $pids += $p.Id
    Write-Host "worker $($env:PGA_WORKER_ID) pid $($p.Id) -> http://$($BindHost):$port"
}
Add-Content -Path $pidFile -Value $pids
# Wait until every worker answers /health.
$probeHost = if ($BindHost -eq "0.0.0.0") { "127.0.0.1" } else { $BindHost }
for ($i = 0; $i -lt $Count; $i++) {
    $url = "http://$($probeHost):$($BasePort + $i)/health"
    $ok = $false
    for ($t = 0; $t -lt 120 -and -not $ok; $t++) {
        try { Invoke-RestMethod -Uri $url -TimeoutSec 1 | Out-Null; $ok = $true } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ok) { Write-Warning "$url did not become healthy" } else { Write-Host "ready: $url" }
}
