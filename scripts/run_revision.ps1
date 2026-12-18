# Pre-submission revision runs (reports/2026-12-17-revision-plan.md):
#   R3: re-runs of the 2x2 reproduction ablation (runs 60-63 = old runs 01, 03, 04, 02), identical commands;
#   R1: chronological-fold tuning (run 64).
# Every runner resumes where it stopped, so this script can be restarted at any time.
# Usage (detached, so that it survives the interactive session):
#   Start-Process powershell -ArgumentList '-ExecutionPolicy Bypass -File scripts\run_revision.ps1 -Workers 8' -WindowStyle Minimized
param([int]$Workers = 8, [switch]$SkipAblation)

$py  = Join-Path $PSScriptRoot "..\simulation\python"
$log = Join-Path $PSScriptRoot "..\simulation\results\logs"
New-Item -ItemType Directory -Force $log | Out-Null
Set-Location $py

if (-not $SkipAblation) {
    $abl = @(
        @("run-20261217-60-ablation-correct", "correct",     "correct"),
        @("run-20261217-61-ablation-d1",      "authors_csv", "correct"),
        @("run-20261217-62-ablation-d2",      "correct",     "delayed"),
        @("run-20261217-63-ablation-d1d2",    "authors_csv", "delayed")
    )
    foreach ($r in $abl) {
        Write-Host "$(Get-Date -Format s) start $($r[0])"
        cmd /c ".venv\Scripts\python.exe run_reproduction.py --run-id $($r[0]) --models LinReg PolyReg --target $($r[1]) --fs $($r[2]) >> `"$(Join-Path $log "$($r[0]).log")`" 2>&1"
        Write-Host "$(Get-Date -Format s) end $($r[0]) (exit $LASTEXITCODE)"
    }
}
$id = "run-20261217-64-r1-chrono-tuning"
Write-Host "$(Get-Date -Format s) start $id with $Workers workers"
cmd /c ".venv\Scripts\python.exe run_r1_chrono_tuning.py --run-id $id --workers $Workers >> `"$(Join-Path $log "$id.log")`" 2>&1"
Write-Host "$(Get-Date -Format s) end $id (exit $LASTEXITCODE)"
