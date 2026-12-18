# Runs the phase-J experiments J1, J2, J3 one after another (runs 30, 31, 32).
# Each runner skips cells already saved, so this script can be restarted at any time.
# Usage, from a PowerShell window opened by the author (outside the interactive session):
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase_j.ps1 [-Workers 3]
param([int]$Workers = 3)

$py  = Join-Path $PSScriptRoot "..\simulation\python"
$log = Join-Path $PSScriptRoot "..\simulation\results\logs"
Set-Location $py

$runs = @(
    @("run_j1_regressors.py", "run-20261203-30-j1-regressors", "run-20261203-30-j1.log"),
    @("run_j2_oe.py",         "run-20261203-31-j2-oe",         "run-20261203-31-j2.log"),
    @("run_j3_simnet.py",     "run-20261203-32-j3-simnet",     "run-20261203-32-j3.log")
)
foreach ($r in $runs) {
    Write-Host "$(Get-Date -Format s) start $($r[1]) with $Workers workers"
    # cmd redirection keeps Python's stderr as plain text in the log (PowerShell 5.1 would wrap it).
    cmd /c ".venv\Scripts\python.exe $($r[0]) --run-id $($r[1]) --workers $Workers >> `"$(Join-Path $log $r[2])`" 2>&1"
    Write-Host "$(Get-Date -Format s) end $($r[1]) (exit $LASTEXITCODE)"
}
