# Re-runs every 15/9-F-1 C cell of J1, J2, J3 with the 718-day record (amendment 2026-12-06):
# runs 39, 40, 41. Each runner skips cells already saved, so this script can be restarted.
# Started detached (Start-Process) so that the session's low-memory guard does not stop it.
#   powershell -ExecutionPolicy Bypass -File scripts\run_f1c718.ps1 [-Workers 3]
param([int]$Workers = 3)

$py  = Join-Path $PSScriptRoot "..\simulation\python"
$log = Join-Path $PSScriptRoot "..\simulation\results\logs\run-20261206-39-41-f1c718.log"
Set-Location $py

$runs = @(
    @("run_j1_regressors.py", "run-20261206-39-j1-f1c718"),
    @("run_j2_oe.py",         "run-20261206-40-j2-f1c718"),
    @("run_j3_simnet.py",     "run-20261206-41-j3-f1c718")
)
foreach ($r in $runs) {
    Add-Content $log "$(Get-Date -Format s) start $($r[1]) with $Workers workers"
    cmd /c ".venv\Scripts\python.exe $($r[0]) --run-id $($r[1]) --wells F1C --workers $Workers >> `"$log`" 2>&1"
    Add-Content $log "$(Get-Date -Format s) end $($r[1]) (exit $LASTEXITCODE)"
}
