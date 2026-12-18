#!/usr/bin/env bash
# Queue reordered 2026-10-23 23:4x, author: "do what's best. i want a perfect reproduction and
# soonest please". Replaces the remaining part of run_full_protocol.sh (runs 09/10) and the
# armed run 20 waiter, so that run 20 (the closest authors-equivalent run) goes first:
#   1. wait until the old driver (run_full_protocol.sh), the old run 20 waiter
#      (run_exact_protocol.sh) and any run 09/10 run_reproduction.py process have all exited,
#      so that two runs never overlap whenever (or whether) the old shells are stopped
#   2. run 20 in full (run_exact_protocol.sh, .venv-authors, n_jobs 6)
#   3. run 10 GradientBoosting, then MLP for runs 09 and 10, with exactly the settings of
#      run_full_protocol.sh (main venv, n_jobs 8), logged to the same log in the same format
# Settings of every run are unchanged; only the order differs. Run from simulation/python.
set -u
LOG=../results/logs/full_protocol_runs.log
P=.venv/Scripts/python
R09=run-20261022-09-full-paper
R10=run-20261022-10-full-authorsequiv
busy() {  # number of old-driver, old-waiter and run 09/10 processes still alive
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'run_full_protocol\.sh|run_exact_protocol\.sh|run-20261022-(09|10)-full' }).Count" | tr -d '\r'
}
echo "[$(date '+%F %T')] QUEUE waiting for the old driver/waiter and run 09/10 processes to exit" >> "$LOG"
while [ "$(busy)" != "0" ]; do sleep 60; done
echo "[$(date '+%F %T')] QUEUE old processes gone; the last completed model is in the lag lines above" >> "$LOG"
echo "[$(date '+%F %T')] QUEUE start run 20 (log run20.log)" >> "$LOG"
bash run_exact_protocol.sh >> ../results/logs/run20.log 2>&1
echo "[$(date '+%F %T')] QUEUE run 20 finished" >> "$LOG"
run() {  # run_id target fs model
  echo "[$(date '+%F %T')] START $1 $4" >> "$LOG"
  if $P -u run_reproduction.py --run-id "$1" --target "$2" --fs "$3" --models "$4" \
       --lags 2-20 --n-iter 100 --cv-folds 5 --cv-repeats 10 --n-jobs 8 >> "$LOG" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $1 $4" >> "$LOG"
  else
    echo "[$(date '+%F %T')] FAILED $1 $4 (exit $?)" >> "$LOG"
  fi
}
run "$R10" authors_csv delayed GradientBoosting
run "$R09" correct correct MLP
run "$R10" authors_csv delayed MLP
echo "[$(date '+%F %T')] ALL_DONE" >> "$LOG"
