#!/usr/bin/env bash
# Static-period sensitivity (phase 3 report, Section 7): 14 leading days removed
# (ON_STREAM_HRS = 0 rule) instead of 28 (authors' code). From simulation/python, Git Bash.
# 12: paper-as-written,    LinReg/PolyReg, lags 2-20, full CV   (compare run 01)
# 13: authors-equivalent,  LinReg/PolyReg, lags 2-20, full CV   (compare run 02)
# 14: authors-equivalent,  paper's best regressor at the published lag, full CV (compare run 05)
# n_jobs 2: runs alongside the full-protocol runs 09/10 on an 8 GB machine. Runs 01/02/05 used -1;
# n_jobs does not change LinReg/PolyReg results but can change others (run 15), so run 14 vs 05 carries this caveat.
# Resumable like run_full_protocol.sh.
set -u
P=.venv/Scripts/python
S=14
JOBS=${JOBS:-2}
run() { echo "[$(date '+%F %T')] START $*"; $P -u run_reproduction.py --static-period $S --n-jobs "$JOBS" "$@" \
          && echo "[$(date '+%F %T')] DONE" || echo "[$(date '+%F %T')] FAILED (exit $?)"; }
run --run-id run-20261022-12-arx-narx-paper-static14 --models LinReg PolyReg
run --run-id run-20261022-13-arx-narx-authorsequiv-static14 --models LinReg PolyReg --target authors_csv --fs delayed
R14=run-20261022-14-nonlinear-authorsequiv-publag-static14
run --run-id $R14 --target authors_csv --fs delayed --configs siso    --models RandomForest     --lags 15
run --run-id $R14 --target authors_csv --fs delayed --configs siso_uk --models RandomForest     --lags 19
run --run-id $R14 --target authors_csv --fs delayed --configs miso    --models GradientBoosting --lags 19
run --run-id $R14 --target authors_csv --fs delayed --configs miso_uk --models MLP              --lags 12
echo "[$(date '+%F %T')] ALL_DONE"
