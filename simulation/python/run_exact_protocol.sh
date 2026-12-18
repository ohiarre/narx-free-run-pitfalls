#!/usr/bin/env bash
# Run 20 (planned 2026-10-23): the authors-equivalent full protocol under the closest
# emulation of the authors' setup found so far, from simulation/python in Git Bash:
#   --target authors_csv --fs delayed   (as run 10)
#   --inputs authors_csv                (input columns rounded as in the authors' CSV; run 17)
#   --n-jobs 6                          (the authors' RandomizedSearchCV n_jobs; runs 15/16)
#   .venv-authors                       (the authors' package versions; runs 18/19)
# All nine regressors, lags 2-20, 100 candidates, RepeatedKFold 5x10, all four configurations.
# Models are the outer loop, cheap models first. Resumable: re-running with the same RUN_ID
# skips completed (config, model, lag) results. Keep JOBS at 6 for the whole run.
# If WAIT_FOR_LOG is set, waits until that log contains ALL_DONE (one process at a time on
# this 8 GB machine; the run 09/10 driver writes ALL_DONE when it finishes).
set -u
P=${P:-.venv-authors/Scripts/python}
RUN_ID=${RUN_ID:-run-20261024-20-authorsenv-exact-full}
JOBS=${JOBS:-6}
if [ -n "${WAIT_FOR_LOG:-}" ]; then
  echo "[$(date '+%F %T')] WAIT for ALL_DONE in $WAIT_FOR_LOG"
  until grep -q ALL_DONE "$WAIT_FOR_LOG" 2>/dev/null; do sleep 300; done
fi
for model in LinReg PolyReg KNN DecisionTree SVM ExtraTrees RandomForest GradientBoosting MLP; do
  echo "[$(date '+%F %T')] START $RUN_ID $model"
  if $P -u run_reproduction.py --run-id "$RUN_ID" --target authors_csv --fs delayed \
       --inputs authors_csv --models "$model" --lags 2-20 --n-iter 100 --cv-folds 5 \
       --cv-repeats 10 --n-jobs "$JOBS"; then
    echo "[$(date '+%F %T')] DONE  $RUN_ID $model"
  else
    echo "[$(date '+%F %T')] FAILED $RUN_ID $model (exit $?)"
  fi
done
echo "[$(date '+%F %T')] ALL_DONE"
