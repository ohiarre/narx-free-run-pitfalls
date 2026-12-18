#!/usr/bin/env bash
# Full protocol (phase 3 report, Section 7 item 1), from simulation/python in Git Bash:
# all nine regressors, lags 2-20, RandomizedSearchCV 100 candidates, RepeatedKFold 5x10,
# all four input configurations, for both pipelines:
#   09: paper-as-written      (--target correct     --fs correct)
#   10: authors-equivalent    (--target authors_csv --fs delayed)
# Models are the outer loop, so an interruption leaves both pipelines with the same
# models done; cheap models first. One process at a time (8 GB RAM machine).
# Resumable: re-running skips completed (config, model, lag) results.
# n_jobs 8 (not -1) to limit memory. Keep it at 8 for the whole of runs 09/10: results are
# deterministic for a given n_jobs but KNN results change with it (run 15); LinReg/PolyReg do not.
set -u
P=.venv/Scripts/python
R09=run-20261022-09-full-paper
R10=run-20261022-10-full-authorsequiv
JOBS=${JOBS:-8}
for model in LinReg PolyReg KNN DecisionTree SVM ExtraTrees RandomForest GradientBoosting MLP; do
  for spec in "$R09 correct correct" "$R10 authors_csv delayed"; do
    set -- $spec
    echo "[$(date '+%F %T')] START $1 $model"
    if $P -u run_reproduction.py --run-id "$1" --target "$2" --fs "$3" --models "$model" \
         --lags 2-20 --n-iter 100 --cv-folds 5 --cv-repeats 10 --n-jobs "$JOBS"; then
      echo "[$(date '+%F %T')] DONE  $1 $model"
    else
      echo "[$(date '+%F %T')] FAILED $1 $model (exit $?)"
    fi
  done
done
echo "[$(date '+%F %T')] ALL_DONE"
