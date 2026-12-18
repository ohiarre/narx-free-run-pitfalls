#!/usr/bin/env bash
# Nonlinear runs 05-07 for the phase 3 report (from simulation/python, Git Bash).
# 05: authors-equivalent pipeline, full search (100 candidates, 5x10 CV), at the published lag only.
# 06: paper-as-written pipeline, lags 2-20, reduced CV (5 folds, 1 repeat).
# 07: authors-equivalent pipeline, lags 2-20, the same reduced CV.
set -e
P=.venv/Scripts/python
R05=run-20261022-05-nonlinear-authorsequiv-publag
$P run_reproduction.py --run-id $R05 --target authors_csv --fs delayed --configs siso    --models RandomForest     --lags 15
$P run_reproduction.py --run-id $R05 --target authors_csv --fs delayed --configs siso_uk --models RandomForest     --lags 19
$P run_reproduction.py --run-id $R05 --target authors_csv --fs delayed --configs miso    --models GradientBoosting --lags 19
$P run_reproduction.py --run-id $R05 --target authors_csv --fs delayed --configs miso_uk --models MLP              --lags 12
for spec in "06-nonlinear-paper-cv5x1 correct correct" "07-nonlinear-authorsequiv-cv5x1 authors_csv delayed"; do
  set -- $spec
  for cm in "siso RandomForest" "siso_uk RandomForest" "miso GradientBoosting" "miso_uk MLP"; do
    set -- $spec $cm
    $P run_reproduction.py --run-id run-20261022-$1 --target $2 --fs $3 --configs $4 --models $5 --lags 2-20 --cv-repeats 1
  done
done
echo ALL_DONE
