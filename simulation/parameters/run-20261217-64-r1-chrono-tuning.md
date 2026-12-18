# Run record — run-20261217-64-r1-chrono-tuning

## Identification and provenance
- Run ID: run-20261217-64-r1-chrono-tuning
- Date / time: 2026-12-17, 03:02:31 to 19:46:12 (two segments, see "Interruption").
- Operator: Abdulmuizz Abdulmalik
- Purpose: experiment R1 of the pre-submission revision. The nine regressors of J1 (run 30) with their
  hyperparameters tuned on chronological inner folds of the outer training block instead of shuffled KFold(5),
  once on the inner one-step R2 (`tuning = osa`) and once on the inner free-run R2 (`tuning = fr`).
  Everything else as J1. Design, metrics and selection rules fixed before any R1 result was scored:
  `reports/2026-12-17-revision-plan.md`, section R1 and its amendments.
- Implementation: Python, `simulation/python/run_r1_chrono_tuning.py` (imports `run_j1_regressors.score_block`,
  `sidrepro.regressors`, `sidrepro.wells`).
- Code commit: segment 1 at 578b714, segment 2 at 3257b65. `git diff 578b714 3257b65 -- simulation/python scripts`
  is empty, so both segments ran the same code. "-dirty" in the manifest comes only from the untracked
  `simulation/python/show_live.py` (`git_commit()` checks `git status --porcelain simulation/python`), so the flag
  cannot detect other changes; code identity rests on the empty diff and on the modification times of the runner
  (03:01:38) and its imports (2026-12-06 or earlier), all before the start, with a clean tree afterwards (checked by
  an independent re-check, 2026-12-17).
- Command (detached): `Start-Process powershell -ArgumentList '-ExecutionPolicy Bypass -File scripts\run_revision.ps1
  -Workers 6 -SkipAblation'`, which runs
  `.venv\Scripts\python.exe run_r1_chrono_tuning.py --run-id run-20261217-64-r1-chrono-tuning --workers 6`.
- Log: `simulation/results/logs/run-20261217-64-r1-chrono-tuning.log` (the aborted first launch is in
  `..._aborted-knn-bug.log`).

## Software
- Python 3.14.7, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1 (project venv, pins of
  `requirements.txt`; read from the run manifest). Windows-11-10.0.26300, 6 worker processes.
- Known non-determinism: none expected beyond BLAS threading; every estimator and ParameterSampler is seeded.

## Data
- `simulation/data/Volve production data.xlsx`, SHA-256 514d4e38…6cae (unchanged since J1).
- Wells and records as J1 with the 718-day 15/9-F-1 C record (run 39): F1C 718 days (2014-05-05 to 2016-04-21),
  F11 953, F14 568, F15D 953.
- Outer folds as J1: cuts (train end, validation end, test end) = (0.40, 0.55, 0.70), (0.55, 0.70, 0.85),
  (0.70, 0.85, 1.00) of the record.

## Settings
- Wells F1C, F11, F14, F15D; folds 1-3; configurations SISO, SISO+u_k, MISO, MISO+u_k; regressors LinReg,
  PolyReg, SVM, KNN, DecisionTree, RandomForest, GradientBoosting, ExtraTrees, MLP; seeds 0-9; lags 2, 3, 5, 8, 13,
  20; 10 ParameterSampler candidates per (seed, regressor) — the same candidate lists as J1 (checked in the pilot:
  25,920 of 25,920 J1 choices are among them).
- Inner folds: 3 expanding windows on the outer training block [0, t), cuts c_j = floor(j t / 4); fit on [0, c_j),
  score on [c_j, c_{j+1}); free run started from the measured outputs y[c_j - n : c_j]. Criterion: mean over the
  inner folds of the one-step R2 (osa) or free-run R2 (fr). A failed fit, a failed prediction or a diverged run
  (non-finite or |y| >= 1e6) scores -inf; ties broken by the first candidate; if no candidate is finite, candidate 0.
- The winner of each criterion is refitted on the whole outer training block and scored by free run on the outer
  training, validation and test blocks (`score_block`, as J1).
- Output: 4,320 cells, 51,840 rows (two rows per lag: tuning osa and fr), in
  `simulation/results/run-20261217-64-r1-chrono-tuning/cells/` (git-ignored).

## Interruption (no design or code change)
- First launch 02:53 aborted for the KNN defect and deleted (plan amendment, commit 578b714).
- Segment 1: 03:02:31 to 05:41:36, 778 cells. The log ends in `^C` (console interrupt or close); no crash or
  resource-exhaustion event in the Windows logs. Cells are written atomically (temp file, then rename); no `.tmp`
  file was left.
- Segment 2: 05:43:01 to 19:46:12, the same command; the 778 finished cells were skipped. Plan amendment: commit
  8553e68. Segment 2 rewrote the run-local record pickles `records/*.pkl` at 05:43:07 from the same xlsx (same
  SHA-256) with the same code; both manifest segments give the same days and dates, but the bytes of the segment-1
  pickles can no longer be compared.

## Diagnostics (counted from the cells)
- Failed inner fits: 0. Failed inner scorings: 3,336 (one set of events, shared by both tuning arms, which use the
  same inner fits), all KNN (n_neighbors larger than the inner
  training rows), in 40.4 % of KNN lag rows; those candidates score -inf.
- Lag cells with no finite candidate (candidate 0 used), from run 65 `degenerate_tuning.csv`: osa 0.015 % (KNN
  only); fr 4.34 % overall — PolyReg 36.5 %, LinReg 2.4 %, KNN 0.14 % (every PolyReg candidate diverges on the
  inner free run in those cells).
- Same candidate chosen by osa and fr tuning: 15,871 of 25,920 lag cells.
- Diverged outer test runs (r2_test NaN): osa 4.39 %, fr 4.16 % of rows.

## Results
- Analysed in run-20261217-65-r1-analysis.
