# Run record — run-20261203-30-j1-regressors

> **Run complete (2026-12-05 01:39:53).** Completeness, hash and re-run check filled in 2026-12-05;
> interpretation waits for run 34. Settings below are copied from
> `simulation/results/run-20261203-30-j1-regressors/manifest.json`.

## Identification and provenance
- Run ID: run-20261203-30-j1-regressors
- Date / time: started 2026-12-03 12:13:14; stopped by the session's low-memory guard after 55 of
  4320 cells; resumed 2026-12-03 16:23:11 with 4 workers (second manifest entry); stopped again by
  the same reaper at about 17:08 after 98 cells (all MLP so far, mean 349 s per cell); resumed
  2026-12-03 23:33:59 with 3 workers via `scripts/run_phase_j.ps1`, in a separate PowerShell window
  outside the interactive session's process tree (cells 99–100 done at 23:39, about 300 s each). Finished:
  2026-12-05 01:39:53, no error or traceback in `simulation/results/logs/run-20261203-30-j1.log`.
- Cell time (wall seconds per cell from the log, 3 workers, mean over 480 cells each): MLP 346,
  ExtraTrees 100, RandomForest 87, GradientBoosting 85, SVM 16, PolyReg 15, KNN 5, DecisionTree 3,
  LinReg 2; sum about 88 CPU-hours (budget in the plan §9: about 120).
- Operator: Abdulmuizz Abdulmalik
- Purpose: experiment J1 of the journal plan: the nine regressors of the paper in the corrected (PW)
  pipeline on four Volve wells, three rolling train/validation/test folds, ten seeds.
- Design: `reports/2026-12-03-journal-experiment-plan.md`, section J1 (fixed before the run, commit 70541a8).
- Code: `simulation/python/run_j1_regressors.py`, `sidrepro/wells.py`, `sidrepro/regressors.py`.
  - First execution at commit 70541a8, resumed execution at commit 0fdf90e. Between the two commits
    only `analyse_journal.py` and `make_figures_journal.py` were added (`git diff --stat 70541a8 0fdf90e
    -- simulation/python/`); the code that produces the cells is identical.
  - Both manifests record the commit as `-dirty`. The only uncommitted item in the working tree was
    `simulation/python/show_live.py`, a pre-existing untracked file of the author that the run does not import.
- Command: `.venv\Scripts\python run_j1_regressors.py --run-id run-20261203-30-j1-regressors --workers N`
  (N = 6 first execution, N = 4 on resume; log `simulation/results/logs/run-20261203-30-j1.log`, appended).
  The worker count does not enter any cell's computation (one BLAS thread per worker, `n_jobs = 1` in the search).
- Implementation: Python
- Software: Python 3.14.7; numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1; Windows 11 Pro (10.0.26300).

## Data
- Source: `simulation/data/Volve production data.xlsx`, SHA-256 514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae.
- Target: liquid rate = oil + water (Sm³/d), read numerically (no thousands-separator misparse, i.e. the PW pipeline).
- Record per well (rule: longest run of consecutive days with the five MISO inputs finite, DHP > 0,
  oil and water finite; at least 500 days):

  | Well | Days | First | Last |
  |---|---|---|---|
  | 15/9-F-1 C (F1C) | 717 | 2014-05-05 | 2016-04-20 |
  | 15/9-F-11 (F11) | 953 | 2014-02-08 | 2016-09-17 |
  | 15/9-F-14 (F14) | 568 | 2014-02-08 | 2015-08-29 |
  | 15/9-F-15 D (F15D) | 953 | 2014-02-08 | 2016-09-17 |

- Folds (fractions of the record; train / validation / test ends): 1 = .40 / .55 / .70, 2 = .55 / .70 / .85,
  3 = .70 / .85 / 1. Min–max scaling fitted on the training block only.
- Configurations: SISO, SISO+u_k, MISO, MISO+u_k (as in the case study).

## Estimators
- Regressors: LinReg, PolyReg, SVM, KNN, DecisionTree, RandomForest, GradientBoosting, ExtraTrees, MLP
  (search spaces of `sidrepro/regressors.py`, as in the case-study runs).
- Lags n ∈ {2, 3, 5, 8, 13, 20}.
- Search: `RandomizedSearchCV`, 10 candidates, scoring R² of the one-step prediction,
  `KFold(5, shuffle=True, random_state=seed)`, `random_state=seed`, refit on the whole training block.
- Seeds 0–9 (also the estimator's own `random_state` where it has one).
- Scores per cell: free-run R² / RMSE on training, validation and test blocks, each block simulated
  from its own origin with the n preceding measured outputs; non-finite or |ŷ| > 1e6 counts as diverged.
  **Correction 2026-12-06 (methods review):** the code did not apply the 1e6 bound; `score_block`
  tested only for non-finite values, and `narx.predict_fs` sets NaN only above 1e12. The plan's rule is
  applied since commit 8a7b01d; the cells it can affect were re-run in run-20261206-35-j1-divfix; analysis run 37
  uses them in place of this run's cells. This run's files are unchanged.
- For LinReg and PolyReg also the delayed free run (D2) on validation and test (same divergence
  rule and the same correction).
- Selection (lag, per seed): done afterwards by `analyse_journal.py` (S-val primary; S-train, S-test for the optimism comparison).

## Results
- Output: one CSV per (well, fold, config, model, seed) in `simulation/results/run-20261203-30-j1-regressors/cells/`.
  4320 files (4 wells × 3 folds × 4 configs × 9 models × 10 seeds), 6 rows each (lags 2, 3, 5, 8, 13,
  20), 25 920 rows, no duplicate (well, fold, config, model, seed, lag) key.
- SHA-256 of the concatenated table (rows sorted by that key, columns `fit_seconds` and
  `cell_seconds_so_far` dropped, floats written with `%.12g`):
  `5a02a250b77c0c863049822fb8267a61be0bddfa6430a20805be1605d9483d80`.
- Diverged free runs (non-finite or |ŷ| > 1e6; R² left empty): train 325, validation 675, test 999
  rows. On test: PolyReg 962, SVM 37, all other models 0.
- Analysis: run-20261203-34-j-analysis.

## Verification / cross-check
- Block scoring and record lengths: `verification/check_journal.py` V5 (pass, before the run).
- Re-run from scratch (2026-12-05 01:52, 1 worker, while run 31 was running), run ID
  `run-20261205-30v-j1-rerun-check`: F14, fold 2, MISO+u_k, seed 3, models LinReg, PolyReg, SVM,
  KNN, DecisionTree, RandomForest (all 6 lags each). Result: identical to the stored cells (max
  absolute difference 0 on every score column, same NaN/divergence pattern, same `best_params`).
  MLP was not re-run (cost); its determinism rests on the fixed `random_state` only.

## Interpretation and caveats
- Added 2026-12-13 (final review): not interpreted here. The results of this run enter the manuscripts only
  through the analysis runs 43 (well comparisons, with the overlays of runs 35/36 and 39–41) and 45 (RMSE);
  interpretation and caveats are in those records and in `paper/journal-standalone/NUMBERS.md`.
- Deviations from the plan: none in design. The worker count changed (6 → 4 → 3) on the resumes after the
  memory stops; it does not affect results.
