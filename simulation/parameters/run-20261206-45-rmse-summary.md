# Run record — run-20261206-45-rmse-summary

## Identification and provenance
- Run ID: run-20261206-45-rmse-summary
- Date / time: 2026-12-06 (seconds); log `simulation/results/logs/run-20261206-45-rmse.log`.
- Operator: Abdulmuizz Abdulmalik
- Purpose: RMSE counterpart of the phase-J comparisons (author: "Add an RMSE summary"). Post hoc and
  descriptive (plan section 10): the plan stored test RMSE but listed no RMSE comparison.
- Inputs: the tables of analysis run 43 (`j1_best_of_nine`, `j1_per_seed`, `j1_selected_lag_val`,
  `j2_selected`, `j3_selected`, `c5_per_seed`, `manifest.json`) and the well records of runs 30/35/39.
  Nothing is re-selected or re-fitted; every choice is the run-43 choice on validation R².
- Code: `simulation/python/rmse_journal.py`.
- Command: `.venv\Scripts\python rmse_journal.py --analysis run-20261206-43-j-analysis`.
- Implementation: Python 3.14.7, packages as `simulation/python/requirements.txt`.

## Definitions
- Per split-configuration: seed mean of test RMSE (Sm³/d) over seeds with a finite score. Count = number of
  split-configurations in which the first model has the lower RMSE, of those with a finite value on both
  sides; median diff = median of RMSE(second) − RMSE(first) (positive favours the first, as in the R² table).
- C2 optimism in RMSE: RMSE(S-val choice) − RMSE(S-test choice) per seed, seed mean, median.
- Per-well scale: median over the 12 split-configurations; test-block rate: median over the three folds of
  the block mean and standard deviation (numpy, ddof = 0).

## Results
- Outputs in `simulation/results/run-20261206-43-j-analysis/derived/`: `rmse_comparisons.csv`
  (SHA-256 b9b98119…0978), `rmse_wells.csv` (b1d114f3…dfe5).
- Totals (lower RMSE, of n): C1 31/48 (R²: 30), C2 S-val vs S-train 37/48 (35), C3 21/48, C7 20/48,
  C4 MLP 23/48, C4 POLY 14/32, C5 14/45, C8 LinReg 35/48, C8 PolyReg 25/33 (all as on R²).
- Median diff per configuration (SISO / SISO+u_k / MISO / MISO+u_k, Sm³/d): C1 +13.2, −5.5, +15.2, +46.6;
  C8 LinReg +1.2, +92.4, +16.7, +21.1. Optimism 41.8, 42.6, 51.3, 40.1; all 43.9 (max 2829.9).
- Per well (rate mean / s.d.; RMSE best S-val / LinReg / best S-test): F1C 549 / 556; 242 / 271 / 202.
  F11 3030 / 642; 676 / 3348 / 553. F14 3517 / 401; 306 / 284 / 224. F15D 236 / 180; 162 / 159 / 126.

## Verification / cross-check
- The C5 per-seed choice is rebuilt in the script and asserted equal (model and test R²) to run 43's
  `c5_per_seed.csv`.
- Internal consistency: where both sides are single models scored on the same block (C3, C7), R² and
  RMSE must order the two models identically; the RMSE counts equal the R² counts there. Correction
  2026-12-07 (internal review): C8 was listed here as deterministic, but it is a 10-seed mean of
  LinReg/PolyReg (the `positive` option varies with the seed); its RMSE and R² counts are equal
  (35/48, 25/33) as an observation, not by construction.

## Interpretation and caveats
- Unlike on R², the RMSE optimism (median 44 Sm³/d) is of the same order as the C1 margins (−6 to +47 Sm³/d
  per configuration) and smaller than it in MISO+u_k. Both manuscripts state this.
