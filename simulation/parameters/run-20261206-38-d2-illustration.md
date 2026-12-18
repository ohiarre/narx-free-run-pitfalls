# Run record — run-20261206-38-d2-illustration

## Identification and provenance
- Run ID: run-20261206-38-d2-illustration
- Date / time: 2026-12-06 (seconds); log `simulation/results/logs/run-38.log`.
- Operator: Abdulmuizz Abdulmalik
- Purpose: time series of measured output, correct free run and delayed (D2) free run of one model, for the
  standalone manuscript's illustration figure. Chosen post hoc for illustration (labelled as such in the paper).
- Split: well 15/9-F-1 C, fold 3 (bounds 501 / 609 / 717 days), SISO+u_k, LinReg, seed 0, lag n = 20 (the S-val
  lag in run 37). Hyperparameters found: `positive = False`.
- Code: `illustrate_d2.py` (re-fit as in `run_j1_regressors.run_cell`); commit 58e65c6 (dirty in figure files only).
- Command: `.venv\Scripts\python illustrate_d2.py --analysis run-20261206-37-j-analysis
  --run-id run-20261206-38-d2-illustration`.

## Results
- `timeseries.csv` (SHA-256 c3e9140f…faf9): day, date, block, measured, free_run, free_run_d2 in Sm³/d.
- Block R²: train 0.898; validation 0.937 (D2 0.634); test 0.954 (D2 0.733).
- Figure: `simulation/figures/js_fig_timeseries.{pdf,png}` via `make_figures_standalone.py`.

## Verification / cross-check
- The re-computed scores equal the stored run-30 / run-37 values to 1e-12 (`manifest.json`, `match: true`).
- Superseded 2026-12-06 by run 44 (same split on the 718-day record).
