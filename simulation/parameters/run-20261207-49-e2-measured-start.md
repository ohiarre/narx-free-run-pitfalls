# Run record — run-20261207-49-e2-measured-start

## Identification and provenance
- Run ID: run-20261207-49-e2-measured-start
- Date / time: 2026-12-07 04:59 (seconds).
- Operator: Abdulmuizz Abdulmalik
- Purpose: follow-up E2 (post hoc), "how much of the OE test score comes from the measured start?"
- Design: `reports/2026-12-07-followup-experiment-plan.md`, Section E2 (committed in 70c7e44 before this run).
- Code: `simulation/python/followup_measured_start.py` (new; committed with this record), at commit 70c7e44
  plus that script (manifest `git_commit` reads `-dirty` because the script was untracked when it ran).
- Command: `.venv\Scripts\python followup_measured_start.py --run-id run-20261207-49-e2-measured-start`.
- Implementation: Python 3.14.7, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6 (manifest). Deterministic.

## Inputs
- Selected models: `j2_selected.csv` of run 43, rule val, variants ARX and OE-r (48 + 48).
- OE-r parameters: `theta/` of run 31 (F11, F14, F15D) and run 40 (F1C, 718 days); restart with the lowest
  training cost at the selected lag (same `pick` as the analysis). ARX re-fitted by `oe.arx_ls` (deterministic).
- Records: `records/<well>.pkl` of the same J2 runs; folds, scaling and configurations as in J2.

## Method
- Measured start: test-block free run started from the measured outputs before the block (`run_j2_oe.scores`).
- Continuous: one free run from the start of the record (initial conditions y[0..n−1]) through training and
  validation into the test block; scored on the test block only. Diverged if non-finite or |y| ≥ 1e6 anywhere.
- d = R²(measured) − R²(continuous); d_rmse = RMSE(continuous) − RMSE(measured), Sm³/d.

## Results (`_summary.txt`, `per_model.csv`)
- Measured-start scores reproduce run 43: 96 of 96 (|Δ| ≤ 1e-9). No continuous run diverged.
- OE-r with ρ > 0.99 (17): median d = 0.002 (IQR −0.038 to 0.935); d > 0 in 9 of 17.
- OE-r with ρ ≤ 0.99 (31): median d = 0.008 (IQR −0.012 to 0.097); d > 0 in 17 of 31.
- ARX (48): median d = 0.004 (IQR −0.006 to 0.234); d > 0 in 29 of 48.
- Spearman correlation of d with ρ over the 48 OE-r models: −0.019.
- Descriptive, not in the plan: |d| > 0.1 in 11 of 17 boundary models (8 positive, 3 negative) and in 11 of 31
  interior models (8 positive, 3 negative). Among models with a positive measured-start test R² (9 boundary, 17
  interior), |d| > 0.1 in 4 of 9 and 4 of 17; the largest gain from the measured start is F1C fold 2 MISO
  (ρ = 0.995; 0.700 measured, −0.234 continuous). The largest |d| values come from models with test R² far below
  zero (F11).

## Interpretation and caveats
- By the reading fixed in the plan, the median effect of the measured start is about the same for boundary and
  interior OE-r models (0.002 vs 0.008), so the draft's suspicion that the measured start carries part of the
  boundary models' score is not supported as a typical effect. Boundary models are more often sensitive to the
  start in either direction (|d| > 0.1 in 11 of 17 vs 11 of 31), descriptive only.
- d mixes the information in the measured start with the error the model accumulates over the training and
  validation blocks in the continuous run; it is not a clean initial-condition share.
