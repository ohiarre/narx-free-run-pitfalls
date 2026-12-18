# Run record — run-20261203-33-d2-ceiling-d1-exposure

## Identification and provenance
- Run ID: run-20261203-33-d2-ceiling-d1-exposure
- Date / time: 2026-12-03 12:13:34 (complete)
- Operator: Abdulmuizz Abdulmalik
- Purpose: J5 and J6 of the journal plan: data computations only, no model fitting.
  - J5: the R² that the delayed free run (D2) gives a perfect static model on each record and block.
  - J6: the share of days exposed to the thousands-separator misparse (D1).
- Design: `reports/2026-12-03-journal-experiment-plan.md`, sections J5 and J6 (commit 70541a8).
- Code: `simulation/python/j_data_checks.py`, `sidrepro/wells.py`, at commit 70541a8 (manifest `-dirty`:
  only the untracked local file `simulation/python/show_live.py`, not imported).
- Command: `.venv\Scripts\python j_data_checks.py --run-id run-20261203-33-d2-ceiling-d1-exposure`
- Implementation: Python
- Software: Python 3.14.7; numpy 2.5.4, pandas 3.0.6; Windows 11 Pro (10.0.26300). Deterministic (no RNG).

## Data
- `simulation/data/Volve production data.xlsx`, SHA-256 514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae.
- Records and fold blocks as run-20261203-30-j1-regressors. Two extra rows for the case-study record (718 days):
  - the correctly parsed target;
  - the target as the authors' CSV parsing gives it.

## Method
- J5: for target y on a block of length N with lag-1 autocorrelation r₁, the exact D2 score of a
  perfect static model, R² = 2r₁ − 1 − (e₀² − e_{N−1}²)/S
  (`theory/derivations/delayed-free-run.md`, Result 4).
  - The table also gives 2r₁ − 1 and the directly computed R² of the one-day-shifted target
    (`r2_shifted`). It agrees with `exact` to 5.0e-16 (max over the 30 rows).
- J6: the share of record days with oil or water ≥ 1000 Sm³/d (values the authors' parsing divides by
  1000), and the share of days on which the parsed liquid rate differs from oil + water.

## Results
- `simulation/results/run-20261203-33-d2-ceiling-d1-exposure/data_checks.csv`,
  SHA-256 1b391ddae2f9f2d6c28b63e4e27c3b1edac4c5342927a7fad2adf1cfe3d31478.

  | Record | Days | r₁ | D2 reference R² (exact) | D1 days affected | D1 share |
  |---|---|---|---|---|---|
  | F1C | 717 | 0.8932 | 0.7869 | 29 | 4.04 % |
  | F11 | 953 | 0.9415 | 0.8797 | 808 | 84.78 % |
  | F14 | 568 | 0.6593 | 0.3595 | 554 | 97.54 % |
  | F15D | 953 | 0.9293 | 0.8591 | 0 | 0.00 % |
  | case study, correct target | 718 | 0.8934 | 0.7872 | | |
  | case study, authors' parsing | 718 | 0.8679 | 0.7358 | | |

  Per-block values (validation and test of each fold) are in the CSV; on the test blocks they range
  from 0.028 (F14 fold 1) to 0.906 (F15D fold 3).
- On every record, the days with a parsed rate that differs from oil + water equal the days affected.

## Verification / cross-check
- `exact` against the direct computation `r2_shifted`: agreement to round-off on all 30 rows.
- `verification/check_journal.py` V1 (D2 transfer-function and reference-score checks): pass.

## Interpretation and caveats
- The D2 quantity is a reference score, not an upper bound. A model that partly anticipates y_k can
  exceed it: the case-study AE MLP scored 0.789, against 0.736 for the authors-parsed target.
- On short blocks the score varies widely between blocks of the same well (F14: −0.09 to 0.81). Any
  comparison with it is per block.
- Deviations from the plan: none.
