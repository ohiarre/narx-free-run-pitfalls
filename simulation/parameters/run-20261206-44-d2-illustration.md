# Run record — run-20261206-44-d2-illustration

## Identification and provenance
- Run ID: run-20261206-44-d2-illustration
- Date / time: 2026-12-06 (seconds); log `simulation/results/logs/run-20261206-44.log`.
- Operator: Abdulmuizz Abdulmalik
- Purpose: as run 38 (illustration figure of the standalone manuscript, chosen post hoc), on the 718-day record.
- Split: 15/9-F-1 C, fold 3 (bounds 502 / 610 / 718), SISO+u_k, LinReg, seed 0, lag 20 (the S-val lag in run 43,
  the same split as run 38). `positive = False`.
- Command: `.venv\Scripts\python illustrate_d2.py --analysis run-20261206-43-j-analysis --run-id
  run-20261206-44-d2-illustration --records-run run-20261206-39-j1-f1c718`.

## Results
- Block R²: train 0.898; validation 0.930 (D2 0.597); test 0.953 (D2 0.769). Run 38 (717 days): 0.954 / 0.733.
- `timeseries.csv`; figure `simulation/figures/js_fig_timeseries.{pdf,png}`.

## Verification / cross-check
- Re-computed scores equal the stored run-39 values (`manifest.json`, `match: true`).

## Addition 2026-12-13 (final review)
- Software: project venv `simulation/python/.venv` (Python 3.14.7, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6,
  scikit-learn 1.9.1, matplotlib 3.11.2; pins of `requirements.txt`, unchanged since 2026-10-22); not written into
  the manifest at run time.
