# Run record — run-20261206-42-data-checks-f1c718

## Identification and provenance
- Run ID: run-20261206-42-data-checks-f1c718
- Date / time: 2026-12-06 (seconds); log `simulation/results/logs/run-42.log`.
- Operator: Abdulmuizz Abdulmalik
- Purpose: repeat the data checks of run 33 (D2 reference score of a perfect static sensor, D1 exposure,
  per-block values) on the records of the 718-day amendment (plan section 10, 2026-12-06).
- Code: `j_data_checks.py` (unchanged), `sidrepro/wells.py` with `CASE_STUDY_END`; commit fbd635c.
- Command: `.venv\Scripts\python j_data_checks.py --run-id run-20261206-42-data-checks-f1c718`

## Results
- `data_checks.csv` (SHA-256 83f82b4f…dbef). Compared with run 33, only the 15/9-F-1 C rows change; the
  rows of the other three wells and the two case-study rows are identical.
- 15/9-F-1 C: 718 days (was 717); r₁ 0.89340; D2 reference (exact) 0.78723 (was 0.78692), now equal to
  the case-study value of run 33 (`case_study_total_correct`); D1: 29 days, 4.04 % (was 29, 4.04 %).
- Per-block values of 15/9-F-1 C change with the fold bounds (e.g. fold 3 test 0.8466 → 0.8586).

## Interpretation
- Table tab:data of both manuscripts: 15/9-F-1 C becomes 718 days, last day 2016-04-21; R²_D2 and D1
  share unchanged at the printed precision (0.787, 4.0 %).
