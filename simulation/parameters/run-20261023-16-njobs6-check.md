# Run record — run-20261023-16-njobs6-check

Determinism check, prompted by the per-lag comparison of run 10 with the authors' notebooks. Does the authors' worker count (`n_jobs=6`) reproduce their per-lag values where run 10 (`--n-jobs 8`) does not?

## Identification and provenance
- Run IDs: `run-20261023-16-njobs6-check-knn` and `run-20261023-16-njobs6-check-dt` (one results directory each, in `simulation/results/`).
- Date / time: 2026-10-23 13:46:08–14:07:54 local. Ran concurrently with the run 09/10 driver (8 workers), so the timings are inflated; results are not affected (deterministic for fixed n_jobs, run 15).
- Operator: Abdulmuizz Abdulmalik
- Code: `run_reproduction.py` at commit 68267ff (code unchanged since f850262).
- Commands (from `simulation/python`):
  - `.venv/Scripts/python -u run_reproduction.py --run-id run-20261023-16-njobs6-check-knn --configs siso --models KNN --lags 2,5,6,7,8,18 --target authors_csv --fs delayed --n-jobs 6`
  - `.venv/Scripts/python -u run_reproduction.py --run-id run-20261023-16-njobs6-check-dt --configs miso --models DecisionTree --lags 11,16,20 --target authors_csv --fs delayed --n-jobs 6`
- All other settings: as run 10 (authors-equivalent pipeline, 28-day static period, 100 candidates, RepeatedKFold 5×10, seeds 85/71, inputs at xlsx precision).

## Why
- The authors' notebooks print OSA and FS R² (train, total) for **every** lag of every regressor ("Trying order" stream output of `Volve-Dataset/Integrated{SISO,SISO-Static,MISO,MISO-Static}.EXPORT.W1.ipynb`, github.com/prj-phcp/sklearn-sid, branch `master`, read 2026-10-23): 36 regressor/configuration pairs × 19 lags = 684 rows. Their arg-max (rule `|R²_FS,train − 1| < |best − 1|`, i.e. highest train FS R², first lag on ties) equals the reference table `published_reference_values.csv` for 36/36 pairs.
- Against these rows, run 10 (n_jobs 8) is exact (|Δ| < 1e-4 in FS total) at all 19 lags for LinReg, PolyReg and, apart from a few lags, KNN and DecisionTree; it differs at most lags for SVM and ExtraTrees. The selected lag differs for MISO DecisionTree (16 vs 20) and MISO SVM (11 vs 12).
- All four notebooks call `RandomizedSearchCV(..., n_jobs=6, ...)`. No run so far used 6.

## Results (FS R² train / total)
| config | model | lag | run 10 (n_jobs 8) | run 16 (n_jobs 6) | notebook |
|---|---|---|---|---|---|
| siso | KNN | 2 | 0.5393 / 0.5266 | 0.5393 / 0.5266 | 0.1764 / 0.1996 |
| siso | KNN | 5 | 0.4696 / 0.4335 | 0.4696 / 0.4335 | 0.4619 / 0.4271 |
| siso | KNN | 6 | 0.4628 / 0.4252 | 0.4628 / 0.4252 | 0.4613 / 0.4219 |
| siso | KNN | 7 | 0.4880 / 0.4585 | 0.4880 / 0.4585 | 0.4900 / 0.4598 |
| siso | KNN | 8 | 0.4726 / 0.4697 | **0.504067 / 0.485230** | **0.504067 / 0.485230** |
| siso | KNN | 18 | 0.5186 / 0.5426 | **0.495762 / 0.521419** | **0.495762 / 0.521419** |
| miso | DecisionTree | 11 | 0.6225 / 0.6039 | 0.6225 / 0.6039 (bit-equal to run 10) | 0.6225 / 0.6048 |
| miso | DecisionTree | 16 | 0.6479 / 0.6451 | 0.6479 / 0.6451 (bit-equal) | 0.1535 / 0.1631 |
| miso | DecisionTree | 20 | 0.6384 / 0.6393 | 0.6384 / 0.6393 (bit-equal) | 0.6384 / 0.6393 |

## Conclusion
- n_jobs 6 reproduces the notebook at KNN lags 8 and 18, where n_jobs 8 does not; it equals n_jobs 4 there (run 15). It does not fix KNN lags 2, 5, 6, 7.
- DecisionTree is unaffected by n_jobs (bit-equal), as expected for an estimator without multithreaded arithmetic. Its mismatch must have another cause.
- A second cause was found the same day: the authors' inputs are rounded as printed in their CSV (commit 44a52ab, `--inputs authors_csv`; with it deterministic ARX equals the notebook printouts to ≤ 3e-15 at all 19 lags, SISO and MISO). The combined test (rounded inputs + n_jobs 6) is run 17.
- The thread mechanism of the n_jobs effect is still not verified (run 15 record).
