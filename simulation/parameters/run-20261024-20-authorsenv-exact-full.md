# Run record — run-20261024-20-authorsenv-exact-full

The authors-equivalent (AE) full protocol under the closest emulation of the authors' setup found in runs 15–19. It supersedes run 10 as the AE reference. The plan and the evaluation rules were fixed beforehand in `reports/2026-10-23_run20_plan.md`.

## Identification and provenance
- Run ID: `run-20261024-20-authorsenv-exact-full`
- Date / time: 2026-10-24 00:54:30 – 2026-10-26 17:02:33 local (log `simulation/results/logs/run20.log`).
- Operator: Abdulmuizz Abdulmalik
- Code: commit 22014ec for LinReg, PolyReg and KNN, and 01b514d from DecisionTree on. The two differ only in documentation, so the pipeline is identical.
- Driver: `simulation/python/run_exact_protocol.sh`, models as the outer loop. It was started detached (bash PID 30868) and finished with `ALL_DONE`; there were no `FAILED` lines.
- Environment: `.venv-authors` with CPython 3.11.3, scikit-learn 1.2.2, numpy 1.24.2, pandas 2.0.0, scipy 1.10.1, joblib 1.2.0 and threadpoolctl 3.1.0, on Windows 11 with PyPI wheels. The authors used Linux and conda-forge.
- Data: `simulation/data/Volve production data.xlsx`, SHA-256 514d4e38… (recorded in `manifest.json`).
- Command per model (from `simulation/python`):
  `.venv-authors/Scripts/python -u run_reproduction.py --run-id run-20261024-20-authorsenv-exact-full --target authors_csv --fs delayed --inputs authors_csv --models <model> --lags 2-20 --n-iter 100 --cv-folds 5 --cv-repeats 10 --n-jobs 6`
- Changes from run 10:
  - `--inputs authors_csv`: input columns rounded half up as in the authors' CSV (run 17).
  - `--n-jobs 6`: the authors' `RandomizedSearchCV(n_jobs=6)` (runs 15/16).
  - The authors' package versions (runs 18/19).
  - All other settings are identical: 28-day static period, 70/30 chronological split, seeds 85/71, RepeatedKFold 5×10, 100 candidates, lags 2–20, all four configurations.

## Concurrency
- Until 2026-10-26 about 01:15, run 20 shared the 12 logical CPUs with the run 09/10 driver: run 10 GradientBoosting, then run 09 MLP, then run 10 MLP. The user then stopped that driver.
- The sharing inflates `fit_seconds` but cannot change results, because each run depends only on its own n_jobs and seeds.
- No second process wrote to this run. The per-run lock (commit 22014ec) excludes that; each `*_lag_progression.csv` has 171 rows, 9 models × 19 lags, with no duplicate (model, lag).
- After `ALL_DONE`, the queue (`run_queue_20261024.sh`) re-invoked the driver, which skips all completed lags. That added a manifest entry with no fits.

## Results: per lag against the authors' notebook printouts
`compare_per_lag.py run-20261024-20-authorsenv-exact-full --out simulation/results/tables/perlag_run20_vs_notebooks.csv`. There are 684 rows (4 configurations × 9 regressors × 19 lags), and Δ = ours − notebook in free-run R² over the whole record.

| Regressor | exact (≤1e-9) | ≤1e-4 | max abs Δ | selected lag = notebook | run 10, exact |
|---|---|---|---|---|---|
| LinReg | 76/76 | 76/76 | 1.4e-14 | 4/4 | 1/76 |
| PolyReg | 76/76 | 76/76 | 3.5e-15 | 4/4 | 0/76 |
| KNN | 51/76 | 72/76 | 3.3e-01 | 4/4 | 18/76 |
| DecisionTree | 75/76 | 75/76 | 8.7e-04 | 4/4 | 72/76 |
| SVM | 38/76 | 47/76 | 1.2e-03 | 3/4 | 0/76 |
| ExtraTrees | 1/76 | 12/76 | 1.0e-01 | 4/4 | 0/76 |
| RandomForest | 3/76 | 25/76 | 8.3e-03 | 3/4 | 3/76 |
| GradientBoosting | 31/76 | 45/76 | 2.4e-02 | 4/4 | 3/76 |
| MLP | 74/76 | 75/76 | 2.3e-02 | 4/4 | 1/30 (run 10 MLP incomplete) |
| **All** | **425/684** | **503/684** | | **34/36** | 98/638 |

- **674 of 684 rows are within 1e-2.** The 10 rows beyond that are:
  - SISO KNN lag 2: +0.327.
  - ExtraTrees: SISO lags 5 and 13 (−0.019 and −0.103), MISO lag 20 (−0.012).
  - GradientBoosting: SISO+u_k lag 6, MISO lags 2, 7 and 11, MISO+u_k lag 5, all between 0.014 and 0.024.
  - MLP: MISO+u_k lag 16 (+0.023).
- **Selected lag:** the two pairs that differ are MISO SVM (ours 11, notebook 12) and MISO+u_k RandomForest (16 against 20).
- **KNN:** of the 25 non-exact lags, 21 differ by ≤ 1e-7. The 4 real differences are SISO lags 2, 5, 6 and 7, unchanged from run 17/18.

## Results: selected models and the Fig. 3 bars
`compare_best_of_nine.py run-20261024-20-authorsenv-exact-full --out simulation/results/tables/best_of_nine_run20.csv` compares the 36 selected (configuration, regressor) results with the `NB-*` rows. The lag matches in 34 of 36, and the R² is equal at the 6 printed decimals in 22 of 36.

Best of nine per configuration, by total-record free-run R²: this is the criterion that reproduces the Fig. 3 bars (`published_reference_values.md`).

| Config | Run 20 | Authors' notebooks | Paper Fig. 3 bar |
|---|---|---|---|
| SISO | MLP, lag 17, 0.643090 | MLP 0.643090 | RandomForest 0.643 (notebook RF 0.642703; see note) |
| SISO+u_k | RandomForest, lag 19, 0.761892 | RandomForest 0.761553 | RandomForest 0.762 |
| MISO | GradientBoosting, lag 19, 0.752490 | GradientBoosting 0.756572 | GradientBoosting 0.756 |
| MISO+u_k | **MLP, lag 12, 0.788762** | MLP 0.788762 | MLP 0.789 |

- Run 20 picks the same best regressor as the authors' notebooks in all four configurations.
- It also equals the regressor of the paper's bar in three of the four. In SISO, the paper's figure shows RandomForest although the notebook's MLP is higher by 0.0004. That is a discrepancy between the authors' figure and their own notebook, not something our run introduced.
- The bar values are equal to 6 decimals in SISO and MISO+u_k. They are within 0.0004 in SISO+u_k, and 0.004 below in MISO (GradientBoosting).

## Conclusion
- Run 20 is the closest reproduction so far: 425 of 684 per-lag values are exact, against 98 in run 10.
- **Exact at essentially every lag:**
  - ARX (LinReg) and NARX (PolyReg) at every lag.
  - DecisionTree at every lag but one (MISO lag 11).
  - MLP at every lag but one (MISO+u_k lag 16). In run 11, MLP was the largest unexplained gap.
- **Not exact:** the randomised tree ensembles, SVM at about half the lags, and SISO KNN lags 2, 5, 6 and 7.
- **Not tested:** the remaining differences are unchanged across package versions (runs 18/19). The most likely remaining cause is platform numerics (Linux/conda-forge OpenBLAS against Windows wheels), which affect which candidate wins in `RandomizedSearchCV` when CV scores are nearly tied. Neither that nor the KNN tie-breaking hypothesis has been tested. A Linux test would need a system install (WSL); it was offered on 2026-10-24 and has not been requested.
- **The paper's headline results** are reproduced with the same regressors: the per-configuration best regressors and the MISO+u_k MLP bar (0.788762). The one regressor difference is SISO, where the published figure itself differs from the authors' notebook.
