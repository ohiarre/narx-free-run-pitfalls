# Run record — run-20261022-14-nonlinear-authorsequiv-publag-static14

Identical to **run-20261022-05-nonlinear-authorsequiv-publag** (authors-equivalent pipeline, the paper's best regressor per configuration at its published lag, 100 candidates, RepeatedKFold 5×10) except for **static period 14 days** and **`--n-jobs 2`** (run 05: −1). The data record (N = 732, n_train = 512) is as in run 12's record.

- Date / time: 2026-10-22 13:08:18–14:59:33 (four invocations; manifest). Code: HEAD db5c4cb. The `simulation/python` code is identical to 119c360 (`git diff --stat 119c360 db5c4cb -- simulation/python` is empty). The `-dirty` flag is from the untracked `compare_static_period.py`. Driver `run_static14.sh`; log `simulation/results/logs/static14_runs.log`.
- **Incident.** The log shows the miso GradientBoosting `START` line twice at 13:44:51. Only one process ran it (one `run_reproduction.py` process for run 14 in the process lists taken during the run), and each configuration CSV has exactly one row.
  - A comment in `run_static14.sh` was edited at about 14:33, while bash was executing the script. Bash reads scripts incrementally, but the driver ended normally (`ALL_DONE` at 14:59:34, no errors).
- Commands: see `run_static14.sh` (one invocation per configuration with `--configs <cfg> --models <model> --lags <published lag>`).

## Results (FS R² train / test / total)
| config | model, lag | 28 d (run 05) | 14 d (run 14) | Δ total | published total | run 14 − published |
|---|---|---|---|---|---|---|
| SISO | RandomForest, 15 | 0.632 / 0.655 / 0.643 | 0.603 / 0.664 / 0.626 | −0.017 | 0.6427 | −0.017 |
| SISO+u_k | RandomForest, 19 | 0.772 / 0.738 / 0.762 | 0.744 / 0.727 / 0.739 | −0.024 | 0.7616 | −0.023 |
| MISO | GradientBoosting, 19 | 0.761 / 0.714 / 0.747 | 0.741 / 0.671 / 0.717 | −0.030 | 0.7566 | −0.040 |
| MISO+u_k | MLP, 12 | 0.769 / 0.772 / 0.772 | 0.747 / 0.755 / 0.751 | −0.022 | 0.7888 | −0.038 |

- Selected hyperparameters: SISO RF is identical to run 05. The other three differ (full parameter sets in the `best_params` column of the run-05 and run-14 `*_lag_progression.csv` files). For example, the MLP selects (80, 20, 20, 80), α = 0.046, batch 64, no early stopping, instead of the authors' (80, 60, 80, 40).

## Interpretation and caveats
- The 14-day cut lowers the total FS R² of all four best-of-paper models, by 0.017–0.030. All stay within ±0.05 of the published values; the largest gap is −0.040.
- Two confounders cannot be separated here:
  - (i) The worker count differs from run 05 (2 vs all cores). KNN results are known to depend on it (run 15); for RF/GB/MLP this was not tested.
  - (ii) For the MLP, seed variability alone has sd 0.018 at fixed hyperparameters (run 11), the same order as the Δ here.
- Lags are fixed at the published values, not re-selected for the 14-day record.
