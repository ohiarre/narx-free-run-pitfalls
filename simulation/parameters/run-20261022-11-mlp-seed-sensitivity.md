# Run record — run-20261022-11-mlp-seed-sensitivity

Sensitivity check from the phase 3 report §7. It asks how much of run 05's MISO+u_k MLP gap to the published value (total FS R² 0.7721 vs 0.7888, −0.0167) is within the spread produced by the MLP's random seed alone.

## Identification and provenance
- Run ID: run-20261022-11-mlp-seed-sensitivity
- Date / time: 2026-10-22, about 12:00 local, concurrent with the resumed runs 09/10 (4 CV workers); fit times are therefore indicative only.
- Operator: Abdulmuizz Abdulmalik
- Code: `simulation/python/mlp_seed_sensitivity.py` (new, committed with this record), which uses `sidrepro/*` unchanged since 2c168db and the helpers `CONFIGS`, `safe`, `git_commit` of `run_reproduction.py`.
- Command (from `simulation/python`):
  `.venv/Scripts/python -u mlp_seed_sensitivity.py --run-id run-20261022-11-mlp-seed-sensitivity --seeds 85,0-99`
- Log: `simulation/results/logs/run11_mlp_seeds.log`. Outputs: `simulation/results/run-20261022-11-mlp-seed-sensitivity/` (`miso_uk_MLP_lag12_seeds.csv`, `..._seed_trajectories.npz`, `summary.json`, `manifest.json`).
- Software: as run 01 (CPython 3.14.7, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1).

## Settings
- Data and pipeline: identical to run 05, i.e. authors-equivalent (`target=authors_csv`, one-step-delayed free-run `predict_fs_delayed`), MISO+u_k, lag n = 12, 28-day static period, 70/30 chronological split, [0,1] scaling.
- Estimator: `MLPRegressor` with run 05's selected hyperparameters, read from its `miso_uk_lag_progression.csv` and held fixed: relu, adam, hidden layers (80, 60, 80, 40), α = 2.0461479e-4, batch 32, early_stopping = True, tol = 3.7622e-4, max_iter 10000. These equal the authors' printed candidate up to the last digit (run 05 record).
- **What varies:** only `random_state` ∈ {85} ∪ {0, …, 99}. In MLPRegressor this sets the weight initialisation, the mini-batch shuffling, and the 10 % early-stopping validation split.
- **What is not repeated:** the RandomizedSearchCV (seed 85 for candidates, 71 for folds). This measures the seed spread of *one* fitted configuration, not of the whole selection pipeline.
- Seed 85 is the project's estimator seed. It is the same value as the authors' notebooks (`sidrepro/regressors.py` docstring), so it is the control. Because 85 also lies in 0–99, it was fitted twice. The two rows are identical, and the statistics below use the 99 other seeds.

## Results (FS R², 99 seeds other than 85)
| | mean | sd | P5 | P95 | min | max | seed 85 (percentile) | published |
|---|---|---|---|---|---|---|---|---|
| train | 0.7545 | 0.0209 | 0.7090 | 0.7844 | 0.6937 | 0.7927 | 0.7691 (74th) | 0.7923 |
| test | 0.7454 | 0.0197 | 0.7082 | 0.7766 | 0.6864 | 0.7923 | 0.7722 (94th) | — |
| total | 0.7535 | 0.0178 | 0.7182 | 0.7762 | 0.6964 | 0.7915 | 0.7721 (91st) | 0.7888 |

- Control: seed 85 reproduces run 05 exactly (max |Δ| = 0.0 on train/test/total FS R²).
- All 99 fits converged (n_iter_ 15–82 epochs). No non-finite free-runs occurred.
- The published total 0.7888 is reached or exceeded by 1 of 99 seeds (seed 9: total 0.7915, train 0.7884). The published train 0.7923 is reached by 1 of 99 (seed 27: train 0.7927, total 0.7812).
- 80/99 seeds are within the phase 2 tolerance ±0.05 of the published total, and 75/99 of the published train value.
- Train and total FS R² across seeds are strongly correlated (Pearson 0.943).

## Interpretation and caveats
- The seed-induced spread at fixed hyperparameters (sd 0.018 on total FS R²) is about the same size as run 05's gap (−0.0167). A gap of this size is therefore within the ordinary variability of this MLP fit and does not by itself point to a pipeline error.
- This does **not** explain the gap. The authors used the same seed value (85), so on an identical numerical path they would have obtained our seed-85 result. The likely remaining sources are differences in the numerical path: scikit-learn/numpy/BLAS versions and platform. The authors' versions are not recorded in what we have read, so this is **unverified**. The run shows only that such perturbations, if they behave like a seed change, produce changes of this order.
- The published values lie in the upper tail of our seed distribution (≈99th percentile). This is consistent with, but does not prove, a favourable draw on the authors' numerical path.
- Single configuration only (MISO+u_k, lag 12). The other three Fig. 3 bars use tree ensembles with the same seed, and their run-05 gaps are ≤0.0097.
