# Run record — run-20261022-15-njobs-check-knn

Determinism check, prompted by run 10. Does the worker count `--n-jobs` change results?

## Identification and provenance
- Run IDs: `run-20261022-15-njobs-check-knn-j4` and `-j8` (one results directory each, in `simulation/results/`).
- Date / time: 2026-10-22 14:20:15–14:31:33 local (manifests), concurrent with run 14 (2 workers).
- Operator: Abdulmuizz Abdulmalik
- Code: `run_reproduction.py` at commit 119c360 (unchanged since, apart from the default-preserving `--static-period` option of f850262).
- Commands (from `simulation/python`), with `j` = 4, then 8:
  `.venv/Scripts/python -u run_reproduction.py --run-id run-20261022-15-njobs-check-knn-j$j --target authors_csv --fs delayed --configs siso --models KNN --lags 8,18 --n-jobs $j`
- All other settings: as run 10 (authors-equivalent pipeline, 28-day static period, 100 candidates, RepeatedKFold 5×10, seeds 85/71).

## Why
Two drivers of runs 09/10 ran concurrently by mistake: `--n-jobs 8` and `--n-jobs 4` (see the run 10 record). Both computed run 10 SISO KNN for all lags 2–20.
- At 17 lags the copies selected the same hyperparameters. Their CV scores still differed slightly at most lags (up to about 2e-4).
- At lags 8 and 18 they selected different `n_neighbors`.

## Results
| lag | n_jobs | CV R² (OSA) | selected | FS R² train | FS R² total | equals run 10 row |
|---|---|---|---|---|---|---|
| 8 | 4 | 0.744031 | k = 11, distance | 0.5041 | 0.4852 | 52 |
| 8 | 8 | 0.744376 | k = 9, distance | 0.4726 | 0.4697 | 50 |
| 18 | 4 | 0.712088 | k = 5, distance | 0.4958 | 0.5214 | 73 |
| 18 | 8 | 0.712219 | k = 6, distance | 0.5186 | 0.5426 | 68 |

Each n_jobs value reproduces one of the two run-10 copies exactly, in all logged columns.

## Conclusion
- For a **fixed** n_jobs the pipeline is deterministic (repeat runs are bit-identical).
- **KNN results depend on n_jobs.** The earlier statement in the run 09/10 records, that n_jobs does not change results, was tested only on LinReg (and, now, PolyReg: runs 09/10 equal runs 01/02 for both). It is wrong in general.
- The mechanism is not verified. The likely cause is that joblib/threadpoolctl limits the BLAS/OpenMP threads per worker according to n_jobs. KNN distances are computed with BLAS, so rounding can change with the thread count, which re-orders near-tied neighbours and shifts CV scores. Near-tied candidates in RandomizedSearchCV can then swap.
- The size of the effect seen here is up to 0.03 in FS R² at a given lag. The effect on the per-model selected lag was not measured.

## Consequences (actions taken)
- Run 10 KNN rows were produced under mixed n_jobs and could not all be attributed to one process. They were all removed, so a resume recomputes them with `--n-jobs 8` (`strip_model_rows.py ... --model KNN --tag with_njobs_mix --apply`). The originals are kept as `*_lag_progression.with_njobs_mix.csv` and `*_KNN_trajectories.with_njobs_mix.npz`.
- Run 09 KNN came entirely from the n_jobs 8 process (its n_jobs 4 invocation computed no lag; manifest), so it is kept.
- The remaining models of runs 09/10 must use n_jobs 8 throughout (driver comment updated).
- Comparisons across runs with different n_jobs (runs 01/02/05 at −1 vs runs 09/10 at 8 and runs 12–14 at 2) carry this caveat for every regressor except LinReg/PolyReg, where equality was checked.
