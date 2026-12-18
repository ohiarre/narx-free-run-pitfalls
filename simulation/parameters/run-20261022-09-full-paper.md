# Run record — run-20261022-09-full-paper

Identical to **run-20261022-01-arx-narx-paper** in every field (data, preprocessing, split, scaling, model structure, criterion, CV, seeds, order-selection rule, free-run definition) except the ones below.

## Identification and provenance
- Run ID: run-20261022-09-full-paper
- Date / time: started 2026-10-22 10:04:29 (local); end 2026-10-25 15:47:23 (last `DONE run-20261022-09-full-paper MLP` with fits; the queue's re-invocation at 2026-10-26 17:04:43–49 found nothing to do)
- Operator: Abdulmuizz Abdulmalik
- Purpose (one line): the **full protocol** for the paper-as-written pipeline (PW): all nine Table-3 regressors, all four Fig. 3 configurations, lags 2–20, 100 candidates, 5×10 repeated K-fold. The best-of-nine selection behind each Fig. 3 bar is then measured, not assumed (phase 3 report §7, item 1).
- Code: `simulation/python/run_reproduction.py`, `sidrepro/*` unchanged since commit 2c168db; driver `simulation/python/run_full_protocol.sh` (committed with this record, on top of c1e86bd).
- Command (one invocation per model, models in the order LinReg, PolyReg, KNN, DecisionTree, SVM, ExtraTrees, RandomForest, GradientBoosting, MLP, alternating with run 10):
  `.venv/Scripts/python -u run_reproduction.py --run-id run-20261022-09-full-paper --target correct --fs correct --models <model> --lags 2-20 --n-iter 100 --cv-folds 5 --cv-repeats 10 --n-jobs 8`
- Log: `simulation/results/logs/full_protocol_runs.log` (shared with run 10).
- Related runs: 01 (same protocol, LinReg/PolyReg only, `--n-jobs -1`), 06 (same pipeline, best-of-paper regressor per row only, CV 5×1). Runs 09/10 supersede neither: they extend them.

## Estimator(s): differences from run 01
- Regressors: all nine (`sidrepro/regressors.py:make`; search spaces from the authors' notebooks, see the package README §5).
- `--n-jobs 8` instead of −1, to limit memory on the 8 GB machine (0.45–1.0 GB free at launch). n_jobs only parallelises the CV fits of RandomizedSearchCV; candidates are drawn in the parent from `random_state=85`, every estimator has `random_state=85`, and the CV splitter `random_state=71`. The worker count is therefore not expected to change results. The LinReg/PolyReg results of this run must equal run 01 exactly, which checks this claim.
- Order of execution: models outer loop and pipelines inner, so an interruption leaves runs 09 and 10 with the same set of completed models. The run can be resumed by re-running the driver (completed (config, model, lag) results are skipped).

## Results (filled 2026-10-27)
- **Status: secondary.** Run 20 (`run-20261024-20-authorsenv-exact-full`) is the authors-equivalent reference. Run 09 is kept as the paper-as-written (PW) full protocol; it is not a reproduction of the authors' printed numbers and is not expected to match them.
- Completeness: each `*_lag_progression.csv` has 171 rows (9 models × 19 lags), 684 in all, with **no duplicate (config, model, lag)** keys, so the concurrent-driver episode of 2026-10-22 12:22 left nothing to de-duplicate.
- Divergent free-runs (`r2_fs_total` NaN): 3 rows, all PolyReg: SISO lag 2, SISO+u_k lags 2 and 3. They are the same rows as in run 01.
- Per-model selected lag and FS R²: `simulation/results/run-20261022-09-full-paper/<config>_best_per_model.csv`. Against the authors' notebooks (`compare_per_lag.py`, `simulation/results/tables/perlag_run09_vs_notebooks.csv`): 0/684 exact, 4/684 within 1e-2. This is expected, because the PW target and free-run definitions differ from the authors' code (phase 3 report §6, D1/D2).
- Best of nine (`compare_best_of_nine.py`, `simulation/results/tables/best_of_nine_run09.csv`):

| Config | (a) highest training FS R² | (b) highest total FS R² (test FS R²) |
|---|---|---|
| SISO | KNN, lag 20, 0.8916 | KNN, lag 20, 0.7627 (0.5391) |
| SISO+u_k | KNN, lag 2, 1.0000 | GradientBoosting, lag 19, 0.9788 (0.9557) |
| MISO | KNN, lag 2, 1.0000 | KNN, lag 2, 0.9005 (0.7285) |
| MISO+u_k | KNN, lag 18, 1.0000 | GradientBoosting, lag 16, 0.9850 (0.9624) |

- Criterion (a) is degenerate for KNN. The selected KNN candidates use `weights="distance"` (e.g. MISO and SISO+u_k lag 2: `n_neighbors=4`), which reproduces every training sample exactly. A free-run started on the training record therefore never departs from the data, so training FS R² = 1. Training-record FS R² is not a usable selection criterion for this regressor; this is an observation from the stored `best_params`, not a separately tested result.

## Verification / cross-check (done 2026-10-27)
- LinReg and PolyReg rows vs run 01: **152/152 bit-identical** in all five R² columns (NaNs in the same places).
- Paper's best regressor per row vs run 06 (CV 5×1): not repeated here. Run 06 differs in CV (5×1 vs 5×10), so its rows are not expected to be equal and this comparison does not test anything.

## Interpretation and caveats
- Execution time is measured on a shared desktop machine; fit times are indicative only.

## Interruptions
- 2026-10-22, about 11:30 local: the session's low-memory guard stopped the driver shell (`run_full_protocol.sh`). This is not a code failure (free RAM was 0.86 GB at 11:30). Completed before the stop: LinReg and PolyReg for both runs 09 and 10. Run 09 KNN was in progress (siso done; siso_uk up to lag 19). Its Python process survived the driver and kept appending to the log. Results are saved per (config, model, lag), so nothing completed is lost, and a re-run of the driver resumes at the first missing lag. Resumption is pending the author's decision (memory).
- 2026-10-22: resumed at the author's request ("continue"). The resume waits for the surviving run 09 KNN process (PID 31836) to exit, so no two processes write the same files, then runs the driver with `JOBS=4` (`--n-jobs 4`) because of low free memory (0.5 GB). n_jobs does not change results: run 09 LinReg at n_jobs 8 equals run 01 at −1 bit for bit. The resume is marked in the log by a `RESUME` line.
- **Correction (2026-10-22 12:35).** The two bullets above are wrong on one point. The low-memory guard stopped only the outer wrapper shell. The original driver (`run_full_protocol.sh`, `--n-jobs 8`, bash PID 34216) kept running and started run 10 KNN at 12:22:53. The queued resume (`JOBS=4`, bash PID 33584) started at the same moment, so two drivers ran concurrently and appended to the same CSVs. Because the seeds are fixed, duplicated (config, model, lag) rows are expected to be identical. They must be checked and de-duplicated (keep the first copy, archive the originals) before any result is used, as was done for run 05. The `START` lines from 12:22:53 onward appear twice in the log.
- **Correction (2026-10-22, after run 15).** The statement that n_jobs does not change results is wrong in general. It holds for LinReg and PolyReg: runs 09/10 equal runs 01/02 bit for bit, and the divergent free-runs are the same. KNN results depend on n_jobs, while being deterministic for fixed n_jobs (run-20261022-15-njobs-check-knn). Run 09 KNN is entirely from n_jobs 8 and is kept. Run 10 KNN (mixed n_jobs 8/4) was removed for recomputation (originals in `*.with_njobs_mix.*`). The remaining models of runs 09/10 must use n_jobs 8. Both drivers were stopped by the author at about 14:19 (last full-protocol log line 14:18:14) (`taskkill` of bash PIDs 27564 and 10796). Resumption is pending.
- 2026-10-22 15:18: resumed at the author's request ("restart runs 09 and 10") with `JOBS=8` (`--n-jobs 8`), single driver, appending to the same log after a `RESUME (user request) after n_jobs cleanup` line. Completed (config, model, lag) rows are skipped; run 10 KNN is recomputed from scratch.
