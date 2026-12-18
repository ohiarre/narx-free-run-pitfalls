# Run record — run-20261022-10-full-authorsequiv

Identical to **run-20261022-09-full-paper** in every field except the pipeline, which is that of **run-20261022-02-arx-narx-authorsequiv** (authors-equivalent, AE: diagnostic emulation of the two behaviours of the authors' public code, D1 and D2 in the phase 3 report §6).

- Run ID: run-20261022-10-full-authorsequiv
- Date / time: first invocation after run 09's LinReg on 2026-10-22; end 2026-10-27 03:29:19 (`DONE run-20261022-10-full-authorsequiv MLP`, then queue `ALL_DONE`). The last MLP lags (SISO+u_k 13–20, MISO, MISO+u_k) ran 2026-10-26 17:04 – 2026-10-27 03:29 with no other run competing for CPU
- Purpose (one line): the full protocol (nine regressors, lags 2–20, 100 candidates, CV 5×10) for the AE pipeline, so that the best-of-nine selection behind each published Fig. 3 bar can be compared with the authors' printed values.
- Command (per model, alternating with run 09):
  `.venv/Scripts/python -u run_reproduction.py --run-id run-20261022-10-full-authorsequiv --target authors_csv --fs delayed --models <model> --lags 2-20 --n-iter 100 --cv-folds 5 --cv-repeats 10 --n-jobs 8`
- Changed settings vs run 09: `--target authors_csv` (thousands-separator parsing of the volumes), `--fs delayed` (one-step-delayed free-run); see run 02 for their exact definitions.
- Related runs: 02 (same pipeline, LinReg/PolyReg), 05 (paper's best regressor at the published lag, full CV), 07 (paper's best regressor, lags 2–20, CV 5×1).

## Results (filled 2026-10-27)
- **Status: secondary, superseded by run 20** (`run-20261024-20-authorsenv-exact-full`) as the authors-equivalent reference. Run 20 differs in inputs (`authors_csv`), n_jobs (6) and package versions; see its record.
- Completeness: 684 rows (4 configurations × 9 models × 19 lags), **no duplicate (config, model, lag)** keys. Run 10 KNN is the n_jobs 8 recomputation; the mixed-n_jobs originals are kept in `*.with_njobs_mix.*`.
- Per lag against the authors' notebooks (`compare_per_lag.py`, `simulation/results/tables/perlag_run10_vs_notebooks.csv`, Δ on total-record FS R²): **98/684 exact (≤1e-9), 400/684 ≤1e-4, 636/684 ≤1e-2**, against 425 / 503 / 674 for run 20. Exact by regressor: DecisionTree 72, KNN 18, GradientBoosting 3, RandomForest 3, LinReg 1, MLP 1, the others 0. LinReg and PolyReg are all within 1e-4 (max 1.5e-5); the run-20 change of inputs to `authors_csv` is what makes them exact.
- Selected lag equals the notebook in 28/36 (configuration, regressor) pairs; R² equal at 6 decimals in 16/36 (`compare_best_of_nine.py`, `simulation/results/tables/best_of_nine_run10.csv`).
- Best of nine by total-record FS R²:

| Config | Run 10 | Authors' notebooks | Run 20 |
|---|---|---|---|
| SISO | MLP, lag 17, 0.643090 | MLP 0.643090 | MLP 0.643090 |
| SISO+u_k | RandomForest, lag 19, 0.762262 | RandomForest 0.761553 | RandomForest 0.761892 |
| MISO | ExtraTrees, lag 9, 0.722139 | GradientBoosting 0.756572 | GradientBoosting 0.752490 |
| MISO+u_k | ExtraTrees, lag 8, 0.783615 | MLP 0.788762 | MLP 0.788762 |

- Run 10 picks the notebooks' regressor in 2 of 4 configurations, against 4 of 4 for run 20. In MISO the cause is the selected lag: GradientBoosting is selected at lag 10 (0.719446), whereas at the notebooks' lag 19 it gives 0.746889, which would beat ExtraTrees. In MISO+u_k the cause is the MLP values themselves: run 10 MLP at the notebooks' lag 12 gives 0.772091 (notebook 0.788762), still below ExtraTrees. Run 20 recovers both.

## Verification / cross-check (done 2026-10-27)
- LinReg and PolyReg rows vs run 02: **152/152 bit-identical** in all five R² columns.
- RandomForest (SISO lag 15, SISO+u_k lag 19), GradientBoosting (MISO lag 19), MLP (MISO+u_k lag 12) vs run 05: **4/4 bit-identical** in `r2_fs_total`, with identical `best_params`.

## Interruptions
- 2026-10-22, about 11:30 local: the session's low-memory guard stopped the driver shell (`run_full_protocol.sh`). This is not a code failure (free RAM was 0.86 GB at 11:30). Completed before the stop: LinReg and PolyReg for both runs 09 and 10. Run 09 KNN was in progress (siso done; siso_uk up to lag 19). Its Python process survived the driver and kept appending to the log. Results are saved per (config, model, lag), so nothing completed is lost, and a re-run of the driver resumes at the first missing lag. Resumption is pending the author's decision (memory).
- 2026-10-22: resumed at the author's request ("continue"). The resume waits for the surviving run 09 KNN process (PID 31836) to exit, so no two processes write the same files, then runs the driver with `JOBS=4` (`--n-jobs 4`) because of low free memory (0.5 GB). n_jobs does not change results: run 09 LinReg at n_jobs 8 equals run 01 at −1 bit for bit. The resume is marked in the log by a `RESUME` line.
- **Correction (2026-10-22 12:35).** The two bullets above are wrong on one point. The low-memory guard stopped only the outer wrapper shell. The original driver (`run_full_protocol.sh`, `--n-jobs 8`, bash PID 34216) kept running and started run 10 KNN at 12:22:53. The queued resume (`JOBS=4`, bash PID 33584) started at the same moment, so two drivers ran concurrently and appended to the same CSVs. Because the seeds are fixed, duplicated (config, model, lag) rows are expected to be identical. They must be checked and de-duplicated (keep the first copy, archive the originals) before any result is used, as was done for run 05. The `START` lines from 12:22:53 onward appear twice in the log.
- **Correction (2026-10-22, after run 15).** The statement that n_jobs does not change results is wrong in general. It holds for LinReg and PolyReg: runs 09/10 equal runs 01/02 bit for bit, and the divergent free-runs are the same. KNN results depend on n_jobs, while being deterministic for fixed n_jobs (run-20261022-15-njobs-check-knn). Run 09 KNN is entirely from n_jobs 8 and is kept. Run 10 KNN (mixed n_jobs 8/4) was removed for recomputation (originals in `*.with_njobs_mix.*`). The remaining models of runs 09/10 must use n_jobs 8. Both drivers were stopped by the author at about 14:19 (last full-protocol log line 14:18:14) (`taskkill` of bash PIDs 27564 and 10796). Resumption is pending.
- 2026-10-22 15:18: resumed at the author's request ("restart runs 09 and 10") with `JOBS=8` (`--n-jobs 8`), single driver, appending to the same log after a `RESUME (user request) after n_jobs cleanup` line. Completed (config, model, lag) rows are skipped; run 10 KNN is recomputed from scratch.
