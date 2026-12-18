# Run record — run-20261023-19-authorsenv-check

Diagnostic check: with the authors' package versions, which of the remaining non-KNN per-lag mismatches of run 17 disappear? Same lags and settings as run 17; only the environment differs.

## Identification and provenance
- Run ID: `run-20261023-19-authorsenv-check` (one results directory, several invocations; `manifest.json` lists them).
- Date / time:
  - First session: 2026-10-23 15:43:30 to about 15:51. the session's low-memory guard killed the background task after MISO DecisionTree 11/16, MISO+u_k DecisionTree 19, SISO SVM 2/20 and MISO SVM 11 (all kept).
  - Restarted by author request at 21:34:49 with the same commands; completed lags were skipped. Finished at 21:46:08.
  - Both sessions ran concurrently with the run 09/10 driver (8 workers); free RAM was about 0.4 GB.
- Operator: Abdulmuizz Abdulmalik
- Code: commit 413b596 (no pipeline change since).
- Environment: authors-version venv `.venv-authors` (CPython 3.11.3, scikit-learn 1.2.2, numpy 1.24.2, pandas 2.0.0, scipy 1.10.1, joblib 1.2.0, threadpoolctl 3.1.0), Windows 11, PyPI wheels.
- Commands (from `simulation/python`):
  `.venv-authors/Scripts/python -u run_reproduction.py --run-id run-20261023-19-authorsenv-check --configs <c> --models <m> --lags <lags> --target authors_csv --fs delayed --inputs authors_csv --n-jobs 6`
  with (c, m, lags) = (miso, DecisionTree, 11,16), (miso_uk, DecisionTree, 19), (siso, SVM, 2,20), (miso, SVM, 11,12), (siso, ExtraTrees, 2,14).
- All other settings: as run 17.

## Results (Δ = ours − notebook, FS total; per-lag table from `compare_per_lag.py run-20261023-19-authorsenv-check`)
| config | model | lag | run 19 FS train / total | Δ total run 19 | Δ total run 17 (main venv) | fit s run 19 / 17 / 10 |
|---|---|---|---|---|---|---|
| miso | DecisionTree | 11 | 0.622485 / 0.603878 | −8.7e-4 | −8.7e-4 | 12 / 104 / 55 |
| miso | DecisionTree | 16 | **0.153548 / 0.163108** | 8e-17 | 8e-17 | 6 / 109 / 48 |
| miso_uk | DecisionTree | 19 | **0.700929 / 0.724643** | 0 | 0 | 16 / 219 / 49 |
| siso | SVM | 2 | 0.190971 / 0.205622 | +6.5e-4 | +6.5e-4 | 19 / 82 / 140 |
| siso | SVM | 20 | **0.572774 / 0.607321** | 5e-15 | −9.7e-5 | 116 / 228 / 145 |
| miso | SVM | 11 | 0.623256 / 0.631702 | +3.8e-4 | 3e-15 | 229 / 395 / 167 |
| miso | SVM | 12 | **0.623149 / 0.634136** | 4e-15 | +9.0e-6 | 313 / 424 / 192 |
| siso | ExtraTrees | 2 | **0.550239 / 0.544510** | 0 | 0 | 115 / 262 / 123 |
| siso | ExtraTrees | 14 | 0.635149 / 0.620591 | −1.2e-4 | −1.2e-4 | 211 / 300 / 144 |

Bold: equal to the notebook to ≤ 1e-14.

## Conclusion
- 5 of these 9 lags are exact here, against 4 of 9 in run 17. The two environments differ at three lags:
  - SISO SVM 20 and MISO SVM 12 become exact here.
  - MISO SVM 11 does the opposite: exact in run 17, Δ +3.8e-4 here.
- The authors' package versions therefore help a little but are not the remaining cause: MISO DecisionTree 11, SISO SVM 2 and SISO ExtraTrees 14 are bit-for-bit unchanged between the environments. Together with run 18 (KNN unchanged), the remaining differences point to something outside the Python package versions. The platform (Linux/conda-forge OpenBLAS against Windows wheels) is a candidate; it is not tested.
- Timing: the authors' environment is 4–17× faster for DecisionTree and KNN (runs 18/19), but not consistently faster for SVM and ExtraTrees (similar to run 10). All three runs overlapped other jobs, so the timings are indicative only.
- Decision taken from this run: run 20 (plan: `reports/2026-10-23_run20_plan.md`) uses `.venv-authors`.
