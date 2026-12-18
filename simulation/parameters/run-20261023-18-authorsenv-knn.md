# Run record — run-20261023-18-authorsenv-knn

Diagnostic check: do the authors' package versions (scikit-learn 1.2.2 etc.) remove the SISO KNN per-lag mismatches against the authors' notebooks that remain in run 17?

## Identification and provenance
- Run ID: `run-20261023-18-authorsenv-knn`
- Date / time: 2026-10-23 15:42:08 – 15:43:24 local. Completed. It ran in the same background task as run 19, which the session's low-memory guard killed at about 15:51, after this run had finished. Ran concurrently with the run 09/10 driver (8 workers).
- Operator: Abdulmuizz Abdulmalik
- Code: commit 413b596
- Environment: authors-version venv `simulation/python/.venv-authors` (CPython 3.11.3, scikit-learn 1.2.2, numpy 1.24.2, pandas 2.0.0, scipy 1.10.1, joblib 1.2.0, threadpoolctl 3.1.0; `requirements-authors.txt`), Windows 11, PyPI wheels. The authors used Linux/conda-forge (OpenBLAS 0.3.21), so the platform and BLAS builds still differ.
- Command (from `simulation/python`):
  `.venv-authors/Scripts/python -u run_reproduction.py --run-id run-20261023-18-authorsenv-knn --configs siso --models KNN --lags 2,5,6,7,8,18 --target authors_csv --fs delayed --inputs authors_csv --n-jobs 6`
- All other settings: as run 17 (28-day static period, 100 candidates, RepeatedKFold 5×10, seeds 85/71).
- Lags: the four that still differ in run 17 (2, 5, 6, 7), plus 8 and 18, which match at n_jobs 6 (run 16), as controls.

## Results
`compare_per_lag.py run-20261023-18-authorsenv-knn`: 2 of 6 lags exact (≤ 1e-9), max |Δ FS total| 3.27e-1.

- Lags 8 and 18: equal to the notebook (as in runs 16/17).
- Lags 2, 5, 6, 7: the same values as run 17 (current environment), for example lag 2: 0.539 / 0.527 against the notebook's 0.176424 / 0.199622.

## Conclusion
- The authors' package versions do not change the SISO KNN results at any of the six lags. The remaining KNN mismatches are therefore not a scikit-learn/numpy version effect.
- Still open: the platform (Linux/OpenBLAS against Windows), and how ties are broken among the identical shut-in rows of the lag matrix (run 17 record). Neither is verified.
- Speed: about 6–13 s per lag here, against 30–200 s per lag for the same fits in the main venv (run 17). Both runs overlapped the run 09/10 driver, so this is indicative only.
