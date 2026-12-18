# Run record — run-20261022-05-nonlinear-authorsequiv-publag

Same data, preprocessing, seeds, search spaces and software as
**run-20261022-01-arx-narx-paper**, and the authors-equivalent pipeline of
**run-20261022-02** (`--target authors_csv --fs delayed`). Differences:

- Date / time: 2026-10-22, about 05:06–05:59 (see the incident below). Code: commit `8cd87bc` (driver plus `sidrepro`), launched by `simulation/python/run_nonlinear_m3.sh`.
- Purpose: test whether the paper's best nonlinear regressor per configuration reproduces its published value under the authors-equivalent pipeline, with the **full** search (100 candidates, RepeatedKFold 5×10), at the **published lag only**.
- Models and lags: SISO RandomForest n=15; SISO+u_k RandomForest n=19; MISO GradientBoosting n=19; MISO+u_k MLP n=12 (lags from the authors' notebooks; no lag search, **deviation**, reason: compute budget, see the report §2).
- Results (FS R² train / total; published in brackets):
  SISO RF 0.6317 / 0.6428 (0.6319 / 0.6427); SISO+u_k RF 0.7719 / 0.7623 (0.7719 / 0.7616);
  MISO GB 0.7607 / 0.7469 (0.7639 / 0.7566); MISO+u_k MLP 0.7691 / 0.7721 (0.7923 / 0.7888).
  Total-dataset differences: +0.0001, +0.0007, −0.0097, −0.0167. All are inside the ±0.05 tolerance fixed in phase 2.
- Hyperparameters chosen: the RF (SISO) and MLP (MISO+u_k) candidates are identical to those printed in the authors' notebooks, apart from the last floating-point digit (MLP: (80,60,80,40), α = 2.0461479e-4, batch 32, early stopping). The authors do not print their GB parameters, so that comparison cannot be made.
- **Incident (affects provenance, not values).** The run chain was started twice by mistake (the first background launch was still alive, which the shell's `ps` did not show), so two identical processes ran concurrently with the same seeds and appended to the same CSVs. Every duplicated (model, lag) row is bit-identical across the two processes in all four R² values (max |Δ| = 0.0 over 142 pairs in runs 05–07). The originals are kept as `*_lag_progression_with_duplicates.csv`, and the `*_lag_progression.csv` / `*_best_per_model.csv` files were rebuilt keeping the first copy of each pair. The concurrent load (24 workers on 12 threads, 8 GB RAM) inflates the logged `fit_seconds`, and the system stopped one wrapper shell for low memory. The surviving chain completed all runs (`ALL_DONE` in `simulation/results/logs/nonlinear_runs.log`). The log was truncated when the second chain started, so it lacks the lines for run 05 SISO RF and run 06 SISO RF lags 2–11; the CSVs are complete.
