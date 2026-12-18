# Run record — run-20261022-07-nonlinear-authorsequiv-cv5x1

Same as **run-20261022-06-nonlinear-paper-cv5x1** (lags 2–20, CV 5 folds × 1 repeat, same four models) but with the authors-equivalent pipeline (`--target authors_csv --fs delayed`).

- Date / time: 2026-10-22, about 07:15–08:24. Code commit `8cd87bc`.
- Purpose: (a) check whether the reduced CV still selects lags and values close to the published ones; (b) give a like-for-like partner to run 06, so the effect of the pipeline can be separated from the effect of the reduced CV.
- Results (selected lag; FS R² train / total; published in brackets):
  SISO RF (17; 0.640 / 0.628) [(15; 0.632 / 0.643)]; SISO+u_k RF (19; 0.763 / 0.753) [(19; 0.772 / 0.762)];
  MISO GB (10; 0.773 / 0.727) [(19; 0.764 / 0.757)]; MISO+u_k MLP (8; 0.786 / 0.785) [(12; 0.792 / 0.789)].
  Total-dataset differences: −0.015, −0.008, −0.029, −0.004, all inside ±0.05. Selected lags differ from the published ones in 3 of 4 cases, as expected when the CV and therefore the chosen hyperparameters change.
- Duplicate rows from the concurrent chain: identical, de-duplicated as in run 05.
