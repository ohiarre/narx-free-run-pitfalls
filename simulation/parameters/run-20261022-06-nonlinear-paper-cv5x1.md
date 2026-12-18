# Run record — run-20261022-06-nonlinear-paper-cv5x1

Same as **run-20261022-01-arx-narx-paper** (paper-as-written pipeline: oil+water target, Section 3.6 free-run) except:

- Date / time: 2026-10-22, about 05:30–07:15 (concurrency incident: see run 05). Code commit `8cd87bc`.
- Purpose: full lag grid (2–20) for the paper's best nonlinear regressor per configuration under the paper-as-written pipeline.
- Models: SISO RandomForest, SISO+u_k RandomForest, MISO GradientBoosting, MISO+u_k MLP.
- **Deviation:** CV is `KFold(5, shuffle=True, random_state=71)` with **1 repeat** (`--cv-repeats 1`) instead of 5×10, so each lag costs about 10× less. The other search settings are unchanged (100 candidates, seed 85).
- Results (selected lag; FS R² train / test / total): SISO RF (16; 0.427 / 0.232 / 0.357); SISO+u_k RF (19; 0.970 / 0.959 / 0.966); MISO GB (11; 0.978 / 0.679 / 0.868); MISO+u_k MLP (20; 0.994 / 0.952 / 0.979).
- Observations: SISO RF free-run is erratic across lags (training FS R² from −0.59 to 0.43), so without u_k a tree ensemble fed back on its own predictions is unstable on this record. MISO GB shows a large train/test gap (0.978 vs 0.679). The configurations with u_k reach total FS R² ≥ 0.96.
- Duplicate rows from the concurrent chain: identical, de-duplicated as in run 05.
