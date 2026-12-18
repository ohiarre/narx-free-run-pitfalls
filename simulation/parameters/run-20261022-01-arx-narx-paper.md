# Run record — run-20261022-01-arx-narx-paper

## Identification and provenance
- Run ID: run-20261022-01-arx-narx-paper
- Date / time: 2026-10-22 03:32:39 – 03:40:21 (local)
- Operator: Abdulmuizz Abdulmalik
- Purpose (one line): ARX (LinReg) and NARX (PolyReg) for all four Fig. 3 configurations, full paper protocol, **paper-as-written pipeline** (oil+water target, Section 3.6 free-run).
- Code file(s) and version: `simulation/python/run_reproduction.py`, `sidrepro/{data,narx,regressors,metrics}.py`. Manifest records `6b638aa-dirty` (code not yet committed when run); the code files were last modified 03:29 and are byte-identical to commit `2c168db`.
- Command: `.venv\Scripts\python run_reproduction.py --run-id run-20261022-01-arx-narx-paper --models LinReg PolyReg --target correct --fs correct`
- Implementation: Python
- Software versions: CPython 3.14.7; numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, openpyxl 3.1.5 (full list `simulation/python/requirements.lock.txt`). MATLAB: not used.
- OS: Windows 11 Pro 24H2 (10.0.26200), 12 logical CPUs.
- Related run(s): 02 (authors-equivalent), 03 and 04 (ablations). Supersedes an aborted first attempt (same ID stem, deleted) that crashed when a NARX free-run diverged to infinity; the crash was fixed by stopping the free-run at the first non-finite value (`narx.predict_fs`) before this run.

## True system (data-generating model)
- Not a simulation: measured field data (Equinor Volve, well 15/9-F-1 C). No true system is known.

## Input / experiment design
- Historical operating data, no designed excitation; open loop with respect to the model (choke opening set by operations).
- Inputs: SISO = `AVG_CHOKE_SIZE_P` [%]; MISO = `AVG_DOWNHOLE_PRESSURE` [bar], `AVG_WHP_P` [bar], `AVG_CHOKE_SIZE_P` [%], `AVG_WHT_P` [°C], `AVG_DOWNHOLE_TEMPERATURE` [°C] (paper Table 2; Table 1's `AVG_WHP_T` is `AVG_WHT_P` in the file).
- Output: `BORE_LIQ_VOL` = `BORE_OIL_VOL` + `BORE_WAT_VOL` [Sm³/d] (no such column in the file).

## Noise / stochastic setup
- RNG: `RepeatedKFold(n_splits=5, n_repeats=10, random_state=71)`; `RandomizedSearchCV(random_state=85)`. LinearRegression is deterministic; the search space has 2 candidates, so all are evaluated.
- Monte Carlo realizations: none.

## Data
- File `simulation/data/Volve production data.xlsx`, sheet `Daily Production Data`, SHA-256 `514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae`. Not modified.
- 746 daily rows (2014-04-07 to 2016-04-21), Ts = 1 day, no gaps. First 28 rows removed (initial static period; 28 taken from the authors' notebooks, the paper gives no length). No NaNs remain → N = 718 (2014-05-05 to 2016-04-21).
- Split: chronological, first int(0.7·718) = 502 samples train (to 2015-09-18), 216 test. "Total" = all 718.
- Scaling: min–max to [0,1] per variable, fit on the 502 training samples only (output range 0–1879.6 Sm³/d).

## Estimator(s)
- Method: NARX one-step-ahead regression, Eqs. 1–3; ARX = `LinearRegression`, NARX = `PolynomialFeatures(2)` + `LinearRegression`.
- Orders: n_u = n_y = n ∈ {2,…,20}; regressors y_{k-1..k-n}, u_{k-1..k-n} (+ u_k for the `_uk` configurations).
- Criterion: least squares; hyperparameter `positive` ∈ {True, False} chosen by mean CV R² (OSA) over 5×10 repeated K-fold on the training lag matrix; refit on all training data.
- Order-selection rule: highest free-run R² on the training block (paper Section 3.7).
- Free-run: initial conditions y_0..y_{n-1} measured; ŷ_k = f(φ_k(ŷ)) (Section 3.6). R² over the full vector, initial samples included (as in the authors' code).

## Results
- Output files: `simulation/results/run-20261022-01-arx-narx-paper/` — `manifest.json`, `{cfg}_lag_progression.csv`, `{cfg}_best_per_model.csv`, `{cfg}_{model}_trajectories.npz`, `{cfg}_data.npz`.
- Selected (lag; FS R² train / total): SISO ARX (17; 0.642 / 0.684), NARX (4; 0.238 / 0.241); SISO+u_k ARX (19; 0.900 / 0.918), NARX (20; 0.844 / 0.852); MISO ARX (4; 0.698 / 0.702), NARX (7; 0.729 / 0.739); MISO+u_k ARX (11; 0.930 / 0.877), NARX (20; 0.954 / 0.950).
- Figures: `simulation/figures/m3_fig2_fig3_comparison.*`, `m3_fig4_arx_lag_progression.*` (via `make_figures.py`).
- Warnings: several NARX free-runs diverge at some lags (recorded as NaN R²).

## Verification / cross-check
- `verification/check_implementation.py`: all 34 checks pass (output in `verification/check_implementation_output.txt`).
- Cross-check against published values: see run 02, which reproduces the authors' printed ARX/NARX values exactly.

## Interpretation and caveats
- Supports: with the target defined as in paper Table 1 and the free-run as in Section 3.6, ARX/NARX free-run R² on the total record is 0.08–0.29 higher than published, except SISO NARX (0.155 lower).
- Limitations: single dataset and single split; NARX free-run stability depends on lag; the `positive` choice is made on OSA CV, not on free-run.
- Deviations: static-period length taken from the authors' code (phase 2 planned to derive it from `ON_STREAM_HRS`, which would give 14 days; not run yet).
