# Run record — run-20261022-08-arx-matlab-xcheck

## Identification and provenance
- Run ID: run-20261022-08-arx-matlab-xcheck
- Date / time: 2026-10-22, 09:25 – 09:37 (final export and MATLAB runs at 09:31–09:37)
- Operator: Abdulmuizz Abdulmalik
- Purpose (one line): independent MATLAB check of the selected ARX models of runs 01 (paper-as-written) and 02 (authors-equivalent): coefficients, OSA/FS trajectories, R².
- Code file(s) and version: `simulation/python/export_arx_xcheck.py` (export and refit), `simulation/matlab/arx_crosscheck.m` (check). Written on top of commit e166f3d and committed with this record.
- Implementation: Python (refit/export) + MATLAB (independent re-estimation)
- Software versions:
  - Python 3.14.7; numpy 2.5.4, scikit-learn 1.9.1, pandas 3.0.6 (project venv, `requirements.txt`)
  - MATLAB R2025b Update 2 (25.2.0.3055257). Toolboxes used: **core MATLAB only** (`mldivide`, `pinv`, `lsqnonneg`, `readmatrix`, `readtable`). The System Identification Toolbox route was attempted and is **unavailable** on this machine (see Caveats).
  - OS: Windows 11 Pro 24H2
- Related run(s): source runs 01 and 02 (`run-20261022-01-arx-narx-paper.md`, `run-20261022-02-arx-narx-authorsequiv.md`). Item 4 of the phase 3 report's §7 ("Remaining work").

## True system / input / noise
Not applicable: measured Volve data (well 15/9-F-1 C), exactly as stored by runs 01 and 02 (`<cfg>_data.npz`: scaled u, y, n_train). No random numbers are used in this run.

## Data
- 718 daily samples per configuration; n_train = 502 (70 % chronological), identical to the source runs.
- Run 01: target oil+water. Run 02: authors' CSV parsing (`--target authors_csv`).
- Exported as CSV with 17 significant digits (`%.17g`), so the doubles round-trip exactly.

## Estimator(s)
For each configuration the LinReg (ARX) lag selected by the source run is refitted with the `positive` flag the source run selected:

| source | config | lag n | params (incl. intercept) | positive | FS mode | coefs at 0 (NNLS) | cond([1 Φ]) |
|---|---|---|---|---|---|---|---|
| 01 | SISO | 17 | 35 | False | Sec. 3.6 | – | 95.5 |
| 01 | SISO+u_k | 19 | 40 | False | Sec. 3.6 | – | 101.9 |
| 01 | MISO | 4 | 25 | False | Sec. 3.6 | – | 151.3 |
| 01 | MISO+u_k | 11 | 72 | False | Sec. 3.6 | – | 311.8 |
| 02 | SISO | 2 | 5 | True | delayed | 2 | 20.2 |
| 02 | SISO+u_k | 20 | 42 | False | delayed | – | 77.2 |
| 02 | MISO | 4 | 25 | True | delayed | 15 | 149.7 |
| 02 | MISO+u_k | 11 | 72 | True | delayed | 53 | 306.4 |

- Python: `sklearn.linear_model.LinearRegression(positive=…)` on `sidrepro.narx.lag_matrix`, FS by `predict_fs` / `predict_fs_delayed`.
- MATLAB, code written independently (the regressor is built by explicit indexing):
  - unconstrained: (A) QR, `X \ y`; (S) SVD, `pinv(X) * y`;
  - positive: (A) centred data + `lsqnonneg` (TolX 1e-14), intercept = ȳ − Φ̄θ; (S) KKT residual of the Python solution, max of violations of θ ≥ 0, g ≥ 0, θ∘g = 0 with g = Φcᵀ(Φcθ − yc), relative to ‖Φcᵀyc‖;
  - FS recursion re-implemented, including the delayed variant (regressor of time j = max(k−1, n+1) at step k, 1-based).

## Results
Output files (`simulation/results/run-20261022-08-arx-matlab-xcheck/<source run>/`): `<cfg>_data.csv`, `<cfg>_python.csv`, `<cfg>_traj.csv`, `python_export_summary.json`, `matlab_xcheck_results.csv`, `matlab_log.txt`.
SHA-256 of `matlab_xcheck_results.csv`: run 01 `831bcae9c3b6…1942e`, run 02 `e88c6e7d5db0…7b2`.

**Step 1, Python refit vs. stored source-run trajectories:** max |Δ| = 0 (bit-identical) for OSA and FS in all 8 cases.

**Step 2, MATLAB vs. Python** (max abs differences on the [0, 1] scaled output):

| source | config | θ (A) | θ (S) | KKT rel. | OSA traj. | FS traj. | R² (5 values) | FS R² total |
|---|---|---|---|---|---|---|---|---|
| 01 | SISO | 7.8e-16 | 2.7e-15 | – | 2.5e-15 | 6.5e-15 | 1.1e-15 | 0.6836539714 |
| 01 | SISO+u_k | 1.6e-15 | 2.9e-15 | – | 2.2e-15 | 4.6e-15 | 5.6e-16 | 0.9175622283 |
| 01 | MISO | 4.0e-15 | 2.8e-15 | – | 3.7e-15 | 8.6e-15 | 4.1e-15 | 0.7017642641 |
| 01 | MISO+u_k | 3.4e-15 | 2.9e-15 | – | 2.4e-15 | 3.8e-15 | 3.3e-16 | 0.8774999197 |
| 02 | SISO | 6.9e-16 | – | 3.2e-16 | 4.4e-16 | 6.7e-16 | 4.4e-16 | 0.3960504126 |
| 02 | SISO+u_k | 1.6e-15 | 1.7e-15 | – | 2.6e-15 | 4.7e-15 | 1.7e-15 | 0.6866840229 |
| 02 | MISO | 5.3e-16 | – | 5.7e-17 | 5.6e-16 | 1.1e-15 | 4.4e-16 | 0.5923961524 |
| 02 | MISO+u_k | 2.2e-16 | – | 2.9e-17 | 3.3e-16 | 5.6e-16 | 3.3e-16 | 0.7152145797 |

The five R² values compared are OSA train/total and FS train/test/total. The MATLAB and Python FS R² totals agree to all 10 printed digits.

## Verification / cross-check
- Cross-check performed: second implementation in a second language (MATLAB), with two solution algorithms per model (QR/SVD, or NNLS/KKT).
- Tolerance (set in the phase 3 report, §7 item 4): 1e-8. Largest observed difference: 8.6e-15 (MISO FS trajectory, run 01).
- Outcome: **pass** for all 8 models in 4 configurations × 2 pipelines.

## Interpretation and caveats
- What this supports: the ARX estimates, the OSA and free-run simulations (both FS variants) and the R² values of runs 01 and 02 are not artefacts of the Python implementation. An independent MATLAB implementation reproduces them to ≤ 1e-14. That includes the exact reproduction of the published ARX values by the authors-equivalent pipeline (run 02).
- What it does not cover: lag/hyperparameter *selection* (the selected lag and `positive` flag are taken from the source runs, not re-derived); the NARX (PolyReg) models; the nonlinear regressors; the data pipeline before the scaled arrays (loading, target construction, scaling), which `verification/check_implementation.py` covers separately.
- **Toolbox route not available.** `iddata`, `arx` and `arxOptions` from the System Identification Toolbox fail on this machine with "The specified superclass 'ltioptions.Generic' / 'ltipack.LabeledIOModel' contains a parse error, cannot be found on MATLAB's search path…". The toolbox is licensed and its own folder is installed (25.2), but the shared `controllib` engine it depends on is incomplete. `tf` from the Control System Toolbox fails the same way. The Statistics and ML Toolbox folder holds only a `pipeline` subfolder, and `regress` and `fitlm` are undefined. The installation was not modified (see the environment notes). The check therefore rests on core MATLAB, not on an established toolbox routine.
- Operational note: an earlier, unguarded cleanup command in this session deleted the first version of this run's output folder (generated files only, inside the run folder). All files listed above were regenerated from the code at 09:31–09:37. Cleanup is now done with a guarded, dry-run-first script.

## Addendum 2026-11-03: Run-button use and plots (no change to results)
- `arx_crosscheck.m` now also runs with no argument (editor Run button): it checks both source runs, with paths resolved relative to the file, and returns the trajectories. The computation is unchanged. Re-running it rewrote both `matlab_xcheck_results.csv` files byte-identically (compared with `cmp` against copies taken before the run), and the log reproduces the table above (largest FS difference 8.6e-15).
- New `plot_arx_crosscheck.m` (core MATLAB, R2025b) draws `simulation/figures/matlab_xcheck_freerun.{png,pdf}` (data, MATLAB and Python free runs, 2 pipelines × 4 configurations) and `matlab_xcheck_difference.{png,pdf}` (|FS MATLAB − FS Python| per sample, log scale; exact zeros drawn at 1e-18).
- Note: on this R2025b installation `exportgraphics` intermittently fails in its clean-up step ("NumericRuler/set: Invalid or deleted object") and can delete open figures (seen in `-batch` runs, about 1 in 5). The script therefore draws a fresh hidden figure for each export attempt (up to three) and shows the on-screen figures only after saving. Six consecutive batch runs from a fresh unpack of the package then succeeded without a retry.
