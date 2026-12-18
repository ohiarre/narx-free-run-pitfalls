# Run record — run-20261108-23-oe-matlab-xcheck

## Identification and provenance
- Run ID: run-20261108-23-oe-matlab-xcheck
- Date / time: export 2026-11-09 00:07; MATLAB 00:12
- Operator: Abdulmuizz Abdulmalik
- Purpose: check E7 — independent MATLAB implementation of ARX-LS and of the own Levenberg–Marquardt (OE-u, OE-s) at the lags selected in run 21.
- Code: `simulation/python/export_oe_xcheck.py` (export), `simulation/matlab/oe_crosscheck.m` (check). Both run from the working tree on top of f96ea87 and committed unchanged in 1025d45.
- Commands: `.venv\Scripts\python export_oe_xcheck.py`; `matlab -batch "format short g; T = oe_crosscheck();"` (log `matlab_log.txt`).
- Software: Python 3.14.7 (numpy 2.5.4, pandas 3.0.6); MATLAB R2025b Update 2 (25.2.0.3055257), **core MATLAB only** (`mldivide`, `filter`, `roots`, `readmatrix`, `readtable`, `writetable`); Windows 11 Pro 24H2.
- Source run: run 21.

## Data / estimator
Scaled PW data of run 21 exported with `%.17g` (exact round-trip). MATLAB builds the regressor by explicit indexing, solves ARX by QR (backslash), simulates by an explicit loop, computes the Jacobian with `filter`, and runs the LM of amendment A1 (same constants) with the augmented system solved by backslash (Python: `np.linalg.lstsq`, SVD). Deterministic.

## Results (`matlab_oe_xcheck_results.csv`, SHA-256 f04360e8…5ce2)
| quantity | ARX (4 models) | OE-s (4) | OE-u (4) |
|---|---|---|---|
| max |θ_M − θ_P| / max|θ_P| | ≤ 7.9e-14 | ≤ 7.0e-12 | ≤ 2.7e-13 … 8.0e-11 |
| relative difference of final cost | ≤ 2.7e-14 | ≤ 3.7e-14 | ≤ 7.9e-13 |
| |Δ R² train| / |Δ R² total| | ≤ 3e-15 / ≤ 7e-15 | ≤ 7e-15 / ≤ 6e-14 | ≤ 3e-14 / ≤ 2.6e-7 |
| MATLAB iterations | – | 91–137 (status 1) | 1000 (status 0, as in Python) |

Test R² of the OE-u models agree to ≤ 1.7e-7 only: their simulation has a pole outside the unit circle (ρ 1.022–1.030), which amplifies round-off differences over the 216 test samples. All others agree to ≤ 1.7e-13.

## Outcome
Pass. The Python LM, simulator and Jacobian are reproduced by a separately written MATLAB implementation to round-off. Caveat: both implementations follow the same algorithm description, so this checks the implementation, not the choice of algorithm (that is E7b and E8).
