# Run record — run-20261108-24-oe-multistart

## Identification and provenance
- Run ID: run-20261108-24-oe-multistart
- Date / time: 2026-11-09 00:23 (final; a first execution at 00:07 from uncommitted but identical code gave a byte-identical `multistart.csv`)
- Operator: Abdulmuizz Abdulmalik
- Purpose: check E8 — local minima of the OE criterion at the lags selected in run 21.
- Code: `simulation/python/oe_multistart.py`, `sidrepro/oe.py`, at commit 1025d45 (clean; `manifest.json`).
- Command: `.venv\Scripts\python oe_multistart.py` (log `simulation/results/logs/run-20261108-24-oe-multistart.log`).
- Software: Python 3.14.7; numpy 2.5.4, scipy 1.18.1, pandas 3.0.6; Windows 11 Pro 24H2.

## Setup
- Data and estimators as run 21; for each configuration and variant, the lag selected in run 21.
- 20 starts per case: θ_ARX + δ, δ_j ~ N(0, (0.1·max(|θ_ARX,j|, 0.01))²); for OE-s redrawn until the start is stable.
- RNG: `numpy.random.default_rng(20261108)`, one generator, draws in loop order (config → variant → start).

## Results (`multistart.csv`, SHA-256 d2ff04fd…985b)
| config | variant (lag) | final cost / run 21 cost: min, median, max | test free-run R² over restarts (run 21) |
|---|---|---|---|
| SISO | OE-u (19) | 0.990, 1.001, 1.086 | −1040 … −69 (−861) |
| SISO | OE-s (17) | 0.995, 1.080, 1.135 | 0.732 … 0.838 (0.806) |
| SISO+u_k | OE-u (19) | 0.972, 1.000, 1.017 | −20.8 … 0.925 (−8.44) |
| SISO+u_k | OE-s (19) | 0.991, 1.000, 1.034 | 0.924 … 0.944 (0.944) |
| MISO | OE-u (18) | 0.958, 1.065, 1.558 | −4963 … −17 (−877) |
| MISO | OE-s (20) | 0.979, 1.006, 1.479 | 0.343 … 0.741 (0.655) |
| MISO+u_k | OE-u (18) | 0.985, 0.989, 1.002 | −195 … −103 (−117) |
| MISO+u_k | OE-s (20) | 0.889, 0.913, 1.014 | 0.570 … 0.777 (0.761) |

## Interpretation and caveats
- The OE criterion has several local minima at these lags; the run-21 ARX-started fit is not the lowest found in any case (lowest found: 0.889–0.995 of its cost).
- The test R² of OE-s varies over restarts by 0.02 (SISO+u_k) to 0.40 (MISO). The run-21 OE-s values are therefore single local minima, and differences of this size between OE-s and other models are not resolved by this run.
- A lower training cost does not imply a higher test R² (training-cost overfitting); no restart-based selection is made, the reported OE values remain those of run 21 (the registered start).
