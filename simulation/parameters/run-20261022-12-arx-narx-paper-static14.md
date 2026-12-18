# Run record — run-20261022-12-arx-narx-paper-static14

Static-period sensitivity check (phase 3 report §7). Identical to **run-20261022-01-arx-narx-paper** (paper-as-written pipeline, LinReg/PolyReg, lags 2–20, 100 candidates, RepeatedKFold 5×10, seeds 85/71) except for the settings below. The companion runs are 13 (authors-equivalent ARX/NARX) and 14 (authors-equivalent nonlinear). The joint comparison is `simulation/results/tables/static_period_sensitivity.csv`, built by `simulation/python/compare_static_period.py`.

## Identification and provenance
- Date / time: 2026-10-22 12:03:28–12:30:21 (manifest).
- Code: commit 119c360 (`run_reproduction.py` with the `--static-period` option of f850262; `sidrepro/*` unchanged since 2c168db). Driver: `simulation/python/run_static14.sh`. Log: `simulation/results/logs/static14_runs.log`.
- Command (from `simulation/python`): `.venv/Scripts/python -u run_reproduction.py --static-period 14 --n-jobs 2 --run-id run-20261022-12-arx-narx-paper-static14 --models LinReg PolyReg`

## Changed settings vs run 01
- **Static period 14 days instead of 28.** The rule is to remove the leading rows with `ON_STREAM_HRS = 0`. This is the rule phase 2 planned, and it was checked on the data on 2026-10-22: rows 2014-04-07 to 2014-04-20 have 0 h, and 2014-04-21 has 11.5 h and zero liquid. 28 is the value in the authors' notebooks, which run 01 adopted.
  - Record: N = 732 (2014-04-21 to 2016-04-21) instead of 718, with n_train = 512 (to 2015-09-14) instead of 502.
  - The train/test boundary moves and the scaling is refit on the new training block. So the test blocks of runs 01 and 12 are not the same days.
- `--n-jobs 2` instead of −1 (memory). For LinReg/PolyReg this does not change results: runs 09/10 equal runs 01/02 bit for bit (run 15 record).

## Results (selected lag by highest training FS R²; FS R² train / test / total)
| config | model | 28 d (run 01) | 14 d (run 12) | Δ total |
|---|---|---|---|---|
| SISO | LinReg | n=17: 0.642 / 0.753 / 0.684 | n=17: 0.660 / 0.763 / 0.699 | +0.015 |
| SISO | PolyReg | n=4: 0.238 / 0.243 / 0.242 | n=16: 0.297 / 0.274 / 0.289 | +0.048 |
| SISO+u_k | LinReg | n=19: 0.900 / 0.947 / 0.918 | n=20: 0.903 / 0.946 / 0.919 | +0.002 |
| SISO+u_k | PolyReg | n=20: 0.844 / 0.865 / 0.852 | n=18: 0.849 / 0.872 / 0.858 | +0.006 |
| MISO | LinReg | n=4: 0.698 / 0.707 / 0.702 | n=4: 0.718 / 0.715 / 0.718 | +0.016 |
| MISO | PolyReg | n=7: 0.729 / 0.754 / 0.739 | n=13: 0.752 / 0.762 / 0.756 | +0.017 |
| MISO+u_k | LinReg | n=11: 0.930 / 0.787 / 0.878 | n=14: 0.938 / 0.778 / 0.879 | +0.001 |
| MISO+u_k | PolyReg | n=20: 0.954 / 0.943 / 0.950 | n=19: 0.954 / 0.949 / 0.952 | +0.002 |

- Four (config, lag) candidates had non-finite free-runs (divergent PolyReg); as in run 01 they are excluded by the selection rule.

## Interpretation and caveats
- Under the paper-as-written pipeline the 14-day cut raises total FS R² for all 8 models, by +0.001 to +0.048, and changes the selected lag for 5 of 8. The ranking ARX vs NARX within each configuration is unchanged.
- One record, one realization: this is a sensitivity indication, not a variance estimate.
