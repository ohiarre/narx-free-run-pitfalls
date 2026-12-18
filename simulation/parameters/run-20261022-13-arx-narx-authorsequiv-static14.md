# Run record — run-20261022-13-arx-narx-authorsequiv-static14

Identical to **run-20261022-02-arx-narx-authorsequiv** (authors-equivalent pipeline: `--target authors_csv --fs delayed`; LinReg/PolyReg, lags 2–20, full CV) except for **static period 14 days** and **`--n-jobs 2`**. The definitions, data record (N = 732, n_train = 512) and caveats are as in run 12's record.

- Date / time: 2026-10-22 12:30:35–13:08:02 (manifest). Code: commit 119c360. The manifest flags it `-dirty` because the untracked `simulation/python/compare_static_period.py` existed at the time; the runner does not import it. Driver `run_static14.sh`; log `simulation/results/logs/static14_runs.log`.
- Command: `.venv/Scripts/python -u run_reproduction.py --static-period 14 --n-jobs 2 --run-id run-20261022-13-arx-narx-authorsequiv-static14 --models LinReg PolyReg --target authors_csv --fs delayed`

## Results (selected lag; FS R² train / test / total; published = authors' notebook values, which run 02 reproduces exactly)
| config | model | 28 d (run 02 = published) | 14 d (run 13) | Δ total |
|---|---|---|---|---|
| SISO | LinReg | n=2: 0.371 / 0.428 / 0.396 | n=13: 0.405 / 0.463 / 0.428 | +0.032 |
| SISO | PolyReg | n=2: 0.371 / 0.428 / 0.396 | n=13: 0.416 / 0.473 / 0.438 | +0.042 |
| SISO+u_k | LinReg | n=20: 0.684 / 0.684 / 0.687 | n=20: 0.673 / 0.690 / 0.680 | −0.007 |
| SISO+u_k | PolyReg | n=2: 0.639 / 0.687 / 0.658 | n=20: 0.628 / 0.670 / 0.644 | −0.014 |
| MISO | LinReg | n=4: 0.585 / 0.597 / 0.592 | n=13: 0.598 / 0.593 / 0.598 | +0.006 |
| MISO | PolyReg | n=5: 0.655 / 0.669 / 0.663 | n=13: 0.643 / 0.633 / 0.641 | −0.022 |
| MISO+u_k | LinReg | n=11: 0.717 / 0.706 / 0.715 | n=20: 0.717 / 0.696 / 0.711 | −0.005 |
| MISO+u_k | PolyReg | n=10: 0.757 / 0.745 / 0.755 | n=19: 0.753 / 0.723 / 0.743 | −0.012 |

- One (config, lag) candidate had a non-finite free-run; it is excluded by the selection rule.

## Interpretation and caveats
- With 14 days the published values are no longer reproduced exactly. The selected lag differs for 7 of 8 models, and total FS R² differs by −0.022 to +0.042, all within the phase 2 ±0.05 tolerance. With 28 days all 8 reproduce exactly in lag and in R² to 4 decimals (run 02). This is supporting evidence that the authors' record starts after a 28-day cut, consistent with their notebooks.
- The change in sign between pipelines (PW: all positive; AE: mixed) shows that the static-period effect interacts with the target parsing / free-run definition. It is not a uniform shift.
