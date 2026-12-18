# Run record — run-20261022-02-arx-narx-authorsequiv

Identical to **run-20261022-01-arx-narx-paper** in every field except the ones below.

- Run ID: run-20261022-02-arx-narx-authorsequiv
- Date / time: 2026-10-22 03:40:26 – 03:48:05
- Purpose: same models and protocol as run 01, but with the **authors-equivalent pipeline**, to test whether the two implementation behaviours found in the authors' public code explain the published numbers.
- Command: `... run_reproduction.py --run-id run-20261022-02-arx-narx-authorsequiv --models LinReg PolyReg --target authors_csv --fs delayed`
- Changed settings (diagnostic emulations; implemented independently, see `sidrepro/data.py:authors_csv_volume` and `sidrepro/narx.py:predict_fs_delayed`):
  1. **Target** `--target authors_csv`: every daily oil and water volume is rounded half-up to an integer, and values ≥ 1000 are divided by 1000. This is how the authors' CSV (`Volve-Dataset/data/Volve_production_data.csv`, '.' as thousands separator) is parsed by their loader (`pd.read_csv(..., sep=';', decimal=',')`). Verified to match their CSV for all 746 rows of the well (max |diff| = 0). The scaled-output training range becomes 0–1712 with production days above 1000 Sm³/d mapped near 0.
  2. **Free-run** `--fs delayed`: ŷ_n = f(φ_n(y)), ŷ_k = f(φ_{k-1}(ŷ)) for k ≥ n+1, the recursion in `SYSIDRegressor.FS_predict` of the authors' package.
- Results (lag; FS R² train / total) vs authors' notebook (lag; train / total):
  SISO ARX (2; 0.3713 / 0.3961) vs (2; 0.3713 / 0.3961); NARX identical to ARX, as published.
  SISO+u_k ARX (20; 0.6840 / 0.6867) vs (20; 0.6840 / 0.6867); NARX (2; 0.6386 / 0.6581) vs (2; 0.6386 / 0.6581).
  MISO ARX (4; 0.5846 / 0.5924) vs (4; 0.5846 / 0.5924); NARX (5; 0.6551 / 0.6627) vs (5; 0.6551 / 0.6627).
  MISO+u_k ARX (11; 0.7166 / 0.7152) vs (11; 0.7166 / 0.7152); NARX (10; 0.7574 / 0.7553) vs (10; 0.7574 / 0.7553).
  All 8 selected lags equal; max |ΔR²| < 5·10⁻⁵ (full table `simulation/results/tables/m3_fig3_comparison.csv`).
- Interpretation: the published ARX/NARX values (the Fig. 3 markers) are reproduced exactly, to the printed precision, once the two behaviours are emulated. This shows the behaviours are sufficient to explain the published ARX/NARX numbers. It does not prove they were present in the exact code version used for the paper, although the notebooks are the ones whose outputs match Fig. 3.
