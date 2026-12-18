# Run record — run-20261217-65-r1-analysis

## Identification and provenance
- Run ID: run-20261217-65-r1-analysis
- Date / time: 2026-12-17, after run 64 finished (19:46).
- Operator: Abdulmuizz Abdulmalik
- Purpose: the analysis of R1 fixed in `reports/2026-12-17-revision-plan.md` (R1.4-R1.6), and the post hoc
  re-analysis of J1 (R2): per tuning arm, best of nine vs LinReg (C1), best nonlinear (eight regressors other than
  LinReg) vs LinReg (C1n), the increase when the test block selects (C2), S-val vs S-train (C2b), statements K1-K4,
  R2 and RMSE by well, and the share of degenerate tuning. The C1n and per-well RMSE tables of the shuffled arm are
  post hoc (labelled as such in the manuscript).
- Implementation: Python, `simulation/python/analyse_revision.py`; code commit 8553e68 ("-dirty" because
  `git status --porcelain simulation/python` lists the untracked `show_live.py`; the flag cannot detect other
  changes while that file exists. `git diff 8553e68 HEAD -- simulation/python` is empty at the time of the check).
- Command: `.venv\Scripts\python analyse_revision.py --r1-run run-20261217-64-r1-chrono-tuning
  --out-id run-20261217-65-r1-analysis`.
- Software: as run 64.

## Inputs
- shuffled-osa arm: run 30 with the overlays of run 35 then run 39 (as run 43).
- chrono-osa and chrono-fr arms: run 64, 51,840 rows (asserted).

## Checks
- Regression check (asserted in the script): the shuffled-osa arm reproduces run 43's C1, C2 and C2b in all four
  configurations and run 45's RMSE comparisons. Passed.
- Win counts exclude split-configurations where either side is undefined. One case: chrono-osa, F14 fold 3
  MISO+u_k, where the S-train choice diverges on the test block in all ten seeds, so C2b is 34/47 there.

## Results (primary rule: lag and regressor chosen on S-val; medians over the 48 split-configurations)
| | shuffled-osa | chrono-osa | chrono-fr |
|---|---|---|---|
| C1 best of nine > LinReg, R2 | 30/48, +0.031 | 29/48, +0.029 | 29/48, +0.023 |
| C1 RMSE lower | 31/48, 11.1 | 29/48, 16.3 | 29/48, 15.1 |
| C1n best nonlinear > LinReg, R2 | 33/48, +0.037 | 32/48, +0.043 | 32/48, +0.037 |
| C1n RMSE lower | 34/48, 15.6 | 32/48, 20.3 | 32/48, 22.9 |
| C2 median increase, R2 / RMSE (Sm3/d) | 0.226 / 43.9 | 0.293 / 40.3 | 0.323 / 48.1 |
| C2b S-val > S-train | 35/48 | 34/47 | 35/48 |
| K1-K4 | all hold | all hold | all hold |

- Secondary rule (lag chosen on the inner score): K1, K3, K4 hold in both arms; K2 fails for chrono-fr/inner-lag
  (overall increase 0.283 against a MISO+u_k C1 median of +0.441).
- chrono-fr vs chrono-osa, best of nine: higher test R2 in 17/48 (median -0.011).
- Per-well tables: `wells.csv`.

## Output files (SHA-256)
```
630058319a4f272da4f5107468dd93c2c6d278d50a2ca5e621bdc7f11b19813b  comparisons.csv
f3175fc88fcb100f9c1341569c1ed734978a7f2eb510c6e5c240bc786bd028ad  degenerate_tuning.csv
a2162a8f9b715888575392c2f943dcfddc5c3046a01d46683f37008e08efe775  manifest.json
c98ee81d87ce736af7f7adb84ca583468e6e1f534064526c5f51270c49b35ce5  per_split_config.csv
e40ce5afef60c4989691be3720f081947cbb0a8ad1e02944251866ae0b5befb3  statements.csv
2604559531ed74d9b3e4eff128ccfa99334d747a98598b9d14fc11f81149f029  tuning_arms.csv
5d51934aaa42e82f63ddf0e1d581d671c896d474b53aba5c43fd8ffd43c16423  wells.csv
```

## Note on maxima
- The largest split-configuration increase in R2 is 17.97 (shuffled-osa), 18.10 (chrono-osa), 41.00 (chrono-fr),
  and 6.5e6 for chrono-fr/inner-lag: F15D fold 1 SISO+u_k, where the S-val choice is PolyReg at lag 8 in seeds 1, 4
  and 6, each with a test R2 of about -2.17e7 without crossing the divergence threshold |y| >= 1e6; the seed mean is
  about -6.5e6 (correction 2026-12-17 after the simulation check: earlier text called it one choice's score).
  Medians are reported; the maxima are not used in any statement.
