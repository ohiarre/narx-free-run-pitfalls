# Run record — run-20261023-17-csvinputs-njobs6-check

Diagnostic check: with the inputs rounded as in the authors' CSV **and** the authors' worker count, which per-lag mismatches against the authors' notebooks remain?

## Identification and provenance
- Run ID: `run-20261023-17-csvinputs-njobs6-check` (one results directory, several invocations; `manifest.json` lists them).
- Date / time: 2026-10-23 14:08:12 – 15:40:06 local. Interrupted at 14:12 by the session's low-memory guard after the first lag (SISO KNN lag 2, kept). Restarted by user request at 14:56:54 with the same commands; completed lags were skipped. Ran concurrently with the run 09/10 driver (8 workers), so the timings are inflated.
- Operator: Abdulmuizz Abdulmalik
- Code: commit 44a52ab (`--inputs authors_csv` added); later commits up to db0ad8b changed only tools and documentation, not the pipeline.
- Environment: main venv (CPython 3.14.7, scikit-learn 1.9.1, numpy 2.5.4).
- Commands (from `simulation/python`), one per line of the table below:
  `.venv/Scripts/python -u run_reproduction.py --run-id run-20261023-17-csvinputs-njobs6-check --configs <c> --models <m> --lags <lags> --target authors_csv --fs delayed --inputs authors_csv --n-jobs 6`
  with (c, m, lags) = (siso, KNN, 2,5,6,7), (miso, DecisionTree, 11,16), (miso_uk, DecisionTree, 19), (siso, SVM, 2,20), (miso, SVM, 11,12), (siso, ExtraTrees, 2,14).
- All other settings: as run 10 (28-day static period, 100 candidates, RepeatedKFold 5×10, seeds 85/71).
- Lags chosen: those where run 10 or run 16 differed from the notebook, plus one lag of each of SVM/ExtraTrees.

## Results (FS R² train / total; Δ = ours − notebook, FS total)
| config | model | lag | run 17 | notebook | Δ total | run 10 Δ total |
|---|---|---|---|---|---|---|
| siso | KNN | 2 | 0.539331 / 0.526574 | 0.176424 / 0.199622 | +3.3e-1 | +3.3e-1 |
| siso | KNN | 5 | 0.469563 / 0.433460 | 0.461914 / 0.427050 | +6.4e-3 | +6.4e-3 |
| siso | KNN | 6 | 0.462830 / 0.425171 | 0.461294 / 0.421942 | +3.2e-3 | +3.2e-3 |
| siso | KNN | 7 | 0.488024 / 0.458546 | 0.489967 / 0.459766 | −1.2e-3 | −1.2e-3 |
| miso | DecisionTree | 11 | 0.622485 / 0.603878 | 0.622485 / 0.604751 | −8.7e-4 | −8.7e-4 |
| miso | DecisionTree | 16 | **0.153548 / 0.163108** | 0.153548 / 0.163108 | 8e-17 | +4.8e-1 |
| miso_uk | DecisionTree | 19 | **0.700929 / 0.724643** | 0.700929 / 0.724643 | 0 | −6.8e-2 |
| siso | SVM | 2 | 0.190971 / 0.205622 | 0.190269 / 0.204975 | +6.5e-4 | +1.7e-3 |
| siso | SVM | 20 | 0.572718 / 0.607224 | 0.572774 / 0.607321 | −9.7e-5 | +3.4e-8 |
| siso | ExtraTrees | 2 | **0.550239 / 0.544510** | 0.550239 / 0.544510 | 0 | −1.3e-3 |
| siso | ExtraTrees | 14 | 0.635149 / 0.620591 | 0.635594 / 0.620710 | −1.2e-4 | −1.2e-4 |
| miso | SVM | 11 | **0.623019 / 0.631321** | 0.623019 / 0.631321 | 3e-15 | +4.7e-4 |
| miso | SVM | 12 | 0.623121 / 0.634145 | 0.623149 / 0.634136 | +9.0e-6 | −7.8e-5 |

Per-lag table produced with `compare_per_lag.py run-20261023-17-csvinputs-njobs6-check`.

## Conclusion
- Rounding the inputs as in the authors' CSV makes 4 of 13 checked lags equal to the notebook to ≤ 1e-14 (bold), including both DecisionTree lags that changed the selected lag in run 10 (MISO lag 16: Δ +0.48 → 0).
- KNN at SISO lags 2, 5, 6, 7 is unchanged by the rounding (and by n_jobs, run 16). At lag 2 the training lag matrix contains a group of 79 identical rows (shut-in days; 51/44/38 at lags 5/6/7, checked 2026-10-23), so the neighbour set depends on how ties among equal distances are broken. This is a hypothesis, not verified.
- The rounding does not improve every lag: SISO SVM lag 20 was closer in run 10 (Δ +3.4e-8) than here (Δ −9.7e-5); SISO ExtraTrees lag 14 and MISO DecisionTree lag 11 are unchanged. Not explained.
- The remaining small differences (MISO DecisionTree lag 11: identical train fit, total differs by 8.7e-4; SVM 1e-5–6e-4; ExtraTrees lag 14 1.2e-4) are consistent with library-version differences (the authors used scikit-learn 1.2.2, `environment.yml`). Tested in runs 18 (KNN) and 19 (the others) with the authors-version environment.
