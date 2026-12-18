# Run record — run-20261207-48-e1-next-block

## Identification and provenance
- Run ID: run-20261207-48-e1-next-block
- Date / time: first attempt 2026-12-07 (stopped at 500 of 596 refits, low system memory, nothing saved; the
  script was then made resumable, commit 96632f8); second attempt saved 516 of 596 refits, last 07:14, and stopped
  before completion (cause not recorded); final resume 2026-12-07 13:16:19–13:32:04 (manifest), 2 workers, which
  loaded the 516 saved refits and fitted the remaining 80. Each refit is deterministic given its seed and is
  checked against run 43 below, so results do not depend on which attempt fitted it.
- Operator: Abdulmuizz Abdulmalik
- Purpose: follow-up E1 (post hoc), "does the test-block choice keep its advantage on the next block?"
- Design: `reports/2026-12-07-followup-experiment-plan.md`, Section E1 (committed in 70c7e44 before this run).
- Code: `simulation/python/followup_next_block.py` at commit 96632f8 (unchanged since). Manifest `git_commit`
  reads `00de5f2…-dirty`: the working tree held re-rendered figure PDFs and untracked archive files, none of them
  code.
- Command: `.venv\Scripts\python followup_next_block.py --run-id run-20261207-48-e1-next-block --workers 2`
  (earlier attempts: `--workers 10`; the worker count does not enter any fit, `n_jobs=1` inside each search).
- Implementation: Python 3.14.7, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1; BLAS threads = 1.
- Logs: `simulation/results/logs/run-20261207-48.log` (earlier attempts), `run-20261207-48-resume2.log` (final).

## Inputs
- Choices: `j1_best_of_nine.csv` of run 43, rules val and test, folds 1 and 2: 4 wells × 2 folds × 4 configs
  = 32 split-configurations, seeds 0–9 → 320 seed-splits, 596 distinct (model, lag, seed) refits.
- Records: run 39 for F1C (718 days), run 30 for F11, F14, F15D. Data file SHA-256 514d4e38…cae (manifest).
- Refit exactly as `run_j1_regressors.run_cell`: same training block, scaling, `RandomizedSearchCV` with
  n_iter = 10, 5-fold `KFold(shuffle=True, random_state=seed)`, scoring R², seed as in J1.
- Next block: [e_end of fold k, e_end of fold k+1), i.e. the test block of fold k+1, scaled as fold k; free run
  from measured outputs before the block (`score_block`).

## Checks
- Refits reproducing the stored validation and test R² of run 43 (|Δ| ≤ 1e-9 or both diverged): **596 / 596**.
- Δ per split-configuration (seed mean of T(S-test) − T(S-val)) equals run 43 to 8.3e-17.

## Results (`_summary.txt`, `per_split.csv`, `per_seed.csv`)
Seed means per split-configuration; seeds whose next-block run diverged are left out of Δ_next and β.

| | n | median Δ | median Δ_next | median β | Δ_next > 0 |
|---|---|---|---|---|---|
| all | 32 | 0.226 | 0.122 | 0.023 | 19 / 32 |
| SISO | 8 | 0.199 | 0.108 | 0.043 | 4 / 8 |
| SISO+u_k | 8 | 0.282 | 0.175 | 0.028 | 7 / 8 |
| MISO | 8 | 0.256 | 0.032 | 0.042 | 4 / 8 |
| MISO+u_k | 8 | 0.207 | 0.010 | −0.002 | 4 / 8 |

- IQR over the 32: Δ 0.082 to 0.661; Δ_next −0.048 to 0.748; β −0.461 to 0.309. Δ_next < 0 in 13 of 32; β > 0 in
  18 of 32.
- RMSE (Sm³/d, positive = test choice better): median Δ 42.6 (IQR 20.6–62.9), Δ_next 16.2 (IQR −10.3 to 61.9);
  Δ_next > 0 in 19 of 32.
- Same model and lag chosen by both rules: 44 of 320 seed-splits (Δ = Δ_next = 0 there).
- Diverged next-block runs: S-val choice 9 (all F11 fold 1 SISO, seeds 0–7 and 9, whose S-val choice already
  diverged on the test block, as in run 43), S-test choice 1 (F15D fold 1 MISO+u_k seed 6, S-val finite).
- Per seed, non-identical choices with finite next scores (266): median Δ 0.214, Δ_next 0.060; Δ_next > 0 in 165.
- Descriptive, not in the plan: by well, median Δ_next is 57.8 (F11), −0.071 (F14), 0.154 (F15D), −0.004 (F1C);
  Δ_next > 0 in 8/8 (F11), 3/8 (F14), 5/8 (F15D), 3/8 (F1C). The F11 fold 1 values are large because the S-val
  choices have R² far below zero on the next block. Without F11, Δ_next > 0 in 11 of 24.

## Interpretation and caveats
- By the reading fixed in the plan: Δ_next is neither near Δ nor near 0. In the median, about half of the
  test-block advantage is still present on the next block (0.122 of 0.226), but it is positive in only 19 of 32
  split-configurations, and 8 of those 19 are F11, where the validation choice fails badly on later data. On the
  other three wells the test-block choice is better on the next block in 11 of 24.
- β has median 0.023 but a wide spread (IQR −0.46 to 0.31); a median of per-split differences need not equal the
  difference of the medians. The split of Δ into a part that carries over and a part specific to the test block is
  not well determined by these 32 split-configurations.
- The next block directly follows the test block, so a choice made on the test block is also a choice on more
  recent conditions. Carry-over to the next block therefore need not mean the test-block choice is a better model
  in general; selection bias and drift are not separated (stated as a limit in the plan).
- Post hoc relative to the 2026-12-03 plan; folds 1 and 2 only (fold 3 has no later block).
