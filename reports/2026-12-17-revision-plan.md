# Pre-submission revision: plan (pre-registered for R1)

Date: 2026-12-17. Trigger: a pre-submission review (received 2026-12-17);
author decision "go ahead" (2026-12-17) on the authors' proposal. Target: the standalone manuscript
(`paper/journal-standalone/`). The project rules were amended the same day. The case-study draft
(`paper/journal/`), the phase 4 report and every earlier run stay unchanged.

This plan fixes the design, metric and decision rules of every new run **before any R1 validation
or test score exists**. Inspections made before writing it, and nothing else:

- per-cell compute times of the existing J1 cells (runs 30, 39);
- a timing pilot of the R1 runner that tuned on the inner folds and scored the **outer training
  block only** (`--timing-only`; well 15/9-F-11, fold 3, seed 0, SISO and MISO+u_k, lags 2 and 20;
  directory deleted after the timings below were copied); it also confirmed that the 36 J1
  hyperparameter choices of those cells are all in the R1 candidate lists (same sampler, same seed);
- the new analysis script `analyse_revision.py` run on the **existing** J1 results only, as a
  regression check: it reproduces run 43's C1, C2 and S-train comparisons exactly in all four
  configurations, and run 45's RMSE values. This check also computed, for the existing results, the
  new quantities C1n and the per-well table (section R2). Those are therefore **post hoc** for the
  existing (shuffled-CV) results, and are labelled so; for R1 they are pre-registered here.

## R0. A runnable free-run test against an analytical reference

`simulation/python/verification/test_free_run_reference.py` (written and run before this plan; it uses
no field data). A known ARX map with poles 0.8 and 0.7 is simulated by the routine under test from zero
initial conditions; the exact answer is the transfer function's output from `scipy.signal.lfilter`.
The correct routine (`narx.predict_fs`) matches to 1e-15; the one-step-late routine
(`narx.predict_fs_delayed`) and an independent transcription of the authors' loop fail it and match
instead the delayed-loop transfer function G_D = q⁻¹B/A_D exactly, whose characteristic polynomial
z³ − 1.5z + 0.56 has the root −1.3805. Further checks: P_D = P + zⁿ(z − 1), equal static gains, the
delayed run diverges, and the persistence identity of Eq. (ceiling). Output:
`verification/test_free_run_reference_output.txt`. Exit status 0 iff every outcome is as expected.

## R1. Chronological inner folds for hyperparameter tuning (new runs)

**Question.** Do the conclusions of the selection study (J1, run 43) hold when the hyperparameters are
tuned on chronological folds inside the training block instead of shuffled K-fold, and when the tuning
score is the free-run rather than the one-step R²?

**Unchanged from J1** (reports/2026-12-03-journal-experiment-plan.md §§1-4): the four wells and their
records (15/9-F-1 C = the reproduction's 718 days), three rolling outer folds, four configurations,
the nine regressors and their search spaces, seeds 0-9 (estimator `random_state`), lag grid
{2, 3, 5, 8, 13, 20}, scaling on the outer training block, free-run scoring of the outer blocks, the
divergence rule (non-finite or |ŷ| > 10⁶ scaled), and the outer selection rules S-val, S-train, S-test.

**Changed: the tuning step only.** For each (well, outer fold, configuration, regressor, seed, lag):

1. Candidates: the 10 hyperparameter sets of `ParameterSampler(dist, 10, random_state=seed)`, which is
   the list that J1's `RandomizedSearchCV(random_state=seed)` drew. (For LinReg and PolyReg the space
   has two points, so both are used.)
2. Inner folds: with t the outer training length and c_j = floor(j·t/4), inner fold j = 1, 2, 3 fits on
   [0, c_j) and scores [c_j, c_{j+1}) (expanding window; the inner validation blocks cover the last
   three quarters of the training block). Inner validation blocks are simulated from the measured
   outputs that precede them. Scaling stays that of the outer fold (fitted on the whole outer training
   block, which contains every inner block; no outer validation or test data enter).
3. Two tuning criteria from the same inner fits: **chrono-osa** = mean over the inner folds of the
   one-step R² on the inner validation block; **chrono-fr** = mean of the free-run R². A diverged inner
   free run, a failed fit (e.g. KNN with more neighbours than samples) or an undefined R² (constant
   block) scores −∞ (J1: `error_score=nan`, ranked last). Highest mean wins; ties, and an all −∞ list,
   go to the first candidate in sampler order.
4. The winner of each criterion is refitted on the whole outer training block and scored by free run
   on the outer training, validation and test blocks (R² and RMSE in Sm³/d).

Runner `simulation/python/run_r1_chrono_tuning.py`; run ID `run-20261217-64-r1-chrono-tuning`;
4 × 3 × 4 × 9 × 10 = 4320 cells, 6 lags × 2 criteria = 12 rows per cell (51 840 rows).

**Three tuning arms are then compared**: shuffled-osa (J1 as published in the draft: runs 30 + 35 + 39),
chrono-osa and chrono-fr (R1).

### R1.1 Quantities (per arm; `simulation/python/analyse_revision.py`; run `run-20261217-65-r1-analysis`)

Per split-configuration (well × fold × configuration), seed means over seeds with a finite score:

- **best of nine**: regressor and lag with the highest validation free-run R² (S-val);
- **best nonlinear**: the same over the eight regressors other than LinReg (new, reviewer point 1);
- **LinReg**: LinReg at its validation-chosen lag;
- **increase from a test-block choice**: test R² of the best of nine chosen on the test block minus that
  of the validation choice (in RMSE: validation choice minus test-block choice). It is reported as *the
  increase in the reported test score when the same block selects and scores the model*, not as a gain
  in predictive performance and not as an estimate of the bias of any published study;
- **S-train vs S-val** for the best of nine.

### R1.2 Comparisons (each per configuration, 12 split-configurations, and over all 48)

- C1: best of nine vs LinReg; **C1n**: best nonlinear vs LinReg (counts of wins and median difference,
  in R² and in RMSE);
- C2: median (and maximum) increase from a test-block choice, R² and RMSE;
- C2b: S-val vs S-train;
- tuning arms against each other: chrono-fr vs chrono-osa, chrono-osa vs shuffled-osa, chrono-fr vs
  shuffled-osa, for the best of nine, the best nonlinear and LinReg (R² and RMSE);
- the share of lag cells in which both chronological criteria choose the same candidate.

### R1.3 By well

For each well (12 split-configurations) and over all 48: median test R² and median test RMSE of the best
of nine, best nonlinear, LinReg and the test-block choice; the median increase; win counts of the best of
nine and the best nonlinear over LinReg (R² and RMSE). Reported for all three arms.

### R1.4 Secondary rule (R1 arms only)

Lag also chosen inside the training block, on the inner score of the arm's criterion (the regressor is
still chosen on outer validation R²). Same quantities. Reported as secondary.

### R1.5 Statements checked in every arm (the draft's selection claims)

- K1: the median increase from a test-block choice is above zero in every configuration;
- K2: the overall median increase is larger than every per-configuration median C1 difference;
- K3: the overall median increase is larger than the absolute overall median C1n difference;
- K4: S-val beats S-train in more than half of the 48 split-configurations.

"The conclusions hold" means K1-K4 hold in both chronological arms. If any fails in an arm, the manuscript
reports which one and in which arm, and the wording of the affected claim changes. All three arms are
reported whichever way they fall. As before, no significance tests (folds of a well share data; four wells).

### R1.6 What would change the framing

If chronological tuning (either criterion) gives the best nonlinear model a consistent margin over LinReg
(say, a C1n win in at least 10 of 12 split-configurations in a configuration), the manuscript says so for
that configuration. If free-run tuning changes the C1 or C1n counts by more than a few split-configurations,
the manuscript reports tuning as a choice that matters. These outcomes are reported either way.

### R1.7 Compute

Timing pilot (training block only), tuning seconds per lag, chrono (both criteria) vs J1 (shuffled 5-fold):

| regressor | SISO lag 2 | SISO lag 20 | MISO+u_k lag 2 | MISO+u_k lag 20 | J1 (same four) |
|---|---|---|---|---|---|
| MLP | 49 | 48 | 69 | 66 | 86 / 96 / 104 / 128 |
| RandomForest | 54 | 49 | 55 | 53 | 4 / 11 / 7 / 26 |
| ExtraTrees | 59 | 62 | 54 | 74 | 6 / 23 / 12 / 60 |
| GradientBoosting | 10 | 14 | 11 | 29 | 10 / 21 / 14 / 46 |
| KNN | 11 | 4 | 5 | 6 | < 1 |
| PolyReg, SVM, DecisionTree, LinReg | ≤ 3 | ≤ 4 | ≤ 3 | ≤ 9 | ≤ 22 |

The ensembles cost more because each of the 30 inner fits is free-run simulated one sample at a time.
Estimate ≈ 100 CPU-hours (J1: ≈ 70 for the same 4320 cells); with 8 workers ≈ 13 h. Run detached
(`scripts/run_revision.ps1`), resumable cell by cell. No setting is reduced.

## R2. Re-analysis of the existing J1 results (post hoc)

The shuffled-osa arm of R1.1-R1.5 on the existing runs (30 + 35 + 39), in R² and RMSE and by well,
computed by the same script as R1. Post hoc (requested by the review, computed before this plan was
committed). Nothing is refitted; the selections are those of run 43.

## R3. The 2×2 reproduction table (re-runs at a clean commit)

The four combinations of the two behaviours, under otherwise identical settings (paper protocol on
15/9-F-1 C: 718 days, 70/30 split, lags 2-20, RandomizedSearchCV with 100 candidates, RepeatedKFold
5 × 10, seed 85/71, training-free-run lag rule, LinReg and PolyReg), were run on 2026-10-22 as runs 01
(correct), 03 (parsing only, D1), 04 (delayed loop only, D2) and 02 (both). Run 01 was started from
uncommitted code (manifest `6b638aa-dirty`). For independent verifiability they are re-run with the
identical commands from a committed state:

| new run | = old run | `--target` | `--fs` |
|---|---|---|---|
| run-20261217-60-ablation-correct | 01 | correct | correct |
| run-20261217-61-ablation-d1 | 03 | authors_csv | correct |
| run-20261217-62-ablation-d2 | 04 | correct | delayed |
| run-20261217-63-ablation-d1d2 | 02 | authors_csv | delayed |

Acceptance: in every `{cfg}_lag_progression.csv` every R² and RMSE column equals the old run's to within
1e-12 (or is missing in both), and the selected lags are equal. Run 63 must reproduce the published values
(`simulation/parameters/published_reference_values.csv`) to their printed precision. Any difference is
reported, not explained away. Table in the manuscript: training-selected lag and whole-record free-run R²
of LinReg and PolyReg for the four configurations under the four runs, with the published value.

## R4. Original-code locations (read 2026-12-17, not run)

`github.com/prj-phcp/sklearn-sid`, branch master, HEAD = commit
`2faf3d214170a4274733a27dd88bff5c3c575e6b` (2024-04-05; the commit cited in the bibliography):

- D2: `sklearn_sid/regressors/sklearn.py`, `SYSIDRegressor.FS_predict`, lines 71-83; the loop in lines
  79-82 evaluates `Phi_i` and then sets it to the last row of `transform(X[:i+1], yhat[:i+1])`, which by
  `sklearn_sid/base/baseclass.py`, `SYSIDBase.matReg`, lines 62-94 (target `Y[p-1:]`, line 67; output
  columns `y[p-j-2 : N-j-1]`, line 76; static input `X[p-1:]`, line 92) is the regressor of time i, used
  for the prediction of time i+1.
- D1: `Volve-Dataset/Tratamento01.ipynb`, cell index 2 (second code cell, execution count 8):
  `pd.read_csv(csvfile, sep=';', decimal=',')` on `Volve-Dataset/data/Volve_production_data.csv`; the
  result is written to `data/volve_compiled.pkl` in cell index 5, which the modelling notebooks load.

## R5. Manuscript changes (no new numbers beyond R0-R4)

- Make the delayed free run the main contribution (title, abstract, introduction, conclusion); include R0.
- The 0.226 wording as in R1.1, everywhere (main and supplement).
- Report C1n separately from C1; R² and RMSE by well; the tuning-arm results.
- The output-error/criterion study kept as supporting evidence, with its dependence on noise structure and
  model order stated, and no claim that simulation-error fitting is generally better.
- Code and data availability: commit of this repository, the authors' commit and lines (R4), the dated
  plans. A stable public link needs the author's decision (public repository or archive with a DOI); until
  then the statement carries a marked placeholder.

## Amendments

- **2026-12-17, R3 acceptance (before run 63 ran).** "Run 63 must reproduce the published values to
  their printed precision" was wrong: runs 01-04 read the inputs from the xlsx at full precision, whereas
  the authors' CSV rounds them, and run 02's record states agreement with the notebook values to
  < 5·10⁻⁵ with all lags equal (printed-precision agreement needs the CSV-rounded inputs as well,
  `verification/check_implementation.py` check 6d). The acceptance for run 63 is therefore run 02's: same
  selected lags and |ΔR²| < 5·10⁻⁵. The re-run acceptance (equality with runs 01-04 to 1e-12) is
  unchanged.
- **2026-12-17, R1 compute (no design change).** The estimate "≈ 100 CPU-hours, ≈ 13 h on 8 workers" was
  too low: scaled from the pilot's per-cell times (MLP ≈ 450 s, ExtraTrees ≈ 480 s, RandomForest ≈ 400 s per
  6-lag cell on the largest training block), R1 needs roughly 120-150 CPU-hours. Free memory (≈ 0.35-0.8 GB of
  8 GB) allowed 6 workers, so the run takes about a day. The worker count does not affect results (one BLAS
  thread per worker; every cell seeded and deterministic). Nothing else changes.
- **2026-12-17, after the methods review (before any R1 cell was scored on validation or test data; no
  design change).** (i) `analyse_revision.py` also reports, per chronological arm and regressor, the share of
  lag cells in which the arm's criterion had no finite candidate (the winner then falls back to the first
  candidate), over all lags and at the S-val lag (`degenerate_tuning.csv`, descriptive). (ii) The reference test
  R0 gained a MISO case with the current input (b0 ≠ 0), n = 3 and two inputs; all outcomes as expected.
  (iii) Manuscript wording corrected (training free-run score does change under D2; the test catches maps that
  differ on the configurations it exercises; "increase", not "inflation"; tuning disclosure).
- **2026-12-17, R1 restart after a code defect (before any R1 result was read).** The code review found
  that the runner caught failed *fits* but not failed *scorings*: scikit-learn's KNN accepts more neighbours
  than training samples at fit time and raises in `predict`, which happens on small inner training blocks
  (smallest: 36 rows) for candidates with up to 99 neighbours; 256 of the 480 KNN cells would have crashed.
  As the plan already states ("a failed fit … scores −∞"), such a candidate now scores −∞ on that inner fold;
  the runner catches the `ValueError` of the scoring step and counts it (`inner_failed_scores`). The first launch
  (02:53 to about 03:00, 18 MLP cells written, none read; relaunched 03:02:27) was stopped and its directory deleted, so that every cell comes
  from one code version; the run restarts under the same ID. The analysis now also checks the shuffled arm against
  run 45's RMSE values (passes). No design change.
- **2026-12-17, R1 interruption and resume (no design or code change).** The detached run stopped at
  05:41:36 after 778 of 4,320 cells. Its log ends in `^C`, i.e. its console received an interrupt or close
  signal. No crash or resource-exhaustion event is in the Windows logs, and free memory was about 0.6 GB.
  Cells are written atomically (temporary file, then rename), no `.tmp` file was left, and the last cells were complete.
  Relaunched at 05:42:50 with the same command (`-Workers 6 -SkipAblation`) and the same code. Finished cells are
  skipped, so no cell was recomputed and all cells come from one code version.
