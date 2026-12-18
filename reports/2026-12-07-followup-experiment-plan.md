# Follow-up experiments after the internal review (plan, 2026-12-07)

Author request (2026-12-07), after the review report listed them as open: "Two possible new runs: a
direct estimate of the selection bias, and the start-up effect on slow output-error models. Each
would need a dated plan first. Repeat runs: confirm a cell of runs 40 and 41 reproduces exactly."

**Status of this plan.** Written on 2026-12-07, *after* the results of runs 30-45 were known (the
drafts already report them). Both experiments below are therefore **post hoc** relative to the
pre-registered plan `reports/2026-12-03-journal-experiment-plan.md` and are labelled so in the
manuscripts. What is fixed here, before either experiment is run, is the design, the quantities
reported and the reading of each outcome. No model is fitted and no new score is computed before
this file is committed.

No identification setting of runs 30-43 changes: the fitted models are the existing ones (J1 refits
with the stored seeds and settings, J2 parameter files of run 31/40), and the existing tables of run
43 stay as they are. Both experiments only add scores of existing models on blocks or with initial
conditions not used before.

## R1. Re-run checks for runs 40 and 41 (runs 46, 47)

- Run 46: `run_j2_oe.py --wells F1C --folds 3 --configs siso_uk` (all 6 lags, 20 restarts).
- Run 47: `run_j3_simnet.py --wells F1C --folds 3 --configs siso_uk --seeds 0` (MLP seed 0 and POLY).
- Same code as runs 40/41 (no change in `sidrepro/`, `run_j2_oe.py`, `run_j3_simnet.py` since commit
  13924c4). Check: every column of the new cell files equals the stored one exactly, except the
  timing columns (`seconds`). For J2 also every parameter file in `theta/`. Any difference is
  reported as found.

## E1. Does the test-block choice keep its advantage on the next block? (run 48)

**Question.** The optimism Δ = T(S-test) − T(S-val) of C2 compares two choices on the same test
block. It contains the selection bias of Section 4 of the standalone draft and the advantage of
choosing on the test block's own conditions. E1 measures how much of Δ remains when the same two
models are scored on a block that neither rule saw.

**Design.** For folds 1 and 2 of every well and configuration (4 × 2 × 4 = 32 split-configurations;
fold 3 has no later block), and every seed 0-9:
- take the best-of-nine choice of S-val and of S-test from run 43 (`j1_best_of_nine.csv`: regressor
  and lag);
- refit each chosen model exactly as in J1 (`run_j1_regressors.run_cell` logic: same training block,
  scaling, RandomizedSearchCV settings and seed); check that the refit reproduces the stored
  validation and test R² (|difference| ≤ 1e-9, or both diverged); a mismatch is reported and the
  pair is excluded;
- score both models on the **next block** [c(x+0.15), c(x+0.30)) of fold k, i.e. the test block
  of fold k+1, with the free-run rule of Section 3 of the J plan (start from measured outputs before
  the block; scaling of fold k). Records: run 39 for F1C (718 days), run 30 for the other wells.

**Quantities (per seed, then seed mean per split-configuration, as in C2).**
- Δ = T(S-test) − T(S-val) on fold k's test block (recomputed; must equal run 43).
- Δ_next = N(S-test) − N(S-val) on the next block.
- β = Δ − Δ_next = [T(S-test) − N(S-test)] − [T(S-val) − N(S-val)]: the excess drop, from the test
  block to the next block, of the test-chosen model over the validation-chosen one. Drift common to
  both choices cancels; β is our estimate of the part of Δ that is specific to having chosen on the
  test block (selection bias plus the advantage of the test block's own conditions, which this
  design cannot separate; the next block has its own conditions).
- Reported: median Δ, Δ_next and β over the 32 split-configurations (and per configuration); the
  count of split-configurations with Δ_next > 0; the share of seed-splits where S-test and S-val
  pick the same model and lag (Δ = Δ_next = 0 there); the same in RMSE (Sm³/d) as secondary.
- Diverged next-block runs: R² missing; the seed-split is excluded from the medians of Δ_next and β
  and the count is reported. Sensitivity: diverged scored as −∞ is not used for medians of
  differences (undefined); instead the number of seed-splits where the S-test choice diverges on the
  next block and the S-val choice does not (and vice versa) is reported.

**Reading.** β near Δ (Δ_next near 0): the test-chosen model is not better than the validation
choice on later data; the reported test-choice advantage does not carry over. Δ_next near Δ (β near
0): the advantage persists, i.e. the test choice found a genuinely better model. Δ_next < 0 means
the validation choice is better on later data. No threshold decides the outcome; the numbers are
reported as they come out.

**Limits stated in advance.** 32 of 48 split-configurations; the next block of fold 1 overlaps the
data the fold-2 models were trained on (irrelevant here, since only fold-k models are scored); the
next block is a different period, so drift that affects the two choices differently is not removed.

## E2. How much of the OE test score comes from the measured start? (run 49)

**Question.** Every block's free run starts from the measured outputs before the block. With a pole
near r = 0.995, the response to that start decays slowly, so part of the test score of such a model
may come from the measured level at the start of the block (standalone draft, Discussion).

**Design.** For every split-configuration (48), the OE-r and ARX models selected by S-val in run 43
(`j2_selected.csv`, rule val; the OE-r restart with the lowest training cost at that lag, as in the
analysis, parameters from `theta/` of run 31, or run 40 for F1C; ARX refitted by `oe.arx_ls`,
deterministic), compute the test R² and RMSE twice:
- **measured start** (as in run 43; must reproduce the stored test R² to 1e-9);
- **continuous run**: one free run from the start of the record (initial conditions y[0..n−1]) through
  the training and validation blocks into the test block, scored on the test block only. The test
  block then starts from the model's own simulated outputs, not from measured ones.

**Quantities.** Per model, d = R²(measured start) − R²(continuous run). Reported: median d for OE-r
with largest pole modulus ρ > 0.99 and for ρ ≤ 0.99 separately, and for ARX; the number of models
with d > 0; Spearman correlation of d with ρ over the 48 OE-r models (descriptive, no test).
Diverged continuous runs (possible for ARX with ρ ≥ 1) are counted, R² missing.

**Reading.** If d is markedly larger for ρ > 0.99 than for ρ ≤ 0.99, the measured start carries
part of the boundary models' test score, as the draft suspects. If d is similar in both groups, the
draft's statement is not supported by these data. d mixes two effects, the information in the
measured start and the error the model accumulates over the training and validation blocks; this is
stated with the result. A third variant (start at the test block from the training-block mean
level) was considered and is not run.

## Use in the manuscripts

Results enter both drafts only as post-hoc additions, labelled as such, with run IDs, after the run
records (`simulation/parameters/`) and `NUMBERS.md` entries exist. The existing C1-C8 results and
their wording are not changed by E1 or E2, except that the Discussion sentences that call these two
questions untested are replaced by what E1/E2 found.
