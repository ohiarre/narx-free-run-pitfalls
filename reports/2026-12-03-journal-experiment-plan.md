# Journal phase J: experiment plan (pre-registered)

Date: 2026-12-03. Spec: the project specification. Phase opened by the authors.
This plan fixes the design, metrics and selection rules of every new experiment **before any model
is fitted on validation or test data**. Inspections done before writing it, and nothing else:
the list of wells and their data availability (counts of valid days, dates, fraction of days with
oil or water volume of at least 1000 Sm³/d); a timing pilot that fitted the nine regressors on one
training block and scored the training block only (`--timing-only`, see Section 9). Any change made
after results are seen is marked **post hoc** here and in the manuscript.

The single-well results of the phase 4 report (runs 09, 20, 21–24) are the case study and stay unchanged.

## 1. Data

**Wells.** Every production well of the Volve file (`Volve production data.xlsx`, sheet
`Daily Production Data`, SHA-256 `514d4e38…`) whose record (below) has at least 500 days:

| Well | record | first day | last day | note |
|---|---|---|---|---|
| 15/9-F-1 C | 717 d | 2014-05-05 | 2016-04-20 | case-study well; starts at the case-study start (28-day static period removed) |
| 15/9-F-11 | 953 d | 2014-02-08 | 2016-09-17 | |
| 15/9-F-14 | 568 d | 2014-02-08 | 2015-08-29 | |
| 15/9-F-15 D | 953 d | 2014-02-08 | 2016-09-17 | |

Excluded: 15/9-F-12 (downhole gauge reports zero on 2095 of 3056 days; longest valid run 161 d),
15/9-F-4 and 15/9-F-5 (injectors). The record lengths are re-computed and stored by every run.

**Record rule.** Longest run of consecutive calendar days on which the five MISO inputs are finite,
`AVG_DOWNHOLE_PRESSURE` > 0, and `BORE_OIL_VOL`, `BORE_WAT_VOL` are finite. Target
`BORE_OIL_VOL + BORE_WAT_VOL` (paper-as-written target; no D1 emulation). Inputs as in the paper's
Table 2, wellhead temperature `AVG_WHT_P`. Shut-in days stay in the record (as in the case study).

**Configurations.** SISO, SISO+u_k, MISO, MISO+u_k, as in the case study.

## 2. Splits

Rolling origin, three folds per well, N = record length, c(x) = floor(xN):

| fold | train | validation | test |
|---|---|---|---|
| 1 | [0, c(.40)) | [c(.40), c(.55)) | [c(.55), c(.70)) |
| 2 | [0, c(.55)) | [c(.55), c(.70)) | [c(.70), c(.85)) |
| 3 | [0, c(.70)) | [c(.70), c(.85)) | [c(.85), N) |

Fold 3 has the case study's 70 % training share. Min-max scaling to [0, 1] uses the fold's training
block only. 4 wells × 3 folds × 4 configurations = 48 split-configurations.

## 3. Evaluation (all experiments)

- **Free run of a block** [s, e): simulation started at s from the measured outputs y[s−n..s−1]
  (which precede the block) and the measured inputs; no measured output inside the block is used.
  The training block is simulated from its own first n samples, which are not scored.
- **Metrics:** free-run R² on the block (paper's Eq. 4, mean of the block) and RMSE in Sm³/d.
  R² is the primary metric; RMSE is reported because R² on a short block with little variance can
  be very negative.
- **Divergence:** a free run that becomes non-finite or exceeds 10⁶ (scaled) is "diverged"; its R²
  is missing, it ranks last in every selection, and divergence counts are reported.
- **Lag grid:** n ∈ {2, 3, 5, 8, 13, 20} (6 of the paper's 19 lags, roughly log-spaced, both ends
  kept), for every model family. Reason: compute (Section 9).

## 4. Selection rules

- **S-val (primary):** for each model (and seed), lag and hyperparameters with the highest
  validation free-run R²; best of nine = the regressor with the highest validation R² at its
  selected lag. The test block is used only to report the selected model.
- **S-train (the paper's lag rule, Section 3.7):** lag with the highest training free-run R²; best
  of nine likewise by training R². Reported for comparison.
- **S-test (oracle; the leakage the case study identified):** best of nine and lag by test R².
  Reported only to measure optimism; never used as a result.
- **Optimism** of a split-configuration and seed: Δ = test R²(S-test) − test R²(S-val) ≥ 0
  (`theory/derivations/selection-optimism.md`).

## 5. Experiments

**J1 — nine regressors, train/validation/test.** As the case study (scikit-learn estimators and
search spaces of `sidrepro/regressors.py`), with: RandomizedSearchCV with 10 candidates (case study
100) and KFold(5, shuffle) (case study 5 × 10 repeats), scoring one-step R², refit on the training
block; seeds s ∈ {0, …, 9}, used as `random_state` of the estimator, of the search and of the CV
shuffle; all nine regressors run with all ten seeds (seed changes the sampled candidates even for
deterministic estimators). For LinReg and PolyReg the D2 free run (authors' delayed loop) is also
scored on validation and test (J4).

**J2 — ARX vs output-error with a stable parametrisation.** Per split-configuration and lag, on the
training block: ARX by least squares (with intercept); OE-s-rej (the phase 4 extension's OE-s, step
rejected if it leaves the stable region; from ARX; only if ARX is stable); OE-r: reflection-
coefficient parametrisation with every pole in |z| < 0.995 (`theory/derivations/stable-reflection-
parametrisation.md`), Levenberg–Marquardt of the phase 4 extension, 20 restarts (restart 0 = ARX
projected into the set; 1–19 random reflection coefficients in (−0.95, 0.95) with the numerator
solved by least squares; restart seed 1000·fold + lag). Reported OE-r model: restart with the
lowest training cost. Spread: min / median / max of test R² over the 20 restarts at the selected lag,
and the number of restarts whose cost is within 10⁻⁶ (relative) of the best.
Stability diagnostics: spectral radius, number of fits whose radius exceeds 0.99 (near the 0.995
bound), floating-point rejections.

**J3 — nonlinear models on one-step vs simulation error.** Same model set, two criteria:
MLP (one tanh hidden layer, H ∈ {8, 16}, α = 10⁻⁴) and degree-2 polynomial NARX
(α ∈ {10⁻⁵, 10⁻³}); OSA = one-step loss (MLP: L-BFGS from Glorot initialisation of the seed;
polynomial: ridge closed form); SIM = truncated simulation loss, T = 30 days, window stride 10, from
the OSA solution of the same seed and hyperparameters; L-BFGS, at most 2000 iterations.
Seeds 0–9 for the MLPs (initial weights); the polynomial models are deterministic.
`theory/derivations/truncated-simulation-gradient.md`.

**J4 — D2 across wells.** For LinReg and PolyReg of J1: validation and test R² under the correct
free run and under D2, same fitted models. Diagnostic only.

**J5 — D2 ceiling for a perfect static model.** 2r₁ − 1 (and the exact expression of
`theory/derivations/delayed-free-run.md`, Result 4) for each well record and for the case-study
total record. Pure computation on the data.

**J6 — D1 exposure.** Fraction of record days on which oil or water is at least 1000 Sm³/d (the
values that the authors' CSV parsing divides by 1000), per well. Pure computation on the data.

## 6. Pre-registered comparisons (on test R² under S-val, per split-configuration, seed-mean)

C1 best of nine vs LinReg (ARX). C2 optimism Δ of S-test over S-val, and S-train vs S-val.
C3 OE-r vs ARX (LS). C4 MLP-SIM vs MLP-OSA; POLY-SIM vs POLY-OSA. C5 best simulation-error model
(OE-r, MLP-SIM, POLY-SIM) vs best of nine. C6 seed spread (sd, min, max over 10 seeds) per regressor.
C7 OE-r restart spread, and OE-r vs OE-s-rej boundary counts. C8 D2 vs correct free run (J4).

Summaries across the 12 well-fold splits of a configuration: number of splits in which A beats B,
and the median difference. **No significance tests**: the three folds of a well share data and are
not independent, and 4 wells is too few for a population claim. Claims in the manuscript are
limited to these counts and differences, per configuration.

## 7. What would change the framing

If honest selection (S-val) still gives the nonlinear regressors a clear test advantage over ARX in
most splits, the leakage contribution is reported as "inflates the size of the gap" rather than
"creates it". If OE-r does not improve on ARX, the case-study OE result is reported as well-specific.
If D2 does not lower scores on the new wells, its effect is reported as record-specific. These
outcomes are reported whichever way they fall.

## 8. Reproducibility

One command per run (`run_j1_regressors.py`, `run_j2_oe.py`, `run_j3_simnet.py`, `j_data_checks.py`),
fixed seeds, data hash, code commit and package versions in each run's `manifest.json`, one run
record per run in `simulation/parameters/`. Analysis: `analyse_journal.py` (reads only the run
directories). BLAS pinned to one thread per worker.

## 9. Compute budget

Timing pilot (2026-12-03, `--timing-only`, F-11 fold 3, seed 0, 20 candidates, 5-fold CV, one
worker per regressor, training block scored only; pilot directories deleted afterwards):

| regressor | SISO lag 2 | SISO lag 8 | MISO+u_k lag 20 |
|---|---|---|---|
| MLP | 102 s | 166 s | 443 s |
| ExtraTrees | 9 s | 17 s | 112 s |
| GradientBoosting | 18 s | 24 s | 82 s |
| RandomForest | 8 s | 10 s | 48 s |
| PolyReg | 0.1 s | 0.1 s | 15 s |
| SVM | 1 s | 3 s | 9 s |
| KNN, DecisionTree, LinReg | < 1 s | < 1 s | < 3 s |

With 8 lags and 20 candidates the J1 grid (48 split-configurations × 10 seeds) was estimated at
about 320 CPU-hours (about 40 h on the 7 workers that the 7.7 GB of RAM allows). Before any scored
run the J1 settings were therefore reduced to 6 lags {2, 3, 5, 8, 13, 20} and 10 candidates
(estimate about 120 CPU-hours). All ten seeds are kept. J2 and J3 use the same lag grid. This is a
compute decision, made without any validation or test result.

A first pilot attempt with 9 workers exhausted memory (each process started a multi-threaded
OpenBLAS pool, about 850 MB committed per process); it was stopped, and BLAS is now pinned to one
thread per worker.

Smoke tests of the J2 and J3 runners (F-1 C fold 1, two lags) checked that they run; their
output directories were deleted without reading any score. A separate J3 profile on the F-1 C fold 1
training block (no validation or test data) gave, per fit: MLP OSA 4–7 s, MLP SIM 14–23 s (both
reach the 2000-iteration cap), polynomial SIM 21 s at lag 2 and 368 s at lag 20 (MISO+u_k,
8001 parameters). With the originally drafted MLP grid (2 × 2 hyperparameters) J3 would cost about
58 CPU-hours; the MLP penalty was therefore fixed at α = 10⁻⁴ before any scored J3 run (about
39 CPU-hours for J3). J2 is estimated at about 13 CPU-hours.

## 10. Amendments

- **2026-12-06, divergence rule (correction after scoring).** The scorers of J1 and J3 marked a free run
  diverged only when non-finite, not when |ŷ| > 1e6 (scaled) as section 3 states. The affected cells were
  re-scored with the planned rule (runs 35, 36) and the analysis re-run (run 37); no pre-registered
  comparison changed. Seed means are taken over the seeds with a finite score (`pandas` `mean`); with a
  diverged seed counted as a loss, C1, C2 and the median optimism are unchanged (standalone manuscript,
  Section 9).
- **2026-12-06, reporting (post hoc, labelled in the standalone manuscript).** A test-R² comparison of
  OE-r with OE-s-rej is reported in addition to the C7 quantities above; totals over the 48
  split-configurations, per-well medians, winner counts and per-seed optimism are reported as
  descriptive additions.
- **2026-12-06, record of 15/9-F-1 C (design change after scoring; author decision "option 2, re-run
  with 718").** The general record rule, started at the case-study start, also dropped the case
  study's last day (2016-04-21: downhole pressure 0) and gave 717 days instead of the reproduction's
  718. The record of 15/9-F-1 C is now the reproduction's record itself (2014-05-05 to 2016-04-21,
  718 days; `sidrepro/wells.py` `CASE_STUDY_END`, checked equal to `data.build_dataset`), so fold 3
  has the reproduction's 502/216 training split. All 15/9-F-1 C cells of J1-J3 are re-run (runs 39-41),
  the data checks (run 42) and the analysis (run 43; overlays in order: J1 runs 35 then 39, J2 run 40,
  J3 runs 36 then 41) repeated. The other three wells are unchanged. Every other setting is unchanged.
- **2026-12-06, RMSE summary (post hoc, descriptive; author: "Add an RMSE summary").** Section 3 stores
  test RMSE (Sm³/d) as a secondary metric but lists no comparison on it. Run 45
  (`simulation/python/rmse_journal.py`) reports the RMSE counterpart of C1-C5, C7, C8 and the C2
  optimism for the same selections as run 43 (all chosen on validation R², nothing re-selected or
  re-fitted), and per-well medians against the test-block rate. Labelled post hoc in both manuscripts.
- **2026-12-06, naming (no change to any result).** In both manuscripts LinReg is the linear regressor of
  the nine (reported as "ARX" in the case study / motivating example), ARX-LS the unconstrained
  least-squares ARX of J2, and "ARX" alone names the model structure. The analysis outputs keep their
  internal column names: `arx_*` in `j1_per_seed.csv` and "ARX" in the C1 label of `comparisons.csv`
  mean LinReg; "ARX" in `j2_selected.csv` and the C3 label means ARX-LS. Likewise (case-study draft aligned the same day),
  PolyReg is the polynomial regressor of the nine (reported as "NARX" in the case study) and POLY the
  degree-2 polynomial NARX of J3; "NARX" alone names the model structure. In the analysis outputs
  `PolyReg` is the regressor and `POLY-OSA`/`POLY-SIM` the J3 models; the C4 label is already "POLY".
