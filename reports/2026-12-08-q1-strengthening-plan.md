# Q1 strengthening plan (pre-registered), 2026-12-08

Author request (2026-12-08), after the authors' assessment that the standalone draft is not yet at Q1
standard (novelty argued against known selection-bias and leakage work; one field, four wells; no
ground truth, so E1 could not separate selection bias from drift; literature gaps): "can we make it
q1 standard?"

Target: the standalone manuscript `paper/journal-standalone/`. The case-study draft `paper/journal/`
and all results of runs 30–49 stay unchanged. Only already-pinned packages are used.

This plan fixes design, quantities and readings **before any synthetic data are generated or any
model is fitted** (the only exception allowed: a timing pilot that fits on training blocks and
scores training blocks only, Section S1.8). Anything changed after results are seen is labelled
post hoc in the plan, the run record and the manuscript.

## Work packages

| ID | What | Why a Q1 reviewer needs it | Status |
|---|---|---|---|
| S1 | Synthetic benchmark with a known true system: selection optimism decomposed into selection bias and genuine difference, with and without drift; calibration of the E1 next-block estimator | Ground truth: separates what the wells cannot; makes the selection result general, not Volve-specific | this plan; done 2026-12-13 (run 50, analysis run 53; record `simulation/parameters/run-20261208-50-s1-synth.md`) |
| S2 | Synthetic benchmark: one-step (ARX-LS) vs free-run (OE-r) fitting under output-error and equation-error noise, with and without u_k | Tests the draft's "plausible reading, not tested" about u_k with known theory as a reference | this plan |
| S3 | Literature: obtain and read Ljung (1999), Piroddi & Spinelli (2003), Farina & Piroddi (2008), stability-constrained OE methods, closed-loop identification, time-series CV variants, Marquardt (1963), Liu & Nocedal (1989) | Methods paper must engage with the standard references; novelty check in `literature/reviews/` | done 2026-12-13 (see "S3 status (2026-12-13)"); Piroddi & Spinelli (2003), Marquardt (1963), Liu & Nocedal (1989) not obtained and not cited |
| S4 | Second public real dataset (e.g. a documented industrial soft-sensor benchmark) | Generality beyond one field | conditional: only if a source with documented provenance and licence is found; then a dated amendment before any fit |
| S5 | Manuscript: new synthetic section, contributions re-argued against Cawley & Talbot (2010) and Kapoor & Narayanan (2023), checklist tied to evidence | Novelty and generality | after S1/S2; drafted 2026-12-13 in `paper/journal-standalone/main.tex` (Sec. "Synthetic benchmarks with a known system"; archive copy `archive/journal-standalone_main_pre-s5_2026-12-13.tex`) |

S1 and S2 are the core. S3 runs in parallel. S4 is optional.

## S1. Selection optimism with a known truth (run 50)

### S1.1 True systems
Sampling period 1 (abstract "day"). Linear part, second order with direct feedthrough:

$$
F(q)=1-1.5q^{-1}+0.54q^{-2}\quad(\text{poles }0.9,\ 0.6),\qquad B(q)=0.02+0.02q^{-1},
$$

static gain $B(1)/F(1)=1$. Noise-free state $x_k=\tfrac{B(q)}{F(q)}u_k$.

- **L (linear):** $y^0_k=x_k$.
- **W (Wiener, saturating):** $y^0_k=2x_k/(1+x_k)$ for $x_k\ge0$ (inputs are non-negative, so $x_k\ge0$).

### S1.2 Noise and drift
- **OE noise:** $y_k=y^0_k+v_k$, $v_k$ white Gaussian.
- **EE noise (linear only):** $F(q)y_k=B(q)u_k+e_k$, $e_k$ white Gaussian, i.e. $v=e/F$.
- **SNR:** $\operatorname{var}(y^0)/\operatorname{var}(v)=10$ (10 dB). The noise scale is computed once per system
  from a pilot record of $10^5$ samples (seed 0, input as below) and stored in the run manifest.
- **Drift (D):** an added random walk $d_k=d_{k-1}+w_k$, $w_k\sim\mathcal N(0,(0.02\,\sigma_{y^0})^2)$, $d_0=0$,
  unmeasured; on top of OE noise.

Scenarios (6): **L-OE, L-EE, W-OE** (stationary); **L-OE-D, W-OE-D** (drift); **L-OE-hi** (stationary, SNR 3,
about 5 dB; a second noise level for the linear case).

### S1.3 Input
Well-like piecewise-constant input: levels $\sim U(0.2,1)$ held for durations $\sim 1+\text{Geometric}(p=0.1)$
samples; independently, at each sample with probability 0.02 a shut-in episode starts, setting $u=0$ for
$1+\text{Geometric}(0.5)$ samples. Same generator for every record.

### S1.4 Records
Per replicate $r=0,\ldots,99$ and scenario: one realisation of length $N+N_{\text{next}}$ with $N=800$
(between the wells' 568 and 953 days) and $N_{\text{next}}=\lfloor0.15N\rfloor=120$, plus an independent **fresh
record** of 20 000 samples (stationary scenarios only) from the same system, input generator and noise
law. Data seed $=10^4\cdot s+r$ ($s$ = scenario index in the order above), fresh-record seed $=10^4\cdot s+r+5000$.
Splits: the three rolling folds of the J plan on the first $N$ samples; the **next block** of fold k is
$[c(x+0.15),c(x+0.30))$ of the extended record (fold 3: $[N,N+120)$). Scaling as in J (training block of the fold).

### S1.5 Candidates and rules
Configurations SISO and SISO+u_k. Families LinReg (ARX), PolyReg, KNN, DecisionTree of `regressors.make`,
same search spaces, `RandomizedSearchCV` with n_iter = 10 and 5-fold CV, as in J1; lags {2, 3, 5, 8, 13, 20};
$K=24$ candidates per split-configuration. Estimator seed $=r$. Excluded for compute: SVM and the
ensemble/MLP families (stated as a limit). Evaluation exactly as J §3 (free run from measured outputs before
the block; divergence rule; R² primary, RMSE secondary in output units).

Rules: **S-val** (max validation R²), **S-test** (max test R²), both over the $K$ candidates; diverged
ranks last. Also, from the same fits, the restricted pool **K = 6** (LinReg, six lags).

### S1.6 Quantities (per replicate and split-configuration; then over replicates)
With $T$ = test-block R², $G$ = R² on the fresh record (stationary) and $N$ = next-block R²:

- optimism $\Delta=T(\text{S-test})-T(\text{S-val})$ (as on the wells);
- **true selection gap** $\Delta_G=G(\text{S-test})-G(\text{S-val})$ (is the test choice better on new data?);
- **selection bias** $b=\Delta-\Delta_G=[T-G](\text{S-test})-[T-G](\text{S-val})$;
- regret against the best candidate on fresh data, $G^\*-G(\cdot)$ for each rule;
- E1 estimator $\beta=\Delta-\Delta_N$ with $\Delta_N=N(\text{S-test})-N(\text{S-val})$; calibration: $\beta$ vs $b$
  (stationary scenarios; median of $\beta-b$, Spearman correlation over the 300 replicate-folds per
  scenario and configuration);
- drift scenarios have no fresh record: $\Delta_N$ and $\beta$ only, compared with the matching stationary
  scenario.

Reported per scenario × configuration × pool size: mean and median over 300 replicate-folds (100 replicates ×
3 folds; folds of one replicate are dependent, so CIs are a percentile bootstrap over **replicates**, 2000
resamples, seed 0), share of replicate-folds with $\Delta_G<0$, divergence counts.

### S1.7 Readings fixed in advance
- If $b$ is close to $\Delta$ and $\Delta_G$ near 0 in stationary scenarios, the optimism on the wells is
  consistent with pure selection bias; if $\Delta_G$ is a sizeable part of $\Delta$, test-block choice also picks
  genuinely different models and the draft must say so.
- Theory (`theory/derivations/selection-optimism.md`) predicts $\mathbb E[b]\ge0$ for S-test; a negative mean
  $b$ with a CI excluding 0 would contradict the derivation's setting and is reported as such.
- $\beta$ is a useful estimator of $b$ only if its median error is small relative to median $b$ and the
  correlation is clearly positive; otherwise the draft states that next-block checks such as E1 cannot measure
  selection bias.
- K = 24 vs K = 6: theory predicts larger optimism for the larger pool; reported as found.
- No threshold decides any reading; numbers are reported as they come out.

### S1.8 Compute
Timing pilot (allowed before the run): one replicate, fold 1, both configurations, all four families,
training block only. Expected order: about 25 s per replicate-fold-configuration (J1 cell times of these
families), $6\times100\times3\times2\times25\,\text{s}\approx 25$ CPU-hours; 6 workers (the machine ran low on
memory with 10 in run 48). If the pilot shows more than 60 CPU-hours, the replicate count is reduced to 50
for every scenario, recorded before the run.

## S2. One-step vs free-run fitting with a known truth (run 51)

- Scenarios L-OE and L-EE of S1 (same data seeds, replicates 0–99, the first $N$ samples), configurations
  SISO and SISO+u_k. Training block $[0,\lfloor0.7N\rfloor)$ (fold 3); scored on the fresh record ($G$).
- Orders $n=2$ (true) and $n=5$ (over-parametrised). Estimators: ARX-LS (`oe.arx_ls`) and OE-r
  (`oe_stable`, 5 restarts, `starts(..., seed=r)`, the restart with the lowest training cost), as in J2.
  Note: without u_k (no $b_0$ term) the model class cannot represent the feedthrough exactly; this is part of
  what is compared.
- Quantity: $D=G(\text{OE-r})-G(\text{ARX})$; reported median, mean, bootstrap CI over replicates, share $D>0$,
  per scenario × configuration × order; also the parameter error $\lVert\hat f-f\rVert$ of the denominator at
  $n=2$.
- Reference: under OE noise ARX-LS is biased (`theory/derivations/oe-vs-arx-criterion.md`, D3), while the OE
  criterion is consistent for the input-output dynamics in open loop and ARX-LS is consistent under equation
  error with the true structure (standard results; to be cited from Söderström & Stoica (1989), in
  `literature/papers/`, after checking the section). Hence $D>0$ is expected for L-OE, and $D\le0$ (higher
  variance of OE) for L-EE at $n=2$. The question of interest is whether
  the advantage under L-OE shrinks with u_k, as the wells suggest; reported as found.

## Use in the manuscript
A new section "Synthetic benchmark" in the standalone draft, with run IDs, before the well study; abstract,
contributions and checklist revised to what S1/S2 show. Every number goes into `NUMBERS.md`. The well
results (runs 30–49) are not changed.

## Decisions left to the author
- Journal template: the draft uses `ifacconf` by the author's decision of 2026-12-03; IFAC J. Systems and
  Control and J. Process Control are Elsevier journals with their own template. Not changed without the author.
- Copies of sources that are not open access (S3), for example Ljung (1999).
- Prior-dissemination sentence (from the 2026-12-07 review).

## Amendment 1 (2026-12-08, after the S1 timing pilot, before any validation, test, next or fresh score)

The timing pilot (`simulation/results/pilot-s1-timing/`: scenarios L-OE and W-OE, replicate 0, fold 3,
both configurations, training block only) gave fit times of 1.1 (LinReg) to 8.8 s (KNN) per family-task
and free-run costs of 0.2 to 1.0 ms per step. With a 20 000-sample fresh record the run would need about
188 CPU-hours; the fallback of S1.8 (50 replicates) would still need about 94. Change: **fresh record
length 5000 samples** (instead of 20 000), 100 replicates kept; estimated 55 CPU-hours. Reason: compute
only. With a correlation time of about 10 samples, 5000 samples still give several hundred effectively
independent samples per score; the replicate count, which sets the precision of every reported mean, is
unchanged. Workers: 5 (1.1 GB of 7.7 GB free at launch; the worker count enters no fit). No other change.

## S3 status (2026-12-08)

- Obtained (author's copies, git-ignored): Ljung (1999) 2nd ed. → `literature/papers/ljung1999sysid.pdf`;
  Farina & Piroddi (2008), CDC, DOI 10.1109/cdc.2008.4738744 → `literature/papers/farina2008convergence.pdf`
  (title page checked against Crossref). Notes to be written after reading; no citation before that.
- Not obtainable: Piroddi & Spinelli (2003), Int. J. Control, DOI 10.1080/00207170310001635419. The author has
  no access; OpenAlex lists it as closed (is_oa false; the IRIS Politecnico di Milano record has no full text).
  It is **not cited**. Simulation-error identification of polynomial NARX models is covered by sources that are
  read: Farina & Piroddi (2008), Aguirre et al. (2010), Ribeiro & Aguirre (2018). Nothing is cited second-hand
  through Farina & Piroddi's reference list.
- Later Farina & Piroddi journal papers (2010, 2011, 2012; DOIs in the conversation record of 2026-12-08) were not
  requested and are not cited.

## S3 status (2026-12-13)

- **Ljung (1999), further reading:** Sec. 7.4 Gaussian case and Cramér–Rao bound (pp. 217–218); Ch. 9 up to
  Example 9.3 (pp. 280–289). Sources the efficiency point the S5 reviews left open: under S ∈ M with Gaussian white
  innovations the quadratic PEM (= LS for ARX) estimate attains the asymptotic Cramér–Rao bound (p. 287); an OE
  estimate with a wrong noise model has the sandwich covariance (9.42), smallest only for the true noise model
  (p. 288); Example 9.3 computes it for a first-order ARX system. Closed loop: the Theorem 8.4 remark that open
  loop is essential (p. 260, read 2026-12-09) is now cited for the open-loop limitation. Sec. 13.4–13.5
  (closed-loop identification) not read and not cited.
- **Time-series CV variants:** Cerqueira, Torgo & Mozetič (2020, Machine Learning, version of record): blocked CV
  adequate for stationary series; with non-stationarity, repeated holdout most accurate. Cited in the supplement.
- **Stability-constrained identification:** Umenberger et al. (2018, Automatica; preprint read first, then the version of record supplied by the author, pp. 287–288 re-checked). Cited in
  the supplement.
- **Recent benchmarking practice:** Schoukens, Champneys, Beintema & Rogers (2026, Data-Centric Engineering, open
  access): test data may not be used for any decision; free-run scoring after measured initial samples; evaluation
  code is the author's responsibility. Cited in main and supplement. Its precursor (Champneys et al. 2024,
  IFAC-PapersOnLine) was scanned for protocol only and is not cited.
- **Not obtained, not cited:** Piroddi & Spinelli (2003); Marquardt (1963) (the LM search is cited through
  Söderström & Stoica's Gauss–Newton and our own description); Liu & Nocedal (1989) (L-BFGS is cited through
  SciPy). Later Farina & Piroddi journal papers not requested.
- Novelty check updated: `literature/reviews/2026-12-06-novelty-check-standalone.md`, section "S3 update".
- Main stays 8 pages: Cerqueira et al. and Umenberger et al. are cited in the supplement only.
