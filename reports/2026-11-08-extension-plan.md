# Optional extension (bonus) — plan, written before any extension code or result

Date: 2026-11-08. Decision: author, 2026-11-08, "start extension, option 1" (after the options
list given in the same conversation). The phase 4 submission files (`0f31ba6`, `e870e08`) remain valid
as they are; the extension adds to them.

## 1. Question

The paper fits its linear baseline (ARX, `LinearRegression` on the lag matrix) by minimising the
**one-step-ahead** error, but scores every model, linear and nonlinear, by **free-run simulation**
R² (Section 3.6, Fig. 3). A linear model fitted to the criterion that is actually scored is the
output-error (OE) model. The extension asks:

> When the linear model is fitted by prediction-error minimisation of the simulation error (OE)
> instead of by least squares on the one-step error (ARX), how much of the free-run gap between the
> linear baseline and the best of the nine regressors remains?

## 2. Controlled design (only the criterion changes)

| Item | Setting | Same as baseline? |
|---|---|---|
| Pipeline | paper-as-written (PW): target oil+water, Section 3.6 free-run, xlsx inputs, static period 28, 70/30 chronological split, min–max scaling fit on train | yes (run 09) |
| Input configurations | SISO, SISO+u_k, MISO, MISO+u_k | yes |
| Predictor family | ŷ_k = Σ_{j=1..n} f_j ŷ_{k−j} + Σ_i Σ_{j=1..n} b_ij u_{i,k−j} [+ Σ_i b_i0 u_{i,k}] + c, with ŷ_{0..n−1} = y_{0..n−1} | yes: this is exactly the free-run of the ARX model with intercept (F = A, common denominator) |
| Orders | n = n_a = n_b ∈ {2,…,20}, n_k = 1 (n_k = 0 term added for +u_k) | yes |
| Criterion | V(θ) = Σ_{k=n}^{n_train−1} (y_k − ŷ_k(θ))², training block only | **no** — ARX uses Σ (y_k − φ_kᵀθ)² with measured past outputs |
| Initialisation | the ARX least-squares estimate on the training block (= `LinearRegression(positive=False)`) | — |
| Search | `scipy.optimize.least_squares`, method `lm` (Levenberg–Marquardt), analytic Jacobian (sensitivity recursion), xtol = ftol = gtol = 1e-12, max_nfev = 100·(p+1) | — |
| Stability | no constraint; the spectral radius of the estimated F is reported; a diverging test simulation is reported as such | — |
| Lag selection | primary: the paper's rule (highest training free-run R²); all lags reported | yes (rule) |
| Metrics | free-run R² on total record (paper's metric), on the test block, RMSE in Sm³/d | yes |

Baselines (reproduced, not re-tuned): run 09 `LinReg` (ARX, selected by CV over `positive`) and the
best of the nine regressors of run 09. Our own ARX-LS at each lag is recomputed as the OE
initialisation; where run 09 selected `positive=False` it must equal run 09 to round-off (check E1).

Why PW and not the authors-emulation (AE) pipeline: OE minimises the Section 3.6 free-run error. The
AE pipeline's one-step-delayed loop is an artefact of the authors' code, not a simulation of the
model, so fitting to it would mean fitting to a defect. AE is not used in the extension.

## 3. Checks (pre-registered)

- E1 Baseline: ARX-LS initial point reproduces run 09 `LinReg` free-run R² at every lag where run 09
  selected `positive=False` (tolerance 1e-9).
- E2 Simulator: the OE simulator equals `narx.predict_fs` for the same parameters (1e-12).
- E3 Jacobian: analytic sensitivity Jacobian vs central finite differences (rel. 1e-6).
- E4 Descent: OE training criterion ≤ ARX-LS training criterion at every lag (follows from the
  initialisation and a descent method; a violation is a bug).
- E5 Noise-free recovery: simulated OE system, perturbed initialisation → true parameters (1e-8).
- E6 Monte Carlo (own simulated system, fixed seed): with white output noise, ARX-LS is biased and the
  OE estimate is close to the truth on average, as the derivation predicts.
- E7 Second implementation: core-MATLAB Levenberg–Marquardt on the four selected models; agreement on
  parameters and R².
- E8 Local minima: 20 random restarts around the ARX initialisation at the selected lag of each
  configuration (seed recorded); report the spread of the final criterion.

## 4. Run IDs

- `run-20261108-21-oe-pw` — main OE run, 4 configs × 19 lags.
- `run-20261108-22-oe-mc-verification` — E5/E6 on simulated data.
- `run-20261108-23-oe-matlab-xcheck` — E7.
- `run-20261108-24-oe-multistart` — E8.

## 5. What would count as which answer

No outcome is predicted. The result is reported per configuration as the change in free-run R²
(total and test) from ARX to OE, and the remaining gap to the best of nine. A negative result (OE no
better on the test block, or unstable) is reported as such. Fitting to the training simulation error
can overfit; the test-block value is the one that answers the question, the total-record value is
given for comparability with the paper.

## 6. Not done (scope)

No Box–Jenkins or ARMAX noise model (the free-run score ignores the noise model; ARMAX's predictor
would again be scored one-step). No subspace method. No change to the nine regressors.

## 7. Amendment A1 (2026-11-08, after a first probe, before the main run)

**What was seen.** A probe of the registered design (scratch script, not a run; 4 configurations ×
lags 4, 11, 20) showed that the unconstrained Levenberg–Marquardt search often moves the denominator
F from a stable ARX start (spectral radius 0.72–0.98) to an unstable one (1.007–1.046). The training
fit improves, but the free-run on the test block diverges (test R² as low as −8×10⁵). Where F stayed
stable the test R² improved markedly (e.g. SISO lag 4: 0.538 → 0.833).

**Change.** The amendment was made *after* test-block values from the probe had been seen. It is
therefore a post-hoc variant, and is reported as such. The registered unconstrained variant is kept and
reported in full.
1. Both variants use one Levenberg–Marquardt implementation of our own (`sidrepro/oe.py:lm_oe`),
   so that the MATLAB cross-check (E7) can implement exactly the same algorithm. It solves
   (JᵀJ + λ·diag JᵀJ) δ = −Jᵀr by least squares on the augmented system, starts at λ = 1e-3, multiplies λ by
   10 on rejection and divides it by 10 on acceptance. It stops when an accepted step lowers the cost by
   less than 1e-12 relative, or λ > 1e16, or after 1000 iterations.
2. Variant **OE-u** (registered): a step is accepted if it lowers the cost.
3. Variant **OE-s** (amendment): a step is accepted if it lowers the cost *and* keeps the spectral radius
   of F below 1. From the stable ARX start the iterates stay stable (a feasible-descent method).
4. `scipy.optimize.least_squares(method="lm")`, the solver originally registered, is kept as an extra
   check on OE-u (E7b: final cost of both solvers at every lag).
Everything else in Sections 2–5 is unchanged, including the lag-selection rule (highest training
free-run R²) and the metrics.
