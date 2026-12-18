# Verification of `theory/derivations/selection-optimism.md`

Date: 2026-12-03. Method: **Monte Carlo** of the selection mechanism, plus re-reading the
inequality chain. Code: `simulation/python/verification/check_journal.py` (section V4).

Setup: 9 candidates with means μ = (0.70, 0.72, 0.74, 0.75, 0.75, 0.76, 0.60, 0.65, 0.73),
independent Gaussian test, fresh-test and validation noise with s.d. 0.05, 200 000 replications.

| Statement | Monte Carlo | Result |
|---|---|---|
| E[max T] ≥ max μ ≥ E[T′ at oracle choice] | 0.8085 ≥ 0.7600 ≥ 0.7450 | holds |
| Validation rule unbiased | reported 0.7448 vs fresh 0.7449 (tolerance 0.0014) | holds |

**Status:** the inequality chain is elementary (monotonicity of expectation, tower property) and was
re-read; the Monte Carlo agrees on one configuration. The derivation's caveat stands: chronological
blocks are not independent draws, so the result describes the mechanism, not a calibrated bias.

## Section 5 (decomposition), added 2026-12-13

Method: **re-derivation and numerical spot-check.** The identity b = (T − G)(S-test) − (T − G)(S-val) was
re-derived by writing Δ − Δ_G = T_test − T_val − G_test + G_val and regrouping the four terms. The sign
statement reuses Sections 2–3 with G in place of T′. Numerical check on S1 (run 50, analysis run 53,
`s1_per_split.csv`): b computed as Δ − Δ_G equals (T_test − G_test) − (T_val − G_val) to floating-point
precision on every split with finite scores (max |difference| 4.4e-16 over 4776 split rows; by construction of the analysis code, which forms b as Δ − Δ_G;
the check confirms that no column is mislabelled); mean b > 0 with bootstrap CI above 0 in all 16 stationary
scenario-configuration-pool rows, as predicted; mean β − b has a CI containing 0 in all 16, as predicted for
stationary scenarios. The S1 numbers are consistent with Section 5; they do not prove it.

### §5 correction check (2026-12-13)

Re-derived the expectation of $b$ with a candidate-dependent block-length offset $c_i$
($\mathbb E[G_i]=\mu_i-c_i$): taking expectations of the two bracketed terms of the identity separately, using
only the independence of $G$ from the selection, gives $\mathbb E[b]=\{\mathbb E[\max_iT_i]-\mathbb E[\mu_{\hat\imath}]\}
+\mathbb E[c_{\hat\imath}-c_{\hat\jmath}]$; with $c_i\equiv c$ the second term vanishes and the earlier statement
is recovered (limit-case check). Numerical: `s1_posthoc2.csv` (run 53 folder) shows the level offset
(mean $T-G$ of $-0.06$ to $-0.11$ for both rules in L-OE, W-OE, L-OE-hi), so the earlier unqualified reading of
$b$ as the selection bias, and the "as predicted" for $\beta-b$, hold only up to the offset difference between the
two chosen models; that difference was not measured directly.

### Independent check of §5 by an independent check (2026-12-13)

Re-derived by hand, with a Monte Carlo cross-check (numpy, 400 000 draws, K = 5 correlated Gaussian
candidates; scratch scripts, not kept in the repository). Verified: the identity for b; E[b] = selection bias
+ E[c_î − c_ĵ] with a non-negative first term and a second term of undetermined sign (MC: E[b] = 0.01673 vs
predicted 0.01666; with a large negative offset term E[b] = −0.0677 vs −0.0678); §§2–3; the main-text chain
(max2) under its stated assumptions. Not verified as first stated: E[β − b] = 0 also needs N independent of
(T, V) (MC with corr(T, N) = 0.5: E[β] ≈ half the bias); G independent of T and V was implicit; conditioning on
the fitted candidates was implicit; exclusions for divergence are outside the derivation. All four added to §5
("Further conditions").

