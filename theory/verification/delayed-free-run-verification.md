# Verification of `theory/derivations/delayed-free-run.md`

Date: 2026-12-03. Method: **numerical checks by a different route** (simulation with the pipeline's
own D2 routine against the derived difference equation and root locations), plus re-reading every
algebraic step. No independent reviewer. Code: `simulation/python/verification/check_journal.py`
(section V1); output: `simulation/python/verification/check_journal_output.txt`.

| Step | What was checked | Result |
|---|---|---|
| Result 2 (D2 = A_D(q) ŷ = q⁻¹B(q)u + c) | `narx.predict_fs_delayed` (lag-matrix implementation) vs the derived difference equation evaluated by direct summation; 200 random ARX models, n 1–5, m 1–2, with and without u_k (V1a) | max abs diff 3.6e-15 |
| Result 1 / static gain | constant input, 3000 steps, correct and D2 free runs both settle to (B(1)+c)/A(1) (V1b) | 2.6666666667 in all three |
| Result 3, example (b) | np.roots: P has max root modulus 0.8000, P_D 1.3805 (V1c); D2 simulation of the same model diverges while the correct free run decays (V1d) | as derived |
| Result 4 (exact expression) | R² of ŷ_k = y_{k−1} on a random record vs 2C/S − 1 − (e₀² − e_{N−1}²)/S (V1e) | equal to 1e-12 |
| Step: Σ e_{k−1}² = S + e₀² − e_{N−1}² | re-derived by index shift j = k − 1 | holds |

Limit case (by inspection): n = 1, a₁ = 0 (static ARX) gives P_D(z) = z², a pure one-sample delay of
the input path, consistent with Section 5.

**Status:** Results 1–4 verified (Result 2–3 for linear f to round-off; Result 1 for nonlinear f by
the substitution argument only, which was re-read; no numerical test of a nonlinear f).
