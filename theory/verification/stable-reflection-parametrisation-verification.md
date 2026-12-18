# Verification of `theory/derivations/stable-reflection-parametrisation.md`

Date: 2026-12-03. Method: **exact rational arithmetic** for the theorems, **finite differences** for
the derivative, and floating-point root computation; every proof step re-read. No independent
reviewer. Code: `simulation/python/verification/check_journal.py` (section V2), output in
`check_journal_output.txt`; exploratory checks of the same kind were run on 2026-12-03 while the code
was written (recorded below because they changed the design).

| Step | What was checked | Result |
|---|---|---|
| Theorems 1 and 2 | exact (Fraction) step-up from 300 random κ in (−0.999, 0.999), n ≤ 11, then exact step-down: every recovered |κ| < 1 (V2a) | pass |
| Theorem 2 inverse (float) | `step_down(step_up(κ))` for |κ| ≤ 0.9, n ≤ 20, 500 draws (V2b) | max err 4.2e-10 |
| Section 4 radius bound | np.roots of the scaled polynomial, moderate κ (V2c) | max |pole| 0.995000 < r |
| Section 6 derivative | analytic df/dη vs central differences, 200 draws, n ≤ 20 (V2e) | max rel err 1.4e-9 |
| Search: restart 0, monotone cost, poles < r | simulated first-order system (V2f, V2g) | restart 0 equals ARX exactly; cost never increases; ρ = 0.800 |
| Section 5 (floating point) | saturated η (|η| ~ 30), n 10–20: float coefficients that fail the exact Schur–Cohn test (V2d) | 300/300 with r = 1, 194/300 with r = 0.995 |

**Finding that changed the design (2026-12-03, before any scored run).** With only κ = tanh η
(r = 1), the stored floating-point coefficients of degree-20 polynomials with many |κ| near 1 had
roots outside the unit disc: with η ~ N(0, 2) (κ_max = 1 − 10⁻⁶), np.roots reported a modulus ≥ 1
in 811 of 2000 draws, and of the first ten such draws eight also failed the exact rational
Schur–Cohn test of the stored coefficients (so the instability is real, not a root-finder artefact). Scaling
by r = 0.995 reduces but does not remove this at full saturation (V2d). The implementation therefore
also rejects any trial point whose stored coefficients fail the exact test; every fit records how
many points were rejected (`fp_rejections`) and whether its final coefficients pass the exact test.

**Status:** Theorems 1–2 and the radius result verified in exact arithmetic on random instances and
by re-reading the Rouché arguments; derivative verified to round-off. The floating-point guarantee
rests on the exact test applied to every accepted point, not on the parametrisation alone.
