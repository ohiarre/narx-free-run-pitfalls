# Verification of `theory/derivations/oe-vs-arx-criterion.md`

Date: 2026-11-09. Method: **numerical spot checks** (no independent symbolic re-derivation, no
reviewer). Run record: `simulation/parameters/run-20261108-22-oe-mc-verification.md`;
code: `simulation/python/verification/check_oe.py`.

| Step | What was checked | Result |
|---|---|---|
| D1 ARX free-run = OE predictor | OE simulator (lfilter) vs `narx.predict_fs` (explicit loop with the ARX model) on the real data, 4 configs × lags 2, 7, 20 (E2) | max abs diff 1.0e-15 |
| D1 consequence | OE cost ≤ ARX cost after descent from the ARX start, 152 fits (E4) | 0 violations |
| D2 sensitivity recursion | analytic Jacobian vs central finite differences, all columns, 12 cases (E3); also reproduced by an independent MATLAB `filter` implementation (E7, run 23) | max rel diff 1.0e-10; MATLAB agreement to ~1e-12 |
| D3 key step E[φ v] = σ²[−f⁰_1..−f⁰_n, 0..0] | sample mean of φ_k v_k on a 2·10⁶-sample record of the test system (E6b) | [−1.4989, 0.7021, −0.0007, 0.0009, −0.0001] vs [−1.5, 0.7, 0, 0, 0] |
| D3 conclusion (ARX-LS biased) | 200-realisation Monte Carlo, N = 1000 (E6) | f1 1.023, f2 −0.258, b2 0.972 vs 1.5, −0.7, 0.5 |
| D4 conclusion (OE minimiser at θ₀) | same Monte Carlo; and noise-free recovery from a perturbed start (E5) | |bias|/se ≤ 1.40; error 1.3e-17 |

Limit-case check (by inspection): for F₀ = 1 (FIR true system), D3 gives E[φ v] = 0 and ARX = OE
consistent; the n = 0 output-lag block is empty, consistent with the formula.

**Status:** D1 and D2 verified to round-off. D3 and D4 supported numerically on one simulated system;
the general argument (stationarity, independence, persistence of excitation) is not independently
re-derived. Not a proof.
