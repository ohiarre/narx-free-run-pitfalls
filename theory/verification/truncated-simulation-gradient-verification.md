# Verification of `theory/derivations/truncated-simulation-gradient.md`

Date: 2026-12-03. Method: **finite differences** and **special-case identities** computed by
independent code paths. No independent reviewer. Code: `simulation/python/verification/check_journal.py`
(section V3), output in `check_journal_output.txt`.

| Step | What was checked | Result |
|---|---|---|
| Section 2 gradient (BPTT) | analytic gradient vs central differences on every parameter, MLP (H = 5) and degree-2 polynomial, T = 1 and T = 30, with and without u_k (V3a) | max rel err 2.3e-10 |
| Special case T = 1 | loss vs mean squared one-step error from `narx.lag_matrix` and the map's own predict (V3b) | equal to 1e-15 |
| Special case: linear map, one window of length N − n | loss vs mean squared free-run error of `sidrepro.oe.simulate` (V3c) | equal to 1e-14 |
| Section 4 dual ridge | dual solution vs primal normal equations with p > N (V3d) | max diff 1.6e-13 |
| Section 3 map derivatives | covered by V3a (the input-gradient enters through the recursion) | pass |

**Status:** verified to round-off on random instances.
