# Run record — run-20261108-22-oe-mc-verification

## Identification and provenance
- Run ID: run-20261108-22-oe-mc-verification
- Date / time: 2026-11-09 00:13 (final; an earlier execution at 2026-11-08 ~23:52 without E4/E6b was superseded and overwritten in this run folder)
- Operator: Abdulmuizz Abdulmalik
- Purpose: checks E1–E6b of the OE extension (plan `reports/2026-11-08-extension-plan.md`).
- Code: `simulation/python/verification/check_oe.py`, `sidrepro/oe.py`, at commit 1025d45 (clean).
- Command: `.venv\Scripts\python -m verification.check_oe` (output: `check_oe_output.txt` in the run folder).
- Implementation: Python 3.14.7; numpy 2.5.4, scipy 1.18.1, pandas 3.0.6; Windows 11 Pro 24H2.

## True system (E5, E6, E6b)
Own choice, `theory/mathematical-models/oe-arx-structures.md`: y⁰_k = 1.5 y⁰_{k−1} − 0.7 y⁰_{k−2} + 1.0 u_{k−1} + 0.5 u_{k−2}, y = y⁰ + e; θ₀ = [1.5, −0.7, 1.0, 0.5, 0]; poles modulus 0.837; y⁰ starts at 0.

## Input / noise
- u: white Gaussian, unit variance (PE of every order). Open loop. No pre-filter.
- e: white Gaussian, σ_e = 1, independent of u. Mean SNR var(y⁰)/σ_e² = 18.5 (E6).
- RNG: `numpy.random.default_rng(20261108)`; draw order: E5 input (1000), E5 start perturbation (5), then per realisation u (1000), e (1000), then E6b u, e (2·10⁶ each).
- E6: 200 realisations, N = 1000. E6b: one record, N = 2·10⁶.

## Estimators
ARX-LS, OE-u, OE-s exactly as in run 21 (model n = 2, no current input, intercept). E5: OE started from θ₀ + 0.05·N(0, 1) on noise-free data.

## Results (`check_oe_output.txt`, `mc_summary.csv` SHA-256 9652f39e…0741, `estimates_*.npy`, `mc_meta.json`)
| check | result | outcome |
|---|---|---|
| E1 ARX-LS = run 09 LinReg (positive=False lags) | 53 lags, max ΔR² 1.0e-14 | pass |
| E2 OE simulator = `narx.predict_fs` | max abs diff 1.0e-15 | pass |
| E3 Jacobian vs central differences | max rel diff 1.0e-10 (all columns, 4 configs × lags 2, 7, 20) | pass |
| E4 OE cost ≤ ARX cost (run 21) | 0 violations in 152 fits | pass |
| E5 noise-free recovery | max abs error 1.3e-17 (OE-u and OE-s) | pass |
| E6 ARX biased | f1 mean 1.023 (true 1.5), f2 −0.258 (−0.7), b2 0.972 (0.5); max |bias|/se 239 | pass |
| E6 OE-s unbiased within MC error | means 1.4994, −0.6996, 1.0006, 0.5018; max |bias|/se 1.40 | pass |
| E6b E[φ v] = σ²[−f1, −f2, 0, 0, 0] | sample [−1.4989, 0.7021, −0.0007, 0.0009, −0.0001] vs [−1.5, 0.7, 0, 0, 0] | pass |

OE-u and OE-s give identical estimates in E6 (the constraint never binds for this stable system).

## Interpretation and caveats
- Supports derivation D3/D4 (`theory/derivations/oe-vs-arx-criterion.md`) on one simulated system: with white output noise, ARX-LS is biased and OE is unbiased within Monte Carlo error at N = 1000. A simulation supports, it does not prove.
- MC standard errors assume independent realisations (true by construction). The E6b "approx se" in the output is an iid scale only (v is MA(2)).
