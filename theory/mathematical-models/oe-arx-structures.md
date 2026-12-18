# ARX and OE structures of the extension, and the simulated test system

Our own definitions (extension, `reports/2026-11-08-extension-plan.md`). Notation follows
`paper/manuscript/main.tex` Eq. (1) and `simulation/python/sidrepro/narx.py`.

## Signals and orders
- Scalar output y_k (scaled liquid rate), m inputs u_{i,k} (scaled), k = 0, …, N−1.
- One lag order n = n_a = n_b ∈ {2, …, 20}; delay n_k = 1; with the current-input option the m terms
  b_{i0} u_{i,k} (n_k = 0) are added. An intercept c is always included (as in the paper's
  `LinearRegression`).
- q⁻¹ is the backward shift. F(q) = 1 − f_1 q⁻¹ − … − f_n q⁻ⁿ (common to all inputs),
  B_i(q) = [b_{i0}] + b_{i1} q⁻¹ + … + b_{in} q⁻ⁿ.
- Parameter vector θ = [f_1..f_n | b_{11}..b_{1n} | … | b_{m1}..b_{mn} | (b_{10}..b_{m0}) | c],
  dimension p = n(1+m) + m·[u_k] + 1.

## ARX (the paper's linear baseline)
F(q) y_k = Σ_i B_i(q) u_{i,k} + c + v_k, with v_k an equation error. Regressor with *measured*
outputs: φ_k(y) = [y_{k−1}..y_{k−n} | u-lags | (u_k) | 1], one-step predictor ŷ_{k|k−1} = φ_k(y)ᵀθ.
Estimate: θ̂_ARX = argmin Σ_{k=n}^{N_t−1} (y_k − φ_k(y)ᵀθ)² (linear least squares).

## OE (the extension)
y_k = Σ_i B_i(q)/F(q) u_{i,k} + c/F(1) + e_k. Predictor = free-run simulation
ŷ_k(θ) = φ_k(ŷ)ᵀθ for k ≥ n, with ŷ_k = y_k for k < n (the paper's initial conditions).
Estimate: θ̂_OE = argmin Σ_{k=n}^{N_t−1} (y_k − ŷ_k(θ))² (nonlinear least squares).

**The free-run of an ARX model with parameter θ is the OE predictor with the same θ.** ARX and OE
here are therefore one model set with two criteria; only the estimate differs. (Restriction: a common
denominator F for all inputs, unlike an OE model with one F_i per input. Chosen so that the comparison
isolates the criterion.)

## Simulated test system (checks E5, E6, E6b)
Own choice, not from a source: m = 1, n = 2, no current input,
y⁰_k = 1.5 y⁰_{k−1} − 0.7 y⁰_{k−2} + 1.0 u_{k−1} + 0.5 u_{k−2},  y_k = y⁰_k + e_k,
θ₀ = [1.5, −0.7, 1.0, 0.5, 0]. Poles: roots of z² − 1.5z + 0.7, modulus √0.7 ≈ 0.837 (stable);
zero at −0.5. u white Gaussian, unit variance (persistently exciting of every order); e white
Gaussian, σ_e = 1, independent of u. N = 1000 per realisation, 200 realisations, seed 20261108
(`simulation/python/verification/check_oe.py`).
