# ARX vs OE: same model set, different criterion — bias of ARX under output noise, OE gradient

Own derivation for the extension. Definitions: `theory/mathematical-models/oe-arx-structures.md`.
Verification: `theory/verification/oe-vs-arx-criterion-verification.md`. No textbook was inspected for
this note; it is not cited as a published result.

## D1. The ARX free-run is the OE predictor
For k ≥ n the free-run of the ARX model evaluates φ_k with outputs replaced by earlier simulated
values: ŷ_k = Σ_j f_j ŷ_{k−j} + Σ_i Σ_j b_{ij} u_{i,k−j} [+ Σ_i b_{i0} u_{i,k}] + c, with ŷ_k = y_k for k < n.
This is the definition of the OE predictor in the model note, with the same θ. ∎
Consequence: θ̂_ARX is a feasible point of the OE problem, so a descent method started at θ̂_ARX
ends with V_OE(θ̂_OE) ≤ V_OE(θ̂_ARX) (check E4).

## D2. Gradient of the OE criterion (sensitivity recursion)
Let ψ_k = ∂ŷ_k/∂θ (p-vector). For k < n, ŷ_k = y_k does not depend on θ: ψ_k = 0. For k ≥ n,
differentiate ŷ_k = φ_k(ŷ)ᵀθ, where only the first n entries of φ_k(ŷ) depend on θ:
  ψ_k = φ_k(ŷ) + Σ_{j=1}^{n} f_j ψ_{k−j}.
This is φ_k(ŷ) filtered by 1/F(q) with zero initial state. With r_k = y_k − ŷ_k, the Jacobian of the
residual vector is J = −[ψ_n … ψ_{N−1}]ᵀ, and the Gauss–Newton / Levenberg–Marquardt step uses J.
(Implemented in `sidrepro/oe.py:sensitivity` with `scipy.signal.lfilter`, and in MATLAB with `filter`.)

## D3. ARX least squares is biased when the noise is output noise
Assume the data come from the OE class: y_k = y⁰_k + e_k, F₀(q) y⁰_k = B₀(q) u_k + c₀, e white with
variance σ², independent of u. Multiply y = y⁰ + e by F₀:
  F₀(q) y_k = B₀(q) u_k + c₀ + v_k,  v_k = F₀(q) e_k = e_k − Σ_j f⁰_j e_{k−j}.
So the true θ₀ satisfies the ARX equation with equation error v_k = y_k − φ_k(y)ᵀθ₀, which is a moving
average of e, not white. The LS estimate satisfies θ̂_ARX − θ₀ = R_N⁻¹ (1/N) Σ φ_k v_k with
R_N = (1/N) Σ φ_k φ_kᵀ. Compute E[φ_k v_k] entry by entry (stationarity, ignoring the start-up):
- output lag j (1 ≤ j ≤ n): y_{k−j} = y⁰_{k−j} + e_{k−j}. y⁰ is a function of u only, so it is
  independent of e and E[y⁰_{k−j} v_k] = 0. E[e_{k−j} v_k] = E[e_{k−j}(e_k − Σ_l f⁰_l e_{k−l})] = −f⁰_j σ²,
  because only the term l = j has the same time index.
- input lags and u_k: independent of e, so the expectation is 0.
- constant 1: E[v_k] = 0.
Hence E[φ_k v_k] = σ² [−f⁰_1, …, −f⁰_n, 0, …, 0]ᵀ ≠ 0 whenever F₀ ≠ 1. If R_N → R (positive
definite, which holds for persistently exciting u and σ² > 0), the LS limit is θ* = θ₀ + R⁻¹ E[φ v] ≠ θ₀
in general: ARX is not consistent for this system. (Only the R⁻¹-weighted combination is fixed; the
bias of an individual parameter, e.g. of b_1, can be small, as E6 shows.)

## D4. OE minimises the simulation error at the true parameter (in the limit)
Under the same assumptions and stationarity, ŷ_k(θ) is a function of u only (the effect of the
measured initial conditions decays when F is stable). Then
  E[(y_k − ŷ_k(θ))²] = E[(y⁰_k − ŷ_k(θ))²] + σ²   (cross term zero by independence),
which is ≥ σ², with equality at θ = θ₀. The true parameter is a global minimiser of the asymptotic OE
criterion; it is the unique one if u is persistently exciting of sufficient order and F₀, B₀ have no
common factor. Statement about the global minimiser only: an iterative search can stop at a local
minimum (checked for the real data by E8).

## Conditions and what this does *not* say
- D3/D4 assume the data come from the OE class. For the Volve data the true system is unknown,
  possibly nonlinear and not stationary; nothing here proves that OE is better on those data. The
  extension measures it.
- D4 also needs F stable for the stationarity argument. The finite-sample OE criterion has no such
  restriction, and on a finite training record an unstable F can give a lower training cost. This is
  the behaviour that motivated variant OE-s (amendment A1).
