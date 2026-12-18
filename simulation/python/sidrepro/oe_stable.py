"""OE model with a denominator that is stable by construction (journal phase J, experiment J4).

Derivation and proof: theory/derivations/stable-reflection-parametrisation.md.

The OE predictor is that of sidrepro.oe (common denominator, intercept, free run from measured
initial conditions):
    yhat_k = sum_j f_j yhat_{k-j} + phi_u,k^T b + c.
Its characteristic polynomial F*(z) = z^n - f_1 z^{n-1} - ... - f_n is
    F*(z) = r^n P(z / r),   r = RHO_MAX < 1,
where P is generated from n reflection coefficients kappa_i = KAPPA_MAX tanh(eta_i) in (-1, 1)
by the step-up recursion
    P_0 = 1,   P_i(z) = z P_{i-1}(z) + kappa_i z^{i-1} P_{i-1}(1/z).
Every root of P lies strictly inside the unit disc, so every pole of the model lies strictly
inside the disc of radius r, for every finite eta; conversely every monic polynomial with all
roots in |z| < r is reached (step-down recursion, used for initialisation). The margin 1 - r keeps
the property under floating-point rounding, which a bound on kappa alone does not do for n near 20
(checked 2026-12-03 with an exact rational Schur-Cohn test; see the derivation's verification note).
The search is the Levenberg-Marquardt of sidrepro.oe on vartheta = [eta, b, c]; no step is
ever rejected for stability, because none can leave the stable set.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import lfilter, lfiltic

from . import oe

RHO_MAX = 0.995       # all poles in |z| < RHO_MAX (slowest time constant about 200 days)
KAPPA_MAX = 1 - 1e-6  # kappa = KAPPA_MAX * tanh(eta), so |kappa| < 1 also when tanh rounds to 1
KAPPA_CLIP = 0.99      # projection of an unstable/boundary ARX start into the open disc
RESTART_KAPPA = 0.95   # random restarts: kappa_i ~ U(-RESTART_KAPPA, RESTART_KAPPA)


def step_up(kappa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monic coefficients p (descending powers, p[0] = 1) and dp/dkappa, shape (n+1, n)."""
    n = len(kappa)
    p = np.array([1.0])
    dp = np.zeros((1, n))
    for i in range(n):
        ps = np.concatenate([p, [0.0]])           # z P_{i-1}
        pr = np.concatenate([[0.0], p[::-1]])     # z^{i-1} P_{i-1}(1/z), as a degree-i vector
        dps = np.vstack([dp, np.zeros((1, n))])
        dpr = np.vstack([np.zeros((1, n)), dp[::-1]])
        p_new = ps + kappa[i] * pr
        dp_new = dps + kappa[i] * dpr
        dp_new[:, i] += pr
        p, dp = p_new, dp_new
    return p, dp


def step_down(p: np.ndarray) -> np.ndarray:
    """Reflection coefficients of a monic polynomial p (descending powers). |kappa| may be >= 1
    if p is not strictly stable; the recursion stops (returns what it has, padded with the
    offending value) when a coefficient reaches |kappa| = 1."""
    p = np.asarray(p, float)
    n = len(p) - 1
    kappa = np.zeros(n)
    for i in range(n, 0, -1):
        k = p[-1]
        kappa[i - 1] = k
        if abs(k) >= 1:
            return kappa
        q = (p - k * p[::-1]) / (1 - k * k)   # = z P_{i-1}; last entry is 0
        p = q[:-1]
    return kappa


def schur_stable_exact(f: np.ndarray) -> bool:
    """Exact (rational-arithmetic) Schur-Cohn test of the floating-point denominator that is
    actually simulated: True iff every root of z^n - f_1 z^{n-1} - ... - f_n has modulus < 1."""
    p = [Fraction(1)] + [Fraction(-float(x)) for x in f]
    while len(p) > 1:
        k = p[-1]
        if abs(k) >= 1:
            return False
        p = [(a - k * b) / (1 - k * k) for a, b in zip(p, p[::-1])][:-1]
    return True


def eta_to_f(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """f (the OE denominator parameters) and df/deta, shape (n, n)."""
    t = np.tanh(eta)
    p, dp = step_up(KAPPA_MAX * t)
    scale = RHO_MAX ** np.arange(1, len(eta) + 1)
    return -p[1:] * scale, -dp[1:] * scale[:, None] * (KAPPA_MAX * (1 - t ** 2))[None, :]


def f_to_eta(f: np.ndarray, clip: float = KAPPA_CLIP) -> np.ndarray:
    """Inverse map; a denominator with a pole outside |z| < RHO_MAX is projected by clipping its
    reflection coefficients to [-clip, clip]."""
    f = np.asarray(f, float)
    p = np.concatenate([[1.0], -f / RHO_MAX ** np.arange(1, len(f) + 1)])
    kappa = step_down(p)
    return np.arctanh(np.clip(kappa, -clip, clip) / KAPPA_MAX)


def theta_of(vt: np.ndarray, n: int) -> np.ndarray:
    f, _ = eta_to_f(vt[:n])
    return np.concatenate([f, vt[n:]])


def ls_numerator(f: np.ndarray, u: np.ndarray, y: np.ndarray, n: int, current_input: bool,
                 Phi_u: np.ndarray | None = None) -> np.ndarray:
    """For a fixed denominator, the OE criterion is quadratic in (b, c): solve it exactly."""
    if Phi_u is None:
        Phi_u = oe._input_part(u, n, current_input)
    a = np.concatenate([[1.0], -f])
    X = lfilter([1.0], a, np.column_stack([Phi_u, np.ones(len(Phi_u))]), axis=0)
    zi = lfiltic([1.0], a, y=np.asarray(y[:n], float)[::-1])
    free, _ = lfilter([1.0], a, np.zeros(len(Phi_u)), zi=zi)
    bc, *_ = np.linalg.lstsq(X, y[n:] - free, rcond=None)
    return bc


@dataclass
class StableFit:
    theta: np.ndarray
    vartheta: np.ndarray
    cost0: float
    cost: float
    iterations: int
    status: int
    rho: float
    max_abs_kappa: float
    fp_rejections: int     # trial points rejected because their float coefficients failed the exact test


def lm_oe_stable(u, y, n, current_input, vt0, maxit: int = oe.LM_MAXIT) -> StableFit:
    """Levenberg-Marquardt of sidrepro.oe.lm_oe, in the reflection parametrisation."""
    u = np.asarray(u, float).reshape(len(y), -1)
    y = np.asarray(y, float)
    Phi_u = oe._input_part(u, n, current_input)
    vt = np.array(vt0, float)

    def resid(v):
        return y[n:] - oe.simulate(theta_of(v, n), u, y, n, current_input, Phi_u)[n:]

    r = resid(vt)
    cost0 = cost = 0.5 * float(r @ r)
    lam, status, it, J, fp_rej = oe.LM_LAMBDA0, 0, 0, None, 0
    while it < maxit:
        it += 1
        if J is None:
            f, dfde = eta_to_f(vt[:n])
            th = np.concatenate([f, vt[n:]])
            Jt = -oe.sensitivity(th, oe.simulate(th, u, y, n, current_input, Phi_u), Phi_u, n)
            J = np.column_stack([Jt[:, :n] @ dfde, Jt[:, n:]])
            d = np.maximum(np.einsum("ij,ij->j", J, J), 1e-12)
        A = np.vstack([J, np.diag(np.sqrt(lam * d))])
        step, *_ = np.linalg.lstsq(A, np.concatenate([-r, np.zeros(len(d))]), rcond=None)
        cand = vt + step
        if schur_stable_exact(theta_of(cand, n)[:n]):
            rc = resid(cand)
            cc = 0.5 * float(rc @ rc) if np.all(np.isfinite(rc)) else np.inf
        else:
            fp_rej += 1
            cc = np.inf
        if cc < cost:
            rel = (cost - cc) / cost
            vt, r, cost, J = cand, rc, cc, None
            lam = max(lam / oe.LM_DOWN, 1e-20)
            if rel < oe.LM_FTOL:
                status = 1
                break
        else:
            lam *= oe.LM_UP
            if lam > oe.LM_LAMBDA_MAX:
                status = 2
                break
    th = theta_of(vt, n)
    return StableFit(th, vt, cost0, cost, it, status, oe.spectral_radius(th, n),
                     float(np.max(np.abs(KAPPA_MAX * np.tanh(vt[:n])))), fp_rej)


def starts(u, y, n, current_input, n_restarts: int, seed: int) -> list[np.ndarray]:
    """Restart 0: the least-squares ARX estimate projected into the stable set (exact if it is
    already stable with |kappa| <= KAPPA_CLIP). Restarts 1..R-1: kappa ~ U(-0.95, 0.95), with
    (b, c) solved exactly for that denominator."""
    u = np.asarray(u, float).reshape(len(y), -1)
    Phi_u = oe._input_part(u, n, current_input)
    th = oe.arx_ls(u, y, n, current_input)
    eta0 = f_to_eta(th[:n])
    f0, _ = eta_to_f(eta0)
    same = np.allclose(f0, th[:n], atol=1e-12)
    out = [np.concatenate([eta0, th[n:] if same else ls_numerator(f0, u, y, n, current_input, Phi_u)])]
    rng = np.random.default_rng(seed)
    for _ in range(n_restarts - 1):
        eta = np.arctanh(rng.uniform(-RESTART_KAPPA, RESTART_KAPPA, n) / KAPPA_MAX)
        f, _ = eta_to_f(eta)
        out.append(np.concatenate([eta, ls_numerator(f, u, y, n, current_input, Phi_u)]))
    return out
