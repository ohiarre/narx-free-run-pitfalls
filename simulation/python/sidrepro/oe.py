"""Output-error (OE) model fitted by prediction-error minimisation of the free-run error.

Optional extension (reports/2026-11-08-extension-plan.md; derivation in
theory/derivations/oe-vs-arx-criterion.md). Our own code.

Model (common denominator F = A, the same predictor family as the free-run of the
paper's ARX model with intercept):

    yhat_k = sum_j f_j yhat_{k-j} + sum_i sum_j b_ij u_{i,k-j} [+ sum_i b_i0 u_{i,k}] + c,
    yhat_{0..n-1} = y_{0..n-1}   (initial conditions, as in narx.predict_fs).

The parameter vector theta = [f_1..f_n, b_11..b_1n, ..., b_m1..b_mn, (b_10..b_m0), c] has the
column order of narx.lag_matrix plus the intercept last, so an sklearn LinearRegression fitted
on narx.lag_matrix gives theta = [coef_, intercept_] directly.

Criterion: V(theta) = sum_{k=n}^{N-1} (y_k - yhat_k(theta))^2 on the data passed in (the
training block). Gradient: psi_k = d yhat_k / d theta obeys
    psi_k = phi_k(yhat) + sum_j f_j psi_{k-j},   psi_k = 0 for k < n,
i.e. the regressor built from simulated outputs, filtered by 1/F(q).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter, lfiltic

from . import narx

BIG = 1e6  # residual used when a trial parameter makes the simulation non-finite


def n_params(n: int, m: int, current_input: bool) -> int:
    return n * (1 + m) + (m if current_input else 0) + 1


def _input_part(u: np.ndarray, n: int, current_input: bool) -> np.ndarray:
    """Columns of the lag matrix that do not depend on y: shape (N-n, n*m [+m])."""
    Phi, _ = narx.lag_matrix(u, np.zeros(len(u)), n, current_input)
    return Phi[:, n:]


def simulate(theta: np.ndarray, u: np.ndarray, y0: np.ndarray, n: int, current_input: bool,
             Phi_u: np.ndarray | None = None) -> np.ndarray:
    """Free-run of the OE model over len(u) samples; yhat[:n] = y0[:n]."""
    u = np.asarray(u, float).reshape(len(u), -1)
    if Phi_u is None:
        Phi_u = _input_part(u, n, current_input)
    f, b, c = theta[:n], theta[n:-1], theta[-1]
    a = np.concatenate([[1.0], -f])
    v = Phi_u @ b + c
    zi = lfiltic([1.0], a, y=np.asarray(y0[:n], float)[::-1])
    yhat = np.empty(len(u))
    yhat[:n] = y0[:n]
    with np.errstate(all="ignore"):
        yhat[n:], _ = lfilter([1.0], a, v, zi=zi)
    return yhat


def sensitivity(theta: np.ndarray, yhat: np.ndarray, Phi_u: np.ndarray, n: int) -> np.ndarray:
    """d yhat_k / d theta for k = n..N-1, shape (N-n, p)."""
    N = len(yhat)
    Y = np.column_stack([yhat[n - j:N - j] for j in range(1, n + 1)])
    Phi = np.column_stack([Y, Phi_u, np.ones(N - n)])
    a = np.concatenate([[1.0], -theta[:n]])
    with np.errstate(all="ignore"):
        return lfilter([1.0], a, Phi, axis=0)


def spectral_radius(theta: np.ndarray, n: int) -> float:
    """Largest pole modulus of 1/F(q): roots of z^n - f_1 z^{n-1} - ... - f_n."""
    return float(np.max(np.abs(np.roots(np.concatenate([[1.0], -theta[:n]])))))


def arx_ls(u: np.ndarray, y: np.ndarray, n: int, current_input: bool) -> np.ndarray:
    """Least-squares ARX estimate with intercept on the one-step error (= LinearRegression)."""
    Phi, target = narx.lag_matrix(u, y, n, current_input)
    X = np.column_stack([Phi, np.ones(len(target))])
    theta, *_ = np.linalg.lstsq(X, target, rcond=None)
    return theta


@dataclass
class OEFit:
    theta: np.ndarray
    theta0: np.ndarray
    cost0: float          # 0.5 * sum of squared simulation errors at theta0
    cost: float           # same at theta
    nfev: int
    njev: int
    status: int
    message: str
    rho0: float           # spectral radius of F at theta0
    rho: float            # spectral radius of F at theta


LM_LAMBDA0, LM_UP, LM_DOWN, LM_LAMBDA_MAX = 1e-3, 10.0, 10.0, 1e16
LM_FTOL, LM_MAXIT = 1e-12, 1000


def lm_oe(u: np.ndarray, y: np.ndarray, n: int, current_input: bool, stable: bool,
          theta0: np.ndarray | None = None) -> OEFit:
    """Own Levenberg-Marquardt on the free-run error (plan amendment A1).

    stable=False: OE-u, a step is accepted if it lowers the cost.
    stable=True:  OE-s, a step is accepted only if it also keeps max|pole of 1/F| < 1.
    status: 1 = relative cost decrease < LM_FTOL, 2 = lambda > LM_LAMBDA_MAX, 0 = LM_MAXIT reached.
    """
    u = np.asarray(u, float).reshape(len(y), -1)
    y = np.asarray(y, float)
    Phi_u = _input_part(u, n, current_input)
    if theta0 is None:
        theta0 = arx_ls(u, y, n, current_input)
    theta = np.array(theta0, float)

    def resid(th):
        return y[n:] - simulate(th, u, y, n, current_input, Phi_u)[n:]

    r = resid(theta)
    cost0 = cost = 0.5 * float(r @ r)
    if stable and spectral_radius(theta, n) >= 1:
        raise ValueError("OE-s needs a stable initial point")
    lam, nfev, njev, status, it = LM_LAMBDA0, 1, 0, 0, 0
    J = None
    while it < LM_MAXIT:
        it += 1
        if J is None:
            J = -sensitivity(theta, simulate(theta, u, y, n, current_input, Phi_u), Phi_u, n)
            njev += 1
            d = np.maximum(np.einsum("ij,ij->j", J, J), 1e-12)
        A = np.vstack([J, np.diag(np.sqrt(lam * d))])
        step, *_ = np.linalg.lstsq(A, np.concatenate([-r, np.zeros(len(d))]), rcond=None)
        cand = theta + step
        ok = not stable or spectral_radius(cand, n) < 1
        if ok:
            rc = resid(cand)
            nfev += 1
            cc = 0.5 * float(rc @ rc) if np.all(np.isfinite(rc)) else np.inf
            ok = cc < cost
        if ok:
            rel = (cost - cc) / cost
            theta, r, cost, J = cand, rc, cc, None
            lam = max(lam / LM_DOWN, 1e-20)
            if rel < LM_FTOL:
                status = 1
                break
        else:
            lam *= LM_UP
            if lam > LM_LAMBDA_MAX:
                status = 2
                break
    msg = {0: "max iterations", 1: "relative cost decrease < ftol", 2: "lambda > lambda_max"}[status]
    return OEFit(theta, np.array(theta0, float), cost0, cost, nfev, njev, status, f"{msg} ({it} it)",
                 spectral_radius(np.asarray(theta0, float), n), spectral_radius(theta, n))


def fit_oe(u: np.ndarray, y: np.ndarray, n: int, current_input: bool,
           theta0: np.ndarray | None = None, tol: float = 1e-12, max_nfev: int | None = None) -> OEFit:
    """scipy Levenberg-Marquardt (MINPACK) on the free-run error; cross-check E7b of OE-u."""
    u = np.asarray(u, float).reshape(len(y), -1)
    y = np.asarray(y, float)
    Phi_u = _input_part(u, n, current_input)
    if theta0 is None:
        theta0 = arx_ls(u, y, n, current_input)
    p = len(theta0)

    def resid(th):
        r = y[n:] - simulate(th, u, y, n, current_input, Phi_u)[n:]
        return r if np.all(np.isfinite(r)) else np.full(len(r), BIG)

    def jac(th):
        yh = simulate(th, u, y, n, current_input, Phi_u)
        J = -sensitivity(th, yh, Phi_u, n)
        return J if np.all(np.isfinite(J)) else np.zeros_like(J)

    r0 = resid(theta0)
    sol = least_squares(resid, theta0, jac=jac, method="lm", xtol=tol, ftol=tol, gtol=tol,
                        max_nfev=max_nfev or 100 * (p + 1))
    return OEFit(sol.x, np.array(theta0, float), 0.5 * float(r0 @ r0), float(sol.cost), int(sol.nfev),
                 int(sol.njev or 0), int(sol.status), str(sol.message),
                 spectral_radius(theta0, n), spectral_radius(sol.x, n))


class LinearPredictor:
    """Wraps theta so that narx.predict_fs / predict_osa can evaluate it (check E2)."""

    def __init__(self, theta: np.ndarray):
        self.coef_, self.intercept_ = np.asarray(theta[:-1]), float(theta[-1])

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_
