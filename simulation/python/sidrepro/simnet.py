"""Nonlinear NARX models trained on one-step or truncated-horizon simulation error (phase J, J3).

Derivation of the loss and its gradient: theory/derivations/truncated-simulation-gradient.md.

Model class: yhat_k = g(phi_k; w) with phi_k the regressor of sidrepro.narx.lag_matrix
(lags 1..n of y and of every input, optionally the current input), on the [0, 1] scale.
    MLP:  g = w2^T tanh(W1 phi + b1) + b2                      (one hidden layer, H units)
    POLY: g = c + g1^T phi + sum_{i<=j} M_ij phi_i phi_j        (degree-2 NARX, PolyReg's set)

Loss over a set of windows {(s_w, T)} of the training block:
    L(w) = 1/(W T) sum_w sum_{t=0}^{T-1} (y_{s_w+t} - yhat_{s_w+t})^2 + alpha ||w_nb||^2,
where inside each window the output part of phi is the window's own simulated output, started
from the measured y_{s_w-n}, ..., y_{s_w-1}; w_nb are the weights except biases/intercept.
T = 1 with a window at every sample is the one-step (OSA) criterion; T = 30 is the truncated
simulation (SIM) criterion. The gradient is exact (back-propagation through time).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import narx

SIM_T, SIM_STRIDE = 30, 10
BIG = 1e10


# ---------------------------------------------------------------------------- model maps
class MLP:
    def __init__(self, d: int, H: int, rng: np.random.Generator):
        lim1, lim2 = np.sqrt(6 / (d + H)), np.sqrt(6 / (H + 1))
        self.d, self.H = d, H
        self.w = np.concatenate([rng.uniform(-lim1, lim1, H * d), np.zeros(H),
                                 rng.uniform(-lim2, lim2, H), [0.0]])

    def unpack(self, w):
        d, H = self.d, self.H
        W1 = w[:H * d].reshape(H, d)
        b1 = w[H * d:H * d + H]
        w2 = w[H * d + H:H * d + 2 * H]
        return W1, b1, w2, w[-1]

    def penalty_mask(self):
        m = np.ones_like(self.w)
        m[self.H * self.d:self.H * self.d + self.H] = 0
        m[-1] = 0
        return m

    def forward(self, w, X):
        W1, b1, w2, b2 = self.unpack(w)
        h = np.tanh(X @ W1.T + b1)
        return h @ w2 + b2, (X, h)

    def backward(self, w, cache, gout):
        """gout: dL/dout, shape (B,). Returns (dL/dw, dL/dX)."""
        W1, b1, w2, b2 = self.unpack(w)
        X, h = cache
        gh = np.outer(gout, w2) * (1 - h ** 2)
        gw = np.concatenate([(gh.T @ X).ravel(), gh.sum(0), h.T @ gout, [gout.sum()]])
        return gw, gh @ W1

    def predict(self, X, w=None):
        return self.forward(self.w if w is None else w, np.atleast_2d(X))[0]


class Poly2:
    def __init__(self, d: int):
        self.d = d
        self.iu = np.triu_indices(d)
        self.w = np.zeros(1 + d + len(self.iu[0]))

    def unpack(self, w):
        d = self.d
        M = np.zeros((d, d))
        M[self.iu] = w[1 + d:]
        return w[0], w[1:1 + d], M

    def penalty_mask(self):
        m = np.ones_like(self.w)
        m[0] = 0
        return m

    def features(self, X):
        return np.column_stack([np.ones(len(X)), X, (X[:, :, None] * X[:, None, :])[:, self.iu[0], self.iu[1]]])

    def forward(self, w, X):
        c, g, M = self.unpack(w)
        return c + X @ g + np.einsum("bi,ij,bj->b", X, M, X), X

    def backward(self, w, X, gout):
        c, g, M = self.unpack(w)
        quad = (X[:, :, None] * X[:, None, :])[:, self.iu[0], self.iu[1]]
        gw = np.concatenate([[gout.sum()], X.T @ gout, quad.T @ gout])
        return gw, gout[:, None] * (g[None, :] + X @ (M + M.T))

    def predict(self, X, w=None):
        return self.forward(self.w if w is None else w, np.atleast_2d(X))[0]


class Fitted:
    """Adapter so narx.predict_fs can run a fitted map."""

    def __init__(self, net):
        self.net = net

    def predict(self, X):
        return self.net.predict(X)


# ---------------------------------------------------------------------------- windows and loss
def windows(N: int, n: int, T: int, stride: int) -> np.ndarray:
    """Start indices s with n <= s and s + T <= N."""
    return np.arange(n, N - T + 1, stride)


def sim_loss(net, w, u, y, n, current_input, starts, T, alpha, mask):
    """Loss and exact gradient (see module docstring). u, y: the training block."""
    N = len(y)
    Phi_u, _ = narx.lag_matrix(u, np.zeros(N), n, current_input)
    Phi_u = Phi_u[:, n:]                         # row k - n is the input part of phi_k
    W = len(starts)
    hist = np.stack([y[s - n:s][::-1] for s in starts])   # (W, n): y_{s-1}, ..., y_{s-n}
    yh = np.empty((W, T))
    caches, Xs = [], []
    for t in range(T):
        X = np.column_stack([hist, Phi_u[starts + t - n]])
        out, cache = net.forward(w, X)
        if not np.all(np.isfinite(out)) or np.max(np.abs(out)) > 1e6:
            return BIG, np.zeros_like(w), True
        yh[:, t] = out
        caches.append(cache)
        hist = np.column_stack([out, hist[:, :-1]])
    target = np.stack([y[s:s + T] for s in starts])
    err = yh - target
    L = float(np.mean(err ** 2)) + alpha * float(np.sum((w * mask) ** 2))
    g_y = 2 * err / (W * T)                       # direct dL/dyhat
    gw = 2 * alpha * w * mask
    for t in range(T - 1, -1, -1):
        gwt, gX = net.backward(w, caches[t], g_y[:, t])
        gw += gwt
        for j in range(1, n + 1):                 # column j-1 of X is yhat_{t-j}
            if t - j >= 0:
                g_y[:, t - j] += gX[:, j - 1]
    return L, gw, False


def train(net, u, y, n, current_input, T, alpha, w0=None, maxiter=2000, stride=None):
    """L-BFGS on the loss; returns (w, info)."""
    starts = windows(len(y), n, T, 1 if T == 1 else (stride or SIM_STRIDE))
    mask = net.penalty_mask()
    w0 = net.w.copy() if w0 is None else np.array(w0, float)
    state = {"blowups": 0}

    def fun(w):
        L, g, blew = sim_loss(net, w, u, y, n, current_input, starts, T, alpha, mask)
        state["blowups"] += blew
        return L, g

    L0 = fun(w0)[0]
    res = minimize(fun, w0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": 2 * maxiter, "ftol": 1e-12, "gtol": 1e-8})
    net.w = res.x
    return res.x, {"loss0": L0, "loss": float(res.fun), "nit": int(res.nit), "status": int(res.status),
                   "message": str(res.message), "blowups": state["blowups"], "windows": len(starts)}


def poly_ridge_osa(net: Poly2, u, y, n, current_input, alpha):
    """Closed-form minimiser of the T = 1 loss for the polynomial map (ridge, intercept free)."""
    Phi, target = narx.lag_matrix(u, y, n, current_input)
    F = net.features(Phi)
    N = len(target)
    if F.shape[1] <= N:   # primal: (F^T F / N + alpha D) w = F^T y / N, D = diag(penalty mask)
        D = np.diag(net.penalty_mask()) * alpha
        w = np.linalg.solve(F.T @ F / N + D, F.T @ target / N)
    else:                 # dual of the same problem: centre to remove the free intercept
        G = F[:, 1:]
        gm, ym = G.mean(0), target.mean()
        Gc = G - gm
        a = np.linalg.solve(Gc @ Gc.T + N * alpha * np.eye(N), target - ym)
        v = Gc.T @ a
        w = np.concatenate([[ym - gm @ v], v])
    net.w = w
    return w
