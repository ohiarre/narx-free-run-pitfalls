"""Regression matrix and simulation modes of the paper (Eqs. 1-3, Section 3.6).

With lag order n (n_u = n_y = n, as in the paper's lag grid search) the regressor
at time k is

    phi_k = [y_{k-1} ... y_{k-n} | u1_{k-1} ... u1_{k-n} | ... | um_{k-1} ... um_{k-n}]   (Eq. 1-2)

and with the current-time input option (Eq. 3) the m entries u_k are appended.
The paper writes -y in Eq. 2; the sign is absorbed by the regressor and is
irrelevant for every model used here, so +y is used.

Predictions exist for k = n, ..., N-1. Following the authors' implementation,
the first n samples of every prediction vector are set to the measured output
(they are the initial conditions) and are included when R2 is computed over
the full vector.
"""
from __future__ import annotations

import numpy as np


def lag_matrix(u: np.ndarray, y: np.ndarray, n: int, current_input: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (Phi, target) with Phi of shape (N - n, n * (1 + m) [+ m]) and target y[n:]."""
    u = np.asarray(u, dtype=float).reshape(len(y), -1)
    y = np.asarray(y, dtype=float)
    N = len(y)
    cols = [y[n - j:N - j] for j in range(1, n + 1)]
    for i in range(u.shape[1]):
        cols += [u[n - j:N - j, i] for j in range(1, n + 1)]
    if current_input:
        cols += [u[n:, i] for i in range(u.shape[1])]
    return np.column_stack(cols), y[n:]


def predict_osa(model, u: np.ndarray, y: np.ndarray, n: int, current_input: bool) -> np.ndarray:
    """One-step-ahead prediction: measured past outputs in the regressor."""
    Phi, _ = lag_matrix(u, y, n, current_input)
    yhat = np.array(y, dtype=float, copy=True)
    yhat[n:] = model.predict(Phi)
    return yhat


def predict_fs(model, u: np.ndarray, y: np.ndarray, n: int, current_input: bool) -> np.ndarray:
    """Free-run simulation: only y[:n] is measured, later outputs are fed back predictions."""
    u = np.asarray(u, dtype=float).reshape(len(y), -1)
    N, m = u.shape
    # The input part of every regressor is known in advance; build it once.
    Phi_u, _ = lag_matrix(u, np.zeros(N), n, current_input)
    Phi_u = Phi_u[:, n:]  # drop the (zero) output columns
    yhat = np.empty(N)
    yhat[:n] = y[:n]
    row = np.empty(n + Phi_u.shape[1])
    for k in range(n, N):
        row[:n] = yhat[k - 1::-1][:n]  # y_{k-1} ... y_{k-n}
        row[n:] = Phi_u[k - n]
        yhat[k] = model.predict(row.reshape(1, -1))[0]
        if not np.isfinite(yhat[k]) or abs(yhat[k]) > 1e12:  # diverged
            yhat[k:] = np.nan
            break
    return yhat


def predict_fs_delayed(model, u: np.ndarray, y: np.ndarray, n: int, current_input: bool) -> np.ndarray:
    """Free-run as computed by the authors' code (diagnostic emulation, not Section 3.6).

    In sklearn-sid's SYSIDRegressor.FS_predict the regressor evaluated at step k is
    the last row of the lag matrix of the data up to k-1, i.e. phi_{k-1} built from
    simulated outputs, instead of phi_k. Hence
        yhat_n = f(phi_n(y)),   yhat_k = f(phi_{k-1}(yhat))  for k >= n+1,
    a simulation that lags the data by one sample. Implemented independently here;
    verification/check_implementation.py checks it against a direct transcription
    of that recursion.
    """
    u = np.asarray(u, dtype=float).reshape(len(y), -1)
    N = len(y)
    Phi_u, _ = lag_matrix(u, np.zeros(N), n, current_input)
    Phi_u = Phi_u[:, n:]
    yhat = np.empty(N)
    yhat[:n] = y[:n]
    row = np.empty(n + Phi_u.shape[1])
    for k in range(n, N):
        j = max(k - 1, n)  # time index of the regressor that is evaluated
        row[:n] = yhat[j - 1::-1][:n]
        row[n:] = Phi_u[j - n]
        yhat[k] = model.predict(row.reshape(1, -1))[0]
        if not np.isfinite(yhat[k]) or abs(yhat[k]) > 1e12:
            yhat[k:] = np.nan
            break
    return yhat
