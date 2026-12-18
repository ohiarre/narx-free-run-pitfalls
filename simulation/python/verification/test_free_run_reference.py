"""Runnable test of a free-run (simulation) routine against an analytical reference.

  .venv\\Scripts\\python -m verification.test_free_run_reference        (from simulation/python)

Idea. Give the routine a known linear ARX map, y_k = a1 y_{k-1} + a2 y_{k-2} + b1 u_{k-1} + b2 u_{k-2}
with poles 0.8 and 0.7, zero initial conditions and an input that is zero before the simulation
starts. The exact free run is then the output of the transfer function
    G(q) = (b1 q^-1 + b2 q^-2) / (1 - a1 q^-1 - a2 q^-2),
computed independently by scipy.signal.lfilter. A correct routine must match it to rounding error.
A one-step-late routine (each step evaluates the previous step's regressor, "D2") fails this test
at once; it matches instead the transfer function of the delayed loop (manuscript Eq. GD)
    G_D(q) = q^-1 B(q) / A_D(q),  A_D(q) = 1 - a1 q^-2 - a2 q^-3,
whose characteristic polynomial z^3 - 1.5 z + 0.56 has a real root below -1.

Routines tested:
  correct     sidrepro.narx.predict_fs                       (expected: PASS the reference test)
  delayed     sidrepro.narx.predict_fs_delayed               (D2 emulation; expected: FAIL it)
  last-row    an independent transcription of the D2 recursion: at step k >= n+1 evaluate the last
              row of the lag matrix of the data simulated up to k-1, as the authors' public code
              does (github.com/prj-phcp/sklearn-sid, commit 2faf3d214170a4274733a27dd88bff5c3c575e6b,
              sklearn_sid/regressors/sklearn.py, SYSIDRegressor.FS_predict, lines 71-83; the row
              semantics are those of sklearn_sid/base/baseclass.py, SYSIDBase.matReg, lines 62-94)
              (expected: FAIL it, and equal 'delayed' exactly)
Further checks: the delayed routines match G_D; P_D(z) = P(z) + z^n (z - 1); static gains agree; the
delayed free run of the stable model diverges; the R2 identity of a persistence predictor (Eq. ceiling);
and (Test 5, added 2026-12-17 after the methods review) a MISO case with the current input (b0 != 0), n = 3
and two inputs, against sum_i B_i(q)/A(q) and sum_i q^-1 B_i(q)/A_D(q). A loop error confined to a
configuration that a test does not exercise passes it, so run the test for every configuration used.

Exit status 0 iff every check gives its expected outcome. Seed fixed; no data files needed.
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.signal import lfilter

from sidrepro import narx
from sidrepro.metrics import r2

A1, A2, B1, B2 = 1.5, -0.56, 0.4, 0.25    # A(q) = 1 - 1.5 q^-1 + 0.56 q^-2: poles 0.8 and 0.7
N_LAG = 2
TOL = 1e-10                               # relative to max |reference|
unexpected = 0


class FixedARX:
    """A 'fitted model' with known coefficients, on the regressor [y_{k-1}, y_{k-2}, u_{k-1}, u_{k-2}]."""
    theta = np.array([A1, A2, B1, B2])

    def predict(self, X):
        return np.asarray(X, float) @ self.theta


def report(label: str, ok: bool, expected: bool, detail: str):
    global unexpected
    unexpected += ok != expected
    outcome = "PASS" if ok else "FAIL"
    tag = "as expected" if ok == expected else "UNEXPECTED"
    print(f"[{outcome}] {label}: {detail}  ({tag})")


def last_row_delayed(model, u, y, n):
    """Independent transcription of the one-step-late recursion (see module docstring)."""
    yh = np.array(y, float)
    P, _ = narx.lag_matrix(u, y, n, False)
    yh[n] = model.predict(P[:1])[0]                  # first step: regressor of time n, measured outputs
    for k in range(n + 1, len(y)):
        P, _ = narx.lag_matrix(u[:k], yh[:k], n, False)  # data simulated up to k-1
        yh[k] = model.predict(P[-1:])[0]             # its last row is the regressor of time k-1
    return yh


def main() -> int:
    rng = np.random.default_rng(20261217)
    N = 300
    u = rng.standard_normal(N)
    u[:N_LAG] = 0.0                                   # zero input before the start: zero initial state
    y0 = np.zeros(N)                                  # measured initial conditions y_0 = y_1 = 0
    model = FixedARX()

    # Analytical references (independent of the routines under test).
    b, a = [0.0, B1, B2], [1.0, -A1, -A2]
    y_ref = lfilter(b, a, u)
    bD, aD = [0.0, 0.0, B1, B2], [1.0, 0.0, -A1, -A2]
    y_refD = lfilter(bD, aD, u)

    sims = {
        "correct (narx.predict_fs)": narx.predict_fs(model, u, y0, N_LAG, False),
        "delayed (narx.predict_fs_delayed)": narx.predict_fs_delayed(model, u, y0, N_LAG, False),
        "last-row transcription of the authors' loop": last_row_delayed(model, u, y0, N_LAG),
    }
    expect_ref = {"correct (narx.predict_fs)": True}

    print("Test 1: free run of a known ARX against its transfer function G(q) (lfilter), first 60 samples")
    for name, ys in sims.items():
        m = 60
        err = np.max(np.abs(ys[:m] - y_ref[:m])) / np.max(np.abs(y_ref[:m]))
        report(name, err < TOL, expect_ref.get(name, False), f"max rel. error {err:.2e}")

    print("Test 2: the delayed routines against the delayed-loop transfer function G_D(q) (lfilter), first 60 samples")
    for name, ys in sims.items():
        m = 60
        err = np.max(np.abs(ys[:m] - y_refD[:m])) / np.max(np.abs(y_refD[:m]))
        report(name, err < TOL, name != "correct (narx.predict_fs)", f"max rel. error {err:.2e}")

    d = np.max(np.abs(sims["delayed (narx.predict_fs_delayed)"] - sims["last-row transcription of the authors' loop"])[:60])
    report("delayed == last-row transcription", d == 0.0 or d < 1e-12, True, f"max |diff| {d:.1e}")

    print("Test 3: poles, static gain and stability")
    P = np.array([1.0, -A1, -A2])                     # z^2 - 1.5 z + 0.56
    PD = np.array([1.0, 0.0, -A1, -A2])               # z^3 - 1.5 z + 0.56
    ident = np.allclose(PD, np.polyadd(np.polymul(P, [1.0]), np.polymul([1.0, 0.0, 0.0], [1.0, -1.0])))
    report("P_D(z) = P(z) + z^n (z - 1)", ident, True, f"P_D coefficients {PD.tolist()}")
    rP, rPD = np.roots(P), np.roots(PD)
    report("fitted model stable (all |poles| < 1)", bool(np.all(np.abs(rP) < 1)), True,
           f"poles {np.sort(rP.real).round(4).tolist()}")
    report("delayed loop unstable (a pole with |z| > 1)", bool(np.any(np.abs(rPD) > 1)), True,
           f"roots {np.sort_complex(rPD).round(4).tolist()}")
    gain, gainD = (B1 + B2) / np.polyval(P, 1.0), (B1 + B2) / np.polyval(PD, 1.0)
    report("same static gain B(1)/A(1) = B(1)/A_D(1)", abs(gain - gainD) < 1e-12, True, f"{gain:.6f} vs {gainD:.6f}")
    yc, yd = sims["correct (narx.predict_fs)"], sims["delayed (narx.predict_fs_delayed)"]
    report("correct free run bounded over 300 samples", bool(np.all(np.isfinite(yc)) and np.max(np.abs(yc)) < 50), True,
           f"max |y| {np.nanmax(np.abs(yc)):.2f}")
    report("delayed free run grows without bound", bool(np.nanmax(np.abs(yd)) > 1e6), True,
           f"max |y| {np.nanmax(np.abs(yd)):.2e}")

    print("Test 4: R2 of the persistence predictor y_hat_k = y_{k-1} equals Eq. (ceiling)")
    yy = np.cumsum(rng.standard_normal(500)) * 0.1 + rng.standard_normal(500)
    yt, yp = yy[1:], yy[:-1]
    ybar = yt.mean()
    yt_ = yy - ybar
    S = np.sum(yt_[1:] ** 2)
    rho1 = np.sum(yt_[1:] * yt_[:-1]) / S
    formula = 2 * rho1 - 1 - (yt_[0] ** 2 - yt_[-1] ** 2) / S
    direct = r2(yt, yp)
    report("Eq. (ceiling) == direct R2", abs(formula - direct) < 1e-12, True, f"{formula:.12f} vs {direct:.12f}")
    # And a perfect static sensor y_k = u_k, run through the delayed loop with the current input, returns
    # y_{k-1} from the second simulated step on.
    us = rng.standard_normal(50)

    class Static:
        def predict(self, X):
            return np.asarray(X, float)[:, -1]       # the current-input slot
    yhat = narx.predict_fs_delayed(Static(), us, us.copy(), 1, True)
    report("delayed loop turns a perfect static sensor into persistence (k >= n+1)",
           bool(np.allclose(yhat[2:], us[1:-1], rtol=0, atol=0)), True,
           f"max |y_hat_k - y_(k-1)| {np.max(np.abs(yhat[2:] - us[1:-1])):.1e}")
    yhat_c = narx.predict_fs(Static(), us, us.copy(), 1, True)
    report("correct loop reproduces the perfect static sensor", bool(np.array_equal(yhat_c, us)), True,
           f"max |y_hat_k - y_k| {np.max(np.abs(yhat_c - us)):.1e}")

    print("Test 5: MISO with the current input (b0 != 0), n = 3, two inputs, against sum_i B_i(q)/A(q) u_i (lfilter)")
    n3 = 3
    a = np.array([1.1, -0.03, -0.135])              # A(q) = 1 - 1.1 q^-1 + 0.03 q^-2 + 0.135 q^-3: poles 0.9, 0.5, -0.3
    Bc = [np.array([0.3, 0.2, -0.1, 0.05]), np.array([-0.2, 0.1, 0.15, 0.0])]   # [b0, b1, b2, b3] per input
    theta = np.concatenate([a, Bc[0][1:], Bc[1][1:], [Bc[0][0], Bc[1][0]]])     # narx.lag_matrix column order

    class FixedMISO:
        def predict(self, X):
            return np.asarray(X, float) @ theta
    U = rng.standard_normal((N, 2))
    U[:n3 + 1] = 0.0          # zero up to and including k = n: the delayed loop's first step (k = n) is exact
    Arow = np.concatenate([[1.0], -a])
    ref = sum(lfilter(Bc[i], Arow, U[:, i]) for i in range(2))
    refD = sum(lfilter(np.concatenate([[0.0], Bc[i]]), np.concatenate([[1.0, 0.0], -a]), U[:, i]) for i in range(2))
    yz = np.zeros(N)
    rP3 = np.roots(Arow)
    report("MISO model stable", bool(np.all(np.abs(rP3) < 1)), True, f"poles {np.sort(rP3.real).round(4).tolist()}")
    for name, fn in (("correct (narx.predict_fs)", narx.predict_fs), ("delayed (narx.predict_fs_delayed)", narx.predict_fs_delayed)):
        ys = fn(FixedMISO(), U, yz, n3, True)
        m = 60
        err = np.max(np.abs(ys[:m] - ref[:m])) / np.max(np.abs(ref[:m]))
        report(f"{name} vs sum B_i/A", err < TOL, name.startswith("correct"), f"max rel. error {err:.2e}")
        errD = np.max(np.abs(ys[:m] - refD[:m])) / np.max(np.abs(refD[:m]))
        report(f"{name} vs sum q^-1 B_i/A_D", errD < TOL, not name.startswith("correct"), f"max rel. error {errD:.2e}")

    print(f"\n{'ALL OUTCOMES AS EXPECTED' if unexpected == 0 else f'{unexpected} UNEXPECTED OUTCOME(S)'}")
    return int(unexpected != 0)


if __name__ == "__main__":
    sys.exit(main())
