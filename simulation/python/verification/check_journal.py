"""Independent checks for journal phase J (derivations in theory/derivations/, code in sidrepro/).

Each check uses a different route from the derivation it verifies (simulation vs transfer
function, exact rational arithmetic vs floating point, finite differences vs analytic gradient,
Monte Carlo vs inequality). Output is written to verification/check_journal_output.txt.

  .venv\\Scripts\\python verification\\check_journal.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sidrepro import narx, oe, oe_stable, simnet, wells  # noqa: E402
from sidrepro.metrics import r2  # noqa: E402

OUT = []


def log(msg):
    print(msg)
    OUT.append(msg)


def check(name, ok, detail):
    log(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


class Lin:
    def __init__(self, coef, c):
        self.coef_, self.c = coef, c

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.c


def exact_schur(p):
    p = [Fraction(float(x)) for x in p]
    while len(p) > 1:
        k = p[-1]
        if abs(k) >= 1:
            return False
        p = [(a - k * b) / (1 - k * k) for a, b in zip(p, p[::-1])][:-1]
    return True


def d2_checks(rng):
    log("== V1: delayed free run (theory/derivations/delayed-free-run.md)")
    worst, gain = 0.0, 0.0
    for trial in range(200):
        n, m, uk = int(rng.integers(1, 6)), int(rng.integers(1, 3)), bool(rng.integers(0, 2))
        a = rng.uniform(-0.4, 0.4, n) / n
        B = rng.normal(0, 1, (n + (1 if uk else 0), m))  # rows j = j0..n
        c = rng.normal()
        N = 80
        u, y = rng.normal(0, 1, (N, m)), rng.normal(0, 1, N)
        coef = np.concatenate([a, B[(1 if uk else 0):].T.ravel()] + ([B[0]] if uk else []))
        model = Lin(coef, c)
        yd = narx.predict_fs_delayed(model, u, y, n, uk)
        # Transfer-function route: A_D(q) yhat = q^{-1} B(q) u + c, from k = n+1 with the recursion's
        # own history (yhat[0..n] as produced by predict_fs_delayed), evaluated by direct summation.
        yt = yd.copy()
        for k in range(n + 1, N):
            acc = c + sum(a[j - 1] * yt[k - 1 - j] for j in range(1, n + 1))
            for j in range(0 if uk else 1, n + 1):
                row = j if uk else j - 1
                acc += B[row] @ u[k - 1 - j]
            yt[k] = acc
        worst = max(worst, float(np.max(np.abs(yt - yd))))
        A1 = 1 - a.sum()
        AD1 = 1 - a.sum()  # A_D(1) = 1 - sum a_j (Result 2)
        gain = max(gain, abs(A1 - AD1))
    check("V1a D2 recursion = A_D(q) yhat = q^-1 B(q) u + c", worst < 1e-12, f"max |diff| = {worst:.1e} (200 random ARX)")
    # Static gain by simulation: long constant input, both recursions settle to the same value.
    a, b, c = np.array([0.5, 0.2]), np.array([1.0, -0.3]), 0.1
    model = Lin(np.concatenate([a, b]), c)
    N = 3000
    u, y = np.ones((N, 1)), np.zeros(N)
    ss = [narx.predict_fs(model, u, y, 2, False)[-1], narx.predict_fs_delayed(model, u, y, 2, False)[-1]]
    check("V1b same equilibrium (Result 1)", abs(ss[0] - ss[1]) < 1e-10,
          f"correct {ss[0]:.10f}, D2 {ss[1]:.10f}, theory {(b.sum() + c) / (1 - a.sum()):.10f}")
    # Example (b): stable ARX, unstable D2.
    rP = np.max(np.abs(np.roots([1, -1.5, 0.56])))
    rD = np.max(np.abs(np.roots([1, 0, -1.5, 0.56])))
    check("V1c example (b): P stable, P_D unstable", rP < 1 < rD, f"max|root| P = {rP:.4f}, P_D = {rD:.4f}")
    model = Lin(np.array([1.5, -0.56, 0.0, 0.0]), 0.0)
    u, y = np.zeros((200, 1)), np.r_[1.0, 0.5, np.zeros(198)]
    yd_end = narx.predict_fs_delayed(model, u, y, 2, False)[-1]   # NaN = flagged as diverged (> 1e12)
    yc_end = narx.predict_fs(model, u, y, 2, False)[-1]
    check("V1d example (b) by simulation", (np.isnan(yd_end) or abs(yd_end) > 1e3) and abs(yc_end) < 1e-6,
          f"D2 end value {yd_end} (diverged), correct free run end value {yc_end:.1e}")
    # Result 4: perfect static model, D2 score.
    yv = np.cumsum(rng.normal(0, 1, 300)) + 3 * (rng.random(300) < 0.1)
    yp = np.r_[yv[0], yv[:-1]]  # yhat_k = y_{k-1}
    ys, yps = yv[1:], yp[1:]
    e = yv - ys.mean()
    S = float(np.sum(e[1:] ** 2))
    C = float(np.sum(e[1:] * e[:-1]))
    formula = 2 * C / S - 1 - (e[0] ** 2 - e[-1] ** 2) / S
    check("V1e Result 4 exact expression", abs(r2(ys, yps) - formula) < 1e-12, f"R2 {r2(ys, yps):.12f} vs {formula:.12f}")


def reflection_checks(rng):
    log("== V2: reflection parametrisation (theory/derivations/stable-reflection-parametrisation.md)")
    # Theorem 1, exact route: exact rational step-up from |kappa|<1, exact Schur test.
    ok = True
    for _ in range(300):
        n = int(rng.integers(1, 12))
        kap = [Fraction(float(x)) for x in rng.uniform(-0.999, 0.999, n)]
        p = [Fraction(1)]
        for k in kap:
            p = [x + k * y for x, y in zip(p + [Fraction(0)], [Fraction(0)] + p[::-1])]
        q = p
        while len(q) > 1:
            k = q[-1]
            ok &= abs(k) < 1
            q = [(a - k * b) / (1 - k * k) for a, b in zip(q, q[::-1])][:-1]
    check("V2a Theorem 1 + 2 in exact arithmetic (step-up then step-down returns |kappa|<1)", ok, "300 random")
    # Theorem 2 inverse in floating point (moderate kappa).
    err = 0.0
    for _ in range(500):
        n = int(rng.integers(1, 21))
        kap = rng.uniform(-0.9, 0.9, n)
        p, _ = oe_stable.step_up(kap)
        err = max(err, float(np.max(np.abs(oe_stable.step_down(p) - kap))))
    check("V2b step-down inverts step-up (|kappa| <= 0.9, n <= 20)", err < 1e-6, f"max err {err:.1e}")
    # Radius bound with the scaling, by two routes (np.roots on moderate kappa; exact Schur test of
    # f / r^j scaled back is not needed: test all roots of f-polynomial < r via np.roots).
    worst = 0.0
    for _ in range(500):
        n = int(rng.integers(1, 21))
        f, _ = oe_stable.eta_to_f(np.arctanh(rng.uniform(-0.9, 0.9, n)))
        worst = max(worst, float(np.max(np.abs(np.roots(np.r_[1, -f])))))
    check("V2c all poles < r = 0.995 (moderate kappa, np.roots)", worst < oe_stable.RHO_MAX, f"max |pole| {worst:.6f}")
    # Floating point at saturation: exact test of the stored coefficients, with and without r.
    fails_r, fails_1 = 0, 0
    rho_save = oe_stable.RHO_MAX
    for _ in range(300):
        n = int(rng.integers(10, 21))
        eta = rng.normal(0, 30, n)
        fails_r += not oe_stable.schur_stable_exact(oe_stable.eta_to_f(eta)[0])
        oe_stable.RHO_MAX = 1.0
        fails_1 += not oe_stable.schur_stable_exact(oe_stable.eta_to_f(eta)[0])
        oe_stable.RHO_MAX = rho_save
    log(f"[INFO] V2d saturated eta (n 10-20, 300 draws): float coefficients failing the exact test: "
        f"{fails_1} with r = 1, {fails_r} with r = 0.995 (the guard in lm_oe_stable rejects such points)")
    # Jacobian.
    jerr = 0.0
    for _ in range(200):
        n = int(rng.integers(1, 21))
        eta = rng.normal(0, 1, n)
        _, J = oe_stable.eta_to_f(eta)
        h = 1e-6
        Jn = np.column_stack([(oe_stable.eta_to_f(eta + h * e)[0] - oe_stable.eta_to_f(eta - h * e)[0]) / (2 * h)
                              for e in np.eye(n)])
        jerr = max(jerr, float(np.max(np.abs(J - Jn)) / max(1.0, np.max(np.abs(J)))))
    check("V2e df/deta vs central differences", jerr < 1e-6, f"max rel err {jerr:.1e}")
    # OE-r search: never leaves the set, and restart 0 reproduces a stable ARX start exactly.
    N = 200
    u = rng.normal(0, 1, (N, 1))
    y = lfilter([0, 0.5], [1, -0.8], u[:, 0]) + 0.1 * rng.normal(size=N)
    st = oe_stable.starts(u, y, 2, False, 3, seed=0)
    th_arx = oe.arx_ls(u, y, 2, False)
    check("V2f restart 0 = ARX when ARX is inside the set", np.allclose(oe_stable.theta_of(st[0], 2), th_arx, atol=1e-10),
          f"max diff {np.max(np.abs(oe_stable.theta_of(st[0], 2) - th_arx)):.1e}")
    fits = [oe_stable.lm_oe_stable(u, y, 2, False, v) for v in st]
    check("V2g OE-r fits: cost never increases, poles < r", all(f.cost <= f.cost0 + 1e-15 and f.rho < oe_stable.RHO_MAX
                                                             for f in fits),
          ", ".join(f"cost {f.cost0:.3f}->{f.cost:.3f} rho {f.rho:.3f}" for f in fits))


def simnet_checks(rng):
    log("== V3: truncated simulation loss (theory/derivations/truncated-simulation-gradient.md)")
    N = 120
    u, y = rng.random((N, 2)), rng.random(N)
    worst = 0.0
    for uk in (False, True):
        for T in (1, 30):
            n = 3
            d = n * 3 + (2 if uk else 0)
            for net in (simnet.MLP(d, 5, rng), simnet.Poly2(d)):
                net.w = rng.normal(0, 0.3 if isinstance(net, simnet.MLP) else 0.05, len(net.w))
                st = simnet.windows(N, n, T, 1 if T == 1 else 10)
                mask = net.penalty_mask()
                L, g, blew = simnet.sim_loss(net, net.w, u, y, n, uk, st, T, 1e-3, mask)
                assert not blew
                h = 1e-6
                gn = np.array([(simnet.sim_loss(net, net.w + h * e, u, y, n, uk, st, T, 1e-3, mask)[0]
                                - simnet.sim_loss(net, net.w - h * e, u, y, n, uk, st, T, 1e-3, mask)[0]) / (2 * h)
                               for e in np.eye(len(net.w))])
                worst = max(worst, float(np.max(np.abs(g - gn)) / np.max(np.abs(g))))
    check("V3a BPTT gradient vs central differences (MLP, Poly2; T = 1, 30; with/without u_k)", worst < 1e-6,
          f"max rel err {worst:.1e}")
    # T = 1 equals the one-step criterion computed directly.
    net = simnet.MLP(9, 4, rng)
    Phi, tgt = narx.lag_matrix(u, y, 3, False)
    direct = float(np.mean((net.predict(Phi) - tgt) ** 2))
    L, _, _ = simnet.sim_loss(net, net.w, u, y, 3, False, simnet.windows(N, 3, 1, 1), 1, 0.0, net.penalty_mask())
    check("V3b T = 1 loss = one-step mean squared error", abs(L - direct) < 1e-14, f"{L:.15f} vs {direct:.15f}")
    # Linear map, one window of length N-n: equals the OE simulation error of sidrepro.oe.
    n = 2
    theta = np.r_[0.5, -0.1, rng.normal(0, 1, 2 * n), 0.2]
    d = n * 3
    lin = simnet.Poly2(d)
    lin.w = np.r_[theta[-1], theta[:-1], np.zeros(len(lin.iu[0]))]
    L, _, _ = simnet.sim_loss(lin, lin.w, u, y, n, False, np.array([n]), N - n, 0.0, lin.penalty_mask())
    ysim = oe.simulate(theta, u, y, n, False)
    oe_val = float(np.mean((ysim[n:] - y[n:]) ** 2))
    check("V3c linear map, one full window = OE criterion / (N - n)", abs(L - oe_val) < 1e-13, f"{L:.14f} vs {oe_val:.14f}")
    # Dual = primal ridge.
    N2 = 40
    u2, y2 = rng.random((N2, 2)), rng.random(N2)
    p = simnet.Poly2(9)
    w_d = simnet.poly_ridge_osa(p, u2, y2, 3, False, 1e-3)
    Phi, t = narx.lag_matrix(u2, y2, 3, False)
    F = p.features(Phi)
    D = np.diag(p.penalty_mask()) * 1e-3
    w_p = np.linalg.solve(F.T @ F / len(t) + D, F.T @ t / len(t))
    check("V3d dual ridge = primal ridge (p > N)", np.max(np.abs(w_d - w_p)) < 1e-10, f"max diff {np.max(np.abs(w_d - w_p)):.1e}")


def optimism_checks(rng):
    log("== V4: selection optimism (theory/derivations/selection-optimism.md)")
    mu = np.array([0.70, 0.72, 0.74, 0.75, 0.75, 0.76, 0.60, 0.65, 0.73])
    R = 200000
    T = mu + rng.normal(0, 0.05, (R, 9))
    Tf = mu + rng.normal(0, 0.05, (R, 9))
    V = mu + rng.normal(0, 0.05, (R, 9))
    io = T.argmax(1)
    jv = V.argmax(1)
    rep_o = T.max(1).mean()
    fresh_o = Tf[np.arange(R), io].mean()
    rep_v = T[np.arange(R), jv].mean()
    fresh_v = Tf[np.arange(R), jv].mean()
    check("V4a E[max T] >= max mu >= E[T' at oracle choice]", rep_o >= mu.max() >= fresh_o,
          f"{rep_o:.4f} >= {mu.max():.4f} >= {fresh_o:.4f}")
    se = 0.05 * np.sqrt(2 / R) * 3
    check("V4b validation rule: reported = fresh (unbiased)", abs(rep_v - fresh_v) < 3 * se,
          f"{rep_v:.4f} vs {fresh_v:.4f} (tolerance {3 * se:.4f})")


def block_checks():
    log("== V5: block evaluation never reads measured outputs inside the scored block")
    df = wells.load_all()
    rec = wells.well_record(df, "15/9-F-11")
    f = wells.make_fold(rec, "15/9-F-11", 2, "SISO")
    model = Lin(np.r_[0.6, 0.1, 0.3, -0.1], 0.05)
    n = 2
    ok = True
    for b in ("val", "test"):
        uu, yy, lo, hi = wells.block_slice(f, b, n)
        y1 = narx.predict_fs(model, uu, yy, n, False)
        yy2 = yy.copy()
        yy2[lo:] = 123.0
        y2 = narx.predict_fs(model, uu, yy2, n, False)
        ok &= np.array_equal(y1[lo:hi], y2[lo:hi]) and lo == n and hi - lo == f.block(b)[1] - f.block(b)[0]
    check("V5a val/test predictions unchanged when in-block outputs are overwritten", bool(ok), "fold 2, F-11")
    lens = {w: len(wells.well_record(df, w)) for w in wells.WELLS}
    check("V5b record lengths", lens == {"15/9-F-1 C": 717, "15/9-F-11": 953, "15/9-F-14": 568, "15/9-F-15 D": 953},
          str(lens))


def main():
    rng = np.random.default_rng(20261203)
    d2_checks(rng)
    reflection_checks(rng)
    simnet_checks(rng)
    optimism_checks(rng)
    block_checks()
    (Path(__file__).with_name("check_journal_output.txt")).write_text("\n".join(OUT) + "\n", encoding="utf-8")
    n_fail = sum(line.startswith("[FAIL]") for line in OUT)
    log(f"{n_fail} failed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
