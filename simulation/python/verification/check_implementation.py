"""Implementation checks for sidrepro (run from simulation/python).

  .venv\\Scripts\\python -m verification.check_implementation

Each check prints PASS/FAIL with the quantity compared; the script exits non-zero
if any check fails. Output is meant to be copied into the run record / report.
"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.linear_model import LinearRegression

from sidrepro import data, narx
from sidrepro.metrics import r2

failures = 0


def check(label: str, ok: bool, detail: str = ""):
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))


def lag_matrix_loop(u, y, n, current_input):
    """Independent, element-by-element construction of Eq. 2 / Eq. 3."""
    u = np.asarray(u, float).reshape(len(y), -1)
    rows = []
    for k in range(n, len(y)):
        r = [y[k - j] for j in range(1, n + 1)]
        for i in range(u.shape[1]):
            r += [u[k - j, i] for j in range(1, n + 1)]
        if current_input:
            r += list(u[k])
        rows.append(r)
    return np.array(rows), np.asarray(y[n:], float)


def simulate_arx(theta_y, theta_u, theta_0, u, y0):
    """Noise-free ARX: y_k = sum a_j y_{k-j} + sum_i sum_j b_ij u_i,{k-j} + c' u_k (if given)."""
    n = len(theta_y)
    y = np.zeros(len(u))
    y[:n] = y0
    for k in range(n, len(u)):
        y[k] = theta_y @ y[k - n:k][::-1] + sum(theta_u[i] @ u[k - n:k, i][::-1] for i in range(u.shape[1]))
        if theta_0 is not None:
            y[k] += theta_0 @ u[k]
    return y


def main():
    rng = np.random.default_rng(20261022)

    # 1. Lag matrix: hand example and independent loop construction.
    y = np.arange(6.0)
    u = 10 + np.arange(6.0)
    Phi, t = narx.lag_matrix(u, y, 2, current_input=True)
    expected = np.array([[1, 0, 11, 10, 12], [2, 1, 12, 11, 13], [3, 2, 13, 12, 14], [4, 3, 14, 13, 15]], float)
    check("lag matrix hand example (n=2, SISO, u_k)", np.array_equal(Phi, expected) and np.array_equal(t, y[2:]))
    for n in (2, 7, 20):
        for uk in (False, True):
            u5, y5 = rng.random((300, 5)), rng.random(300)
            A, a = narx.lag_matrix(u5, y5, n, uk)
            B, b = lag_matrix_loop(u5, y5, n, uk)
            check(f"lag matrix == loop reference (MISO, n={n}, u_k={uk})",
                  np.array_equal(A, B) and np.array_equal(a, b), f"shape {A.shape}")

    # 2. Noise-free ARX: LS recovers parameters; FS and OSA reproduce the data exactly.
    for uk in (False, True):
        n, m, N = 3, 2, 400
        u2 = rng.standard_normal((N, m))
        th_y = np.array([0.5, -0.2, 0.1])
        th_u = [np.array([1.0, 0.3, -0.4]), np.array([-0.6, 0.2, 0.05])]
        th_0 = np.array([0.7, -0.3]) if uk else None
        y2 = simulate_arx(th_y, th_u, th_0, u2, rng.standard_normal(n))
        Phi, t = narx.lag_matrix(u2, y2, n, uk)
        lr = LinearRegression(fit_intercept=False).fit(Phi, t)
        truth = np.concatenate([th_y, *th_u] + ([th_0] if uk else []))
        err = np.max(np.abs(lr.coef_ - truth))
        check(f"LS recovers true ARX parameters (u_k={uk})", err < 1e-10, f"max |error| = {err:.1e}")
        # second, independent solver: QR of the regression matrix
        Q, R = np.linalg.qr(Phi)
        th_qr = np.linalg.solve(R, Q.T @ t)
        d = np.max(np.abs(th_qr - lr.coef_))
        check(f"sklearn LS == numpy QR solution (u_k={uk})", d < 1e-10, f"max |diff| = {d:.1e}")
        y_fs = narx.predict_fs(lr, u2, y2, n, uk)
        y_osa = narx.predict_osa(lr, u2, y2, n, uk)
        e_fs, e_osa = np.max(np.abs(y_fs - y2)), np.max(np.abs(y_osa - y2))
        check(f"free-run of the true model reproduces data (u_k={uk})", e_fs < 1e-8, f"max |error| = {e_fs:.1e}")
        check(f"OSA of the true model reproduces data (u_k={uk})", e_osa < 1e-8, f"max |error| = {e_osa:.1e}")

    # 3. Free-run must not use measured outputs beyond the initial conditions.
    n = 3
    Phi, t = narx.lag_matrix(u2, y2, n, False)
    lr = LinearRegression().fit(Phi, t)
    y_corrupt = y2.copy()
    y_corrupt[n:] = 1e6
    same = np.array_equal(narx.predict_fs(lr, u2, y2, n, False), narx.predict_fs(lr, u2, y_corrupt, n, False))
    check("free-run independent of measured y after the first n samples", same)

    # 4. R2 (Eq. 4) against a hand-computed value.
    check("R2 hand example", abs(r2([1, 2, 3, 4], [1, 2, 3, 5]) - (1 - 1 / 5)) < 1e-15)

    # 5. Data pipeline: dimensions, units, split, scaling.
    well = data.load_well()
    check("well 15/9-F-1 C has 746 daily rows", len(well) == 746, f"{len(well)} rows")
    gaps = np.unique(np.diff(well["DATEPRD"].to_numpy()).astype("timedelta64[D]").astype(int))
    check("sampling time is exactly 1 day, no gaps", list(gaps) == [1], f"unique steps {[int(g) for g in gaps]} d")
    liq = well["BORE_OIL_VOL"] + well["BORE_WAT_VOL"]
    check("BORE_LIQ_VOL = BORE_OIL_VOL + BORE_WAT_VOL", np.allclose(well[data.OUTPUT], liq))
    for name in ("SISO", "MISO"):
        ds = data.build_dataset(name, well)
        N = len(ds.y)
        check(f"{name}: record length after static-period cut = 718", N == 718, f"N={N}")
        check(f"{name}: n_train = int(0.7 N) = 502", ds.n_train == 502, f"n_train={ds.n_train}")
        check(f"{name}: no missing values", not (np.isnan(ds.u).any() or np.isnan(ds.y).any()))
        lo, hi = min(ds.u[:ds.n_train].min(), ds.y[:ds.n_train].min()), max(ds.u[:ds.n_train].max(), ds.y[:ds.n_train].max())
        check(f"{name}: training block scaled to exactly [0, 1]", lo == 0 and hi == 1, f"[{lo}, {hi}]")
        print(f"       {name}: first date {str(ds.dates[0])[:10]}, last {str(ds.dates[-1])[:10]}, "
              f"split date {str(ds.dates[ds.n_train])[:10]}; y range train {ds.y_min:.1f}-{ds.y_max:.1f} Sm3/d; "
              f"test-block scaled y range [{ds.y[ds.n_train:].min():.3f}, {ds.y[ds.n_train:].max():.3f}]")

    # 6. Diagnostic emulation of the authors' pipeline (see sidrepro.data / sidrepro.narx).
    # 6a. Delayed free-run: fast implementation vs a direct transcription of the
    #     recursion "evaluate the last lag-matrix row of the data simulated so far".
    def fs_delayed_slow(model, u, y, n, uk):
        yh = np.array(y, float)
        P, _ = narx.lag_matrix(u, y, n, uk)
        yh[n] = model.predict(P[:1])[0]
        for k in range(n + 1, len(y)):
            P, _ = narx.lag_matrix(u[:k], yh[:k], n, uk)
            yh[k] = model.predict(P[-1:])[0]
        return yh
    for uk in (False, True):
        Phi, t = narx.lag_matrix(u2, y2, 3, uk)
        lr = LinearRegression().fit(Phi, t)
        d = np.max(np.abs(narx.predict_fs_delayed(lr, u2, y2, 3, uk) - fs_delayed_slow(lr, u2, y2, 3, uk)))
        check(f"delayed free-run == direct transcription (u_k={uk})", d < 1e-12, f"max |diff| = {d:.1e}")

    # 6b. Optional: the xlsx-based emulation of the authors' CSV parsing equals the
    #     authors' CSV itself (pass its path as first argument; not redistributed).
    if len(sys.argv) > 1:
        import pandas as pd
        a = pd.read_csv(sys.argv[1], sep=";", decimal=",")
        a = a[a["NPD_WELL_BORE_NAME"] == data.WELL].reset_index(drop=True)
        w = data.load_well(target="authors_csv")
        for c in ("BORE_OIL_VOL", "BORE_WAT_VOL"):
            d = np.max(np.abs(a[c].astype(float).to_numpy() - data.authors_csv_volume(well[c]).to_numpy()))
            check(f"authors' CSV parsing of {c} emulated from xlsx", d < 1e-9, f"max |diff| = {d:.1e}")
        wi = data.load_well(inputs="authors_csv")
        for c in data.AUTHORS_CSV_DECIMALS:
            x, y = wi[c].to_numpy(float), a[c].to_numpy(float)
            ok = np.array_equal(np.isnan(x), np.isnan(y)) and np.array_equal(x[~np.isnan(y)], y[~np.isnan(y)])
            check(f"authors' CSV rounding of {c} emulated from xlsx (bit-equal)", ok)

    # 6c. With both emulations, deterministic ARX (LinReg, positive=True) reproduces the
    #     values printed in the authors' notebooks (IntegratedSISO/MISO.EXPORT.W1.ipynb,
    #     results tables; read 2026-10-22).
    published = {  # input set, lag: (OSA train, OSA total, FS train, FS total)
        ("SISO", 2): (0.773766, 0.776327, 0.371276, 0.396050),
        ("MISO", 4): (0.803836, 0.795057, 0.584551, 0.592395),
    }
    wa = data.load_well(target="authors_csv")
    for (name, n), ref in published.items():
        ds = data.build_dataset(name, wa)
        nt = ds.n_train
        Phi, t = narx.lag_matrix(ds.u[:nt], ds.y[:nt], n, False)
        lr = LinearRegression(positive=True).fit(Phi, t)
        yo = narx.predict_osa(lr, ds.u, ds.y, n, False)
        yf = narx.predict_fs_delayed(lr, ds.u, ds.y, n, False)
        got = (r2(ds.y[:nt], yo[:nt]), r2(ds.y, yo), r2(ds.y[:nt], yf[:nt]), r2(ds.y, yf))
        d = max(abs(g - p) for g, p in zip(got, ref))
        # Tolerance 5e-6: the notebook prints 6 decimals, and the authors' CSV rounds the
        # pressure/temperature inputs to 3 decimals (max input difference vs xlsx 5e-4).
        check(f"authors-equivalent ARX reproduces notebook R2 ({name}, lag {n})", d < 5e-6,
              f"ours {tuple(round(g, 6) for g in got)}, max |diff| = {d:.1e}")

    # 6d. With the inputs also rounded as in the authors' CSV, the same ARX reproduces the
    #     notebooks' full-precision per-lag printouts ("Trying order" stream output of
    #     IntegratedSISO/MISO.EXPORT.W1.ipynb, read 2026-10-23) to machine precision.
    printed = {  # input set, lag: (OSA train, OSA total, FS train, FS total), as printed
        ("MISO", 4): (0.8038363864501297, 0.7950571947656742, 0.584551230745023, 0.5923951857539069),
    }
    wr = data.load_well(target="authors_csv", inputs="authors_csv")
    for (name, n), ref in printed.items():
        ds = data.build_dataset(name, wr)
        nt = ds.n_train
        Phi, t = narx.lag_matrix(ds.u[:nt], ds.y[:nt], n, False)
        lr = LinearRegression(positive=True).fit(Phi, t)
        yo = narx.predict_osa(lr, ds.u, ds.y, n, False)
        yf = narx.predict_fs_delayed(lr, ds.u, ds.y, n, False)
        got = (r2(ds.y[:nt], yo[:nt]), r2(ds.y, yo), r2(ds.y[:nt], yf[:nt]), r2(ds.y, yf))
        d = max(abs(g - p) for g, p in zip(got, ref))
        check(f"authors-equivalent ARX, CSV-rounded inputs, equals notebook printout ({name}, lag {n})",
              d < 1e-12, f"max |diff| = {d:.1e}")

    print(f"\n{failures} check(s) failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
