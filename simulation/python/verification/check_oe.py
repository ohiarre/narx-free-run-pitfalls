"""Checks E1-E6 of the OE extension (reports/2026-11-08-extension-plan.md).

E1 ARX-LS = run 09 LinReg free-run R2 where run 09 chose positive=False   (needs run 09 outputs)
E2 OE simulator = narx.predict_fs for the same parameters
E3 analytic sensitivity Jacobian = central finite differences
E4 OE criterion <= ARX criterion at every lag                              (needs run 21 outputs)
E5 noise-free simulated OE system recovered from a perturbed start
E6 Monte Carlo on a simulated OE system with white output noise: ARX biased, OE close to truth
   (writes simulation/results/run-20261108-22-oe-mc-verification/)

  .venv\\Scripts\\python -m verification.check_oe
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from run_reproduction import CONFIGS, RESULTS_DIR
from sidrepro import data, narx, oe
from sidrepro.metrics import r2

SEED = 20261108
# True system of E5/E6 (our own choice; theory/mathematical-models/oe-test-system.md):
# y0_k = 1.5 y0_{k-1} - 0.7 y0_{k-2} + 1.0 u_{k-1} + 0.5 u_{k-2},  y_k = y0_k + e_k
THETA_TRUE = np.array([1.5, -0.7, 1.0, 0.5, 0.0])  # [f1, f2, b1, b2, c]
N_SIM, SIGMA_E, N_MC = 1000, 1.0, 200
RUN09 = RESULTS_DIR / "run-20261022-09-full-paper"
RUN21 = RESULTS_DIR / "run-20261108-21-oe-pw"
RUN22 = RESULTS_DIR / "run-20261108-22-oe-mc-verification"

results = []


def check(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def true_output(u, y_init=(0.0, 0.0)):
    y0 = np.empty(len(u))
    y0[:2] = y_init
    return oe.simulate(THETA_TRUE, u, y0, 2, False)


def main():
    well = data.load_well()

    # E1 -------------------------------------------------------------------------
    if RUN09.exists():
        worst, count = 0.0, 0
        for cfg, (s, uk) in CONFIGS.items():
            ds = data.build_dataset(s, well)
            prog = pd.read_csv(RUN09 / f"{cfg}_lag_progression.csv")
            for _, row in prog[prog.model == "LinReg"].iterrows():
                if json.loads(row.best_params)["positive"]:
                    continue
                n = int(row.lag)
                th = oe.arx_ls(ds.u[:ds.n_train], ds.y[:ds.n_train], n, uk)
                yfs = oe.simulate(th, ds.u, ds.y, n, uk)
                worst = max(worst, abs(r2(ds.y, yfs) - row.r2_fs_total),
                            abs(r2(ds.y[:ds.n_train], yfs[:ds.n_train]) - row.r2_fs_train))
                count += 1
        check("E1 ARX-LS reproduces run 09 LinReg", worst <= 1e-9, f"{count} lags, max |dR2| = {worst:.1e}")
    else:
        print("skip  E1: run 09 outputs not present")

    # E2, E3 on the real data, every configuration, lags 2, 7, 20 -------------------
    w2 = w3 = 0.0
    for cfg, (s, uk) in CONFIGS.items():
        ds = data.build_dataset(s, well)
        nt = ds.n_train
        for n in (2, 7, 20):
            th = oe.arx_ls(ds.u[:nt], ds.y[:nt], n, uk)
            a = oe.simulate(th, ds.u, ds.y, n, uk)
            b = narx.predict_fs(oe.LinearPredictor(th), ds.u, ds.y, n, uk)
            w2 = max(w2, float(np.max(np.abs(a - b))))
            Pu = oe._input_part(ds.u[:nt], n, uk)
            J = oe.sensitivity(th, oe.simulate(th, ds.u[:nt], ds.y[:nt], n, uk), Pu, n)
            for i in range(len(th)):
                h = 1e-6 * max(1.0, abs(th[i]))
                tp, tm = th.copy(), th.copy()
                tp[i] += h
                tm[i] -= h
                fd = (oe.simulate(tp, ds.u[:nt], ds.y[:nt], n, uk) - oe.simulate(tm, ds.u[:nt], ds.y[:nt], n, uk))[n:] / (2 * h)
                w3 = max(w3, float(np.max(np.abs(J[:, i] - fd)) / max(np.max(np.abs(fd)), 1e-12)))
    check("E2 OE simulator = narx.predict_fs", w2 <= 1e-12, f"max abs diff {w2:.1e}")
    check("E3 Jacobian vs finite differences", w3 <= 1e-6, f"max rel diff {w3:.1e} (all columns, 12 cases)")

    # E4 -------------------------------------------------------------------------
    if (RUN21 / "oe_lag_progression.csv").exists():
        p = pd.read_csv(RUN21 / "oe_lag_progression.csv")
        arx = p[p.variant == "ARX"].set_index(["config", "lag"]).cost_train
        bad = 0
        for var in ("OE-u", "OE-s"):
            v = p[p.variant == var].set_index(["config", "lag"]).cost_train
            bad += int((v > arx + 1e-15).sum())
        check("E4 OE cost <= ARX cost", bad == 0, f"{bad} violations in {2 * len(arx)} fits")
    else:
        print("skip  E4: run 21 outputs not present")

    # E5 -------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    u = rng.standard_normal(N_SIM)
    y = true_output(u)
    start = THETA_TRUE + 0.05 * rng.standard_normal(len(THETA_TRUE))
    errs = [float(np.max(np.abs(oe.lm_oe(u, y, 2, False, stable=st, theta0=start).theta - THETA_TRUE)))
            for st in (False, True)]
    check("E5 noise-free recovery (OE-u, OE-s)", max(errs) <= 1e-8, f"max |theta - theta_true| = {errs[0]:.1e}, {errs[1]:.1e}")

    # E6 -------------------------------------------------------------------------
    RUN22.mkdir(parents=True, exist_ok=True)
    est = {"ARX": [], "OE-u": [], "OE-s": []}
    snr = []
    for _ in range(N_MC):
        u = rng.standard_normal(N_SIM)
        y0 = true_output(u)
        y = y0 + SIGMA_E * rng.standard_normal(N_SIM)
        snr.append(np.var(y0) / SIGMA_E ** 2)
        th0 = oe.arx_ls(u, y, 2, False)
        est["ARX"].append(th0)
        est["OE-u"].append(oe.lm_oe(u, y, 2, False, stable=False, theta0=th0).theta)
        est["OE-s"].append(oe.lm_oe(u, y, 2, False, stable=True, theta0=th0).theta)
    names = ["f1", "f2", "b1", "b2", "c"]
    tab = []
    for k, v in est.items():
        v = np.array(v)
        np.save(RUN22 / f"estimates_{k}.npy", v)
        for j, nm in enumerate(names):
            tab.append({"estimator": k, "param": nm, "true": THETA_TRUE[j], "mean": v[:, j].mean(),
                        "std": v[:, j].std(ddof=1), "bias": v[:, j].mean() - THETA_TRUE[j],
                        "bias_over_se": (v[:, j].mean() - THETA_TRUE[j]) / (v[:, j].std(ddof=1) / np.sqrt(N_MC))})
    tab = pd.DataFrame(tab)
    tab.to_csv(RUN22 / "mc_summary.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    arx_t = tab[(tab.estimator == "ARX") & (tab.param.isin(names[:4]))].bias_over_se.abs()
    oe_t = tab[(tab.estimator == "OE-s") & (tab.param.isin(names[:4]))].bias_over_se.abs()
    check("E6 ARX biased (|bias|/se > 5 for some f, b)", arx_t.max() > 5, f"max |bias|/se = {arx_t.max():.1f}")
    check("E6 OE-s unbiased within MC error (|bias|/se < 3 for all f, b)", oe_t.max() < 3,
          f"max |bias|/se = {oe_t.max():.2f}")
    # E6b: the derivation's key step, E[phi_k v_k] = [-f1 s2, -f2 s2, 0, 0, 0] for the equation
    # error v_k = y_k - phi_k' theta_true = e_k - f1 e_{k-1} - f2 e_{k-2} (long record).
    NL = 2_000_000
    u = rng.standard_normal(NL)
    e = SIGMA_E * rng.standard_normal(NL)
    y = true_output(u) + e
    Phi, t = narx.lag_matrix(u, y, 2, False)
    X = np.column_stack([Phi, np.ones(len(t))])
    v = t - X @ THETA_TRUE
    corr = X.T @ v / len(t)
    pred = np.array([-1.5, 0.7, 0.0, 0.0, 0.0]) * SIGMA_E ** 2
    se = np.sqrt(np.mean((X * v[:, None]) ** 2, axis=0) / len(t))  # iid approx.; only a scale
    check("E6b E[phi v] = [-f1, -f2, 0, 0, 0] sigma^2", np.max(np.abs(corr - pred)) < 0.01,
          f"sample {np.round(corr, 4).tolist()} vs predicted {pred.tolist()} (N = {NL}, approx se {se.max():.4f})")
    meta = {"seed": SEED, "theta_true": THETA_TRUE.tolist(), "N": N_SIM, "sigma_e": SIGMA_E, "n_mc": N_MC,
            "input": "white Gaussian, unit variance", "snr_mean_var_y0_over_var_e": float(np.mean(snr)),
            "rng": "numpy.random.default_rng(SEED); draw order: E5 input, E5 start, then per realisation u, e"}
    (RUN22 / "mc_meta.json").write_text(json.dumps(meta, indent=2))

    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
