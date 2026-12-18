"""Optional extension: ARX (one-step LS) vs OE (free-run PEM), paper-as-written pipeline.

Plan: reports/2026-11-08-extension-plan.md (incl. amendment A1). For every configuration and
lag n = 2..20:
  ARX   theta0 = least squares on the one-step error of the training block (OE initial point);
  OE-u  own Levenberg-Marquardt on the training free-run error, no stability condition;
  OE-s  the same, steps accepted only if F stays stable;
  scipy MINPACK LM from theta0 (cross-check E7b of OE-u; only its final cost is kept).
Free-run R2 on train / test / total record and RMSE (Sm3/d) as in run_reproduction.py.
Per variant the lag with the highest training free-run R2 is selected (paper Section 3.7).

  .venv\\Scripts\\python run_oe_extension.py --run-id run-20261108-21-oe-pw
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import scipy

from run_reproduction import CONFIGS, RESULTS_DIR, git_commit, parse_lags, safe
from sidrepro import data, oe
from sidrepro.metrics import r2, rmse


def scores(ds, yfs):
    nt = ds.n_train
    return {
        "r2_fs_train": safe(r2, ds.y[:nt], yfs[:nt]),
        "r2_fs_test": safe(r2, ds.y[nt:], yfs[nt:]),
        "r2_fs_total": safe(r2, ds.y, yfs),
        "rmse_fs_total_sm3d": safe(rmse, ds.y_raw, ds.y_to_physical(yfs)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--lags", default="2-20")
    ap.add_argument("--no-scipy", action="store_true", help="skip the scipy cross-check E7b")
    args = ap.parse_args(argv)
    lags = parse_lags(args.lags)
    out = RESULTS_DIR / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "settings": vars(args) | {"lags": lags}, "pipeline": "paper-as-written (target correct, inputs correct, fs correct)",
        "static_period": data.STATIC_PERIOD, "train_fraction": data.TRAIN_FRACTION,
        "lm": {"lambda0": oe.LM_LAMBDA0, "up": oe.LM_UP, "down": oe.LM_DOWN, "lambda_max": oe.LM_LAMBDA_MAX,
               "ftol": oe.LM_FTOL, "maxit": oe.LM_MAXIT},
        "scipy_check": {"method": "lm", "xtol": 1e-12, "ftol": 1e-12, "gtol": 1e-12, "max_nfev": "100*(p+1)"},
        "data_file": str(data.DEFAULT_XLSX.relative_to(data.REPO_ROOT)), "data_sha256": data.sha256(data.DEFAULT_XLSX),
        "git_commit": git_commit(), "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    well = data.load_well()
    rows = []
    for cfg in args.configs:
        input_set, uk = CONFIGS[cfg]
        ds = data.build_dataset(input_set, well)
        nt = ds.n_train
        u_tr, y_tr = ds.u[:nt], ds.y[:nt]
        store = {}
        for n in lags:
            th0 = oe.arx_ls(u_tr, y_tr, n, uk)
            fits = {}
            for var, stable in (("OE-u", False), ("OE-s", True)):
                t0 = time.perf_counter()
                fits[var] = (oe.lm_oe(u_tr, y_tr, n, uk, stable=stable, theta0=th0), time.perf_counter() - t0)
            sc_cost = np.nan
            if not args.no_scipy:
                sc_cost = oe.fit_oe(u_tr, y_tr, n, uk, theta0=th0).cost
            base = {"config": cfg, "lag": n, "n_params": len(th0)}
            y0 = oe.simulate(th0, ds.u, ds.y, n, uk)
            f0 = fits["OE-u"][0]
            rows.append(base | {"variant": "ARX", **scores(ds, y0), "cost_train": f0.cost0, "rho": f0.rho0,
                                "status": np.nan, "iterations": np.nan, "seconds": np.nan, "scipy_cost": np.nan})
            store[f"theta_ARX_lag{n}"], store[f"fs_ARX_lag{n}"] = th0, y0
            for var, (f, dt) in fits.items():
                yf = oe.simulate(f.theta, ds.u, ds.y, n, uk)
                rows.append(base | {"variant": var, **scores(ds, yf), "cost_train": f.cost, "rho": f.rho,
                                    "status": f.status, "iterations": int(f.message.split("(")[1].split()[0]),
                                    "seconds": round(dt, 3), "scipy_cost": sc_cost if var == "OE-u" else np.nan})
                store[f"theta_{var}_lag{n}"], store[f"fs_{var}_lag{n}"] = f.theta, yf
            r = rows[-2:]
            print(f"[{datetime.now():%H:%M:%S}] {cfg:8s} lag {n:2d}  ARX te {rows[-3]['r2_fs_test']:.3f}  "
                  f"OE-u te {r[0]['r2_fs_test']:.3f} rho {r[0]['rho']:.3f}  OE-s te {r[1]['r2_fs_test']:.3f} "
                  f"rho {r[1]['rho']:.4f}  scipy/own cost {sc_cost / r[0]['cost_train']:.4f}", flush=True)
        np.savez(out / f"{cfg}_oe_theta_trajectories.npz", **store)

    prog = pd.DataFrame(rows)
    prog.to_csv(out / "oe_lag_progression.csv", index=False)
    best = prog.loc[prog.groupby(["config", "variant"])["r2_fs_train"].idxmax()]
    best.to_csv(out / "oe_best_per_variant.csv", index=False)
    print(best[["config", "variant", "lag", "r2_fs_train", "r2_fs_test", "r2_fs_total", "rho"]].to_string(index=False))
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
