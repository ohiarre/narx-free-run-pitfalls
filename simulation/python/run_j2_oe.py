"""Journal phase J, experiment J2: ARX vs output-error with a stable-by-construction denominator.

Plan (fixed before any fit): reports/2026-12-03-journal-experiment-plan.md, section J2.

For every well, fold, configuration and lag n in the grid, on the fold's training block:
  ARX        least squares on the one-step error (with intercept);
  OE-s-rej   the phase 4 extension's OE-s (sidrepro.oe.lm_oe, stable=True: a step is rejected if
             it leaves the stable region), started at ARX; kept for comparison only;
  OE-r       sidrepro.oe_stable: reflection-coefficient parametrisation with every pole in
             |z| < 0.995, R restarts (restart 0 = ARX projected into that set; restarts 1..R-1
             random); the reported OE-r model is the restart with the lowest training cost.
Scores: free-run R2 / RMSE on train, validation and test blocks as in run_j1_regressors.py.
Selection (lag by validation R2) is done by analyse_journal.py.

  .venv\\Scripts\\python run_j2_oe.py --run-id run-20261203-31-j2-oe --workers 10
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per worker: parallelism comes from the process pool

import argparse
import itertools
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import scipy

from run_j1_regressors import DEFAULT_LAGS
from run_reproduction import CONFIGS, RESULTS_DIR, git_commit, parse_lags
from sidrepro import data, oe, oe_stable, wells
from sidrepro.metrics import r2, rmse

N_RESTARTS = 20


def scores(theta, f: wells.Fold, n: int, uk: bool) -> dict:
    row = {}
    for b in ("train", "val", "test"):
        u, y, lo, hi = wells.block_slice(f, b, n)
        yh = oe.simulate(theta, u, y, n, uk)
        yt, yp = y[lo:hi], yh[lo:hi]
        ok = bool(np.all(np.isfinite(yp))) and np.max(np.abs(yp)) < 1e6
        row[f"r2_{b}"] = r2(yt, yp) if ok else np.nan
        row[f"rmse_{b}_sm3d"] = rmse(f.y_to_physical(yt), f.y_to_physical(yp)) if ok else np.nan
        row[f"diverged_{b}"] = not ok
    return row


def run_cell(task):
    well, fold, cfg, lags, n_restarts, out = task
    path = out / "cells" / f"{wells.SHORT[well]}_f{fold}_{cfg}.csv"
    if path.exists():
        return path.name, 0.0
    rec = pd.read_pickle(out / "records" / f"{wells.SHORT[well]}.pkl")
    input_set, uk = CONFIGS[cfg]
    f = wells.make_fold(rec, well, fold, input_set)
    u, y = f.u[:f.t_end], f.y[:f.t_end]
    rows, t_cell = [], time.perf_counter()
    base0 = {"well": wells.SHORT[well], "fold": fold, "config": cfg}
    for n in lags:
        base = base0 | {"lag": n}
        th0 = oe.arx_ls(u, y, n, uk)
        rho0 = oe.spectral_radius(th0, n)
        sim0 = oe.simulate(th0, u, y, n, uk)
        rows.append(base | {"variant": "ARX", "restart": -1,
                            "cost_train": 0.5 * float(np.sum((y[n:] - sim0[n:]) ** 2)),
                            "rho": rho0, **scores(th0, f, n, uk)})
        # Old OE-s (step rejection), only defined from a stable start.
        if rho0 < 1:
            t0 = time.perf_counter()
            fr = oe.lm_oe(u, y, n, uk, stable=True, theta0=th0)
            rows.append(base | {"variant": "OE-s-rej", "restart": -1, "cost_train": fr.cost, "rho": fr.rho,
                                "status": fr.status, "seconds": round(time.perf_counter() - t0, 2),
                                **scores(fr.theta, f, n, uk)})
        # New OE-r: R restarts in the reflection parametrisation.
        seed = 1000 * fold + n  # deterministic per cell; the restart draws do not depend on the well
        for r, vt0 in enumerate(oe_stable.starts(u, y, n, uk, n_restarts, seed)):
            t0 = time.perf_counter()
            fit = oe_stable.lm_oe_stable(u, y, n, uk, vt0)
            rows.append(base | {"variant": "OE-r", "restart": r, "cost0": fit.cost0, "cost_train": fit.cost,
                                "rho": fit.rho, "max_abs_kappa": fit.max_abs_kappa, "status": fit.status,
                                "iterations": fit.iterations, "fp_rejections": fit.fp_rejections,
                                "start_exact_stable": oe_stable.schur_stable_exact(oe_stable.theta_of(vt0, n)[:n]),
                                "end_exact_stable": oe_stable.schur_stable_exact(fit.theta[:n]),
                                "seconds": round(time.perf_counter() - t0, 2), **scores(fit.theta, f, n, uk)})
            np.save(out / "theta" / f"{wells.SHORT[well]}_f{fold}_{cfg}_lag{n}_r{r}.npy", fit.theta)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path.name, time.perf_counter() - t_cell


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--wells", nargs="+", default=list(wells.SHORT.values()))
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--lags", default=DEFAULT_LAGS)
    ap.add_argument("--restarts", type=int, default=N_RESTARTS)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)
    lags = parse_lags(args.lags)
    by_short = {v: k for k, v in wells.SHORT.items()}
    out = RESULTS_DIR / args.run_id
    for d in ("cells", "records", "theta"):
        (out / d).mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "settings": vars(args) | {"lags": lags}, "design": "reports/2026-12-03-journal-experiment-plan.md (J2)",
        "rho_max": oe_stable.RHO_MAX, "kappa_max": oe_stable.KAPPA_MAX, "kappa_clip": oe_stable.KAPPA_CLIP,
        "restart_kappa": oe_stable.RESTART_KAPPA,
        "lm": {"lambda0": oe.LM_LAMBDA0, "up": oe.LM_UP, "down": oe.LM_DOWN, "lambda_max": oe.LM_LAMBDA_MAX,
               "ftol": oe.LM_FTOL, "maxit": oe.LM_MAXIT},
        "data_file": str(data.DEFAULT_XLSX.relative_to(data.REPO_ROOT)), "data_sha256": data.sha256(data.DEFAULT_XLSX),
        "git_commit": git_commit(), "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
    }
    df = wells.load_all()
    for w in args.wells:
        rec = wells.well_record(df, by_short[w])
        rec.to_pickle(out / "records" / f"{w}.pkl")
    mfile = out / "manifest.json"
    prev = json.loads(mfile.read_text()) if mfile.exists() else []
    mfile.write_text(json.dumps(prev + [manifest], indent=2, default=str))
    # Largest cells (long lags, MISO) are not separable here; order by input count.
    tasks = [(by_short[w], fo, c, lags, args.restarts, out)
             for c, w, fo in itertools.product(sorted(args.configs, key=lambda c: "miso" not in c),
                                               args.wells, args.folds)]
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fu in as_completed([ex.submit(run_cell, t) for t in tasks]):
            name, sec = fu.result()
            done += 1
            print(f"[{datetime.now():%H:%M:%S}] {done}/{len(tasks)} {name} ({sec:.0f}s)", flush=True)
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    mfile.write_text(json.dumps(prev + [manifest], indent=2, default=str))


if __name__ == "__main__":
    main()
