"""S2 (Q1 plan): one-step (ARX-LS) vs free-run (OE-r) fitting with a known true system.

Plan: reports/2026-12-08-q1-strengthening-plan.md, Section S2 (and Amendment 1: fresh record 5000 samples).
Scenarios L-OE and L-EE, replicates 0-99 (same data seeds as S1), training block [0, floor(0.7 N)) of the
first N samples, scaled as in J; orders 2 and 5; SISO and SISO+u_k. ARX-LS by oe.arx_ls; OE-r by
oe_stable.lm_oe_stable from 5 starts (oe_stable.starts, seed = replicate), keeping the lowest training cost.
Both scored by the free run on the fresh record (G). One CSV per task (resumable).

  .venv\\Scripts\\python run_s2_synth_criterion.py --run-id run-20261208-51-s2-synth --workers 2
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import scipy

from run_reproduction import RESULTS_DIR, git_commit
from run_s1_synth_selection import CONFIGS, make_fold, rescale
from sidrepro import metrics, oe, oe_stable, synth

SCEN = ["L-OE", "L-EE"]
ORDERS = [2, 5]
N_RESTARTS = 5
FOLD = 3  # training block [0, floor(0.7 N))


def fresh_score(theta, g, n, uk):
    u, y = g.u, g.y
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        yh = oe.simulate(theta, u, y, n, uk)
    yt, yp = y[n:], yh[n:]
    ok = bool(np.all(np.isfinite(yp))) and float(np.max(np.abs(yp))) < 1e6
    return (metrics.r2(yt, yp) if ok else np.nan), (metrics.rmse(g.y_to_physical(yt), g.y_to_physical(yp)) if ok else np.nan), not ok


def run_task(task):
    s_name, rep, cfg, n, out = task
    path = out / "cells" / f"{s_name}_r{rep:03d}_{cfg}_n{n}.json"
    if path.exists():
        return path.name, 0.0
    t0 = time.perf_counter()
    s_idx = [s.name for s in synth.SCENARIOS].index(s_name)
    sc = synth.SCENARIOS[s_idx]
    k = synth.scales(sc)
    u_raw, y_raw, _ = synth.generate(sc, synth.data_seed(s_idx, rep), synth.N + synth.N_NEXT, k)
    f = make_fold(u_raw, y_raw, FOLD, s_name)
    uf, yf, _ = synth.generate(sc, synth.data_seed(s_idx, rep, fresh=True), synth.N_FRESH, k)
    g = rescale(f, uf, yf)
    uk = CONFIGS[cfg]
    u, y = f.u[:f.t_end], f.y[:f.t_end]
    th_arx = oe.arx_ls(u, y, n, uk)
    best = None
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for vt0 in oe_stable.starts(u, y, n, uk, N_RESTARTS, rep):
            fit = oe_stable.lm_oe_stable(u, y, n, uk, vt0)
            if best is None or fit.cost < best.cost:
                best = fit
    row = {"scenario": s_name, "replicate": rep, "config": cfg, "order": n,
           "rho_arx": oe.spectral_radius(th_arx, n), "rho_oer": oe.spectral_radius(best.theta, n),
           "oer_cost": float(best.cost)}
    for tag, th in (("arx", th_arx), ("oer", best.theta)):
        r2, rm, div = fresh_score(th, g, n, uk)
        row |= {f"G_{tag}": r2, f"rmse_fresh_{tag}": rm, f"diverged_{tag}": div}
        if n == 2:
            row[f"f_err_{tag}"] = float(np.linalg.norm(th[:2] - (-synth.F[1:])))
    row["seconds"] = round(time.perf_counter() - t0, 2)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, path)
    return path.name, row["seconds"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--replicates", type=int, default=100)
    args = ap.parse_args(argv)
    out = RESULTS_DIR / args.run_id
    (out / "cells").mkdir(parents=True, exist_ok=True)
    tasks = [(s, r, c, n, out) for s in SCEN for r in range(args.replicates) for c in CONFIGS for n in ORDERS]
    manifest = {"run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "design": "reports/2026-12-08-q1-strengthening-plan.md (S2, Amendment 1)", "tasks": len(tasks),
                "scenarios": {s: synth.scales(synth.BY_NAME[s]) for s in SCEN}, "orders": ORDERS,
                "n_restarts": N_RESTARTS, "fold": FOLD, "N_fresh": synth.N_FRESH, "git_commit": git_commit(),
                "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                "scipy": scipy.__version__, "pandas": pd.__version__}
    (out / "manifest_start.json").write_text(json.dumps(manifest, indent=2, default=float))
    print(f"{len(tasks)} tasks", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            fu.result()
            if i % 50 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    rows = [json.loads(p.read_text()) for p in sorted((out / "cells").glob("*.json"))]
    pd.DataFrame(rows).to_csv(out / "cells.csv", index=False)
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))


if __name__ == "__main__":
    main()
