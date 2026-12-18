"""Journal phase J, experiment J3: nonlinear NARX models trained on one-step vs simulation error.

Plan (fixed before any fit): reports/2026-12-03-journal-experiment-plan.md, section J3.

For every well, fold, configuration and lag n in the grid, on the fold's training block:
  MLP-OSA   one hidden tanh layer (H units), L-BFGS on the one-step loss (T = 1), Glorot init
            from the seed;
  MLP-SIM   the same network trained on the truncated simulation loss (T = 30, stride 10),
            started from the MLP-OSA weights of the same seed and hyperparameters;
  POLY-OSA  degree-2 polynomial NARX, ridge solution of the one-step loss (deterministic);
  POLY-SIM  the same map trained on the truncated simulation loss, started from POLY-OSA.
Hyperparameter grids: MLP H in {8, 16}, alpha = 1e-4; POLY alpha in {1e-5, 1e-3}.
Seeds 0..9 for the MLPs (initial weights). Scores as in run_j1_regressors.py.

  .venv\\Scripts\\python run_j3_simnet.py --run-id run-20261203-32-j3-simnet --workers 10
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
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import scipy

from run_j1_regressors import DEFAULT_LAGS, DEFAULT_SEEDS, score_block
from run_reproduction import CONFIGS, RESULTS_DIR, git_commit, parse_lags
from sidrepro import data, simnet, wells

MLP_H = (8, 16)
MLP_ALPHAS = (1e-4,)
ALPHAS = (1e-5, 1e-3)  # polynomial NARX
MAXITER = 2000


def n_features(n: int, m: int, uk: bool) -> int:
    return n * (1 + m) + (m if uk else 0)


def run_cell(task):
    well, fold, cfg, family, seed, lags, out = task
    tag = f"{wells.SHORT[well]}_f{fold}_{cfg}_{family}" + (f"_s{seed}" if family == "MLP" else "")
    path = out / "cells" / f"{tag}.csv"
    if path.exists():
        return path.name, 0.0
    rec = pd.read_pickle(out / "records" / f"{wells.SHORT[well]}.pkl")
    input_set, uk = CONFIGS[cfg]
    f = wells.make_fold(rec, well, fold, input_set)
    u, y = f.u[:f.t_end], f.y[:f.t_end]
    m = f.u.shape[1]
    rows, t_cell = [], time.perf_counter()
    base0 = {"well": wells.SHORT[well], "fold": fold, "config": cfg}
    for n in lags:
        d = n_features(n, m, uk)
        grid = [(H, a) for H in MLP_H for a in MLP_ALPHAS] if family == "MLP" else [(0, a) for a in ALPHAS]
        for H, alpha in grid:
            hp = {"lag": n, "H": H, "alpha": alpha, "seed": seed if family == "MLP" else -1}
            if family == "MLP":
                net = simnet.MLP(d, H, np.random.default_rng(seed))
                t0 = time.perf_counter()
                w_osa, info0 = simnet.train(net, u, y, n, uk, T=1, alpha=alpha, maxiter=MAXITER)
                t_osa = time.perf_counter() - t0
            else:
                net = simnet.Poly2(d)
                t0 = time.perf_counter()
                w_osa = simnet.poly_ridge_osa(net, u, y, n, uk, alpha)
                info0, t_osa = {"loss": np.nan, "nit": 0, "status": 0, "blowups": 0}, time.perf_counter() - t0
            row = base0 | hp | {"model": f"{family}-OSA", "loss": info0["loss"], "nit": info0["nit"],
                                "status": info0["status"], "seconds": round(t_osa, 2)}
            for b in ("train", "val", "test"):
                row |= score_block(simnet.Fitted(net), f, n, uk, b)
            rows.append(row)
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w_sim, info = simnet.train(net, u, y, n, uk, T=simnet.SIM_T, alpha=alpha, w0=w_osa, maxiter=MAXITER)
            row = base0 | hp | {"model": f"{family}-SIM", "loss0": info["loss0"], "loss": info["loss"],
                                "nit": info["nit"], "status": info["status"], "blowups": info["blowups"],
                                "windows": info["windows"], "seconds": round(time.perf_counter() - t0, 2)}
            for b in ("train", "val", "test"):
                row |= score_block(simnet.Fitted(net), f, n, uk, b)
            rows.append(row)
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
    ap.add_argument("--families", nargs="+", default=["MLP", "POLY"], choices=["MLP", "POLY"])
    ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    ap.add_argument("--lags", default=DEFAULT_LAGS)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)
    lags, seeds = parse_lags(args.lags), parse_lags(args.seeds)
    by_short = {v: k for k, v in wells.SHORT.items()}
    out = RESULTS_DIR / args.run_id
    for dd in ("cells", "records"):
        (out / dd).mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "settings": vars(args) | {"lags": lags, "seeds": seeds},
        "design": "reports/2026-12-03-journal-experiment-plan.md (J3)",
        "mlp_H": MLP_H, "mlp_alphas": MLP_ALPHAS, "poly_alphas": ALPHAS, "maxiter": MAXITER, "sim_T": simnet.SIM_T, "sim_stride": simnet.SIM_STRIDE,
        "data_file": str(data.DEFAULT_XLSX.relative_to(data.REPO_ROOT)), "data_sha256": data.sha256(data.DEFAULT_XLSX),
        "git_commit": git_commit(), "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
    }
    df = wells.load_all()
    for w in args.wells:
        wells.well_record(df, by_short[w]).to_pickle(out / "records" / f"{w}.pkl")
    mfile = out / "manifest.json"
    prev = json.loads(mfile.read_text()) if mfile.exists() else []
    mfile.write_text(json.dumps(prev + [manifest], indent=2, default=str))
    tasks = []
    for fam in args.families:
        for w, fo, c in itertools.product(args.wells, args.folds, args.configs):
            for s in (seeds if fam == "MLP" else [-1]):
                tasks.append((by_short[w], fo, c, fam, s, lags, out))
    tasks.sort(key=lambda t: (t[3] != "POLY", "miso" not in t[2]))  # slow polynomial MISO cells first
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
