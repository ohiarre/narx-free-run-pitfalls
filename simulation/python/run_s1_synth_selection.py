"""S1 (Q1 plan): selection optimism with a known true system.

Plan: reports/2026-12-08-q1-strengthening-plan.md, Section S1 (committed before this script ran).
One task = (scenario, replicate, fold, configuration, family): the family is fitted at the six lags as in
run_j1_regressors.run_cell and every fitted model is scored (free run, J plan Section 3) on the validation,
test and next blocks and, for stationary scenarios, on the fresh record. One CSV per task (resumable).

  .venv\\Scripts\\python run_s1_synth_selection.py --run-id run-20261208-50-s1-synth --workers 6
  .venv\\Scripts\\python run_s1_synth_selection.py --run-id pilot --timing-only --replicates 1 --folds 1
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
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
import sklearn
from sklearn.model_selection import KFold, RandomizedSearchCV

from run_j1_regressors import score_block
from run_reproduction import RESULTS_DIR, git_commit
from sidrepro import narx, regressors, synth, wells

FAMILIES = ["LinReg", "PolyReg", "KNN", "DecisionTree"]
LAGS = [2, 3, 5, 8, 13, 20]
CONFIGS = {"siso": False, "siso_uk": True}
N_ITER = 10


def make_fold(u_raw, y_raw, fold, name):
    """A wells.Fold over the extended record (N + N_NEXT); bounds of the J plan on the first N samples."""
    t, v, e = wells.fold_bounds(synth.N, fold)
    umin, umax = u_raw[:t].min(), u_raw[:t].max()
    ymin, ymax = y_raw[:t].min(), y_raw[:t].max()
    u = ((u_raw - umin) / (umax - umin)).reshape(-1, 1)
    return wells.Fold(name, fold, "siso", np.arange(len(y_raw)), u_raw.reshape(-1, 1), y_raw, u,
                      (y_raw - ymin) / (ymax - ymin), t, v, e, float(ymin), float(ymax))


def rescale(f: wells.Fold, u_raw, y_raw) -> wells.Fold:
    """Another record with the scaling of fold f, as one 'test' block over all of it."""
    umin = f.u_raw[:f.t_end].min()
    umax = f.u_raw[:f.t_end].max()
    u = ((u_raw - umin) / (umax - umin)).reshape(-1, 1)
    y = (y_raw - f.y_min) / (f.y_max - f.y_min)
    return dataclasses.replace(f, u_raw=u_raw.reshape(-1, 1), y_raw=y_raw, u=u, y=y, dates=np.arange(len(y)),
                               t_end=0, v_end=0, e_end=len(y))


def run_task(task):
    s_name, rep, fold, cfg, fam, out, timing_only = task
    path = out / "cells" / f"{s_name}_r{rep:03d}_f{fold}_{cfg}_{fam}.csv"
    if path.exists():
        return path.name, 0.0
    t_cell = time.perf_counter()
    s_idx = [s.name for s in synth.SCENARIOS].index(s_name)
    sc = synth.SCENARIOS[s_idx]
    k = synth.scales(sc)
    u_raw, y_raw, _ = synth.generate(sc, synth.data_seed(s_idx, rep), synth.N + synth.N_NEXT, k)
    f = make_fold(u_raw, y_raw, fold, s_name)
    e_next = wells.fold_bounds(synth.N, fold + 1)[2] if fold < 3 else synth.N + synth.N_NEXT
    g_next = dataclasses.replace(f, v_end=f.e_end, e_end=e_next)
    g_fresh = None
    if not sc.drift and not timing_only:
        uf, yf, _ = synth.generate(sc, synth.data_seed(s_idx, rep, fresh=True), synth.N_FRESH, k)
        g_fresh = rescale(f, uf, yf)
    uk = CONFIGS[cfg]
    rows = []
    for n in LAGS:
        est, dist = regressors.make(fam, seed=rep)
        Phi, target = narx.lag_matrix(f.u[:f.t_end], f.y[:f.t_end], n, uk)
        search = RandomizedSearchCV(est, dist, n_iter=N_ITER, scoring="r2", cv=KFold(5, shuffle=True, random_state=rep),
                                    random_state=rep, n_jobs=1, refit=True)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(Phi, target)
        m = search.best_estimator_
        row = {"scenario": s_name, "replicate": rep, "fold": fold, "config": cfg, "model": fam, "lag": n,
               "fit_seconds": round(time.perf_counter() - t0, 3)}
        if timing_only:  # training block only; its free-run cost per step sizes the fresh-record scoring
            t1 = time.perf_counter()
            row |= score_block(m, f, n, uk, "train")
            row["train_score_seconds_per_step"] = (time.perf_counter() - t1) / (f.t_end - n)
        else:
            for b in ("val", "test"):
                row |= score_block(m, f, n, uk, b)
            row |= {kk.replace("test", "next"): vv for kk, vv in score_block(m, g_next, n, uk, "test").items()}
            if g_fresh is not None:
                t1 = time.perf_counter()
                row |= {kk.replace("test", "fresh"): vv for kk, vv in score_block(m, g_fresh, n, uk, "test").items()}
                row["fresh_seconds"] = round(time.perf_counter() - t1, 3)
        row["best_params"] = json.dumps({a: (b if isinstance(b, (int, float, str, bool, type(None))) else str(b))
                                         for a, b in search.best_params_.items()})
        rows.append(row)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path.name, time.perf_counter() - t_cell


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--replicates", type=int, default=100)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--scenarios", nargs="+", default=[s.name for s in synth.SCENARIOS])
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args(argv)
    out = RESULTS_DIR / args.run_id
    (out / "cells").mkdir(parents=True, exist_ok=True)
    tasks = [(s, r, fo, c, fam, out, args.timing_only) for s in args.scenarios for r in range(args.replicates)
             for fo in args.folds for c in CONFIGS for fam in FAMILIES]
    manifest = {"run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "design": "reports/2026-12-08-q1-strengthening-plan.md (S1)", "tasks": len(tasks),
                "scenarios": {s: dataclasses.asdict(synth.BY_NAME[s]) | synth.scales(synth.BY_NAME[s]) for s in args.scenarios},
                "F": synth.F.tolist(), "B": synth.B.tolist(), "N": synth.N, "N_next": synth.N_NEXT,
                "N_fresh": synth.N_FRESH, "burn": synth.BURN, "families": FAMILIES, "lags": LAGS, "n_iter": N_ITER,
                "git_commit": git_commit(), "python": sys.version, "platform": platform.platform(),
                "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                "sklearn": sklearn.__version__, "timing_only": args.timing_only}
    (out / "manifest_start.json").write_text(json.dumps(manifest, indent=2, default=float))
    print(f"{len(tasks)} tasks", flush=True)
    secs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            name, s = fu.result()
            secs.append(s)
            if args.timing_only or i % 100 == 0:
                print(f"{i}/{len(tasks)} {name} {s:.1f}s", flush=True)
    manifest |= {"finished": datetime.now().isoformat(timespec="seconds"), "task_seconds_sum": round(sum(secs), 1)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))


if __name__ == "__main__":
    main()
