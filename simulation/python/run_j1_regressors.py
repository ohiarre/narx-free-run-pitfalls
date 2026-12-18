"""Journal phase J, experiment J1: the nine regressors under a train/validation/test protocol.

Plan (fixed before any fit): reports/2026-12-03-journal-experiment-plan.md, section J1.

For every well, fold, configuration, regressor, seed and lag n in the grid:
  1. lag matrix of the fold's training block (Eqs. 1-3 of the paper);
  2. RandomizedSearchCV on it (R2 of the one-step prediction, KFold(5, shuffle, seed),
     n_iter candidates, random_state = seed), refit on the whole training block;
  3. free-run R2 / RMSE on the training block (from its start), on the validation block and on
     the test block (each started at the block origin with measured initial conditions,
     sidrepro.wells.block_slice); for LinReg and PolyReg also the same scores under the
     authors' delayed free run (D2, diagnostic).
Selection is done afterwards by analyse_journal.py; this script never looks at test scores.

One CSV per (well, fold, configuration, regressor, seed) under
simulation/results/<run-id>/cells/, written when all its lags are done, so a stopped run
resumes by skipping finished cells.

  .venv\\Scripts\\python run_j1_regressors.py --run-id run-20261203-30-j1-regressors --workers 10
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
import sklearn
from sklearn.model_selection import KFold, RandomizedSearchCV

from run_reproduction import CONFIGS, RESULTS_DIR, git_commit, parse_lags
from sidrepro import data, narx, regressors, wells
from sidrepro.metrics import r2, rmse

DEFAULT_LAGS = "2,3,5,8,13,20"
DEFAULT_SEEDS = "0-9"
# Plan section 3: a free run that becomes non-finite or exceeds 1e6 (scaled units) is diverged.
# Fix 2026-12-06: runs 30 and 32 were scored with the non-finite test only (narx.predict_fs sets NaN
# only above 1e12); the affected cells were re-run with this rule in runs 35 and 36. Same rule as
# run_j2_oe.scores.
DIVERGED_ABS = 1e6


def score_block(model, f: wells.Fold, n: int, uk: bool, block: str, delayed: bool = False) -> dict:
    u, y, lo, hi = wells.block_slice(f, block, n)
    sim = narx.predict_fs_delayed if delayed else narx.predict_fs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yh = sim(model, u, y, n, uk)
    yt, yp = y[lo:hi], yh[lo:hi]
    ok = bool(np.all(np.isfinite(yp))) and float(np.max(np.abs(yp))) < DIVERGED_ABS
    tag = f"{block}_d2" if delayed else block
    return {f"r2_{tag}": r2(yt, yp) if ok else np.nan,
            f"rmse_{tag}_sm3d": rmse(f.y_to_physical(yt), f.y_to_physical(yp)) if ok else np.nan,
            f"diverged_{tag}": not ok}


def run_cell(task) -> tuple[str, float]:
    well, fold, cfg, name, seed, lags, n_iter, out, timing_only = task
    path = out / "cells" / f"{wells.SHORT[well]}_f{fold}_{cfg}_{name}_s{seed}.csv"
    if path.exists():
        return str(path.name), 0.0
    rec = pd.read_pickle(out / "records" / f"{wells.SHORT[well]}.pkl")
    input_set, uk = CONFIGS[cfg]
    f = wells.make_fold(rec, well, fold, input_set)
    rows, t_cell = [], time.perf_counter()
    for n in lags:
        est, dist = regressors.make(name, seed=seed)
        Phi, target = narx.lag_matrix(f.u[:f.t_end], f.y[:f.t_end], n, uk)
        search = RandomizedSearchCV(est, dist, n_iter=n_iter, scoring="r2",
                                    cv=KFold(5, shuffle=True, random_state=seed),
                                    random_state=seed, n_jobs=1, refit=True)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(Phi, target)
        t_fit = time.perf_counter() - t0
        model = search.best_estimator_
        row = {"well": wells.SHORT[well], "fold": fold, "config": cfg, "model": name, "seed": seed, "lag": n,
               "n_train": f.t_end, "n_val": f.v_end - f.t_end, "n_test": f.e_end - f.v_end,
               "cv_best_r2_osa": search.best_score_}
        for b in (("train",) if timing_only else ("train", "val", "test")):
            row |= score_block(model, f, n, uk, b)
        if name in ("LinReg", "PolyReg") and not timing_only:
            for b in ("val", "test"):
                row |= score_block(model, f, n, uk, b, delayed=True)
        row["fit_seconds"] = round(t_fit, 2)
        row["cell_seconds_so_far"] = round(time.perf_counter() - t_cell, 2)
        row["best_params"] = json.dumps({k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                         for k, v in search.best_params_.items()})
        rows.append(row)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)
    return str(path.name), time.perf_counter() - t_cell


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--wells", nargs="+", default=list(wells.SHORT.values()))
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--models", nargs="+", default=regressors.MODEL_NAMES, choices=regressors.MODEL_NAMES)
    ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    ap.add_argument("--lags", default=DEFAULT_LAGS)
    ap.add_argument("--n-iter", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--timing-only", action="store_true",
                    help="fit and score the training block only (timing pilot; no validation/test scores)")
    args = ap.parse_args(argv)
    lags, seeds = parse_lags(args.lags), parse_lags(args.seeds)
    by_short = {v: k for k, v in wells.SHORT.items()}
    out = RESULTS_DIR / args.run_id
    (out / "cells").mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "settings": vars(args) | {"lags": lags, "seeds": seeds},
        "design": "reports/2026-12-03-journal-experiment-plan.md (J1)",
        "fold_cuts": wells.FOLD_CUTS, "min_record": wells.MIN_RECORD,
        "data_file": str(data.DEFAULT_XLSX.relative_to(data.REPO_ROOT)), "data_sha256": data.sha256(data.DEFAULT_XLSX),
        "git_commit": git_commit(), "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
    }
    (out / "records").mkdir(exist_ok=True)
    df = wells.load_all()
    for w in args.wells:
        rec = wells.well_record(df, by_short[w])
        rec.to_pickle(out / "records" / f"{w}.pkl")
        manifest.setdefault("records", {})[w] = {"days": len(rec), "first": str(rec.DATEPRD.iloc[0].date()),
                                                 "last": str(rec.DATEPRD.iloc[-1].date())}
    mfile = out / "manifest.json"
    prev = json.loads(mfile.read_text()) if mfile.exists() else []
    mfile.write_text(json.dumps(prev + [manifest], indent=2, default=str))

    # Most expensive models first, so the pool stays busy at the end.
    order = {"MLP": 0, "GradientBoosting": 1, "SVM": 2, "RandomForest": 3, "ExtraTrees": 4,
             "KNN": 5, "DecisionTree": 6, "PolyReg": 7, "LinReg": 8}
    tasks = [(by_short[w], fo, c, m, s, lags, args.n_iter, out, args.timing_only)
             for m, w, fo, c, s in itertools.product(sorted(args.models, key=order.get), args.wells,
                                                     args.folds, args.configs, seeds)]
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_cell, t) for t in tasks]
        for fu in as_completed(futs):
            name, sec = fu.result()
            done += 1
            print(f"[{datetime.now():%H:%M:%S}] {done}/{len(tasks)} {name} ({sec:.0f}s)", flush=True)
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    mfile.write_text(json.dumps(prev + [manifest], indent=2, default=str))


if __name__ == "__main__":
    main()
