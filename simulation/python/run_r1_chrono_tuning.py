"""Revision R1: the nine regressors with hyperparameters tuned on chronological inner folds.

Plan (fixed before any scored run): reports/2026-12-17-revision-plan.md, section R1.

Identical to experiment J1 (run_j1_regressors.py) in data, outer folds, configurations, regressors,
search spaces, seeds, lag grid and candidate lists, except for the hyperparameter tuning:

  J1   RandomizedSearchCV: KFold(5, shuffle=True) on the training lag matrix, one-step R2.
  R1   the same 10 candidates (sklearn ParameterSampler(dist, 10, random_state=seed), the list that
       RandomizedSearchCV(random_state=seed) draws), each scored on three chronological inner folds of
       the outer training block [0, t):
           c_j = floor(j * t / 4), j = 0..4;  inner fold j = 1, 2, 3: fit on [0, c_j), score [c_j, c_{j+1})
       under two criteria, from the same inner fits:
           osa  mean over the inner folds of the one-step R2 on the inner validation block;
           fr   mean over the inner folds of the free-run R2 on the inner validation block (started from
                the measured outputs that precede it), a diverged free run scoring -inf.
       A candidate whose fit or inner scoring fails on an inner fold scores -inf (RandomizedSearchCV:
       error_score=nan, ranked last). Highest mean wins; ties and an all -inf list -> first candidate in sampler order.
       The winner of each criterion is refitted on the whole outer training block and scored by free
       run on the outer training, validation and test blocks (as J1, run_j1_regressors.score_block).
Scaling is the outer fold's (fitted on the outer training block), as in J1.
Selection of lag and regressor on the outer validation block is done afterwards by
analyse_revision.py; this script never uses validation or test scores for any choice.

One CSV per (well, fold, configuration, regressor, seed) under simulation/results/<run-id>/cells/,
two rows per lag (tuning = osa, fr), written when all lags are done; a stopped run resumes.

  .venv\\Scripts\\python run_r1_chrono_tuning.py --run-id run-20261217-64-r1-chrono-tuning --workers 8
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

from run_j1_regressors import DEFAULT_LAGS, DEFAULT_SEEDS, DIVERGED_ABS, score_block
from run_reproduction import CONFIGS, RESULTS_DIR, git_commit, parse_lags
from sidrepro import data, narx, regressors, wells
from sidrepro.metrics import r2

N_INNER = 3          # inner folds; the training block is cut in N_INNER + 1 equal parts
TUNINGS = ("osa", "fr")


def inner_cuts(t: int) -> list[int]:
    return [int(np.floor(j * t / (N_INNER + 1))) for j in range(N_INNER + 2)][:N_INNER + 1] + [t]


def inner_scores(model, f: wells.Fold, n: int, uk: bool, s: int, e: int) -> tuple[float, float]:
    """(one-step R2, free-run R2) of a fitted model on [s, e) of the fold's scaled data; s >= n."""
    a = s - n
    u, y = f.u[a:e], f.y[a:e]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yo = narx.predict_osa(model, u, y, n, uk)[n:]
        yf = narx.predict_fs(model, u, y, n, uk)[n:]
    yt = y[n:]
    osa = r2(yt, yo) if np.all(np.isfinite(yo)) else -np.inf
    ok = bool(np.all(np.isfinite(yf))) and float(np.max(np.abs(yf))) < DIVERGED_ABS
    return osa, (r2(yt, yf) if ok else -np.inf)


def tune(est, cands: list[dict], f: wells.Fold, n: int, uk: bool) -> tuple[np.ndarray, int, int]:
    """Mean inner-fold scores, array (len(cands), 2) for (osa, fr), and the numbers of failed fits and of
    failed scorings (a ValueError at prediction time, e.g. KNN asked for more neighbours than it was fitted
    on: sklearn accepts that at fit time and raises in predict; fix 2026-12-17, plan amendment)."""
    c = inner_cuts(f.t_end)
    assert c[1] > n + 1, f"inner training block too short for lag {n}: cuts {c}"
    sc = np.zeros((len(cands), 2))
    failed = failed_scores = 0
    for i, p in enumerate(cands):
        per = []
        for j in range(1, N_INNER + 1):
            Phi, target = narx.lag_matrix(f.u[:c[j]], f.y[:c[j]], n, uk)
            m = clone(est).set_params(**p)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(Phi, target)
            except Exception:  # noqa: BLE001 - e.g. KNN with more neighbours than samples
                failed += 1
                per.append((-np.inf, -np.inf))
                continue
            try:
                per.append(inner_scores(m, f, n, uk, c[j], c[j + 1]))
            except ValueError:
                failed_scores += 1
                per.append((-np.inf, -np.inf))
        sc[i] = np.mean(np.array(per), axis=0)  # any -inf -> -inf
    sc[np.isnan(sc)] = -np.inf  # e.g. a constant inner block (zero variance): no information, ranked last
    return sc, failed, failed_scores


def first_argmax(x: np.ndarray) -> int:
    return int(np.argmax(x)) if np.any(np.isfinite(x)) else 0  # np.argmax returns the first maximum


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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # ParameterSampler warns when the grid has < n_iter points
            cands = list(ParameterSampler(dist, n_iter=n_iter, random_state=seed))
        t0 = time.perf_counter()
        sc, failed, failed_scores = tune(est, cands, f, n, uk)
        t_tune = time.perf_counter() - t0
        winners = {tu: first_argmax(sc[:, k]) for k, tu in enumerate(TUNINGS)}
        fitted = {}
        Phi, target = narx.lag_matrix(f.u[:f.t_end], f.y[:f.t_end], n, uk)
        for tu in TUNINGS:
            i = winners[tu]
            if i not in fitted:
                m = clone(est).set_params(**cands[i])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(Phi, target)
                fitted[i] = m
            row = {"well": wells.SHORT[well], "fold": fold, "config": cfg, "model": name, "seed": seed, "lag": n,
                   "tuning": tu, "n_train": f.t_end, "n_val": f.v_end - f.t_end, "n_test": f.e_end - f.v_end,
                   "inner_cuts": "/".join(map(str, inner_cuts(f.t_end))), "n_candidates": len(cands),
                   "candidate": i, "same_candidate_both": winners["osa"] == winners["fr"],
                   "inner_osa_r2": sc[i, 0], "inner_fr_r2": sc[i, 1], "inner_failed_fits": failed,
                   "inner_failed_scores": failed_scores}
            for b in (("train",) if timing_only else ("train", "val", "test")):
                row |= score_block(fitted[i], f, n, uk, b)
            row["tune_seconds"] = round(t_tune, 2)
            row["cell_seconds_so_far"] = round(time.perf_counter() - t_cell, 2)
            row["best_params"] = json.dumps({k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                             for k, v in cands[i].items()})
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
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timing-only", action="store_true",
                    help="tune and score the outer training block only (timing pilot; no validation/test scores)")
    args = ap.parse_args(argv)
    lags, seeds = parse_lags(args.lags), parse_lags(args.seeds)
    by_short = {v: k for k, v in wells.SHORT.items()}
    out = RESULTS_DIR / args.run_id
    (out / "cells").mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "settings": vars(args) | {"lags": lags, "seeds": seeds, "n_inner": N_INNER, "tunings": TUNINGS,
                                  "diverged_abs": DIVERGED_ABS},
        "design": "reports/2026-12-17-revision-plan.md (R1)",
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
