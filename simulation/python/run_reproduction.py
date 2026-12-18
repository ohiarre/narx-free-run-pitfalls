"""Lag x regressor x RandomizedSearchCV pipeline of the paper's Fig. 2.

For every input configuration, regressor and lag order n in the grid:
  1. build the lag matrix of the training block (Eqs. 1-3);
  2. tune hyperparameters with RandomizedSearchCV (scoring R2 on one-step-ahead
     targets, RepeatedKFold CV), refit on the whole training block;
  3. compute OSA and free-run (FS) R2 on the training block and on the total record.
Per regressor the lag with the highest FS R2 on the training block is kept
(paper Section 3.7). Results are appended to CSV as they are produced, so an
interrupted run can be resumed with the same --run-id.

Example (PowerShell, from simulation/python):
  .venv\\Scripts\\python run_reproduction.py --run-id run-20261022-01-arx-narx --models LinReg PolyReg
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import KFold, RandomizedSearchCV, RepeatedKFold

from sidrepro import data, narx, regressors
from sidrepro.metrics import r2, rmse

CONFIGS = {  # name -> (input set, current-time input u_k)
    "siso": ("SISO", False),
    "siso_uk": ("SISO", True),
    "miso": ("MISO", False),
    "miso_uk": ("MISO", True),
}
RESULTS_DIR = data.REPO_ROOT / "simulation" / "results"


def parse_lags(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(t) for t in text.split(",")]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=data.REPO_ROOT, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "simulation/python"], capture_output=True,
                               text=True, cwd=data.REPO_ROOT).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001 - provenance only
        return "unknown"


def make_cv(folds: int, repeats: int):
    if repeats == 1:
        return KFold(n_splits=folds, shuffle=True, random_state=regressors.CV_SEED)
    return RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=regressors.CV_SEED)


def safe(fn, *a):
    try:
        v = fn(*a)
        return v if np.isfinite(v) else np.nan
    except ValueError:  # non-finite predictions from a diverging free-run
        return np.nan


def run_one(ds: data.Dataset, uk: bool, name: str, n: int, args) -> tuple[dict, np.ndarray, np.ndarray]:
    est, dist = regressors.make(name)
    nt = ds.n_train
    Phi, target = narx.lag_matrix(ds.u[:nt], ds.y[:nt], n, uk)
    search = RandomizedSearchCV(est, dist, n_iter=args.n_iter, scoring="r2",
                                cv=make_cv(args.cv_folds, args.cv_repeats),
                                random_state=regressors.ESTIMATOR_SEED, n_jobs=args.n_jobs, refit=True)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(Phi, target)
    t_fit = time.perf_counter() - t0
    model = search.best_estimator_
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_osa = narx.predict_osa(model, ds.u, ds.y, n, uk)
        # Free-run over the total record. Its first n_train samples are exactly the
        # free-run of the training block (same initial conditions and inputs),
        # so the training FS score is read from the same trajectory.
        fs = narx.predict_fs if args.fs == "correct" else narx.predict_fs_delayed
        y_fs = fs(model, ds.u, ds.y, n, uk)
    row = {
        "model": name, "lag": n, "n_features": Phi.shape[1],
        "cv_best_r2_osa": search.best_score_,
        "r2_osa_train": safe(r2, ds.y[:nt], y_osa[:nt]),
        "r2_osa_total": safe(r2, ds.y, y_osa),
        "r2_fs_train": safe(r2, ds.y[:nt], y_fs[:nt]),
        "r2_fs_test": safe(r2, ds.y[nt:], y_fs[nt:]),
        "r2_fs_total": safe(r2, ds.y, y_fs),
        "rmse_fs_total_scaled": safe(rmse, ds.y, y_fs),
        "rmse_fs_total_sm3d": safe(rmse, ds.y_raw, ds.y_to_physical(y_fs)),
        "fit_seconds": round(t_fit, 2),
        "best_params": json.dumps({k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                   for k, v in search.best_params_.items()}),
    }
    return row, y_osa, y_fs


def acquire_run_lock(out):
    """Exclusive OS lock on <out>/.lock, so two processes never append to one run (added 2026-10-24)."""
    f = open(out / ".lock", "a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--models", nargs="+", default=regressors.MODEL_NAMES, choices=regressors.MODEL_NAMES)
    ap.add_argument("--lags", default="2-20", help="range a-b or comma list (paper: 2-20)")
    ap.add_argument("--n-iter", type=int, default=100, help="RandomizedSearchCV candidates (paper: 100)")
    ap.add_argument("--cv-folds", type=int, default=5, help="paper: 5")
    ap.add_argument("--cv-repeats", type=int, default=10, help="RepeatedKFold repeats (authors' code: 10)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--target", default="correct", choices=["correct", "authors_csv"],
                    help="liquid-rate target: oil+water (paper) or the authors' CSV parsing (diagnostic)")
    ap.add_argument("--inputs", default="correct", choices=["correct", "authors_csv"],
                    help="input columns at xlsx precision, or rounded as in the authors' CSV (diagnostic)")
    ap.add_argument("--fs", default="correct", choices=["correct", "delayed"],
                    help="free-run: Section 3.6 as written, or the authors' one-step-delayed loop (diagnostic)")
    ap.add_argument("--static-period", type=int, default=data.STATIC_PERIOD,
                    help="leading daily rows removed (authors' code: 28; ON_STREAM_HRS rule: 14)")
    args = ap.parse_args(argv)
    lags = parse_lags(args.lags)

    out = RESULTS_DIR / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    lock = acquire_run_lock(out)  # held until exit; the OS releases it if the process dies
    if lock is None:
        sys.exit(f"{args.run_id}: another process is writing this run; not starting (exit 3)")
    manifest = {
        "run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv, "settings": vars(args) | {"lags": lags},
        "static_period": args.static_period, "train_fraction": data.TRAIN_FRACTION,
        "estimator_seed": regressors.ESTIMATOR_SEED, "cv_seed": regressors.CV_SEED,
        "data_file": str(data.DEFAULT_XLSX.relative_to(data.REPO_ROOT)),
        "data_sha256": data.sha256(data.DEFAULT_XLSX),
        "git_commit": git_commit(),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
    }
    # One manifest entry per invocation (a run may be built from several invocations).
    mfile = out / "manifest.json"
    previous = json.loads(mfile.read_text()) if mfile.exists() else []
    previous = previous if isinstance(previous, list) else [previous]

    def write_manifest():
        mfile.write_text(json.dumps(previous + [manifest], indent=2, default=str))

    write_manifest()

    well = data.load_well(target=args.target, inputs=args.inputs)
    for cfg in args.configs:
        input_set, uk = CONFIGS[cfg]
        ds = data.build_dataset(input_set, well, static_period=args.static_period)
        np.savez(out / f"{cfg}_data.npz", y=ds.y, y_raw=ds.y_raw, u=ds.u, dates=ds.dates.astype(str),
                 n_train=ds.n_train, y_min=ds.y_min, y_max=ds.y_max)
        csv = out / f"{cfg}_lag_progression.csv"
        done = set()
        if csv.exists():
            prev = pd.read_csv(csv)
            done = set(zip(prev.model, prev.lag))
        for name in args.models:
            traj_file = out / f"{cfg}_{name}_trajectories.npz"
            traj = dict(np.load(traj_file)) if traj_file.exists() else {}
            for n in lags:
                if (name, n) in done:
                    continue
                row, y_osa, y_fs = run_one(ds, uk, name, n, args)
                row = {"config": cfg, **row}
                pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
                traj[f"osa_lag{n}"], traj[f"fs_lag{n}"] = y_osa, y_fs
                np.savez(traj_file, **traj)
                print(f"[{datetime.now():%H:%M:%S}] {cfg:8s} {name:16s} lag {n:2d}  "
                      f"FS train {row['r2_fs_train']:.3f}  FS total {row['r2_fs_total']:.3f}  "
                      f"({row['fit_seconds']:.0f}s)", flush=True)

        prog = pd.read_csv(csv)
        best = prog.loc[prog.groupby("model")["r2_fs_train"].idxmax()]
        best.to_csv(out / f"{cfg}_best_per_model.csv", index=False)

    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    write_manifest()


if __name__ == "__main__":
    main()
