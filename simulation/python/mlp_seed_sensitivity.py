"""MLP initialisation-seed sensitivity at fixed hyperparameters (phase 3 report, Section 7).

Run 05 (authors-equivalent pipeline, MISO+u_k, MLP, lag 12) selected the same
hyperparameters as the authors' notebook, yet its total FS R2 is 0.0167 below
the published value. This script keeps those hyperparameters and the data fixed
and refits the MLP on the whole training block with different `random_state`
values. In MLPRegressor the seed sets the weight initialisation, the mini-batch
shuffling and (with early_stopping) the 10% validation split. Seed 85 is the
project's estimator seed and must reproduce run 05 exactly (control).

No hyperparameter search is repeated: this measures the seed spread of one
fitted configuration, not the spread of the whole selection pipeline.

Example (from simulation/python):
  .venv/Scripts/python -u mlp_seed_sensitivity.py --run-id run-20261022-11-mlp-seed-sensitivity
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from run_reproduction import CONFIGS, RESULTS_DIR, git_commit, safe
from sidrepro import data, narx, regressors
from sidrepro.metrics import r2

SOURCE_RUN = "run-20261022-05-nonlinear-authorsequiv-publag"
CFG, LAG = "miso_uk", 12


def load_params() -> dict:
    prog = pd.read_csv(RESULTS_DIR / SOURCE_RUN / f"{CFG}_lag_progression.csv")
    row = prog[(prog.model == "MLP") & (prog.lag == LAG)].iloc[0]
    p = json.loads(row.best_params)
    p["hidden_layer_sizes"] = tuple(int(v) for v in p["hidden_layer_sizes"].strip("()").split(","))
    return p, row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seeds", default="85,0-19", help="comma list and/or ranges a-b")
    args = ap.parse_args(argv)
    seeds = []
    for tok in args.seeds.split(","):
        a, _, b = tok.partition("-")
        seeds += list(range(int(a), int(b) + 1)) if b else [int(a)]

    out = RESULTS_DIR / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    params, ref = load_params()
    input_set, uk = CONFIGS[CFG]
    ds = data.build_dataset(input_set, data.load_well(target="authors_csv"))
    nt = ds.n_train
    Phi, target = narx.lag_matrix(ds.u[:nt], ds.y[:nt], LAG, uk)
    (out / "manifest.json").write_text(json.dumps({
        "run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"),
        "source_run": SOURCE_RUN, "config": CFG, "lag": LAG, "target": "authors_csv", "fs": "delayed",
        "params": {k: str(v) for k, v in params.items()}, "seeds": seeds, "git_commit": git_commit(),
    }, indent=2))

    rows, traj = [], {}
    for s in seeds:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = MLPRegressor(random_state=s, **params).fit(Phi, target)
            y_fs = narx.predict_fs_delayed(model, ds.u, ds.y, LAG, uk)
        rows.append({"seed": s, "n_iter": model.n_iter_,
                     "r2_fs_train": safe(r2, ds.y[:nt], y_fs[:nt]),
                     "r2_fs_test": safe(r2, ds.y[nt:], y_fs[nt:]),
                     "r2_fs_total": safe(r2, ds.y, y_fs),
                     "fit_seconds": round(time.perf_counter() - t0, 2)})
        traj[f"fs_seed{s}"] = y_fs
        print(f"seed {s:3d}  FS train {rows[-1]['r2_fs_train']:.4f}  test {rows[-1]['r2_fs_test']:.4f}  "
              f"total {rows[-1]['r2_fs_total']:.4f}  ({rows[-1]['fit_seconds']:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / f"{CFG}_MLP_lag{LAG}_seeds.csv", index=False)
    np.savez(out / f"{CFG}_MLP_lag{LAG}_seed_trajectories.npz", **traj)

    ctrl = df[df.seed == regressors.ESTIMATOR_SEED].iloc[0]
    others = df[df.seed != regressors.ESTIMATOR_SEED]
    summary = {
        "control_seed": regressors.ESTIMATOR_SEED,
        "control_vs_source_max_abs_diff": float(max(abs(ctrl[c] - ref[c]) for c in
                                                    ("r2_fs_train", "r2_fs_test", "r2_fs_total"))),
        "n_other_seeds": len(others),
        "n_other_seeds_nonfinite": int(others.r2_fs_total.isna().sum()),
    }
    for c in ("r2_fs_train", "r2_fs_test", "r2_fs_total"):
        v = others[c].dropna()
        summary[c] = {"mean": v.mean(), "std": v.std(ddof=1), "min": v.min(), "median": v.median(),
                      "max": v.max()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
