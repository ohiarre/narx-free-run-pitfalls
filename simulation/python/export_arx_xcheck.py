"""Export the selected ARX models of an ARX/NARX run for the MATLAB cross-check (run 08).

For every input configuration the LinReg lag kept by the source run (highest
training FS R2) is refitted here with LinearRegression and the `positive` flag
the source run selected (False: ordinary LS; True: nonnegative LS on the lag
coefficients, free intercept), and simulated with the source run's FS mode.
The refit is checked against the trajectories stored by the source run, and
then written as plain CSV for simulation/matlab/arx_crosscheck.m into
simulation/results/run-20261022-08-arx-matlab-xcheck/<source run>/:

  <cfg>_data.csv     columns u1..um, y (scaled, as stored by the source run)
  <cfg>_python.csv   one row: lag, uk, n_train, positive, fs_delayed, intercept,
                     theta_1..theta_p, r2_osa_train, r2_osa_total, r2_fs_train,
                     r2_fs_test, r2_fs_total
  <cfg>_traj.csv     columns osa, fs (Python trajectories, refit)

theta follows the column order of sidrepro.narx.lag_matrix:
[y_{k-1..k-n} | u1_{k-1..k-n} | ... | um_{k-1..k-n} | (u1_k ... um_k)].

Usage (from simulation/python):
  .venv\\Scripts\\python export_arx_xcheck.py --source run-20261022-01-arx-narx-paper --fs correct
  .venv\\Scripts\\python export_arx_xcheck.py --source run-20261022-02-arx-narx-authorsequiv --fs delayed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from sidrepro.metrics import r2
from sidrepro.narx import lag_matrix, predict_fs, predict_fs_delayed, predict_osa

RESULTS = Path(__file__).resolve().parents[1] / "results"
XCHECK = RESULTS / "run-20261022-08-arx-matlab-xcheck"
CONFIGS = ["siso", "siso_uk", "miso", "miso_uk"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="run ID of an ARX/NARX run")
    ap.add_argument("--fs", choices=["correct", "delayed"], required=True,
                    help="FS mode the source run used (see its run record)")
    args = ap.parse_args()
    src, out = RESULTS / args.source, XCHECK / args.source
    fs_fn = predict_fs if args.fs == "correct" else predict_fs_delayed
    out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for cfg in CONFIGS:
        best = pd.read_csv(src / f"{cfg}_best_per_model.csv").set_index("model").loc["LinReg"]
        n = int(best["lag"])
        positive = json.loads(best["best_params"])["positive"]
        uk = cfg.endswith("_uk")
        d = np.load(src / f"{cfg}_data.npz")
        u, y, nt = d["u"], d["y"], int(d["n_train"])

        Phi, target = lag_matrix(u[:nt], y[:nt], n, uk)
        model = LinearRegression(positive=positive).fit(Phi, target)
        y_osa = predict_osa(model, u, y, n, uk)
        y_fs = fs_fn(model, u, y, n, uk)

        stored = np.load(src / f"{cfg}_LinReg_trajectories.npz")
        d_osa = float(np.max(np.abs(y_osa - stored[f"osa_lag{n}"])))
        d_fs = float(np.max(np.abs(y_fs - stored[f"fs_lag{n}"])))

        m = u.shape[1]
        pd.DataFrame(np.column_stack([u, y]), columns=[f"u{i + 1}" for i in range(m)] + ["y"]) \
            .to_csv(out / f"{cfg}_data.csv", index=False, float_format="%.17g")
        row = {"lag": n, "uk": int(uk), "n_train": nt, "positive": int(positive),
               "fs_delayed": int(args.fs == "delayed"), "intercept": model.intercept_}
        row.update({f"theta_{j + 1}": c for j, c in enumerate(model.coef_)})
        row.update({
            "r2_osa_train": r2(y[:nt], y_osa[:nt]), "r2_osa_total": r2(y, y_osa),
            "r2_fs_train": r2(y[:nt], y_fs[:nt]), "r2_fs_test": r2(y[nt:], y_fs[nt:]),
            "r2_fs_total": r2(y, y_fs),
        })
        pd.DataFrame([row]).to_csv(out / f"{cfg}_python.csv", index=False, float_format="%.17g")
        pd.DataFrame({"osa": y_osa, "fs": y_fs}).to_csv(out / f"{cfg}_traj.csv", index=False,
                                                       float_format="%.17g")
        summary[cfg] = {"lag": n, "positive": positive, "n_params": Phi.shape[1] + 1,
                        "n_coef_at_zero": int(np.sum(model.coef_ == 0)),
                        "cond_Phi1": float(np.linalg.cond(np.column_stack([np.ones(len(Phi)), Phi]))),
                        "max_abs_diff_vs_source_osa": d_osa, "max_abs_diff_vs_source_fs": d_fs,
                        "r2_fs_total": row["r2_fs_total"],
                        "source_r2_fs_total": float(best["r2_fs_total"])}
        print(f"{cfg:8s} n={n:2d} positive={positive!s:5s} zeros={summary[cfg]['n_coef_at_zero']:2d} "
              f"cond={summary[cfg]['cond_Phi1']:.3g}  refit vs source: OSA {d_osa:.2e}  FS {d_fs:.2e}")
    (out / "python_export_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
