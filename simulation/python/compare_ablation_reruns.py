"""R3 of reports/2026-12-17-revision-plan.md: the 2x2 reproduction table and its re-run check.

Compares each re-run (60-63) with the original run (01, 03, 04, 02) row by row in every
{cfg}_lag_progression.csv (all R2 and RMSE columns; acceptance |diff| <= 1e-12 or missing in both;
selected lags equal), checks that the run with both behaviours (63) reproduces the authors' notebook
values as run 02 did (same lags, |diff| < 5e-5: runs 01-04 use the xlsx inputs at full precision, the
authors' CSV rounds them; plan amendment 2026-12-17), and writes the 2x2 table
(training-selected lag, whole-record and test-block free-run R2 of LinReg and PolyReg) to
simulation/results/tables/r3_ablation_2x2.csv.

  .venv\\Scripts\\python compare_ablation_reruns.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from run_reproduction import RESULTS_DIR
from sidrepro import data

PAIRS = [  # (label, new run, old run)
    ("correct", "run-20261217-60-ablation-correct", "run-20261022-01-arx-narx-paper"),
    ("D1 only", "run-20261217-61-ablation-d1", "run-20261022-03-arx-narx-ablation-target"),
    ("D2 only", "run-20261217-62-ablation-d2", "run-20261022-04-arx-narx-ablation-fs"),
    ("D1+D2", "run-20261217-63-ablation-d1d2", "run-20261022-02-arx-narx-authorsequiv"),
]
CFGS = ["siso", "siso_uk", "miso", "miso_uk"]
NUM = ["r2_osa_train", "r2_osa_total", "r2_fs_train", "r2_fs_test", "r2_fs_total",
       "rmse_fs_total_scaled", "rmse_fs_total_sm3d", "cv_best_r2_osa"]


def main() -> int:
    bad = 0
    rows = []
    for label, new, old in PAIRS:
        for cfg in CFGS:
            a = pd.read_csv(RESULTS_DIR / new / f"{cfg}_lag_progression.csv").sort_values(["model", "lag"]).reset_index(drop=True)
            b = pd.read_csv(RESULTS_DIR / old / f"{cfg}_lag_progression.csv").sort_values(["model", "lag"]).reset_index(drop=True)
            assert (a[["model", "lag"]].values == b[["model", "lag"]].values).all(), (new, cfg, "rows differ")
            worst = 0.0
            for c in NUM:
                x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                both_nan = np.isnan(x) & np.isnan(y)
                if np.any(np.isnan(x) != np.isnan(y)):
                    bad += 1
                    print(f"[FAIL] {new} {cfg} {c}: missing in one run only")
                d = np.abs(x - y)[~both_nan]
                rel = d / np.maximum(1.0, np.abs(y[~both_nan]))   # the RMSE columns are in Sm3/d
                worst = max(worst, float(rel.max()) if len(rel) else 0.0)
            ok = worst <= 1e-12
            bad += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] {label:8s} {cfg:8s} {new} vs {old}: max |diff| {worst:.1e}")
            sa = pd.read_csv(RESULTS_DIR / new / f"{cfg}_best_per_model.csv").set_index("model")
            sb = pd.read_csv(RESULTS_DIR / old / f"{cfg}_best_per_model.csv").set_index("model")
            for m in ("LinReg", "PolyReg"):
                if sa.loc[m, "lag"] != sb.loc[m, "lag"]:
                    bad += 1
                    print(f"[FAIL] {new} {cfg} {m}: selected lag {sa.loc[m, 'lag']} vs {sb.loc[m, 'lag']}")
                rows.append({"run": new, "behaviours": label, "config": cfg, "model": m, "lag": int(sa.loc[m, "lag"]),
                             "r2_fs_train": sa.loc[m, "r2_fs_train"], "r2_fs_total": sa.loc[m, "r2_fs_total"],
                             "r2_fs_test": sa.loc[m, "r2_fs_test"]})
    t = pd.DataFrame(rows)
    pub = pd.read_csv(data.REPO_ROOT / "simulation" / "parameters" / "published_reference_values.csv")
    pub = pub[pub.model.isin(["LinReg", "PolyReg"])].set_index(["config", "model"])
    both = t[t.behaviours == "D1+D2"].set_index(["config", "model"])
    for k, r in both.iterrows():
        d = max(abs(r.r2_fs_total - pub.loc[k, "r2_fs_total"]), abs(r.r2_fs_train - pub.loc[k, "r2_fs_train"]))
        ok = d < 5e-5 and r.lag == pub.loc[k, "lag"]
        bad += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] D1+D2 reproduces the authors' notebook {k}: lag {r.lag} vs "
              f"{pub.loc[k, 'lag']}, max |diff| {d:.1e}")
    t = t.merge(pub[["lag", "r2_fs_total"]].rename(columns={"lag": "notebook_lag", "r2_fs_total": "notebook_r2_fs_total"}),
                left_on=["config", "model"], right_index=True, how="left")
    out = data.REPO_ROOT / "simulation" / "results" / "tables" / "r3_ablation_2x2.csv"
    t.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(t.pivot_table(index=["config", "model"], columns="behaviours", values=["lag", "r2_fs_total"],
                            sort=False).to_string())
    print(f"\n{'ALL CHECKS PASS' if bad == 0 else f'{bad} CHECK(S) FAILED'}; table written to {out}")
    return int(bad != 0)


if __name__ == "__main__":
    sys.exit(main())
