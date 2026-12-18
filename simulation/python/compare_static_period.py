"""Static-period sensitivity table: 14-day runs 12-14 against the 28-day runs 01, 02, 05.

For every (config, model) the selected lag (highest training FS R2) and its FS R2
on train / test / total are put side by side, with the published value for the
authors-equivalent runs. Note that the two static periods give different records
(N = 732 vs 718) and different train/test boundaries, so the test blocks are not
the same samples.

Writes simulation/results/tables/static_period_sensitivity.csv.
Example (from simulation/python): .venv/Scripts/python compare_static_period.py
"""
from __future__ import annotations

import pandas as pd

from run_reproduction import CONFIGS, RESULTS_DIR
from sidrepro import data

PAIRS = [  # (pipeline, 28-day run, 14-day run)
    ("PW", "run-20261022-01-arx-narx-paper", "run-20261022-12-arx-narx-paper-static14"),
    ("AE", "run-20261022-02-arx-narx-authorsequiv", "run-20261022-13-arx-narx-authorsequiv-static14"),
    ("AE", "run-20261022-05-nonlinear-authorsequiv-publag",
     "run-20261022-14-nonlinear-authorsequiv-publag-static14"),
]
COLS = ["lag", "r2_fs_train", "r2_fs_test", "r2_fs_total"]


def best(run: str) -> pd.DataFrame:
    frames = [pd.read_csv(f) for cfg in CONFIGS if (f := RESULTS_DIR / run / f"{cfg}_best_per_model.csv").exists()]
    return pd.concat(frames)[["config", "model", *COLS]]


def main():
    pub = pd.read_csv(data.REPO_ROOT / "simulation" / "parameters" / "published_reference_values.csv")
    pub = pub[pub.source.str.startswith("NB-")][["config", "model", "lag", "r2_fs_total"]]
    pub.columns = ["config", "model", "lag_pub", "r2_fs_total_pub"]
    rows = []
    for pipe, r28, r14 in PAIRS:
        m = best(r28).merge(best(r14), on=["config", "model"], suffixes=("_28", "_14"))
        m.insert(0, "pipeline", pipe)
        for c in COLS[1:]:
            m[f"d_{c}"] = m[f"{c}_14"] - m[f"{c}_28"]
        if pipe == "AE":
            m = m.merge(pub, on=["config", "model"], how="left")
            m["d_total_14_vs_pub"] = m.r2_fs_total_14 - m.r2_fs_total_pub
        rows.append(m)
    out = pd.concat(rows, ignore_index=True)
    dest = RESULTS_DIR / "tables" / "static_period_sensitivity.csv"
    out.to_csv(dest, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 4):
        print(out.to_string(index=False))
    print(f"\nwritten: {dest}")


if __name__ == "__main__":
    main()
