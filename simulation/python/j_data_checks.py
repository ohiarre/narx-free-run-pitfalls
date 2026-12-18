"""Journal phase J, J5 and J6: data computations (no model fitting).

J5  D2 ceiling: R2 that the delayed free run gives a perfect static model,
    exact expression of theory/derivations/delayed-free-run.md (Result 4), and 2 r_1 - 1.
J6  D1 exposure: share of record days on which oil or water is >= 1000 Sm3/d (values the
    authors' CSV parsing divides by 1000) and share of days on which the parsed liquid rate
    differs from oil + water.

  .venv\\Scripts\\python j_data_checks.py --run-id run-20261203-33-d2-ceiling-d1-exposure
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from run_reproduction import RESULTS_DIR, git_commit
from sidrepro import data, wells
from sidrepro.metrics import r2


def d2_ceiling(y: np.ndarray) -> dict:
    ys, yp = y[1:], y[:-1]
    e = y - ys.mean()
    S, C = float(np.sum(e[1:] ** 2)), float(np.sum(e[1:] * e[:-1]))
    return {"r1": C / S, "two_r1_minus_1": 2 * C / S - 1,
            "exact": 2 * C / S - 1 - (e[0] ** 2 - e[-1] ** 2) / S, "r2_shifted": r2(ys, yp)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)
    out = RESULTS_DIR / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    df = wells.load_all()
    rows = []
    for w in wells.WELLS:
        rec = wells.well_record(df, w)
        y = rec[data.OUTPUT].to_numpy(float)
        parsed = data.authors_csv_volume(rec["BORE_OIL_VOL"]) + data.authors_csv_volume(rec["BORE_WAT_VOL"])
        big = (rec["BORE_OIL_VOL"] >= 999.5) | (rec["BORE_WAT_VOL"] >= 999.5)  # rounds to >= 1000
        rows.append({"record": wells.SHORT[w], "days": len(rec), **d2_ceiling(y),
                     "d1_days_affected": int(big.sum()), "d1_share": float(big.mean()),
                     "d1_days_parsed_differs": int((np.abs(parsed.to_numpy() - y) > 1.0).sum())})
        for fo in (1, 2, 3):
            t, v, e = wells.fold_bounds(len(rec), fo)
            for b, (a, z) in {"val": (t, v), "test": (v, e)}.items():
                rows.append({"record": f"{wells.SHORT[w]}_f{fo}_{b}", "days": z - a, **d2_ceiling(y[a:z])})
    # Case-study total record (718 days, phase 4 report) and the authors' parsed target (AE).
    for tgt in ("correct", "authors_csv"):
        ds = data.build_dataset("SISO", data.load_well(target=tgt))
        rows.append({"record": f"case_study_total_{tgt}", "days": len(ds.y_raw), **d2_ceiling(ds.y_raw)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "data_checks.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "run_id": args.run_id, "date": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "data_sha256": data.sha256(data.DEFAULT_XLSX), "git_commit": git_commit(), "python": sys.version,
        "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__}, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
