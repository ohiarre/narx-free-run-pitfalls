"""Compare a run's per-lag results with the authors' notebook printouts.

Reads simulation/parameters/authors_notebook_per_lag.csv (parse_authors_notebooks.py).
Per (config, model): number of lags compared, number with |delta FS total| < 1e-4 and
< 1e-9, the largest |delta|, and the lag each side selects (highest FS train R2; the
authors' rule |R2 - 1| < |best - 1| with first lag on ties is the same).

usage (from simulation/python):
  .venv/Scripts/python compare_per_lag.py <run_id> [--out <csv>]
"""
import argparse

import pandas as pd

from sidrepro import data

CONFIGS = ["siso", "siso_uk", "miso", "miso_uk"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--out", help="write the joined per-lag table here")
    args = ap.parse_args()
    nb = pd.read_csv(data.REPO_ROOT / "simulation/parameters/authors_notebook_per_lag.csv")
    run_dir = data.REPO_ROOT / "simulation/results" / args.run_id
    files = [f for c in CONFIGS if (f := run_dir / f"{c}_lag_progression.csv").exists()]
    if not files:
        raise SystemExit(f"no lag_progression files in {run_dir}")
    run = pd.concat([pd.read_csv(f) for f in files])
    j = run.merge(nb, on=["config", "model", "lag"], how="inner")
    j["d_fs_train"] = j.r2_fs_train - j.fs_train
    j["d_fs_total"] = j.r2_fs_total - j.fs_total
    rows = []
    for (cfg, m), g in j.groupby(["config", "model"], sort=False):
        ad = g.d_fs_total.abs()
        full = g.lag.nunique() == 19
        rows.append(dict(config=cfg, model=m, lags=len(g),
                         exact_1e4=int((ad < 1e-4).sum()), exact_1e9=int((ad < 1e-9).sum()),
                         max_abs_d_fs_total=ad.max(),
                         lag_run=int(g.loc[g.r2_fs_train.idxmax()].lag) if full else None,
                         lag_nb=int(g.loc[g.fs_train.idxmax()].lag) if full else None))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2e}"))
    if args.out:
        j.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
