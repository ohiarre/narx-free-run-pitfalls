"""Remove one model's rows from a run's results so that a resume recomputes them.

Used when rows of a model were produced under mixed settings (e.g. two concurrent
drivers with different n_jobs, run 10 KNN on 2026-10-22). Nothing is deleted:
each touched `<cfg>_lag_progression.csv` is first copied to
`<cfg>_lag_progression.<tag>.csv`, and the model's trajectory file is renamed to
`<cfg>_<model>_trajectories.<tag>.npz`. `<cfg>_best_per_model.csv` is rebuilt from
the remaining rows with the rule of run_reproduction.py. Dry run unless --apply.

Example (from simulation/python):
  .venv/Scripts/python strip_model_rows.py --run-id run-20261022-10-full-authorsequiv --model KNN --tag with_njobs_mix
"""
from __future__ import annotations

import argparse
import shutil

import pandas as pd

from run_reproduction import CONFIGS, RESULTS_DIR


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="suffix for the preserved originals")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)

    run_dir = (RESULTS_DIR / args.run_id).resolve()
    if not args.run_id.strip() or run_dir.parent != RESULTS_DIR.resolve() or not run_dir.is_dir():
        raise SystemExit(f"refusing: {run_dir} is not an existing run directory under {RESULTS_DIR}")

    for cfg in CONFIGS:
        csv = run_dir / f"{cfg}_lag_progression.csv"
        traj = run_dir / f"{cfg}_{args.model}_trajectories.npz"
        if not csv.exists():
            continue
        prog = pd.read_csv(csv)
        hit = prog.model == args.model
        if not hit.any() and not traj.exists():
            continue
        print(f"{cfg}: {hit.sum()} {args.model} rows (lags {sorted(prog.lag[hit].unique())}), "
              f"{len(prog) - hit.sum()} rows kept")
        print(f"  copy   {csv.name} -> {csv.stem}.{args.tag}.csv")
        if traj.exists():
            print(f"  rename {traj.name} -> {traj.stem}.{args.tag}.npz")
        if not args.apply:
            continue
        backup = csv.with_name(f"{csv.stem}.{args.tag}.csv")
        if backup.exists():
            raise SystemExit(f"refusing: {backup} already exists")
        shutil.copy2(csv, backup)
        rest = prog[~hit]
        rest.to_csv(csv, index=False)
        if traj.exists():
            traj.rename(traj.with_name(f"{traj.stem}.{args.tag}.npz"))
        best = rest.loc[rest.groupby("model")["r2_fs_train"].idxmax()]
        best.to_csv(run_dir / f"{cfg}_best_per_model.csv", index=False)
    print("applied" if args.apply else "dry run: nothing changed (use --apply)")


if __name__ == "__main__":
    main()
