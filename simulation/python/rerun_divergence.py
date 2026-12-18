r"""Re-run, with the corrected divergence rule, every J1/J3 cell listed by flag_divergence.py.

Runs 30 and 32 scored free runs with a non-finite test only; the plan (section 3) and run 31 use
"non-finite or |yhat| > 1e6 (scaled)". run_j1_regressors.score_block applies the plan's rule since
2026-12-06. This driver re-runs each flagged cell, unchanged otherwise (same seeds, lags, search),
into new run directories, so runs 30 and 32 stay as they are:
  run-20261206-35-j1-divfix  (cells of run 30)
  run-20261206-36-j3-divfix  (cells of run 32)
analyse_journal.py --overlay ... then replaces those cell files when it loads runs 30 and 32.

  .venv\Scripts\python rerun_divergence.py
"""
from __future__ import annotations

import re
import subprocess
import sys

import pandas as pd

from run_reproduction import RESULTS_DIR

RUNS = {"30": ("run_j1_regressors.py", "run-20261206-35-j1-divfix"),
        "32": ("run_j3_simnet.py", "run-20261206-36-j3-divfix")}
CELL = re.compile(r"^(?P<well>F\w+?)_f(?P<fold>\d)_(?P<cfg>siso_uk|miso_uk|siso|miso)_(?P<model>[A-Za-z]+)(?:_s(?P<seed>\d+))?\.csv$")


def main():
    amb = pd.read_csv(RESULTS_DIR / "divergence-check-20261206" / "ambiguous_rows.csv", dtype={"run": str})
    cells = amb.drop_duplicates(["run", "cell"])[["run", "cell"]].sort_values(["run", "cell"])
    for i, (run, cell) in enumerate(cells.itertuples(index=False), 1):
        m = CELL.match(cell)
        script, run_id = RUNS[run]
        if (RESULTS_DIR / run_id / "cells" / cell).exists():
            print(f"{i}/{len(cells)} {run_id} {cell} exists", flush=True)
            continue
        args = [sys.executable, script, "--run-id", run_id, "--wells", m["well"], "--folds", m["fold"],
                "--configs", m["cfg"], "--workers", "1"]
        args += (["--models", m["model"], "--seeds", m["seed"]] if run == "30" else ["--families", m["model"]])
        print(f"{i}/{len(cells)} {run_id} {cell}", flush=True)
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
