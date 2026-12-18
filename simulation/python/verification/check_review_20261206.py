"""Checks behind the methods-review corrections of the standalone manuscript (2026-12-06), on run 37 (default) or the analysis named as the first argument (run 43).

  (from simulation/python, with PYTHONPATH=.) .venv\\Scripts\\python verification\\check_review_20261206.py [run-id] > verification\\check_review_20261206.txt

1. C1/C2/optimism with a diverged seed counted as a loss (R2 = -inf) instead of dropped from the seed mean.
2. C8 (LinReg, PolyReg): correct > D2 per well.
3. C3 paired win/loss count of OE-r against ARX-LS.
4. OE-r / OE-s-rej boundary counts (j2_boundary.csv).
"""
import numpy as np
import pandas as pd

from run_reproduction import RESULTS_DIR

import sys
A = RESULTS_DIR / (sys.argv[1] if len(sys.argv) > 1 else "run-20261206-37-j-analysis")
K = ["well", "fold", "config"]

p = pd.read_csv(A / "j1_per_seed.csv")
c = ["best_val_r2_test", "best_test_r2_test", "best_train_r2_test", "arx_r2_test"]
print("1. diverged S-val seeds:", int(p.best_val_r2_test.isna().sum()), "in",
      p[p.best_val_r2_test.isna()][K].drop_duplicates().to_dict("records"))
for lab, q in (("dropped (as reported)", p.copy()), ("as loss (-inf)", p.assign(**{k: p[k].fillna(-np.inf) for k in c}))):
    g = q.groupby(K)[c].mean().reset_index()
    print(f"   {lab}: C1 {(g.best_val_r2_test > g.arx_r2_test).sum()}/48, "
          f"C2 {(g.best_val_r2_test > g.best_train_r2_test).sum()}/48, "
          f"median optimism {np.median(g.best_test_r2_test - g.best_val_r2_test):.3f}")

d = pd.read_csv(A / "j4_d2.csv")
for m in ("LinReg", "PolyReg"):
    q = d[d.model == m].groupby(K)[["r2_test", "r2_test_d2"]].mean().dropna().reset_index()
    w = (q.r2_test > q.r2_test_d2).groupby(q.well).agg(["sum", "count"])
    print(f"2. C8 {m} correct > D2 per well:", {k: f"{r['sum']}/{r['count']}" for k, r in w.iterrows()})

s = pd.read_csv(A / "j2_selected.csv")
s = s[s.rule == "val"].pivot_table(index=K, columns="variant", values="r2_test")
print("3. C3 OE-r > ARX-LS:", int((s["OE-r"] > s["ARX"]).sum()), "higher,", int((s["OE-r"] < s["ARX"]).sum()), "lower, of",
      len(s[["OE-r", "ARX"]].dropna()))
print("4.", pd.read_csv(A / "j2_boundary.csv").T.to_string())
