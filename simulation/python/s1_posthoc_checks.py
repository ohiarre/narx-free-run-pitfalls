"""Post hoc descriptive checks of S1 (run 50), not in plan S1.6; written 2026-12-13 after the planned
results of run 53 were read. Labelled post hoc in the run record and the manuscript.

  .venv\\Scripts\\python s1_posthoc_checks.py --analysis run-20261213-53-s1-analysis

(1) Per-split error of the next-block estimator beta for b, among splits where S-val and S-test choose
    differently (the planned median of beta - b is 0 by ties of identical choices).
(2) Fresh-record divergence of the chosen models, by rule, and the share of splits in which the S-test
    choice is better / worse on the fresh record when a divergence counts as R^2 = -inf.
Writes s1_posthoc.csv and s1_posthoc.txt into the analysis folder.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from run_reproduction import RESULTS_DIR

STATIONARY = ["L-OE", "L-EE", "W-OE", "L-OE-hi"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    a = ap.parse_args(argv)
    out = RESULTS_DIR / a.analysis
    P = pd.read_csv(out / "s1_per_split.csv")
    P = P[P.scenario.isin(STATIONARY)]
    rows = []
    for (pool, sc, cfg), q in P.groupby(["pool", "scenario", "config"]):
        e = (q.beta - q.b)
        d = ~q.same_choice
        dc = d & q.beta.notna() & q.b.notna()  # common subset (review 2026-12-13)
        gv, gt = q.G_val.fillna(-np.inf), q.G_test.fillna(-np.inf)
        ok = q.G_val.notna() & q.G_test.notna()
        rows.append({
            "pool": pool, "scenario": sc, "config": cfg, "n": len(q),
            "same_choice_share": q.same_choice.mean(),
            "err_q25": e.quantile(0.25), "err_q75": e.quantile(0.75),
            "med_abs_err_diff": e[dc].abs().median(), "med_b_diff": q.b[dc].median(),
            "fresh_div_val": int(q.G_val.isna().sum()), "fresh_div_test": int(q.G_test.isna().sum()),
            "fresh_div_both": int((q.G_val.isna() & q.G_test.isna()).sum()),
            "test_better_inf": (gt > gv).mean(), "test_worse_inf": (gt < gv).mean(), "tie_inf": (gt == gv).mean(),
            "test_better_finite": (q.delta_G[ok] > 0).mean(), "test_worse_finite": (q.delta_G[ok] < 0).mean(),
            "delta_mean_all": q.delta.mean(), "delta_mean_b_finite": q.delta[q.b.notna()].mean(),
        })
    R = pd.DataFrame(rows)
    R.to_csv(out / "s1_posthoc.csv", index=False)
    txt = R.round(4).to_string(index=False)
    (out / "s1_posthoc.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
