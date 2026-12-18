"""Second set of post hoc descriptive checks of S1 (run 50), not in plan S1.6; written 2026-12-13 after an
independent review of the S5 manuscript text (identification-methods review) raised them. Labelled post hoc
in the run record and the manuscript.

  .venv\\Scripts\\python s1_posthoc_checks2.py --analysis run-20261213-53-s1-analysis

(3) Block-length offset: the test block (T) and next block (N) have 120 samples, the fresh record (G) 5000.
    R^2 is a ratio to the block variance, so E[T_i] need not equal E[G_i]. Reports, per rule, mean T - G and
    mean T - N. The decomposition b = [T-G](S-test) - [T-G](S-val) is a selection bias only if the offset
    E[T_i - G_i] is the same for the two chosen models.
(4) Next-block difference Delta_N among splits where the two rules choose differently (the planned median is
    0 by ties of identical choices), for all six scenarios.
Writes s1_posthoc2.csv and s1_posthoc2.txt into the analysis folder.
"""
from __future__ import annotations

import argparse

import pandas as pd

from run_reproduction import RESULTS_DIR


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    a = ap.parse_args(argv)
    out = RESULTS_DIR / a.analysis
    P = pd.read_csv(out / "s1_per_split.csv")
    rows = []
    for (pool, sc, cfg), q in P.groupby(["pool", "scenario", "config"]):
        d = ~q.same_choice
        g = q.G_val.notna() & q.G_test.notna()
        h = q.N_val.notna() & q.N_test.notna() & q.T_val.notna() & q.T_test.notna()
        rows.append({
            "pool": pool, "scenario": sc, "config": cfg, "n": len(q),
            # both G finite, so that TmG_test_mean - TmG_val_mean = mean b (review 2026-12-13)
            "TmG_val_mean": (q.T_val - q.G_val)[g].mean(), "TmG_test_mean": (q.T_test - q.G_test)[g].mean(),
            "TmN_val_mean": (q.T_val - q.N_val)[h].mean(), "TmN_test_mean": (q.T_test - q.N_test)[h].mean(),
            "n_diff": int(d.sum()), "delta_N_median_diff": q.delta_N[d].median(),
            "delta_N_mean_diff": q.delta_N[d].mean(),
        })
    R = pd.DataFrame(rows)
    R.to_csv(out / "s1_posthoc2.csv", index=False)
    txt = R.round(4).to_string(index=False)
    (out / "s1_posthoc2.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
