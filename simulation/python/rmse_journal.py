"""RMSE counterpart of the phase-J comparisons (post hoc, descriptive; added 2026-12-06).

The pre-registered analysis (analyse_journal.py) compares models on test R2. This script takes the
SAME selections (lags, best of nine, OE-r restart, seeds; all chosen on validation R2 as before) from
an analysis directory and reports the test RMSE in Sm3/d that the plan stored as secondary metric
(plan section 3, "Metrics"). Nothing is re-selected or re-fitted. Labelled post hoc: the plan fixed
RMSE as a stored metric but did not list RMSE comparisons.

Conventions mirror comparisons.csv: per split-configuration the seed mean over seeds with a finite
score; a count "a/b" is the number of split-configurations in which the FIRST model has the LOWER
test RMSE, out of those with a finite value on both sides; "median diff" is the median of
RMSE(second) - RMSE(first), so a positive value favours the first model, as in the R2 table.
C2 optimism in RMSE: RMSE(S-val choice) - RMSE(S-test choice) per seed, seed mean, median.

Writes <analysis>/derived/rmse_comparisons.csv and rmse_wells.csv.

  .venv\\Scripts\\python rmse_journal.py --analysis run-20261206-43-j-analysis
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analyse_journal import CFG_ORDER, KEY, pick
from run_reproduction import RESULTS_DIR
from sidrepro import wells

WELL_SHORT = {v: k for k, v in wells.SHORT.items()}


def wins_lower(first: pd.Series, second: pd.Series) -> str:
    ok = first.notna() & second.notna()
    a, b = first[ok], second[ok]
    if not len(a):
        return "0/0"
    return f"{int((a < b).sum())}/{len(a)}, median diff {np.median(b - a):+.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    A = RESULTS_DIR / ap.parse_args(argv).analysis
    (A / "derived").mkdir(exist_ok=True)
    rows = []

    def add(c, comp, res):
        rows.append({"config": c, "comparison": comp, "result": res})

    # C1, C2 (best of nine under three rules; LinReg under S-val).
    b = pd.read_csv(A / "j1_best_of_nine.csv")
    piv = b.pivot_table(index=KEY + ["seed"], columns="rule", values="rmse_test_sm3d", dropna=False).reset_index()
    piv = piv.rename(columns={"val": "best_val", "train": "best_train", "test": "best_test"})
    lin = pd.read_csv(A / "j1_per_seed.csv")[KEY + ["seed", "arx_rmse_test"]].rename(columns={"arx_rmse_test": "linreg"})
    piv = piv.merge(lin, on=KEY + ["seed"], how="left")
    piv["optimism"] = piv["best_val"] - piv["best_test"]
    p = piv.groupby(KEY)[["best_val", "best_train", "best_test", "linreg", "optimism"]].mean().reset_index()
    # C8 (LinReg, PolyReg at the S-val lag).
    sv = pd.read_csv(A / "j1_selected_lag_val.csv")
    d2 = sv[sv.model.isin(["LinReg", "PolyReg"])].groupby(KEY + ["model"])[
        ["rmse_test_sm3d", "rmse_test_d2_sm3d"]].mean().reset_index()
    # C3, C7.
    s2 = pd.read_csv(A / "j2_selected.csv")
    s2 = s2[s2.rule == "val"].pivot_table(index=KEY, columns="variant", values="rmse_test_sm3d").reset_index()
    # C4.
    j3 = pd.read_csv(A / "j3_selected.csv")
    m3 = j3.groupby(KEY + ["model"])["rmse_test_sm3d"].mean().unstack().reset_index()
    # C5: the per-seed choice of analyse_journal.comparisons, carrying RMSE; checked against c5_per_seed.csv.
    oe = pd.read_csv(A / "j2_selected.csv").query("rule == 'val' and variant == 'OE-r'")[KEY + ["r2_val", "r2_test", "rmse_test_sm3d"]]
    c5 = []
    cols = KEY + ["r2_val", "r2_test", "rmse_test_sm3d", "model"]
    for seed in sorted(piv.seed.unique()):
        cand = pd.concat([oe.assign(model="OE-r"), j3[(j3.model == "MLP-SIM") & (j3.seed == seed)][cols],
                          j3[j3.model == "POLY-SIM"][cols]], ignore_index=True)
        c5.append(pick(cand, KEY, "r2_val").assign(seed=seed))
    c5 = pd.concat(c5, ignore_index=True)
    ref = pd.read_csv(A / "c5_per_seed.csv")
    chk = c5.merge(ref, on=KEY + ["seed"])
    assert len(chk) == len(ref) and (chk.model == chk.simerr_model).all(), "C5 choice differs from c5_per_seed.csv"
    assert np.allclose(chk.r2_test, chk.simerr_r2_test, equal_nan=True), "C5 test R2 differs from c5_per_seed.csv"
    c5 = c5.merge(piv[KEY + ["seed", "best_val"]], on=KEY + ["seed"])
    c5m = c5.groupby(KEY)[["rmse_test_sm3d", "best_val"]].mean().reset_index()

    for c in CFG_ORDER:
        q = p[p.config == c]
        add(c, "C1 best of nine (S-val) lower RMSE than LinReg (S-val)", wins_lower(q.best_val, q.linreg))
        add(c, "C2 optimism RMSE(S-val) - RMSE(S-test) (median, max)",
            f"{q.optimism.median():.1f}, {q.optimism.max():.1f}")
        add(c, "C2 best of nine S-val lower RMSE than S-train", wins_lower(q.best_val, q.best_train))
        q = s2[s2.config == c]
        add(c, "C3 OE-r lower RMSE than ARX-LS", wins_lower(q["OE-r"], q["ARX"]))
        add(c, "C7 OE-r lower RMSE than OE-s-rej", wins_lower(q["OE-r"], q["OE-s-rej"]))
        q = m3[m3.config == c]
        for fam in ("MLP", "POLY"):
            add(c, f"C4 {fam}-SIM lower RMSE than {fam}-OSA", wins_lower(q[f"{fam}-SIM"], q[f"{fam}-OSA"]))
        q = c5m[c5m.config == c]
        add(c, "C5 sim-error model lower RMSE than best of nine", wins_lower(q.rmse_test_sm3d, q.best_val))
        for m in ("LinReg", "PolyReg"):
            q = d2[(d2.config == c) & (d2.model == m)]
            add(c, f"C8 {m}: correct free run lower RMSE than D2", wins_lower(q.rmse_test_sm3d, q.rmse_test_d2_sm3d))
    out = pd.DataFrame(rows)
    # Totals over configurations (descriptive).
    tot = []
    for comp, g in out[~out.comparison.str.startswith("C2 optimism")].groupby("comparison", sort=False):
        k = [tuple(map(int, r.split(",")[0].split("/"))) for r in g.result]
        tot.append({"config": "all", "comparison": comp, "result": f"{sum(a for a, _ in k)}/{sum(n for _, n in k)}"})
    tot.append({"config": "all", "comparison": "C2 optimism RMSE(S-val) - RMSE(S-test) (median, max)",
                "result": f"{p.optimism.median():.1f}, {p.optimism.max():.1f}"})
    out = pd.concat([out, pd.DataFrame(tot)], ignore_index=True)
    out.to_csv(A / "derived" / "rmse_comparisons.csv", index=False)

    # Per-well scale: median test RMSE of the best of nine (S-val) and LinReg, and the test blocks'
    # mean and standard deviation of the liquid rate (Sm3/d), over the well's 12 split-configurations.
    man = json.loads((A / "manifest.json").read_text())
    j1_run = man.get("j1_run", "run-20261203-30-j1-regressors")
    overlays = man.get("overlays", {}).get(j1_run, [])
    wrows = []
    for w in ["F1C", "F11", "F14", "F15D"]:
        src = RESULTS_DIR / j1_run / "records" / f"{w}.pkl"
        for o in overlays:
            if (RESULTS_DIR / o / "records" / f"{w}.pkl").exists():
                src = RESULTS_DIR / o / "records" / f"{w}.pkl"
        rec = pd.read_pickle(src)
        y = rec[wells.data.OUTPUT].to_numpy(float)
        blocks = [y[wells.fold_bounds(len(y), f)[1]:wells.fold_bounds(len(y), f)[2]] for f in (1, 2, 3)]
        q = p[p.well == w]
        wrows.append({"well": WELL_SHORT[w], "record": src.parent.parent.name, "days": len(y),
                      "test_mean_rate_median": float(np.median([bl.mean() for bl in blocks])),
                      "test_std_rate_median": float(np.median([bl.std() for bl in blocks])),
                      "best_val_rmse_median": float(q.best_val.median()), "linreg_rmse_median": float(q.linreg.median()),
                      "best_test_rmse_median": float(q.best_test.median())})
    wt = pd.DataFrame(wrows)
    wt.to_csv(A / "derived" / "rmse_wells.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 70, "display.max_rows", 200):
        print(out.to_string(index=False))
        print(wt.round(1).to_string(index=False))
    print("all configs: median RMSE best_val", round(float(p.best_val.median()), 1), "linreg",
          round(float(p.linreg.median()), 1), "optimism", round(float(p.optimism.median()), 1))


if __name__ == "__main__":
    main()
