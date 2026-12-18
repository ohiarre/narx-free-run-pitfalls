"""Revision analysis: selection comparisons under three tuning schemes, in R2 and RMSE, by well.

Plan (fixed before the R1 run was scored): reports/2026-12-17-revision-plan.md, sections R1-R2.

Tuning arms (hyperparameters of each regressor at each lag; the same 10 candidates per seed):
  shuffled-osa  J1: KFold(5, shuffle) one-step R2 (runs 30 + 35 + 39, as analysed in run 43).
  chrono-osa    R1: three chronological inner folds of the training block, mean one-step R2.
  chrono-fr     R1: the same inner folds, mean free-run R2.
For every arm, with the rules of analyse_journal.py (S-val primary; NaN ranks last; ties -> lowest lag):
  best of nine    regressor and lag with the highest validation free-run R2 (all nine regressors);
  best nonlinear  the same over the eight regressors other than LinReg;
  LinReg          LinReg at its validation-chosen lag (the linear ARX regressor);
  test-block choice  best of nine chosen on the test R2 (S-test); "increase" = test R2 of the
                  test-block choice minus that of the validation choice, i.e. how much the reported
                  test score rises when the scored block also selects the model (in RMSE: validation
                  choice minus test-block choice; on a fixed block the R2 maximiser is the RMSE minimiser);
  S-train         best of nine and lag by training free-run R2.
Values per split-configuration are seed means over seeds with a finite score; a count a/b is the number
of split-configurations in which the first model is better, of those finite on both sides.
Secondary (R1 arms only): lag also chosen on the inner-fold score of the arm's criterion.

Regression check: the shuffled-osa arm must reproduce run 43's comparisons.csv (C1, C2) exactly.

  .venv\\Scripts\\python analyse_revision.py --r1-run run-20261217-64-r1-chrono-tuning --out-id run-20261217-65-r1-analysis
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analyse_journal import CFG_ORDER, KEY, load, pick
from run_reproduction import RESULTS_DIR, git_commit
from sidrepro import wells

J1 = "run-20261203-30-j1-regressors"
J1_OVERLAYS = ["run-20261206-35-j1-divfix", "run-20261206-39-j1-f1c718"]
RUN43 = "run-20261206-43-j-analysis"
WELL_ORDER = ["F1C", "F11", "F14", "F15D"]


def wins(a, b, higher=True):
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    k = int(((a > b) if higher else (a < b)).sum())
    med = float(np.median(a - b)) if higher else float(np.median(b - a))
    return k, len(a), (med if len(a) else np.nan)


def arm_tables(d: pd.DataFrame, lag_col: str = "r2_val") -> pd.DataFrame:
    """Per split-configuration and seed: the selected models' test R2 and RMSE.

    lag_col: column that selects each regressor's lag under the primary rule ("r2_val"; secondary:
    the inner-fold score). Regressor choice is always on validation R2."""
    g = KEY + ["model", "seed"]
    sel_v = pick(d, g, lag_col)
    sel_t, sel_tr = pick(d, g, "r2_test"), pick(d, g, "r2_train")
    b9 = pick(sel_v, KEY + ["seed"], "r2_val")
    b8 = pick(sel_v[sel_v.model != "LinReg"], KEY + ["seed"], "r2_val")
    bt = pick(sel_t, KEY + ["seed"], "r2_test")
    btr = pick(sel_tr, KEY + ["seed"], "r2_train")
    lin = sel_v[sel_v.model == "LinReg"]
    cols = ["model", "lag", "r2_test", "rmse_test_sm3d"]
    out = None
    for tag, t in (("b9", b9), ("b8", b8), ("bt", bt), ("btr", btr), ("lin", lin)):
        t = t[KEY + ["seed"] + cols].rename(columns={c: f"{tag}_{c}" for c in cols})
        out = t if out is None else out.merge(t, on=KEY + ["seed"], how="outer")
    out["inc_r2"] = out.bt_r2_test - out.b9_r2_test
    out["inc_rmse"] = out.b9_rmse_test_sm3d - out.bt_rmse_test_sm3d
    return out


def summarise(per_seed: pd.DataFrame, arm: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    num = [c for c in per_seed.columns if c.endswith(("r2_test", "rmse_test_sm3d")) or c.startswith("inc_")]
    p = per_seed.groupby(KEY)[num].mean().reset_index()
    rows = []
    for c in CFG_ORDER + ["all"]:
        q = p if c == "all" else p[p.config == c]
        for name, a, b in (("C1 best of nine > LinReg", "b9", "lin"), ("C1n best nonlinear > LinReg", "b8", "lin"),
                           ("C2b best of nine S-val > S-train", "b9", "btr")):
            k, n, m = wins(q[f"{a}_r2_test"], q[f"{b}_r2_test"])
            kr, nr, mr = wins(q[f"{a}_rmse_test_sm3d"], q[f"{b}_rmse_test_sm3d"], higher=False)
            rows.append({"arm": arm, "config": c, "comparison": name, "r2_wins": k, "r2_n": n, "r2_median_diff": m,
                         "rmse_wins": kr, "rmse_n": nr, "rmse_median_diff_sm3d": mr})
        rows.append({"arm": arm, "config": c, "comparison": "C2 increase, test-block choice over validation choice",
                     "r2_median_diff": float(q.inc_r2.median()), "r2_max": float(q.inc_r2.max()),
                     "rmse_median_diff_sm3d": float(q.inc_rmse.median()), "r2_n": int(q.inc_r2.notna().sum())})
    comp = pd.DataFrame(rows)
    wrows = []
    for w in WELL_ORDER + ["all"]:
        q = p if w == "all" else p[p.well == w]
        r = {"arm": arm, "well": w, "n_split_configs": len(q)}
        for tag in ("b9", "b8", "lin", "bt"):
            r[f"{tag}_r2_median"] = float(q[f"{tag}_r2_test"].median())
            r[f"{tag}_rmse_median_sm3d"] = float(q[f"{tag}_rmse_test_sm3d"].median())
        r["inc_r2_median"] = float(q.inc_r2.median())
        r["inc_rmse_median_sm3d"] = float(q.inc_rmse.median())
        for name, a in (("b9", "b9"), ("b8", "b8")):
            k, n, m = wins(q[f"{a}_r2_test"], q["lin_r2_test"])
            r[f"{name}_beats_lin_r2"] = f"{k}/{n}"
            r[f"{name}_minus_lin_r2_median"] = m
            k, n, m = wins(q[f"{a}_rmse_test_sm3d"], q["lin_rmse_test_sm3d"], higher=False)
            r[f"{name}_beats_lin_rmse"] = f"{k}/{n}"
            r[f"lin_minus_{name}_rmse_median_sm3d"] = m
        wrows.append(r)
    return comp, pd.DataFrame(wrows), p.assign(arm=arm)


def regression_check(comp: pd.DataFrame) -> list[str]:
    """The shuffled-osa arm must give run 43's C1 and C2 values."""
    ref = pd.read_csv(RESULTS_DIR / RUN43 / "comparisons.csv")
    msgs = []
    for c in CFG_ORDER:
        r = ref[ref.config == c].set_index("comparison").result
        q = comp[comp.config == c].set_index("comparison")
        k, n = int(q.loc["C1 best of nine > LinReg", "r2_wins"]), int(q.loc["C1 best of nine > LinReg", "r2_n"])
        mine = f"{k}/{n}, median diff {q.loc['C1 best of nine > LinReg', 'r2_median_diff']:+.3f}"
        assert mine == r["C1 best of nine (S-val) > ARX (S-val)"], (c, mine, r)
        inc = q.loc["C2 increase, test-block choice over validation choice"]
        mine = f"{inc.r2_median_diff:.3f}, {inc.r2_max:.3f}"
        assert mine == r["C2 optimism S-test - S-val (median, max)"], (c, mine, r)
        k, n = int(q.loc["C2b best of nine S-val > S-train", "r2_wins"]), int(q.loc["C2b best of nine S-val > S-train", "r2_n"])
        mine = f"{k}/{n}, median diff {q.loc['C2b best of nine S-val > S-train', 'r2_median_diff']:+.3f}"
        assert mine == r["C2 best of nine S-val > S-train"], (c, mine, r)
        msgs.append(f"{c}: C1, C2, C2b equal to {RUN43}")
    # RMSE counterparts: run 45 (rmse_journal.py, written into run 43's derived/ folder).
    ref = pd.read_csv(RESULTS_DIR / RUN43 / "derived" / "rmse_comparisons.csv")
    for c in CFG_ORDER + ["all"]:
        r = ref[ref.config == c].set_index("comparison").result
        q = comp[comp.config == c].set_index("comparison")
        for mine_name, ref_name in (("C1 best of nine > LinReg", "C1 best of nine (S-val) lower RMSE than LinReg (S-val)"),
                                    ("C2b best of nine S-val > S-train", "C2 best of nine S-val lower RMSE than S-train")):
            k, n = int(q.loc[mine_name, "rmse_wins"]), int(q.loc[mine_name, "rmse_n"])
            mine = f"{k}/{n}" if c == "all" else f"{k}/{n}, median diff {q.loc[mine_name, 'rmse_median_diff_sm3d']:+.1f}"
            assert mine == r[ref_name], (c, mine_name, mine, r[ref_name])
        inc = q.loc["C2 increase, test-block choice over validation choice", "rmse_median_diff_sm3d"]
        assert f"{inc:.1f}" == r["C2 optimism RMSE(S-val) - RMSE(S-test) (median, max)"].split(",")[0], (c, inc)
        msgs.append(f"{c}: RMSE C1, C2, C2b equal to run 45")
    return msgs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-id", required=True)
    ap.add_argument("--r1-run", default=None, help="R1 run directory; omitted -> shuffled-osa arm only (post hoc part)")
    args = ap.parse_args(argv)
    out = RESULTS_DIR / args.out_id
    out.mkdir(parents=True, exist_ok=True)
    arms = {"shuffled-osa": load(J1, J1_OVERLAYS)}
    n_r1 = 0
    if args.r1_run:
        r1 = load(args.r1_run)
        n_r1 = len(r1)
        exp = 4 * 3 * 4 * 9 * 10 * 6 * 2
        assert len(r1) == exp, f"R1 incomplete: {len(r1)} rows, expected {exp}"
        for tu in ("osa", "fr"):
            arms[f"chrono-{tu}"] = r1[r1.tuning == tu].drop(columns="tuning").reset_index(drop=True)
    comps, wtabs, pers = [], [], []
    for arm, d in arms.items():
        c, w, p = summarise(arm_tables(d), arm)
        comps.append(c), wtabs.append(w), pers.append(p)
        if arm == "shuffled-osa":
            for m in regression_check(c):
                print("regression check:", m)
    if args.r1_run:  # secondary rule: lag chosen on the inner-fold score of the arm's criterion
        for tu, col in (("osa", "inner_osa_r2"), ("fr", "inner_fr_r2")):
            c, w, p = summarise(arm_tables(arms[f"chrono-{tu}"], lag_col=col), f"chrono-{tu}/inner-lag")
            comps.append(c), wtabs.append(w), pers.append(p)
    comp, wt, per = pd.concat(comps, ignore_index=True), pd.concat(wtabs, ignore_index=True), pd.concat(pers, ignore_index=True)
    comp.to_csv(out / "comparisons.csv", index=False)
    wt.to_csv(out / "wells.csv", index=False)
    per.to_csv(out / "per_split_config.csv", index=False)

    # Tuning arms against each other: best of nine, best nonlinear and LinReg test R2 / RMSE (seed means).
    trows = []
    if args.r1_run:
        P = {a: per[per.arm == a].set_index(KEY) for a in ("shuffled-osa", "chrono-osa", "chrono-fr")}
        for a, b in (("chrono-fr", "chrono-osa"), ("chrono-osa", "shuffled-osa"), ("chrono-fr", "shuffled-osa")):
            for tag in ("b9", "b8", "lin"):
                x, y = P[a][f"{tag}_r2_test"].align(P[b][f"{tag}_r2_test"])
                k, n, m = wins(x, y)
                xr, yr = P[a][f"{tag}_rmse_test_sm3d"].align(P[b][f"{tag}_rmse_test_sm3d"])
                kr, nr, mr = wins(xr, yr, higher=False)
                trows.append({"first": a, "second": b, "model": tag, "r2_wins": f"{k}/{n}", "r2_median_diff": m,
                              "rmse_wins": f"{kr}/{nr}", "rmse_median_diff_sm3d": mr})
        r1 = load(args.r1_run)
        # Plan amendment 2026-12-17 (before any R1 score): how often the arm's criterion had no finite candidate,
        # so that the winner fell back to the first candidate (descriptive), per arm and regressor, over all lag
        # cells and over the S-val-selected lag of each regressor.
        dg = []
        for tu, col in (("osa", "inner_osa_r2"), ("fr", "inner_fr_r2")):
            q = r1[r1.tuning == tu]
            sv = pick(q, KEY + ["model", "seed"], "r2_val")
            for m in list(q.model.unique()) + ["all"]:
                a = q if m == "all" else q[q.model == m]
                b = sv if m == "all" else sv[sv.model == m]
                dg.append({"arm": f"chrono-{tu}", "model": m, "lag_cells": len(a),
                           "share_no_finite_candidate": float(np.isneginf(a[col]).mean()),
                           "share_at_sval_lag": float(np.isneginf(b[col]).mean()),
                           "inner_failed_fits_total": int(a.inner_failed_fits.sum())})
        pd.DataFrame(dg).to_csv(out / "degenerate_tuning.csv", index=False)
        print(pd.DataFrame(dg).to_string(index=False))
        same = r1[r1.tuning == "osa"].same_candidate_both
        trows.append({"first": "chrono-osa and chrono-fr choose the same candidate (share of lag cells)",
                      "second": "", "model": "all", "r2_wins": f"{int(same.sum())}/{len(same)}"})
    tt = pd.DataFrame(trows)
    tt.to_csv(out / "tuning_arms.csv", index=False)

    # Pre-registered statements K1-K4 (plan section R1.5), per arm.
    krows = []
    for arm in [a for a in comp.arm.unique()]:
        q = comp[comp.arm == arm].set_index(["config", "comparison"])
        inc = [q.loc[(c, "C2 increase, test-block choice over validation choice"), "r2_median_diff"] for c in CFG_ORDER]
        c1 = [q.loc[(c, "C1 best of nine > LinReg"), "r2_median_diff"] for c in CFG_ORDER]
        c1n_all = q.loc[("all", "C1n best nonlinear > LinReg"), "r2_median_diff"]
        inc_all = q.loc[("all", "C2 increase, test-block choice over validation choice"), "r2_median_diff"]
        sv = q.loc[("all", "C2b best of nine S-val > S-train")]
        krows += [
            {"arm": arm, "statement": "K1 median increase > 0 in every configuration", "holds": all(v > 0 for v in inc),
             "values": ", ".join(f"{v:.3f}" for v in inc)},
            {"arm": arm, "statement": "K2 overall median increase > every per-configuration median C1 difference",
             "holds": all(inc_all > v for v in c1), "values": f"{inc_all:.3f} vs " + ", ".join(f"{v:+.3f}" for v in c1)},
            {"arm": arm, "statement": "K3 overall median increase > |overall median C1n difference|",
             "holds": inc_all > abs(c1n_all), "values": f"{inc_all:.3f} vs {c1n_all:+.3f}"},
            {"arm": arm, "statement": "K4 S-val beats S-train in more than half of the split-configurations",
             "holds": sv.r2_wins > sv.r2_n / 2, "values": f"{int(sv.r2_wins)}/{int(sv.r2_n)}"},
        ]
    kt = pd.DataFrame(krows)
    kt.to_csv(out / "statements.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "inputs": {J1: "with overlays " + ", ".join(J1_OVERLAYS), "r1_run": args.r1_run, "r1_rows": n_r1},
        "regression_check": RUN43, "git_commit": git_commit(),
        "design": "reports/2026-12-17-revision-plan.md"}, indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 500,
                           "display.float_format", "{:.3f}".format):
        print(comp.to_string(index=False))
        print(wt.to_string(index=False))
        if len(tt):
            print(tt.to_string(index=False))
        print(kt.to_string(index=False))


if __name__ == "__main__":
    main()
