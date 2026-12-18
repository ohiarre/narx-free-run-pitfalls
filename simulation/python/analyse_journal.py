"""Analysis of journal phase J runs (J1-J4) with the pre-registered selection rules.

Plan: reports/2026-12-03-journal-experiment-plan.md, Sections 3-6. Reads only the run directories;
writes CSV tables to simulation/results/<out-id>/ and prints the summaries.

Selection rules (per split-configuration = well x fold x configuration):
  S-val   lag (and hyperparameters) with the highest validation free-run R2; best of nine by the
          validation R2 of each regressor at its selected lag. Primary.
  S-train the same with training free-run R2 (the paper's Section 3.7 rule).
  S-test  the same with test R2 (oracle; measures optimism only).
Missing R2 (diverged free run) ranks last.

  .venv\\Scripts\\python analyse_journal.py --out-id run-20261203-34-j-analysis
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_reproduction import RESULTS_DIR, git_commit

J1 = "run-20261203-30-j1-regressors"
J2 = "run-20261203-31-j2-oe"
J3 = "run-20261203-32-j3-simnet"
CFG_ORDER = ["siso", "siso_uk", "miso", "miso_uk"]
KEY = ["well", "fold", "config"]


def load(run: str, overlays: list[str] | str | None = None) -> pd.DataFrame:
    """Cells of `run`; a cell file of the same name in an overlay run (a re-run of that cell) replaces
    it. Overlays are applied in the order given, so a later overlay wins."""
    files = {Path(f).name: f for f in sorted(glob.glob(str(RESULTS_DIR / run / "cells" / "*.csv")))}
    for overlay in ([overlays] if isinstance(overlays, str) else overlays or []):
        for f in sorted(glob.glob(str(RESULTS_DIR / overlay / "cells" / "*.csv"))):
            assert Path(f).name in files, f"overlay cell {f} has no counterpart in {run}"
            files[Path(f).name] = f
    return pd.concat([pd.read_csv(files[k]) for k in sorted(files)], ignore_index=True) if files else pd.DataFrame()


def pick(df: pd.DataFrame, group: list[str], by: str) -> pd.DataFrame:
    """Row with the highest `by` within each group; NaN ranks last; ties -> first row (lowest lag)."""
    d = df.assign(_s=df[by].fillna(-np.inf)).sort_values(group + ["_s"], ascending=[True] * len(group) + [False],
                                                          kind="mergesort")
    return d.groupby(group, sort=False).head(1).drop(columns="_s")


def j1_tables(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    g = KEY + ["model", "seed"]
    sel = {}
    for rule, col in (("val", "r2_val"), ("train", "r2_train"), ("test", "r2_test")):
        s = pick(d, g, col)
        sel[rule] = s
        s.assign(rule=rule).to_csv(OUT / f"j1_selected_lag_{rule}.csv", index=False)
    # Per-regressor seed statistics of the test R2 under S-val.
    sv = sel["val"]
    stats = sv.groupby(KEY + ["model"])["r2_test"].agg(["mean", "std", "min", "max", "median", "count"]).reset_index()
    stats["diverged_test"] = sv.groupby(KEY + ["model"])["diverged_test"].sum().values
    out["j1_seed_stats"] = stats
    # Best of nine per split-configuration and seed under each rule.
    rows = []
    for rule, col in (("val", "r2_val"), ("train", "r2_train"), ("test", "r2_test")):
        b = pick(sel[rule], KEY + ["seed"], col)
        rows.append(b.assign(rule=rule))
    best = pd.concat(rows, ignore_index=True)
    out["j1_best_of_nine"] = best[KEY + ["seed", "rule", "model", "lag", "r2_train", "r2_val", "r2_test", "rmse_test_sm3d"]]
    # ARX (LinReg) under S-val, for C1.
    arx = sv[sv.model == "LinReg"][KEY + ["seed", "lag", "r2_test", "rmse_test_sm3d"]].rename(
        columns={"lag": "arx_lag", "r2_test": "arx_r2_test", "rmse_test_sm3d": "arx_rmse_test"})
    piv = best.pivot_table(index=KEY + ["seed"], columns="rule", values="r2_test").reset_index()
    piv = piv.rename(columns={"val": "best_val_r2_test", "train": "best_train_r2_test", "test": "best_test_r2_test"})
    piv["optimism"] = piv["best_test_r2_test"] - piv["best_val_r2_test"]
    piv = piv.merge(arx, on=KEY + ["seed"], how="left")
    out["j1_per_seed"] = piv
    out["j1_split_summary"] = piv.groupby(KEY)[["best_val_r2_test", "best_train_r2_test", "best_test_r2_test",
                                                 "optimism", "arx_r2_test"]].agg(["mean", "std", "min", "max"])
    # Which regressor S-val picks, how often.
    out["j1_winner_counts"] = best[best.rule == "val"].groupby(["config", "model"]).size().unstack(fill_value=0)
    # J4: D2 vs correct free run for LinReg / PolyReg at the S-val lag (lag chosen on correct free run).
    d2 = sv[sv.model.isin(["LinReg", "PolyReg"])][KEY + ["model", "seed", "lag", "r2_val", "r2_test",
                                                         "r2_val_d2", "r2_test_d2", "diverged_test_d2"]]
    out["j4_d2"] = d2
    return out


def j2_tables(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    # OE-r model per lag = restart with the lowest training cost.
    r = d[d.variant == "OE-r"].copy()
    rbest = pick(r.assign(neg=-r["cost_train"]), KEY + ["lag"], "neg").drop(columns="neg")
    # Restart spread per lag.
    spread = r.groupby(KEY + ["lag"]).agg(test_min=("r2_test", "min"), test_median=("r2_test", "median"),
                                          test_max=("r2_test", "max"), n_diverged_test=("diverged_test", "sum"),
                                          fp_rejections=("fp_rejections", "sum"),
                                          end_exact_unstable=("end_exact_stable", lambda s: int((~s.astype(bool)).sum())),
                                          rho_gt_099=("rho", lambda s: int((s > 0.99).sum()))).reset_index()
    best_cost = r.groupby(KEY + ["lag"])["cost_train"].transform("min")
    r["near_best"] = (r["cost_train"] - best_cost) <= 1e-6 * best_cost
    spread = spread.merge(r.groupby(KEY + ["lag"])["near_best"].sum().rename("n_restarts_at_best").reset_index(),
                          on=KEY + ["lag"])
    variants = pd.concat([d[d.variant.isin(["ARX", "OE-s-rej"])], rbest], ignore_index=True)
    rows = []
    for rule, col in (("val", "r2_val"), ("train", "r2_train")):
        s = pick(variants, KEY + ["variant"], col)
        rows.append(s.assign(rule=rule))
    sel = pd.concat(rows, ignore_index=True)
    sel = sel.merge(spread, on=KEY + ["lag"], how="left", suffixes=("", "_spread"))
    out["j2_selected"] = sel[KEY + ["rule", "variant", "lag", "r2_train", "r2_val", "r2_test", "rmse_test_sm3d",
                                    "rho", "test_min", "test_median", "test_max", "n_restarts_at_best"]]
    out["j2_spread_all_lags"] = spread
    # Boundary diagnostics over all fits.
    oes = d[d.variant == "OE-s-rej"]
    out["j2_boundary"] = pd.DataFrame([{
        "OE-s-rej fits": len(oes), "OE-s-rej rho>=0.999": int((oes.rho >= 0.999).sum()),
        "OE-r fits (all restarts)": len(r), "OE-r rho>0.99": int((r.rho > 0.99).sum()),
        "OE-r rho max": float(r.rho.max()), "OE-r fp rejections (total)": int(r.fp_rejections.sum()),
        "OE-r fits with any fp rejection": int((r.fp_rejections > 0).sum()),
        "OE-r end not exactly stable": int((~r.end_exact_stable.astype(bool)).sum()),
        "OE-r selected (lowest cost) rho>0.99": int((rbest.rho > 0.99).sum()), "OE-r selected fits": len(rbest),
        "ARX unstable (rho>=1)": int((d[d.variant == "ARX"].rho >= 1).sum()), "ARX fits": int((d.variant == "ARX").sum()),
    }])
    return out


def j3_tables(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    g = KEY + ["model", "seed"]
    sv = pick(d, g, "r2_val")
    out["j3_selected"] = sv[g + ["lag", "H", "alpha", "r2_train", "r2_val", "r2_test", "rmse_test_sm3d",
                                 "diverged_test", "nit", "status"]]
    stats = sv.groupby(KEY + ["model"])["r2_test"].agg(["mean", "std", "min", "max", "median", "count"]).reset_index()
    out["j3_seed_stats"] = stats
    out["j3_divergence"] = d.groupby(["model", "config"]).agg(fits=("r2_test", "size"),
                                                             diverged_test=("diverged_test", "sum"),
                                                             diverged_val=("diverged_val", "sum")).reset_index()
    return out


def wins(a: pd.Series, b: pd.Series) -> str:
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    return f"{int((a > b).sum())}/{len(a)}" + (f", median diff {np.median(a - b):+.3f}" if len(a) else "")


def comparisons(t1, t2, t3) -> pd.DataFrame:
    """Pre-registered comparisons C1-C5, C8 per configuration across the 12 well-fold splits
    (seed-mean values for seeded models)."""
    rows = []
    if t1:
        p = t1["j1_per_seed"].groupby(KEY)[["best_val_r2_test", "best_train_r2_test", "best_test_r2_test",
                                             "optimism", "arx_r2_test"]].mean().reset_index()
        for c in CFG_ORDER:
            q = p[p.config == c]
            if q.empty:
                continue
            rows += [
                {"config": c, "comparison": "C1 best of nine (S-val) > ARX (S-val)", "result": wins(q.best_val_r2_test, q.arx_r2_test)},
                {"config": c, "comparison": "C2 optimism S-test - S-val (median, max)",
                 "result": f"{q.optimism.median():.3f}, {q.optimism.max():.3f}"},
                {"config": c, "comparison": "C2 best of nine S-val > S-train", "result": wins(q.best_val_r2_test, q.best_train_r2_test)},
            ]
        dd = t1["j4_d2"].groupby(KEY + ["model"])[["r2_test", "r2_test_d2"]].mean().reset_index()
        for c in CFG_ORDER:
            for m in ("LinReg", "PolyReg"):
                q = dd[(dd.config == c) & (dd.model == m)]
                if len(q):
                    rows.append({"config": c, "comparison": f"C8 {m}: correct free run > D2",
                                 "result": wins(q.r2_test, q.r2_test_d2) + f"; D2 missing (diverged) {int(q.r2_test_d2.isna().sum())}"})
    if t2:
        s = t2["j2_selected"]
        s = s[s.rule == "val"].pivot_table(index=KEY, columns="variant", values="r2_test").reset_index()
        for c in CFG_ORDER:
            q = s[s.config == c]
            if len(q):
                rows.append({"config": c, "comparison": "C3 OE-r > ARX (both S-val)", "result": wins(q["OE-r"], q["ARX"])})
                if "OE-s-rej" in q:
                    rows.append({"config": c, "comparison": "C7 OE-r > OE-s-rej (both S-val)", "result": wins(q["OE-r"], q["OE-s-rej"])})
    if t3:
        m = t3["j3_selected"].groupby(KEY + ["model"])["r2_test"].mean().unstack().reset_index()
        for c in CFG_ORDER:
            q = m[m.config == c]
            if len(q):
                for fam in ("MLP", "POLY"):
                    if f"{fam}-SIM" in q and f"{fam}-OSA" in q:
                        rows.append({"config": c, "comparison": f"C4 {fam}-SIM > {fam}-OSA (S-val, seed-mean)",
                                     "result": wins(q[f"{fam}-SIM"], q[f"{fam}-OSA"])})
    if t1 and t2 and t3:
        # C5: per seed, best simulation-error model among OE-r, MLP-SIM (seed s), POLY-SIM by validation R2.
        oe_r = t2["j2_selected"].query("rule == 'val' and variant == 'OE-r'")[KEY + ["r2_val", "r2_test"]]
        j3s = t3["j3_selected"]
        rows_c5 = []
        for seed in sorted(t1["j1_per_seed"].seed.unique()):
            cand = pd.concat([oe_r.assign(model="OE-r"),
                              j3s[(j3s.model == "MLP-SIM") & (j3s.seed == seed)][KEY + ["r2_val", "r2_test", "model"]],
                              j3s[j3s.model == "POLY-SIM"][KEY + ["r2_val", "r2_test", "model"]]], ignore_index=True)
            b = pick(cand, KEY, "r2_val").assign(seed=seed)
            rows_c5.append(b)
        c5 = pd.concat(rows_c5, ignore_index=True).rename(columns={"r2_test": "simerr_r2_test", "model": "simerr_model"})
        c5 = c5.merge(t1["j1_per_seed"][KEY + ["seed", "best_val_r2_test"]], on=KEY + ["seed"])
        c5.to_csv(OUT / "c5_per_seed.csv", index=False)
        cm = c5.groupby(KEY)[["simerr_r2_test", "best_val_r2_test"]].mean().reset_index()
        for c in CFG_ORDER:
            q = cm[cm.config == c]
            if len(q):
                rows.append({"config": c, "comparison": "C5 best sim-error model > best of nine (S-val, seed-mean)",
                             "result": wins(q.simerr_r2_test, q.best_val_r2_test)})
    return pd.DataFrame(rows)


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-id", required=True)
    ap.add_argument("--j1-overlay", nargs="*", default=[],
                    help="runs whose cells replace those of run 30, applied in order (later wins)")
    ap.add_argument("--j2-overlay", nargs="*", default=[], help="the same for run 31")
    ap.add_argument("--j3-overlay", nargs="*", default=[], help="the same for run 32")
    args = ap.parse_args(argv)
    OUT = RESULTS_DIR / args.out_id
    OUT.mkdir(parents=True, exist_ok=True)
    t1 = t2 = t3 = {}
    d1, d2, d3 = load(J1, args.j1_overlay), load(J2, args.j2_overlay), load(J3, args.j3_overlay)
    if len(d1):
        t1 = j1_tables(d1)
    if len(d2):
        t2 = j2_tables(d2)
    if len(d3):
        t3 = j3_tables(d3)
    for name, df in {**t1, **t2, **t3}.items():
        df.to_csv(OUT / f"{name}.csv", index=not isinstance(df.index, pd.RangeIndex))
    comp = comparisons(t1, t2, t3)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "inputs": {J1: len(d1), J2: len(d2), J3: len(d3)}, "git_commit": git_commit(),
        "overlays": {J1: args.j1_overlay, J2: args.j2_overlay, J3: args.j3_overlay},
        "overlay_cells": {r: len(glob.glob(str(RESULTS_DIR / r / "cells" / "*.csv")))
                          for r in args.j1_overlay + args.j2_overlay + args.j3_overlay},
        "cells": {r: len(glob.glob(str(RESULTS_DIR / r / "cells" / "*.csv"))) for r in (J1, J2, J3)}}, indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        print(comp.to_string(index=False))


OUT = Path(".")
if __name__ == "__main__":
    main()
