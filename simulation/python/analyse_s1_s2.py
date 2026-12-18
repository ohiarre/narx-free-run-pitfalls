"""Analysis of S1 (run 50) and S2 (run 51), quantities as fixed in
reports/2026-12-08-q1-strengthening-plan.md, Sections S1.6 and S2.

  .venv\\Scripts\\python analyse_s1_s2.py --s1 run-20261208-50-s1-synth --s2 run-20261208-51-s2-synth \
      --run-id run-20261208-52-s1s2-analysis
"""
from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from run_reproduction import RESULTS_DIR, git_commit

N_BOOT = 2000
KEY = ["scenario", "replicate", "fold", "config"]


def pick(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Row of the max of `col` per split-configuration; diverged (NaN) ranks last; ties -> first in order."""
    d = df.assign(_s=df[col].fillna(-np.inf)).sort_values(KEY + ["model", "lag"])
    return d.loc[d.groupby(KEY)["_s"].idxmax()].set_index(KEY)


def boot_ci(per_rep: pd.Series, fn=np.mean, seed=0) -> tuple[float, float]:
    """Percentile bootstrap over replicates of fn of the replicate values."""
    x = per_rep.dropna().to_numpy()
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


def s1(run: str, out) -> list[str]:
    files = sorted(glob.glob(str(RESULTS_DIR / run / "cells" / "*.csv")))
    d = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    d.drop(columns=["best_params"]).to_csv(out / "s1_all_candidates.csv", index=False)
    lines = [f"S1: {len(files)} task files, {len(d)} candidate rows"]
    rows = []
    for pool, dd in (("K24", d), ("K6", d[d.model == "LinReg"])):
        v, t = pick(dd, "r2_val"), pick(dd, "r2_test")
        p = pd.DataFrame({"val_model": v.model, "val_lag": v.lag, "test_model": t.model, "test_lag": t.lag,
                          "T_val": v.r2_test, "T_test": t.r2_test, "N_val": v.r2_next, "N_test": t.r2_next})
        if "r2_fresh" in dd:
            p["G_val"], p["G_test"] = v.r2_fresh, t.r2_fresh
            g_star = dd.groupby(KEY)["r2_fresh"].max()
            p["G_star"] = g_star
        p["delta"] = p.T_test - p.T_val
        p["delta_N"] = p.N_test - p.N_val
        p["beta"] = p.delta - p.delta_N
        if "G_val" in p:
            p["delta_G"] = p.G_test - p.G_val
            p["b"] = p.delta - p.delta_G
            p["regret_val"] = p.G_star - p.G_val
            p["regret_test"] = p.G_star - p.G_test
            p["beta_minus_b"] = p.beta - p.b
        p["same_choice"] = (p.val_model == p.test_model) & (p.val_lag == p.test_lag)
        p = p.reset_index().assign(pool=pool)
        rows.append(p)
    P = pd.concat(rows, ignore_index=True)
    P.to_csv(out / "s1_per_split.csv", index=False)

    summ = []
    for (pool, sc, cfg), q in P.groupby(["pool", "scenario", "config"]):
        r = {"pool": pool, "scenario": sc, "config": cfg, "n": len(q), "same_choice": int(q.same_choice.sum()),
             "T_val_diverged": int(q.T_val.isna().sum()), "N_diverged_any": int((q.N_val.isna() | q.N_test.isna()).sum())}
        cols = ["delta", "delta_N", "beta"] + (["delta_G", "b", "regret_val", "regret_test", "beta_minus_b"]
                                               if q.get("G_val") is not None and q.G_val.notna().any() else [])
        for c in cols:
            x = q[c]
            per_rep = q.groupby("replicate")[c].mean()   # replicate = independent unit
            lo, hi = boot_ci(per_rep)
            r |= {f"{c}_mean": x.mean(), f"{c}_median": x.median(), f"{c}_ci_lo": lo, f"{c}_ci_hi": hi}
        if "delta_G" in cols:
            r["share_delta_G_neg"] = float((q.delta_G < 0).mean())
            ok = q[["beta", "b"]].dropna()
            r["spearman_beta_b"] = float(stats.spearmanr(ok.beta, ok.b).statistic) if len(ok) > 2 else np.nan
        summ.append(r)
    S = pd.DataFrame(summ)
    S.to_csv(out / "s1_summary.csv", index=False)
    show = ["pool", "scenario", "config", "n", "delta_median", "delta_mean", "delta_G_mean", "delta_G_ci_lo",
            "delta_G_ci_hi", "b_mean", "b_ci_lo", "b_ci_hi", "beta_median", "beta_minus_b_median",
            "spearman_beta_b", "delta_N_median", "regret_val_mean", "regret_test_mean", "share_delta_G_neg"]
    lines.append(S[[c for c in show if c in S]].round(3).to_string(index=False))
    return lines


def s2(run: str, out) -> list[str]:
    files = sorted(glob.glob(str(RESULTS_DIR / run / "cells" / "*.json")))
    d = pd.DataFrame([json.loads(open(f).read()) for f in files])
    d["D"] = d.G_oer - d.G_arx
    d.to_csv(out / "s2_cells.csv", index=False)
    summ = []
    for (sc, cfg, n), q in d.groupby(["scenario", "config", "order"]):
        lo, hi = boot_ci(q.set_index("replicate").D)
        r = {"scenario": sc, "config": cfg, "order": n, "n": len(q), "D_median": q.D.median(), "D_mean": q.D.mean(),
             "D_ci_lo": lo, "D_ci_hi": hi, "share_D_pos": float((q.D > 0).mean()),
             "G_arx_median": q.G_arx.median(), "G_oer_median": q.G_oer.median(),
             "div_arx": int(q.diverged_arx.sum()), "div_oer": int(q.diverged_oer.sum())}
        if n == 2:
            r |= {"f_err_arx_median": q.f_err_arx.median(), "f_err_oer_median": q.f_err_oer.median()}
        summ.append(r)
    S = pd.DataFrame(summ)
    S.to_csv(out / "s2_summary.csv", index=False)
    return [f"S2: {len(files)} task files", S.round(4).to_string(index=False)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1")
    ap.add_argument("--s2")
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    out = RESULTS_DIR / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    if a.s1:
        lines += s1(a.s1, out)
    if a.s2:
        lines += s2(a.s2, out)
    (out / "_summary.txt").write_text("\n".join(lines) + "\n")
    (out / "manifest.json").write_text(json.dumps({"run_id": a.run_id, "s1": a.s1, "s2": a.s2, "n_boot": N_BOOT,
                                                   "git_commit": git_commit(),
                                                   "finished": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
