"""Descriptive summaries of the run-34 tables, for the Results section of the journal manuscript.

Reads simulation/results/<analysis>/*.csv (written by analyse_journal.py) and the run-31 cells, and writes
<analysis>/derived/summary.csv: one row per quantity (section, quantity, config, value). Nothing is
re-selected or re-fitted here; every quantity is a count, median or share of a column that the
pre-registered analysis already produced. Added 2026-12-06, after the analysis had run (descriptive,
not part of the plan's comparison list; labelled as such in the run-34 record).

  .venv\\Scripts\\python summarise_journal.py --analysis run-20261203-34-j-analysis
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analyse_journal import load
from run_reproduction import RESULTS_DIR

KEY = ["well", "fold", "config"]
J2 = "run-20261203-31-j2-oe"
KAPPA_MAX = 1 - 1e-6  # sidrepro.oe_stable.KAPPA_MAX (run 31 manifest)
CFGS = ["siso", "siso_uk", "miso", "miso_uk", "all"]


def by_cfg(df: pd.DataFrame):
    for c in CFGS:
        yield c, (df if c == "all" else df[df.config == c])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    A = RESULTS_DIR / ap.parse_args(argv).analysis
    rows = []

    def add(sec, q, c, v):
        rows.append({"section": sec, "quantity": q, "config": c, "value": v})

    # J1: seed-mean per split-configuration.
    ps = pd.read_csv(A / "j1_per_seed.csv")
    p = ps.groupby(KEY)[["best_val_r2_test", "best_train_r2_test", "best_test_r2_test", "optimism",
                         "arx_r2_test"]].mean().reset_index()
    for c, q in by_cfg(p):
        add("J1", "n split-configurations", c, len(q))
        for col in ["best_val_r2_test", "best_train_r2_test", "best_test_r2_test", "arx_r2_test", "optimism"]:
            add("J1", f"median {col}", c, round(float(q[col].median()), 3))
        add("J1", "splits with best_val_r2_test < 0", c, int((q.best_val_r2_test < 0).sum()))
        add("J1", "splits with arx_r2_test < 0", c, int((q.arx_r2_test < 0).sum()))
        add("J1", "median (S-train - S-val) test R2", c,
            round(float((q.best_train_r2_test - q.best_val_r2_test).median()), 3))
    for w, q in p.groupby("well"):
        add("J1", f"median best_val_r2_test, well {w}", "all", round(float(q.best_val_r2_test.median()), 3))
        add("J1", f"median arx_r2_test, well {w}", "all", round(float(q.arx_r2_test.median()), 3))
    # Per seed: optimism > 0 share (S-test can only be >= S-val by construction).
    add("J1", "per-seed optimism: median", "all", round(float(ps.optimism.median()), 3))
    add("J1", "per-seed optimism > 0.1: share", "all", round(float((ps.optimism > 0.1).mean()), 3))

    # J1: which regressor S-val picks (480 = 48 split-configurations x 10 seeds).
    wc = pd.read_csv(A / "j1_winner_counts.csv").set_index("config")
    tot = wc.sum()
    for m, v in tot.sort_values(ascending=False).items():
        add("J1", f"S-val winner count {m} (of {int(tot.sum())})", "all", int(v))

    # J1 / C6: seed spread of the test R2 under S-val, per regressor (over 48 split-configurations).
    ss = pd.read_csv(A / "j1_seed_stats.csv")
    ss["range"] = ss["max"] - ss["min"]
    for m, q in ss.groupby("model"):
        add("C6", f"median seed sd of test R2, {m}", "all", round(float(q["std"].median()), 3))
        add("C6", f"median seed range of test R2, {m}", "all", round(float(q["range"].median()), 3))
        add("C6", f"splits with seed range > 0.1, {m}", "all", int((q["range"] > 0.1).sum()))
    # Best of nine itself across seeds.
    bs = ps.groupby(KEY).best_val_r2_test.agg(lambda s: s.max() - s.min())
    add("C6", "median seed range of best-of-nine (S-val) test R2", "all", round(float(bs.median()), 3))
    add("C6", "splits with best-of-nine seed range > 0.1", "all", int((bs > 0.1).sum()))

    # J2: selected models under S-val.
    s2 = pd.read_csv(A / "j2_selected.csv")
    s2v = s2[s2.rule == "val"]
    for c, q in by_cfg(s2v):
        for v in ["ARX", "OE-r", "OE-s-rej"]:
            qq = q[q.variant == v]
            add("J2", f"median test R2 {v}", c, round(float(qq.r2_test.median()), 3))
            add("J2", f"n {v}", c, len(qq))
    r = s2v[s2v.variant == "OE-r"]
    add("J2", "selected OE-r: rho > 0.99", "all", int((r.rho > 0.99).sum()))
    add("J2", "selected OE-r: n", "all", len(r))
    add("J2", "selected OE-r: median restarts within 1e-6 of best cost", "all", float(r.n_restarts_at_best.median()))
    add("J2", "selected OE-r: restarts at best = 20", "all", int((r.n_restarts_at_best == 20).sum()))
    add("J2", "selected OE-r: restarts at best = 1", "all", int((r.n_restarts_at_best == 1).sum()))
    spread = (r.test_max - r.test_min)
    add("J2", "selected OE-r: median restart spread of test R2", "all", round(float(spread.median()), 3))
    add("J2", "selected OE-r: restart spread > 0.1", "all", int((spread > 0.1).sum()))
    # All OE-r fits (run 31 cells with the J2 overlays of the analysis manifest, as analyse_journal.load
    # applies them; fix 2026-12-06: before, the overlays were ignored here): saturated reflection
    # coefficient, pole radius.
    overlays = json.loads((A / "manifest.json").read_text()).get("overlays", {}).get(J2, [])
    j2 = load(J2, overlays)
    ra = j2[j2.variant == "OE-r"]
    add("J2", "all OE-r fits", "all", len(ra))
    add("J2", "all OE-r fits: max|kappa| = KAPPA_MAX (saturated)", "all",
        int((ra.max_abs_kappa >= KAPPA_MAX - 1e-15).sum()))
    add("J2", "all OE-r fits: rho > 0.99", "all", int((ra.rho > 0.99).sum()))
    add("J2", "all OE-r fits: rho > 0.995 (root-finding)", "all", int((ra.rho > 0.995).sum()))
    add("J2", "all OE-r fits: status 0 (iteration limit)", "all", int((ra.status == 0).sum()))
    a = s2v[s2v.variant == "ARX"]
    add("J2", "selected ARX: rho >= 1", "all", int((a.rho >= 1).sum()))
    add("J2", "selected ARX: n", "all", len(a))

    # J3: selected models, seed-mean per split-configuration.
    s3 = pd.read_csv(A / "j3_selected.csv")
    m3 = s3.groupby(KEY + ["model"])["r2_test"].mean().unstack().reset_index()
    for c, q in by_cfg(m3):
        for v in ["MLP-OSA", "MLP-SIM", "POLY-OSA", "POLY-SIM"]:
            add("J3", f"median test R2 {v} (finite)", c, round(float(q[v].median()), 3))
            add("J3", f"splits with {v} test R2 < -1", c, int((q[v] < -1).sum()))
            add("J3", f"splits with {v} missing (all selected fits diverged)", c, int(q[v].isna().sum()))
    st = s3[s3.model.str.startswith("MLP")]
    for v, q in st.groupby("model"):
        add("J3", f"selected {v} fits at maxiter (status 1)", "all", int((q.status == 1).sum()))
        add("J3", f"selected {v} fits", "all", len(q))

    # C8: split-configurations (seed mean) without a finite correct / D2 test R2.
    d2 = pd.read_csv(A / "j4_d2.csv").groupby(KEY + ["model"])[["r2_test", "r2_test_d2"]].mean().reset_index()
    for m, q in d2.groupby("model"):
        add("C8", f"{m}: correct free run missing (all seeds diverged)", "all", int(q.r2_test.isna().sum()))
        add("C8", f"{m}: D2 missing (all seeds diverged)", "all", int(q.r2_test_d2.isna().sum()))

    # C5 per split: which simulation-error model wins on validation.
    c5 = pd.read_csv(A / "c5_per_seed.csv")
    for m, v in c5.simerr_model.value_counts().items():
        add("C5", f"validation-chosen sim-error model {m} (per seed, of {len(c5)})", "all", int(v))
    add("C5", "chosen sim-error model diverged on test (per seed)", "all", int(c5.simerr_r2_test.isna().sum()))

    out = A / "derived"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 80):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
