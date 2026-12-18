"""Figures of the journal manuscript (phase J), from the tables of analyse_journal.py.

  .venv\\Scripts\\python make_figures_journal.py --analysis run-20261203-34-j-analysis

Every point is one split-configuration (well x fold x configuration); seeded models are averaged
over their ten seeds. Test-block free-run R2 under the S-val rule. Values below R2_FLOOR are drawn
at the floor with an open marker (R2 on a short block can be very negative; exact values are in
the CSV tables).
"""
from __future__ import annotations

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run_reproduction import RESULTS_DIR  # noqa: E402
from sidrepro.data import REPO_ROOT  # noqa: E402

FIG = REPO_ROOT / "simulation" / "figures"
KEY = ["well", "fold", "config"]
# Validated categorical palette (dataviz reference, light mode: all checks pass; contrast WARN is
# relieved by distinct markers and the legend).
CFG = {"siso": ("SISO", "#257de0", "o"), "siso_uk": ("SISO+$u_k$", "#f47230", "s"),
       "miso": ("MISO", "#00b894", "^"), "miso_uk": ("MISO+$u_k$", "#f2a600", "D")}
R2_FLOOR = -1.0
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#888888",
                     "xtick.color": "#555555", "ytick.color": "#555555", "axes.labelcolor": "#222222",
                     "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})


def scatter(ax, df, x, y, xlabel, ylabel, title):
    for cfg, (lab, col, mk) in CFG.items():
        q = df[df.config == cfg]
        xv, yv = q[x].to_numpy(float), q[y].to_numpy(float)
        ok = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[ok], yv[ok]
        clip = (xv < R2_FLOOR) | (yv < R2_FLOOR)
        ax.scatter(np.maximum(xv[~clip], R2_FLOOR), np.maximum(yv[~clip], R2_FLOOR), s=16, marker=mk,
                   color=col, edgecolor="white", linewidth=0.5, label=lab, zorder=3)
        ax.scatter(np.maximum(xv[clip], R2_FLOOR), np.maximum(yv[clip], R2_FLOOR), s=16, marker=mk,
                   facecolor="none", edgecolor=col, linewidth=0.8, zorder=3)
    ax.plot([R2_FLOOR, 1], [R2_FLOOR, 1], color="#999999", lw=0.7, ls="--", zorder=1)
    ax.set_xlim(R2_FLOOR - 0.05, 1.02)
    ax.set_ylim(R2_FLOOR - 0.05, 1.02)
    ax.set_aspect("equal")
    ax.grid(color="#e6e6e6", lw=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--prefix", default="j_fig", help="file-name prefix (j_fig: case-study draft; js_fig: standalone manuscript)")
    args = ap.parse_args(argv)
    A = RESULTS_DIR / args.analysis
    # Names as in the text (2026-12-06 naming fix): LinReg = linear regressor of the nine (the case
    # study's "ARX"); ARX-LS = unconstrained least-squares ARX (J2); the polynomial regressor of the nine
    # and the polynomial NARX of J3 are PolyReg / POLY in both drafts (case study aligned 2026-12-06);
    # the tanh MLP of J3 is tMLP (2026-12-07), the MLP of the nine stays "MLP".
    poly, polyreg = "POLY", "PolyReg"

    # Figure: selection (best of nine vs LinReg under S-val; S-test vs S-val).
    p = pd.read_csv(A / "j1_per_seed.csv").groupby(KEY)[["best_val_r2_test", "best_test_r2_test",
                                                       "best_train_r2_test", "arx_r2_test"]].mean().reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), layout="constrained")
    scatter(ax[0], p, "arx_r2_test", "best_val_r2_test", "LinReg, test $R^2$", "best of nine, test $R^2$",
            "(a) S-val: best of nine vs LinReg")
    scatter(ax[1], p, "best_val_r2_test", "best_test_r2_test", "selected on validation", "selected on test",
            "(b) test $R^2$: S-test vs S-val")
    scatter(ax[2], p, "best_val_r2_test", "best_train_r2_test", "selected on validation", "selected on training",
            "(c) test $R^2$: S-train vs S-val")
    fig.legend(*ax[2].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=7, handletextpad=0.2)
    save(fig, f"{args.prefix}_selection")

    # Figure: criterion (same model set, one-step vs simulation error).
    s2 = pd.read_csv(A / "j2_selected.csv")
    s2 = s2[s2.rule == "val"].pivot_table(index=KEY, columns="variant", values="r2_test").reset_index()
    s3 = pd.read_csv(A / "j3_selected.csv").groupby(KEY + ["model"])["r2_test"].mean().unstack().reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), layout="constrained")
    scatter(ax[0], s2, "ARX", "OE-r", "ARX-LS (one-step error)", "OE-r (free-run error)", "(a) linear")
    scatter(ax[1], s3, "MLP-OSA", "MLP-SIM", "tMLP, one-step loss", "tMLP, 30-day simulation loss", "(b) tMLP")
    scatter(ax[2], s3, "POLY-OSA", "POLY-SIM", f"{poly}, one-step loss", f"{poly}, 30-day simulation loss",
            "(c) polynomial NARX")
    fig.legend(*ax[2].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=7, handletextpad=0.2)
    save(fig, f"{args.prefix}_criterion")

    # Figure: D2 on LinReg and PolyReg across wells.
    d2 = pd.read_csv(A / "j4_d2.csv").groupby(KEY + ["model"])[["r2_test", "r2_test_d2"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(4.9, 2.7), layout="constrained")
    for i, m in enumerate(("LinReg", "PolyReg")):
        scatter(ax[i], d2[d2.model == m], "r2_test", "r2_test_d2", "correct free run, test $R^2$",
                "delayed free run (D2), test $R^2$", f"({'ab'[i]}) {'LinReg' if m == 'LinReg' else polyreg}")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=7, handletextpad=0.2)
    save(fig, f"{args.prefix}_d2")


if __name__ == "__main__":
    main()
