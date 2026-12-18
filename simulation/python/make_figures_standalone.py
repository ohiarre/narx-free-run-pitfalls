r"""Additional figures for the standalone manuscript, in the spirit of the reference study's figures
(data overview, best-per-configuration bars, regressor heatmap, measured vs free run), built from the
phase-J analysis tables and the run-38 illustration.

  .venv\Scripts\python make_figures_standalone.py --analysis run-20261206-37-j-analysis ^
      --illustration run-20261206-38-d2-illustration

Writes simulation/figures/js_fig_{data,bars,heatmap,timeseries}.{pdf,png}. The scatter figures of the
standalone paper come from make_figures_journal.py --prefix js_fig.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from make_figures_journal import CFG, FIG, KEY, save
from run_reproduction import RESULTS_DIR
from sidrepro import wells

J1 = "run-20261203-30-j1-regressors"
WELLS = ["F1C", "F11", "F14", "F15D"]
WELL_LABEL = {"F1C": "15/9-F-1 C", "F11": "15/9-F-11", "F14": "15/9-F-14", "F15D": "15/9-F-15 D"}
MODEL_ORDER = ["LinReg", "PolyReg", "SVM", "KNN", "DecisionTree", "RandomForest", "GradientBoosting",
               "ExtraTrees", "MLP"]
MODEL_LABEL = {"LinReg": "LinReg", "PolyReg": "PolyReg", "DecisionTree": "Decision tree",
               "RandomForest": "Random forest", "GradientBoosting": "Gradient boosting", "ExtraTrees": "Extra trees"}
INK, GRID = "#222222", "#e6e6e6"
BLUE, ORANGE, BAND = "#257de0", "#f47230", "#f2f2f2"
DIVERGING = LinearSegmentedColormap.from_list("rb", ["#ec4647", "#efefef", "#1b64be"])


def fig_data(records_overlay=None):
    """Liquid rate of the four wells with the three rolling-origin folds (fold 3 shaded)."""
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 5.6), layout="constrained")
    for ax, w in zip(axes, WELLS):
        src = RESULTS_DIR / records_overlay / "records" / f"{w}.pkl" if records_overlay else None
        rec = pd.read_pickle(src if src is not None and src.exists() else RESULTS_DIR / J1 / "records" / f"{w}.pkl")
        y = rec["BORE_LIQ_VOL"].to_numpy(float)
        N = len(y)
        t, v, e = wells.fold_bounds(N, 3)
        ax.axvspan(t, v, color="#dfe9f7", lw=0)
        ax.axvspan(v, e, color="#fde3d6", lw=0)
        for fold in (1, 2):
            for b in wells.fold_bounds(N, fold):
                ax.axvline(b, color="#999999", lw=0.6, ls=":")
        ax.plot(np.arange(N), y, color=INK, lw=0.7)
        ax.set_xlim(0, N)
        ax.set_ylabel("Sm$^3$/d")
        ax.set_title(f"{WELL_LABEL[w]}  ({N} days)", fontsize=8, loc="left")
        ax.grid(color=GRID, lw=0.5)
        ax.text(t + (v - t) / 2, 1.0, "val.", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7, color="#555555")
        ax.text(v + (e - v) / 2, 1.0, "test", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7, color="#555555")
    axes[-1].set_xlabel("day of record")
    save(fig, "js_fig_data")


def fig_bars(A):
    """Per configuration: median (over 12 well-fold splits) test R2 of the best of nine chosen on
    validation (bar), with the best of nine chosen on test and on training, LinReg and PolyReg."""
    p = pd.read_csv(A / "j1_per_seed.csv").groupby(KEY)[["best_val_r2_test", "best_test_r2_test",
                                                        "best_train_r2_test", "arx_r2_test"]].mean().reset_index()
    ss = pd.read_csv(A / "j1_seed_stats.csv")
    poly = ss[ss.model == "PolyReg"][KEY + ["mean"]].rename(columns={"mean": "poly_r2_test"})
    p = p.merge(poly, on=KEY, how="left")
    cfgs = ["siso", "siso_uk", "miso", "miso_uk"]
    med = p.groupby("config")[["best_val_r2_test", "best_test_r2_test", "best_train_r2_test", "arx_r2_test",
                               "poly_r2_test"]].median().loc[cfgs]
    fig, ax = plt.subplots(figsize=(4.9, 2.6), layout="constrained")
    yy = np.arange(len(cfgs))[::-1]
    ax.barh(yy, med.best_val_r2_test, height=0.55, color=BLUE, label="best of nine, chosen on validation", zorder=2)
    ax.scatter(med.best_test_r2_test, yy, marker=">", s=36, color=INK, label="best of nine, chosen on test", zorder=3)
    ax.scatter(med.best_train_r2_test, yy, marker="D", s=26, facecolor="white", edgecolor=INK,
               label="best of nine, chosen on training", zorder=3)
    ax.scatter(med.arx_r2_test, yy, marker="o", s=26, color="#888888", label="LinReg", zorder=3)
    ax.scatter(med.poly_r2_test, yy, marker="x", s=30, color="#888888", label="PolyReg", zorder=3)
    ax.axvline(0, color="#999999", lw=0.7)
    ax.set_yticks(yy, [CFG[c][0] for c in cfgs])
    ax.set_xlabel("median test $R^2$ over 12 well-fold splits")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncol=2, fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
    save(fig, "js_fig_bars")
    return med


def fig_heatmap(A):
    """Regressor x well: median over the 12 fold-configurations of the seed-mean test R2 (S-val)."""
    ss = pd.read_csv(A / "j1_seed_stats.csv")
    m = ss.groupby(["model", "well"])["mean"].median().unstack()[WELLS].loc[MODEL_ORDER]
    fig, ax = plt.subplots(figsize=(4.4, 3.4), layout="constrained")
    im = ax.imshow(np.clip(m.to_numpy(), -1, 1), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iat[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else (f"{v:.2f}" if v > -10 else f"{v:.0f}"), ha="center",
                    va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(WELLS)), [WELL_LABEL[w] for w in WELLS], fontsize=7)
    ax.set_yticks(range(len(MODEL_ORDER)), [MODEL_LABEL.get(k, k) for k in MODEL_ORDER], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("median test $R^2$ (colour clipped to $[-1,1]$)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    save(fig, "js_fig_heatmap")
    return m


def fig_timeseries(I):
    """Measured liquid rate against the correct and the delayed (D2) free run, block by block."""
    ts = pd.read_csv(I / "timeseries.csv")
    fig, ax = plt.subplots(figsize=(7.2, 2.5), layout="constrained")
    for b, lab, col in (("val", "validation", "#dfe9f7"), ("test", "test", "#fde3d6")):
        d = ts[ts.block == b].day
        ax.axvspan(d.min() - 0.5, d.max() + 0.5, color=col, lw=0, zorder=0)
        ax.text((d.min() + d.max()) / 2, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7, color="#555555")
    d = ts[ts.block == "train"].day
    ax.text((d.min() + d.max()) / 2, 1.0, "training", transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=7, color="#555555")
    for b in ("train", "val", "test"):
        q = ts[ts.block == b]
        ax.plot(q.day, q.measured, color=INK, lw=0.9, label="measured" if b == "train" else None, zorder=2)
        ax.plot(q.day, q.free_run, color=BLUE, lw=0.9, label="correct free run" if b == "train" else None, zorder=3)
        ax.plot(q.day, q.free_run_d2, color=ORANGE, lw=0.7,
                label="delayed free run (D2)" if b == "train" else None, zorder=3)
    ax.set_xlim(ts.day.min(), ts.day.max())
    ax.set_xlabel("day of record")
    ax.set_ylabel("liquid rate [Sm$^3$/d]")
    ax.grid(color=GRID, lw=0.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", fontsize=7, ncol=3, handlelength=2.2)
    save(fig, "js_fig_timeseries")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--illustration", required=True)
    ap.add_argument("--records-overlay", help="run whose records/<well>.pkl replace those of run 30 where present (run 39: 718-day F1C)")
    args = ap.parse_args(argv)
    A, I = RESULTS_DIR / args.analysis, RESULTS_DIR / args.illustration
    fig_data(args.records_overlay)
    med = fig_bars(A)
    m = fig_heatmap(A)
    fig_timeseries(I)
    with pd.option_context("display.width", 200):
        print("bars (medians):\n", med.round(3).to_string())
        print("heatmap (medians):\n", m.round(3).to_string())


if __name__ == "__main__":
    main()
