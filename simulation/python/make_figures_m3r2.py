"""Figures and comparison table for the phase 3 progress report (2026-10-27).

Uses the full-protocol runs: run 20 (authors-equivalent, authors' environment) and
run 09 (paper-as-written), both with all nine regressors over lags 2-20. The original
phase 3 figures (make_figures.py, runs 01-07) are left unchanged.

  .venv\\Scripts\\python make_figures_m3r2.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import (C_AUTH, C_PAPER, C_PUB, CFG_LABEL, CONFIGS, FIG, REF, RES, TAB, TEXT2, save)

RUN_AE = "run-20261024-20-authorsenv-exact-full"
RUN_PW = "run-20261022-09-full-paper"
MODELS = ["LinReg", "PolyReg", "KNN", "SVM", "DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting", "MLP"]
SHORT = {"LinReg": "ARX", "PolyReg": "NARX", "DecisionTree": "DecTree", "RandomForest": "RandForest",
         "ExtraTrees": "ExtraTrees", "GradientBoosting": "GradBoost"}


def comparison_table() -> pd.DataFrame:
    """One row per (configuration, regressor): notebook value vs run 20 and run 09 selections."""
    ref = pd.read_csv(REF)
    ref = ref[~ref.model.str.startswith("Fig3")]
    rows = []
    for cfg in CONFIGS:
        ae = pd.read_csv(RES / RUN_AE / f"{cfg}_best_per_model.csv").set_index("model")
        pw = pd.read_csv(RES / RUN_PW / f"{cfg}_best_per_model.csv").set_index("model")
        for m in MODELS:
            r = ref[(ref.config == cfg) & (ref.model == m)].iloc[0]
            rows.append({"config": cfg, "model": m, "pub_lag": int(r.lag), "pub_r2_fs_total": r.r2_fs_total,
                         "ae_lag": int(ae.loc[m, "lag"]), "ae_r2_fs_train": ae.loc[m, "r2_fs_train"],
                         "ae_r2_fs_test": ae.loc[m, "r2_fs_test"], "ae_r2_fs_total": ae.loc[m, "r2_fs_total"],
                         "pw_lag": int(pw.loc[m, "lag"]), "pw_r2_fs_train": pw.loc[m, "r2_fs_train"],
                         "pw_r2_fs_test": pw.loc[m, "r2_fs_test"], "pw_r2_fs_total": pw.loc[m, "r2_fs_total"],
                         "pw_rmse_fs_total_sm3d": pw.loc[m, "rmse_fs_total_sm3d"]})
    tab = pd.DataFrame(rows)
    tab["ae_minus_pub"] = tab.ae_r2_fs_total - tab.pub_r2_fs_total
    tab["pw_minus_pub"] = tab.pw_r2_fs_total - tab.pub_r2_fs_total
    TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(TAB / "m3r2_all_regressors_comparison.csv", index=False, float_format="%.6f")
    return tab


def fig_all_regressors(tab: pd.DataFrame):
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 4.2), sharex=True)
    h = 0.27
    for ax, cfg in zip(axes, CONFIGS):
        sub = tab[tab.config == cfg].reset_index(drop=True)
        y = np.arange(len(sub))[::-1]
        for k, (col, c, lab) in enumerate([("pub_r2_fs_total", C_PUB, "Published (authors' notebooks)"),
                                            ("ae_r2_fs_total", C_AUTH, "Ours, authors-equivalent (run 20)"),
                                            ("pw_r2_fs_total", C_PAPER, "Ours, paper-as-written (run 09)")]):
            v = sub[col].to_numpy(float)
            ax.barh(y + (1 - k) * h, v, height=h * 0.9, color=c, label=lab)
        # Bold tick label: the best of nine in the authors' notebooks (highest total FS R2).
        best = sub.pub_r2_fs_total.idxmax()
        ax.set_yticks(y, [SHORT.get(m, m) for m in sub.model])
        ax.get_yticklabels()[best].set_fontweight("bold")
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(CFG_LABEL[cfg])
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlabel("Free-run $R^2$, total dataset")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(w_pad=0.6)
    save(fig, "m3r2_fig2_all_regressors")


def fig_freerun(cfg="miso_uk", model="MLP"):
    """Fig. 7 analogue from the full-protocol runs, at each run's selected lag."""
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    for ax, (mode, run) in zip(axes, (("authors", RUN_AE), ("paper", RUN_PW))):
        d = RES / run
        b = pd.read_csv(d / f"{cfg}_best_per_model.csv")
        b = b[b.model == model].iloc[0]
        lag = int(b.lag)
        yf = np.load(d / f"{cfg}_{model}_trajectories.npz")[f"fs_lag{lag}"]
        dd = np.load(d / f"{cfg}_data.npz")
        y, nt = dd["y"], int(dd["n_train"])
        t = np.arange(len(y))
        ax.axvspan(0, nt, color="#efeeea", lw=0)
        ax.plot(t, y, color="#0b0b0b", lw=0.9, label="Data")
        ax.plot(t, yf, color=C_AUTH if mode == "authors" else C_PAPER, lw=0.9, ls="--", label="Free-run prediction")
        title = ("(a) Authors-equivalent, run 20 (authors' target parsing, delayed free-run, authors' environment)"
                 if mode == "authors" else "(b) Paper-as-written, run 09 (oil+water target, Section 3.6 free-run)")
        ax.set_title(f"{title}\n{model}, {CFG_LABEL[cfg]}, lag {lag}: FS $R^2$ train {b.r2_fs_train:.3f}, "
                     f"test {b.r2_fs_test:.3f}, total {b.r2_fs_total:.3f}", loc="left", fontsize=8)
        ax.set_ylabel("Normalized output")
        ax.text(8, 1.02, "train set", fontsize=7, color=TEXT2, va="top")
        ax.grid(axis="y")
        ax.legend(frameon=False, loc="lower right", ncol=2, bbox_to_anchor=(1, 1.0), fontsize=7)
        ax.set_ylim(-0.08, 1.08)
    axes[-1].set_xlabel("Time (days after the 28-day static period)")
    fig.tight_layout(h_pad=1.2)
    save(fig, "m3r2_fig3_fig7_freerun")


if __name__ == "__main__":
    t = comparison_table()
    fig_all_regressors(t)
    fig_freerun()
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
