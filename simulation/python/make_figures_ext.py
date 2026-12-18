"""Figure and table of the optional extension (OE vs ARX), runs 21, 24 and 09.

Writes simulation/figures/ext_fig_oe_test_r2.{png,pdf} and
simulation/results/tables/ext_oe_comparison.csv.

  .venv\\Scripts\\python make_figures_ext.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from make_figures import CFG_LABEL, CONFIGS, RES, TEXT2, save

RUN09, RUN21, RUN24 = "run-20261022-09-full-paper", "run-20261108-21-oe-pw", "run-20261108-24-oe-multistart"
C_OES, C_ARX, C_OEU, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"  # dataviz slots 1-3 + neutral
TEXTW = 7.0
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
YLO = 0.3


def best_of_nine(cfg):
    b = pd.read_csv(RES / RUN09 / f"{cfg}_best_per_model.csv")
    return b.loc[b.r2_fs_total.idxmax()]


def table():
    prog = pd.read_csv(RES / RUN21 / "oe_best_per_variant.csv")
    ms = pd.read_csv(RES / RUN24 / "multistart.csv")
    rows = []
    for cfg in CONFIGS:
        r09 = pd.read_csv(RES / RUN09 / f"{cfg}_best_per_model.csv").set_index("model").loc["LinReg"]
        rows.append({"config": cfg, "model": "ARX (run 09, CV over positive)", "lag": int(r09.lag),
                     "r2_fs_test": r09.r2_fs_test, "r2_fs_total": r09.r2_fs_total})
        for var, label in (("ARX", "ARX-LS (run 21)"), ("OE-u", "OE-u"), ("OE-s", "OE-s")):
            r = prog[(prog.config == cfg) & (prog.variant == var)].iloc[0]
            row = {"config": cfg, "model": label, "lag": int(r.lag), "r2_fs_test": r.r2_fs_test,
                   "r2_fs_total": r.r2_fs_total, "rho": r.rho}
            if var != "ARX":
                m = ms[(ms.config == cfg) & (ms.variant == var)]
                row |= {"restart_test_min": m.r2_fs_test.min(), "restart_test_max": m.r2_fs_test.max(),
                        "restart_cost_rel_min": m.cost_rel.min()}
            rows.append(row)
        b = best_of_nine(cfg)
        rows.append({"config": cfg, "model": f"best of nine (run 09): {b.model}", "lag": int(b.lag),
                     "r2_fs_test": b.r2_fs_test, "r2_fs_total": b.r2_fs_total})
    t = pd.DataFrame(rows)
    (RES / "tables").mkdir(exist_ok=True)
    t.to_csv(RES / "tables" / "ext_oe_comparison.csv", index=False, float_format="%.4f")
    return t


def figure():
    p = pd.read_csv(RES / RUN21 / "oe_lag_progression.csv")
    sel = pd.read_csv(RES / RUN21 / "oe_best_per_variant.csv")
    fig, axes = plt.subplots(1, 4, figsize=(TEXTW, 2.15), sharey=True)
    for ax, cfg in zip(axes, CONFIGS):
        for var, c, mk, ls, lab in (("ARX", C_ARX, "s", "-", "ARX (LS, one-step)"),
                                    ("OE-s", C_OES, "o", "-", "OE-s (free-run PEM, stable)")):
            q = p[(p.config == cfg) & (p.variant == var)]
            ax.plot(q.lag, q.r2_fs_test, color=c, lw=1.2, ls=ls, marker=mk, ms=2.6, label=lab)
            s = sel[(sel.config == cfg) & (sel.variant == var)].iloc[0]
            ax.plot(s.lag, s.r2_fs_test, marker=mk, ms=7, mfc="none", mec=c, mew=1.2, ls="none")
        q = p[(p.config == cfg) & (p.variant == "OE-u")]
        ok = q.r2_fs_test >= YLO
        ax.plot(q.lag[ok], q.r2_fs_test[ok], ls="none", marker="^", ms=3.2, color=C_OEU,
                label="OE-u (free-run PEM, unconstrained)")
        ax.plot(q.lag[~ok], [YLO + 0.012] * int((~ok).sum()), ls="none", marker="v", ms=3.2, color=C_OEU,
                mfc="none", label=f"OE-u, test $R^2<{YLO}$ (diverged)")
        b = best_of_nine(cfg)
        ax.axhline(b.r2_fs_test, color=C_REF, lw=1.0, ls="--", label="best of nine (run 09), test")
        ax.set_title(CFG_LABEL[cfg])
        ax.set_xlabel("Lag order $n$")
        ax.set_ylim(YLO, 1.0)
        ax.set_xticks([2, 5, 10, 15, 20])
        ax.grid(axis="y")
    axes[0].set_ylabel("Free-run $R^2$, test block")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=6.2,
               handlelength=1.8, columnspacing=1.2)
    fig.text(0.995, 0.005, "open marker: lag selected by the paper's rule", ha="right", fontsize=5.8, color=TEXT2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "ext_fig_oe_test_r2")


if __name__ == "__main__":
    t = table()
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    figure()
