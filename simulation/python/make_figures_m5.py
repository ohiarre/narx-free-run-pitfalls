"""Slide versions of the report figures for the phase 5 presentation.

Calls the unchanged figure functions of make_figures_m4.py and make_figures_ext.py, from the same
run outputs, at slide width (6.0 in) with larger fonts, and saves them as
simulation/figures/m5_*.{png,pdf} (the m4_/ext_ figures of the report are not touched).

  .venv\\Scripts\\python make_figures_m5.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_figures_ext as ext
import make_figures_m4 as m4
from make_figures import save as _save
from make_figures_m3r2 import comparison_table

SLIDEW = 6.0
FONTS = {"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
         "legend.fontsize": 8.0, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0}


MIN_PT = 7.5


def save_m5(fig, name):
    """Raise text set explicitly below MIN_PT (legends, notes) to MIN_PT, then save as m5_*."""
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text() and t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
    _save(fig, "m5_" + name.split("_", 1)[1])  # m4_fig3_freerun -> m5_fig3_freerun, ext_fig_... -> m5_fig_...


def fig_rate():
    """Slide replacement for the report's Fig. 1: only the liquid rate, PW vs AE target (D1)."""
    w, wa = m4.data.load_well(), m4.data.load_well(target="authors_csv")
    cut, N = m4.data.STATIC_PERIOD, len(w)
    split = cut + int((N - cut) * m4.data.TRAIN_FRACTION)
    fig, ax = plt.subplots(figsize=(SLIDEW, 2.3))
    ax.plot(w[m4.data.OUTPUT].to_numpy(), color="#0b0b0b", lw=0.8, label="oil + water (PW target)")
    ax.plot(wa[m4.data.OUTPUT].to_numpy(), color=m4.C_AUTH, lw=0.8, ls="--",
            label="as parsed by the authors' code (AE target, D1)")
    ax.axvspan(0, cut, color="#e4e3df", lw=0)
    ax.axvline(split, color=m4.TEXT2, lw=0.8, ls="--")
    ax.text(split - 6, 2150, "train", ha="right", fontsize=8, color=m4.TEXT2)
    ax.text(split + 6, 2150, "test", ha="left", fontsize=8, color=m4.TEXT2)
    ax.set_ylim(-50, 2350)
    ax.set_ylabel("Liquid rate [Sm$^3$/d]")
    ax.set_xlabel("Day (0 = 2014-04-07); shaded: 28-day static period removed")
    ax.grid(axis="y")
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save_m5(fig, "m4_fig1_rate")


def main():
    plt.rcParams.update(FONTS)
    for mod in (m4, ext):
        mod.TEXTW, mod.save = SLIDEW, save_m5
    fig_rate()
    m4.fig_all_regressors(comparison_table())
    m4.fig_freerun()
    m4.fig_residuals()
    ext.figure()


if __name__ == "__main__":
    main()
