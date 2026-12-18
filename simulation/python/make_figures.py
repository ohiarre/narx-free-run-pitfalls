"""Figures and comparison tables for the phase 3 progress report.

Reads run outputs from simulation/results/<run-id>/ and the published values in
simulation/parameters/published_reference_values.csv; writes PNG/PDF figures to
simulation/figures/ and CSV tables to simulation/results/tables/.

  .venv\\Scripts\\python make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sidrepro import data

ROOT = data.REPO_ROOT
RES = ROOT / "simulation" / "results"
FIG = ROOT / "simulation" / "figures"
TAB = RES / "tables"
REF = ROOT / "simulation" / "parameters" / "published_reference_values.csv"

# Runs used (paper-as-written = correct target + Section-3.6 free-run;
# authors-equivalent = authors' CSV parsing + delayed free-run).
RUNS = {
    "paper": ["run-20261022-01-arx-narx-paper", "run-20261022-06-nonlinear-paper-cv5x1"],
    "authors": ["run-20261022-02-arx-narx-authorsequiv", "run-20261022-05-nonlinear-authorsequiv-publag"],
    "authors_cv5x1": ["run-20261022-07-nonlinear-authorsequiv-cv5x1"],
    "abl_target": ["run-20261022-03-arx-narx-ablation-target"],
    "abl_fs": ["run-20261022-04-arx-narx-ablation-fs"],
}
CONFIGS = ["siso", "siso_uk", "miso", "miso_uk"]
CFG_LABEL = {"siso": "SISO", "siso_uk": "SISO+$u_k$", "miso": "MISO", "miso_uk": "MISO+$u_k$"}
PAPER_BEST = {"siso": "RandomForest", "siso_uk": "RandomForest", "miso": "GradientBoosting", "miso_uk": "MLP"}

# Validated reference categorical slots 1-3 (dataviz skill palette) + neutral for "published".
C_PUB, C_AUTH, C_PAPER = "#8a8984", "#eb6834", "#2a78d6"
TEXT2 = "#52514e"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9993",
    "axes.labelcolor": "#0b0b0b", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "savefig.dpi": 200, "figure.dpi": 110,
})


def best_table(mode: str) -> pd.DataFrame:
    frames = []
    for run in RUNS[mode]:
        for cfg in CONFIGS:
            f = RES / run / f"{cfg}_best_per_model.csv"
            if f.exists():
                frames.append(pd.read_csv(f).assign(run=run))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_data_overview():
    """Raw record, static-period cut, split, and the two liquid-rate parsings."""
    w = data.load_well()
    wa = data.load_well(target="authors_csv")
    t = np.arange(len(w))
    cut, N = data.STATIC_PERIOD, len(w)
    split = cut + int((N - cut) * data.TRAIN_FRACTION)
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.2, 1, 1]})
    styles = [("AVG_DOWNHOLE_PRESSURE", "bar", "#2a78d6"), ("AVG_WHP_P", "bar", "#eb6834"),
              ("AVG_WHT_P", "°C", "#1baf7a"), ("AVG_DOWNHOLE_TEMPERATURE", "°C", "#6250d6"),
              ("AVG_CHOKE_SIZE_P", "%", "#0b0b0b")]
    for col, unit, c in styles:
        ax[0].plot(t, w[col], lw=0.9, color=c, label=f"{col} [{unit}]")
    ax[0].set_ylabel("Input value\n(bar, °C or %)")
    ax[0].legend(ncol=3, frameon=False, loc="upper left", fontsize=6.5, bbox_to_anchor=(0, 1.0))
    ax[0].set_ylim(-10, 420)
    ax[0].set_title("(a) Inputs of the MISO set (SISO uses AVG_CHOKE_SIZE_P only)", loc="left")
    ax[1].plot(t, w[data.OUTPUT], color=C_PAPER, lw=0.9)
    ax[1].set_ylabel("Liquid rate\n[Sm$^3$/d]")
    ax[1].set_title("(b) BORE_LIQ_VOL = BORE_OIL_VOL + BORE_WAT_VOL (used in the paper-as-written runs)", loc="left")
    ax[2].plot(t, w[data.OUTPUT], color="#c8c7c1", lw=0.9, label="oil + water (as in b)")
    ax[2].plot(t, wa[data.OUTPUT], color=C_AUTH, lw=0.9, label="as parsed by the authors' code")
    changed = np.abs(w[data.OUTPUT] - wa[data.OUTPUT]).to_numpy() > 1
    changed[:cut] = False
    ax[2].plot(t[changed], wa[data.OUTPUT].to_numpy()[changed], "o", ms=3, color=C_AUTH,
               label=f"changed days ({changed.sum()} of {N - cut})")
    ax[2].set_ylabel("Liquid rate\n[Sm$^3$/d]")
    ax[2].legend(frameon=False, ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.02))
    ax[2].set_ylim(top=2300)
    ax[2].set_title("(c) Authors' CSV parsing: a phase volume ≥ 1000 Sm$^3$/d is read as volume/1000", loc="left")
    for a in ax:
        a.axvspan(0, cut, color="#e4e3df", lw=0)
        a.axvline(split, color=TEXT2, lw=0.8, ls="--")
        a.grid(axis="y")
    ax[1].text(cut / 2, ax[1].get_ylim()[1] * 0.97, "static\nperiod\n(28 d)", ha="center", va="top", fontsize=6.5, color=TEXT2)
    ax[1].text(split + 4, ax[1].get_ylim()[1] * 0.95, "train | test\n(2015-09-19)", va="top", fontsize=7, color=TEXT2)
    ax[2].set_xlabel("Day index in the 746-day record of well 15/9-F-1 C (day 0 = 2014-04-07)")
    save(fig, "m3_fig1_data_overview")


def comparison_table() -> pd.DataFrame:
    ref = pd.read_csv(REF)
    ref = ref[~ref.model.str.startswith("Fig3")]
    rows = []
    modes = {m: best_table(m) for m in RUNS}
    for cfg in CONFIGS:
        for model in ["LinReg", "PolyReg", PAPER_BEST[cfg]]:
            r = ref[(ref.config == cfg) & (ref.model == model)].iloc[0]
            row = {"config": cfg, "model": model, "pub_lag": int(r.lag),
                   "pub_r2_fs_train": r.r2_fs_train, "pub_r2_fs_total": r.r2_fs_total}
            for m, df in modes.items():
                s = df[(df.config == cfg) & (df.model == model)] if len(df) else df
                if len(s):
                    s = s.iloc[0]
                    row |= {f"{m}_lag": int(s.lag), f"{m}_r2_fs_train": s.r2_fs_train,
                            f"{m}_r2_fs_total": s.r2_fs_total, f"{m}_r2_osa_total": s.r2_osa_total}
            rows.append(row)
    tab = pd.DataFrame(rows)
    if "authors_r2_fs_total" in tab:
        tab["authors_minus_pub"] = tab.authors_r2_fs_total - tab.pub_r2_fs_total
    if "paper_r2_fs_total" in tab:
        tab["paper_minus_pub"] = tab.paper_r2_fs_total - tab.pub_r2_fs_total
    TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(TAB / "m3_fig3_comparison.csv", index=False, float_format="%.4f")
    return tab


def fig_fig3_comparison(tab: pd.DataFrame):
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.0), sharex=True)
    h = 0.26
    for ax, cfg in zip(axes, CONFIGS):
        sub = tab[tab.config == cfg].reset_index(drop=True)
        names = ["ARX" if m == "LinReg" else "NARX" if m == "PolyReg" else m.replace("GradientBoosting", "GradBoost").replace("RandomForest", "RandForest") for m in sub.model]
        y = np.arange(len(sub))[::-1]
        for k, (col, c, lab) in enumerate([("pub_r2_fs_total", C_PUB, "Published (authors' notebook = Fig. 3)"),
                                            ("authors_r2_fs_total", C_AUTH, "Ours, authors-equivalent pipeline"),
                                            ("paper_r2_fs_total", C_PAPER, "Ours, paper-as-written pipeline")]):
            if col not in sub:
                continue
            v = sub[col].to_numpy(float)
            ok = np.isfinite(v)
            ax.barh(y[ok] + (1 - k) * h, v[ok], height=h * 0.9, color=c, label=lab)
            for yy, vv in zip(y[ok], v[ok]):
                ax.text(max(vv, 0) + 0.01, yy + (1 - k) * h, f"{vv:.2f}", va="center", fontsize=6, color=TEXT2)
            for yy in y[~ok]:
                ax.text(0.01, yy + (1 - k) * h, "not run yet", va="center", fontsize=6, color=TEXT2)
        ax.set_yticks(y, names)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(CFG_LABEL[cfg])
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlabel("Free-run $R^2$, total dataset")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=0.6)
    save(fig, "m3_fig2_fig3_comparison")


def fig_freerun(cfg="miso_uk", model="MLP"):
    """Fig. 7 analogue: normalized free-run of the best MISO+u_k model, both pipelines."""
    panels = []
    for mode, run in (("authors", RUNS["authors"][1]), ("paper", RUNS["paper"][1])):
        d = RES / run
        best = d / f"{cfg}_best_per_model.csv"
        if not best.exists():
            continue
        b = pd.read_csv(best)
        b = b[b.model == model]
        if not len(b):
            continue
        lag = int(b.lag.iloc[0])
        tr = np.load(d / f"{cfg}_{model}_trajectories.npz")
        dd = np.load(d / f"{cfg}_data.npz")
        panels.append((mode, lag, dd["y"], tr[f"fs_lag{lag}"], int(dd["n_train"]), b.iloc[0]))
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 2.7 * len(panels)), sharex=True, squeeze=False)
    for ax, (mode, lag, y, yf, nt, b) in zip(axes[:, 0], panels):
        t = np.arange(len(y))
        ax.axvspan(0, nt, color="#efeeea", lw=0)
        ax.plot(t, y, color="#0b0b0b", lw=0.9, label="Data")
        ax.plot(t, yf, color=C_AUTH if mode == "authors" else C_PAPER, lw=0.9, ls="--", label="Free-run prediction")
        title = ("(a) Authors-equivalent pipeline (target as parsed by authors' code, delayed free-run)"
                 if mode == "authors" else "(b) Paper-as-written pipeline (oil+water target, Section 3.6 free-run)")
        ax.set_title(f"{title}\n{model}, {CFG_LABEL[cfg]}, lag {lag}: FS $R^2$ train {b.r2_fs_train:.3f}, "
                     f"total {b.r2_fs_total:.3f}", loc="left", fontsize=8)
        ax.set_ylabel("Normalized output")
        ax.text(8, 1.02, "train set", fontsize=7, color=TEXT2, va="top")
        ax.grid(axis="y")
        ax.legend(frameon=False, loc="lower right", ncol=2, bbox_to_anchor=(1, 1.0), fontsize=7)
        ax.set_ylim(-0.08, 1.08)
    axes[-1, 0].set_xlabel("Time (days after the 28-day static period)")
    fig.tight_layout(h_pad=1.2)
    save(fig, "m3_fig3_fig7_freerun")


def fig_lag_progression():
    """FS R2 (train) versus lag for ARX, both pipelines: the lag-selection criterion."""
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3), sharey=True)
    for ax, cfg in zip(axes, CONFIGS):
        for mode, c in (("authors", C_AUTH), ("paper", C_PAPER)):
            f = RES / RUNS[mode][0] / f"{cfg}_lag_progression.csv"
            if not f.exists():
                continue
            p = pd.read_csv(f)
            p = p[p.model == "LinReg"]
            ax.plot(p.lag, p.r2_fs_train, color=c, lw=1.5, marker="o", ms=3,
                    label="authors-equivalent" if mode == "authors" else "paper-as-written")
        ax.set_title(f"ARX, {CFG_LABEL[cfg]}")
        ax.set_xlabel("Lag order $n$")
        ax.grid(axis="y")
    axes[0].set_ylabel("Free-run $R^2$ (train)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(w_pad=0.5)
    save(fig, "m3_fig4_arx_lag_progression")


def ablation_table() -> pd.DataFrame:
    rows = []
    for mode, label in (("authors", "authors CSV target + delayed FS"), ("abl_target", "authors CSV target + correct FS"),
                        ("abl_fs", "correct target + delayed FS"), ("paper", "correct target + correct FS")):
        df = best_table(mode)
        if not len(df):
            continue
        for _, r in df[df.model.isin(["LinReg", "PolyReg"])].iterrows():
            rows.append({"pipeline": label, "config": r.config, "model": r.model, "lag": r.lag,
                         "r2_fs_train": r.r2_fs_train, "r2_fs_total": r.r2_fs_total})
    tab = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(TAB / "m3_ablation_arx_narx.csv", index=False, float_format="%.4f")
    return tab


if __name__ == "__main__":
    fig_data_overview()
    t = comparison_table()
    fig_fig3_comparison(t)
    fig_freerun()
    fig_lag_progression()
    a = ablation_table()
    pd.set_option("display.width", 200)
    print(t.round(4).to_string())
    print(a.pivot_table(index=["config", "model"], columns="pipeline", values="r2_fs_total").round(4).to_string())
