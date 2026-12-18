"""Figures for the phase 4 final report (IFAC two-column format).

Same data and runs as the phase 3 figures, redrawn at IFAC sizes: text width 7.0 in for
two-column figures, column width 3.35 in for one-column figures. Reads
simulation/results/<run-id>/ only; writes simulation/figures/m4_*.{png,pdf}.

  .venv\\Scripts\\python make_figures_m4.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from make_figures import C_AUTH, C_PAPER, C_PUB, CFG_LABEL, CONFIGS, RES, TEXT2, data, save
from make_figures_m3r2 import RUN_AE, RUN_PW, SHORT, comparison_table
from residual_analysis import MAXLAG, xcorr

RUN_ARX_PW = "run-20261022-01-arx-narx-paper"  # LinReg rows bit-identical to run 09 (run 09 record)
TEXTW, COLW = 7.0, 3.35
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})


def fig_data():
    w = data.load_well()
    wa = data.load_well(target="authors_csv")
    t = np.arange(len(w))
    cut, N = data.STATIC_PERIOD, len(w)
    split = cut + int((N - cut) * data.TRAIN_FRACTION)
    fig, ax = plt.subplots(2, 1, figsize=(TEXTW, 2.9), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
    styles = [("AVG_DOWNHOLE_PRESSURE", "bar", "#2a78d6"), ("AVG_WHP_P", "bar", "#eb6834"),
              ("AVG_WHT_P", "°C", "#1baf7a"), ("AVG_DOWNHOLE_TEMPERATURE", "°C", "#6250d6"),
              ("AVG_CHOKE_SIZE_P", "%", "#0b0b0b")]
    for col, unit, c in styles:
        ax[0].plot(t, w[col], lw=0.7, color=c, label=f"{col} [{unit}]")
    ax[0].set_ylabel("Inputs")
    ax[0].set_ylim(-10, 330)
    ax[0].legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.98), fontsize=5.8, handlelength=1.5)
    ax[1].plot(t, w[data.OUTPUT], color="#0b0b0b", lw=0.7, label="BORE_OIL_VOL + BORE_WAT_VOL (PW target)")
    ax[1].plot(t, wa[data.OUTPUT], color=C_AUTH, lw=0.7, ls="--", label="as parsed by the authors' code (AE target, D1)")
    ax[1].set_ylabel("Liquid rate [Sm$^3$/d]")
    ax[1].set_ylim(top=2400)
    ax[1].legend(ncol=2, frameon=False, loc="upper left", fontsize=6)
    for a in ax:
        a.axvspan(0, cut, color="#e4e3df", lw=0)
        a.axvline(split, color=TEXT2, lw=0.7, ls="--")
        a.grid(axis="y")
    ax[1].text(split + 4, 1650, "train | test", fontsize=6, color=TEXT2)
    ax[1].set_xlabel("Day in the 746-day record of well 15/9-F-1 C (day 0 = 2014-04-07); shaded: 28-day static period")
    fig.tight_layout(h_pad=0.3)
    save(fig, "m4_fig1_data")


def fig_all_regressors(tab: pd.DataFrame):
    fig, axes = plt.subplots(1, 4, figsize=(TEXTW, 3.0), sharex=True)
    h = 0.27
    for ax, cfg in zip(axes, CONFIGS):
        sub = tab[tab.config == cfg].reset_index(drop=True)
        y = np.arange(len(sub))[::-1]
        for k, (col, c, lab) in enumerate([("pub_r2_fs_total", C_PUB, "Authors' notebooks"),
                                            ("ae_r2_fs_total", C_AUTH, "Ours, AE (run 20)"),
                                            ("pw_r2_fs_total", C_PAPER, "Ours, PW (run 09)")]):
            ax.barh(y + (1 - k) * h, sub[col].to_numpy(float), height=h * 0.9, color=c, label=lab)
        # Bold tick label: the best of nine in the authors' notebooks (highest total FS R2).
        best = sub.pub_r2_fs_total.idxmax()
        ax.set_yticks(y, [SHORT.get(m, m) for m in sub.model])
        ax.get_yticklabels()[best].set_fontweight("bold")
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(CFG_LABEL[cfg])
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlabel("Free-run $R^2$, total record")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=0.4, rect=(0, 0.05, 1, 1))
    save(fig, "m4_fig2_all_regressors")


def fig_freerun(cfg="miso_uk", model="MLP"):
    fig, axes = plt.subplots(2, 1, figsize=(TEXTW, 3.3), sharex=True)
    for ax, (tag, run, c) in zip(axes, (("(a) AE, run 20", RUN_AE, C_AUTH), ("(b) PW, run 09", RUN_PW, C_PAPER))):
        d = RES / run
        b = pd.read_csv(d / f"{cfg}_best_per_model.csv")
        b = b[b.model == model].iloc[0]
        lag = int(b.lag)
        yf = np.load(d / f"{cfg}_{model}_trajectories.npz")[f"fs_lag{lag}"]
        dd = np.load(d / f"{cfg}_data.npz")
        y, nt = dd["y"], int(dd["n_train"])
        t = np.arange(len(y))
        ax.axvspan(0, nt, color="#efeeea", lw=0)
        ax.plot(t, y, color="#0b0b0b", lw=0.6, label="data")
        ax.plot(t, yf, color=c, lw=0.6, ls="--", label="free-run")
        ax.set_title(f"{tag}: lag {lag}, $R^2$ train {b.r2_fs_train:.3f}, test {b.r2_fs_test:.3f}, "
                     f"total {b.r2_fs_total:.3f}", loc="left", fontsize=6.5)
        ax.set_ylabel("Normalised output")
        ax.set_ylim(-0.08, 1.08)
        ax.grid(axis="y")
    axes[-1].set_xlabel("Day after the static period (shaded: training block)")
    handles = [axes[0].lines[0], axes[0].lines[1], axes[1].lines[1]]
    fig.legend(handles, ["data", "free-run, AE", "free-run, PW"], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=6)
    fig.tight_layout(h_pad=0.4, rect=(0, 0.04, 1, 1))
    save(fig, "m4_fig3_freerun")


def fig_residuals():
    """Same statistics as residual_analysis.py (one-step-ahead ARX residuals, test block), smaller layout."""
    fig, axes = plt.subplots(2, 4, figsize=(TEXTW, 2.6), sharey="row")
    for j, cfg in enumerate(CONFIGS):
        best = pd.read_csv(RES / RUN_ARX_PW / f"{cfg}_best_per_model.csv").set_index("model").loc["LinReg"]
        n = int(best.lag)
        d = np.load(RES / RUN_ARX_PW / f"{cfg}_data.npz")
        tr = np.load(RES / RUN_ARX_PW / f"{cfg}_LinReg_trajectories.npz")
        nt = int(d["n_train"])
        e = (d["y"] - tr[f"osa_lag{n}"])[nt:]
        input_set = "SISO" if cfg.startswith("siso") else "MISO"
        u = d["u"][nt:, data.INPUT_SETS[input_set].index("AVG_CHOKE_SIZE_P")]
        bound = stats.norm.ppf(0.995) / np.sqrt(len(e))
        r = xcorr(e, e, MAXLAG)[MAXLAG:]
        c = xcorr(e, u, MAXLAG)
        for ax, kk, v in ((axes[0, j], np.arange(1, MAXLAG + 1), r[1:]), (axes[1, j], np.arange(-MAXLAG, MAXLAG + 1), c)):
            ax.vlines(kk, 0, v, color=C_PAPER, lw=1.0)
            ax.axhspan(-bound, bound, color="#e4e3df", lw=0)
            ax.axhline(0, color="#9a9993", lw=0.5)
        axes[0, j].set_title(f"ARX {CFG_LABEL[cfg]} ($n$={n})")
    axes[0, 0].set_ylabel("$\\hat r_{ee}(k)$")
    axes[1, 0].set_ylabel("$\\hat r_{eu}(k)$")
    fig.supxlabel("Lag $k$ [days]: residual autocorrelation (top, $k=1..20$) and correlation of $e_t$ with the choke $u_{t+k}$ "
                  "(bottom); shaded: 99% band", fontsize=6.5, y=0.01)
    fig.tight_layout(w_pad=0.3, h_pad=0.3, rect=(0, 0.05, 1, 1))
    save(fig, "m4_fig4_residuals")


MODEL_ORDER = ["LinReg", "PolyReg", "KNN", "SVM", "DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting", "MLP"]


def report_tables():
    """Tables 5 and 6 of the report, the D1/D2 effect sizes and the data summary quoted in the text.

    Reads the per-lag comparisons written by compare_per_lag.py / compare_best_of_nine.py (reproduce.py step 5)
    and the run outputs; writes simulation/results/tables/m4_*.csv.
    """
    from make_figures import TAB
    # Table 5: per-lag agreement with the authors' notebooks, run 20 (and run 10 exact counts).
    d20 = pd.read_csv(TAB / "perlag_run20_vs_notebooks.csv")
    d10 = pd.read_csv(TAB / "perlag_run10_vs_notebooks.csv")
    b20 = pd.read_csv(TAB / "best_of_nine_run20.csv")
    rows = []
    for m in MODEL_ORDER:
        a, a10 = d20[d20.model == m].d_fs_total.abs(), d10[d10.model == m].d_fs_total.abs()
        rows.append({"model": m, "run20_exact_1e9": int((a <= 1e-9).sum()), "run20_within_1e4": int((a <= 1e-4).sum()),
                     "run20_within_1e2": int((a <= 1e-2).sum()), "run20_max_abs_delta": a.max(),
                     "run20_lag_match": int(b20[b20.model == m].lag_match.sum()),
                     "run10_exact_1e9": int((a10 <= 1e-9).sum())})
    t4 = pd.DataFrame(rows)
    t4.loc[len(t4)] = {"model": "All", **{c: t4[c].sum() for c in t4.columns if c not in ("model", "run20_max_abs_delta")},
                       "run20_max_abs_delta": t4.run20_max_abs_delta.max()}
    t4.to_csv(TAB / "m4_perlag_agreement.csv", index=False, float_format="%.3g")
    # Table 6: best of nine under three selection rules, with the test-block R2 of the selected model.
    rows = []
    for pipe, run in (("AE", RUN_AE), ("PW", RUN_PW)):
        for cfg in CONFIGS:
            b = pd.read_csv(RES / run / f"{cfg}_best_per_model.csv").set_index("model")
            row = {"pipeline": pipe, "config": cfg, "arx_test": b.loc["LinReg", "r2_fs_test"]}
            for rule, col in (("train", "r2_fs_train"), ("total", "r2_fs_total"), ("test", "r2_fs_test")):
                m = b[col].idxmax()   # first maximum wins ties
                row |= {f"by_{rule}_model": m, f"by_{rule}_test": b.loc[m, "r2_fs_test"]}
            rows.append(row)
    pd.DataFrame(rows).to_csv(TAB / "m4_selection_rules.csv", index=False, float_format="%.4f")
    # D1/D2 ablation (runs 01-04, ARX/NARX at each pipeline's selected lag): effect of each behaviour.
    ab = pd.read_csv(TAB / "m3_ablation_arx_narx.csv").pivot_table(
        index=["config", "model"], columns="pipeline", values="r2_fs_total")
    both, d1, d2, neither = (ab["authors CSV target + delayed FS"], ab["authors CSV target + correct FS"],
                             ab["correct target + delayed FS"], ab["correct target + correct FS"])
    eff = pd.DataFrame({"both": both, "d1_only": d1, "d2_only": d2, "neither_pw": neither,
                        "d1_alone_vs_pw": d1 - neither, "d2_alone_vs_pw": d2 - neither,
                        "d2_on_top_of_d1": both - d1, "d1_only_vs_both": d1 - both}).reset_index()
    eff.to_csv(TAB / "m4_ablation_effects.csv", index=False, float_format="%.4f")
    # Data summary quoted in Section 2.
    raw = pd.read_excel(data.DEFAULT_XLSX, sheet_name="Daily Production Data")
    w = raw[raw.NPD_WELL_BORE_NAME == "15/9-F-1 C"]
    kept = data.load_well().iloc[data.STATIC_PERIOD:]
    pd.DataFrame([{"days": len(w), "on_stream_hrs_zero": int((w.ON_STREAM_HRS.fillna(0) == 0).sum()),
                   "first_day": str(pd.to_datetime(w.DATEPRD).min().date()),
                   "last_day": str(pd.to_datetime(w.DATEPRD).max().date()),
                   "retained_days": len(kept), "retained_zero_liquid": int((kept[data.OUTPUT] == 0).sum())}]
                 ).to_csv(TAB / "m4_data_summary.csv", index=False)


if __name__ == "__main__":
    report_tables()
    fig_data()
    fig_all_regressors(comparison_table())
    fig_freerun()
    fig_residuals()
