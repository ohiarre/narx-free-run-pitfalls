"""Residual analysis of the selected ARX models (run 01, paper-as-written pipeline).

Uses the stored one-step-ahead predictions, so nothing is refitted. For each
configuration: residual autocorrelation (whiteness, Ljung-Box Q over 20 lags) and
cross-correlation with the choke-opening input, on the test block (samples not used
for estimation). Writes simulation/figures/m3_fig5_residuals.{png,pdf} and
simulation/results/tables/m3_residual_tests.csv.

  .venv\\Scripts\\python residual_analysis.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import make_figures as mf

RUN = mf.RES / "run-20261022-01-arx-narx-paper"
MAXLAG = 20


def xcorr(a, b, maxlag):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return np.array([np.sum(a[max(0, -k):len(a) - max(0, k)] * b[max(0, k):len(b) - max(0, -k)]) / d
                     for k in range(-maxlag, maxlag + 1)])


def main():
    rows = []
    fig, axes = mf.plt.subplots(2, 4, figsize=(7.4, 3.6), sharey="row")
    for j, cfg in enumerate(mf.CONFIGS):
        best = pd.read_csv(RUN / f"{cfg}_best_per_model.csv").set_index("model").loc["LinReg"]
        n = int(best.lag)
        d = np.load(RUN / f"{cfg}_data.npz")
        tr = np.load(RUN / f"{cfg}_LinReg_trajectories.npz")
        nt = int(d["n_train"])
        e = (d["y"] - tr[f"osa_lag{n}"])[nt:]
        input_set = "SISO" if cfg.startswith("siso") else "MISO"
        u = d["u"][nt:, mf.data.INPUT_SETS[input_set].index("AVG_CHOKE_SIZE_P")]
        N = len(e)
        r = xcorr(e, e, MAXLAG)[MAXLAG:]          # k = 0..MAXLAG
        Q = N * (N + 2) * np.sum(r[1:] ** 2 / (N - np.arange(1, MAXLAG + 1)))
        p_lb = stats.chi2.sf(Q, MAXLAG)
        c = xcorr(e, u, MAXLAG)                     # k = -MAXLAG..MAXLAG
        bound = stats.norm.ppf(0.995) / np.sqrt(N)  # 99 % band
        rows.append({"config": cfg, "lag": n, "N_test": N, "ljung_box_Q20": Q, "p_value": p_lb,
                     "acf_outside_99pct": int(np.sum(np.abs(r[1:]) > bound)),
                     "ccf_outside_99pct": int(np.sum(np.abs(c) > bound)), "band_99pct": bound})
        k = np.arange(MAXLAG + 1)
        ax = axes[0, j]
        ax.vlines(k[1:], 0, r[1:], color=mf.C_PAPER, lw=1.5)
        ax.axhspan(-bound, bound, color="#e4e3df", lw=0)
        ax.axhline(0, color="#9a9993", lw=0.6)
        ax.set_title(f"ARX {mf.CFG_LABEL[cfg]} (n={n})")
        ax = axes[1, j]
        kk = np.arange(-MAXLAG, MAXLAG + 1)
        ax.vlines(kk, 0, c, color=mf.C_PAPER, lw=1.2)
        ax.axhspan(-bound, bound, color="#e4e3df", lw=0)
        ax.axhline(0, color="#9a9993", lw=0.6)
        ax.set_xlabel("Lag $k$ [days] (corr. of $e_t$ with $u_{t+k}$)", fontsize=7)
    axes[0, 0].set_ylabel("Residual ACF\n$\\hat r_{ee}(k)$")
    axes[1, 0].set_ylabel("Cross-corr. with\nchoke $\\hat r_{eu}(k)$")
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    mf.save(fig, "m3_fig5_residuals")
    tab = pd.DataFrame(rows)
    mf.TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(mf.TAB / "m3_residual_tests.csv", index=False, float_format="%.4g")
    print(tab.to_string())


if __name__ == "__main__":
    main()
