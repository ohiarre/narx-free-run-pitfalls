"""Independent re-checks of 2026-12-17 (reports/2026-12-17-revision-review.md, "Remaining checks").

1. Synthetic selection benchmark (run 50, analysis run 53): re-select S-val / S-test from the 86,400 candidate
   scores with code independent of analyse_s1_s2.py; compare means with s1_summary.csv; own bootstrap CIs.
2. Criterion benchmark (run 51, analysis run 52): Table tab:synth2 from s2_cells.csv.
3. Table tab:data: R2 of the persistence predictor (= Eq. ceiling) and the D1 share per well, from the run-64
   well records; rho_1 of 15/9-F-1 C.
Run from simulation/python:  .venv\\Scripts\\python -I verification\\check_remaining_20261217.py
"""
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2] / "results"
key = ["scenario", "replicate", "fold", "config"]

def pick(df, col):
    d = df.copy(); d["_s"] = d[col].fillna(-np.inf)
    d = d.sort_values(key + ["model", "lag"])
    return d.loc[d.groupby(key)["_s"].idxmax()].set_index(key)

def boot_ci(q, col, rng, nb=2000):
    v = q[["replicate", col]].dropna(); reps = v.replicate.unique()
    g = v.groupby("replicate")[col]; s, n = g.sum(), g.count()
    if len(reps) == 0:
        return (np.nan, np.nan)
    bs = [s.loc[rr].sum() / n.loc[rr].sum() for rr in (rng.choice(reps, len(reps)) for _ in range(nb))]
    return tuple(np.percentile(bs, [2.5, 97.5]))

print("== 1. Synthetic selection benchmark (K24 = 4 regressors x 6 lags)")
c = pd.read_csv(R / "run-20261213-53-s1-analysis/s1_all_candidates.csv")
summ = pd.read_csv(R / "run-20261213-53-s1-analysis/s1_summary.csv")
rng = np.random.default_rng(20261217)
rows = []
for pool, d in (("K24", c), ("K6", c[c.model == "LinReg"])):
    sv, st = pick(d, "r2_val"), pick(d, "r2_test")
    r = pd.DataFrame({"delta": st.r2_test - sv.r2_test, "dG": st.r2_fresh - sv.r2_fresh,
                      "dN": st.r2_next - sv.r2_next}).reset_index()
    r["b"] = r.delta - r.dG
    for (sc, cf), q in r.groupby(["scenario", "config"]):
        blo, bhi = boot_ci(q, "b", rng); glo, ghi = boot_ci(q, "dG", rng)
        rows.append(dict(pool=pool, scenario=sc, config=cf, delta=q.delta.mean(), b=q.b.mean(), b_lo=blo, b_hi=bhi,
                         dG=q.dG.mean(), dG_lo=glo, dG_hi=ghi, dN=q.dN.mean(), worse_new=(q.dG.dropna() < 0).mean()))
o = pd.DataFrame(rows)
m = o.merge(summ, on=["pool", "scenario", "config"])
print("max |mean diff| vs s1_summary: delta %.1e, b %.1e, dG %.1e, dN %.1e" % tuple(
    np.nanmax((m[a] - m[b]).abs()) for a, b in (("delta", "delta_mean"), ("b", "b_mean"), ("dG", "delta_G_mean"), ("dN", "delta_N_mean"))))
k = o[(o.pool == "K24")]
stat = k[~k.scenario.str.endswith("-D")]; drift = k[k.scenario.str.endswith("-D")]
print("stationary: mean delta %.3f..%.3f | b CI above 0: %d/%d | dG CI contains 0: %d/%d | test worse on new data %.0f..%.0f %%" % (
    stat.delta.min(), stat.delta.max(), (stat.b_lo > 0).sum(), len(stat), ((stat.dG_lo <= 0) & (stat.dG_hi >= 0)).sum(), len(stat),
    100 * stat.worse_new.min(), 100 * stat.worse_new.max()))
print("drift: mean delta %.3f..%.3f | mean delta_N %.3f..%.3f" % (drift.delta.min(), drift.delta.max(), drift.dN.min(), drift.dN.max()))
print("main text: 0.006..0.093 | 8/8 | 6/8 | 34..45 % ; drift 0.068..0.112 | -0.023..-0.014")

print("\n== 2. Criterion benchmark, Table tab:synth2 (median gain G_oer - G_arx, share > 0)")
s2 = pd.read_csv(R / "run-20261208-52-s2-analysis/s2_cells.csv")
s2["D2"] = s2.G_oer - s2.G_arx
print("max |D - (G_oer - G_arx)| = %.1e" % (s2.D - s2.D2).abs().max())
print(s2.groupby(["scenario", "config", "order"]).D2.agg(median="median", share_pos=lambda v: (v > 0).mean()).round(3).to_string())

print("\n== 3. Table tab:data: persistence R2 (= Eq. ceiling) and D1 share")
for w in ["F1C", "F11", "F14", "F15D"]:
    rec = pd.read_pickle(R / f"run-20261217-64-r1-chrono-tuning/records/{w}.pkl")
    y = (rec.BORE_OIL_VOL + rec.BORE_WAT_VOL).to_numpy(float)
    yt, yp = y[1:], y[:-1]
    r2 = 1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
    t = y - y[1:].mean(); S = (t[1:] ** 2).sum(); rho = (t[1:] * t[:-1]).sum() / S
    ceil = 2 * rho - 1 - (t[0] ** 2 - t[-1] ** 2) / S
    d1 = ((rec.BORE_OIL_VOL >= 1000) | (rec.BORE_WAT_VOL >= 1000)).mean()
    print(f"{w:5s} days {len(y)}  persistence R2 {r2:.5f}  Eq.ceiling {ceil:.5f}  rho1 {rho:.4f}  D1 {100 * d1:.1f} %")
print("Table 2: 0.787 / 0.880 / 0.359 / 0.859; D1 4.0 / 84.8 / 97.5 / 0.0 %; text rho1 (F-1 C) 0.893")
