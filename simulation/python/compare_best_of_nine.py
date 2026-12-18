"""Compare a run's selected (model, lag) results with the authors' reference rows (NB-*).

For each configuration and regressor: the lag selected by our rule (max train free-run R²,
first lag wins ties) and its R², against the authors' notebook value for that regressor
(`published_reference_values.csv`). Then the best of the nine regressors per configuration
(by total-record free-run R², the criterion that reproduces the Fig. 3 bars; see
`published_reference_values.md`) against the regressor and value of the paper's Fig. 3 bar. Usage: compare_best_of_nine.py <run_id> [--out csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "simulation" / "results"
REF = ROOT / "simulation" / "parameters" / "published_reference_values.csv"
CONFIGS = ["siso", "siso_uk", "miso", "miso_uk"]
EXACT = 1e-9


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    ref = pd.read_csv(REF)
    bars = ref[ref.model.str.startswith("Fig3-bar")]
    fig3 = {r.config: (r.model[len("Fig3-bar("):-1], r.r2_fs_total) for r in bars.itertuples()}
    ref = ref[~ref.model.str.startswith("Fig3")]

    rows = []
    for cfg in CONFIGS:
        f = RES / args.run_id / f"{cfg}_best_per_model.csv"
        if not f.exists():
            continue
        ours = pd.read_csv(f)
        for r in ours.itertuples():
            nb = ref[(ref.config == cfg) & (ref.model == r.model)]
            nb = nb.iloc[0] if len(nb) else None
            rows.append({
                "config": cfg, "model": r.model, "lag": int(r.lag),
                "nb_lag": int(nb.lag) if nb is not None else None,
                "r2_fs_train": r.r2_fs_train, "nb_r2_fs_train": nb.r2_fs_train if nb is not None else None,
                "r2_fs_total": r.r2_fs_total, "nb_r2_fs_total": nb.r2_fs_total if nb is not None else None,
            })
    tab = pd.DataFrame(rows)
    tab["d_fs_total"] = tab.r2_fs_total - tab.nb_r2_fs_total
    # Reference values are printed to 6 decimals, so "exact" here means equal at that precision.
    tab["lag_match"] = tab.lag == tab.nb_lag
    tab["match_6dp"] = (tab.d_fs_total.abs() < 5e-7) & tab.lag_match
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"\nselected lag equal to the authors': {int(tab.lag_match.sum())}/{len(tab)}; "
          f"R² equal at 6 decimals: {int(tab.match_6dp.sum())}/{len(tab)}")

    print("\nbest of nine per configuration (by total-record free-run R²):")
    for cfg in CONFIGS:
        s = tab[tab.config == cfg]
        if not len(s):
            continue
        b = s.loc[s.r2_fs_total.idxmax()]
        nb_b = s.loc[s.nb_r2_fs_total.idxmax()]
        fm, fv = fig3.get(cfg, ("?", float("nan")))
        print(f"  {cfg:8s} ours {b.model:16s} lag {b.lag:2d} {b.r2_fs_total:.6f} | "
              f"notebooks {nb_b.model:16s} {nb_b.nb_r2_fs_total:.6f} | Fig. 3 bar {fm} {fv:.3f}")
    if args.out:
        tab.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
