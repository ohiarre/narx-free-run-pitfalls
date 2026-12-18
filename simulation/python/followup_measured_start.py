"""Follow-up E2 (post hoc): how much of the OE test score comes from the measured start?

Plan: reports/2026-12-07-followup-experiment-plan.md, Section E2 (committed before this run).

For every split-configuration, the OE-r and ARX models selected on validation in the analysis run
(OE-r: restart with the lowest training cost at the selected lag, parameters from theta/ of the J2
run; ARX: least squares, deterministic) are scored on the test block twice:
  measured start  free run started at the test block from measured outputs (as in run 43);
  continuous      one free run from the start of the record through training and validation into
                  the test block, scored on the test block only.

  .venv\\Scripts\\python followup_measured_start.py --run-id run-20261207-49-e2-measured-start
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import scipy

from analyse_journal import KEY, load, pick
from run_j2_oe import scores
from run_reproduction import CONFIGS, RESULTS_DIR, git_commit
from sidrepro import data, oe, wells
from sidrepro.metrics import r2, rmse

ANALYSIS = "run-20261206-43-j-analysis"
J2 = "run-20261203-31-j2-oe"
J2_F1C = "run-20261206-40-j2-f1c718"
TOL = 1e-9


def continuous(theta, f, n, uk):
    e = f.e_end
    yh = oe.simulate(theta, f.u[:e], f.y[:e], n, uk)
    yt, yp = f.y[f.v_end:e], yh[f.v_end:e]
    ok = bool(np.all(np.isfinite(yh[:e]))) and float(np.max(np.abs(yh[:e]))) < 1e6
    return {"r2_cont": r2(yt, yp) if ok else np.nan,
            "rmse_cont_sm3d": rmse(f.y_to_physical(yt), f.y_to_physical(yp)) if ok else np.nan,
            "diverged_cont": not ok}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--analysis", default=ANALYSIS)
    args = ap.parse_args(argv)
    out = RESULTS_DIR / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(RESULTS_DIR / args.analysis / "j2_selected.csv")
    sel = sel[(sel.rule == "val") & sel.variant.isin(["ARX", "OE-r"])]
    cells = load(J2, [J2_F1C])
    r = cells[cells.variant == "OE-r"]
    rbest = pick(r.assign(neg=-r["cost_train"]), KEY + ["lag"], "neg")
    by_short = {v: k for k, v in wells.SHORT.items()}
    rows = []
    for s in sel.itertuples():
        run = J2_F1C if s.well == "F1C" else J2
        rec = pd.read_pickle(RESULTS_DIR / run / "records" / f"{s.well}.pkl")
        input_set, uk = CONFIGS[s.config]
        f = wells.make_fold(rec, by_short[s.well], int(s.fold), input_set)
        n = int(s.lag)
        if s.variant == "ARX":
            theta, restart = oe.arx_ls(f.u[:f.t_end], f.y[:f.t_end], n, uk), -1
        else:
            b = rbest[(rbest.well == s.well) & (rbest.fold == s.fold) & (rbest.config == s.config) & (rbest.lag == n)]
            assert len(b) == 1
            restart = int(b.restart.iloc[0])
            theta = np.load(RESULTS_DIR / run / "theta" / f"{s.well}_f{s.fold}_{s.config}_lag{n}_r{restart}.npy")
        meas = scores(theta, f, n, uk)
        row = {"well": s.well, "fold": s.fold, "config": s.config, "variant": s.variant, "lag": n,
               "restart": restart, "rho": oe.spectral_radius(theta, n),
               "r2_meas": meas["r2_test"], "rmse_meas_sm3d": meas["rmse_test_sm3d"], "r2_test_stored": s.r2_test,
               "n_test": f.e_end - f.v_end, "t_start_cont": f.v_end}
        row |= continuous(theta, f, n, uk)
        a, b2 = row["r2_meas"], row["r2_test_stored"]
        row["match"] = bool((np.isnan(a) and np.isnan(b2)) or abs(a - b2) <= TOL)
        rows.append(row)
    d = pd.DataFrame(rows)
    d["d"] = d.r2_meas - d.r2_cont
    d["d_rmse"] = d.rmse_cont_sm3d - d.rmse_meas_sm3d  # positive = measured start better, as for d
    d.to_csv(out / "per_model.csv", index=False)
    lines = [f"models: {len(d)}; measured-start score reproduces run 43: {int(d.match.sum())}/{len(d)}"]
    groups = [("OE-r rho>0.99", d[(d.variant == "OE-r") & (d.rho > 0.99)]),
              ("OE-r rho<=0.99", d[(d.variant == "OE-r") & (d.rho <= 0.99)]),
              ("ARX", d[d.variant == "ARX"])]
    for name, q in groups:
        lines.append(f"  {name:15s} n={len(q):2d} continuous diverged={int(q.diverged_cont.sum())} "
                     f"median d={q.d.median():.3f} (IQR {q.d.quantile(.25):.3f}..{q.d.quantile(.75):.3f}) "
                     f"d>0: {int((q.d > 0).sum())}/{int(q.d.notna().sum())} "
                     f"median d_rmse={q.d_rmse.median():.1f} Sm3/d; median R2 meas={q.r2_meas.median():.3f} cont={q.r2_cont.median():.3f}")
    oer = d[(d.variant == "OE-r") & d.d.notna()]
    rho_s = oer[["rho", "d"]].rank().corr().iloc[0, 1]
    lines.append(f"Spearman(rho, d) over OE-r models with finite d (n={len(oer)}): {rho_s:.3f}")
    text = "\n".join(lines)
    (out / "_summary.txt").write_text(text + "\n")
    (out / "manifest.json").write_text(json.dumps({
        "run_id": args.run_id, "date": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "design": "reports/2026-12-07-followup-experiment-plan.md (E2)", "analysis": args.analysis,
        "j2_runs": [J2, J2_F1C], "data_sha256": data.sha256(data.DEFAULT_XLSX), "git_commit": git_commit(),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
        "pandas": pd.__version__}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
