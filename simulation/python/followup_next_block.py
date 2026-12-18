"""Follow-up E1 (post hoc): score the S-test and S-val best-of-nine choices on the next block.

Plan: reports/2026-12-07-followup-experiment-plan.md, Section E1 (committed before this run).

For folds 1 and 2 of every well and configuration, and seeds 0-9, the best-of-nine choice of S-val
and of S-test (regressor and lag, from j1_best_of_nine.csv of the analysis run) is refitted exactly
as in run_j1_regressors.run_cell, its stored validation and test R2 are reproduced, and it is scored
on the next block [e_end of fold k, e_end of fold k+1), i.e. the test block of fold k+1, with the
scaling of fold k.

  .venv\\Scripts\\python followup_next_block.py --run-id run-20261207-48-e1-next-block --workers 10
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import json
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import KFold, RandomizedSearchCV

from run_j1_regressors import score_block
from run_reproduction import CONFIGS, RESULTS_DIR, git_commit
from sidrepro import data, narx, regressors, wells

ANALYSIS = "run-20261206-43-j-analysis"
RECORDS = {"F1C": "run-20261206-39-j1-f1c718"}  # 718-day record; other wells from run 30
RECORDS_DEFAULT = "run-20261203-30-j1-regressors"
N_ITER = 10
TOL = 1e-9


def refit_and_score(task):
    well_s, fold, cfg, model, seed, lag, out = task
    done = out / "refits" / f"{well_s}_f{fold}_{cfg}_{model}_s{seed}_lag{lag}.json"
    if done.exists():  # resumable: one file per refit
        return json.loads(done.read_text())
    rec = pd.read_pickle(RESULTS_DIR / RECORDS.get(well_s, RECORDS_DEFAULT) / "records" / f"{well_s}.pkl")
    by_short = {v: k for k, v in wells.SHORT.items()}
    input_set, uk = CONFIGS[cfg]
    f = wells.make_fold(rec, by_short[well_s], fold, input_set)
    est, dist = regressors.make(model, seed=seed)
    Phi, target = narx.lag_matrix(f.u[:f.t_end], f.y[:f.t_end], lag, uk)
    search = RandomizedSearchCV(est, dist, n_iter=N_ITER, scoring="r2", cv=KFold(5, shuffle=True, random_state=seed),
                                random_state=seed, n_jobs=1, refit=True)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(Phi, target)
    m = search.best_estimator_
    row = {"well": well_s, "fold": fold, "config": cfg, "model": model, "seed": seed, "lag": lag}
    for b in ("val", "test"):
        row |= score_block(m, f, lag, uk, b)
    # Next block: the test block of fold k+1, scaled as fold k.
    e_next = wells.fold_bounds(len(rec), fold + 1)[2]
    g = dataclasses.replace(f, v_end=f.e_end, e_end=e_next)
    nxt = score_block(m, g, lag, uk, "test")
    row |= {k.replace("test", "next"): v for k, v in nxt.items()}
    row |= {"next_start": f.e_end, "next_end": e_next, "seconds": round(time.perf_counter() - t0, 2)}
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()},
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, done)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--analysis", default=ANALYSIS)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)
    out = RESULTS_DIR / args.run_id
    (out / "refits").mkdir(parents=True, exist_ok=True)
    best = pd.read_csv(RESULTS_DIR / args.analysis / "j1_best_of_nine.csv")
    sel = best[best.rule.isin(["val", "test"]) & best.fold.isin([1, 2])]
    tasks = sorted({(r.well, int(r.fold), r.config, r.model, int(r.seed), int(r.lag)) for r in sel.itertuples()})
    manifest = {"run_id": args.run_id, "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "design": "reports/2026-12-07-followup-experiment-plan.md (E1)", "analysis": args.analysis,
                "records": RECORDS | {"default": RECORDS_DEFAULT}, "n_iter": N_ITER, "tasks": len(tasks),
                "data_sha256": data.sha256(data.DEFAULT_XLSX), "git_commit": git_commit(), "python": sys.version,
                "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__}
    print(f"{len(tasks)} refits", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(refit_and_score, t + (out,)) for t in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            rows.append(fu.result())
            if i % 50 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    fits = pd.DataFrame(rows).astype({"r2_val": float, "r2_test": float, "r2_next": float,
                                      "rmse_next_sm3d": float}).sort_values(["well", "fold", "config", "model", "seed", "lag"])
    fits.to_csv(out / "refits.csv", index=False)

    # Reproduction check against the stored scores of the analysis run.
    key = ["well", "fold", "config", "seed", "model", "lag"]
    stored = sel.drop_duplicates(key)[key + ["r2_val", "r2_test"]]
    chk = fits.merge(stored, on=key, suffixes=("", "_stored"))
    def same(a, b):
        return (a.isna() & b.isna()) | ((a - b).abs() <= TOL)
    chk["match"] = same(chk.r2_val, chk.r2_val_stored) & same(chk.r2_test, chk.r2_test_stored)
    chk.to_csv(out / "reproduction_check.csv", index=False)
    manifest |= {"refits_match": int(chk.match.sum()), "refits_total": len(chk),
                 "finished": datetime.now().isoformat(timespec="seconds")}

    # Per seed: S-val and S-test choices side by side.
    k2 = ["well", "fold", "config", "seed"]
    s = sel.merge(fits[key + ["r2_next", "rmse_next_sm3d", "diverged_next"]], on=key, how="left")
    s = s.merge(chk[key + ["match"]], on=key, how="left")
    v = s[s.rule == "val"].set_index(k2)
    t = s[s.rule == "test"].set_index(k2)
    p = pd.DataFrame({
        "val_model": v.model, "val_lag": v.lag, "test_model": t.model, "test_lag": t.lag,
        "same_choice": (v.model == t.model) & (v.lag == t.lag),
        "T_val": v.r2_test, "T_test": t.r2_test, "N_val": v.r2_next, "N_test": t.r2_next,
        "rmseT_val": v.rmse_test_sm3d, "rmseT_test": t.rmse_test_sm3d,
        "rmseN_val": v.rmse_next_sm3d, "rmseN_test": t.rmse_next_sm3d,
        "match": v.match & t.match}).reset_index()
    p["delta"] = p.T_test - p.T_val
    p["delta_next"] = p.N_test - p.N_val
    p["beta"] = p.delta - p.delta_next
    p["rmse_delta"] = p.rmseT_val - p.rmseT_test          # positive = test choice better, as for R2
    p["rmse_delta_next"] = p.rmseN_val - p.rmseN_test
    p.to_csv(out / "per_seed.csv", index=False)
    ok = p[p.match]
    m = ok.groupby(["well", "fold", "config"])[["delta", "delta_next", "beta", "rmse_delta", "rmse_delta_next"]].mean()
    m.reset_index().to_csv(out / "per_split.csv", index=False)
    lines = [f"refits reproducing stored val/test R2: {int(chk.match.sum())}/{len(chk)}",
             f"seed-splits: {len(p)}, used (both refits match): {len(ok)}, same choice: {int(ok.same_choice.sum())}",
             f"next block diverged: S-val {int(ok.N_val.isna().sum())}, S-test {int(ok.N_test.isna().sum())}; "
             f"S-test only {int((ok.N_test.isna() & ok.N_val.notna()).sum())}, S-val only {int((ok.N_val.isna() & ok.N_test.notna()).sum())}",
             f"split-configurations: {len(m)}; with a missing seed-mean (all seeds diverged): {int(m.delta_next.isna().sum())}",
             "medians over split-configurations (seed means; seeds with a diverged next block left out of delta_next/beta):"]
    for name, q in [("all", m)] + [(c, m.xs(c, level="config")) for c in ["siso", "siso_uk", "miso", "miso_uk"]]:
        lines.append(f"  {name:8s} n={len(q):2d} delta={q.delta.median():.3f} delta_next={q.delta_next.median():.3f} "
                     f"beta={q.beta.median():.3f} delta_next>0: {int((q.delta_next > 0).sum())}/{int(q.delta_next.notna().sum())} "
                     f"| RMSE delta={q.rmse_delta.median():.1f} delta_next={q.rmse_delta_next.median():.1f}")
    lines.append(f"per seed (non-identical choices, both next scores finite): median delta={ok[~ok.same_choice].delta.median():.3f}, "
                 f"delta_next={ok[~ok.same_choice].delta_next.median():.3f}, "
                 f"delta_next>0 in {int((ok[~ok.same_choice].delta_next > 0).sum())}/{int(ok[~ok.same_choice].delta_next.notna().sum())}")
    text = "\n".join(lines)
    (out / "_summary.txt").write_text(text + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(text)


if __name__ == "__main__":
    main()
