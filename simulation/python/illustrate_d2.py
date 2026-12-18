r"""Free-run illustration for the standalone manuscript (run 38): measured output against the correct
and the delayed (D2) free run of one LinReg model, block by block.

The split is chosen for illustration after the analysis (post hoc, labelled as such): the motivating
well 15/9-F-1 C, fold 3 (its 70 % training share), the SISO+u_k configuration (largest median D2 effect
in C8), seed 0, at the lag chosen on validation (S-val) by the analysis run given. The model is re-fitted
exactly as in run_j1_regressors.run_cell (deterministic), and the re-computed block scores are checked
against the stored cell of the analysis inputs.

  .venv\Scripts\python illustrate_d2.py --analysis run-20261206-37-j-analysis --run-id run-20261206-38-d2-illustration
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV

from run_j1_regressors import score_block
from run_reproduction import CONFIGS, RESULTS_DIR, git_commit
from sidrepro import narx, regressors, wells
from sidrepro.metrics import r2

WELL, FOLD, CFG, MODEL, SEED, N_ITER = "F1C", 3, "siso_uk", "LinReg", 0, 10
J1 = "run-20261203-30-j1-regressors"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--records-run", default=J1, help="J1 run whose records/F1C.pkl is used (run 39 from the 718-day amendment)")
    args = ap.parse_args(argv)
    out = RESULTS_DIR / args.run_id
    out.mkdir(parents=True, exist_ok=True)

    sel = pd.read_csv(RESULTS_DIR / args.analysis / "j1_selected_lag_val.csv")
    row = sel.query("well == @WELL and fold == @FOLD and config == @CFG and model == @MODEL and seed == @SEED").iloc[0]
    n = int(row.lag)
    long = {v: k for k, v in wells.SHORT.items()}[WELL]
    rec = pd.read_pickle(RESULTS_DIR / args.records_run / "records" / f"{WELL}.pkl")
    input_set, uk = CONFIGS[CFG]
    f = wells.make_fold(rec, long, FOLD, input_set)

    est, dist = regressors.make(MODEL, seed=SEED)
    Phi, target = narx.lag_matrix(f.u[:f.t_end], f.y[:f.t_end], n, uk)
    search = RandomizedSearchCV(est, dist, n_iter=N_ITER, scoring="r2", cv=KFold(5, shuffle=True, random_state=SEED),
                                random_state=SEED, n_jobs=1, refit=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(Phi, target)
    model = search.best_estimator_

    frames, check = [], {}
    for b in ("train", "val", "test"):
        u, y, lo, hi = wells.block_slice(f, b, n)
        s, e = f.block(b)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fs = narx.predict_fs(model, u, y, n, uk)[lo:hi]
            d2 = narx.predict_fs_delayed(model, u, y, n, uk)[lo:hi]
        idx = np.arange(s + (n if s == 0 else 0), e)
        frames.append(pd.DataFrame({"day": idx, "date": f.dates[idx], "block": b,
                                    "measured": f.y_to_physical(y[lo:hi]), "free_run": f.y_to_physical(fs),
                                    "free_run_d2": f.y_to_physical(d2)}))
        check[b] = score_block(model, f, n, uk, b)
        if b != "train":
            check[b] |= score_block(model, f, n, uk, b, delayed=True)
    ts = pd.concat(frames, ignore_index=True)
    ts.to_csv(out / "timeseries.csv", index=False)

    stored = row.to_dict()
    cmp = {k: (float(check[b][k]), float(stored[k])) for b in ("train", "val", "test")
           for k in (f"r2_{b}",) + ((f"r2_{b}_d2",) if b != "train" else ()) if k in stored}
    ok = all(np.isclose(a, s, rtol=0, atol=1e-12) or (np.isnan(a) and np.isnan(s)) for a, s in cmp.values())
    manifest = {"run_id": args.run_id, "analysis": args.analysis, "records_run": args.records_run, "split": [WELL, FOLD, CFG, MODEL, SEED], "lag": n,
                "best_params": search.best_params_, "scores_recomputed_vs_stored": cmp, "match": bool(ok),
                "fold_bounds": [int(f.t_end), int(f.v_end), int(f.e_end)], "git_commit": git_commit()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
