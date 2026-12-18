r"""List the stored J1/J3 rows whose free run may exceed the plan's divergence bound (1e6, scaled)
although runs 30 and 32 marked them finite (their scorer only tested for non-finite values).

Bound used (no refit needed): max|yhat| <= max|y| + sqrt(N_block) * RMSE, in scaled units. A row is
listed when this bound reaches 1e6, a superset of the truly affected rows. Its cells are re-run with
the corrected scorer by rerun_divergence.py (runs 35 and 36). Added 2026-12-06.

  .venv\Scripts\python flag_divergence.py
writes simulation/results/divergence-check-20261206/ambiguous_rows.csv
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from sidrepro import wells
from run_reproduction import CONFIGS
R = Path("../results")
df = wells.load_all()
folds = {}
for w_long, w in wells.SHORT.items():
    rec = wells.well_record(df, w_long)
    for fo in (1, 2, 3):
        for cfg, (iset, uk) in CONFIGS.items():
            folds[(w, fo, cfg)] = wells.make_fold(rec, w, fo, iset)
out = []
for run in ["run-20261203-30-j1-regressors", "run-20261203-32-j3-simnet"]:
    for fp in sorted(glob.glob(str(R / run / "cells" / "*.csv"))):
        d = pd.read_csv(fp)
        for _, r in d.iterrows():
            f = folds[(r.well, int(r.fold), r.config)]
            rng = f.y_max - f.y_min
            for b in ("train", "val", "test", "val_d2", "test_d2"):
                col = f"rmse_{b}_sm3d"
                if col not in d.columns or pd.isna(r[col]):
                    continue
                blk = b.replace("_d2", "")
                s, e = f.block(blk)
                nb = e - s
                ymax = np.max(np.abs(f.y[s:e]))
                bound = ymax + np.sqrt(nb) * r[col] / rng
                if bound >= 1e6:
                    out.append((run[13:15], Path(fp).name, int(r.lag), b, r[f"r2_{b}"], bound))
o = pd.DataFrame(out, columns=["run", "cell", "lag", "block", "r2", "bound"])
print(len(o), "ambiguous rows;", o.cell.nunique(), "cells")
print(o.groupby(["run", "block"]).size())
print(o.cell.str.extract(r"_([A-Za-z]+)(?:_s\d+)?\.csv$")[0].value_counts())
outdir = R / "divergence-check-20261206"
outdir.mkdir(exist_ok=True)
o.to_csv(outdir / "ambiguous_rows.csv", index=False)
