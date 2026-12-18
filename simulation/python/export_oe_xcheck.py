"""Export the selected OE models of run 21 for the MATLAB cross-check E7 (run 23).

For every configuration and every variant (ARX, OE-u, OE-s) the lag kept by run 21 (highest
training free-run R2) is written as plain CSV into
simulation/results/run-20261108-23-oe-matlab-xcheck/:

  <cfg>_data.csv            columns u1..um, y (scaled, paper-as-written pipeline)
  <cfg>_<variant>_python.csv one row: lag, uk, n_train, stable, cost_train, r2_fs_train,
                            r2_fs_test, r2_fs_total, rho, theta0_1..theta0_p, theta_1..theta_p

theta follows sidrepro/oe.py: [f_1..f_n | b_11..b_1n | ... | b_m1..b_mn | (b_10..b_m0) | c].

  .venv\\Scripts\\python export_oe_xcheck.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from run_reproduction import CONFIGS, RESULTS_DIR
from sidrepro import data

RUN21 = RESULTS_DIR / "run-20261108-21-oe-pw"
OUT = RESULTS_DIR / "run-20261108-23-oe-matlab-xcheck"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    best = pd.read_csv(RUN21 / "oe_best_per_variant.csv")
    well = data.load_well()
    for cfg, (s, uk) in CONFIGS.items():
        ds = data.build_dataset(s, well)
        cols = {f"u{i + 1}": ds.u[:, i] for i in range(ds.u.shape[1])} | {"y": ds.y}
        pd.DataFrame(cols).to_csv(OUT / f"{cfg}_data.csv", index=False, float_format="%.17g")
        store = np.load(RUN21 / f"{cfg}_oe_theta_trajectories.npz")
        for _, row in best[best.config == cfg].iterrows():
            n, var = int(row.lag), row.variant
            th0, th = store[f"theta_ARX_lag{n}"], store[f"theta_{var}_lag{n}"]
            rec = {"lag": n, "uk": int(uk), "n_train": ds.n_train, "stable": int(var == "OE-s"),
                   "cost_train": row.cost_train, "r2_fs_train": row.r2_fs_train, "r2_fs_test": row.r2_fs_test,
                   "r2_fs_total": row.r2_fs_total, "rho": row.rho}
            rec |= {f"theta0_{i + 1}": v for i, v in enumerate(th0)}
            rec |= {f"theta_{i + 1}": v for i, v in enumerate(th)}
            pd.DataFrame([rec]).to_csv(OUT / f"{cfg}_{var}_python.csv", index=False, float_format="%.17g")
            print(f"{cfg:8s} {var:5s} lag {n:2d}  p = {len(th)}")


if __name__ == "__main__":
    main()
