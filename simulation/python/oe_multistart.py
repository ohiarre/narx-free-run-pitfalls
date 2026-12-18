"""Check E8 of the OE extension: local minima at the selected lags of run 21 (run 24).

For each configuration and each OE variant, at the lag run 21 selected, the search is
restarted N_START times from theta_ARX + delta, delta_j ~ N(0, (SCALE * max(|theta_ARX,j|, FLOOR))^2),
seed SEED (one numpy Generator, draws in loop order). For OE-s a draw is repeated until the start is
stable. Reported: final cost relative to run 21's cost, final spectral radius, test free-run R2.

  .venv\\Scripts\\python oe_multistart.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from run_reproduction import CONFIGS, RESULTS_DIR, git_commit
from sidrepro import data, oe
from sidrepro.metrics import r2

SEED, N_START, SCALE, FLOOR = 20261108, 20, 0.1, 0.01
RUN21 = RESULTS_DIR / "run-20261108-21-oe-pw"
OUT = RESULTS_DIR / "run-20261108-24-oe-multistart"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    best = pd.read_csv(RUN21 / "oe_best_per_variant.csv")
    well = data.load_well()
    rows = []
    for cfg, (s, uk) in CONFIGS.items():
        ds = data.build_dataset(s, well)
        nt = ds.n_train
        store = np.load(RUN21 / f"{cfg}_oe_theta_trajectories.npz")
        for var in ("OE-u", "OE-s"):
            b = best[(best.config == cfg) & (best.variant == var)].iloc[0]
            n = int(b.lag)
            th_arx = store[f"theta_ARX_lag{n}"]
            for i in range(N_START):
                while True:
                    start = th_arx + SCALE * np.maximum(np.abs(th_arx), FLOOR) * rng.standard_normal(len(th_arx))
                    if var == "OE-u" or oe.spectral_radius(start, n) < 1:
                        break
                f = oe.lm_oe(ds.u[:nt], ds.y[:nt], n, uk, stable=(var == "OE-s"), theta0=start)
                yf = oe.simulate(f.theta, ds.u, ds.y, n, uk)
                with np.errstate(all="ignore"):
                    te = r2(ds.y[nt:], yf[nt:]) if np.all(np.isfinite(yf)) else np.nan
                rows.append({"config": cfg, "variant": var, "lag": n, "start": i, "cost_rel": f.cost / b.cost_train,
                             "rho": f.rho, "status": f.status, "r2_fs_test": te, "r2_fs_test_run21": b.r2_fs_test})
            r = pd.DataFrame([x for x in rows if x["config"] == cfg and x["variant"] == var])
            print(f"{cfg:8s} {var} lag {n:2d}  cost/run21 min {r.cost_rel.min():.4f} med {r.cost_rel.median():.4f} "
                  f"max {r.cost_rel.max():.4f}  test R2 {r.r2_fs_test.min():.3f}..{r.r2_fs_test.max():.3f} "
                  f"(run 21 {b.r2_fs_test:.3f})", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "multistart.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({"seed": SEED, "n_start": N_START, "scale": SCALE, "floor": FLOOR,
                                                   "git_commit": git_commit()}, indent=2))


if __name__ == "__main__":
    main()
