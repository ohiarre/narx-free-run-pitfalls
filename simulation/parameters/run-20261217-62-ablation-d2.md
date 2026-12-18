# Run record — run-20261217-62-ablation-d2

Re-run of **run-20261022-04-arx-narx-ablation-fs** with the identical command, from committed code (revision plan
`reports/2026-12-17-revision-plan.md`, R3). Identical to that record in every field except the ones below.

- Run ID: run-20261217-62-ablation-d2; cell of the 2x2 design: **D2 only (one-step-late free run)**.
- Date / time: 2026-12-17 02:26:36 – 02:39:45 (local), started by `scripts/run_revision.ps1` (detached PowerShell, launched 02:00:16).
- Operator: Abdulmuizz Abdulmalik.
- Command: `.venv\Scripts\python.exe run_reproduction.py --run-id run-20261217-62-ablation-d2 --models LinReg PolyReg --target correct --fs delayed` (n_jobs default −1, as run 04).
- Code: manifest `9c170cf…-dirty`. The flag comes only from the untracked file `simulation/python/show_live.py`, which no runner imports; `run_reproduction.py` and `sidrepro/` are as committed. They changed after run 04 (e.g. the `--inputs` option, default `correct`, and the run lock); the bit-identical results below show that these changes did not alter this pipeline.
- Software: CPython 3.14.7; numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1 (manifest). Data SHA-256 `514d4e38763e…` (unchanged).
- Results: `simulation/results/run-20261217-62-ablation-d2/` (same file set as run 04).
- Check (`simulation/python/compare_ablation_reruns.py`, output `simulation/results/tables/r3_ablation_2x2_check.txt`):
  every R² and RMSE column of every `{cfg}_lag_progression.csv` equals run 04's exactly (max |diff| 0.0e+00, missing in both where missing), and the selected lags are equal. **PASS.**
- Table: `simulation/results/tables/r3_ablation_2x2.csv`; manuscript Table tab:2x2 (main) and tab:2x2full (supplement).
