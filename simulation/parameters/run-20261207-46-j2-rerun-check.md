# Run record — run-20261207-46-j2-rerun-check

## Identification and provenance
- Run ID: run-20261207-46-j2-rerun-check
- Date: 2026-12-07 (log `simulation/results/logs/run-20261207-46-47.log`).
- Operator: Abdulmuizz Abdulmalik
- Purpose: re-run check of run 40 (plan `reports/2026-12-07-followup-experiment-plan.md`, R1). Note: this run started at
  04:56:55, 76 s before that plan was committed (70c7e44, 04:58:11); it is a pure re-run of existing settings with
  no design choice, and its comparison rule (all columns except timing) was fixed in the plan before the comparison
  was made. Author request 2026-12-07: "confirm a cell of runs 40 and 41 reproduces exactly".
- Code: commit df1bb99 (manifest); no change in `sidrepro/`, `run_j2_oe.py`, `run_j3_simnet.py` since run 40 (commit 13924c4;
  `git diff --stat 13924c4 HEAD` on those paths is empty).
- Command: `.venv\Scripts\python run_j2_oe.py --run-id run-20261207-46-j2-rerun-check --wells F1C --folds 3 --configs siso_uk --workers 1`.
- Implementation: Python 3.14.7, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6 (manifest); records rebuilt from the same
  data file (SHA-256 in manifest).

## Results
- Re-run: J2 cell F1C fold 3 SISO+u_k (6 lags: ARX, OE-s-rej, OE-r x 20 restarts; 132 rows, 120 parameter files).
- Compared with run 40: all 132 rows equal in every column except `seconds`; all 120 `theta/*.npy` files bit-identical (`np.array_equal`).

## Interpretation
- The cell reproduces exactly on this machine and package set. One cell per run is a spot check, not a full re-run.
