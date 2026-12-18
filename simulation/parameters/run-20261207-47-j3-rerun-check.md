# Run record — run-20261207-47-j3-rerun-check

## Identification and provenance
- Run ID: run-20261207-47-j3-rerun-check
- Date: 2026-12-07 (log `simulation/results/logs/run-20261207-46-47.log`).
- Operator: Abdulmuizz Abdulmalik
- Purpose: re-run check of run 41 (plan `reports/2026-12-07-followup-experiment-plan.md`, R1, committed 70c7e44
  before the run). Author request 2026-12-07: "confirm a cell of runs 40 and 41 reproduces exactly".
- Code: commit 70c7e44; no change in `sidrepro/`, `run_j2_oe.py`, `run_j3_simnet.py` since run 41 (commit 13924c4;
  `git diff --stat 13924c4 HEAD` on those paths is empty).
- Command: `.venv\Scripts\python run_j3_simnet.py --run-id run-20261207-47-j3-rerun-check --wells F1C --folds 3 --configs siso_uk --seeds 0 --workers 2`.
- Implementation: Python 3.14.7, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6 (manifest); records rebuilt from the same
  data file (SHA-256 in manifest).

## Results
- Re-run: J3 cells F1C fold 3 SISO+u_k, MLP seed 0 and POLY (24 rows each).
- Compared with run 41: both cell files equal to run 41 in every column except `seconds`.

## Interpretation
- The cell reproduces exactly on this machine and package set. One cell per run is a spot check, not a full re-run.
