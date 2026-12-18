"""Main workflow: regenerate the results of the phase 4 report, step by step.

Run from simulation/python with the project environment (.venv, requirements.txt):

  python reproduce.py                  # steps 1 and 5: checks, then all report tables/figures (minutes)
  python reproduce.py --step 2         # one step only
  python reproduce.py --step 4 --authors-python .venv-authors/Scripts/python
  python reproduce.py --step 6         # optional extension (OE), recomputed (about 15 min)

Steps (each writes into simulation/results/ or simulation/figures/):
  1  implementation checks                      verification/check_implementation.py,  < 1 min
                                                verification/check_oe.py (extension checks E1-E6b)
  2  ARX/NARX runs 01-04 (PW, AE, 2 ablations)  run_reproduction.py                    about 30 min
  3  full protocol, paper-as-written (run 09)   run_reproduction.py, all 9 regressors  2-3 days
  4  full protocol, authors-equivalent (run 20) needs the authors-version environment  2-3 days
  5  comparison tables and all report figures   compare_*.py, make_figures*.py, residual_analysis.py
  6  optional extension, OE vs ARX (runs 21-24)  run_oe_extension.py, oe_multistart.py,     about 15 min
                                                export_oe_xcheck.py; then in MATLAB:
                                                simulation/matlab/oe_crosscheck.m (run 23)

Steps 2-4 recompute runs whose outputs are already included; completed (configuration, model,
lag) results are skipped, so to recompute from scratch, run them under a new --run-id (see each
run record in simulation/parameters/). Results depend on the worker count for some regressors
(KNN), so the n_jobs values below must be kept.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ["LinReg", "PolyReg", "KNN", "DecisionTree", "SVM", "ExtraTrees", "RandomForest", "GradientBoosting", "MLP"]
FULL = ["--lags", "2-20", "--n-iter", "100", "--cv-folds", "5", "--cv-repeats", "10"]

RUN_PW = "run-20261022-09-full-paper"
RUN_AE = "run-20261024-20-authorsenv-exact-full"


def sh(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)


def step1(py):
    sh([py, "-m", "verification.check_implementation"])
    sh([py, "-m", "verification.check_oe"])  # extension; needs the outputs of runs 09 and 21


def step2(py):
    for run_id, target, fs in (("run-20261022-01-arx-narx-paper", "correct", "correct"),
                               ("run-20261022-02-arx-narx-authorsequiv", "authors_csv", "delayed"),
                               ("run-20261022-03-arx-narx-ablation-target", "authors_csv", "correct"),
                               ("run-20261022-04-arx-narx-ablation-fs", "correct", "delayed")):
        sh([py, "-u", "run_reproduction.py", "--run-id", run_id, "--target", target, "--fs", fs,
            "--models", "LinReg", "PolyReg", *FULL])


def step3(py):
    for m in MODELS:   # one invocation per model, as in the run record
        sh([py, "-u", "run_reproduction.py", "--run-id", RUN_PW, "--target", "correct", "--fs", "correct",
            "--models", m, *FULL, "--n-jobs", "8"])


def step4(py_authors):
    for m in MODELS:
        sh([py_authors, "-u", "run_reproduction.py", "--run-id", RUN_AE, "--target", "authors_csv",
            "--fs", "delayed", "--inputs", "authors_csv", "--models", m, *FULL, "--n-jobs", "6"])


def step5(py):
    tables = HERE.parent / "results" / "tables"
    for run, tag in ((RUN_PW, "run09"), ("run-20261022-10-full-authorsequiv", "run10"), (RUN_AE, "run20")):
        sh([py, "compare_per_lag.py", run, "--out", str(tables / f"perlag_{tag}_vs_notebooks.csv")])
        sh([py, "compare_best_of_nine.py", run, "--out", str(tables / f"best_of_nine_{tag}.csv")])
    for script in ("make_figures.py", "residual_analysis.py", "make_figures_m3r2.py", "make_figures_m4.py",
                   "make_figures_ext.py", "make_figures_m5.py"):
        sh([py, script])


def step6(py):
    # Recomputes the extension runs in place (deterministic; seeds fixed in the scripts).
    sh([py, "-u", "run_oe_extension.py", "--run-id", "run-20261108-21-oe-pw"])
    sh([py, "-u", "oe_multistart.py"])
    sh([py, "export_oe_xcheck.py"])
    sh([py, "make_figures_ext.py"])
    print("MATLAB part of check E7: run simulation/matlab/oe_crosscheck.m (core MATLAB)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, choices=[1, 2, 3, 4, 5, 6], help="run one step (default: 1 and 5)")
    ap.add_argument("--authors-python", default=str(HERE / ".venv-authors" / "Scripts" / "python"),
                    help="interpreter of the authors-version environment (step 4)")
    args = ap.parse_args(argv)
    py = sys.executable
    steps = [args.step] if args.step else [1, 5]
    for s in steps:
        print(f"\n=== step {s} ===", flush=True)
        {1: step1, 2: step2, 3: step3, 5: step5, 6: step6}.get(s, lambda _: step4(args.authors_python))(py)


if __name__ == "__main__":
    main()
