# Reproduction package — Paulo, Pereira & Ayala (2024)

Author: Abdulmuizz Abdulmalik.

Reproduces the SISO / SISO+u_k / MISO / MISO+u_k free-run R² results (paper
Fig. 3) and the MISO+u_k free-run trajectory (Fig. 7) of

> P. H. C. Paulo, F. C. Pereira, H. V. H. Ayala, "System Identification
> Techniques for Soft Sensors and Multiphase Flow Metering,"
> *IFAC-PapersOnLine* 58(15):538–543, 2024. doi:10.1016/j.ifacol.2024.08.585

## 1. Environment

| Item | Version used |
|---|---|
| OS | Windows 11 Pro 24H2 (any OS with CPython ≥ 3.11 should work; only 3.14.7 tested) |
| Python | CPython 3.14.7 |
| Packages (direct, pinned) | numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, openpyxl 3.1.5 (`requirements.txt`; full freeze in `requirements.lock.txt`) |
| MATLAB / toolboxes | R2025b, core MATLAB only, for the ARX cross-check (run 08, `simulation/matlab/arx_crosscheck.m`); not needed to reproduce any result |

```powershell
cd simulation\python
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Optional **authors-version environment** (diagnostic; package versions of the authors'
`environment.yml`: Python 3.11.3, scikit-learn 1.2.2, numpy 1.24.2, scipy 1.10.1,
pandas 2.0.0, joblib 1.2.0):

```powershell
py install --target=.py311 3.11.3-64
.\.py311\python -m venv .venv-authors
.\.venv-authors\Scripts\python -m pip install --only-binary=:all: -r requirements-authors.txt
```

The same code runs in both environments; `check_implementation` passes in both.

## 2. Data

Equinor Volve open dataset, file `Volve production data.xlsx` (sheet
`Daily Production Data`, SHA-256
`514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae`).
The data are released by Equinor under its own Volve data licence. To stay on
the safe side of that licence, this package does not redistribute the file. Equinor's page
https://www.equinor.com/energy/volve-data-sharing ("Volve field data set", Equinor Open Data
Licence; checked 2026-10-27) links to the current download route (Databricks Marketplace,
provider Equinor ASA). Obtain the production-data workbook there and place it at

```
simulation/data/Volve production data.xlsx
```

(the code resolves the path relative to the repository root:
`sidrepro/data.py:DEFAULT_XLSX`).

## 3. Run order

**Figures only (about 30 s):** `python make_all_figures.py` regenerates every Python figure of the
reports from the included run outputs (needs the data file; works from any folder, e.g. with the
editor's Run button once `.venv` is the selected interpreter). It stops with an explanation if
started with an interpreter that lacks the packages. The MATLAB figures come from
`simulation/matlab/plot_arx_crosscheck.m` (press Run in MATLAB; see `simulation/matlab/README.md`).

All commands from `simulation/python` (PowerShell, `.venv\Scripts\python`):

| Step | Command | Time (12 threads) | Produces |
|---|---|---|---|
| 1. Checks | `python -m verification.check_implementation` | < 1 min | PASS/FAIL list (33 checks; 7 more, against the authors' CSV, run only when its path is passed as argument) |
| 2. ARX/NARX, paper-as-written | `python run_reproduction.py --run-id run-20261022-01-arx-narx-paper --models LinReg PolyReg` | ≈ 8 min | `simulation/results/run-20261022-01-.../` |
| 3. ARX/NARX, authors-equivalent | `python run_reproduction.py --run-id run-20261022-02-arx-narx-authorsequiv --models LinReg PolyReg --target authors_csv --fs delayed` | ≈ 8 min | `.../run-20261022-02-.../` |
| 4. Ablations | same with `--target authors_csv --fs correct` (run 03) and `--target correct --fs delayed` (run 04) | 2 × 8 min | |
| 5. Nonlinear best regressors | see the commands in `simulation/parameters/run-20261022-05-*.md` and `-06-*.md` | hours | |
| 6. Figures and tables of the preliminary runs 01–07 (Fig. 1 of the report) | `python make_figures.py` | < 1 min | `simulation/figures/m3_fig*.{png,pdf}`, `simulation/results/tables/*.csv` |
| 7. Full protocol, paper-as-written (run 09) | `python run_reproduction.py --run-id run-20261022-09-full-paper --n-jobs 8` (all nine regressors, lags 2–20, CV 5×10 are the defaults) | ≈ 2–3 days | `.../run-20261022-09-full-paper/` |
| 8. Full protocol, authors-equivalent (run 20) | `bash run_exact_protocol.sh` (runs, in `.venv-authors`, `run_reproduction.py --run-id run-20261024-20-authorsenv-exact-full --target authors_csv --fs delayed --inputs authors_csv --n-jobs 6` per model) | ≈ 2–3 days | `.../run-20261024-20-authorsenv-exact-full/` |
| 9. Comparison with the authors' notebooks | `python compare_per_lag.py <run-id>`, `python compare_best_of_nine.py <run-id>` | < 1 min | per-lag and best-of-nine tables (`--out` to save) |
| 10. Figures and tables of the report (runs 20 and 09) | `python make_figures_m3r2.py` | < 1 min | `simulation/figures/m3r2_fig*.{png,pdf}`, `simulation/results/tables/m3r2_all_regressors_comparison.csv` |
| 11. Optional extension: OE vs ARX (runs 21–24) | `python reproduce.py --step 6` (runs `run_oe_extension.py`, `oe_multistart.py`, `export_oe_xcheck.py`, `make_figures_ext.py`); checks: `python -m verification.check_oe` (run 22); MATLAB: `simulation/matlab/oe_crosscheck.m` (run 23) | ≈ 15 min | `.../run-20261108-2{1,2,3,4}-.../`, `simulation/figures/ext_fig_oe_test_r2.{png,pdf}`, `simulation/results/tables/ext_oe_comparison.csv` |

The **main result** of the report is run 20: all 36
(configuration, regressor) results within 0.005 of the authors' notebook values and the
same best regressor in all four configurations (step 8, compared in steps 9–10). The
exact ARX/NARX reproduction also follows from step 3 alone.
Interrupted runs can be resumed by repeating the command (completed
(model, lag) pairs are skipped). Results depend on `--n-jobs` for some regressors
(KNN; run 15), so use the values given here.

## 4. Code map

| File | Content | Paper reference |
|---|---|---|
| `sidrepro/data.py` | loading, oil+water target, 28-day static-period cut, 70/30 chronological split, [0,1] scaling fit on train | Sec. 2, 3.2; Tables 1–2; Fig. 2 |
| `sidrepro/narx.py` | lag matrix, OSA prediction, free-run simulation | Eqs. 1–3, Sec. 3.6 |
| `sidrepro/regressors.py` | the nine regressors and their search spaces | Table 3, Sec. 3.4 |
| `sidrepro/metrics.py` | R² and RMSE | Eq. 4 |
| `run_reproduction.py` | lag × regressor × RandomizedSearchCV loop, lag selection by train free-run R² | Fig. 2, Sec. 3.7 |
| `make_figures.py` | data-overview figure, and figures and tables of the preliminary runs 01–07 | Fig. 3, Fig. 7 |
| `make_figures_m3r2.py` | figures and the all-regressor comparison table of the report (runs 20 and 09) | Fig. 3, Fig. 7 |
| `verification/check_implementation.py` | implementation checks | — |
| `export_arx_xcheck.py` | refit + CSV export of the selected ARX models of runs 01/02 for the MATLAB cross-check (run 08) | — |
| `mlp_seed_sensitivity.py` | refit of run 05's MISO+u_k MLP (lag 12, fixed hyperparameters) over many `random_state` values (run 11) | — |
| `compare_static_period.py` | 14- vs 28-day static-period table (runs 12–14 vs 01/02/05) → `results/tables/static_period_sensitivity.csv` | — |
| `parse_authors_notebooks.py` | extract the per-lag R² printouts of the authors' four notebooks → `simulation/parameters/authors_notebook_per_lag.csv` (684 rows) | — |
| `compare_per_lag.py` | per-lag comparison of a run with that table (exact-match counts, selected lags) | — |
| `compare_best_of_nine.py` | a run's selected (regressor, lag) per configuration against the authors' `NB-*` rows, and the best of nine against the Fig. 3 bars | Fig. 3 |
| `run_queue_20261024.sh` | one-off queue (2026-10-24): run 20 first, then run 10 GradientBoosting and the run 09/10 MLP stage | — |
| `run_exact_protocol.sh` | driver for run 20: full authors-equivalent protocol with `--inputs authors_csv --n-jobs 6` in `.venv-authors`, resumable (plan: `reports/2026-10-23_run20_plan.md`) | — |
| `strip_model_rows.py` | remove one model's rows from a run (originals preserved) so a resume recomputes them; dry run by default | — |

Three command-line switches emulate behaviours of the authors' public code. They are
**diagnostics, not the method**: `--target authors_csv` (thousands-separator
parsing of the liquid volumes), `--inputs authors_csv` (input columns rounded
half up to the 3 or 5 decimals printed in the authors' CSV; added 2026-10-23) and
`--fs delayed` (free-run evaluated at the previous step's regressor). Defaults
(`correct`) follow the paper as written.

## 5. Attribution

All code in this package was written for this project; no code was copied
from the authors. The following **configuration details** were read from the
authors' public repository https://github.com/prj-phcp/sklearn-sid (branch
`master`, read 2026-10-22) because the paper does not state them. They are
marked at their point of use:

- the 28-day static period (`iloc[28:]`), and the wellhead-temperature column `AVG_WHT_P`;
- the hyperparameter search spaces of all nine regressors, the seeds (85 for
  estimators/search, 71 for CV), and `RepeatedKFold(5 splits, 10 repeats)` as
  the reading of "five folds and ten iterations";
- the reference values in `simulation/parameters/published_reference_values.csv`
  (tags `NB-*`), copied from saved notebook outputs, and the per-lag printouts in
  `simulation/parameters/authors_notebook_per_lag.csv` (`parse_authors_notebooks.py`);
- `RandomizedSearchCV(n_jobs=6)` and the package versions of `environment.yml`
  (used for run 20 and the authors-version environment), and the input rounding of
  their CSV (`--inputs authors_csv`).

The two emulated behaviours were identified by reading that repository's
`sklearn_sid/regressors/sklearn.py` and `Volve-Dataset/data/Volve_production_data.csv`,
and were implemented independently.

Third-party libraries: NumPy, SciPy, pandas, scikit-learn, Matplotlib, openpyxl
(BSD/MIT-type licences).
