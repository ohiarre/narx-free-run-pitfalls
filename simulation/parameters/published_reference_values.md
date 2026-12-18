# Published reference values (provenance of `published_reference_values.csv`)

All values are *published or author-released* numbers, not our results.

| `source` tag | Where the number comes from | How it was obtained |
|---|---|---|
| `FIG3` | Paulo, Pereira & Ayala (2024), IFAC-PapersOnLine 58(15):538–543, **Figure 3** (p. 541) | Page 4 of the PDF rendered at 300 dpi with `pdftoppm` (MiKTeX); bar right edges and marker centres located by pixel analysis; x axis calibrated on the 0.40 and 0.80 ticks (1832 px per unit R²). Reading uncertainty ≈ ±0.003 R². Done 2026-10-22. |
| `NB-SISO` | `Volve-Dataset/IntegratedSISO.EXPORT.W1.ipynb`, saved output of the `pd.DataFrame(results)` cell | Authors' repository github.com/prj-phcp/sklearn-sid (branch `master`), read 2026-10-22. Columns `R2 TRAIN FS` / `R2 TEST FS`; in that code the "TEST" set is the whole record (`X1_te = X1[:, :]`), i.e. the paper's "total dataset". |
| `NB-SISO-Static` | `Volve-Dataset/IntegratedSISO-Static.EXPORT.W1.ipynb`, same cell | as above (`add_static=True` = current-time input u_k) |
| `NB-MISO` | `Volve-Dataset/IntegratedMISO.EXPORT.W1.ipynb`, same cell | as above |
| `NB-MISO-Static` | `Volve-Dataset/IntegratedMISO-Static.EXPORT.W1.ipynb`, same cell | as above |

Cross-check between the two sources: every `FIG3` reading agrees with the
corresponding notebook value to within 0.001 R² (e.g. MISO+u_k bar 0.789 vs MLP
0.788762; MISO bar 0.756 vs GradientBoosting 0.756572; SISO ARX marker 0.396
vs 0.396050). The Figure 3 bars are therefore the per-configuration **maximum
total-dataset free-run R²** over the nine regressors, except SISO, where the
figure shows RandomForest (0.642703) although the notebook's MLP value is
0.643090 (difference 0.0004).

## Per-lag values: `authors_notebook_per_lag.csv` (added 2026-10-23)

Also author-released numbers, not our results. The same four notebooks print, inside
the lag loop, OSA and FS R² on the training block and on the whole record for **every**
lag 2–20 of every regressor ("Trying order" stream output). `parse_authors_notebooks.py`
extracts them: 36 regressor/configuration pairs × 19 lags = 684 rows, columns
`osa_train, osa_total, fs_train, fs_total` (full printed precision) and the notebook
cell index. Nothing in the notebooks was executed.

- Downloaded 2026-10-23 from `raw.githubusercontent.com/prj-phcp/sklearn-sid/master/Volve-Dataset/`. SHA-256:
  `IntegratedSISO.EXPORT.W1.ipynb` fb3694d0…f536af4, `IntegratedSISO-Static.EXPORT.W1.ipynb` 08dda96a…fcdb2,
  `IntegratedMISO.EXPORT.W1.ipynb` 82b671ad…a56a93, `IntegratedMISO-Static.EXPORT.W1.ipynb` 1f541f10…7feba1.
- Consistency: the arg-max of `fs_train` per pair (the notebooks' rule `|R² − 1| < |best − 1|`, first lag on ties) equals the `NB-*` rows of `published_reference_values.csv` for 36/36 pairs, in lag and in `fs_total`.
- Details read from the same notebooks and used for the comparison: `RandomizedSearchCV(..., n_jobs=6)`; data loaded from `data/volve_compiled.pkl`, which `Tratamento01.ipynb` builds from `data/Volve_production_data.csv` read with `sep=';', decimal=','` (CSV SHA-256 465be00a…3bfab904). That CSV prints the inputs rounded to 5 (choke) or 3 decimals; see `sidrepro/data.py:authors_csv_input`.
- Compare a run with `compare_per_lag.py <run_id>`.

**Correction of phase 2.** The phase 2 protocol (§2) read the Figure 3 targets as
SISO ≈ 0.40, MISO ≈ 0.67, SISO+u_k ≈ 0.68, MISO+u_k ≈ 0.78. Three of these were
the ARX/NARX *markers*, not the bars. The correct bar values are 0.643, 0.756,
0.762 and 0.789.
