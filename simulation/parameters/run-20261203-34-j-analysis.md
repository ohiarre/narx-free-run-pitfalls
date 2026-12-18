# Run record — run-20261203-34-j-analysis

> **Run complete (2026-12-06 03:20).** Output tables, hashes and the determinism check below;
> interpretation belongs to the manuscript and is not written here.

## Identification and provenance
- Run ID: run-20261203-34-j-analysis
- Date / time: 2026-12-06 03:20 (after runs 30, 31 and 32 were complete and their records filled).
- Operator: Abdulmuizz Abdulmalik
- Purpose: apply the pre-registered selection rules and comparisons C1–C8 of the journal plan to the
  cells of runs 30, 31 and 32, and produce the tables behind the manuscript and figures.
- Design: `reports/2026-12-03-journal-experiment-plan.md`, sections on selection and comparisons (commit 70541a8).
- Code: `simulation/python/analyse_journal.py`, last changed in 9406647, run at b126bc6 (`-dirty`: only
  the untracked `show_live.py` and regenerated phase 3–phase 5 figure PDFs, none imported).
  Figures: `make_figures_journal.py --analysis run-20261203-34-j-analysis` at 15c7e53 (layout-only fix
  of 0fdf90e: constrained layout, legend below the panels; data and markers unchanged).
- Command: `.venv\Scripts\python analyse_journal.py --out-id run-20261203-34-j-analysis`
- Implementation: Python. Deterministic (no RNG).
- Software: Python 3.14.7; numpy 2.5.4, pandas 3.0.6, matplotlib 3.11.2 (project venv).

## Inputs
- run-20261203-30-j1-regressors (4320 cells, 25 920 rows), run-20261203-31-j2-oe (48 cells, 6313 rows),
  run-20261203-32-j3-simnet (528 cells, 12 672 rows), as in `manifest.json` of the output. Table hashes
  are in the three run records (computed on the same files on 2026-12-05/06; no cell changed after).

## Method
- Selection rules (per well, fold, configuration, model, seed):
  - S-val (primary): the lag (and hyperparameters) with the highest validation free-run R².
  - S-train: the same, by training R².
  - S-test: the oracle, by test R². Used only to measure optimism.
  - A diverged fit ranks last.
- Best of nine per seed, under each rule, with the optimism of S-test and S-train against S-val.
- J2: for OE-r, the restart with the lowest training cost; the spread over restarts; boundary diagnostics.
- J3: OSA against SIM for each family.
- J4: D2 against the correct free run for LinReg and PolyReg.
- Comparisons C1–C5, C7, C8: win counts and median differences over the 12 well-fold splits. No significance tests.

## Results
- Output: `simulation/results/run-20261203-34-j-analysis/` (git-ignored), log
  `simulation/results/logs/run-20261203-34-j-analysis.log` (printed comparison table). SHA-256:
  - comparisons.csv `f881bcda3bfbd1a947a2c60d21b3bece0071fa2e36934ca72d16a0e656bacfd3`
  - j1_per_seed.csv `53becd9463b6178cc00ad87535b5cf240f0c819fc744c5486d1bd36798b7c171`
  - j1_best_of_nine.csv `6427eb4a9ba8446bc3f07b15738e5ea93d912b4bc5eb96e60f65aa16ec31b9e7`
  - j1_seed_stats.csv `4426171db10874118039d66f77947e3edc406b4b5c8cfb95d08eb3a68f9a582a`
  - j1_split_summary.csv `eafb06ed631202361cecba8ecaa786df01224577cf63931ef63e0b6bac1d58ad`
  - j1_winner_counts.csv `effe2d839d756a24e8f1c22f9cc5847d4f5e4c4de84a5c696bba152c52d43a0d`
  - j1_selected_lag_{val,train,test}.csv `1c91815e…f38701`, `455467c1…a6b6ad6`, `67d08f50…e0329`
  - j2_selected.csv `62be46cea685f2a09d12cb67a911691cf178ea8225b7e79992899fce8b095e53`
  - j2_spread_all_lags.csv `8f438daa68cf9ff4bc0cca1521fab40578d488fddfbe09656b71dc73b20acaa8`
  - j2_boundary.csv `00b36ef11d07c610bcf091ba93982b314ea89cbe01672fa0d71c6591d0537000`
  - j3_selected.csv `13a73ad8b11b5e87cfa7f7f0c8b115687739a4fce1e1378bad4bbd27c589807e`
  - j3_seed_stats.csv `14d6615294d7c37b29b15531cbf359cd51e7ed2714e107e42933ae0da2be1994`
  - j3_divergence.csv `cfbb4561eae260d390f5fa72b44c30aad86ea4b19946cfe9f3e119368d176619`
  - j4_d2.csv `068cd6d29ef7eb96d168c7c6667bad8b286b07414da99267c09da55fb0d39fee`
  - c5_per_seed.csv `7253cb04a2e5e4991b9e3355d6af9ff28e1796c8b0142a9f662484b3ff6480a2`
- Figures: `simulation/figures/j_fig_selection`, `j_fig_criterion`, `j_fig_d2` (.pdf/.png). Hollow
  markers = R² below −1, drawn at −1 (captions must say so).
- Determinism: the analysis was run a second time as `run-20261206-34v-analysis-repeat`; all 17
  tables are byte-identical.

## Interpretation and caveats
- Facts for the reader of the tables, not interpretations:
  - A comparison counts only splits where both sides have a finite test R²; C4 POLY (8–9 of 12)
    and C5 (11–12 of 12) therefore have fewer than 12 splits, and C8 PolyReg 5–10.
  - Free-run R² is unbounded below; several selected models have test R² far below −1 (e.g. the
    C2 optimism maximum is 8.8–18.0 R² units). Medians and win counts are therefore the summary;
    means of R² are not used.
  - MLP results (J1 MLP, J3 MLP-OSA/SIM) are at the iteration limits of the plan; most fits did not
    converge (run records 30 and 32). The 37 % non-converged OE-r restarts (run 31) concern C7.
- No analysis outside the plan has been run. Any later one is labelled post hoc here and in the manuscript.

## Addendum 2026-12-06: descriptive summaries for the manuscript (not in the plan)
- `simulation/python/summarise_journal.py --analysis run-20261203-34-j-analysis` writes
  `derived/summary.csv` (SHA-256 `413159dc08bda842dff9b18a0aecc2f73ec713bd7a146ab07e8964967e2b4d76`):
  counts, medians and shares of columns of the tables above (per-well medians, winner counts, seed
  ranges per regressor, OE-r restart agreement and boundary counts, MLP iteration-limit counts, C8
  missing counts), plus three counts read directly from the run-31 cells (saturated κ, ρ > 0.99,
  ρ > 0.995). Nothing is re-selected, re-fitted or compared beyond C1–C8; these are descriptive and
  were added after the analysis had run. The manuscript cites them through `paper/journal/NUMBERS.md`.
- Figure label change (2026-12-06): Fig. `j_fig_selection` panel (a) says "LinReg" instead of "ARX"
  (it is the case study's LinReg regressor, whose search space includes a non-negativity option; the
  unconstrained least-squares ARX is in run 31). Data unchanged.
- Finding while writing (recorded in run 31's record as a correction): 3359 of 5760 OE-r fits end
  with a saturated reflection coefficient and 3752 with ρ > 0.99; the first version of run 31's
  record gave 748 for "on the bound", which is the count of ρ > 0.995.
