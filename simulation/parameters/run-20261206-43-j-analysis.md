# Run record — run-20261206-43-j-analysis

## Identification and provenance
- Run ID: run-20261206-43-j-analysis
- Date / time: 2026-12-06 evening, after runs 39-41; summary re-written after the summarise fix below.
- Operator: Abdulmuizz Abdulmalik
- Purpose: the pre-registered phase-J analysis (as runs 34 and 37) on the inputs with the divergence correction
  and the 718-day 15/9-F-1 C re-runs. Both manuscripts report this run from 2026-12-06 on; run 37 is superseded.
- Code: `analyse_journal.py` (ordered overlays, commit bc229d6), `summarise_journal.py` (fixed, see below).
- Command: `.venv\Scripts\python analyse_journal.py --out-id run-20261206-43-j-analysis --j1-overlay
  run-20261206-35-j1-divfix run-20261206-39-j1-f1c718 --j2-overlay run-20261206-40-j2-f1c718 --j3-overlay
  run-20261206-36-j3-divfix run-20261206-41-j3-f1c718`, then
  `.venv\Scripts\python summarise_journal.py --analysis run-20261206-43-j-analysis`.

## Inputs (`manifest.json`)
- Run 30 with 75 cells of run 35 then 1080 of run 39; run 31 with 12 of run 40; run 32 with 3 of run 36 then 132
  of run 41.

## Results
- `comparisons.csv` SHA-256 7455656d…742f; `derived/summary.csv` de5007b7…c6bd.
- Changes against run 37 (per configuration SISO / SISO+u_k / MISO / MISO+u_k): C1 9, 5, 9, 7 of 12 (was 9, 5, 8,
  7), total 30/48 (29); C2 S-val > S-train 35/48 (34); median optimism 0.226 (0.236); C3 21 higher of 48 (20);
  C4 MLP 9, 4, 9, 1 (8, 4, 8, 1); C4 POLY 6/8, 1/8, 6/7, 1/9 (6/8, 1/8, 6/8, 2/9); C5 14/45 (15/45); C7 4, 4, 5, 7
  (5, 4, 6, 7); C8 counts unchanged (35/48, 25/33), medians changed. Per-well median best of nine on F1C 0.812
  (0.824); other wells unchanged.
- Review checks on this run: `simulation/python/verification/check_review_20261206_run43.txt` (diverged-as-loss:
  C1 30, C2 35, optimism 0.226, unchanged; C8 per well 12, 10, 9, 4 of 12 for LinReg, unchanged).

## Fix found while checking (2026-12-06)
- `summarise_journal.py` read the all-fit OE-r diagnostics (saturated kappa, rho > 0.99, rho > 0.995, iteration
  limit) from the run-31 cells directly and ignored the J2 overlay. Fixed to load run 31 with the overlays listed in
  the analysis manifest (`analyse_journal.load`). Run 37 summary unchanged (no J2 overlay); run 43 now 3358, 3753,
  746, 2116 (before the fix 3359, 3752, 748, 2118 = run-31 values). `j2_boundary.csv` (3753) was correct throughout.

## Figures
- `simulation/figures/js_fig_*` and `j_fig_*` from this run (`make_figures_journal.py --prefix js_fig|j_fig`,
  `make_figures_standalone.py --illustration run-20261206-44-d2-illustration --records-overlay
  run-20261206-39-j1-f1c718`); printouts in `simulation/results/logs/figs-43-*.log`.

## Additions 2026-12-13 (final review; nothing re-run)
- Software: Python 3.14.7, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2 — the
  project venv `simulation/python/.venv` with the pins of `requirements.txt` (installed 2026-10-22, unchanged
  since; versions read from the venv on 2026-12-13 and from the Python string in `manifest.json`). They were not
  written into the manifest at run time.
- tMLP barrier: the run 32 record reports one MLP-SIM fit at the barrier (F1C_f3_siso_MLP_s6, lag 8, H 16); that
  cell belongs to the 717-day 15/9-F-1 C record replaced by run 41, so with the overlays none of the 5760 tMLP fits
  hits the barrier (re-counted from the raw cells by the final-review simulation check; also NUMBERS.md).
- Per-seed optimism (`j1_per_seed.csv`): 480 seed-splits, 471 with a finite optimism (9 undefined: F11 fold 1
  SISO, S-val choice diverged); above 0.1 in 273 of 471 (58.0 %; 0.569 if the 9 count as not above); maximum
  23.432; the 17.966 quoted earlier is the largest split-configuration mean over seeds.
