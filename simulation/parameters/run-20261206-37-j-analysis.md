# Run record — run-20261206-37-j-analysis

## Identification and provenance
- Run ID: run-20261206-37-j-analysis
- Date / time: 2026-12-06 (about 1.5 min); log `simulation/results/logs/run-37-analysis.log`.
- Operator: Abdulmuizz Abdulmalik
- Purpose: the pre-registered phase-J analysis (as run 34) on the inputs corrected for the divergence rule:
  run 30 with the 75 cells of run 35 in place, run 31 unchanged, run 32 with the 3 cells of run 36 in place.
  This is the analysis the standalone manuscript (`paper/journal-standalone/`) reports.
- Code: `analyse_journal.py` (overlay option, byte-identical to run 34 without overlays), `summarise_journal.py`;
  commit 58e65c6 (working tree dirty only in figure files and an untracked helper, not in the analysis code).
- Command: `.venv\Scripts\python analyse_journal.py --out-id run-20261206-37-j-analysis
  --j1-overlay run-20261206-35-j1-divfix --j3-overlay run-20261206-36-j3-divfix`, then
  `.venv\Scripts\python summarise_journal.py --analysis run-20261206-37-j-analysis`.
- Implementation: Python 3.14.7, packages as in `simulation/python/requirements.txt`.

## Inputs (from `manifest.json`)
- run 30: 4320 cells (75 overlaid from run 35); run 31: 48 cells; run 32: 528 cells (3 overlaid from run 36).

## Results
- `comparisons.csv` (C1 to C8) is byte-identical to run 34 (SHA-256 f881bcda…acfd3), and so is
  `derived/summary.csv` (SHA-256 413159dc…4d76). Every pre-registered comparison is therefore unchanged by the fix.
- Tables that change, all only in rows whose free run is now marked diverged:
  - `j1_selected_lag_{val,train,test}.csv`: finite R² of −1.9e12 to −4.0e20 become NaN with the diverged flag set.
    Under S-val, one split-model (F15D fold 2 SISO+u_k PolyReg, 10 seeds) changes its selected lag from 8 to 2;
    its test score is diverged at both lags, so no test value changes.
  - `j3_divergence.csv`: three counts rise by one (validation 46→47 and 63→64, test 67→68), the three flips of run 36.
  - `j4_d2.csv`: the same lag change and 5 D2 test scores now marked diverged; the C8 medians and counts are unchanged
    because the analysis takes seed means over finite seeds only (pandas `mean` skips NaN), so the
    now-diverged seeds drop out of a mean rather than enter as losses. Correction 2026-12-06 (methods
    review): an earlier version of this record said they were treated as losses. Counting them as losses
    (R² = −inf) leaves C1 at 29/48, C2 at 34/48 and the median optimism at 0.236.
  - Remaining column differences are timing columns (`fit_seconds`, `cell_seconds_so_far`) and the NaN dtype of
    all-empty flag columns.
- The figures of the standalone manuscript (`simulation/figures/js_fig_*`) are generated from this run.

## Verification / cross-check
- Byte-identity of the overlay code path with run 34 when no overlay is given: log `run-20261206-34v2-overlay-noop.log`.
- Run 38 re-fits one model from scratch and reproduces its stored scores in this run exactly.

## Interpretation and caveats
- The case-study draft (`paper/journal/`) cites run 34. Its comparison numbers equal those of run 37; only
  statements about individual diverged runs (counts in `j3_divergence.csv`) differ.
- Superseded 2026-12-06 by run 43 (adds the 718-day 15/9-F-1 C re-runs 39-41); both manuscripts now cite run 43.
