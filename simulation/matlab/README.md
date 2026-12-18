# simulation/matlab/

MATLAB cross-check scripts (since 2026-10-22).

| Script | Purpose | Toolboxes | Run record |
|---|---|---|---|
| `arx_crosscheck.m` | independent re-estimation of the selected ARX models of runs 01 and 02 (QR/SVD or NNLS/KKT, OSA and both FS variants), compared with the Python export of `simulation/python/export_arx_xcheck.py` | core MATLAB (System Identification route attempted, unavailable) | `run-20261022-08-arx-matlab-xcheck` |

| `plot_arx_crosscheck.m` | runs `arx_crosscheck` on both source runs and plots data, MATLAB and Python free runs (`matlab_xcheck_freerun`) and their absolute difference (`matlab_xcheck_difference`), saved to `simulation/figures/` as PNG and PDF | core MATLAB | `run-20261022-08-arx-matlab-xcheck` (plots added 2026-11-03) |

**Quick use (MATLAB window):** open `plot_arx_crosscheck.m` and press **Run** (if MATLAB asks, choose
"Change Folder" or "Add to Path"). It needs only the exported CSV files of run 08, which are in
`simulation/results/run-20261022-08-arx-matlab-xcheck/` (also in the reproducibility package): no data
file, no Python. Opening `arx_crosscheck.m` and pressing Run checks both runs without plotting. Both
work from any current folder; the paths are resolved relative to the script.

Command-line equivalents, from this folder (after running the Python export):

```
matlab -batch "plot_arx_crosscheck"
matlab -batch "arx_crosscheck"
matlab -batch "arx_crosscheck('../results/run-20261022-08-arx-matlab-xcheck/run-20261022-01-arx-narx-paper')"
matlab -batch "arx_crosscheck('../results/run-20261022-08-arx-matlab-xcheck/run-20261022-02-arx-narx-authorsequiv')"
```

## Detected (2026-09-09), corrected 2026-10-22

- MATLAB **R2025b** Update 2 (25.2.0.3055257) at `C:\Program Files\MATLAB\R2025b`.
- `ver` lists System Identification (`ident` 25.2), Control System
  (`control`), Global Optimization (`globaloptim`), and the licence test passes
  for ident, control and stats.
- **But they do not run (checked 2026-10-22):**
  - `iddata`, `arx`, `arxOptions` (ident) and `tf` (control) fail with
    "The specified superclass 'ltioptions.Generic' / 'ltipack.LabeledIOModel' /
    'numlti' contains a parse error, cannot be found on MATLAB's search path…".
    The shared engine under `toolbox/shared/controllib` is incomplete (no
    `+ltioptions` package; `+ltipack` has no `LabeledIOModel`).
  - `toolbox/stats` holds only a `pipeline` folder; `regress` and `fitlm` are
    undefined.
  - Only **core MATLAB** is usable for project scripts. The installation has
    not been modified (see the environment notes). Repairing it (a MathWorks installer
    action) is the author's decision.
- **Not detected:** Signal Processing, Optimization, Symbolic Math toolboxes.

## Rules

- Validated version is R2025b; state it in every run record.
- List the toolboxes each script uses at the top of the file.
- Set `rng(seed)` (and record the generator) for every stochastic run; record
  the seed.
- No `.prj` project file or `startup.m` yet — deliberate. Add one only with a
  recorded reason.
- When a result is also computed in Python, compare on a shared dataset and
  record the difference on parameters and on validation fit.
