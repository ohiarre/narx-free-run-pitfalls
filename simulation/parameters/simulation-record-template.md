# Run record — run-YYYYMMDD-NN-<slug>

> Copy this file for each run. Fill every field. Do not edit a run record after
> its results have been used; make a new one instead.

## Identification and provenance
- Run ID:
- Date / time:
- Operator:
- Purpose (one line):
- Code file(s) and version (path + git commit hash):
- Implementation: Python | MATLAB
- Software versions:
  - Python: `python --version` =            ; key packages (name==version):
  - MATLAB: R2025b ; toolboxes used:
  - OS:
- Related run(s) / supersedes:

## True system (data-generating model)
- Description / source (if from literature, cite; if our own, point to theory file):
- Equations / transfer function / state-space matrices:
- Continuous or discrete; if discretized: method and sampling time Ts:
- Orders / delay:
- Static nonlinearity (if any):

## Input / experiment design
- Input signal type (PRBS / multisine / chirp / filtered white / step / other):
- Parameters (amplitude, band / clock period, length, crest factor, etc.):
- Persistence-of-excitation order:
- Open loop or closed loop; if closed: controller and reference:
- Pre-filter (if any):

## Noise / stochastic setup
- Measurement-noise model (variance, spectrum / colouring filter):
- Process-noise model (if any):
- SNR (definition + value):
- RNG: generator + seed:
- Number of Monte Carlo realizations:

## Data
- Total samples; Ts; total duration:
- Train / validation split (indices or fractions):
- Raw data file(s) written to `simulation/data/` (filename + hash):
- Any preprocessing (detrend, decimate, scale) — exact operations:

## Estimator(s)
- Method (ARX / ARMAX / OE / BJ / state-space PEM / N4SID / MOESP / CVA / IV / RLS / other):
- Model structure and orders tried (na, nb, nc, nd, nf, nk / state dimension):
- Criterion / cost function; weighting:
- Regularization (type + value):
- Initialization (method / initial parameter values):
- Search algorithm and options (tolerances, max iterations, line search):
- Order-selection rule (AIC / AICc / BIC / MDL / cross-validation / SV drop):

## Results
- Output files in `simulation/results/` (filenames + hashes):
- Figures in `simulation/figures/` (filenames):
- Parameter estimates (with uncertainty if computed):
- Fit metrics: simulation fit %, prediction fit %, RMSE, FPE, final loss:
- Residual tests: whiteness (test + p-value), cross-correlation with input:
- Convergence status; any warnings:

## Verification / cross-check
- Cross-check performed (second implementation / second method / analytical case / toolbox routine):
- Quantitative agreement (max abs diff, relative diff) and tolerance used:
- Outcome: pass | fail | partial — notes:

## Interpretation and caveats
- What this run supports (state it as a bounded, quantified claim):
- Known limitations / threats to validity:
- Deviations from any pre-registered plan and why:
