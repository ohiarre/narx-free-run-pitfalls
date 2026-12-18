# Run record — run-20261022-04-arx-narx-ablation-fs

Identical to **run-20261022-01-arx-narx-paper** except:

- Run ID: run-20261022-04-arx-narx-ablation-fs; 2026-10-22 03:56:10 – 04:03:51
- Purpose: ablation, isolating the effect of the delayed free-run (behaviour 2 of run 02) on the correct oil+water target.
- Command: `... --models LinReg PolyReg --target correct --fs delayed`
- Results (lag; FS R² total): SISO ARX diverges at every lag (best train FS R² −9.9·10⁴, reported as non-informative); SISO NARX (4; 0.077); SISO+u_k ARX (18; 0.690), NARX (4; 0.610); MISO ARX (7; 0.507), NARX (4; 0.583); MISO+u_k ARX (12; 0.751), NARX (10; 0.775).
- Interpretation: on the correct target the delayed recursion still lowers free-run R² by 0.13–0.24 against run 01 (7 finite cases), and for SISO ARX it makes the simulation unstable. Neither behaviour alone reproduces the published values (compare runs 02 and 03).
