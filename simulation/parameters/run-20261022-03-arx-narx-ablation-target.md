# Run record — run-20261022-03-arx-narx-ablation-target

Identical to **run-20261022-01-arx-narx-paper** except:

- Run ID: run-20261022-03-arx-narx-ablation-target; 2026-10-22 03:48:09 – 03:56:04
- Purpose: ablation, isolating the effect of the authors' target parsing (behaviour 1 of run 02) with the correct Section-3.6 free-run.
- Command: `... --models LinReg PolyReg --target authors_csv --fs correct`
- Results (lag; FS R² total): SISO ARX (2; 0.606), NARX (2; 0.606); SISO+u_k ARX (20; 0.820), NARX (20; 0.816); MISO ARX (11; 0.699), NARX (5; 0.759); MISO+u_k ARX (3; 0.790), NARX (10; 0.861).
- Interpretation: with the authors' target but a correct free-run, ARX/NARX R² rises by 0.07–0.21 over the published values. The delayed free-run is therefore the larger of the two effects for ARX/NARX.
