# simulation/data/

Raw generated datasets (input–output records, noise realizations).

- **Git-ignored** except this README. Commit a dataset only deliberately, with
  provenance (the run ID that produced it and the code commit).
- Files are **never overwritten in place**. A regenerated dataset gets a new
  name and a new run record.
- Every file must be traceable to a run record in `../parameters/`. Record the
  file hash there.
- Suggested format: `.npz` / `.mat` / `.csv` with a sidecar metadata file or an
  embedded header describing columns, units, Ts, and the run ID.
