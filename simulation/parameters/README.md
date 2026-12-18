# simulation/parameters/

One **run record** per simulation run. This is how a reported number stays
traceable and reproducible.

- Copy `simulation-record-template.md` to `run-YYYYMMDD-NN-<short-slug>.md`.
- Fill in every field. "Same as run X" is acceptable only with an explicit
  cross-reference.
- A run record is append-only after its results are used anywhere. Changing a
  setting means a **new** run record with a new ID and a stated reason — never
  an edit to an existing one.
- The manuscript cites results by run ID.

## Naming

`run-<date>-<counter>-<slug>.md`, e.g. `run-20260910-01-arx-order-sweep.md`.
