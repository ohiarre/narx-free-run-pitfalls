# theory/

Analytical work: model definitions, derivations, and their independent checks.

| Directory | Contents |
|---|---|
| `mathematical-models/` | Precise definitions of true systems, model structures (ARX / ARMAX / OE / BJ / state-space / subspace data equation), predictor forms, assumptions, dimensions, and standing notation. The shared reference for the rest of the project. |
| `derivations/` | One file per result. State assumptions, show the steps, state the conclusion and the conditions under which it holds. Typical topics: LS bias under coloured noise, PEM consistency and asymptotic variance, the frequency-domain bias expression, IV estimator properties, subspace projection identities, Cramér–Rao bounds, information-criterion penalties. |
| `verification/` | One independent check per derivation. Name the derivation checked and the method: re-derivation by another route, symbolic check, dimensional / limiting-case check, or numerical spot-check. |

## Rules

- Every non-trivial derivation gets a verification note. A derivation without
  one is provisional.
- Distinguish an analytical result, an asymptotic prediction, a
  single-realization numerical result, and a Monte Carlo estimate. A simulation
  supports a claim; it does not prove a theorem.
- Keep symbols and conventions consistent with `mathematical-models/`. If a
  convention changes, update the model file and note it.
- Nothing is created here during the scaffolding phase.
