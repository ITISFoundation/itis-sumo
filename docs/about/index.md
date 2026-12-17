# About itis-sumo

## What this is

For what itis-sumo is and who it's for, see the [landing page](../index.md). This section covers the **algorithms and implementation**—design, mechanics, and assumptions behind each module.

## Engine

itis-sumo runs the [Dakota](https://dakota.sandia.gov/) engine in-process.
Versions, platform support, execution model and known engine caveats live in
[Dakota engine core](../reference/core.md) and
[`DAKOTA-STUBS.md`](https://github.com/ITISFoundation/itis-sumo/blob/main/DAKOTA-STUBS.md).

## Package layout

```
src/itis_sumo/
  core/       Dakota execution primitives (DakotaObject, wiofiles)
  config/     NIDR string composers (surrogate/MOGA/UQ confs)
  data/       data processing (healing, bounds, correlation, dominance)
  sampling/   LHS / manual-UQ / grid sampling
  evaluate/   end-to-end runs (sumo eval, CV+metrics, MOGA, Sobol, UQ)
  preprocess/ DataPreprocessor + function-jobs pydantic models
  utils/      engine validation + NIDR config guard
```

## Provenance

Where this standalone package came from, what branches/repos fed it, and
how it relates to the mmux/vite flaskapi it was ported out of:
[Porting notes](porting.md).

## Design spec

The living design document — invariants (`V1`, `V2`, …), open questions,
and rationale behind the module boundaries above: [Spec](spec.md).
