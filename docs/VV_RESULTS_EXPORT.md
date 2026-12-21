# V&V Results Export — Bundle Contract (schema v1.0)

The meta-modeling V&V gates (see
[Verification & Validation](https://github.com/ITISFoundation/itis-sumo/blob/main/docs/verification-validation.md))
stay in the pytest tiers as the authoritative correctness gate. This document
specifies the *export mode* around those same tests: a deterministic,
machine-readable results bundle that an external report renderer — the
[Veritas](https://github.com/ITISFoundation/itis-sumo/blob/main/docs/VERIFICATION_VALIDATION_PLAN.md)
metamodeling V&V report lane — consumes to produce the formal ITIS-branded
PDF. The bundle is a byproduct of the gate run, never the gate: every recorded
gate is a live `AssertionError`-raising pytest assertion.

Regenerate with a single command:

```sh
make vv-export                     # bundle in ./vv-bundle (VV_DIR=... to override)
# equivalent, explicit:
uv run --group docs pytest tests/test_metamodeling_analytical.py \
    tests/test_sobol_indices.py --vv-export vv-bundle
```

`--group docs` provides matplotlib for the figures; without it the data half
of the bundle is still written and `figures.generated` reports `false`.
Running plain `pytest -m analytical --vv-export DIR` is also valid but omits
the Sobol'/Ishigami acceptance gates, which are tiered `unit` and therefore
included by file path in the canonical target.

## Bundle layout

    DIR/
      results.json     — the contract: gates, outcomes, provenance, figures manifest
      results.csv      — flat per-gate table (same rows as results.json gates)
      provenance.json  — the provenance block standalone
      figures/*.png    — deterministic report figures (160 dpi, no version tags)

## results.json

Top-level object (keys sorted, `indent=2`, strict JSON — no NaN/Infinity):

| Key | Meaning |
|---|---|
| `schema_version` | `"1.0"` (see Versioning below) |
| `generated_at` | UTC ISO-8601 timestamp of this export |
| `provenance` | provenance block (below) |
| `exit_status` | `1` iff any recorded test did not pass |
| `summary` | `{tests_total, passed, failed, skipped, gates_total, gates_passed}` |
| `figures` | `{generated, count?, reason?, items: [{file, case, generated, error?}]}` |
| `tests` | collection-ordered list, one entry per test run |

Each `tests[]` entry:

| Key | Meaning |
|---|---|
| `nodeid` | pytest node id (`tests/test_…py::Class::test_…`) |
| `outcome` | `passed` / `failed` / `error` / `skipped` (worst across phases) |
| `gates` | ordered list of gate records (possibly empty — structural tests stay outcome-only) |

Each gate record — one threshold check, asserted and recorded in one call:

| Key | Meaning |
|---|---|
| `case` | stable report identifier: `B1`–`B8`, `C1`–`C3`, `D1`–`D5`, `E1`–`E4`, `F1`–`F7`, `ISH` (Ishigami §R1 gate), `SOB-*` (estimator tier: `SOB-ADD8`, `SOB-PAIR5`, `SOB-PAIRQ10`, `SOB-B26NC`, `SOB-CLOSURE`, `SOB-TRANS`, `SOB-SCIPY`, `SOB-ZEROVAR`) |
| `metric` | what was measured (e.g. `rmse`, `S1_x1`, `propagated mean`) |
| `scenario` | one-line description of the inputs/configuration |
| `rule` | comparison rule (below); `threshold`/`reference` interpret it |
| `observed` | measured value (scalar or array, JSON-converted; non-finite → `null`) |
| `reference` | analytical/expected value where one exists, else `null` |
| `threshold` | numeric bound, or tolerance for `close`/`rel`/`allclose` |
| `passed` | gate verdict (a `false` gate also fails the pytest run) |
| `seed` | effective seed where the case is seeded, else `null` |
| `unit` | optional unit label |

Rules (each is evaluated by the same code path that records it — there is no
second implementation): `lt`, `le`, `gt`, `ge`, `close`
(`|observed−reference| ≤ threshold`), `rel` (relative tolerance), `allclose`
(elementwise `atol`), `le_all` / `ge_all` (elementwise vs scalar-or-array
bound), `equals` (exact), `finite`, `positive`, `decreasing` / `increasing`
(strictly monotone sequence).

Gate plot series (consumed only by the renderer, never re-evaluated) are not
part of the JSON contract; they travel in-process to `figures/`.

## results.csv

One row per gate, header:
`case,metric,scenario,unit,rule,reference,threshold,observed,passed,seed,nodeid`.
Array values are `;`-joined `repr` cells; booleans are `true`/`false`.

## provenance

| Key | Meaning |
|---|---|
| `itis-sumo-version` | installed distribution version |
| `git_commit`, `git_dirty`, `repo-root` | checkout state that produced the numbers |
| `engine` | `itis-dakota` version, the pinned wheel matrix (`cp312-cp314`, Dakota 6.24, engine `6.24.13`), and `r5_interface_cache_shim_active` (the in-repo shim for the 6.23+ `interface_cache` regression) |
| `python` | interpreter version, implementation, platform, machine |
| `packages` | resolved versions of numpy/pandas/scipy/scikit-learn/pydantic/matplotlib/pytest |
| `seeds` | suite default (`42`); effective per-gate seeds ride on each gate record |
| `generated-at` | export timestamp |

**Reproducibility pin:** the certified environment is this repo's `uv.lock`
(`uv sync --all-groups`) on Python 3.12–3.14 — `itis-dakota==6.24.13` comes
from public PyPI; the engine's R5 `interface_cache` regression is shimmed
in-repo (`config/funs_create_dakota_conf.py`) and the shim state is recorded
above. Bundles produced off a different resolution are still valid but belong
to a different provenance class — report them as such.

## Figures

PNGs at 160 dpi from the Agg backend with the `Software` metadata tag
stripped. Builders consume only series recorded by the gates; one failing
builder degrades to a manifest entry `{"generated": false, "error": …}` and
never breaks the run (CI asserts full generation on the canonical target).
File names are stable per case (`ISH_ishigami_sobol.png`, …) so a LaTeX report
can reference them directly; the manifest in `results.json` lists what exists
for this run.

## Determinism

The suite is seed-fixed end to end (Saltelli designs, bootstrap, UQ sampling;
seeds recorded per gate) and the Dakota data-fit path is deterministic, so
two runs of the same commit in the same environment produce byte-identical
`results.csv` and `figures/*.png`, and identical `results.json` apart from
`generated_at` / provenance bookkeeping. CI publishes the canonical bundle as
the `vv-results-bundle-<sha>` artifact.

## How Veritas consumes this (MMVV-76 lane)

1. Pin an `itis-sumo` commit (record it — it lands in the PDF's provenance stamp).
2. In a plain Python+TeX container (no Sim4Life runtime), `uv sync
   --all-groups` at that commit and run `make vv-export VV_DIR=<workdir>`.
3. Read `results.json` for pass/fail + numbers, embed `figures/*.png`, and
   stamp `provenance` (sumo version+commit, dakota version, python, seeds,
   `generated-at`) exactly where the existing report templates stamp the
   Sim4Life version.
4. If `exit_status != 0` or any gate row has `passed: false`, the report must
   not be issued as passing — the pytest tiers are the authority.

## Versioning

`schema_version` is `MAJOR.MINOR`. Additive changes (new optional keys, new
`case`/`metric` values, new figures) bump the minor; redefining or removing
keys bumps the major. Consumers must ignore unknown keys and check the major.
