# V&V results export (`--vv-export`)

The pytest tiers are the authoritative correctness gate; nothing here changes
that. What `--vv-export` adds is a **machine-readable record of the same run**
so an external renderer (the Veritas metamodeling V&V report) can produce the
formal ITIS-branded document without re-evaluating anything.

Two rules keep the two halves honest:

1. **Record-and-assert is one call.** A gate is expressed as `vv.gate(...)`
   (from the `vvexport` pytest plugin), which evaluates its rule and raises
   `AssertionError` exactly like the bare `assert` it replaced, with the same
   tolerance. The bundle can never report a looser gate than CI enforces.
2. **The renderer consumes recorded series only.** Figures are drawn from
   series the tests recorded (`gate(..., data=...)`); no evaluation happens at
   render time.

## Running an export

```bash
uv sync --group docs   # matplotlib lives in the docs group
uv run pytest tests/engine/test_sobol_indices.py \
              tests/engine/test_metamodeling_analytical.py --vv-export vv-bundle
```

Run V&V files by explicit path (not by marker): the gate-carrying files span
tiers — the Sobol' estimator tier is plain pytest, the metamodeling tier is
`@pytest.mark.analytical` — so a marker expression would silently deselect
part of them. The CI `vv-export` job and the `make vv-export` target do
exactly the command above.

## Bundle layout

| Path | Content |
| --- | --- |
| `results.json` | full bundle: schema, provenance, per-test outcomes, gates, figure manifest |
| `results.csv` | flat gate table (one row per gate) for quick diffing |
| `provenance.json` | provenance block standalone |
| `figures/*.png` | deterministic figures, one per registered case |

## `results.json` (schema `1.0`)

```jsonc
{
  "schema_version": "1.0",
  "generated_at": "2026-12-22T09:00:00+00:00",   // only non-deterministic field
  "exit_status": 0,                                // 1 iff any test failed/errored
  "summary": { "tests_total": 41, "passed": 41, "failed": 0, "skipped": 0,
               "gates_total": 70, "gates_passed": 70 },
  "provenance": { /* see below */ },
  "figures": { "generated": true, "count": 26,
               "items": [{ "file": "figures/ISH_ishigami_sobol.png",
                          "case": "ISH", "generated": true }] },
  "tests": [
    { "nodeid": "tests/engine/test_sobol_indices.py::TestSobolArbitraryDPairEstimator::test_sobol_indices_ishigami_analytical",
      "outcome": "passed",                          // passed|failed|error|skipped|unknown
      "gates": [ /* gate records, below */ ] }
  ]
}
```

JSON is written with `sort_keys=True, allow_nan=False`; non-finite floats in
gate values become `null` (the gate's `rule`/`observed`/`passed` triple still
tells the whole story).

### Gate record

| Key | Meaning |
| --- | --- |
| `case` | stable report id (`ISH`, `SOB-ADD8`, ...); also the figure key |
| `metric` | what was measured (e.g. `S12 x1x2`) |
| `scenario` | one-line input description (function, sample size, distribution) |
| `rule` | comparison rule: `lt` `le` `gt` `ge` `close` `rel` `allclose` `le_all` `ge_all` `equals` `finite` `positive` `decreasing` `increasing` |
| `observed` | value under test (number or array) |
| `reference` | analytical/expected value when the rule compares to one |
| `threshold` | numeric bound, or tolerance for `close`/`rel`/`allclose` (array = per-element bound) |
| `passed` | whether the rule held — the assertion fired iff `false` |
| `seed` | RNG seed when the gate is seeded |
| `unit` | unit string (`"-"` = dimensionless) |

`close` means `|observed − reference| ≤ threshold` (same semantics as
`pytest.approx(..., abs=tol)`); `le_all`/`ge_all` take a per-element array
`threshold` (used for the bootstrap-CI-scaled pair gates).

### Provenance block

```jsonc
{
  "generated-at": "2026-12-22T09:00:00+00:00",
  "itis-sumo-version": "0.x.y",
  "git_commit": "full-sha",
  "git_dirty": "false",
  "repo-root": "/path/to/itis-sumo",
  "engine": {
    "itis-dakota-version": "6.24.19",   // + the wheel-matrix block below
    "itis-dakota": "6.24.19",
    "cp_range": "cp313 (interpreter this export ran on)",
    "engine": "Dakota 6.24",
    "r5_interface_cache_shim": "shimmed in-repo (engine/nidr.py)",
    "r5_interface_cache_shim_active": true,
    "source": "installed distribution metadata + uv.lock"
  },
  "python": { "version": "3.13.x", "implementation": "cpython",
              "platform": "Linux-6.x-x86_64", "machine": "x86_64" },
  "packages": { "numpy": "...", "pandas": "...", "scipy": "...",
                "pydantic": "...", "matplotlib": "...", "pytest": "..." },
  "seeds": { "default": 42,
             "note": "per-gate effective seeds are recorded on each gate record" }
}
```

The `itis-dakota` pin and interpreter tag are read from the *installed*
environment, so a bundle always states which wheel matrix actually produced
it — consumers compare against their own certified matrix and treat a
mismatch as a different provenance class. The R5 `interface_cache` shim note
matters for the Dakota-backed tiers: the shipped wheel needs the in-repo
workaround in `engine/nidr.py` to run.

## Currently exported cases (this branch)

Both gate-carrying files in `tests/engine/` are instrumented:
`test_sobol_indices.py` (Sobol' estimator tier) and
`test_metamodeling_analytical.py` (real-Dakota metamodeling tier, test IDs
mirroring the V&V plan categories).

| Case | Source test | Content |
| --- | --- | --- |
| `B1`–`B5` | surrogate accuracy | GP fit vs linear/quadratic/sine/log ground truth (RMSE/R²/interpolation), one curve figure each |
| `B6` | Rosenbrock 2D | finite predictions, normalized RMSE < 1, positive predictive std |
| `B7` | convergence vs training size | RMSE strictly decreasing over N ∈ {6, 15, 60} + figure |
| `B8` | variance locality | std ≈ 0 at training sites, grows far away + figure |
| `CV-FAM` | CV convergence metric family | MAE decreasing, coverage95 non-degrading, trend fit r² > 0.9 (V55nw) + figure |
| `C1`–`C3` | axis sweeps | slopes vs analytical, sinusoid RMSE, custom-cut agreement, one figure each |
| `D1`, `D2` | grid evaluation | predicted grid vs analytical f, heatmap figures |
| `D4` | grid with fixed var | fixed variable pinned at cut value |
| `D5` | grid orientation | positional reshape check + figure |
| `E3` | manual CV coverage | ≥ 0.70 of held-out points within ±1.96·std_hat + figure |
| `F1`–`F3`, `F5`, `F7` | UQ propagation | propagated mean/std (variance for F3) vs analytical N/U/χ² densities, histogram figure each |
| `F6` | undersampled oscillation | documented miscalibration: large RMSE with deceptively tight std + figure |
| `UQCV-LIN`, `UQCV-SIN` | `SuMo.uq_convergence_curve` acceptance (T67kb) | quantile/percentile error at full training size + shrinkage with N, one figure each |
| `ISH` | `test_sobol_indices_ishigami_analytical` | §R1 Ishigami acceptance: S1/ST/S2/M1/M2 vs analytical + closure; figure `ISH_ishigami_sobol.png` |
| `SOB-ADD8` | `test_sobol_second_order_additive_d8` | 28 pairs within 3·bootstrap-CI of 0 |
| `SOB-PAIR5` | `test_sobol_second_order_pair_interaction_d5` | analytic S12 recovery + 9 zero pairs |
| `SOB-PAIRQ10` | `test_sobol_second_order_pair_quadratic_d10` | d=10 analytic pair + mass closure |
| `SOB-B26NC` | `test_sobol_second_order_not_degenerate_vs_b26nc` | retired-identity negative-mass regression |
| `SOB-MASS` | `test_order_mass_identity_any_d` | M1+M2+R = 1 exactly for d=2/4/8 |

`SOB-*` cases with recorded series (ADD8/PAIR5/PAIRQ10) also merge into the
composite figure `SOB_estimator_tier.png`. Consistency and shape asserts
(result-shape checks, V55nw internal invariants like coverage-trio nesting)
are not acceptance thresholds and stay plain pytest asserts — they gate CI
but carry no reportable reference/threshold, so they are not gates.

## Determinism contract

Two runs on the same commit with the same interpreter produce byte-identical
`results.csv`, all figure PNGs, and `results.json` differing only in
`generated_at` (and `provenance.generated-at`). Figures use the Agg backend
with fixed sizes/dpi and stripped `Software` PNG metadata; recorded values are
exact float repr round-trips.

## Adding a gate to an existing test

```python
def test_thing(self, vv):
    # was: assert rmse <= 0.05
    vv.gate("X1", "RMSE", rmse, rule="le", threshold=0.05, scenario="...", unit="mmHg", seed=42)
```

Rule/tolerance must equal the assert it replaces (invariant V15vv). A new
*figure* needs recorded series plus a `_BUILDERS` entry in
`src/itis_sumo/vvexport/render.py`; gates without series export as table rows
only.
