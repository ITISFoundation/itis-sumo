# Consumer surface

The root package `itis_sumo` is the whole of what an application embedding
itis-sumo is expected to import — a web service, a notebook, a script. The
report renderings under `itis_sumo.report` are the one sanctioned
sub-namespace and have [their own page](report.md). Pass a
table of samples and some configuration; get back a typed result in your own
units. Everything in between belongs to itis-sumo and is not reachable from
here: training-file layout, Dakota configuration, normalization, internal
variable renaming, run directories, and inverse transforms.

```python
from itis_sumo import cross_validate

result = cross_validate(samples, variables=["width", "height"], response="stress")
result.predicted  # one value per sample, in the units of `stress`
result.warnings   # anything that went wrong but did not stop the run
```

The vocabulary is the one defined in the [Glossary](glossary.md): a **sample** is a row,
a **variable** (parameter) is an input column, a **response** (quantity of interest) is
an output column.

## Train once, query often: the SuMo handle

`fit` trains a surrogate and hands back a live handle; every query is one of
its methods, and each runs against the fit's own preprocessing:

```python
from itis_sumo import fit

model = fit(samples, ["width", "height"], "stress")
model.predict(grid)              # fresh rows, original units in and out
model.cross_validate(folds=5, seed=42)  # honest held-out predictions
model.sobol(seed=42)             # sensitivity over the exploration domain
model.close()                    # working files are discarded on success
```

The run directory lives as long as the handle. A failed run keeps its files
and the raised error carries the path (see Errors). `model.save()` persists
the fitted surrogate to the model store and returns its `sumo_model_id`;
`itis_sumo.load(sumo_model_id)` reopens it later for prediction.

## Workflows

Every workflow is also a plain function importable from `itis_sumo`, so you
never need to manage a handle for a single question. Each fits internally and
queries once — the same code path as the handle method.

| Question | Function | Result |
|---|---|---|
| How good is a surrogate on data it has not memorised? | `cross_validate` / `cross_validation_metrics` | `CrossValidationResult` / `CVAccuracyMetrics` |
| Is the surrogate trustworthy, and when is it converged? | `compute_cv_convergence`, `fit_convergence_exponential`, `compute_coverage`, `compute_cv_diagnostics` | typed convergence and coverage points |
| What does the response do across one variable's range? | `evaluate_along_axes` | `AlongAxesResult` (one `AxisSweep` per variable) |
| …or across a whole design grid? | `evaluate_grid` | `GridResult` |
| Which variables matter? | `evaluate_sobol` | `SobolResult` (first/total, exact second-order pairs, order masses) |
| …and how do they co-vary? | `compute_correlations` | `CorrelationResult` |
| What does input uncertainty do to the output? | `sample_uncertainty` / `summarize_uncertainty` | `UncertaintyDraws` / `UncertaintySummary` |
| Give me samples to run. | `generate_lhs_samples` / `generate_grid_samples` | design tables |
| Where is the best trade-off? | `optimize` | `ParetoFrontResult` (MOGA; search spaces come from `domains`) |
| What should I know about these samples before fitting? | `analyze_dataset` / `detect_raw_outliers` | `DatasetDiagnostics` / `OutlierSummary` |

`cross_validate` predicts every sample from a surrogate that never saw it: the
samples are split into folds; each fold is predicted by a surrogate trained on
the others. If Dakota abandons a fold — which it occasionally does when the
training points are nearly degenerate — the samples in that fold keep a `NaN`
prediction and the reason appears in `warnings`, rather than the whole run
failing.

## Configuration

Sensible defaults are derived from your samples, so the common path needs no
configuration at all. Advanced users may override behaviour per column with
`PreprocessingSpec`:

```python
from itis_sumo import PreprocessingSpec, VariableSpec

spec = PreprocessingSpec(overrides={"width": VariableSpec(scale="linear")})
```

Overrides are expressed in terms of the *domain* — what a column is like — never in terms
of a transform. Which normalization or sign convention a choice implies is an
implementation detail. You can always read back what was actually used, via
`result.effective_config`; you cannot set it in transform terms.

Where a question separates *where we may draw* from *how the world behaves* —
Sobol' sampling versus UQ propagation — the two stay separate: bounds and
scale are `DomainSpec`, real-world shapes are `DistributionSpec`, and a column
constant in your samples stays fixed rather than getting a fabricated box.

Stochastic workflows take a `seed` that already has a value, so results are reproducible
by default without you having to think about it. The seed that was used comes back in the
result.

## Errors

Every error that escapes `itis_sumo` is a `SumoError`. Catch the subclass rather than
matching on message text.

| Error | Meaning | Typical HTTP status |
|---|---|---|
| `SumoInputError` | The samples or configuration are unusable. Fixable by sending something different. | 400 |
| `SumoResultError` | The run finished but produced none of the requested values. Retrying unchanged will not help. | 422 |
| `SumoEngineError` | Dakota itself failed. | 500 |

Dakota reports its failures opaquely. Because of that, working files are discarded when a
run succeeds but **kept when one fails** — and `SumoEngineError` carries the surviving run
directory along with the tail of Dakota's own stderr, so there is something to look at.

```python
try:
    result = cross_validate(samples, variables, response)
except SumoInputError as error:
    return bad_request(str(error))
except SumoEngineError as error:
    logger.error("surrogate build failed; evidence at %s", error.run_dir)
    return server_error("Could not build a surrogate from these samples")
```

Pass `workspace=` to keep working files from a successful run too, when you want to
inspect what Dakota was given.
