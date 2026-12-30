# Report renderings

The `itis_sumo.report` namespace is where a validation story gets told. Each
rendering consumes exactly ONE result object — a typed result from the
[consumer surface](api.md) or one documented producer dict — never runs the
engine, and never recomputes a statistic: it presents what the producing
function already decided, in the caller's original units, with hover carrying
per-sample traceability. Everything in the namespace is a deletable serving
suggestion, never the contract: kwargs pass through to the plotly layout
(figures) or the `DataFrame` constructor (tables), and the escape hatch is
always the returned object — `fig.write_html(...)`, `df.to_csv(...)`.

## Installation

The renderings need plotly, and the notebook template below additionally
marimo. Both are optional dependencies, installed with
`pip install itis-sumo[report]`. Core never imports the report namespace, and
presentation dependencies never sit in the core dependency set.

## The pattern

A data cell produces a result; a rendering cell consumes it, untouched:

```python
from itis_sumo import fit
from itis_sumo.report import render_cross_validation

model = fit(samples, ["width", "height"], "stress")
cv = model.cross_validate(folds=5)

render_cross_validation(cv)
render_cross_validation(cv, title="Cross-validation, folds 1-5")
```

## The catalog

`sections()` is the authority on which renderings exist and what each one
consumes. Automated notebooks iterate the catalog, or import renderings
directly:

```python
from itis_sumo.report import sections

for name, section in sections().items():
    ...  # section.rendering, section.consumes, section.description
```

| Section | Rendering | Consumes | Intent |
|---|---|---|---|
| `diagnostics` | `render_diagnostics` | `DatasetDiagnostics` | what the dataset healer selected per column (scale, distribution, outliers) |
| `cross_validation` | `render_cross_validation` | `CrossValidationResult` | held-out predictions against observations, per sample |
| `cv_accuracy` | `render_cv_accuracy` | `CVAccuracyMetrics` | the accuracy row for the record |
| `coverage` | `render_coverage` | `compute_coverage()` results | whether the surrogate's own spread earns trust, one bar per level the caller asked about |
| `cv_diagnostics` | `render_cv_diagnostics` | `compute_cv_diagnostics()` result | one-pass statistical bundle: effect size, t-test, outlier count |
| `convergence` | `render_convergence` | `compute_cv_convergence()` result | whether more data still helps, with its bootstrap spread visible; the `metric` option picks which of the returned family to draw |
| `convergence_fit` | `render_convergence_fit` | `fit_convergence_exponential()` result | the fitted decay, floor included when the fit is asymptotic |
| `sobol` | `render_sobol` | `SobolResult` | variance decomposition over the sampled domain, confidence intervals attached |
| `correlations` | `render_correlations` | `CorrelationResult` | scale-honest sensitivity read: Pearson and Spearman side by side |
| `along_axes` | `render_along_axes` | `AlongAxesResult` | response profile per variable, all others held central |
| `grid` | `render_grid` | `GridResult` | every grid point kept, no smoothed surfaces |
| `uncertainty` | `render_uncertainty` | `UncertaintyDraws` | the propagated cloud — draws, not a pre-chewed summary |
| `uncertainty_summary` | `render_uncertainty_summary` | `UncertaintySummary` | percentile row of the propagated spread |
| `uncertainty_bins` | `render_uncertainty_bins` | `UncertaintySummary` | per-bin table for the methods appendix |
| `predictions` | `render_predictions` | `PredictionsResult` | prediction rows with their spread, from a live or loaded SuMo |
| `pareto` | `render_pareto` | `ParetoFrontResult` | the front itself, each point individually readable |

## The notebook template

`examples/report_notebook_template.py` is a [marimo](https://marimo.app)
template pairing data cells (manifest functions, via `fit` and `load`) with
rendering cells (one result into exactly one rendering), and it stamps every
generated report with the itis-sumo version that produced its numbers. It is
opened with `marimo edit examples/report_notebook_template.py`.
