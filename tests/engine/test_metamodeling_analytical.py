"""Tier 3 analytical integration tests: real Dakota solver end-to-end.

These tests run the real Dakota solver (`itis-dakota`, not mocked) against small
analytical functions with known closed-form answers and check the numeric outputs
match. This is the "give it inputs, check the outputs are what we expect" layer.
Each test spawns a real Dakota subprocess, so all tests here are tagged
`@pytest.mark.analytical` and excluded from the default `make test-flaskapi` run.

Test IDs (B1-B8, C1-C3, D1-D5, E3, F1-F3, F5-F7) mirror the categories/IDs in
docs/VERIFICATION_VALIDATION_PLAN.md. Category A (LHS) and H (DataPreprocessor) are
pure-Python and already covered in test_unit_solver.py / test_property_invariants.py;
Category G (MOGA) is deferred (see those files' "DEFERRED" sections).

Category F note: the tested pathway is the manual-UQ composition (`_manual_uq_
propagate` below) — `create_manual_uq_samples` (normal/uniform/constant
per-variable distributions) + `evaluate_sumo` + erfinv-based predictive-
uncertainty injection in Python plus one Dakota surrogate-evaluation call —
i.e. what the api actually exposes, which is why F2 (uniform input) and F7
(mixed normal+uniform inputs) are included, not excluded. The Dakota-native
UQ pair (propagate_uq/create_uq_propagation_conffile, normal_uncertain only)
was dead on every real pathway and has been deleted (ponytail A4).

See docs/TIER1_TIER2_UNIT_TESTS_PLAN.md (Tier 3) for scope and rationale.

V&V export (MMVV-75): every numeric threshold assert in this file is a
``vv.gate`` record-and-assert — same rule, same tolerance, same AssertionError
as the bare assert it replaces — and optionally carries ``data`` series for
the report figures. The pytest tier stays the authoritative gate; the
``--vv-export`` bundle only serializes what these calls already record
(docs/reference/vv-results-export.md). Consistency/shape asserts (V55nw
invariants, result shapes) are not acceptance thresholds and stay plain.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import erfinv

from itis_sumo import fit, summarize_uncertainty
from itis_sumo.engine.evaluation import (
    compute_cv_convergence,
    evaluate_sumo,
    evaluate_sumo_along_axes,
    evaluate_sumo_manual_crossvalidation,
    evaluate_sumo_on_grid,
    fit_convergence_exponential,
)
from itis_sumo.tabular.processing import create_manual_uq_samples
from itis_sumo.types import DistributionSpec


def _curve(f, lo: float, hi: float, n: int = 200) -> dict:
    """Dense analytical reference curve for report figures.

    Presentation data only — gate thresholds stay on the recorded eval points.
    """
    x = np.linspace(lo, hi, n)
    return {"curve_x": x, "curve_y": f(x)}


def _hist(samples: np.ndarray) -> dict:
    """Histogram summary of propagated UQ samples (report figure only)."""
    lo = float(np.floor(samples.min()))
    hi = float(np.ceil(samples.max()))
    edges = np.linspace(lo, hi, 41)
    counts, _ = np.histogram(samples, bins=edges)
    return {"hist_edges": edges, "hist_counts": counts}


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    return d


def _write_processed(df: pd.DataFrame, path):
    # `add_surrogate_model` only omits the `eval_id` tabular column when the training
    # file path contains "processed" (funs_create_dakota_conf.py) - fixtures must
    # follow that naming convention.
    df.to_csv(path, sep=" ", index=False)
    return path


def _rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _r2(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def _manual_uq_propagate(
    run_dir,
    train_file,
    input_vars,
    output_var,
    distributions,
    num_samples,
    n_histograms=100,
    seed=42,
):
    """Mirrors the real `/manual_uq_propagation_with_uncertainty` route
    (blueprints/dakota.py): draw per-variable UQ samples, evaluate the surrogate on
    them, then inject the surrogate's own predictive uncertainty via the erfinv trick
    (sqrt(2)*erfinv(U) ~ N(0,1) for U~Uniform(-1,1)). Returns the flat array of
    propagated output samples. Skips DataPreprocessor mapping/normalization, consistent
    with the rest of this suite, which calls funs_evaluate directly rather than going
    through the Flask route.
    """
    samples = create_manual_uq_samples(input_vars, distributions, num_samples, seed)
    eval_file = _write_processed(pd.DataFrame(samples), run_dir / "uq_samples_processed.txt")

    results = evaluate_sumo(run_dir, train_file, eval_file, input_vars, output_var)
    pred = np.array(results[f"{output_var}_hat"])
    std = np.array(results[f"{output_var}_std_hat"])

    rng = np.random.default_rng(seed)
    all_values = np.empty((n_histograms, num_samples))
    for i in range(n_histograms):
        r = np.sqrt(2) * erfinv(rng.uniform(-1 + 1e-10, 1 - 1e-10, size=num_samples))
        all_values[i, :] = pred + r * std
    return all_values.ravel()


@pytest.mark.analytical
class TestSurrogateAccuracy:
    """Category B: Surrogate Model Accuracy."""

    def test_exact_interpolation_at_training_points(self, run_dir, vv):
        """B1: GP surrogate must reproduce training data almost exactly at training points."""
        x_train = np.linspace(0, 1, 15)
        y_train = 2 * x_train + 1
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train}), run_dir / "train_processed.txt"
        )
        eval_file = _write_processed(pd.DataFrame({"x": x_train}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x"], "y")
        vv.gate(
            "B1",
            "interpolation error at training points",
            result["y_hat"],
            rule="allclose",
            reference=y_train,
            threshold=1e-3,
            scenario="f(x)=2x+1, N=15; GP replay evaluated at its own training points",
            data={
                "x": x_train,
                "reference": y_train,
                "predicted": result["y_hat"],
                **_curve(lambda x: 2 * x + 1, 0.0, 1.0),
                "title": "exact interpolation, f(x)=2x+1, N=15",
            },
        )

    def test_linear_function_matches_analytical(self, run_dir, vv):
        """B2: f(x) = 2x + 1: GP surrogate should reproduce this near-exactly."""
        x_train = np.linspace(0, 1, 20)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": 2 * x_train + 1}),
            run_dir / "train_processed.txt",
        )
        x_eval = np.array([0.05, 0.3, 0.55, 0.72, 0.95])
        eval_file = _write_processed(pd.DataFrame({"x": x_eval}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x"], "y")
        expected = 2 * x_eval + 1
        rmse, r2 = _rmse(expected, result["y_hat"]), _r2(expected, result["y_hat"])
        scenario = "f(x)=2x+1, N=20 training, 5 eval points"
        vv.gate(
            "B2",
            "rmse",
            rmse,
            rule="lt",
            threshold=1e-2,
            scenario=scenario,
            data={
                "x": x_eval,
                "reference": expected,
                "predicted": result["y_hat"],
                "std": result["y_std_hat"],
                **_curve(lambda x: 2 * x + 1, 0.0, 1.0),
                "title": "linear f(x)=2x+1, N=20",
            },
        )
        vv.gate("B2", "r2", r2, rule="gt", threshold=0.99, scenario=scenario)

    def test_quadratic_function_matches_analytical(self, run_dir, vv):
        """B3: f(x) = x^2: GP surrogate should approximate within a looser tolerance."""
        x_train = np.linspace(0, 1, 30)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": x_train**2}),
            run_dir / "train_processed.txt",
        )
        x_eval = np.array([0.1, 0.35, 0.5, 0.65, 0.9])
        eval_file = _write_processed(pd.DataFrame({"x": x_eval}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x"], "y")
        expected = x_eval**2
        rmse, r2 = _rmse(expected, result["y_hat"]), _r2(expected, result["y_hat"])
        scenario = "f(x)=x^2, N=30 training, 5 eval points"
        vv.gate(
            "B3",
            "rmse",
            rmse,
            rule="lt",
            threshold=1e-2,
            scenario=scenario,
            data={
                "x": x_eval,
                "reference": expected,
                "predicted": result["y_hat"],
                "std": result["y_std_hat"],
                **_curve(lambda x: x**2, 0.0, 1.0),
                "title": "quadratic f(x)=x^2, N=30",
            },
        )
        vv.gate("B3", "r2", r2, rule="gt", threshold=0.99, scenario=scenario)

    def test_sinusoidal_function_within_tolerance(self, run_dir, vv):
        """B4: f(x) = sin(x) on [0, 2pi]: looser tolerance, GP needs denser sampling."""
        x_train = np.linspace(0, 2 * np.pi, 50)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": np.sin(x_train)}),
            run_dir / "train_processed.txt",
        )
        x_eval = np.linspace(0.1, 2 * np.pi - 0.1, 12)
        eval_file = _write_processed(pd.DataFrame({"x": x_eval}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x"], "y")
        expected = np.sin(x_eval)
        scenario = "f(x)=sin(x) on [0,2pi], N=50 training, 12 eval points"
        vv.gate(
            "B4",
            "rmse",
            _rmse(expected, result["y_hat"]),
            rule="lt",
            threshold=0.05,
            scenario=scenario,
            data={
                "x": x_eval,
                "reference": expected,
                "predicted": result["y_hat"],
                "std": result["y_std_hat"],
                **_curve(np.sin, 0.1, 2 * np.pi - 0.1),
                "title": "sinusoidal f(x)=sin(x), N=50",
            },
        )
        vv.gate(
            "B4",
            "r2",
            _r2(expected, result["y_hat"]),
            rule="gt",
            threshold=0.95,
            scenario=scenario,
        )

    def test_logarithmic_function_within_tolerance(self, run_dir, vv):
        """B5: f(x) = ln(x) on [0.01, 2]: monotonic, unbounded derivative near 0.

        Eval points stay away from the extreme boundary (x=0.01) where that unbounded
        derivative makes the GP fit genuinely unreliable at this training density -
        that behavior is expected/documented, not something this test should paper
        over with a looser tolerance.
        """
        x_train = np.linspace(0.01, 2, 20)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": np.log(x_train)}),
            run_dir / "train_processed.txt",
        )
        x_eval = np.array([0.3, 0.5, 0.8, 1.0, 1.5, 1.9])
        eval_file = _write_processed(pd.DataFrame({"x": x_eval}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x"], "y")
        expected = np.log(x_eval)
        vv.gate(
            "B5",
            "rmse",
            _rmse(expected, result["y_hat"]),
            rule="lt",
            threshold=0.01,
            scenario="f(x)=ln(x) on [0.01,2], N=20 training, 6 eval points",
            data={
                "x": x_eval,
                "reference": expected,
                "predicted": result["y_hat"],
                "std": result["y_std_hat"],
                **_curve(np.log, 0.3, 1.9),
                "title": "logarithmic f(x)=ln(x), N=20",
            },
        )

    def test_rosenbrock_2d_harder_than_smooth_functions(self, run_dir, vv):
        """B6: Rosenbrock (2D), non-convex curved valley - GP struggles more than on
        smooth low-order functions, but should still capture the rough shape and
        report non-trivial predictive uncertainty (surfpack variance)."""
        rng = np.linspace(-2, 2, 10)
        xx, yy = np.meshgrid(rng, rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        z_train = (1 - x_train) ** 2 + 100 * (y_train - x_train**2) ** 2
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": z_train}),
            run_dir / "train_processed.txt",
        )
        x_eval = np.array([-1.5, -0.5, 0.5, 1.5])
        y_eval = np.array([1.5, -0.5, 0.5, -1.5])
        eval_file = _write_processed(pd.DataFrame({"x": x_eval, "y": y_eval}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x", "y"], "z")
        expected = (1 - x_eval) ** 2 + 100 * (y_eval - x_eval**2) ** 2
        z_hat = np.array(result["z_hat"])
        vv.gate(
            "B6",
            "finite predictions",
            z_hat,
            rule="finite",
            scenario="Rosenbrock 2D, 10x10 training grid, 4 corner eval points",
        )
        normalized_rmse = _rmse(expected, z_hat) / (np.std(expected) + 1e-9)
        assert "z_std_hat" in result
        # captures the rough shape (better than guessing the mean) but is
        # measurably worse than the near-exact fits on smooth low-order functions above
        vv.gate(
            "B6",
            "normalized rmse",
            float(normalized_rmse),
            rule="lt",
            threshold=1.0,
            scenario="Rosenbrock 2D: better than mean-guess, worse than smooth fits",
            data={
                "x": x_eval,
                "reference": expected,
                "predicted": z_hat,
                "std": np.array(result["z_std_hat"]),
                "xlabel": "x (eval points along y = -x diagonal)",
                "title": "Rosenbrock 2D corner points, 10x10 training grid",
            },
        )
        vv.gate(
            "B6",
            "positive predictive std",
            np.array(result["z_std_hat"]),
            rule="positive",
            scenario="Rosenbrock 2D: surfpack reports non-trivial uncertainty",
        )

    def test_convergence_with_training_size(self, run_dir, vv):
        """B7: RMSE for f(x) = sin(x) should decrease as training size grows.

        Uses 3 full periods (domain [0, 6pi]) so that a sparse training set (N=6)
        genuinely under-resolves the oscillation - on a single period, even N=10
        already interpolates near machine precision and the trend can't be observed.
        """
        x_eval = np.linspace(0.4, 6 * np.pi - 0.4, 8)
        eval_file = _write_processed(pd.DataFrame({"x": x_eval}), run_dir / "eval.txt")
        expected = np.sin(x_eval)

        rmses = {}
        for n in (6, 15, 60):
            sub_dir = run_dir / f"n_{n}"
            sub_dir.mkdir()
            x_train = np.linspace(0, 6 * np.pi, n)
            train_file = _write_processed(
                pd.DataFrame({"x": x_train, "y": np.sin(x_train)}),
                sub_dir / "train_processed.txt",
            )
            result = evaluate_sumo(sub_dir, train_file, eval_file, ["x"], "y")
            rmses[n] = _rmse(expected, result["y_hat"])

        vv.gate(
            "B7",
            "rmse strictly decreasing in N",
            [rmses[6], rmses[15], rmses[60]],
            rule="decreasing",
            scenario="f(x)=sin(x) over [0,6pi], N in {6,15,60}, same 8 eval points",
            data={
                "n": [6, 15, 60],
                "rmse": [rmses[6], rmses[15], rmses[60]],
                "title": "sin(x), RMSE vs training size",
            },
        )

    def test_cv_convergence_returns_the_metric_family_with_training_size(self, run_dir, vv):
        """`compute_cv_convergence` on f(x) = sin(x): one sweep, every metric (V55nw).

        Three things at once on the SAME CV passes: a non-RMSE metric equals the
        diagnostics bundle's own MAE (V16wq); the accuracy trend is monotone with
        training-sample count while the coverage trio stays nested at every size;
        and calibration does not get worse as points are added. The training rows
        are shuffled so each first-n-rows subset is a random draw over the whole
        domain, not a growing prefix.

        V&V export gates: the acceptance thresholds (MAE trend, coverage
        non-degradation, trend-fit quality) go through ``vv.gate``; the V55nw
        consistency invariants (n_samples layout, mae==diagnostics, coverage
        nesting) stay plain asserts — they check the result shape against
        itself, not against an acceptance threshold.
        """
        x = np.linspace(0.0, 6 * np.pi, 24)
        order = np.random.default_rng(7).permutation(24)
        x, y = x[order], np.sin(x[order])
        train_file = _write_processed(
            pd.DataFrame({"x": x, "y": y}), run_dir / "train_processed.txt"
        )

        series = compute_cv_convergence(
            run_dir, train_file, ["x"], "y", min_samples=10, max_points=3
        ).points

        assert [point.n_samples for point in series] == [10, 17, 24]
        maes = [point.metrics["mae"] for point in series]
        for point in series:
            # the family number IS the bundle number for this subset (no rerun)
            assert point.metrics["mae"] == pytest.approx(point.diagnostics[0]["mean_abs"])
            # nested intervals: 1sigma-inside can never exceed 3sigma-inside
            assert (
                point.metrics["coverage68"]
                <= point.metrics["coverage95"]
                <= point.metrics["coverage99"]
            )

        scenario = "f(x)=sin(x), shuffled rows, CV sweep N in {10,17,24} (V55nw family)"
        vv.gate(
            "CV-FAM",
            "cv mae strictly decreasing in N",
            maes,
            rule="decreasing",
            scenario=scenario,
            seed=7,
            data={
                "n": [point.n_samples for point in series],
                "rmse": [point.metrics["rmse"] for point in series],
                "ylabel": "CV RMSE",
                "title": "CV metric family: RMSE/MAE vs training size, sin(x)",
            },
        )
        # more data does not make the surrogate's own spread less trustworthy
        vv.gate(
            "CV-FAM",
            "coverage95 not worse at max N",
            series[-1].metrics["coverage95"],
            rule="ge",
            threshold=series[0].metrics["coverage95"],
            scenario=scenario,
            seed=7,
        )

        # and a trend fit reads any metric's column, not just RMSE (V18wp)
        fit_result = fit_convergence_exponential(
            [point.n_samples for point in series], maes, asymptotic=False
        )
        vv.gate(
            "CV-FAM",
            "exponential trend fit r_squared (mae)",
            fit_result["r_squared"],
            rule="gt",
            threshold=0.9,
            scenario=scenario,
            seed=7,
        )

    def test_variance_near_zero_at_training_points_grows_away(self, run_dir, vv):
        """B8: predictive variance ~0 at training points, larger when extrapolating far away."""
        x_train = np.linspace(0, 1, 15)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": 2 * x_train + 1}),
            run_dir / "train_processed.txt",
        )
        x_eval = np.concatenate([x_train[:3], [10.0, 20.0]])
        eval_file = _write_processed(pd.DataFrame({"x": x_eval}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x"], "y")
        std_hat = np.array(result["y_std_hat"])
        std_at_train, std_far = std_hat[:3], std_hat[3:]
        scenario = "f(x)=2x+1, N=15; 3 eval points at training sites, 2 far away"
        vv.gate(
            "B8",
            "max std at training points",
            float(std_at_train.max()),
            rule="lt",
            threshold=1e-3,
            scenario=scenario,
            data={
                "x": x_eval,
                "std": std_hat,
                "train_domain": [0.0, 1.0],
                "title": "predictive std: ~0 at training sites, grows far away",
            },
        )
        vv.gate(
            "B8",
            "min far-field std",
            float(std_far.min()),
            rule="gt",
            threshold=float(std_at_train.max()),
            scenario=scenario,
        )


@pytest.mark.analytical
class TestAxisSweep:
    """Category C: Axis Sweep."""

    def test_linear_2d_sweep_slopes_match_analytical(self, run_dir, vv):
        """C1: f(x,y) = 2x + 3y: sweeping x gives slope 2, sweeping y gives slope 3."""
        rng = np.linspace(0, 1, 6)
        xx, yy = np.meshgrid(rng, rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": 2 * x_train + 3 * y_train}),
            run_dir / "train_processed.txt",
        )

        results = evaluate_sumo_along_axes(run_dir, train_file, ["x", "y"], "z", NSAMPLESPERVAR=11)

        slope_x = np.polyfit(results["x"]["x"], results["x"]["y_hat"], 1)[0]
        slope_y = np.polyfit(results["y"]["x"], results["y"]["y_hat"], 1)[0]
        # no cut_values: the sweep holds the OTHER variable at the dataset mean
        # (0.5 for linspace(0,1,6)); the reference lines below plot f at that cut
        sweep_x, sweep_y = results["x"], results["y"]
        xs = np.array(sweep_x["x"])
        ys = np.array(sweep_y["x"])
        scenario = "f(x,y)=2x+3y, 6x6 training grid, 11-point sweeps at dataset-mean cut"
        vv.gate(
            "C1",
            "slope along x",
            float(slope_x),
            rule="rel",
            reference=2.0,
            threshold=0.05,
            scenario=scenario,
            data={
                "sweeps": [
                    {
                        "axis": "x",
                        "x": xs,
                        "predicted": sweep_x["y_hat"],
                        "slope_obs": float(slope_x),
                        "slope_ref": 2.0,
                        **_curve(lambda x: 2 * x + 1.5, xs.min(), xs.max()),
                    },
                    {
                        "axis": "y",
                        "x": ys,
                        "predicted": sweep_y["y_hat"],
                        "slope_obs": float(slope_y),
                        "slope_ref": 3.0,
                        **_curve(lambda y: 3 * y + 1.0, ys.min(), ys.max()),
                    },
                ],
                "title": "linear f(x,y)=2x+3y axis sweeps",
            },
        )
        vv.gate(
            "C1",
            "slope along y",
            float(slope_y),
            rule="rel",
            reference=3.0,
            threshold=0.05,
            scenario=scenario,
        )

    def test_sinusoidal_sweep_rmse_within_tolerance(self, run_dir, vv):
        """C2: f(x,y) = sin(x) + y: sweep along x (y fixed) should capture the oscillation."""
        x_rng = np.linspace(0, 2 * np.pi, 12)
        y_rng = np.linspace(0, 1, 12)
        xx, yy = np.meshgrid(x_rng, y_rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": np.sin(x_train) + y_train}),
            run_dir / "train_processed.txt",
        )
        y_cut = 0.5
        results = evaluate_sumo_along_axes(
            run_dir,
            train_file,
            ["x", "y"],
            "z",
            # cut_values must cover every input var (funs_data_processing.py:242 indexes it
            # by all of input_vars) - "x"'s entry is irrelevant since it's the swept axis and
            # gets overwritten by the linspace, but the key must still be present.
            cut_values={"x": 0.0, "y": y_cut},
            NSAMPLESPERVAR=15,
        )

        x_swept = np.array(results["x"]["x"])
        expected = np.sin(x_swept) + y_cut
        vv.gate(
            "C2",
            "sweep rmse",
            _rmse(expected, results["x"]["y_hat"]),
            rule="lt",
            threshold=0.1,
            scenario="f(x,y)=sin(x)+y swept along x at y=0.5, 15 sweep points",
            data={
                "sweeps": [
                    {
                        "axis": "x",
                        "x": x_swept,
                        "predicted": results["x"]["y_hat"],
                        **_curve(lambda x: np.sin(x) + y_cut, x_swept.min(), x_swept.max()),
                    }
                ],
                "title": "sinusoidal sweep f(x,y)=sin(x)+y at cut y=0.5",
            },
        )

    def test_custom_cut_values_match_analytical(self, run_dir, vv):
        """C3: with a non-default cut value, sweep predictions should match f(x, cut_y)."""
        rng = np.linspace(0, 1, 6)
        xx, yy = np.meshgrid(rng, rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": 2 * x_train + 3 * y_train}),
            run_dir / "train_processed.txt",
        )
        custom_cut_y = 0.2  # deliberately not the data mean (0.5)

        results = evaluate_sumo_along_axes(
            run_dir,
            train_file,
            ["x", "y"],
            "z",
            cut_values={"x": 0.0, "y": custom_cut_y},
            NSAMPLESPERVAR=9,
        )

        x_swept = np.array(results["x"]["x"])
        expected = 2 * x_swept + 3 * custom_cut_y
        vv.gate(
            "C3",
            "custom-cut sweep",
            np.asarray(results["x"]["y_hat"], dtype=float),
            rule="allclose",
            reference=expected,
            threshold=0.05,
            scenario="f(x,y)=2x+3y swept along x at custom cut y=0.2, 9 points",
            data={
                "sweeps": [
                    {
                        "axis": "x",
                        "x": x_swept,
                        "predicted": results["x"]["y_hat"],
                        **_curve(
                            lambda x: 2 * x + 3 * custom_cut_y,
                            x_swept.min(),
                            x_swept.max(),
                        ),
                    }
                ],
                "title": "linear sweep f(x,y)=2x+3y at custom cut y=0.2",
            },
        )


@pytest.mark.analytical
class TestGridEvaluation:
    """Category D: Grid Evaluation."""

    def test_grid_evaluation_linear_2d(self, run_dir, vv):
        """D1: f(x,y) = x + y: predictions on a small 2D grid should match analytically.

        We compare the *set* of predicted values against the *set* of analytically
        expected values (both sorted) rather than positional (x, y) -> z alignment:
        `evaluate_sumo_on_grid`'s 2D reshape/transpose logic is explicitly flagged
        as uncertain in its own source comments ("Why???") for some variable
        orderings, so asserting on element ordering would couple this test to that
        unresolved implementation detail rather than to surrogate correctness.
        """
        rng = np.linspace(0, 1, 6)
        xx, yy = np.meshgrid(rng, rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": x_train + y_train}),
            run_dir / "train_processed.txt",
        )

        NSAMPLESPERVAR = 4
        results = evaluate_sumo_on_grid(
            run_dir,
            train_file,
            grid_vars=["x", "y"],
            input_vars=["x", "y"],
            response_var="z",
            NSAMPLESPERVAR=NSAMPLESPERVAR,
        )

        z_grid = np.array(results["z"])
        assert z_grid.shape == (NSAMPLESPERVAR, NSAMPLESPERVAR)

        x_vals = np.array(results["x"])
        y_vals = np.array(results["y"])
        z_sorted = np.sort(z_grid.ravel())
        expected_sorted = np.sort(x_vals + y_vals)
        vv.gate(
            "D1",
            "grid values vs analytical (sorted)",
            z_sorted,
            rule="allclose",
            reference=expected_sorted,
            threshold=0.05,
            scenario="f=x+y on a 4x4 grid; sorted-set comparison (see D5 for orientation)",
            data={
                "x": x_vals,
                "y": y_vals,
                "z": z_grid,
                "expected": x_vals + y_vals,
                "title": "linear grid evaluation f=x+y",
            },
        )

    def test_grid_evaluation_quadratic_2d(self, run_dir, vv):
        """D2: f(x,y) = x^2 + y^2: same sorted-set comparison as D1, looser tolerance."""
        rng = np.linspace(-1, 1, 8)
        xx, yy = np.meshgrid(rng, rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": x_train**2 + y_train**2}),
            run_dir / "train_processed.txt",
        )

        NSAMPLESPERVAR = 5
        results = evaluate_sumo_on_grid(
            run_dir,
            train_file,
            grid_vars=["x", "y"],
            input_vars=["x", "y"],
            response_var="z",
            NSAMPLESPERVAR=NSAMPLESPERVAR,
        )

        z_grid = np.array(results["z"])
        x_vals, y_vals = np.array(results["x"]), np.array(results["y"])
        z_sorted = np.sort(z_grid.ravel())
        expected_sorted = np.sort(x_vals**2 + y_vals**2)
        vv.gate(
            "D2",
            "grid rmse vs analytical (sorted)",
            _rmse(expected_sorted, z_sorted),
            rule="lt",
            threshold=0.05,
            scenario="f=x^2+y^2 on a 5x5 grid; sorted-set comparison",
            data={
                "x": x_vals,
                "y": y_vals,
                "z": z_grid,
                "expected": x_vals**2 + y_vals**2,
                "title": "quadratic grid evaluation f=x^2+y^2",
            },
        )

    def test_grid_dimension_consistency(self, run_dir):
        """D3: NSAMPLESPERVAR=10 with 2 grid vars -> output shape (10, 10)."""
        rng = np.linspace(0, 1, 6)
        xx, yy = np.meshgrid(rng, rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": x_train + y_train}),
            run_dir / "train_processed.txt",
        )

        results = evaluate_sumo_on_grid(
            run_dir,
            train_file,
            grid_vars=["x", "y"],
            input_vars=["x", "y"],
            response_var="z",
            NSAMPLESPERVAR=10,
        )
        assert np.array(results["z"]).shape == (10, 10)

    def test_grid_with_fixed_non_grid_variable(self, run_dir, vv):
        """D4: 3 inputs, 2 grid vars + 1 fixed var - the fixed var stays at its cut value."""
        rng = np.linspace(0, 1, 5)
        xx, yy, zz = np.meshgrid(rng, rng, rng)
        x_train, y_train, z_train = xx.ravel(), yy.ravel(), zz.ravel()
        train_file = _write_processed(
            pd.DataFrame(
                {
                    "x": x_train,
                    "y": y_train,
                    "z": z_train,
                    "w": x_train + y_train + z_train,
                }
            ),
            run_dir / "train_processed.txt",
        )
        fixed_z = 0.3

        results = evaluate_sumo_on_grid(
            run_dir,
            train_file,
            grid_vars=["x", "y"],
            input_vars=["x", "y", "z"],
            response_var="w",
            # cut_values must cover every input var (funs_evaluate.py:350 indexes it by all
            # of input_vars) - "x"/"y" entries are irrelevant since they're grid vars and get
            # overwritten by the grid linspace, but the keys must still be present.
            cut_values={"x": 0.0, "y": 0.0, "z": fixed_z},
            NSAMPLESPERVAR=4,
        )

        vv.gate(
            "D4",
            "fixed variable pinned at cut value",
            np.asarray(results["z"], dtype=float),
            rule="allclose",
            reference=np.full(np.shape(results["z"]), fixed_z),
            threshold=1e-9,
            scenario="3 inputs, x/y on a 4x4 grid, z held fixed at 0.3",
        )

    def test_grid_reshape_matches_positionally_for_asymmetric_case(self, run_dir, vv):
        """D5: element-wise check of the grid reshape/transpose, using an asymmetric
        domain (different range per axis) and an asymmetric function (f(x,y) != f(y,x))
        so a row/column transpose bug can't hide behind a value coincidence.

        D1/D2 above intentionally use a *sorted-set* comparison to route around the
        reshape code's own "Why???" comment (funs_evaluate.py) about why the XY/YX
        branch needs a reversed reshape - but with their symmetric domains and
        symmetric functions (x+y, x^2+y^2), a transpose bug leaves the sorted set of
        values unchanged, so they can't actually catch one. This test pins down the
        orientation directly: empirically (see scratchpad diagnostic), for 2 grid vars
        that are also the first 2 input vars, `results[response][j][i] == f(x_lin[i],
        y_lin[j])` - i.e. rows index the *second* grid var, columns the *first*.
        """
        x_rng = np.linspace(0, 1, 6)
        y_rng = np.linspace(0, 2, 6)
        xx, yy = np.meshgrid(x_rng, y_rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": 2 * x_train + 5 * y_train}),
            run_dir / "train_processed.txt",
        )

        N = 5
        results = evaluate_sumo_on_grid(
            run_dir,
            train_file,
            grid_vars=["x", "y"],
            input_vars=["x", "y"],
            response_var="z",
            NSAMPLESPERVAR=N,
        )

        x_lin = np.linspace(x_train.min(), x_train.max(), N)
        y_lin = np.linspace(y_train.min(), y_train.max(), N)
        expected = np.array([[2 * x + 5 * y for x in x_lin] for y in y_lin])
        vv.gate(
            "D5",
            "element-wise grid reshape",
            np.asarray(results["z"], dtype=float),
            rule="allclose",
            reference=expected,
            threshold=0.1,
            scenario="asymmetric f=2x+5y on a 5x5 grid; positional orientation check",
            data={
                "x": np.array(results["x"]),
                "y": np.array(results["y"]),
                "z": np.array(results["z"]),
                "expected": expected,
                "title": "grid orientation check f=2x+5y (asymmetric)",
            },
        )


@pytest.mark.analytical
class TestCrossValidation:
    """Category E: Cross-Validation."""

    def test_manual_crossvalidation_prediction_interval_coverage(self, run_dir, vv):
        """E3: ~95% of held-out points should fall within y_hat +/- 1.96*std_hat.

        Uses the small-N regime typical of this test suite, so the observed coverage
        won't hit exactly 95% - a generous lower bound avoids flakiness while still
        being a meaningful check (not trivially satisfied).
        """
        x_train = np.linspace(0, 1, 40)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": x_train**2}),
            run_dir / "train_processed.txt",
        )

        cv = evaluate_sumo_manual_crossvalidation(
            run_dir, train_file, ["x"], "y", N_CROSS_VALIDATION=5
        )
        obs = np.array(cv["y"])
        pred = np.array(cv["y_hat"])
        std = np.array(cv["y_std_hat"])

        within_interval = np.abs(obs - pred) <= 1.96 * std + 1e-9
        coverage = within_interval.mean()
        vv.gate(
            "E3",
            "95% prediction-interval coverage",
            float(coverage),
            rule="ge",
            threshold=0.7,
            scenario="f(x)=x^2, N=40; manual 5-fold CV held-out points within "
            "y_hat +/- 1.96*std_hat",
            data={
                "observed_samples": obs,
                "predicted": pred,
                "std": std,
                "coverage": float(coverage),
            },
        )


@pytest.mark.analytical
class TestUqPropagation:
    """Category F: UQ Propagation via the real `/manual_uq_propagation_with_uncertainty`
    pathway (`_manual_uq_propagate`, see module docstring for why not `propagate_uq`)."""

    def test_linear_normal_uq_propagation_matches_analytical(self, run_dir, vv):
        """F1: f(x) = 2x+1, x ~ N(0,1) => y ~ N(1, 4): output mean ~ 1, std ~ 2."""
        x_train = np.linspace(-4, 4, 40)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": 2 * x_train + 1}),
            run_dir / "train_processed.txt",
        )

        samples = _manual_uq_propagate(
            run_dir,
            train_file,
            ["x"],
            "y",
            distributions={"x": {"distribution": "normal", "mean": 0.0, "std": 1.0}},
            num_samples=500,
        )
        scenario = "f(x)=2x+1 surrogate; x~N(0,1) => y~N(1,4); 500 samples, seed=42"
        ax = np.linspace(float(samples.min()), float(samples.max()), 200)
        vv.gate(
            "F1",
            "propagated mean",
            float(samples.mean()),
            rule="close",
            reference=1.0,
            threshold=0.3,
            scenario=scenario,
            seed=42,
            data={
                **_hist(samples),
                "analytic_x": ax,
                "analytic_pdf": stats.norm.pdf(ax, loc=1.0, scale=2.0),
                "analytic_label": "analytical y ~ N(1, 4)",
                "title": "linear UQ, normal input: f=2x+1, x~N(0,1)",
            },
        )
        vv.gate(
            "F1",
            "propagated std",
            float(samples.std()),
            rule="close",
            reference=2.0,
            threshold=0.3,
            scenario=scenario,
            seed=42,
        )

    def test_linear_uniform_uq_propagation_matches_analytical(self, run_dir, vv):
        """F2: f(x) = 2x+1, x ~ U(-3,3) => y ~ U(-5,7): mean ~ 1, std ~ sqrt(12).

        Previously excluded (uniform inputs were assumed unsupported) - closed now that
        the suite targets the real pathway, which does support uniform distributions.
        """
        x_train = np.linspace(-4, 4, 40)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": 2 * x_train + 1}),
            run_dir / "train_processed.txt",
        )

        samples = _manual_uq_propagate(
            run_dir,
            train_file,
            ["x"],
            "y",
            distributions={"x": {"distribution": "uniform", "min": -3.0, "max": 3.0}},
            num_samples=500,
        )
        scenario = "f(x)=2x+1 surrogate; x~U(-3,3) => y~U(-5,7); 500 samples, seed=42"
        ax = np.linspace(float(samples.min()), float(samples.max()), 200)
        vv.gate(
            "F2",
            "propagated mean",
            float(samples.mean()),
            rule="close",
            reference=1.0,
            threshold=0.3,
            scenario=scenario,
            seed=42,
            data={
                **_hist(samples),
                "analytic_x": ax,
                "analytic_pdf": stats.uniform.pdf(ax, loc=-5.0, scale=12.0),
                "analytic_label": "analytical y ~ U(-5, 7)",
                "title": "linear UQ, uniform input: f=2x+1, x~U(-3,3)",
            },
        )
        vv.gate(
            "F2",
            "propagated std",
            float(samples.std()),
            rule="close",
            reference=np.sqrt(12),
            threshold=0.4,
            scenario=scenario,
            seed=42,
        )

    def test_quadratic_uq_propagation_matches_chi_square(self, run_dir, vv):
        """F3: f(x) = x^2, x ~ N(0,1) => y ~ chi-square(1): mean ~ 1, var ~ 2."""
        x_train = np.linspace(-4, 4, 60)
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": x_train**2}),
            run_dir / "train_processed.txt",
        )

        samples = _manual_uq_propagate(
            run_dir,
            train_file,
            ["x"],
            "y",
            distributions={"x": {"distribution": "normal", "mean": 0.0, "std": 1.0}},
            num_samples=3000,
        )
        scenario = "f(x)=x^2 surrogate; x~N(0,1) => y~chi-square(1); 3000 samples, seed=42"
        ax = np.linspace(0.0, float(samples.max()), 200)
        vv.gate(
            "F3",
            "propagated mean",
            float(samples.mean()),
            rule="close",
            reference=1.0,
            threshold=0.25,
            scenario=scenario,
            seed=42,
            data={
                **_hist(samples),
                "analytic_x": ax,
                "analytic_pdf": stats.chi2.pdf(ax, df=1),
                "analytic_label": "analytical y ~ chi-square(1)",
                "title": "quadratic UQ, normal input: f=x^2, x~N(0,1)",
            },
        )
        vv.gate(
            "F3",
            "propagated variance",
            float(samples.var()),
            rule="close",
            reference=2.0,
            threshold=0.6,
            scenario=scenario,
            seed=42,
        )

    def test_multi_input_uq_propagation_matches_analytical(self, run_dir, vv):
        """F5: f(x,y) = x+y, x,y ~ N(0,1) iid => y ~ N(0, sqrt(2))."""
        rng = np.linspace(-4, 4, 15)
        xx, yy = np.meshgrid(rng, rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": x_train + y_train}),
            run_dir / "train_processed.txt",
        )

        samples = _manual_uq_propagate(
            run_dir,
            train_file,
            ["x", "y"],
            "z",
            distributions={
                "x": {"distribution": "normal", "mean": 0.0, "std": 1.0},
                "y": {"distribution": "normal", "mean": 0.0, "std": 1.0},
            },
            num_samples=800,
        )
        scenario = "f(x,y)=x+y surrogate; x,y~N(0,1) iid => z~N(0,2); 800 samples, seed=42"
        ax = np.linspace(float(samples.min()), float(samples.max()), 200)
        vv.gate(
            "F5",
            "propagated mean",
            float(samples.mean()),
            rule="close",
            reference=0.0,
            threshold=0.2,
            scenario=scenario,
            seed=42,
            data={
                **_hist(samples),
                "analytic_x": ax,
                "analytic_pdf": stats.norm.pdf(ax, loc=0.0, scale=np.sqrt(2)),
                "analytic_label": "analytical z ~ N(0, 2)",
                "title": "multi-input UQ: f=x+y, x,y~N(0,1)",
            },
        )
        vv.gate(
            "F5",
            "propagated std",
            float(samples.std()),
            rule="close",
            reference=np.sqrt(2),
            threshold=0.3,
            scenario=scenario,
            seed=42,
        )

    def test_undersampled_oscillation_uncertainty_is_underestimated(self, run_dir, vv):
        """F6: documents a real, verified miscalibration rather than assuming the
        intuitive-but-false opposite.

        Two earlier versions of this test assumed "sparser training -> larger propagated
        uncertainty" and both failed empirically:
        - with a *linear* f(x): a GP interpolates a line almost exactly from a handful of
          bracketing points, so sparse vs. dense training barely changed std_hat at all
          (propagated std ~1.967 in both cases).
        - with f(x) = sin(x) and N=5 training points: propagated std was *lower* for the
          sparse case (~0.52) than the dense one (~0.65), the opposite of the assumption.

        A direct diagnostic (bypassing the propagation pipeline) explains why: with only
        N=5 points over [-4, 4], surfpack's Kriging fit is badly wrong (e.g. at x=3.5,
        predicts 0.030 vs. true sin(3.5)=-0.351, error 0.38 - about 38% of the function's
        amplitude) yet reports almost no predictive uncertainty there (std_hat=0.0039).
        With N=60 points the fit is exact and std_hat is ~0. So undersampling here shows
        up as a *biased, damped* prediction with a deceptively tight (not wide) confidence
        band - not as legitimately larger error bars. That is a real product-relevant
        limitation of the underlying surrogate's uncertainty estimate for non-monotonic
        responses, not a test artifact, so this test asserts *that* behavior directly:
        predictive std stays small even while prediction error is large.
        """
        x_train = np.linspace(-4, 4, 5)  # deliberately too sparse to resolve one sine period
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": np.sin(x_train)}),
            run_dir / "train_processed.txt",
        )
        x_eval = np.linspace(-3.5, 3.5, 9)
        eval_file = _write_processed(pd.DataFrame({"x": x_eval}), run_dir / "eval.txt")

        result = evaluate_sumo(run_dir, train_file, eval_file, ["x"], "y")
        pred, std = np.array(result["y_hat"]), np.array(result["y_std_hat"])
        expected = np.sin(x_eval)

        scenario = "f=sin(x), N=5 over [-4,4] (undersampled); large error, tiny std_hat"
        vv.gate(
            "F6",
            "rmse vs analytical (expected large)",
            _rmse(expected, pred),
            rule="gt",
            threshold=0.2,
            # the fit is genuinely bad under this undersampling
            scenario=scenario,
            data={
                "x": x_eval,
                "reference": expected,
                "predicted": pred,
                "std": std,
                "title": "undersampled sine: large error, deceptively tight band",
            },
        )
        vv.gate(
            "F6",
            "max reported predictive std",
            float(std.max()),
            rule="lt",
            threshold=0.01,
            # yet the surrogate reports almost no uncertainty about it
            scenario=scenario,
        )

    def test_mixed_distributions_uq_propagation_matches_analytical(self, run_dir, vv):
        """F7: f(x,y) = x+y, x ~ N(0,1), y ~ U(-1,1), independent =>
        Var(z) = Var(x) + Var(y) = 1 + 1/3 = 4/3, mean ~ 0, std ~ sqrt(4/3).

        Previously excluded (mixed-distribution inputs were assumed unsupported) - closed
        now that the suite targets the real pathway: `create_manual_uq_samples` samples
        each input variable's distribution independently, so per-variable distribution
        types were never actually coupled the way the old exclusion rationale implied.
        """
        x_rng = np.linspace(-4, 4, 15)
        y_rng = np.linspace(-2, 2, 15)
        xx, yy = np.meshgrid(x_rng, y_rng)
        x_train, y_train = xx.ravel(), yy.ravel()
        train_file = _write_processed(
            pd.DataFrame({"x": x_train, "y": y_train, "z": x_train + y_train}),
            run_dir / "train_processed.txt",
        )

        samples = _manual_uq_propagate(
            run_dir,
            train_file,
            ["x", "y"],
            "z",
            distributions={
                "x": {"distribution": "normal", "mean": 0.0, "std": 1.0},
                "y": {"distribution": "uniform", "min": -1.0, "max": 1.0},
            },
            num_samples=800,
        )
        scenario = (
            "f(x,y)=x+y surrogate; x~N(0,1), y~U(-1,1) => z mean 0, var 4/3; 800 samples, seed=42"
        )
        ax = np.linspace(float(samples.min()), float(samples.max()), 200)
        # z = x + y density: integral of phi(t) * 1/2 on [z-1, z+1]
        analytic_pdf = (stats.norm.cdf(ax + 1.0) - stats.norm.cdf(ax - 1.0)) / 2.0
        vv.gate(
            "F7",
            "propagated mean",
            float(samples.mean()),
            rule="close",
            reference=0.0,
            threshold=0.25,
            scenario=scenario,
            seed=42,
            data={
                **_hist(samples),
                "analytic_x": ax,
                "analytic_pdf": analytic_pdf,
                "analytic_label": "analytical density of N(0,1)+U(-1,1)",
                "title": "mixed-distribution UQ: f=x+y, x~N(0,1), y~U(-1,1)",
            },
        )
        vv.gate(
            "F7",
            "propagated std",
            float(samples.std()),
            rule="close",
            reference=np.sqrt(4 / 3),
            threshold=0.3,
            scenario=scenario,
            seed=42,
        )


@pytest.mark.analytical
class TestHandleUqConvergence:
    """T67kb verification-suite acceptance (issue #81): the propagated distribution
    `SuMo.uq_convergence_curve` reports at each training-sample size IS real
    propagation, because it converges to the closed-form answer.

    Each size refits the surrogate on that many rows and pushes the SAME stated
    Gaussian through the refit. A linear QoI with a normal input has an analytic
    answer (f = 2x+1, x ~ N(0,1) => y ~ N(1, 4)); `sin` is the weaker nonlinear
    companion, checked against direct Monte-Carlo in numpy. Acceptance: the
    percentiles at the full training set land on that truth, and the error at the
    smallest size is markedly worse. The wild small-N tails are the expected
    shape of this instrument (declared distributions reaching further than the
    subset ever covered) and are not censored — which is exactly why they make
    the shrinkage assertion fail loudly if propagation were faked. Determinism
    is not re-tested here (V25sd owns it).

    V&V export (MMVV-75): the acceptance thresholds are ``vv.gate`` calls; the
    curve-shape / ordering guards and the exact app-panel equality (a contract
    test, not a threshold) stay plain asserts.
    """

    TAIL_TOKENS = ("uq_p1", "uq_p5", "uq_median", "uq_p95", "uq_p99")

    def _errors(self, points, reference):
        """Max abs quantile error per point; a point whose every draw failed
        (None metrics) becomes +inf so it can never count as converged."""
        errors = []
        for point in points:
            if point.metrics[self.TAIL_TOKENS[0]] is None:
                errors.append(float("inf"))
                continue
            errors.append(
                max(
                    abs(point.metrics[token] - truth)
                    for token, truth in zip(self.TAIL_TOKENS, reference)
                )
            )
        return errors

    def test_linear_normal_curve_converges_to_analytic_quantiles(self, vv):
        rng = np.random.default_rng(42)
        x = np.linspace(-4.0, 4.0, 60)
        # noise: with a noiseless line even 6 points fit exactly and the
        # shrinkage assertion would have nothing to bite on
        y = 2.0 * x + 1.0 + rng.normal(0.0, 0.3, x.size)
        curve = fit(pd.DataFrame({"x": x, "y": y}), ["x"], "y").uq_convergence_curve(
            distributions={"x": DistributionSpec("normal", mean=0.0, std=1.0)},
            convergence_steps=[6, 33, 60],
            num_samples=2000,
            seed=42,
        )
        assert [point.n_samples for point in curve.points] == [6, 33, 60]

        reference = stats.norm.ppf([0.01, 0.05, 0.50, 0.95, 0.99], loc=1.0, scale=2.0)
        errors = self._errors(curve.points, reference)
        scenario = "f=2x+1 (noisy), x~N(0,1); max |quantile error| vs analytic N(1,4), seed=42"
        vv.gate(
            "UQCV-LIN",
            "quantile error at full training size",
            errors[-1],
            rule="lt",
            threshold=0.5,
            scenario=scenario,
            seed=42,
            data={
                "n": [point.n_samples for point in curve.points],
                "rmse": errors,
                "ylabel": "max |quantile error|",
                "title": "linear UQ curve: quantile error vs training size (vs N(1,4))",
            },
        )
        vv.gate(
            "UQCV-LIN",
            "quantile error shrinks with N",
            errors[-1],
            rule="lt",
            threshold=errors[0],
            scenario=scenario,
            seed=42,
        )

    def test_sinusoidal_curve_error_shrinks_with_training_size(self, vv):
        x = np.linspace(-4.0, 4.0, 60)
        curve = fit(pd.DataFrame({"x": x, "y": np.sin(x)}), ["x"], "y").uq_convergence_curve(
            distributions={"x": DistributionSpec("normal", mean=0.0, std=1.0)},
            convergence_steps=[6, 33, 60],
            num_samples=2000,
            seed=7,
        )
        truth_pool = np.sin(np.random.default_rng(0).normal(0.0, 1.0, 200_000))
        reference = np.percentile(truth_pool, [1, 5, 50, 95, 99])
        errors = self._errors(curve.points, reference)

        last = curve.points[-1].metrics
        raw = [last[token] for token in self.TAIL_TOKENS]
        assert all(value is not None for value in raw), "a dead point is not ordered"
        quantiles = [value for value in raw if value is not None]
        assert quantiles == sorted(quantiles), "reported percentiles must be ordered"

        scenario = "f=sin(x), x~N(0,1); max |percentile error| vs direct Monte-Carlo, seed=7"
        vv.gate(
            "UQCV-SIN",
            "percentile error at full training size",
            errors[-1],
            rule="lt",
            threshold=0.2,
            scenario=scenario,
            seed=7,
            data={
                "n": [point.n_samples for point in curve.points],
                "rmse": errors,
                "ylabel": "max |percentile error|",
                "title": "sinusoidal UQ curve: percentile error vs training size",
            },
        )
        vv.gate(
            "UQCV-SIN",
            "percentile error shrinks with N",
            errors[-1],
            rule="lt",
            threshold=errors[0],
            scenario=scenario,
            seed=7,
        )

    def test_full_sample_point_equals_the_app_panel_number(self):
        """§C's rationale for the `n_histograms=100` default: the curve's last
        point is what `summarize_uncertainty` reports for the whole training set
        TODAY — a convergence curve inside an app ends at the number the app's
        UQ panel shows. The defaults matched by construction, but nothing
        asserted the EQUALITY, so drift in either path would silently break the
        promise. Both pipelines are seeded and deterministic, so this asserts
        exactness, not tolerance.
        """
        rng = np.random.default_rng(42)
        x = np.linspace(-4.0, 4.0, 60)
        y = 2.0 * x + 1.0 + rng.normal(0.0, 0.3, x.size)
        handle = fit(pd.DataFrame({"x": x, "y": y}), ["x"], "y")
        spec = {"x": DistributionSpec("normal", mean=0.0, std=1.0)}
        curve = handle.uq_convergence_curve(
            distributions=spec, convergence_steps=[60], num_samples=2000, seed=42
        )
        panel = summarize_uncertainty(
            handle.sample_uncertainty(
                distributions=spec,
                num_samples=2000,
                n_histograms=100,
                seed=42,
            )
        )
        metrics = curve.points[0].metrics
        for token, value in (
            ("uq_mean", panel.mean),
            ("uq_std", panel.std),
            ("uq_p1", panel.p1),
            ("uq_p5", panel.p5),
            ("uq_median", panel.median),
            ("uq_p95", panel.p95),
            ("uq_p99", panel.p99),
            ("uq_skew", panel.skew),
            ("uq_kurt", panel.kurt),
        ):
            assert metrics[token] == pytest.approx(value), f"{token} off panel"
        handle.close()
