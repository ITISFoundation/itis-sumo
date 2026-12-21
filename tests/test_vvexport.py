"""Unit tests for the V&V results-export machinery (MMVV-75).

These cover the EXPORT layer only (record-and-assert semantics, bundle
serialization, figure plumbing). The scientific gates themselves live in
tests/test_metamodeling_analytical.py / tests/test_sobol_indices.py.
"""

import json

import numpy as np
import pytest

from itis_sumo.vvexport import plugin, to_jsonable
from itis_sumo.vvexport.recorder import GateRecorder, RunCollector

pytestmark = pytest.mark.unit


def _collector_with_gate(
    observed=0.5,
    rule="lt",
    threshold=1.0,
    reference=0.0,
    seed=None,
    data=None,
):
    collector = RunCollector()
    recorder = GateRecorder(collector, "tests/fake.py::test_x")
    recorder.gate(
        "X1",
        "metric",
        observed,
        rule=rule,
        threshold=threshold,
        reference=reference,
        scenario="synthetic",
        seed=seed,
        data=data,
    )
    return collector


class TestGateRecordAndAssert:
    def test_passing_gate_records_and_does_not_raise(self):
        collector = _collector_with_gate()
        gate = collector.gates["tests/fake.py::test_x"][0]
        assert gate["passed"] is True
        assert gate["rule"] == "lt"
        assert collector.summary()["gates_passed"] == 1

    @pytest.mark.parametrize(
        "rule,observed,reference,threshold",
        [
            ("lt", 2.0, None, 1.0),
            ("le", 2.0, None, 1.0),
            ("gt", 0.5, None, 1.0),
            ("ge", 0.5, None, 1.0),
            ("close", 0.2, 0.0, 0.1),
            ("rel", 1.2, 1.0, 0.1),
            ("allclose", [1.0, 2.5], [1.0, 2.0], 0.1),
            ("le_all", [1.0, 5.0], None, [2.0, 2.0]),
            ("ge_all", [1.0, 5.0], None, [2.0, 2.0]),
            ("equals", 1, 2, None),
            ("finite", [np.nan], None, None),
            ("positive", [1.0, -1.0], None, None),
            ("decreasing", [1.0, 2.0], None, None),
            ("increasing", [2.0, 1.0], None, None),
        ],
    )
    def test_violation_raises_AND_records_failed_gate(
        self, rule, observed, reference, threshold
    ):
        collector = RunCollector()
        recorder = GateRecorder(collector, "tests/fake.py::test_fail")
        with pytest.raises(AssertionError):
            recorder.gate(
                "X", "m", observed, rule=rule, reference=reference, threshold=threshold
            )
        # a violated gate must be BOTH an assertion failure and a recorded
        # passed=false row — the export can never hide a failing gate.
        assert collector.gates["tests/fake.py::test_fail"][0]["passed"] is False

    def test_passing_semantics_for_each_rule(self):
        collector = RunCollector()
        recorder = GateRecorder(collector, "tests/fake.py::test_ok")
        recorder.gate("X", "a", 0.5, rule="lt", threshold=1.0)
        recorder.gate("X", "b", 1.0, rule="le", threshold=1.0)
        recorder.gate("X", "c", 2.0, rule="gt", threshold=1.0)
        recorder.gate("X", "d", 0.05, rule="close", reference=0.0, threshold=0.1)
        recorder.gate("X", "e", 1.05, rule="rel", reference=1.0, threshold=0.1)
        recorder.gate(
            "X", "f", [1.0, 2.0], rule="allclose", reference=[1.0, 2.04], threshold=0.1
        )
        recorder.gate("X", "g", [1.0, 2.0], rule="le_all", threshold=[2.0, 3.0])
        recorder.gate("X", "h", [3.0, 4.0], rule="ge_all", threshold=2.0)
        recorder.gate("X", "i", [1, 2], rule="equals", reference=[1, 2])
        recorder.gate("X", "j", [1.0, 2.0], rule="finite")
        recorder.gate("X", "k", [1.0, 2.0], rule="positive")
        recorder.gate("X", "l", [3.0, 2.0, 1.0], rule="decreasing")
        recorder.gate("X", "m", [1.0, 2.0, 3.0], rule="increasing")
        assert collector.summary()["gates_passed"] == 13

    def test_unknown_rule_raises_value_error(self):
        collector = RunCollector()
        recorder = GateRecorder(collector, "tests/fake.py::test_bad")
        with pytest.raises(ValueError, match="unknown V&V gate rule"):
            recorder.gate("X", "m", 1.0, rule="nope")

    def test_duplicate_plot_data_keys_rejected(self):
        collector = RunCollector()
        recorder = GateRecorder(collector, "tests/fake.py::test_dup")
        recorder.gate("X", "a", 1.0, rule="finite", data={"x": [1.0]})
        with pytest.raises(ValueError, match="recorded twice"):
            recorder.gate("X", "b", 1.0, rule="finite", data={"x": [2.0]})


class TestJsonable:
    def test_conversions(self):
        value = to_jsonable(
            {
                "arr": np.arange(3, dtype=np.float64),
                "f": np.float32(1.5),
                "i": np.int64(7),
                "nan": float("nan"),
                "inf": float("inf"),
                "t": (1, 2),
            }
        )
        assert value == {
            "arr": [0.0, 1.0, 2.0],
            "f": 1.5,
            "i": 7,
            "nan": None,
            "inf": None,
            "t": [1, 2],
        }
        # strict JSON must round-trip the sanitized values
        assert json.loads(json.dumps(value, allow_nan=False)) == value


class TestBundleWriting:
    def test_write_bundle_end_to_end(self, tmp_path):
        collector = _collector_with_gate(
            seed=42, data={"x": np.array([1.0, 2.0]), "title": "synthetic"}
        )
        collector.set_outcome_max("tests/fake.py::test_x", "passed")
        collector.set_outcome_max("tests/fake.py::test_y", "skipped")
        plugin._write_bundle(tmp_path / "bundle", collector, tmp_path)

        bundle = json.loads(
            (tmp_path / "bundle" / "results.json").read_text(encoding="utf-8")
        )
        assert bundle["schema_version"] == "1.0"
        assert bundle["exit_status"] == 0
        assert bundle["summary"]["tests_total"] == 2
        assert bundle["summary"]["gates_passed"] == 1
        assert bundle["provenance"]["engine"]["itis-dakota-version"]
        outcomes = {t["nodeid"]: t["outcome"] for t in bundle["tests"]}
        assert outcomes["tests/fake.py::test_x"] == "passed"
        assert outcomes["tests/fake.py::test_y"] == "skipped"

        # standalone provenance copy must match the embedded one
        standalone = json.loads(
            (tmp_path / "bundle" / "provenance.json").read_text(encoding="utf-8")
        )
        assert standalone == bundle["provenance"]

        csv_text = (tmp_path / "bundle" / "results.csv").read_text(encoding="utf-8")
        assert csv_text.splitlines()[0].startswith("case,metric,scenario")
        assert csv_text.splitlines()[1].startswith("X1,metric")

    def test_failed_gate_flips_exit_status(self, tmp_path):
        collector = RunCollector()
        recorder = GateRecorder(collector, "tests/fake.py::test_fail")
        with pytest.raises(AssertionError):
            recorder.gate("X", "m", 5.0, rule="lt", threshold=1.0)
        collector.set_outcome_max("tests/fake.py::test_fail", "failed")
        plugin._write_bundle(tmp_path / "b", collector, tmp_path)
        bundle = json.loads(
            (tmp_path / "b" / "results.json").read_text(encoding="utf-8")
        )
        assert bundle["exit_status"] == 1
        assert bundle["summary"]["failed"] == 1

    def test_figure_block_without_matplotlib_is_inert(self, tmp_path, monkeypatch):
        # the data half of the bundle must survive a missing renderer
        def boom(*args, **kwargs):
            raise ImportError("no matplotlib here")

        monkeypatch.setattr(plugin, "_figure_block", boom)
        collector = _collector_with_gate()
        plugin._write_bundle(tmp_path / "b", collector, tmp_path)
        assert (tmp_path / "b" / "results.json").exists()


class TestFigureBlock:
    def test_b2_curve_figure_renders_from_recorded_data(self, tmp_path):
        pytest.importorskip("matplotlib")
        collector = RunCollector()
        recorder = GateRecorder(collector, "tests/fake.py::test_fig")
        x = np.linspace(0.0, 1.0, 5)
        recorder.gate(
            "B2",
            "rmse",
            0.001,
            rule="lt",
            threshold=1e-2,
            data={
                "x": x,
                "reference": 2 * x + 1,
                "predicted": 2 * x + 1.001,
                "std": np.full(5, 0.002),
                "title": "synthetic B2",
            },
        )
        block = plugin._figure_block(tmp_path, collector)
        assert block["generated"] is True
        assert block["count"] >= 1
        entry = next(f for f in block["items"] if f["case"] == "B2")
        assert entry["generated"] is True
        assert (tmp_path / entry["file"]).exists()

    def test_broken_data_degrades_not_raises(self, tmp_path):
        # a builder fed wrong-shaped data must degrade to a manifest entry —
        # figures may never break a gating run
        pytest.importorskip("matplotlib")
        collector = RunCollector()
        recorder = GateRecorder(collector, "tests/fake.py::test_broken")
        recorder.gate(
            "B2",
            "rmse",
            0.001,
            rule="lt",
            threshold=1e-2,
            data={"x": [], "title": "no series"},
        )
        block = plugin._figure_block(tmp_path, collector)
        entry = next(f for f in block["items"] if f["case"] == "B2")
        assert entry["generated"] is False
        assert "error" in entry
