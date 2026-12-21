"""Gate recorder: structured V&V gate records that ARE the pytest assertions.

Design rule (MMVV-75): the export wraps the existing suite, it never
re-implements it. :meth:`GateRecorder.gate` evaluates its ``rule`` and raises
``AssertionError`` on violation exactly like the bare ``assert`` it replaces —
recording a gate and asserting it are the same operation, so a threshold can
never drift between "what the test checks" and "what the bundle reports".

The collected records (plus per-test outcomes captured by the plugin) are what
``--vv-export`` serializes; see ``plugin.py`` and ``docs/VV_RESULTS_EXPORT.md``.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np

#: Comparison rules understood by :meth:`GateRecorder.gate`. ``threshold`` is
#: the numeric bound (or tolerance, for ``close``/``rel``/``allclose``).
RULES = frozenset(
    {
        "lt",
        "le",
        "gt",
        "ge",
        "close",
        "rel",
        "allclose",
        "le_all",
        "ge_all",
        "equals",
        "finite",
        "positive",
        "decreasing",
        "increasing",
    }
)


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy/tuple values to plain JSON-safe Python.

    Non-finite floats become ``None`` (JSON has no NaN/Infinity token that
    every consumer agrees on; the gate's rule/observed pair already tells the
    story).
    """
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.floating):
        value = float(value)
    elif isinstance(value, np.integer):
        value = int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def to_jsonable(value: Any) -> Any:
    """Public alias of the bundle-serialization converter."""
    return _jsonable(value)


def _check(rule: str, observed: Any, reference: Any, threshold: Any) -> None:
    """Apply ``rule``; raise ``AssertionError`` on violation."""
    if rule == "lt":
        assert float(observed) < float(threshold), (
            f"expected {observed!r} < {threshold!r}"
        )
    elif rule == "le":
        assert float(observed) <= float(threshold), (
            f"expected {observed!r} <= {threshold!r}"
        )
    elif rule == "gt":
        assert float(observed) > float(threshold), (
            f"expected {observed!r} > {threshold!r}"
        )
    elif rule == "ge":
        assert float(observed) >= float(threshold), (
            f"expected {observed!r} >= {threshold!r}"
        )
    elif rule == "close":
        assert abs(float(observed) - float(reference)) <= float(threshold), (
            f"expected |{observed!r} - {reference!r}| <= {threshold!r}"
        )
    elif rule == "rel":
        assert abs(float(observed) - float(reference)) <= float(threshold) * abs(
            float(reference)
        ), f"expected {observed!r} within rel {threshold!r} of {reference!r}"
    elif rule == "allclose":
        np.testing.assert_allclose(
            np.asarray(observed, dtype=float),
            np.asarray(reference, dtype=float),
            atol=float(threshold),
            rtol=0.0,
        )
    elif rule == "le_all":
        assert np.all(np.asarray(observed, dtype=float) <= threshold), (
            f"expected all of {observed!r} <= {threshold!r}"
        )
    elif rule == "ge_all":
        assert np.all(np.asarray(observed, dtype=float) >= threshold), (
            f"expected all of {observed!r} >= {threshold!r}"
        )
    elif rule == "equals":
        assert observed == reference, f"expected {observed!r} == {reference!r}"
    elif rule == "finite":
        assert np.all(np.isfinite(np.asarray(observed, dtype=float))), (
            f"expected all values of {observed!r} finite"
        )
    elif rule == "positive":
        assert np.all(np.asarray(observed, dtype=float) > 0), (
            f"expected all values of {observed!r} > 0"
        )
    elif rule == "decreasing":
        seq = [float(v) for v in observed]
        assert all(a > b for a, b in pairwise(seq)), (
            f"expected strictly decreasing sequence, got {seq!r}"
        )
    elif rule == "increasing":
        seq = [float(v) for v in observed]
        assert all(a < b for a, b in pairwise(seq)), (
            f"expected strictly increasing sequence, got {seq!r}"
        )
    else:
        raise ValueError(f"unknown V&V gate rule {rule!r} (known: {sorted(RULES)})")


class GateRecorder:
    """Per-test facade injected as the ``vv`` fixture; appends to a RunCollector."""

    def __init__(self, collector: RunCollector, nodeid: str) -> None:
        self._collector = collector
        self._nodeid = nodeid

    def gate(
        self,
        case: str,
        metric: str,
        observed: Any,
        *,
        rule: str,
        threshold: Any = None,
        reference: Any = None,
        scenario: str = "",
        unit: str | None = None,
        seed: int | None = None,
        data: dict[str, Any] | None = None,
        **extra: Any,
    ) -> None:
        """Record one V&V gate AND assert it (raises ``AssertionError`` on fail).

        ``case`` is the stable report identifier (B2, C1, ISH, SOB-ADD8, ...);
        ``scenario`` one-line human description of the input; ``data`` carries
        optional plot series consumed by ``render.py`` (never re-checked here).
        """
        if rule not in RULES:
            raise ValueError(f"unknown V&V gate rule {rule!r} (known: {sorted(RULES)})")
        error: str | None = None
        try:
            _check(rule, observed, reference, threshold)
        except AssertionError as exc:
            error = str(exc)
        record: dict[str, Any] = {
            "case": case,
            "metric": metric,
            "scenario": scenario,
            "rule": rule,
            "observed": _jsonable(observed),
            "reference": _jsonable(reference),
            "threshold": _jsonable(threshold),
            "passed": error is None,
            "seed": seed,
            "unit": unit,
        }
        if extra:
            record["extra"] = _jsonable(extra)
        self._collector.add_gate(self._nodeid, record, data)
        if error is not None:
            raise AssertionError(
                f"V&V gate {case}/{metric} failed ({rule}): {error}"
            ) from None


class RunCollector:
    """Session-wide store: per-test outcomes + gate records, keyed by nodeid."""

    def __init__(self) -> None:
        #: nodeid -> ordered gate records
        self.gates: dict[str, list[dict[str, Any]]] = {}
        #: nodeid -> last-known plot data (merged across gates of one test)
        self.data: dict[str, dict[str, Any]] = {}
        #: nodeid -> {"outcome": passed|failed|error|skipped}
        self.outcomes: dict[str, dict[str, str]] = {}

    def add_gate(
        self, nodeid: str, record: dict[str, Any], data: dict[str, Any] | None
    ) -> None:
        self.gates.setdefault(nodeid, []).append(record)
        if data:
            merged = self.data.setdefault(nodeid, {})
            overlap = set(merged) & set(data)
            if overlap:
                raise ValueError(
                    f"V&V plot data keys {sorted(overlap)} recorded twice for "
                    f"{nodeid}; merge them into one gate's data payload"
                )
            merged.update(data)

    def set_outcome_max(self, nodeid: str, outcome: str) -> None:
        """Keep the worst outcome seen for ``nodeid`` (error > failed >
        skipped > passed), so teardown 'passed' can never mask a failed call."""
        current = self.outcomes.get(nodeid)
        if current is None:
            self.outcomes[nodeid] = {"outcome": outcome}
        else:
            severity = {"passed": 0, "skipped": 1, "failed": 2, "error": 3}
            if severity[outcome] > severity[current["outcome"]]:
                self.outcomes[nodeid] = {"outcome": outcome}

    def summary(self) -> dict[str, int]:
        counts = {"tests_total": 0, "passed": 0, "failed": 0, "skipped": 0}
        for entry in self.outcomes.values():
            counts["tests_total"] += 1
            outcome = entry["outcome"]
            if outcome == "passed":
                counts["passed"] += 1
            elif outcome == "skipped":
                counts["skipped"] += 1
            else:
                counts["failed"] += 1
        all_gates = [g for gates in self.gates.values() for g in gates]
        counts["gates_total"] = len(all_gates)
        counts["gates_passed"] = sum(1 for g in all_gates if g["passed"])
        return counts
