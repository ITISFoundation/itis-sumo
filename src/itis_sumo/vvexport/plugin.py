"""pytest plugin: ``--vv-export DIR`` writes a deterministic V&V results bundle.

Registered as a ``pytest11`` entry point, so any pytest run in this project's
environment sees the flag; without the flag the plugin is inert (it still
tracks gate records, writes nothing). With the flag, session finish writes:

    DIR/results.json     — schema v1 contract (gates + outcomes + provenance)
    DIR/results.csv      — flat per-gate table
    DIR/provenance.json  — provenance block standalone
    DIR/figures/*.png    — deterministic figures from recorded series

The gates themselves remain plain pytest assertions (``GateRecorder.gate``
raises on violation), so the CI tiers keep their teeth — the bundle is a
byproduct, never the gate. Contract: docs/VV_RESULTS_EXPORT.md.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from itis_sumo.vvexport import SCHEMA_VERSION, provenance
from itis_sumo.vvexport.recorder import RunCollector

_OUTCOME_SEVERITY = {"passed": 0, "skipped": 1, "failed": 2, "error": 3}

VV_COLLECTOR_KEY = pytest.StashKey["RunCollector"]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("vv-export", "itis-sumo V&V results export")
    group.addoption(
        "--vv-export",
        action="store",
        default=None,
        metavar="DIR",
        help="write a machine-readable V&V results bundle to DIR "
        "(gates, outcomes, provenance, figures) for report renderers",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.stash[VV_COLLECTOR_KEY] = RunCollector()


@pytest.fixture
def vv(request: pytest.FixtureRequest):
    """Record-and-assert V&V gates for this test (see GateRecorder)."""
    from itis_sumo.vvexport.recorder import GateRecorder

    collector: RunCollector = request.config.stash[VV_COLLECTOR_KEY]
    return GateRecorder(collector, request.node.nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report = outcome.get_result()
    collector: RunCollector = item.config.stash[VV_COLLECTOR_KEY]
    if report.when == "call":
        label = report.outcome  # passed | failed | skipped
    elif report.skipped:
        label = "skipped"
    elif report.failed:
        label = "error" if report.when == "setup" else "failed"
    else:
        return
    current = collector.outcomes.get(report.nodeid)
    if (
        current is None
        or _OUTCOME_SEVERITY[label] > _OUTCOME_SEVERITY[current["outcome"]]
    ):
        collector.set_outcome_max(report.nodeid, label)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    export_dir = config.getoption("vv_export")
    if not export_dir:
        return
    collector: RunCollector = config.stash[VV_COLLECTOR_KEY]
    _write_bundle(Path(export_dir), collector, Path(config.rootpath))
    print(f"\n[itis-sumo] V&V results bundle written to {export_dir}")


def _figure_block(export_dir: Path, collector: RunCollector) -> dict[str, Any]:
    try:
        from itis_sumo.vvexport import render
    except ImportError as exc:  # matplotlib missing (docs group not installed)
        return {"generated": False, "reason": str(exc), "items": []}
    try:
        items = render.render_figures(collector, export_dir / "figures")
    except Exception as exc:  # noqa: BLE001 - figures must never break the gate run itself
        return {"generated": False, "reason": f"render failed: {exc!r}", "items": []}
    return {"generated": True, "count": len(items), "items": items}


def _write_bundle(export_dir: Path, collector: RunCollector, repo_root: Path) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = export_dir / "figures"
    if figures_dir.exists():  # stale figures would masquerade as this run's
        shutil.rmtree(figures_dir)

    prov = provenance.build_provenance(export_root=repo_root)
    try:
        figures = _figure_block(export_dir, collector)
    except Exception as exc:  # noqa: BLE001 - the data half must be written regardless
        figures = {"generated": False, "reason": repr(exc), "items": []}

    nodeids = list(collector.outcomes) + [
        n for n in collector.gates if n not in collector.outcomes
    ]
    tests = [
        {
            "nodeid": nodeid,
            "outcome": collector.outcomes.get(nodeid, {}).get("outcome", "unknown"),
            "gates": collector.gates.get(nodeid, []),
        }
        for nodeid in nodeids
    ]
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": prov["generated-at"],
        "provenance": prov,
        "exit_status": int(exitstatus_of(collector)),
        "summary": collector.summary(),
        "figures": figures,
        "tests": tests,
    }
    (export_dir / "results.json").write_text(
        json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (export_dir / "provenance.json").write_text(
        json.dumps(prov, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(export_dir / "results.csv", tests)


def exitstatus_of(collector: RunCollector) -> int:
    """Bundle-level status: 1 iff any recorded test did not pass."""
    return int(
        any(
            entry["outcome"] not in {"passed", "skipped"}
            for entry in collector.outcomes.values()
        )
    )


_CSV_COLUMNS = (
    "case",
    "metric",
    "scenario",
    "unit",
    "rule",
    "reference",
    "threshold",
    "observed",
    "passed",
    "seed",
    "nodeid",
)


def _cell(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ";".join("" if v is None else repr(v) for v in value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value)


def _write_csv(path: Path, tests: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(_CSV_COLUMNS)
        for test in tests:
            for gate in test["gates"]:
                writer.writerow(
                    [
                        gate["case"],
                        gate["metric"],
                        gate["scenario"],
                        _cell(gate["unit"]),
                        gate["rule"],
                        _cell(gate["reference"]),
                        _cell(gate["threshold"]),
                        _cell(gate["observed"]),
                        "true" if gate["passed"] else "false",
                        "" if gate["seed"] is None else gate["seed"],
                        test["nodeid"],
                    ]
                )
