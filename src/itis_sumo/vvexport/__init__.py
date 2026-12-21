"""V&V results export: deterministic, machine-readable bundles for report renderers.

The analytical V&V gates (docs/verification-validation.md) stay in the pytest
tiers as the authoritative correctness gate. This package adds an *export mode
around* those same tests: each gate records its reference value, observed
value, threshold and rule through :func:`recorder.GateRecorder.gate` (which
asserts in the same call, so the gate cannot weaken), and a pytest run started
with ``--vv-export DIR`` writes a results bundle (JSON + CSV + figures +
provenance) that an external report renderer (Veritas metamodeling V&V report)
consumes. No evaluation logic lives here.

Bundle contract: ``docs/VV_RESULTS_EXPORT.md`` (schema ``SCHEMA_VERSION``).
"""

from itis_sumo.vvexport.provenance import build_provenance
from itis_sumo.vvexport.recorder import GateRecorder, RunCollector, to_jsonable

SCHEMA_VERSION = "1.0"

__all__ = [
    "SCHEMA_VERSION",
    "GateRecorder",
    "RunCollector",
    "build_provenance",
    "to_jsonable",
]
