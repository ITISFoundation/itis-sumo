"""Provenance metadata for a V&V results bundle.

Answers "which build produced these numbers?" for the report (mirrors the
Sim4Life-version stamp in Veritas reports): itis-sumo version + commit, the
itis-dakota engine and its pinned wheel matrix, the R5 `interface_cache` shim
state, interpreter/platform, key scientific packages, default seed, timestamp.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

#: The reproducibility-critical wheel set this export is certified against
#: (SPEC §C deps / LINKS). A bundle produced off this set is still valid but
#: must be treated as a different provenance class by consumers.
WHEEL_MATRIX = {
    "itis-dakota": "6.24.13",
    "cp_range": "cp312-cp314",
    "engine": "Dakota 6.24",
    "r5_interface_cache_shim": "shimmed in-repo (config/funs_create_dakota_conf.py)",
    "source": "PyPI + uv.lock (see SPEC §C deps)",
}

_PACKAGE_VERSIONS = (
    "itis-sumo",
    "itis-dakota",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "pydantic",
    "matplotlib",
    "pytest",
)


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _git_state(root: Path) -> dict[str, str]:
    def _git(*args: str) -> str:
        try:
            proc = subprocess.run(  # noqa: PLW1510 - returncode inspected below
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return "unknown"
        if proc.returncode != 0:
            return "unknown"
        return proc.stdout.strip()

    if not (root / ".git").exists():
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": "true" if _git("status", "--porcelain") else "false",
    }


def _interface_cache_shim_active() -> bool:
    """True iff the R5 shim is importable (it is applied to every conf)."""
    try:
        from itis_sumo.config.funs_create_dakota_conf import (
            add_r5_interface_cache_workaround,
        )
    except ImportError:
        return False
    return callable(add_r5_interface_cache_workaround)


def build_provenance(export_root: Path | None = None) -> dict[str, object]:
    """Collect the provenance block for the bundle.

    ``export_root`` hints where the itis-sumo checkout lives (bundle runs from
    an unusual cwd); the package's own file location is the fallback.
    """
    candidates = []
    if export_root is not None:
        candidates.append(export_root)
    candidates.extend(Path(__file__).resolve().parents)
    repo_root = "unknown"
    git = {"git_commit": "unknown", "git_dirty": "unknown"}
    for parent in candidates:
        if (parent / "pyproject.toml").exists() and (parent / ".git").exists():
            repo_root = str(parent)
            git = _git_state(parent)
            break

    return {
        "itis-sumo-version": _package_version("itis-sumo"),
        **git,
        "repo-root": repo_root,
        "engine": {
            "itis-dakota-version": _package_version("itis-dakota"),
            **WHEEL_MATRIX,
            "r5_interface_cache_shim_active": _interface_cache_shim_active(),
        },
        "python": {
            "version": sys.version.split()[0],
            "implementation": sys.implementation.name,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "packages": {name: _package_version(name) for name in _PACKAGE_VERSIONS},
        "seeds": {
            "default": 42,
            "note": "per-gate effective seeds are recorded on each gate record",
        },
        "generated-at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
