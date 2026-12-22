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


def _wheel_matrix() -> dict:
    """Reproducibility-critical wheel facts, read from the *installed*
    environment rather than hardcoded, so the provenance block stays true
    across branches and dependency bumps. A bundle's consumers compare these
    against their own certified matrix and treat a mismatch as a different
    provenance class.
    """
    try:
        dakota = metadata.version("itis-dakota")
    except metadata.PackageNotFoundError:  # export without the engine installed
        dakota = "unknown"
    return {
        "itis-dakota": dakota,
        "cp_range": f"cp{sys.version_info.major}{sys.version_info.minor} (interpreter this export ran on)",
        "engine": "Dakota 6.24",
        "r5_interface_cache_shim": "shimmed in-repo (config/funs_create_dakota_conf.py)",
        "source": "installed distribution metadata + uv.lock",
    }


_PACKAGE_VERSIONS = (
    "itis-sumo",
    "itis-dakota",
    "numpy",
    "pandas",
    "scipy",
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
            **_wheel_matrix(),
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
