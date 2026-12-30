"""Regression tests for SPEC.md V19nd/V20qx: Dependabot policy is explicit.

Each ecosystem must produce one grouped weekly update on Monday at 03:00 in
the repository's explicit timezone. `itis-dakota` is NOT ignored: Dependabot
may open engine-bump PRs, which get the wheel-matrix check at review time.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / ".github" / "dependabot.yml"


def _update_blocks() -> list[str]:
    content = CONFIG.read_text()
    return re.findall(r"(?ms)^  - package-ecosystem:.*?(?=^  - package-ecosystem:|\Z)", content)


def test_v19nd_dependabot_updates_are_grouped_and_scheduled():
    blocks = _update_blocks()

    assert len(blocks) == 2
    ecosystems = set()
    for block in blocks:
        # _update_blocks only yields blocks anchored on this key, but ty needs
        # the Optional narrowed -- assert rather than silently skip a block.
        ecosystem = re.search(r"package-ecosystem: (\S+)", block)
        assert ecosystem is not None
        ecosystems.add(ecosystem.group(1))
    assert ecosystems == {"github-actions", "uv"}

    for block in blocks:
        assert "target-branch: develop" in block
        assert "interval: weekly" in block
        assert "day: monday" in block
        assert 'time: "03:00"' in block
        assert "timezone: Europe/Zurich" in block
        assert re.search(
            r"(?m)^    groups:\n      [\w-]+:\n        patterns:\n          - \"\*\"",
            block,
        )


def test_v20qx_itis_dakota_is_not_ignored():
    content = CONFIG.read_text()

    assert "itis-dakota" not in content
    assert "ignore:" not in content
