# V&V results bundle (MMVV-75). Contract + rationale:
# docs/reference/vv-results-export.md
#
# Gate-carrying test files are run BY PATH, never by marker: today the gates
# live in the `unit` tier and the analytical suite joins 1:1 once it lands on
# this branch, so any marker expression would silently deselect part of them.
# matplotlib lives in the `docs` dependency group; --group docs supplies it.

VV_DIR ?= vv-bundle

.PHONY: vv-export
vv-export:
	uv sync --group docs --dev
	uv run pytest tests/test_sobol_indices.py --vv-export "$(VV_DIR)"
