# V&V results bundle (MMVV-75). Contract + rationale:
# docs/reference/vv-results-export.md
#
# Gate-carrying test files are run BY PATH, never by marker: the gates span
# tiers (the Sobol' estimator tier is plain pytest, the metamodeling tier is
# @pytest.mark.analytical), so any marker expression would silently deselect
# part of them. matplotlib lives in the `docs` dependency group; --group docs
# supplies it.

VV_DIR ?= vv-bundle

.PHONY: vv-export
vv-export:
	uv sync --group docs --dev
	uv run pytest tests/engine/test_sobol_indices.py tests/engine/test_metamodeling_analytical.py --vv-export "$(VV_DIR)"
