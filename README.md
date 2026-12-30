# itis-sumo

Headless core of the SuMo (**Su**rrogate **Mo**del) meta-modeling tools: build,
evaluate, cross-validate, and interrogate surrogate models — UQ (Sobol indices,
uncertainty propagation, correlation), sampling (LHS / grid / manual-UQ),
and MOGA optimization — as a standalone, importable Python package.

Aggregates the computational core of the mmux/vite flaskapi Dakota modules plus
recycled utilities from earlier MetaModeling trials. No Flask, no oSPARC, no UI:
pure computation on top of the Dakota wheel.

## Engine

- Runtime engine = the **PyPI wheel `itis-dakota==6.24.19`** (Dakota 6.24), on
  **Python 3.12-3.14**, Linux, macOS and Windows.
- Engine calls happen through `dakota.environment.study(input_string=...)` executed
  inside a `ProcessPoolExecutor`; the package never shells out to a `dakota` binary.
- Engine caveats and the 6.23+ `Interface::interface_cache` regression (shimmed
  in-repo) are documented in [`SPEC.md`](SPEC.md).

## Install & verify

```sh
uv sync                          # Python 3.12-3.14, resolves itis-dakota==6.24.19
uv run itis-sumo validate        # engine probe (expect: Version 6.24.19)
uv run pytest                    # full suite, standalone
uv run python examples/headless_smoke.py   # surrogate -> CV -> Sobol
```

## Development

### Code quality

`ruff` (lint + format) and `ty` (type checking) run both at commit time and in
CI. Install the local git hook once:

```sh
uvx prek install
```

Or run all hooks on demand without installing them:

```sh
uvx prek run --all-files
```

### Version channels and releases

Package versions are single-sourced in `pyproject.toml`:

- `develop`: alpha versions (`aN`), published to TestPyPI.
- `main`: stable versions, published to PyPI.

PR CI checks that the proposed version matches its target branch and is newer
than the existing git tags under PEP 440 ordering. On develop PRs the alpha
counter is bumped automatically. After a non-docs merge to `develop` or `main`,
CI creates the matching `v<version>` tag and dispatches the `Publish` workflow
(build, verify the built wheel, trusted publishing, and a GitHub release for
stable versions). The channel rules live in `scripts/release_channel.py`.

The pre-cutover line is kept frozen on the deprecated `develop-legacy` and
`main-legacy` branches (tips tagged `v0.2.0a24` and `v0.1.1`). No new work
lands there; old-line content is ported onto `develop` instead (see
[`CONTRIBUTING.md`](CONTRIBUTING.md)).

## Package layout

```
src/itis_sumo/
  __init__.py   the consumer manifest — everything an application imports
  *.py          consumer modules (calibration, convergence, diagnostics,
                exploration, optimization, sampling, sensitivity,
                uncertainty, validation), re-exported by the root package
  engine/       Dakota execution (study execution, NIDR composers + JSON
                seam, run dirs, output capture, model store)
  tabular/      preprocessing, healing, scale math, design geometry
  surrogate/    the fitted SuMo handle (fit / load)
```

## Docs

- [`SPEC.md`](SPEC.md) — living spec (goals, constraints, invariants, research, tasks)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — branch, review and release procedure
