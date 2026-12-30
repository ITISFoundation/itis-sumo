# Contributing: branches, review and releases

This is the procedure every task branch follows. It describes the **clean line**
(`develop-clean` / `main-clean`), which is to replace `develop` / `main`.
The release mechanics are not redefined here; they already live in the
workflows and are summarised below.

## Branches

| Branch | Role |
|---|---|
| `main-clean` | Release line. Receives a bundle from `develop-clean` only when a release is decided. |
| `develop-clean` | Integration line. The **only base and only PR target** for task work. |
| `feat/<topic>`, `docs/<topic>`, `dependencies/<topic>` | One task = one short-lived branch = one PR. Branch from `develop-clean`; delete on merge. |

- Keep PRs small enough to review; a PR that is merely large is organised into commits
  and a description, not split by layer.
- A branch superseded by another is deleted with a note on the issue
  (e.g. `agent/q/03bbf9c3128b` was replaced by `agent/q/vvexport-develop-clean`).
- `develop-clean` is shared: re-set it only right after a release, and only with no
  task branch open (or after rebasing them).

## Review gates

A PR is reviewable when checks are green and every hunk traces to the issue.

- **Automated** (`.github/workflows/ci.yml`): lint/format (prek), `ty`, tests, the
  V&V export, and `mkdocs build --strict`. `docs-deploy.yml` publishes a preview of
  each pushed branch under `/preview/<branch>/`.
- **Release gate** (`.github/workflows/publish.yml`, `verify` job — every release
  tag): installs the **bare core wheel** (no `[report]` extra) and runs
  `pytest -m "not integration and not analytical"` — the unmarked tests only.
  Heavy legs (engine execution, `[report]`, matplotlib) stay CI-only, so shipping
  never depends on them; CI's `tests` job runs the whole tree. A test module that
  imports a presentation dep at module level must be marked `integration` AND skip
  at module level when that import fails — `tests/repo/test_test_taxonomy.py`
  enforces the taxonomy, keeps every copy of the selector honest, and rehearses
  the bare wheel by making the extras genuinely unimportable (SPEC.md V57jk).
- **Human reviewer adds**: scope matches the issue, tests cover the change, public
  surface changes are reflected in `SPEC.md` and the docs.
- Docs PRs that touch the nav in `mkdocs.yml` add exactly one entry (the nav is shared).

> **Today** `ci.yml` triggers on `main`/`develop` only; for the `-clean` branches it
> runs via manual `workflow_dispatch`. Run it on the PR branch before asking for review.

## Merging into `develop-clean`

Feature PRs are **squash-merged: one commit per feature**, after CI, review and
coverage. Dependency PRs (`dependencies/*`) are squash-merged on their own too.
Commit messages follow Conventional Commits.

## Releases

Releases are made afresh, not moved: merging into the release line creates a new
version, tags it and publishes it. This is already implemented by
`auto-bump-alpha-version.yml`, `version-check.yml`, `auto-tag.yml`, `publish.yml` and
`scripts/release_channel.py` (rules in `SPEC.md` V29yn/V33tz):

- the develop channel carries only alphas (`aN`) and publishes to TestPyPI;
- the main channel carries only stable versions and publishes to PyPI;
- base-version bumps (major/minor/patch) are a human decision; the `aN` counter is bumped automatically.

> **Today** these workflows are filtered to `main`/`develop`, so merges into the
> clean branches publish nothing. Clean-line releases start when the clean pair
> becomes canonical (see the cutover issue under MMVV-55).

**History on `main-clean`** is chosen per release, by how clean `develop-clean` is
at that moment: several dependency updates merged over weeks may be collapsed into
one commit, while well-reviewed one-commit-per-feature history is kept as is.
A curated release rewrites history relative to `develop-clean`, so `develop-clean`
is re-set onto `main-clean` afterwards (see the Branches rule above).

Versioning intent: small minor releases; the full V&V report marks 1.0.

## Never merge from the old line

`main`/`develop` and everything stacked on them (old docs branches, the `report`
work) enter the clean line only as **ports**: small dedicated commits, as
`feat(vv): results-export bundle (--vv-export) on the clean-rewrite line`
re-landed MMVV-75. Both lines forked from `345dac29e` and conflict on most files
the clean line rewrote, so a branch merge is never the answer.

## Runtimes without push credentials

Deliver `git format-patch` output as an attachment on the issue. A person (or an
agent with credentials) applies it onto a fresh `develop-clean` with
`git am --keep-cr` (needed for any CRLF file), pushes the branch and opens the PR.
That person owns the PR step; the issue stays `in_review` until then.
