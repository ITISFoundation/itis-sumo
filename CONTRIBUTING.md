# Contributing: branches, review and releases

This is the procedure every task branch follows. It describes the **canonical
line** (`develop` / `main`). The clean pair was renamed onto these names at the
2026-12-30 cutover (MMVV-107); the pre-cutover line survives frozen as
`develop-legacy` / `main-legacy` (deprecated; tips tagged `v0.2.0a24` / `v0.1.1`).
The release mechanics are not redefined here; they already live in the
workflows and are summarised below.

## Branches

| Branch | Role |
|---|---|
| `main` | Release line. Receives a bundle from `develop` only when a release is decided. |
| `develop` | Integration line. The **only base and only PR target** for task work. |
| `feat/<topic>`, `docs/<topic>`, `dependencies/<topic>` | One task = one short-lived branch = one PR. Branch from `develop`; delete on merge. |
| `main-legacy`, `develop-legacy` | Deprecated pre-cutover line, frozen. No new work; its content enters `develop` only as ports. |

- Keep PRs small enough to review; a PR that is merely large is organised into commits
  and a description, not split by layer.
- A branch superseded by another is deleted with a note on the issue
  (e.g. `agent/q/03bbf9c3128b` was replaced by `agent/q/vvexport-develop-clean`).
- `develop` is shared: re-set it only right after a release, and only with no
  task branch open (or after rebasing them).

## Review gates

A PR is reviewable when checks are green and every hunk traces to the issue.

- **Automated** (`.github/workflows/ci.yml`): lint/format (prek), `ty`, tests, the
  V&V export, and `mkdocs build --strict`. `docs-deploy.yml` publishes a preview of
  each pushed branch under `/preview/<branch>/`.
- **Human reviewer adds**: scope matches the issue, tests cover the change, public
  surface changes are reflected in `SPEC.md` and the docs.
- Docs PRs that touch the nav in `mkdocs.yml` add exactly one entry (the nav is shared).

## Merging into `develop`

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

**History on `main`** is chosen per release, by how clean `develop` is
at that moment: several dependency updates merged over weeks may be collapsed into
one commit, while well-reviewed one-commit-per-feature history is kept as is.
A curated release rewrites history relative to `develop`, so `develop`
is re-set onto `main` afterwards (see the Branches rule above).

Versioning intent: small minor releases; the full V&V report marks 1.0.

## Never merge from the legacy line

`main-legacy`/`develop-legacy` and everything stacked on them (old docs
branches, the `report` work) enter `develop` only as **ports**: small dedicated
commits, as
`feat(vv): results-export bundle (--vv-export) on the clean-rewrite line`
re-landed MMVV-75. Both lines forked from `345dac29e` and conflict on most files
the clean line rewrote, so a branch merge is never the answer.

## Runtimes without push credentials

Deliver `git format-patch` output as an attachment on the issue. A person (or an
agent with credentials) applies it onto a fresh `develop` with
`git am --keep-cr` (needed for any CRLF file), pushes the branch and opens the PR.
That person owns the PR step; the issue stays `in_review` until then.
