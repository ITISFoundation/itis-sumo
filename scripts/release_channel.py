#!/usr/bin/env python3
"""Release-channel rules shared by the PR gate and the merge-time tagger.

Subcommands:

    check <target-branch>       validate the workspace `pyproject.toml`
                                version for a PR target (`version-check.yml`)
    tag-and-publish <branch>    validate for a merged develop/main push, then
                                push `v<version>` and dispatch publication
                                (`auto-tag.yml`)

Both enforce the same two rules from one place (SPEC.md V29yn/V33tz):

* channel shape: `develop` carries only alphas (`aN` -> TestPyPI), `main`
  only stable releases (-> PyPI);
* PEP 440 ordering against existing tags, channel-aware: a stable candidate
  must outrank only STABLE tags, since the develop-channel alphas run ahead
  by design and must never block a main patch release (e.g. 0.1.1 vs the
  v0.2.0aN line).
"""

import argparse
import os
import subprocess
import tomllib
from pathlib import Path

from packaging.version import Version

PROJECT_FILE = Path("pyproject.toml")


def current_version() -> str:
    with PROJECT_FILE.open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def channel_registry(branch: str, version: str) -> str:
    """Return the publish registry for `branch` or raise ValueError."""
    parsed = Version(version)
    if branch == "develop":
        if parsed.pre is None or parsed.pre[0] != "a":
            raise ValueError(f"{branch} requires an alpha prerelease, found {version}")
        return "testpypi"
    if branch == "main":
        if parsed.is_prerelease:
            raise ValueError(f"{branch} requires a stable release, found {version}")
        return "pypi"
    raise ValueError(f"unsupported release branch: {branch}")


def blocking_tags(branch: str, candidate: Version) -> list[str]:
    """Existing tags that PEP 440 block `candidate` for the given channel."""
    tags = subprocess.check_output(
        ["git", "tag", "--list", "v*"], text=True
    ).splitlines()
    blocking = []
    for tag in tags:
        try:
            tagged = Version(tag.removeprefix("v"))
        except ValueError:
            continue
        if branch == "main" and tagged.is_prerelease:
            continue
        if tagged >= candidate:
            blocking.append(f"{tag} ({tagged})")
    return blocking


def validate_channel(branch: str) -> tuple[str, str]:
    """Run both rules for the workspace version; return (version, registry)."""
    version = current_version()
    try:
        registry = channel_registry(branch, version)
        blocking = blocking_tags(branch, Version(version))
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if blocking:
        raise SystemExit(
            f"version {version} is not newer than existing tag(s): "
            + ", ".join(blocking)
        )
    return version, registry


def cmd_check(args: argparse.Namespace) -> None:
    version, _registry = validate_channel(args.branch)
    print(f"{args.branch}: {version} is a valid newer release")


def cmd_tag_and_publish(args: argparse.Namespace) -> None:
    branch = args.branch
    version, registry = validate_channel(branch)
    tag = f"v{version}"
    if (
        subprocess.run(
            ["git", "show-ref", "--tags", "--verify", f"refs/tags/{tag}"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    ):
        raise SystemExit(f"tag collision: {tag}")
    subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=True)
    subprocess.run(
        ["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"],
        check=True,
    )
    subprocess.run(["git", "tag", tag], check=True)
    subprocess.run(["git", "push", "origin", tag], check=True)
    print(f"created {tag}")
    subprocess.run(
        [
            "gh",
            "workflow",
            "run",
            "publish.yml",
            "--ref",
            branch,
            "--field",
            f"tag={tag}",
            "--field",
            f"registry={registry}",
        ],
        check=True,
        env={**os.environ, "GH_TOKEN": os.environ["GITHUB_TOKEN"]},
    )
    print(f"dispatched {registry} publication for {tag}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="release_channel.py",
        description="Release-channel gate and merge-time tagger.",
    )
    subparsers = parser.add_subparsers(required=True)
    check = subparsers.add_parser("check", help="validate-only (PR gate)")
    check.add_argument("branch", help="PR target branch (develop|main)")
    check.set_defaults(func=cmd_check)
    tag = subparsers.add_parser(
        "tag-and-publish", help="validate, push v<version>, dispatch publish.yml"
    )
    tag.add_argument("branch", help="merged-into branch (develop|main)")
    tag.set_defaults(func=cmd_tag_and_publish)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
