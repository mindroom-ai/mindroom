"""Tests for GitHub release workflow metadata PR handling."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
BUILD_PLATFORM_WORKFLOW = ROOT / ".github" / "workflows" / "build-platform.yml"
README = ROOT / "README.md"
MACOS_APP_DOC = ROOT / "docs" / "installation" / "macos-app.md"
MACOS_BUILD_SCRIPT = ROOT / "macos" / "build-macos-app.sh"
PLATFORM_BACKEND = ROOT / "saas-platform" / "platform-backend"
# Root uv.lock packages that publish no wheels, whose setuptools build requirements are pinned in pyproject.toml.
_REVIEWED_SOURCE_BUILDS = {
    "bibtexparser",
    "google-search-results",
    "googlemaps",
    "pysher",
    "sgmllib3k",
    "wikipedia",
}


@pytest.fixture(scope="module")
def release_workflow() -> str:
    """Return the release workflow text."""
    return RELEASE_WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def macos_build_script() -> str:
    """Return the macOS app build script text."""
    return MACOS_BUILD_SCRIPT.read_text(encoding="utf-8")


def test_release_builds_apple_silicon_macos_app(release_workflow: str, macos_build_script: str) -> None:
    """Published app binaries target Apple silicon only, so no Intel runtime or helper is ever built."""
    assert "NOTARIZE=1 macos/build-macos-app.sh --dmg" in release_workflow
    assert '--product "$APP_NAME" --arch arm64)' in macos_build_script
    assert "x86_64" not in release_workflow
    assert "x86_64" not in macos_build_script


def test_macos_app_publishes_after_matching_pypi_release(release_workflow: str) -> None:
    """The app installs `mindroom==<app version>`, so it must not ship before that release is on PyPI."""
    jobs = yaml.safe_load(release_workflow)["jobs"]
    macos_job = release_workflow.split("  build_macos_app:\n", 1)[1].split("\n  update_homebrew_tap:", 1)[0]
    assert jobs["build_macos_helper"]["needs"] == "deploy"
    assert jobs["build_macos_app"]["needs"] == "build_macos_helper"
    # Retrying a release whose wheel is already on PyPI must still publish the app.
    assert "skip-existing: true" in release_workflow
    assert "APP_VERSION: ${{ inputs.release_ref }}" in macos_job


# Editable installs add editables to hatchling's build environment; sdist-only dependencies build with setuptools.
@pytest.mark.parametrize(
    ("project", "build_packages"),
    [
        pytest.param(ROOT, {"editables", "setuptools", "wheel"}, id="mindroom"),
        pytest.param(PLATFORM_BACKEND, {"editables"}, id="platform-backend"),
    ],
)
def test_build_environments_install_only_pinned_packages(project: Path, build_packages: set[str]) -> None:
    """Release, helper, and image builds pin the version of every package in their build environments."""
    pyproject = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    constraints = pyproject["tool"]["uv"]["build-constraint-dependencies"]
    pins = {name: version for name, _, version in (constraint.partition("==") for constraint in constraints)}
    backend = {
        re.split(r"[^a-z0-9-]", requirement, maxsplit=1)[0] for requirement in pyproject["build-system"]["requires"]
    }
    manifest = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))["manifest"]["build-constraints"]

    assert all(re.fullmatch(r"[a-z0-9-]+==[0-9][0-9a-z.]*", constraint) for constraint in constraints), constraints
    assert len(pins) == len(constraints)
    assert backend | build_packages <= pins.keys()
    # `uv sync --locked` reads the build constraints recorded in uv.lock.
    assert {entry["name"]: entry["specifier"] for entry in manifest} == {
        name: f"=={version}" for name, version in pins.items()
    }


@pytest.mark.parametrize(
    ("project", "source_builds"),
    [
        pytest.param(ROOT, _REVIEWED_SOURCE_BUILDS, id="mindroom"),
        pytest.param(PLATFORM_BACKEND, set(), id="platform-backend"),
    ],
)
def test_locked_source_builds_were_reviewed_for_build_pins(project: Path, source_builds: set[str]) -> None:
    """A locked package without wheels builds from source, so its build requirements must join the pins first."""
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    source_only = {package["name"] for package in lock["package"] if "sdist" in package and not package.get("wheels")}

    assert source_only <= source_builds


def test_macos_helper_builds_in_a_job_without_secrets(release_workflow: str) -> None:
    """Python build code for the helper runs on its own runner, so it cannot tamper with the signing job."""
    jobs = yaml.safe_load(release_workflow)["jobs"]
    helper_job = jobs["build_macos_helper"]
    app_steps = jobs["build_macos_app"]["steps"]
    upload = next(
        step for step in helper_job["steps"] if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    )
    download = next(step for step in app_steps if str(step.get("uses", "")).startswith("actions/download-artifact@"))
    app = next(step for step in app_steps if step.get("name") == "Build notarized macOS DMG")

    assert helper_job["permissions"] == {"contents": "read"}
    assert "secrets." not in json.dumps(helper_job)
    assert "github.token" not in json.dumps(helper_job)
    assert any(step.get("run") == "macos/build-desktop-helper.sh" for step in helper_job["steps"])
    assert not any("build-desktop-helper" in step.get("run", "") for step in app_steps)
    assert download["with"]["name"] == upload["with"]["name"]
    assert upload["with"].get("archive", True) is True
    assert download["with"].get("skip-decompress", False) is False
    assert download["with"].get("digest-mismatch", "error") == "error"
    assert app["env"]["SKIP_DESKTOP_HELPER_BUILD"] == "1"


@pytest.mark.parametrize("profile", [None, "", " \n\t", "Zg==!"], ids=["unset", "empty", "whitespace", "invalid"])
def test_macos_release_requires_profile(release_workflow: str, tmp_path: Path, profile: str | None) -> None:
    """Fail before building the notarized app if no usable profile is configured."""
    steps = yaml.safe_load(release_workflow)["jobs"]["build_macos_app"]["steps"]
    step = next(step for step in steps if step.get("name") == "Build notarized macOS DMG")
    key = "MACOS_PROVISIONING_PROFILE_BASE64"
    assert step["env"][key] == "${{ secrets.MACOS_PROVISIONING_PROFILE_BASE64 }}"
    prebuild, build, _ = step["run"].partition("NOTARIZE=1 macos/build-macos-app.sh --dmg")
    assert build
    shell_env = {"PATH": os.environ["PATH"], "SPARKLE_PUBLIC_ED_KEY": "test", "RUNNER_TEMP": str(tmp_path)}
    if profile is not None:
        shell_env[key] = profile
    result = subprocess.run(
        ["bash", "-ec", prebuild],
        cwd=tmp_path,
        env=shell_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert key in result.stderr
    assert "::warning::" not in result.stdout + result.stderr


def test_release_publishers_restore_no_actions_cache(release_workflow: str) -> None:
    """Release jobs restore neither the Actions cache nor the platform image build cache."""
    steps = [step for job in yaml.safe_load(release_workflow)["jobs"].values() for step in job["steps"]]
    setup_uv = [step for step in steps if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")]
    platform_job = yaml.safe_load(BUILD_PLATFORM_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["build-and-push"]
    image_build = next(step for step in platform_job["steps"] if "cache-from" in step.get("with", {}))

    assert setup_uv
    assert all(step.get("with", {}).get("enable-cache") is False for step in setup_uv)
    assert not any(str(step.get("uses", "")).startswith("actions/cache") for step in steps)
    assert " ".join(image_build["with"]["cache-from"].split()) == (
        "${{ github.event_name == 'pull_request' "
        "&& format('type=registry,ref={0}/{1}/{2}:buildcache-amd64', "
        "env.REGISTRY, env.REGISTRY_USER, matrix.service.name) || '' }}"
    )


def test_platform_images_keep_separate_build_caches() -> None:
    """Only releases export, and each service writes to its own GHCR cache tag."""
    platform_job = yaml.safe_load(BUILD_PLATFORM_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["build-and-push"]
    checkout = next(step for step in platform_job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
    image_build = next(step for step in platform_job["steps"] if "cache-to" in step.get("with", {}))

    # Smoke Stacks builds from hydrated assets, so release cache layers must too.
    assert checkout["with"].get("lfs") is True
    assert " ".join(image_build["with"]["cache-to"].split()) == (
        "${{ github.event_name == 'workflow_dispatch' "
        "&& format('type=registry,ref={0}/{1}/{2}:buildcache-amd64,mode=max,ignore-error=true', "
        "env.REGISTRY, env.REGISTRY_USER, matrix.service.name) || '' }}"
    )


def test_platform_image_build_does_not_upload_build_records() -> None:
    """Build-push action upgrades must not start exporting platform build records to GitHub."""
    platform_job = yaml.safe_load(BUILD_PLATFORM_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["build-and-push"]
    [image_build] = [
        step for step in platform_job["steps"] if step.get("uses", "").startswith("docker/build-push-action@")
    ]

    assert image_build["env"]["DOCKER_BUILD_SUMMARY"] == "false"
    assert image_build["env"]["DOCKER_BUILD_RECORD_UPLOAD"] == "false"


@pytest.mark.parametrize("include_matching_pr", [False, True])
def test_release_metadata_pr_reuses_open_metadata_pr(release_workflow: str, include_matching_pr: bool) -> None:
    """Only the fixed branch in this repository can be selected."""
    assert "gh pr list" in release_workflow
    assert "--state open" in release_workflow
    query_line = next(line for line in release_workflow.splitlines() if "jq -r --arg branch" in line)
    query_command = shlex.split(query_line.replace("$RELEASE_METADATA_BRANCH", "release-metadata/mindroom"))
    prs = [
        {"number": 12, "headRefName": "unrelated", "isCrossRepository": False},
        {
            "number": 13,
            "headRefName": "release-metadata/mindroom",
            "isCrossRepository": True,
        },
    ]
    if include_matching_pr:
        prs.append(
            {
                "number": 11,
                "headRefName": "release-metadata/mindroom",
                "isCrossRepository": False,
            },
        )
    result = subprocess.run(query_command, input=json.dumps(prs), text=True, capture_output=True, check=True)
    assert result.stdout.strip() == ("11" if include_matching_pr else "")
    assignments = [
        line.strip() for line in release_workflow.splitlines() if line.strip().startswith("RELEASE_METADATA_BRANCH=")
    ]
    assert assignments == ['RELEASE_METADATA_BRANCH="release-metadata/mindroom"']
    assert 'gh pr edit "$EXISTING_RELEASE_METADATA_PR"' in release_workflow


def test_release_metadata_fallback_branch_is_not_tag_specific(release_workflow: str) -> None:
    """New metadata PRs should use one reusable branch instead of one branch per release tag."""
    assert 'RELEASE_METADATA_BRANCH="release-metadata/mindroom"' in release_workflow
    assert 'RELEASE_METADATA_BRANCH="release-metadata/${TAG_NAME}"' not in release_workflow


def test_release_metadata_push_uses_explicit_force_with_lease(release_workflow: str) -> None:
    """Metadata branch updates should compare against the fetched branch state."""
    assert (
        'REMOTE_RELEASE_METADATA_SHA=$(git rev-parse --verify --quiet "refs/remotes/origin/${RELEASE_METADATA_BRANCH}")'
        in release_workflow
    )
    assert (
        '--force-with-lease="refs/heads/${RELEASE_METADATA_BRANCH}:${REMOTE_RELEASE_METADATA_SHA}"' in release_workflow
    )
    assert '--force-with-lease="refs/heads/${RELEASE_METADATA_BRANCH}:"' in release_workflow
    assert 'git push "${FORCE_WITH_LEASE[@]}"' in release_workflow


def test_release_workflow_dispatches_homebrew_tap_update(release_workflow: str) -> None:
    """The main release workflow should notify the dedicated Homebrew tap repo."""
    assert "update_homebrew_tap:" in release_workflow
    assert "needs: build_macos_app" in release_workflow
    assert "uses: actions/create-github-app-token@" in release_workflow
    assert "app-id: ${{ vars.RELEASE_BOT_APP_ID }}" in release_workflow
    assert "private-key: ${{ secrets.RELEASE_BOT_PRIVATE_KEY }}" in release_workflow
    assert "owner: mindroom-ai" in release_workflow
    assert "repositories: homebrew-tap" in release_workflow
    assert "GH_TOKEN: ${{ steps.release-bot.outputs.token }}" in release_workflow
    assert "HOMEBREW_TAP_DISPATCH_TOKEN" not in release_workflow
    assert "repos/mindroom-ai/homebrew-tap/dispatches" in release_workflow
    assert "-f event_type=mindroom-release" in release_workflow
    assert '-F "client_payload[tag_name]=$TAG_NAME"' in release_workflow
    assert (
        '-F "client_payload[asset_url]=https://github.com/mindroom-ai/mindroom/releases/download/${TAG_NAME}/MindRoom.dmg"'
        in release_workflow
    )


def test_release_workflow_no_longer_updates_in_repo_cask(release_workflow: str) -> None:
    """The cask should live in mindroom-ai/homebrew-tap, not this source repo."""
    assert "Casks/mindroom.rb" not in release_workflow
    assert "update_mindroom_cask.py" not in release_workflow
    assert "Homebrew cask version and SHA256" not in release_workflow


def test_docs_use_dedicated_homebrew_tap_command() -> None:
    """User-facing install docs should point at the dedicated tap."""
    install_command = "brew install --cask mindroom-ai/tap/mindroom"
    old_command = "brew install --cask mindroom-ai/mindroom/mindroom"

    for path in (README, MACOS_APP_DOC):
        text = path.read_text(encoding="utf-8")
        assert install_command in text
        assert old_command not in text
