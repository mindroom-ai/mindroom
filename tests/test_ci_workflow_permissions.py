"""Check CI workflow policies: least-privilege tokens, pinned actions, cancelling superseded pull request runs, and named tests."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
# A test file a step names relative to its working directory.
_TEST_PATH = re.compile(r"(?<![\w./-])tests/[\w./-]+\.py\b")
# Jobs that install or run repository or dependency code chosen by the pushed commit.
_CODE_RUNNING_JOBS = (
    ("commit-attribution.yml", "check"),
    ("dashboard-tests.yml", "dashboard"),
    ("docs.yml", "build"),
    ("logo.yml", "verify"),
    ("macos-tests.yml", "desktop-macos-tests"),
    ("macos-tests.yml", "packaging"),
    ("macos-tests.yml", "swift-tests"),
    ("markdown-code-runner.yml", "markdown-code-runner"),
    ("platform-backend-tests.yml", "backend"),
    ("platform-backend-tests.yml", "frontend"),
    ("plugin-ci.yml", "check"),
    ("pre-commit.yml", "pre-commit"),
    ("pytest.yml", "plan"),
    ("pytest.yml", "test"),
    ("pytest.yml", "test-314"),
    ("pytest.yml", "save-tia-map"),
    ("release.yml", "build"),
    ("release.yml", "build_macos_helper"),
    ("security-scan.yml", "scan"),
    ("smoke-stacks.yml", "smoke"),
    ("tach.yml", "check"),
    ("tailnet-gateway.yml", "go-test"),
    ("tailnet-gateway.yml", "headscale-e2e"),
)


def _load_workflow(name: str) -> dict[str, Any]:
    workflow = yaml.safe_load((WORKFLOW_DIR / name).read_text(encoding="utf-8"))
    if True in workflow:
        workflow["on"] = workflow.pop(True)
    return workflow


def _job_permissions(workflow: dict[str, Any], job: str) -> dict[str, str]:
    """Return the effective token permissions of one job, failing when it falls back to the repository default."""
    permissions = workflow["jobs"][job].get("permissions", workflow.get("permissions"))
    assert isinstance(permissions, dict), "the job must not inherit the repository-default token scope"
    return permissions


def _aws_labels(tier: int, *, spot: bool) -> str:
    """Return the full label set the AWS fleet uses for exact matching."""
    label = f"aws-{tier}vcpu" + ("-spot" if spot else "")
    return f"""fromJSON('["self-hosted", "linux", "x64", "{label}"]')"""


def test_headscale_e2e_triggers_on_shell_admission_and_worker_changes() -> None:
    """Changes to the worker route or its admission should run the PR's tailnet checks."""
    paths = _load_workflow("tailnet-gateway.yml")["on"]["pull_request"]["paths"]
    assert {
        "src/mindroom/authorization.py",
        "src/mindroom/tool_system/placement.py",
        "src/mindroom/tool_system/worker_routing.py",
        "src/mindroom/tool_system/sandbox_proxy.py",
        "src/mindroom/workers/backends/**",
        "src/mindroom/tailnet_ssh/**",
        "src/mindroom/api/*ssh*.py",
    }.issubset(paths)


@pytest.mark.parametrize("event", ["push", "pull_request"])
def test_chat_contract_e2e_triggers_on_shared_fixtures(event: str) -> None:
    """Changes to the shared fixtures, generator, or its helpers must run the Chat contract checks."""
    paths = _load_workflow("chat-contract.yml")["on"][event]["paths"]
    assert {
        "tests/authorization_helpers.py",
        "tests/chat_ui_contract_fixture.py",
        "tests/fixtures/inline-canvas-placement-v1.json",
        "tests/fixtures/provider_usage_contract.json",
        "tests/fixtures/thread-workflow-cases.json",
        "tests/fixtures/tool-positions-v1.json",
        "tests/identity_helpers.py",
        "tests/live_frames/fixtures/**",
        "tests/runtime_fixture_helpers.py",
        "tests/test_inline_canvas_placement_contract.py",
    }.issubset(paths)


@pytest.mark.parametrize("workflow_path", sorted(WORKFLOW_DIR.glob("*.yml")), ids=lambda path: path.name)
def test_every_workflow_job_declares_token_permissions(workflow_path: Path) -> None:
    """A job without a permissions block would get whatever the repository default grants."""
    workflow = _load_workflow(workflow_path.name)

    for job in workflow["jobs"]:
        _job_permissions(workflow, job)


@pytest.mark.parametrize(
    "workflow_path",
    sorted((*WORKFLOW_DIR.glob("*.yml"), *WORKFLOW_DIR.glob("*.yaml"))),
    ids=lambda path: path.name,
)
def test_self_hosted_runner_routing_checks_the_pull_request_repository(workflow_path: Path) -> None:
    """Reserve self-hosted runners for upstream and fall back to GitHub-hosted runners for forks."""
    repo_guard = re.escape("github.repository == 'mindroom-ai/mindroom'")
    pr_guard = re.escape(
        "(github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository)",
    )
    guards = rf"{repo_guard} && {pr_guard}"
    hosted_runner = r"(?:ubuntu|macos|windows)-(?:latest|\d+(?:\.\d+)?(?:-arm)?)"
    blacksmith_runner = r"blacksmith-[\w-]+"
    aws_single_tier_jobs = {
        ("pytest.yml", "test-314"): (4, "ubuntu-latest"),
        ("smoke-stacks.yml", "smoke"): (8, "ubuntu-latest"),
        ("pre-commit.yml", "pre-commit"): (8, "ubuntu-24.04"),
    }
    matrix_gate = r"(?:matrix\.[\w-]+ == '[\w.-]+' && )?"
    label_array = r"""fromJSON\('\[[\w.", -]+\]'\)"""
    labels = rf"(?:'[\w.-]+'|{label_array})"

    for job_name, job in _load_workflow(workflow_path.name)["jobs"].items():
        if "uses" in job and "runs-on" not in job:
            # Reusable workflow calls delegate runner selection to the called workflow.
            continue
        runs_on = job.get("runs-on")
        job_key = (workflow_path.name, job_name)
        if job_key == ("pytest.yml", "test"):
            spot_pool, on_demand_pool = (
                f"( matrix.tier == '4vcpu' && {_aws_labels(4, spot=spot)} "
                f"|| matrix.tier == '8vcpu' && {_aws_labels(8, spot=spot)} || {_aws_labels(16, spot=spot)} )"
                for spot in (True, False)
            )
            pools = re.escape(f"( github.run_attempt == '1' && {spot_pool} || {on_demand_pool} )")
            route = rf"{guards} && {pools} \|\| 'ubuntu-latest'"
        elif job_key in aws_single_tier_jobs:
            tier, fallback = aws_single_tier_jobs[job_key]
            spot_pool, on_demand_pool = _aws_labels(tier, spot=True), _aws_labels(tier, spot=False)
            pools = re.escape(f"( github.run_attempt == '1' && {spot_pool} || {on_demand_pool} )")
            route = rf"{guards} && {pools} \|\| '{fallback}'"
        elif job_key == ("build-mindroom.yml", "build"):
            route = rf"{guards} && matrix\.blacksmith_runner \|\| matrix\.runner"
            # Literal include entries must be the only source of either runner value.
            matrix = job["strategy"]["matrix"]
            assert isinstance(matrix, dict), (job_name, matrix)
            runner_patterns = {"runner": hosted_runner, "blacksmith_runner": blacksmith_runner}
            reserved_keys = {"include", *runner_patterns}
            assert all(key == "include" or key.casefold() not in reserved_keys for key in matrix), matrix
            include = matrix.get("include")
            assert isinstance(include, list), (job_name, matrix)
            assert include, (job_name, matrix)
            for entry in include:
                assert isinstance(entry, dict), (job_name, entry)
                for field, pattern in runner_patterns.items():
                    assert [key for key in entry if key.casefold() == field] == [field], (job_name, entry)
                    runner = entry[field]
                    assert isinstance(runner, str), (job_name, entry)
                    assert re.fullmatch(pattern, runner), (job_name, entry)
        elif isinstance(runs_on, str) and re.fullmatch(hosted_runner, runs_on):
            continue
        else:
            if isinstance(runs_on, str):
                assert "aws-" not in runs_on.casefold(), "AWS runner routes must check the exact label set"
            route = rf"{matrix_gate}{guards} && {labels} \|\| '{hosted_runner}'"
        assert isinstance(runs_on, str), (job_name, runs_on)
        assert re.fullmatch(rf"\$\{{\{{ {route} \}}\}}", " ".join(runs_on.split())), (job_name, runs_on)


def test_smoke_stacks_builds_images_locally() -> None:
    """AWS runners cannot use Blacksmith's Docker builder and already have enough disk space."""
    workflow = _load_workflow("smoke-stacks.yml")
    job = workflow["jobs"]["smoke"]
    assert "useblacksmith" not in (WORKFLOW_DIR / "smoke-stacks.yml").read_text(encoding="utf-8")
    for scope in (workflow, job, *job["steps"]):
        assert scope.get("env", {}).get("USE_DOCKER_BUILDX", "0") == "0"
    cleanup = next(step for step in job["steps"] if step.get("name") == "Free runner disk space")
    assert cleanup["if"] == "runner.environment != 'self-hosted'"


def test_smoke_stacks_imports_registry_cache_with_read_only_token() -> None:
    """Smoke imports the release cache without a GHCR write token."""
    workflow = _load_workflow("smoke-stacks.yml")
    steps = workflow["jobs"]["smoke"]["steps"]
    build = next(step for step in steps if "build_load_images.sh" in step.get("run", ""))

    assert _job_permissions(workflow, "smoke") == {"contents": "read", "packages": "read"}
    assert build["env"]["DOCKER_BUILD_CACHE_REGISTRY_TAG"] == "buildcache-amd64"
    assert '--smoke "${GITHUB_WORKSPACE}/mindroom-stack"' in build["run"]
    assert steps[-1]["if"] == "always()"


@pytest.mark.parametrize(("workflow_name", "job"), _CODE_RUNNING_JOBS)
def test_code_running_jobs_hold_no_write_scope_or_persisted_token(workflow_name: str, job: str) -> None:
    """Dependency code these jobs install must find neither a write token nor the checkout credential on disk."""
    workflow = _load_workflow(workflow_name)
    permissions = _job_permissions(workflow, job)
    steps = workflow["jobs"][job]["steps"]
    checkouts = [step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@")]

    assert "write" not in permissions.values()
    assert not any("create-github-app-token" in str(step.get("uses", "")) for step in steps)
    assert checkouts
    assert all(step.get("with", {}).get("persist-credentials") is False for step in checkouts)


def test_generated_docs_are_checked_rather_than_pushed_from_ci() -> None:
    """Generated Markdown can run code, so CI reports stale docs instead of committing what dependency code produced."""
    workflow = _load_workflow("markdown-code-runner.yml")
    steps = workflow["jobs"]["markdown-code-runner"]["steps"]

    assert list(workflow["jobs"]) == ["markdown-code-runner"]
    assert not any("git push" in step.get("run", "") or "git commit" in step.get("run", "") for step in steps)
    assert not any("push-action" in step.get("uses", "") or "artifact" in step.get("uses", "") for step in steps)
    assert "exit 1" in steps[-1]["run"]


@pytest.mark.parametrize(
    "name",
    [
        "build-mindroom.yml",
        "build-platform.yml",
        "calver-auto-release.yml",
        "dashboard-tests.yml",
        "markdown-code-runner.yml",
        "platform-backend-tests.yml",
        "publish-helm-charts.yml",
        "release.yml",
        "sync-chat-ui-catalog.yml",
        "tailnet-gateway.yml",
    ],
)
def test_workflows_pin_actions_to_commits(name: str) -> None:
    """A moved upstream tag or branch must not change the action code these workflows run, publishing steps included."""
    workflow = _load_workflow(name)
    actions = [step["uses"] for job in workflow["jobs"].values() for step in job["steps"] if "uses" in step]

    assert actions
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", action) for action in actions), actions


@pytest.mark.parametrize("chart", ["runtime", "tuwunel", "client", "matrixrtc"])
@pytest.mark.parametrize(
    ("failures", "delays", "returncode"),
    [
        pytest.param(0, [], 0, id="immediate-success"),
        pytest.param(2, [2, 4], 0, id="transient-failure"),
        pytest.param(5, [2, 4, 8, 16], 1, id="exhausted"),
    ],
)
def test_helm_chart_push_retries(chart: str, failures: int, delays: list[int], returncode: int, tmp_path: Path) -> None:
    """Publishing retries transient registry failures without changing the chart, destination, or release gate."""
    steps = _load_workflow("publish-helm-charts.yml")["jobs"][f"{chart}-chart"]["steps"]
    push = next(step for step in steps if step.get("name") == f"Push {chart} chart")
    assert push["env"]["CHART_VERSION"] == "${{ steps.vars.outputs.chart_version }}"
    assert push["if"] == "steps.vars.outputs.publish == 'true'"

    bash = shutil.which("bash")
    assert bash is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_error = 'Error: failed to perform "Tag" on destination: sha256:digest: not found'
    (bin_dir / "helm").write_text(
        f"""#!/bin/sh
printf 'helm arg: %s\\n' "$@"
echo attempt >> helm-attempts
if [ "$(wc -l < helm-attempts)" -le "$HELM_FAILURES" ]; then
    echo '{helm_error}' >&2
    exit 1
fi
exit 0
""",
        encoding="utf-8",
    )
    (bin_dir / "sleep").write_text('#!/bin/sh\nprintf "sleep %s\\n" "$@"\n', encoding="utf-8")
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "sleep").chmod(0o755)

    chart_version = "2026.12.16"
    result = subprocess.run(
        [bash, "-c", push["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "CHART_VERSION": chart_version,
            "REGISTRY": "ghcr.io",
            "OWNER": "mindroom-ai",
            "HELM_FAILURES": str(failures),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    helm_args = [
        "helm arg: push",
        f"helm arg: dist/mindroom-{chart}-{chart_version}.tgz",
        "helm arg: oci://ghcr.io/mindroom-ai/charts",
    ]
    expected = helm_args.copy()
    for delay in delays:
        expected.extend(["::warning::", f"sleep {delay}", *helm_args])
    if returncode:
        expected.append("::error::")
    assert result.returncode == returncode, (result.stdout, result.stderr)
    assert [re.sub(r"^(::\w+::).*", r"\1", line) for line in result.stdout.splitlines()] == expected
    assert result.stderr.splitlines() == [helm_error] * failures


def test_security_scan_pins_the_tools_it_installs() -> None:
    """The scan tool itself is pinned, so a new release cannot change it silently; its dependencies still float."""
    steps = _load_workflow("security-scan.yml")["jobs"]["scan"]["steps"]
    installs = [step["run"] for step in steps if step.get("run", "").startswith("pip install")]

    assert installs == ["pip install pip-audit==2.10.1"]


def test_security_scan_audits_the_locked_dependencies(tmp_path: Path) -> None:
    """A bare pip-audit checks only its own environment, so the audit reads the requirements exported from each uv.lock."""
    steps = _load_workflow("security-scan.yml")["jobs"]["scan"]["steps"]
    audit = next(step["run"] for step in steps if step.get("name") == "Python dependency audit")
    bash = shutil.which("bash")
    assert bash is not None
    assert shutil.which("uv") is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Exit like pip-audit does on findings, which must stay advisory.
    (bin_dir / "pip-audit").write_text('#!/bin/sh\nprintf "%s\\n" "$@" -- >> "$RUNNER_TEMP/pip-audit-args"\nexit 1\n')
    (bin_dir / "pip-audit").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path)}

    subprocess.run([bash, "-e", "-c", audit], cwd=ROOT, env=env, check=True)

    requirements = tmp_path / "requirements.txt"
    platform_backend_requirements = tmp_path / "platform-backend-requirements.txt"
    audit_flags = ["--disable-pip", "--no-deps", "-r"]
    assert (tmp_path / "pip-audit-args").read_text().splitlines() == [
        *audit_flags,
        str(requirements),
        "--",
        *audit_flags,
        str(platform_backend_requirements),
        "--",
    ]
    assert re.search(r"^mindroom-nio==", requirements.read_text(encoding="utf-8"), re.MULTILINE)
    # The platform backend locks its own dependencies, which the root lock file does not contain.
    assert re.search(r"^stripe==", platform_backend_requirements.read_text(encoding="utf-8"), re.MULTILINE)


def test_pypi_publish_job_only_downloads_and_publishes_the_built_wheel() -> None:
    """Build code runs without the PyPI identity; the job that can mint an upload token runs no repository code."""
    workflow = _load_workflow("release.yml")
    build_steps = workflow["jobs"]["build"]["steps"]
    deploy = workflow["jobs"]["deploy"]
    upload = next(step for step in build_steps if str(step.get("uses", "")).startswith("actions/upload-artifact@"))

    assert _job_permissions(workflow, "build") == {"contents": "read"}
    assert _job_permissions(workflow, "deploy") == {"id-token": "write"}
    assert deploy["needs"] == "build"
    assert [step["uses"].split("@")[0] for step in deploy["steps"]] == [
        "actions/download-artifact",
        "pypa/gh-action-pypi-publish",
    ]
    download = deploy["steps"][0]
    assert download["with"]["name"] == upload["with"]["name"]
    assert upload["with"].get("archive", True) is True
    assert download["with"].get("skip-decompress", False) is False
    assert download["with"].get("digest-mismatch", "error") == "error"


def test_docs_workflow_grants_pages_deployment_only_to_the_deploy_job() -> None:
    """The pull-request build job must not be able to mint an OIDC token or publish Pages."""
    workflow = _load_workflow("docs.yml")

    assert workflow["permissions"] == {"contents": "read"}
    assert _job_permissions(workflow, "deploy") == {"contents": "read", "pages": "write", "id-token": "write"}


def test_docs_site_builds_restore_no_actions_cache() -> None:
    """Any job on main can write the Actions cache, so only pull-request docs builds, which publish nothing, use it."""
    steps = _load_workflow("docs.yml")["jobs"]["build"]["steps"]
    setup_uv = [step for step in steps if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")]
    pull_request_only = "${{ github.event_name == 'pull_request' }}"

    assert setup_uv
    assert all(step.get("with", {}).get("enable-cache") == pull_request_only for step in setup_uv)
    assert not any(str(step.get("uses", "")).startswith("actions/cache") for step in steps)


# Pull request runs share one group per ref; every other event gets its own group, so it is never cancelled.
PULL_REQUEST_CONCURRENCY = {
    "group": "${{ github.workflow }}-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}",
    "cancel-in-progress": True,
}
# Workflows that serialize runs per ref instead, so a main push waits for the previous run rather than running beside it.
_OWN_CONCURRENCY_POLICY = {"docs.yml", "plugin-fleet.yml"}
_PULL_REQUEST_WORKFLOWS = sorted(
    path.name
    for path in WORKFLOW_DIR.glob("*.yml")
    if path.name not in _OWN_CONCURRENCY_POLICY and "pull_request" in _load_workflow(path.name)["on"]
)


@pytest.mark.parametrize("name", _PULL_REQUEST_WORKFLOWS)
def test_pull_request_workflows_cancel_only_superseded_pull_request_runs(name: str) -> None:
    """A newer push to a pull request cancels its older runs, and no other event ever shares their group."""
    assert _load_workflow(name).get("concurrency") == PULL_REQUEST_CONCURRENCY


def test_pytest_uses_default_pull_request_events_and_always_plans() -> None:
    """A skipped label-only run must not mask a previous failure of the required check."""
    workflow = _load_workflow("pytest.yml")
    assert "types" not in workflow["on"]["pull_request"]
    assert "if" not in workflow["jobs"]["plan"]


def test_pytest_provisions_node_and_x11_test_tools() -> None:
    """Desktop and Playwright tests must not skip when the runner image lacks their tools."""
    steps = _load_workflow("pytest.yml")["jobs"]["test"]["steps"]
    node = next(step for step in steps if step.get("name") == "Set up Node")
    assert node["uses"] == "actions/setup-node@8fccf151e3ba8038c300f83b40c8fd1e94f9c5ce"
    assert node["with"]["node-version"] == "24"
    assert "if" not in node

    detect = next(step["run"] for step in steps if step.get("id") == "missing_tools")
    assert "command -v Xvfb >/dev/null || packages+=(xvfb)" in detect
    assert "! command -v xkbcomp >/dev/null || ! command -v setxkbmap >/dev/null" in detect
    assert "packages+=(x11-xkb-utils)" in detect

    install = next(step["run"] for step in steps if step.get("name") == "Install missing system tools for tests")
    assert "xvfb) tool=Xvfb ;;" in install
    assert "x11-xkb-utils) command -v xkbcomp >/dev/null && command -v setxkbmap >/dev/null || return 1" in " ".join(
        install.split(),
    )


@pytest.mark.parametrize("browser", ["executable", "not-executable", "missing", "probe-error"])
def test_pytest_uses_baked_chromium_only_if_executable(tmp_path: Path, browser: str) -> None:
    """Use the matching baked browser or fall back to a versioned runner-temp cache and installer."""
    steps = _load_workflow("pytest.yml")["jobs"]["test"]["steps"]
    config = next(step for step in steps if step.get("id") == "playwright_config")
    cache = next(step for step in steps if step.get("id") == "playwright_cache")
    install = next(
        step for step in steps if step.get("name") == "Install Playwright Chromium for unpacked extension tests"
    )
    home = tmp_path / "runner home"
    runner_temp = tmp_path / "runner-temp"
    baked_dir = home / ".cache" / "ms-playwright"
    exe = baked_dir / "chromium-current" / "chrome"
    if browser != "missing":
        exe.parent.mkdir(parents=True)
        exe.touch()
        exe.chmod(0o644 if browser == "not-executable" else 0o755)
    uv = tmp_path / "uv"
    # A failing probe can print a valid path before returning a nonzero status.
    uv.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        "  *chromium.executable_path*)\n"
        '    printf "%s/chromium-current/chrome\\n" "$PLAYWRIGHT_BROWSERS_PATH"\n'
        '    exit "$PLAYWRIGHT_PROBE_EXIT" ;;\n'
        '  *) printf "1.2.3\\n" ;;\nesac\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    github_env = tmp_path / "github-env"
    github_output = tmp_path / "github-output"
    bash = shutil.which("bash")
    assert bash is not None

    subprocess.run(
        [bash, "-e", "-o", "pipefail", "-c", config["run"]],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(home),
            "RUNNER_TEMP": str(runner_temp),
            "PLAYWRIGHT_PROBE_EXIT": "1" if browser == "probe-error" else "0",
            "GITHUB_ENV": str(github_env),
            "GITHUB_OUTPUT": str(github_output),
        },
        check=True,
        timeout=10,
    )

    if browser == "executable":
        assert github_env.read_text() == f"PLAYWRIGHT_BROWSERS_PATH={baked_dir}\n"
        assert github_output.read_text().splitlines() == ["baked=true"]
    else:
        assert github_env.read_text() == f"PLAYWRIGHT_BROWSERS_PATH={runner_temp}/playwright-browsers\n"
        assert github_output.read_text().splitlines() == ["baked=false", "version=1.2.3"]
    unbaked = "steps.playwright_config.outputs.baked != 'true'"
    assert cache["if"] == unbaked
    assert cache["with"]["path"] == "${{ env.PLAYWRIGHT_BROWSERS_PATH }}"
    assert cache["with"]["key"].endswith("-${{ steps.playwright_config.outputs.version }}")
    assert install["if"] == f"{unbaked} && steps.playwright_cache.outputs.cache-hit != 'true'"


@pytest.mark.parametrize("name", sorted(_OWN_CONCURRENCY_POLICY))
def test_serialized_workflows_cancel_only_superseded_pull_request_runs(name: str) -> None:
    """A cancelled in-progress run marks its main commit failed, so only pull request runs may be cancelled."""
    assert _load_workflow(name)["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def test_workflow_steps_name_only_test_files_that_exist() -> None:
    """A step that names a missing test file fails collection instead of running the checks it was added for."""
    named = []
    for path in sorted(WORKFLOW_DIR.glob("*.yml")):
        for job in _load_workflow(path.name).get("jobs", {}).values():
            default = job.get("defaults", {}).get("run", {}).get("working-directory", ".")
            for step in job.get("steps", []):
                base = ROOT / step.get("working-directory", default)
                named += [(path.name, base / test) for test in _TEST_PATH.findall(step.get("run", ""))]
    assert named
    assert [(name, str(test.relative_to(ROOT))) for name, test in named if not test.is_file()] == []


@pytest.mark.parametrize(
    ("job", "command"),
    [
        ("plan", "scripts/testing/pytest_plan.py"),
        ("save-tia-map", "scripts.testing.pytest_probe merge"),
    ],
)
def test_pytest_static_analysis_uses_the_suite_python_version(job: str, command: str) -> None:
    """Live and cached static analysis must both run with the suite's Python syntax and constant folding."""
    steps = _load_workflow("pytest.yml")["jobs"][job]["steps"]
    run_analysis = next(index for index, step in enumerate(steps) if command in step.get("run", ""))
    [setup] = [step for step in steps[:run_analysis] if step.get("uses", "").startswith("actions/setup-python@")]
    assert re.fullmatch(r"actions/setup-python@[0-9a-f]{40}", setup["uses"])
    assert setup["with"]["python-version"] == "3.13"


def test_pytest_restores_only_base_cache_keys_after_blobless_checkout() -> None:
    """The plan restores computed ancestor keys from the same namespace as saved maps."""
    jobs = _load_workflow("pytest.yml")["jobs"]
    plan = jobs["plan"]["steps"]
    [checkout] = [step for step in plan if step.get("uses", "").startswith("actions/checkout@")]
    keys = next(step for step in plan if step.get("id") == "tia_keys")
    restore, fallback = [step for step in plan if step.get("uses", "").startswith("actions/cache/restore@")]
    [save] = [step for step in jobs["save-tia-map"]["steps"] if step.get("uses", "").startswith("actions/cache/save@")]
    assert all(
        re.fullmatch(r"[0-9a-f]{40}", step["uses"].partition("@")[2]) for step in (checkout, restore, fallback, save)
    )
    assert checkout["with"] == {"persist-credentials": False, "fetch-depth": 0, "filter": "blob:none"}
    assert plan.index(checkout) < plan.index(keys) < plan.index(restore) < plan.index(fallback)
    assert restore["with"]["key"] == "${{ steps.tia_keys.outputs.key }}"
    assert restore["with"]["restore-keys"] == "${{ steps.tia_keys.outputs.restore_keys }}"
    assert (
        fallback["if"]
        == f"steps.tia_keys.outputs.fallback_key != '' && steps.{restore['id']}.outputs.cache-matched-key == ''"
    )
    assert fallback["with"]["key"] == "${{ steps.tia_keys.outputs.fallback_key }}"
    assert fallback["with"]["restore-keys"] == "${{ steps.tia_keys.outputs.fallback_restore_keys }}"
    assert save["with"]["key"] == "tia-map-v3-${{ github.sha }}"
    assert restore["with"]["path"] == fallback["with"]["path"] == save["with"]["path"]


def test_pytest_gate_allows_only_success_and_explicit_skips() -> None:
    """The stable required check must reject failed plans, cancelled shards and accidental skips."""
    gate = _load_workflow("pytest.yml")["jobs"]["pytest"]
    assert gate["if"] == "always()"
    assert gate["needs"] == ["plan", "test", "test-314"]
    [step] = gate["steps"]
    assert step["env"] == {
        "PLAN_RESULT": "${{ needs.plan.result }}",
        "TEST_313_RESULT": "${{ needs.test.result }}",
        "TEST_314_RESULT": "${{ needs.test-314.result }}",
        "RUN_313": "${{ needs.plan.outputs.run_313 }}",
        "RUN_314": "${{ needs.plan.outputs.run_314 }}",
    }
    bash = shutil.which("bash")
    assert bash is not None
    for plan, py313, py314, run313, run314, expected in (
        ("success", "success", "success", "true", "true", 0),
        ("success", "skipped", "skipped", "false", "false", 0),
        ("failure", "skipped", "skipped", "false", "false", 1),
        ("cancelled", "skipped", "skipped", "", "", 1),
        ("success", "cancelled", "success", "true", "true", 1),
        ("success", "success", "failure", "true", "true", 1),
        ("success", "skipped", "success", "true", "true", 1),
        ("success", "success", "skipped", "true", "", 1),
    ):
        result = subprocess.run(
            [bash, "-c", step["run"]],
            env={
                **os.environ,
                "PLAN_RESULT": plan,
                "TEST_313_RESULT": py313,
                "TEST_314_RESULT": py314,
                "RUN_313": run313,
                "RUN_314": run314,
            },
            capture_output=True,
            check=False,
            timeout=10,
        )
        assert result.returncode == expected, result.stdout
