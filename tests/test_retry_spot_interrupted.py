"""Check the security policy and rerun decisions of the Spot interruption workflow."""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any
from unittest.mock import Mock

import pytest

from tests.test_ci_workflow_permissions import WORKFLOW_DIR, _job_permissions, _load_workflow

_RETRY_WORKFLOW = "retry-spot-interrupted.yml"
_REPO = "mindroom-ai/mindroom"
_RUNS_QUERY = f"/repos/{_REPO}/actions/workflows/42/runs?branch=topic%2Fa%2Bb&event=pull_request&per_page=10"


def test_spot_retry_runs_privileged_code_only_from_the_default_branch() -> None:
    """The write-token workflow never checks out code or interpolates upstream run data into scripts."""
    workflow = _load_workflow(_RETRY_WORKFLOW)
    assert workflow["on"] == {
        "workflow_run": {
            "workflows": [
                _load_workflow(name)["name"]
                for name in ("pytest.yml", "smoke-stacks.yml", "pre-commit.yml", "chat-contract.yml")
            ],
            "types": ["completed"],
        },
    }
    assert workflow["permissions"] == _job_permissions(workflow, "retry") == {"actions": "write", "checks": "read"}
    assert list(workflow["jobs"]) == ["retry"]
    job = workflow["jobs"]["retry"]
    assert job["runs-on"] == "ubuntu-latest"
    assert " ".join(job["if"].split()) == (
        "github.repository == 'mindroom-ai/mindroom' "
        "&& github.event.workflow_run.head_repository.full_name == github.repository "
        "&& github.event.workflow_run.run_attempt == 1 "
        "&& (github.event.workflow_run.conclusion == 'failure' || github.event.workflow_run.conclusion == 'cancelled')"
    )
    [step] = job["steps"]
    assert "uses" not in job
    assert "uses" not in step
    assert "${{" not in step["run"]


@pytest.fixture
def spot_retry_script(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Import the checked-in workflow's exact Python without running its entry point."""
    [step] = _load_workflow(_RETRY_WORKFLOW)["jobs"]["retry"]["steps"]
    script = step["run"].removeprefix("python3 - <<'PY'\n").removesuffix("\nPY\n")
    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=AssertionError("Unexpected live GitHub API call")))
    namespace: dict[str, Any] = {"__name__": "retry_spot_interrupted"}
    exec(compile(script, str(WORKFLOW_DIR / _RETRY_WORKFLOW), "exec"), namespace)  # noqa: S102 - fixed, local workflow source.
    return namespace


@pytest.mark.parametrize(
    ("conclusion", "runner", "message", "extra_failure", "action"),
    [
        ("failure", "aws-4vcpu-spot_123", "Lost communication with the server", None, "rerun-failed-jobs"),
        ("cancelled", "aws-8vcpu-spot_123", "The runner has received a shutdown signal", None, "rerun"),
        ("cancelled", "aws-8vcpu-spot_123", "The runner has received a shutdown signal", "pytest", "rerun"),
        ("cancelled", "aws-16vcpu-spot_123", "Canceling since a higher priority request is waiting", None, None),
        ("failure", "aws-8vcpu-spot_123", "Lost communication with the server", "other shard", None),
        ("failure", "aws-8vcpu_123", "The runner has received a shutdown signal", None, None),
    ],
    ids=[
        "spot-failure",
        "spot-cancellation",
        "spot-cancellation-with-gate",
        "concurrency-cancellation",
        "mixed-failures",
        "on-demand",
    ],
)
def test_spot_retry_only_retries_interrupted_spot_jobs(
    spot_retry_script: dict[str, Any],
    *,
    conclusion: str,
    runner: str,
    message: str,
    extra_failure: str | None,
    action: str | None,
) -> None:
    """Retry cancelled shards in a full rerun, but preserve passed shards where possible."""
    jobs = [{"id": 1, "name": "test shard", "runner_name": runner, "conclusion": conclusion}]
    annotations = {1: [{"message": message}]}
    if extra_failure:
        extra_runner = "GitHub Actions 2" if extra_failure == "pytest" else "aws-8vcpu-spot_234"
        jobs.append({"id": 2, "name": extra_failure, "runner_name": extra_runner, "conclusion": "failure"})
        annotations[2] = [{"message": "Step failed"}]
    assert spot_retry_script["decide_retry_action"]("pytest", jobs, annotations) == action


@pytest.mark.parametrize(
    ("sibling_conclusion", "action"),
    [
        ("timed_out", None),
        ("action_required", None),
        (None, None),
        ("skipped", "rerun-failed-jobs"),
        ("neutral", "rerun-failed-jobs"),
    ],
)
def test_spot_retry_vetoes_unexpected_sibling_conclusions(
    spot_retry_script: dict[str, Any],
    sibling_conclusion: str | None,
    action: str | None,
) -> None:
    """A Spot interruption does not justify retrying a separate timeout or unexpected job result."""
    jobs = [
        {"id": 1, "name": "test shard 1", "runner_name": "aws-8vcpu-spot_123", "conclusion": "failure"},
        {"id": 2, "name": "test shard 2", "runner_name": "aws-8vcpu-spot_234", "conclusion": sibling_conclusion},
    ]
    annotations = {1: [{"message": "Lost communication with the server"}]}
    assert spot_retry_script["decide_retry_action"]("pytest", jobs, annotations) == action


@pytest.fixture
def spot_retry_for_pull_request(
    spot_retry_script: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Give the workflow the GitHub context of an upstream pull request run."""
    for key, value in {
        "GH_TOKEN": "test-token",
        "REPO": _REPO,
        "RUN_ID": "100",
        "WORKFLOW_ID": "42",
        "WORKFLOW_NAME": "pytest",
        "EVENT_NAME": "pull_request",
        "HEAD_BRANCH": "topic/a+b",
        "CREATED_AT": "2026-12-09T10:00:00Z",
    }.items():
        monkeypatch.setenv(key, value)
    return spot_retry_script


def _api_response(payload: object) -> BytesIO:
    return BytesIO(json.dumps(payload).encode("utf-8"))


def _api_calls(urlopen: Mock) -> list[tuple[str, str]]:
    return [(request.get_method(), request.full_url) for request in (call.args[0] for call in urlopen.call_args_list)]


def test_spot_retry_ignores_superseded_pull_request_runs(spot_retry_for_pull_request: dict[str, Any]) -> None:
    """A newer run from the same head repository stops processing before any jobs are fetched or rerun."""
    newer_run = {"id": 101, "created_at": "2026-12-09T10:01:00Z", "head_repository": {"full_name": _REPO}}
    urlopen = spot_retry_for_pull_request["urlopen"]
    urlopen.side_effect = [_api_response({"workflow_runs": [newer_run]})]

    spot_retry_for_pull_request["main"]()

    assert _api_calls(urlopen) == [("GET", f"https://api.github.com{_RUNS_QUERY}")]


@pytest.mark.parametrize(("conclusion", "endpoint"), [("failure", "rerun-failed-jobs"), ("cancelled", "rerun")])
def test_spot_retry_pages_and_posts_despite_newer_runs_from_forks(
    spot_retry_for_pull_request: dict[str, Any],
    conclusion: str,
    endpoint: str,
) -> None:
    """A same-branch fork cannot suppress a retry for a Spot job and annotation found on later pages."""
    runs = [
        {"id": 101, "created_at": "2026-12-09T10:01:00Z", "head_repository": {"full_name": "someone/mindroom"}},
        {"id": 102, "created_at": "2026-12-09T10:02:00Z", "head_repository": None},
        {"id": 99, "created_at": "2026-12-09T09:59:00Z", "head_repository": {"full_name": _REPO}},
    ]
    spot_job = {"id": 314, "name": "test shard", "runner_name": "aws-16vcpu-spot_123", "conclusion": conclusion}
    urlopen = spot_retry_for_pull_request["urlopen"]
    urlopen.side_effect = [
        _api_response({"workflow_runs": runs}),
        _api_response({"jobs": [{"id": job_id, "conclusion": "success"} for job_id in range(1, 101)]}),
        _api_response({"jobs": [spot_job]}),
        _api_response([{"message": "Unrelated notice"}] * 100),
        _api_response([{"message": "The runner has received a shutdown signal"}]),
        BytesIO(),
    ]

    spot_retry_for_pull_request["main"]()

    repo_url = f"https://api.github.com/repos/{_REPO}"
    run_url = f"{repo_url}/actions/runs/100"
    jobs_url = f"{run_url}/attempts/1/jobs?per_page=100"
    annotations_url = f"{repo_url}/check-runs/314/annotations?per_page=100"
    assert _api_calls(urlopen) == [
        ("GET", f"https://api.github.com{_RUNS_QUERY}"),
        ("GET", f"{jobs_url}&page=1"),
        ("GET", f"{jobs_url}&page=2"),
        ("GET", f"{annotations_url}&page=1"),
        ("GET", f"{annotations_url}&page=2"),
        ("POST", f"{run_url}/{endpoint}"),
    ]
