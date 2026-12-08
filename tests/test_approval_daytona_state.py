"""Persisted native approvals keep Daytona's cwd and sandbox within one reply."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from typing import TYPE_CHECKING

import pytest

from mindroom.approval.resume import resume_inputs
from mindroom.config.main import Config
from mindroom.constants import TOOLKIT_RUN_STATE_KEY
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.run_storage import RunStorage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.daytona_helpers import FakeDaytona
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.history_helpers import _ALL_HISTORY_SETTINGS
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from pathlib import Path

_CWD = "/home/daytona/project"
_ROOT_FILE = "/home/daytona/state.txt"
_PROJECT_FILE = f"{_CWD}/state.txt"
_IDENTITY = ToolExecutionIdentity(
    channel="matrix",
    agent_name="general",
    requester_id="@user:example.org",
    room_id="!room:example.org",
    thread_id="$thread",
    resolved_thread_id="$thread",
    session_id="approval-session",
)


def _config(sandbox_id: str | None, *, gate_files: bool) -> Config:
    required = ["calculate", *(["daytona_files"] if gate_files else [])]
    return Config.model_validate(
        {
            "defaults": {"tools": []},
            "memory": {"backend": "none"},
            "agents": {
                "general": {
                    "display_name": "General",
                    "tools": [{"daytona": {"sandbox_id": sandbox_id}}, "calculator"],
                },
            },
            "models": {"default": {"provider": "synthetic", "id": "synthetic"}},
            "tool_approval": {
                "default": "auto_approve",
                "rules": [{"match": name, "action": "require_approval"} for name in required],
            },
            "background_tool_jobs": {"enabled": False},
        },
    )


def _model(scenario: str, interruption: BaseException | None) -> ScriptedModel:
    cd = tool_call("daytona_run", "cd", action="shell", command=f"cd {_CWD}")
    gated_cd = tool_call("daytona_files", "cd", action="change_directory", path=_CWD)
    mutate = (
        tool_call("daytona_files", "mutate", action="delete_file", path="state.txt")
        if scenario == "explicit-delete"
        else tool_call("daytona_files", "mutate", action="create_file", path="state.txt", content="updated")
    )
    calc = tool_call("calculate", "calc", action="add", a=2, b=3)
    calc_again = tool_call("calculate", "calc-again", action="add", a=5, b=6)
    turns = {
        "ungated-cd-batch": [calls(cd, mutate)],
        "gated-cd-batch": [calls(gated_cd, mutate)],
        "unrelated": [calls(cd), calls(calc), calls(mutate)],
        "chained": [calls(cd), calls(calc), calls(calc_again), calls(mutate)],
        "legacy": [calls(cd), calls(mutate, calc)],
        "corrupt": [calls(cd), calls(mutate, calc)],
    }.get(scenario, [calls(cd), calls(mutate)])

    async def interrupt() -> None:
        assert interruption is not None
        raise interruption

    return ScriptedModel([*turns, [Await(interrupt)] if interruption is not None else answer("Ready")])


def _assert_file_results(record: RunRecord, files: dict[str, str], *, scenario: str) -> None:
    expected = {_ROOT_FILE: "root"}
    if scenario != "explicit-delete":
        expected[_PROJECT_FILE] = "before" if scenario in {"missing", "legacy", "corrupt"} else "updated"
    assert files == expected
    if scenario in {"missing", "legacy", "corrupt"}:
        results = {tool.tool_call_id: tool.result for tool in record.tools or ()}
        failure = json.loads(str(results["mutate"]))
        assert failure["status"] == "error"
        if scenario != "missing":
            assert "Cannot safely resume Daytona call" in failure["message"]
            assert json.loads(str(results["calc"]))["result"] == 5
        else:
            assert "Cannot reconnect" in failure["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "write",
        "explicit-delete",
        "unrelated",
        "chained",
        "ungated-cd-batch",
        "gated-cd-batch",
        "missing",
        "legacy",
        "corrupt",
        "error",
        "cancelled",
    ],
)
async def test_native_approval_preserves_daytona_state(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Resume from SQLite with a rebuilt toolkit; only the original sandbox and project file may change."""
    sdk = FakeDaytona(monkeypatch)
    explicit_id = "selected" if scenario in {"explicit-delete", "gated-cd-batch"} else None
    if explicit_id is not None:
        sdk.add_sandbox(explicit_id)
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(_config(explicit_id, gate_files=scenario not in {"unrelated", "chained"}), paths)
    get_runtime_credentials_manager(paths).save_credentials(
        "daytona",
        {"api_key": "fixture-key", "sandbox_env_vars": {"EXAMPLE": "fixture-env"}},
    )
    interruption = {"error": RuntimeError("fixture failure"), "cancelled": asyncio.CancelledError()}.get(scenario)
    model = _model(scenario, interruption)
    install_model_providers(monkeypatch, {"default": model})

    prompt = "Operate on the project file."
    attempt = await respond("general", prompt, config=config, runtime_paths=paths, identity=_IDENTITY)
    assert isinstance(attempt, PausedAttempt)
    run_id = attempt.run_id
    store = create_session_storage("general", config, paths, _IDENTITY)
    paused = store.get_run(run_id)
    session = store.load_session(attempt.session_id)
    assert session is not None
    assert isinstance(paused, RunRecord)
    assert paused.status is RunStatus.paused
    assert paused.metadata is not None
    envelope = paused.metadata[TOOLKIT_RUN_STATE_KEY]
    assert envelope["version"] == 1
    if scenario == "gated-cd-batch":
        assert envelope["toolkits"] == {}
    else:
        assert envelope["toolkits"]["daytona"]["working_directory"] == _CWD
    payload = json.dumps(envelope)
    assert "fixture-key" not in payload
    assert "fixture-env" not in payload
    _, context = resume_inputs(
        paused,
        RunStorage(store, session, None),
        _ALL_HISTORY_SETTINGS,
        None,
        user_id=_IDENTITY.requester_id,
        model_name="default",
        history_scope=None,
    )
    assert TOOLKIT_RUN_STATE_KEY not in (context(run_id).metadata or {})

    sandbox_id = explicit_id or "auto1"
    files = sdk.sandboxes[sandbox_id].files
    files.update({_ROOT_FILE: "root", _PROJECT_FILE: "before"})
    if scenario == "missing":
        sdk.sandboxes.pop(sandbox_id)
    if scenario in {"legacy", "corrupt"}:
        if scenario == "legacy":
            paused.metadata.pop(TOOLKIT_RUN_STATE_KEY)
        else:
            paused.metadata[TOOLKIT_RUN_STATE_KEY] = {**envelope, "version": 0}
        store.save_run(session, paused, record_usage=False)

    with pytest.raises(type(interruption)) if interruption is not None else nullcontext():
        for leg in range(2 if scenario == "chained" else 1):
            assert isinstance(attempt, PausedAttempt)
            if leg:
                halfway = store.get_run(run_id)
                assert isinstance(halfway, RunRecord)
                assert halfway.status is RunStatus.paused
                assert (halfway.metadata or {})[TOOLKIT_RUN_STATE_KEY] == envelope
            approvals = approval_calls_for(
                attempt,
                default_agent="general",
                toolkit_names={"daytona_files": "daytona", "calculate": "calculator"},
            )
            attempt = await resume(
                approval_executor(config, paths),
                attempt,
                approvals,
                agent_name="general",
                identity=_IDENTITY,
                config=config,
                runtime_paths=paths,
                decisions={call.tool_call_id: True for call in approvals},
                request_body=prompt,
            )

    if interruption is None:
        assert isinstance(attempt, CompletedApprovalRun)
    terminal = store.get_run(run_id)
    assert isinstance(terminal, RunRecord)
    expected_status = {"error": RunStatus.error, "cancelled": RunStatus.cancelled}.get(scenario, RunStatus.completed)
    assert terminal.status is expected_status
    assert TOOLKIT_RUN_STATE_KEY not in (terminal.metadata or {})
    assert sdk.created == ([] if explicit_id else [sandbox_id])
    _assert_file_results(terminal, files, scenario=scenario)
