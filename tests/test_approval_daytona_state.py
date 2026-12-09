"""Persisted native approvals keep Daytona's cwd and sandbox within one reply."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from hashlib import sha256
from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config
from mindroom.constants import tracking_dir
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.daytona_helpers import FakeDaytona
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

_CWD = "/home/daytona/project"
_ROOT_FILE = "/home/daytona/state.txt"
_PROJECT_FILE = f"{_CWD}/state.txt"
_IGNORED_METADATA_KEY = "mindroom_toolkit_state"
_INVALID_CHECKPOINTS = frozenset(
    {"deleted", "empty-toolkit-state", "corrupt", "version", "session_id", "run_id", "agent_id", "symlink"},
)
_IDENTITY = ToolExecutionIdentity(
    channel="matrix",
    agent_name="general",
    requester_id="@user:example.org",
    room_id="!room:example.org",
    thread_id="$thread",
    resolved_thread_id="$thread",
    session_id="approval-session",
)


def _config(sandbox_id: str | None, *, gate_files: bool, sandbox_os_user: str | None = None) -> Config:
    required = ["calculate", *(["daytona_files"] if gate_files else [])]
    return Config.model_validate(
        {
            "defaults": {"tools": []},
            "memory": {"backend": "none"},
            "agents": {
                "general": {
                    "display_name": "General",
                    "tools": [
                        {"daytona": {"sandbox_id": sandbox_id, "sandbox_os_user": sandbox_os_user}},
                        "calculator",
                    ],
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
    }.get(
        scenario,
        [calls(cd), calls(mutate, calc)] if scenario in _INVALID_CHECKPOINTS else [calls(cd), calls(mutate)],
    )

    async def interrupt() -> None:
        assert interruption is not None
        raise interruption

    return ScriptedModel([*turns, [Await(interrupt)] if interruption is not None else answer("Ready")])


def _assert_file_results(record: RunRecord, files: dict[str, str], *, scenario: str) -> None:
    refused = scenario in _INVALID_CHECKPOINTS or scenario == "missing"
    expected = {_ROOT_FILE: "root"}
    if scenario != "explicit-delete":
        expected[_PROJECT_FILE] = "before" if refused else "updated"
    assert files == expected
    if refused:
        results = {tool.tool_call_id: tool.result for tool in record.tools or ()}
        failure = json.loads(str(results["mutate"]))
        assert failure["status"] == "error"
        if scenario != "missing":
            assert "Cannot safely resume Daytona call" in failure["message"]
            assert json.loads(str(results["calc"]))["result"] == 5
            if scenario == "empty-toolkit-state":
                assert "no valid sandbox state checkpoint" in failure["message"]
        else:
            assert "Cannot reconnect" in failure["message"]


def _tamper(
    scenario: str,
    sdk: FakeDaytona,
    store: ConversationStore,
    session: ConversationSession,
    paused: RunRecord,
    checkpoint: Path,
    envelope: dict,
    replacement: Path,
) -> dict[str, str] | None:
    other = None
    if scenario.startswith("forged-metadata"):
        other = sdk.add_sandbox("other")
        forged_states = (
            {}
            if scenario.endswith("empty")
            else {
                "daytona": envelope["toolkits"]["daytona"]
                | {"working_directory": "/home/daytona", "established_sandbox_id": other.id},
            }
        )
        paused.metadata = {**(paused.metadata or {}), _IGNORED_METADATA_KEY: {"version": 1, "toolkits": forged_states}}
    elif scenario == "deleted":
        checkpoint.unlink()
        # Even a formerly legitimate envelope copied to worker-writable metadata cannot replace the file.
        paused.metadata = {**(paused.metadata or {}), _IGNORED_METADATA_KEY: envelope}
    elif scenario == "corrupt":
        checkpoint.write_text("{", encoding="utf-8")
    elif scenario == "empty-toolkit-state":
        checkpoint.write_text(json.dumps({**envelope, "toolkits": {}}), encoding="utf-8")
    elif scenario == "symlink":
        checkpoint.rename(replacement)
        checkpoint.symlink_to(replacement)
    elif scenario in _INVALID_CHECKPOINTS:
        checkpoint.write_text(json.dumps({**envelope, scenario: "mismatched"}), encoding="utf-8")
    if other is not None or scenario == "deleted":
        store.save_run(session, paused, record_usage=False)
    return None if other is None else other.files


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
        *sorted(_INVALID_CHECKPOINTS),
        "forged-metadata-empty",
        "forged-metadata-sandbox",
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
    digest = sha256(f"{attempt.session_id}\0{run_id}".encode()).hexdigest()
    checkpoint = tracking_dir(paths) / "toolkit_run_state" / f"{digest}.json"
    assert _IGNORED_METADATA_KEY not in (paused.metadata or {})
    payload = checkpoint.read_text(encoding="utf-8")
    envelope = json.loads(payload)
    assert (envelope["version"], envelope["session_id"], envelope["run_id"], envelope["agent_id"]) == (
        1,
        attempt.session_id,
        run_id,
        "general",
    )
    states = envelope["toolkits"]
    if scenario == "gated-cd-batch":
        assert states["daytona"]["working_directory"] == "/home/daytona"
        assert states["daytona"]["established_sandbox_id"] is None
    else:
        assert states["daytona"]["working_directory"] == _CWD
    assert "fixture-key" not in payload
    assert "fixture-env" not in payload

    sandbox_id = explicit_id or "auto1"
    files = sdk.sandboxes[sandbox_id].files
    files.update({_ROOT_FILE: "root", _PROJECT_FILE: "before"})
    if scenario == "missing":
        sdk.sandboxes.pop(sandbox_id)
    replacement = tmp_path / "other-checkpoint.json"
    other = _tamper(scenario, sdk, store, session, paused, checkpoint, envelope, replacement)

    with pytest.raises(type(interruption)) if interruption is not None else nullcontext():
        for leg in range(2 if scenario == "chained" else 1):
            assert isinstance(attempt, PausedAttempt)
            if leg:
                halfway = store.get_run(run_id)
                assert isinstance(halfway, RunRecord)
                assert halfway.status is RunStatus.paused
                assert json.loads(checkpoint.read_text(encoding="utf-8")) == envelope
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
    if scenario == "symlink":
        assert checkpoint.is_symlink()
        assert replacement.read_text(encoding="utf-8") == payload
    else:
        assert not checkpoint.exists()
    if other is not None:
        assert other == {}
    assert sdk.created == ([] if explicit_id else [sandbox_id])
    _assert_file_results(terminal, files, scenario=scenario)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sandbox_id", "reloaded_id", "reloaded_user"),
    [
        pytest.param("sandbox-a", "sandbox-b", "daytona", id="sandbox-id"),
        pytest.param(None, None, "root", id="sandbox-os-user"),
    ],
)
async def test_first_daytona_approval_refuses_changed_sandbox_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sandbox_id: str | None,
    reloaded_id: str | None,
    reloaded_user: str,
) -> None:
    """The first Daytona call cannot switch sandboxes or change the sandbox's OS user after a config reload."""
    sdk = FakeDaytona(monkeypatch)
    original = sdk.add_sandbox("sandbox-a")
    replacement = sdk.add_sandbox("sandbox-b")
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(_config(sandbox_id, gate_files=True, sandbox_os_user="daytona"), paths)
    get_runtime_credentials_manager(paths).save_credentials("daytona", {"api_key": "fixture-key"})
    write = tool_call("daytona_files", "write", action="create_file", path="state.txt", content="approved")
    install_model_providers(monkeypatch, {"default": ScriptedModel([calls(write), answer("Done")])})

    prompt = "Write the file."
    attempt = await respond("general", prompt, config=config, runtime_paths=paths, identity=_IDENTITY)
    assert isinstance(attempt, PausedAttempt)
    assert not sdk.lookups
    assert not sdk.created
    approvals = approval_calls_for(attempt, default_agent="general", toolkit_names={"daytona_files": "daytona"})
    reloaded = bind_runtime_paths(_config(reloaded_id, gate_files=True, sandbox_os_user=reloaded_user), paths)
    resumed = await resume(
        approval_executor(reloaded, paths),
        attempt,
        approvals,
        agent_name="general",
        identity=_IDENTITY,
        config=reloaded,
        runtime_paths=paths,
        decisions={"write": True},
        request_body=prompt,
    )

    assert isinstance(resumed, CompletedApprovalRun)
    assert not sdk.lookups
    assert not sdk.created
    assert not original.files
    assert not replacement.files
    store = create_session_storage("general", reloaded, paths, _IDENTITY)
    terminal = store.get_run(attempt.run_id)
    assert isinstance(terminal, RunRecord)
    [tool] = terminal.tools or ()
    failure = json.loads(str(tool.result))
    assert failure["status"] == "error"
    assert "sandbox configuration changed" in failure["message"]
