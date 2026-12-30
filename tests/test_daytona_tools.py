"""Tests for Daytona sandbox selection, configuration isolation, and file and command I/O."""

from __future__ import annotations

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import pytest
from daytona import (
    CreateSandboxFromSnapshotParams,
    Daytona,
    DaytonaConflictError,
    DaytonaNotFoundError,
    ListSandboxesQuery,
    SandboxState,
)
from daytona_api_client import Configuration

from mindroom.constants import resolve_runtime_paths
from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

if TYPE_CHECKING:
    from pathlib import Path

_REGISTRY = builtin_tool_registry()
_TOOL_CLASS = cast("Any", _REGISTRY.factory("daytona")())
_WORKER = ResolvedWorkerTarget(
    worker_scope="user",
    routing_agent_name="coder",
    execution_identity=None,
    tenant_id=None,
    account_id=None,
    worker_key="v1:default:user:alice",
)


def _tool(client: Mock, **kwargs: object) -> Any:  # noqa: ANN401
    tool = _TOOL_CLASS(api_key="test-key", **kwargs)
    tool._client = client
    return tool


def _sandbox(sandbox_id: str, state: str = SandboxState.STARTED) -> SimpleNamespace:
    process = SimpleNamespace(exec=Mock(return_value=SimpleNamespace(exit_code=0, result=sandbox_id)))
    return SimpleNamespace(
        id=sandbox_id,
        name=sandbox_id,
        state=state,
        process=process,
        public=False,
        env={},
        user="daytona",
        refresh_data=Mock(),
        wait_for_sandbox_start=Mock(),
    )


def test_daytona_api_key_and_tls_are_instance_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambient API key cannot construct the toolkit, and disabling TLS cannot affect another client."""
    monkeypatch.setenv("DAYTONA_API_KEY", "ambient-daytona-key")
    with pytest.raises(ValueError, match="Daytona API key is required"):
        _TOOL_CLASS()

    original_init = Configuration.__init__
    api_client = SimpleNamespace(configuration=Configuration(host="https://daytona.invalid"), rest_client=None)
    _TOOL_CLASS._disable_client_tls_verification(SimpleNamespace(_api_client=api_client, _http_client=None))
    assert api_client.configuration.verify_ssl is False
    assert Configuration.__init__ is original_init
    assert Configuration().verify_ssl is True


def test_daytona_file_paths_and_shell_cwd_are_stateless() -> None:
    """Forward cd as shell code, never change the next call's cwd, and preserve file bytes and quoting."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("existing")
    client.get.return_value = sandbox
    tool = _tool(client, sandbox_id="existing", auto_create_sandbox=False, sandbox_labels={"language": "custom"})
    payload = "hello 'world'\nEOF\n"

    def execute(command: str, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(exit_code=0, result=payload if command.startswith("cat ") else "ok")

    execute_mock = sandbox.process.exec
    execute_mock.side_effect = execute
    sandbox.process.code_run = Mock(return_value=SimpleNamespace(result="42"))
    assert tool.daytona_run("code", code="x = true\nprint(x)") == "42"
    sandbox.process.code_run.assert_called_once_with("x = True\nprint(x)")
    assert tool.daytona_run("shell", command='cd "my project"', cwd="./project/../work") == "ok"
    execute_mock.assert_called_with('cd "my project"', cwd="/home/daytona/work")
    assert tool.daytona_run("shell", command="ls") == "ok"
    execute_mock.assert_called_with("ls", cwd="/home/daytona")

    path = "sub/a file.txt"
    assert (
        tool.daytona_files("create_file", path=path, content=payload)
        == "File created/updated: /home/daytona/sub/a file.txt"
    )
    encoded = base64.b64encode(payload.encode()).decode()
    execute_mock.assert_called_with(f"printf %s {encoded} | base64 -d > '/home/daytona/sub/a file.txt'")
    assert tool.daytona_inspect("read_file", path=path) == payload
    execute_mock.assert_called_with("cat '/home/daytona/sub/a file.txt'")
    assert tool.daytona_inspect("list_files") == "Contents of /home/daytona:\nok"
    execute_mock.assert_called_with("ls -la /home/daytona")
    assert tool.daytona_files("delete_file", path=path) == "Deleted: /home/daytona/sub/a file.txt"
    execute_mock.assert_called_with("rm -f '/home/daytona/sub/a file.txt'")
    client.list.assert_not_called()
    client.create.assert_not_called()


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        pytest.param(
            'values  = {"true": true, "json": \'{"ok": false}\', "é\u2028": none}\t# false  \r\n'
            'f"true {{false}} {false!r} {true_value} {null}"',
            'values  = {"true": True, "json": \'{"ok": false}\', "é\u2028": None}\t# false  \r\n'
            'f"true {{false}} {False!r} {true_value} {null}"',
            id="quoted-text-and-expressions",
        ),
        pytest.param("value = true\nother = (none", "value = true\nother = (none", id="tokenizer-error"),
    ],
)
def test_daytona_prepares_only_python_literal_names(code: str, expected: str) -> None:
    """Normalize literal names without changing other text or partially rewriting incomplete input."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("existing")
    client.get.return_value = sandbox
    sandbox.process.code_run = Mock(return_value=SimpleNamespace(result="ok"))

    assert _tool(client, sandbox_id="existing").daytona_run("code", code=code) == "ok"
    sandbox.process.code_run.assert_called_once_with(expected)


@pytest.mark.parametrize(
    ("function", "kwargs", "message"),
    [
        ("daytona_run", {"action": "code", "code": "print(1)", "cwd": "project"}, "'cwd' cannot be used"),
        ("daytona_run", {"action": "shell", "command": "pwd", "cwd": " \t"}, "cwd is required"),
        ("daytona_run", {"action": "shell", "command": "pwd", "cwd": ""}, "cwd is required"),
        ("daytona_run", {"action": "shell", "command": " "}, "command is required"),
        ("daytona_run", {"action": "shell", "code": "print(1)", "command": "pwd"}, "'code' cannot be used"),
        ("daytona_files", {"action": "change_directory", "path": "project"}, "Unsupported"),
    ],
)
def test_daytona_validates_before_sdk_calls(
    monkeypatch: pytest.MonkeyPatch,
    function: str,
    kwargs: dict[str, str],
    message: str,
) -> None:
    """Invalid actions and cwd cannot reach the SDK, even with a configured sandbox."""
    monkeypatch.setattr(_TOOL_CLASS, "_get_client", lambda *_: pytest.fail("Daytona client requested"))
    tool = _TOOL_CLASS(api_key="test-key", sandbox_id="mine")
    result = json.loads(getattr(tool, function)(**kwargs))
    assert result["status"] == "error"
    assert message in result["message"]


def test_daytona_api_key_only_reuses_worker_sandbox_across_toolkit_builds(tmp_path: Path) -> None:
    """A new toolkit in a later reply or approval resume recovers the same sandbox without a stored ID."""
    assert _REGISTRY.entries["daytona"].managed_init_args == (ToolManagedInitArg.WORKER_TARGET,)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={"DAYTONA_API_KEY": "test-key"})
    client = Mock(spec=Daytona)
    sandbox = _sandbox("kept")
    gone = _sandbox("gone", SandboxState.DESTROYED)
    client.list.side_effect = [iter([gone]), iter([gone, sandbox])]
    client.create.return_value = sandbox
    sandbox.env = None  # A Daytona list result omits environment values.

    def refresh(*, request_timeout: float) -> None:
        assert request_timeout == 300
        sandbox.env = {}

    sandbox.refresh_data.side_effect = refresh
    first, second = (
        cast("Any", get_tool_by_name("daytona", paths, tools=_REGISTRY, worker_target=_WORKER)) for _ in range(2)
    )
    assert first is not second
    first._client = second._client = client
    assert first.daytona_run("shell", command="pwd") == "kept"
    assert second.daytona_run("shell", command="pwd") == "kept"

    labels = {
        "created_by": "mindroom",
        "mindroom_worker": hashlib.sha256(b"v1:default:user:alice").hexdigest()[:32],
        "language": "python",
        "persistent": "true",
    }
    assert client.list.call_count == 2
    for lookup in client.list.call_args_list:
        assert lookup.args == (ListSandboxesQuery(labels=labels),)
        assert lookup.kwargs == {"request_timeout": 300}
    client.get.assert_not_called()
    client.start.assert_not_called()
    client.create.assert_called_once()
    assert client.create.call_args.args[0].labels == labels
    sandbox.refresh_data.assert_called_once_with(request_timeout=300)


@pytest.mark.parametrize("winner_state", [SandboxState.CREATING, SandboxState.STOPPED])
def test_daytona_concurrent_toolkit_builds_recover_from_create_conflict(winner_state: SandboxState) -> None:
    """Two toolkits choose the same name on a miss; the loser finds and readies the winner."""
    first, second = Mock(spec=Daytona), Mock(spec=Daytona)
    started, match = _sandbox("winner"), _sandbox("winner", winner_state)
    first.list.return_value = iter(())
    second.list.side_effect = [iter(()), iter([match])]
    ready = Barrier(2)
    created = Event()

    def create(_params: CreateSandboxFromSnapshotParams, *, timeout: int) -> SimpleNamespace:
        assert timeout == 17
        ready.wait(timeout=5)
        created.set()
        return started

    def conflict(_params: CreateSandboxFromSnapshotParams, *, timeout: int) -> None:
        assert timeout == 17
        ready.wait(timeout=5)
        assert created.wait(timeout=5)
        msg = "name already exists"
        raise DaytonaConflictError(msg)

    first.create.side_effect, second.create.side_effect = create, conflict
    options = {
        "worker_target": _WORKER,
        "sandbox_target": "eu",
        "sandbox_labels": {"installation": "prod"},
        "timeout": 17,
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = [pool.submit(_tool(client, **options).daytona_run, "shell", command="pwd") for client in (first, second)]
        assert a.result(timeout=10) == b.result(timeout=10) == "winner"

    first.create.assert_called_once()
    second.create.assert_called_once()
    params = first.create.call_args.args[0]
    assert params.labels["installation"] == "prod"
    identity = json.dumps([params.labels, "eu"], sort_keys=True)
    assert (
        params.name
        == second.create.call_args.args[0].name
        == f"mindroom-{hashlib.sha256(identity.encode()).hexdigest()[:24]}"
    )
    query = ListSandboxesQuery(labels=params.labels, targets=["eu"])
    first.list.assert_called_once_with(query, request_timeout=17)
    assert second.list.call_count == 2
    second.list.assert_called_with(query, request_timeout=17)
    match.refresh_data.assert_called_once_with(request_timeout=17)
    if winner_state == SandboxState.CREATING:
        match.wait_for_sandbox_start.assert_called_once_with(timeout=17)
        second.start.assert_not_called()
    else:
        second.start.assert_called_once_with(match, timeout=17)
        match.wait_for_sandbox_start.assert_not_called()


def test_daytona_create_conflict_without_match_does_not_create_again() -> None:
    """A conflicting name outside the lookup does not permit an alternate creation."""
    client = Mock(spec=Daytona)
    client.list.return_value = iter(())
    client.create.side_effect = DaytonaConflictError("name already exists")
    result = _tool(client, worker_target=_WORKER).daytona_run("shell", command="pwd")
    assert "name already exists" in json.loads(result)["message"]
    assert client.list.call_count == 2
    client.create.assert_called_once()


def test_daytona_concurrent_calls_on_one_toolkit_share_sandbox_without_serializing_exec() -> None:
    """One call pins the sandbox for both; commands can then run at the same time."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("shared")
    client.list.return_value = iter(())
    client.get.return_value = sandbox
    tool = _tool(client, worker_target=_WORKER, timeout=17)
    creating, second_entering = Event(), Event()
    executing = Barrier(2)

    def create(_params: CreateSandboxFromSnapshotParams, *, timeout: int) -> SimpleNamespace:
        assert timeout == 17
        creating.set()
        assert second_entering.wait(timeout=5)
        return sandbox

    def execute(_command: str, *, cwd: str) -> SimpleNamespace:
        assert cwd == "/home/daytona"
        executing.wait(timeout=5)
        return SimpleNamespace(result="shared")

    def second_run() -> str:
        second_entering.set()
        return str(tool.daytona_run("shell", command="pwd"))

    client.create.side_effect = create
    sandbox.process.exec.side_effect = execute
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tool.daytona_run, "shell", command="pwd")
        assert creating.wait(timeout=5)
        second = pool.submit(second_run)
        assert first.result(timeout=10) == second.result(timeout=10) == "shared"

    client.list.assert_called_once()
    client.create.assert_called_once()
    client.get.assert_called_once_with("shared", request_timeout=17)


def test_daytona_ambiguous_matches_are_rejected_with_sorted_ids() -> None:
    """No sandbox is started or used when multiple eligible IDs match the lookup."""
    client = Mock(spec=Daytona)
    first, second = _sandbox("z"), _sandbox("a", SandboxState.STOPPED)
    client.list.return_value = iter([first, second])
    result = _tool(client, worker_target=_WORKER).daytona_run("shell", command="pwd")
    assert json.loads(result)["message"].endswith(
        "Multiple matching daytona sandboxes: a, z. Remove duplicates or configure an explicit sandbox_id.",
    )
    client.create.assert_not_called()
    client.start.assert_not_called()
    first.process.exec.assert_not_called()
    second.process.exec.assert_not_called()


@pytest.mark.parametrize("failure", ["start-error", "refresh-terminal"])
def test_daytona_does_not_replace_a_failed_match(failure: str) -> None:
    """A selected match that fails to become ready is not a lookup miss."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("matched", SandboxState.STOPPED)
    client.list.return_value = iter([sandbox])
    if failure == "start-error":
        client.start.side_effect = TimeoutError("start timed out")
        expected = "start timed out"
    else:
        sandbox.refresh_data.side_effect = lambda **_: setattr(sandbox, "state", SandboxState.DESTROYING)
        expected = "daytona sandbox matched is 'destroying'"

    result = _tool(client, worker_target=_WORKER).daytona_run("shell", command="pwd")
    assert json.loads(result)["message"].endswith(expected)
    client.create.assert_not_called()
    sandbox.process.exec.assert_not_called()


@pytest.mark.parametrize("loss", ["get-missing", "get-terminal", "start-missing", "start-terminal", "wait-terminal"])
def test_daytona_lost_pin_fails_pending_write_and_resolves_again_on_retry(loss: str) -> None:
    """Report loss before writing anything, and only select a new sandbox on a separate call."""
    client = Mock(spec=Daytona)
    old, fresh = _sandbox("old"), _sandbox("fresh")
    client.list.side_effect = [iter([old]), iter(())]
    client.create.return_value = fresh
    client.get.return_value = old
    tool = _tool(client, worker_target=_WORKER, timeout=17)
    assert tool.daytona_run("shell", command="pwd") == "old"
    old.process.exec.reset_mock()

    def lose_while_starting(*_args: object, timeout: int) -> None:
        assert timeout == 17
        old.state = SandboxState.ERROR
        msg = "could not start sandbox"
        raise RuntimeError(msg)

    if loss == "get-missing":
        client.get.side_effect = DaytonaNotFoundError("missing")
    elif loss == "get-terminal":
        old.state = SandboxState.BUILD_FAILED
    elif loss == "start-missing":
        old.state = SandboxState.STOPPED
        client.start.side_effect = DaytonaNotFoundError("missing")
    elif loss == "start-terminal":
        old.state = SandboxState.STOPPED
        client.start.side_effect = lose_while_starting
    else:
        old.state = SandboxState.RESUMING
        old.wait_for_sandbox_start.side_effect = lose_while_starting

    result = tool.daytona_files("create_file", path="note", content="hi")
    assert json.loads(result)["message"].endswith(
        "daytona sandbox old is no longer available. Retry to select a sandbox.",
    )
    client.get.assert_called_once_with("old", request_timeout=17)
    client.list.assert_called_once()
    client.create.assert_not_called()
    old.process.exec.assert_not_called()
    fresh.process.exec.assert_not_called()

    assert tool.daytona_files("create_file", path="note", content="hi") == "File created/updated: /home/daytona/note"
    client.create.assert_called_once()
    client.get.assert_called_once_with("old", request_timeout=17)
    fresh.process.exec.assert_called()


def test_daytona_retry_reports_unusable_sandbox_that_still_owns_managed_name() -> None:
    """A retained terminal record is not a miss, so the retry identifies what needs recovery."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("original-id")
    client.list.side_effect = [iter(()), iter([sandbox]), iter([sandbox])]
    client.create.side_effect = [sandbox, DaytonaConflictError("name already exists")]
    client.get.return_value = sandbox
    tool = _tool(client, worker_target=_WORKER)
    assert tool.daytona_run("shell", command="pwd") == "original-id"
    sandbox.process.exec.reset_mock()
    sandbox.name = client.create.call_args.args[0].name
    sandbox.state = SandboxState.ERROR

    pending = json.loads(tool.daytona_files("create_file", path="note", content="hi"))
    assert pending["status"] == "error"
    assert "sandbox original-id is no longer available" in pending["message"]
    client.list.assert_called_once()

    retry = json.loads(tool.daytona_files("create_file", path="note", content="hi"))
    assert retry["status"] == "error"
    assert f"sandbox original-id is 'error' and still owns the managed name {sandbox.name!r}" in retry["message"]
    assert "Recover it in Daytona, or back up any needed data and remove it" in retry["message"]
    assert client.list.call_count == 2
    client.start.assert_not_called()
    client.create.assert_called_once()
    sandbox.process.exec.assert_not_called()

    sandbox.state = SandboxState.STARTED
    assert tool.daytona_run("shell", command="pwd") == "original-id"
    client.create.assert_called_once()


def test_daytona_transient_get_error_keeps_the_pin() -> None:
    """An SDK error that does not imply loss leaves the pinned ID in place."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("kept")
    client.list.return_value = iter([sandbox])
    client.get.side_effect = [TimeoutError("get timed out"), sandbox]
    tool = _tool(client, worker_target=_WORKER)
    assert tool.daytona_run("shell", command="pwd") == "kept"
    sandbox.process.exec.reset_mock()
    assert "get timed out" in json.loads(tool.daytona_run("shell", command="pwd"))["message"]
    sandbox.process.exec.assert_not_called()
    assert tool.daytona_run("shell", command="pwd") == "kept"
    assert client.get.call_count == 2
    client.list.assert_called_once()
    client.create.assert_not_called()


@pytest.mark.parametrize("selection", ["list-refresh", "pinned-get"])
@pytest.mark.parametrize(("field", "actual"), [("public", True), ("env", {"PRIVATE_VALUE": "stale"}), ("user", "root")])
def test_daytona_verifies_settings_before_reuse(selection: str, field: str, actual: object) -> None:
    """Neither a refreshed match nor a cached ID bypasses validation of the full sandbox settings."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("old")
    client.list.return_value = iter([sandbox])
    client.get.return_value = sandbox
    tool = _tool(client, worker_target=_WORKER, sandbox_os_user="daytona", timeout=17)
    if selection == "pinned-get":
        assert tool.daytona_run("shell", command="pwd") == "old"
        sandbox.process.exec.reset_mock()
        setattr(sandbox, field, actual)
    else:
        sandbox.refresh_data.side_effect = lambda **_: setattr(sandbox, field, actual)
    sandbox.state = SandboxState.STOPPED

    result = json.loads(tool.daytona_run("shell", command="pwd"))
    assert result["status"] == "error"
    assert "does not match sandbox_public, sandbox_env_vars, or sandbox_os_user" in result["message"]
    assert "Back up any needed data" in result["message"]
    assert "distinct sandbox_labels value" in result["message"]
    assert "PRIVATE_VALUE" not in result["message"]
    sandbox.refresh_data.assert_called_once_with(request_timeout=17)
    if selection == "pinned-get":
        client.get.assert_called_once_with("old", request_timeout=17)
    client.start.assert_not_called()
    client.create.assert_not_called()
    sandbox.process.exec.assert_not_called()


@pytest.mark.parametrize("sandbox_os_user", ["", " \t"])
def test_daytona_cleared_os_user_allows_reuse(sandbox_os_user: str) -> None:
    """Clearing the optional OS user does not reject an existing sandbox with the default user."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("kept")
    client.list.return_value = iter([sandbox])
    client.get.return_value = sandbox
    tool = _tool(client, worker_target=_WORKER, sandbox_os_user=sandbox_os_user)
    assert tool.daytona_run("shell", command="pwd") == "kept"
    assert tool.daytona_run("shell", command="pwd") == "kept"
    client.list.assert_called_once()
    client.get.assert_called_once_with("kept", request_timeout=300)
    client.create.assert_not_called()


@pytest.mark.parametrize("failure", ["get", "state", "start"])
def test_daytona_explicit_sandbox_never_falls_back(failure: str) -> None:
    """An explicit ID cannot be replaced even when auto-creation is enabled."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("pinned", SandboxState.ERROR if failure == "state" else SandboxState.STOPPED)
    client.get.return_value = sandbox
    if failure == "get":
        client.get.side_effect = DaytonaNotFoundError("missing")
    if failure == "start":
        client.start.side_effect = RuntimeError("cannot start")
    result = json.loads(_tool(client, sandbox_id="pinned").daytona_run("shell", command="pwd"))
    assert result["status"] == "error"
    assert {"get": "missing", "state": "is 'error'", "start": "cannot start"}[failure] in result["message"]
    client.get.assert_called_once_with("pinned", request_timeout=300)
    client.list.assert_not_called()
    client.create.assert_not_called()
    sandbox.process.exec.assert_not_called()


@pytest.mark.parametrize("labels", [{"group": "dev"}, {"created_by": "cleanup-tag", "language": "custom"}])
def test_daytona_ephemeral_calls_create_unnamed_sandboxes_without_lookup(labels: dict[str, str]) -> None:
    """Each call creates independently, even within a single toolkit instance."""
    client = Mock(spec=Daytona)
    client.create.side_effect = [_sandbox("first"), _sandbox("second")]
    tool = _tool(client, persistent=False, sandbox_labels=labels, sandbox_os_user="")
    assert tool.daytona_run("shell", command="pwd") == "first"
    assert tool.daytona_inspect("list_files") == "Contents of /home/daytona:\nsecond"
    assert client.create.call_count == 2
    for creation in client.create.call_args_list:
        params = creation.args[0]
        assert params.name is None
        assert params.os_user is None
        assert params.labels == {"created_by": "mindroom_daytona_toolkit", "language": "python", **labels}
    assert tool._sandbox_id is None
    client.list.assert_not_called()
    client.get.assert_not_called()


@pytest.mark.parametrize("matched", [True, False], ids=["reuse", "miss"])
def test_daytona_creation_disabled_allows_only_persistent_matches(*, matched: bool) -> None:
    """The no-create policy does not prevent starting and using a matching sandbox."""
    client = Mock(spec=Daytona)
    sandbox = _sandbox("stopped", SandboxState.STOPPED)
    client.list.return_value = iter([sandbox] if matched else [])
    tool = _tool(client, worker_target=_WORKER, auto_create_sandbox=False)
    result = tool.daytona_run("shell", command="pwd")
    if matched:
        assert result == "stopped"
        client.start.assert_called_once_with(sandbox, timeout=300)
    else:
        assert json.loads(result)["message"].endswith(
            "No matching daytona sandbox found and auto_create_sandbox is disabled.",
        )
        client.start.assert_not_called()
    client.create.assert_not_called()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"persistent": False, "auto_create_sandbox": False}, "daytona sandbox creation is disabled"),
        ({}, "daytona needs a resolved MindRoom worker for this agent, or a configured sandbox_id"),
    ],
)
def test_daytona_invalid_creation_policy_fails_before_client_init(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, object],
    message: str,
) -> None:
    """Neither disabled ephemeral creation nor missing persistent worker identity reaches the SDK."""
    monkeypatch.setattr(_TOOL_CLASS, "_get_client", lambda *_: pytest.fail("Daytona client requested"))
    tool = _TOOL_CLASS(api_key="test-key", **options)
    result = json.loads(tool.daytona_run("shell", command="pwd"))
    assert result["status"] == "error"
    assert message in result["message"]


@pytest.mark.parametrize("label", ["code-toolbox-language", "created_by", "mindroom_worker", "language", "persistent"])
def test_daytona_rejects_reserved_labels(label: str) -> None:
    """User labels cannot override managed lookup fields."""
    with pytest.raises(ValueError, match=f"reserved keys: {label}"):
        _TOOL_CLASS(api_key="test-key", sandbox_labels={label: "override"})


def test_daytona_rejects_ambient_settings_before_sdk_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unscoped Daytona settings fail closed before Daytona(config) constructs services."""
    import daytona  # noqa: PLC0415

    constructed: list[object] = []

    def spy_daytona(config: object) -> object:
        constructed.append(config)
        return SimpleNamespace(_api_client=None, _http_client=None)

    monkeypatch.setattr(daytona, "Daytona", spy_daytona)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DAYTONA_TARGET", raising=False)
    monkeypatch.delenv("DAYTONA_ORGANIZATION_ID", raising=False)
    monkeypatch.delenv("DAYTONA_JWT_TOKEN", raising=False)

    monkeypatch.setenv("DAYTONA_TARGET", "ambient-eu")
    with pytest.raises(ValueError, match="DAYTONA_TARGET"):
        _TOOL_CLASS(api_key="dt-scoped")._get_client()
    assert constructed == []
    monkeypatch.delenv("DAYTONA_TARGET")

    monkeypatch.setenv("DAYTONA_ORGANIZATION_ID", "ambient-org")
    with pytest.raises(ValueError, match="DAYTONA_ORGANIZATION_ID"):
        _TOOL_CLASS(api_key="dt-scoped")._get_client()
    assert constructed == []
    monkeypatch.delenv("DAYTONA_ORGANIZATION_ID")

    monkeypatch.setenv("DAYTONA_JWT_TOKEN", "ambient-jwt")
    for target in (None, "us"):
        with pytest.raises(ValueError, match="DAYTONA_JWT_TOKEN"):
            _TOOL_CLASS(api_key="dt-scoped", sandbox_target=target)._get_client()
        assert constructed == []
    monkeypatch.delenv("DAYTONA_JWT_TOKEN")

    # Dotenv files in CWD are also blocked before Daytona() runs.
    (tmp_path / ".env").write_text("DAYTONA_TARGET=dotenv-region\n", encoding="utf-8")
    with pytest.raises(ValueError, match="DAYTONA_TARGET"):
        _TOOL_CLASS(api_key="dt-scoped")._get_client()
    assert constructed == []

    # Explicit scoped values succeed and pass explicit target/org/polling/otel settings.
    monkeypatch.setenv("DAYTONA_TARGET", "ambient-eu")
    monkeypatch.setenv("DAYTONA_ORGANIZATION_ID", "ambient-org")
    tool = _TOOL_CLASS(api_key="dt-scoped", sandbox_target="us", organization_id="scoped-org")
    tool._get_client()
    assert len(constructed) == 1
    cfg = constructed[0]
    assert getattr(cfg, "target", None) == "us"
    assert getattr(cfg, "organization_id", None) == "scoped-org"
    assert getattr(cfg, "use_deprecated_polling", None) is False
    assert getattr(cfg, "otel_enabled", None) is False
