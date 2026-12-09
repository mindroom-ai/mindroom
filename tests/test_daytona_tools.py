"""Tests for Daytona sandbox selection, configuration isolation, and file and command I/O."""

from __future__ import annotations

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import pytest
from daytona import Daytona, DaytonaNotFoundError, ListSandboxesQuery, SandboxState
from daytona_api_client import Configuration
from structlog.testing import capture_logs

from mindroom.tool_system.context_scope import bind_current_tool_call, tool_runtime_context
from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.invocation import ToolCall, ToolCallContext
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from pathlib import Path

_REGISTRY = builtin_tool_registry()
_WORKER = ResolvedWorkerTarget(
    worker_scope="user",
    routing_agent_name="coder",
    execution_identity=None,
    tenant_id=None,
    account_id=None,
    worker_key="v1:default:user:alice",
)


def _tool(client: Mock, **kwargs: object) -> Any:  # noqa: ANN401
    tool = cast("Any", _REGISTRY.factory("daytona")())(api_key="test-key", **kwargs)
    tool._client = client
    return tool


def _sandbox(sandbox_id: str, state: str = SandboxState.STARTED) -> SimpleNamespace:
    process = SimpleNamespace(exec=Mock(return_value=SimpleNamespace(exit_code=0, result=sandbox_id)))
    return SimpleNamespace(
        id=sandbox_id,
        state=state,
        process=process,
        public=False,
        env={},
        user="daytona",
        refresh_data=Mock(),
    )


def test_daytona_scoped_credentials_tls_isolation_and_safe_file_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """DaytonaTools fails closed without API key, isolates verify_ssl=False per instance, and preserves file bytes."""
    monkeypatch.setenv("DAYTONA_API_KEY", "ambient-daytona-key")
    daytona_cls = cast("Any", builtin_tool_registry().factory("daytona")())

    with pytest.raises(ValueError, match="Daytona API key is required"):
        daytona_cls()

    # Disabling TLS on one Daytona instance never mutates Configuration.__init__ globally.
    original_init = Configuration.__init__
    fake_api_client = SimpleNamespace(configuration=Configuration(host="https://daytona.invalid"), rest_client=None)
    fake_sdk_client = SimpleNamespace(_api_client=fake_api_client, _http_client=None)
    daytona_cls._disable_client_tls_verification(fake_sdk_client)
    assert fake_api_client.configuration.verify_ssl is False
    assert Configuration.__init__ is original_init
    assert Configuration().verify_ssl is True

    # Test code, per-call cwd, and safe base64 file creation (quotes + EOF preserved).
    exec_calls: list[tuple[str, str | None]] = []
    code_calls: list[str] = []

    def fake_exec(cmd: str, cwd: str | None = None) -> SimpleNamespace:
        exec_calls.append((cmd, cwd))
        if cmd.startswith("cat "):
            return SimpleNamespace(exit_code=0, result="hello 'world'\nEOF\n")
        return SimpleNamespace(exit_code=0, result="ok")

    def fake_code_run(code: str) -> SimpleNamespace:
        code_calls.append(code)
        return SimpleNamespace(result="42")

    fake_sandbox = SimpleNamespace(
        id="sbx-dt-1",
        state="started",
        process=SimpleNamespace(exec=fake_exec, code_run=fake_code_run),
    )
    tool = daytona_cls(api_key="dt-scoped", sandbox_id="sbx-dt-1")
    tool._client = Mock(spec=Daytona)
    tool._client.get.return_value = fake_sandbox

    assert tool.daytona_run("code", code="x = true\nprint(x)") == "42"
    assert code_calls == ["x = True\nprint(x)"]

    assert tool.daytona_run("shell", command='cd "my project"', cwd="./project/../work") == "ok"
    assert exec_calls[-1] == ('cd "my project"', "/home/daytona/work")
    payload = "hello 'world'\nEOF\n"
    assert tool.daytona_files("create_file", path="sub/a file.txt", content=payload) == (
        "File created/updated: /home/daytona/sub/a file.txt"
    )
    write_cmd = exec_calls[-1][0]
    assert base64.b64encode(payload.encode("utf-8")).decode("ascii") in write_cmd
    assert write_cmd.endswith(" > '/home/daytona/sub/a file.txt'")
    assert tool.daytona_inspect("read_file", path="sub/a file.txt") == payload
    assert exec_calls[-1][0] == "cat '/home/daytona/sub/a file.txt'"
    assert tool.daytona_inspect("list_files") == "Contents of /home/daytona:\nok"
    assert exec_calls[-1][0] == "ls -la /home/daytona"
    assert tool.daytona_files("delete_file", path="sub/a file.txt") == "Deleted: /home/daytona/sub/a file.txt"
    assert exec_calls[-1][0] == "rm -f '/home/daytona/sub/a file.txt'"
    assert tool.daytona_run("shell", command="ls") == "ok"
    assert exec_calls[-1] == ("ls", "/home/daytona")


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
    monkeypatch.setattr("daytona.Daytona", lambda *_: pytest.fail("Daytona client constructed"))
    tool = cast("Any", _REGISTRY.factory("daytona")())(api_key="test-key", sandbox_id="mine")
    result = json.loads(getattr(tool, function)(**kwargs))
    assert result["status"] == "error"
    assert message in result["message"]


def test_daytona_persistent_reuse_is_deterministic_across_replies() -> None:
    """Lookup and creation use matching labels, and the smallest started ID wins over stopped or terminal ones."""
    assert _REGISTRY.entries["daytona"].managed_init_args == (ToolManagedInitArg.WORKER_TARGET,)
    options = {
        "worker_target": _WORKER,
        "sandbox_namespace": "deployment-a",
        "sandbox_labels": {"group": "dev"},
        "sandbox_target": "eu",
        "sandbox_os_user": "daytona",
        "sandbox_env_vars": {"SETTING": "configured"},
        "sandbox_public": True,
        "timeout": 17,
    }
    winner = _sandbox("b-ready")
    winner.public, winner.env = True, None

    def refresh(*, request_timeout: float) -> None:
        assert request_timeout == 17
        winner.env = {"SETTING": "configured"}

    winner.refresh_data.side_effect = refresh
    client = Mock(spec=Daytona)
    client.list.side_effect = [
        iter(()),
        iter([_sandbox("0", SandboxState.DESTROYED), _sandbox("1", "stopped"), _sandbox("c-ready"), winner]),
    ]
    client.create.return_value = winner

    assert _tool(client, **options).daytona_run("shell", command="pwd") == "b-ready"
    assert _tool(client, **options).daytona_run("shell", command="pwd", cwd="/workspace") == "b-ready"
    labels = {
        "group": "dev",
        "created_by": "mindroom",
        "mindroom_namespace": "deployment-a",
        "mindroom_worker": hashlib.sha256(b"deployment-a\0v1:default:user:alice").hexdigest()[:32],
        "language": "python",
        "persistent": "true",
    }
    assert [call.args[0] for call in client.list.call_args_list] == [
        ListSandboxesQuery(labels=labels, targets=["eu"]),
    ] * 2
    assert [call.kwargs for call in client.list.call_args_list] == [{"request_timeout": 17}] * 2
    winner.refresh_data.assert_called_once_with(request_timeout=17)
    assert client.create.call_count == 1
    params = client.create.call_args.args[0]
    assert params.labels == labels
    assert params.os_user == "daytona"
    assert params.public is True
    assert params.env_vars == {"SETTING": "configured"}
    client.start.assert_not_called()
    winner.process.exec.assert_called_with("pwd", cwd="/workspace")


def test_daytona_persistent_reuse_requires_a_worker_before_sdk_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing worker target cannot list or create a persistent sandbox."""
    monkeypatch.setattr("daytona.Daytona", lambda *_: pytest.fail("Daytona client constructed"))
    tool = cast("Any", _REGISTRY.factory("daytona")())(api_key="test-key", sandbox_namespace="deployment-a")
    result = json.loads(tool.daytona_run("shell", command="pwd"))
    assert result["message"].endswith(
        "daytona needs a resolved MindRoom worker for this agent, or a configured sandbox_id",
    )


@pytest.mark.parametrize("options", [{}, {"worker_target": _WORKER, "sandbox_namespace": "  "}])
def test_daytona_without_namespace_keeps_working_without_cross_reply_reuse(options: dict[str, object]) -> None:
    """Default configs create per-reply sandboxes but never look up globally ambiguous labels."""
    client = Mock(spec=Daytona)
    first, second = _sandbox("first"), _sandbox("second")
    client.create.side_effect = [first, second]
    client.get.return_value = first
    with capture_logs() as logs:
        tool = _tool(client, **options)

    with tool_runtime_context(Mock(spec=ToolRuntimeContext, turn_id="reply-1")):
        assert tool.daytona_run("shell", command="pwd") == "first"
        assert tool.daytona_inspect("list_files") == "Contents of /home/daytona:\nfirst"
    with tool_runtime_context(Mock(spec=ToolRuntimeContext, turn_id="reply-2")):
        assert tool.daytona_run("shell", command="pwd") == "second"

    assert len(logs) == 1
    assert logs[0]["event"] == "daytona_persistent_reuse_disabled"
    assert logs[0]["log_level"] == "warning"
    client.list.assert_not_called()
    client.get.assert_called_once_with("first", request_timeout=300)
    assert [call.args[0].labels for call in client.create.call_args_list] == [
        {"created_by": "mindroom", "language": "python"},
    ] * 2


def test_daytona_namespace_fallback_respects_disabled_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A no-create policy blocks the tool before SDK use, but does not prevent agent construction."""
    monkeypatch.setattr("daytona.Daytona", lambda *_: pytest.fail("Daytona client constructed"))
    tool = cast("Any", _REGISTRY.factory("daytona")())(api_key="test-key", auto_create_sandbox=False)
    result = json.loads(tool.daytona_run("shell", command="pwd"))
    assert result["status"] == "error"
    assert "sandbox_namespace or sandbox_id" in result["message"]


def test_daytona_namespaces_isolate_installations_with_the_same_worker_key() -> None:
    """A second install cannot select the first install's sandbox through a shared Daytona account."""
    worker = ResolvedWorkerTarget(None, "coder", None, None, None, None)
    client = Mock(spec=Daytona)
    first, second = _sandbox("first"), _sandbox("second")
    client.create.side_effect = [first, second]
    first_tool = _tool(client, worker_target=worker, sandbox_namespace="first")
    second_tool = _tool(client, worker_target=worker, sandbox_namespace="second")
    client.list.return_value = iter(())
    assert first_tool.daytona_run("shell", command="pwd") == "first"
    first_labels = client.create.call_args.args[0].labels

    def list_matching(query: ListSandboxesQuery, *, request_timeout: float) -> list[SimpleNamespace]:
        assert request_timeout == 300
        return [first] if query.labels == first_labels else []

    client.list.side_effect = list_matching
    assert second_tool.daytona_run("shell", command="pwd") == "second"
    second_labels = client.create.call_args.args[0].labels
    assert first_labels["mindroom_worker"] != second_labels["mindroom_worker"]
    assert first_labels["mindroom_namespace"] == "first"
    assert second_labels["mindroom_namespace"] == "second"
    assert client.list.call_args.args[0].labels == second_labels


@pytest.mark.parametrize(
    "label",
    ["code-toolbox-language", "created_by", "mindroom_namespace", "mindroom_worker", "language", "persistent"],
)
def test_daytona_rejects_reserved_labels(label: str) -> None:
    """User labels cannot override managed lookup fields."""
    with pytest.raises(ValueError, match=f"reserved keys: {label}"):
        _tool(Mock(spec=Daytona), sandbox_labels={label: "override"})


@pytest.mark.parametrize(
    ("stopped_match", "start_fails", "auto_create", "expected"),
    [
        (False, False, False, "auto_create_sandbox is disabled"),
        (True, False, False, "stopped"),
        (True, True, False, "cannot start"),
        (True, True, True, "fresh"),
    ],
)
def test_daytona_persistent_start_and_creation_policy(
    *,
    stopped_match: bool,
    start_fails: bool,
    auto_create: bool,
    expected: str,
) -> None:
    """A stopped match is started; only allowed creation can follow a missing match or failed start."""
    client = Mock(spec=Daytona)
    stopped = _sandbox("stopped", SandboxState.STOPPED)
    client.list.return_value = iter([stopped] if stopped_match else [_sandbox("bad", SandboxState.DESTROYING)])
    client.create.return_value = _sandbox("fresh")
    if start_fails:
        client.start.side_effect = RuntimeError("cannot start")
    tool = _tool(client, worker_target=_WORKER, sandbox_namespace="deployment-a", auto_create_sandbox=auto_create)
    response = tool.daytona_run("shell", command="pwd")
    if stopped_match:
        client.start.assert_called_once_with(stopped, timeout=300)
    else:
        client.start.assert_not_called()
    if expected in {"stopped", "fresh"}:
        assert response == expected
    else:
        assert expected in json.loads(response)["message"]
    assert client.create.call_count == int(expected == "fresh")


@pytest.mark.parametrize(
    ("public", "configured_env", "actual_env"),
    [
        (True, None, {}),
        (False, {"SETTING": "after"}, {"SETTING": "before"}),
        (False, None, {"SETTING": "before"}),
        (False, None, None),
    ],
    ids=["public-to-private", "rotate-env", "remove-env", "unverified-env"],
)
def test_daytona_refuses_reuse_with_stale_security_settings(
    *,
    public: bool,
    configured_env: dict[str, str] | None,
    actual_env: dict[str, str] | None,
) -> None:
    """A matching label is insufficient; verify the full settings before starting or using a sandbox."""
    client = Mock(spec=Daytona)
    old = _sandbox("old", SandboxState.STOPPED)
    old.public, old.env = public, None

    def refresh(*, request_timeout: float) -> None:
        assert request_timeout == 300
        old.env = actual_env

    old.refresh_data.side_effect = refresh
    client.list.return_value = iter([old])
    tool = _tool(client, worker_target=_WORKER, sandbox_namespace="deployment-a", sandbox_env_vars=configured_env)
    result = json.loads(tool.daytona_run("shell", command="pwd"))

    assert result["status"] == "error"
    assert "does not match sandbox_public, sandbox_env_vars, or sandbox_os_user" in result["message"]
    assert "sandbox_namespace" in result["message"]
    assert "SETTING" not in result["message"]
    old.refresh_data.assert_called_once()
    old.process.exec.assert_not_called()
    client.start.assert_not_called()
    client.create.assert_not_called()


def test_daytona_refuses_reuse_with_the_wrong_os_user() -> None:
    """A managed match using a different OS account cannot be started or run commands."""
    client = Mock(spec=Daytona)
    old = _sandbox("old", SandboxState.STOPPED)
    old.user = "root"
    client.list.return_value = iter([old])
    tool = _tool(client, worker_target=_WORKER, sandbox_namespace="deployment-a", sandbox_os_user="daytona")

    result = json.loads(tool.daytona_run("shell", command="pwd"))
    assert result["status"] == "error"
    assert "sandbox_os_user" in result["message"]
    client.start.assert_not_called()
    client.create.assert_not_called()
    old.process.exec.assert_not_called()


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


@pytest.mark.parametrize("persistent", [True, False], ids=["persistent", "ephemeral"])
@pytest.mark.parametrize("loss", ["missing", "terminal", "start-race"])
def test_daytona_losing_a_cached_sandbox_never_redirects_a_write(loss: str, *, persistent: bool) -> None:
    """Both modes cache an ID, fail before writing if it disappears, and select again only on retry."""
    client = Mock(spec=Daytona)
    old, fresh = _sandbox("old"), _sandbox("fresh")
    client.list.side_effect = [iter([old]), iter(())]
    client.create.side_effect = [fresh] if persistent else [old, fresh]
    current = _sandbox("old", SandboxState.STOPPED if loss == "start-race" else SandboxState.BUILD_FAILED)
    client.get.side_effect = [old, DaytonaNotFoundError("missing") if loss == "missing" else current]

    def lose_during_start(sandbox: SimpleNamespace, *, timeout: int) -> None:
        assert timeout == 300
        sandbox.state = SandboxState.ERROR
        msg = "could not start the sandbox"
        raise RuntimeError(msg)

    client.start.side_effect = lose_during_start
    tool = _tool(
        client,
        worker_target=_WORKER if persistent else None,
        sandbox_namespace="deployment-a" if persistent else None,
        persistent=persistent,
    )

    assert tool.daytona_run("shell", command="pwd") == "old"
    assert tool.daytona_run("shell", command="pwd") == "old"
    old.process.exec.reset_mock()
    result = json.loads(tool.daytona_files("create_file", path="note", content="hi"))
    assert result["message"].endswith("daytona sandbox old is no longer available. Retry to use a fresh sandbox.")
    assert client.create.call_count == int(not persistent)
    assert client.list.call_count == int(persistent)
    old.process.exec.assert_not_called()
    current.process.exec.assert_not_called()
    fresh.process.exec.assert_not_called()

    assert tool.daytona_files("create_file", path="note", content="hi") == "File created/updated: /home/daytona/note"
    assert fresh.process.exec.called
    if not persistent:
        assert client.create.call_args.args[0].labels == {"created_by": "mindroom", "language": "python"}
        client.list.assert_not_called()


@pytest.mark.parametrize("identity", ["turn", "run"])
def test_daytona_ephemeral_cache_does_not_cross_replies(identity: str) -> None:
    """A reusable toolkit keeps one sandbox within a reply but selects a fresh one for the next reply."""
    client = Mock(spec=Daytona)
    first, second = _sandbox("first"), _sandbox("second")
    client.create.side_effect = [first, second]
    client.get.return_value = first
    tool = _tool(client, persistent=False, timeout=17)

    def scope(reply_id: str) -> AbstractContextManager[None]:
        if identity == "turn":
            return tool_runtime_context(Mock(spec=ToolRuntimeContext, turn_id=reply_id))
        context = ToolCallContext(run_id=reply_id, session_id="same-session", user_id=None)
        return bind_current_tool_call(Mock(spec=ToolCall, context=context))

    with scope("reply-1"):
        assert tool.daytona_run("shell", command="pwd") == "first"
    with scope("reply-1"):
        assert tool.daytona_run("shell", command="pwd") == "first"
    with scope("reply-2"):
        assert tool.daytona_run("shell", command="pwd") == "second"

    client.get.assert_called_once_with("first", request_timeout=17)
    client.list.assert_not_called()
    assert client.create.call_count == 2


@pytest.mark.parametrize(
    ("options", "expected", "creations"),
    [({}, "first", 1), ({"persistent": False}, "second", 2)],
    ids=["default", "ephemeral"],
)
def test_daytona_realtime_calls_without_namespace(options: dict[str, object], expected: str, creations: int) -> None:
    """Only explicit ephemeral mode creates per invocation when Realtime has no turn ID."""
    client = Mock(spec=Daytona)
    first, second = _sandbox("first"), _sandbox("second")
    client.create.side_effect = [first, second]
    client.get.return_value = first
    tool = _tool(client, **options)
    runtime = Mock(spec=ToolRuntimeContext, turn_id=None)
    context = ToolCallContext(run_id="same-session:voice", session_id="same-session", user_id=None)
    call = Mock(spec=ToolCall, context=context)

    with tool_runtime_context(runtime), bind_current_tool_call(call):
        assert tool.daytona_run("shell", command="pwd") == "first"
    with tool_runtime_context(runtime), bind_current_tool_call(call):
        assert tool.daytona_run("shell", command="pwd") == expected

    if creations == 1:
        client.get.assert_called_once_with("first", request_timeout=300)
    else:
        client.get.assert_not_called()
    client.list.assert_not_called()
    assert client.create.call_count == creations


def test_daytona_parallel_first_calls_share_one_sandbox() -> None:
    """A second tool thread arriving during creation reuses the ID published by the first."""
    client = Mock(spec=Daytona)
    first, second = _sandbox("first"), _sandbox("second")
    client.get.return_value = first
    creating = Event()
    duplicate = Event()

    def create(_params: object, *, timeout: int) -> SimpleNamespace:
        assert timeout == 300
        if creating.is_set():
            duplicate.set()
            return second
        creating.set()
        duplicate.wait(timeout=1)
        return first

    client.create.side_effect = create
    tool = _tool(client, persistent=False)

    def run() -> str:
        with tool_runtime_context(Mock(spec=ToolRuntimeContext, turn_id="same-reply")):
            return str(tool.daytona_run("shell", command="pwd"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_call = pool.submit(run)
        assert creating.wait(timeout=5)
        second_call = pool.submit(run)
        assert (first_call.result(timeout=5), second_call.result(timeout=5)) == ("first", "first")

    assert client.create.call_count == 1
    client.get.assert_called_once_with("first", request_timeout=300)


def test_daytona_rejects_ambient_target_and_org_before_sdk_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambient DAYTONA_TARGET / DAYTONA_ORGANIZATION_ID fail closed before Daytona(config) constructs services."""
    import daytona  # noqa: PLC0415

    daytona_cls = cast("Any", builtin_tool_registry().factory("daytona")())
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
        daytona_cls(api_key="dt-scoped")._get_client()
    assert constructed == []
    monkeypatch.delenv("DAYTONA_TARGET")

    monkeypatch.setenv("DAYTONA_ORGANIZATION_ID", "ambient-org")
    with pytest.raises(ValueError, match="DAYTONA_ORGANIZATION_ID"):
        daytona_cls(api_key="dt-scoped")._get_client()
    assert constructed == []
    monkeypatch.delenv("DAYTONA_ORGANIZATION_ID")

    # Dotenv files in CWD are also blocked before Daytona() runs.
    (tmp_path / ".env").write_text("DAYTONA_TARGET=dotenv-region\n", encoding="utf-8")
    with pytest.raises(ValueError, match="DAYTONA_TARGET"):
        daytona_cls(api_key="dt-scoped")._get_client()
    assert constructed == []

    # Explicit scoped values succeed and pass explicit target/org/polling/otel settings.
    monkeypatch.setenv("DAYTONA_TARGET", "ambient-eu")
    monkeypatch.setenv("DAYTONA_ORGANIZATION_ID", "ambient-org")
    tool = daytona_cls(api_key="dt-scoped", sandbox_target="us", organization_id="scoped-org")
    tool._get_client()
    assert len(constructed) == 1
    cfg = constructed[0]
    assert getattr(cfg, "target", None) == "us"
    assert getattr(cfg, "organization_id", None) == "scoped-org"
    assert getattr(cfg, "use_deprecated_polling", None) is False
    assert getattr(cfg, "otel_enabled", None) is False
