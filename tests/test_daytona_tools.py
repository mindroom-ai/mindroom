"""Tests for Daytona sandbox selection, configuration isolation, and file and command I/O."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import pytest
from daytona import Daytona, DaytonaNotFoundError, ListSandboxesQuery, SandboxState
from daytona_api_client import Configuration

from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

if TYPE_CHECKING:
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
    return SimpleNamespace(id=sandbox_id, state=state, process=process)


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
    tool._client = SimpleNamespace(get=lambda _sid: fake_sandbox)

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
    options = {"worker_target": _WORKER, "sandbox_labels": {"group": "dev"}, "sandbox_target": "eu"}
    winner = _sandbox("b-ready")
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
        "mindroom_worker": "v1:default:user:alice",
        "language": "python",
        "persistent": "true",
    }
    assert [call.args[0] for call in client.list.call_args_list] == [
        ListSandboxesQuery(labels=labels, targets=["eu"]),
    ] * 2
    assert client.create.call_count == 1
    assert client.create.call_args.args[0].labels == labels
    client.start.assert_not_called()
    winner.process.exec.assert_called_with("pwd", cwd="/workspace")


def test_daytona_persistent_reuse_requires_a_worker_before_sdk_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing worker target cannot list or create a persistent sandbox."""
    monkeypatch.setattr("daytona.Daytona", lambda *_: pytest.fail("Daytona client constructed"))
    tool = cast("Any", _REGISTRY.factory("daytona")())(api_key="test-key")
    result = json.loads(tool.daytona_run("shell", command="pwd"))
    assert result["message"].endswith(
        "daytona needs a resolved MindRoom worker for this agent, or a configured sandbox_id",
    )


@pytest.mark.parametrize("label", ["created_by", "mindroom_worker", "language", "persistent"])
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
    tool = _tool(client, worker_target=_WORKER, auto_create_sandbox=auto_create)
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
    client.get.assert_called_once_with("pinned")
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
    tool = _tool(client, worker_target=_WORKER if persistent else None, persistent=persistent)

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
