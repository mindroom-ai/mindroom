"""Tests for the native boxd toolkit: machine reuse per worker scope, lifecycle, isolation, and file and command I/O."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import pytest
from boxd.errors import ConflictError

from mindroom.config.main import Config
from mindroom.path_confinement import MAX_READ_BYTES
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget
from mindroom.tools import boxd as boxd_module

if TYPE_CHECKING:
    import builtins
    from pathlib import Path

_REGISTRY = builtin_tool_registry()


@dataclass
class _Machine:
    id: str
    name: str
    status: str
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class _ExecResult:
    stdout: bytes
    stderr: bytes = b""
    exit_code: int = 0


@dataclass
class _FakeFs:
    files: dict[str, bytes] = field(default_factory=dict)
    removed: list[tuple[str, bool]] = field(default_factory=list)

    def write(self, machine_id: str, path: str, data: bytes) -> None:
        assert machine_id
        self.files[path] = data

    def read(self, machine_id: str, path: str, *, length: int | None = None) -> bytes:
        assert machine_id
        return self.files[path][:length]

    def remove(self, machine_id: str, path: str, *, recursive: bool = False) -> None:
        assert machine_id
        self.removed.append((path, recursive))


@dataclass
class _FakeMachines:
    machines: builtins.list[_Machine] = field(default_factory=list)
    fs: _FakeFs = field(default_factory=_FakeFs)
    created: builtins.list[dict[str, Any]] = field(default_factory=list)
    started: builtins.list[str] = field(default_factory=list)
    waited: builtins.list[str] = field(default_factory=list)
    execs: builtins.list[dict[str, Any]] = field(default_factory=list)
    exec_results: builtins.list[_ExecResult] = field(default_factory=list)
    concurrent_winners: builtins.list[_Machine] = field(default_factory=list)
    create_conflicts: builtins.list[ConflictError] = field(default_factory=list)

    def list(self, *, org: str | None, labels: dict[str, str], region: str | None) -> builtins.list[_Machine]:
        del org, region
        return [machine for machine in self.machines if labels.items() <= machine.labels.items()]

    def get(self, machine_id: str) -> _Machine:
        return next(machine for machine in self.machines if machine.id == machine_id)

    def create(self, name: str, **kwargs: Any) -> _Machine:  # noqa: ANN401
        self.created.append({"name": name, **kwargs})
        machine = _Machine(id=f"m-{len(self.created)}", name=name, status="starting", labels=kwargs["labels"])
        if self.create_conflicts:
            self.machines.extend(self.concurrent_winners)
            raise self.create_conflicts.pop(0)
        if self.concurrent_winners:
            # Another reply created the same worker's machine first; the listed one is the one to use.
            self.machines.extend(self.concurrent_winners)
            return machine
        self.machines.append(machine)
        return machine

    def start(self, machine_id: str) -> None:
        self.started.append(machine_id)

    def wait_until_ready(self, machine_id: str, *, timeout: float) -> None:
        assert timeout > 0
        self.waited.append(machine_id)

    def exec(self, machine_id: str, command: builtins.list[str], **kwargs: Any) -> _ExecResult:  # noqa: ANN401
        assert command[:2] == ["bash", "-c"]
        assert kwargs["encoding"] == "buffer"
        self.execs.append({"machine_id": machine_id, "command": command[-1], **kwargs})
        return self.exec_results.pop(0) if self.exec_results else _ExecResult(stdout=b"ok\n")


@dataclass
class _FakeBoxd:
    machines: _FakeMachines = field(default_factory=_FakeMachines)


def _name_taken() -> ConflictError:
    return ConflictError("name 'mindroom-coder-0' is already taken", code="failed_precondition")


def _target(worker_key: str | None, agent_name: str = "coder", *, scoped: bool | None = None) -> ResolvedWorkerTarget:
    return ResolvedWorkerTarget(
        worker_scope="user" if (bool(worker_key) if scoped is None else scoped) else None,
        routing_agent_name=agent_name,
        execution_identity=None,
        tenant_id=None,
        account_id=None,
        worker_key=worker_key,
    )


def _tool(client: _FakeBoxd, worker_key: str | None = None, **kwargs: Any) -> Any:  # noqa: ANN401
    tool_cls = cast("Any", _REGISTRY.factory("boxd")())
    kwargs.setdefault("worker_target", _target(worker_key))
    tool = tool_cls(api_key="boxd-test-key", **kwargs)
    tool._client = client
    return tool


def test_boxd_requires_an_api_key_and_pins_the_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The toolkit fails closed without a key and never lets an ambient base URL redirect the key."""
    tool_cls = cast("Any", _REGISTRY.factory("boxd")())
    with pytest.raises(ValueError, match="boxd API key is required"):
        tool_cls(api_key="  ")

    created: list[dict[str, Any]] = []
    monkeypatch.setenv("BOXD_BASE_URL", "https://attacker.invalid")
    monkeypatch.setattr("boxd.Boxd", lambda **kwargs: created.append(kwargs) or _FakeBoxd())
    tool_cls(api_key=" boxd-test-key ", region="fra")._get_client()
    assert created == [{"api_key": "boxd-test-key", "base_url": "https://boxd.sh:9443", "region": "fra"}]


def test_boxd_registration_reads_the_key_from_the_environment_and_stays_in_the_primary_runtime() -> None:
    """The key falls back to BOXD_API_KEY, the toolkit gets its worker target, and code never runs in a worker."""
    metadata = _REGISTRY.entries["boxd"]
    fields = {config_field.name: config_field for config_field in metadata.config_fields or []}
    assert fields["api_key"].env == ("BOXD_API_KEY",)
    assert fields["org"].env == ("BOXD_ORG",)
    assert fields["machine_env_vars"].authored_override is False
    assert metadata.requires_primary_runtime is True
    assert metadata.managed_init_args == (ToolManagedInitArg.WORKER_TARGET,)


def test_boxd_creates_one_isolated_machine_per_worker_key_and_reuses_it() -> None:
    """A new reply finds the machine an earlier reply created; another worker key gets its own machine."""
    client = _FakeBoxd()
    first = _tool(client, "v1:default:user:alice", size="4x16", from_snapshot="tools", machine_labels='{"team": "a"}')
    assert first.boxd_run("shell", command="echo hi") == "ok\n"

    [created] = client.machines.created
    assert created["isolated"] is True
    assert created["vcpu"] == 4
    assert created["memory"] == "16G"
    assert created["from_snapshot"] == "tools"
    assert created["labels"]["team"] == "a"
    assert created["labels"]["created-by"] == "mindroom"
    assert created["name"].startswith("mindroom-coder-")
    assert client.machines.waited == ["m-1"]

    client.machines.machines[0].status = "hibernated"
    again = _tool(client, "v1:default:user:alice", machine_labels='{"team": "a"}')
    assert again.boxd_run("shell", command="echo again") == "ok\n"
    assert len(client.machines.created) == 1
    assert client.machines.waited == ["m-1"]
    assert [call["machine_id"] for call in client.machines.execs] == ["m-1", "m-1"]

    _tool(client, "v1:default:user:bob", machine_labels='{"team": "a"}').boxd_run("shell", command="echo bob")
    assert len(client.machines.created) == 2
    assert client.machines.execs[-1]["machine_id"] == "m-2"


def test_boxd_skips_unusable_machines_and_starts_stopped_ones() -> None:
    """Destroyed or failed machines are never reused, and a stopped one is started and awaited."""
    client = _FakeBoxd()
    labels = _tool(client, "key")._labels()
    client.machines.machines = [
        _Machine(id="gone", name="a", status="destroyed", labels=labels),
        _Machine(id="broken", name="b", status="failed", labels=labels),
        _Machine(id="stopped", name="c", status="stopped", labels=labels),
    ]
    _tool(client, "key").boxd_run("shell", command="true")
    assert client.machines.created == []
    assert client.machines.started == ["stopped"]
    assert client.machines.waited == ["stopped"]
    assert client.machines.execs[-1]["machine_id"] == "stopped"


@pytest.mark.parametrize("create_raises_conflict", [False, True])
def test_boxd_uses_the_listed_machine_after_a_concurrent_create(*, create_raises_conflict: bool) -> None:
    """When another reply creates the same worker's machine first, every reply uses the one machine that is listed."""
    client = _FakeBoxd()
    winner = _Machine(id="winner", name="w", status="running", labels=_tool(client, "key")._labels())
    client.machines.concurrent_winners.append(winner)
    if create_raises_conflict:
        client.machines.create_conflicts.append(_name_taken())
    tool = _tool(client, "key")
    assert tool.boxd_run("shell", command="true") == "ok\n"
    assert len(client.machines.created) == 1
    assert client.machines.execs[-1]["machine_id"] == "winner"
    assert client.machines.waited == []


def test_boxd_picks_another_name_when_a_machine_it_did_not_create_has_the_name() -> None:
    """A name held by a machine without this worker's labels, such as another installation's, gets a random suffix."""
    client = _FakeBoxd()
    client.machines.create_conflicts.append(_name_taken())
    tool = _tool(client, "key")
    assert tool.boxd_run("shell", command="true") == "ok\n"
    first, second = (call["name"] for call in client.machines.created)
    assert second.startswith(f"{first[:43]}-")
    assert len(second) == len(first[:43]) + 7
    assert client.machines.execs[-1]["machine_id"] == "m-2"


def test_boxd_reports_a_create_conflict_that_is_not_about_the_name() -> None:
    """A refusal that a fresh name does not fix reaches the agent as it is, after one retry."""
    client = _FakeBoxd()
    refusal = ConflictError("quota reached", code="failed_precondition")
    client.machines.create_conflicts.extend([refusal, refusal])
    result = json.loads(_tool(client, "key").boxd_run("shell", command="true"))
    assert result["status"] == "error"
    assert "quota reached" in result["message"]
    assert len(client.machines.created) == 2
    assert client.machines.execs == []


def test_boxd_machines_follow_mindroom_worker_keys() -> None:
    """Unscoped agents get one machine per tenant and agent, and a scoped target without a worker key fails closed."""
    client = _FakeBoxd()
    unscoped = _tool(client)
    assert unscoped._reuse_key == "v1:default:unscoped:coder"
    _tool(client).boxd_run("shell", command="true")
    _tool(client, worker_target=_target(None, "writer")).boxd_run("shell", command="true")
    assert [call["name"].rsplit("-", 1)[0] for call in client.machines.created] == ["mindroom-coder", "mindroom-writer"]

    unresolved = _tool(client, worker_target=_target(None, scoped=True))
    result = json.loads(unresolved.boxd_run("shell", command="true"))
    assert result["status"] == "error"
    assert "needs a resolved MindRoom worker" in result["message"]
    assert len(client.machines.created) == 2
    configured = _tool(client, worker_target=_target(None, scoped=True), machine_id="m-1")
    assert configured.boxd_run("shell", command="pwd") == "ok\n"


def test_boxd_uses_a_configured_machine_id_without_creating_one() -> None:
    """A configured machine_id is used as is, and the machine is resolved once per toolkit instance."""
    client = _FakeBoxd()
    client.machines.machines = [_Machine(id="mine", name="mine", status="suspended")]
    tool = _tool(client, machine_id="mine")
    tool.boxd_run("shell", command="true")
    tool.boxd_run("shell", command="true")
    assert client.machines.created == []
    assert [call["machine_id"] for call in client.machines.execs] == ["mine", "mine"]


def test_boxd_commands_carry_env_cwd_timeout_and_report_failures() -> None:
    """Every command gets the configured env and timeout, `cd` persists per reply, and failures show stderr and code."""
    client = _FakeBoxd()
    tool = _tool(client, machine_env_vars={"TOKEN": "secret"}, timeout=42)
    client.machines.exec_results = [_ExecResult(stdout=b"")]
    assert tool.boxd_files("change_directory", path="project") == "Changed directory to: /home/boxd/project"
    client.machines.exec_results = [_ExecResult(stdout=b"partial\n", stderr=b"boom\n", exit_code=3)]
    assert tool.boxd_run("shell", command="make") == "partial\n\nSTDERR:\nboom\n\nExit code: 3"
    for call in client.machines.execs:
        assert call["env"] == {"TOKEN": "secret"}
        assert call["timeout"] == 42
    assert client.machines.execs[0]["cwd"] == "/"
    assert client.machines.execs[-1]["cwd"] == "/home/boxd/project"

    client.machines.exec_results = [_ExecResult(stdout=b"", exit_code=1)]
    assert tool.boxd_run("shell", command="cd /missing") == "Error: Directory /missing not found"
    assert tool._working_directory == "/home/boxd/project"


@pytest.mark.parametrize(
    ("language", "source", "written", "interpreter"),
    [
        ("python", "print(true)", b"print(True)", "python3"),
        ("javascript", "console.log(1)", b"console.log(1)", "node"),
        ("typescript", "const x: number = 1", b"const x: number = 1", "node"),
    ],
)
def test_boxd_code_runs_a_temporary_script_and_removes_it(
    language: str,
    source: str,
    written: bytes,
    interpreter: str,
) -> None:
    """Code is written to a temporary script, run with the language's interpreter, and removed afterwards."""
    client = _FakeBoxd()
    tool = _tool(client, language=language)
    tool.boxd_run("code", code=source)
    [(path, data)] = client.machines.fs.files.items()
    assert data == written
    command = client.machines.execs[-1]["command"]
    assert command.startswith(f"{interpreter} {path};")
    assert f"rm -f {path}" in command


def test_boxd_file_actions_use_the_machine_filesystem_and_cap_reads() -> None:
    """Files are written and read byte-exact, deletes are recursive, and reads past the shared limit are refused."""
    client = _FakeBoxd()
    tool = _tool(client)
    payload = "hello 'world'\nEOF\n"
    assert (
        tool.boxd_files("create_file", path="sub/a.txt", content=payload)
        == "File created/updated: /home/boxd/sub/a.txt"
    )
    assert tool.boxd_inspect("read_file", path="/home/boxd/sub/a.txt") == payload
    assert tool.boxd_files("delete_file", path="sub") == "Deleted: /home/boxd/sub"
    assert client.machines.fs.removed == [("/home/boxd/sub", True)]

    client.machines.fs.files["/big"] = b"x" * (MAX_READ_BYTES + 1)
    refused = json.loads(tool.boxd_inspect("read_file", path="/big"))
    assert refused["status"] == "error"
    assert "exceeds 64 MiB" in refused["message"]


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_boxd_refuses_command_output_past_the_shared_limit(stream: str) -> None:
    """Output is capped on the machine, and a stream past the shared read limit is a tool error, not a huge reply."""
    client = _FakeBoxd()
    tool = _tool(client)
    client.machines.exec_results = [_ExecResult(**{"stdout": b"", stream: b"x" * (MAX_READ_BYTES + 1)})]
    refused = json.loads(tool.boxd_run("shell", command="yes"))
    assert refused["status"] == "error"
    assert "command output exceeds 64 MiB" in refused["message"]
    client.machines.exec_results = [_ExecResult(stdout=b"caf\xc3\xa9 \xff\n")]
    assert tool.boxd_run("shell", command="printf") == "caf\u00e9 \ufffd\n"


def test_boxd_capped_command_keeps_streams_and_exit_code_apart(tmp_path: Path) -> None:
    """The wrapper that caps output on the machine keeps stdout, stderr, and the exit code of the command."""
    script = 'echo out; echo err >&2; echo "$GREETING"; exit 7'
    result = subprocess.run(
        ["bash", "-c", boxd_module._CAPPED_COMMAND, "mindroom", script],
        capture_output=True,
        cwd=tmp_path,
        env={**os.environ, "GREETING": "hi there"},
        check=False,
    )
    assert (result.stdout, result.stderr, result.returncode) == (b"out\nhi there\n", b"err\n", 7)


def test_boxd_rejects_unknown_sizes_and_languages() -> None:
    """Invalid size or language settings fail when the toolkit loads, not on the first call."""
    with pytest.raises(ValueError, match="Unsupported boxd size"):
        _tool(_FakeBoxd(), size="3x12")
    with pytest.raises(ValueError, match="Unsupported boxd language"):
        _tool(_FakeBoxd(), language="ruby")


def test_boxd_grants_are_scoped_per_action() -> None:
    """Timed approval grants bind to the boxd action, so approving a read never approves a write or a command."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"ops": {"display_name": "Ops", "tools": ["boxd"]}},
        },
    )
    for function, first, second in (
        ("boxd_run", "code", "shell"),
        ("boxd_files", "create_file", "delete_file"),
        ("boxd_inspect", "read_file", "list_files"),
    ):
        op1 = grant_operation(config, function, {"action": first}, tools=_REGISTRY, toolkit_name="boxd")
        op2 = grant_operation(config, function, {"action": second}, tools=_REGISTRY, toolkit_name="boxd")
        assert op1 is not None
        assert op2 is not None
        assert op1 != op2


@pytest.mark.e2e
@pytest.mark.timeout(600)
@pytest.mark.skipif(not os.environ.get("MINDROOM_BOXD_E2E_API_KEY"), reason="set MINDROOM_BOXD_E2E_API_KEY")
def test_boxd_live_machine_round_trip() -> None:
    """Against real boxd: run code and commands, round-trip a file, and reuse the machine in a new reply.

    Every run reuses the one machine the first run created, which stays in the boxd organization.
    """
    tool_cls = cast("Any", _REGISTRY.factory("boxd")())
    settings = {
        "api_key": os.environ["MINDROOM_BOXD_E2E_API_KEY"],
        "org": os.environ.get("MINDROOM_BOXD_E2E_ORG"),
        "region": os.environ.get("MINDROOM_BOXD_E2E_REGION", "fra"),
        "machine_name_prefix": os.environ.get("MINDROOM_BOXD_E2E_NAME_PREFIX", "mindroom-e2e"),
        "machine_labels": {"mindroom-e2e": "true"},
        "machine_env_vars": {"GREETING": "hello from mindroom"},
        "worker_target": _target("v1:default:shared:e2e"),
    }
    tool = tool_cls(**settings)
    assert tool.boxd_run("code", code="import platform; print(platform.system())") == "Linux\n"
    assert tool.boxd_run("shell", command="echo $GREETING") == "hello from mindroom\n"
    assert tool.boxd_run("shell", command="echo out; echo err >&2; exit 7").endswith("Exit code: 7")
    assert tool.boxd_files("create_file", path="e2e/note.txt", content="kept\n").endswith("/home/boxd/e2e/note.txt")
    assert tool.boxd_inspect("read_file", path="e2e/note.txt") == "kept\n"
    machine_id = tool._ready_machine_id

    next_reply = tool_cls(**settings)
    assert next_reply.boxd_run("shell", command="cat e2e/note.txt") == "kept\n"
    assert next_reply._ready_machine_id == machine_id
