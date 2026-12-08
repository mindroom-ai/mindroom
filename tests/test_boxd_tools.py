"""Tests for the native boxd toolkit: machine reuse per worker scope, lifecycle, isolation, and file and command I/O."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING, Any, cast

import pytest
from boxd import OutputChunk
from boxd.errors import BoxdError, ConflictError

from mindroom.config.main import Config
from mindroom.path_confinement import MAX_READ_BYTES
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkit_connections import run_connection
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget
from mindroom.tools import boxd as boxd_module

if TYPE_CHECKING:
    import builtins
    from collections.abc import Iterable, Iterator
    from pathlib import Path

_REGISTRY = builtin_tool_registry()


@dataclass
class _Machine:
    id: str
    name: str
    status: str
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class _ExecStream:
    chunks: Iterable[OutputChunk] = (OutputChunk(b"ok\n", False),)
    exit_code: int = 0
    stdin: str = ""
    stdin_closed: bool = False
    closed: Event = field(default_factory=Event)

    def write(self, text: str) -> None:
        assert not self.stdin_closed
        self.stdin += text

    def write_eof(self) -> None:
        self.stdin_closed = True

    def iter_chunks(self) -> Iterator[OutputChunk]:
        assert self.stdin_closed
        yield from self.chunks

    def close(self) -> None:
        self.closed.set()

    def __enter__(self) -> _ExecStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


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
    streams: builtins.list[_ExecStream] = field(default_factory=list)
    concurrent_winners: builtins.list[_Machine] = field(default_factory=list)
    create_conflicts: builtins.list[ConflictError] = field(default_factory=list)
    create_status: str = "starting"
    get_statuses: builtins.list[str] = field(default_factory=list)

    def list(self, *, org: str | None, labels: dict[str, str], region: str | None) -> builtins.list[_Machine]:
        del org, region
        return [machine for machine in self.machines if labels.items() <= machine.labels.items()]

    def get(self, machine_id: str) -> _Machine:
        machine = next(machine for machine in self.machines if machine.id == machine_id)
        if self.get_statuses:
            machine.status = self.get_statuses.pop(0)
        return machine

    def create(self, name: str, **kwargs: Any) -> _Machine:  # noqa: ANN401
        self.created.append({"name": name, **kwargs})
        machine = _Machine(id=f"m-{len(self.created)}", name=name, status=self.create_status, labels=kwargs["labels"])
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
        assert self.get(machine_id).status != "stopped"
        self.waited.append(machine_id)

    def stream_exec(self, machine_id: str, **kwargs: Any) -> _ExecStream:  # noqa: ANN401
        self.execs.append({"machine_id": machine_id, **kwargs})
        stream = self.streams.pop(0) if self.streams else _ExecStream()
        if kwargs["close_stdin"]:
            stream.write_eof()
        return stream


@dataclass
class _FakeBoxd:
    machines: _FakeMachines = field(default_factory=_FakeMachines)
    closed: int = 0

    def close(self) -> None:
        self.closed += 1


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


def _tool(client: _FakeBoxd | None, worker_key: str | None = None, **kwargs: Any) -> Any:  # noqa: ANN401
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
    assert fields["region"].env == ("BOXD_REGION",)
    assert fields["machine_env_vars"].authored_override is False
    assert metadata.requires_primary_runtime is True
    assert metadata.executes_code is False
    assert metadata.managed_init_args == (ToolManagedInitArg.WORKER_TARGET,)


def test_boxd_creates_one_isolated_machine_per_worker_key_and_reuses_it() -> None:
    """A new reply finds the machine an earlier reply created; another worker key gets its own machine."""
    client = _FakeBoxd(_FakeMachines(create_status="running"))
    first = _tool(client, "v1:default:user:alice", size="4x16", from_snapshot="tools", machine_labels='{"team": "a"}')
    assert first.boxd_run("shell", command="echo hi") == "ok\n"

    [created] = client.machines.created
    assert created["isolated"] is True
    assert created["vcpu"] == 4
    assert created["memory"] == "16G"
    assert created["from_snapshot"] == "tools"
    assert created["labels"]["team"] == "a"
    assert created["labels"]["created-by"] == "mindroom"
    assert created["name"].rsplit("-", 1)[0] == "mindroom"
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


def test_boxd_skips_unusable_machines_and_starts_stopped_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    """Destroyed or failed machines are never reused, and a stopped one is started and awaited."""
    client = _FakeBoxd()
    labels = _tool(client, "key")._labels()
    client.machines.machines = [
        _Machine(id="gone", name="a", status="destroyed", labels=labels),
        _Machine(id="broken", name="b", status="failed", labels=labels),
        _Machine(id="stopped", name="c", status="stopped", labels=labels),
    ]
    client.machines.get_statuses = ["stopped", "starting"]
    monkeypatch.setattr(boxd_module, "sleep", lambda _: None)
    assert _tool(client, "key").boxd_run("shell", command="true") == "ok\n"
    assert client.machines.created == []
    assert client.machines.started == ["stopped"]
    assert client.machines.waited == ["stopped"]
    assert client.machines.execs[-1]["machine_id"] == "stopped"


def test_boxd_waits_for_a_migrating_machine() -> None:
    """A migrating machine must be ready before a command is dispatched."""
    client = _FakeBoxd(_FakeMachines(machines=[_Machine("moving", "moving", "migrating")]))
    assert _tool(client, machine_id="moving").boxd_run("shell", command="true") == "ok\n"
    assert client.machines.waited == ["moving"]
    assert client.machines.started == []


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
    assert client.machines.waited == ["winner"]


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


def test_boxd_user_scope_name_is_shared_but_prefix_partitions_reuse() -> None:
    """Agents serving the same requester converge on the same name only within their installation."""
    client = _FakeBoxd()
    key = "v1:default:user:alice"
    first = _tool(client, key, machine_name_prefix="instance-a")
    target = _target(key, "writer")
    other_agent = _tool(client, worker_target=target, machine_name_prefix="instance-a")
    other_installation = _tool(client, worker_target=target, machine_name_prefix="instance-b")
    assert first._machine_name(first._labels()) == other_agent._machine_name(other_agent._labels())
    assert first._labels() != other_installation._labels()
    for tool in (first, other_agent, other_installation):
        assert tool.boxd_run("shell", command="true") == "ok\n"
    assert [call["machine_id"] for call in client.machines.execs] == ["m-1", "m-1", "m-2"]


def test_boxd_without_a_worker_target_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unbound toolkit may not look up or provision a shared default VM."""
    monkeypatch.setattr("boxd.Boxd", lambda **_: pytest.fail("boxd client constructed without a worker target"))
    result = json.loads(_tool(None, worker_target=None).boxd_run("shell", command="true"))
    assert result["status"] == "error"
    assert "needs a resolved MindRoom worker" in result["message"]


def test_boxd_uses_a_configured_machine_id_without_creating_one() -> None:
    """A configured machine_id is used as is, and the machine is resolved once per toolkit instance."""
    client = _FakeBoxd()
    client.machines.machines = [_Machine(id="mine", name="mine", status="suspended")]
    tool = _tool(client, machine_id="mine")
    tool.boxd_run("shell", command="true")
    tool.boxd_run("shell", command="true")
    assert client.machines.created == []
    assert [call["machine_id"] for call in client.machines.execs] == ["mine", "mine"]


@pytest.mark.parametrize("used", [False, True])
@pytest.mark.asyncio
async def test_boxd_run_lifecycle_closes_only_a_used_client(monkeypatch: pytest.MonkeyPatch, *, used: bool) -> None:
    """The lifecycle does not connect early or shut down the VM, and closing a second time is harmless."""
    client = _FakeBoxd()
    opened = []
    monkeypatch.setattr("boxd.Boxd", lambda **_: opened.append(client) or client)
    tool = _tool(None)
    connect = run_connection(tool)
    assert connect is not None
    close = await connect()
    assert opened == []
    if used:
        assert tool.boxd_run("shell", command="true") == "ok\n"
    assert close is not None
    await close()
    tool.close()
    assert tool._client is None
    assert len(opened) == client.closed == int(used)
    assert len(client.machines.machines) == int(used)


def test_boxd_commands_carry_env_and_cwd_and_keep_streams_and_exit_code_apart() -> None:
    """A quoted `cd` updates the cwd; output and the actual nonzero exit code remain visible."""
    client = _FakeBoxd()
    tool = _tool(client, machine_env_vars={"GREETING": "hello"})
    assert tool.boxd_run("shell", command='cd "my project"') == "Changed directory to: /home/boxd/my project"
    client.machines.streams = [
        _ExecStream([OutputChunk(b"boom\n", True), OutputChunk(b"caf\xc3\xa9 \xff\n", False)], 3),
    ]
    assert tool.boxd_run("shell", command="make") == "caf\u00e9 \ufffd\n\nSTDERR:\nboom\n\nExit code: 3"
    change, shell = client.machines.execs
    assert change["command"] == ["test", "-d", "/home/boxd/my project"]
    assert change["cwd"] == "/"
    assert shell["command"] == ["bash", "-c", "make"]
    assert shell["cwd"] == "/home/boxd/my project"
    assert shell["env"] == {"GREETING": "hello"}
    assert shell["close_stdin"] is True

    client.machines.streams = [_ExecStream(chunks=(), exit_code=1)]
    assert tool.boxd_run("shell", command="cd /missing") == "Error: Directory /missing not found"
    assert tool._working_directory == "/home/boxd/my project"


@pytest.mark.parametrize("command", ["cd x y", "cd 'x", "cd x;pwd", "cd x>file", "cd $HOME", "cd x\npwd"])
def test_boxd_passes_non_literal_cd_commands_to_bash(command: str) -> None:
    """Multi-command, malformed, and expansion-dependent shell input does not change the toolkit's cwd."""
    client = _FakeBoxd()
    assert _tool(client).boxd_run("shell", command=command) == "ok\n"
    assert client.machines.execs[0]["command"] == ["bash", "-c", command]


@pytest.mark.parametrize(
    ("language", "source", "module", "text", "interpreter"),
    [
        ("python", "from local import n; print(n if true else 0)", "local.py", "n = 7", "python3"),
        ("javascript", "console.log(require('./local.cjs'))", "local.cjs", "module.exports = 7", "node"),
        (
            "typescript",
            "import n from './local.mts'; const y: number = n; console.log(y)",
            "local.mts",
            "export default 7",
            "node",
        ),
    ],
)
def test_boxd_code_imports_local_modules_without_a_temp_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    source: str,
    module: str,
    text: str,
    interpreter: str,
) -> None:
    """The real interpreters resolve stdin programs' imports relative to the selected working directory."""
    if shutil.which(interpreter) is None:
        pytest.skip(f"{interpreter} is required")
    project = tmp_path / "my project"
    project.mkdir()
    (project / module).write_text(text, encoding="utf-8")
    client = _FakeBoxd()
    tool = _tool(client, language=language)

    def local_stream(machine_id: str, *, command: list[str], cwd: str, **kwargs: Any) -> _ExecStream:  # noqa: ANN401
        stream = _ExecStream(stdin_closed=kwargs["close_stdin"])

        def local_chunks() -> Iterator[OutputChunk]:
            binary = shutil.which(command[0])
            assert binary is not None
            assert machine_id
            result = subprocess.run(
                [binary, *command[1:]],
                cwd=cwd,
                input=stream.stdin.encode(),
                capture_output=True,
                check=False,
                env={"PYTHONDONTWRITEBYTECODE": "1"},
                timeout=5,
            )
            stream.exit_code = result.returncode
            yield OutputChunk(result.stdout, False)
            yield OutputChunk(result.stderr, True)

        stream.chunks = local_chunks()
        return stream

    monkeypatch.setattr(client.machines, "stream_exec", local_stream)
    assert tool.boxd_files("change_directory", path=str(project)) == f"Changed directory to: {project}"
    assert tool.boxd_run("code", code=source) == "7\n"
    assert client.machines.fs.files == {}
    assert list(project.iterdir()) == [project / module]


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
    assert tool.boxd_files("create_file", path="empty", content="").endswith("/home/boxd/empty")
    assert tool.boxd_inspect("read_file", path="empty") == ""
    assert tool.boxd_files("delete_file", path="sub") == "Deleted: /home/boxd/sub"
    assert client.machines.fs.removed == [("/home/boxd/sub", True)]

    client.machines.fs.files["/big"] = b"x" * (MAX_READ_BYTES + 1)
    refused = json.loads(tool.boxd_inspect("read_file", path="/big"))
    assert refused["status"] == "error"
    assert "exceeds 64 MiB" in refused["message"]


@pytest.mark.parametrize(("stdout_mib", "stderr_mib"), [(65, 0), (0, 65), (40, 40)])
def test_boxd_refuses_combined_output_past_the_shared_limit(stdout_mib: int, stderr_mib: int) -> None:
    """The tool closes the stream on the first chunk that would exceed the combined limit."""
    data = b"x" * (1 << 20)
    chunks_read = 0

    def chunks() -> Iterator[OutputChunk]:
        nonlocal chunks_read
        for i in range(stdout_mib + stderr_mib):
            assert i <= 64, "read more chunks after overflowing the byte budget"
            chunks_read += 1
            yield OutputChunk(data, i >= stdout_mib)
        pytest.fail("did not stop reading the stream on overflow")

    stream = _ExecStream(chunks())
    client = _FakeBoxd(_FakeMachines(streams=[stream]))
    refused = json.loads(_tool(client).boxd_run("shell", command="yes"))
    assert refused["status"] == "error"
    assert "command output exceeds 64 MiB" in refused["message"]
    assert chunks_read == 65
    assert stream.closed.is_set()


def test_boxd_timeout_cancels_silent_command_without_leaving_a_script() -> None:
    """Closing the stream unblocks a silent command and its SDK cancellation becomes a tool timeout."""
    stream = _ExecStream()

    def chunks() -> Iterator[OutputChunk]:
        yield OutputChunk(b"partial\n", False)
        assert stream.closed.wait(5), "the watchdog did not cancel the blocked stream"
        msg = "RPC cancelled"
        raise BoxdError(msg, code="cancelled")

    stream.chunks = chunks()
    client = _FakeBoxd(_FakeMachines(streams=[stream]))
    result = json.loads(_tool(client, timeout=1).boxd_run("code", code="while True: pass"))
    assert result["status"] == "error"
    assert "command timed out after 1s" in result["message"]
    assert stream.closed.is_set()
    assert client.machines.fs.files == {}
    assert len(client.machines.execs) == 1


@pytest.mark.parametrize(
    ("function", "kwargs", "message"),
    [
        ("boxd_run", {"action": "shell", "code": "1", "command": "ls"}, "cannot be used"),
        ("boxd_run", {"action": "code", "code": " "}, "'code' required"),
        ("boxd_run", {"action": "shell"}, "'command' required"),
        ("boxd_inspect", {"action": "read_file", "path": " "}, "'path' required"),
        ("boxd_inspect", {"action": "unknown", "path": "/"}, "Unsupported"),
        ("boxd_files", {"action": "delete_file", "path": "x", "content": "y"}, "cannot be used"),
        ("boxd_files", {"action": "create_file", "path": "x"}, "content is required"),
        ("boxd_files", {"action": "change_directory", "path": " "}, "'path' required"),
    ],
)
def test_boxd_rejects_invalid_action_params_before_sdk_calls(
    monkeypatch: pytest.MonkeyPatch,
    function: str,
    kwargs: dict[str, str],
    message: str,
) -> None:
    """Action validation happens before SDK client construction, even for a configured machine."""
    monkeypatch.setattr("boxd.Boxd", lambda **_: pytest.fail("SDK called with invalid tool arguments"))
    result = json.loads(getattr(_tool(None, machine_id="mine"), function)(**kwargs))
    assert result["status"] == "error"
    assert message in result["message"]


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
