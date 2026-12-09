"""Tests for the native boxd toolkit: machine reuse per worker scope, lifecycle, isolation, and file and command I/O."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from boxd import OutputChunk
from boxd.errors import AuthenticationError, BoxdError, ConflictError, NotFoundError, PermissionDeniedError
from boxd.resources.machines import AsyncMachines

from mindroom.config.main import Config
from mindroom.path_confinement import MAX_READ_BYTES
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkit_connections import run_connection
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

if TYPE_CHECKING:
    import builtins
    from collections.abc import AsyncIterator, Iterable, Iterator
    from pathlib import Path

_REGISTRY = builtin_tool_registry()


@dataclass
class _Machine:
    id: str
    name: str
    status: str
    labels: dict[str, str] = field(default_factory=dict)
    os: str = "linux"
    shared: bool = False
    networking: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(isolated=True))
    source: SimpleNamespace | None = None


@dataclass(eq=False)
class _ExecStream:
    chunks: Iterable[OutputChunk] | AsyncIterable[OutputChunk] = (OutputChunk(b"ok\n", False),)
    exit_code: int = 0
    stdin: str = ""
    stdin_closed: bool = False
    closed: bool = False

    async def write(self, text: str) -> None:
        assert not self.stdin_closed
        self.stdin += text

    async def write_eof(self) -> None:
        self.stdin_closed = True

    async def iter_chunks(self) -> AsyncIterator[OutputChunk]:
        assert self.stdin_closed
        if isinstance(self.chunks, AsyncIterable):
            async for chunk in self.chunks:
                yield chunk
        else:
            for chunk in self.chunks:
                yield chunk

    async def close(self) -> None:
        self.closed = True

    async def __aenter__(self) -> _ExecStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()


@dataclass
class _FakeFs:
    files: dict[str, bytes] = field(default_factory=dict)
    removed: list[tuple[str, bool]] = field(default_factory=list)

    async def write(self, machine_id: str, path: str, data: bytes) -> None:
        assert machine_id
        self.files[path] = data

    async def read(self, machine_id: str, path: str, *, length: int | None = None) -> bytes:
        assert machine_id
        return self.files[path][:length]

    async def remove(self, machine_id: str, path: str, *, recursive: bool = False) -> None:
        assert machine_id
        self.removed.append((path, recursive))


@dataclass
class _FakeMachines:
    machines: builtins.list[_Machine] = field(default_factory=list)
    fs: _FakeFs = field(default_factory=_FakeFs)
    created: builtins.list[dict[str, Any]] = field(default_factory=list)
    started: builtins.list[str] = field(default_factory=list)
    probes: builtins.list[tuple[str, str]] = field(default_factory=list)
    probe_streams: builtins.list[_ExecStream] = field(default_factory=list)
    execs: builtins.list[dict[str, Any]] = field(default_factory=list)
    streams: builtins.list[_ExecStream] = field(default_factory=list)
    concurrent_winners: builtins.list[_Machine] = field(default_factory=list)
    create_conflicts: builtins.list[ConflictError] = field(default_factory=list)
    get_statuses: builtins.list[str] = field(default_factory=list)

    async def list(self, *, org: str | None, labels: dict[str, str], region: str | None) -> builtins.list[_Machine]:
        del org, region
        return [machine for machine in self.machines if labels.items() <= machine.labels.items()]

    async def get(self, machine_id: str) -> _Machine:
        machine = next(machine for machine in self.machines if machine.id == machine_id)
        if self.get_statuses:
            machine.status = self.get_statuses.pop(0)
        return machine

    async def create(self, name: str, **kwargs: Any) -> _Machine:  # noqa: ANN401
        self.created.append({"name": name, **kwargs})
        machine = _Machine(id=f"m-{len(self.created)}", name=name, status="running", labels=kwargs["labels"])
        if self.create_conflicts:
            self.machines.extend(self.concurrent_winners)
            raise self.create_conflicts.pop(0)
        if self.concurrent_winners:
            # Another reply created the same worker's machine first; the listed one is the one to use.
            self.machines.extend(self.concurrent_winners)
            return machine
        self.machines.append(machine)
        return machine

    async def start(self, machine_id: str) -> None:
        self.started.append(machine_id)

    def stream_exec(self, machine_id: str, **kwargs: Any) -> _ExecStream:  # noqa: ANN401
        if isinstance(command := kwargs["command"], str):
            assert next(machine for machine in self.machines if machine.id == machine_id).status == "running"
            assert kwargs["close_stdin"] is True
            self.probes.append((machine_id, command))
            stream = self.probe_streams.pop(0) if self.probe_streams else _ExecStream(chunks=())
        else:
            self.execs.append({"machine_id": machine_id, **kwargs})
            stream = self.streams.pop(0) if self.streams else _ExecStream()
        if kwargs["close_stdin"]:
            stream.stdin_closed = True
        return stream


@dataclass
class _FakeBoxd:
    machines: _FakeMachines = field(default_factory=_FakeMachines)
    closed: int = 0

    async def close(self) -> None:
        self.closed += 1


def _name_taken() -> ConflictError:
    return ConflictError("name 'mindroom-coder-0' is already taken", code="already_exists")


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
    monkeypatch.setattr("boxd.AsyncBoxd", lambda **kwargs: created.append(kwargs) or _FakeBoxd())
    tool = tool_cls(api_key=" boxd-test-key ", region="fra", timeout=7)
    tool._get_client()
    assert created == [{"api_key": "boxd-test-key", "base_url": "https://boxd.sh:9443", "region": "fra", "timeout": 7}]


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


@pytest.mark.asyncio
async def test_boxd_creates_one_isolated_machine_per_worker_key_and_reuses_it() -> None:
    """A new reply finds the machine an earlier reply created; another worker key gets its own machine."""
    client = _FakeBoxd()
    first = _tool(client, "v1:default:user:alice", size="4x16", from_snapshot="tools", machine_labels='{"team": "a"}')
    assert await first.boxd_run("shell", command="echo hi") == "ok\n"

    [created] = client.machines.created
    assert created["isolated"] is True
    assert created["vcpu"] == 4
    assert created["memory"] == "16G"
    assert created["from_snapshot"] == "tools"
    assert created["labels"]["team"] == "a"
    assert created["labels"]["created-by"] == "mindroom"
    assert created["name"].rsplit("-", 1)[0] == "mindroom"
    assert client.machines.probes == [("m-1", "true")]

    client.machines.machines[0].status = "hibernated"
    again = _tool(client, "v1:default:user:alice", machine_labels='{"team": "a"}')
    assert await again.boxd_run("shell", command="echo again") == "ok\n"
    assert len(client.machines.created) == 1
    assert len(client.machines.probes) == 1
    assert [call["machine_id"] for call in client.machines.execs] == ["m-1", "m-1"]

    await _tool(client, "v1:default:user:bob", machine_labels='{"team": "a"}').boxd_run("shell", command="echo bob")
    assert len(client.machines.created) == 2
    assert client.machines.execs[-1]["machine_id"] == "m-2"


@pytest.mark.parametrize("fork", [True, False])
@pytest.mark.asyncio
async def test_boxd_skips_forks_and_nonisolated_label_matches(*, fork: bool) -> None:
    """A matching label alone is insufficient to adopt a VM."""
    client = _FakeBoxd()
    tool = _tool(client)
    client.machines.machines.append(
        _Machine(
            "other",
            "other",
            "running",
            tool._labels(),
            shared=True,
            networking=SimpleNamespace(isolated=fork),
            source=SimpleNamespace(kind="fork") if fork else None,
        ),
    )
    assert await tool.boxd_run("shell", command="true") == "ok\n"
    assert len(client.machines.created) == 1
    assert client.machines.execs[-1]["machine_id"] == "m-1"


@pytest.mark.parametrize("private_available", [False, True])
@pytest.mark.asyncio
async def test_boxd_reuses_shared_isolated_machines_but_prefers_private(*, private_available: bool) -> None:
    """An org service key's shared fleet is eligible, but private VMs win ties."""
    client = _FakeBoxd()
    tool = _tool(client, org="example")
    labels = tool._labels()
    client.machines.machines.append(
        _Machine("shared", "shared", "running", labels, shared=True, source=SimpleNamespace(kind="snapshot")),
    )
    if private_available:
        client.machines.machines.append(_Machine("private", "private", "running", labels))
    assert await tool.boxd_run("shell", command="true") == "ok\n"
    assert client.machines.created == []
    assert client.machines.execs[-1]["machine_id"] == ("private" if private_available else "shared")


@pytest.mark.parametrize("key", ["created-by", "mindroom-worker"])
def test_boxd_rejects_reserved_machine_labels(key: str) -> None:
    """The toolkit never silently overrides an operator-supplied reserved key."""
    with pytest.raises(ValueError, match=f"reserved keys: {key}"):
        _tool(None, machine_labels=json.dumps({key: "example"}))


@pytest.mark.asyncio
async def test_boxd_skips_unusable_machines_and_restarts_a_cached_machine() -> None:
    """A cached VM that stops between calls must be started and probed again before dispatch."""
    client = _FakeBoxd()
    tool = _tool(client, "key")
    labels = tool._labels()
    current = _Machine(id="current", name="c", status="running", labels=labels)
    client.machines.machines = [
        _Machine(id="gone", name="a", status="destroyed", labels=labels),
        _Machine(id="broken", name="b", status="failed", labels=labels),
        current,
    ]
    assert await tool.boxd_run("shell", command="echo first") == "ok\n"
    current.status = "stopped"
    client.machines.get_statuses = ["stopped", "stopped", "running"]
    assert await tool.boxd_run("shell", command="echo second") == "ok\n"
    assert client.machines.created == []
    assert client.machines.started == ["current"]
    assert client.machines.probes == [("current", "true"), ("current", "true")]
    assert [(call["machine_id"], call["command"][-1]) for call in client.machines.execs] == [
        ("current", "echo first"),
        ("current", "echo second"),
    ]


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("not_found", [False, True])
@pytest.mark.parametrize("between_turns", [False, True], ids=["same-turn", "next-turn"])
@pytest.mark.asyncio
async def test_boxd_detects_a_destroyed_cached_machine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    explicit: bool,
    not_found: bool,
    between_turns: bool,
) -> None:
    """Losing a VM never redirects a write; an auto-managed replacement is used only on retry."""
    client = _FakeBoxd()
    tool = _tool(client, machine_id="gone" if explicit else None)
    machine = _Machine("gone", "gone", "running", tool._labels())
    client.machines.machines = [machine]
    client.machines.streams = [_ExecStream([OutputChunk(b"/home/boxd/project\n", False)])]
    assert await tool.boxd_files("change_directory", path="project") == "Changed directory to: /home/boxd/project"
    if between_turns:
        await tool.close()
        monkeypatch.setattr("boxd.AsyncBoxd", lambda **_: _FakeBoxd(client.machines))
    machine.status = "destroyed"
    expected = "machine gone is 'destroyed'"
    if not_found:
        expected = "boxd cannot find machine gone"
        monkeypatch.setattr(client.machines, "get", AsyncMock(side_effect=NotFoundError(expected)))
    write = AsyncMock(wraps=client.machines.fs.write)
    monkeypatch.setattr(client.machines.fs, "write", write)
    reply = await tool.boxd_files("create_file", path="note.txt", content="fresh")
    assert client.machines.created == []
    write.assert_not_awaited()
    result = json.loads(reply)
    assert result["status"] == "error"
    if explicit:
        assert expected in result["message"]
        assert tool._working_directory == "/home/boxd/project"
        return
    assert result["message"].endswith(
        "boxd machine gone is no longer available; working directory reset to /home/boxd. Retry to use a fresh machine.",
    )
    assert tool._working_directory == "/home/boxd"
    retry = await tool.boxd_files("create_file", path="note.txt", content="fresh")
    assert retry == "File created/updated: /home/boxd/note.txt"
    assert len(client.machines.created) == 1
    write.assert_awaited_once_with("m-1", "/home/boxd/note.txt", b"fresh")
    assert tool._working_directory == "/home/boxd"


@pytest.mark.asyncio
async def test_boxd_discards_stale_directory_change() -> None:
    """A directory lookup on a lost machine cannot overwrite the reset cwd."""
    client = _FakeBoxd()
    tool = _tool(client)
    machine = _Machine("old", "old", "running", tool._labels())
    client.machines.machines = [machine]
    started, finish = asyncio.Event(), asyncio.Event()

    async def chunks() -> AsyncIterator[OutputChunk]:
        started.set()
        await finish.wait()
        yield OutputChunk(b"/home/boxd/project\n", False)

    client.machines.streams = [_ExecStream(chunks())]
    async with asyncio.TaskGroup() as group:
        pending_cd = group.create_task(tool.boxd_files("change_directory", path="project"))
        await started.wait()
        machine.status = "destroyed"
        assert json.loads(await tool.boxd_run("shell", command="pwd"))["status"] == "error"
        finish.set()

    assert tool._working_directory == "/home/boxd"
    assert json.loads(pending_cd.result())["status"] == "error"


@pytest.mark.asyncio
async def test_boxd_waits_for_a_migrating_machine() -> None:
    """A migrating machine must be ready before a command is dispatched."""
    client = _FakeBoxd(_FakeMachines(machines=[_Machine("moving", "moving", "migrating", os="windows")]))
    client.machines.get_statuses = ["migrating", "running"]
    assert await _tool(client, machine_id="moving").boxd_run("shell", command="true") == "ok\n"
    assert client.machines.probes == [("moving", "exit 0")]
    assert client.machines.started == []


@pytest.mark.parametrize("error_type", [BoxdError, AuthenticationError, PermissionDeniedError, NotFoundError])
@pytest.mark.asyncio
async def test_boxd_probes_existing_running_machine_before_dispatch(error_type: type[BoxdError]) -> None:
    """A running VM may not be exec-ready; retry transient, but not terminal, probe errors."""

    async def probe(*, fail: bool) -> AsyncIterator[OutputChunk]:
        assert client.machines.execs == []
        yield OutputChunk(b"", False)
        if fail:
            msg = "probe rejected"
            raise error_type(msg)

    first, retry = _ExecStream(probe(fail=True)), _ExecStream(probe(fail=False))
    client = _FakeBoxd(_FakeMachines(probe_streams=[first, retry]))
    tool = _tool(client)
    client.machines.machines = [_Machine("existing", "existing", "running", tool._labels())]
    result = await tool.boxd_run("shell", command="pwd")
    assert first.closed
    assert client.machines.created == []
    if error_type is BoxdError:
        assert result == "ok\n"
        assert retry.closed
        assert client.machines.probes == [("existing", "true"), ("existing", "true")]
        assert client.machines.execs[0]["command"] == ["bash", "-c", "pwd"]
        assert await tool.boxd_run("shell", command="pwd") == "ok\n"
        assert len(client.machines.probes) == 2
    else:
        assert "probe rejected" in json.loads(result)["message"]
        assert client.machines.probes == [("existing", "true")]
        assert client.machines.execs == []


@pytest.mark.parametrize("phase", ["discovery", "readiness"])
@pytest.mark.asyncio
async def test_boxd_timeout_covers_discovery_and_readiness(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    """The same deadline cancels an outstanding discovery call or readiness probe before dispatch."""
    client = _FakeBoxd()

    async def hang(*_args: object, **_kwargs: object) -> None:
        await asyncio.Future()

    async def chunks() -> AsyncIterator[OutputChunk]:
        yield OutputChunk(b"", False)
        await hang()

    stream = _ExecStream(chunks())
    rpc = AsyncMock(side_effect=hang)
    if phase == "discovery":
        monkeypatch.setattr(client.machines, "list", rpc)
    else:
        client.machines.probe_streams = [stream]
    tool = _tool(client, timeout=1)
    result = json.loads(await asyncio.wait_for(tool.boxd_run("shell", command="true"), timeout=3))
    assert result["status"] == "error"
    assert "timed out after 1s" in result["message"]
    assert client.machines.execs == []
    if phase == "discovery":
        rpc.assert_awaited_once()
        assert client.machines.created == []
    else:
        assert client.machines.probes == [("m-1", "true")]
        assert stream.closed
    await tool.close()


@pytest.mark.asyncio
async def test_boxd_readiness_probe_cancels_on_combined_output_overflow() -> None:
    """Probe output is discarded as it arrives, but too many bytes abort before the user command."""
    data = b"x" * (MAX_READ_BYTES // 64)

    def chunks() -> Iterator[OutputChunk]:
        for index in range(65):
            yield OutputChunk(data, index >= 40)
        pytest.fail("readiness probe did not stop reading at the cap")

    stream = _ExecStream(chunks())
    client = _FakeBoxd(_FakeMachines(probe_streams=[stream]))
    result = json.loads(await _tool(client).boxd_run("shell", command="pwd"))
    assert result["status"] == "error"
    assert "readiness probe output exceeds 64 MiB" in result["message"]
    assert client.machines.probes == [("m-1", "true")]
    assert stream.closed
    assert client.machines.execs == []


@pytest.mark.parametrize("create_raises_conflict", [False, True])
@pytest.mark.asyncio
async def test_boxd_uses_the_listed_machine_after_a_concurrent_create(*, create_raises_conflict: bool) -> None:
    """When another reply creates the same worker's machine first, every reply uses the one machine that is listed."""
    client = _FakeBoxd()
    winner = _Machine(id="winner", name="w", status="running", labels=_tool(client, "key")._labels())
    client.machines.concurrent_winners.append(winner)
    if create_raises_conflict:
        client.machines.create_conflicts.append(_name_taken())
    tool = _tool(client, "key")
    assert await tool.boxd_run("shell", command="true") == "ok\n"
    assert len(client.machines.created) == 1
    assert client.machines.execs[-1]["machine_id"] == "winner"
    assert [probe[0] for probe in client.machines.probes] == ["winner"]


@pytest.mark.asyncio
async def test_boxd_picks_another_name_when_a_machine_it_did_not_create_has_the_name() -> None:
    """A name held by a machine without this worker's labels, such as another installation's, gets a random suffix."""
    client = _FakeBoxd()
    client.machines.create_conflicts.append(_name_taken())
    tool = _tool(client, "key")
    assert await tool.boxd_run("shell", command="true") == "ok\n"
    first, second = (call["name"] for call in client.machines.created)
    assert second.startswith(f"{first[:43]}-")
    assert len(second) == len(first[:43]) + 7
    assert client.machines.execs[-1]["machine_id"] == "m-2"


@pytest.mark.parametrize("code", ["failed_precondition", "aborted"])
@pytest.mark.asyncio
async def test_boxd_reports_a_create_conflict_that_is_not_about_the_name(code: str) -> None:
    """A refusal unrelated to the name reaches the agent without a retry."""
    client = _FakeBoxd()
    client.machines.create_conflicts.append(ConflictError("VM allocation refused", code=code))
    result = json.loads(await _tool(client, "key").boxd_run("shell", command="true"))
    assert result["status"] == "error"
    assert "VM allocation refused" in result["message"]
    assert len(client.machines.created) == 1
    assert client.machines.execs == []


@pytest.mark.asyncio
async def test_boxd_machines_follow_mindroom_worker_keys() -> None:
    """Unscoped agents get one machine per tenant and agent, and a scoped target without a worker key fails closed."""
    client = _FakeBoxd()
    unscoped = _tool(client)
    assert unscoped._reuse_key == "v1:default:unscoped:coder"
    await _tool(client).boxd_run("shell", command="true")
    await _tool(client, worker_target=_target(None, "writer")).boxd_run("shell", command="true")
    assert [call["name"].rsplit("-", 1)[0] for call in client.machines.created] == ["mindroom-coder", "mindroom-writer"]

    unresolved = _tool(client, worker_target=_target(None, scoped=True))
    result = json.loads(await unresolved.boxd_run("shell", command="true"))
    assert result["status"] == "error"
    assert "needs a resolved MindRoom worker" in result["message"]
    assert len(client.machines.created) == 2
    configured = _tool(client, worker_target=_target(None, scoped=True), machine_id="m-1")
    assert await configured.boxd_run("shell", command="pwd") == "ok\n"


@pytest.mark.asyncio
async def test_boxd_user_scope_name_is_shared_but_prefix_partitions_reuse() -> None:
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
        assert await tool.boxd_run("shell", command="true") == "ok\n"
    assert [call["machine_id"] for call in client.machines.execs] == ["m-1", "m-1", "m-2"]


@pytest.mark.asyncio
async def test_boxd_without_a_worker_target_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unbound toolkit may not look up or provision a shared default VM."""
    monkeypatch.setattr("boxd.AsyncBoxd", lambda **_: pytest.fail("boxd client constructed without a worker target"))
    result = json.loads(await _tool(None, worker_target=None).boxd_run("shell", command="true"))
    assert result["status"] == "error"
    assert "needs a resolved MindRoom worker" in result["message"]


@pytest.mark.asyncio
async def test_boxd_leaves_a_standby_machine_to_wake_on_demand(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each call checks the configured VM's status and lets the SDK wake it without an extra probe."""
    client = _FakeBoxd()
    client.machines.machines = [_Machine(id="mine", name="mine", status="suspended")]
    get = AsyncMock(wraps=client.machines.get)
    monkeypatch.setattr(client.machines, "get", get)
    tool = _tool(client, machine_id="mine")
    assert await tool.boxd_run("shell", command="true") == "ok\n"
    assert await tool.boxd_run("shell", command="true") == "ok\n"
    assert get.await_count == 2
    assert client.machines.created == []
    assert client.machines.started == []
    assert client.machines.probes == []
    assert [call["machine_id"] for call in client.machines.execs] == ["mine", "mine"]


@pytest.mark.parametrize("used", [False, True])
@pytest.mark.asyncio
async def test_boxd_run_lifecycle_closes_only_a_used_client(monkeypatch: pytest.MonkeyPatch, *, used: bool) -> None:
    """The lifecycle does not connect early or shut down the VM, and closing a second time is harmless."""
    client = _FakeBoxd()
    opened = []
    monkeypatch.setattr("boxd.AsyncBoxd", lambda **_: opened.append(client) or client)
    tool = _tool(None)
    connect = run_connection(tool)
    assert connect is not None
    close = await connect()
    assert opened == []
    if used:
        assert await tool.boxd_run("shell", command="true") == "ok\n"
    assert close is not None
    await close()
    await tool.close()
    assert tool._client is None
    assert tool._machine_id == ("m-1" if used else None)
    assert tool._probed_machine_id is None
    assert len(opened) == client.closed == int(used)
    assert len(client.machines.machines) == int(used)


@pytest.mark.parametrize("cancel", [True, False])
@pytest.mark.asyncio
async def test_boxd_cancellation_during_stream_setup_never_opens_exec(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cancel: bool,
) -> None:
    """The actual SDK stream defers OS lookup to context entry, where cancellation also applies."""
    setting_up, interrupted = asyncio.Event(), asyncio.Event()
    bidi = AsyncMock()
    async_machines = AsyncMachines(SimpleNamespace(bidi=bidi))
    machine = _Machine("mine", "mine", "suspended")
    client = _FakeBoxd(_FakeMachines(machines=[machine]))

    async def get_os(_machine_id: str, *, region: str | None = None) -> _Machine:
        assert region is None
        setting_up.set()
        try:
            await asyncio.Future()
        finally:
            interrupted.set()
        return machine

    monkeypatch.setattr(async_machines, "get", get_os)
    monkeypatch.setattr(client.machines, "stream_exec", async_machines.stream_exec)
    tool = _tool(client, machine_id=machine.id, timeout=10 if cancel else 1)
    task = asyncio.create_task(tool.boxd_run("shell", command="true"))
    try:
        await asyncio.wait_for(setting_up.wait(), timeout=2)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            result = json.loads(await asyncio.wait_for(task, timeout=3))
            assert result["status"] == "error"
            assert "timed out after 1s" in result["message"]
        assert interrupted.is_set()
        bidi.assert_not_called()
    finally:
        await tool.close()
    assert client.closed == 1
    assert tool._client is None
    assert tool._machine_id == machine.id


@pytest.mark.asyncio
async def test_boxd_commands_carry_env_and_cwd_and_keep_streams_and_exit_code_apart() -> None:
    """A quoted `cd` updates the cwd; output and the actual nonzero exit code remain visible."""
    client = _FakeBoxd()
    variables = {"GREETING": "hello", "BASH_ENV": "/home/boxd/startup.sh"}
    tool = _tool(client, machine_env_vars=variables)
    client.machines.streams = [_ExecStream([OutputChunk(b"/home/boxd/actual-project\n", False)])]
    assert await tool.boxd_run("shell", command='cd "my project"') == "Changed directory to: /home/boxd/actual-project"
    client.machines.streams = [
        _ExecStream([OutputChunk(b"boom\n", True), OutputChunk(b"caf\xc3\xa9 \xff\n", False)], 3),
    ]
    assert await tool.boxd_run("shell", command="make") == "caf\u00e9 \ufffd\n\nSTDERR:\nboom\n\nExit code: 3"
    change, shell = client.machines.execs
    assert change["command"] == ["/bin/sh", "-c", 'cd -P -- "$1" && pwd -P', "mindroom", "/home/boxd/my project"]
    assert change["cwd"] == "/"
    assert change["env"] is None
    assert shell["command"] == ["bash", "-c", "make"]
    assert shell["cwd"] == "/home/boxd/actual-project"
    assert shell["env"] == variables
    assert shell["close_stdin"] is True

    client.machines.streams = [_ExecStream(chunks=(), exit_code=1)]
    assert await tool.boxd_run("shell", command="cd /missing") == "Error: Directory /missing not found"
    assert tool._working_directory == "/home/boxd/actual-project"


@pytest.mark.parametrize("pwd", [b"banner\n/home/boxd/project\n", b"relative\n", b"/banner\n/home/boxd/project\n"])
@pytest.mark.asyncio
async def test_boxd_does_not_save_invalid_pwd_output(pwd: bytes) -> None:
    """Even an exit-zero cd response must contain exactly one absolute path."""
    client = _FakeBoxd(_FakeMachines(streams=[_ExecStream([OutputChunk(pwd, False)])]))
    tool = _tool(client, machine_env_vars={"BASH_ENV": "/home/boxd/startup.sh"})
    result = json.loads(await tool.boxd_files("change_directory", path="project"))
    assert result["status"] == "error"
    assert tool._working_directory == "/home/boxd"


@pytest.mark.parametrize("command", ["cd x y", "cd 'x", "cd x;pwd", "cd x>file", "cd $HOME", "cd ~", "cd x\npwd"])
@pytest.mark.asyncio
async def test_boxd_passes_non_literal_cd_commands_to_bash(command: str) -> None:
    """Multi-command, malformed, and expansion-dependent shell input does not change the toolkit's cwd."""
    client = _FakeBoxd()
    assert await _tool(client).boxd_run("shell", command=command) == "ok\n"
    assert client.machines.execs[0]["command"] == ["bash", "-c", command]


@pytest.mark.parametrize(
    ("language", "source", "module", "text", "interpreter", "output"),
    [
        (
            "python",
            'from local import n; print(n); print("true", "false", "none")',
            "local.py",
            "n = 7",
            "python3",
            "7\ntrue false none\n",
        ),
        ("javascript", "console.log(require('./local.cjs'))", "local.cjs", "module.exports = 7", "node", "7\n"),
    ],
)
@pytest.mark.asyncio
async def test_boxd_code_imports_local_modules_without_a_temp_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    source: str,
    module: str,
    text: str,
    interpreter: str,
    output: str,
) -> None:
    """Both interpreters receive source verbatim and resolve local imports without a script on disk."""
    if shutil.which(interpreter) is None:
        pytest.skip(f"{interpreter} is required")
    project = tmp_path / "my project"
    project.mkdir()
    (project / module).write_text(text, encoding="utf-8")
    client = _FakeBoxd()
    tool = _tool(client, language=language)

    fake_stream = client.machines.stream_exec

    def local_stream(
        machine_id: str,
        *,
        command: list[str] | str,
        cwd: str = "/",
        **kwargs: Any,  # noqa: ANN401
    ) -> _ExecStream:
        if isinstance(command, str):
            return fake_stream(machine_id, command=command, **kwargs)
        stream = _ExecStream(stdin_closed=kwargs["close_stdin"])

        async def local_chunks() -> AsyncIterator[OutputChunk]:
            binary = shutil.which(command[0])
            assert binary is not None
            assert machine_id
            if command == [interpreter, "-"]:
                assert stream.stdin == source
            process = await asyncio.create_subprocess_exec(
                binary,
                *command[1:],
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={"PYTHONDONTWRITEBYTECODE": "1"},
            )
            stdout, stderr = await process.communicate(stream.stdin.encode())
            assert process.returncode is not None
            stream.exit_code = process.returncode
            yield OutputChunk(stdout, False)
            yield OutputChunk(stderr, True)

        stream.chunks = local_chunks()
        return stream

    monkeypatch.setattr(client.machines, "stream_exec", local_stream)
    link = tmp_path / "link"
    link.symlink_to(project, target_is_directory=True)
    assert await tool.boxd_files("change_directory", path=str(link)) == f"Changed directory to: {project.resolve()}"
    assert await tool.boxd_run("code", code=source) == output
    assert client.machines.fs.files == {}
    assert list(project.iterdir()) == [project / module]


@pytest.mark.asyncio
async def test_boxd_file_actions_use_the_machine_filesystem_and_cap_reads() -> None:
    """Files are written and read byte-exact, deletes are recursive, and reads past the shared limit are refused."""
    client = _FakeBoxd()
    tool = _tool(client, machine_env_vars={"ENV": "/home/boxd/startup.sh"})
    payload = "hello 'world'\nEOF\n"
    assert (
        await tool.boxd_files("create_file", path="sub/a.txt", content=payload)
        == "File created/updated: /home/boxd/sub/a.txt"
    )
    assert await tool.boxd_inspect("read_file", path="/home/boxd/sub/a.txt") == payload
    assert (await tool.boxd_files("create_file", path="empty", content="")).endswith("/home/boxd/empty")
    assert await tool.boxd_inspect("read_file", path="empty") == ""
    assert await tool.boxd_files("delete_file", path="sub") == "Deleted: /home/boxd/sub"
    assert (
        await tool.boxd_files("delete_file", path="missing/../notes.txt") == "Deleted: /home/boxd/missing/../notes.txt"
    )
    assert client.machines.fs.removed == [("/home/boxd/sub", True), ("/home/boxd/missing/../notes.txt", True)]
    assert await tool.boxd_inspect("list_files", path="sub/") == "Contents of /home/boxd/sub/:\nok\n"
    assert client.machines.execs[-1]["command"] == ["ls", "-la", "--", "/home/boxd/sub/"]
    assert client.machines.execs[-1]["cwd"] == "/"
    assert client.machines.execs[-1]["env"] is None

    client.machines.fs.files["/big"] = b"x" * (MAX_READ_BYTES + 1)
    refused = json.loads(await tool.boxd_inspect("read_file", path="/big"))
    assert refused["status"] == "error"
    assert "exceeds 64 MiB" in refused["message"]


@pytest.mark.parametrize(("stdout_mib", "stderr_mib"), [(65, 0), (0, 65), (40, 40)])
@pytest.mark.asyncio
async def test_boxd_refuses_combined_output_past_the_shared_limit(stdout_mib: int, stderr_mib: int) -> None:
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
    refused = json.loads(await _tool(client).boxd_run("shell", command="yes"))
    assert refused["status"] == "error"
    assert "command output exceeds 64 MiB" in refused["message"]
    assert chunks_read == 65
    assert stream.closed


@pytest.mark.asyncio
async def test_boxd_timeout_closes_a_silent_stream() -> None:
    """A silent stream exits its async context on timeout without leaving a script behind."""

    async def chunks() -> AsyncIterator[OutputChunk]:
        yield OutputChunk(b"partial\n", False)
        await asyncio.Future()

    stream = _ExecStream(chunks())
    client = _FakeBoxd(_FakeMachines(streams=[stream]))
    tool = _tool(client, timeout=1)
    result = json.loads(await asyncio.wait_for(tool.boxd_run("code", code="while True: pass"), timeout=3))
    assert result["status"] == "error"
    assert "timed out after 1s" in result["message"]
    assert stream.closed
    assert client.machines.fs.files == {}
    await tool.close()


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
@pytest.mark.asyncio
async def test_boxd_rejects_invalid_action_params_before_sdk_calls(
    monkeypatch: pytest.MonkeyPatch,
    function: str,
    kwargs: dict[str, str],
    message: str,
) -> None:
    """Action validation happens before SDK client construction, even for a configured machine."""
    monkeypatch.setattr("boxd.AsyncBoxd", lambda **_: pytest.fail("SDK called with invalid tool arguments"))
    result = json.loads(await getattr(_tool(None, machine_id="mine"), function)(**kwargs))
    assert result["status"] == "error"
    assert message in result["message"]


def test_boxd_rejects_unknown_sizes_and_languages() -> None:
    """Invalid size or language settings fail when the toolkit loads, not on the first call."""
    with pytest.raises(ValueError, match="Unsupported boxd size"):
        _tool(_FakeBoxd(), size="3x12")
    with pytest.raises(ValueError, match="Unsupported boxd language"):
        _tool(_FakeBoxd(), language="typescript")
    with pytest.raises(ValueError, match="timeout must be positive"):
        _tool(_FakeBoxd(), timeout=0)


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
@pytest.mark.asyncio
async def test_boxd_live_machine_round_trip() -> None:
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
    try:
        assert await tool.boxd_run("code", code="import platform; print(platform.system())") == "Linux\n"
        assert await tool.boxd_run("shell", command="echo $GREETING") == "hello from mindroom\n"
        assert (await tool.boxd_run("shell", command="echo out; echo err >&2; exit 7")).endswith("Exit code: 7")
        assert (await tool.boxd_files("create_file", path="e2e/note.txt", content="kept\n")).endswith(
            "/home/boxd/e2e/note.txt",
        )
        assert await tool.boxd_inspect("read_file", path="e2e/note.txt") == "kept\n"
        machine_id = tool._machine_id
    finally:
        await tool.close()
    next_reply = tool_cls(**settings)
    try:
        assert await next_reply.boxd_run("shell", command="cat e2e/note.txt") == "kept\n"
        assert next_reply._machine_id == machine_id
    finally:
        await next_reply.close()
