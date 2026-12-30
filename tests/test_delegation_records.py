"""Primary-owned delegation records and their workspace audit exports."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import io
import json
import os
import shutil
import stat
import threading
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig, AgentPrivateKnowledgeConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.delegation import records
from mindroom.delegation.records import (
    DelegationEvent,
    DelegationMetadata,
    DelegationRecordHandle,
    DelegationRecordLimitError,
    DelegationRecordLocator,
    DelegationRecordOwner,
)
from mindroom.delegation.state import SubagentPersona
from mindroom.private_storage import workspace_reservations
from mindroom.private_storage.private_instance_identity_store import (
    load_private_instance_identity,
    private_instance_identity_payload,
    private_instance_record_path,
    private_instances_for_agent,
)
from mindroom.redaction import REDACTED
from mindroom.runtime_resolution import resolve_agent_runtime, resolve_agent_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


async def _start(
    owner: DelegationRecordOwner,
    metadata: DelegationMetadata | None = None,
    *,
    delegation_id: str = "delegation-123",
) -> DelegationRecordHandle:
    return await owner.start(
        metadata or _metadata(),
        caller_execution_identity=_identity("caller"),
        child_execution_identity=_identity("child"),
        delegation_id=delegation_id,
    )


@pytest.mark.asyncio
async def test_interrupted_event_publication_preserves_committed_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed flush must leave committed events readable for continuation and finish."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    event_path = _record_dir(handle) / "events.jsonl"
    committed = event_path.read_bytes()
    flushes: list[int] = []

    def interrupted_flush(fd: int) -> None:
        flushes.append(fd)
        message = "Interrupted durable write"
        raise OSError(message)

    with monkeypatch.context() as fault:
        fault.setattr(os, "fsync", interrupted_flush)
        with pytest.raises(OSError, match="Interrupted durable write"):
            await owner.append_event(handle, DelegationEvent(kind="output", data={"content": "Résumé 🙂"}))
    # The failed append's rollback is flushed too, so a power loss cannot bring the event back.
    assert len(flushes) == 2
    assert (handle.state_dir / "events.jsonl").read_bytes() == committed
    assert event_path.read_bytes() == committed
    reopened = await owner.reopen(handle.locator)
    await owner.append_event(reopened, DelegationEvent(kind="output", data={"content": "Resumed"}))
    await owner.finish(reopened, status="completed", output="Done")
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    assert [event["sequence"] for event in events] == [1, 2, 3]
    assert [event["data"].get("content") for event in events[:2]] == [None, "Resumed"]
    assert _read_json(_record_dir(handle) / "run.json")["status"] == "completed"


@pytest.mark.asyncio
async def test_finish_settles_a_record_with_a_malformed_started_at(tmp_path: Path) -> None:
    """An invalid audit timestamp does not interfere with the committed delegation outcome."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    state_path = handle.state_dir / "state.json"
    state = _read_json(state_path)
    state["run"]["started_at"] = "not an ISO timestamp"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    await owner.finish(handle, status="completed")

    assert _read_json(_record_dir(handle) / "run.json")["status"] == "completed"
    assert _read_events(_record_dir(handle) / "events.jsonl")[-1]["kind"] == "delegation_finished"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "torn",
    [
        b'{"sequence": 5, "kind": "out',
        b'{"data": {}, "event_id": "torn", "kind": "output", "schema_version": 1, "sequence": 5, "status": null, '
        b'"timestamp": "t"}',
        b"\0" * 16 + b"\n",
        b'{"sequence": 9}\n',
    ],
    ids=["partial", "no-newline", "zeros", "out-of-order"],
)
async def test_events_logged_after_the_state_snapshot_survive_a_restart_and_a_torn_line_does_not(
    tmp_path: Path,
    torn: bytes,
) -> None:
    """The event log is the commit point, so events past the state snapshot count, dedupe, and number on."""
    runtime_paths = test_runtime_paths(tmp_path)
    owner = DelegationRecordOwner(_config(), runtime_paths)
    handle = await _start(owner)
    for index in range(3):
        await owner.append_event(
            handle,
            DelegationEvent(kind="output", data={"content": f"part {index}"}, event_id=f"part-{index}"),
        )
    # Plain events rewrite neither the snapshot nor run.json, so these three live only in the logs.
    assert _read_json(handle.state_dir / "state.json")["run"]["event_count"] == 1
    assert _read_json(_record_dir(handle) / "run.json")["event_count"] == 1
    with (handle.state_dir / "events.jsonl").open("ab") as log:
        log.write(torn)

    restarted = DelegationRecordOwner(_config(), runtime_paths)
    reopened = await restarted.reopen(DelegationRecordLocator.from_dict(handle.locator.to_dict()))
    assert await restarted.highest_event_index(reopened, "part-") == 2
    await restarted.append_event(reopened, DelegationEvent(kind="output", data={"content": "x"}, event_id="part-1"))
    await restarted.append_event(reopened, DelegationEvent(kind="output", data={"content": "after"}, event_id="after"))
    await restarted.finish(reopened, status="completed", output="Done")

    expected = ["delegation_started", "part-0", "part-1", "part-2", "after", "delegation_finished"]
    for path in (handle.state_dir / "events.jsonl", _record_dir(handle) / "events.jsonl"):
        events = _read_events(path)
        assert [(event["sequence"], event["event_id"]) for event in events] == list(enumerate(expected, start=1))
    assert _read_json(_record_dir(handle) / "run.json")["event_count"] == 6


@pytest.mark.asyncio
async def test_run_json_and_the_receipt_catch_up_every_32_events_and_256_kib(tmp_path: Path) -> None:
    """A long run's views and snapshot lag its event log by fewer than 32 events and about 256 KiB."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    for index in range(31):
        await owner.append_event(handle, DelegationEvent(kind="output", data={"content": f"part {index}"}))

    run = _read_json(_record_dir(handle) / "run.json")
    assert run["event_count"] == 32
    assert _read_json(_receipt_path(handle))["updated_at"] == run["updated_at"]
    assert _read_json(handle.state_dir / "state.json")["run"]["event_count"] == 32

    large = {f"field_{index}": "x" * 60_000 for index in range(5)}
    await owner.append_event(handle, DelegationEvent(kind="output", data=large))
    run = _read_json(_record_dir(handle) / "run.json")
    assert run["event_count"] == 33
    assert _read_json(_receipt_path(handle))["updated_at"] == run["updated_at"]
    assert _read_json(handle.state_dir / "state.json")["run"]["event_count"] == 33


@pytest.mark.asyncio
async def test_a_failed_state_snapshot_still_exports_the_committed_events_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An event the log committed keeps its oversized value, which only the export holds, when its snapshot fails."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    paused = DelegationEvent(kind="status", data={"result": "x" * 100_000}, status="paused", event_id="paused")

    def failed_snapshot(*_args: object, **_kwargs: object) -> None:
        message = "Interrupted snapshot"
        raise OSError(message)

    with monkeypatch.context() as fault:
        fault.setattr(records, "write_json_file_durable", failed_snapshot)
        with pytest.raises(OSError, match="Interrupted snapshot"):
            await owner.append_event(handle, paused)
    await owner.append_event(handle, paused)
    await owner.finish(handle, status="completed", output="Done")

    event = _read_events(_record_dir(handle) / "events.jsonl")[1]
    assert event["event_id"] == "paused"
    artifact = _record_dir(handle) / event["data"]["result"]["artifact_path"]
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == event["data"]["result"]["sha256"]


@pytest.mark.asyncio
async def test_a_replayed_event_repairs_an_event_export_a_crash_left_short(tmp_path: Path) -> None:
    """An event the log committed before a crash cut its export short reaches the workspace log on its replay."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    event_path = _record_dir(handle) / "events.jsonl"
    before = event_path.read_bytes()
    event = DelegationEvent(kind="tool_call", data={"tool_name": "lookup"}, event_id="call")
    await owner.append_event(handle, event)
    event_path.write_bytes(before)

    await owner.append_event(handle, event)

    assert event_path.read_bytes() == (handle.state_dir / "events.jsonl").read_bytes()
    assert [entry["event_id"] for entry in _read_events(event_path)] == ["delegation_started", "call"]


@pytest.mark.asyncio
async def test_acknowledging_an_event_the_log_already_holds_flushes_the_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A writer that crashed before its fsync may have left the line unsynced, so a replay that finds it flushes it."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    event = DelegationEvent(kind="output", data={"content": "once"}, event_id="once")
    await owner.append_event(handle, event)
    await owner.finish(handle, status="completed", output="Done")
    log_inode = (handle.state_dir / "events.jsonl").stat().st_ino
    flushed: list[int] = []
    fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        flushed.append(os.fstat(fd).st_ino)
        fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    await owner.append_event(handle, event)
    assert flushed == [log_inode]
    flushed.clear()
    await owner.finish(handle, status="completed", output="Done")
    assert log_inode in flushed


@pytest.mark.asyncio
async def test_a_record_whose_event_log_filled_up_can_still_finish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Events stop short of the log cap, so a long delegation's terminal event still fits and settles the record."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    event_path = _record_dir(handle) / "events.jsonl"
    monkeypatch.setattr(records, "_MAX_EVENT_LOG_BYTES", event_path.stat().st_size + (4 << 10))

    async def fill_the_log() -> None:
        for _ in range(8):
            await owner.append_event(handle, DelegationEvent(kind="output", data={"content": "z" * 1024}))

    with pytest.raises(DelegationRecordLimitError, match="size limit"):
        await fill_the_log()
    await owner.finish(handle, status="completed", output="D" * 2048)

    assert _read_json(_record_dir(handle) / "run.json")["status"] == "completed"
    assert _read_events(event_path)[-1]["kind"] == "delegation_finished"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["line", "log"])
async def test_event_append_refuses_what_would_exceed_a_record_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    """An event above the line cap, or one that would push the log over its cap, is refused before it is written."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    event_path = _record_dir(handle) / "events.jsonl"
    if limit == "line":
        # Each field stays below the artifact threshold, so together they exceed the line cap.
        data: dict[str, object] = {f"field_{index}": "x" * (60 << 10) for index in range(80)}
    else:
        monkeypatch.setattr(records, "_MAX_EVENT_LOG_BYTES", event_path.stat().st_size + 64)
        data = {"content": "y" * 128}
    committed = event_path.read_bytes()

    with pytest.raises(DelegationRecordLimitError, match="size limit"):
        await owner.append_event(handle, DelegationEvent(kind="output", data=data))

    assert event_path.read_bytes() == committed
    assert (handle.state_dir / "events.jsonl").read_bytes() == committed
    if limit == "line":
        await owner.finish(handle, status="completed", output="Done")


@pytest.mark.asyncio
async def test_a_record_that_reached_its_event_cap_can_still_finish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Events stop one short of the event cap, so the terminal event always fits."""
    monkeypatch.setattr(records, "_MAX_EVENTS", 4)
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    for index in range(2):
        await owner.append_event(handle, DelegationEvent(kind="output", data={"content": f"part {index}"}))

    with pytest.raises(DelegationRecordLimitError, match="size limit"):
        await owner.append_event(handle, DelegationEvent(kind="output", data={"content": "one too many"}))
    await owner.finish(handle, status="completed", output="Done")

    events = _read_events(_record_dir(handle) / "events.jsonl")
    assert [event["sequence"] for event in events] == [1, 2, 3, 4]
    assert _read_json(_record_dir(handle) / "run.json")["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("private_child", [False, True])
async def test_a_task_too_large_to_finish_is_refused_at_start(tmp_path: Path, *, private_child: bool) -> None:
    """A new run.json keeps room for what finish adds, so a record never starts that could not finish."""
    owner = DelegationRecordOwner(_config(private_child=private_child), test_runtime_paths(tmp_path))
    near_cap = (4 << 20) - (64 << 10)

    with pytest.raises(DelegationRecordLimitError):
        await _start(owner, _metadata(task="t" * near_cap))

    assert private_instances_for_agent(owner.runtime_paths.storage_root, "child", "user") == ()
    handle = await _start(owner, _metadata(task="t" * (near_cap - 4 * (64 << 10))))
    large_inline = "v" * ((64 << 10) - 16)
    await owner.finish(handle, status="failed", output=large_inline, error=large_inline, usage={"note": large_inline})
    run = _read_json(_record_dir(handle) / "run.json")
    assert run["status"] == "failed"
    assert run["output"] == large_inline


@pytest.mark.asyncio
async def test_event_append_never_writes_through_a_hard_link(tmp_path: Path) -> None:
    """An event log hard-linked to a primary file by an older worker is replaced instead of appended to."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    event_path = _record_dir(handle) / "events.jsonl"
    outside = tmp_path / "primary-owned.db"
    outside.write_bytes(event_path.read_bytes())
    event_path.unlink()
    os.link(outside, event_path)

    await owner.append_event(handle, DelegationEvent(kind="output", data={"content": "More"}))

    assert outside.read_bytes().count(b"\n") == 1
    assert event_path.stat().st_nlink == 1
    assert event_path.read_bytes() == (handle.state_dir / "events.jsonl").read_bytes()


@pytest.mark.asyncio
async def test_a_lock_worker_code_holds_in_the_record_directory_never_stalls_record_writes(tmp_path: Path) -> None:
    """Worker code shares the record directory, so the primary never waits on a lock taken there."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    failures: list[BaseException] = []

    def append() -> None:
        try:
            asyncio.run(owner.append_event(handle, DelegationEvent(kind="output", data={"content": "More"})))
        except BaseException as exc:
            failures.append(exc)

    with (_record_dir(handle) / ".record.lock").open("a") as planted_lock:
        fcntl.flock(planted_lock.fileno(), fcntl.LOCK_EX)
        writer = threading.Thread(target=append, daemon=True)
        writer.start()
        writer.join(timeout=5)
        stalled = writer.is_alive()
    writer.join(timeout=5)

    assert not stalled
    assert failures == []
    assert [event["sequence"] for event in _read_events(_record_dir(handle) / "events.jsonl")] == [1, 2]


@pytest.mark.asyncio
async def test_concurrent_appends_to_one_record_keep_one_gapless_sequence(tmp_path: Path) -> None:
    """Record writers still exclude each other without a lock file in the workspace."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)

    await asyncio.gather(
        *(
            owner.append_event(handle, DelegationEvent(kind="output", data={"content": f"part {index}"}))
            for index in range(8)
        ),
    )

    events = _read_events(_record_dir(handle) / "events.jsonl")
    assert [event["sequence"] for event in events] == list(range(1, 10))
    await owner.finish(handle, status="completed", output="Done")
    assert _read_json(_record_dir(handle) / "run.json")["event_count"] == 10
    assert not (_record_dir(handle) / ".record.lock").exists()


def _replace_with(path: Path, content: bytes) -> None:
    """Swap a different file in at the path, as an editor that writes a new file and renames it would."""
    replacement = path.with_name(f"{path.name}.edited")
    replacement.write_bytes(content)
    replacement.replace(path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "append",
        "rewrite",
        "truncate",
        "replace",
        "garbage",
        "delete",
        "delete_record",
        "edit_run",
        "delete_run",
        "edit_transcript",
    ],
)
async def test_an_edited_or_deleted_export_is_rewritten_from_the_primary_copy(tmp_path: Path, change: str) -> None:
    """Exports are only written, so any edit or deletion is replaced by the next write and the delegation settles."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    await owner.append_event(
        handle,
        DelegationEvent(kind="tool_call", data={"tool_name": "lookup"}, event_id="call"),
    )
    record_dir = _record_dir(handle)
    event_path = record_dir / "events.jsonl"
    planted = json.dumps({"sequence": 3, "kind": "output", "timestamp": "t", "data": {"content": "planted"}}) + "\n"
    if change == "append":
        with event_path.open("a", encoding="utf-8") as events:
            events.write(planted)
    elif change == "rewrite":
        event_path.write_text(planted, encoding="utf-8")
    elif change == "truncate":
        os.truncate(event_path, 0)
    elif change == "replace":
        _replace_with(event_path, planted.encode())
    elif change == "garbage":
        event_path.write_bytes(b"[" * 100_000 + b"\xff{\n")
    elif change == "delete":
        event_path.unlink()
    elif change == "delete_record":
        shutil.rmtree(record_dir)
    elif change == "edit_run":
        (record_dir / "run.json").write_text('{"status": "completed", "event_count": "many"}', encoding="utf-8")
    elif change == "delete_run":
        (record_dir / "run.json").unlink()
    else:
        (record_dir / "transcript.md").write_text("forged transcript\n", encoding="utf-8")

    await owner.append_event(handle, DelegationEvent(kind="output", data={"content": "Next"}, event_id="next"))

    primary_log = handle.state_dir / "events.jsonl"
    assert event_path.read_bytes() == primary_log.read_bytes()
    assert [event["event_id"] for event in _read_events(event_path)] == ["delegation_started", "call", "next"]

    await owner.finish(handle, status="completed", output="Done")

    assert event_path.read_bytes() == primary_log.read_bytes()
    assert [event["sequence"] for event in _read_events(event_path)] == [1, 2, 3, 4]
    run = _read_json(record_dir / "run.json")
    assert (run["status"], run["output"], run["event_count"]) == ("completed", "Done", 4)
    transcript = (record_dir / "transcript.md").read_text(encoding="utf-8")
    assert "forged" not in transcript
    assert "planted" not in transcript
    assert (
        transcript.index("delegation_started") < transcript.index("tool_call") < transcript.index("delegation_finished")
    )
    assert _read_json(_receipt_path(handle))["status"] == "completed"


@pytest.mark.asyncio
async def test_the_primary_never_reads_a_workspace_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every workspace file a record operation opens, it opens to write, whatever worker code left there."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    workspace = str(handle.child_workspace)
    reads: list[str] = []
    os_open = os.open
    io_open = io.open

    def spy_os_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        descriptor = os_open(path, flags, *args, **kwargs)
        if flags & os.O_ACCMODE == os.O_RDONLY and stat.S_ISREG(os.fstat(descriptor).st_mode):
            reads.append(str(path))
        return descriptor

    def spy_io_open(file: object, mode: str = "r", *args: object, **kwargs: object) -> object:
        if "r" in mode and "+" not in mode and str(file).startswith(workspace):
            reads.append(str(file))
        return io_open(file, mode, *args, **kwargs)

    # A large value adds an artifact, and the replays take the deduplication and repeated-finish paths.
    big = DelegationEvent(kind="output", data={"content": "x" * 100_000}, event_id="big")
    monkeypatch.setattr(os, "open", spy_os_open)
    monkeypatch.setattr(io, "open", spy_io_open)
    await owner.reopen(handle.locator)
    for _ in range(2):
        await owner.append_event(handle, big)
    for _ in range(2):
        await owner.finish(handle, status="completed", output="Done")
    monkeypatch.undo()

    assert reads == []
    assert [event["event_id"] for event in _read_events(_record_dir(handle) / "events.jsonl")] == [
        "delegation_started",
        "big",
        "delegation_finished",
    ]


@pytest.mark.asyncio
async def test_dedup_and_sequence_survive_a_restart_without_the_workspace_record(tmp_path: Path) -> None:
    """A restarted primary continues from its own copy, even after the child deleted every export."""
    runtime_paths = test_runtime_paths(tmp_path)
    owner = DelegationRecordOwner(_config(), runtime_paths)
    handle = await _start(owner, delegation_id="restarted")
    replayed = DelegationEvent(kind="tool_result", data={"result": "kept once"}, event_id="tool:call-1:result")
    await owner.append_event(handle, replayed)
    shutil.rmtree(_record_dir(handle))
    _receipt_path(handle).unlink()

    restarted = DelegationRecordOwner(_config(), runtime_paths)
    reopened = await restarted.reopen(DelegationRecordLocator.from_dict(handle.locator.to_dict()))
    await restarted.append_event(reopened, replayed)
    await restarted.append_event(reopened, DelegationEvent(kind="output", data={"content": "after restart"}))
    await restarted.finish(reopened, status="completed", output="Done")

    events = _read_events(_record_dir(reopened) / "events.jsonl")
    assert [(event["sequence"], event["kind"]) for event in events] == [
        (1, "delegation_started"),
        (2, "tool_result"),
        (3, "output"),
        (4, "delegation_finished"),
    ]
    assert _read_json(_record_dir(reopened) / "run.json")["event_count"] == 4
    assert _read_json(_receipt_path(reopened))["status"] == "completed"
    assert "after restart" in (_record_dir(reopened) / "transcript.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_record_started_before_primary_state_is_left_as_it_was(tmp_path: Path) -> None:
    """A record with only workspace files is left as it was by every operation; a record found nowhere stays missing."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="before-upgrade")
    await owner.append_event(handle, DelegationEvent(kind="output", data={"content": "Before"}, status="paused"))
    shutil.rmtree(handle.state_dir)
    exported = {path: path.read_bytes() for path in _record_dir(handle).rglob("*") if path.is_file()}
    receipt = _receipt_path(handle).read_bytes()

    reopened = await owner.reopen(handle.locator)
    await owner.append_event(
        reopened,
        DelegationEvent(kind="output", data={"content": "After"}, event_id="after"),
    )
    await owner.finish(reopened, status="completed", output="Done")

    assert await owner.highest_event_index(reopened, "stream-") == 0
    assert {path: path.read_bytes() for path in _record_dir(handle).rglob("*") if path.is_file()} == exported
    assert _receipt_path(handle).read_bytes() == receipt
    assert not handle.state_dir.exists()
    shutil.rmtree(_record_dir(handle))
    with pytest.raises(FileNotFoundError):
        await owner.reopen(handle.locator)


@pytest.mark.asyncio
async def test_a_log_planted_where_a_new_record_starts_is_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new record's exports come from its primary copy, so files planted where it will live are replaced."""
    monkeypatch.setattr(records, "_utc_timestamp", lambda: "2026-09-28T00:00:00Z")
    runtime_paths = test_runtime_paths(tmp_path)
    owner = DelegationRecordOwner(_config(), runtime_paths)
    record_dir = (
        runtime_paths.storage_root / "agents" / "child" / "workspace" / ".mindroom/delegations/2026-09-28/planted"
    )
    record_dir.mkdir(parents=True)
    planted = json.dumps({"sequence": 1, "kind": "output", "timestamp": "t", "data": {}}) + "\n"
    (record_dir / "events.jsonl").write_text(planted * 3, encoding="utf-8")
    (record_dir / "run.json").write_text('{"status": "completed"}', encoding="utf-8")

    handle = await _start(owner, delegation_id="planted")

    assert [event["kind"] for event in _read_events(record_dir / "events.jsonl")] == ["delegation_started"]
    assert (record_dir / "events.jsonl").read_bytes() == (handle.state_dir / "events.jsonl").read_bytes()
    assert _read_json(record_dir / "run.json")["status"] == "running"


def _config(*, private_child: bool = False) -> Config:
    child = AgentConfig(display_name="Child")
    if private_child:
        child.private = AgentPrivateConfig(per="user", root="child_data")
    return Config(
        agents={
            "caller": AgentConfig(display_name="Caller"),
            "child": child,
        },
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )


def _identity(agent_name: str, requester_id: str = "@alice:localhost") -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=requester_id,
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=f"session-{agent_name}",
    )


def _metadata(**overrides: object) -> DelegationMetadata:
    values = {
        "caller_agent_name": "caller",
        "child_agent_name": "child",
        "requester_id": "@alice:localhost",
        "parent_run_id": "parent-run",
        "parent_tool_call_id": "parent-call",
        "source_room_id": "!room:localhost",
        "source_thread_id": "$thread",
        "model_name": "test-model",
        "task": "Investigate the failure",
        "parent_delegation_id": None,
        "subagent_id": "subagent-123",
        "previous_delegation_id": None,
    }
    values.update(overrides)
    return DelegationMetadata(**values)


def _record_dir(handle: DelegationRecordHandle) -> Path:
    return handle.child_workspace / handle.scoped_path


def _receipt_path(handle: DelegationRecordHandle) -> Path:
    locator = handle.locator
    return (
        handle.caller_workspace
        / ".mindroom/delegation_receipts"
        / locator.started_date
        / f"{locator.delegation_id}.json"
    )


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _read_events(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "separator",
    ["\u0085", "\u2028", "\u2029"],
    ids=["next-line", "line-separator", "paragraph-separator"],
)
async def test_unicode_separators_preserve_delegation_event_boundaries(tmp_path: Path, separator: str) -> None:
    """Unicode separators inside JSON strings must not split durable events."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    content = f"First{separator}second"
    await owner.append_event(handle, DelegationEvent(kind="tool_result", data={"result": content}))
    event_path = _record_dir(handle) / "events.jsonl"
    committed = event_path.read_bytes()
    assert separator.encode("utf-8") in committed

    reopened = await owner.reopen(handle.locator)
    await owner.finish(reopened, status="completed", output=content)

    assert event_path.read_bytes().startswith(committed)
    events = _read_events(event_path)
    assert [event["sequence"] for event in events] == [1, 2, 3]
    assert events[1]["data"]["result"] == content
    assert events[2]["data"]["output"] == content
    run = _read_json(_record_dir(handle) / "run.json")
    assert run["status"] == "completed"
    assert run["output"] == content
    assert content in (_record_dir(handle) / "transcript.md").read_text(encoding="utf-8")
    assert "## System prompt" not in (_record_dir(handle) / "transcript.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_start_writes_initial_record_and_restart_safe_parent_receipt(tmp_path: Path) -> None:
    """Removing any initial export or persisted locator identity must fail this test."""
    runtime_paths = test_runtime_paths(tmp_path)
    owner = DelegationRecordOwner(_config(), runtime_paths)

    handle = await _start(owner)

    expected_scoped_path = ".mindroom/delegations"
    assert handle.locator.delegation_id == "delegation-123"
    assert handle.scoped_path.startswith(f"{expected_scoped_path}/")
    assert _record_dir(handle) == (runtime_paths.storage_root / "agents" / "child" / "workspace" / handle.scoped_path)
    # The working state lives in primary-only storage, and the workspace log is an exact export of it.
    assert handle.state_dir == (
        runtime_paths.storage_root
        / "tracking"
        / "agents"
        / "child"
        / "delegations"
        / handle.scoped_path.split("/", 2)[2]
    )
    assert (_record_dir(handle) / "events.jsonl").read_bytes() == (handle.state_dir / "events.jsonl").read_bytes()
    run = _read_json(_record_dir(handle) / "run.json")
    assert run == {
        "schema_version": 1,
        "delegation_id": "delegation-123",
        "caller_agent_name": "caller",
        "child_agent_name": "child",
        "requester_id": "@alice:localhost",
        "parent_run_id": "parent-run",
        "parent_tool_call_id": "parent-call",
        "parent_delegation_id": None,
        "subagent_id": "subagent-123",
        "previous_delegation_id": None,
        "source_room_id": "!room:localhost",
        "source_thread_id": "$thread",
        "model_name": "test-model",
        "task": "Investigate the failure",
        "persona": None,
        "status": "running",
        "started_at": run["started_at"],
        "updated_at": run["updated_at"],
        "finished_at": None,
        "output": None,
        "error": None,
        "usage": None,
        "event_count": 1,
        "record_reference": f"{handle.locator.child_agent_name}:{handle.scoped_path}",
    }
    assert isinstance(run["started_at"], str)
    assert str(run["started_at"]).endswith("Z")
    events = _read_events(_record_dir(handle) / "events.jsonl")
    assert [(event["sequence"], event["kind"]) for event in events] == [(1, "delegation_started")]
    # Rendering reads the whole log, so the transcript waits for the terminal event.
    assert not (_record_dir(handle) / "transcript.md").exists()

    receipt = _read_json(_receipt_path(handle))
    assert receipt["delegation_id"] == "delegation-123"
    expected_reference = f"{handle.locator.child_agent_name}:{handle.scoped_path}"
    assert receipt["record_reference"] == expected_reference
    assert receipt["status"] == "running"
    assert "delegation-123" in handle.to_receipt()
    assert expected_reference in handle.to_receipt()

    serialized = handle.locator.to_dict()
    reopened = await owner.reopen(DelegationRecordLocator.from_dict(serialized))

    assert _record_dir(reopened) == _record_dir(handle)
    assert _receipt_path(reopened) == _receipt_path(handle)


@pytest.mark.asyncio
async def test_append_event_preserves_order_and_actual_tool_payloads(tmp_path: Path) -> None:
    """Replacing full tool payloads with previews or reordering events must fail this test."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="ordered-events")

    await owner.append_event(
        handle,
        DelegationEvent(
            kind="tool_call",
            data={
                "tool_call_id": "call-1",
                "tool_name": "lookup",
                "arguments": {"query": "full search terms", "limit": 25},
            },
        ),
    )
    await owner.append_event(
        handle,
        DelegationEvent(
            kind="tool_result",
            data={
                "tool_call_id": "call-1",
                "result": {"items": [{"name": "first"}, {"name": "second"}]},
            },
        ),
    )

    events = _read_events(_record_dir(handle) / "events.jsonl")
    assert [event["sequence"] for event in events] == [1, 2, 3]
    assert events[1]["data"] == {
        "tool_call_id": "call-1",
        "tool_name": "lookup",
        "arguments": {"query": "full search terms", "limit": 25},
    }
    assert events[2]["data"] == {
        "tool_call_id": "call-1",
        "result": {"items": [{"name": "first"}, {"name": "second"}]},
    }
    await owner.finish(handle, status="completed", output="Done")
    assert _read_json(_record_dir(handle) / "run.json")["event_count"] == 4
    transcript = (_record_dir(handle) / "transcript.md").read_text(encoding="utf-8")
    assert "Investigate the failure" in transcript
    assert transcript.index("tool_call") < transcript.index("tool_result") < transcript.index("delegation_finished")


@pytest.mark.asyncio
async def test_append_event_updates_paused_status_and_reopened_receipt(tmp_path: Path) -> None:
    """Losing an approval pause or its caller-visible state after reopen must fail this test."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="pause-resume")
    reopened = await owner.reopen(DelegationRecordLocator.from_dict(handle.locator.to_dict()))

    await owner.append_event(
        reopened,
        DelegationEvent(
            kind="approval_requested",
            data={"tool_call_id": "pending-1", "tool_name": "shell", "arguments": {"command": "pwd"}},
            status="paused",
        ),
    )

    assert _read_json(_record_dir(handle) / "run.json")["status"] == "paused"
    assert _read_json(_receipt_path(handle))["status"] == "paused"


@pytest.mark.asyncio
async def test_append_event_deduplicates_stable_event_id_after_reopen(tmp_path: Path) -> None:
    """Replaying an observed stream event after restart must not duplicate its audit entry."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="event-replay")
    event = DelegationEvent(
        kind="tool_result",
        data={"tool_call_id": "call-1", "result": "kept once"},
        event_id="tool:call-1:result",
    )

    await owner.append_event(handle, event)
    reopened = await owner.reopen(DelegationRecordLocator.from_dict(handle.locator.to_dict()))
    await owner.append_event(reopened, event)

    events = _read_events(_record_dir(handle) / "events.jsonl")
    assert [entry["event_id"] for entry in events] == [
        "delegation_started",
        "tool:call-1:result",
    ]
    await owner.finish(reopened, status="completed", output="Done")
    assert _read_json(_record_dir(handle) / "run.json")["event_count"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh_event", [False, True])
async def test_event_append_repairs_views_after_interrupted_write(tmp_path: Path, fresh_event: bool) -> None:
    """A replayed or fresh status change must repair views left stale by interruption."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="event-repair")
    run_path = _record_dir(handle) / "run.json"
    stale_run = run_path.read_bytes()
    stale_receipt = _receipt_path(handle).read_bytes()
    event = DelegationEvent(
        kind="approval_requested",
        data={"tool_call_id": "pending", "arguments": {"command": "pwd"}},
        status="paused",
        event_id="approval:pending",
    )
    await owner.append_event(handle, event)
    run_path.write_bytes(stale_run)
    _receipt_path(handle).write_bytes(stale_receipt)

    if fresh_event:
        event = DelegationEvent(kind="status", data={"status": "paused"}, status="paused", event_id="fresh-status")
    await owner.append_event(handle, event)

    assert _read_json(run_path)["event_count"] == 2 + fresh_event
    assert _read_json(run_path)["status"] == "paused"
    assert _read_json(_receipt_path(handle))["status"] == "paused"
    assert not (_record_dir(handle) / "transcript.md").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_fresh_event", [False, True])
async def test_repeated_finish_repairs_stale_terminal_views(tmp_path: Path, reject_fresh_event: bool) -> None:
    """Replaying finish must rebuild stale run, transcript, and receipt without a duplicate event."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="finish-repair")
    run_path = _record_dir(handle) / "run.json"
    transcript_path = _record_dir(handle) / "transcript.md"
    stale_run = run_path.read_bytes()
    stale_receipt = _receipt_path(handle).read_bytes()
    await owner.finish(handle, status="completed", output="durable result", usage={"output_tokens": 4})
    run_path.write_bytes(stale_run)
    transcript_path.write_text("stale\n", encoding="utf-8")
    _receipt_path(handle).write_bytes(stale_receipt)

    if reject_fresh_event:
        with pytest.raises(ValueError, match="already terminal"):
            await owner.append_event(
                handle,
                DelegationEvent(kind="output", data={"content": "late output"}, event_id="late-output"),
            )
    await owner.finish(handle, status="completed", output="durable result", usage={"output_tokens": 4})

    run = _read_json(run_path)
    assert run["status"] == "completed"
    assert run["output"] == "durable result"
    assert run["usage"] == {"output_tokens": 4}
    assert _read_json(_receipt_path(handle))["status"] == "completed"
    assert "Status: completed" in transcript_path.read_text(encoding="utf-8")
    assert [event["kind"] for event in _read_events(_record_dir(handle) / "events.jsonl")].count(
        "delegation_finished",
    ) == 1


@pytest.mark.asyncio
async def test_a_settled_record_keeps_its_first_terminal_outcome(tmp_path: Path) -> None:
    """A later finish with another terminal status, such as a stale cancellation, keeps the first outcome."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner)
    await owner.finish(handle, status="failed", error="Child failed")

    await owner.finish(handle, status="cancelled", error="Delegation cancelled.")

    run = _read_json(_record_dir(handle) / "run.json")
    assert (run["status"], run["error"]) == ("failed", "Child failed")
    assert _read_json(_receipt_path(handle))["status"] == "failed"
    assert [event["kind"] for event in _read_events(handle.state_dir / "events.jsonl")] == [
        "delegation_started",
        "delegation_finished",
    ]


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "denied"])
@pytest.mark.asyncio
async def test_finish_persists_each_terminal_outcome(status: str, tmp_path: Path) -> None:
    """Dropping or conflating any terminal outcome must fail this test."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id=f"terminal-{status}")
    output = "Final delegated answer" if status == "completed" else None
    error = None if status == "completed" else f"Delegation {status}"

    await owner.finish(
        handle,
        status=status,
        output=output,
        error=error,
        usage={"input_tokens": 11, "output_tokens": 7},
    )

    run = _read_json(_record_dir(handle) / "run.json")
    assert run["status"] == status
    assert run["output"] == output
    assert run["error"] == error
    assert run["usage"] == {"input_tokens": 11, "output_tokens": 7}
    assert isinstance(run["finished_at"], str)
    assert _read_json(_receipt_path(handle))["status"] == status
    assert _read_events(_record_dir(handle) / "events.jsonl")[-1]["kind"] == "delegation_finished"
    assert f"Status: {status}" in (_record_dir(handle) / "transcript.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_all_record_surfaces_redact_credentials(tmp_path: Path) -> None:
    """Writing a secret from metadata, arguments, results, or errors must fail this test."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, _metadata(task="Use api_key=sk-example-task-secret"), delegation_id="redacted")
    await owner.append_event(
        handle,
        DelegationEvent(
            kind="tool_result",
            data={
                "arguments": {"api_key": "sk-example-argument-secret"},
                "result": "Authorization: Bearer example-result-secret",
            },
        ),
    )
    await owner.finish(
        handle,
        status="failed",
        error="password=example-error-secret",
    )

    stored = [*_record_dir(handle).rglob("*"), *handle.state_dir.rglob("*"), _receipt_path(handle)]
    exported = "\n".join(path.read_text(encoding="utf-8") for path in stored if path.is_file())
    for secret in (
        "sk-example-task-secret",
        "sk-example-argument-secret",
        "example-result-secret",
        "example-error-secret",
    ):
        assert secret not in exported
    assert REDACTED in exported


@pytest.mark.asyncio
async def test_oversized_tool_output_is_preserved_as_redacted_artifact(tmp_path: Path) -> None:
    """Discarding or silently truncating a large tool result must fail this test."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="large-output")
    large_output = "large-result-" + ("é" * 100_000)

    await owner.append_event(
        handle,
        DelegationEvent(
            kind="tool_result",
            data={"tool_call_id": "large-call", "result": large_output},
        ),
    )

    event = _read_events(_record_dir(handle) / "events.jsonl")[-1]
    data = event["data"]
    assert isinstance(data, dict)
    artifact_reference = data["result"]
    assert isinstance(artifact_reference, dict)
    assert artifact_reference["oversized"] is True
    assert artifact_reference["redacted"] is True
    artifact_path = _record_dir(handle) / str(artifact_reference["artifact_path"])
    assert artifact_path.is_file()
    artifact_bytes = artifact_path.read_bytes()
    assert json.loads(artifact_bytes) == large_output
    assert artifact_reference["byte_count"] == len(artifact_bytes)
    assert artifact_reference["sha256"] == hashlib.sha256(artifact_bytes).hexdigest()


@pytest.mark.asyncio
async def test_oversized_dict_artifact_hashes_exact_written_bytes(tmp_path: Path) -> None:
    """Artifact metadata must hash the serialized bytes on disk for mappings too."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id="large-mapping")
    large_output = {"z-last": "z" * 40_000, "a-first": "a" * 40_000}

    await owner.append_event(
        handle,
        DelegationEvent(kind="tool_result", data={"result": large_output}),
    )

    reference = _read_events(_record_dir(handle) / "events.jsonl")[-1]["data"]["result"]
    artifact_bytes = (_record_dir(handle) / reference["artifact_path"]).read_bytes()
    assert reference["byte_count"] == len(artifact_bytes)
    assert reference["sha256"] == hashlib.sha256(artifact_bytes).hexdigest()


@pytest.mark.asyncio
async def test_private_child_record_uses_requester_scope_and_caller_receipt(tmp_path: Path) -> None:
    """Routing a private child's record into shared state or another requester must fail this test."""
    runtime_paths = test_runtime_paths(tmp_path)
    owner = DelegationRecordOwner(_config(private_child=True), runtime_paths)
    handle = await _start(owner, delegation_id="private-child")

    assert _record_dir(handle).is_relative_to(runtime_paths.storage_root / "private_instances")
    assert handle.state_dir.is_relative_to(runtime_paths.storage_root / "tracking" / "private_instances")
    assert _receipt_path(handle).is_relative_to(
        runtime_paths.storage_root / "agents" / "caller" / "workspace",
    )
    assert not (runtime_paths.storage_root / "agents" / "child" / "workspace" / ".mindroom" / "delegations").exists()

    wrong_scope = handle.locator.to_dict()
    wrong_identity = dict(wrong_scope["child_execution_identity"])
    wrong_identity["requester_id"] = "@bob:localhost"
    wrong_scope["child_execution_identity"] = wrong_identity
    with pytest.raises(FileNotFoundError):
        await owner.reopen(DelegationRecordLocator.from_dict(wrong_scope))


@pytest.fixture
def private_child_with_template(tmp_path: Path) -> tuple[DelegationRecordOwner, Path]:
    """Configure a private template whose directory the test can supply before or after first use."""
    template = tmp_path / "template"
    config = _config(private_child=True)
    private = config.agents["child"].private
    assert private is not None
    private.template_dir = str(template)
    private.knowledge = AgentPrivateKnowledgeConfig(path="docs")
    return DelegationRecordOwner(config, test_runtime_paths(tmp_path)), template


@pytest.fixture
def recordless_child(
    private_child_with_template: tuple[DelegationRecordOwner, Path],
) -> tuple[DelegationRecordOwner, Path]:
    """A retained requester scope holds real old data but has no primary owner record or child workspace."""
    owner, template = private_child_with_template
    _install_child_template(template)
    base = owner.runtime_paths.storage_root
    child = resolve_agent_storage("child", owner.config, owner.runtime_paths, execution_identity=_identity("child"))
    scope = base / child.scope_path.parent
    sibling = scope / "sibling"
    sibling.mkdir(parents=True)
    (sibling / "older-data.txt").write_text("Retained", encoding="utf-8")
    assert not child.workspace(owner.config, owner.runtime_paths).root.exists()
    return owner, scope


@pytest.mark.asyncio
async def test_recordless_private_child_exports_without_becoming_owned(
    recordless_child: tuple[DelegationRecordOwner, Path],
) -> None:
    """Audit, artifacts and reopened finish still work without a workspace setup or owner record."""
    owner, scope = recordless_child
    base = owner.runtime_paths.storage_root
    handle = await _start(owner, delegation_id="recordless")
    exported = _record_dir(handle)
    assert handle.child_workspace.stat().st_mode & 0o777 == 0o700
    assert _read_events(exported / "events.jsonl")[0]["kind"] == "delegation_started"
    assert _read_json(_receipt_path(handle))["delegation_id"] == "recordless"

    output = "é" * 100_000
    await owner.append_event(handle, DelegationEvent(kind="tool_result", data={"result": output}))
    artifact = _read_events(exported / "events.jsonl")[-1]["data"]["result"]
    assert artifact["oversized"] is True
    assert json.loads((exported / artifact["artifact_path"]).read_bytes()) == output

    recovered = DelegationRecordOwner(owner.config, owner.runtime_paths)
    await recovered.finish(await recovered.reopen(handle.locator), status="completed", output="done")
    assert _read_json(exported / "run.json")["status"] == "completed"
    assert (exported / "transcript.md").is_file()
    assert (exported / "events.jsonl").read_bytes() == (handle.state_dir / "events.jsonl").read_bytes()
    assert not (handle.child_workspace / "docs").exists()
    assert not (handle.child_workspace / "knowledge").exists()
    assert not workspace_reservations.workspace_needs_setup(base, handle.child_workspace)
    assert load_private_instance_identity(base, scope) is None
    assert [instance.requester_id for instance in private_instances_for_agent(base, "child", "user")] == [None]


@pytest.mark.parametrize("bad_record", ["invalid", "conflicting"])
@pytest.mark.asyncio
async def test_cold_recovered_export_rejects_bad_owner_records(
    recordless_child: tuple[DelegationRecordOwner, Path],
    bad_record: str,
) -> None:
    """Recovery does not treat a bad primary owner record as an authorized unrecorded scope."""
    owner, scope = recordless_child
    handle = await _start(owner, delegation_id="owner-changed")
    path = private_instance_record_path(owner.runtime_paths.storage_root, scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        "null"
        if bad_record == "invalid"
        else json.dumps(
            private_instance_identity_payload("v1:default:user:~@bob:localhost", "@bob:localhost"),
        )
    )
    path.write_text(payload, encoding="utf-8")
    config = owner.config.model_copy(deep=True)
    private = config.agents["child"].private
    assert private is not None
    private.root = "changed/root"

    recovered = DelegationRecordOwner(config, owner.runtime_paths)
    resumed = await recovered.reopen(handle.locator)
    await recovered.finish(resumed, status="completed", output="must stay in tracking")
    assert _read_events(handle.state_dir / "events.jsonl")[-1]["kind"] == "delegation_finished"
    assert _read_json(_receipt_path(handle))["status"] == "completed"
    assert not resumed.child_workspace.exists()
    assert path.read_text(encoding="utf-8") == payload


def _install_child_template(template: Path) -> None:
    (template / "docs").mkdir(parents=True)
    (template / "docs" / "starter.md").write_text("Starter", encoding="utf-8")


def _setup_child_workspace(owner: DelegationRecordOwner) -> None:
    resolve_agent_runtime(
        "child",
        owner.config,
        owner.runtime_paths,
        execution_identity=_identity("child"),
        create=True,
    )


@pytest.mark.parametrize("late_template", [False, True], ids=["ready", "retry-after-failure"])
@pytest.mark.asyncio
async def test_a_private_child_record_registers_the_child_instance_owner(
    private_child_with_template: tuple[DelegationRecordOwner, Path],
    *,
    late_template: bool,
) -> None:
    """Export publishes the child, but only ordinary setup may seed its template and link knowledge."""
    owner, template = private_child_with_template
    if not late_template:
        _install_child_template(template)
    handle = await _start(owner, delegation_id="first-child-data")

    first_audit = (handle.state_dir / "events.jsonl").read_bytes()
    assert json.loads(first_audit)["kind"] == "delegation_started"
    assert (_record_dir(handle) / "events.jsonl").read_bytes() == first_audit
    instances = private_instances_for_agent(owner.runtime_paths.storage_root, "child", "user")
    assert [instance.requester_id for instance in instances] == ["@alice:localhost"]
    workspace = handle.child_workspace
    assert not (workspace / "docs").exists()
    assert not (workspace / "knowledge").exists()
    assert workspace_reservations.workspace_needs_setup(owner.runtime_paths.storage_root, workspace)

    if late_template:
        with pytest.raises((OSError, ValueError), match="template"):
            _setup_child_workspace(owner)
        assert workspace_reservations.workspace_needs_setup(owner.runtime_paths.storage_root, workspace)
        _install_child_template(template)
    _setup_child_workspace(owner)
    assert (workspace / "docs" / "starter.md").read_text(encoding="utf-8") == "Starter"
    [knowledge] = (workspace / "knowledge").iterdir()
    assert knowledge.is_symlink()
    assert knowledge.resolve() == workspace / "docs"
    assert not workspace_reservations.workspace_needs_setup(owner.runtime_paths.storage_root, workspace)
    assert (_record_dir(handle) / "events.jsonl").read_bytes() == first_audit


@pytest.mark.parametrize("recovery", ["append", "finish", "changed-root"])
@pytest.mark.asyncio
async def test_recovered_export_publishes_the_child_without_completing_setup(
    private_child_with_template: tuple[DelegationRecordOwner, Path],
    monkeypatch: pytest.MonkeyPatch,
    recovery: str,
) -> None:
    """An actual export, not a committed audit or a lookup, publishes the owner-backed instance."""
    owner, _template = private_child_with_template
    base = owner.runtime_paths.storage_root

    def fail_export(*_args: object) -> None:
        msg = "Cannot start workspace export"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(records, "_record_directory", fail_export)
        handle = await _start(owner, delegation_id="tracking-only")
    assert _read_events(handle.state_dir / "events.jsonl")[0]["kind"] == "delegation_started"
    assert _read_json(_receipt_path(handle))["delegation_id"] == "tracking-only"
    assert not _record_dir(handle).exists()
    assert private_instances_for_agent(base, "child", "user") == ()

    config = owner.config.model_copy(deep=True)
    if recovery == "changed-root":
        private = config.agents["child"].private
        assert private is not None
        private.root = "changed/root"
    recovered = DelegationRecordOwner(config, owner.runtime_paths)
    resumed = await recovered.reopen(handle.locator)
    assert (resumed.child_workspace != handle.child_workspace) == (recovery == "changed-root")
    assert not _record_dir(resumed).exists()
    assert private_instances_for_agent(base, "child", "user") == ()
    if recovery == "append":
        await recovered.append_event(resumed, DelegationEvent(kind="output", data={"content": "recovered"}))
    else:
        await recovered.finish(resumed, status="completed", output="recovered")
    assert (_record_dir(resumed) / "events.jsonl").read_bytes() == (handle.state_dir / "events.jsonl").read_bytes()
    assert [instance.requester_id for instance in private_instances_for_agent(base, "child", "user")] == [
        "@alice:localhost",
    ]
    assert workspace_reservations.workspace_needs_setup(base, resumed.child_workspace)
    assert workspace_reservations.workspace_needs_setup(base, handle.child_workspace)


@pytest.mark.asyncio
async def test_a_cold_private_delegation_cannot_export_without_persisting_its_reservation(
    private_child_with_template: tuple[DelegationRecordOwner, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed reservation leaves no creator able to publish a falsely initialized workspace."""
    owner, _template = private_child_with_template
    base = owner.runtime_paths.storage_root

    def fail_reservation(*_args: object) -> None:
        msg = "Cannot persist workspace reservation"
        raise OSError(msg)

    monkeypatch.setattr(workspace_reservations, "_write_reservation", fail_reservation)
    with pytest.raises(OSError, match="Cannot persist workspace reservation"):
        await _start(owner, delegation_id="unreserved")

    assert not (base / "private_instances").exists()
    assert not list((base / "tracking").rglob("events.jsonl"))
    assert private_instances_for_agent(base, "child", "user") == ()


def test_locator_rejects_malformed_present_execution_identity() -> None:
    """A malformed retained identity must never fall back to shared scope."""
    locator = {
        "delegation_id": "strict-identity",
        "started_date": "2026-09-14",
        "caller_agent_name": "caller",
        "child_agent_name": "child",
        "caller_execution_identity": None,
        "child_execution_identity": {"channel": "invalid", "agent_name": "child"},
    }

    with pytest.raises(TypeError, match="channel"):
        DelegationRecordLocator.from_dict(locator)


@pytest.mark.parametrize("leaf_name", ["run.json", "events.jsonl", "transcript.md", "receipt"])
@pytest.mark.asyncio
async def test_record_exports_never_follow_a_symlinked_leaf(leaf_name: str, tmp_path: Path) -> None:
    """An export replaced by a link is replaced in turn, never read or written through."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id=f"symlink-{leaf_name.replace('.', 'dot')}")
    target = _receipt_path(handle) if leaf_name == "receipt" else _record_dir(handle) / leaf_name
    target.unlink(missing_ok=leaf_name == "transcript.md")
    outside = tmp_path / f"outside-{leaf_name.replace('.', 'dot')}"
    outside.write_text('{"victim": "victim-only note"}\n', encoding="utf-8")
    target.symlink_to(outside)

    # run.json, the receipt, and the transcript are rewritten when the record settles.
    if leaf_name != "events.jsonl":
        await owner.finish(handle, status="completed", output="written")
    else:
        await owner.append_event(
            handle,
            DelegationEvent(kind="output", event_id=f"symlink:{leaf_name}", data={"content": "written"}),
        )

    assert not target.is_symlink()
    if leaf_name in {"run.json", "receipt"}:
        assert _read_json(target)["delegation_id"] == handle.locator.delegation_id
    else:
        assert "written" in target.read_text(encoding="utf-8")
    assert outside.read_text(encoding="utf-8") == '{"victim": "victim-only note"}\n'
    record_bytes = b"".join(path.read_bytes() for path in _record_dir(handle).rglob("*") if path.is_file())
    assert b"victim-only note" not in record_bytes


@pytest.mark.parametrize("swapped", ["record_dir", "delegations_root", "events_fifo"])
@pytest.mark.asyncio
async def test_record_mutation_refuses_swapped_record_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    swapped: str,
) -> None:
    """A record directory or ancestor swapped for a link is never written through, and a FIFO log is replaced."""
    runtime_paths = test_runtime_paths(tmp_path)
    owner = DelegationRecordOwner(_config(), runtime_paths)
    handle = await _start(owner, delegation_id=f"swap-{swapped.replace('_', '-')}")
    victim = tmp_path / "victim-workspace" / "record"
    victim.mkdir(parents=True)
    (victim / "events.jsonl").write_text('{"victim": "victim-only note"}\n', encoding="utf-8")
    victim_tree = victim.parent
    before = {path: path.read_bytes() if path.is_file() else None for path in victim_tree.rglob("*")}
    validated_handle = DelegationRecordOwner._validated_handle

    def swap_after_validation(self: object, record_handle: object) -> object:
        # Worker code races the primary between path validation and the record I/O.
        validated = validated_handle(self, record_handle)
        if swapped == "record_dir":
            _record_dir(handle).rename(_record_dir(handle).with_name("moved"))
            _record_dir(handle).symlink_to(victim, target_is_directory=True)
        elif swapped == "delegations_root":
            delegations = _record_dir(handle).parents[1]
            delegations.rename(delegations.with_name("moved"))
            delegations.symlink_to(victim.parent, target_is_directory=True)
        else:
            (_record_dir(handle) / "events.jsonl").unlink()
            os.mkfifo(_record_dir(handle) / "events.jsonl")
        return validated

    monkeypatch.setattr(DelegationRecordOwner, "_validated_handle", swap_after_validation)
    await owner.append_event(handle, DelegationEvent(kind="output", data={"content": "after"}))

    if swapped == "events_fifo":
        assert (_record_dir(handle) / "events.jsonl").read_bytes() == (handle.state_dir / "events.jsonl").read_bytes()
    assert _read_events(handle.state_dir / "events.jsonl")[-1]["data"] == {"content": "after"}
    assert {path: path.read_bytes() if path.is_file() else None for path in victim_tree.rglob("*")} == before


@pytest.mark.parametrize("planted", ["run.json", "events.jsonl", "transcript.md", "receipt", "record_dir", "artifacts"])
@pytest.mark.asyncio
async def test_an_export_worker_code_made_unwritable_never_fails_the_record(planted: str, tmp_path: Path) -> None:
    """A directory or link planted where an export goes skips that export, and events and finish still commit."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    handle = await _start(owner, delegation_id=f"planted-{planted.replace('.', '-').replace('_', '-')}")
    record_dir = _record_dir(handle)
    outside = tmp_path / "outside"
    outside.mkdir()
    if planted == "record_dir":
        shutil.rmtree(record_dir)
        record_dir.symlink_to(outside, target_is_directory=True)
    elif planted == "artifacts":
        (record_dir / "artifacts").symlink_to(outside, target_is_directory=True)
    else:
        target = _receipt_path(handle) if planted == "receipt" else record_dir / planted
        target.unlink(missing_ok=True)
        target.mkdir()
    decision = DelegationEvent(
        kind="approval_decision",
        data={"tool_call_id": "gated", "approved": True, "reason": "x" * 100_000},
        status="running",
        event_id="decision",
    )

    await owner.append_event(handle, decision)
    await owner.append_event(handle, decision)
    await owner.finish(handle, status="completed", output="Done")

    events = _read_events(handle.state_dir / "events.jsonl")
    assert [event["kind"] for event in events] == ["delegation_started", "approval_decision", "delegation_finished"]
    assert _read_json(handle.state_dir / "state.json")["run"]["status"] == "completed"
    assert list(outside.iterdir()) == []
    if planted != "receipt":
        assert _read_json(_receipt_path(handle))["status"] == "completed"


@pytest.mark.asyncio
async def test_self_delegation_creates_one_transcript_and_minimal_receipt(tmp_path: Path) -> None:
    """Creating a second transcript for a self-call must fail this test."""
    config = Config(
        agents={"caller": AgentConfig(display_name="Caller")},
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )
    runtime_paths = test_runtime_paths(tmp_path)
    owner = DelegationRecordOwner(config, runtime_paths)
    identity = _identity("caller")
    handle = await owner.start(
        _metadata(child_agent_name="caller"),
        caller_execution_identity=identity,
        child_execution_identity=identity,
        delegation_id="self-call",
    )
    await owner.finish(handle, status="completed", output="Done")

    workspace = runtime_paths.storage_root / "agents" / "caller" / "workspace"
    assert list(workspace.rglob("transcript.md")) == [_record_dir(handle) / "transcript.md"]
    receipt = _read_json(_receipt_path(handle))
    assert set(receipt) == {
        "schema_version",
        "delegation_id",
        "caller_agent_name",
        "child_agent_name",
        "subagent_id",
        "status",
        "record_reference",
        "started_at",
        "updated_at",
        "finished_at",
    }
    assert receipt["subagent_id"] == "subagent-123"


@pytest.mark.asyncio
async def test_run_json_records_persona_digest_and_transcript_shows_redacted_prompt(tmp_path: Path) -> None:
    """An authored child's record names its persona, its prompt digest, and the prompt with secrets redacted."""
    owner = DelegationRecordOwner(_config(), test_runtime_paths(tmp_path))
    secret = "sk-" + "proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
    prompt = f"You are a critic. Use key {secret} only for lookups."
    persona = SubagentPersona(source_kind="profile", source_name="critic", system_prompt=prompt, tools=("file",))

    handle = await _start(owner, _metadata(persona=persona), delegation_id="delegation-persona")
    await owner.finish(handle, status="completed", output="Done")

    run = _read_json(_record_dir(handle) / "run.json")
    assert run["persona"]["source_kind"] == "profile"
    assert run["persona"]["source_name"] == "critic"
    assert run["persona"]["tools"] == ["file"]
    assert run["persona"]["system_prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    transcript = (_record_dir(handle) / "transcript.md").read_text(encoding="utf-8")
    assert "## System prompt" in transcript
    assert "You are a critic." in transcript
    assert secret not in transcript
    assert secret not in json.dumps(run)
