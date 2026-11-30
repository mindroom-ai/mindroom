"""Filesystem and scheduling invariants for the opt-in daily request log."""

from __future__ import annotations

import asyncio
import errno
import gzip
import json
import os
import stat
import threading
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn

import pytest

from mindroom.config.models import DebugConfig
from mindroom.file_locks import advisory_file_lock
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, TextDelta, UsageReported
from mindroom.providers.pipeline import request_log as request_log_stage
from mindroom.providers.pipeline import request_log_retention as retention
from mindroom.providers.pipeline.request_log import RequestLog, logged_stream
from mindroom.tool_system.context_bound_streams import closing_async_stream
from tests.fakes.scripted_model import ScriptedModel, usage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import BinaryIO

    from mindroom.llm.provider import StreamEvent

_TODAY = date(2026, 1, 10)
_DATA = b'{"request_log_id":"request"}\n'


def _log(log_dir: Path, age: int) -> Path:
    return log_dir / f"llm-requests-{_TODAY - timedelta(days=age)}.jsonl"


@pytest.mark.parametrize(("days", "kept"), [(7, {1, 2, 7}), (1, {1}), (0, {1, 2, 7, 8})])
def test_prunes_expired_files_before_compressing_closed_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    days: int,
    kept: set[int],
) -> None:
    """Both formats expire strictly before the cutoff; non-expired closed files compress oldest first."""
    for age in [8, 7, 2, 1, 0, -1]:
        _log(tmp_path, age).write_bytes(_DATA)
    archived = _log(tmp_path, 9).with_suffix(".jsonl.gz")
    archived.write_bytes(gzip.compress(_DATA))
    orphan = tmp_path / ".llm-requests-2026-01-01.jsonl.gz.leftover.tmp"
    orphan.write_bytes(b"unfinished")
    copy = retention.shutil.copyfileobj
    copied = []

    def check_pruned(source: BinaryIO, target: BinaryIO, length: int) -> None:
        assert archived.exists() == (days == 0)
        assert all(not _log(tmp_path, age).exists() for age in {8, 7, 2, 1} - kept)
        assert not orphan.exists()
        assert len(list(tmp_path.glob(".*.tmp"))) == 1
        assert length == 1024 * 1024
        copied.append(source.name)
        copy(source, target, length)

    monkeypatch.setattr(retention.shutil, "copyfileobj", check_pruned)
    assert retention.maintain_request_logs(tmp_path, today=_TODAY, retention_days=days)
    assert copied == [str(_log(tmp_path, age).resolve()) for age in sorted(kept, reverse=True)]
    for age in kept:
        assert gzip.decompress(_log(tmp_path, age).with_suffix(".jsonl.gz").read_bytes()) == _DATA
    assert {path.name for path in tmp_path.glob("*.jsonl")} == {_log(tmp_path, age).name for age in [0, -1]}
    assert not list(tmp_path.glob(".*.tmp"))


def test_maintenance_skips_unrelated_entries_and_never_overwrites_an_archive(tmp_path: Path) -> None:
    """Keep late appends, dangling archive links, unrelated files, and non-regular entries intact."""
    live = _log(tmp_path, 1)
    live.write_bytes(b"late append\n")
    archived = live.with_suffix(".jsonl.gz")
    archived.write_bytes(gzip.compress(_DATA))
    unrelated = tmp_path / "llm-requests-2025-02-30.jsonl"
    unrelated.write_bytes(_DATA)
    symlink = _log(tmp_path, 30)
    symlink.symlink_to(unrelated)
    folder = _log(tmp_path, 31)
    folder.mkdir()
    orphan = tmp_path / ".llm-requests-2026-01-01.jsonl.gz.leftover.tmp"
    orphan.write_bytes(b"unfinished")
    temp_symlink = orphan.with_name(orphan.name.replace("leftover", "symlink"))
    temp_symlink.symlink_to(unrelated)
    dangling = _log(tmp_path, 2).with_suffix(".jsonl.gz")
    dangling.symlink_to(tmp_path / "missing")
    _log(tmp_path, 2).write_bytes(_DATA)

    assert retention.maintain_request_logs(tmp_path, today=_TODAY, retention_days=7)
    assert live.read_bytes() == b"late append\n"
    assert gzip.decompress(archived.read_bytes()) == _DATA
    assert unrelated.read_bytes() == _DATA
    assert symlink.is_symlink()
    assert folder.is_dir()
    assert not orphan.exists()
    assert temp_symlink.is_symlink()
    assert dangling.is_symlink()
    assert _log(tmp_path, 2).read_bytes() == _DATA


@pytest.mark.parametrize("modified", [True, False])
def test_failed_compression_discards_temp_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    modified: bool,
) -> None:
    """An append or write error mid-copy must leave the original and not block compression of the next day."""
    first, second = _log(tmp_path, 2), _log(tmp_path, 1)
    first.write_bytes(_DATA)
    second.write_bytes(_DATA)
    copy = retention.shutil.copyfileobj

    def interrupt(source: BinaryIO, target: BinaryIO, length: int) -> None:
        copy(source, target, length)
        if source.name == str(first.resolve()):
            if not modified:
                msg = "simulated compression error"
                raise OSError(msg)
            with first.open("ab") as handle:
                handle.write(b"late append\n")

    monkeypatch.setattr(retention.shutil, "copyfileobj", interrupt)
    assert not retention.maintain_request_logs(tmp_path, today=_TODAY, retention_days=7)
    assert first.read_bytes() == _DATA + (b"late append\n" if modified else b"")
    assert not first.with_suffix(".jsonl.gz").exists()
    assert not list(tmp_path.glob(".*.tmp"))
    assert not second.exists()
    assert gzip.decompress(second.with_suffix(".jsonl.gz").read_bytes()) == _DATA


def test_lock_contention_does_not_retry_on_every_request(tmp_path: Path) -> None:
    """Busy work is skipped without blocking; the next day's policy check can try again."""
    tmp_path = tmp_path.resolve()
    past = _log(tmp_path, 1)
    past.write_bytes(_DATA)
    with advisory_file_lock(tmp_path / ".maintenance.lock"):
        assert not retention.maintain_request_logs(tmp_path, today=_TODAY, retention_days=7)
        retention.schedule_request_log_maintenance(tmp_path, today=_TODAY, retention_days=7)
        assert retention.wait_for_request_log_maintenance(tmp_path)
        assert past.is_file()
    retention.schedule_request_log_maintenance(tmp_path, today=_TODAY, retention_days=7)
    assert retention.wait_for_request_log_maintenance(tmp_path)
    assert past.is_file()
    retention.schedule_request_log_maintenance(tmp_path, today=_TODAY + timedelta(days=1), retention_days=7)
    assert retention.wait_for_request_log_maintenance(tmp_path)
    assert not past.exists()


def test_no_work_creates_no_thread_or_lock_and_caches_the_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A directory of today's/future logs and recent archives needs no maintenance worker."""
    tmp_path = tmp_path.resolve()
    _log(tmp_path, 0).write_bytes(_DATA)
    _log(tmp_path, -1).write_bytes(_DATA)
    _log(tmp_path, 1).with_suffix(".jsonl.gz").write_bytes(gzip.compress(_DATA))

    def unexpected(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("unexpected worker or repeat scan")

    monkeypatch.setattr(retention, "threading", SimpleNamespace(Thread=unexpected))
    retention.schedule_request_log_maintenance(tmp_path, today=_TODAY, retention_days=7)
    assert not (tmp_path / ".maintenance.lock").exists()
    monkeypatch.setattr(retention, "_has_maintenance_work", unexpected)
    retention.schedule_request_log_maintenance(tmp_path, today=_TODAY, retention_days=7)


@pytest.mark.parametrize(("acl_inspection", "mode"), [(True, 0o640), (False, 0o600)])
def test_archive_mode_requires_acl_inspection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    acl_inspection: bool,
    mode: int,
) -> None:
    """A group-readable log keeps its mode only if we can rule out access ACLs."""
    if acl_inspection:
        monkeypatch.setattr(os, "listxattr", lambda _fd: [], raising=False)
    else:
        monkeypatch.delattr(os, "listxattr", raising=False)
    log = _log(tmp_path, 1)
    log.write_bytes(_DATA)
    log.chmod(0o640)
    assert retention.maintain_request_logs(tmp_path, today=_TODAY, retention_days=7)
    assert stat.S_IMODE(log.with_suffix(".jsonl.gz").stat().st_mode) == mode


@pytest.mark.parametrize("acl_on_temp", [False, True])
def test_archive_keeps_owner_only_mode_when_an_access_acl_is_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    acl_on_temp: bool,
) -> None:
    """Do not widen permissions for a source ACL or an ACL inherited by the archive temp file."""
    path = _log(tmp_path, 1)
    path.write_bytes(_DATA)
    path.chmod(0o640)
    source_inode = path.stat().st_ino

    def listxattr(fd: int) -> list[str]:
        on_source = os.fstat(fd).st_ino == source_inode
        return ["system.posix_acl_access"] if on_source != acl_on_temp else []

    monkeypatch.setattr(retention.os, "listxattr", listxattr, raising=False)
    assert retention.maintain_request_logs(tmp_path, today=_TODAY, retention_days=7)
    assert stat.S_IMODE(path.with_suffix(".jsonl.gz").stat().st_mode) == 0o600


def test_archive_keeps_owner_only_mode_when_the_source_group_cannot_be_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed fchown must not make the gzip readable by a different group."""
    source = tmp_path / "source"
    target = tmp_path / "archive"
    source.touch(mode=0o640)
    target.touch(mode=0o600)
    before = source.stat()
    other_gid = target.stat().st_gid + 1
    original = os.stat_result((*before[:5], other_gid, *before[6:]))

    def deny_fchown(fd: int, uid: int, gid: int) -> None:
        assert os.fstat(fd).st_ino == target.stat().st_ino
        assert (uid, gid) == (-1, other_gid)
        raise PermissionError(errno.EPERM, "Cannot preserve the source group")

    monkeypatch.setattr(retention.os, "listxattr", lambda _fd: [], raising=False)
    monkeypatch.setattr(retention.os, "fchown", deny_fchown, raising=False)
    with source.open("rb") as data, target.open("rb+") as archive:
        retention._copy_safe_mode(data.fileno(), archive.fileno(), original)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_release_without_work_does_not_create_a_lock(tmp_path: Path) -> None:
    """An unsuccessful append can leave no closed log to process when its claim is released."""
    path = retention.acquire_active_log_path(_log(tmp_path.resolve(), 1))
    retention.release_active_log_path(path, today=_TODAY, default_retention_days=7)
    assert retention.wait_for_request_log_maintenance(tmp_path)
    assert not (tmp_path / ".maintenance.lock").exists()


def _request_log(log_dir: Path, days: int) -> RequestLog:
    return RequestLog(
        model_name="default",
        configured_provider="openai",
        debug=DebugConfig(log_llm_requests=True, llm_request_log_dir=str(log_dir), llm_request_log_retention_days=days),
        storage_root=log_dir,
    )


def _request() -> ModelRequest:
    return ModelRequest(messages=[Message(role="user", content="hi")])


def _stream(inner: ScriptedModel, log_dir: Path, *, days: int = 7) -> AsyncIterator[StreamEvent]:
    return logged_stream(inner, _request(), log=_request_log(log_dir, days))


def _freeze_today(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 1, 10, 12).astimezone()
    monkeypatch.setattr(request_log_stage, "datetime", SimpleNamespace(now=lambda: now))


@pytest.mark.asyncio
async def test_request_write_schedules_maintenance_and_coalesces_a_config_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider dispatch does not wait for a running maintenance pass or a queued policy change."""
    _freeze_today(monkeypatch)
    closed = _log(tmp_path, 3)
    closed.write_bytes(_DATA)
    entered, resume = threading.Event(), threading.Event()
    maintain = retention.maintain_request_logs
    passes: list[int] = []

    def paused(log_dir: Path, *, today: date, retention_days: int) -> bool:
        passes.append(retention_days)
        if len(passes) == 1:
            assert threading.current_thread().daemon
            entered.set()
            assert resume.wait(10)
        return maintain(log_dir, today=today, retention_days=retention_days)

    monkeypatch.setattr(retention, "maintain_request_logs", paused)
    inner = ScriptedModel([[TextDelta("dispatched")], [TextDelta("dispatched again")]])
    try:
        assert [event async for event in _stream(inner, tmp_path)] == [TextDelta("dispatched")]
        assert await asyncio.to_thread(entered.wait, 5)
        assert [event async for event in _stream(inner, tmp_path, days=1)] == [TextDelta("dispatched again")]
        assert closed.exists()
    finally:
        resume.set()
        assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
    assert passes == [7, 1]
    assert not closed.exists()
    assert not closed.with_suffix(".jsonl.gz").exists()


@pytest.mark.asyncio
async def test_midnight_release_preserves_logs_under_the_reloaded_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's Oct 3 response must join its request without reinstating A's stale expiry setting after B runs."""
    now = datetime(2026, 10, 3, 23, 59).astimezone()
    monkeypatch.setattr(request_log_stage, "datetime", SimpleNamespace(now=lambda: now))
    oct_2 = tmp_path / "llm-requests-2026-10-02.jsonl"
    oct_2.write_bytes(_DATA)
    oct_2_archive = oct_2.with_suffix(".jsonl.gz")
    oct_3 = tmp_path / "llm-requests-2026-10-03.jsonl"
    oct_3_archive = oct_3.with_suffix(".jsonl.gz")
    loop_thread = threading.get_ident()
    has_work = retention._has_maintenance_work
    resolve = type(tmp_path).resolve

    def resolve_off_loop(path: Path, *, strict: bool = False) -> Path:
        if path.name.startswith("llm-requests-"):
            assert threading.get_ident() != loop_thread
        return resolve(path, strict=strict)

    def scan_off_loop(log_dir: Path, *, today: date, retention_days: int) -> bool:
        assert threading.get_ident() != loop_thread
        return has_work(log_dir, today=today, retention_days=retention_days)

    monkeypatch.setattr(type(tmp_path), "resolve", resolve_off_loop)
    monkeypatch.setattr(retention, "_has_maintenance_work", scan_off_loop)
    inner = ScriptedModel([[UsageReported(usage(3, 1))], [TextDelta("new policy")]])
    stream = _stream(inner, tmp_path, days=1)
    async with closing_async_stream(stream):
        assert isinstance(await anext(stream), UsageReported)
        assert oct_3.exists()
        now += timedelta(minutes=2)
        assert [event async for event in _stream(inner, tmp_path, days=0)] == [TextDelta("new policy")]
        assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
        assert oct_2_archive.is_file()
        assert oct_3.exists()
        assert not oct_3_archive.exists()

    assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
    assert gzip.decompress(oct_2_archive.read_bytes()) == _DATA
    assert not oct_3.exists()
    request, response = (json.loads(line) for line in gzip.decompress(oct_3_archive.read_bytes()).splitlines())
    assert response["record"] == "response"
    assert response["request_log_id"] == request["request_log_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lazy_fallback", [False, True], ids=["existing-provider", "lazy-fallback"])
async def test_old_config_cannot_reinstate_its_retention_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lazy_fallback: bool,
) -> None:
    """An old provider or a lazily built fallback must not delete the archive B elected to keep."""
    now = datetime(2026, 10, 3, 23, 59).astimezone()
    monkeypatch.setattr(request_log_stage, "datetime", SimpleNamespace(now=lambda: now))
    oct_2_archive = tmp_path / "llm-requests-2026-10-02.jsonl.gz"
    oct_2_archive.write_bytes(gzip.compress(_DATA))
    older_log = _request_log(tmp_path, 1)
    provider_a = ScriptedModel([[TextDelta("A, first turn")], [TextDelta("A, second turn")]])
    events = [event async for event in logged_stream(provider_a, _request(), log=older_log)]
    assert events == [TextDelta("A, first turn")]

    now += timedelta(minutes=2)
    provider_b = ScriptedModel([[TextDelta("B, new policy")]])
    assert [event async for event in _stream(provider_b, tmp_path, days=0)] == [TextDelta("B, new policy")]
    assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
    assert oct_2_archive.is_file()

    if lazy_fallback:
        provider_a = ScriptedModel([[TextDelta("A, second turn")]])
        older_log = RequestLog(
            model_name="fallback",
            configured_provider=older_log.configured_provider,
            debug=older_log.debug,
            storage_root=tmp_path,
        )
    events = [event async for event in logged_stream(provider_a, _request(), log=older_log)]
    assert events == [TextDelta("A, second turn")]
    assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
    assert gzip.decompress(oct_2_archive.read_bytes()) == _DATA


@pytest.mark.asyncio
@pytest.mark.parametrize("reports_usage", [True, False])
async def test_finishing_request_does_not_block_the_loop_on_a_held_active_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reports_usage: bool,
) -> None:
    """Other asyncio tasks can run while a response or a no-usage release waits for the maintenance lock."""
    _freeze_today(monkeypatch)
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    held, releasing = asyncio.Event(), asyncio.Event()
    unlock = threading.Event()
    release = request_log_stage._release_log_path

    def hold_lock() -> None:
        with retention._active_lock:
            loop.call_soon_threadsafe(held.set)
            assert unlock.wait(10)

    def signal_release(path: Path, log: RequestLog) -> None:
        loop.call_soon_threadsafe(releasing.set)
        assert threading.get_ident() != loop_thread
        release(path, log)

    monkeypatch.setattr(request_log_stage, "_release_log_path", signal_release)
    event = UsageReported(usage(3, 1)) if reports_usage else TextDelta("no usage")
    stream = _stream(ScriptedModel([[event]]), tmp_path)
    async with closing_async_stream(stream):
        assert await anext(stream) == event
        holder = asyncio.create_task(asyncio.to_thread(hold_lock))
        finishing = None
        try:
            await asyncio.wait_for(held.wait(), timeout=5)
            finishing = asyncio.ensure_future(anext(stream, None))
            await asyncio.wait_for(releasing.wait(), timeout=5)
            assert not finishing.done()  # This coroutine ran while the writer was still stuck releasing the path.
        finally:
            unlock.set()
            await holder
            if finishing is not None:
                assert await finishing is None


@pytest.mark.asyncio
async def test_finish_releases_the_claim_when_the_executor_has_shut_down(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An executor that rejects work during shutdown must not leak the active log claim."""
    _freeze_today(monkeypatch)
    path = _log(tmp_path.resolve(), 0)
    loop = asyncio.get_running_loop()

    def reject_executor_work(*_args: object) -> NoReturn:
        msg = "Executor shutdown has been called"
        raise RuntimeError(msg)

    stream = _stream(ScriptedModel([[TextDelta("no usage")]]), tmp_path)
    async with closing_async_stream(stream):
        assert await anext(stream) == TextDelta("no usage")
        assert path in retention._active_log_paths
        monkeypatch.setattr(loop, "run_in_executor", reject_executor_work)
        assert await anext(stream, None) is None
    assert path not in retention._active_log_paths


@pytest.mark.asyncio
async def test_full_disk_does_not_stop_expired_log_pruning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first request can reclaim disk space even when its log append fails."""
    _freeze_today(monkeypatch)
    past = _log(tmp_path, 8)
    past.write_bytes(_DATA)

    def disk_full(_path: Path, _record: dict[str, object]) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(request_log_stage, "_write_line", disk_full)
    assert [event async for event in _stream(ScriptedModel([[TextDelta("response")]]), tmp_path)] == [
        TextDelta("response"),
    ]
    assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
    assert not past.exists()
    assert not past.with_suffix(".jsonl.gz").exists()


@pytest.mark.asyncio
async def test_symlinked_daily_file_cannot_redirect_retention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve directory aliases without maintaining a different directory reached through a leaf link."""
    _freeze_today(monkeypatch)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    target = _log(tmp_path, 0)
    target.write_bytes(_DATA)
    expired = _log(tmp_path, 8)
    expired.write_bytes(_DATA)
    _log(log_dir, 0).symlink_to(target)

    assert [event async for event in _stream(ScriptedModel([[TextDelta("response")]]), log_dir)] == [
        TextDelta("response"),
    ]
    assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
    assert expired.exists()
    assert target.read_bytes() == _DATA


@pytest.mark.asyncio
async def test_cancelled_request_keeps_its_claim_until_the_thread_write_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled on_send waits for its accepted append before releasing the closed log."""
    tmp_path = tmp_path.resolve()
    now = datetime(2026, 1, 10, 23, 59).astimezone()
    monkeypatch.setattr(request_log_stage, "datetime", SimpleNamespace(now=lambda: now))
    path = _log(tmp_path, 0)
    resume, started = threading.Event(), asyncio.Event()
    write = request_log_stage._write_line
    loop = asyncio.get_running_loop()

    def paused(path: Path, record: dict[str, object]) -> None:
        write(path, record)
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(10)

    async def dispatch() -> None:
        stream = _stream(ScriptedModel([[TextDelta("response")]]), tmp_path)
        async with closing_async_stream(stream):
            await anext(stream)

    monkeypatch.setattr(request_log_stage, "_write_line", paused)
    task = asyncio.create_task(dispatch())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        now += timedelta(minutes=2)
        await asyncio.to_thread(
            retention.schedule_request_log_maintenance,
            tmp_path,
            today=now.date(),
            retention_days=7,
        )
        assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
        assert path.exists()
    finally:
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(retention.wait_for_request_log_maintenance, tmp_path)
    assert not path.exists()
    assert path.with_suffix(".jsonl.gz").is_file()
