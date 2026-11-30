"""Filesystem and scheduling invariants for the opt-in daily request log."""

from __future__ import annotations

import gzip
from datetime import date, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn

import pytest

from mindroom.file_locks import advisory_file_lock
from mindroom.providers.pipeline import request_log_retention as retention

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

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


def test_lock_contention_skips_work_and_retries_on_the_next_schedule(tmp_path: Path) -> None:
    """A held lock does not make the worker wait or mark its pass completed."""
    past = _log(tmp_path, 1)
    past.write_bytes(_DATA)
    with advisory_file_lock(tmp_path / ".maintenance.lock"):
        retention.schedule_request_log_maintenance(tmp_path, today=_TODAY, retention_days=7)
        assert retention.wait_for_request_log_maintenance(tmp_path)
        assert past.is_file()
    retention.schedule_request_log_maintenance(tmp_path, today=_TODAY, retention_days=7)
    assert retention.wait_for_request_log_maintenance(tmp_path)
    assert not past.exists()


def test_no_work_creates_no_thread_or_lock_and_caches_the_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A directory of today's/future logs and recent archives needs no maintenance worker."""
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
