"""Reopen files named by attachment records written before retained media copies."""

from __future__ import annotations

import errno
import json
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.attachments.ids import normalize_attachment_id
from mindroom.logging_config import get_logger
from mindroom.path_confinement import (
    open_directory_within_root,
    open_regular_file_within_root,
    read_regular_file_within_root,
    write_file_within_root,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from typing import Any

__all__ = [
    "adopt_legacy_attachment",
    "attachment_records_checked",
    "mark_attachment_records_checked",
    "migrate_legacy_attachment_records",
]

_RECEIPT = Path("tracking", "attachment_records_checked.json")
logger = get_logger(__name__)


# LEGACY_COMPAT: Attachment records that reference the registered caller file in place.
# Legacy format: `attachments/<id>.json` whose `local_path` is the resolved workspace or absolute source path.
# Last legacy release: v2026.9.279 registered local files in place; replacement: v2026.9.280 retains an opaque copy in `incoming_media/` and records only that copy.
# Handling: If the loader did not relocate a retained copy, startup or the first load opens the recorded canonical path through a no-follow walk from the filesystem root, copies it under the retained-media cap only when its bytes match the recorded SHA-256, and rewrites the record to the copy; a record without a usable digest, whose source is gone, has a link on its path, or no longer matches is logged once and deleted so retention sweeps and later turns do not retry it, while other I/O failures leave the record for a later load. A startup scan that leaves nothing to retry writes `tracking/attachment_records_checked.json` with the retained directory it checked, and later starts skip the scan until that directory's path changes; records restored on their own under that receipt are handled at their first load, or at the next start if the receipt is deleted.
# Coverage: tests/test_attachments.py::test_load_attachment_adopts_verified_legacy_record, tests/test_attachments.py::test_load_attachment_rejects_legacy_record_that_cannot_be_verified, tests/test_attachments.py::test_load_attachment_rejects_records_outside_retained_media, tests/test_attachments.py::test_attachment_cleanup_does_not_retry_unadoptable_legacy_record, tests/test_attachments.py::test_load_attachment_keeps_legacy_record_after_retained_media_write_failure;
# tests/test_startup_convergence.py::test_startup_adopts_attachments_without_loading_current_records,
# tests/test_startup_convergence.py::test_startup_scans_attachments_once_per_storage_location,
# tests/test_startup_convergence.py::test_failed_attachment_repair_is_retried_at_the_next_start,
# tests/test_startup_convergence.py::test_attachment_scan_retries_failed_record_removal,
# tests/test_startup_convergence.py::test_startup_repairs_attachments_after_a_failed_move_and_return,
# tests/test_startup_convergence.py::test_attachment_scan_waits_until_the_stale_receipt_is_removed,
# tests/test_startup_convergence.py::test_unreadable_attachment_metadata_is_scanned_again.


def _legacy_attachment_source(raw_payload: Mapping[str, object]) -> tuple[Path, str] | None:
    """Return a legacy record's canonical source path and recorded digest, when both are usable."""
    local_path = raw_payload.get("local_path")
    content_sha256 = raw_payload.get("content_sha256")
    if not isinstance(local_path, str) or not isinstance(content_sha256, str) or not content_sha256:
        return None
    source_path = Path(local_path)
    if not source_path.is_absolute():
        return None
    return source_path, content_sha256


@contextmanager
def _open_legacy_attachment_source(source_path: Path) -> Iterator[int]:
    """Open a legacy source without following a link anywhere on its recorded path.

    Legacy writers stored ``Path.resolve()`` output, so a link on this path was
    planted after registration and must not redirect adoption.
    """
    with open_regular_file_within_root(Path(source_path.anchor), source_path.relative_to(source_path.anchor)) as fd:
        yield fd


def _discard_unadoptable_legacy_record(record_path: Path, *, blockers: list[str] | None = None) -> None:
    """Remove a legacy record that can never verify, so retention sweeps and later turns stop retrying it."""
    try:
        record_path.unlink(missing_ok=True)
    except OSError as exc:
        if blockers is not None:
            blockers.append(f"attachments: could not remove {record_path}")
            logger.warning("Could not remove unadoptable attachment record", path=str(record_path), error=str(exc))


def adopt_legacy_attachment(
    record_path: Path,
    raw_payload: dict[str, Any],
    *,
    retain_media: Callable[[int, str | None, str], Path],
    persist: Callable[[dict[str, Any]], bool],
    blockers: list[str] | None = None,
) -> dict[str, Any] | None:
    """Retain a verified copy of a legacy record's in-place file and point the record at it."""
    attachment_id = record_path.stem
    source = _legacy_attachment_source(raw_payload)
    if source is None:
        logger.warning("Legacy attachment record has no verifiable source", attachment_id=attachment_id)
        _discard_unadoptable_legacy_record(record_path, blockers=blockers)
        return None
    source_path, content_sha256 = source
    mime_type = raw_payload.get("mime_type")
    source_opened = False
    try:
        with _open_legacy_attachment_source(source_path) as source_fd:
            source_opened = True
            retained_path = retain_media(source_fd, mime_type if isinstance(mime_type, str) else None, content_sha256)
    except (OSError, ValueError) as exc:
        logger.warning(
            "Legacy attachment cannot be adopted into retained media",
            attachment_id=attachment_id,
            path=str(source_path),
            error=str(exc),
        )
        # Rejected bytes, a missing source, or a link on its path never becomes the registered file again;
        # retained-media errors, such as a full disk while copying, leave the record for a later load.
        if isinstance(exc, ValueError) or (
            not source_opened and exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}
        ):
            _discard_unadoptable_legacy_record(record_path, blockers=blockers)
        elif blockers is not None:
            blockers.append(f"attachments: could not adopt {record_path}")
        return None
    filename = raw_payload.get("filename")
    adopted_payload = {
        **raw_payload,
        "local_path": str(retained_path),
        "filename": filename if isinstance(filename, str) and filename else source_path.name,
    }
    if not persist(adopted_payload):
        return None
    logger.info("Adopted legacy attachment into retained media", attachment_id=attachment_id)
    return adopted_payload


def _receipt_payload(incoming_media: Path) -> bytes:
    return json.dumps({"version": 1, "incoming_media": str(incoming_media)}).encode()


def attachment_records_checked(storage_root: Path, incoming_media: Path) -> bool:
    """Return whether an earlier scan for this retained directory left nothing to retry.

    The receipt moves with the storage root, so it counts only for the directory it names.
    """
    try:
        payload = read_regular_file_within_root(storage_root, _RECEIPT, max_bytes=64 * 1024)
    except (OSError, ValueError):
        return False
    return payload == _receipt_payload(incoming_media)


def _clear_stale_receipt(storage_root: Path, *, pending: list[str]) -> bool:
    """Invalidate a stale receipt before rewriting records that could move back to its original root."""
    try:
        with open_directory_within_root(storage_root, _RECEIPT.parent) as directory:
            try:
                if stat.S_ISREG(os.stat(_RECEIPT.name, dir_fd=directory, follow_symlinks=False).st_mode):
                    os.unlink(_RECEIPT.name, dir_fd=directory)
            except FileNotFoundError:
                pass
            except OSError as exc:
                receipt = storage_root / _RECEIPT
                pending.append(f"attachments: could not clear stale receipt {receipt}")
                logger.warning("Could not clear stale attachment scan receipt", path=str(receipt), error=str(exc))
                return False
    except OSError as exc:
        if not isinstance(exc, (FileNotFoundError, NotADirectoryError)) and exc.errno != errno.ELOOP:
            raise
    return True


def mark_attachment_records_checked(storage_root: Path, incoming_media: Path) -> None:
    """Let later starts skip the scan; without the receipt the next start repeats it."""
    try:
        write_file_within_root(storage_root, _RECEIPT, _receipt_payload(incoming_media))
    except OSError as exc:
        logger.warning("Could not record the attachment metadata scan", error=str(exc))


def migrate_legacy_attachment_records(
    directory: Path,
    *,
    migrate: Callable[[Path], bool],
    pending: list[str],
) -> bool:
    """Only load records that may need relocation or legacy handling, and return whether there was a directory to scan.

    Whatever a later start must retry is added to ``pending``.
    """
    migrated = 0
    try:
        if not directory.is_dir(follow_symlinks=False) or not _clear_stale_receipt(directory.parent, pending=pending):
            return False
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                if path.suffix != ".json" or normalize_attachment_id(path.stem) != path.stem:
                    continue
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if migrate(path):
                        migrated += 1
                except Exception as exc:
                    pending.append(f"attachments: skipped {path}")
                    logger.warning(
                        "Could not migrate attachment metadata",
                        path=str(path),
                        error_type=type(exc).__name__,
                    )
    except OSError as exc:
        pending.append(f"attachments: cannot scan {directory}")
        logger.warning("Could not scan attachment metadata", path=str(directory), error_type=type(exc).__name__)
    if migrated:
        logger.info("Updated attachment storage paths", migrated_count=migrated)
    return True
