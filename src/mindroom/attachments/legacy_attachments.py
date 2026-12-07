"""Reopen files named by attachment records written before retained media copies."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.attachments.ids import normalize_attachment_id
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_regular_file_within_root

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

__all__ = ["legacy_attachment_source", "migrate_legacy_attachment_records", "open_legacy_attachment_source"]

logger = get_logger(__name__)


# LEGACY_COMPAT: Attachment records that reference the registered caller file in place.
# Legacy format: `attachments/<id>.json` whose `local_path` is the resolved workspace or absolute source path, selected when its parent is not the current `incoming_media/` directory.
# Last legacy release: v2026.9.279 registered local files in place; replacement: v2026.9.280 retains an opaque copy in `incoming_media/` and records only that copy.
# Handling: Startup or the first load opens the recorded canonical path through a no-follow walk from the filesystem root, copies it under the retained-media cap only when its bytes match the recorded SHA-256, and rewrites the record to the copy; a record without a usable digest, whose source is gone, has a link on its path, or no longer matches is logged once and deleted so retention sweeps and later turns do not retry it, while other I/O failures leave the record for a later load.
# Coverage: tests/test_attachments.py::test_load_attachment_adopts_verified_legacy_record, tests/test_attachments.py::test_load_attachment_rejects_legacy_record_that_cannot_be_verified, tests/test_attachments.py::test_load_attachment_rejects_records_outside_retained_media, tests/test_attachments.py::test_attachment_cleanup_does_not_retry_unadoptable_legacy_record, tests/test_attachments.py::test_load_attachment_keeps_legacy_record_after_retained_media_write_failure;
# tests/test_startup_convergence.py::test_startup_adopts_attachments_without_loading_current_records.


def legacy_attachment_source(raw_payload: Mapping[str, object]) -> tuple[Path, str] | None:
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
def open_legacy_attachment_source(source_path: Path) -> Iterator[int]:
    """Open a legacy source without following a link anywhere on its recorded path.

    Legacy writers stored ``Path.resolve()`` output, so a link on this path was
    planted after registration and must not redirect adoption.
    """
    with open_regular_file_within_root(Path(source_path.anchor), source_path.relative_to(source_path.anchor)) as fd:
        yield fd


def _needs_legacy_handling(path: Path, incoming_media: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return True  # Leave malformed records to the normal loader's policy.
    local_path = payload.get("local_path") if isinstance(payload, dict) else None
    return not isinstance(local_path, str) or Path(local_path).parent != incoming_media


def migrate_legacy_attachment_records(
    directory: Path,
    incoming_media: Path,
    load: Callable[[str], object | None],
) -> None:
    """Only invoke the normal loader for records that may need legacy handling."""
    migrated = 0
    try:
        if not directory.is_dir(follow_symlinks=False):
            return
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.endswith(".json"):
                    continue
                path = Path(entry.path)
                if normalize_attachment_id(path.stem) != path.stem:
                    continue
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if _needs_legacy_handling(path, incoming_media) and load(path.stem) is not None:
                        migrated += 1
                except Exception as exc:
                    logger.warning(
                        "Could not migrate attachment metadata",
                        path=str(path),
                        error_type=type(exc).__name__,
                    )
    except OSError as exc:
        logger.warning("Could not scan legacy attachment metadata", path=str(directory), error_type=type(exc).__name__)
    if migrated:
        logger.info("Migrated legacy attachments", migrated_count=migrated)
