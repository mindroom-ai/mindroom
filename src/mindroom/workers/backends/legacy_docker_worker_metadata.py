"""Docker worker control records in the shapes earlier releases wrote."""

from __future__ import annotations

import json
import logging
import os
import stat
from typing import TYPE_CHECKING

from mindroom.durable_write import write_json_file_durable
from mindroom.path_confinement import OS_NOISE_ENTRY_NAMES
from mindroom.tool_system.worker_routing import worker_dir_name
from mindroom.workers.worker_retirement import open_worker_state_root, read_worker_identity_record

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

__all__ = ["discard_retired_control_record_keys", "migrate_legacy_docker_worker_records"]

logger = logging.getLogger(__name__)

_LEGACY_METADATA_PATH = ("metadata", "worker.json")


def _path_mode(path: Path) -> int:
    try:
        return path.lstat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0


def _worker_record_path(worker_root: Path) -> Path | None:
    """Find the fixed record path without following links or treating denied lookups as absence."""
    directory = worker_root / _LEGACY_METADATA_PATH[0]
    record = directory / _LEGACY_METADATA_PATH[1]
    if (
        stat.S_ISDIR(_path_mode(worker_root))
        and stat.S_ISDIR(_path_mode(directory))
        and stat.S_ISREG(_path_mode(record))
    ):
        return record
    return None


# LEGACY_COMPAT: Docker worker lifecycle records inside the bind-mounted worker state root.
# Legacy format: `workers/<worker_dir>/metadata/worker.json`, selected at primary or backend startup when the worker
# has no record under `workers/.mindroom-worker-control/<worker_dir>/metadata/worker.json`.
# Last legacy release: v2026.9.284; replacement: v2026.9.285, which keeps the record in the unmounted control
# directory.
# Handling: Read the untrusted record through bounded no-follow descriptors. A Docker-shaped record must have a
# container name (unlike the records the shared sandbox runner left in the same place) and its `worker_key` must name
# the directory holding it. The digest-bound directory name cannot be claimed for another worker's key.
# Every other field is discarded and the owner writes a fresh idle control record, so the worker is listed,
# idle-stopped, shut down, and retired again while its container is only addressed by the name derived from the key.
# Older v2 startups could miss inaccessible mounted records. Docker construction still looks for these orphans,
# but on v2 it neither reads nor rewrites existing control records.
# Unverifiable records are skipped with a warning and the old file stays inert inside the worker's own root.
# Coverage: tests/test_docker_worker_backend.py::test_docker_backend_adopts_legacy_mounted_worker_records;
# tests/test_docker_worker_backend.py::test_docker_backend_skips_unverifiable_legacy_worker_records;
# tests/test_docker_worker_backend.py::test_startup_adopts_docker_records_but_not_local_worker_records;
# tests/test_docker_worker_backend.py::test_startup_skips_corrupt_docker_records_and_adopts_healthy_peers.


def _legacy_docker_worker_keys(workers_root: Path, *, control_root: Path, blockers: list[str] | None) -> list[str]:
    """Return verified keys of workers whose only lifecycle record sits inside their mounted state root."""
    worker_keys: list[str] = []
    with os.scandir(workers_root) as entries:
        candidates = sorted(
            entry.name
            for entry in entries
            if entry.name not in OS_NOISE_ENTRY_NAMES
            and entry.name != control_root.name
            and entry.is_dir(follow_symlinks=False)
        )
    for worker_name in candidates:
        try:
            if os.path.lexists(control_root.joinpath(worker_name, *_LEGACY_METADATA_PATH)) or (
                _worker_record_path(workers_root / worker_name) is None
            ):
                continue
            with open_worker_state_root(workers_root, workers_subpath=(), worker_name=worker_name) as state:
                if state.worker_fd is None:
                    continue
                record = read_worker_identity_record(state.worker_fd, identity_path=_LEGACY_METADATA_PATH)
            container_name = record.get("container_name")
            if (
                not isinstance(container_name, str)
                or not container_name.strip()
                or record.get("backend_name", "docker") != "docker"
            ):
                continue
            worker_key = record.get("worker_key")
            if not isinstance(worker_key, str) or worker_dir_name(worker_key) != worker_name:
                logger.warning("Skipping legacy Docker worker record whose key does not own %r", worker_name)
                continue
            worker_keys.append(worker_key)
        except (OSError, RecursionError, TypeError, UnicodeError, ValueError) as exc:
            if blockers is not None and isinstance(exc, OSError):
                blockers.append(f"docker_worker_metadata: could not read {worker_name}")
            logger.warning("Skipping unreadable legacy Docker worker record in %r", worker_name, exc_info=True)
    return worker_keys


# LEGACY_COMPAT: Docker control records that copy the container's endpoint, port, ID, image, and launch hashes.
# Legacy format: `workers/.mindroom-worker-control/<worker_dir>/metadata/worker.json` holding any of `endpoint`,
# `backend_name`, `host_port`, `container_id`, `image`, `publish_host`, `worker_port`, `launch_config_hash`, or
# `startup_manifest_hash` beside the worker's identity and lifecycle keys.
# Last legacy release: v2026.10.724; replacement: the next release, whose records keep only `worker_id`,
# `worker_key`, `container_name`, and the lifecycle keys, and whose containers carry their launch hash as labels.
# Handling: At primary or Docker backend startup, before anything reads a record as its current type (which rejects
# unknown keys), each record holding a retired key is rewritten without it, keeping its identity and lifecycle
# history, so its worker stays listed, idle-stopped, and shut down. A previously stamped root may have missed a
# record while its directory was unreadable. Ordinary reads also drop these known fields, and lifecycle writes
# persist the current shape without adding a scan or writing during a read.
# The control directory is never mounted into a worker, so the records are primary-owned; a record that is not a
# readable JSON object is left as it is and stays unreadable to the backend, as before.
# A container started by that release carries a launch hash of the older form, so its next ensure replaces it once.
# Coverage: tests/test_docker_worker_backend.py::test_docker_backend_drops_retired_keys_from_old_control_records;
# tests/test_docker_worker_backend.py::test_startup_skips_corrupt_docker_records_and_adopts_healthy_peers.
_RETIRED_CONTROL_RECORD_KEYS = frozenset(
    {
        "endpoint",
        "backend_name",
        "host_port",
        "container_id",
        "image",
        "publish_host",
        "worker_port",
        "launch_config_hash",
        "startup_manifest_hash",
    },
)


def discard_retired_control_record_keys(record: dict[str, object]) -> bool:
    """Remove only retired Docker control fields, returning whether the record changed."""
    retired = _RETIRED_CONTROL_RECORD_KEYS.intersection(record)
    for key in retired:
        del record[key]
    return bool(retired)


def _drop_retired_docker_worker_record_keys(control_root: Path, blockers: list[str] | None) -> int:
    """Rewrite every control record that still holds a retired key without it."""
    updated = 0
    for worker_root in sorted(control_root.iterdir()):
        if worker_root.name in OS_NOISE_ENTRY_NAMES:
            continue
        try:
            record_path = _worker_record_path(worker_root)
            if record_path is None:
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or not discard_retired_control_record_keys(record):
                continue
            write_json_file_durable(
                record_path,
                record,
                strict_atomic_replace=True,
                sort_keys=True,
            )
            updated += 1
        except (OSError, RecursionError, ValueError) as exc:
            if blockers is not None and isinstance(exc, OSError):
                blockers.append(f"docker_worker_metadata: could not read or update {worker_root}")
            logger.warning("Skipping unreadable Docker control record in %s", worker_root, exc_info=True)
    return updated


def migrate_legacy_docker_worker_records(
    workers_root: Path,
    *,
    control_root: Path,
    create_idle_record: Callable[[str], None],
    rewrite_control_records: bool,
    blockers: list[str] | None = None,
) -> None:
    """Adopt missing control records and, on older volumes, rewrite existing ones."""
    pending = [] if blockers is None else blockers
    try:
        workers_mode = _path_mode(workers_root)
        if not workers_mode:
            return
        control_mode = _path_mode(control_root) if stat.S_ISDIR(workers_mode) else 0
        if stat.S_ISLNK(workers_mode) or (control_mode and not stat.S_ISDIR(control_mode)):
            logger.warning(
                "Skipping legacy Docker worker metadata: linked workers root or invalid control directory (%s, %s)",
                workers_root,
                control_root,
            )
            return
        if not stat.S_ISDIR(workers_mode):
            return
        updated = (
            _drop_retired_docker_worker_record_keys(control_root, blockers)
            if control_mode and rewrite_control_records
            else 0
        )
        keys = _legacy_docker_worker_keys(workers_root, control_root=control_root, blockers=blockers)
    except OSError:
        pending.append(f"docker_worker_metadata: cannot scan {workers_root}")
        logger.warning("Could not scan legacy Docker worker metadata", exc_info=True)
        return
    adopted = 0
    for key in keys:
        try:
            create_idle_record(key)
            adopted += 1
        except FileExistsError:
            continue  # The control record won a race; it is always authoritative.
        except (OSError, ValueError):
            pending.append(f"docker_worker_metadata: could not adopt {worker_dir_name(key)}")
            logger.warning("Could not adopt a legacy Docker worker record", exc_info=True)
    if updated or adopted:
        logger.info("Migrated Docker worker records: %d updated, %d adopted", updated, adopted)
