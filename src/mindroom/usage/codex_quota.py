"""Read and update private Codex display observations without granting permission to send."""

from __future__ import annotations

import os
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from threading import Lock
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.path_confinement import open_directory_within_root, open_regular_file_at
from mindroom.providers.openai.codex_auth import codex_login_owner, codex_login_status, user_codex_home
from mindroom.usage.limit_store import (
    CODEX_DISPLAY_WINDOW_IDS,
    CODEX_PASSIVE_FRESHNESS,
    CodexObservation,
    PassiveWindow,
    format_utc_iso,
    get_codex_observations,
    get_passive_windows,
    normalize_codex_scope_key,
    parse_reset_timestamp,
    record_codex_windows,
)
from mindroom.usage.provider_probes import probe_codex

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.providers.openai.codex_usage import AllowanceRefresh

__all__ = ["CodexQuota", "codex_quota_scope", "probe_codex_quota", "read_codex_quota"]

_FILE = "quota-history.json"
_MAX_BYTES = 256 * 1024
_CHECKPOINT_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class CodexQuota:
    """Current windows and bounded display history for the same login generation."""

    windows: tuple[PassiveWindow, ...] = ()
    limits_observed_at: str | None = None
    stale: bool = False
    history: tuple[CodexObservation, ...] = ()


_CHECKPOINT = TypeAdapter(tuple[str, tuple[CodexObservation, ...]])


def _ends(points: Iterable[CodexObservation], prefix: int) -> tuple[CodexObservation, ...]:
    groups: dict[tuple[str, str], tuple[CodexObservation, CodexObservation]] = {}
    for sample in sorted(points, key=lambda point: (point.observed_at, point.id)):
        key = (sample.id, sample.observed_at[:prefix])
        groups[key] = (groups.get(key, (sample, sample))[0], sample)
    return tuple(dict.fromkeys(sample for pair in groups.values() for sample in pair))


def _valid(sample: CodexObservation, since: str, until: str) -> bool:
    return (
        sample.id in CODEX_DISPLAY_WINDOW_IDS
        and since <= sample.observed_at <= until
        and parse_reset_timestamp(sample.observed_at) == sample.observed_at
        and (sample.resets_at is None or parse_reset_timestamp(sample.resets_at) == sample.resets_at)
        and 0 <= sample.used_percent <= 100
    )


def _load(directory: int, generation: str) -> tuple[CodexObservation, ...]:
    # An unreadable checkpoint is not empty. Skip the write on read errors other than absence.
    with suppress(FileNotFoundError, ValueError):
        with os.fdopen(open_regular_file_at(directory, _FILE), "rb") as file:
            payload = file.read(_MAX_BYTES + 1)
        if len(payload) <= _MAX_BYTES:
            owner, samples = _CHECKPOINT.validate_json(payload, strict=True)
            if owner == generation:
                return samples
    return ()


def _checkpoint(root: Path, home: Path, scope: str, generation: str, now: datetime) -> tuple[CodexObservation, ...]:
    since, until = format_utc_iso(now - timedelta(days=7)), format_utc_iso(now)
    current = tuple(sample for sample in get_codex_observations(scope) if _valid(sample, since, until))
    with suppress(OSError), open_directory_within_root(root, home.relative_to(root)) as directory:
        saved = _load(directory, generation)
        valid_saved = tuple(sample for sample in saved if _valid(sample, since, until))
        current = _ends((*valid_saved, *current), 13)
        if current != saved:
            atomic_write_bytes_at(directory, _FILE, _CHECKPOINT.dump_json((generation, current)), file_mode=0o600)
    return current


def _display_history(
    points: tuple[CodexObservation, ...],
    windows: tuple[PassiveWindow, ...],
) -> tuple[CodexObservation, ...]:
    visible = dict.fromkeys(_ends(points, 10))
    for window in windows:
        samples = sorted((p for p in points if p.id == window.id), key=lambda p: p.observed_at)
        if not samples:
            continue
        latest = samples[-1]
        prior = next((p for p in reversed(samples) if p.observed_at[:13] < latest.observed_at[:13]), None)
        if prior is not None and prior.resets_at == latest.resets_at == window.resets_at:
            visible.update(dict.fromkeys((prior, latest)))
    return tuple(sorted(visible, key=lambda point: (point.observed_at, point.id)))


def read_codex_quota(
    paths: RuntimePaths,
    user_id: str,
    connection: str | None,
    now: datetime,
    *,
    checkpoint: bool,
) -> CodexQuota:
    """Read locally observed windows and optionally save normalized history in the managed home."""
    home = user_codex_home(paths.storage_root, user_id, connection)
    # Serialize checkpoints so a late read of an old login cannot overwrite a newer generation's history.
    with _CHECKPOINT_LOCK:
        return _read_quota(paths, home, now, checkpoint=checkpoint)


def _read_quota(paths: RuntimePaths, home: Path, now: datetime, *, checkpoint: bool) -> CodexQuota:
    if (login := _signed_in_login(paths, home)) is None:
        return CodexQuota()
    manager, generation = login
    scope = normalize_codex_scope_key(home, generation)
    reading = get_passive_windows("codex", scope, active_at=now, private_codex_ids=checkpoint)
    windows = reading.windows if reading is not None else ()
    history = (
        _display_history(_checkpoint(paths.storage_root, home, scope, generation, now), windows) if checkpoint else ()
    )
    if generation != codex_login_owner(codex_home=home, credentials_manager=manager):
        return CodexQuota()
    stale = reading is not None and (
        not reading.fresh_eligible or not timedelta(0) <= now - reading.observed_at < CODEX_PASSIVE_FRESHNESS
    )
    return CodexQuota(windows, format_utc_iso(reading.observed_at) if reading else None, stale, history)


def _signed_in_login(paths: RuntimePaths, home: Path) -> tuple[CredentialsManager, str] | None:
    manager = get_runtime_credentials_manager(paths)
    generation = codex_login_owner(codex_home=home, credentials_manager=manager)
    if not codex_login_status(codex_home=home, credentials_manager=manager).signed_in:
        return None
    return manager, generation


def codex_quota_scope(paths: RuntimePaths, user_id: str, connection: str | None) -> str | None:
    """Identify the login generation for probe deduplication without borrowing credentials."""
    home = user_codex_home(paths.storage_root, user_id, connection)
    if (login := _signed_in_login(paths, home)) is None:
        return None
    _, generation = login
    return normalize_codex_scope_key(home, generation)


async def probe_codex_quota(
    paths: RuntimePaths,
    user_id: str,
    connection: str | None,
    now: datetime,
    *,
    expected_scope: str | None = None,
    allowance_refresh: AllowanceRefresh | None = None,
) -> bool:
    """Fetch display windows only for the login that was admitted to the probe queue."""
    home = user_codex_home(paths.storage_root, user_id, connection)
    login = await run_blocking_until_complete(_signed_in_login, paths, home)
    if login is None:
        return False
    manager, generation = login
    scope = normalize_codex_scope_key(home, generation)
    if expected_scope is not None and expected_scope != scope:
        return False
    result = await probe_codex(
        str(home),
        now,
        credentials_manager=manager,
        expected_scope=scope,
        expected_owner=generation,
        user_scoped=True,
        allowance_refresh=allowance_refresh,
    )
    if not result.succeeded and result.unavailable_reason != "not_signed_in":
        return False

    def publish() -> bool:
        if generation != codex_login_owner(codex_home=home, credentials_manager=manager):
            return False
        # A WHAM refusal clears display windows, but isn't a reason to retry the credential borrow.
        record_codex_windows(
            scope,
            result.codex_windows or {},
            plan=result.plan,
            now=result.observed_at or now,
            preserve_newer=True,
        )
        if allowance_refresh is not None:
            allowance_refresh.publish()
        return result.succeeded

    return await run_blocking_until_complete(publish)
