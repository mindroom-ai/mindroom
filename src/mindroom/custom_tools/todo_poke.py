"""Native scanner that wakes idle agents with actionable assigned todos.

Ad-hoc team activity outside configured team bots is not visible to idle checks and can result in one extra serialized turn.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from mindroom.constants import AGENT_NAME_PATTERN
from mindroom.custom_tools.todo_state import (
    PRIORITY_ORDER,
    TERMINAL_STATUSES,
    NoWriteResult,
    TodoItemSnapshot,
    is_actionable,
    locked_update_json,
    no_write,
    parse_todo_item,
    read_json,
    require_string,
    todo_turn_restrictions_fields,
)
from mindroom.logging_config import get_logger
from mindroom.turn_restrictions import TurnRestrictions

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)

__all__ = [
    "MessageCursor",
    "ThreadHumanActivity",
    "TodoPokeDeliveryUnavailableError",
    "TodoPokeDeps",
    "TodoPokePolicy",
    "TodoPokeRequesterKind",
    "TodoPokeWorker",
    "scan_todo_pokes",
    "todo_poke_policy",
]

type MessageCursor = tuple[int, str]
type _SuppressedThreadsQuery = Callable[[str, tuple[str, ...]], Awaitable[frozenset[str | None] | None]]
type _ThreadActivityQuery = Callable[
    [str, str, str | None, str | None, int],
    Awaitable[ThreadHumanActivity | None],
]
type _TodoPokeSender = Callable[
    [str, str, str, str | None, str | None, Mapping[str, Any], TurnRestrictions],
    Awaitable[str | None],
]
type _StateWarningKey = tuple[str, str]

_POKE_STATE_FILENAME = "poke_state.json"
_VISIBLE_ITEM_LIMIT = 5
_MARKDOWN_PROSE_ESCAPE_RE = re.compile(r"([\\`*_\[\]~<>&$])")
_LEADING_BLOCK_MARKER_RE = re.compile(r"^([+-](?=\s|$)|#(?=#{0,5}(?:\s|$)))")
_LEADING_ORDERED_LIST_RE = re.compile(r"^(\d+)([.)])(?=\s|$)")


class TodoPokeDeliveryUnavailableError(RuntimeError):
    """Signal that the runtime could not attempt a todo poke delivery."""


class TodoPokeRequesterKind(Enum):
    """Authority a todo poke may use for the requester recorded on an item."""

    HUMAN = "human"
    INTERNAL = "internal"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class TodoPokePolicy:
    """Timing and delivery limits for native todo pokes."""

    interval_seconds: float = 120
    cooldown_seconds: float = 300
    quiet_seconds: float = 300
    max_pokes_per_scan: int = 3


@dataclass(frozen=True, slots=True)
class ThreadHumanActivity:
    """Positions of the latest admitted human message and the previous poke, when visible locally."""

    latest_human_cursor: MessageCursor | None
    poke_cursor: MessageCursor | None = None


@dataclass(frozen=True, slots=True)
class TodoPokeDeps:
    """Runtime collaborators injected into the todo poke scanner."""

    state_root: Path
    suppressed_threads_query: _SuppressedThreadsQuery
    thread_activity_query: _ThreadActivityQuery
    idle_check: Callable[[str], bool]
    sender: _TodoPokeSender
    requester_kind: Callable[[str, str, str], TodoPokeRequesterKind]
    clock: Callable[[], datetime]


@dataclass(frozen=True, slots=True)
class _TodoThreadSnapshot:
    source_path: Path
    room_id: str
    thread_id: str | None
    items: tuple[TodoItemSnapshot, ...]
    actionable_item_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class _TodoSnapshotBatch:
    snapshots: tuple[_TodoThreadSnapshot, ...]
    had_io_failure: bool


@dataclass(frozen=True, slots=True)
class _TodoPokeScope:
    assigned_agent: str
    # The human this poke acts for, or None when it runs as the assignee's own internal turn.
    requester_id: str | None
    room_id: str
    thread_id: str | None
    actionable_items: tuple[TodoItemSnapshot, ...]
    turn_restrictions: TurnRestrictions
    latest_actionable_update: datetime
    fingerprint: str
    actionable_fingerprints: frozenset[str]
    snapshot: _TodoThreadSnapshot

    @property
    def legacy_fingerprint(self) -> str:
        """Compute the old-format fingerprint only when comparing a legacy record."""
        return _legacy_fingerprint(self.snapshot, self.actionable_items)


@dataclass(frozen=True, slots=True)
class _PokeRecord:
    """Dedup state for one scope, from its last send attempt and last successful delivery."""

    last_poked_at: float
    last_fingerprint: str
    last_actionable_fingerprints: frozenset[str] | None = None
    last_delivered_at: float | None = None
    last_poke_event_id: str | None = None
    last_human_cursor: MessageCursor | None = None
    is_legacy: bool = False


type _PokeCandidate = tuple[_TodoPokeScope, _PokeRecord | None, ThreadHumanActivity]


def _env_seconds(
    runtime_paths: RuntimePaths,
    name: str,
    default: float,
    *,
    minimum_enabled_seconds: float = 0,
) -> float:
    raw_value = runtime_paths.env_value(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError:
        logger.warning("todo_poke_env_value_invalid", env_name=name, value=raw_value, default=default)
        return default
    if value < 0 or not math.isfinite(value) or 0 < value < minimum_enabled_seconds:
        logger.warning("todo_poke_env_value_invalid", env_name=name, value=raw_value, default=default)
        return default
    return value


def todo_poke_policy(runtime_paths: RuntimePaths) -> TodoPokePolicy:
    """Build the todo poke policy from runtime-scoped environment values."""
    defaults = TodoPokePolicy()
    return TodoPokePolicy(
        interval_seconds=_env_seconds(
            runtime_paths,
            "MINDROOM_TODO_POKE_INTERVAL_SECONDS",
            defaults.interval_seconds,
            minimum_enabled_seconds=1,
        ),
        quiet_seconds=_env_seconds(
            runtime_paths,
            "MINDROOM_TODO_POKE_QUIET_SECONDS",
            defaults.quiet_seconds,
        ),
    )


def _warn_state_once(
    event: str,
    source_path: Path,
    error: str,
    seen_warning_keys: set[_StateWarningKey],
    **context: object,
) -> None:
    warning_key = (str(source_path), error)
    if warning_key in seen_warning_keys:
        return
    seen_warning_keys.add(warning_key)
    logger.warning(event, path=str(source_path), error=error, **context)


def _parse_thread_snapshot(
    data: object,
    source_path: Path,
    seen_warning_keys: set[_StateWarningKey],
) -> _TodoThreadSnapshot:
    if not isinstance(data, dict):
        msg = "todo state must be an object"
        raise TypeError(msg)
    thread_data = cast("dict[str, Any]", data)

    room_id = require_string(thread_data, "room_id")
    stored_thread_id = require_string(thread_data, "thread_id")
    thread_id = None if stored_thread_id == "main" else stored_thread_id
    raw_items = thread_data.get("items")
    if not isinstance(raw_items, list):
        msg = "items must be a list"
        raise TypeError(msg)

    parsed_items: list[TodoItemSnapshot] = []
    item_ids: set[str] = set()
    skipped_item_ids: set[str] = set()
    for index, raw_item in enumerate(raw_items):
        try:
            item = parse_todo_item(raw_item)
        except (TypeError, ValueError) as exc:
            if isinstance(raw_item, dict):
                skipped_item_id = cast("dict[str, Any]", raw_item).get("id")
                if isinstance(skipped_item_id, str) and skipped_item_id:
                    skipped_item_ids.add(skipped_item_id)
            _warn_state_once(
                "todo_poke_item_skipped",
                source_path,
                str(exc),
                seen_warning_keys,
                item_index=index,
            )
            continue
        if item.item_id in item_ids:
            skipped_item_ids.add(item.item_id)
            _warn_state_once(
                "todo_poke_item_skipped",
                source_path,
                f"duplicate todo item id: {item.item_id}",
                seen_warning_keys,
                item_index=index,
            )
            continue
        parsed_items.append(item)
        item_ids.add(item.item_id)
    items = tuple(parsed_items)

    items_by_id = {
        item.item_id: {
            "status": item.status,
            "depends_on": item.depends_on,
        }
        for item in items
    }
    # Scanner snapshots keep dependents blocked when their persisted dependency was skipped or is missing.
    actionable_item_ids = frozenset(
        item.item_id
        for item in items
        if not skipped_item_ids.intersection(item.depends_on)
        and all(dependency_id in items_by_id for dependency_id in item.depends_on)
        and is_actionable(items_by_id[item.item_id], items_by_id)
    )
    return _TodoThreadSnapshot(
        source_path=source_path,
        room_id=room_id,
        thread_id=thread_id,
        items=items,
        actionable_item_ids=actionable_item_ids,
    )


def _read_thread_snapshots(
    todo_root: Path,
    seen_warning_keys: set[_StateWarningKey],
) -> _TodoSnapshotBatch:
    threads_root = todo_root / "threads"
    # Enumerate explicitly: Path.glob would swallow enumeration OSErrors and report an empty store,
    # which downstream pruning would treat as "all scopes completed" and wipe the dedup state.
    try:
        thread_dirs = sorted(entry for entry in threads_root.iterdir() if entry.is_dir())
    except FileNotFoundError:
        return _TodoSnapshotBatch((), had_io_failure=False)
    except OSError as exc:
        _warn_state_once("todo_poke_state_dir_unreadable", threads_root, str(exc), seen_warning_keys)
        return _TodoSnapshotBatch((), had_io_failure=True)

    snapshots: list[_TodoThreadSnapshot] = []
    had_io_failure = False
    for path in (thread_dir / "todos.json" for thread_dir in thread_dirs):
        try:
            snapshot = _parse_thread_snapshot(read_json(path), path, seen_warning_keys)
        except OSError as exc:
            _warn_state_once("todo_poke_state_file_skipped", path, str(exc), seen_warning_keys)
            had_io_failure = True
        except (TypeError, ValueError) as exc:
            _warn_state_once("todo_poke_state_file_skipped", path, str(exc), seen_warning_keys)
        else:
            snapshots.append(snapshot)
    return _TodoSnapshotBatch(tuple(snapshots), had_io_failure)


def _serialized_items(actionable_items: tuple[TodoItemSnapshot, ...]) -> list[dict[str, Any]]:
    return [
        {
            "id": item.item_id,
            "title": item.title,
            "priority": item.priority,
            "depends_on": sorted(item.depends_on),
            "assigned_agent": item.assigned_agent,
            "updated_at": item.updated_at.isoformat(),
            **todo_turn_restrictions_fields(item.turn_restrictions),
        }
        for item in sorted(actionable_items, key=lambda item: item.item_id)
    ]


def _hash_fingerprint(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


# LEGACY_COMPAT: Todo poke records with thread-wide fingerprints and no separate delivery time.
# Legacy format: A nonempty last_fingerprint includes thread counts and the record has no last_delivered_at key.
# Last legacy release: v2026.12.85 (latest tagged at implementation); replacement: actionable-only hashes and explicit delivery state.
# Handling: Migrate only exact matches, using the last attempt as the best available delivery baseline and leaving both cursors unset. A mismatch stays eligible because a failed send could have advanced the attempt time without delivering the work.
# Coverage: tests/test_todo_poke.py::test_legacy_poke_adopts_current_work_and_keeps_delivery_boundary,
# tests/test_todo_poke.py::test_legacy_failed_send_keeps_undelivered_work_eligible,
# tests/test_todo_poke.py::test_legacy_poke_leaves_newly_unblocked_work_eligible.
def _legacy_fingerprint(snapshot: _TodoThreadSnapshot, actionable_items: tuple[TodoItemSnapshot, ...]) -> str:
    return _hash_fingerprint(
        {
            "items": _serialized_items(actionable_items),
            "thread_total_count": len(snapshot.items),
            "thread_terminal_count": sum(item.status in TERMINAL_STATUSES for item in snapshot.items),
        },
    )


def _poke_scopes(
    snapshots: tuple[_TodoThreadSnapshot, ...],
    seen_warning_keys: set[_StateWarningKey],
    requester_kind: Callable[[str, str, str], TodoPokeRequesterKind],
) -> list[_TodoPokeScope]:
    scopes: list[_TodoPokeScope] = []
    classify_requester = cache(requester_kind)
    for snapshot in snapshots:
        items_by_owner: dict[tuple[str, str | None], list[TodoItemSnapshot]] = {}
        for item in snapshot.items:
            if item.item_id not in snapshot.actionable_item_ids or not item.assigned_agent:
                continue
            if AGENT_NAME_PATTERN.fullmatch(item.assigned_agent) is None:
                _warn_state_once(
                    "todo_poke_assignee_skipped",
                    snapshot.source_path,
                    f"invalid assigned_agent: {item.assigned_agent}",
                    seen_warning_keys,
                    item_id=item.item_id,
                    assigned_agent=item.assigned_agent,
                )
                continue
            # Work nobody is recorded as writing could come from a human the assignee refuses.
            if item.requester_id is None:
                _warn_state_once(
                    "todo_poke_requester_unrecorded",
                    snapshot.source_path,
                    f"todo {item.item_id} has no recorded requester",
                    seen_warning_keys,
                    item_id=item.item_id,
                    assigned_agent=item.assigned_agent,
                )
                continue
            kind = classify_requester(item.requester_id, item.assigned_agent, snapshot.room_id)
            if kind is TodoPokeRequesterKind.REFUSED:
                _warn_state_once(
                    "todo_poke_requester_refused",
                    snapshot.source_path,
                    f"{item.assigned_agent} may not currently act for requester {item.requester_id}",
                    seen_warning_keys,
                    item_id=item.item_id,
                    assigned_agent=item.assigned_agent,
                )
                continue
            # A human's work pokes as that human so the assignee applies its access policy to them.
            # Work from internal senders shares one poke as the assignee's own turn.
            poke_requester = item.requester_id if kind is TodoPokeRequesterKind.HUMAN else None
            items_by_owner.setdefault((item.assigned_agent, poke_requester), []).append(item)

        for assigned_agent, requester_id in sorted(items_by_owner, key=lambda owner: (owner[0], owner[1] or "")):
            actionable_items = tuple(items_by_owner[assigned_agent, requester_id])
            serialized_items = _serialized_items(actionable_items)
            scopes.append(
                _TodoPokeScope(
                    assigned_agent=assigned_agent,
                    requester_id=requester_id,
                    room_id=snapshot.room_id,
                    thread_id=snapshot.thread_id,
                    actionable_items=actionable_items,
                    turn_restrictions=TurnRestrictions.combine(item.turn_restrictions for item in actionable_items),
                    latest_actionable_update=max(item.updated_at for item in actionable_items),
                    fingerprint=_hash_fingerprint({"items": serialized_items}),
                    actionable_fingerprints=frozenset(_hash_fingerprint(item) for item in serialized_items),
                    snapshot=snapshot,
                ),
            )
    return scopes


def _scope_key(scope: _TodoPokeScope) -> str:
    # poke_state.json persists this key, so a new encoding would re-poke unchanged work once after an upgrade.
    # Internal scopes have written this three-part form since todo pokes shipped; it is the current format, not a legacy one.
    key: list[str | None] = [scope.assigned_agent, scope.room_id, scope.thread_id]
    if scope.requester_id is not None:
        key.append(scope.requester_id)
    return json.dumps(key, separators=(",", ":"))


def _record_timestamp(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds * 1000) else None


def _poke_record(state: Mapping[str, Any], scope: _TodoPokeScope) -> _PokeRecord | None:
    scopes = state.get("scopes")
    raw_record = scopes.get(_scope_key(scope)) if isinstance(scopes, dict) else None
    if not isinstance(raw_record, dict):
        return None
    last_poked_at = _record_timestamp(raw_record.get("last_poked_at"))
    last_fingerprint = raw_record.get("last_fingerprint")
    if last_poked_at is None or not isinstance(last_fingerprint, str):
        return None
    if "last_delivered_at" not in raw_record and last_fingerprint:
        return _PokeRecord(last_poked_at, last_fingerprint, last_delivered_at=last_poked_at, is_legacy=True)

    # LEGACY_COMPAT: Todo poke records with no per-item fingerprint list.
    # Legacy format: A poke_state.json record without last_actionable_fingerprints.
    # Last legacy release: v2026.12.99 (latest tagged at implementation); replacement: unreleased per-item hashes.
    # Handling: Use the overall hash alone until the next successful delivery records the individual items.
    # Coverage: tests/test_todo_poke.py::test_existing_poke_fingerprint_still_matches_until_actionable_denials_change.
    raw_actionable_fingerprints = raw_record.get("last_actionable_fingerprints")
    invalid_fingerprints = "last_actionable_fingerprints" in raw_record and not (
        isinstance(raw_actionable_fingerprints, list)
        and all(isinstance(value, str) for value in raw_actionable_fingerprints)
    )

    raw_delivered_at = raw_record.get("last_delivered_at")
    last_delivered_at = _record_timestamp(raw_delivered_at)
    event_id = raw_record.get("last_poke_event_id")
    if (
        invalid_fingerprints
        or (raw_delivered_at is not None and last_delivered_at is None)
        or (event_id is not None and (not isinstance(event_id, str) or not event_id))
    ):
        return None
    raw_cursor = raw_record.get("last_human_cursor")
    cursor = None
    if raw_cursor is not None:
        if not (
            isinstance(raw_cursor, list)
            and len(raw_cursor) == 2
            and type(raw_cursor[0]) is int
            and isinstance(raw_cursor[1], str)
            and raw_cursor[1]
        ):
            return None
        cursor = (raw_cursor[0], raw_cursor[1])
    return _PokeRecord(
        last_poked_at=last_poked_at,
        last_fingerprint=last_fingerprint,
        last_actionable_fingerprints=(
            frozenset(raw_actionable_fingerprints) if isinstance(raw_actionable_fingerprints, list) else None
        ),
        last_delivered_at=last_delivered_at,
        last_poke_event_id=event_id,
        last_human_cursor=cursor,
    )


def _read_poke_state(todo_root: Path) -> dict[str, Any]:
    path = todo_root / _POKE_STATE_FILENAME
    try:
        raw_state: object = read_json(path)
    except ValueError as exc:
        logger.warning("todo_poke_dedup_state_reset", path=str(path), error=str(exc))
        return {}
    if not isinstance(raw_state, dict):
        logger.warning("todo_poke_dedup_state_reset", path=str(path), error="state root must be an object")
        return {}
    return raw_state


def _prune_poke_state(todo_root: Path, active_scope_keys: frozenset[str]) -> None:
    path = todo_root / _POKE_STATE_FILENAME
    if not path.exists():
        return

    def update(data: dict[str, Any]) -> NoWriteResult | None:
        scopes = data.get("scopes")
        if not isinstance(scopes, dict):
            data["scopes"] = {}
            return None
        stale_keys = scopes.keys() - active_scope_keys
        if not stale_keys:
            return no_write(None)
        for key in stale_keys:
            del scopes[key]
        return None

    locked_update_json(path, update, recover_invalid=True)


def _persist_poke(todo_root: Path, scope: _TodoPokeScope, record: _PokeRecord) -> None:
    path = todo_root / _POKE_STATE_FILENAME

    def update(data: dict[str, Any]) -> None:
        scopes = data.setdefault("scopes", {})
        if not isinstance(scopes, dict):
            msg = "todo poke scopes state must be an object"
            raise TypeError(msg)
        payload: dict[str, object] = {
            "last_poked_at": record.last_poked_at,
            "last_fingerprint": record.last_fingerprint,
            "last_delivered_at": record.last_delivered_at,
            "last_poke_event_id": record.last_poke_event_id,
            "last_human_cursor": list(record.last_human_cursor) if record.last_human_cursor is not None else None,
        }
        if record.last_actionable_fingerprints is not None:
            payload["last_actionable_fingerprints"] = sorted(record.last_actionable_fingerprints)
        scopes[_scope_key(scope)] = payload

    locked_update_json(path, update, recover_invalid=True)


async def _try_persist_poke(
    todo_root: Path,
    scope: _TodoPokeScope,
    record: _PokeRecord,
) -> None:
    try:
        await asyncio.to_thread(_persist_poke, todo_root, scope, record)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning(
            "todo_poke_persistence_failed",
            assigned_agent=scope.assigned_agent,
            room_id=scope.room_id,
            thread_id=scope.thread_id,
            error=str(exc),
            exc_info=True,
        )


def _literal_code_text(text: str) -> str:
    safe_text = " ".join(text.split()).replace("@", "@\u200b")
    fence = "`"
    while fence in safe_text:
        fence += "`"
    if safe_text.startswith("`") or safe_text.endswith("`"):
        safe_text = f" {safe_text} "
    return f"{fence}{safe_text}{fence}"


def _escape_markdown_prose(text: str) -> str:
    safe_text = " ".join(text.split()).replace("@", "@\u200b")
    escaped = _MARKDOWN_PROSE_ESCAPE_RE.sub(r"\\\1", safe_text)
    escaped = _LEADING_BLOCK_MARKER_RE.sub(r"\\\1", escaped)
    return _LEADING_ORDERED_LIST_RE.sub(r"\1\\\2", escaped)


def _ordered_actionable_items(scope: _TodoPokeScope) -> list[TodoItemSnapshot]:
    return sorted(
        scope.actionable_items,
        key=lambda item: (PRIORITY_ORDER[item.priority], item.item_id),
    )


def _build_poke_metadata(scope: _TodoPokeScope) -> dict[str, Any]:
    ordered_items = _ordered_actionable_items(scope)
    return {
        "version": 1,
        "assigned_agent": scope.assigned_agent,
        "items": [
            {
                "id": item.item_id,
                "title": " ".join(item.title.split()),
                "priority": item.priority,
            }
            for item in ordered_items[:_VISIBLE_ITEM_LIMIT]
        ],
        "total_count": len(ordered_items),
    }


def _format_poke_message(scope: _TodoPokeScope) -> str:
    ordered_items = _ordered_actionable_items(scope)
    total_count = len(ordered_items)
    header = (
        f"@{scope.assigned_agent} **1 todo ready** — continue with this actionable item "
        "(mark blocked items `waiting`; unchanged items won't be poked again until they change or a human replies):"
        if total_count == 1
        else f"@{scope.assigned_agent} **{total_count} todos ready** — continue with these actionable items "
        "(mark blocked items `waiting`; unchanged items won't be poked again until they change or a human replies):"
    )
    lines = [header]
    lines.extend(
        f"- {_escape_markdown_prose(item.title)} — {item.priority.capitalize()} · {_literal_code_text(item.item_id)}"
        for item in ordered_items[:_VISIBLE_ITEM_LIMIT]
    )
    remaining = total_count - _VISIBLE_ITEM_LIMIT
    if remaining > 0:
        item_word = "item" if remaining == 1 else "items"
        lines.append(f"- …and {remaining} more actionable {item_word}.")
    return "\n".join(lines)


def _period_elapsed(now_timestamp: float, previous_timestamp: float, period_seconds: float) -> bool:
    elapsed_seconds = now_timestamp - previous_timestamp
    # Future skew beyond the period is not a trustworthy activity signal.
    return elapsed_seconds >= period_seconds or elapsed_seconds <= -period_seconds


def _has_new_human_message(previous: _PokeRecord, activity: ThreadHumanActivity) -> bool:
    latest = activity.latest_human_cursor
    if latest is None:
        return False
    baselines = [cursor for cursor in (previous.last_human_cursor, activity.poke_cursor) if cursor is not None]
    if baselines:
        return latest > max(baselines)
    return previous.last_delivered_at is not None and latest[0] > int(previous.last_delivered_at * 1000)


def _activity_since_ts_ms(previous: _PokeRecord | None, quiet_start_ms: int) -> int:
    if previous is None or previous.last_delivered_at is None:
        return quiet_start_ms
    since_ts_ms = min(quiet_start_ms, int(previous.last_delivered_at * 1000))
    if previous.last_human_cursor is not None:
        return min(since_ts_ms, previous.last_human_cursor[0])
    return since_ts_ms


async def _eligible_pokes(
    scopes: list[_TodoPokeScope],
    poke_state: Mapping[str, Any],
    session_poke_records: Mapping[str, _PokeRecord],
    policy: TodoPokePolicy,
    deps: TodoPokeDeps,
    now: float,
) -> list[_PokeCandidate]:
    candidates: list[_PokeCandidate] = []
    activities: dict[tuple[str, str, str | None, str | None, int], ThreadHumanActivity | None] = {}
    for scope in scopes:
        if not (
            _period_elapsed(now, scope.latest_actionable_update.timestamp(), policy.quiet_seconds)
            and deps.idle_check(scope.assigned_agent)
        ):
            continue
        previous = session_poke_records.get(_scope_key(scope)) or _poke_record(poke_state, scope)
        if previous is not None and not _period_elapsed(now, previous.last_poked_at, policy.cooldown_seconds):
            continue

        event_id = previous.last_poke_event_id if previous is not None else None
        quiet_start_ms = int((now - policy.quiet_seconds) * 1000)
        since_ts_ms = _activity_since_ts_ms(previous, quiet_start_ms)
        activity_key = (scope.assigned_agent, scope.room_id, scope.thread_id, event_id, since_ts_ms)
        if activity_key not in activities:
            try:
                activities[activity_key] = await deps.thread_activity_query(*activity_key)
            except Exception:
                logger.warning(
                    "todo_poke_activity_query_failed",
                    assigned_agent=scope.assigned_agent,
                    room_id=scope.room_id,
                    thread_id=scope.thread_id,
                    exc_info=True,
                )
                activities[activity_key] = None
        activity = activities[activity_key]
        if activity is None:
            continue
        latest = activity.latest_human_cursor
        if latest is not None and not _period_elapsed(now, latest[0] / 1000, policy.quiet_seconds):
            continue
        # Removing work from a scope is not a new wake-up, even if it changes the poke's aggregate denials.
        if (
            previous is not None
            and (
                previous.last_fingerprint == scope.fingerprint
                or (
                    previous.last_actionable_fingerprints is not None
                    and scope.actionable_fingerprints <= previous.last_actionable_fingerprints
                )
            )
            and not _has_new_human_message(previous, activity)
        ):
            continue
        candidates.append((scope, previous, activity))
    return candidates


async def _suppressed_threads_by_room(
    candidates: list[_PokeCandidate],
    suppressed_threads_query: _SuppressedThreadsQuery,
) -> dict[str, frozenset[str | None]]:
    names_by_room: dict[str, set[str]] = {}
    for scope, _, _ in candidates:
        names_by_room.setdefault(scope.room_id, set()).add(scope.assigned_agent)

    suppressed_by_room: dict[str, frozenset[str | None]] = {}
    for room_id, agent_names in sorted(names_by_room.items()):
        try:
            suppressed = await suppressed_threads_query(room_id, tuple(sorted(agent_names)))
        except Exception:
            logger.warning("todo_poke_room_state_query_failed", room_id=room_id, exc_info=True)
            continue
        if suppressed is None:
            logger.debug("todo_poke_scan_skipped_runtime_unavailable", room_id=room_id)
            continue
        suppressed_by_room[room_id] = suppressed
    return suppressed_by_room


async def _deliver_pokes(
    candidates: list[_PokeCandidate],
    suppressed_by_room: Mapping[str, frozenset[str | None]],
    policy: TodoPokePolicy,
    deps: TodoPokeDeps,
    session_poke_records: dict[str, _PokeRecord],
) -> int:
    delivered = 0
    attempts = 0
    poked_agents: set[str] = set()
    for scope, previous, activity in candidates:
        if attempts >= policy.max_pokes_per_scan:
            break
        suppressed = suppressed_by_room.get(scope.room_id)
        if suppressed is None or scope.thread_id in suppressed:
            continue
        if scope.assigned_agent in poked_agents or not deps.idle_check(scope.assigned_agent):
            continue

        try:
            event_id = await deps.sender(
                scope.assigned_agent,
                scope.room_id,
                _format_poke_message(scope),
                scope.thread_id,
                scope.requester_id,
                _build_poke_metadata(scope),
                scope.turn_restrictions,
            )
        except TodoPokeDeliveryUnavailableError:
            logger.debug(
                "todo_poke_delivery_skipped_runtime_unavailable",
                assigned_agent=scope.assigned_agent,
                room_id=scope.room_id,
            )
            continue
        attempts += 1
        outcome_timestamp = deps.clock().astimezone(UTC).timestamp()
        if event_id is None:
            # Failure advances the cooldown without consuming the change that allowed this attempt.
            record = replace(
                previous or _PokeRecord(outcome_timestamp, "", last_actionable_fingerprints=frozenset()),
                last_poked_at=outcome_timestamp,
                is_legacy=False,
            )
        else:
            record = _PokeRecord(
                last_poked_at=outcome_timestamp,
                last_fingerprint=scope.fingerprint,
                last_actionable_fingerprints=scope.actionable_fingerprints,
                last_delivered_at=outcome_timestamp,
                last_poke_event_id=event_id,
                last_human_cursor=activity.latest_human_cursor,
            )
            poked_agents.add(scope.assigned_agent)
            delivered += 1
        session_poke_records[_scope_key(scope)] = record
        await _try_persist_poke(deps.state_root, scope, record)
    return delivered


async def scan_todo_pokes(
    policy: TodoPokePolicy,
    deps: TodoPokeDeps,
    *,
    session_poke_records: dict[str, _PokeRecord] | None = None,
    seen_warning_keys: set[_StateWarningKey] | None = None,
) -> int:
    """Scan native todo state once and return the number of delivered pokes."""
    remembered_pokes = session_poke_records if session_poke_records is not None else {}
    remembered_warnings = seen_warning_keys if seen_warning_keys is not None else set()
    todo_root = deps.state_root
    snapshot_batch = await asyncio.to_thread(_read_thread_snapshots, todo_root, remembered_warnings)
    try:
        all_scopes = _poke_scopes(snapshot_batch.snapshots, remembered_warnings, deps.requester_kind)
    except TodoPokeDeliveryUnavailableError:
        logger.debug("todo_poke_scan_skipped_runtime_unavailable")
        return 0
    active_scope_keys = frozenset(_scope_key(scope) for scope in all_scopes)
    if not snapshot_batch.had_io_failure:
        for stale_scope_key in remembered_pokes.keys() - active_scope_keys:
            del remembered_pokes[stale_scope_key]
        await asyncio.to_thread(_prune_poke_state, todo_root, active_scope_keys)
    try:
        poke_state = await asyncio.to_thread(_read_poke_state, todo_root)
    except OSError as exc:
        logger.warning(
            "todo_poke_dedup_state_unavailable",
            path=str(todo_root / _POKE_STATE_FILENAME),
            error=str(exc),
        )
        return 0

    for scope in all_scopes:
        scope_key = _scope_key(scope)
        previous = remembered_pokes.get(scope_key) or _poke_record(poke_state, scope)
        if previous is not None and previous.is_legacy and previous.last_fingerprint == scope.legacy_fingerprint:
            migrated = _PokeRecord(
                last_poked_at=previous.last_poked_at,
                last_fingerprint=scope.fingerprint,
                last_delivered_at=previous.last_poked_at,
            )
            remembered_pokes[scope_key] = migrated
            await _try_persist_poke(todo_root, scope, migrated)

    now_timestamp = deps.clock().astimezone(UTC).timestamp()
    candidates = await _eligible_pokes(all_scopes, poke_state, remembered_pokes, policy, deps, now_timestamp)
    suppressed_by_room = await _suppressed_threads_by_room(candidates, deps.suppressed_threads_query)
    return await _deliver_pokes(candidates, suppressed_by_room, policy, deps, remembered_pokes)


@dataclass
class TodoPokeWorker:
    """Sleep-first background loop for native todo scans."""

    policy: TodoPokePolicy
    deps: TodoPokeDeps
    _stop_event: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _session_poke_records: dict[str, _PokeRecord] = field(default_factory=dict, init=False)
    _seen_warning_keys: set[_StateWarningKey] = field(default_factory=set, init=False)

    def stop(self) -> None:
        """Request graceful shutdown of the worker loop."""
        self._stop_event.set()

    async def run(self) -> None:
        """Run todo scans at the configured interval until stopped."""
        if self.policy.interval_seconds <= 0:
            return
        while not self._stop_event.is_set():
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.policy.interval_seconds,
                )
            if self._stop_event.is_set():
                return
            try:
                await scan_todo_pokes(
                    self.policy,
                    self.deps,
                    session_poke_records=self._session_poke_records,
                    seen_warning_keys=self._seen_warning_keys,
                )
            except Exception:
                logger.exception("todo_poke_scan_failed")
