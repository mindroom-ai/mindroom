"""Chat clients' client-wide and room-scoped read and owner-only toggle/delete API for triggers."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass
from functools import partial
from itertools import batched
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from pydantic import BaseModel, ConfigDict, StrictBool

from mindroom.api.app_state import app_state, notify_reactive_event_loop
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.api.room_reads import read_in_room
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.event_sources import EventSourceContext, EventSourceRegistry, delivery_pause_reason
from mindroom.external_triggers.store import ExternalTriggerRecord, ExternalTriggerStore, ExternalTriggerStoreError
from mindroom.matrix.state import resolve_room_id
from mindroom.plugin_http import ClientUser, client_rooms, require_client_user, require_room_member
from mindroom.reactive_triggers.management import (
    EXPIRED_TRIGGER_REENABLE_ERROR,
    TriggerRecord,
    can_view_reactive_trigger,
    delete_trigger_sync,
    effective_trigger_state,
    get_trigger_record,
    is_trigger_owner,
    read_thread_tag_present,
    set_trigger_enabled_sync,
)
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    ScriptCheckSourceSpec,
    SourceType,
    ThreadTagSourceSpec,
)
from mindroom.reactive_triggers.script_check import check_script_check_access
from mindroom.reactive_triggers.store import (
    ReactiveTriggerLimitError,
    ReactiveTriggerStore,
    ReactiveTriggerStoreError,
)
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.room_agent_access import joined_room_members

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterator

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.external_triggers.store import ExternalTriggerTarget
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.reactive_triggers.models import ScriptCheckCheckpoint, TriggerTargetSpec

__all__ = [
    "ScriptCheckSummary",
    "TriggerRow",
    "UpdateRoomTriggerRequest",
    "client_router",
    "delete_room_trigger",
    "list_client_triggers",
    "list_room_triggers",
    "router",
    "update_room_trigger",
]

router = APIRouter(prefix="/api/rooms/{room_id}", tags=["room-triggers"])
client_router = APIRouter(prefix="/api/client", tags=["room-triggers"])

_MAX_CONCURRENT_MEMBERSHIP_CHECKS = 16

_Client = Annotated[ClientUser, Depends(require_client_user)]
_Member = Annotated[ClientUser, Depends(require_room_member)]
_TriggerKind = Literal["webhook", SourceType]
_TriggerRelation = Literal["target", "watch"]
_TriggerThreadMode = Literal["room", "thread", "new_thread", "origin"]


@dataclass(frozen=True)
class _MatchedTrigger:
    record: TriggerRecord
    relation: _TriggerRelation
    target_room_id: str


@dataclass(frozen=True)
class ScriptCheckSummary:
    """Allowlisted script_check metadata for a room trigger row; health fields are owner-only."""

    executing_agent: str
    poll_interval_seconds: int
    source_digest: str
    last_run_at: int | None = None
    consecutive_errors: int | None = None
    auto_wake_count: int | None = None
    last_error_code: str | None = None
    last_error_message: str | None = None


@dataclass(frozen=True)
class TriggerRow:
    """Allowlisted projection of one webhook or reactive trigger for a Matrix room."""

    trigger_id: str
    kind: _TriggerKind
    relation: _TriggerRelation
    description: str
    prompt: str | None
    agent: str | None
    target_room_id: str | None
    target_thread_id: str | None
    thread_mode: _TriggerThreadMode
    reopen_on_fire: bool
    silent: bool
    enabled: bool
    disabled_reason: str | None
    once: bool
    expires_at: int | None
    last_fired_at: int | None
    owner_user_id: str
    can_manage: bool
    script_check: ScriptCheckSummary | None = None
    source_id: str | None = None
    paused_reason: str | None = None
    draft_only: bool = False


class UpdateRoomTriggerRequest(BaseModel):
    """Request body for toggling one trigger's enabled state."""

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool


async def _require_listing_member(request: Request, user: _Client, room_id: Annotated[str, Path()]) -> ClientUser:
    await joined_room_members(request, user.user_id, room_id, for_listing=True)
    return user


_ListingMember = Annotated[ClientUser, Depends(_require_listing_member)]


@router.get("/triggers")
async def list_room_triggers(request: Request, member: _ListingMember, room_id: str) -> dict[str, list[TriggerRow]]:
    """Return triggers targeting or watching ``room_id`` with cross-room watch redaction."""
    rooms = await _list_trigger_rows(request, member.user_id, room_id=room_id)
    return {"triggers": rooms.get(room_id, [])}


@client_router.get("/triggers")
async def list_client_triggers(request: Request, user: _Client) -> dict[str, dict[str, list[TriggerRow]]]:
    """Return visible triggers grouped by joined room, omitting rooms without visible triggers."""
    return {"rooms": await _list_trigger_rows(request, user.user_id)}


async def _list_trigger_rows(
    request: Request,
    user_id: str,
    *,
    room_id: str | None = None,
) -> dict[str, list[TriggerRow]]:
    config, runtime_paths = _require_trigger_runtime(request)
    now = time.time()
    owner_ids = equivalent_requester_ids(user_id, config, runtime_paths)
    event_sources = _event_sources_registry(request)
    reactive_store, matched = await _run_store(
        partial(_load_trigger_matches, runtime_paths, owner_ids, event_sources, room_id, now=now),
    )

    if room_id is None:
        joined_rooms = await _joined_trigger_rooms(request, matched)
        matched = {rid: matched[rid] for rid in joined_rooms}
        joined_targets = matched.keys()
    else:
        watch_targets = dict.fromkeys(
            item.target_room_id
            for item in matched.get(room_id, [])
            if item.relation == "watch" and item.record.owner_user_id not in owner_ids
        )
        joined_targets = set(await client_rooms(request, watch_targets)) if watch_targets else set()

    # A script check can appear in two rooms; read its owner-only health just once.
    script_checks = {
        record.trigger_id: record.rule_uid
        for items in matched.values()
        for item in items
        if isinstance(record := item.record, ReactiveTriggerRecord)
        and record.owner_user_id in owner_ids
        and isinstance(record.source, ScriptCheckSourceSpec)
    }

    def _load_checkpoints() -> dict[str, ScriptCheckCheckpoint | None]:
        return {
            trigger_id: reactive_store.get_script_check_checkpoint(trigger_id, expected_rule_uid=rule_uid)
            for trigger_id, rule_uid in script_checks.items()
        }

    checkpoints = await _run_store(_load_checkpoints) if script_checks else {}
    room_states: dict[str, RoomStateSnapshot | None] = {}

    async def _load_room_state(target_room_id: str) -> RoomStateSnapshot | None:
        if target_room_id not in room_states:
            room_states[target_room_id] = await _read_room_state(request, target_room_id)
        return room_states[target_room_id]

    return {
        rid: [
            _build_trigger_row(
                item,
                now=now,
                can_manage=(can_manage := item.record.owner_user_id in owner_ids),
                joined_target_rooms=joined_targets,
                checkpoint=checkpoints.get(item.record.trigger_id),
                paused_reason=(
                    await _owner_paused_reason(
                        item.record,
                        event_sources=event_sources,
                        target_room_id=item.target_room_id,
                        config=config,
                        runtime_paths=runtime_paths,
                        load_room_state=_load_room_state,
                    )
                    if can_manage
                    else None
                ),
            )
            for item in items
        ]
        for rid, items in matched.items()
    }


def _load_trigger_matches(
    runtime_paths: RuntimePaths,
    owner_ids: set[str],
    event_sources: EventSourceRegistry | None,
    room_id: str | None,
    *,
    now: float,
) -> tuple[ReactiveTriggerStore, dict[str, list[_MatchedTrigger]]]:
    reactive_store = ReactiveTriggerStore(runtime_paths)
    records: list[TriggerRecord] = [
        *ExternalTriggerStore(runtime_paths).list_records(now=int(now)),
        *reactive_store.list_triggers(include_disabled=True),
    ]
    matched: dict[str, list[_MatchedTrigger]] = {}
    for record in records:
        if isinstance(record, ReactiveTriggerRecord) and not can_view_reactive_trigger(
            record,
            owner_ids,
            event_sources=event_sources,
        ):
            continue
        for related_room, item in _match_trigger_rooms(record, runtime_paths):
            if room_id in (None, related_room):
                matched.setdefault(related_room, []).append(item)
    for items in matched.values():
        items.sort(
            key=lambda item: (
                not effective_trigger_state(item.record, now=now)[0],
                item.relation != "target",
                -max(float(item.record.created_at), float(item.record.last_fired_at or 0.0)),
                item.record.trigger_id,
            ),
        )
    return reactive_store, matched


async def _joined_trigger_rooms(request: Request, candidates: Collection[str]) -> list[str]:
    if not candidates:
        # Still distinguish an unbound reader from an empty result, without probing any rooms.
        return await client_rooms(request, ())
    joined: list[str] = []
    for batch in batched(candidates, _MAX_CONCURRENT_MEMBERSHIP_CHECKS, strict=False):
        joined.extend(await client_rooms(request, batch))
    return joined


@router.patch("/triggers/{trigger_id}")
async def update_room_trigger(
    request: Request,
    member: _Member,
    room_id: str,
    trigger_id: str,
    body: UpdateRoomTriggerRequest,
) -> TriggerRow:
    """Enable or disable one trigger belonging to ``room_id``; owner only."""
    config, runtime_paths = _require_trigger_runtime(request)
    now = time.time()
    matched = await _require_owned_room_trigger(request, runtime_paths, config, room_id, trigger_id, member.user_id)
    record = matched.record
    if body.enabled and record.expires_at is not None and now >= record.expires_at:
        raise HTTPException(409, EXPIRED_TRIGGER_REENABLE_ERROR)

    refreshed_tag_present: bool | None = None
    if isinstance(record, ReactiveTriggerRecord) and body.enabled and not record.enabled:
        if isinstance(source := record.source, ThreadTagSourceSpec):
            refreshed_tag_present = await read_in_room(
                request.app,
                resolve_room_id(source.room_id, runtime_paths),
                lambda client: read_thread_tag_present(client, source),
                "Watched thread tags could not be read; try again.",
            )
        elif isinstance(source, ScriptCheckSourceSpec) and (
            failure := check_script_check_access(
                config,
                runtime_paths,
                source.agent,
                require_placement=source.requires_placement,
            )
        ):
            raise HTTPException(409 if failure.category == "placement" else 403, failure.message)

    def _update() -> tuple[TriggerRecord, ScriptCheckCheckpoint | None]:
        result = set_trigger_enabled_sync(
            runtime_paths,
            config,
            trigger_id,
            enabled=body.enabled,
            actor_user_id=member.user_id,
            authorize_reactive=partial(_require_owner, member.user_id, config, runtime_paths),
            refreshed_tag_present=refreshed_tag_present,
        )
        cp = (
            ReactiveTriggerStore(runtime_paths).get_script_check_checkpoint(
                result.trigger_id,
                expected_rule_uid=result.rule_uid,
            )
            if isinstance(result, ReactiveTriggerRecord) and isinstance(result.source, ScriptCheckSourceSpec)
            else None
        )
        return result, cp

    updated, checkpoint = await _run_store(_update)
    if body.enabled and isinstance(updated, ReactiveTriggerRecord):
        notify_reactive_event_loop(request.app, trigger_id=trigger_id)
    paused_reason = await _owner_paused_reason(
        updated,
        event_sources=_event_sources_registry(request),
        target_room_id=matched.target_room_id,
        config=config,
        runtime_paths=runtime_paths,
        load_room_state=partial(_read_room_state, request),
    )
    return _build_trigger_row(
        _MatchedTrigger(updated, matched.relation, matched.target_room_id),
        now=now,
        can_manage=True,
        joined_target_rooms=set(),
        checkpoint=checkpoint,
        paused_reason=paused_reason,
    )


@router.delete("/triggers/{trigger_id}", status_code=204)
async def delete_room_trigger(request: Request, member: _Member, room_id: str, trigger_id: str) -> Response:
    """Delete one trigger belonging to ``room_id``; owner only."""
    config, runtime_paths = _require_trigger_runtime(request)
    # An unreadable rule has no verifiable room association. Leave its cleanup to the owner-scoped tool.
    await _require_owned_room_trigger(request, runtime_paths, config, room_id, trigger_id, member.user_id)
    await _run_store(
        lambda: delete_trigger_sync(
            runtime_paths,
            config,
            trigger_id,
            actor_user_id=member.user_id,
            authorize_reactive=partial(_require_owner, member.user_id, config, runtime_paths),
        ),
    )
    return Response(status_code=204)


def _require_trigger_runtime(request: Request) -> tuple[Config, RuntimePaths]:
    snapshot = bind_current_request_snapshot(request)
    if snapshot.runtime_config is None:
        raise HTTPException(503, "Trigger store is not available.")
    return snapshot.runtime_config, snapshot.runtime_paths


def _require_owner(user_id: str, config: Config, runtime_paths: RuntimePaths, record: TriggerRecord) -> None:
    if not is_trigger_owner(user_id, record.owner_user_id, config, runtime_paths):
        raise HTTPException(403, "Only the trigger owner can manage this trigger.")


async def _run_store[T](call: Callable[[], T]) -> T:
    try:
        return await asyncio.to_thread(call)
    except ReactiveTriggerLimitError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ExternalTriggerStoreError, ReactiveTriggerStoreError, sqlite3.Error, OSError) as exc:
        raise HTTPException(503, "Trigger store is not available.") from exc


def _match_trigger_rooms(record: TriggerRecord, runtime_paths: RuntimePaths) -> Iterator[tuple[str, _MatchedTrigger]]:
    target_room_id = resolve_room_id(record.target.room_id, runtime_paths)
    yield target_room_id, _MatchedTrigger(record, "target", target_room_id)
    if isinstance(record, ReactiveTriggerRecord) and isinstance(
        record.source,
        (RoomMessageSourceSpec, ThreadTagSourceSpec, ScriptCheckSourceSpec),
    ):
        source_room_id = resolve_room_id(record.source.room_id, runtime_paths)
        if source_room_id != target_room_id:
            yield source_room_id, _MatchedTrigger(record, "watch", target_room_id)


def _match_trigger_to_room(record: TriggerRecord, room_id: str, runtime_paths: RuntimePaths) -> _MatchedTrigger | None:
    return next(
        (item for related_room, item in _match_trigger_rooms(record, runtime_paths) if related_room == room_id),
        None,
    )


async def _require_owned_room_trigger(
    request: Request,
    runtime_paths: RuntimePaths,
    config: Config,
    room_id: str,
    trigger_id: str,
    user_id: str,
) -> _MatchedTrigger:
    def _find() -> _MatchedTrigger | None:
        record = get_trigger_record(runtime_paths, trigger_id)
        return None if record is None else _match_trigger_to_room(record, room_id, runtime_paths)

    matched = await _run_store(_find)
    if matched is None or (
        isinstance(matched.record, ReactiveTriggerRecord)
        and not can_view_reactive_trigger(
            matched.record,
            equivalent_requester_ids(user_id, config, runtime_paths),
            event_sources=_event_sources_registry(request),
        )
    ):
        raise HTTPException(404, "Trigger not found in this room.")
    _require_owner(user_id, config, runtime_paths, matched.record)
    return matched


def _thread_mode(target: ExternalTriggerTarget | TriggerTargetSpec) -> _TriggerThreadMode:
    if target.new_thread:
        return "new_thread"
    if target.thread_id == "origin":
        return "origin"
    if target.thread_id is not None:
        return "thread"
    return "room"


def _event_sources_registry(request: Request) -> EventSourceRegistry | None:
    embedded = app_state(request.app).embedded
    return None if embedded is None else embedded.reactive_triggers.event_sources


async def _read_room_state(request: Request, room_id: str) -> RoomStateSnapshot | None:
    reader = app_state(request.app).room_state
    if reader is None:
        return None
    try:
        return await reader(room_id)
    except HTTPException:
        return None


async def _owner_paused_reason(
    record: TriggerRecord,
    *,
    event_sources: EventSourceRegistry | None,
    target_room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    load_room_state: Callable[[str], Awaitable[RoomStateSnapshot | None]],
) -> str | None:
    if event_sources is None or not isinstance(record, ReactiveTriggerRecord):
        return None
    registered = event_sources.for_rule(record)
    if registered is None:
        return None
    ctx = EventSourceContext(
        owner_user_id=record.owner_user_id,
        config=config,
        runtime_paths=runtime_paths,
        target_room_id=target_room_id,
        target_agent=record.target.agent,
        target_room_state=await load_room_state(target_room_id),
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
    )
    return await delivery_pause_reason(registered, ctx, record)


def _build_trigger_row(
    matched: _MatchedTrigger,
    *,
    now: float,
    can_manage: bool,
    joined_target_rooms: Collection[str],
    checkpoint: ScriptCheckCheckpoint | None = None,
    paused_reason: str | None = None,
) -> TriggerRow:
    record = matched.record
    redacted = matched.relation == "watch" and not can_manage and matched.target_room_id not in joined_target_rooms
    target = record.target
    thread_mode = _thread_mode(target)
    target_thread_id = target.thread_id if thread_mode == "thread" else None

    enabled, disabled_reason = effective_trigger_state(record, now=now)
    expires_at = None if record.expires_at is None else int(record.expires_at * 1000)
    script_check: ScriptCheckSummary | None = None
    if isinstance(record, ExternalTriggerRecord):
        kind: _TriggerKind = "webhook"
        prompt: str | None = None
        once = record.delivery_mode == "single_use"
        source_id: str | None = None
    else:
        kind = record.source.source_type
        prompt = None if redacted else record.target.prompt
        once = record.once
        if isinstance(record.source, ScriptCheckSourceSpec) and not redacted:
            health = checkpoint if can_manage else None
            last_run_at = health.last_run_at if health is not None else None
            script_check = ScriptCheckSummary(
                executing_agent=record.source.agent,
                poll_interval_seconds=record.source.poll_interval_seconds,
                source_digest=record.source.source_digest,
                last_run_at=int(last_run_at * 1000) if last_run_at is not None else None,
                consecutive_errors=health.consecutive_errors if health is not None else None,
                auto_wake_count=health.auto_wake_count if health is not None else None,
                last_error_code=health.last_error_code if health is not None else None,
                last_error_message=health.last_error_message if health is not None else None,
            )
        source_id = (
            record.source.source_id if not redacted and isinstance(record.source, ExternalEventSourceSpec) else None
        )

    return TriggerRow(
        trigger_id=record.trigger_id,
        kind=kind,
        relation=matched.relation,
        description="" if redacted else record.description,
        prompt=prompt,
        agent=None if redacted else target.agent,
        target_room_id=None if redacted else matched.target_room_id,
        target_thread_id=None if redacted else target_thread_id,
        thread_mode=thread_mode,
        reopen_on_fire=False if redacted else target.reopen_on_fire,
        silent=not redacted and target.silent,
        draft_only=not redacted and target.draft_only,
        enabled=enabled,
        disabled_reason=disabled_reason,
        once=once,
        expires_at=expires_at,
        last_fired_at=None if record.last_fired_at is None else int(record.last_fired_at * 1000),
        owner_user_id=record.owner_user_id,
        can_manage=can_manage,
        script_check=script_check,
        source_id=source_id,
        paused_reason=paused_reason,
    )
