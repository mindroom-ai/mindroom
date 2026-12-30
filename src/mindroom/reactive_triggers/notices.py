"""Durable, neutral Matrix notice delivery for registered EventSources."""

# ruff: noqa: EM101 - EventSourceNoticeError takes a typed reason code, not a message.

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING
from uuid import uuid4

import nio
from aiohttp import ClientError

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import EXACT_MENTIONS_KEY, HOOK_MESSAGE_RECEIVED_DEPTH_KEY, HOOK_SOURCE_KEY, SKIP_MENTIONS_KEY
from mindroom.matrix.client_delivery import (
    DeliveredMatrixEvent,
    MatrixDeliveryFailure,
    MatrixDeliveryFailureKind,
    prepare_message_content,
    resolve_room_encryption_outcome,
    send_frozen_outcome,
)
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.provenance import FrozenContent, TurnOutput
from mindroom.matrix.reserved_content import validate_plugin_content_keys
from mindroom.matrix.state import resolve_room_id
from mindroom.reactive_triggers.event_sources import (
    EventSourceNoticeError,
    EventSourceNoticeReceipt,
    EventSourceReceiptReadError,
    event_source_hook_source,
)
from mindroom.reactive_triggers.matching import EVENT_SOURCE_NOTICE_KEY
from mindroom.reactive_triggers.script_check import read_owner_joined
from mindroom.reactive_triggers.store import FIRING_RETENTION_SECONDS, ReactiveTriggerStoreError
from mindroom.requester_identity import equivalent_requester_ids, is_human_requester_id, resolve_human_requester_alias
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.room_steward import room_poster
from mindroom.tool_system.plugins import config_plugins
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
    from weakref import WeakValueDictionary

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.event_sources import EventSourceEmitter
    from mindroom.reactive_triggers.store import EventSourceNoticeKey, ReactiveTriggerStore

__all__ = ["EventSourceNoticeLock", "EventSourceNotices"]

_STORE_ERRORS = (sqlite3.Error, ReactiveTriggerStoreError)


class EventSourceNoticeLock(asyncio.Lock):
    """Serialize one notice key without blocking a replacement behind its predecessor."""

    _holder_token: str | None = None

    @asynccontextmanager
    async def for_emitter(self, emitter: EventSourceEmitter) -> AsyncIterator[None]:
        """Queue same-registration callers, but let a replacement lifespan yield and retry later."""
        emitter._require_active()
        if self.locked() and self._holder_token != emitter.token:
            raise EventSourceNoticeError("send_failed", retry=True)
        async with self:
            emitter._require_active()
            self._holder_token = emitter.token
            try:
                yield
            finally:
                self._holder_token = None


@dataclass(frozen=True, slots=True, kw_only=True)
class EventSourceNotices:
    """Handlers bound to one runtime's notice ledger and Matrix room posters."""

    store: ReactiveTriggerStore | None
    config_provider: Callable[[], Config]
    runtime_paths: RuntimePaths
    bots: Callable[[], Mapping[str, AgentBot]]
    locks: WeakValueDictionary[EventSourceNoticeKey, EventSourceNoticeLock]
    prune_if_idle: Callable[[], Awaitable[None]]

    async def deliver(
        self,
        emitter: EventSourceEmitter,
        *,
        owner_user_id: str,
        room_id: str,
        event_id: str,
        text: str,
        thread_id: str | None,
        content: Mapping[str, object],
    ) -> str:
        """Reserve and deliver one notice, or reconcile a prior attempt without changing its payload."""
        try:
            await self.prune_if_idle()
            while True:
                outcome = await self._deliver_for_current_config(
                    emitter,
                    owner_user_id=owner_user_id,
                    room_id=room_id,
                    event_id=event_id,
                    text=text,
                    thread_id=thread_id,
                    content=content,
                )
                if outcome is not None:
                    return outcome
        except _STORE_ERRORS as exc:
            raise EventSourceNoticeError("store_unavailable", retry=True) from exc

    async def _deliver_for_current_config(
        self,
        emitter: EventSourceEmitter,
        *,
        owner_user_id: str,
        room_id: str,
        event_id: str,
        text: str,
        thread_id: str | None,
        content: Mapping[str, object],
    ) -> str | None:
        """Return None when a reload requires looking up the key again under a new alias scope."""
        registration = emitter._require_active()
        config = self.config_provider()
        key = self._key(emitter.source_id, owner_user_id, room_id, event_id, config)
        owners = equivalent_requester_ids(key[1], config, self.runtime_paths)
        plugins = config_plugins(config, self.runtime_paths)
        owner_plugin = registration.owner_plugin
        extra = validate_plugin_content_keys(content)
        canonical = json.dumps(
            {"text": text, "thread_id": thread_id, "content": extra},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        digest = sha256(canonical.encode()).hexdigest()
        store = self.store
        if store is None:
            raise EventSourceNoticeError("store_unavailable", retry=True)

        _, owner, room, event = key
        lock = self.locks.setdefault(key, EventSourceNoticeLock())
        async with lock.for_emitter(emitter):
            row = await asyncio.to_thread(store.get_event_source_notice, key, owners, owner_plugin)
            while config is self.config_provider():
                emitter._require_active()
                if row is not None and row["payload_digest"] != digest:
                    raise EventSourceNoticeError("payload_conflict", retry=False)
                if row is not None and row["status"] == "delivered":
                    return row["matrix_event_id"]
                # Current plugin reservations apply to Matrix writes, not delivered retries.
                validate_plugin_content_keys(extra, plugins.reserved_namespaces_except(owner_plugin))
                async with self._admitted_poster(emitter, owner, room, config, row) as (poster, client, sender):
                    if row is None:
                        encrypted = await resolve_room_encryption_outcome(
                            client,
                            room,
                            operation="reserve_event_source_notice",
                            verify_plaintext=True,
                        )
                        emitter._require_active()
                        if isinstance(encrypted, MatrixDeliveryFailure):
                            raise EventSourceNoticeError("send_failed", retry=True)
                        frozen = await _freeze_notice(
                            emitter,
                            poster,
                            client,
                            room,
                            text,
                            thread_id,
                            extra,
                            room_encrypted=encrypted,
                        )
                        # Some homeservers key room-send transactions by the actual (possibly encrypted) event type.
                        wire_event_type = "m.room.encrypted" if encrypted else "m.room.message"
                        row, reserved = await run_blocking_until_complete(
                            partial(
                                store.reserve_event_source_notice,
                                key,
                                owners,
                                owner_plugin,
                                payload_digest=digest,
                                sender_user_id=sender[0],
                                device_id=sender[1],
                                transaction_id=f"es_notice_{uuid4().hex}",
                                frozen_content_json=json.dumps(
                                    {"wire_event_type": wire_event_type, "content": frozen},
                                    allow_nan=False,
                                ),
                            ),
                        )
                        if not reserved:
                            # Release this poster's fence and re-enter with the winning row's sender.
                            continue
                    else:
                        frozen, wire_event_type = _decode_frozen(row["frozen_content_json"])
                    outcome = await _send_notice(emitter, client, room, frozen, row["transaction_id"], wire_event_type)
                    # Finish the receipt even if cancelled or revoked after Matrix accepts the send.
                    await run_blocking_until_complete(
                        store.mark_event_source_notice_delivered,
                        (key[0], row["owner_user_id"], room, event),
                        owner_plugin,
                        row["transaction_id"],
                        outcome,
                    )
                    return outcome
        return None

    @asynccontextmanager
    async def _admitted_poster(
        self,
        emitter: EventSourceEmitter,
        owner: str,
        room: str,
        config: Config,
        row: sqlite3.Row | None,
    ) -> AsyncIterator[tuple[AgentBot, nio.AsyncClient, tuple[str, str]]]:
        if not is_human_requester_id(owner, config, self.runtime_paths):
            raise EventSourceNoticeError("owner_not_human", retry=False)
        sender = None if row is None else (row["sender_user_id"], row["device_id"])
        poster = room_poster(self.bots(), room, sender=sender)
        unavailable = "poster_unavailable" if sender is None else "pinned_sender_unavailable"
        if poster is None:
            raise EventSourceNoticeError(unavailable, retry=True)
        try:
            # A replacement plugin lifespan may be awaiting this call while reload holds admission closed.
            async with poster.new_work_admission_fence(wait=False):
                emitter._require_active()
                client = poster.client
                if (
                    client is None
                    or not (user_id := client.user_id)
                    or not (device_id := client.device_id)
                    or (sender is not None and (user_id, device_id) != sender)
                ):
                    raise EventSourceNoticeError(unavailable, retry=True)
                joined = await read_owner_joined(
                    client,
                    room,
                    owner_user_id=owner,
                    config=config,
                    runtime_paths=self.runtime_paths,
                )
                emitter._require_active()
                if joined is None:
                    raise EventSourceNoticeError("room_state_unreadable", retry=True)
                if not joined:
                    raise EventSourceNoticeError("owner_not_joined", retry=False)
                yield poster, client, (user_id, device_id)
        except (ResponseAdmissionRefusedError, nio.LocalProtocolError, ClientError, TimeoutError) as exc:
            emitter._require_active()
            raise EventSourceNoticeError("send_failed", retry=True) from exc

    async def receipt(
        self,
        emitter: EventSourceEmitter,
        *,
        owner_user_id: str,
        room_id: str,
        event_id: str,
    ) -> EventSourceNoticeReceipt:
        """Read only notice receipt metadata; an unreadable or ambiguous ledger is not a miss."""
        registration = emitter._require_active()
        config = self.config_provider()
        key = self._key(emitter.source_id, owner_user_id, room_id, event_id, config)
        if self.store is None:
            msg = "Event source notice receipt store is unavailable"
            raise EventSourceReceiptReadError(msg)
        owners = equivalent_requester_ids(key[1], config, self.runtime_paths)
        try:
            row = await asyncio.to_thread(
                self.store.get_event_source_notice,
                key,
                owners,
                registration.owner_plugin,
                receipt_only=True,
            )
        except _STORE_ERRORS as exc:
            msg = "Could not read event source notice receipt"
            raise EventSourceReceiptReadError(msg) from exc
        return EventSourceNoticeReceipt(
            source_id=key[0],
            room_id=key[2],
            event_id=key[3],
            state="unknown" if row is None else row["status"],
            matrix_event_id=None if row is None else row["matrix_event_id"],
            created_at=None if row is None else row["created_at"],
            updated_at=None if row is None else row["updated_at"],
            retention_seconds=FIRING_RETENTION_SECONDS,
        )

    def _key(self, source_id: str, owner: str, room: str, event_id: str, config: Config) -> EventSourceNoticeKey:
        resolved = resolve_room_id(room, self.runtime_paths)
        if not resolved.startswith("!") or len(resolved) == 1 or any(char.isspace() for char in resolved):
            msg = "room_id must resolve to a Matrix room ID"
            raise ValueError(msg)
        return source_id, resolve_human_requester_alias(owner, config, self.runtime_paths), resolved, event_id


async def _freeze_notice(
    emitter: EventSourceEmitter,
    poster: AgentBot,
    client: nio.AsyncClient,
    room: str,
    text: str,
    thread_id: str | None,
    extra: dict[str, object],
    *,
    room_encrypted: bool,
) -> FrozenContent:
    latest = None
    if thread_id is not None:
        try:
            latest = await poster.latest_thread_event_id_if_needed(room, thread_id)
        except Exception as exc:
            # The optional journal backend can raise its own driver errors at this read boundary.
            emitter._require_active()
            raise EventSourceNoticeError("store_unavailable", retry=True) from exc
    source = emitter._require_active().source
    content = build_message_content(
        text,
        plain_text=True,
        thread_event_id=thread_id,
        latest_thread_event_id=latest or thread_id,
        extra_content={
            **extra,
            "msgtype": "m.notice",
            "m.mentions": {},
            EVENT_SOURCE_NOTICE_KEY: True,
            SKIP_MENTIONS_KEY: True,
            EXACT_MENTIONS_KEY: True,
            HOOK_SOURCE_KEY: event_source_hook_source(emitter.source_id),
            HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
        },
    )
    provenance = TurnOutput(
        TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY, *source.denied_capabilities})),
    )
    frozen = await prepare_message_content(
        client,
        room,
        content,
        provenance=provenance,
        inline_only=True,
        room_encrypted=room_encrypted,
    )
    emitter._require_active()
    if isinstance(frozen, MatrixDeliveryFailure):
        if frozen.kind is MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE:
            raise EventSourceNoticeError("payload_too_large", retry=False)
        raise EventSourceNoticeError("send_failed", retry=True)
    return frozen


async def _send_notice(
    emitter: EventSourceEmitter,
    client: nio.AsyncClient,
    room: str,
    frozen: FrozenContent,
    transaction_id: str,
    wire_event_type: str,
) -> str:
    emitter._require_active()
    outcome = await send_frozen_outcome(
        client,
        room,
        frozen,
        transaction_id=transaction_id,
        wire_event_type=wire_event_type,
        operation="deliver_event_source_notice",
        write_allowed=emitter._is_active,
        transient_failure_recoverable=True,
    )
    if isinstance(outcome, DeliveredMatrixEvent) and outcome.event_id:
        return outcome.event_id
    emitter._require_active()
    if isinstance(outcome, MatrixDeliveryFailure) and outcome.kind is MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE:
        raise EventSourceNoticeError("payload_too_large", retry=False)
    raise EventSourceNoticeError("send_failed", retry=True)


def _decode_frozen(raw: str) -> tuple[FrozenContent, str]:
    try:
        value = json.loads(raw)
        if isinstance(value, dict) and isinstance(content := value.get("content"), dict):
            wire_event_type = value.get("wire_event_type")
            if wire_event_type in ("m.room.message", "m.room.encrypted"):
                return FrozenContent(content), wire_event_type
    except (ValueError, TypeError, RecursionError) as exc:
        msg = "Stored event source notice content is unreadable"
        raise ReactiveTriggerStoreError(msg) from exc
    msg = "Stored event source notice is missing its payload or wire event type"
    raise ReactiveTriggerStoreError(msg)
