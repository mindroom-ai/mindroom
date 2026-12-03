"""Hook-to-Matrix message sender helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.constants import (
    EXACT_MENTIONS_KEY,
    HOOK_SOURCE_KEY,
    SOURCE_KIND_KEY,
    WAKE_MENTIONED_KEY,
)
from mindroom.dispatch_source import HOOK_DISPATCH_SOURCE_KIND, HOOK_SOURCE_KIND
from mindroom.hooks.types import HookMessageSender  # noqa: TC001
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.turn_restrictions import (
    TurnRestrictions,
    extract_derived_turn_restrictions,
    restamp_derived_turn_restrictions,
)

if TYPE_CHECKING:
    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.client_delivery import DeliveredMatrixEvent
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.provenance import OutboundProvenance


def _hook_message_content(
    extra_content: dict[str, Any] | None,
    restrictions: TurnRestrictions,
) -> dict[str, Any] | None:
    """Stamp both views of an edit without modifying either caller-owned mapping."""
    original = extra_content or {}
    inner = original.get("m.new_content")
    if isinstance(inner, Mapping):
        content, replacement = restamp_derived_turn_restrictions(restrictions, original, inner)
        content["m.new_content"] = replacement
        return content
    (content,) = restamp_derived_turn_restrictions(restrictions, original)
    return content if extra_content is not None or content else None


@dataclass(frozen=True, slots=True)
class _BoundHookMessageSender:
    _sender: HookMessageSender
    _restrictions: TurnRestrictions

    async def __call__(
        self,
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, Any] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        return await self._sender(
            room_id,
            body,
            thread_id,
            source_hook,
            _hook_message_content(extra_content, self._restrictions),
            trigger_dispatch=trigger_dispatch,
            mentions=mentions,
            wake_mentioned=wake_mentioned,
        )


def bind_hook_message_sender(sender: HookMessageSender, restrictions: TurnRestrictions) -> HookMessageSender:
    """Carry the hook's derived restrictions on every send, including use of the callable directly."""
    restrictions = restrictions.derived()
    if isinstance(sender, _BoundHookMessageSender):
        combined = TurnRestrictions.combine((sender._restrictions, restrictions))
        return sender if combined == sender._restrictions else _BoundHookMessageSender(sender._sender, combined)
    return _BoundHookMessageSender(sender, restrictions)


async def send_matrix_message(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    provenance: OutboundProvenance,
    message_type: str = "m.room.message",
    transaction_id: str | None = None,
) -> DeliveredMatrixEvent | None:
    """Send already-built Matrix content, late-binding to avoid an import cycle."""
    # why-lazy: client_delivery imports config through Matrix formatting helpers during facade startup.
    from mindroom.matrix.client_delivery import send_message_result  # noqa: PLC0415

    return await send_message_result(
        client,
        room_id,
        content,
        provenance=provenance,
        message_type=message_type,
        transaction_id=transaction_id,
    )


async def send_hook_message(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str,
    body: str,
    thread_id: str | None,
    source_hook: str,
    extra_content: dict[str, Any] | None,
    *,
    trigger_dispatch: bool = False,
    mentions: list[str] | None = None,
    wake_mentioned: bool = True,
    conversation_reader: ConversationReader,
    provenance: OutboundProvenance | None = None,
) -> str | None:
    """Send one hook-originated Matrix message."""
    # why-lazy: mentions imports config during hooks facade startup.
    from mindroom.matrix.mentions import room_message_formatter  # noqa: PLC0415

    content_extra = dict(extra_content or {})
    replacement = content_extra.get("m.new_content")
    extra_denials = extract_derived_turn_restrictions(
        content_extra,
        replacement if isinstance(replacement, Mapping) else {},
    )
    if provenance is None:
        provenance = TurnOutput(extra_denials) if extra_denials.is_restricted else SYSTEM_OUTPUT
    elif extra_denials.is_restricted:
        provenance = TurnOutput(
            TurnRestrictions.combine((provenance.restrictions, extra_denials)),
            acting_requester=provenance.acting_requester if isinstance(provenance, TurnOutput) else None,
        )
    content_extra[SOURCE_KIND_KEY] = HOOK_DISPATCH_SOURCE_KIND if trigger_dispatch else HOOK_SOURCE_KIND
    content_extra[HOOK_SOURCE_KEY] = source_hook

    latest_thread_event_id = await conversation_reader.latest_thread_event_id(
        room_id=room_id,
        thread_id=thread_id,
    )
    content = room_message_formatter(client, room_id, config, runtime_paths)(
        body,
        thread_event_id=thread_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content=content_extra,
    )
    if mentions is not None:
        # Names in the text still render as pills, but only the caller's list mentions anyone.
        content["m.mentions"] = {"user_ids": list(mentions)}
        content[EXACT_MENTIONS_KEY] = True
    if not wake_mentioned:
        # Receivers keep the people this message mentions and drop the agents, so no agent is woken by it.
        content[WAKE_MENTIONED_KEY] = False
    delivered = await send_matrix_message(client, room_id, content, provenance=provenance)
    if delivered is not None:
        return delivered.event_id
    return None


def build_hook_message_sender(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    conversation_reader: ConversationReader,
) -> HookMessageSender:
    """Return a sender bound to one Matrix client."""

    async def _send(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, Any] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        return await send_hook_message(
            client,
            config,
            runtime_paths,
            room_id,
            body,
            thread_id,
            source_hook,
            extra_content,
            trigger_dispatch=trigger_dispatch,
            mentions=mentions,
            wake_mentioned=wake_mentioned,
            conversation_reader=conversation_reader,
        )

    return _send
