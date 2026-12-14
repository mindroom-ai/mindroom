"""Matrix poll write authorization and delivery for the sender and requester."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import nio
from aiohttp import ClientError

from mindroom.matrix.client_delivery import cached_room, resolve_room_encryption_outcome, send_room_event_result
from mindroom.matrix.event_types import POLL_END_EVENT_TYPES
from mindroom.matrix.joined_members import read_joined_members
from mindroom.matrix.large_messages import fits_one_event
from mindroom.matrix.provenance import TurnOutput, read_acting_requester, stamped
from mindroom.matrix.room_power import send_power_level, user_power_level
from mindroom.matrix.room_reconciliation import read_room_creators
from mindroom.requester_identity import equivalent_requester_ids, is_persisted_managed_entity_id

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.matrix.polls import PollRelationEvent
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["MATRIX_READ_ERRORS", "PollPower", "PollToolError", "check_requester", "read_poll_power", "send_poll_event"]

MATRIX_READ_ERRORS = (ClientError, nio.ProtocolError, TimeoutError, ValueError)
_REDACTION = "m.room.redaction"


class PollToolError(Exception):
    """A poll action that cannot be completed safely."""


@dataclass(frozen=True, slots=True)
class PollPower:
    """Verified room power levels and the effective redaction threshold."""

    levels: Mapping[str, object]
    creators: frozenset[str]
    redact_level: int | None

    def level(self, sender: str) -> float:
        """Get an account's effective power, including creator authority."""
        return user_power_level(self.levels, sender, self.creators)

    def allows_redaction(self, sender: str) -> bool:
        """Whether the account meets both redaction thresholds."""
        return self.redact_level is not None and self.level(sender) >= self.redact_level


async def read_poll_power(client: nio.AsyncClient, room_id: str) -> PollPower | None:
    """Read the current authority used to send poll events and moderate polls."""
    try:
        response = await client.room_get_state_event(room_id, "m.room.power_levels")
        if not isinstance(response, nio.RoomGetStateEventResponse) or not isinstance(response.content, dict):
            return None
        levels = response.content
        send = send_power_level(levels, _REDACTION)
        # A missing redact threshold defaults to 50, not events_default. Parse it with the same Matrix level rules.
        redact = send_power_level({"events_default": levels.get("redact", 50)}, _REDACTION)
        redact_level = max(send, redact) if send is not None and redact is not None else None
        creators = await read_room_creators(client, room_id)
        return None if creators is None else PollPower(levels, creators, redact_level)
    except MATRIX_READ_ERRORS:
        return None


def _management_requesters(
    context: ToolRuntimeContext,
    requesters: set[str],
    root: PollRelationEvent,
    power: PollPower | None,
    *,
    closing: bool,
) -> set[str]:
    sender, author = context.client.user_id, root.sender
    if not requesters or (
        read_acting_requester(root.content) == context.requester_id
        and (author == sender or is_persisted_managed_entity_id(author, context.current_config, context.runtime_paths))
    ):
        return requesters
    owners = {sender, author} if closing else {sender}
    # Filter first so the ID whose power authorizes the send can also manage this poll.
    allowed = {uid for uid in requesters if uid in owners or (power is not None and power.allows_redaction(uid))}
    if not allowed:
        action = "close" if closing else "edit"
        msg = f"Requester is not authorized to {action} this poll."
        raise PollToolError(msg)
    return allowed


def check_requester(requester: str | None) -> None:
    """Only an absent requester, not a blank identity, denotes unattended work."""
    if requester is not None and not requester.strip():
        msg = "Requester ID must not be blank when writing polls."
        raise PollToolError(msg)


async def _joined_requester_ids(context: ToolRuntimeContext, room_id: str) -> set[str]:
    requester = context.requester_id
    if requester is None:
        return set()
    check_requester(requester)
    try:
        response = await read_joined_members(context.client, room_id)
    except MATRIX_READ_ERRORS:
        response = None
    if not isinstance(response, nio.JoinedMembersResponse) or response.room_id != room_id:
        msg = "Cannot verify requester membership in the target room."
        raise PollToolError(msg)
    joined = {member.user_id for member in response.members}
    if not (requesters := joined & equivalent_requester_ids(requester, context.current_config, context.runtime_paths)):
        msg = "Requester needs current room membership to write polls."
        raise PollToolError(msg)
    return requesters


def _require_send_power(
    sender: str,
    requesters: set[str],
    power: PollPower | None,
    event_type: str,
) -> None:
    if power is None or (required := send_power_level(power.levels, event_type)) is None:
        msg = "Cannot safely send a poll: required room power levels are unavailable."
        raise PollToolError(msg)
    if requesters and not any(power.level(requester) >= required for requester in requesters):
        msg = f"Requester lacks permission to send {event_type} in this room."
        raise PollToolError(msg)
    if power.level(sender) < required:
        msg = f"The sending account lacks permission to send {event_type} in this room."
        raise PollToolError(msg)


async def send_poll_event(
    context: ToolRuntimeContext,
    room_id: str,
    event_type: str,
    content: dict[str, object],
    *,
    power: PollPower | None,
    root: PollRelationEvent | None = None,
) -> str:
    """Check both actors' authority and send one native poll event."""
    client = context.client
    requesters = await _joined_requester_ids(context, room_id)
    if root is not None:
        closing = event_type in POLL_END_EVENT_TYPES
        requesters = _management_requesters(context, requesters, root, power, closing=closing)
    _require_send_power(client.user_id, requesters, power, event_type)
    acting_requester = context.requester_id if root is None else None
    provenance = TurnOutput(context.turn_restrictions, acting_requester=acting_requester)
    try:
        encrypted = await resolve_room_encryption_outcome(client, room_id, operation="polls", verify_plaintext=True)
    except MATRIX_READ_ERRORS:
        encrypted = None
    # nio sends via its cached room, not the fetched encryption state. Never send against a stale plaintext cache.
    room = cached_room(client, room_id)
    if not isinstance(encrypted, bool) or (encrypted and (room is None or not room.encrypted)):
        msg = "Cannot safely send a poll: room encryption is unavailable or unverified."
        raise ValueError(msg)
    # Sync may have installed encryption while the plaintext state lookup was in flight.
    encrypted = encrypted or (room is not None and room.encrypted)
    if encrypted:
        # Both event thresholds use the same power levels: the strongest eligible ID must clear both.
        _require_send_power(client.user_id, requesters, power, "m.room.encrypted")
    wire_content = stamped(content, provenance, event_type=event_type)
    if not fits_one_event(client, room_id, wire_content, room_encrypted=encrypted, message_type=event_type):
        msg = "Poll payload exceeds the size of one Matrix event."
        raise ValueError(msg)
    event = await send_room_event_result(client, room_id, event_type, content, provenance=provenance, operation="polls")
    if not isinstance(event, nio.RoomSendResponse):
        msg = "Matrix did not accept the poll event."
        raise PollToolError(msg)
    return event.event_id
