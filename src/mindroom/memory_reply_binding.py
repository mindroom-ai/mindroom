"""Durable identity and ordered, non-secret exposure pairs for a buffered Matrix reply."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from mindroom.turn_origin import origin_from_dict, origin_to_dict

if TYPE_CHECKING:
    from mindroom.turn_origin import TurnOrigin

__all__ = ["MemoryReplyBinding", "decode_exposures", "decode_reply_binding", "encode_reply_binding"]


@dataclass(frozen=True, kw_only=True)
class MemoryReplyBinding:
    """Identity of the root Matrix reply, not of a team member or delegated caller."""

    selector: str
    caller: str
    members: tuple[str, ...]
    sender_id: str
    room_id: str
    thread_id: str | None
    turn_id: str
    origin: TurnOrigin
    protected_callers: tuple[str, ...] = ()

    @property
    def requester_id(self) -> str:
        """The admitted requester, never the approver of a resumed turn."""
        return self.origin.requester_id


def encode_reply_binding(binding: MemoryReplyBinding) -> dict[str, object]:
    """Store only the obligation, never an authorization decision or provider state."""
    return {
        "version": 1,
        "selector": binding.selector,
        "caller": binding.caller,
        "members": list(binding.members),
        "sender_id": binding.sender_id,
        "room_id": binding.room_id,
        "thread_id": binding.thread_id,
        "turn_id": binding.turn_id,
        "origin": origin_to_dict(binding.origin),
        "protected_callers": list(binding.protected_callers),
    }


def decode_reply_binding(raw: object) -> MemoryReplyBinding:
    """Reject missing, malformed or unknown requirements without reflecting their fields."""
    msg = "Invalid protected reply binding"
    if not isinstance(raw, dict):
        raise ValueError(msg)  # noqa: TRY004 - all invalid durable bindings fail the same way
    try:
        origin = origin_from_dict(raw["origin"], exact=True)
        binding = MemoryReplyBinding(
            selector=raw["selector"],
            caller=raw["caller"],
            members=tuple(raw["members"]),
            sender_id=raw["sender_id"],
            room_id=raw["room_id"],
            thread_id=raw["thread_id"],
            turn_id=raw["turn_id"],
            origin=origin,
            protected_callers=tuple(raw["protected_callers"]),
        )
    except (KeyError, TypeError, ValueError):
        raise ValueError(msg) from None
    if (
        type(raw.get("version")) is not int
        or encode_reply_binding(binding) != raw
        or not all(
            isinstance(value, str) and value
            for value in (
                binding.selector,
                binding.caller,
                binding.sender_id,
                binding.room_id,
                binding.turn_id,
                *binding.members,
                *binding.protected_callers,
            )
        )
        or not binding.selector.startswith("plugin:")
        or not binding.selector.removeprefix("plugin:")
        or not (binding.thread_id is None or (isinstance(binding.thread_id, str) and binding.thread_id))
    ):
        raise ValueError(msg)
    return binding


def decode_exposures(raw: object) -> tuple[tuple[str, str], ...]:
    """Validate the full ledger, preserving order and duplicates and rejecting absence."""
    if not isinstance(raw, list | tuple) or any(
        not isinstance(pair, list | tuple) or len(pair) != 2 or not all(isinstance(value, str) for value in pair)
        for pair in raw
    ):
        msg = "Invalid protected reply ledger"
        raise ValueError(msg)
    return tuple((backend, token) for backend, token in cast("list[tuple[str, str]]", raw))
