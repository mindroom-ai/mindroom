"""The outbound Matrix boundary for turn-scoped provenance.

Plugins should publish via ``matrix.client_delivery`` with ``TurnOutput(context.turn_restrictions)``, not raw ``client.room_send``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NewType

from mindroom.constants import ACTING_REQUESTER_KEY, TURN_RESTRICTIONS_KEY
from mindroom.turn_restrictions import UNRESTRICTED

if TYPE_CHECKING:
    from mindroom.matrix.source_provenance import TurnSource
    from mindroom.turn_restrictions import TurnRestrictions

__all__ = [
    "PROVENANCE_CONTENT_KEYS",
    "UNRESTRICTED_OUTPUT",
    "FrozenContent",
    "OutboundProvenance",
    "TurnOutput",
    "is_restriction_stamp_key",
    "read_acting_requester",
    "stamped",
]

PROVENANCE_CONTENT_KEYS = frozenset({ACTING_REQUESTER_KEY, TURN_RESTRICTIONS_KEY})


@dataclass(frozen=True, slots=True)
class TurnOutput:
    """Output from an existing turn: inherit its denials, never its PR exception."""

    restrictions: TurnRestrictions
    acting_requester: str | None = None

    def __post_init__(self) -> None:
        """Do not forward the source turn's PR exception."""
        object.__setattr__(self, "restrictions", self.restrictions.derived())


UNRESTRICTED_OUTPUT = TurnOutput(UNRESTRICTED)

type OutboundProvenance = TurnOutput | TurnSource
FrozenContent = NewType("FrozenContent", dict[str, Any])


def is_restriction_stamp_key(key: str) -> bool:
    """Recognize the denials stamp without accepting requester attribution as metadata."""
    return key == TURN_RESTRICTIONS_KEY


def read_acting_requester(content: Mapping[str, object]) -> str | None:
    """Read the claimed requester; the caller must establish trust in the event's sender."""
    requester = content.get(ACTING_REQUESTER_KEY)
    return requester if isinstance(requester, str) else None


def stamped(
    content: Mapping[str, Any],
    provenance: OutboundProvenance,
    *,
    event_type: str = "m.room.message",
) -> dict[str, Any]:
    """Replace caller-supplied provenance on a payload and its replacement, if any."""
    result = dict(content)
    layers = [result]
    if isinstance(replacement := result.get("m.new_content"), Mapping):
        result["m.new_content"] = inner = dict(replacement)
        layers.append(inner)
    restrictions = None if event_type == "m.reaction" else provenance.restrictions.to_dict()
    acting_requester = (
        provenance.acting_requester if event_type != "m.reaction" and isinstance(provenance, TurnOutput) else None
    )
    for layer in layers:
        for key in PROVENANCE_CONTENT_KEYS:
            layer.pop(key, None)
        if restrictions is not None:
            layer[TURN_RESTRICTIONS_KEY] = restrictions
        if acting_requester:
            layer[ACTING_REQUESTER_KEY] = acting_requester
    return result
