"""The outbound Matrix boundary for turn-scoped provenance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NewType

from mindroom.constants import ACTING_REQUESTER_KEY, TURN_RESTRICTIONS_KEY

if TYPE_CHECKING:
    from mindroom.matrix.source_provenance import TurnSource
    from mindroom.turn_restrictions import TurnRestrictions

PROVENANCE_CONTENT_KEYS = frozenset({ACTING_REQUESTER_KEY, TURN_RESTRICTIONS_KEY})


@dataclass(frozen=True, slots=True)
class TurnOutput:
    """Output from an existing turn: inherit its denials, never its PR exception."""

    restrictions: TurnRestrictions
    acting_requester: str | None = None

    def __post_init__(self) -> None:
        """Do not forward the source turn's PR exception."""
        object.__setattr__(self, "restrictions", self.restrictions.derived())


type OutboundProvenance = TurnOutput | TurnSource
FrozenContent = NewType("FrozenContent", dict[str, Any])


def stamped(
    content: Mapping[str, Any],
    provenance: OutboundProvenance,
    *,
    event_type: str = "m.room.message",
) -> dict[str, Any]:
    """Replace caller-supplied provenance on a payload and its replacement, if any."""
    result = dict(content)
    if event_type == "m.reaction":
        return result
    layers = [result]
    if isinstance(replacement := result.get("m.new_content"), Mapping):
        result["m.new_content"] = inner = dict(replacement)
        layers.append(inner)
    for layer in layers:
        for key in PROVENANCE_CONTENT_KEYS:
            layer.pop(key, None)
        if (restrictions := provenance.restrictions.to_dict()) is not None:
            layer[TURN_RESTRICTIONS_KEY] = restrictions
        if isinstance(provenance, TurnOutput) and provenance.acting_requester:
            layer[ACTING_REQUESTER_KEY] = provenance.acting_requester
    return result
