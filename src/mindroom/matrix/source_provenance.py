"""Provenance reserved for trusted turn sources, not derived turn output."""

from dataclasses import dataclass

from mindroom.turn_restrictions import UNRESTRICTED, TurnRestrictions

__all__ = ["SYSTEM_OUTPUT", "TurnSource"]


@dataclass(frozen=True, slots=True)
class TurnSource:
    """A trusted source may mint or relay an intact bound PR exception."""

    restrictions: TurnRestrictions = UNRESTRICTED


SYSTEM_OUTPUT = TurnSource()
