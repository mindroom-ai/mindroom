"""Private tool offers for the agent or team leader that owns a run."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindroom.custom_tools.read_tool_output import READ_TOOL_OUTPUT_NAME, ReadToolOutputTools
from mindroom.tool_system.toolkits import adapt_toolkit

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindroom.tool_system.tool_function import AdaptedToolkit

__all__ = ["OwnerToolOffer", "reserved_owner_tool_names", "tool_output_offer", "without_reserved_tools"]


@dataclass(frozen=True, slots=True)
class OwnerToolOffer:
    """An internal toolkit whose offered functions reserve their names for this run."""

    toolkit: AdaptedToolkit
    minimal_wire_policy: Literal["always", "sandbox_only", "ordinary"] = "ordinary"
    defer_with_tools: bool = False

    def project(self) -> AdaptedToolkit:
        """Carry the offer's wire policy through collision resolution and catalog construction."""
        return replace(self.toolkit, minimal_wire_policy=self.minimal_wire_policy)


def without_reserved_tools(toolkit: AdaptedToolkit, reserved: frozenset[str]) -> AdaptedToolkit:
    """Remove functions whose names the owner has reserved before resolving ordinary collisions."""
    if not reserved:
        return toolkit
    functions = tuple(function for function in toolkit.functions if function.name not in reserved)
    return toolkit if len(functions) == len(toolkit.functions) else replace(toolkit, functions=functions)


def reserved_owner_tool_names(offers: Iterable[OwnerToolOffer]) -> frozenset[str]:
    """Reserve only functions that survived the owner's surface filters."""
    return frozenset(function.name for offer in offers for function in offer.toolkit.functions)


def tool_output_offer() -> OwnerToolOffer:
    """Offer the scope's history lookup natively, or through CLI when minimal Bash can reach it."""
    toolkit = adapt_toolkit(ReadToolOutputTools(), key=READ_TOOL_OUTPUT_NAME, registered=READ_TOOL_OUTPUT_NAME)
    return OwnerToolOffer(toolkit, minimal_wire_policy="sandbox_only", defer_with_tools=True)
