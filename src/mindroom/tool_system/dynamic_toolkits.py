"""What tool search shows of a deferred toolkit, and the functions a run offers of it."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from mindroom.llm.provider import ToolSpec
    from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction

__all__ = [
    "DeferredToolkit",
    "DefinitionProjector",
    "ToolDeferral",
    "defer_toolkit",
    "search_definition_projection",
    "search_definitions",
]

type DefinitionProjector = Callable[[Sequence[ToolSpec]], tuple[ToolSpec, ...]]
_SEARCH_DEFINITIONS: ContextVar[DefinitionProjector] = ContextVar("tool_search_definitions", default=tuple)


@contextmanager
def search_definition_projection(project: DefinitionProjector) -> Iterator[None]:
    """Carry the caller's definition policy into portable tool search, even when search runs as a job."""
    token = _SEARCH_DEFINITIONS.set(project)
    try:
        yield
    finally:
        _SEARCH_DEFINITIONS.reset(token)


@dataclass(frozen=True)
class ToolDeferral:
    """What tool search shows of one authored deferred tool beside its functions."""

    domain_name: str
    description: str
    # Instructions the toolkit would render when eager, which portable tool search returns instead.
    instructions: str | None


@dataclass(frozen=True)
class DeferredToolkit:
    """The functions a run offers of one authored deferred tool, which stay off the provider request until searched."""

    deferral: ToolDeferral
    functions: tuple[ToolFunction, ...]

    @property
    def wire_function_names(self) -> tuple[str, ...]:
        """Return the names of the functions a run offers of the tool."""
        return tuple(function.name for function in self.functions)


def search_definitions(deferred: DeferredToolkit) -> tuple[ToolSpec, ...]:
    """Return the deferred definitions as the caller can use them now."""
    return _SEARCH_DEFINITIONS.get()(tuple(function.definition() for function in deferred.functions))


def defer_toolkit(
    domain_name: str,
    description: str,
    toolkit: AdaptedToolkit,
    *,
    portable_search: bool,
) -> tuple[ToolDeferral, AdaptedToolkit]:
    """Return what tool search shows of a wire-deferred toolkit beside its functions, and the toolkit to offer.

    Portable tool search returns the toolkit's instructions beside the definitions it finds, so the toolkit offered
    carries none. Native tool search expands only function definitions, so the toolkit keeps its instructions for the
    system prompt.
    """
    deferral = ToolDeferral(
        domain_name=domain_name,
        description=description,
        instructions=toolkit.instructions if portable_search else None,
    )
    if portable_search:
        return deferral, replace(toolkit, instructions=None)
    return deferral, toolkit
