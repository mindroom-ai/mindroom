"""Field metadata for config that running entities can adopt without restarting."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Annotated, TypeVar

if TYPE_CHECKING:
    from pydantic import BaseModel

__all__ = ["LiveReload", "live_reload_fields"]

_T = TypeVar("_T")
_LIVE_RELOAD = object()

# Keep this alias transparent so Pydantic puts the marker on FieldInfo rather than naming a schema definition.
LiveReload = Annotated[_T, _LIVE_RELOAD]


@cache
def live_reload_fields(model_cls: type[BaseModel]) -> frozenset[str]:
    """Return explicitly marked fields; unmarked changes require a restart."""
    return frozenset(
        name for name, field in model_cls.model_fields.items() if any(item is _LIVE_RELOAD for item in field.metadata)
    )
