"""Compatibility exports for existing fleet plugins; internal callers use the defining modules."""

from mindroom.hooks.context import (
    AfterResponseContext,
    CancelledResponseContext,
    CancelledResponseInfo,
    HookBindings,
    MessageEnrichContext,
    MessageEnvelope,
    ResponseResult,
    SystemEnrichContext,
    ToolAfterCallContext,
    ToolResultTransformContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import emit
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.state import build_hook_room_state_events_querier
from mindroom.hooks.types import EnrichmentItem, HookRoomStateEventsQuerier, RoomStateEvent
from mindroom.turn_origin import SenderKind, TurnIntent, TurnOrigin, TurnTrust

__all__ = [
    "AfterResponseContext",
    "CancelledResponseContext",
    "CancelledResponseInfo",
    "EnrichmentItem",
    "HookBindings",
    "HookRegistry",
    "HookRegistryState",
    "HookRoomStateEventsQuerier",
    "MessageEnrichContext",
    "MessageEnvelope",
    "ResponseResult",
    "RoomStateEvent",
    "SenderKind",
    "SystemEnrichContext",
    "ToolAfterCallContext",
    "ToolResultTransformContext",
    "TurnIntent",
    "TurnOrigin",
    "TurnTrust",
    "build_hook_room_state_events_querier",
    "emit",
    "hook",
]
