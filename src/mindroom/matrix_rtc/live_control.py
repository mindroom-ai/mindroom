"""Project, never add, the authorized Desktop tool onto one delegated live vision response."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.llm.media import Image
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.matrix_rtc.live_desktop import LiveDesktop, Observation
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["live_control_turn"]

_PROPERTIES = {
    "action": {"type": "string", "enum": ["annotate", "clear_annotations", "click", "drag"]},
    **{name: {"type": "integer", "minimum": 0, "maximum": 1000} for name in ("x", "y", "end_x", "end_y")},
    "label": {"type": "string", "maxLength": 80},
}
_PARAMETERS = {
    "type": "object",
    "properties": _PROPERTIES,
    "required": ["action"],
    "additionalProperties": False,
}


@asynccontextmanager
async def live_control_turn(  # noqa: C901 - short-lived closures must share a single invalidation boundary
    desktop: LiveDesktop | None,
    build: AgentBuild,
    call: ToolCallContext,
    *,
    allowed: Callable[[ToolFunction], bool],
    share: Callable[[], object],
    received: Callable[[], bool],
    native_action: str | None = None,
) -> AsyncIterator[tuple[AgentBuild, Callable[[], Image | None] | None]]:
    """Issue one ephemeral window observation under the original call and function middleware."""
    frame: Observation | None = None
    consumed = False

    async def observe(action: str) -> str:
        nonlocal frame
        if desktop and desktop.matches(share()) and action == "screenshot" and frame is None:
            frame = await desktop.observe()
        # Only this fixed receipt, never pixels or state identifiers, reaches middleware or tool history.
        return "Selected window observed." if frame else "Live observation unavailable."

    def image() -> Image | None:
        if desktop and frame and desktop.matches(share()) and desktop.fresh(frame):
            return Image(content=frame.jpeg, mime_type="image/jpeg")
        return None

    async def control(**command: object) -> str:
        nonlocal consumed
        if (
            not desktop
            or not frame
            or consumed
            or not received()
            or not desktop.matches(share())
            or (native_action is not None and command.get("action") != native_action)
        ):
            return "No current live window response. No action sent; ask for a new instruction."
        consumed = True
        result = await desktop.act(frame, command)
        return json.dumps(result)

    def offered(name: str) -> ToolFunction | None:
        fn = build.spec.model_functions.get(name)
        if (
            fn
            and fn.registered_toolkit == "desktop"
            and not fn.gate
            and not fn.require_explicit_approval
            and allowed(fn)
        ):
            return fn
        return None

    def project(fn: ToolFunction) -> tuple[ToolFunction, ...]:
        if fn.registered_toolkit != "desktop":
            return () if native_action is not None else (fn,)
        if fn is not action or not frame:
            return ()
        return (
            replace(
                fn,
                entrypoint=control,
                parameters=_PARAMETERS
                if native_action is None
                else {
                    **_PARAMETERS,
                    "properties": {**_PROPERTIES, "action": {"type": "string", "enum": [native_action]}},
                },
                direct_only=True,
                offer_background_after=False,
                offer_output_path=False,
                allow_output_files=False,
                description=(
                    "Use once on the current live window image, coordinates normalized 0..1000. "
                    "Point with annotate(x,y,optional label), clear_annotations(), click(x,y), or drag(x,y,end_x,end_y). "
                    "Clicks and drags require physical confirmation. Never retry; do not infer success."
                ),
            ),
        )

    action = offered("desktop_control")
    read = offered("desktop_read")
    try:
        if desktop and action and read and desktop.matches(share()):
            receipt = await run_tool_call(
                replace(read, entrypoint=observe),
                {"action": "screenshot"},
                call,
                middleware=agent_tool_middleware(build),
            )
            if receipt.status != "ok" and frame:
                desktop.discard(frame)
                frame = None
        toolkits = tuple(
            replace(toolkit, functions=tuple(new for fn in toolkit.functions for new in project(fn)))
            for toolkit in build.spec.toolkits
        )
        yield replace(build, spec=replace(build.spec, toolkits=toolkits)), image if frame else None
    finally:
        if desktop and frame:
            desktop.discard(frame)
            frame = None
