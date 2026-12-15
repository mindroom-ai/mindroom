"""Read, create, and remove visible links from the current Matrix thread."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from mindroom.custom_tools.attachment_helpers import resolve_requested_room_id
from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS, LinkAccess
from mindroom.custom_tools.thread_link_markers import active_manual_ids, read_local_markers
from mindroom.custom_tools.thread_link_reads import collect_thread_links
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_links import LINK_EVENT_TYPE, Endpoint, LinkMarker, link_content, new_link_id
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.tool_system.authoring import Toolkit

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["ThreadLinksTools"]


def _payload(status: str, **fields: object) -> str:
    return custom_tool_payload("thread_links", status, False, **fields)


async def _write_marker(
    ctx: ToolRuntimeContext,
    endpoint: Endpoint,
    op: Literal["link", "unlink"],
    link_id: str,
) -> bool:
    try:
        async with asyncio.timeout(10):
            return (
                await send_message_result(
                    ctx.client,
                    endpoint.room_id,
                    {**link_content(LinkMarker(op, link_id, endpoint.thread_id)), SUPPRESS_PUSH_KEY: True},
                    provenance=TurnOutput(ctx.turn_restrictions),
                    message_type=LINK_EVENT_TYPE,
                )
                is not None
            )
    except (*LINK_READ_ERRORS, TimeoutError):
        return False


async def _mutate(access: LinkAccess, action: Literal["link", "unlink"], focus: Endpoint, other: Endpoint) -> str:
    # Each half names a local root, so writing it also requires proof for that room's own audience.
    can_write_other = bool(await access.anchor(other, other.thread_id, output_room_id=other.room_id))
    if action == "link" and not can_write_other:
        return _payload("error", action=action, message="No accessible current thread or distinct counterpart.")
    (local, local_ok), (counterpart, counterpart_ok) = await asyncio.gather(
        read_local_markers(access, focus),
        read_local_markers(access, other),
    )
    if not local_ok or not counterpart_ok:
        return _payload("error", action=action, message="Could not verify both endpoints' link records.")
    existing = active_manual_ids(local | counterpart, focus, other)
    if action == "link":
        if not existing:
            link_id = new_link_id()
            for endpoint in (focus, other):
                if not await _write_marker(access.context, endpoint, action, link_id):
                    return _payload("error", action=action, message="Could not confirm both halves of the link.")
        access.context.remember_thread_link(focus, other)
        return _payload("ok", action=action, changed=not existing)

    # Only mirror IDs which are already visible at that root to the counterpart's own audience.
    mirror = {
        record.marker.id
        for record in counterpart
        if can_write_other
        and record.marker.op == "link"
        and record.marker.id in existing
        and await access.visible(other.room_id, record.timestamp, output_room_id=other.room_id)
    }
    for link_id in existing:
        writable = (focus, other) if link_id in mirror else (focus,)
        written = await asyncio.gather(*(_write_marker(access.context, ep, action, link_id) for ep in writable))
        if not any(written):
            return _payload("error", action=action, message="Could not confirm removal of every manual link.")
    return _payload("ok", action=action, changed=bool(existing))


class ThreadLinksTools(Toolkit):
    """Operate on Matrix links without exposing unrelated threads or conversation text."""

    offer_background_after = False
    offer_output_path = False

    def __init__(self) -> None:
        super().__init__(name="thread_links", tools=[self.thread_links])

    async def thread_links(
        self,
        action: Literal["list", "link", "unlink"],
        thread_id: str | None = None,
        room_id: str | None = None,
        room_page: int = 0,
        result_page: int = 0,
    ) -> str:
        """List links from this thread, or link/unlink a counterpart. Lists cover indexed and recent evidence, not all history.

        Args:
            action: List evidence, add a manual link, or remove only manual links.
            thread_id: Counterpart root or reply ID. Required to link or unlink; filters a list if supplied.
            room_id: Counterpart Matrix room ID, alias or name. Defaults to this room.
            room_page: For an unfiltered list, pass the previous result's next_room_page to scan more rooms.
            result_page: Pass next_result_page with the same room_page for more results in that room batch.

        """
        problem = _invalid_selection(action, thread_id, room_id, room_page, result_page)
        if problem is not None:
            return _payload("error", message=problem)
        if isinstance(ctx := tool_context_or_error(_payload, "Thread links"), str):
            return ctx
        try:
            access = LinkAccess(ctx)
            focus, other = await _select_endpoints(access, thread_id, room_id)
            if focus is None:
                return _payload("error", action=action, message="No accessible current thread or distinct counterpart.")
            if action == "list":
                links, next_result, next_room = await collect_thread_links(
                    access,
                    focus,
                    other,
                    room_page=room_page,
                    result_page=result_page,
                )
                return _payload(
                    "ok",
                    action=action,
                    coverage="partial",
                    links=links,
                    next_result_page=next_result,
                    next_room_page=next_room,
                )
            assert other is not None
            async with asyncio.timeout(30):
                return await _mutate(access, action, focus, other[0])
        except (*LINK_READ_ERRORS, TimeoutError):
            return _payload("error", action=action, message="Could not verify thread link access or delivery.")


def _invalid_selection(
    action: str,
    thread_id: str | None,
    room_id: str | None,
    room_page: int,
    result_page: int,
) -> str | None:
    if action not in ("list", "link", "unlink") or (thread_id is None and (action != "list" or room_id is not None)):
        return "Choose list, link, or unlink. Supply thread_id to select a counterpart."
    if min(room_page, result_page) < 0 or ((room_page or result_page) and (action != "list" or thread_id is not None)):
        return "Page numbers must be nonnegative and are only for an unfiltered list."
    return None


async def _select_endpoints(
    access: LinkAccess,
    thread_id: str | None,
    room_id: str | None,
) -> tuple[Endpoint | None, tuple[Endpoint, str] | None]:
    ctx = access.context
    async with asyncio.timeout(10):
        if ctx.resolved_thread_id is None:
            return None, None
        current = await access.endpoint(ctx.room_id, ctx.resolved_thread_id)
        if current is None or current[0].thread_id != ctx.resolved_thread_id:
            return None, None
        if thread_id is None:
            return current[0], None
        target_room, _ = await resolve_requested_room_id(ctx, room_id)
        other = await access.endpoint(target_room, thread_id) if target_room is not None else None
        if other is None or current[0] == other[0]:
            return None, None
        return current[0], other
