"""Read, create, and remove visible links from the current Matrix thread."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from mindroom.custom_tools.attachment_helpers import resolve_requested_room_id
from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS, LinkAccess
from mindroom.custom_tools.thread_link_markers import ThreadLinkError, mutate_pair
from mindroom.custom_tools.thread_link_reads import collect_thread_links
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.tool_system.authoring import Toolkit

if TYPE_CHECKING:
    from mindroom.matrix.thread_links import Endpoint

__all__ = ["ThreadLinksTools"]


def _payload(status: str, **fields: object) -> str:
    return custom_tool_payload("thread_links", status, False, **fields)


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
        """List links from this thread, or link/unlink a counterpart. Lists scan bounded Matrix link markers.

        Args:
            action: List links, add a link, or unlink a pair of threads.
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
                changed = await mutate_pair(access, action, focus, other, ctx.turn_restrictions)
            return _payload("ok", action=action, changed=changed)
        except ThreadLinkError as exc:
            return _payload("error", action=action, message=str(exc))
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
) -> tuple[Endpoint, Endpoint | None]:
    ctx = access.context
    unavailable = "No accessible current thread or distinct counterpart."
    async with asyncio.timeout(10):
        if ctx.resolved_thread_id is None:
            raise ThreadLinkError(unavailable)
        current = await access.endpoint(ctx.room_id, ctx.resolved_thread_id)
        if current is None or current.thread_id != ctx.resolved_thread_id:
            raise ThreadLinkError(unavailable)
        if thread_id is None:
            return current, None
        target_room, _ = await resolve_requested_room_id(ctx, room_id)
        other = await access.endpoint(target_room, thread_id) if target_room is not None else None
        if other is None or current == other:
            raise ThreadLinkError(unavailable)
        return current, other
