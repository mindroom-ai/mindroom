"""Network guards and read-only proof of worker locks in owned Chromium tabs."""

from __future__ import annotations

import asyncio
import re
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.browser.cdp_session import detach_cdp_session, release_remote_object
from mindroom.browser.fetch_guard import (
    BROWSER_WORKER_BLOCK_SCRIPT,
    browser_paused_request_blocked,
    continue_or_abort_browser_fetch,
    continue_or_abort_browser_websocket,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from playwright.async_api import CDPSession, Frame, Page

_ALL_WEBSOCKETS_PATTERN = re.compile(r".*")
_PAUSED_REQUEST_TASKS: set[asyncio.Task[None]] = set()
_WORKER_BLOCK_TIMEOUT_SECONDS = 1.0
# Stamp the actual Document with a JS private field. It cannot be reflected, overwritten, or
# copied to another Document by page scripts; only CDP can inspect it without executing page JS.
_WORKER_STAMP = f"#mindroomWorkers_{uuid4().hex}"
_WORKER_INIT = f"""(() => {{
    const locked = {BROWSER_WORKER_BLOCK_SCRIPT}
    if (locked !== true) return false;
    class Stamp {{ constructor(target) {{ return target; }} }}
    class Guarded extends Stamp {{ {_WORKER_STAMP} = true; }}
    new Guarded(document);
    return true;
}})();"""
_WORKER_ERROR = "Could not verify the desktop browser worker guard."
_FRAME_EVENTS = ("framenavigated", "frameattached", "framedetached")


class BrowserDocumentGuard:
    """Cache native worker proof only for the current set of live frame documents."""

    def __init__(self, discard_console: Callable[[], None]) -> None:
        self._revision = object()
        self._verified: object | None = None
        self._lock = asyncio.Lock()
        self._discard_console = discard_console

    @property
    def verified(self) -> bool:
        """Return whether proof is current, without querying the renderer."""
        return self._verified is self._revision

    def invalidate(self, _frame: Frame) -> None:
        """Drop proof on frame changes, including back/forward cache restores."""
        # Playwright reports both a fragment change and a new document as framenavigated.
        # Refresh confirms the existing native stamp for same-document changes without reinstalling it.
        if not self.verified:
            # Do not expose buffered logs from an unverified document after leaving it.
            self._discard_console()
        self._revision = object()

    async def refresh(self, page: Page) -> None:
        """Recheck a changed document without installing anything in its JavaScript world."""
        async with self._lock:
            if self.verified or page.is_closed():
                return
            try:
                async with asyncio.timeout(_WORKER_BLOCK_TIMEOUT_SECONDS):
                    session = await page.context.new_cdp_session(page)
                    try:
                        await self._prove(page, session)
                    finally:
                        await detach_cdp_session(session, fast=True)
            except Exception:
                return  # No current proof: the caller must not use this page.

    async def _prove(self, page: Page, session: CDPSession, *, install: bool = False) -> None:
        revision = self._revision
        if install:
            if page.url != "about:blank":
                raise RuntimeError(_WORKER_ERROR)
            await _evaluate_proof(session, _WORKER_INIT)
        else:
            await _verify_root_document(session)
        if len(page.frames) > 1:
            await _verify_child_documents(page, session)
        self._verified = revision


async def install_browser_page_guards(
    page: Page,
    *,
    allow_private_networks: bool = False,
    allow_loopback: bool = False,
    resolve_hostnames: bool = True,
    intercept_redirects: bool = False,
    fresh: bool = True,
    discard_console: Callable[[], None] = lambda: None,
) -> BrowserDocumentGuard:
    """Install HTTP fetch, redirect, worker, and WebSocket destination guards on one bridge-owned CDP page.

    ``intercept_redirects`` adds a page CDP session that checks every paused request, including the redirect
    hops Playwright routes never see. Extension mode leaves it off because its relay checks those requests on
    the tab's single debugger session.

    Only bridge-created blanks can be initialized in place. Reattachments must present the
    document-start proof without re-running the script against page-controlled intrinsics.
    """
    await page.route(
        "**/*",
        lambda route: continue_or_abort_browser_fetch(
            route,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
            resolve_hostnames=resolve_hostnames,
        ),
    )
    await page.route_web_socket(
        _ALL_WEBSOCKETS_PATTERN,
        lambda ws_route: continue_or_abort_browser_websocket(
            ws_route,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
            resolve_hostnames=resolve_hostnames,
        ),
    )
    session = await page.context.new_cdp_session(page)
    proof = BrowserDocumentGuard(discard_console)
    keep_session = False
    installed = False

    try:
        if intercept_redirects:
            session.on(
                "Fetch.requestPaused",
                lambda paused: _spawn_paused_request_check(
                    session,
                    paused,
                    allow_private_networks=allow_private_networks,
                    allow_loopback=allow_loopback,
                    resolve_hostnames=resolve_hostnames,
                ),
            )
            # Service worker bypass only applies to sessions with Network enabled. Extension tabs share
            # Playwright's debugger session, which already enabled it. This session never reads bodies.
            await session.send("Network.enable", {"maxTotalBufferSize": 0, "maxResourceBufferSize": 0})
            await session.send(
                "Fetch.enable",
                {"patterns": [{"urlPattern": "*", "requestStage": "Request"}], "handleAuthRequests": False},
            )
        await session.send("Network.setBypassServiceWorker", {"bypass": True})
        # Check existing documents before handing the driver any init script for this Page.
        for event in _FRAME_EVENTS:
            page.on(event, proof.invalidate)
        async with asyncio.timeout(_WORKER_BLOCK_TIMEOUT_SECONDS):
            await proof._prove(page, session, install=fresh)
        await page.add_init_script(_WORKER_INIT)
        if not proof.verified:
            raise RuntimeError(_WORKER_ERROR)
        keep_session = intercept_redirects
        installed = True
    finally:
        if not installed:
            for event in _FRAME_EVENTS:
                page.remove_listener(event, proof.invalidate)
        if not keep_session:
            # Only a successful Fetch guard needs to retain its CDP session.
            await detach_cdp_session(session, fast=True)
    return proof


def _require_true(response: dict[str, Any]) -> None:
    if (
        not isinstance(response, dict)
        or "exceptionDetails" in response
        or not isinstance(result := response.get("result"), dict)
        or result.get("value") is not True
    ):
        raise RuntimeError(_WORKER_ERROR)


async def _evaluate_proof(session: CDPSession, expression: str) -> None:
    _require_true(await session.send("Runtime.evaluate", {"expression": expression, "returnByValue": True}))


async def _verify_document(session: CDPSession, node: dict[str, Any]) -> None:
    resolved = await session.send("DOM.resolveNode", {"backendNodeId": node["backendNodeId"]})
    object_id = resolved["object"]["objectId"]
    try:
        proof = await session.send("Runtime.getProperties", {"objectId": object_id, "ownProperties": True})
        if "exceptionDetails" in proof or not any(
            prop.get("name") == _WORKER_STAMP and prop.get("value", {}).get("value") is True
            for prop in proof.get("privateProperties", ())
        ):
            raise RuntimeError(_WORKER_ERROR)
    finally:
        await release_remote_object(session, object_id)


async def _verify_root_document(session: CDPSession) -> None:
    await _verify_document(session, (await session.send("DOM.getDocument", {"depth": 0}))["root"])


async def _verify_inline_frames(session: CDPSession, tree: dict[str, Any], verified: set[str]) -> None:
    """Run native CDP calls in each in-process child realm, not through its global eval."""
    for child in tree.get("childFrames", ()):
        frame_id = child["frame"]["id"]
        owner = await session.send("DOM.getFrameOwner", {"frameId": frame_id})
        node = await session.send("DOM.describeNode", {"backendNodeId": owner["backendNodeId"]})
        document = node["node"].get("contentDocument")
        if document is None:
            continue  # Its own renderer session is checked separately below.
        await _verify_document(session, document)
        verified.add(frame_id)
        await _verify_inline_frames(session, child, verified)


async def _verify_child_documents(page: Page, session: CDPSession) -> None:
    frames = page.frames
    tree = (await session.send("Page.getFrameTree"))["frameTree"]
    verified = {tree["frame"]["id"]}
    await _verify_inline_frames(session, tree, verified)
    if len(verified) != len(frames):
        for frame in frames:
            if frame is page.main_frame:
                continue
            try:
                child_session = await page.context.new_cdp_session(frame)
            except Exception as exc:
                if "does not have a separate CDP session" not in str(exc):
                    raise
                continue  # Same-process frames were checked through their parent session.
            try:
                child_tree = (await child_session.send("Page.getFrameTree"))["frameTree"]
                await _verify_root_document(child_session)
                verified.add(child_tree["frame"]["id"])
                await _verify_inline_frames(child_session, child_tree, verified)
            finally:
                await detach_cdp_session(child_session, fast=True)
    if len(verified) != len(frames) or frames != page.frames:
        raise RuntimeError(_WORKER_ERROR)


def _spawn_paused_request_check(
    session: CDPSession,
    paused: dict[str, Any],
    *,
    allow_private_networks: bool,
    allow_loopback: bool,
    resolve_hostnames: bool,
) -> None:
    async def settle() -> None:
        blocked = await browser_paused_request_blocked(
            paused,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
            resolve_hostnames=resolve_hostnames,
        )
        # The page may close while a lookup runs; Chromium then drops the paused request itself.
        with suppress(Exception):
            if blocked:
                await session.send(
                    "Fetch.failRequest",
                    {"requestId": paused["requestId"], "errorReason": "BlockedByClient"},
                )
            else:
                await session.send("Fetch.continueRequest", {"requestId": paused["requestId"]})

    task = asyncio.create_task(settle(), name="browser_paused_request_check")
    _PAUSED_REQUEST_TASKS.add(task)
    task.add_done_callback(_PAUSED_REQUEST_TASKS.discard)


__all__ = ["BrowserDocumentGuard", "install_browser_page_guards"]
