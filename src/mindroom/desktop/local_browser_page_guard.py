"""One-shot native proof of worker locks during Chromium tab admission."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.browser.cdp_session import detach_cdp_session, release_remote_object
from mindroom.browser.fetch_guard import BROWSER_WORKER_BLOCK_SCRIPT

if TYPE_CHECKING:
    from playwright.async_api import CDPSession, Frame, Page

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


async def install_or_verify_worker_guard(page: Page, session: CDPSession, *, fresh: bool) -> None:
    """Initialize a bridge-created blank or prove the current documents without running page JS."""
    changed = False

    def note_change(_frame: Frame) -> None:
        nonlocal changed
        changed = True

    for event in _FRAME_EVENTS:
        page.on(event, note_change)
    try:
        async with asyncio.timeout(_WORKER_BLOCK_TIMEOUT_SECONDS):
            if fresh:
                if page.url != "about:blank" or len(page.frames) != 1:
                    raise RuntimeError(_WORKER_ERROR)
                await _evaluate_proof(session, _WORKER_INIT)
            else:
                # Prove the document before arming future ones. Never rerun the script in a rebound renderer.
                await _verify_root_document(session)
                await _verify_child_documents(page, session)
            if changed:
                raise RuntimeError(_WORKER_ERROR)
            await page.add_init_script(_WORKER_INIT)
            if changed or page.is_closed():
                raise RuntimeError(_WORKER_ERROR)
    finally:
        for event in _FRAME_EVENTS:
            page.remove_listener(event, note_change)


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


__all__ = ["install_or_verify_worker_guard"]
