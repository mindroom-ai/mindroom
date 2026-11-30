"""CDP Accessibility + DOMSnapshot page snapshot engine with redaction and graceful fallback."""

from __future__ import annotations

import asyncio
import json
import time
import weakref
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.browser.browser_dom_snapshot import DomNodeInfo, collect_descendant_bids, index_dom_snapshot_documents
from mindroom.browser.browser_snapshot_models import (
    REDACTED_VALUE,
    CapturedAXSnapshot,
    FrameAXContext,
    SnapshotElement,
    extract_ax_elements,
    format_snapshot_element_line,
    is_luhn_valid,
    is_sensitive_field,
    redact_secrets,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from playwright.async_api import CDPSession, Frame, Page

DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS = 1.5
DEFAULT_AX_FRAME_TIMEOUT_SECONDS = 0.5
DEFAULT_AX_TOTAL_TIMEOUT_SECONDS = 2.5
_CDP_DETACH_TIMEOUT_SECONDS = 2.0

_DOM_SNAPSHOT_PARAMS: dict[str, Any] = {
    "computedStyles": ["opacity", "visibility", "display"],
    "includeDOMRects": True,
    "includePaintOrder": True,
}
_NON_CONTENT_DOM_TAGS = frozenset(
    {"", "#document", "#text", "#comment", "html", "head", "body", "script", "style", "meta", "link", "title"},
)


class _MainFrameAXUnavailableError(RuntimeError):
    """Raised when the main-frame AX tree fails or times out so callers fall back to DOM walk."""


@dataclass(frozen=True, slots=True)
class _CollectConfig:
    deadline: float
    main_frame_timeout_s: float
    per_frame_timeout_s: float
    interactive_only: bool
    max_depth: int
    selector: str | None

    def budget(self, *, is_main: bool = False) -> float:
        cap = self.main_frame_timeout_s if is_main else self.per_frame_timeout_s
        return min(cap, max(0.05, self.deadline - time.monotonic()))


def _walk_frame_tree(tree_node: Mapping[str, Any], *, is_main: bool = True) -> list[tuple[str, str, bool]]:
    frame = tree_node.get("frame")
    result: list[tuple[str, str, bool]] = []
    if isinstance(frame, dict) and isinstance(frame.get("id"), str):
        result.append((frame["id"], str(frame.get("url", "")), is_main))
    for child in tree_node.get("childFrames") or ():
        if isinstance(child, dict):
            result.extend(_walk_frame_tree(child, is_main=False))
    return result


async def _resolve_selector_bids(
    cdp: CDPSession,
    selector: str,
    parent_bids: dict[int, int],
    timeout_s: float,
) -> set[int]:
    eval_res = await asyncio.wait_for(
        cdp.send(
            "Runtime.evaluate",
            {"expression": f"document.querySelector({json.dumps(selector)})", "returnByValue": False},
        ),
        timeout=timeout_s,
    )
    obj_id = (eval_res.get("result") or {}).get("objectId")
    if not isinstance(obj_id, str):
        return set()
    desc = await asyncio.wait_for(cdp.send("DOM.describeNode", {"objectId": obj_id}), timeout=timeout_s)
    root_bid = (desc.get("node") or {}).get("backendNodeId")
    return (
        await asyncio.to_thread(collect_descendant_bids, root_bid, parent_bids) if isinstance(root_bid, int) else set()
    )


def _main_dom_appears_non_empty(
    dom_by_frame: Mapping[str, Mapping[int, DomNodeInfo]],
    main_frame_id: str | None,
) -> bool:
    if main_frame_id is None or main_frame_id not in dom_by_frame:
        return True
    return any(info.tag not in _NON_CONTENT_DOM_TAGS for info in dom_by_frame[main_frame_id].values())


async def _collect_session_snapshot(
    cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
    remaining_limit: int,
) -> tuple[list[SnapshotElement], set[str], set[str], bool]:
    frame_tree = await asyncio.wait_for(cdp.send("Page.getFrameTree"), timeout=cfg.budget(is_main=not is_oopif))
    frames = _walk_frame_tree(frame_tree.get("frameTree") or {}, is_main=not is_oopif)

    dom_by_frame: dict[str, dict[int, DomNodeInfo]] = {}
    parents_by_frame: dict[str, dict[int, int]] = {}
    with suppress(Exception):
        dom_snap = await asyncio.wait_for(
            cdp.send("DOMSnapshot.captureSnapshot", _DOM_SNAPSHOT_PARAMS),
            timeout=cfg.budget(is_main=not is_oopif),
        )
        dom_by_frame, parents_by_frame = await asyncio.to_thread(
            index_dom_snapshot_documents,
            dom_snap,
            base_offset=base_offset,
        )

    allowed_main_bids: set[int] | None = None
    if cfg.selector is not None and not is_oopif and frames:
        try:
            allowed_main_bids = await _resolve_selector_bids(
                cdp,
                cfg.selector,
                parents_by_frame.get(frames[0][0], {}),
                cfg.budget(is_main=True),
            )
        except Exception:
            allowed_main_bids = set()

    collected: list[SnapshotElement] = []
    seen_frame_ids: set[str] = set()
    seen_urls: set[str] = set()
    for frame_id, frame_url, is_main in frames:
        seen_frame_ids.add(frame_id)
        if frame_url:
            seen_urls.add(frame_url)
        if len(collected) >= remaining_limit or (cfg.selector is not None and not is_main):
            continue
        rem = cfg.deadline - time.monotonic()
        if rem <= 0:
            if is_main:
                raise _MainFrameAXUnavailableError
            break
        frame_cap = cfg.main_frame_timeout_s if is_main else cfg.per_frame_timeout_s
        ax_res: dict[str, Any] | None = None
        with suppress(Exception):
            ax_res = await asyncio.wait_for(
                cdp.send("Accessibility.getFullAXTree", {"frameId": frame_id}),
                timeout=min(frame_cap, rem),
            )
        ax_nodes = ax_res.get("nodes") if isinstance(ax_res, dict) else None
        if not isinstance(ax_nodes, list):
            if is_main:
                raise _MainFrameAXUnavailableError
            continue
        ctx = FrameAXContext(
            frame_id=frame_id,
            frame_url=frame_url,
            is_main_frame=is_main,
            is_oopif=is_oopif,
            dom_nodes=dom_by_frame.get(frame_id),
            allowed_bids=allowed_main_bids if is_main else None,
        )
        collected.extend(
            await asyncio.to_thread(
                extract_ax_elements,
                ax_nodes,
                ctx,
                interactive_only=cfg.interactive_only,
                max_depth=cfg.max_depth,
                remaining_limit=remaining_limit - len(collected),
            ),
        )
    main_fid = frames[0][0] if (frames and not is_oopif) else None
    return collected, seen_frame_ids, seen_urls, _main_dom_appears_non_empty(dom_by_frame, main_fid)


async def _frame_viewport_offset(frame: Frame, *, timeout_s: float) -> tuple[float, float]:
    """Return ``frame``'s viewport offset (``frame_element().bounding_box()`` is already main-viewport relative)."""
    with suppress(Exception):
        fe = await asyncio.wait_for(frame.frame_element(), timeout=timeout_s)
        box = await asyncio.wait_for(fe.bounding_box(), timeout=timeout_s)
        if isinstance(box, dict):
            return float(box.get("x", 0.0)), float(box.get("y", 0.0))
    return 0.0, 0.0


async def _collect_oopif_frames(
    page: Page,
    cfg: _CollectConfig,
    *,
    new_cdp_session: Any,  # noqa: ANN401 - callable BrowserContext.new_cdp_session
    seen_frame_ids: set[str],
    seen_urls: set[str],
    elements: list[SnapshotElement],
    frame_refs: dict[str, weakref.ref[Frame]],
    limit: int,
) -> None:
    main_frame = getattr(page, "main_frame", None)
    for frame in getattr(page, "frames", ()) or ():
        if frame is main_frame or len(elements) >= limit:
            continue
        frame_url = getattr(frame, "url", "")
        if frame_url and frame_url in seen_urls:
            continue
        rem = cfg.deadline - time.monotonic()
        if rem <= 0:
            break
        frame_cdp: CDPSession | None = None
        with suppress(Exception):
            frame_cdp = await asyncio.wait_for(
                new_cdp_session(frame),
                timeout=min(cfg.per_frame_timeout_s, rem),
            )
        if frame_cdp is None:
            continue
        try:
            with suppress(Exception):
                offset = await _frame_viewport_offset(frame, timeout_s=cfg.budget())
                sub_elements, sub_fids, _, _ = await _collect_session_snapshot(
                    frame_cdp,
                    cfg,
                    base_offset=offset,
                    is_oopif=True,
                    remaining_limit=limit - len(elements),
                )
                elements.extend(sub_elements)
                for fid in sub_fids:
                    if fid not in seen_frame_ids:
                        frame_refs[fid] = weakref.ref(frame)
        finally:
            with suppress(Exception):
                await asyncio.wait_for(frame_cdp.detach(), timeout=_CDP_DETACH_TIMEOUT_SECONDS)


async def capture_cdp_ax_snapshot(
    page: Page,
    *,
    limit: int,
    depth: int,
    interactive_only: bool,
    selector: str | None = None,
    main_frame_timeout_s: float = DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS,
    per_frame_timeout_s: float = DEFAULT_AX_FRAME_TIMEOUT_SECONDS,
    total_timeout_s: float = DEFAULT_AX_TOTAL_TIMEOUT_SECONDS,
) -> CapturedAXSnapshot | None:
    """Capture a page snapshot via short-lived CDP sessions; return ``None`` to trigger DOM walk fallback."""
    new_cdp_session = getattr(getattr(page, "context", None), "new_cdp_session", None)
    if not callable(new_cdp_session):
        return None
    cfg = _CollectConfig(
        deadline=time.monotonic() + total_timeout_s,
        main_frame_timeout_s=main_frame_timeout_s,
        per_frame_timeout_s=per_frame_timeout_s,
        interactive_only=interactive_only,
        max_depth=depth,
        selector=selector,
    )
    try:
        cdp: CDPSession = await asyncio.wait_for(
            new_cdp_session(page),
            timeout=min(main_frame_timeout_s, total_timeout_s),
        )
    except Exception:
        return None

    frame_refs: dict[str, weakref.ref[Frame]] = {}
    try:
        elements, seen_frame_ids, seen_urls, dom_non_empty = await _collect_session_snapshot(
            cdp,
            cfg,
            base_offset=(0.0, 0.0),
            is_oopif=False,
            remaining_limit=limit,
        )
    except Exception:
        return None
    finally:
        with suppress(Exception):
            await asyncio.wait_for(cdp.detach(), timeout=_CDP_DETACH_TIMEOUT_SECONDS)

    if selector is None and len(elements) < limit:
        await _collect_oopif_frames(
            page,
            cfg,
            new_cdp_session=new_cdp_session,
            seen_frame_ids=seen_frame_ids,
            seen_urls=seen_urls,
            elements=elements,
            frame_refs=frame_refs,
            limit=limit,
        )

    if not elements and selector is None and dom_non_empty:
        return None

    numbered = tuple(replace(el, ref=f"e{idx}") for idx, el in enumerate(elements, start=1))
    title = ""
    with suppress(Exception):
        title = await asyncio.wait_for(page.title(), timeout=max(0.2, min(1.0, main_frame_timeout_s)))
    return CapturedAXSnapshot(
        url=str(getattr(page, "url", "")),
        title=title,
        elements=numbered,
        frame_refs=frame_refs,
    )


__all__ = [
    "DEFAULT_AX_FRAME_TIMEOUT_SECONDS",
    "DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS",
    "DEFAULT_AX_TOTAL_TIMEOUT_SECONDS",
    "REDACTED_VALUE",
    "CapturedAXSnapshot",
    "SnapshotElement",
    "capture_cdp_ax_snapshot",
    "format_snapshot_element_line",
    "is_luhn_valid",
    "is_sensitive_field",
    "redact_secrets",
]
