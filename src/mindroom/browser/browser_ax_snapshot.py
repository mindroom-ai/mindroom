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
from mindroom.browser.cdp_session import (
    WarmCDPSession,
    detach_cdp_session,
    is_session_detach_error,
    release_remote_object,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from playwright.async_api import CDPSession, Frame, Page

DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS = 1.5
DEFAULT_AX_FRAME_TIMEOUT_SECONDS = 0.5
DEFAULT_AX_TOTAL_TIMEOUT_SECONDS = 2.5
_MAX_CDP_AX_DOM_NODES = 40_000
_CDP_DETACH_TIMEOUT_SECONDS = 2.0
_CDP_TIMEOUT_DETACH_TIMEOUT_SECONDS = 0.2

_DOM_SNAPSHOT_PARAMS: dict[str, Any] = {
    "computedStyles": ["opacity", "visibility", "display"],
}
_NON_CONTENT_DOM_TAGS = frozenset(
    {"", "#document", "#text", "#comment", "html", "head", "body", "script", "style", "meta", "link", "title"},
)
_IFRAME_CONTENT_BOX_ORIGIN_JS = """el => {
  const rect = el.getBoundingClientRect();
  const cs = window.getComputedStyle(el);
  return [
    rect.left + el.clientLeft + (parseFloat(cs.paddingLeft) || 0),
    rect.top + el.clientTop + (parseFloat(cs.paddingTop) || 0),
  ];
}"""


class _MainFrameAXUnavailableError(RuntimeError):
    """Raised when CDP AX capture is unavailable, oversized, or timed out so callers fall back to DOM walk."""


@dataclass(slots=True)
class _SessionStatus:
    """Mutable per-session status tracking whether any CDP request timed out."""

    timed_out: bool = False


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


async def _detach_cdp_session(cdp: CDPSession, *, fast: bool = False) -> None:
    """Detach ``cdp`` with a bounded wait; on timeout let cleanup finish asynchronously."""
    await detach_cdp_session(
        cdp,
        fast=fast,
        timeout_s=_CDP_DETACH_TIMEOUT_SECONDS,
        fast_timeout_s=_CDP_TIMEOUT_DETACH_TIMEOUT_SECONDS,
    )


def _walk_frame_tree(tree_node: Mapping[str, Any], *, is_main: bool = True) -> list[tuple[str, str, bool]]:
    frame = tree_node.get("frame")
    result: list[tuple[str, str, bool]] = []
    if isinstance(frame, dict) and isinstance(frame.get("id"), str):
        result.append((frame["id"], str(frame.get("url", "")), is_main))
    for child in tree_node.get("childFrames") or ():
        if isinstance(child, dict):
            result.extend(_walk_frame_tree(child, is_main=False))
    return result


def _count_dom_snapshot_nodes(dom_snap: Mapping[str, Any]) -> int:
    """Return total DOM node count across all documents in a ``DOMSnapshot.captureSnapshot`` payload."""
    documents = dom_snap.get("documents")
    if not isinstance(documents, list):
        return 0
    total = 0
    for doc in documents:
        if not isinstance(doc, dict):
            continue
        nodes = doc.get("nodes")
        if isinstance(nodes, dict):
            node_names = nodes.get("nodeName")
            if isinstance(node_names, list):
                total += len(node_names)
    return total


async def _dom_element_count_exceeds_limit(
    cdp: CDPSession,
    timeout_s: float,
    status: _SessionStatus,
) -> bool:
    """Fast O(1) element-count guard so giant pages skip heavy DOMSnapshot/AX construction."""
    try:
        eval_res = await asyncio.wait_for(
            cdp.send(
                "Runtime.evaluate",
                {"expression": "document.getElementsByTagName('*').length", "returnByValue": True},
            ),
            timeout=timeout_s,
        )
    except TimeoutError as exc:
        status.timed_out = True
        raise _MainFrameAXUnavailableError from exc
    except Exception as exc:
        if is_session_detach_error(exc):
            raise
        return False
    value = (eval_res.get("result") or {}).get("value") if isinstance(eval_res, dict) else None
    return isinstance(value, int) and not isinstance(value, bool) and value > _MAX_CDP_AX_DOM_NODES


async def _capture_dom_snapshot(
    cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
    status: _SessionStatus,
) -> tuple[dict[str, dict[int, DomNodeInfo]], dict[str, dict[int, int]]]:
    """Capture and index DOMSnapshot documents, aborting early if oversized or timed out."""
    try:
        dom_snap = await asyncio.wait_for(
            cdp.send("DOMSnapshot.captureSnapshot", _DOM_SNAPSHOT_PARAMS),
            timeout=cfg.budget(is_main=not is_oopif),
        )
    except TimeoutError as exc:
        status.timed_out = True
        raise _MainFrameAXUnavailableError from exc
    except Exception as exc:
        if is_session_detach_error(exc):
            raise
        return {}, {}

    if not isinstance(dom_snap, dict):
        return {}, {}
    if _count_dom_snapshot_nodes(dom_snap) > _MAX_CDP_AX_DOM_NODES:
        raise _MainFrameAXUnavailableError
    with suppress(Exception):
        return await asyncio.to_thread(
            index_dom_snapshot_documents,
            dom_snap,
            base_offset=base_offset,
            is_oopif=is_oopif,
        )
    return {}, {}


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
    try:
        desc = await asyncio.wait_for(cdp.send("DOM.describeNode", {"objectId": obj_id}), timeout=timeout_s)
    finally:
        await release_remote_object(cdp, obj_id)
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


async def _resolve_allowed_main_bids(
    cdp: CDPSession,
    cfg: _CollectConfig,
    frames: list[tuple[str, str, bool]],
    parents_by_frame: Mapping[str, dict[int, int]],
    *,
    is_oopif: bool,
    status: _SessionStatus,
) -> set[int] | None:
    if cfg.selector is None or is_oopif or not frames:
        return None
    try:
        return await _resolve_selector_bids(
            cdp,
            cfg.selector,
            parents_by_frame.get(frames[0][0], {}),
            cfg.budget(is_main=True),
        )
    except TimeoutError:
        status.timed_out = True
        return set()
    except Exception as exc:
        if is_session_detach_error(exc):
            raise
        return set()


async def _fetch_frame_ax_nodes(
    cdp: CDPSession,
    frame_id: str,
    *,
    timeout_s: float,
    status: _SessionStatus,
) -> list[dict[str, Any]] | None:
    try:
        ax_res = await asyncio.wait_for(
            cdp.send("Accessibility.getFullAXTree", {"frameId": frame_id}),
            timeout=timeout_s,
        )
    except TimeoutError:
        status.timed_out = True
        return None
    except Exception as exc:
        if is_session_detach_error(exc):
            raise
        return None
    ax_nodes = ax_res.get("nodes") if isinstance(ax_res, dict) else None
    return ax_nodes if isinstance(ax_nodes, list) else None


async def _ensure_warm_accessibility(
    warm_cdp: WarmCDPSession,
    timeout_s: float,
    status: _SessionStatus,
) -> None:
    try:
        await warm_cdp.ensure_accessibility_enabled(timeout_s=timeout_s)
    except TimeoutError as exc:
        status.timed_out = True
        raise _MainFrameAXUnavailableError from exc
    except Exception as exc:
        if is_session_detach_error(exc):
            raise


async def _collect_session_snapshot(
    cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
    remaining_limit: int,
    status: _SessionStatus,
    warm_cdp: WarmCDPSession | None = None,
) -> tuple[list[SnapshotElement], set[str], set[str], bool]:
    if await _dom_element_count_exceeds_limit(cdp, cfg.budget(is_main=not is_oopif), status):
        raise _MainFrameAXUnavailableError
    if warm_cdp is not None and not is_oopif:
        await _ensure_warm_accessibility(warm_cdp, cfg.budget(is_main=True), status)

    try:
        frame_tree = await asyncio.wait_for(cdp.send("Page.getFrameTree"), timeout=cfg.budget(is_main=not is_oopif))
    except TimeoutError as exc:
        status.timed_out = True
        raise _MainFrameAXUnavailableError from exc
    frames = _walk_frame_tree(frame_tree.get("frameTree") or {}, is_main=not is_oopif)

    dom_by_frame, parents_by_frame = await _capture_dom_snapshot(
        cdp,
        cfg,
        base_offset=base_offset,
        is_oopif=is_oopif,
        status=status,
    )
    allowed_main_bids = await _resolve_allowed_main_bids(
        cdp,
        cfg,
        frames,
        parents_by_frame,
        is_oopif=is_oopif,
        status=status,
    )

    collected: list[SnapshotElement] = []
    seen_frame_ids = {fid for fid, _, _ in frames}
    seen_urls = {url for _, url, _ in frames if url}
    for frame_id, frame_url, is_main in frames:
        if len(collected) >= remaining_limit or (cfg.selector is not None and not is_main):
            continue
        rem = cfg.deadline - time.monotonic()
        if rem <= 0:
            if is_main:
                raise _MainFrameAXUnavailableError
            break
        frame_cap = cfg.main_frame_timeout_s if is_main else cfg.per_frame_timeout_s
        ax_nodes = await _fetch_frame_ax_nodes(cdp, frame_id, timeout_s=min(frame_cap, rem), status=status)
        if ax_nodes is None:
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


def _oopif_frame_chain(frame: Frame) -> list[Frame]:
    """Return ``[frame, parent, ...]`` from ``frame`` up to (excluding) the main frame."""
    chain: list[Frame] = []
    seen: set[int] = set()
    curr: Frame | None = frame
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        parent: Frame | None = getattr(curr, "parent_frame", None)
        if parent is None and chain:
            break
        chain.append(curr)
        curr = parent
    return chain


async def _frame_viewport_offset(frame: Frame, *, timeout_s: float) -> tuple[float, float]:
    """Return ``frame``'s main-viewport content-box origin (accounting for borders, padding, and nesting)."""
    total_x = 0.0
    total_y = 0.0
    for ancestor in _oopif_frame_chain(frame):
        with suppress(Exception):
            fe = await asyncio.wait_for(ancestor.frame_element(), timeout=timeout_s)
            try:
                origin: Any = None
                with suppress(Exception):
                    origin = await asyncio.wait_for(fe.evaluate(_IFRAME_CONTENT_BOX_ORIGIN_JS), timeout=timeout_s)
                if isinstance(origin, list | tuple) and len(origin) >= 2:
                    total_x += float(origin[0])
                    total_y += float(origin[1])
                    continue
                box = await asyncio.wait_for(fe.bounding_box(), timeout=timeout_s)
                if isinstance(box, dict):
                    return float(box.get("x", 0.0)), float(box.get("y", 0.0))
            finally:
                with suppress(Exception):
                    await fe.dispose()
    return total_x, total_y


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
        frame_status = _SessionStatus()
        try:
            with suppress(Exception):
                offset = await _frame_viewport_offset(frame, timeout_s=cfg.budget())
                sub_elements, sub_fids, _, _ = await _collect_session_snapshot(
                    frame_cdp,
                    cfg,
                    base_offset=offset,
                    is_oopif=True,
                    remaining_limit=limit - len(elements),
                    status=frame_status,
                )
                elements.extend(sub_elements)
                for fid in sub_fids:
                    if fid not in seen_frame_ids:
                        frame_refs[fid] = weakref.ref(frame)
        finally:
            await _detach_cdp_session(frame_cdp, fast=frame_status.timed_out)


async def _collect_warm_main_frame(
    warm_cdp: WarmCDPSession,
    cfg: _CollectConfig,
    *,
    limit: int,
) -> tuple[list[SnapshotElement], set[str], set[str], bool] | None:
    for attempt in range(2):
        main_status = _SessionStatus()
        try:
            cdp, reused = await warm_cdp.acquire(timeout_s=cfg.budget(is_main=True))
        except Exception:
            return None
        try:
            return await _collect_session_snapshot(
                cdp,
                cfg,
                base_offset=(0.0, 0.0),
                is_oopif=False,
                remaining_limit=limit,
                status=main_status,
                warm_cdp=warm_cdp,
            )
        except Exception as exc:
            if is_session_detach_error(exc):
                await warm_cdp.invalidate(fast=True)
                if reused and attempt == 0 and (cfg.deadline - time.monotonic()) > 0.05:
                    continue
                return None
            if main_status.timed_out:
                await warm_cdp.invalidate(fast=True)
            return None
    return None


async def _collect_transient_main_frame(
    page: Page,
    cfg: _CollectConfig,
    *,
    limit: int,
    new_cdp_session: Any,  # noqa: ANN401 - callable BrowserContext.new_cdp_session
) -> tuple[list[SnapshotElement], set[str], set[str], bool] | None:
    try:
        cdp = await asyncio.wait_for(new_cdp_session(page), timeout=cfg.budget(is_main=True))
    except Exception:
        return None
    main_status = _SessionStatus()
    try:
        return await _collect_session_snapshot(
            cdp,
            cfg,
            base_offset=(0.0, 0.0),
            is_oopif=False,
            remaining_limit=limit,
            status=main_status,
        )
    except Exception:
        return None
    finally:
        await _detach_cdp_session(cdp, fast=main_status.timed_out)


async def _collect_main_frame_snapshot(
    page: Page,
    cfg: _CollectConfig,
    *,
    limit: int,
    warm_cdp: WarmCDPSession | None,
    new_cdp_session: Any,  # noqa: ANN401 - callable BrowserContext.new_cdp_session or None
) -> tuple[list[SnapshotElement], set[str], set[str], bool] | None:
    if warm_cdp is not None:
        return await _collect_warm_main_frame(warm_cdp, cfg, limit=limit)
    if not callable(new_cdp_session):
        return None
    return await _collect_transient_main_frame(page, cfg, limit=limit, new_cdp_session=new_cdp_session)


async def capture_cdp_ax_snapshot(
    page: Page,
    *,
    limit: int,
    depth: int,
    interactive_only: bool,
    selector: str | None = None,
    warm_cdp: WarmCDPSession | None = None,
    main_frame_timeout_s: float = DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS,
    per_frame_timeout_s: float = DEFAULT_AX_FRAME_TIMEOUT_SECONDS,
    total_timeout_s: float = DEFAULT_AX_TOTAL_TIMEOUT_SECONDS,
) -> CapturedAXSnapshot | None:
    """Capture a page snapshot via warm or transient CDP sessions; return ``None`` for DOM fallback."""
    new_cdp_session = getattr(getattr(page, "context", None), "new_cdp_session", None)
    if warm_cdp is None and not callable(new_cdp_session):
        return None
    cfg = _CollectConfig(
        deadline=time.monotonic() + total_timeout_s,
        main_frame_timeout_s=main_frame_timeout_s,
        per_frame_timeout_s=per_frame_timeout_s,
        interactive_only=interactive_only,
        max_depth=depth,
        selector=selector,
    )
    main_result = await _collect_main_frame_snapshot(
        page,
        cfg,
        limit=limit,
        warm_cdp=warm_cdp,
        new_cdp_session=new_cdp_session,
    )
    if main_result is None:
        return None
    elements, seen_frame_ids, seen_urls, dom_non_empty = main_result
    frame_refs: dict[str, weakref.ref[Frame]] = {}

    if selector is None and len(elements) < limit and callable(new_cdp_session):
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
