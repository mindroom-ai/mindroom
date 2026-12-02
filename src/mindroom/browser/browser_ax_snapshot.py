"""CDP Accessibility + DOMSnapshot page snapshot engine with redaction and graceful fallback."""

from __future__ import annotations

import asyncio
import json
import time
import weakref
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.browser.browser_dom_snapshot import (
    DomNodeInfo,
    collect_descendant_bids,
    extract_dom_frame_owners,
    index_dom_snapshot_documents,
)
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
    from collections.abc import Awaitable, Callable, Mapping

    from playwright.async_api import CDPSession, Frame, Page

DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS = 1.5
DEFAULT_AX_FRAME_TIMEOUT_SECONDS = 0.5
DEFAULT_AX_TOTAL_TIMEOUT_SECONDS = 2.5
_MAX_CDP_AX_DOM_NODES = 40_000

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


@dataclass(frozen=True, slots=True)
class _RawFrame:
    """Raw AX tree and ownership metadata captured for one frame."""

    frame_id: str
    frame_url: str
    is_main_frame: bool
    is_oopif: bool
    parent_frame_id: str | None
    owner_bid: int | None
    ax_nodes: list[dict[str, Any]]


@dataclass(slots=True)
class _SnapshotState:
    """Mutable collection state shared across main-session and OOPIF capture."""

    main_fid: str | None
    frames_by_id: dict[str, _RawFrame]
    dom_by_frame: dict[str, dict[int, DomNodeInfo]]
    allowed_main_bids: set[int] | None
    rejected_frames: set[str]
    dom_non_empty: bool


def _walk_frame_tree(
    tree_node: Mapping[str, Any],
    *,
    is_main: bool = True,
    parent_id: str | None = None,
) -> list[tuple[str, str, bool, str | None]]:
    frame = tree_node.get("frame")
    result: list[tuple[str, str, bool, str | None]] = []
    current_id: str | None = None
    if isinstance(frame, dict) and isinstance(frame.get("id"), str):
        current_id = frame["id"]
        raw_parent = frame.get("parentId")
        resolved_parent = raw_parent if isinstance(raw_parent, str) and raw_parent else parent_id
        result.append((current_id, str(frame.get("url", "")), is_main, resolved_parent))
    for child in tree_node.get("childFrames") or ():
        if isinstance(child, dict):
            result.extend(_walk_frame_tree(child, is_main=False, parent_id=current_id or parent_id))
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


def _index_dom_with_owners(
    dom_snap: dict[str, Any],
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
) -> tuple[dict[str, dict[int, DomNodeInfo]], dict[str, dict[int, int]], dict[str, tuple[str, int]]]:
    by_frame, parents_by_frame = index_dom_snapshot_documents(dom_snap, base_offset=base_offset, is_oopif=is_oopif)
    return by_frame, parents_by_frame, extract_dom_frame_owners(dom_snap)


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
) -> tuple[dict[str, dict[int, DomNodeInfo]], dict[str, dict[int, int]], dict[str, tuple[str, int]]]:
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
        return {}, {}, {}

    if not isinstance(dom_snap, dict):
        return {}, {}, {}
    if _count_dom_snapshot_nodes(dom_snap) > _MAX_CDP_AX_DOM_NODES:
        raise _MainFrameAXUnavailableError
    with suppress(Exception):
        return await asyncio.to_thread(_index_dom_with_owners, dom_snap, base_offset=base_offset, is_oopif=is_oopif)
    return {}, {}, {}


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
    frames: list[tuple[str, str, bool, str | None]],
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


async def _get_frame_owner_bid(cdp: CDPSession, frame_id: str, *, timeout_s: float) -> int | None:
    try:
        owner = await asyncio.wait_for(cdp.send("DOM.getFrameOwner", {"frameId": frame_id}), timeout=timeout_s)
    except Exception as exc:
        if is_session_detach_error(exc):
            raise
        return None
    raw_bid = owner.get("backendNodeId") if isinstance(owner, dict) else None
    return raw_bid if isinstance(raw_bid, int) else None


def _owner_visible_and_allowed(
    parent_fid: str | None,
    owner_bid: int | None,
    *,
    main_fid: str | None,
    dom_by_frame: Mapping[str, Mapping[int, DomNodeInfo]],
    allowed_main_bids: set[int] | None,
    rejected_frames: set[str],
    known_frames: Mapping[str, _RawFrame] | None = None,
) -> bool:
    if parent_fid in rejected_frames:
        return False
    if owner_bid is None:
        return allowed_main_bids is None or (
            parent_fid is not None and parent_fid != main_fid and bool(known_frames and parent_fid in known_frames)
        )
    if parent_fid == main_fid and allowed_main_bids is not None and owner_bid not in allowed_main_bids:
        return False
    parent_dom = dom_by_frame.get(parent_fid) if parent_fid is not None else None
    if parent_dom is None:
        return True
    owner_dom = parent_dom.get(owner_bid)
    return owner_dom is not None and owner_dom.visible


async def _fetch_frame_tree(
    cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    is_oopif: bool,
    status: _SessionStatus,
) -> list[tuple[str, str, bool, str | None]]:
    try:
        frame_tree = await asyncio.wait_for(cdp.send("Page.getFrameTree"), timeout=cfg.budget(is_main=not is_oopif))
    except TimeoutError as exc:
        status.timed_out = True
        raise _MainFrameAXUnavailableError from exc
    return _walk_frame_tree(frame_tree.get("frameTree") or {}, is_main=not is_oopif)


async def _collect_session_frames(
    cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
    status: _SessionStatus,
    pre_frames: list[tuple[str, str, bool, str | None]] | None = None,
    skip_frame_ids: set[str] | None = None,
) -> _SnapshotState:
    if await _dom_element_count_exceeds_limit(cdp, cfg.budget(is_main=not is_oopif), status):
        raise _MainFrameAXUnavailableError

    frames = (
        pre_frames if pre_frames is not None else await _fetch_frame_tree(cdp, cfg, is_oopif=is_oopif, status=status)
    )

    dom_by_frame, parents_by_frame, frame_owners = await _capture_dom_snapshot(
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
    main_fid = frames[0][0] if (frames and not is_oopif) else None
    frames_by_id: dict[str, _RawFrame] = {}
    rejected_frames: set[str] = set()

    for idx, (frame_id, frame_url, is_main, parent_id) in enumerate(frames):
        if skip_frame_ids and frame_id in skip_frame_ids:
            continue
        rem = cfg.deadline - time.monotonic()
        if rem <= 0:
            if is_main:
                raise _MainFrameAXUnavailableError
            break
        owner = frame_owners.get(frame_id)
        owner_parent = owner[0] if owner is not None else parent_id
        owner_bid = owner[1] if owner is not None else None
        if (
            not is_main
            and not (is_oopif and idx == 0)
            and not _owner_visible_and_allowed(
                owner_parent,
                owner_bid,
                main_fid=main_fid,
                dom_by_frame=dom_by_frame,
                allowed_main_bids=allowed_main_bids,
                rejected_frames=rejected_frames,
                known_frames=frames_by_id,
            )
        ):
            rejected_frames.add(frame_id)
            continue
        frame_cap = cfg.main_frame_timeout_s if is_main else cfg.per_frame_timeout_s
        ax_nodes = await _fetch_frame_ax_nodes(cdp, frame_id, timeout_s=min(frame_cap, rem), status=status)
        if ax_nodes is None:
            if is_main:
                raise _MainFrameAXUnavailableError
            continue
        frames_by_id[frame_id] = _RawFrame(
            frame_id=frame_id,
            frame_url=frame_url,
            is_main_frame=is_main,
            is_oopif=is_oopif,
            parent_frame_id=owner_parent,
            owner_bid=owner_bid,
            ax_nodes=ax_nodes,
        )
    return _SnapshotState(
        main_fid=main_fid,
        frames_by_id=frames_by_id,
        dom_by_frame=dom_by_frame,
        allowed_main_bids=allowed_main_bids,
        rejected_frames=rejected_frames,
        dom_non_empty=_main_dom_appears_non_empty(dom_by_frame, main_fid),
    )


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
                    return total_x + float(box.get("x", 0.0)), total_y + float(box.get("y", 0.0))
            finally:
                with suppress(Exception):
                    await fe.dispose()
    return total_x, total_y


def _find_main_process_owner_parent(
    owner_bid: int,
    parent_hint: str | None,
    state: _SnapshotState,
) -> str | None:
    if parent_hint is not None and owner_bid in state.dom_by_frame.get(parent_hint, ()):
        return parent_hint
    for fid, nodes in state.dom_by_frame.items():
        raw = state.frames_by_id.get(fid)
        if (raw is None or not raw.is_oopif) and owner_bid in nodes:
            return fid
    return parent_hint or state.main_fid


async def _collect_one_oopif(
    frame: Frame,
    frame_cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    state: _SnapshotState,
    resolve_main_owner: Callable[[str], Awaitable[int | None]],
    frame_refs: dict[str, weakref.ref[Frame]],
    frame_status: _SessionStatus,
) -> None:
    frame_tree = await asyncio.wait_for(frame_cdp.send("Page.getFrameTree"), timeout=cfg.budget())
    sub_frames = _walk_frame_tree(frame_tree.get("frameTree") or {}, is_main=False)
    if not sub_frames or sub_frames[0][0] in state.frames_by_id:
        return
    root_fid, _, _, root_parent_id = sub_frames[0]
    owner_bid = await resolve_main_owner(root_fid)
    owner_parent = (
        _find_main_process_owner_parent(owner_bid, root_parent_id, state) if owner_bid is not None else root_parent_id
    )
    if not _owner_visible_and_allowed(
        owner_parent,
        owner_bid,
        main_fid=state.main_fid,
        dom_by_frame=state.dom_by_frame,
        allowed_main_bids=state.allowed_main_bids,
        rejected_frames=state.rejected_frames,
        known_frames=state.frames_by_id,
    ):
        state.rejected_frames.add(root_fid)
        return
    offset = await _frame_viewport_offset(frame, timeout_s=cfg.budget())
    sub_state = await _collect_session_frames(
        frame_cdp,
        cfg,
        base_offset=offset,
        is_oopif=True,
        status=frame_status,
        pre_frames=sub_frames,
        skip_frame_ids=set(state.frames_by_id),
    )
    state.dom_by_frame.update(sub_state.dom_by_frame)
    state.rejected_frames.update(sub_state.rejected_frames)
    if root_fid in sub_state.frames_by_id:
        sub_state.frames_by_id[root_fid] = replace(
            sub_state.frames_by_id[root_fid],
            parent_frame_id=owner_parent,
            owner_bid=owner_bid,
        )
    for fid, raw_frame in sub_state.frames_by_id.items():
        state.frames_by_id[fid] = raw_frame
        frame_refs[fid] = weakref.ref(frame)


async def _collect_oopif_frames(
    page: Page,
    cfg: _CollectConfig,
    *,
    new_cdp_session: Any,  # noqa: ANN401 - callable BrowserContext.new_cdp_session
    state: _SnapshotState,
    resolve_main_owner: Callable[[str], Awaitable[int | None]],
    frame_refs: dict[str, weakref.ref[Frame]],
) -> None:
    main_frame = getattr(page, "main_frame", None)
    child_frames = [frame for frame in (getattr(page, "frames", ()) or ()) if frame is not main_frame]
    if not child_frames or state.main_fid is None:
        return
    child_frames.sort(key=lambda frame: len(_oopif_frame_chain(frame)))
    for frame in child_frames:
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
                await _collect_one_oopif(
                    frame,
                    frame_cdp,
                    cfg,
                    state=state,
                    resolve_main_owner=resolve_main_owner,
                    frame_refs=frame_refs,
                    frame_status=frame_status,
                )
        finally:
            await detach_cdp_session(frame_cdp, fast=frame_status.timed_out)


def _group_child_frames(
    main_fid: str,
    frames_by_id: Mapping[str, _RawFrame],
) -> tuple[dict[str, dict[int, list[str]]], dict[str, list[str]]]:
    by_owner: dict[str, dict[int, list[str]]] = {}
    unmapped: dict[str, list[str]] = {}
    for fid, frame in frames_by_id.items():
        if fid == main_fid:
            continue
        parent_fid = (
            frame.parent_frame_id
            if frame.parent_frame_id is not None and frame.parent_frame_id in frames_by_id
            else main_fid
        )
        if frame.owner_bid is not None:
            by_owner.setdefault(parent_fid, {}).setdefault(frame.owner_bid, []).append(fid)
        else:
            unmapped.setdefault(parent_fid, []).append(fid)
    return by_owner, unmapped


def _extend_from_children(
    out: list[SnapshotElement],
    fids: list[str],
    cap: int,
    extract: Callable[[str, int], list[SnapshotElement]],
) -> None:
    for child_fid in fids:
        if len(out) >= cap:
            break
        out.extend(extract(child_fid, cap - len(out)))


def _append_remaining_children(
    frame: _RawFrame,
    elements: list[SnapshotElement],
    *,
    budget: int,
    owner_map: Mapping[int, list[str]] | None,
    consumed: set[int],
    unmapped_fids: list[str],
    state: _SnapshotState,
    extract: Callable[[str, int], list[SnapshotElement]],
) -> None:
    for owner_bid, c_fids in (owner_map or {}).items():
        if len(elements) >= budget:
            break
        if owner_bid not in consumed and _owner_visible_and_allowed(
            frame.frame_id,
            owner_bid,
            main_fid=state.main_fid,
            dom_by_frame=state.dom_by_frame,
            allowed_main_bids=state.allowed_main_bids,
            rejected_frames=state.rejected_frames,
        ):
            _extend_from_children(elements, c_fids, budget, extract)
    if not (frame.is_main_frame and state.allowed_main_bids is not None):
        _extend_from_children(elements, unmapped_fids, budget, extract)


def _assemble_frame_elements(
    state: _SnapshotState,
    *,
    interactive_only: bool,
    max_depth: int,
    limit: int,
) -> list[SnapshotElement]:
    main_fid = state.main_fid
    if main_fid is None or main_fid not in state.frames_by_id:
        return []
    by_owner, unmapped = _group_child_frames(main_fid, state.frames_by_id)
    visited: set[str] = set()

    def _resolve_group(fids: list[str], cap: int) -> list[SnapshotElement]:
        out: list[SnapshotElement] = []
        _extend_from_children(out, fids, cap, _extract)
        return out

    def _extract(fid: str, budget: int) -> list[SnapshotElement]:
        if budget <= 0 or fid in visited or (frame := state.frames_by_id.get(fid)) is None:
            return []
        visited.add(fid)
        owner_map = by_owner.get(fid)
        consumed: set[int] = set()
        resolvers = (
            {bid: (lambda cap, fids=c_fids: _resolve_group(fids, cap)) for bid, c_fids in owner_map.items()}
            if owner_map
            else None
        )
        ctx = FrameAXContext(
            frame_id=frame.frame_id,
            frame_url=frame.frame_url,
            is_main_frame=frame.is_main_frame,
            is_oopif=frame.is_oopif,
            dom_nodes=state.dom_by_frame.get(fid),
            allowed_bids=state.allowed_main_bids if frame.is_main_frame else None,
        )
        elements = extract_ax_elements(
            frame.ax_nodes,
            ctx,
            interactive_only=interactive_only,
            max_depth=max_depth,
            remaining_limit=budget,
            child_frame_resolvers=resolvers,
            consumed_owners=consumed if resolvers else None,
        )
        _append_remaining_children(
            frame,
            elements,
            budget=budget,
            owner_map=owner_map,
            consumed=consumed,
            unmapped_fids=unmapped.get(fid, []),
            state=state,
            extract=_extract,
        )
        return elements

    return _extract(main_fid, limit)


async def _resolve_owner_via_warm(warm_cdp: WarmCDPSession, frame_id: str, cfg: _CollectConfig) -> int | None:
    with suppress(Exception):
        return await warm_cdp.run(
            lambda cdp: _get_frame_owner_bid(cdp, frame_id, timeout_s=cfg.budget()),
            timeout_s=cfg.budget,
            retry_on_detach=False,
        )
    return None


async def _collect_snapshot_state(
    page: Page,
    cfg: _CollectConfig,
    *,
    warm_cdp: WarmCDPSession | None,
    new_cdp_session: Any,  # noqa: ANN401 - callable BrowserContext.new_cdp_session or None
    frame_refs: dict[str, weakref.ref[Frame]],
) -> _SnapshotState | None:
    main_status = _SessionStatus()

    async def _collect_main(cdp: CDPSession) -> _SnapshotState:
        main_status.timed_out = False
        return await _collect_session_frames(cdp, cfg, base_offset=(0.0, 0.0), is_oopif=False, status=main_status)

    if warm_cdp is not None:
        try:
            state = await warm_cdp.run(
                _collect_main,
                timeout_s=lambda: cfg.budget(is_main=True),
                retry_on_detach=True,
                can_retry=lambda: (cfg.deadline - time.monotonic()) > 0.05,
            )
        except Exception:
            if main_status.timed_out:
                await warm_cdp.invalidate(fast=True)
            return None

        if callable(new_cdp_session):
            await _collect_oopif_frames(
                page,
                cfg,
                new_cdp_session=new_cdp_session,
                state=state,
                resolve_main_owner=lambda fid: _resolve_owner_via_warm(warm_cdp, fid, cfg),
                frame_refs=frame_refs,
            )
        return state

    if not callable(new_cdp_session):
        return None
    try:
        cdp: CDPSession = await asyncio.wait_for(new_cdp_session(page), timeout=cfg.budget(is_main=True))
    except Exception:
        return None
    try:
        state = await _collect_main(cdp)
        await _collect_oopif_frames(
            page,
            cfg,
            new_cdp_session=new_cdp_session,
            state=state,
            resolve_main_owner=lambda frame_id: _get_frame_owner_bid(cdp, frame_id, timeout_s=cfg.budget()),
            frame_refs=frame_refs,
        )
    except Exception:
        return None
    else:
        return state
    finally:
        await detach_cdp_session(cdp, fast=main_status.timed_out)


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
    frame_refs: dict[str, weakref.ref[Frame]] = {}
    state = await _collect_snapshot_state(
        page,
        cfg,
        warm_cdp=warm_cdp,
        new_cdp_session=new_cdp_session,
        frame_refs=frame_refs,
    )
    if state is None:
        return None

    elements = await asyncio.to_thread(
        _assemble_frame_elements,
        state,
        interactive_only=cfg.interactive_only,
        max_depth=cfg.max_depth,
        limit=limit,
    )
    if not elements and selector is None and state.dom_non_empty:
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
