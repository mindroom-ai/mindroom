"""CDP Accessibility + DOMSnapshot page snapshot engine with redaction and graceful fallback."""

from __future__ import annotations

import asyncio
import json
import time
import weakref
from contextlib import suppress
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from mindroom.browser.browser_dom_snapshot import (
    DomNodeInfo,
    collect_descendant_bids,
    extract_dom_frame_owners,
    index_dom_snapshot_documents,
)
from mindroom.browser.browser_snapshot_models import (
    CapturedAXSnapshot,
    FrameAXContext,
    SnapshotElement,
    extract_ax_elements,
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

_DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS = 1.5
_DEFAULT_AX_FRAME_TIMEOUT_SECONDS = 0.5
_DEFAULT_AX_TOTAL_TIMEOUT_SECONDS = 2.5
_MAX_CDP_AX_DOM_NODES = 40_000
_OOPIF_BATCH_SIZE = 6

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


class _AXFailureReason(StrEnum):
    TIMEOUT = "timeout"
    ERROR = "error"
    EMPTY = "empty"
    SIZE_LIMIT = "size limit"


class _MainFrameAXUnavailableError(RuntimeError):
    """Raised when CDP AX capture needs to fall back to a DOM walk."""

    def __init__(self, reason: _AXFailureReason) -> None:
        super().__init__(reason)
        self.reason = reason


def _ax_failure_reason(exc: Exception) -> _AXFailureReason:
    if isinstance(exc, _MainFrameAXUnavailableError):
        return exc.reason
    return _AXFailureReason.TIMEOUT if isinstance(exc, TimeoutError) else _AXFailureReason.ERROR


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
class _FrameRecord:
    """Per-frame parent link, owner node, DOMSnapshot nodes, and raw AX tree."""

    frame_id: str
    frame_url: str
    is_main_frame: bool
    is_oopif: bool
    parent_frame_id: str | None
    owner_bid: int | None
    ax_nodes: list[dict[str, Any]]
    dom_nodes: Mapping[int, DomNodeInfo] | None


@dataclass(frozen=True, slots=True)
class _ParentSession:
    """Parent renderer context used to resolve child OOPIF ownership and visibility."""

    root_fid: str
    dom: Mapping[str, Mapping[int, DomNodeInfo]]
    resolve_owner: Callable[[str], Awaitable[int | None]]


@dataclass(slots=True)
class _CollectState:
    """Captured frame graph and Playwright session/document references for one snapshot."""

    cfg: _CollectConfig
    new_cdp_session: Any
    pw_children: dict[int, list[Frame]]
    main_fid: str | None = None
    allowed_main_bids: set[int] | None = None
    dom_non_empty: bool = True
    iframes_missing: bool = False
    frames: dict[str, _FrameRecord] = field(default_factory=dict)
    rejected_frames: set[str] = field(default_factory=set)
    frame_refs: dict[str, weakref.ref[Frame]] = field(default_factory=dict)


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
    return sum(
        len(names)
        for doc in documents
        if isinstance(doc, dict)
        and isinstance(nodes := doc.get("nodes"), dict)
        and isinstance(names := nodes.get("nodeName"), list)
    )


def _index_dom_with_owners(
    dom_snap: dict[str, Any],
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
) -> tuple[dict[str, dict[int, DomNodeInfo]], dict[str, dict[int, int]], dict[str, tuple[str, int]]]:
    by_frame, parents_by_frame = index_dom_snapshot_documents(dom_snap, base_offset=base_offset, is_oopif=is_oopif)
    return by_frame, parents_by_frame, extract_dom_frame_owners(dom_snap)


async def _cdp_call(
    cdp: CDPSession,
    method: str,
    params: dict[str, Any] | None,
    *,
    timeout_s: float,
    status: _SessionStatus | None = None,
    raise_on_timeout: bool = False,
) -> dict[str, Any] | None:
    try:
        raw = await asyncio.wait_for(
            cdp.send(method, params) if params is not None else cdp.send(method),
            timeout=timeout_s,
        )
    except TimeoutError as exc:
        if status is not None:
            status.timed_out = True
        if raise_on_timeout:
            raise _MainFrameAXUnavailableError(_AXFailureReason.TIMEOUT) from exc
        return None
    except Exception as exc:
        if is_session_detach_error(exc):
            raise
        return None
    return raw if isinstance(raw, dict) else None


async def _dom_element_count_exceeds_limit(cdp: CDPSession, timeout_s: float, status: _SessionStatus) -> bool:
    """Fast O(1) element-count guard so giant pages skip heavy DOMSnapshot/AX construction."""
    eval_res = await _cdp_call(
        cdp,
        "Runtime.evaluate",
        {"expression": "document.getElementsByTagName('*').length", "returnByValue": True},
        timeout_s=timeout_s,
        status=status,
        raise_on_timeout=True,
    )
    value = (eval_res.get("result") or {}).get("value") if eval_res else None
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
    dom_snap = await _cdp_call(
        cdp,
        "DOMSnapshot.captureSnapshot",
        _DOM_SNAPSHOT_PARAMS,
        timeout_s=cfg.budget(is_main=not is_oopif),
        status=status,
        raise_on_timeout=True,
    )
    if dom_snap is None:
        return {}, {}, {}
    if _count_dom_snapshot_nodes(dom_snap) > _MAX_CDP_AX_DOM_NODES:
        raise _MainFrameAXUnavailableError(_AXFailureReason.SIZE_LIMIT)
    with suppress(Exception):
        return await asyncio.to_thread(_index_dom_with_owners, dom_snap, base_offset=base_offset, is_oopif=is_oopif)
    return {}, {}, {}


async def _resolve_allowed_main_bids(
    cdp: CDPSession,
    cfg: _CollectConfig,
    main_fid: str | None,
    parents_by_frame: Mapping[str, dict[int, int]],
    *,
    status: _SessionStatus,
) -> set[int] | None:
    if cfg.selector is None or main_fid is None:
        return None
    timeout_s = cfg.budget(is_main=True)
    eval_res = await _cdp_call(
        cdp,
        "Runtime.evaluate",
        {"expression": f"document.querySelector({json.dumps(cfg.selector)})", "returnByValue": False},
        timeout_s=timeout_s,
        status=status,
    )
    obj_id = (eval_res.get("result") or {}).get("objectId") if eval_res else None
    if not isinstance(obj_id, str):
        return set()
    try:
        desc = await _cdp_call(cdp, "DOM.describeNode", {"objectId": obj_id}, timeout_s=timeout_s, status=status)
    finally:
        await release_remote_object(cdp, obj_id)
    root_bid = (desc.get("node") or {}).get("backendNodeId") if desc else None
    if not isinstance(root_bid, int):
        return set()
    return await asyncio.to_thread(collect_descendant_bids, root_bid, parents_by_frame.get(main_fid, {}))


async def _get_frame_owner_bid(cdp: CDPSession, frame_id: str, *, timeout_s: float) -> int | None:
    owner = await _cdp_call(cdp, "DOM.getFrameOwner", {"frameId": frame_id}, timeout_s=timeout_s)
    raw_bid = owner.get("backendNodeId") if owner else None
    return raw_bid if isinstance(raw_bid, int) else None


async def _fetch_frame_tree(
    cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    is_oopif: bool,
    status: _SessionStatus,
) -> list[tuple[str, str, bool, str | None]]:
    frame_tree = await _cdp_call(
        cdp,
        "Page.getFrameTree",
        None,
        timeout_s=cfg.budget(is_main=not is_oopif),
        status=status,
        raise_on_timeout=True,
    )
    frames = _walk_frame_tree((frame_tree or {}).get("frameTree") or {}, is_main=not is_oopif)
    if not frames and not is_oopif:
        raise _MainFrameAXUnavailableError(_AXFailureReason.ERROR)
    return frames


def _owner_eligible(
    state: _CollectState,
    parent_dom_map: Mapping[str, Mapping[int, DomNodeInfo]],
    parent_fid: str | None,
    owner_bid: int | None,
) -> bool:
    if parent_fid in state.rejected_frames or (parent_fid is not None and parent_fid not in state.frames):
        return False
    if owner_bid is None:
        return state.allowed_main_bids is None and not parent_dom_map
    if (
        parent_fid == state.main_fid
        and state.allowed_main_bids is not None
        and owner_bid not in state.allowed_main_bids
    ):
        return False
    parent_dom = parent_dom_map.get(parent_fid) if parent_fid is not None else None
    if parent_dom is None:
        return True
    owner_dom = parent_dom.get(owner_bid)
    return owner_dom is not None and owner_dom.visible


def _dom_appears_non_empty(dom_by_frame: Mapping[str, Mapping[int, DomNodeInfo]], main_fid: str | None) -> bool:
    if main_fid is None or main_fid not in dom_by_frame:
        return True
    return any(info.tag not in _NON_CONTENT_DOM_TAGS for info in dom_by_frame[main_fid].values())


async def _collect_session_frames(
    cdp: CDPSession,
    state: _CollectState,
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
    status: _SessionStatus,
    pre_frames: list[tuple[str, str, bool, str | None]] | None = None,
    root_owner: tuple[str, int | None] | None = None,
) -> tuple[list[str], dict[str, dict[int, DomNodeInfo]]]:
    cfg = state.cfg
    if await _dom_element_count_exceeds_limit(cdp, cfg.budget(is_main=not is_oopif), status):
        raise _MainFrameAXUnavailableError(_AXFailureReason.SIZE_LIMIT)

    frames = (
        pre_frames if pre_frames is not None else await _fetch_frame_tree(cdp, cfg, is_oopif=is_oopif, status=status)
    )
    session_dom, parents_by_frame, frame_owners = await _capture_dom_snapshot(
        cdp,
        cfg,
        base_offset=base_offset,
        is_oopif=is_oopif,
        status=status,
    )
    if not is_oopif:
        state.main_fid = frames[0][0] if frames else None
        state.allowed_main_bids = await _resolve_allowed_main_bids(
            cdp,
            cfg,
            state.main_fid,
            parents_by_frame,
            status=status,
        )
        state.dom_non_empty = _dom_appears_non_empty(session_dom, state.main_fid)

    added: list[str] = []
    for idx, (frame_id, frame_url, is_main, parent_id) in enumerate(frames):
        if frame_id in state.frames:
            continue
        owner = (
            root_owner
            if is_oopif and idx == 0 and root_owner is not None
            else frame_owners.get(frame_id, (parent_id, None))
        )
        if not is_main and not (is_oopif and idx == 0) and not _owner_eligible(state, session_dom, owner[0], owner[1]):
            state.rejected_frames.add(frame_id)
            continue
        if (rem := cfg.deadline - time.monotonic()) <= 0:
            if is_main:
                raise _MainFrameAXUnavailableError(_AXFailureReason.TIMEOUT)
            state.iframes_missing = True
            break
        owner_parent, owner_bid = owner
        frame_cap = cfg.main_frame_timeout_s if is_main else cfg.per_frame_timeout_s
        ax_res = await _cdp_call(
            cdp,
            "Accessibility.getFullAXTree",
            {"frameId": frame_id},
            timeout_s=min(frame_cap, rem),
            status=status,
            raise_on_timeout=is_main,
        )
        ax_nodes = ax_res.get("nodes") if ax_res else None
        state.iframes_missing |= not is_main and (not isinstance(ax_nodes, list) or not ax_nodes)
        if not isinstance(ax_nodes, list):
            if is_main:
                raise _MainFrameAXUnavailableError(_AXFailureReason.ERROR)
            continue
        state.frames[frame_id] = _FrameRecord(
            frame_id=frame_id,
            frame_url=frame_url,
            is_main_frame=is_main,
            is_oopif=is_oopif,
            parent_frame_id=owner_parent,
            owner_bid=owner_bid,
            ax_nodes=ax_nodes,
            dom_nodes=session_dom.get(frame_id),
        )
        added.append(frame_id)
    return added, session_dom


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
    total_x = total_y = 0.0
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


def _pw_children_by_parent(page: Page) -> dict[int, list[Frame]]:
    main_frame = getattr(page, "main_frame", None)
    children: dict[int, list[Frame]] = {}
    for frame in getattr(page, "frames", ()) or ():
        if frame is not main_frame and (parent := getattr(frame, "parent_frame", None) or main_frame) is not None:
            children.setdefault(id(parent), []).append(frame)
    return children


def _resolve_owner_parent(owner_bid: int | None, parent_hint: str | None, parent: _ParentSession) -> str:
    if owner_bid is not None:
        if parent_hint is not None and owner_bid in parent.dom.get(parent_hint, ()):
            return parent_hint
        if (matched := next((fid for fid, nodes in parent.dom.items() if owner_bid in nodes), None)) is not None:
            return matched
    return parent_hint or parent.root_fid


async def _collect_one_oopif(
    child_pw: Frame,
    child_cdp: CDPSession,
    parent: _ParentSession,
    state: _CollectState,
    child_status: _SessionStatus,
) -> None:
    sub_frames = await _fetch_frame_tree(child_cdp, state.cfg, is_oopif=True, status=child_status)
    if not sub_frames:
        state.iframes_missing = True
        return
    if (root_fid := sub_frames[0][0]) in state.frames:
        return
    owner_bid = await parent.resolve_owner(root_fid)
    owner_parent = _resolve_owner_parent(owner_bid, sub_frames[0][3], parent)
    if not _owner_eligible(state, parent.dom, owner_parent, owner_bid):
        if owner_bid is None and owner_parent in state.frames:
            state.iframes_missing = True
        state.rejected_frames.add(root_fid)
        return

    offset = await _frame_viewport_offset(child_pw, timeout_s=state.cfg.budget())
    added_fids, sub_dom = await _collect_session_frames(
        child_cdp,
        state,
        base_offset=offset,
        is_oopif=True,
        status=child_status,
        pre_frames=sub_frames,
        root_owner=(owner_parent, owner_bid),
    )
    for fid in added_fids:
        state.frame_refs[fid] = weakref.ref(child_pw)

    child_session = _ParentSession(
        root_fid=root_fid,
        dom=sub_dom,
        resolve_owner=lambda fid: _get_frame_owner_bid(child_cdp, fid, timeout_s=state.cfg.budget()),
    )
    await _collect_child_oopifs(child_pw, child_session, state)


async def _collect_child_oopifs(parent_pw: Frame, parent: _ParentSession, state: _CollectState) -> None:
    # Sibling renderers are independent. A slow attach/detach must not spend the entire snapshot budget for them.
    children = state.pw_children.get(id(parent_pw), ())
    for start in range(0, len(children), _OOPIF_BATCH_SIZE):
        if time.monotonic() >= state.cfg.deadline:
            state.iframes_missing = True
            return
        batch = children[start : start + _OOPIF_BATCH_SIZE]
        await asyncio.gather(*(_collect_child_branch(child, parent, state) for child in batch))


async def _collect_child_branch(child: Frame, parent: _ParentSession, state: _CollectState) -> None:
    try:
        cdp: CDPSession = await asyncio.wait_for(state.new_cdp_session(child), timeout=state.cfg.budget())
    except Exception as exc:
        if "does not have a separate cdp session" not in str(exc).lower():
            state.iframes_missing = True
        # A same-process frame has no separate session, but it can own OOPIFs of its own.
        await _collect_child_oopifs(child, parent, state)
        return
    status = _SessionStatus()
    try:
        await _collect_one_oopif(child, cdp, parent, state, status)
    except Exception:
        state.iframes_missing = True
    finally:
        await detach_cdp_session(cdp, fast=True)


def _group_children(state: _CollectState) -> tuple[dict[str, dict[int, list[str]]], dict[str, list[str]]]:
    assert state.main_fid is not None
    by_owner: dict[str, dict[int, list[str]]] = {}
    unmapped: dict[str, list[str]] = {}
    for fid, frame in state.frames.items():
        if fid == state.main_fid:
            continue
        parent_fid = (
            frame.parent_frame_id
            if frame.parent_frame_id is not None and frame.parent_frame_id in state.frames
            else state.main_fid
        )
        if frame.owner_bid is not None:
            by_owner.setdefault(parent_fid, {}).setdefault(frame.owner_bid, []).append(fid)
        elif state.allowed_main_bids is None:
            unmapped.setdefault(parent_fid, []).append(fid)
    return by_owner, unmapped


def _extend_fids(
    out: list[SnapshotElement],
    fids: list[str],
    cap: int,
    extract: Callable[[str, int], list[SnapshotElement]],
) -> None:
    for child_fid in fids:
        if len(out) >= cap:
            break
        out.extend(extract(child_fid, cap - len(out)))


def _assemble_elements(state: _CollectState, *, limit: int) -> list[SnapshotElement]:
    main_fid = state.main_fid
    if main_fid is None or main_fid not in state.frames:
        return []
    by_owner, unmapped = _group_children(state)
    visited: set[str] = set()

    def _resolve_group(fids: list[str], cap: int) -> list[SnapshotElement]:
        out: list[SnapshotElement] = []
        _extend_fids(out, fids, cap, _extract)
        return out

    def _extract(fid: str, budget: int) -> list[SnapshotElement]:
        if budget <= 0 or fid in visited or (frame := state.frames.get(fid)) is None:
            return []
        visited.add(fid)
        owner_map = by_owner.get(fid)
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
            dom_nodes=frame.dom_nodes,
            allowed_bids=state.allowed_main_bids if frame.is_main_frame else None,
        )
        elements = extract_ax_elements(
            frame.ax_nodes,
            ctx,
            interactive_only=state.cfg.interactive_only,
            max_depth=state.cfg.max_depth,
            remaining_limit=budget,
            child_frame_resolvers=resolvers,
        )
        _extend_fids(elements, unmapped.get(fid, []), budget, _extract)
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


async def _collect_root_oopifs(
    page: Page,
    state: _CollectState,
    main_dom: Mapping[str, Mapping[int, DomNodeInfo]],
    resolve_owner: Callable[[str], Awaitable[int | None]],
) -> None:
    main_pw = getattr(page, "main_frame", None)
    state.pw_children = _pw_children_by_parent(page)
    if callable(state.new_cdp_session) and state.main_fid is not None and main_pw is not None and state.pw_children:
        parent = _ParentSession(root_fid=state.main_fid, dom=main_dom, resolve_owner=resolve_owner)
        await _collect_child_oopifs(main_pw, parent, state)


async def _collect_all_frames(
    page: Page,
    cfg: _CollectConfig,
    *,
    warm_cdp: WarmCDPSession | None,
    new_cdp_session: Any,  # noqa: ANN401 - callable BrowserContext.new_cdp_session or None
) -> _CollectState | _AXFailureReason:
    main_status = _SessionStatus()

    async def _run_main(cdp: CDPSession) -> tuple[_CollectState, dict[str, dict[int, DomNodeInfo]]]:
        main_status.timed_out = False
        state = _CollectState(cfg=cfg, new_cdp_session=new_cdp_session, pw_children={})
        _, main_dom = await _collect_session_frames(
            cdp,
            state,
            base_offset=(0.0, 0.0),
            is_oopif=False,
            status=main_status,
        )
        return state, main_dom

    if warm_cdp is not None:
        try:
            state, main_dom = await warm_cdp.run(
                _run_main,
                timeout_s=lambda: cfg.budget(is_main=True),
                retry_on_detach=True,
                can_retry=lambda: (cfg.deadline - time.monotonic()) > 0.05,
            )
        except Exception as exc:
            if main_status.timed_out:
                await warm_cdp.invalidate(fast=True)
            return _ax_failure_reason(exc)
        await _collect_root_oopifs(page, state, main_dom, lambda fid: _resolve_owner_via_warm(warm_cdp, fid, cfg))
        return state

    if not callable(new_cdp_session):
        return _AXFailureReason.ERROR
    try:
        cdp: CDPSession = await asyncio.wait_for(new_cdp_session(page), timeout=cfg.budget(is_main=True))
    except Exception as exc:
        return _ax_failure_reason(exc)
    try:
        state, main_dom = await _run_main(cdp)
        await _collect_root_oopifs(
            page,
            state,
            main_dom,
            lambda fid: _get_frame_owner_bid(cdp, fid, timeout_s=cfg.budget()),
        )
    except Exception as exc:
        return _ax_failure_reason(exc)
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
    main_frame_timeout_s: float = _DEFAULT_AX_MAIN_FRAME_TIMEOUT_SECONDS,
    per_frame_timeout_s: float = _DEFAULT_AX_FRAME_TIMEOUT_SECONDS,
    total_timeout_s: float = _DEFAULT_AX_TOTAL_TIMEOUT_SECONDS,
) -> CapturedAXSnapshot | _AXFailureReason:
    """Capture a page snapshot via CDP or return a short reason for DOM fallback."""
    new_cdp_session = getattr(getattr(page, "context", None), "new_cdp_session", None)
    cfg = _CollectConfig(
        deadline=time.monotonic() + total_timeout_s,
        main_frame_timeout_s=main_frame_timeout_s,
        per_frame_timeout_s=per_frame_timeout_s,
        interactive_only=interactive_only,
        max_depth=depth,
        selector=selector,
    )
    state = await _collect_all_frames(page, cfg, warm_cdp=warm_cdp, new_cdp_session=new_cdp_session)
    if isinstance(state, str):
        return state

    elements = await asyncio.to_thread(_assemble_elements, state, limit=limit)
    if not elements and selector is None and state.dom_non_empty:
        return _AXFailureReason.EMPTY

    numbered = tuple(replace(el, ref=f"e{idx}") for idx, el in enumerate(elements, start=1))
    title = ""
    with suppress(Exception):
        title = await asyncio.wait_for(page.title(), timeout=max(0.2, min(1.0, main_frame_timeout_s)))
    return CapturedAXSnapshot(
        url=str(getattr(page, "url", "")),
        title=title,
        elements=numbered,
        frame_refs=state.frame_refs,
        iframes_missing=state.iframes_missing,
    )


__all__ = [
    "capture_cdp_ax_snapshot",
]
