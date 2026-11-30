"""CDP Accessibility + DOMSnapshot page snapshot engine with redaction and dialog virtualization."""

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
    IGNORED_DEPTH_ROLES,
    INTERACTIVE_AX_ROLES,
    MAX_SNAPSHOT_NAME_CHARS,
    MAX_SNAPSHOT_VALUE_CHARS,
    REDACTED_VALUE,
    SKIPPED_CONTENT_ROLES,
    ActiveDialog,
    CapturedAXSnapshot,
    SnapshotElement,
    format_snapshot_element_line,
    format_virtual_dialog,
    is_luhn_valid,
    is_sensitive_field,
    redact_secrets,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from playwright.async_api import CDPSession, Frame, Page

DEFAULT_AX_FRAME_TIMEOUT_SECONDS = 0.5
DEFAULT_AX_TOTAL_TIMEOUT_SECONDS = 1.0

_DOM_SNAPSHOT_PARAMS: dict[str, Any] = {
    "computedStyles": ["opacity", "visibility", "display"],
    "includeDOMRects": True,
    "includePaintOrder": True,
}


@dataclass(frozen=True, slots=True)
class _CollectConfig:
    deadline: float
    per_frame_timeout_s: float
    interactive_only: bool
    max_depth: int
    selector: str | None

    def budget(self) -> float:
        return min(self.per_frame_timeout_s, max(0.05, self.deadline - time.monotonic()))


@dataclass(frozen=True, slots=True)
class _FrameContext:
    frame_id: str
    frame_url: str
    is_main_frame: bool
    is_oopif: bool
    dom_nodes: Mapping[int, DomNodeInfo] | None
    allowed_bids: set[int] | None


def _ax_str(field_obj: object) -> str:
    if not isinstance(field_obj, dict):
        return ""
    val = field_obj.get("value")
    return "" if val is None or isinstance(val, bool) else str(val)


def _ax_props(node: Mapping[str, Any]) -> dict[str, Any]:
    raw_props = node.get("properties")
    if not isinstance(raw_props, list):
        return {}
    return {
        entry["name"]: entry["value"].get("value")
        for entry in raw_props
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("value"), dict)
    }


def _compute_ax_depths(ax_nodes: list[dict[str, Any]]) -> dict[str, int]:
    by_id = {str(n["nodeId"]): n for n in ax_nodes if isinstance(n, dict) and "nodeId" in n}
    depths: dict[str, int] = {}

    def _depth(node_id: str) -> int:
        if node_id in depths:
            return depths[node_id]
        node = by_id.get(node_id)
        if node is None:
            return 0
        parent_id = node.get("parentId")
        if not isinstance(parent_id, str) or parent_id not in by_id:
            depths[node_id] = 0
            return 0
        depths[node_id] = 0
        step = 0 if node.get("ignored") or _ax_str(node.get("role")).lower() in IGNORED_DEPTH_ROLES else 1
        depths[node_id] = _depth(parent_id) + step
        return depths[node_id]

    for nid in by_id:
        _depth(nid)
    return depths


def _parse_checked(raw_checked: object) -> bool | str | None:
    if raw_checked in {True, "true"}:
        return True
    if raw_checked == "mixed":
        return "mixed"
    return False if raw_checked in {False, "false"} else None


def _build_snapshot_element(
    node: Mapping[str, Any],
    ctx: _FrameContext,
    *,
    interactive_only: bool,
) -> SnapshotElement | None:
    role = _ax_str(node.get("role")).strip()
    role_lower = role.lower()
    if not role or role_lower in SKIPPED_CONTENT_ROLES:
        return None
    props = _ax_props(node)
    is_interactive = role_lower in INTERACTIVE_AX_ROLES or bool(props.get("editable"))
    if interactive_only and not is_interactive:
        return None

    raw_bid = node.get("backendDOMNodeId")
    bid = raw_bid if isinstance(raw_bid, int) else None
    if ctx.allowed_bids is not None and (bid is None or bid not in ctx.allowed_bids):
        return None

    dom = ctx.dom_nodes.get(bid) if (ctx.dom_nodes is not None and bid is not None) else None
    if ctx.dom_nodes is not None and bid is not None and (dom is None or not dom.visible):
        return None

    name = redact_secrets(" ".join(_ax_str(node.get("name")).split())[:MAX_SNAPSHOT_NAME_CHARS])
    ax_val = _ax_str(node.get("value"))
    raw_val = ax_val if ax_val != "" else (dom.raw_value if dom is not None else None)
    if not interactive_only and not name and not raw_val and not is_interactive:
        return None

    sensitive = is_sensitive_field(
        input_type=dom.input_type if dom is not None else "",
        autocomplete=dom.autocomplete if dom is not None else "",
        ax_properties=props,
        role=role,
    )
    value = (
        REDACTED_VALUE
        if raw_val and sensitive
        else (redact_secrets(" ".join(raw_val.split()))[:MAX_SNAPSHOT_VALUE_CHARS] if raw_val else None)
    )
    return SnapshotElement(
        ref="",
        role=role,
        name=name,
        value=value,
        focused=bool(props.get("focused")),
        selected=bool(props.get("selected")),
        checked=_parse_checked(props.get("checked")),
        disabled=bool(props.get("disabled")),
        expanded=props.get("expanded") if isinstance(props.get("expanded"), bool) else None,
        frame_id=ctx.frame_id,
        backend_dom_node_id=bid,
        bounds=dom.bounds if dom is not None else None,
        selector=dom.selector if dom is not None else None,
        tag=dom.tag if dom is not None else "",
        input_type=dom.input_type if dom is not None else "",
        in_shadow_dom=dom.in_shadow_dom if dom is not None else False,
        is_main_frame=ctx.is_main_frame,
        is_oopif=ctx.is_oopif,
        frame_url=ctx.frame_url,
    )


def _extract_ax_elements(
    ax_nodes: list[dict[str, Any]],
    ctx: _FrameContext,
    *,
    interactive_only: bool,
    max_depth: int,
    remaining_limit: int,
) -> list[SnapshotElement]:
    depths = _compute_ax_depths(ax_nodes)
    results: list[SnapshotElement] = []
    for node in ax_nodes:
        if len(results) >= remaining_limit:
            break
        if not isinstance(node, dict) or node.get("ignored") or depths.get(str(node.get("nodeId", "")), 0) > max_depth:
            continue
        element = _build_snapshot_element(node, ctx, interactive_only=interactive_only)
        if element is not None:
            results.append(element)
    return results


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
    return collect_descendant_bids(root_bid, parent_bids) if isinstance(root_bid, int) else set()


async def _collect_session_snapshot(
    cdp: CDPSession,
    cfg: _CollectConfig,
    *,
    base_offset: tuple[float, float],
    is_oopif: bool,
    remaining_limit: int,
) -> tuple[list[SnapshotElement], set[str], set[str]]:
    frame_tree = await asyncio.wait_for(cdp.send("Page.getFrameTree"), timeout=cfg.budget())
    frames = _walk_frame_tree(frame_tree.get("frameTree") or {}, is_main=not is_oopif)

    dom_by_frame: dict[str, dict[int, DomNodeInfo]] = {}
    parents_by_frame: dict[str, dict[int, int]] = {}
    with suppress(Exception):
        dom_snap = await asyncio.wait_for(
            cdp.send("DOMSnapshot.captureSnapshot", _DOM_SNAPSHOT_PARAMS),
            timeout=cfg.budget(),
        )
        dom_by_frame, parents_by_frame = index_dom_snapshot_documents(dom_snap, base_offset=base_offset)

    allowed_main_bids: set[int] | None = None
    if cfg.selector is not None and not is_oopif and frames:
        try:
            allowed_main_bids = await _resolve_selector_bids(
                cdp,
                cfg.selector,
                parents_by_frame.get(frames[0][0], {}),
                cfg.budget(),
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
            break
        ax_res: dict[str, Any] | None = None
        with suppress(Exception):
            ax_res = await asyncio.wait_for(
                cdp.send("Accessibility.getFullAXTree", {"frameId": frame_id}),
                timeout=min(cfg.per_frame_timeout_s, rem),
            )
        ax_nodes = ax_res.get("nodes") if isinstance(ax_res, dict) else None
        if not isinstance(ax_nodes, list):
            continue
        ctx = _FrameContext(
            frame_id=frame_id,
            frame_url=frame_url,
            is_main_frame=is_main,
            is_oopif=is_oopif,
            dom_nodes=dom_by_frame.get(frame_id),
            allowed_bids=allowed_main_bids if is_main else None,
        )
        collected.extend(
            _extract_ax_elements(
                ax_nodes,
                ctx,
                interactive_only=cfg.interactive_only,
                max_depth=cfg.max_depth,
                remaining_limit=remaining_limit - len(collected),
            ),
        )
    return collected, seen_frame_ids, seen_urls


async def _frame_viewport_offset(frame: Frame, *, timeout_s: float) -> tuple[float, float]:
    ox, oy = 0.0, 0.0
    curr: Frame | None = frame
    while curr is not None and getattr(curr, "parent_frame", None) is not None:
        with suppress(Exception):
            fe = await asyncio.wait_for(curr.frame_element(), timeout=timeout_s)
            box = await asyncio.wait_for(fe.bounding_box(), timeout=timeout_s)
            if isinstance(box, dict):
                ox += float(box.get("x", 0.0))
                oy += float(box.get("y", 0.0))
        curr = curr.parent_frame
    return ox, oy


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
            frame_cdp = await asyncio.wait_for(new_cdp_session(frame), timeout=min(cfg.per_frame_timeout_s, rem))
        if frame_cdp is None:
            continue
        try:
            with suppress(Exception):
                offset = await _frame_viewport_offset(frame, timeout_s=cfg.budget())
                sub_elements, sub_fids, _ = await _collect_session_snapshot(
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
                await frame_cdp.detach()


async def capture_cdp_ax_snapshot(
    page: Page,
    *,
    limit: int,
    depth: int,
    interactive_only: bool,
    selector: str | None = None,
    active_dialog: ActiveDialog | None = None,
    per_frame_timeout_s: float = DEFAULT_AX_FRAME_TIMEOUT_SECONDS,
    total_timeout_s: float = DEFAULT_AX_TOTAL_TIMEOUT_SECONDS,
) -> CapturedAXSnapshot | None:
    """Capture a page snapshot via short-lived CDP sessions; return ``None`` if CDP is unavailable."""
    new_cdp_session = getattr(getattr(page, "context", None), "new_cdp_session", None)
    if not callable(new_cdp_session):
        return None
    cfg = _CollectConfig(
        deadline=time.monotonic() + total_timeout_s,
        per_frame_timeout_s=per_frame_timeout_s,
        interactive_only=interactive_only,
        max_depth=depth,
        selector=selector,
    )
    try:
        cdp: CDPSession = await asyncio.wait_for(
            new_cdp_session(page),
            timeout=min(per_frame_timeout_s, total_timeout_s),
        )
    except Exception:
        return None

    frame_refs: dict[str, weakref.ref[Frame]] = {}
    try:
        elements, seen_frame_ids, seen_urls = await _collect_session_snapshot(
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
            await cdp.detach()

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

    numbered = tuple(replace(el, ref=f"e{idx}") for idx, el in enumerate(elements, start=1))
    title = ""
    with suppress(Exception):
        title = await asyncio.wait_for(page.title(), timeout=max(0.2, min(1.0, per_frame_timeout_s * 2)))
    return CapturedAXSnapshot(
        url=str(getattr(page, "url", "")),
        title=title,
        elements=numbered,
        frame_refs=frame_refs,
        active_dialog=active_dialog,
    )


__all__ = [
    "DEFAULT_AX_FRAME_TIMEOUT_SECONDS",
    "DEFAULT_AX_TOTAL_TIMEOUT_SECONDS",
    "REDACTED_VALUE",
    "ActiveDialog",
    "CapturedAXSnapshot",
    "SnapshotElement",
    "capture_cdp_ax_snapshot",
    "format_snapshot_element_line",
    "format_virtual_dialog",
    "is_luhn_valid",
    "is_sensitive_field",
    "redact_secrets",
]
