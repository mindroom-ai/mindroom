"""CDP ``backendDOMNodeId`` element targeting for warm sessions, Shadow DOM, and iframes."""

from __future__ import annotations

import asyncio
import sys
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

from mindroom.browser.cdp_session import (
    WarmCDPSession,
    detach_cdp_session,
    is_session_detach_error,
    release_remote_object,
)
from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, BrowserInputDeniedError, dispatch_browser_input
from mindroom.browser.page_forms import (
    DOM_POINTER_HELPERS_JS,
    BrowserActionNotSentError,
    dispatch_mouse_click,
    raise_pointer_probe_error,
    refuse_split_pointer_gesture,
    resilient_click,
    resilient_drag,
    resilient_hover,
    scroll_into_view_safe,
    suppress_pointer_preparation_errors,
)

if TYPE_CHECKING:
    import weakref
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence

    from playwright.async_api import CDPSession, Frame, Page

    from mindroom.browser.browser_snapshot_models import SnapshotElement

CDP_ACTION_TIMEOUT_SECONDS = 30.0
_OOPIF_PAINT_SYNC_TIMEOUT_SECONDS = 0.25
_CDP_MODIFIER_BITS: dict[str, int] = {"Alt": 1, "Control": 2, "Meta": 4, "Shift": 8}
_CDP_MOUSE_BUTTONS: dict[Literal["left", "middle", "right"], int] = {"left": 1, "right": 2, "middle": 4}

_IFRAME_CONTENT_BOX_ORIGIN_JS = """el => {
  const rect = el.getBoundingClientRect();
  const cs = window.getComputedStyle(el);
  return [
    rect.left + el.clientLeft + (parseFloat(cs.paddingLeft) || 0),
    rect.top + el.clientTop + (parseFloat(cs.paddingTop) || 0),
  ];
}"""

_SYNC_PAINT_FRAME_JS = """() => new Promise(resolve => {
  if (document.hidden || !document.hasFocus()) { resolve(); return; }
  const timer = setTimeout(resolve, 60);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    clearTimeout(timer);
    resolve();
  }));
})"""

_CDP_CLICK_PROBE_JS = (
    """function(opts) {
  const el = this;
  if (!el.isConnected) return { status: "detached" };
"""
    + DOM_POINTER_HELPERS_JS
    + """
  if (isInert(el)) return { status: "inert" };
  if ((!opts || opts.requireEnabled !== false) && isDisabled(el)) return { status: "disabled" };
  let inSubframe = false;
  try { inSubframe = win !== win.top; } catch { inSubframe = true; }
  if (Boolean(opts && opts.isPlainLeft) && hiddenToggleKind() !== null) {
    const t = probeHiddenToggle();
    if (t.status === "hidden_toggle") {
      return { status: "hidden_toggle", needsCdpHitTest: inSubframe, localX: t.localX, localY: t.localY };
    }
    return t.blocker ? { status: t.status, blocker: t.blocker } : { status: t.status };
  }
  const res = probePointerTarget();
  return res.status === "ok" ? { status: "ok", needsCdpHitTest: inSubframe } : res;
}"""
)

_IS_HIT_TARGET_JS = """function(hit) {
  const el = this;
  for (let n = hit; n; n = n.parentNode || n.host || null) {
    if (n === el) return true;
    if (n.nodeType === 1 && (n.tagName || "").toLowerCase() === "label" && n.control === el) return true;
  }
  if (el.assignedSlot) {
    for (let n = hit; n; n = n.parentNode || n.host || null) {
      if (n === el.assignedSlot) return true;
    }
  }
  return false;
}"""

_JS_CLICK_FALLBACK_JS = """function() {
  if (!this.isConnected) throw new Error('Element is not attached to the DOM');
  if (typeof this.click !== 'function') throw new TypeError('Target element is not clickable');
  this.click();
}"""

_FILL_ELEMENT_JS = """function(val) {
  if (!this.isConnected) throw new Error('Element is not attached to the DOM');
  if (this.disabled || this.readOnly || this.matches?.(':disabled') || this.getAttribute?.('aria-disabled') === 'true') {
    throw new Error('Element is not editable');
  }
  if (typeof this.focus === 'function') this.focus();
  if (this.isContentEditable) {
    this.textContent = val;
  } else if (this instanceof HTMLInputElement || this instanceof HTMLTextAreaElement) {
    const proto = this instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) setter.call(this, val);
    else this.value = val;
  } else {
    throw new TypeError('Target element is not an input, textarea, or contenteditable element');
  }
  this.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
  this.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
}"""

_SELECT_OPTIONS_JS = """function(values) {
  if (!this.isConnected) throw new Error('Element is not attached to the DOM');
  if (!(this instanceof HTMLSelectElement)) throw new TypeError('Target element is not a <select> element');
  const wanted = new Set(values);
  let matched = false;
  for (const opt of Array.from(this.options || [])) {
    const hit = wanted.has(opt.value) || wanted.has(opt.label) || wanted.has(opt.text);
    if (this.multiple) { opt.selected = hit; if (hit) matched = true; }
    else if (hit && !matched) { opt.selected = true; matched = true; }
    else { opt.selected = false; }
  }
  if (!matched) return false;
  this.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
  this.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
  return true;
}"""

_SCROLL_JS = """function(opts) {
  const { direction, pages } = opts;
  const hasTarget = this != null && this !== window && this !== globalThis;
  if (hasTarget && !this.isConnected) throw new Error('Element is not attached to the DOM');
  const doc = (hasTarget ? this.ownerDocument : null) || document;
  const win = doc.defaultView || window;
  const docRoot = doc.scrollingElement || doc.documentElement || doc.body;
  const vertical = direction === "up" || direction === "down";
  const isScrollableStyle = (el) => {
    const ov = vertical ? win.getComputedStyle(el).overflowY : win.getComputedStyle(el).overflowX;
    return ov === "auto" || ov === "scroll" || ov === "overlay";
  };
  const hasScrollRange = (el) => vertical
    ? (el.scrollHeight - el.clientHeight) > 1
    : (el.scrollWidth - el.clientWidth) > 1;
  let sc = hasTarget ? this : docRoot;
  if (hasTarget) {
    while (sc && !(hasScrollRange(sc) && isScrollableStyle(sc))) {
      sc = sc.parentElement || (sc.getRootNode?.()?.host ?? null);
    }
    sc = sc || docRoot || this;
  }
  const isDocRoot = !sc || sc === doc.scrollingElement
    || (doc.scrollingElement == null && (sc === doc.documentElement || sc === doc.body));
  const cw = isDocRoot ? (win.innerWidth || sc?.clientWidth || 0) : sc.clientWidth;
  const ch = isDocRoot ? (win.innerHeight || sc?.clientHeight || 0) : sc.clientHeight;
  const dx = direction === "right" ? Math.round(0.85 * cw * pages)
    : direction === "left" ? -Math.round(0.85 * cw * pages) : 0;
  const dy = direction === "down" ? Math.round(0.85 * ch * pages)
    : direction === "up" ? -Math.round(0.85 * ch * pages) : 0;
  if (isDocRoot) win.scrollBy({ left: dx, top: dy, behavior: "instant" });
  else if (typeof sc.scrollBy === "function") sc.scrollBy({ left: dx, top: dy, behavior: "instant" });
  else { sc.scrollLeft += dx; sc.scrollTop += dy; }
  const scrollX = Math.round(isDocRoot ? (win.scrollX ?? sc?.scrollLeft ?? 0) : sc.scrollLeft);
  const scrollY = Math.round(isDocRoot ? (win.scrollY ?? sc?.scrollTop ?? 0) : sc.scrollTop);
  const maxScrollX = Math.max(0, Math.round((sc?.scrollWidth ?? 0) - cw));
  const maxScrollY = Math.max(0, Math.round((sc?.scrollHeight ?? 0) - ch));
  return {
    direction,
    pages,
    scrollX,
    scrollY,
    maxScrollX,
    maxScrollY,
    atTop: scrollY <= 0,
    atBottom: scrollY >= maxScrollY,
  };
}"""


class _OutsideViewportError(RuntimeError):
    """Internal signal that a resolved CDP quad has no intersection with the visible viewport."""


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    """Target descriptor for a snapshot ref or raw CSS selector.

    Pointer and scroll actions (``click``, ``hover``, ``drag``, ``scroll``) prefer warm CDP targeting whenever
    ``has_cdp_target`` is True so they stay focus-free and surface stale ``backend_dom_node_id`` nodes as
    ``BrowserRefError`` instead of silently re-targeting a positional CSS selector. Form, eval, screenshot, and
    upload actions use ``needs_cdp_targeting`` so main-frame light-DOM refs keep Playwright's form/media helpers
    while Shadow DOM, iframe, and selector-less refs route through warm CDP.
    """

    ref: str | None
    selector: str | None
    backend_dom_node_id: int | None = None
    frame_id: str | None = None
    frame_url: str | None = None
    in_shadow_dom: bool = False
    is_main_frame: bool = True
    is_oopif: bool = False
    oopif_frame: weakref.ref[Frame] | None = None
    dialog_action: Literal["prompt_input", "accept", "dismiss"] | None = None

    @property
    def is_targetable(self) -> bool:
        """Return whether this ref targets a live dialog control, CDP node, or CSS selector."""
        return self.dialog_action is not None or self.backend_dom_node_id is not None or self.selector is not None

    @property
    def has_cdp_target(self) -> bool:
        """Return whether this ref carries a CDP ``backend_dom_node_id`` for warm pointer/scroll dispatch."""
        return self.dialog_action is None and self.backend_dom_node_id is not None

    @property
    def needs_cdp_targeting(self) -> bool:
        """Return whether Playwright main-frame CSS locators cannot reliably address this target."""
        return (
            self.dialog_action is None
            and self.backend_dom_node_id is not None
            and (self.in_shadow_dom or not self.is_main_frame or self.selector is None)
        )

    @property
    def display_target(self) -> str:
        """Return a stable string identifier for tool response payloads."""
        return self.selector or (f"ref:{self.ref}" if self.ref else "")

    @classmethod
    def from_element(cls, element: SnapshotElement, *, oopif_frame: weakref.ref[Frame] | None = None) -> ResolvedRef:
        """Build a ``ResolvedRef`` from one ``SnapshotElement``."""
        return cls(
            ref=element.ref,
            selector=element.selector,
            backend_dom_node_id=element.backend_dom_node_id,
            frame_id=element.frame_id,
            frame_url=element.frame_url,
            in_shadow_dom=element.in_shadow_dom,
            is_main_frame=element.is_main_frame,
            is_oopif=element.is_oopif,
            oopif_frame=oopif_frame,
        )


def _require_selector(target: ResolvedRef) -> str:
    if target.selector is None:
        label = target.display_target or repr(target.ref)
        msg = f"Target {label} is not targetable (missing DOM node and CSS selector)"
        raise ValueError(msg)
    return target.selector


def _raise_probe_error(target: ResolvedRef, probe: Mapping[str, Any]) -> NoReturn:
    raise_pointer_probe_error(target.display_target or target.ref or "target", probe)


_MUTATING_CDP_METHODS = frozenset(
    {"DOM.focus", "DOM.scrollIntoViewIfNeeded", "DOM.setFileInputFiles", "Runtime.callFunctionOn"},
)


def _cdp_mutates(method: str) -> bool:
    return method.startswith("Input.") or method in _MUTATING_CDP_METHODS


async def _cdp_send(
    cdp: CDPSession,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    args = (method,) if params is None else (method, params)
    call = dispatch_browser_input(cdp.send, *args) if _cdp_mutates(method) else cdp.send(*args)
    return await asyncio.wait_for(call, timeout=timeout_s)


async def _cdp_try(
    cdp: CDPSession,
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        return await _cdp_send(cdp, method, params)
    except Exception as exc:
        if is_session_detach_error(exc) or (BROWSER_INPUT_GUARD.get() is not None and _cdp_mutates(method)):
            raise
        return None


async def _call_cdp_function(
    cdp: CDPSession,
    object_id: str,
    function_declaration: str,
    *,
    arguments: list[dict[str, Any]] | None = None,
    await_promise: bool = False,
    user_gesture: bool = False,
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> Any:  # noqa: ANN401 - JS return value
    payload: dict[str, Any] = {
        "objectId": object_id,
        "functionDeclaration": function_declaration,
        "returnByValue": True,
        "awaitPromise": await_promise,
    }
    if user_gesture:
        payload["userGesture"] = True
    if arguments is not None:
        payload["arguments"] = arguments
    response = await _cdp_send(cdp, "Runtime.callFunctionOn", payload, timeout_s=timeout_s)
    if "exceptionDetails" in response:
        details = response["exceptionDetails"]
        exc_obj = details.get("exception") if isinstance(details, dict) else None
        exc_obj_id = exc_obj.get("objectId") if isinstance(exc_obj, dict) else None
        try:
            description = (
                (exc_obj.get("description") if isinstance(exc_obj, dict) else None)
                or (details.get("text") if isinstance(details, dict) else None)
                or "CDP JS call failed"
            )
            raise RuntimeError(str(description))
        finally:
            if isinstance(exc_obj_id, str):
                await release_remote_object(cdp, exc_obj_id)
    return (response.get("result") or {}).get("value")


def _find_live_oopif_frame(page: Page, target: ResolvedRef) -> Frame | None:
    if target.oopif_frame is not None and (live := target.oopif_frame()) is not None and not live.is_detached():
        return live
    if target.frame_url:
        for frame in getattr(page, "frames", ()) or ():
            if not frame.is_detached() and getattr(frame, "url", None) == target.frame_url:
                return frame
    return None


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


async def _scroll_node_into_view(
    cdp: CDPSession,
    backend_node_id: int,
    oopif_frame: Frame | None,
    *,
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> None:
    if oopif_frame is not None:
        for ancestor in reversed(_oopif_frame_chain(oopif_frame)):
            with suppress_pointer_preparation_errors():
                fe = await asyncio.wait_for(ancestor.frame_element(), timeout=timeout_s)
                try:
                    await scroll_into_view_safe(fe, timeout_s=timeout_s)
                finally:
                    with suppress(Exception):
                        await fe.dispose()
    with suppress_pointer_preparation_errors():
        await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_node_id})


async def _sync_oopif_paint(page: Page) -> None:
    """Wait briefly for two animation frames so cross-process scroll and hit-test surfaces commit."""
    if hasattr(page, "evaluate"):
        with suppress(Exception):
            await asyncio.wait_for(page.evaluate(_SYNC_PAINT_FRAME_JS), timeout=_OOPIF_PAINT_SYNC_TIMEOUT_SECONDS)


async def _oopif_offset(frame: Frame, *, timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS) -> tuple[float, float]:
    """Return ``frame``'s live main-viewport content-box origin (accounting for borders, padding, and nesting)."""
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


@asynccontextmanager
async def _open_cdp_session(page: Page, target_obj: Page | Frame, *, label: str) -> AsyncIterator[CDPSession]:
    new_cdp_session = getattr(getattr(page, "context", None), "new_cdp_session", None)
    if new_cdp_session is None or not callable(new_cdp_session):
        msg = f"CDP targeting unavailable for {label}"
        raise RuntimeError(msg)
    cdp: CDPSession = await asyncio.wait_for(new_cdp_session(target_obj), timeout=CDP_ACTION_TIMEOUT_SECONDS)
    try:
        yield cdp
    finally:
        await detach_cdp_session(cdp)


async def _run_with_main_cdp[T](
    page: Page,
    warm_cdp: WarmCDPSession | None,
    operation: Callable[[CDPSession], Awaitable[T]],
    *,
    retry_on_detach: bool = True,
) -> T:
    if warm_cdp is not None:
        guard = BROWSER_INPUT_GUARD.get()
        before = guard.dispatches if guard is not None else 0
        return await warm_cdp.run(
            operation,
            timeout_s=CDP_ACTION_TIMEOUT_SECONDS,
            retry_on_detach=retry_on_detach,
            can_retry=lambda: guard is None or guard.dispatches == before,
        )
    async with _open_cdp_session(page, page, label="main page") as cdp:
        return await operation(cdp)


async def _run_with_target_cdp[T](
    page: Page,
    target: ResolvedRef,
    warm_cdp: WarmCDPSession | None,
    operation: Callable[[CDPSession, Frame | None], Awaitable[T]],
    *,
    retry_on_detach: bool = True,
) -> T:
    if target.is_oopif:
        if (frame := _find_live_oopif_frame(page, target)) is None:
            msg = f"Target iframe for ref {target.ref!r} is no longer attached"
            raise BrowserActionNotSentError(msg)
        async with AsyncExitStack() as stack:
            try:
                cdp = await stack.enter_async_context(_open_cdp_session(page, frame, label=f"ref {target.ref!r}"))
            except Exception as exc:
                msg = f"Target iframe for ref {target.ref!r} could not be attached: {exc}"
                raise BrowserActionNotSentError(msg) from exc
            return await operation(cdp, frame)
    return await _run_with_main_cdp(page, warm_cdp, lambda cdp: operation(cdp, None), retry_on_detach=retry_on_detach)


@asynccontextmanager
async def _resolved_object_id(cdp: CDPSession, backend_node_id: int) -> AsyncIterator[str]:
    resolved = await _cdp_send(cdp, "DOM.resolveNode", {"backendNodeId": backend_node_id})
    obj_id = (resolved.get("object") or {}).get("objectId")
    if not obj_id or not isinstance(obj_id, str):
        msg = f"Could not resolve DOM node {backend_node_id}"
        raise RuntimeError(msg)
    try:
        yield obj_id
    finally:
        await release_remote_object(cdp, obj_id)


def _quad_bounds(quad: Sequence[Any]) -> tuple[float, float, float, float] | None:
    if len(quad) < 8:
        return None
    xs = [float(quad[i]) for i in range(0, 8, 2)]
    ys = [float(quad[i]) for i in range(1, 8, 2)]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    return (min_x, min_y, max_x, max_y) if max_x > min_x and max_y > min_y else None


async def _get_layout_metrics(cdp: CDPSession) -> tuple[float, float, float, float] | None:
    metrics = await _cdp_try(cdp, "Page.getLayoutMetrics")
    vp = (
        (metrics.get("cssVisualViewport") or metrics.get("visualViewport") or metrics.get("cssLayoutViewport"))
        if metrics
        else None
    )
    if not isinstance(vp, dict):
        return None
    width, height = float(vp.get("clientWidth") or 0.0), float(vp.get("clientHeight") or 0.0)
    return (
        (float(vp.get("pageX") or 0.0), float(vp.get("pageY") or 0.0), width, height)
        if width > 0 and height > 0
        else None
    )


async def _fetch_cdp_quads(cdp: CDPSession, backend_node_id: int) -> tuple[tuple[float, float, float, float], ...]:
    raw = await _cdp_try(cdp, "DOM.getContentQuads", {"backendNodeId": backend_node_id})
    quads = tuple(
        bounds
        for quad in (raw.get("quads") if raw else None) or ()
        if isinstance(quad, list) and (bounds := _quad_bounds(quad)) is not None
    )
    if quads:
        return quads
    box = await _cdp_send(cdp, "DOM.getBoxModel", {"backendNodeId": backend_node_id})
    model = box.get("model") or {}
    for key in ("content", "padding", "border"):
        quad = model.get(key)
        if isinstance(quad, list) and (bounds := _quad_bounds(quad)) is not None:
            return (bounds,)
    msg = "Target element has no visible box model"
    raise RuntimeError(msg)


def _select_element_box(
    quads: Sequence[tuple[float, float, float, float]],
    *,
    viewport_size: tuple[float, float] | None = None,
    clip_box: tuple[float, float, float, float] | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
    require_in_viewport: bool = False,
) -> tuple[float, float, float, float, float, float]:
    """Return ``(cx, cy, min_x, min_y, width, height)`` in main-viewport coords from CDP quads."""
    vis_l, vis_t = 0.0, 0.0
    vis_r, vis_b = viewport_size if viewport_size is not None else (float("inf"), float("inf"))
    if clip_box is not None:
        vis_l, vis_t = max(vis_l, clip_box[0]), max(vis_t, clip_box[1])
        vis_r, vis_b = min(vis_r, clip_box[2]), min(vis_b, clip_box[3])

    chosen, visible_rect = quads[0], None
    if viewport_size is not None or clip_box is not None:
        for quad in quads:
            left, top = max(vis_l, quad[0]), max(vis_t, quad[1])
            right, bottom = min(vis_r, quad[2]), min(vis_b, quad[3])
            if right > left and bottom > top:
                chosen, visible_rect = quad, (left, top, right, bottom)
                break
        if visible_rect is None and require_in_viewport:
            raise _OutsideViewportError

    ox, oy = offset
    min_x, min_y, max_x, max_y = chosen[0] + ox, chosen[1] + oy, chosen[2] + ox, chosen[3] + oy
    if visible_rect is not None:
        cx, cy = (visible_rect[0] + visible_rect[2]) / 2.0 + ox, (visible_rect[1] + visible_rect[3]) / 2.0 + oy
    else:
        cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    return cx, cy, min_x, min_y, max_x - min_x, max_y - min_y


async def _get_frame_owner(
    cdp: CDPSession,
    frame_id: str,
    *,
    with_box: bool = False,
) -> tuple[int | None, tuple[float, float, float, float] | None]:
    owner = await _cdp_try(cdp, "DOM.getFrameOwner", {"frameId": frame_id})
    owner_bid = owner.get("backendNodeId") if owner else None
    if not isinstance(owner_bid, int):
        return None, None
    if not with_box:
        return owner_bid, None
    box = await _cdp_try(cdp, "DOM.getBoxModel", {"backendNodeId": owner_bid})
    quad = (box.get("model") or {}).get("content") if box else None
    return owner_bid, (_quad_bounds(quad) if isinstance(quad, list) else None)


async def _get_frame_tree_ids(cdp: CDPSession) -> tuple[str, ...]:
    tree = await _cdp_try(cdp, "Page.getFrameTree")
    frame = (tree.get("frameTree") or {}).get("frame") if tree else None
    if not isinstance(frame, dict):
        return ()
    return tuple(val for key in ("id", "parentId") if isinstance(val := frame.get(key), str) and val)


async def _resolve_oopif_owner_bid(
    page: Page,
    main_cdp: CDPSession,
    frame_id_hints: Sequence[str],
    oopif_frame: Frame,
) -> int | None:
    """Resolve the main-process ``<iframe>`` owner ``backendNodeId`` for an OOPIF (including nested OOPIFs)."""
    seen: set[str] = set()
    for fid in frame_id_hints:
        if fid not in seen:
            seen.add(fid)
            owner_bid, _ = await _get_frame_owner(main_cdp, fid)
            if owner_bid is not None:
                return owner_bid
    for ancestor in _oopif_frame_chain(oopif_frame)[1:]:
        with suppress(Exception):
            async with _open_cdp_session(page, ancestor, label="ancestor iframe") as anc_cdp:
                for fid in await _get_frame_tree_ids(anc_cdp):
                    if fid not in seen:
                        seen.add(fid)
                        owner_bid, _ = await _get_frame_owner(main_cdp, fid)
                        if owner_bid is not None:
                            return owner_bid
    return None


async def _describe_backend_node(cdp: CDPSession, backend_node_id: int | None) -> tuple[str, str]:
    desc = (
        await _cdp_try(cdp, "DOM.describeNode", {"backendNodeId": backend_node_id})
        if isinstance(backend_node_id, int)
        else None
    )
    node = (desc.get("node") or {}) if desc else {}
    if not node:
        return "", "another element"
    tag = str(node.get("localName") or node.get("nodeName") or "node").lower()
    raw_attrs = node.get("attributes")
    attrs: list[Any] = raw_attrs if isinstance(raw_attrs, list) else []
    node_id = next((f"#{attrs[i + 1]}" for i in range(0, len(attrs) - 1, 2) if attrs[i] == "id" and attrs[i + 1]), "")
    return tag, f"<{tag}{node_id}>"


async def _same_process_hit_matches(
    main_cdp: CDPSession,
    target: ResolvedRef,
    *,
    hit_bid: object,
    hit_frame_id: object,
    allow_same_frame: bool,
    backend_node_id: int | None,
    obj_id: str | None,
) -> bool:
    if (backend_node_id is not None and hit_bid == backend_node_id) or (
        allow_same_frame and target.frame_id is not None and hit_frame_id == target.frame_id
    ):
        return True
    if (
        obj_id is None
        or not isinstance(hit_bid, int)
        or (target.frame_id is not None and hit_frame_id != target.frame_id)
    ):
        return False
    try:
        async with _resolved_object_id(main_cdp, hit_bid) as hit_obj_id:
            return bool(
                await _call_cdp_function(main_cdp, obj_id, _IS_HIT_TARGET_JS, arguments=[{"objectId": hit_obj_id}]),
            )
    except Exception as exc:
        if isinstance(exc, BrowserInputDeniedError) or is_session_detach_error(exc):
            raise
        return False


async def _assert_main_frame_hit(
    main_cdp: CDPSession,
    target: ResolvedRef,
    *,
    vp_x: float,
    vp_y: float,
    metrics: tuple[float, float, float, float] | None,
    owner_bid: int | None,
    is_oopif: bool,
    allow_same_frame: bool,
    backend_node_id: int | None = None,
    obj_id: str | None = None,
) -> None:
    """Verify ``(vp_x, vp_y)`` via ``DOM.getNodeForLocation`` so parent overlays block subframe/OOPIF clicks."""
    if metrics is not None and not (0.0 <= vp_x < metrics[2] and 0.0 <= vp_y < metrics[3]):
        _raise_probe_error(target, {"status": "outside_viewport"})
    page_x, page_y = (metrics[0], metrics[1]) if metrics is not None else (0.0, 0.0)
    loc = await _cdp_try(
        main_cdp,
        "DOM.getNodeForLocation",
        {"x": round(vp_x + page_x), "y": round(vp_y + page_y), "includeUserAgentShadowDOM": True},
    )
    if loc is None:
        _raise_probe_error(target, {"status": "obscured", "blocker": "unknown element"})
    hit_bid, hit_frame_id = loc.get("backendNodeId"), loc.get("frameId")
    if owner_bid is not None and hit_bid == owner_bid:
        return
    if not is_oopif and await _same_process_hit_matches(
        main_cdp,
        target,
        hit_bid=hit_bid,
        hit_frame_id=hit_frame_id,
        allow_same_frame=allow_same_frame,
        backend_node_id=backend_node_id,
        obj_id=obj_id,
    ):
        return
    hit_tag, blocker = await _describe_backend_node(main_cdp, hit_bid if isinstance(hit_bid, int) else None)
    if is_oopif and owner_bid is None and hit_tag == "iframe":
        return
    _raise_probe_error(target, {"status": "obscured", "blocker": blocker})


async def _verify_subframe_click_on_main(
    page: Page,
    main_cdp: CDPSession,
    target: ResolvedRef,
    *,
    quads: Sequence[tuple[float, float, float, float]] = (),
    hidden_local: tuple[float, float] | None = None,
    oopif_frame: Frame | None = None,
    oopif_vp: tuple[float, float] | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
    inner_clip_box: tuple[float, float, float, float] | None = None,
    frame_id_hints: Sequence[str] = (),
    backend_node_id: int | None = None,
    obj_id: str | None = None,
) -> tuple[float, float] | None:
    """Resolve main-viewport coordinates and verify main-frame hit testing for same-process and OOPIF subframes."""
    is_oopif = oopif_frame is not None
    metrics = await _get_layout_metrics(main_cdp)
    if is_oopif:
        owner_bid = await _resolve_oopif_owner_bid(page, main_cdp, frame_id_hints, oopif_frame)
        owner_box: tuple[float, float, float, float] | None = None
    else:
        owner_bid, owner_box = (
            await _get_frame_owner(main_cdp, target.frame_id, with_box=True) if target.frame_id else (None, None)
        )

    if hidden_local is not None:
        if is_oopif:
            vp_x, vp_y = offset[0] + hidden_local[0], offset[1] + hidden_local[1]
        else:
            if owner_bid is None or owner_box is None:
                return None
            vp_x, vp_y = owner_box[0] + hidden_local[0], owner_box[1] + hidden_local[1]
            if metrics is not None and not (0.0 <= vp_x < metrics[2] and 0.0 <= vp_y < metrics[3]):
                with suppress_pointer_preparation_errors():
                    await _cdp_send(main_cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": owner_bid})
                assert target.frame_id is not None
                owner_bid, owner_box = await _get_frame_owner(main_cdp, target.frame_id, with_box=True)
                metrics = await _get_layout_metrics(main_cdp)
                if owner_box is None:
                    _raise_probe_error(target, {"status": "outside_viewport"})
                vp_x, vp_y = owner_box[0] + hidden_local[0], owner_box[1] + hidden_local[1]
        coords: tuple[float, float] | None = None
    else:
        ox, oy = offset
        vp_size = oopif_vp if is_oopif else ((metrics[2], metrics[3]) if metrics is not None else None)
        clip_box = (
            ((-ox, -oy, metrics[2] - ox, metrics[3] - oy) if metrics is not None else None) if is_oopif else owner_box
        )
        if inner_clip_box is not None:
            clip_box = (
                inner_clip_box
                if clip_box is None
                else (
                    max(clip_box[0], inner_clip_box[0]),
                    max(clip_box[1], inner_clip_box[1]),
                    min(clip_box[2], inner_clip_box[2]),
                    min(clip_box[3], inner_clip_box[3]),
                )
            )
        try:
            vp_x, vp_y, _, _, _, _ = _select_element_box(
                quads,
                viewport_size=vp_size,
                clip_box=clip_box,
                offset=(ox, oy),
                require_in_viewport=True,
            )
        except _OutsideViewportError:
            _raise_probe_error(target, {"status": "outside_viewport"})
        coords = (vp_x, vp_y)

    await _assert_main_frame_hit(
        main_cdp,
        target,
        vp_x=vp_x,
        vp_y=vp_y,
        metrics=metrics,
        owner_bid=owner_bid,
        is_oopif=is_oopif,
        allow_same_frame=hidden_local is not None,
        backend_node_id=backend_node_id,
        obj_id=obj_id,
    )
    return coords


async def _cdp_scroll_and_box(
    page: Page,
    target: ResolvedRef,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> tuple[float, float, float, float, float, float]:
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id

    async def _run(cdp: CDPSession, oopif_frame: Frame | None) -> tuple[float, float, float, float, float, float]:
        await _scroll_node_into_view(cdp, backend_node_id, oopif_frame)
        if oopif_frame is not None:
            await _sync_oopif_paint(page)
            offset = await _oopif_offset(oopif_frame)
        else:
            offset = (0.0, 0.0)
        return _select_element_box(await _fetch_cdp_quads(cdp, backend_node_id), offset=offset)

    return await _run_with_target_cdp(page, target, warm_cdp, _run, retry_on_detach=True)


async def _call_target_js(
    page: Page,
    target: ResolvedRef,
    function_declaration: str,
    *,
    arguments: list[dict[str, Any]] | None = None,
    await_promise: bool = False,
    scroll_first: bool = False,
    user_gesture: bool = False,
    warm_cdp: WarmCDPSession | None = None,
    retry_on_detach: bool = False,
) -> Any:  # noqa: ANN401 - JS return value
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id

    async def _run(cdp: CDPSession, oopif_frame: Frame | None) -> Any:  # noqa: ANN401
        if scroll_first:
            await _scroll_node_into_view(cdp, backend_node_id, oopif_frame)
        async with _resolved_object_id(cdp, backend_node_id) as obj_id:
            return await _call_cdp_function(
                cdp,
                obj_id,
                function_declaration,
                arguments=arguments,
                await_promise=await_promise,
                user_gesture=user_gesture,
            )

    return await _run_with_target_cdp(page, target, warm_cdp, _run, retry_on_detach=retry_on_detach)


def _cdp_modifiers_mask(modifiers: Sequence[str]) -> int:
    mask = 0
    for mod in modifiers:
        if mod == "ControlOrMeta":
            mask |= 4 if sys.platform == "darwin" else 2
        elif (bit := _CDP_MODIFIER_BITS.get(mod)) is not None:
            mask |= bit
        else:
            msg = f"Unsupported click modifier {mod!r}; supported: Alt, Control, ControlOrMeta, Meta, Shift"
            raise ValueError(msg)
    return mask


async def _dispatch_cdp_mouse_click(
    cdp: CDPSession,
    x: float,
    y: float,
    *,
    button: Literal["left", "middle", "right"] = "left",
    click_count: int = 1,
    modifiers: Sequence[str] = (),
) -> None:
    """Dispatch trusted CDP mouse click events directly on a target session (bypassing stale OOPIF compositor state)."""
    refuse_split_pointer_gesture("direct pointer clicks in a separate-process iframe")
    mod_mask = _cdp_modifiers_mask(modifiers)
    btn_mask = _CDP_MOUSE_BUTTONS[button]
    move_params = {"type": "mouseMoved", "x": x, "y": y, "modifiers": mod_mask}
    for count in range(1, max(1, click_count) + 1):
        base = {"x": x, "y": y, "button": button, "clickCount": count, "modifiers": mod_mask}
        press_params = {"type": "mousePressed", "buttons": btn_mask, **base}
        if count == 1:
            # Pipeline mouseMoved + first mousePressed so hidden-tab OOPIFs flush the move immediately instead of hitting Chromium's 5s ack timeout.
            await asyncio.gather(
                _cdp_send(cdp, "Input.dispatchMouseEvent", move_params),
                _cdp_send(cdp, "Input.dispatchMouseEvent", press_params),
            )
        else:
            await _cdp_send(cdp, "Input.dispatchMouseEvent", press_params)
        await _cdp_send(cdp, "Input.dispatchMouseEvent", {"type": "mouseReleased", "buttons": 0, **base})


async def _dispatch_cdp_mouse_hover(cdp: CDPSession, x: float, y: float) -> None:
    """Dispatch a trusted CDP mouse move directly on a target session without hidden-tab ack stalls."""
    # Pipeline a no-button mouseReleased flush so hidden-tab OOPIFs deliver mouseMoved immediately instead of
    # waiting 5s for Chromium's ack timeout, without firing mouseup/pointerup/click DOM events.
    await asyncio.gather(
        _cdp_send(cdp, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y}),
        _cdp_send(
            cdp,
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": x, "y": y, "button": "none", "buttons": 0},
        ),
    )


async def _verify_child_in_oopif(
    oopif_cdp: CDPSession,
    target: ResolvedRef,
    *,
    quads: Sequence[tuple[float, float, float, float]],
    hidden_local: tuple[float, float] | None,
    backend_node_id: int,
    obj_id: str,
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float]]:
    """Map a same-process child frame target into OOPIF-root viewport coords and verify intra-OOPIF hit testing."""
    assert target.frame_id is not None
    metrics = await _get_layout_metrics(oopif_cdp)
    owner_bid, owner_box = await _get_frame_owner(oopif_cdp, target.frame_id, with_box=True)
    if owner_bid is None or owner_box is None:
        _raise_probe_error(target, {"status": "outside_viewport"})
    if hidden_local is not None:
        vp_x, vp_y = owner_box[0] + hidden_local[0], owner_box[1] + hidden_local[1]
        if metrics is not None and not (0.0 <= vp_x < metrics[2] and 0.0 <= vp_y < metrics[3]):
            with suppress_pointer_preparation_errors():
                await _cdp_send(oopif_cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": owner_bid})
            owner_bid, owner_box = await _get_frame_owner(oopif_cdp, target.frame_id, with_box=True)
            metrics = await _get_layout_metrics(oopif_cdp)
            if owner_bid is None or owner_box is None:
                _raise_probe_error(target, {"status": "outside_viewport"})
            vp_x, vp_y = owner_box[0] + hidden_local[0], owner_box[1] + hidden_local[1]
        resolved_hidden: tuple[float, float] | None = (vp_x, vp_y)
    else:
        try:
            vp_x, vp_y, _, _, _, _ = _select_element_box(
                quads,
                viewport_size=(metrics[2], metrics[3]) if metrics is not None else None,
                clip_box=owner_box,
                require_in_viewport=True,
            )
        except _OutsideViewportError:
            _raise_probe_error(target, {"status": "outside_viewport"})
        resolved_hidden = None
    await _assert_main_frame_hit(
        oopif_cdp,
        target,
        vp_x=vp_x,
        vp_y=vp_y,
        metrics=metrics,
        owner_bid=owner_bid,
        is_oopif=False,
        allow_same_frame=hidden_local is not None,
        backend_node_id=backend_node_id,
        obj_id=obj_id,
    )
    return resolved_hidden, owner_box


async def _probe_click_target(
    page: Page,
    cdp: CDPSession,
    target: ResolvedRef,
    backend_node_id: int,
    oopif_frame: Frame | None,
    *,
    is_plain_left: bool,
    require_enabled: bool = True,
    warm_cdp: WarmCDPSession | None = None,
) -> tuple[float, float] | None:
    await _scroll_node_into_view(cdp, backend_node_id, oopif_frame)
    root_ids: tuple[str, ...] = ()
    inner_clip_box: tuple[float, float, float, float] | None = None
    async with _resolved_object_id(cdp, backend_node_id) as obj_id:
        probe = await _call_cdp_function(
            cdp,
            obj_id,
            _CDP_CLICK_PROBE_JS,
            arguments=[{"value": {"isPlainLeft": is_plain_left, "requireEnabled": require_enabled}}],
        )
        if not isinstance(probe, dict):
            msg = f"Could not inspect target {target.display_target or repr(target.ref)}"
            raise RuntimeError(msg)  # noqa: TRY004
        status = probe.get("status")
        if status not in {"ok", "hidden_toggle"}:
            _raise_probe_error(target, probe)
        hidden_local = (float(probe["localX"]), float(probe["localY"])) if status == "hidden_toggle" else None
        quads = () if hidden_local is not None else await _fetch_cdp_quads(cdp, backend_node_id)
        if oopif_frame is None and probe.get("needsCdpHitTest"):
            return await _verify_subframe_click_on_main(
                page,
                cdp,
                target,
                quads=quads,
                hidden_local=hidden_local,
                backend_node_id=backend_node_id,
                obj_id=obj_id,
            )
        if oopif_frame is not None:
            root_ids = await _get_frame_tree_ids(cdp)
            if target.frame_id and root_ids and target.frame_id != root_ids[0]:
                hidden_local, inner_clip_box = await _verify_child_in_oopif(
                    cdp,
                    target,
                    quads=quads,
                    hidden_local=hidden_local,
                    backend_node_id=backend_node_id,
                    obj_id=obj_id,
                )
    if oopif_frame is not None:
        hints = [*([] if not target.frame_id else [target.frame_id]), *root_ids]
        oopif_metrics = await _get_layout_metrics(cdp) if hidden_local is None else None
        offset = await _oopif_offset(oopif_frame)
        coords = await _run_with_main_cdp(
            page,
            warm_cdp,
            lambda main_cdp: _verify_subframe_click_on_main(
                page,
                main_cdp,
                target,
                quads=quads,
                hidden_local=hidden_local,
                oopif_frame=oopif_frame,
                oopif_vp=(oopif_metrics[2], oopif_metrics[3]) if oopif_metrics is not None else None,
                offset=offset,
                inner_clip_box=inner_clip_box,
                frame_id_hints=tuple(hints),
            ),
            retry_on_detach=True,
        )
        return (coords[0] - offset[0], coords[1] - offset[1]) if coords is not None else None
    if hidden_local is not None:
        return None
    metrics = await _get_layout_metrics(cdp)
    try:
        cx, cy, _, _, _, _ = _select_element_box(
            quads,
            viewport_size=(metrics[2], metrics[3]) if metrics is not None else None,
            require_in_viewport=True,
        )
    except _OutsideViewportError:
        _raise_probe_error(target, {"status": "outside_viewport"})
    return cx, cy


async def _cdp_click(
    page: Page,
    target: ResolvedRef,
    *,
    click_count: int = 1,
    button: Literal["left", "middle", "right"] = "left",
    modifiers: Sequence[str] = (),
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id
    is_plain_left = button == "left" and click_count == 1 and not modifiers

    async def probe(cdp: CDPSession, frame: Frame | None = None) -> tuple[float, float] | None:
        try:
            return await _probe_click_target(
                page,
                cdp,
                target,
                backend_node_id,
                frame,
                is_plain_left=is_plain_left,
                warm_cdp=warm_cdp,
            )
        except (BrowserInputDeniedError, TimeoutError):
            raise  # Preserve the denial; let the warm session handle timeout invalidation.
        except Exception as exc:
            # This probe (including the main-frame hit test) runs before both mouse and JS clicks.
            raise BrowserActionNotSentError(str(exc)) from exc

    if target.is_oopif:

        async def _run_oopif_click(oopif_cdp: CDPSession, oopif_frame: Frame | None) -> None:
            coords = await probe(oopif_cdp, oopif_frame)
            if coords is None:
                async with _resolved_object_id(oopif_cdp, backend_node_id) as obj_id:
                    await _call_cdp_function(oopif_cdp, obj_id, _JS_CLICK_FALLBACK_JS, user_gesture=True)
                return
            await _dispatch_cdp_mouse_click(
                oopif_cdp,
                coords[0],
                coords[1],
                button=button,
                click_count=click_count,
                modifiers=modifiers,
            )

        await _run_with_target_cdp(page, target, warm_cdp, _run_oopif_click, retry_on_detach=False)
        return
    coords = await _run_with_main_cdp(
        page,
        warm_cdp,
        probe,
        retry_on_detach=True,
    )
    if coords is None:
        await _call_target_js(
            page,
            target,
            _JS_CLICK_FALLBACK_JS,
            user_gesture=True,
            warm_cdp=warm_cdp,
            retry_on_detach=False,
        )
        return
    await dispatch_mouse_click(
        page,
        coords[0],
        coords[1],
        button=button,
        click_count=click_count,
        modifiers=modifiers,
    )


async def _cdp_fill(page: Page, target: ResolvedRef, value: str, *, warm_cdp: WarmCDPSession | None = None) -> None:
    await _call_target_js(
        page,
        target,
        _FILL_ELEMENT_JS,
        arguments=[{"value": value}],
        scroll_first=True,
        warm_cdp=warm_cdp,
        retry_on_detach=False,
    )


async def _target_center(
    page: Page,
    target: ResolvedRef,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> tuple[float, float]:
    if target.has_cdp_target:
        cx, cy, _, _, _, _ = await _cdp_scroll_and_box(page, target, warm_cdp=warm_cdp)
        return cx, cy
    selector = _require_selector(target)
    locator = page.locator(selector).first
    with suppress(Exception):
        await scroll_into_view_safe(locator)
    box = await locator.bounding_box()
    if box is None:
        msg = f"Target element {selector!r} has no bounding box"
        raise RuntimeError(msg)
    return float(box["x"]) + float(box["width"]) / 2.0, float(box["y"]) + float(box["height"]) / 2.0


async def cdp_evaluate(
    page: Page,
    target: ResolvedRef,
    fn: str,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> Any:  # noqa: ANN401 - JS value
    """Evaluate ``fn`` against a CDP-addressed element without auto-retrying side effects."""
    return await _call_target_js(
        page,
        target,
        f"function() {{ const __fn = ({fn}); return typeof __fn === 'function' ? __fn(this) : __fn; }}",
        await_promise=True,
        warm_cdp=warm_cdp,
        retry_on_detach=False,
    )


async def cdp_screenshot(
    page: Page,
    target: ResolvedRef,
    *,
    image_type: Literal["png", "jpeg"] = "png",
    warm_cdp: WarmCDPSession | None = None,
) -> bytes:
    """Capture an element screenshot via viewport clipping for a CDP-addressed target."""
    _, _, x, y, width, height = await _cdp_scroll_and_box(page, target, warm_cdp=warm_cdp)
    return await dispatch_browser_input(
        page.screenshot,
        type=image_type,
        clip={"x": max(0.0, x), "y": max(0.0, y), "width": max(1.0, width), "height": max(1.0, height)},
    )


async def cdp_set_input_files(
    page: Page,
    target: ResolvedRef,
    staged_paths: list[str],
    *,
    warm_cdp: WarmCDPSession | None = None,
    on_handoff: Callable[[], None] | None = None,
) -> None:
    """Attach files to a CDP-addressed ``<input type=file>`` element without auto-retrying side effects."""
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id

    async def set_files(cdp: CDPSession, _: Frame | None) -> None:
        async def send() -> dict[str, Any]:
            if on_handoff is not None:
                on_handoff()
            return await cdp.send("DOM.setFileInputFiles", {"files": staged_paths, "backendNodeId": backend_node_id})

        await asyncio.wait_for(dispatch_browser_input(send), timeout=CDP_ACTION_TIMEOUT_SECONDS)

    await _run_with_target_cdp(page, target, warm_cdp, set_files, retry_on_detach=False)


async def dispatch_click(
    page: Page,
    target: ResolvedRef,
    request: Mapping[str, Any],
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Click a resolved target using warm CDP targeting when available or Playwright CSS locators."""
    click_kwargs: dict[str, Any] = {}
    if request.get("doubleClick") is True:
        click_kwargs["click_count"] = 2
    raw_button = request.get("button")
    button: Literal["left", "middle", "right"] | None = None
    if raw_button is not None:
        if not isinstance(raw_button, str) or raw_button.strip() not in {"left", "middle", "right"}:
            msg = f"Unsupported click button {raw_button!r}; supported: left, middle, right"
            raise ValueError(msg)
        button = cast("Literal['left', 'middle', 'right']", raw_button.strip())
        click_kwargs["button"] = button
    raw_modifiers = request.get("modifiers")
    modifiers = [str(m) for m in raw_modifiers] if isinstance(raw_modifiers, list) else []
    if isinstance(raw_modifiers, list):
        click_kwargs["modifiers"] = modifiers
    if target.has_cdp_target:
        await _cdp_click(
            page,
            target,
            click_count=int(click_kwargs.get("click_count", 1)),
            button=button or "left",
            modifiers=modifiers,
            warm_cdp=warm_cdp,
        )
        return
    await resilient_click(page, _require_selector(target), click_kwargs=click_kwargs)


async def dispatch_type(
    page: Page,
    target: ResolvedRef,
    *,
    text: str,
    slowly: bool,
    submit: bool,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Type or fill into a resolved target using Playwright locators or CDP targeting."""
    if not target.needs_cdp_targeting:
        locator = page.locator(_require_selector(target)).first
        await (
            dispatch_browser_input(locator.type, text, delay=75)
            if slowly
            else dispatch_browser_input(locator.fill, text)
        )
        if submit:
            await dispatch_browser_input(locator.press, "Enter")
        return
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id
    if slowly:

        async def _focus_node(cdp: CDPSession, oopif_frame: Frame | None) -> None:
            await _scroll_node_into_view(cdp, backend_node_id, oopif_frame)
            if await _cdp_try(cdp, "DOM.focus", {"backendNodeId": backend_node_id}) is None:
                async with _resolved_object_id(cdp, backend_node_id) as obj_id:
                    await _call_cdp_function(
                        cdp,
                        obj_id,
                        "function() { if (!this.isConnected) throw new Error('Element is not attached to the DOM'); this.focus(); }",
                        user_gesture=True,
                    )

        await _run_with_target_cdp(page, target, warm_cdp, _focus_node, retry_on_detach=True)
        await dispatch_browser_input(page.keyboard.type, text, delay=75)
    else:
        await _cdp_fill(page, target, text, warm_cdp=warm_cdp)
    if submit:
        await dispatch_browser_input(page.keyboard.press, "Enter")


async def dispatch_hover(
    page: Page,
    target: ResolvedRef,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Hover over a resolved target using warm CDP targeting when available or Playwright locators."""
    if target.has_cdp_target:
        if target.is_oopif:
            assert target.backend_dom_node_id is not None
            backend_node_id = target.backend_dom_node_id

            async def _run_oopif_hover(oopif_cdp: CDPSession, oopif_frame: Frame | None) -> None:
                coords = await _probe_click_target(
                    page,
                    oopif_cdp,
                    target,
                    backend_node_id,
                    oopif_frame,
                    is_plain_left=False,
                    require_enabled=False,
                    warm_cdp=warm_cdp,
                )
                assert coords is not None
                await _dispatch_cdp_mouse_hover(oopif_cdp, coords[0], coords[1])

            await _run_with_target_cdp(page, target, warm_cdp, _run_oopif_hover, retry_on_detach=False)
            return
        cx, cy, _, _, _, _ = await _cdp_scroll_and_box(page, target, warm_cdp=warm_cdp)
        await dispatch_browser_input(page.mouse.move, cx, cy)
        return
    await resilient_hover(page, _require_selector(target))


async def dispatch_drag(
    page: Page,
    start: ResolvedRef,
    end: ResolvedRef,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Drag between two resolved targets using warm CDP coordinates when available or Playwright drag_and_drop."""
    if not (start.has_cdp_target or end.has_cdp_target):
        await resilient_drag(page, _require_selector(start), _require_selector(end))
        return
    refuse_split_pointer_gesture("drags that require direct coordinate dispatch")
    sx, sy = await _target_center(page, start, warm_cdp=warm_cdp)
    ex, ey = await _target_center(page, end, warm_cdp=warm_cdp)
    pressed = False
    try:
        await dispatch_browser_input(page.mouse.move, sx, sy)
        await dispatch_browser_input(page.mouse.down)
        pressed = True
        await dispatch_browser_input(page.mouse.move, ex, ey, steps=5)
        await page.mouse.up()
        pressed = False
    finally:
        if pressed:
            with suppress(Exception):
                await page.mouse.up()


async def dispatch_select(
    page: Page,
    target: ResolvedRef,
    values: list[str],
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Select options on a resolved target using Playwright select_option or CDP targeting."""
    if not target.needs_cdp_targeting:
        await dispatch_browser_input(page.select_option, _require_selector(target), values)
        return
    matched = await _call_target_js(
        page,
        target,
        _SELECT_OPTIONS_JS,
        arguments=[{"value": values}],
        warm_cdp=warm_cdp,
        retry_on_detach=False,
    )
    if not matched:
        msg = f"No matching <option> found for values {values!r}"
        raise ValueError(msg)


async def dispatch_fill(
    page: Page,
    target: ResolvedRef,
    value: str,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Fill a single form field using Playwright locators or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_fill(page, target, value, warm_cdp=warm_cdp)
        return
    await dispatch_browser_input(page.locator(_require_selector(target)).first.fill, value)


async def dispatch_scroll(
    page: Page,
    target: ResolvedRef | None,
    *,
    direction: Literal["up", "down", "left", "right"],
    pages: float = 1.0,
    warm_cdp: WarmCDPSession | None = None,
) -> dict[str, Any]:
    """Scroll the viewport or a resolved container instantly by ``0.85 * size * pages``."""
    scroll_opts = {"direction": direction, "pages": pages}
    if target is None:
        raw = await dispatch_browser_input(page.evaluate, f"(opts) => ({_SCROLL_JS}).call(null, opts)", scroll_opts)
    elif target.has_cdp_target:
        raw = await _call_target_js(
            page,
            target,
            _SCROLL_JS,
            arguments=[{"value": scroll_opts}],
            warm_cdp=warm_cdp,
            retry_on_detach=False,
        )
    else:
        locator = page.locator(_require_selector(target)).first
        raw = await dispatch_browser_input(
            locator.evaluate,
            f"(el, opts) => ({_SCROLL_JS}).call(el, opts)",
            scroll_opts,
        )
    if not isinstance(raw, dict):
        msg = "Scroll action did not return scroll metrics"
        raise RuntimeError(msg)  # noqa: TRY004
    return raw


__all__ = [
    "CDP_ACTION_TIMEOUT_SECONDS",
    "ResolvedRef",
    "cdp_evaluate",
    "cdp_screenshot",
    "cdp_set_input_files",
    "dispatch_click",
    "dispatch_drag",
    "dispatch_fill",
    "dispatch_hover",
    "dispatch_scroll",
    "dispatch_select",
    "dispatch_type",
]
