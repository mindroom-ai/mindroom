"""CDP ``backendDOMNodeId`` element targeting for warm sessions, Shadow DOM, and iframes."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

from mindroom.browser.cdp_session import (
    CDP_DETACH_TIMEOUT_SECONDS,
    WarmCDPSession,
    detach_cdp_session,
    is_session_detach_error,
    release_remote_object,
)
from mindroom.browser.page_forms import (
    dispatch_mouse_click,
    resilient_click,
    resilient_drag,
    resilient_hover,
    scroll_into_view_safe,
)

if TYPE_CHECKING:
    import weakref
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence

    from playwright.async_api import CDPSession, Frame, Page

    from mindroom.browser.browser_snapshot_models import SnapshotElement

CDP_ACTION_TIMEOUT_SECONDS = 30.0
_OOPIF_PAINT_SYNC_TIMEOUT_SECONDS = 0.25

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

_CDP_CLICK_PROBE_JS = """function(opts) {
  const el = this;
  if (!el.isConnected) return { status: "detached" };
  const doc = el.ownerDocument || document;
  const win = doc.defaultView || window;
  const walkUp = (node, pred) => {
    for (let n = node; n; n = n.parentNode || n.host || null) {
      if (pred(n)) return true;
    }
    return false;
  };
  const isInert = (node) => walkUp(node, (n) => n.nodeType === 1 && Boolean(n.hasAttribute?.("inert")));
  const hasDisplayNone = (node) => walkUp(node, (n) => n.nodeType === 1 && win.getComputedStyle(n).display === "none");
  const isIn = (hit, target) => walkUp(hit, (n) => n === target);
  const isLabelFor = (hit) => walkUp(
    hit,
    (n) => n.nodeType === 1 && (n.tagName || "").toLowerCase() === "label" && n.control === el,
  );
  if (isInert(el)) return { status: "inert" };
  if (el.disabled || el.matches?.(":disabled") || el.getAttribute?.("aria-disabled") === "true") {
    return { status: "disabled" };
  }
  const pickRect = (node) => {
    if (!node || !node.isConnected) return null;
    const rects = (typeof node.getClientRects === "function" ? Array.from(node.getClientRects()) : [])
      .filter((r) => r.width > 0 && r.height > 0);
    const hit = rects.find((r) => r.right > 0 && r.left < win.innerWidth && r.bottom > 0 && r.top < win.innerHeight) || rects[0];
    if (hit) return hit;
    const b = node.getBoundingClientRect();
    return b.width > 0 && b.height > 0 ? b : null;
  };
  const clampedCenter = (r) => {
    const l = Math.max(0, r.left), ri = Math.min(win.innerWidth, r.right);
    const t = Math.max(0, r.top), b = Math.min(win.innerHeight, r.bottom);
    return ri > l && b > t ? [(l + ri) / 2, (t + b) / 2] : null;
  };
  const desc = (n) => (n ? `<${(n.tagName || "").toLowerCase() || "node"}${n.id ? "#" + n.id : ""}>` : "unknown element");
  const pierceTopHit = (cx, cy, targetNode) => {
    const closedRoots = new Map();
    for (let r = targetNode.getRootNode?.(); r && r !== doc && r.host; r = r.host.getRootNode?.()) {
      closedRoots.set(r.host, r);
    }
    let root = doc, top = null;
    const seen = new Set();
    for (let guard = 0; guard < 16; guard++) {
      const next = typeof root.elementsFromPoint === "function"
        ? (root.elementsFromPoint(cx, cy)[0] ?? null)
        : (typeof root.elementFromPoint === "function" ? root.elementFromPoint(cx, cy) : null);
      if (!next) break;
      top = next;
      const nextRoot = next.shadowRoot || closedRoots.get(next) || null;
      if (nextRoot && !seen.has(nextRoot) && next !== targetNode) {
        seen.add(nextRoot);
        root = nextRoot;
        continue;
      }
      break;
    }
    return top;
  };
  let inSubframe = false;
  try { inSubframe = win !== win.top; } catch { inSubframe = true; }

  const isPlainLeft = Boolean(opts && opts.isPlainLeft);
  const tag = (el.tagName || "").toLowerCase();
  const inputType = (el.getAttribute?.("type") || "").toLowerCase();
  const style = win.getComputedStyle(el);
  const rawRect = el.getBoundingClientRect();
  const isHiddenToggle = tag === "input" && (inputType === "checkbox" || inputType === "radio") && (
    style.display === "none" || style.visibility === "hidden"
    || rawRect.width <= 1 || rawRect.height <= 1
    || style.clip === "rect(0px, 0px, 0px, 0px)" || style.clipPath === "inset(50%)"
    || Number.parseFloat(style.opacity) === 0
  );
  if (isHiddenToggle && isPlainLeft) {
    const rootNode = el.getRootNode?.() || doc;
    const label = el.labels?.[0]
      || (el.id && typeof rootNode.querySelector === "function" ? rootNode.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null)
      || el.closest?.("label");
    if (label && isInert(label)) return { status: "inert" };
    const isVis = (n) => {
      if (!n || !n.isConnected) return false;
      const st = win.getComputedStyle(n);
      return st.display !== "none" && st.visibility !== "hidden" && Number.parseFloat(st.opacity) > 0 && st.pointerEvents !== "none";
    };
    const probeTarget = (label && isVis(label) && pickRect(label)) ? label
      : pickRect(el) ? el
      : (el.parentElement && isVis(el.parentElement) && pickRect(el.parentElement)) ? el.parentElement
      : null;
    if (!probeTarget) return { status: "hidden" };
    const probeIsLabel = probeTarget === label;
    const testToggle = () => {
      const tRect = pickRect(probeTarget);
      const tCenter = tRect ? clampedCenter(tRect) : null;
      if (!tCenter) return { status: tRect ? "outside_viewport" : "hidden" };
      const topHit = pierceTopHit(tCenter[0], tCenter[1], probeTarget);
      const ok = Boolean(topHit && (
        isIn(topHit, el) || (probeIsLabel && isIn(topHit, label)) || (!probeIsLabel && isIn(el, topHit))
      ));
      return ok
        ? { status: "hidden_toggle", needsCdpHitTest: inSubframe, localX: tCenter[0], localY: tCenter[1] }
        : { status: "obscured", blocker: desc(topHit) };
    };
    let toggleRes = testToggle();
    if (toggleRes.status !== "hidden_toggle") {
      probeTarget.scrollIntoView?.({ block: "center", inline: "center", behavior: "instant" });
      toggleRes = testToggle();
    }
    return toggleRes;
  }

  if (style.visibility === "hidden" || style.visibility === "collapse" || hasDisplayNone(el)) {
    return { status: "hidden" };
  }
  let rect = pickRect(el);
  if (!rect) return { status: "hidden" };
  const testLocal = () => {
    const center = rect ? clampedCenter(rect) : null;
    if (!center) return { status: rect ? "outside_viewport" : "hidden" };
    const topHit = pierceTopHit(center[0], center[1], el);
    const slotted = Boolean(el.assignedSlot && topHit && isIn(topHit, el.assignedSlot));
    if (!topHit || (!isIn(topHit, el) && !isLabelFor(topHit) && !slotted)) {
      return { status: "obscured", blocker: desc(topHit) };
    }
    return { status: "ok", needsCdpHitTest: inSubframe };
  };
  let res = testLocal();
  if (res.status !== "ok") {
    el.scrollIntoView?.({ block: "center", inline: "center", behavior: "instant" });
    rect = pickRect(el);
    res = testLocal();
  }
  return res;
}"""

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
  if (!this.isConnected) {
    throw new Error('Element is not attached to the DOM');
  }
  if (this.disabled || this.readOnly
      || this.matches?.(':disabled')
      || this.getAttribute?.('aria-disabled') === 'true') {
    throw new Error('Element is not editable');
  }
  if (typeof this.focus === 'function') this.focus();
  if (this.isContentEditable) {
    this.textContent = val;
  } else if (this instanceof HTMLInputElement || this instanceof HTMLTextAreaElement) {
    const proto = this instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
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
  if (!this.isConnected) {
    throw new Error('Element is not attached to the DOM');
  }
  if (!(this instanceof HTMLSelectElement)) {
    throw new TypeError('Target element is not a <select> element');
  }
  const wanted = new Set(values);
  let matched = false;
  for (const opt of Array.from(this.options || [])) {
    const hit = wanted.has(opt.value) || wanted.has(opt.label) || wanted.has(opt.text);
    if (this.multiple) {
      opt.selected = hit;
      if (hit) matched = true;
    } else if (hit && !matched) {
      opt.selected = true;
      matched = true;
    } else if (!this.multiple) {
      opt.selected = false;
    }
  }
  if (!matched) return false;
  this.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
  this.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
  return true;
}"""

_SCROLL_JS = """function(opts) {
  const { direction, pages } = opts;
  const hasTarget = this != null && this !== window && this !== globalThis;
  if (hasTarget && !this.isConnected) {
    throw new Error('Element is not attached to the DOM');
  }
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
  if (hasTarget && !hasScrollRange(sc) && !isScrollableStyle(sc)) {
    let cur = sc.parentElement || (sc.getRootNode?.()?.host ?? null);
    while (cur && !(hasScrollRange(cur) && isScrollableStyle(cur))) {
      cur = cur.parentElement || (cur.getRootNode?.()?.host ?? null);
    }
    sc = cur || docRoot || this;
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

_PROBE_STATUS_ERRORS: dict[str, str] = {
    "detached": "Element is not attached to the DOM",
    "inert": "Element {label!r} is inside an inert subtree and cannot receive pointer events",
    "disabled": "Element {label!r} is not enabled",
    "outside_viewport": "Element {label!r} is outside of the viewport",
}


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

    @property
    def is_targetable(self) -> bool:
        """Return whether this ref has either a CDP ``backend_dom_node_id`` or a CSS ``selector``."""
        return self.backend_dom_node_id is not None or self.selector is not None

    @property
    def has_cdp_target(self) -> bool:
        """Return whether this ref carries a CDP ``backend_dom_node_id`` for warm pointer/scroll dispatch."""
        return self.backend_dom_node_id is not None

    @property
    def needs_cdp_targeting(self) -> bool:
        """Return whether Playwright main-frame CSS locators cannot reliably address this target."""
        return self.backend_dom_node_id is not None and (
            self.in_shadow_dom or not self.is_main_frame or self.selector is None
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


async def _cdp_send(
    cdp: CDPSession,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    call = cdp.send(method, params) if params is not None else cdp.send(method)
    return await asyncio.wait_for(call, timeout=timeout_s)


async def _cdp_try(
    cdp: CDPSession,
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        return await _cdp_send(cdp, method, params)
    except Exception as exc:
        if is_session_detach_error(exc):
            raise
        return None


async def _call_cdp_function(
    cdp: CDPSession,
    object_id: str,
    function_declaration: str,
    *,
    arguments: list[dict[str, Any]] | None = None,
    return_by_value: bool = True,
    await_promise: bool = False,
    user_gesture: bool = False,
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> Any:  # noqa: ANN401 - JS return value
    payload: dict[str, Any] = {
        "objectId": object_id,
        "functionDeclaration": function_declaration,
        "returnByValue": return_by_value,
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


async def _scroll_frame_chain_into_view(
    frame: Frame,
    *,
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> None:
    """Scroll ``frame`` and any ancestor iframes into view from outermost to innermost."""
    for ancestor in reversed(_oopif_frame_chain(frame)):
        with suppress(Exception):
            fe = await asyncio.wait_for(ancestor.frame_element(), timeout=timeout_s)
            try:
                await scroll_into_view_safe(fe, timeout_s=timeout_s)
            finally:
                with suppress(Exception):
                    await fe.dispose()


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
                    return float(box.get("x", 0.0)), float(box.get("y", 0.0))
            finally:
                with suppress(Exception):
                    await fe.dispose()
    return total_x, total_y


@asynccontextmanager
async def _open_target_cdp(page: Page, target: ResolvedRef) -> AsyncIterator[tuple[CDPSession, Frame | None]]:
    new_cdp_session = getattr(getattr(page, "context", None), "new_cdp_session", None)
    if new_cdp_session is None or not callable(new_cdp_session):
        msg = f"CDP targeting unavailable for ref {target.ref!r}"
        raise RuntimeError(msg)
    frame: Frame | None = None
    if target.is_oopif and (frame := _find_live_oopif_frame(page, target)) is None:
        msg = f"Target iframe for ref {target.ref!r} is no longer attached"
        raise RuntimeError(msg)
    cdp: CDPSession = await asyncio.wait_for(
        new_cdp_session(frame if frame is not None else page),
        timeout=CDP_ACTION_TIMEOUT_SECONDS,
    )
    try:
        yield cdp, frame
    finally:
        await detach_cdp_session(cdp, timeout_s=CDP_DETACH_TIMEOUT_SECONDS)


async def _run_with_target_cdp[T](
    page: Page,
    target: ResolvedRef,
    warm_cdp: WarmCDPSession | None,
    operation: Callable[[CDPSession, Frame | None], Awaitable[T]],
    *,
    retry_on_detach: bool = True,
) -> T:
    if target.is_oopif or warm_cdp is None:
        async with _open_target_cdp(page, target) as (cdp, oopif_frame):
            return await operation(cdp, oopif_frame)
    return await warm_cdp.run(
        lambda cdp: operation(cdp, None),
        timeout_s=CDP_ACTION_TIMEOUT_SECONDS,
        retry_on_detach=retry_on_detach,
    )


def _quad_bounds(quad: Sequence[Any]) -> tuple[float, float, float, float] | None:
    if len(quad) < 8:
        return None
    xs = [float(quad[i]) for i in range(0, 8, 2)]
    ys = [float(quad[i]) for i in range(1, 8, 2)]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    return (min_x, min_y, max_x, max_y) if max_x > min_x and max_y > min_y else None


async def _get_layout_metrics(cdp: CDPSession) -> tuple[float, float, float, float] | None:
    metrics = await _cdp_try(cdp, "Page.getLayoutMetrics")
    if metrics is None:
        return None
    vp = metrics.get("cssVisualViewport") or metrics.get("visualViewport") or metrics.get("cssLayoutViewport")
    if not isinstance(vp, dict):
        return None
    width, height = float(vp.get("clientWidth") or 0.0), float(vp.get("clientHeight") or 0.0)
    return (
        (float(vp.get("pageX") or 0.0), float(vp.get("pageY") or 0.0), width, height)
        if width > 0 and height > 0
        else None
    )


async def _fetch_cdp_quads(cdp: CDPSession, backend_node_id: int) -> list[tuple[float, float, float, float]]:
    raw = await _cdp_try(cdp, "DOM.getContentQuads", {"backendNodeId": backend_node_id})
    quads = [
        bounds
        for quad in (raw.get("quads") if raw else None) or ()
        if isinstance(quad, list) and (bounds := _quad_bounds(quad)) is not None
    ]
    if quads:
        return quads
    box = await _cdp_send(cdp, "DOM.getBoxModel", {"backendNodeId": backend_node_id})
    model = box.get("model") or {}
    for key in ("content", "padding", "border"):
        quad = model.get(key)
        if isinstance(quad, list) and (bounds := _quad_bounds(quad)) is not None:
            return [bounds]
    msg = "Target element has no visible box model"
    raise RuntimeError(msg)


async def _get_cdp_element_box(
    cdp: CDPSession,
    backend_node_id: int,
    *,
    viewport_size: tuple[float, float] | None = None,
    clip_box: tuple[float, float, float, float] | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
    require_in_viewport: bool = False,
) -> tuple[float, float, float, float, float, float]:
    """Return ``(cx, cy, min_x, min_y, width, height)`` in main-viewport coords via CDP quads/box model."""
    quads = await _fetch_cdp_quads(cdp, backend_node_id)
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


async def _get_frame_owner_box(
    cdp: CDPSession,
    frame_id: str,
) -> tuple[int | None, tuple[float, float, float, float] | None]:
    owner = await _cdp_try(cdp, "DOM.getFrameOwner", {"frameId": frame_id})
    owner_bid = owner.get("backendNodeId") if owner else None
    if not isinstance(owner_bid, int):
        return None, None
    box = await _cdp_try(cdp, "DOM.getBoxModel", {"backendNodeId": owner_bid})
    quad = (box.get("model") or {}).get("content") if box else None
    return owner_bid, (_quad_bounds(quad) if isinstance(quad, list) else None)


async def _describe_backend_node(cdp: CDPSession, backend_node_id: int | None) -> str:
    desc = (
        await _cdp_try(cdp, "DOM.describeNode", {"backendNodeId": backend_node_id})
        if isinstance(backend_node_id, int)
        else None
    )
    node = (desc.get("node") or {}) if desc else {}
    if not node:
        return "another element"
    tag = str(node.get("localName") or node.get("nodeName") or "node").lower()
    raw_attrs = node.get("attributes")
    attrs: list[Any] = raw_attrs if isinstance(raw_attrs, list) else []
    node_id = next((f"#{attrs[i + 1]}" for i in range(0, len(attrs) - 1, 2) if attrs[i] == "id" and attrs[i + 1]), "")
    return f"<{tag}{node_id}>"


async def _verify_cdp_hit_test(
    cdp: CDPSession,
    target: ResolvedRef,
    *,
    doc_x: int,
    doc_y: int,
    owner_bid: int | None,
    backend_node_id: int | None = None,
    obj_id: str | None = None,
    allow_same_frame: bool = False,
) -> None:
    """Verify page-coordinate hit testing via ``DOM.getNodeForLocation`` so parent overlays block iframe clicks."""
    loc = await _cdp_try(cdp, "DOM.getNodeForLocation", {"x": doc_x, "y": doc_y, "includeUserAgentShadowDOM": True})
    if loc is None:
        _raise_cdp_probe_error(target, {"status": "obscured", "blocker": "unknown element"})
    hit_bid, hit_frame_id = loc.get("backendNodeId"), loc.get("frameId")
    if (backend_node_id is not None and hit_bid == backend_node_id) or (owner_bid is not None and hit_bid == owner_bid):
        return
    if allow_same_frame and target.frame_id is not None and hit_frame_id == target.frame_id:
        return
    if obj_id is not None and isinstance(hit_bid, int) and (target.frame_id is None or hit_frame_id == target.frame_id):
        try:
            async with _resolved_object_id(cdp, hit_bid) as hit_obj_id:
                if await _call_cdp_function(cdp, obj_id, _IS_HIT_TARGET_JS, arguments=[{"objectId": hit_obj_id}]):
                    return
        except Exception as exc:
            if is_session_detach_error(exc):
                raise
    blocker = await _describe_backend_node(cdp, hit_bid if isinstance(hit_bid, int) else None)
    _raise_cdp_probe_error(target, {"status": "obscured", "blocker": blocker})


async def _verify_hidden_toggle_frame_hit(
    cdp: CDPSession,
    target: ResolvedRef,
    *,
    local_x: float,
    local_y: float,
) -> None:
    if not target.frame_id:
        return
    owner_bid, owner_box = await _get_frame_owner_box(cdp, target.frame_id)
    if owner_bid is None or owner_box is None:
        return
    metrics = await _get_layout_metrics(cdp)
    vp_x, vp_y = owner_box[0] + local_x, owner_box[1] + local_y
    if metrics is not None and (vp_x < 0.0 or vp_y < 0.0 or vp_x >= metrics[2] or vp_y >= metrics[3]):
        with suppress(Exception):
            await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": owner_bid})
        owner_bid, owner_box = await _get_frame_owner_box(cdp, target.frame_id)
        metrics = await _get_layout_metrics(cdp)
        if owner_box is None:
            _raise_cdp_probe_error(target, {"status": "outside_viewport"})
        vp_x, vp_y = owner_box[0] + local_x, owner_box[1] + local_y
        if metrics is not None and (vp_x < 0.0 or vp_y < 0.0 or vp_x >= metrics[2] or vp_y >= metrics[3]):
            _raise_cdp_probe_error(target, {"status": "outside_viewport"})
    page_x, page_y = (metrics[0], metrics[1]) if metrics is not None else (0.0, 0.0)
    await _verify_cdp_hit_test(
        cdp,
        target,
        doc_x=round(vp_x + page_x),
        doc_y=round(vp_y + page_y),
        owner_bid=owner_bid,
        allow_same_frame=True,
    )


async def _scroll_and_box(
    page: Page,
    cdp: CDPSession,
    backend_node_id: int,
    oopif_frame: Frame | None,
) -> tuple[float, float, float, float, float, float]:
    if oopif_frame is not None:
        await _scroll_frame_chain_into_view(oopif_frame)
    with suppress(Exception):
        await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_node_id})
    if oopif_frame is not None:
        await _sync_oopif_paint(page)
        ox, oy = await _oopif_offset(oopif_frame)
    else:
        ox, oy = 0.0, 0.0
    return await _get_cdp_element_box(cdp, backend_node_id, offset=(ox, oy))


async def _cdp_scroll_and_box(
    page: Page,
    target: ResolvedRef,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> tuple[float, float, float, float, float, float]:
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id
    return await _run_with_target_cdp(
        page,
        target,
        warm_cdp,
        lambda cdp, oopif_frame: _scroll_and_box(page, cdp, backend_node_id, oopif_frame),
        retry_on_detach=True,
    )


async def _resolve_object_id(cdp: CDPSession, backend_node_id: int) -> str:
    resolved = await _cdp_send(cdp, "DOM.resolveNode", {"backendNodeId": backend_node_id})
    obj_id = (resolved.get("object") or {}).get("objectId")
    if not obj_id or not isinstance(obj_id, str):
        msg = f"Could not resolve DOM node {backend_node_id}"
        raise RuntimeError(msg)
    return obj_id


@asynccontextmanager
async def _resolved_object_id(cdp: CDPSession, backend_node_id: int) -> AsyncIterator[str]:
    obj_id = await _resolve_object_id(cdp, backend_node_id)
    try:
        yield obj_id
    finally:
        await release_remote_object(cdp, obj_id)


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
            if oopif_frame is not None:
                await _scroll_frame_chain_into_view(oopif_frame)
            with suppress(Exception):
                await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_node_id})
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


def _raise_cdp_probe_error(target: ResolvedRef, probe: Mapping[str, Any]) -> NoReturn:
    label = target.display_target or target.ref or "target"
    status = str(probe.get("status") or "hidden")
    if status == "obscured":
        blocker = probe.get("blocker") or "another element"
        msg = f"Element {label!r} is obscured by {blocker}, which intercepts pointer events"
        raise RuntimeError(msg)
    template = _PROBE_STATUS_ERRORS.get(status, "Element {label!r} is not visible")
    raise RuntimeError(template.format(label=label))


async def _resolve_cdp_click_point(
    cdp: CDPSession,
    target: ResolvedRef,
    backend_node_id: int,
    obj_id: str,
    oopif_frame: Frame | None,
    *,
    needs_cdp_hit_test: bool,
) -> tuple[float, float]:
    metrics = await _get_layout_metrics(cdp)
    page_x, page_y = (metrics[0], metrics[1]) if metrics is not None else (0.0, 0.0)
    viewport_size = (metrics[2], metrics[3]) if metrics is not None else None
    owner_bid: int | None = None
    clip_box: tuple[float, float, float, float] | None = None
    if needs_cdp_hit_test and oopif_frame is None and target.frame_id:
        owner_bid, clip_box = await _get_frame_owner_box(cdp, target.frame_id)
    ox, oy = await _oopif_offset(oopif_frame) if oopif_frame is not None else (0.0, 0.0)
    try:
        cx, cy, _, _, _, _ = await _get_cdp_element_box(
            cdp,
            backend_node_id,
            viewport_size=viewport_size,
            clip_box=clip_box,
            offset=(ox, oy),
            require_in_viewport=True,
        )
    except _OutsideViewportError:
        _raise_cdp_probe_error(target, {"status": "outside_viewport"})
    if needs_cdp_hit_test and oopif_frame is None:
        await _verify_cdp_hit_test(
            cdp,
            target,
            doc_x=round(cx + page_x),
            doc_y=round(cy + page_y),
            owner_bid=owner_bid,
            backend_node_id=backend_node_id,
            obj_id=obj_id,
        )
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

    async def _probe(cdp: CDPSession, oopif_frame: Frame | None) -> tuple[float, float] | None:
        if oopif_frame is not None:
            await _scroll_frame_chain_into_view(oopif_frame)
        with suppress(Exception):
            await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_node_id})
        if oopif_frame is not None:
            await _sync_oopif_paint(page)
        async with _resolved_object_id(cdp, backend_node_id) as obj_id:
            probe = await _call_cdp_function(
                cdp,
                obj_id,
                _CDP_CLICK_PROBE_JS,
                arguments=[{"value": {"isPlainLeft": is_plain_left}}],
            )
            if not isinstance(probe, dict):
                msg = f"Could not inspect target {target.display_target or repr(target.ref)}"
                raise RuntimeError(msg)  # noqa: TRY004
            status, needs_cdp_hit_test = probe.get("status"), bool(probe.get("needsCdpHitTest"))
            if status == "hidden_toggle":
                if needs_cdp_hit_test and oopif_frame is None:
                    await _verify_hidden_toggle_frame_hit(
                        cdp,
                        target,
                        local_x=float(probe["localX"]),
                        local_y=float(probe["localY"]),
                    )
                return None
            if status != "ok":
                _raise_cdp_probe_error(target, probe)
            return await _resolve_cdp_click_point(
                cdp,
                target,
                backend_node_id,
                obj_id,
                oopif_frame,
                needs_cdp_hit_test=needs_cdp_hit_test,
            )

    coords = await _run_with_target_cdp(page, target, warm_cdp, _probe, retry_on_detach=True)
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


async def _cdp_hover(page: Page, target: ResolvedRef, *, warm_cdp: WarmCDPSession | None = None) -> None:
    cx, cy, _, _, _, _ = await _cdp_scroll_and_box(page, target, warm_cdp=warm_cdp)
    await page.mouse.move(cx, cy)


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


async def _cdp_type(
    page: Page,
    target: ResolvedRef,
    text: str,
    *,
    slowly: bool,
    submit: bool,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id
    if slowly:

        async def _focus_node(cdp: CDPSession, oopif_frame: Frame | None) -> None:
            if oopif_frame is not None:
                await _scroll_frame_chain_into_view(oopif_frame)
            with suppress(Exception):
                await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_node_id})
            if await _cdp_try(cdp, "DOM.focus", {"backendNodeId": backend_node_id}) is None:
                async with _resolved_object_id(cdp, backend_node_id) as obj_id:
                    await _call_cdp_function(
                        cdp,
                        obj_id,
                        "function() { if (!this.isConnected) throw new Error('Element is not attached to the DOM'); this.focus(); }",
                        user_gesture=True,
                    )

        await _run_with_target_cdp(page, target, warm_cdp, _focus_node, retry_on_detach=True)
        await page.keyboard.type(text, delay=75)
    else:
        await _cdp_fill(page, target, text, warm_cdp=warm_cdp)
    if submit:
        await page.keyboard.press("Enter")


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


async def _cdp_drag(
    page: Page,
    start: ResolvedRef,
    end: ResolvedRef,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    sx, sy = await _target_center(page, start, warm_cdp=warm_cdp)
    ex, ey = await _target_center(page, end, warm_cdp=warm_cdp)
    pressed = False
    try:
        await page.mouse.move(sx, sy)
        await page.mouse.down()
        pressed = True
        await page.mouse.move(ex, ey, steps=5)
        await page.mouse.up()
        pressed = False
    finally:
        if pressed:
            with suppress(Exception):
                await page.mouse.up()


async def _cdp_select(
    page: Page,
    target: ResolvedRef,
    values: list[str],
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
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
    return await page.screenshot(
        type=image_type,
        clip={"x": max(0.0, x), "y": max(0.0, y), "width": max(1.0, width), "height": max(1.0, height)},
    )


async def cdp_set_input_files(
    page: Page,
    target: ResolvedRef,
    staged_paths: list[str],
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Attach files to a CDP-addressed ``<input type=file>`` element without auto-retrying side effects."""
    assert target.backend_dom_node_id is not None
    backend_node_id = target.backend_dom_node_id
    await _run_with_target_cdp(
        page,
        target,
        warm_cdp,
        lambda cdp, _: _cdp_send(
            cdp,
            "DOM.setFileInputFiles",
            {"files": staged_paths, "backendNodeId": backend_node_id},
        ),
        retry_on_detach=False,
    )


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
    if target.needs_cdp_targeting:
        await _cdp_type(page, target, text, slowly=slowly, submit=submit, warm_cdp=warm_cdp)
        return
    locator = page.locator(_require_selector(target)).first
    if slowly:
        await locator.type(text, delay=75)
    else:
        await locator.fill(text)
    if submit:
        await locator.press("Enter")


async def dispatch_hover(
    page: Page,
    target: ResolvedRef,
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Hover over a resolved target using warm CDP targeting when available or Playwright locators."""
    if target.has_cdp_target:
        await _cdp_hover(page, target, warm_cdp=warm_cdp)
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
    if start.has_cdp_target or end.has_cdp_target:
        await _cdp_drag(page, start, end, warm_cdp=warm_cdp)
        return
    await resilient_drag(page, _require_selector(start), _require_selector(end))


async def dispatch_select(
    page: Page,
    target: ResolvedRef,
    values: list[str],
    *,
    warm_cdp: WarmCDPSession | None = None,
) -> None:
    """Select options on a resolved target using Playwright select_option or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_select(page, target, values, warm_cdp=warm_cdp)
        return
    await page.select_option(_require_selector(target), values)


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
    await page.locator(_require_selector(target)).first.fill(value)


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
        raw = await page.evaluate(f"(opts) => ({_SCROLL_JS}).call(null, opts)", scroll_opts)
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
        raw = await locator.evaluate(f"(el, opts) => ({_SCROLL_JS}).call(el, opts)", scroll_opts)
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
