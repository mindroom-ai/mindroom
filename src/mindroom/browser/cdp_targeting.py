"""CDP ``backendDOMNodeId`` element targeting for warm sessions, Shadow DOM, and iframes."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom.browser.cdp_session import (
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
_CDP_DETACH_TIMEOUT_SECONDS = 2.0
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
  const isAssociatedLabel = (hit) => walkUp(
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
  const isOffscreen = (r) => r.bottom <= 0 || r.top >= win.innerHeight || r.right <= 0 || r.left >= win.innerWidth;
  const clampedCenter = (r) => {
    const l = Math.max(0, r.left), ri = Math.min(win.innerWidth, r.right);
    const t = Math.max(0, r.top), b = Math.min(win.innerHeight, r.bottom);
    return ri > l && b > t ? [(l + ri) / 2, (t + b) / 2] : null;
  };
  const scrollInstant = (node) => {
    for (let curWin = win; curWin && curWin.frameElement; ) {
      const fe = curWin.frameElement;
      fe.scrollIntoView?.({ block: "center", inline: "center", behavior: "instant" });
      curWin = fe.ownerDocument?.defaultView || null;
    }
    node.scrollIntoView?.({ block: "center", inline: "center", behavior: "instant" });
  };
  const desc = (n) => (n ? `<${(n.tagName || "").toLowerCase() || "node"}${n.id ? "#" + n.id : ""}>` : "unknown element");
  const pierceTopHit = (cx, cy, targetNode, startDoc = doc) => {
    const closedRoots = new Map();
    for (let r = targetNode.getRootNode?.(); r && r !== startDoc && r.host; r = r.host.getRootNode?.()) {
      closedRoots.set(r.host, r);
    }
    let root = startDoc, top = null;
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
  const toMainViewportCoords = (localX, localY) => {
    let px = localX, py = localY, curWin = win;
    while (curWin && curWin.frameElement) {
      const fe = curWin.frameElement;
      const pdoc = fe.ownerDocument, pwin = pdoc?.defaultView;
      if (!pdoc || !pwin) break;
      const fr = fe.getBoundingClientRect(), fcs = pwin.getComputedStyle(fe);
      px += fr.left + fe.clientLeft + (parseFloat(fcs.paddingLeft) || 0);
      py += fr.top + fe.clientTop + (parseFloat(fcs.paddingTop) || 0);
      if (px < 0 || py < 0 || px >= pwin.innerWidth || py >= pwin.innerHeight) {
        return { status: "outside_viewport" };
      }
      const pTop = pierceTopHit(px, py, fe, pdoc);
      if (pTop && !isIn(pTop, fe)) return { status: "obscured", blocker: desc(pTop) };
      curWin = pwin;
    }
    return { status: "ok", cx: px, cy: py };
  };

  const isPlainLeft = Boolean(opts && opts.isPlainLeft);
  const tag = (el.tagName || "").toLowerCase();
  const inputType = (el.getAttribute?.("type") || "").toLowerCase();
  const isToggle = tag === "input" && (inputType === "checkbox" || inputType === "radio");
  const style = win.getComputedStyle(el);
  const rawRect = el.getBoundingClientRect();
  const isHiddenToggle = isToggle && (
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
    let probeTarget = null, probeIsLabel = false;
    if (label && isVis(label) && pickRect(label)) { probeTarget = label; probeIsLabel = true; }
    else if (pickRect(el)) { probeTarget = el; }
    else if (el.parentElement && isVis(el.parentElement) && pickRect(el.parentElement)) { probeTarget = el.parentElement; }
    if (!probeTarget) return { status: "hidden" };
    let tRect = pickRect(probeTarget);
    if (tRect && isOffscreen(tRect)) { scrollInstant(probeTarget); tRect = pickRect(probeTarget); }
    const tCenter = tRect ? clampedCenter(tRect) : null;
    if (!tCenter) return { status: "outside_viewport" };
    const topHit = pierceTopHit(tCenter[0], tCenter[1], probeTarget);
    const unobstructed = Boolean(topHit && (
      isIn(topHit, el)
      || (probeIsLabel && isIn(topHit, label))
      || (!probeIsLabel && isIn(el, topHit))
    ));
    if (!unobstructed) return { status: "obscured", blocker: desc(topHit) };
    const outer = toMainViewportCoords(tCenter[0], tCenter[1]);
    return outer.status === "ok" ? { status: "js_click" } : outer;
  }

  if (style.visibility === "hidden" || style.visibility === "collapse" || hasDisplayNone(el)) {
    return { status: "hidden" };
  }
  let rect = pickRect(el), scrolled = false;
  const scrollTarget = () => {
    if (scrolled) return false;
    scrolled = true;
    scrollInstant(el);
    rect = pickRect(el);
    return Boolean(rect);
  };
  if (!rect) {
    scrollTarget();
    if (!rect) return isPlainLeft ? { status: "js_click" } : { status: "hidden" };
  }
  if (isOffscreen(rect) && !scrollTarget()) {
    return isPlainLeft ? { status: "js_click" } : { status: "hidden" };
  }
  const hitTest = () => {
    const center = rect ? clampedCenter(rect) : null;
    if (!center) return { status: rect ? "outside_viewport" : "hidden" };
    const [cx, cy] = center;
    const topHit = pierceTopHit(cx, cy, el);
    const slottedHit = Boolean(el.assignedSlot && topHit && isIn(topHit, el.assignedSlot));
    if (!topHit || (!isIn(topHit, el) && !isAssociatedLabel(topHit) && !slottedHit)) {
      return { status: "obscured", blocker: desc(topHit) };
    }
    return toMainViewportCoords(cx, cy);
  };
  let res = hitTest();
  if (res.status !== "ok" && !scrolled && scrollTarget()) res = hitTest();
  return res;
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


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    """Target descriptor for a snapshot ref or raw CSS selector."""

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
        """Return whether this ref carries a CDP ``backend_dom_node_id``."""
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
        description = (details.get("exception") or {}).get("description") or details.get("text") or "CDP JS call failed"
        raise RuntimeError(str(description))
    return (response.get("result") or {}).get("value")


def _find_live_oopif_frame(page: Page, target: ResolvedRef) -> Frame | None:
    if target.oopif_frame is not None:
        live = target.oopif_frame()
        if live is not None and not live.is_detached():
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


@asynccontextmanager
async def _open_target_cdp(page: Page, target: ResolvedRef) -> AsyncIterator[tuple[CDPSession, Frame | None]]:
    context = getattr(page, "context", None)
    new_cdp_session = getattr(context, "new_cdp_session", None)
    if new_cdp_session is None or not callable(new_cdp_session):
        msg = f"CDP targeting unavailable for ref {target.ref!r}"
        raise RuntimeError(msg)
    frame: Frame | None = None
    if target.is_oopif:
        frame = _find_live_oopif_frame(page, target)
        if frame is None:
            msg = f"Target iframe for ref {target.ref!r} is no longer attached"
            raise RuntimeError(msg)
    cdp: CDPSession = await asyncio.wait_for(
        new_cdp_session(frame if frame is not None else page),
        timeout=CDP_ACTION_TIMEOUT_SECONDS,
    )
    try:
        yield cdp, frame
    finally:
        await detach_cdp_session(cdp, timeout_s=_CDP_DETACH_TIMEOUT_SECONDS)


async def _run_with_target_cdp[T](
    page: Page,
    target: ResolvedRef,
    warm_cdp: WarmCDPSession | None,
    operation: Callable[[CDPSession, Frame | None], Awaitable[T]],
) -> T:
    if target.is_oopif or warm_cdp is None:
        async with _open_target_cdp(page, target) as (cdp, oopif_frame):
            return await operation(cdp, oopif_frame)
    for attempt in range(2):
        cdp, reused = await warm_cdp.acquire(timeout_s=CDP_ACTION_TIMEOUT_SECONDS)
        try:
            return await operation(cdp, None)
        except TimeoutError:
            await warm_cdp.invalidate(fast=True)
            raise
        except Exception as exc:
            if is_session_detach_error(exc):
                await warm_cdp.invalidate(fast=True)
                if reused and attempt == 0:
                    continue
            raise
    msg = f"Failed to acquire warm CDP session for ref {target.ref!r}"
    raise RuntimeError(msg)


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
    box = await _cdp_send(cdp, "DOM.getBoxModel", {"backendNodeId": backend_node_id})
    model = box.get("model") or {}
    quad = model.get("content") or model.get("border")
    if not isinstance(quad, list) or len(quad) < 8:
        msg = "Target element has no visible box model"
        raise RuntimeError(msg)
    xs = [float(quad[i]) + ox for i in range(0, 8, 2)]
    ys = [float(quad[i]) + oy for i in range(1, 8, 2)]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return (min_x + max_x) / 2.0, (min_y + max_y) / 2.0, min_x, min_y, max_x - min_x, max_y - min_y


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
    warm_cdp: WarmCDPSession | None = None,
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
            )

    return await _run_with_target_cdp(page, target, warm_cdp, _run)


def _raise_cdp_probe_error(target: ResolvedRef, probe: Mapping[str, Any]) -> None:
    label = target.display_target or target.ref or "target"
    status = str(probe.get("status") or "hidden")
    if status == "obscured":
        blocker = probe.get("blocker") or "another element"
        msg = f"Element {label!r} is obscured by {blocker}, which intercepts pointer events"
        raise RuntimeError(msg)
    template = _PROBE_STATUS_ERRORS.get(status, "Element {label!r} is not visible")
    raise RuntimeError(template.format(label=label))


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

    async def _probe_or_js_click(cdp: CDPSession, oopif_frame: Frame | None) -> tuple[float, float] | None:
        if oopif_frame is not None:
            await _scroll_frame_chain_into_view(oopif_frame)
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
            status = probe.get("status")
            if status == "js_click":
                await _call_cdp_function(cdp, obj_id, _JS_CLICK_FALLBACK_JS, user_gesture=True)
                return None
            if status != "ok":
                _raise_cdp_probe_error(target, probe)
            cx, cy = float(probe["cx"]), float(probe["cy"])
        if oopif_frame is not None:
            await _sync_oopif_paint(page)
            ox, oy = await _oopif_offset(oopif_frame)
            cx += ox
            cy += oy
        return cx, cy

    coords = await _run_with_target_cdp(page, target, warm_cdp, _probe_or_js_click)
    if coords is not None:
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
            try:
                await _cdp_send(cdp, "DOM.focus", {"backendNodeId": backend_node_id})
            except Exception as exc:
                if is_session_detach_error(exc):
                    raise
                async with _resolved_object_id(cdp, backend_node_id) as obj_id:
                    await _call_cdp_function(
                        cdp,
                        obj_id,
                        "function() { if (!this.isConnected) throw new Error('Element is not attached to the DOM'); this.focus(); }",
                        user_gesture=True,
                    )

        await _run_with_target_cdp(page, target, warm_cdp, _focus_node)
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
    """Evaluate ``fn`` against a CDP-addressed element."""
    return await _call_target_js(
        page,
        target,
        f"function() {{ const __fn = ({fn}); return typeof __fn === 'function' ? __fn(this) : __fn; }}",
        await_promise=True,
        warm_cdp=warm_cdp,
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
    """Attach files to a CDP-addressed ``<input type=file>`` element."""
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
