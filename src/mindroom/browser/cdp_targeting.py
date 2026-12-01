"""CDP ``backendDOMNodeId`` element targeting for Shadow DOM and cross-origin iframes."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    import weakref
    from collections.abc import AsyncIterator, Mapping, Sequence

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
  if (document.hidden) { resolve(); return; }
  const timer = setTimeout(resolve, 60);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    clearTimeout(timer);
    resolve();
  }));
})"""

_SCROLL_IF_HIDDEN_JS = """el => {
  const doc = el.ownerDocument || document;
  if (!doc.hidden) return false;
  if (typeof el.scrollIntoView === 'function') {
    el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
  }
  return true;
}"""

_FILL_ELEMENT_JS = """function(val) {
  if (!this.isConnected) {
    throw new Error('Element is not attached to the DOM');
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
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> Any:  # noqa: ANN401 - JS return value
    payload: dict[str, Any] = {
        "objectId": object_id,
        "functionDeclaration": function_declaration,
        "returnByValue": return_by_value,
        "awaitPromise": await_promise,
    }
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


async def _scroll_into_view_safe(
    target_obj: Any,  # noqa: ANN401 - Playwright Locator or ElementHandle
    *,
    timeout_s: float = CDP_ACTION_TIMEOUT_SECONDS,
) -> None:
    if callable(getattr(target_obj, "evaluate", None)):
        with suppress(Exception):
            if await asyncio.wait_for(target_obj.evaluate(_SCROLL_IF_HIDDEN_JS), timeout=timeout_s) is True:
                return
    await asyncio.wait_for(target_obj.scroll_into_view_if_needed(), timeout=timeout_s)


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
                await _scroll_into_view_safe(fe, timeout_s=timeout_s)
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
    if target.is_oopif:
        frame = _find_live_oopif_frame(page, target)
        if frame is None:
            msg = f"Target iframe for ref {target.ref!r} is no longer attached"
            raise RuntimeError(msg)
        cdp: CDPSession = await asyncio.wait_for(new_cdp_session(frame), timeout=CDP_ACTION_TIMEOUT_SECONDS)
        try:
            yield cdp, frame
        finally:
            with suppress(Exception):
                await asyncio.wait_for(cdp.detach(), timeout=_CDP_DETACH_TIMEOUT_SECONDS)
        return

    cdp = await asyncio.wait_for(new_cdp_session(page), timeout=CDP_ACTION_TIMEOUT_SECONDS)
    try:
        yield cdp, None
    finally:
        with suppress(Exception):
            await asyncio.wait_for(cdp.detach(), timeout=_CDP_DETACH_TIMEOUT_SECONDS)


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


async def _resolve_object_id(cdp: CDPSession, backend_node_id: int) -> str:
    resolved = await _cdp_send(cdp, "DOM.resolveNode", {"backendNodeId": backend_node_id})
    obj_id = (resolved.get("object") or {}).get("objectId")
    if not obj_id or not isinstance(obj_id, str):
        msg = f"Could not resolve DOM node {backend_node_id}"
        raise RuntimeError(msg)
    return obj_id


async def _cdp_click(
    page: Page,
    target: ResolvedRef,
    *,
    click_count: int = 1,
    button: Literal["left", "middle", "right"] = "left",
    modifiers: Sequence[str] = (),
) -> None:
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, oopif_frame):
        try:
            cx, cy, _, _, _, _ = await _scroll_and_box(page, cdp, target.backend_dom_node_id, oopif_frame)
        except Exception:
            obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
            await _call_cdp_function(
                cdp,
                obj_id,
                "function() { if (!this.isConnected) throw new Error('Element is not attached to the DOM'); this.click(); }",
            )
            return
    held: list[str] = []
    try:
        for mod in modifiers:
            await page.keyboard.down(mod)
            held.append(mod)
        await page.mouse.click(cx, cy, button=button, click_count=click_count)
    finally:
        for mod in reversed(held):
            with suppress(Exception):
                await page.keyboard.up(mod)


async def _cdp_hover(page: Page, target: ResolvedRef) -> None:
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, oopif_frame):
        cx, cy, _, _, _, _ = await _scroll_and_box(page, cdp, target.backend_dom_node_id, oopif_frame)
    await page.mouse.move(cx, cy)


async def _cdp_fill(page: Page, target: ResolvedRef, value: str) -> None:
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, oopif_frame):
        if oopif_frame is not None:
            await _scroll_frame_chain_into_view(oopif_frame)
        with suppress(Exception):
            await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": target.backend_dom_node_id})
        obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
        await _call_cdp_function(cdp, obj_id, _FILL_ELEMENT_JS, arguments=[{"value": value}])


async def _cdp_type(page: Page, target: ResolvedRef, text: str, *, slowly: bool, submit: bool) -> None:
    assert target.backend_dom_node_id is not None
    if slowly:
        async with _open_target_cdp(page, target) as (cdp, oopif_frame):
            if oopif_frame is not None:
                await _scroll_frame_chain_into_view(oopif_frame)
            with suppress(Exception):
                await _cdp_send(cdp, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": target.backend_dom_node_id})
            try:
                await _cdp_send(cdp, "DOM.focus", {"backendNodeId": target.backend_dom_node_id})
            except Exception:
                obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
                await _call_cdp_function(
                    cdp,
                    obj_id,
                    "function() { if (!this.isConnected) throw new Error('Element is not attached to the DOM'); this.focus(); }",
                )
        await page.keyboard.type(text, delay=75)
    else:
        await _cdp_fill(page, target, text)
    if submit:
        await page.keyboard.press("Enter")


async def _target_center(page: Page, target: ResolvedRef) -> tuple[float, float]:
    if target.needs_cdp_targeting and target.backend_dom_node_id is not None:
        async with _open_target_cdp(page, target) as (cdp, oopif_frame):
            cx, cy, _, _, _, _ = await _scroll_and_box(page, cdp, target.backend_dom_node_id, oopif_frame)
            return cx, cy
    selector = _require_selector(target)
    locator = page.locator(selector).first
    with suppress(Exception):
        await _scroll_into_view_safe(locator)
    box = await locator.bounding_box()
    if box is None:
        msg = f"Target element {selector!r} has no bounding box"
        raise RuntimeError(msg)
    return float(box["x"]) + float(box["width"]) / 2.0, float(box["y"]) + float(box["height"]) / 2.0


async def _cdp_drag(page: Page, start: ResolvedRef, end: ResolvedRef) -> None:
    sx, sy = await _target_center(page, start)
    ex, ey = await _target_center(page, end)
    await page.mouse.move(sx, sy)
    await page.mouse.down()
    await page.mouse.move(ex, ey, steps=5)
    await page.mouse.up()


async def _cdp_select(page: Page, target: ResolvedRef, values: list[str]) -> None:
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, _):
        obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
        matched = await _call_cdp_function(cdp, obj_id, _SELECT_OPTIONS_JS, arguments=[{"value": values}])
    if not matched:
        msg = f"No matching <option> found for values {values!r}"
        raise ValueError(msg)


async def cdp_evaluate(page: Page, target: ResolvedRef, fn: str) -> Any:  # noqa: ANN401 - JS value
    """Evaluate ``fn`` against a CDP-addressed element."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, _):
        obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
        return await _call_cdp_function(
            cdp,
            obj_id,
            f"function() {{ const __fn = ({fn}); return typeof __fn === 'function' ? __fn(this) : __fn; }}",
            await_promise=True,
        )


async def cdp_screenshot(
    page: Page,
    target: ResolvedRef,
    *,
    image_type: Literal["png", "jpeg"] = "png",
) -> bytes:
    """Capture an element screenshot via viewport clipping for a CDP-addressed target."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, oopif_frame):
        _, _, x, y, width, height = await _scroll_and_box(page, cdp, target.backend_dom_node_id, oopif_frame)
    return await page.screenshot(
        type=image_type,
        clip={"x": max(0.0, x), "y": max(0.0, y), "width": max(1.0, width), "height": max(1.0, height)},
    )


async def cdp_set_input_files(page: Page, target: ResolvedRef, staged_paths: list[str]) -> None:
    """Attach files to a CDP-addressed ``<input type=file>`` element."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, _):
        await _cdp_send(
            cdp,
            "DOM.setFileInputFiles",
            {"files": staged_paths, "backendNodeId": target.backend_dom_node_id},
        )


async def dispatch_click(page: Page, target: ResolvedRef, request: Mapping[str, Any]) -> None:
    """Click a resolved target using Playwright CSS locators or CDP targeting when needed."""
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
    if target.needs_cdp_targeting:
        await _cdp_click(
            page,
            target,
            click_count=int(click_kwargs.get("click_count", 1)),
            button=button or "left",
            modifiers=modifiers,
        )
        return
    await page.locator(_require_selector(target)).first.click(**click_kwargs)


async def dispatch_type(page: Page, target: ResolvedRef, *, text: str, slowly: bool, submit: bool) -> None:
    """Type or fill into a resolved target using Playwright locators or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_type(page, target, text, slowly=slowly, submit=submit)
        return
    locator = page.locator(_require_selector(target)).first
    if slowly:
        await locator.type(text, delay=75)
    else:
        await locator.fill(text)
    if submit:
        await locator.press("Enter")


async def dispatch_hover(page: Page, target: ResolvedRef) -> None:
    """Hover over a resolved target using Playwright locators or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_hover(page, target)
        return
    await page.locator(_require_selector(target)).first.hover()


async def dispatch_drag(page: Page, start: ResolvedRef, end: ResolvedRef) -> None:
    """Drag between two resolved targets using Playwright drag_and_drop or CDP coordinates."""
    if start.needs_cdp_targeting or end.needs_cdp_targeting:
        await _cdp_drag(page, start, end)
        return
    await page.drag_and_drop(_require_selector(start), _require_selector(end))


async def dispatch_select(page: Page, target: ResolvedRef, values: list[str]) -> None:
    """Select options on a resolved target using Playwright select_option or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_select(page, target, values)
        return
    await page.select_option(_require_selector(target), values)


async def dispatch_fill(page: Page, target: ResolvedRef, value: str) -> None:
    """Fill a single form field using Playwright locators or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_fill(page, target, value)
        return
    await page.locator(_require_selector(target)).first.fill(value)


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
    "dispatch_select",
    "dispatch_type",
]
