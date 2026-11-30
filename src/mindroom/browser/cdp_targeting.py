"""CDP ``backendDOMNodeId`` element targeting for Shadow DOM and cross-origin iframes."""

from __future__ import annotations

from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import weakref
    from collections.abc import AsyncIterator, Mapping, Sequence

    from playwright.async_api import CDPSession, Frame, Page

    from mindroom.browser.browser_snapshot_models import SnapshotElement

_FILL_ELEMENT_JS = """function(val) {
  this.focus();
  if (this.isContentEditable) {
    this.textContent = val;
  } else {
    const proto = this instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) setter.call(this, val);
    else this.value = val;
  }
  this.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
  this.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
}"""

_SELECT_OPTIONS_JS = """function(values) {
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
  this.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
  this.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
  return matched;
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
    def from_element(
        cls,
        element: SnapshotElement,
        *,
        oopif_frame: weakref.ref[Frame] | None = None,
    ) -> ResolvedRef:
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


async def _oopif_offset(frame: Frame) -> tuple[float, float]:
    ox, oy = 0.0, 0.0
    curr: Frame | None = frame
    while curr is not None and getattr(curr, "parent_frame", None) is not None:
        with suppress(Exception):
            fe = await curr.frame_element()
            box = await fe.bounding_box()
            if isinstance(box, dict):
                ox += float(box.get("x", 0.0))
                oy += float(box.get("y", 0.0))
        curr = curr.parent_frame
    return ox, oy


@asynccontextmanager
async def _open_target_cdp(page: Page, target: ResolvedRef) -> AsyncIterator[tuple[CDPSession, tuple[float, float]]]:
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
        cdp: CDPSession = await new_cdp_session(frame)
        try:
            yield cdp, await _oopif_offset(frame)
        finally:
            with suppress(Exception):
                await cdp.detach()
        return

    cdp = await new_cdp_session(page)
    try:
        yield cdp, (0.0, 0.0)
    finally:
        with suppress(Exception):
            await cdp.detach()


async def _scroll_and_box(
    cdp: CDPSession,
    backend_node_id: int,
    offset: tuple[float, float],
) -> tuple[float, float, float, float, float, float]:
    with suppress(Exception):
        await cdp.send("DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_node_id})
    box = await cdp.send("DOM.getBoxModel", {"backendNodeId": backend_node_id})
    model = box.get("model") or {}
    quad = model.get("content") or model.get("border")
    if not isinstance(quad, list) or len(quad) < 8:
        msg = "Target element has no visible box model"
        raise RuntimeError(msg)
    ox, oy = offset
    xs = [float(quad[i]) + ox for i in range(0, 8, 2)]
    ys = [float(quad[i]) + oy for i in range(1, 8, 2)]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return (min_x + max_x) / 2.0, (min_y + max_y) / 2.0, min_x, min_y, max_x - min_x, max_y - min_y


async def _resolve_object_id(cdp: CDPSession, backend_node_id: int) -> str:
    resolved = await cdp.send("DOM.resolveNode", {"backendNodeId": backend_node_id})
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
    """Click a CDP-addressed element via viewport coordinates, falling back to ``DOM.resolveNode``."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, offset):
        try:
            cx, cy, _, _, _, _ = await _scroll_and_box(cdp, target.backend_dom_node_id, offset)
        except Exception:
            obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
            await cdp.send(
                "Runtime.callFunctionOn",
                {"objectId": obj_id, "functionDeclaration": "function() { this.click(); }"},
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
    """Hover over a CDP-addressed element using its viewport center."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, offset):
        cx, cy, _, _, _, _ = await _scroll_and_box(cdp, target.backend_dom_node_id, offset)
    await page.mouse.move(cx, cy)


async def _cdp_fill(page: Page, target: ResolvedRef, value: str) -> None:
    """Focus and fill a CDP-addressed input/textarea/contenteditable element."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, _):
        with suppress(Exception):
            await cdp.send("DOM.scrollIntoViewIfNeeded", {"backendNodeId": target.backend_dom_node_id})
        obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
        await cdp.send(
            "Runtime.callFunctionOn",
            {
                "objectId": obj_id,
                "functionDeclaration": _FILL_ELEMENT_JS,
                "arguments": [{"value": value}],
            },
        )


async def _cdp_type(page: Page, target: ResolvedRef, text: str, *, slowly: bool, submit: bool) -> None:
    """Type or fill into a CDP-addressed element, optionally submitting with Enter."""
    assert target.backend_dom_node_id is not None
    if slowly:
        async with _open_target_cdp(page, target) as (cdp, _):
            with suppress(Exception):
                await cdp.send("DOM.scrollIntoViewIfNeeded", {"backendNodeId": target.backend_dom_node_id})
            try:
                await cdp.send("DOM.focus", {"backendNodeId": target.backend_dom_node_id})
            except Exception:
                obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
                await cdp.send(
                    "Runtime.callFunctionOn",
                    {"objectId": obj_id, "functionDeclaration": "function() { this.focus(); }"},
                )
        await page.keyboard.type(text, delay=75)
    else:
        await _cdp_fill(page, target, text)
    if submit:
        await page.keyboard.press("Enter")


async def _target_center(page: Page, target: ResolvedRef) -> tuple[float, float]:
    if target.needs_cdp_targeting and target.backend_dom_node_id is not None:
        async with _open_target_cdp(page, target) as (cdp, offset):
            cx, cy, _, _, _, _ = await _scroll_and_box(cdp, target.backend_dom_node_id, offset)
            return cx, cy
    assert target.selector is not None
    box = await page.locator(target.selector).first.bounding_box()
    if box is None:
        msg = f"Target element {target.selector!r} has no bounding box"
        raise RuntimeError(msg)
    return float(box["x"]) + float(box["width"]) / 2.0, float(box["y"]) + float(box["height"]) / 2.0


async def _cdp_drag(page: Page, start: ResolvedRef, end: ResolvedRef) -> None:
    """Drag from ``start`` to ``end`` when either endpoint uses CDP targeting."""
    sx, sy = await _target_center(page, start)
    ex, ey = await _target_center(page, end)
    await page.mouse.move(sx, sy)
    await page.mouse.down()
    await page.mouse.move(ex, ey, steps=5)
    await page.mouse.up()


async def _cdp_select(page: Page, target: ResolvedRef, values: list[str]) -> None:
    """Select option values on a CDP-addressed ``<select>`` element."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, _):
        obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
        await cdp.send(
            "Runtime.callFunctionOn",
            {
                "objectId": obj_id,
                "functionDeclaration": _SELECT_OPTIONS_JS,
                "arguments": [{"value": values}],
                "returnByValue": True,
            },
        )


async def cdp_evaluate(page: Page, target: ResolvedRef, fn: str) -> Any:  # noqa: ANN401 - JS value
    """Evaluate ``fn`` against a CDP-addressed element."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, _):
        obj_id = await _resolve_object_id(cdp, target.backend_dom_node_id)
        response = await cdp.send(
            "Runtime.callFunctionOn",
            {
                "objectId": obj_id,
                "functionDeclaration": f"function() {{ const __fn = ({fn}); return typeof __fn === 'function' ? __fn(this) : __fn; }}",
                "returnByValue": True,
                "awaitPromise": True,
            },
        )
    if "exceptionDetails" in response:
        details = response["exceptionDetails"]
        description = (
            (details.get("exception") or {}).get("description") or details.get("text") or "JS evaluation failed"
        )
        raise RuntimeError(str(description))
    return (response.get("result") or {}).get("value")


async def cdp_screenshot(
    page: Page,
    target: ResolvedRef,
    *,
    image_type: Literal["png", "jpeg"] = "png",
) -> bytes:
    """Capture an element screenshot via viewport clipping for a CDP-addressed target."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, offset):
        _, _, x, y, width, height = await _scroll_and_box(cdp, target.backend_dom_node_id, offset)
    return await page.screenshot(
        type=image_type,
        clip={"x": max(0.0, x), "y": max(0.0, y), "width": max(1.0, width), "height": max(1.0, height)},
    )


async def cdp_set_input_files(page: Page, target: ResolvedRef, staged_paths: list[str]) -> None:
    """Attach files to a CDP-addressed ``<input type=file>`` element."""
    assert target.backend_dom_node_id is not None
    async with _open_target_cdp(page, target) as (cdp, _):
        await cdp.send("DOM.setFileInputFiles", {"files": staged_paths, "backendNodeId": target.backend_dom_node_id})


async def dispatch_click(page: Page, target: ResolvedRef, request: Mapping[str, Any]) -> None:
    """Click a resolved target using Playwright CSS locators or CDP targeting when needed."""
    click_kwargs: dict[str, Any] = {}
    if request.get("doubleClick") is True:
        click_kwargs["click_count"] = 2
    raw_button = request.get("button")
    button = raw_button.strip() if isinstance(raw_button, str) and raw_button.strip() else None
    if button is not None:
        click_kwargs["button"] = button
    raw_modifiers = request.get("modifiers")
    modifiers = [str(m) for m in raw_modifiers] if isinstance(raw_modifiers, list) else []
    if isinstance(raw_modifiers, list):
        click_kwargs["modifiers"] = modifiers
    if target.needs_cdp_targeting:
        cdp_btn: Literal["left", "middle", "right"] = button if button in {"left", "middle", "right"} else "left"
        await _cdp_click(
            page,
            target,
            click_count=int(click_kwargs.get("click_count", 1)),
            button=cdp_btn,
            modifiers=modifiers,
        )
        return
    assert target.selector is not None
    await page.locator(target.selector).first.click(**click_kwargs)


async def dispatch_type(page: Page, target: ResolvedRef, *, text: str, slowly: bool, submit: bool) -> None:
    """Type or fill into a resolved target using Playwright locators or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_type(page, target, text, slowly=slowly, submit=submit)
        return
    assert target.selector is not None
    locator = page.locator(target.selector).first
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
    assert target.selector is not None
    await page.locator(target.selector).first.hover()


async def dispatch_drag(page: Page, start: ResolvedRef, end: ResolvedRef) -> None:
    """Drag between two resolved targets using Playwright drag_and_drop or CDP coordinates."""
    if start.needs_cdp_targeting or end.needs_cdp_targeting:
        await _cdp_drag(page, start, end)
        return
    assert start.selector is not None
    assert end.selector is not None
    await page.drag_and_drop(start.selector, end.selector)


async def dispatch_select(page: Page, target: ResolvedRef, values: list[str]) -> None:
    """Select options on a resolved target using Playwright select_option or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_select(page, target, values)
        return
    assert target.selector is not None
    await page.select_option(target.selector, values)


async def dispatch_fill(page: Page, target: ResolvedRef, value: str) -> None:
    """Fill a single form field using Playwright locators or CDP targeting."""
    if target.needs_cdp_targeting:
        await _cdp_fill(page, target, value)
        return
    assert target.selector is not None
    await page.locator(target.selector).first.fill(value)


__all__ = [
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
