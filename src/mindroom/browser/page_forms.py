"""Resilient Playwright form and pointer interaction helpers for modern web apps."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from playwright.async_api import Page

_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS = 1_000
_POINTER_INTERCEPT_MARKERS = ("intercepts pointer events", "another element would receive the click")

_DOM_HIT_HELPERS_JS = """
  const doc = el.ownerDocument || document;
  const win = doc.defaultView || window;
  const tag = (el.tagName || "").toLowerCase();
  const type = (el.getAttribute("type") || "").toLowerCase();
  const isToggle = tag === "input" && (type === "checkbox" || type === "radio");
  const isToggleReady = isToggle && el.isConnected && !el.disabled && el.getAttribute("aria-disabled") !== "true";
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
  const scrollInstant = (node) => node.scrollIntoView?.({ block: "center", inline: "center", behavior: "instant" });
  const topHitInRoot = (node, cx, cy) => {
    const root = typeof node.getRootNode === "function" ? node.getRootNode() : doc;
    const hitRoot = root && typeof root.elementsFromPoint === "function" ? root : doc;
    const hits = hitRoot.elementsFromPoint?.(cx, cy) ?? (doc.elementFromPoint(cx, cy) ? [doc.elementFromPoint(cx, cy)] : []);
    return [root, hits[0] ?? null];
  };
"""

_INSPECT_POINTER_TARGET_JS = (
    "(el, opts) => {"
    + _DOM_HIT_HELPERS_JS
    + """
  let hiddenToggle = null;
  if (opts && opts.checkHiddenToggle && isToggleReady) {
    const st = win.getComputedStyle(el), r = el.getBoundingClientRect();
    if (st.display === "none" || st.visibility === "hidden" || r.width <= 1 || r.height <= 1
        || st.clip === "rect(0px, 0px, 0px, 0px)" || st.clipPath === "inset(50%)") hiddenToggle = "unclickable";
    else if (Number.parseFloat(st.opacity) === 0) hiddenToggle = "transparent";
  }
  if (!doc.hidden) return { documentHidden: false, hiddenToggle };
  if (!el.isConnected) return { documentHidden: true, status: "detached" };
  if (typeof el.closest === "function" && el.closest("[inert]")) return { documentHidden: true, status: "inert" };
  if (hiddenToggle !== null) return { documentHidden: true, hiddenToggle };
  if (opts && opts.requireEnabled && (el.disabled || (typeof el.matches === "function" && el.matches(":disabled"))
      || el.getAttribute("aria-disabled") === "true")) return { documentHidden: true, status: "disabled" };
  const style = win.getComputedStyle(el);
  if (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse") return { documentHidden: true, status: "hidden" };
  let rect = pickRect(el), scrolled = false;
  if (!rect) return { documentHidden: true, status: "hidden" };
  const scrollTarget = () => {
    if (scrolled) return false;
    scrolled = true; scrollInstant(el); rect = pickRect(el); return Boolean(rect);
  };
  if (isOffscreen(rect) && !scrollTarget()) return { documentHidden: true, status: "hidden" };
  const isIn = (hit, target) => { for (let n = hit; n; n = n.parentNode || n.host || null) if (n === target) return true; return false; };
  const isAssociatedLabel = (hit) => Boolean(hit && typeof hit.closest === "function" && hit.closest("label")?.control === el);
  const desc = (n) => (n ? `<${(n.tagName || "").toLowerCase() || "node"}${n.id ? "#" + n.id : ""}>` : "unknown element");
  const hitTest = () => {
    const center = rect ? clampedCenter(rect) : null;
    if (!center) return { status: rect ? "outside_viewport" : "hidden" };
    const [cx, cy] = center;
    const [root, topHit] = topHitInRoot(el, cx, cy);
    if (root && root !== doc && root.host) {
      let host = root.host;
      while (host.getRootNode && host.getRootNode() !== doc && host.getRootNode().host) host = host.getRootNode().host;
      const docTop = (typeof doc.elementsFromPoint === "function" ? doc.elementsFromPoint(cx, cy) : [])[0] ?? null;
      if (!docTop || !isIn(docTop, host)) return { status: "obscured", blocker: desc(docTop) };
    }
    if (!topHit || (!isIn(topHit, el) && !isAssociatedLabel(topHit))) return { status: "obscured", blocker: desc(topHit) };
    return { status: "ok", cx, cy };
  };
  let res = hitTest();
  if (res.status !== "ok" && !scrolled && scrollTarget()) res = hitTest();
  return { documentHidden: true, ...res };
}"""
)

_ACTIVATE_HIDDEN_TOGGLE_JS = (
    "(el) => {"
    + _DOM_HIT_HELPERS_JS
    + """
  if (!isToggleReady || (typeof el.closest === "function" && el.closest("[inert]"))) return false;
  const label = el.labels?.[0] || (el.id ? doc.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null) || el.closest("label");
  if (label && typeof label.closest === "function" && label.closest("[inert]")) return false;
  const isVis = (n) => {
    if (!n || !n.isConnected) return false;
    const st = win.getComputedStyle(n);
    return st.display !== "none" && st.visibility !== "hidden" && Number.parseFloat(st.opacity) > 0 && st.pointerEvents !== "none";
  };
  let probeTarget = null, probeIsLabel = false;
  if (label && isVis(label) && pickRect(label)) { probeTarget = label; probeIsLabel = true; }
  else if (pickRect(el)) { probeTarget = el; }
  else if (el.parentElement && isVis(el.parentElement) && pickRect(el.parentElement)) { probeTarget = el.parentElement; }
  let rect = pickRect(probeTarget);
  if (!rect) return false;
  if (isOffscreen(rect)) { scrollInstant(probeTarget); rect = pickRect(probeTarget); if (!rect) return false; }
  const center = clampedCenter(rect);
  if (!center) return false;
  const [, topHit] = topHitInRoot(probeTarget, center[0], center[1]);
  if (!topHit) return false;
  const unobstructed = topHit === el || el.contains(topHit)
    || (probeIsLabel && (topHit === label || label.contains(topHit)))
    || (!probeIsLabel && topHit.contains(el));
  if (!unobstructed) return false;
  if (label && !label.querySelector("a, button")) {
    const prev = Boolean(el.checked);
    label.click();
    if ((type === "checkbox" && Boolean(el.checked) === prev) || (type === "radio" && !prev && !el.checked)) el.click();
    return true;
  }
  el.click(); return true;
}"""
)

_SCROLL_IF_HIDDEN_JS = """el => {
  if (!(el.ownerDocument || document).hidden) return false;
  if (typeof el.scrollIntoView === "function") el.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
  return true;
}"""

_INSPECT_FILL_JS = """(el) => ({
  contenteditable: Boolean(el.isContentEditable) || el.hasAttribute("contenteditable"),
  isInput: el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement,
  readOnly: Boolean(el.readOnly),
  disabled: Boolean(el.disabled),
  maxLength: typeof el.maxLength === "number" ? el.maxLength : -1,
  beforeValue: (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement)
    ? el.value
    : (el.innerText ?? el.textContent ?? ""),
})"""

_CONTENTEDITABLE_FALLBACK_JS = r"""(el, nextValue) => {
  if (!el.isConnected || el.getAttribute("aria-disabled") === "true") return false;
  el.focus();
  const sel = window.getSelection();
  const range = document.createRange();
  range.selectNodeContents(el);
  if (sel) { sel.removeAllRanges(); sel.addRange(range); }
  let inputFired = false;
  const onInput = () => { inputFired = true; };
  el.addEventListener("input", onInput, { once: true });
  const beforeEv = new InputEvent("beforeinput", {
    inputType: "insertText", data: nextValue, bubbles: true, cancelable: true, composed: true,
  });
  const allowed = el.dispatchEvent(beforeEv);
  if (!allowed) { el.removeEventListener("input", onInput); return false; }
  try { document.execCommand("insertText", false, nextValue); } catch {}
  el.removeEventListener("input", onInput);
  if (!inputFired) {
    el.dispatchEvent(new InputEvent("input", { inputType: "insertText", data: nextValue, bubbles: true, composed: true }));
  }
  const normalize = (s) => String(s ?? "").replace(/\r\n/g, "\n");
  const current = normalize(el.innerText ?? el.textContent ?? "");
  const expected = normalize(nextValue);
  return current === expected || (expected === "" && (el.textContent ?? "") === "");
}"""

_NATIVE_SETTER_JS = """(el, nextValue) => {
  if (el.readOnly || el.disabled) return false;
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype
    : el instanceof HTMLInputElement ? HTMLInputElement.prototype : null;
  if (!proto) return false;
  const desc = Object.getOwnPropertyDescriptor(proto, "value");
  if (!desc || typeof desc.set !== "function") return false;
  const capped = typeof el.maxLength === "number" && el.maxLength >= 0 ? nextValue.slice(0, el.maxLength) : nextValue;
  el.focus();
  desc.set.call(el, capped);
  el.dispatchEvent(new Event("input", { bubbles: true, composed: true }));
  el.dispatchEvent(new Event("change", { bubbles: true, composed: true }));
  return true;
}"""

_BLUR_OPEN_SELECT_JS = """() => {
  try {
    for (const sel of document.querySelectorAll("select:open")) {
      if (sel instanceof HTMLElement) sel.blur();
    }
  } catch {}
}"""

_HIDDEN_STATUS_ERRORS: dict[str, str] = {
    "detached": "Element is not attached to the DOM: {selector!r}",
    "inert": "Element {selector!r} is inside an inert subtree and cannot receive pointer events",
    "disabled": "Element {selector!r} is not enabled",
    "outside_viewport": "Element {selector!r} is outside of the viewport",
}


def _is_pointer_intercept_error(exc: BaseException) -> bool:
    lower = str(exc).lower()
    return any(marker in lower for marker in _POINTER_INTERCEPT_MARKERS)


async def scroll_into_view_safe(
    target_obj: Any,  # noqa: ANN401 - Playwright Locator or ElementHandle
    *,
    timeout_s: float = 30.0,
) -> None:
    """Scroll ``target_obj`` into view without hanging on rAF when ``document.hidden`` is true."""
    if callable(getattr(target_obj, "evaluate", None)):
        probe_s = min(1.0, timeout_s)
        count_fn = getattr(target_obj, "count", None)
        with suppress(Exception):
            if callable(count_fn):
                if await asyncio.wait_for(count_fn(), timeout=probe_s) > 0 and (
                    await target_obj.evaluate(_SCROLL_IF_HIDDEN_JS, timeout=max(1, int(probe_s * 1_000))) is True
                ):
                    return
            elif await asyncio.wait_for(target_obj.evaluate(_SCROLL_IF_HIDDEN_JS), timeout=probe_s) is True:
                return
    await asyncio.wait_for(target_obj.scroll_into_view_if_needed(), timeout=timeout_s)


async def dispatch_mouse_click(
    page: Page,
    cx: float,
    cy: float,
    *,
    button: Literal["left", "middle", "right"] = "left",
    click_count: int = 1,
    modifiers: Sequence[str] = (),
) -> None:
    """Dispatch trusted CDP mouse click input at ``(cx, cy)`` while holding/releasing ``modifiers``."""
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


async def _probe_pointer_target(
    locator: Any,  # noqa: ANN401 - Playwright Locator
    *,
    check_hidden_toggle: bool,
    require_enabled: bool,
) -> dict[str, Any] | None:
    if not callable(getattr(locator, "evaluate", None)) or not callable(getattr(locator, "count", None)):
        return None
    if await locator.count() == 0:
        return None
    opts = {"checkHiddenToggle": check_hidden_toggle, "requireEnabled": require_enabled}
    with suppress(Exception):
        raw = await locator.evaluate(_INSPECT_POINTER_TARGET_JS, opts, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
        if isinstance(raw, dict):
            return raw
    return None


def _extract_hidden_pointer_point(selector: str, probe: Mapping[str, Any]) -> tuple[float, float]:
    status = probe.get("status")
    if status == "ok":
        return float(probe["cx"]), float(probe["cy"])
    if status == "obscured":
        blocker = probe.get("blocker") or "another element"
        msg = f"Element {selector!r} is obscured by {blocker}, which intercepts pointer events"
        raise RuntimeError(msg)
    template = _HIDDEN_STATUS_ERRORS.get(str(status), "Element {selector!r} is not visible")
    raise RuntimeError(template.format(selector=selector))


async def _click_hidden_tab_target(
    page: Page,
    locator: Any,  # noqa: ANN401 - Playwright Locator
    selector: str,
    probe: Mapping[str, Any],
    *,
    kwargs: Mapping[str, Any],
    is_plain_left_click: bool,
) -> None:
    if is_plain_left_click and probe.get("hiddenToggle") in {"unclickable", "transparent"}:
        if await locator.evaluate(_ACTIVATE_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS) is True:
            return
        msg = f"Element {selector!r} is obscured or not clickable, another element intercepts pointer events"
        raise RuntimeError(msg)
    cx, cy = _extract_hidden_pointer_point(selector, probe)
    raw_button = kwargs.get("button", "left")
    if raw_button not in {"left", "middle", "right"}:
        msg = f"Unsupported click button {raw_button!r}; supported: left, middle, right"
        raise ValueError(msg)
    raw_modifiers = kwargs.get("modifiers")
    modifiers = [str(m) for m in raw_modifiers] if isinstance(raw_modifiers, list | tuple) else []
    await dispatch_mouse_click(
        page,
        cx,
        cy,
        button=cast("Literal['left', 'middle', 'right']", raw_button),
        click_count=int(kwargs.get("click_count", 1)),
        modifiers=modifiers,
    )


async def resilient_click(
    page: Page,
    selector: str,
    *,
    click_kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Click ``selector``, handling unobstructed hidden toggles and occluded/background tabs safely."""
    locator = page.locator(selector).first
    kwargs = dict(click_kwargs or {})
    is_plain_left_click = (
        kwargs.get("button", "left") == "left" and kwargs.get("click_count", 1) == 1 and not kwargs.get("modifiers")
    )
    probe = await _probe_pointer_target(locator, check_hidden_toggle=is_plain_left_click, require_enabled=True)
    if probe is not None and probe.get("documentHidden") is True:
        await _click_hidden_tab_target(
            page,
            locator,
            selector,
            probe,
            kwargs=kwargs,
            is_plain_left_click=is_plain_left_click,
        )
        return
    hidden_kind = probe.get("hiddenToggle") if (probe is not None and is_plain_left_click) else None
    if hidden_kind not in {"unclickable", "transparent"}:
        await locator.click(**kwargs)
        return
    if hidden_kind == "unclickable":
        if await locator.evaluate(_ACTIVATE_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS) is True:
            return
        await locator.click(**kwargs, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
        return
    try:
        await locator.click(**kwargs, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
    except Exception as exc:
        if _is_pointer_intercept_error(exc):
            raise
        if await locator.evaluate(_ACTIVATE_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS) is True:
            return
        raise


async def resilient_hover(page: Page, selector: str) -> None:
    """Hover over ``selector``, using trusted CDP mouse movement on occluded/background tabs."""
    locator = page.locator(selector).first
    probe = await _probe_pointer_target(locator, check_hidden_toggle=False, require_enabled=False)
    if probe is None or probe.get("documentHidden") is not True:
        await locator.hover()
        return
    cx, cy = _extract_hidden_pointer_point(selector, probe)
    await page.mouse.move(cx, cy)


async def resilient_drag(page: Page, start_selector: str, end_selector: str) -> None:
    """Drag from ``start_selector`` to ``end_selector``, using trusted CDP mouse input on hidden tabs."""
    start_probe = await _probe_pointer_target(
        page.locator(start_selector).first,
        check_hidden_toggle=False,
        require_enabled=False,
    )
    if start_probe is None or start_probe.get("documentHidden") is not True:
        await page.drag_and_drop(start_selector, end_selector)
        return
    sx, sy = _extract_hidden_pointer_point(start_selector, start_probe)
    end_locator = page.locator(end_selector).first
    missing_end = f"Element is not attached to the DOM: {end_selector!r}"
    if callable(getattr(end_locator, "count", None)) and await end_locator.count() == 0:
        raise RuntimeError(missing_end)
    pressed = False
    try:
        await page.mouse.move(sx, sy)
        await page.mouse.down()
        pressed = True
        end_probe = await _probe_pointer_target(end_locator, check_hidden_toggle=False, require_enabled=False)
        if end_probe is None:
            raise RuntimeError(missing_end)
        ex, ey = _extract_hidden_pointer_point(end_selector, end_probe)
        await page.mouse.move(ex, ey, steps=5)
        await page.mouse.up()
        pressed = False
    finally:
        if pressed:
            with suppress(Exception):
                await page.mouse.up()


async def _fill_contenteditable(locator: Any, value: str, *, before_value: str) -> None:  # noqa: ANN401 - Playwright Locator
    try:
        await locator.fill(value)
    except Exception as exc:
        if "is not an <input>, <textarea> or [contenteditable]" not in str(exc):
            raise
        if await locator.evaluate(_CONTENTEDITABLE_FALLBACK_JS, value) is not True:
            raise
        return
    after_value = await locator.evaluate("el => el.innerText ?? el.textContent ?? ''")
    if (
        after_value == before_value
        and before_value != value
        and await locator.evaluate(_CONTENTEDITABLE_FALLBACK_JS, value) is not True
    ):
        msg = "Failed to fill contenteditable element (input was cancelled or did not update value)."
        raise ValueError(msg)


async def _fallback_controlled_input(
    locator: Any,  # noqa: ANN401 - Playwright Locator
    value: str,
    *,
    probe: Mapping[str, Any],
) -> None:
    if not probe.get("isInput") or probe.get("readOnly") or probe.get("disabled"):
        return
    before_value = str(probe.get("beforeValue", ""))
    max_len = probe.get("maxLength")
    effective_value = value[:max_len] if isinstance(max_len, int) and max_len >= 0 else value
    after_value = await locator.evaluate("el => el.value")
    if after_value != before_value or before_value == effective_value:
        return
    await locator.evaluate(_NATIVE_SETTER_JS, effective_value)


async def resilient_fill(
    page: Page,
    selector: str,
    value: str,
    *,
    slowly: bool = False,
) -> None:
    """Fill or type ``value`` into ``selector``, preserving formatting, line breaks, and immutability."""
    locator = page.locator(selector).first
    if slowly:
        await locator.type(value, delay=75)
        return
    if not callable(getattr(locator, "evaluate", None)):
        await locator.fill(value)
        return
    probe: dict[str, Any] | None = None
    if callable(getattr(locator, "count", None)) and await locator.count() > 0:
        with suppress(Exception):
            raw_probe = await locator.evaluate(_INSPECT_FILL_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
            if isinstance(raw_probe, dict):
                probe = raw_probe
    if probe is not None and probe.get("contenteditable"):
        await _fill_contenteditable(locator, value, before_value=str(probe.get("beforeValue", "")))
        return
    await locator.fill(value)
    if probe is not None:
        await _fallback_controlled_input(locator, value, probe=probe)


async def resilient_select(page: Page, selector: str, values: list[str]) -> None:
    """Blur any ``:open`` ``<select>`` before selecting ``values`` on ``selector``."""
    locator = page.locator(selector).first
    if callable(getattr(locator, "evaluate", None)):
        with suppress(Exception):
            await page.evaluate(_BLUR_OPEN_SELECT_JS)
    await page.select_option(selector, values)


__all__ = [
    "dispatch_mouse_click",
    "resilient_click",
    "resilient_drag",
    "resilient_fill",
    "resilient_hover",
    "resilient_select",
    "scroll_into_view_safe",
]
