"""Resilient Playwright form and pointer interaction helpers for modern web apps."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

from mindroom.browser.input_authority import (
    BROWSER_INPUT_GUARD,
    CDP_ACTION_TIMEOUT_SECONDS,
    INPUT_RELEASE_TIMEOUT_SECONDS,
    BrowserInputDeniedError,
    dispatch_atomic_browser_gesture,
    dispatch_browser_input,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Mapping, Sequence

    from playwright.async_api import Page

_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS = 1_000
_POINTER_INTERCEPT_MARKERS = ("intercepts pointer events", "another element would receive the click")


class BrowserActionNotSentError(RuntimeError):
    """An action was refused before dispatching its input or user script."""


DOM_POINTER_HELPERS_JS = """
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
  const isDisabled = (node) => Boolean(
    node.disabled || node.matches?.(":disabled") || node.getAttribute?.("aria-disabled") === "true"
  );
  const isIn = (hit, target) => walkUp(hit, (n) => n === target);
  const isLabelFor = (hit) => walkUp(
    hit,
    (n) => n.nodeType === 1 && (n.tagName || "").toLowerCase() === "label" && n.control === el,
  );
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
  const scrollInstant = (node) => node.scrollIntoView?.({ block: "center", inline: "center", behavior: "instant" });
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
  const tag = (el.tagName || "").toLowerCase();
  const inputType = (el.getAttribute?.("type") || "").toLowerCase();
  const isToggle = tag === "input" && (inputType === "checkbox" || inputType === "radio");
  const hiddenToggleKind = () => {
    if (!isToggle) return null;
    const st = win.getComputedStyle(el), r = el.getBoundingClientRect();
    if (st.display === "none" || st.visibility === "hidden" || r.width <= 1 || r.height <= 1
        || st.clip === "rect(0px, 0px, 0px, 0px)" || st.clipPath === "inset(50%)") return "unclickable";
    return Number.parseFloat(st.opacity) === 0 ? "transparent" : null;
  };
  const probeHiddenToggle = () => {
    const rootNode = el.getRootNode?.() || doc;
    const label = el.labels?.[0]
      || (el.id && typeof rootNode.querySelector === "function" ? rootNode.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null)
      || el.closest?.("label");
    if (label && isInert(label)) return { status: "inert", label };
    const isVis = (n) => {
      if (!n || !n.isConnected) return false;
      const st = win.getComputedStyle(n);
      return st.display !== "none" && st.visibility !== "hidden" && Number.parseFloat(st.opacity) > 0 && st.pointerEvents !== "none";
    };
    const probeTarget = (label && isVis(label) && pickRect(label)) ? label
      : pickRect(el) ? el
      : (el.parentElement && isVis(el.parentElement) && pickRect(el.parentElement)) ? el.parentElement
      : null;
    if (!probeTarget) return { status: "hidden", label };
    const probeIsLabel = probeTarget === label;
    const test = () => {
      const r = pickRect(probeTarget);
      const center = r ? clampedCenter(r) : null;
      if (!center) return { status: r ? "outside_viewport" : "hidden", label };
      const topHit = pierceTopHit(center[0], center[1], probeTarget);
      const ok = Boolean(topHit && (
        isIn(topHit, el) || (probeIsLabel && isIn(topHit, label)) || (!probeIsLabel && isIn(el, topHit))
      ));
      return ok
        ? { status: "hidden_toggle", localX: center[0], localY: center[1], label }
        : { status: "obscured", blocker: desc(topHit), label };
    };
    let res = test();
    if (res.status !== "hidden_toggle") { scrollInstant(probeTarget); res = test(); }
    return res;
  };
  const probePointerTarget = (allowInteractiveOwner = false) => {
    const style = win.getComputedStyle(el);
    if (style.visibility === "hidden" || style.visibility === "collapse" || hasDisplayNone(el)) {
      return { status: "hidden" };
    }
    let rect = pickRect(el);
    if (!rect) return { status: "hidden" };
    const test = () => {
      const center = rect ? clampedCenter(rect) : null;
      if (!center) return { status: rect ? "outside_viewport" : "hidden" };
      const topHit = pierceTopHit(center[0], center[1], el);
      const slotted = Boolean(el.assignedSlot && topHit && isIn(topHit, el.assignedSlot));
      const owner = allowInteractiveOwner ? el.closest('button, a, [role="button"], [role="link"]') : null;
      if (!topHit || (!isIn(topHit, el) && !isLabelFor(topHit) && !slotted && !owner?.contains(topHit))) {
        return { status: "obscured", blocker: desc(topHit) };
      }
      return { status: "ok", cx: center[0], cy: center[1] };
    };
    let res = test();
    if (res.status !== "ok") { scrollInstant(el); rect = pickRect(el); res = test(); }
    return res;
  };
"""

_INSPECT_POINTER_TARGET_JS = (
    "(el, opts) => {"
    + DOM_POINTER_HELPERS_JS
    + """
  const hiddenToggle = (opts && opts.checkHiddenToggle && el.isConnected && !isDisabled(el))
    ? hiddenToggleKind() : null;
  if (!doc.hidden) {
    const flags = [
      el.getAttribute("aria-hidden") === "true" && 'aria-hidden="true"',
      el.getAttribute("tabindex") === "-1" && 'tabindex="-1"',
    ].filter(Boolean);
    if (hiddenToggle === null && opts?.requireEnabled && flags.length) {
      const probe = probePointerTarget(true);
      if (probe.status === "obscured") return { documentHidden: false, ...probe, flags: flags.join(", ") };
    }
    return { documentHidden: false, hiddenToggle };
  }
  if (!el.isConnected) return { documentHidden: true, status: "detached" };
  if (isInert(el)) return { documentHidden: true, status: "inert" };
  if (hiddenToggle !== null) return { documentHidden: true, hiddenToggle };
  if (opts && opts.requireEnabled && isDisabled(el)) return { documentHidden: true, status: "disabled" };
  return { documentHidden: true, ...probePointerTarget() };
}"""
)

_ACTIVATE_HIDDEN_TOGGLE_JS = (
    "(el) => {"
    + DOM_POINTER_HELPERS_JS
    + """
  if (!isToggle || !el.isConnected || isDisabled(el) || isInert(el)) return false;
  const probed = probeHiddenToggle();
  if (probed.status !== "hidden_toggle") return false;
  const { label } = probed;
  if (label && !label.querySelector("a, button")) {
    const prev = Boolean(el.checked);
    label.click();
    if ((inputType === "checkbox" && Boolean(el.checked) === prev) || (inputType === "radio" && !prev && !el.checked)) el.click();
    return true;
  }
  el.click();
  return true;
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

_POINTER_STATUS_ERRORS: dict[str, str] = {
    "detached": "Element is not attached to the DOM: {label!r}",
    "inert": "Element {label!r} is inside an inert subtree and cannot receive pointer events",
    "disabled": "Element {label!r} is not enabled",
    "outside_viewport": "Element {label!r} is outside of the viewport",
}


def raise_pointer_probe_error(label: str, probe: Mapping[str, Any], *, action_not_sent: bool = False) -> NoReturn:
    """Raise a descriptive ``RuntimeError`` when a pointer-target probe fails."""
    status = str(probe.get("status") or "hidden")
    if status == "obscured":
        blocker = probe.get("blocker") or "another element"
        msg = f"Element {label!r} is obscured by {blocker}, which intercepts pointer events"
        if flags := probe.get("flags"):
            msg += f" (target has {flags})"
    else:
        msg = _POINTER_STATUS_ERRORS.get(status, "Element {label!r} is not visible").format(label=label)
    error_type = BrowserActionNotSentError if action_not_sent else RuntimeError
    raise error_type(msg)


def _is_pointer_intercept_error(exc: BaseException) -> bool:
    lower = str(exc).lower()
    return any(marker in lower for marker in _POINTER_INTERCEPT_MARKERS)


@contextmanager
def suppress_pointer_preparation_errors() -> Iterator[None]:
    """Tolerate best-effort pointer preparation errors, but never an input denial."""
    try:
        yield
    except Exception as exc:
        if isinstance(exc, BrowserInputDeniedError):
            raise


async def scroll_into_view_safe(
    target_obj: Any,  # noqa: ANN401 - Playwright Locator or ElementHandle
    *,
    timeout_s: float = 30.0,
) -> None:
    """Scroll ``target_obj`` into view without hanging on rAF when ``document.hidden`` is true."""
    if callable(getattr(target_obj, "evaluate", None)):
        probe_s = min(1.0, timeout_s)
        count_fn = getattr(target_obj, "count", None)
        with suppress_pointer_preparation_errors():
            if callable(count_fn):
                if await asyncio.wait_for(count_fn(), timeout=probe_s) > 0 and (
                    await dispatch_browser_input(
                        target_obj.evaluate,
                        _SCROLL_IF_HIDDEN_JS,
                        timeout=max(1, int(probe_s * 1_000)),
                    )
                    is True
                ):
                    return
            elif (
                await asyncio.wait_for(
                    dispatch_browser_input(target_obj.evaluate, _SCROLL_IF_HIDDEN_JS),
                    timeout=probe_s,
                )
                is True
            ):
                return
    await asyncio.wait_for(dispatch_browser_input(target_obj.scroll_into_view_if_needed), timeout=timeout_s)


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
    if not modifiers:
        await dispatch_browser_input(page.mouse.click, cx, cy, button=button, click_count=click_count)
        return

    async def click() -> None:
        held: list[str] = []
        try:
            for mod in modifiers:
                held.append(mod)  # The driver may press it before acknowledging the down event.
                await page.keyboard.down(mod)
            await page.mouse.click(cx, cy, button=button, click_count=click_count)
        finally:
            for mod in reversed(held):
                with suppress(Exception):
                    await asyncio.wait_for(page.keyboard.up(mod), timeout=INPUT_RELEASE_TIMEOUT_SECONDS)

    await dispatch_atomic_browser_gesture(click, timeout=CDP_ACTION_TIMEOUT_SECONDS)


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
    with suppress_pointer_preparation_errors():
        raw = await dispatch_browser_input(
            locator.evaluate,
            _INSPECT_POINTER_TARGET_JS,
            opts,
            timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS,
        )
        return raw if isinstance(raw, dict) else None
    return None


async def _probe_unobscured_click(
    locator: Any,  # noqa: ANN401 - Playwright Locator
    selector: str,
    *,
    check_hidden_toggle: bool,
) -> dict[str, Any] | None:
    probe = await _probe_pointer_target(locator, check_hidden_toggle=check_hidden_toggle, require_enabled=True)
    if probe and probe.get("documentHidden") is False and probe.get("status") == "obscured":
        try:
            async with asyncio.timeout(1.5):
                while probe and probe.get("documentHidden") is False and probe.get("status") == "obscured":
                    await asyncio.sleep(0.15)
                    probe = await _probe_pointer_target(
                        locator,
                        check_hidden_toggle=check_hidden_toggle,
                        require_enabled=True,
                    )
        except TimeoutError:
            assert probe is not None
            raise_pointer_probe_error(selector, probe, action_not_sent=True)
    return probe


def _extract_hidden_pointer_point(
    selector: str,
    probe: Mapping[str, Any],
    *,
    action_not_sent: bool = False,
) -> tuple[float, float]:
    if probe.get("status") == "ok":
        return float(probe["cx"]), float(probe["cy"])
    raise_pointer_probe_error(selector, probe, action_not_sent=action_not_sent)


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
        if (
            await dispatch_browser_input(
                locator.evaluate,
                _ACTIVATE_HIDDEN_TOGGLE_JS,
                timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS,
            )
            is True
        ):
            return
        msg = f"Element {selector!r} is obscured or not clickable, another element intercepts pointer events"
        raise BrowserActionNotSentError(msg)
    cx, cy = _extract_hidden_pointer_point(selector, probe, action_not_sent=True)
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
    probe = await _probe_unobscured_click(locator, selector, check_hidden_toggle=is_plain_left_click)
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
        await dispatch_browser_input(locator.click, **kwargs)
        return
    if hidden_kind == "unclickable":
        if (
            await dispatch_browser_input(
                locator.evaluate,
                _ACTIVATE_HIDDEN_TOGGLE_JS,
                timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS,
            )
            is True
        ):
            return
        await dispatch_browser_input(locator.click, **kwargs, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
        return
    try:
        await dispatch_browser_input(locator.click, **kwargs, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
    except Exception as exc:
        if BROWSER_INPUT_GUARD.get() is not None or _is_pointer_intercept_error(exc):
            raise
        if await locator.evaluate(_ACTIVATE_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS) is True:
            return
        raise


async def resilient_hover(page: Page, selector: str) -> None:
    """Hover over ``selector``, using trusted CDP mouse movement on occluded/background tabs."""
    locator = page.locator(selector).first
    probe = await _probe_pointer_target(locator, check_hidden_toggle=False, require_enabled=False)
    if probe is None or probe.get("documentHidden") is not True:
        await dispatch_browser_input(locator.hover)
        return
    cx, cy = _extract_hidden_pointer_point(selector, probe)
    await dispatch_browser_input(page.mouse.move, cx, cy)


@asynccontextmanager
async def hold_mouse_button(page: Page) -> AsyncIterator[None]:
    """Release a drag's button even if the down acknowledgement or the movement fails."""
    released = False
    try:
        await page.mouse.down()
        yield
        await page.mouse.up()
        released = True
    finally:
        if not released:
            with suppress(Exception):
                await asyncio.wait_for(page.mouse.up(), timeout=INPUT_RELEASE_TIMEOUT_SECONDS)


async def resilient_drag(page: Page, start_selector: str, end_selector: str) -> None:
    """Drag from ``start_selector`` to ``end_selector``, using trusted CDP mouse input on hidden tabs."""
    start_probe = await _probe_pointer_target(
        page.locator(start_selector).first,
        check_hidden_toggle=False,
        require_enabled=False,
    )
    if start_probe is None or start_probe.get("documentHidden") is not True:
        await dispatch_browser_input(page.drag_and_drop, start_selector, end_selector)
        return
    sx, sy = _extract_hidden_pointer_point(start_selector, start_probe)
    end_locator = page.locator(end_selector).first
    missing_end = f"Element is not attached to the DOM: {end_selector!r}"
    if callable(getattr(end_locator, "count", None)) and await end_locator.count() == 0:
        raise BrowserActionNotSentError(missing_end)

    async def drag() -> None:
        await page.mouse.move(sx, sy)
        async with hold_mouse_button(page):
            end_probe = await _probe_pointer_target(end_locator, check_hidden_toggle=False, require_enabled=False)
            if end_probe is None:
                raise RuntimeError(missing_end)
            ex, ey = _extract_hidden_pointer_point(end_selector, end_probe)
            await page.mouse.move(ex, ey, steps=5)

    await dispatch_atomic_browser_gesture(drag, timeout=CDP_ACTION_TIMEOUT_SECONDS)


async def _fill_contenteditable(locator: Any, value: str, *, before_value: str) -> None:  # noqa: ANN401 - Playwright Locator
    try:
        await dispatch_browser_input(locator.fill, value)
    except Exception as exc:
        if "is not an <input>, <textarea> or [contenteditable]" not in str(exc):
            raise
        if await dispatch_browser_input(locator.evaluate, _CONTENTEDITABLE_FALLBACK_JS, value) is not True:
            raise
        return
    after_value = await locator.evaluate("el => el.innerText ?? el.textContent ?? ''")
    if (
        after_value == before_value
        and before_value != value
        and await dispatch_browser_input(locator.evaluate, _CONTENTEDITABLE_FALLBACK_JS, value) is not True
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
    await dispatch_browser_input(locator.evaluate, _NATIVE_SETTER_JS, effective_value)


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
        await dispatch_browser_input(locator.type, value, delay=75)
        return
    if not callable(getattr(locator, "evaluate", None)):
        await dispatch_browser_input(locator.fill, value)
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
    await dispatch_browser_input(locator.fill, value)
    if probe is not None:
        await _fallback_controlled_input(locator, value, probe=probe)


async def resilient_select(page: Page, selector: str, values: list[str]) -> None:
    """Blur any ``:open`` ``<select>`` before selecting ``values`` on ``selector``."""
    locator = page.locator(selector).first
    if callable(getattr(locator, "evaluate", None)):
        with suppress(Exception):
            await dispatch_browser_input(page.evaluate, _BLUR_OPEN_SELECT_JS)
    await dispatch_browser_input(page.select_option, selector, values)


__all__ = [
    "DOM_POINTER_HELPERS_JS",
    "BrowserActionNotSentError",
    "dispatch_mouse_click",
    "hold_mouse_button",
    "raise_pointer_probe_error",
    "resilient_click",
    "resilient_drag",
    "resilient_fill",
    "resilient_hover",
    "resilient_select",
    "scroll_into_view_safe",
    "suppress_pointer_preparation_errors",
]
