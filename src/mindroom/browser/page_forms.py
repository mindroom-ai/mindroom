"""Resilient Playwright form interaction helpers for modern web apps."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from playwright.async_api import Page

_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS = 1_000
_POINTER_INTERCEPT_MARKERS = (
    "intercepts pointer events",
    "another element would receive the click",
)

_INSPECT_POINTER_TARGET_JS = """(el, opts) => {
  const doc = el.ownerDocument || document;
  const win = doc.defaultView || window;
  const checkHiddenToggle = Boolean(opts && opts.checkHiddenToggle);
  const requireEnabled = Boolean(opts && opts.requireEnabled);

  let hiddenToggle = null;
  if (checkHiddenToggle) {
    const tag = (el.tagName || "").toLowerCase();
    const type = (el.getAttribute("type") || "").toLowerCase();
    if (tag === "input" && (type === "checkbox" || type === "radio")
        && el.isConnected && !el.disabled && el.getAttribute("aria-disabled") !== "true") {
      const style = win.getComputedStyle(el);
      const rect = el.getBoundingClientRect();
      if (style.display === "none" || style.visibility === "hidden"
          || rect.width <= 1 || rect.height <= 1
          || style.clip === "rect(0px, 0px, 0px, 0px)" || style.clipPath === "inset(50%)") {
        hiddenToggle = "unclickable";
      } else if (Number.parseFloat(style.opacity) === 0) {
        hiddenToggle = "transparent";
      }
    }
  }

  if (!doc.hidden) return { documentHidden: false, hiddenToggle };
  if (!el.isConnected) return { documentHidden: true, hiddenToggle: null, status: "detached" };
  if (typeof el.closest === "function" && el.closest("[inert]")) {
    return { documentHidden: true, hiddenToggle: null, status: "inert" };
  }
  if (hiddenToggle !== null) return { documentHidden: true, hiddenToggle };
  if (requireEnabled && (
    el.disabled
    || (typeof el.matches === "function" && el.matches(":disabled"))
    || el.getAttribute("aria-disabled") === "true"
  )) {
    return { documentHidden: true, hiddenToggle: null, status: "disabled" };
  }

  const style = win.getComputedStyle(el);
  if (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse") {
    return { documentHidden: true, hiddenToggle: null, status: "hidden" };
  }

  const pickRect = () => {
    const rects = typeof el.getClientRects === "function" ? Array.from(el.getClientRects()) : [];
    const nonEmpty = rects.filter((r) => r.width > 0 && r.height > 0);
    const inView = nonEmpty.find(
      (r) => r.right > 0 && r.left < win.innerWidth && r.bottom > 0 && r.top < win.innerHeight,
    );
    if (inView) return inView;
    if (nonEmpty.length > 0) return nonEmpty[0];
    const box = el.getBoundingClientRect();
    return (box.width > 0 && box.height > 0) ? box : null;
  };

  let rect = pickRect();
  if (!rect) return { documentHidden: true, hiddenToggle: null, status: "hidden" };

  let scrolled = false;
  const scrollTarget = () => {
    if (scrolled || typeof el.scrollIntoView !== "function") return false;
    scrolled = true;
    el.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
    rect = pickRect();
    return Boolean(rect);
  };
  if (rect.bottom <= 0 || rect.top >= win.innerHeight || rect.right <= 0 || rect.left >= win.innerWidth) {
    if (!scrollTarget()) return { documentHidden: true, hiddenToggle: null, status: "hidden" };
  }

  const isTargetOrDescendant = (hit, target) => {
    let node = hit;
    while (node) {
      if (node === target) return true;
      node = node.parentNode || node.host || null;
    }
    return false;
  };
  const isAssociatedLabel = (hit) => {
    if (!hit || typeof hit.closest !== "function") return false;
    const lbl = hit.closest("label");
    return Boolean(lbl && lbl.control === el);
  };
  const describeNode = (node) => {
    if (!node) return "unknown element";
    const tag = (node.tagName || "").toLowerCase() || "node";
    return `<${tag}${node.id ? "#" + node.id : ""}>`;
  };
  const hitTest = () => {
    if (!rect) return { status: "hidden" };
    const left = Math.max(0, rect.left);
    const right = Math.min(win.innerWidth, rect.right);
    const top = Math.max(0, rect.top);
    const bottom = Math.min(win.innerHeight, rect.bottom);
    if (right <= left || bottom <= top) return { status: "outside_viewport" };
    const cx = (left + right) / 2;
    const cy = (top + bottom) / 2;
    const root = typeof el.getRootNode === "function" ? el.getRootNode() : doc;
    if (root && root !== doc && root.host) {
      let outerHost = root.host;
      while (outerHost.getRootNode && outerHost.getRootNode() !== doc && outerHost.getRootNode().host) {
        outerHost = outerHost.getRootNode().host;
      }
      const docTop = (typeof doc.elementsFromPoint === "function" ? doc.elementsFromPoint(cx, cy) : [])[0] ?? null;
      if (!docTop || !isTargetOrDescendant(docTop, outerHost)) {
        return { status: "obscured", blocker: describeNode(docTop) };
      }
    }
    const hitRoot = (root && typeof root.elementsFromPoint === "function") ? root : doc;
    const hits = typeof hitRoot.elementsFromPoint === "function"
      ? hitRoot.elementsFromPoint(cx, cy)
      : (doc.elementFromPoint(cx, cy) ? [doc.elementFromPoint(cx, cy)] : []);
    const topHit = hits[0] ?? null;
    if (!topHit || (!isTargetOrDescendant(topHit, el) && !isAssociatedLabel(topHit))) {
      return { status: "obscured", blocker: describeNode(topHit) };
    }
    return { status: "ok", cx, cy };
  };

  let res = hitTest();
  if (res.status !== "ok" && !scrolled && scrollTarget()) res = hitTest();
  return { documentHidden: true, hiddenToggle: null, ...res };
}"""

_ACTIVATE_HIDDEN_TOGGLE_JS = """(el) => {
  const tag = el.tagName.toLowerCase();
  const type = (el.getAttribute("type") || "").toLowerCase();
  if (tag !== "input" || (type !== "checkbox" && type !== "radio")) return false;
  if (!el.isConnected || el.disabled || el.getAttribute("aria-disabled") === "true") return false;
  if (typeof el.closest === "function" && el.closest("[inert]")) return false;
  const label = (el.labels && el.labels[0])
    || (el.id ? document.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null)
    || el.closest("label");
  if (label && typeof label.closest === "function" && label.closest("[inert]")) return false;

  const isVisibleNode = (node) => {
    if (!node || !node.isConnected) return false;
    const st = window.getComputedStyle(node);
    return st.display !== "none" && st.visibility !== "hidden"
      && Number.parseFloat(st.opacity) > 0 && st.pointerEvents !== "none";
  };
  const pickRect = (node) => {
    if (!node || !node.isConnected) return null;
    const rects = typeof node.getClientRects === "function" ? Array.from(node.getClientRects()) : [];
    const nonEmpty = rects.find((r) => r.width > 0 && r.height > 0);
    if (nonEmpty) return nonEmpty;
    const box = node.getBoundingClientRect();
    return (box.width > 0 && box.height > 0) ? box : null;
  };

  let probeTarget = null;
  let probeIsLabel = false;
  if (label && isVisibleNode(label) && pickRect(label)) {
    probeTarget = label;
    probeIsLabel = true;
  } else if (pickRect(el)) {
    probeTarget = el;
  } else if (el.parentElement && isVisibleNode(el.parentElement) && pickRect(el.parentElement)) {
    probeTarget = el.parentElement;
  }
  if (!probeTarget) return false;

  let rect = pickRect(probeTarget);
  if (!rect) return false;
  if (rect.bottom <= 0 || rect.top >= window.innerHeight || rect.right <= 0 || rect.left >= window.innerWidth) {
    if (typeof probeTarget.scrollIntoView === "function") {
      probeTarget.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
      rect = pickRect(probeTarget);
      if (!rect) return false;
    }
  }
  const left = Math.max(0, rect.left);
  const right = Math.min(window.innerWidth, rect.right);
  const top = Math.max(0, rect.top);
  const bottom = Math.min(window.innerHeight, rect.bottom);
  if (right <= left || bottom <= top) return false;
  const cx = (left + right) / 2;
  const cy = (top + bottom) / 2;

  const root = typeof probeTarget.getRootNode === "function" ? probeTarget.getRootNode() : document;
  const hitRoot = (root && typeof root.elementsFromPoint === "function") ? root : document;
  const hits = typeof hitRoot.elementsFromPoint === "function"
    ? hitRoot.elementsFromPoint(cx, cy)
    : (document.elementFromPoint(cx, cy) ? [document.elementFromPoint(cx, cy)] : []);
  const topHit = hits[0] ?? null;
  if (!topHit) return false;

  const unobstructed = topHit === el || el.contains(topHit)
    || (probeIsLabel && (topHit === label || label.contains(topHit)))
    || (!probeIsLabel && topHit.contains(el));
  if (!unobstructed) return false;

  if (label && !label.querySelector("a, button")) {
    const wasChecked = Boolean(el.checked);
    label.click();
    if ((type === "checkbox" && Boolean(el.checked) === wasChecked) || (type === "radio" && !wasChecked && !el.checked)) {
      el.click();
    }
    return true;
  }
  el.click();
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
  if (!allowed) {
    el.removeEventListener("input", onInput);
    return false;
  }
  try { document.execCommand("insertText", false, nextValue); } catch {}
  el.removeEventListener("input", onInput);
  if (!inputFired) {
    el.dispatchEvent(new InputEvent("input", {
      inputType: "insertText", data: nextValue, bubbles: true, composed: true,
    }));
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


def _is_pointer_intercept_error(exc: BaseException) -> bool:
    lower = str(exc).lower()
    return any(marker in lower for marker in _POINTER_INTERCEPT_MARKERS)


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
    with suppress(Exception):
        raw = await locator.evaluate(
            _INSPECT_POINTER_TARGET_JS,
            {"checkHiddenToggle": check_hidden_toggle, "requireEnabled": require_enabled},
            timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS,
        )
        if isinstance(raw, dict):
            return raw
    return None


_HIDDEN_STATUS_ERRORS: dict[str, str] = {
    "detached": "Element {selector!r} is not attached to the DOM",
    "inert": "Element {selector!r} is inside an inert subtree and cannot receive pointer events",
    "disabled": "Element {selector!r} is not enabled",
    "outside_viewport": "Element {selector!r} is outside of the viewport",
}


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


async def _dispatch_mouse_click(
    page: Page,
    cx: float,
    cy: float,
    *,
    button: Literal["left", "middle", "right"] = "left",
    click_count: int = 1,
    modifiers: Sequence[str] = (),
) -> None:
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


async def _click_hidden_tab_target(
    page: Page,
    locator: Any,  # noqa: ANN401 - Playwright Locator
    selector: str,
    probe: Mapping[str, Any],
    *,
    kwargs: Mapping[str, Any],
    is_plain_left_click: bool,
) -> None:
    hidden_kind = probe.get("hiddenToggle")
    if is_plain_left_click and hidden_kind in {"unclickable", "transparent"}:
        if await locator.evaluate(_ACTIVATE_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS) is True:
            return
        msg = f"Element {selector!r} is obscured or not clickable, another element intercepts pointer events"
        raise RuntimeError(msg)
    cx, cy = _extract_hidden_pointer_point(selector, probe)
    raw_button = kwargs.get("button", "left")
    if raw_button not in {"left", "middle", "right"}:
        msg = f"Unsupported click button {raw_button!r}; supported: left, middle, right"
        raise ValueError(msg)
    button = cast("Literal['left', 'middle', 'right']", raw_button)
    raw_modifiers = kwargs.get("modifiers")
    modifiers = [str(m) for m in raw_modifiers] if isinstance(raw_modifiers, list | tuple) else []
    await _dispatch_mouse_click(
        page,
        cx,
        cy,
        button=button,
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
    probe = await _probe_pointer_target(
        locator,
        check_hidden_toggle=is_plain_left_click,
        require_enabled=True,
    )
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
    start_locator = page.locator(start_selector).first
    start_probe = await _probe_pointer_target(start_locator, check_hidden_toggle=False, require_enabled=False)
    if start_probe is None or start_probe.get("documentHidden") is not True:
        await page.drag_and_drop(start_selector, end_selector)
        return
    sx, sy = _extract_hidden_pointer_point(start_selector, start_probe)
    end_locator = page.locator(end_selector).first
    if callable(getattr(end_locator, "count", None)) and await end_locator.count() == 0:
        msg = f"Element {end_selector!r} is not attached to the DOM"
        raise RuntimeError(msg)
    pressed = False
    try:
        await page.mouse.move(sx, sy)
        await page.mouse.down()
        pressed = True
        end_probe = await _probe_pointer_target(end_locator, check_hidden_toggle=False, require_enabled=False)
        if end_probe is None:
            msg = f"Element {end_selector!r} is not attached to the DOM"
            raise RuntimeError(msg)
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


async def resilient_select(
    page: Page,
    selector: str,
    values: list[str],
) -> None:
    """Blur any ``:open`` ``<select>`` before selecting ``values`` on ``selector``."""
    locator = page.locator(selector).first
    if callable(getattr(locator, "evaluate", None)):
        with suppress(Exception):
            await page.evaluate(_BLUR_OPEN_SELECT_JS)
    await page.select_option(selector, values)


__all__ = [
    "resilient_click",
    "resilient_drag",
    "resilient_fill",
    "resilient_hover",
    "resilient_select",
]
