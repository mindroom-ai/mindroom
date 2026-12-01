"""Resilient Playwright form interaction helpers for modern web apps."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from playwright.async_api import Page

_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS = 1_000
_POINTER_INTERCEPT_MARKERS = (
    "intercepts pointer events",
    "another element would receive the click",
)

_INSPECT_HIDDEN_TOGGLE_JS = """(el) => {
  const tag = el.tagName.toLowerCase();
  const type = (el.getAttribute("type") || "").toLowerCase();
  if (tag !== "input" || (type !== "checkbox" && type !== "radio")) return null;
  if (!el.isConnected || el.disabled || el.getAttribute("aria-disabled") === "true") return null;
  const style = window.getComputedStyle(el);
  const rect = el.getBoundingClientRect();
  const isUnclickable = style.display === "none" || style.visibility === "hidden"
    || rect.width <= 1 || rect.height <= 1
    || style.clip === "rect(0px, 0px, 0px, 0px)" || style.clipPath === "inset(50%)";
  if (isUnclickable) return "unclickable";
  if (Number.parseFloat(style.opacity) === 0) return "transparent";
  return null;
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


async def resilient_click(
    page: Page,
    selector: str,
    *,
    click_kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Click ``selector``, falling back safely only for unobstructed visually hidden enabled checkboxes/radios."""
    locator = page.locator(selector).first
    kwargs = dict(click_kwargs or {})
    is_plain_left_click = (
        kwargs.get("button", "left") == "left" and kwargs.get("click_count", 1) == 1 and not kwargs.get("modifiers")
    )
    if not is_plain_left_click or not callable(getattr(locator, "evaluate", None)):
        await locator.click(**kwargs)
        return
    hidden_kind: str | None = None
    if callable(getattr(locator, "count", None)) and await locator.count() > 0:
        with suppress(Exception):
            raw_kind = await locator.evaluate(_INSPECT_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
            if raw_kind in {"unclickable", "transparent"}:
                hidden_kind = raw_kind
    if hidden_kind is None:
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
    "resilient_fill",
    "resilient_select",
]
