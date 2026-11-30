"""Resilient Playwright form interaction helpers for modern web apps."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from playwright.async_api import Page

_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS = 1_000

_IS_HIDDEN_TOGGLE_JS = """(el) => {
  const tag = el.tagName.toLowerCase();
  const type = (el.getAttribute("type") || "").toLowerCase();
  if (tag !== "input" || (type !== "checkbox" && type !== "radio")) return false;
  if (!el.isConnected || el.disabled || el.getAttribute("aria-disabled") === "true") return false;
  const style = window.getComputedStyle(el);
  const rect = el.getBoundingClientRect();
  return style.display === "none" || style.visibility === "hidden"
    || Number.parseFloat(style.opacity) === 0 || rect.width <= 1 || rect.height <= 1
    || style.clip === "rect(0px, 0px, 0px, 0px)" || style.clipPath === "inset(50%)";
}"""

_ACTIVATE_HIDDEN_TOGGLE_JS = """(el) => {
  const tag = el.tagName.toLowerCase();
  const type = (el.getAttribute("type") || "").toLowerCase();
  if (tag !== "input" || (type !== "checkbox" && type !== "radio")) return false;
  if (!el.isConnected || el.disabled || el.getAttribute("aria-disabled") === "true") return false;
  const label = (el.labels && el.labels[0])
    || (el.id ? document.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null)
    || el.closest("label");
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

_CONTENTEDITABLE_FALLBACK_JS = """(el, nextValue) => {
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
  if (el.dispatchEvent(beforeEv)) {
    try { document.execCommand("insertText", false, nextValue); } catch {}
  }
  el.removeEventListener("input", onInput);
  if (!inputFired) {
    el.dispatchEvent(new InputEvent("input", {
      inputType: "insertText", data: nextValue, bubbles: true, composed: true,
    }));
  }
  return true;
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


async def resilient_click(
    page: Page,
    selector: str,
    *,
    click_kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Click ``selector``, falling back safely only for visually hidden enabled checkboxes/radios."""
    locator = page.locator(selector).first
    kwargs = dict(click_kwargs or {})
    if not callable(getattr(locator, "evaluate", None)):
        await locator.click(**kwargs)
        return
    is_hidden_toggle = False
    if callable(getattr(locator, "count", None)) and await locator.count() > 0:
        with suppress(Exception):
            is_hidden_toggle = bool(
                await locator.evaluate(_IS_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS),
            )
    if not is_hidden_toggle:
        await locator.click(**kwargs)
        return
    try:
        await locator.click(**kwargs, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS)
    except Exception:
        if await locator.evaluate(_ACTIVATE_HIDDEN_TOGGLE_JS, timeout=_HIDDEN_TOGGLE_PROBE_TIMEOUT_MS) is True:
            return
        raise


async def _fill_contenteditable(locator: Any, value: str, *, before_value: str) -> None:  # noqa: ANN401 - Playwright Locator
    try:
        await locator.fill(value)
    except Exception as exc:
        if "is not an <input>, <textarea> or [contenteditable]" not in str(exc):
            raise
        await locator.evaluate(_CONTENTEDITABLE_FALLBACK_JS, value)
        return
    after_value = await locator.evaluate("el => el.innerText ?? el.textContent ?? ''")
    if after_value == before_value and before_value != value:
        await locator.evaluate(_CONTENTEDITABLE_FALLBACK_JS, value)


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
