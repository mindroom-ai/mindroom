"""Resilient Playwright form interaction helpers for modern web apps."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from playwright.async_api import Page

_INTERCEPT_MARKERS = ("intercepts pointer events", "not visible", "outside of the viewport")
_DEFAULT_ACTION_TIMEOUT_MS = 3_000

_INSPECT_CLICK_JS = """(el) => {
  const tag = el.tagName.toLowerCase();
  const type = (el.getAttribute("type") || "").toLowerCase();
  const style = window.getComputedStyle(el);
  const rect = el.getBoundingClientRect();
  const disabled = Boolean(el.disabled) || el.getAttribute("aria-disabled") === "true";
  const srHidden = style.display === "none" || style.visibility === "hidden"
    || Number.parseFloat(style.opacity) === 0 || rect.width <= 1 || rect.height <= 1
    || style.clip === "rect(0px, 0px, 0px, 0px)" || style.clipPath === "inset(50%)";
  if (tag === "input" && (type === "checkbox" || type === "radio") && srHidden && !disabled) {
    const label = (el.labels && el.labels[0])
      || (el.id ? document.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null)
      || el.closest("label");
    if (label) {
      label.scrollIntoView({ block: "center", inline: "center" });
      const lr = label.getBoundingClientRect();
      if (lr.width > 0 && lr.height > 0) {
        return {
          mode: "label",
          inputType: type,
          x: lr.left + lr.width / 2,
          y: lr.top + lr.height / 2,
          checked: Boolean(el.checked),
        };
      }
    }
  }
  return { mode: "native" };
}"""

_PROGRAMMATIC_CLICK_JS = """(el, isDouble) => {
  if (!el.isConnected || el.disabled || el.getAttribute("aria-disabled") === "true") return false;
  el.scrollIntoView({ block: "center", inline: "center" });
  const style = window.getComputedStyle(el);
  const rect = el.getBoundingClientRect();
  if (style.display === "none" || style.visibility === "hidden"
    || Number.parseFloat(style.opacity) === 0 || rect.width <= 0 || rect.height <= 0) return false;
  const topEl = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
  if (topEl && topEl !== el && !el.contains(topEl)
    && topEl.closest('dialog[open], [role="dialog"], [role="alertdialog"], [aria-modal="true"]')) return false;
  el.click();
  if (isDouble) el.dispatchEvent(new MouseEvent("dblclick", { bubbles: true, cancelable: true }));
  return true;
}"""

_INSPECT_FILL_JS = """(el) => ({
  contenteditable: Boolean(el.isContentEditable) || el.hasAttribute("contenteditable"),
  isInput: el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement,
})"""

_CONTENTEDITABLE_JS = """(el, nextValue) => {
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
    let ok = false;
    try { ok = document.execCommand("insertText", false, nextValue); } catch {}
    if (!ok || (el.textContent ?? "") !== nextValue) el.textContent = nextValue;
  }
  el.removeEventListener("input", onInput);
  if (!inputFired) {
    el.dispatchEvent(new InputEvent("input", {
      inputType: "insertText", data: nextValue, bubbles: true, composed: true,
    }));
  }
  const current = el.textContent ?? "";
  return { ok: current === nextValue, value: current };
}"""

_NATIVE_SETTER_JS = """(el, nextValue) => {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype
    : el instanceof HTMLInputElement ? HTMLInputElement.prototype : null;
  if (!proto) return { ok: false };
  const desc = Object.getOwnPropertyDescriptor(proto, "value");
  if (!desc || typeof desc.set !== "function") return { ok: false };
  el.focus();
  desc.set.call(el, nextValue);
  el.dispatchEvent(new Event("input", { bubbles: true, composed: true }));
  el.dispatchEvent(new Event("change", { bubbles: true, composed: true }));
  return { ok: el.value === nextValue, value: el.value };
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
    attach_timeout_ms: int | None = None,
) -> None:
    """Click ``selector`` with ``<label>`` fallback for hidden checkboxes/radios and overlay fallback."""
    locator = page.locator(selector).first
    kwargs = dict(click_kwargs or {})
    if not callable(getattr(locator, "evaluate", None)):
        await locator.click(**kwargs)
        return
    timeout = attach_timeout_ms if attach_timeout_ms is not None else _DEFAULT_ACTION_TIMEOUT_MS
    info = await locator.evaluate(_INSPECT_CLICK_JS, timeout=timeout)
    if isinstance(info, dict) and info.get("mode") == "label":
        mouse_kwargs = {k: v for k, v in kwargs.items() if k in {"button", "click_count"}}
        await page.mouse.click(float(info["x"]), float(info["y"]), **mouse_kwargs)
        expects_change = info.get("inputType") == "checkbox" or not info.get("checked")
        if expects_change and await locator.evaluate("el => Boolean(el.checked)") == info.get("checked"):
            await locator.evaluate("el => { el.click(); }")
        return
    try:
        await locator.click(**kwargs, timeout=_DEFAULT_ACTION_TIMEOUT_MS)
    except Exception as exc:
        can_programmatic = kwargs.get("button", "left") == "left" and not kwargs.get("modifiers")
        if not can_programmatic or not any(marker in str(exc).lower() for marker in _INTERCEPT_MARKERS):
            raise
        if await locator.evaluate(_PROGRAMMATIC_CLICK_JS, kwargs.get("click_count") == 2) is True:
            return
        raise


async def _fill_input_with_native_fallback(
    locator: Any,  # noqa: ANN401 - Playwright Locator
    selector: str,
    value: str,
    *,
    slowly: bool,
    is_input: bool,
) -> None:
    fill_err: Exception | None = None
    try:
        if slowly:
            await locator.type(value, delay=75, timeout=max(_DEFAULT_ACTION_TIMEOUT_MS, len(value) * 100 + 2_000))
        else:
            await locator.fill(value, timeout=_DEFAULT_ACTION_TIMEOUT_MS)
    except Exception as exc:
        if not is_input:
            raise
        fill_err = exc
    if not is_input:
        return
    if fill_err is None and await locator.evaluate("(el, expected) => el.value === expected", value) is True:
        return
    res = await locator.evaluate(_NATIVE_SETTER_JS, value)
    if isinstance(res, dict) and res.get("ok") is True:
        return
    if fill_err is not None:
        raise fill_err
    msg = f"Controlled input {selector!r} did not retain filled value."
    raise ValueError(msg)


async def resilient_fill(
    page: Page,
    selector: str,
    value: str,
    *,
    slowly: bool = False,
    attach_timeout_ms: int | None = None,
) -> None:
    """Fill or type ``value`` into ``selector``, supporting ``contenteditable`` and controlled inputs."""
    locator = page.locator(selector).first
    if not callable(getattr(locator, "evaluate", None)):
        await (locator.type(value, delay=75) if slowly else locator.fill(value))
        return
    timeout = attach_timeout_ms if attach_timeout_ms is not None else _DEFAULT_ACTION_TIMEOUT_MS
    probe = await locator.evaluate(_INSPECT_FILL_JS, timeout=timeout)
    if isinstance(probe, dict) and probe.get("contenteditable"):
        res = await locator.evaluate(_CONTENTEDITABLE_JS, value)
        if isinstance(res, dict) and not res.get("ok"):
            msg = f"Failed to retain contenteditable text on {selector!r}."
            raise ValueError(msg)
        return
    await _fill_input_with_native_fallback(
        locator,
        selector,
        value,
        slowly=slowly,
        is_input=isinstance(probe, dict) and bool(probe.get("isInput")),
    )


async def resilient_select(
    page: Page,
    selector: str,
    values: list[str],
    *,
    attach_timeout_ms: int | None = None,
) -> None:
    """Blur any ``:open`` ``<select>`` before selecting ``values`` on ``selector``."""
    locator = page.locator(selector).first
    if not callable(getattr(locator, "evaluate", None)):
        await page.select_option(selector, values)
        return
    with suppress(Exception):
        await page.evaluate(_BLUR_OPEN_SELECT_JS)
    await locator.wait_for(
        state="attached",
        timeout=attach_timeout_ms if attach_timeout_ms is not None else _DEFAULT_ACTION_TIMEOUT_MS,
    )
    await page.select_option(selector, values, timeout=_DEFAULT_ACTION_TIMEOUT_MS)


__all__ = [
    "resilient_click",
    "resilient_fill",
    "resilient_select",
]
