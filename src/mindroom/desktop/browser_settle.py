"""Lightweight post-action CDP settling for Chromium pages."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from playwright.async_api import Page

DEFAULT_SETTLE_QUIET_MS = 100
DEFAULT_SETTLE_MAX_WAIT_MS = 750
MAX_SETTLE_MS = 2_000
_SETTLE_LIFECYCLE_EVENTS = frozenset({"firstContentfulPaint", "load", "networkAlmostIdle", "networkIdle"})
_ACTIVITY_LIFECYCLE_EVENTS = _SETTLE_LIFECYCLE_EVENTS | frozenset({"DOMContentLoaded", "firstPaint", "commit"})

_DOM_QUIET_JS = """({ quietMs, maxMs }) => new Promise((resolve) => {
  let done = false;
  let quietTimer = null;
  let observer = null;
  const finish = (reason) => {
    if (done) return;
    done = true;
    clearTimeout(quietTimer);
    clearTimeout(maxTimer);
    if (observer) observer.disconnect();
    requestAnimationFrame(() => resolve(reason));
  };
  const reset = () => {
    clearTimeout(quietTimer);
    quietTimer = setTimeout(() => finish("quiet"), quietMs);
  };
  const startObserving = () => {
    observer = new MutationObserver(() => reset());
    const root = document.documentElement || document.body;
    if (root) observer.observe(root, { childList: true, subtree: true, attributes: true, characterData: true });
    reset();
  };
  const maxTimer = setTimeout(() => finish("cap"), maxMs);
  if (document.readyState === "loading") {
    window.addEventListener("DOMContentLoaded", startObserving, { once: true });
  } else {
    startObserving();
  }
})"""


def normalize_settle_ms(value: object) -> int:
    """Validate and cap an optional settle duration in milliseconds (``0..2000``)."""
    if value is None:
        return DEFAULT_SETTLE_MAX_WAIT_MS
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = "settle_ms must be a non-negative integer."
        raise ValueError(msg)
    return min(value, MAX_SETTLE_MS)


def _page_closed(page: Page) -> bool:
    is_closed = getattr(page, "is_closed", None)
    return bool(is_closed()) if callable(is_closed) else False


class _CDPSettleTracker:
    def __init__(self, cdp: Any) -> None:  # noqa: ANN401 - Playwright CDPSession
        self.cdp = cdp
        self.navigating = False
        self.inflight: set[str] = set()
        self.last_activity = time.monotonic()
        self._event = asyncio.Event()

    def _touch(self, _payload: object = None) -> None:
        self.last_activity = time.monotonic()
        self._event.set()

    def _on_nav_start(self, _payload: object = None) -> None:
        self.navigating = True
        self._touch()

    def _on_frame_navigated(self, payload: object = None) -> None:
        is_subframe = (
            isinstance(payload, dict)
            and isinstance(payload.get("frame"), dict)
            and bool(payload["frame"].get("parentId"))
        )
        if not is_subframe:
            self.navigating = True
        self._touch()

    def _on_load_fired(self, _payload: object = None) -> None:
        self.navigating = False
        self._touch()

    def _on_lifecycle(self, payload: object = None) -> None:
        name = payload.get("name") if isinstance(payload, dict) else None
        if name in _ACTIVITY_LIFECYCLE_EVENTS:
            self._touch()
        if name in _SETTLE_LIFECYCLE_EVENTS:
            self.navigating = False

    def _on_request_sent(self, payload: object = None) -> None:
        req_id = payload.get("requestId") if isinstance(payload, dict) else None
        if isinstance(req_id, str):
            self.inflight.add(req_id)
        self._touch()

    def _on_request_done(self, payload: object = None) -> None:
        req_id = payload.get("requestId") if isinstance(payload, dict) else None
        if isinstance(req_id, str):
            self.inflight.discard(req_id)
        self._touch()

    async def enable(self) -> None:
        for method, params in (
            ("Page.enable", None),
            ("Page.setLifecycleEventsEnabled", {"enabled": True}),
            ("Network.enable", None),
            ("Accessibility.enable", None),
        ):
            with suppress(Exception):
                await (self.cdp.send(method, params) if params is not None else self.cdp.send(method))

        for event, handler in (
            ("Page.frameStartedNavigating", self._on_nav_start),
            ("Page.frameStartedLoading", self._on_nav_start),
            ("Page.frameNavigated", self._on_frame_navigated),
            ("Page.navigatedWithinDocument", self._touch),
            ("Page.loadEventFired", self._on_load_fired),
            ("Page.lifecycleEvent", self._on_lifecycle),
            ("Network.requestWillBeSent", self._on_request_sent),
            ("Network.loadingFinished", self._on_request_done),
            ("Network.loadingFailed", self._on_request_done),
            ("Accessibility.nodesUpdated", self._touch),
            ("Accessibility.loadComplete", self._touch),
        ):
            with suppress(Exception):
                self.cdp.on(event, handler)

    async def wait(self, page: Page, *, quiet_ms: int, max_wait_ms: int) -> None:
        now = time.monotonic()
        deadline = now + max_wait_ms / 1000.0
        quiet_s = max(0, min(quiet_ms, max_wait_ms)) / 1000.0
        self.last_activity = now
        while not _page_closed(page):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if self.navigating or self.inflight:
                self._event.clear()
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._event.wait(), timeout=min(0.05, remaining))
                continue
            check_start = time.monotonic()
            dom_quiet_ms = max(0, min(quiet_ms, int(remaining * 1000)) - 16)
            dom_ok = await _wait_dom_quiet(page, quiet_ms=dom_quiet_ms, max_ms=max(1, int(remaining * 1000)))
            if not dom_ok:
                await asyncio.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                continue
            if self.navigating or self.inflight or self.last_activity > check_start:
                continue
            still_needed = quiet_s - (time.monotonic() - self.last_activity)
            if still_needed <= 0.016:
                return
            self._event.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._event.wait(),
                    timeout=min(still_needed, max(0.0, deadline - time.monotonic())),
                )
            if not self.navigating and not self.inflight and (time.monotonic() - self.last_activity) >= quiet_s - 0.016:
                return


async def _wait_dom_quiet(page: Page, *, quiet_ms: int, max_ms: int) -> bool:
    evaluate = getattr(page, "evaluate", None)
    if not callable(evaluate):
        return True
    try:
        await asyncio.wait_for(
            evaluate(_DOM_QUIET_JS, {"quietMs": quiet_ms, "maxMs": max_ms}),
            timeout=max_ms / 1000.0 + 0.1,
        )
    except Exception:
        return False
    return True


@asynccontextmanager
async def browser_settle_scope(
    page: Page,
    *,
    quiet_ms: int = DEFAULT_SETTLE_QUIET_MS,
    max_wait_ms: int = DEFAULT_SETTLE_MAX_WAIT_MS,
) -> AsyncIterator[None]:
    """Attach a short-lived CDP session around one action and settle before returning."""
    if max_wait_ms <= 0 or _page_closed(page):
        yield
        return
    tracker: _CDPSettleTracker | None = None
    context = getattr(page, "context", None)
    new_cdp = getattr(context, "new_cdp_session", None)
    if callable(new_cdp):
        with suppress(Exception):
            cdp = await asyncio.wait_for(new_cdp(page), timeout=0.5)
            tracker = _CDPSettleTracker(cdp)
            await tracker.enable()
    completed = False
    try:
        yield
        completed = True
    finally:
        try:
            if completed and not _page_closed(page):
                if tracker is not None:
                    await tracker.wait(page, quiet_ms=quiet_ms, max_wait_ms=max_wait_ms)
                elif callable(wait_load := getattr(page, "wait_for_load_state", None)):
                    with suppress(Exception):
                        await wait_load("domcontentloaded", timeout=min(max_wait_ms, 250))
                    await _wait_dom_quiet(page, quiet_ms=min(quiet_ms, max_wait_ms), max_ms=max_wait_ms)
        finally:
            if tracker is not None:
                with suppress(Exception):
                    await tracker.cdp.detach()


async def wait_for_browser_settle(
    page: Page,
    *,
    quiet_ms: int = DEFAULT_SETTLE_QUIET_MS,
    max_wait_ms: int = DEFAULT_SETTLE_MAX_WAIT_MS,
) -> None:
    """Wait for post-action navigation, paint, and DOM/AX quiet, capped at ``max_wait_ms``."""
    async with browser_settle_scope(page, quiet_ms=quiet_ms, max_wait_ms=max_wait_ms):
        pass


__all__ = [
    "DEFAULT_SETTLE_MAX_WAIT_MS",
    "DEFAULT_SETTLE_QUIET_MS",
    "MAX_SETTLE_MS",
    "browser_settle_scope",
    "normalize_settle_ms",
    "wait_for_browser_settle",
]
