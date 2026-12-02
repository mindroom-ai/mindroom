"""Lightweight post-action settling for Playwright pages."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from playwright.async_api import Page

DEFAULT_SETTLE_QUIET_MS = 100
DEFAULT_SETTLE_MAX_WAIT_MS = 750
MAX_SETTLE_MS = 2_000

_DOM_QUIET_JS = """({ quietMs, maxMs }) => new Promise((resolve) => {
  let done = false;
  let quietTimer = null;
  let observer = null;
  const finish = (reason) => {
    if (done) return;
    done = true;
    clearTimeout(quietTimer);
    clearTimeout(maxTimer);
    window.removeEventListener("DOMContentLoaded", startObserving);
    if (observer) observer.disconnect();
    resolve(reason);
  };
  const reset = () => {
    if (done) return;
    clearTimeout(quietTimer);
    quietTimer = setTimeout(() => finish("quiet"), quietMs);
  };
  function startObserving() {
    if (done) return;
    observer = new MutationObserver(() => reset());
    const root = document.documentElement || document.body;
    if (root) observer.observe(root, { childList: true, subtree: true, attributes: true, characterData: true });
    reset();
  }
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


_ABORTED_SETTLE_TASKS: set[asyncio.Task[None]] = set()


def _drop_aborted_task(task: asyncio.Task[None]) -> None:
    _ABORTED_SETTLE_TASKS.discard(task)
    if not task.cancelled():
        with suppress(Exception):
            task.exception()


def _is_aborted(should_abort: Callable[[], bool] | None, abort_event: asyncio.Event | None) -> bool:
    return (should_abort is not None and should_abort()) or (abort_event is not None and abort_event.is_set())


async def _wait_dom_quiet(
    page: Page,
    *,
    quiet_ms: int,
    max_ms: int,
    abort_event: asyncio.Event | None = None,
) -> bool:
    evaluate = getattr(page, "evaluate", None)
    if not callable(evaluate) or (abort_event is not None and abort_event.is_set()):
        return True
    timeout_s = max_ms / 1000.0 + 0.1
    if abort_event is None:
        try:
            await asyncio.wait_for(evaluate(_DOM_QUIET_JS, {"quietMs": quiet_ms, "maxMs": max_ms}), timeout=timeout_s)
        except Exception:
            return False
        return True

    async def _run_eval() -> None:
        await evaluate(_DOM_QUIET_JS, {"quietMs": quiet_ms, "maxMs": max_ms})

    eval_task = asyncio.create_task(_run_eval())
    abort_task = asyncio.create_task(abort_event.wait())
    try:
        done, _ = await asyncio.wait({eval_task, abort_task}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
    finally:
        abort_task.cancel()
        with suppress(asyncio.CancelledError):
            await abort_task
    if eval_task in done:
        return eval_task.exception() is None
    _ABORTED_SETTLE_TASKS.add(eval_task)
    eval_task.add_done_callback(_drop_aborted_task)
    eval_task.cancel()
    return abort_task in done or abort_event.is_set()


async def _settle_after_action(
    page: Page,
    *,
    inflight: set[Any],
    request_event: asyncio.Event,
    quiet_ms: int,
    max_wait_ms: int,
    should_abort: Callable[[], bool] | None = None,
    abort_event: asyncio.Event | None = None,
) -> None:
    deadline = time.monotonic() + max_wait_ms / 1000.0
    wait_load = getattr(page, "wait_for_load_state", None)
    while not _page_closed(page) and not _is_aborted(should_abort, abort_event):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if inflight:
            request_event.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(request_event.wait(), timeout=min(0.05, remaining))
            continue
        if callable(wait_load):
            with suppress(Exception):
                await wait_load("domcontentloaded", timeout=max(1, min(int(remaining * 1000), 250)))
        remaining = deadline - time.monotonic()
        if remaining <= 0 or _page_closed(page) or _is_aborted(should_abort, abort_event):
            return
        dom_quiet_ms = max(0, min(quiet_ms, int(remaining * 1000)))
        if not await _wait_dom_quiet(
            page,
            quiet_ms=dom_quiet_ms,
            max_ms=max(1, int(remaining * 1000)),
            abort_event=abort_event,
        ):
            await asyncio.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
            continue
        if not inflight or _is_aborted(should_abort, abort_event):
            return


@asynccontextmanager
async def browser_settle_scope(
    page: Page,
    *,
    quiet_ms: int = DEFAULT_SETTLE_QUIET_MS,
    max_wait_ms: int = DEFAULT_SETTLE_MAX_WAIT_MS,
    should_abort: Callable[[], bool] | None = None,
    abort_event: asyncio.Event | None = None,
) -> AsyncIterator[None]:
    """Track in-flight page requests around one action and wait for load + DOM quiet up to ``max_wait_ms``."""
    if max_wait_ms <= 0 or _page_closed(page) or not callable(getattr(page, "wait_for_load_state", None)):
        yield
        return
    inflight: set[Any] = set()
    request_event = asyncio.Event()

    def on_request(req: Any) -> None:  # noqa: ANN401 - Playwright Request
        inflight.add(req)
        request_event.set()

    def on_request_done(req: Any) -> None:  # noqa: ANN401 - Playwright Request
        inflight.discard(req)
        request_event.set()

    listeners = (("request", on_request), ("requestfinished", on_request_done), ("requestfailed", on_request_done))
    attached: list[tuple[str, Any]] = []
    if callable(getattr(page, "on", None)):
        for event_name, handler in listeners:
            with suppress(Exception):
                page.on(event_name, handler)
                attached.append((event_name, handler))
    completed = False
    try:
        yield
        completed = True
    finally:
        try:
            if completed and not _page_closed(page) and not _is_aborted(should_abort, abort_event):
                await _settle_after_action(
                    page,
                    inflight=inflight,
                    request_event=request_event,
                    quiet_ms=quiet_ms,
                    max_wait_ms=max_wait_ms,
                    should_abort=should_abort,
                    abort_event=abort_event,
                )
        finally:
            remove = getattr(page, "remove_listener", None)
            if callable(remove):
                for event_name, handler in attached:
                    with suppress(Exception):
                        remove(event_name, handler)


async def wait_for_browser_settle(
    page: Page,
    *,
    quiet_ms: int = DEFAULT_SETTLE_QUIET_MS,
    max_wait_ms: int = DEFAULT_SETTLE_MAX_WAIT_MS,
    should_abort: Callable[[], bool] | None = None,
    abort_event: asyncio.Event | None = None,
) -> None:
    """Wait for post-action load state and DOM quiet, strictly capped at ``max_wait_ms``."""
    async with browser_settle_scope(
        page,
        quiet_ms=quiet_ms,
        max_wait_ms=max_wait_ms,
        should_abort=should_abort,
        abort_event=abort_event,
    ):
        pass


__all__ = [
    "DEFAULT_SETTLE_MAX_WAIT_MS",
    "DEFAULT_SETTLE_QUIET_MS",
    "MAX_SETTLE_MS",
    "browser_settle_scope",
    "normalize_settle_ms",
    "wait_for_browser_settle",
]
