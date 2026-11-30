"""Resilient single-step and declarative batch execution for browser ``act``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from mindroom.browser.page_act_schema import (
    BrowserRefError,
    best_effort_snapshot,
    capture_observation_snapshot,
    first_missing_snapshot_ref,
    is_stale_ref_error,
    resolve_act_options,
    step_raw_refs,
    validate_act_request,
)
from mindroom.browser.page_forms import resilient_click, resilient_fill, resilient_select
from mindroom.browser.page_snapshot import (
    DEFAULT_TIMEOUT_MS,
    BrowserTabState,
    clean_str,
    is_playwright_error,
    resolve_selector,
)
from mindroom.desktop.browser_settle import browser_settle_scope

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_SETTLING_ACT_KINDS = frozenset({"click", "fill", "type", "press", "select", "drag", "hover"})
_SNAPSHOT_REF_ATTACH_TIMEOUT_MS = 2_500


async def evaluate_script(tab: BrowserTabState, fn: str, selector: str | None) -> Any:  # noqa: ANN401 - JS value
    """Evaluate a JS expression or arrow function on the page or one selected element."""
    try:
        return await tab.page.evaluate(fn) if selector is None else await tab.page.eval_on_selector(selector, fn)
    except Exception as exc:
        if is_playwright_error(exc) and "Illegal return statement" in str(exc):
            msg = (
                "evaluate fn must be a JS expression (e.g. 'document.title') or arrow function "
                "(e.g. '() => { return ... }'), not a bare return statement."
            )
            raise ValueError(msg) from exc
        raise


def _attach_timeout(tab: BrowserTabState, raw_ref: str | None) -> int | None:
    return _SNAPSHOT_REF_ATTACH_TIMEOUT_MS if raw_ref is not None and raw_ref in tab.refs else None


async def _wait_ref_attached(tab: BrowserTabState, raw_ref: str | None, selector: str) -> None:
    locator = tab.page.locator(selector).first
    wait_for = getattr(locator, "wait_for", None)
    if callable(wait_for) and (timeout := _attach_timeout(tab, raw_ref)) is not None:
        await wait_for(state="attached", timeout=timeout)


async def _execute_single_act(
    tab: BrowserTabState,
    kind: str,
    request: Mapping[str, Any],
    *,
    on_close: Callable[[], None],
    snapshot_max_chars: int | None = None,
) -> dict[str, Any]:
    raw_refs = step_raw_refs(request)
    try:
        return await _dispatch_single_act(tab, kind, request, on_close=on_close)
    except Exception as exc:
        if raw_refs and is_stale_ref_error(exc):
            fresh_obs = await best_effort_snapshot(tab, max_chars=snapshot_max_chars)
            reason = f"Element ref {', '.join(repr(r) for r in raw_refs)} is stale, detached, or not found: {exc}"
            raise BrowserRefError(reason, snapshot_obs=fresh_obs) from exc
        raise


async def _dispatch_single_act(  # noqa: C901, PLR0911, PLR0912, PLR0915
    tab: BrowserTabState,
    kind: str,
    request: Mapping[str, Any],
    *,
    on_close: Callable[[], None],
) -> dict[str, Any]:
    if kind == "click":
        raw_ref = clean_str(request.get("ref"))
        selector = resolve_selector(tab, raw_ref)
        assert selector is not None
        click_kwargs: dict[str, Any] = {}
        if request.get("doubleClick") is True:
            click_kwargs["click_count"] = 2
        if (button := clean_str(request.get("button"))) is not None:
            click_kwargs["button"] = button
        if isinstance(modifiers := request.get("modifiers"), list):
            click_kwargs["modifiers"] = [str(m) for m in modifiers]
        await resilient_click(
            tab.page,
            selector,
            click_kwargs=click_kwargs,
            attach_timeout_ms=_attach_timeout(tab, raw_ref),
        )
        return {}
    if kind == "type":
        raw_ref = clean_str(request.get("ref"))
        selector = resolve_selector(tab, raw_ref)
        assert selector is not None
        text = str(request.get("text", ""))
        await resilient_fill(
            tab.page,
            selector,
            text,
            slowly=request.get("slowly") is True,
            attach_timeout_ms=_attach_timeout(tab, raw_ref),
        )
        if request.get("submit") is True:
            await tab.page.locator(selector).first.press("Enter")
        return {"text": text}
    if kind == "press":
        key = clean_str(request.get("key"))
        assert key is not None
        await tab.page.keyboard.press(key)
        return {"key": key}
    if kind == "hover":
        raw_ref = clean_str(request.get("ref"))
        selector = resolve_selector(tab, raw_ref)
        assert selector is not None
        await _wait_ref_attached(tab, raw_ref, selector)
        await tab.page.locator(selector).first.hover()
        return {}
    if kind == "drag":
        start_ref, end_ref = clean_str(request.get("startRef")), clean_str(request.get("endRef"))
        start_sel, end_sel = resolve_selector(tab, start_ref), resolve_selector(tab, end_ref)
        assert start_sel is not None
        assert end_sel is not None
        await _wait_ref_attached(tab, start_ref, start_sel)
        await _wait_ref_attached(tab, end_ref, end_sel)
        await tab.page.drag_and_drop(start_sel, end_sel)
        return {}
    if kind == "select":
        raw_ref = clean_str(request.get("ref"))
        selector = resolve_selector(tab, raw_ref)
        values = request.get("values")
        assert selector is not None
        assert isinstance(values, list)
        await resilient_select(
            tab.page,
            selector,
            [str(v) for v in values],
            attach_timeout_ms=_attach_timeout(tab, raw_ref),
        )
        return {"values": values}
    if kind == "fill":
        fields = request.get("fields")
        assert isinstance(fields, list)
        updated: list[dict[str, str]] = []
        for item in fields:
            if not isinstance(item, dict):
                continue
            raw_ref = clean_str(item.get("ref")) or clean_str(item.get("selector"))
            selector = resolve_selector(tab, raw_ref)
            if selector is None:
                continue
            value = str(item.get("value", ""))
            await resilient_fill(tab.page, selector, value, attach_timeout_ms=_attach_timeout(tab, raw_ref))
            updated.append({"selector": selector, "value": value})
        return {"fields": updated}
    if kind == "resize":
        width, height = request["width"], request["height"]
        await tab.page.set_viewport_size({"height": height, "width": width})
        return {"width": width, "height": height}
    if kind == "wait":
        time_ms = request.get("timeMs")
        text = clean_str(request.get("text"))
        text_gone = clean_str(request.get("textGone"))
        if isinstance(time_ms, int) and not isinstance(time_ms, bool) and time_ms >= 0:
            await tab.page.wait_for_timeout(time_ms)
        elif text is not None:
            await tab.page.wait_for_selector(f"text={text}", state="visible", timeout=DEFAULT_TIMEOUT_MS)
        elif text_gone is not None:
            await tab.page.wait_for_selector(f"text={text_gone}", state="detached", timeout=DEFAULT_TIMEOUT_MS)
        else:
            await tab.page.wait_for_timeout(500)
        return {}
    if kind == "evaluate":
        fn = clean_str(request.get("fn"))
        assert fn is not None
        return {"result": await evaluate_script(tab, fn, resolve_selector(tab, clean_str(request.get("ref"))))}
    assert kind == "close"
    await tab.page.close()
    on_close()
    return {}


async def _execute_batch(
    tab: BrowserTabState,
    steps: list[dict[str, Any]],
    *,
    on_close: Callable[[], None],
    settle_ms: int,
    snapshot_max_chars: int | None,
) -> tuple[bool, dict[str, Any]]:
    has_mutating = any(clean_str(step.get("kind")) in _SETTLING_ACT_KINDS for step in steps)
    completed: list[dict[str, Any]] = []
    failed: tuple[int, str, Exception] | None = None
    async with browser_settle_scope(tab.page, max_wait_ms=settle_ms if has_mutating else 0):
        for index, step in enumerate(steps):
            step_kind = clean_str(step.get("kind"))
            assert step_kind is not None
            try:
                step_extra = await _execute_single_act(
                    tab,
                    step_kind,
                    step,
                    on_close=on_close,
                    snapshot_max_chars=snapshot_max_chars,
                )
            except Exception as exc:
                failed = (index, step_kind, exc)
                break
            completed.append({"index": index, "kind": step_kind, **step_extra})
    if failed is not None:
        fail_idx, fail_kind, fail_exc = failed
        fresh_obs = (
            fail_exc.snapshot_obs
            if isinstance(fail_exc, BrowserRefError) and fail_exc.snapshot_obs is not None
            else await best_effort_snapshot(tab, max_chars=snapshot_max_chars)
        )
        err_detail = fail_exc.reason if isinstance(fail_exc, BrowserRefError) else str(fail_exc)
        extra: dict[str, Any] = {
            "status": "error",
            "steps": completed,
            "completedSteps": len(completed),
            "totalSteps": len(steps),
            "failedStep": {"index": fail_idx, "kind": fail_kind, "error": err_detail},
            "error": f"batch step {fail_idx} ({fail_kind}) failed: {err_detail}",
        }
        if fresh_obs is not None:
            extra.update(fresh_obs)
        return False, extra
    return True, {"steps": completed, "completedSteps": len(completed), "totalSteps": len(steps)}


async def execute_act(
    tab: BrowserTabState,
    request: Mapping[str, Any],
    *,
    on_close: Callable[[], None],
    observation: str | None = None,
    settle_ms: int | None = None,
    snapshot_max_chars: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate and execute one ``act`` request (including ``batch``) with settle and optional snapshot."""
    kind = validate_act_request(tab, request)
    resolved_obs, resolved_settle = resolve_act_options(request, observation=observation, settle_ms=settle_ms)
    if (missing_ref := first_missing_snapshot_ref(tab, request)) is not None:
        fresh_obs = await best_effort_snapshot(tab, max_chars=snapshot_max_chars)
        msg = f"Element ref {missing_ref!r} is stale or unknown in the current snapshot."
        raise BrowserRefError(msg, snapshot_obs=fresh_obs)

    if kind == "batch":
        ok, extra = await _execute_batch(
            tab,
            cast("list[dict[str, Any]]", request["steps"]),
            on_close=on_close,
            settle_ms=resolved_settle,
            snapshot_max_chars=snapshot_max_chars,
        )
        if not ok:
            return kind, extra
    elif kind in _SETTLING_ACT_KINDS and resolved_settle > 0:
        async with browser_settle_scope(tab.page, max_wait_ms=resolved_settle):
            extra = await _execute_single_act(
                tab,
                kind,
                request,
                on_close=on_close,
                snapshot_max_chars=snapshot_max_chars,
            )
    else:
        extra = await _execute_single_act(
            tab,
            kind,
            request,
            on_close=on_close,
            snapshot_max_chars=snapshot_max_chars,
        )

    if (
        resolved_obs == "snapshot"
        and kind != "close"
        and (obs := await capture_observation_snapshot(tab, max_chars=snapshot_max_chars)) is not None
    ):
        extra.update(obs)
    return kind, extra


__all__ = [
    "evaluate_script",
    "execute_act",
]
