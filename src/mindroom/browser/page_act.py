"""Resilient single-step and declarative batch execution for browser ``act``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from mindroom.browser.browser_settle import browser_settle_scope
from mindroom.browser.cdp_targeting import (
    cdp_evaluate,
    dispatch_click,
    dispatch_drag,
    dispatch_fill,
    dispatch_hover,
    dispatch_select,
    dispatch_type,
)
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
from mindroom.browser.page_forms import (
    resilient_click,
    resilient_drag,
    resilient_fill,
    resilient_hover,
    resilient_select,
)
from mindroom.browser.page_snapshot import (
    DEFAULT_TIMEOUT_MS,
    BrowserTabState,
    clean_str,
    is_playwright_error,
    resolve_ref,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.browser.cdp_targeting import ResolvedRef

_SETTLING_ACT_KINDS = frozenset({"click", "fill", "type", "press", "select", "drag", "hover"})


async def evaluate_script(
    tab: BrowserTabState,
    fn: str,
    selector: str | None,
    *,
    target: ResolvedRef | None = None,
) -> Any:  # noqa: ANN401 - JS value
    """Evaluate a JS expression or arrow function on the page or one selected element."""
    try:
        if target is not None and target.needs_cdp_targeting:
            return await cdp_evaluate(tab.page, target, fn)
        return await tab.page.evaluate(fn) if selector is None else await tab.page.eval_on_selector(selector, fn)
    except Exception as exc:
        if is_playwright_error(exc) and "Illegal return statement" in str(exc):
            msg = (
                "evaluate fn must be a JS expression (e.g. 'document.title') or arrow function "
                "(e.g. '() => { return ... }'), not a bare return statement."
            )
            raise ValueError(msg) from exc
        raise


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


async def _dispatch_click_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    target = resolve_ref(tab, clean_str(request.get("ref")))
    assert target is not None
    if target.needs_cdp_targeting:
        await dispatch_click(tab.page, target, request)
        return {}
    assert target.selector is not None
    click_kwargs: dict[str, Any] = {}
    if request.get("doubleClick") is True:
        click_kwargs["click_count"] = 2
    if (button := clean_str(request.get("button"))) is not None:
        click_kwargs["button"] = button
    if isinstance(modifiers := request.get("modifiers"), list):
        click_kwargs["modifiers"] = [str(m) for m in modifiers]
    await resilient_click(tab.page, target.selector, click_kwargs=click_kwargs)
    return {}


async def _dispatch_type_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    target = resolve_ref(tab, clean_str(request.get("ref")))
    assert target is not None
    text = str(request.get("text", ""))
    slowly = request.get("slowly") is True
    submit = request.get("submit") is True
    if target.needs_cdp_targeting:
        await dispatch_type(tab.page, target, text=text, slowly=slowly, submit=submit)
        return {"text": text}
    assert target.selector is not None
    await resilient_fill(tab.page, target.selector, text, slowly=slowly)
    if submit:
        await tab.page.locator(target.selector).first.press("Enter")
    return {"text": text}


async def _dispatch_fill_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    fields = request.get("fields")
    assert isinstance(fields, list)
    updated: list[dict[str, str]] = []
    for item in fields:
        assert isinstance(item, dict)
        raw_ref = clean_str(item.get("ref")) or clean_str(item.get("selector"))
        target = resolve_ref(tab, raw_ref)
        assert target is not None
        value = str(item.get("value", ""))
        if target.needs_cdp_targeting:
            await dispatch_fill(tab.page, target, value)
        else:
            assert target.selector is not None
            await resilient_fill(tab.page, target.selector, value)
        updated.append({"selector": target.display_target, "value": value})
    return {"fields": updated}


async def _dispatch_hover_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    target = resolve_ref(tab, clean_str(request.get("ref")))
    assert target is not None
    if target.needs_cdp_targeting:
        await dispatch_hover(tab.page, target)
    else:
        assert target.selector is not None
        await resilient_hover(tab.page, target.selector)
    return {}


async def _dispatch_drag_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    start = resolve_ref(tab, clean_str(request.get("startRef")))
    end = resolve_ref(tab, clean_str(request.get("endRef")))
    assert start is not None
    assert end is not None
    if start.needs_cdp_targeting or end.needs_cdp_targeting:
        await dispatch_drag(tab.page, start, end)
    else:
        assert start.selector is not None
        assert end.selector is not None
        await resilient_drag(tab.page, start.selector, end.selector)
    return {}


async def _dispatch_single_act(  # noqa: C901, PLR0911, PLR0912
    tab: BrowserTabState,
    kind: str,
    request: Mapping[str, Any],
    *,
    on_close: Callable[[], None],
) -> dict[str, Any]:
    if kind == "click":
        return await _dispatch_click_act(tab, request)
    if kind == "type":
        return await _dispatch_type_act(tab, request)
    if kind == "press":
        key = clean_str(request.get("key"))
        assert key is not None
        await tab.page.keyboard.press(key)
        return {"key": key}
    if kind == "hover":
        return await _dispatch_hover_act(tab, request)
    if kind == "drag":
        return await _dispatch_drag_act(tab, request)
    if kind == "select":
        target = resolve_ref(tab, clean_str(request.get("ref")))
        values = request.get("values")
        assert target is not None
        assert isinstance(values, list)
        str_values = [str(v) for v in values]
        if target.needs_cdp_targeting:
            await dispatch_select(tab.page, target, str_values)
        else:
            assert target.selector is not None
            await resilient_select(tab.page, target.selector, str_values)
        return {"values": values}
    if kind == "fill":
        return await _dispatch_fill_act(tab, request)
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
        target = resolve_ref(tab, clean_str(request.get("ref")))
        return {
            "result": await evaluate_script(tab, fn, target.selector if target is not None else None, target=target),
        }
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

    if resolved_obs == "snapshot" and kind != "close":
        try:
            obs = await capture_observation_snapshot(tab, max_chars=snapshot_max_chars)
        except Exception as exc:
            extra["snapshotError"] = str(exc) or type(exc).__name__
        else:
            if obs is not None:
                extra.update(obs)
    return kind, extra


__all__ = [
    "evaluate_script",
    "execute_act",
]
