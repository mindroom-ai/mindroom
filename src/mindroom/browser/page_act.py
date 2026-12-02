"""Resilient single-step and declarative batch execution for browser ``act``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom.browser.browser_settle import browser_settle_scope
from mindroom.browser.cdp_targeting import (
    cdp_evaluate,
    dispatch_click,
    dispatch_drag,
    dispatch_fill,
    dispatch_hover,
    dispatch_scroll,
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
from mindroom.browser.page_forms import resilient_fill, resilient_select
from mindroom.browser.page_snapshot import (
    DEFAULT_TIMEOUT_MS,
    ActiveDialog,
    BrowserTabState,
    clean_str,
    close_tab_page,
    is_playwright_error,
    resolve_active_dialog,
    resolve_ref,
    run_interruptible_by_dialog,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.browser.cdp_targeting import ResolvedRef

_SETTLING_ACT_KINDS = frozenset({"click", "fill", "type", "press", "select", "drag", "hover", "scroll"})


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
            return await cdp_evaluate(tab.page, target, fn, warm_cdp=tab.cdp_session)
        return await tab.page.evaluate(fn) if selector is None else await tab.page.eval_on_selector(selector, fn)
    except Exception as exc:
        if is_playwright_error(exc) and "Illegal return statement" in str(exc):
            msg = (
                "evaluate fn must be a JS expression (e.g. 'document.title') or arrow function "
                "(e.g. '() => { return ... }'), not a bare return statement."
            )
            raise ValueError(msg) from exc
        raise


_DIALOG_ACCEPT_KEYS = frozenset({"enter", "return", "numpadenter"})
_DIALOG_DISMISS_KEYS = frozenset({"escape", "esc"})


async def _dialog_ref_error(tab: BrowserTabState, reason: str, *, snapshot_max_chars: int | None) -> BrowserRefError:
    return BrowserRefError(reason, snapshot_obs=await best_effort_snapshot(tab, max_chars=snapshot_max_chars))


async def _resolve_dialog_step(
    tab: BrowserTabState,
    *,
    accept: bool,
    prompt_text: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resolved = await resolve_active_dialog(tab, accept=accept, prompt_text=prompt_text)
    return {**(extra or {}), "dialogResolved": True, "dialogAccepted": accept, "dialogType": resolved.dialog_type}


async def _require_dialog_target(
    tab: BrowserTabState,
    raw_ref: str | None,
    *,
    prompt_only: bool,
    reason_prefix: str,
    snapshot_max_chars: int | None,
) -> ResolvedRef:
    target = resolve_ref(tab, raw_ref)
    ok = target is not None and (
        target.dialog_action == "prompt_input" if prompt_only else target.dialog_action is not None
    )
    if not ok:
        raise await _dialog_ref_error(tab, f"{reason_prefix} {raw_ref!r}.", snapshot_max_chars=snapshot_max_chars)
    assert target is not None
    return target


async def _dispatch_dialog_fill(
    tab: BrowserTabState,
    active: ActiveDialog,
    fields: list[dict[str, Any]],
    *,
    snapshot_max_chars: int | None,
) -> dict[str, Any]:
    items: list[tuple[ResolvedRef, str]] = []
    for item in fields:
        raw_ref = clean_str(item.get("ref")) or clean_str(item.get("selector"))
        target = await _require_dialog_target(
            tab,
            raw_ref,
            prompt_only=True,
            reason_prefix=f"Active JavaScript {active.dialog_type} dialog does not accept fill on",
            snapshot_max_chars=snapshot_max_chars,
        )
        items.append((target, str(item.get("value", ""))))
    for _, value in items:
        active.staged_prompt_text = value
    return {"fields": [{"selector": t.display_target, "value": v} for t, v in items]}


async def _dispatch_active_dialog_act(
    tab: BrowserTabState,
    kind: str,
    request: Mapping[str, Any],
    *,
    snapshot_max_chars: int | None,
) -> dict[str, Any]:
    active = tab.active_dialog
    assert active is not None
    if kind == "click":
        target = await _require_dialog_target(
            tab,
            clean_str(request.get("ref")),
            prompt_only=False,
            reason_prefix=f"Active JavaScript {active.dialog_type} dialog blocks non-dialog ref",
            snapshot_max_chars=snapshot_max_chars,
        )
        if target.dialog_action == "prompt_input":
            return {}
        return await _resolve_dialog_step(tab, accept=target.dialog_action == "accept")
    if kind == "type":
        await _require_dialog_target(
            tab,
            clean_str(request.get("ref")),
            prompt_only=True,
            reason_prefix=f"Active JavaScript {active.dialog_type} dialog does not accept typing on",
            snapshot_max_chars=snapshot_max_chars,
        )
        text = str(request.get("text", ""))
        active.staged_prompt_text = text
        if request.get("submit") is True:
            return await _resolve_dialog_step(tab, accept=True, prompt_text=text, extra={"text": text})
        return {"text": text}
    if kind == "fill":
        return await _dispatch_dialog_fill(
            tab,
            active,
            cast("list[dict[str, Any]]", request["fields"]),
            snapshot_max_chars=snapshot_max_chars,
        )
    if kind == "press":
        key = clean_str(request.get("key"))
        assert key is not None
        if key.lower() in _DIALOG_ACCEPT_KEYS | _DIALOG_DISMISS_KEYS:
            return await _resolve_dialog_step(tab, accept=key.lower() in _DIALOG_ACCEPT_KEYS, extra={"key": key})
        raise await _dialog_ref_error(
            tab,
            f"Active JavaScript {active.dialog_type} dialog blocks key {key!r}; press Enter or Escape.",
            snapshot_max_chars=snapshot_max_chars,
        )
    raise await _dialog_ref_error(
        tab,
        f"Active JavaScript {active.dialog_type} dialog blocks action {kind!r}; resolve it first.",
        snapshot_max_chars=snapshot_max_chars,
    )


async def _execute_single_act(
    tab: BrowserTabState,
    kind: str,
    request: Mapping[str, Any],
    *,
    on_close: Callable[[], None],
    snapshot_max_chars: int | None = None,
) -> dict[str, Any]:
    if kind == "close":
        await close_tab_page(tab)
        on_close()
        return {}
    if tab.active_dialog is not None:
        return await _dispatch_active_dialog_act(tab, kind, request, snapshot_max_chars=snapshot_max_chars)
    raw_refs = step_raw_refs(request)
    for ref in raw_refs:
        if (target := resolve_ref(tab, ref)) is not None and target.dialog_action is not None:
            raise await _dialog_ref_error(
                tab,
                f"Dialog ref {ref!r} is stale because no JavaScript dialog is currently open.",
                snapshot_max_chars=snapshot_max_chars,
            )
    try:
        result, interrupted = await run_interruptible_by_dialog(
            tab,
            _dispatch_single_act(tab, kind, request),
        )
    except Exception as exc:
        if raw_refs and is_stale_ref_error(exc):
            fresh_obs = await best_effort_snapshot(tab, max_chars=snapshot_max_chars)
            reason = f"Element ref {', '.join(repr(r) for r in raw_refs)} is stale, detached, or not found: {exc}"
            raise BrowserRefError(reason, snapshot_obs=fresh_obs) from exc
        raise
    if interrupted is not None:
        return {**(result or {}), "interruptedByDialog": True, "dialog": interrupted.to_payload()}
    assert result is not None
    return result


async def _dispatch_click_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    target = resolve_ref(tab, clean_str(request.get("ref")))
    assert target is not None
    await dispatch_click(tab.page, target, request, warm_cdp=tab.cdp_session)
    return {}


async def _dispatch_type_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    target = resolve_ref(tab, clean_str(request.get("ref")))
    assert target is not None
    text = str(request.get("text", ""))
    slowly = request.get("slowly") is True
    submit = request.get("submit") is True
    if target.needs_cdp_targeting:
        await dispatch_type(tab.page, target, text=text, slowly=slowly, submit=submit, warm_cdp=tab.cdp_session)
        return {"text": text}
    assert target.selector is not None
    await resilient_fill(tab.page, target.selector, text, slowly=slowly)
    if submit:
        await tab.page.locator(target.selector).first.press("Enter")
    return {"text": text}


async def _dispatch_wait_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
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


async def _dispatch_scroll_act(tab: BrowserTabState, request: Mapping[str, Any]) -> dict[str, Any]:
    direction = cast("Literal['up', 'down', 'left', 'right']", clean_str(request.get("direction")))
    raw_pages = request.get("pages")
    pages = float(raw_pages) if raw_pages is not None else 1.0
    target = resolve_ref(tab, clean_str(request.get("ref")))
    return await dispatch_scroll(tab.page, target, direction=direction, pages=pages, warm_cdp=tab.cdp_session)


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
            await dispatch_fill(tab.page, target, value, warm_cdp=tab.cdp_session)
        else:
            assert target.selector is not None
            await resilient_fill(tab.page, target.selector, value)
        updated.append({"selector": target.display_target, "value": value})
    return {"fields": updated}


async def _dispatch_single_act(  # noqa: C901, PLR0911
    tab: BrowserTabState,
    kind: str,
    request: Mapping[str, Any],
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
        target = resolve_ref(tab, clean_str(request.get("ref")))
        assert target is not None
        await dispatch_hover(tab.page, target, warm_cdp=tab.cdp_session)
        return {}
    if kind == "drag":
        start = resolve_ref(tab, clean_str(request.get("startRef")))
        end = resolve_ref(tab, clean_str(request.get("endRef")))
        assert start is not None
        assert end is not None
        await dispatch_drag(tab.page, start, end, warm_cdp=tab.cdp_session)
        return {}
    if kind == "select":
        target = resolve_ref(tab, clean_str(request.get("ref")))
        values = request.get("values")
        assert target is not None
        assert isinstance(values, list)
        str_values = [str(v) for v in values]
        if target.needs_cdp_targeting:
            await dispatch_select(tab.page, target, str_values, warm_cdp=tab.cdp_session)
        else:
            assert target.selector is not None
            await resilient_select(tab.page, target.selector, str_values)
        return {"values": values}
    if kind == "fill":
        return await _dispatch_fill_act(tab, request)
    if kind == "scroll":
        return await _dispatch_scroll_act(tab, request)
    if kind == "resize":
        width, height = request["width"], request["height"]
        await tab.page.set_viewport_size({"height": height, "width": width})
        return {"width": width, "height": height}
    if kind == "wait":
        return await _dispatch_wait_act(tab, request)
    assert kind == "evaluate"
    fn = clean_str(request.get("fn"))
    assert fn is not None
    target = resolve_ref(tab, clean_str(request.get("ref")))
    return {"result": await evaluate_script(tab, fn, target.selector if target is not None else None, target=target)}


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
    interrupted_dialog: ActiveDialog | None = None
    async with browser_settle_scope(
        tab.page,
        max_wait_ms=settle_ms if has_mutating else 0,
        should_abort=lambda: tab.active_dialog is not None,
        abort_event=tab.dialog_opened_event,
    ):
        for index, step in enumerate(steps):
            step_kind = clean_str(step.get("kind"))
            assert step_kind is not None
            prior_dialog = tab.active_dialog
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
            new_dialog = tab.active_dialog
            was_interrupted = step_extra.get("interruptedByDialog") is True
            if (new_dialog is not None and new_dialog is not prior_dialog) or was_interrupted:
                interrupted_dialog = new_dialog
                if new_dialog is not None:
                    step_extra = {**step_extra, "interruptedByDialog": True, "dialog": new_dialog.to_payload()}
                completed.append({"index": index, "kind": step_kind, **step_extra})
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
    result_extra: dict[str, Any] = {"steps": completed, "completedSteps": len(completed), "totalSteps": len(steps)}
    if interrupted_dialog is not None:
        result_extra.update(interruptedByDialog=True, dialog=interrupted_dialog.to_payload())
    return True, result_extra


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

    prior_dialog = tab.active_dialog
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
        async with browser_settle_scope(
            tab.page,
            max_wait_ms=resolved_settle,
            should_abort=lambda: tab.active_dialog is not None,
            abort_event=tab.dialog_opened_event,
        ):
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

    if tab.active_dialog is not None and tab.active_dialog is not prior_dialog:
        extra.update(interruptedByDialog=True, dialog=tab.active_dialog.to_payload())
    if (resolved_obs == "snapshot" or extra.get("interruptedByDialog") is True) and kind != "close":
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
