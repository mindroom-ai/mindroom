"""Page and tab action dispatch helpers for ``_LocalPlaywrightDesktopBrowser``."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Protocol, cast

from mindroom.background_tasks import run_blocking_or_compensate, run_blocking_until_complete
from mindroom.browser import browser_settle, cdp_session, page_act, page_act_schema, page_forms, page_snapshot
from mindroom.browser import page_controller as pc
from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, check_browser_input
from mindroom.desktop.browser_contract import (
    BROWSER_OUTCOME_UNKNOWN_WARNING,
    MAX_RESULT_CHARS,
    BrowserProviderResult,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    browser_act_target,
    fit_result_text,
    optional_browser_bool,
    optional_browser_nonnegative_int,
    optional_browser_positive_int,
    optional_browser_str,
    reject_unexpected_browser_params,
    required_browser_str,
    truncate_result_text,
    validated_browser_image,
)
from mindroom.desktop.filesystem import DesktopFilesystem, DesktopFilesystemError
from mindroom.desktop.local_browser_runtime import bound_json_value, bound_list_entries, write_pdf_artifact

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from playwright.async_api import Page

_OPEN_ALLOWED_PARAMS = frozenset({"targetUrl", "observation", "focus", "settle_ms", "settleMs"})
_NAVIGATE_ALLOWED_PARAMS = frozenset({"targetUrl", "targetId", "observation", "settle_ms", "settleMs"})
_ACT_ALLOWED_PARAMS = frozenset({"request", "targetId", "observation", "settle_ms", "settleMs"})
_SNAPSHOT_ALLOWED_PARAMS = frozenset(
    {
        "targetId",
        "selector",
        "depth",
        "maxChars",
        "limit",
        "snapshotFormat",
        "interactive",
        "compact",
        "mode",
        "refs",
        "diff",
    },
)
_SCREENSHOT_ALLOWED_PARAMS = frozenset({"targetId", "fullPage", "ref", "element", "type", "max_width", "maxWidth"})
_UPLOAD_ALLOWED_PARAMS = frozenset({"paths", "ref", "inputRef", "element", "targetId", "timeoutMs"})
_DIALOG_ALLOWED_PARAMS = frozenset({"accept", "promptText", "targetId", "timeoutMs"})
_PUBLICATION_REFUSAL = (
    "Desktop browser tab is no longer usable under the browser admission policy. Use open for a fresh tab."
)


class LocalBrowserActionHost(Protocol):
    """Minimal host surface needed by stateless desktop browser action runners."""

    output_dir: Path
    filesystem: DesktopFilesystem | None
    registry: pc.BrowserTabRegistry
    upload_lock: asyncio.Lock

    @property
    def running(self) -> bool:
        """Whether the local browser session is live."""
        ...

    def is_closing(self) -> bool:
        """Whether teardown or close is in progress."""
        ...

    def base_payload(self, action: str, *, running: bool | None = None) -> dict[str, object]:
        """Build standard action response metadata."""
        ...

    async def sync_contexts(self) -> None:
        """Sync live contexts and pages."""
        ...

    def tab_is_admitted(self, tab: page_snapshot.BrowserTabState) -> bool:
        """Check whether document observations may be returned for a specific Page."""
        ...

    async def list_tabs(self) -> tuple[list[dict[str, Any]], bool]:
        """List admitted tabs and report whether the underlying inventory is known to be empty."""
        ...

    async def activate_tab(self, target_id: str, page: Page) -> None:
        """Explicitly bring ``page`` (and its extension tab/window when applicable) to the front."""
        ...

    async def close_extension_tab(self, target_id: str | None, *, action: str) -> str | None:
        """Close through the extension and return its targetId, or return None in non-extension modes."""
        ...

    async def open_tab(self, *, focus: bool) -> page_snapshot.BrowserTabState:
        """Open a new blank tab with guards installed."""
        ...

    async def validate_url(self, raw_url: str) -> str:
        """Validate a target URL against policy."""
        ...

    async def reject_redirected_url(
        self,
        tab: page_snapshot.BrowserTabState,
        requested_url: str | None = None,
        *,
        blank: bool = True,
    ) -> None:
        """Quarantine a blocked redirect and raise a fixed error without document details."""
        ...

    async def run_dispatched[T](self, action: str, call: Awaitable[T]) -> T:
        """Await a dispatched Playwright call with timeout and error mapping."""
        ...

    async def require_bound_tab(
        self,
        target_id: str | None,
        *,
        action: str,
        require_explicit: bool = False,
    ) -> tuple[str, page_snapshot.BrowserTabState]:
        """Resolve and verify a live bound tab before dispatch."""
        ...


def _mark_snapshot_undelivered(tab: page_snapshot.BrowserTabState, payload: dict[str, object]) -> None:
    # A synthetic dialog snapshot carries the last page revision but does not replace its baseline.
    if "dialog" not in payload and isinstance(revision := payload.get("revision"), int):
        tab.mark_snapshot_truncated(revision)


def _publication_error(
    host: LocalBrowserActionHost,
    tab: page_snapshot.BrowserTabState,
    *,
    may_mutate: bool = False,
) -> PlaywrightBrowserError | None:
    """Fence data (including errors) from the exact tab after the final browser await."""
    if host.tab_is_admitted(tab):
        return None
    guard = BROWSER_INPUT_GUARD.get()
    if may_mutate and (guard is None or guard.dispatches):
        return PlaywrightActionOutcomeUnknownError(_PUBLICATION_REFUSAL)
    return PlaywrightBrowserError(_PUBLICATION_REFUSAL)


@contextmanager
def _fence_observation(
    host: LocalBrowserActionHost,
    tab: page_snapshot.BrowserTabState,
    *,
    may_mutate: bool = False,
) -> Iterator[None]:
    try:
        yield
    except Exception:
        if (error := _publication_error(host, tab, may_mutate=may_mutate)) is not None:
            raise error from None
        raise
    if (error := _publication_error(host, tab, may_mutate=may_mutate)) is not None:
        raise error


def _fit_snapshot_payload(
    tab: page_snapshot.BrowserTabState,
    payload: dict[str, object],
    *,
    max_chars: int = MAX_RESULT_CHARS,
) -> None:
    """Bound the delivered snapshot without using unseen rows as the next diff base."""
    clipped = False
    if isinstance(text := payload.get("snapshot"), str):
        payload["snapshot"], clipped = fit_result_text(text, max_chars=max_chars)
    elif isinstance(elements := payload.get("elements"), list):
        elements, clipped = bound_list_entries(elements, keep_latest=False)
        payload.update(elements=elements, count=len(elements))
        if clipped:
            payload["truncated"] = True
    if clipped:
        _mark_snapshot_undelivered(tab, payload)
    if isinstance(error := payload.get("snapshotError"), str):
        payload["snapshotError"] = truncate_result_text(error, max_chars=max_chars)


async def _reject_failed_navigation_redirect(
    host: LocalBrowserActionHost,
    tab: page_snapshot.BrowserTabState,
    previous_url: str,
    requested_url: str,
    *,
    action: str,
    cancelled: bool,
) -> None:
    # A load wait can fail after Chrome commits a redirect. Leave an unchanged user document alone.
    if tab.page.url == previous_url:
        return
    if cancelled:
        # Esc must never send another navigation or lose the original interruption outcome.
        with suppress(PlaywrightBrowserError):
            await host.reject_redirected_url(tab, requested_url, blank=False)
    else:
        await host.run_dispatched(action, host.reject_redirected_url(tab, requested_url))


async def _run_navigation(  # noqa: C901 - keep dispatch and publication in one scope
    host: LocalBrowserActionHost,
    parameters: dict[str, object],
    *,
    action: str,
) -> BrowserProviderResult:
    """Navigate a bound tab or a new bridge-owned tab and return its requested observation."""
    opening = action == "open"
    reject_unexpected_browser_params(parameters, _OPEN_ALLOWED_PARAMS if opening else _NAVIGATE_ALLOWED_PARAMS)
    focus = opening and optional_browser_bool(parameters, "focus") is True
    observation = _optional_observation(parameters)
    settle_ms = _optional_settle_ms(parameters)
    resolved_settle = browser_settle.DEFAULT_SETTLE_MAX_WAIT_MS if settle_ms is None else settle_ms
    target_url = required_browser_str(parameters, "targetUrl")
    tab: page_snapshot.BrowserTabState | None = None
    pending_redirect_check: tuple[str, str] | None = None
    if not opening:
        target_url = await host.validate_url(target_url)
        _, tab = await host.require_bound_tab(optional_browser_str(parameters, "targetId"), action=action)

    async def do_navigation() -> tuple[str, str, dict[str, Any]] | PlaywrightBrowserError:
        nonlocal tab, pending_redirect_check
        validated_url = await host.validate_url(target_url) if opening else target_url
        if tab is None:
            tab = await host.open_tab(focus=focus)
            if focus:
                with suppress(Exception):
                    await host.activate_tab(tab.target_id, tab.page)

        pending_redirect_check = (tab.page.url, validated_url)
        title, url = await pc.navigate_tab(
            tab,
            validated_url,
            timeout_ms=page_snapshot.DEFAULT_TIMEOUT_MS,
            settle_ms=resolved_settle,
        )
        try:
            await host.reject_redirected_url(tab, validated_url)
        except PlaywrightBrowserError as exc:
            # The host's fixed refusal is safe even when it has quarantined the tab.
            return exc
        pending_redirect_check = None
        obs = await page_act_schema.capture_post_action_observation(
            tab,
            observation=observation,
            max_chars=MAX_RESULT_CHARS,
        )
        return title, url, obs

    try:
        result = await host.run_dispatched(action, do_navigation())
    except (Exception, asyncio.CancelledError) as exc:
        if tab is None:
            raise
        cancelled = isinstance(exc, asyncio.CancelledError)
        if pending_redirect_check is not None:
            await _reject_failed_navigation_redirect(
                host,
                tab,
                *pending_redirect_check,
                action=action,
                cancelled=cancelled,
            )
        if not cancelled and (error := _publication_error(host, tab, may_mutate=True)) is not None:
            raise error from None
        raise
    if isinstance(result, PlaywrightBrowserError):
        raise result
    assert tab is not None
    title, url, obs = result
    if (error := _publication_error(host, tab, may_mutate=True)) is not None:
        _mark_snapshot_undelivered(tab, obs)
        raise error
    host.registry.active_target_id = tab.target_id
    payload: dict[str, object] = {
        **host.base_payload(action, running=True),
        "targetId": tab.target_id,
        "title": title,
        "url": url,
        **obs,
    }
    _fit_snapshot_payload(tab, payload)
    return BrowserProviderResult(payload)


async def _run_focus(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Focus one explicitly targeted live tab and bind it as active."""
    reject_unexpected_browser_params(parameters, frozenset({"targetId"}))
    resolved_id, tab = await host.require_bound_tab(
        optional_browser_str(parameters, "targetId"),
        action="focus",
        require_explicit=True,
    )

    async def do_focus() -> tuple[str, str]:
        await host.activate_tab(resolved_id, tab.page)
        return (
            page_snapshot.cached_tab_title(tab) if tab.active_dialog is not None else await tab.page.title()
        ), tab.page.url

    with _fence_observation(host, tab, may_mutate=True):
        title, url = await host.run_dispatched("focus", do_focus())
    host.registry.active_target_id = resolved_id
    return BrowserProviderResult(
        {**host.base_payload("focus", running=True), "targetId": resolved_id, "title": title, "url": url},
    )


async def _run_close(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Close one bound live tab and retire its target ID."""
    reject_unexpected_browser_params(parameters, frozenset({"targetId"}))
    resolved_id = await _close_target(host, optional_browser_str(parameters, "targetId"), action="close")
    return BrowserProviderResult({**host.base_payload("close", running=True), "targetId": resolved_id})


async def _close_target(host: LocalBrowserActionHost, requested_id: str | None, *, action: str) -> str:
    async def do_close() -> str:
        if (closed_id := await host.close_extension_tab(requested_id, action=action)) is not None:
            return closed_id
        resolved_id, tab = await host.require_bound_tab(requested_id, action=action)
        await page_snapshot.close_tab_page(tab)
        host.registry.remove(resolved_id)
        return resolved_id

    return await host.run_dispatched(action, do_close())


def _optional_observation(parameters: dict[str, object]) -> str | None:
    raw = optional_browser_str(parameters, "observation")
    if raw is None:
        return None
    try:
        return page_act_schema.normalize_observation(raw)
    except ValueError as exc:
        raise PlaywrightBrowserError(str(exc)) from exc


def _optional_settle_ms(parameters: dict[str, object]) -> int | None:
    snake = optional_browser_nonnegative_int(parameters, "settle_ms")
    camel = optional_browser_nonnegative_int(parameters, "settleMs")
    if (
        snake is not None
        and camel is not None
        and browser_settle.normalize_settle_ms(snake) != browser_settle.normalize_settle_ms(camel)
    ):
        msg = "Conflicting settle_ms and settleMs browser parameters."
        raise PlaywrightBrowserError(msg)
    raw = snake if snake is not None else camel
    return browser_settle.normalize_settle_ms(raw) if raw is not None else None


def _optional_max_width(parameters: dict[str, object]) -> int | None:
    snake = optional_browser_nonnegative_int(parameters, "max_width")
    camel = optional_browser_nonnegative_int(parameters, "maxWidth")
    if snake is not None and camel is not None and snake != camel:
        msg = "Conflicting max_width and maxWidth browser parameters."
        raise PlaywrightBrowserError(msg)
    return snake if snake is not None else camel


async def _run_snapshot(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Capture a bounded AI or ARIA snapshot from one bound tab."""
    reject_unexpected_browser_params(parameters, _SNAPSHOT_ALLOWED_PARAMS)
    max_chars = optional_browser_nonnegative_int(parameters, "maxChars")
    snapshot_mode = optional_browser_str(parameters, "mode")
    target_id, tab = await host.require_bound_tab(optional_browser_str(parameters, "targetId"), action="snapshot")
    # Zero is an explicit request for no caller limit, but the desktop transport still has a ceiling.
    effective_max_chars = min(max_chars or MAX_RESULT_CHARS, MAX_RESULT_CHARS)

    async def capture(bound_tab: page_snapshot.BrowserTabState) -> dict[str, Any]:
        return await host.run_dispatched(
            "snapshot",
            page_snapshot.capture_snapshot(
                bound_tab,
                snapshot_format=optional_browser_str(parameters, "snapshotFormat"),
                limit=optional_browser_positive_int(parameters, "limit"),
                max_chars=effective_max_chars,
                mode=snapshot_mode,
                refs_mode=optional_browser_str(parameters, "refs"),
                interactive=optional_browser_bool(parameters, "interactive"),
                compact=optional_browser_bool(parameters, "compact"),
                depth=optional_browser_positive_int(parameters, "depth"),
                selector=optional_browser_str(parameters, "selector"),
                diff=bool(optional_browser_bool(parameters, "diff")),
            ),
        )

    try:
        try:
            snapshot_payload = await capture(tab)
        except PlaywrightBrowserError as exc:
            if not cdp_session.is_session_detach_error(exc):
                raise
            # A stale debugger handle is not a closed tab. Rebind exactly this ID once, never the active tab.
            _, tab = await host.require_bound_tab(target_id, action="snapshot")
            snapshot_payload = await capture(tab)
    except Exception:
        if (error := _publication_error(host, tab)) is not None:
            raise error from None
        raise
    if (error := _publication_error(host, tab)) is not None:
        _mark_snapshot_undelivered(tab, snapshot_payload)
        raise error
    payload: dict[str, object] = {**snapshot_payload, **host.base_payload("snapshot", running=True)}
    if snapshot_mode is not None:
        payload["snapshotMode"] = snapshot_mode
    _fit_snapshot_payload(tab, payload, max_chars=effective_max_chars)
    return BrowserProviderResult(payload)


async def _run_screenshot(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Capture a validated PNG/JPEG screenshot from one bound tab."""
    reject_unexpected_browser_params(parameters, _SCREENSHOT_ALLOWED_PARAMS)
    full_page = optional_browser_bool(parameters, "fullPage") or False
    image_type = optional_browser_str(parameters, "type")
    if image_type is not None and image_type not in {"png", "jpeg"}:
        msg = "Browser parameter type must be 'png' or 'jpeg'."
        raise PlaywrightBrowserError(msg)
    max_width = _optional_max_width(parameters)
    resolved_max_width = (
        None if max_width == 0 else (page_snapshot.DEFAULT_SCREENSHOT_MAX_WIDTH if max_width is None else max_width)
    )
    resolved_id, tab = await host.require_bound_tab(optional_browser_str(parameters, "targetId"), action="screenshot")
    with _fence_observation(host, tab):
        image_bytes, resolved_type, selector = await host.run_dispatched(
            "screenshot",
            page_snapshot.capture_screenshot(
                tab,
                full_page=full_page,
                ref=optional_browser_str(parameters, "ref"),
                element=optional_browser_str(parameters, "element"),
                image_type=image_type,
                max_width=resolved_max_width,
            ),
        )
    return BrowserProviderResult(
        payload={
            **host.base_payload("screenshot", running=True),
            "fullPage": full_page and selector is None,
            "selector": selector,
            "targetId": resolved_id,
            "type": resolved_type,
        },
        image=validated_browser_image(image_bytes, f"image/{resolved_type}"),
    )


async def _run_console(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Collect bounded console entries across all tabs or one bound tab."""
    reject_unexpected_browser_params(parameters, frozenset({"targetId", "level"}))
    requested_target_id = optional_browser_str(parameters, "targetId")
    level = optional_browser_str(parameters, "level")
    if not host.running:
        if requested_target_id is not None:
            msg = f"Desktop browser is not running; cannot read console for tab {requested_target_id!r}."
            raise PlaywrightBrowserError(msg)
        return BrowserProviderResult(
            {**host.base_payload("console", running=False), "entries": [], "level": level, "targetId": None},
        )
    if requested_target_id is not None:
        _, selected_tab = await host.require_bound_tab(requested_target_id, action="console")
        if (error := _publication_error(host, selected_tab)) is not None:
            raise error
        entries = page_snapshot.collect_console({}, level=level, selected_tab=selected_tab)
    else:
        await host.sync_contexts()
        entries = page_snapshot.collect_console(
            {target_id: tab for target_id, tab in host.registry.tabs.items() if host.tab_is_admitted(tab)},
            level=level,
        )
    bounded_entries, truncated = bound_list_entries(entries, keep_latest=True)
    payload: dict[str, object] = {
        **host.base_payload("console", running=True),
        "entries": bounded_entries,
        "level": level,
        "targetId": requested_target_id,
    }
    if truncated:
        payload["truncated"] = True
    return BrowserProviderResult(payload)


async def _run_dialog(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Arm how the next dialog on one bound tab should be answered."""
    reject_unexpected_browser_params(parameters, _DIALOG_ALLOWED_PARAMS)
    accept = optional_browser_bool(parameters, "accept") or False
    prompt_text = optional_browser_str(parameters, "promptText")
    timeout_ms = optional_browser_positive_int(parameters, "timeoutMs")
    resolved_id, tab = await host.require_bound_tab(optional_browser_str(parameters, "targetId"), action="dialog")
    payload: dict[str, object] = {
        **host.base_payload("dialog", running=True),
        "accept": accept,
        "armed": True,
        "promptText": prompt_text,
        "targetId": resolved_id,
        "timeoutMs": timeout_ms,
    }
    if tab.active_dialog is not None:

        async def do_resolve() -> tuple[page_snapshot.ActiveDialog, dict[str, Any]]:
            resolved = await pc.resolve_dialog_and_settle(tab, accept=accept, prompt_text=prompt_text)
            return resolved, await page_act_schema.capture_post_action_observation(tab, max_chars=MAX_RESULT_CHARS)

        with _fence_observation(host, tab, may_mutate=True):
            resolved, obs = await host.run_dispatched("dialog", do_resolve())
        payload.update(armed=False, dialogType=resolved.dialog_type, resolved=True)
        payload.update(obs)
        _fit_snapshot_payload(tab, payload)
        return BrowserProviderResult(payload)
    check_browser_input()
    guard = BROWSER_INPUT_GUARD.get()
    pc.arm_dialog(
        tab,
        accept=accept,
        prompt_text=prompt_text,
        timeout_ms=timeout_ms,
        may_answer=guard.may_answer_dialog if guard else None,
    )
    return BrowserProviderResult(payload)


async def _run_pdf(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Render one bound tab to a 0o600 PDF artifact beneath ``host.output_dir``."""
    reject_unexpected_browser_params(parameters, frozenset({"targetId"}))
    resolved_id, tab = await host.require_bound_tab(optional_browser_str(parameters, "targetId"), action="pdf")
    with _fence_observation(host, tab):
        pdf_bytes = await host.run_dispatched("pdf", page_snapshot.capture_pdf(tab))
    try:
        output_path = await run_blocking_or_compensate(
            partial(write_pdf_artifact, host.output_dir, pdf_bytes),
            lambda path: path.unlink(missing_ok=True),
        )
    except OSError as exc:
        msg = f"Could not save the desktop browser PDF: {exc.strerror or exc}."
        raise PlaywrightBrowserError(msg) from exc
    return BrowserProviderResult(
        {
            **host.base_payload("pdf", running=True),
            "bytes": len(pdf_bytes),
            "path": str(output_path),
            "targetId": resolved_id,
        },
    )


async def _run_upload(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Stage descriptor-confined local files and attach them to a file input on one bound tab."""
    reject_unexpected_browser_params(parameters, _UPLOAD_ALLOWED_PARAMS)
    raw_paths = parameters.get("paths")
    if (
        not isinstance(raw_paths, list)
        or not raw_paths
        or any(not isinstance(item, str) or not item.strip() for item in raw_paths)
    ):
        msg = "Browser parameter paths must be a non-empty list of file paths."
        raise PlaywrightBrowserError(msg)
    if host.filesystem is None:
        msg = "Desktop browser upload requires configured desktop file access (allowed local folders)."
        raise PlaywrightBrowserError(msg)
    resolved_id, tab = await host.require_bound_tab(optional_browser_str(parameters, "targetId"), action="upload")
    target = page_snapshot.resolve_ref(
        tab,
        optional_browser_str(parameters, "inputRef")
        or optional_browser_str(parameters, "ref")
        or optional_browser_str(parameters, "element"),
    )
    if target is None:
        msg = "upload requires ref (snapshot ref or CSS selector)."
        raise PlaywrightBrowserError(msg)
    if not target.is_targetable:
        msg = f"ref {target.ref!r} is not targetable (missing DOM node and CSS selector)."
        raise PlaywrightBrowserError(msg)
    selector = target.display_target
    timeout_ms = optional_browser_positive_int(parameters, "timeoutMs")
    try:
        sources = [host.filesystem.resolve_upload_source(cast("str", path)) for path in raw_paths]
    except DesktopFilesystemError as exc:
        raise PlaywrightBrowserError(str(exc)) from exc

    async with host.upload_lock:
        retained_bytes = sum(open_tab.upload_staged_bytes for open_tab in host.registry.tabs.values())
        staging = TemporaryDirectory(prefix="mindroom-desktop-upload-")
        try:
            staged_paths, staged_bytes = await run_blocking_until_complete(
                page_snapshot.stage_upload_files,
                sources,
                Path(staging.name),
                page_snapshot.MAX_STAGED_UPLOAD_BYTES - retained_bytes,
            )
        except BaseException as exc:
            staging.cleanup()
            if isinstance(exc, ValueError):
                raise PlaywrightBrowserError(str(exc)) from exc
            raise
        try:
            await host.run_dispatched(
                "upload",
                page_snapshot.attach_staged_upload(
                    tab,
                    selector=selector,
                    staged_paths=staged_paths,
                    staged_bytes=staged_bytes,
                    staging=staging,
                    timeout_ms=timeout_ms,
                    is_closing=host.is_closing,
                    target=target,
                ),
            )
        finally:
            # Even cancellation before attach starts must release an unowned stage.
            if staging not in tab.upload_staging:
                staging.cleanup()
    return BrowserProviderResult(
        {
            **host.base_payload("upload", running=True),
            "paths": [source.display_path for source in sources],
            "selector": selector,
            "targetId": resolved_id,
        },
    )


def _parse_act_parameters(
    parameters: dict[str, object],
) -> tuple[dict[str, Any], str | None, str | None, int | None]:
    reject_unexpected_browser_params(parameters, _ACT_ALLOWED_PARAMS)
    raw_request = parameters.get("request")
    if not isinstance(raw_request, dict):
        msg = "Browser parameter request must be an object."
        raise PlaywrightBrowserError(msg)
    request = cast("dict[str, Any]", raw_request)
    return (
        request,
        browser_act_target(parameters, request),
        _optional_observation(parameters),
        _optional_settle_ms(parameters),
    )


def _build_act_payload(
    host: LocalBrowserActionHost,
    *,
    kind: str,
    target_id: str,
    extra: dict[str, Any],
) -> dict[str, object]:
    payload: dict[str, object] = {**host.base_payload("act", running=True), "kind": kind, "targetId": target_id}
    if "result" in extra:
        bounded_result, truncated = bound_json_value(extra["result"])
        extra = {**extra, "result": bounded_result}
        if truncated:
            payload["result_truncated"] = True
    return {**payload, **extra}


def _act_without_observation(
    tab: page_snapshot.BrowserTabState,
    kind: str,
    extra: dict[str, Any],
    error: PlaywrightBrowserError,
) -> dict[str, Any]:
    """Keep only fixed outcome and batch progress fields when an observation is refused."""
    _mark_snapshot_undelivered(tab, extra)
    if not isinstance(error, PlaywrightActionOutcomeUnknownError):
        raise error
    progress = {key: extra[key] for key in ("completedSteps", "totalSteps") if kind == "batch" and key in extra}
    if tab.page.is_closed() and "failedStep" not in extra:
        # A completed action can close its tab; never publish document data in that case.
        return progress
    if kind != "batch":
        raise error
    if isinstance(failed_step := extra.get("failedStep"), dict):
        progress["failedStep"] = {"index": failed_step["index"], "kind": failed_step["kind"]}
    return {
        **progress,
        "status": "error",
        "action_outcome": "partial" if extra.get("action_outcome") == "partial" else "unknown",
        "error": str(error),
        "warning": BROWSER_OUTCOME_UNKNOWN_WARNING,
    }


def _refine_act_error(tab: page_snapshot.BrowserTabState, kind: str, exc: PlaywrightBrowserError) -> None:
    cause = exc.__cause__
    # Ref recovery after dispatch chains the original failure; a snapshot alone does not prove no input ran.
    ref_error = cause if isinstance(cause, page_act_schema.BrowserRefError) else None
    if ref_error is not None and ref_error.snapshot_obs is not None:
        _mark_snapshot_undelivered(tab, ref_error.snapshot_obs)
    not_sent = isinstance(ref_error.__cause__ if ref_error else cause, page_forms.BrowserActionNotSentError)
    dry_click = not_sent and kind == "click"
    if dry_click or (
        isinstance(exc, PlaywrightActionOutcomeUnknownError)
        and (not_sent or kind == "wait" or (ref_error is not None and ref_error.__cause__ is None))
    ):
        detail = str(cause or exc) or str(exc)
        prefix = "No click was sent. "
        detail = prefix + detail.removeprefix(prefix) if dry_click else detail
        raise PlaywrightBrowserError(truncate_result_text(detail, max_chars=MAX_RESULT_CHARS)) from (cause or exc)


async def _run_act(host: LocalBrowserActionHost, parameters: dict[str, object]) -> BrowserProviderResult:
    """Validate and execute one ``act`` request (or ``batch``) on a bound live tab."""
    request, requested_target_id, observation, settle_ms = _parse_act_parameters(parameters)
    try:
        page_act_schema.resolve_act_options(request, observation=observation, settle_ms=settle_ms)
    except ValueError as exc:
        raise PlaywrightBrowserError(str(exc)) from exc
    # Close only needs request-level validation; it doesn't resolve refs or need a debugger on an unattached tab.
    if page_snapshot.clean_str(request.get("kind")) == "close":
        closed_id = await _close_target(host, requested_target_id, action="act")
        return BrowserProviderResult(_build_act_payload(host, kind="close", target_id=closed_id, extra={}))
    resolved_id, tab = await host.require_bound_tab(requested_target_id, action="act")
    try:
        requested_kind = page_act_schema.validate_act_request(tab, request)
    except ValueError as exc:
        raise PlaywrightBrowserError(str(exc)) from exc

    try:
        kind, extra = await host.run_dispatched(
            "act",
            page_act.execute_act(
                tab,
                request,
                observation=observation,
                settle_ms=settle_ms,
                snapshot_max_chars=MAX_RESULT_CHARS,
            ),
        )
    except Exception as exc:
        with _fence_observation(host, tab, may_mutate=requested_kind != "wait"):
            if isinstance(exc, PlaywrightBrowserError):
                _refine_act_error(tab, requested_kind, exc)
            raise

    if (error := _publication_error(host, tab, may_mutate=kind != "wait")) is not None:
        extra = _act_without_observation(tab, kind, extra, error)
    elif kind == "batch" and extra.get("status") == "error":
        _mark_snapshot_undelivered(tab, extra)
    if error is None and kind != "close" and not tab.page.is_closed():
        host.registry.active_target_id = resolved_id
    payload = _build_act_payload(host, kind=kind, target_id=resolved_id, extra=extra)
    _fit_snapshot_payload(tab, payload)
    return BrowserProviderResult(payload)


async def run_tab_state(
    host: LocalBrowserActionHost,
    action: str,
    *,
    include_tab_count: bool,
) -> BrowserProviderResult:
    """Return status, start, or tabs payload for ``host``."""
    if not host.running:
        payload: dict[str, object] = {
            **host.base_payload(action, running=False),
            "activeTargetId": None,
            "tabs": [],
        }
        if include_tab_count:
            payload["tabCount"] = 0
        # Only profile mode owns its entire browser; disconnected Chrome may still have tabs.
        return BrowserProviderResult(payload, authoritative_empty_tabs=payload.get("mode") == "profile")
    await host.sync_contexts()
    tabs, empty = await host.list_tabs()
    active_id = host.registry.active_target_id
    payload = {
        **host.base_payload(action, running=True),
        "activeTargetId": active_id if any(tab["targetId"] == active_id for tab in tabs) else None,
        "tabs": tabs,
    }
    if include_tab_count:
        payload["tabCount"] = len(tabs)
    return BrowserProviderResult(payload, authoritative_empty_tabs=empty)


ACTION_HANDLERS: dict[str, Callable[[LocalBrowserActionHost, dict[str, object]], Awaitable[BrowserProviderResult]]] = {
    "act": _run_act,
    "close": _run_close,
    "console": _run_console,
    "dialog": _run_dialog,
    "focus": _run_focus,
    "navigate": partial(_run_navigation, action="navigate"),
    "open": partial(_run_navigation, action="open"),
    "pdf": _run_pdf,
    "screenshot": _run_screenshot,
    "snapshot": _run_snapshot,
    "upload": _run_upload,
}

__all__ = [
    "ACTION_HANDLERS",
    "LocalBrowserActionHost",
    "run_tab_state",
]
