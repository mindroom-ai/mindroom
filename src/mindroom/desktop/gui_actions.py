"""Run desktop app input actions through the local GUI provider."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from mindroom.desktop import os_safety
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityError,
    BoundedBackoff,
    matches_wait_condition,
)
from mindroom.desktop.command_parameters import (
    optional_int_parameter,
    optional_str_list_parameter,
    optional_str_parameter,
    reject_unexpected_parameters,
    required_int_parameter,
    required_str_parameter,
)
from mindroom.desktop.input import PASTE_FORMATS, normalize_click_modifiers, normalize_key_chord
from mindroom.desktop.os_safety import UserInterruptedError
from mindroom.desktop.protocol import (
    MAX_BATCH_STEP_WAIT_MS,
    DesktopProtocolError,
    desktop_wait_state,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.desktop.accessibility import AccessibilityState
    from mindroom.desktop.protocol import DesktopAction, DesktopCommand
    from mindroom.desktop.provider import DesktopProvider

_SEMANTIC_CONTROL_ACTIONS = frozenset(
    {"click_element", "set_value", "scroll_element", "perform_action", "select_text"},
)
_BATCH_WAIT_FOR_BACKOFF_SECONDS = (0.05, 0.1, 0.15, 0.25)


def _element_or_fallback_kwargs(parameters: dict[str, object], fallback_kwargs: dict[str, bool]) -> dict[str, object]:
    if "element_index" in parameters:
        return {"element_index": required_int_parameter(parameters, "element_index")}
    return dict(fallback_kwargs)


def _optional_click_kwargs(parameters: dict[str, object]) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    click_count = optional_int_parameter(parameters, "click_count")
    if click_count is not None:
        if not 1 <= click_count <= 3:
            msg = "Desktop parameter click_count must be an integer between 1 and 3."
            raise DesktopProtocolError(msg)
        if click_count != 1:
            kwargs["click_count"] = click_count
    raw_modifiers = optional_str_list_parameter(parameters, "modifiers")
    if raw_modifiers is not None:
        try:
            normalized_modifiers = normalize_click_modifiers(raw_modifiers)
        except ValueError as exc:
            raise DesktopProtocolError(str(exc)) from exc
        if normalized_modifiers:
            kwargs["modifiers"] = list(normalized_modifiers)
    return kwargs


async def execute_semantic_control(
    provider: DesktopProvider,
    command: DesktopCommand,
    *,
    app_id: str,
    state_id: str,
    allow_value_change: bool = False,
) -> None:
    """Run one accessibility action on an element of the observed app state."""
    parameters = command.parameters
    if command.action == "click_element":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "element_index", "click_count", "modifiers"}),
        )
        click_kwargs = _optional_click_kwargs(parameters)
        await asyncio.to_thread(
            provider.click_element,
            app_id=app_id,
            state_id=state_id,
            element_index=required_int_parameter(parameters, "element_index"),
            **click_kwargs,  # ty: ignore[invalid-argument-type]
        )
    elif command.action == "set_value":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "element_index", "value"}),
        )
        await asyncio.to_thread(
            provider.set_value,
            app_id=app_id,
            state_id=state_id,
            element_index=required_int_parameter(parameters, "element_index"),
            value=required_str_parameter(parameters, "value", allow_empty=True),
            allow_value_change=allow_value_change,
        )
    elif command.action == "scroll_element":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "element_index", "direction", "pages"}),
        )
        await asyncio.to_thread(
            provider.scroll_element,
            app_id=app_id,
            state_id=state_id,
            element_index=required_int_parameter(parameters, "element_index"),
            direction=required_str_parameter(parameters, "direction"),
            pages=required_int_parameter(parameters, "pages"),
        )
    elif command.action == "perform_action":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "element_index", "action_name"}),
        )
        await asyncio.to_thread(
            provider.perform_action,
            app_id=app_id,
            state_id=state_id,
            element_index=required_int_parameter(parameters, "element_index"),
            action_name=required_str_parameter(parameters, "action_name"),
        )
    elif command.action == "select_text":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "element_index", "text", "start", "end"}),
        )
        element_index = required_int_parameter(parameters, "element_index")
        text = optional_str_parameter(parameters, "text")
        start = optional_int_parameter(parameters, "start")
        end = optional_int_parameter(parameters, "end")
        has_range = start is not None or end is not None
        if (text is None) == (not has_range):
            msg = "select_text requires either text or both start and end."
            raise DesktopProtocolError(msg)
        if has_range and (start is None or end is None or start < 0 or end < start):
            msg = "select_text start and end must be non-negative integers with start <= end."
            raise DesktopProtocolError(msg)
        await asyncio.to_thread(
            provider.select_text,
            app_id=app_id,
            state_id=state_id,
            element_index=element_index,
            text=text,
            start=start,
            end=end,
            allow_value_change=allow_value_change,
        )
    else:
        msg = f"Unsupported semantic desktop action: {command.action}."
        raise DesktopProtocolError(msg)


async def execute_fallback_control(
    provider: DesktopProvider,
    command: DesktopCommand,
    *,
    app_id: str,
    state_id: str,
    allow_window_fallback: bool = False,
    allow_value_change: bool = False,
    is_interrupted: Callable[[], bool] | None = None,
) -> None:
    """Run one pointer, text, paste, scroll, or key-chord input against the observed app state."""
    parameters = command.parameters
    fallback_kwargs: dict[str, bool] = {"allow_window_fallback": True} if allow_window_fallback else {}
    if command.action == "click":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "x", "y", "button", "click_count", "modifiers"}),
        )
        click_kwargs = _optional_click_kwargs(parameters)
        await asyncio.to_thread(
            provider.click,
            app_id=app_id,
            state_id=state_id,
            x=required_int_parameter(parameters, "x"),
            y=required_int_parameter(parameters, "y"),
            button=optional_str_parameter(parameters, "button", default="left"),
            **click_kwargs,  # ty: ignore[invalid-argument-type]
            **fallback_kwargs,
        )
    elif command.action == "double_click":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "x", "y", "button"}),
        )
        await asyncio.to_thread(
            provider.double_click,
            app_id=app_id,
            state_id=state_id,
            x=required_int_parameter(parameters, "x"),
            y=required_int_parameter(parameters, "y"),
            button=optional_str_parameter(parameters, "button", default="left"),
            **fallback_kwargs,
        )
    elif command.action == "hover":
        reject_unexpected_parameters(parameters, allowed=frozenset({"app", "state_id", "x", "y"}))
        await asyncio.to_thread(
            provider.hover,
            app_id=app_id,
            state_id=state_id,
            x=required_int_parameter(parameters, "x"),
            y=required_int_parameter(parameters, "y"),
            **fallback_kwargs,
        )
    elif command.action == "drag":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "start_x", "start_y", "end_x", "end_y", "duration_ms"}),
        )
        await asyncio.to_thread(
            provider.drag,
            app_id=app_id,
            state_id=state_id,
            start_x=required_int_parameter(parameters, "start_x"),
            start_y=required_int_parameter(parameters, "start_y"),
            end_x=required_int_parameter(parameters, "end_x"),
            end_y=required_int_parameter(parameters, "end_y"),
            duration_ms=required_int_parameter({"duration_ms": 500, **parameters}, "duration_ms"),
            is_interrupted=is_interrupted,
            **fallback_kwargs,
        )
    elif command.action == "type_text":
        reject_unexpected_parameters(parameters, allowed=frozenset({"app", "state_id", "text", "element_index"}))
        target_kwargs = _element_or_fallback_kwargs(parameters, fallback_kwargs)
        await asyncio.to_thread(
            provider.type_text,
            app_id=app_id,
            state_id=state_id,
            allow_value_change=allow_value_change,
            text=required_str_parameter(parameters, "text"),
            is_interrupted=is_interrupted,
            **target_kwargs,  # ty: ignore[invalid-argument-type]
        )
    elif command.action == "paste":
        await _execute_paste_fallback(
            provider,
            parameters,
            app_id,
            state_id,
            fallback_kwargs,
            allow_value_change=allow_value_change,
            is_interrupted=is_interrupted,
        )
    elif command.action == "scroll":
        await _execute_scroll_fallback(provider, parameters, app_id, state_id, fallback_kwargs)
    elif command.action == "keypress":
        reject_unexpected_parameters(parameters, allowed=frozenset({"app", "state_id", "keys", "element_index"}))
        target_kwargs = _element_or_fallback_kwargs(parameters, fallback_kwargs)
        await asyncio.to_thread(
            provider.keypress,
            app_id=app_id,
            state_id=state_id,
            keys=_required_str_list_parameter(parameters, "keys"),
            is_interrupted=is_interrupted,
            **target_kwargs,  # ty: ignore[invalid-argument-type]
        )
    else:
        msg = f"Unsupported fallback desktop action: {command.action}."
        raise DesktopProtocolError(msg)


async def _execute_paste_fallback(
    provider: DesktopProvider,
    parameters: dict[str, object],
    app_id: str,
    state_id: str,
    fallback_kwargs: dict[str, bool],
    *,
    allow_value_change: bool,
    is_interrupted: Callable[[], bool] | None = None,
) -> None:
    reject_unexpected_parameters(
        parameters,
        allowed=frozenset({"app", "state_id", "text", "format", "element_index"}),
    )
    fmt = optional_str_parameter(parameters, "format", default="text")
    if fmt not in PASTE_FORMATS:
        msg = "Desktop parameter format must be text, md, or html."
        raise DesktopProtocolError(msg)
    target_kwargs = _element_or_fallback_kwargs(parameters, fallback_kwargs)
    await asyncio.to_thread(
        provider.paste,
        app_id=app_id,
        state_id=state_id,
        allow_value_change=allow_value_change,
        text=required_str_parameter(parameters, "text"),
        fmt=fmt,
        is_interrupted=is_interrupted,
        **target_kwargs,  # ty: ignore[invalid-argument-type]
    )


async def _execute_scroll_fallback(
    provider: DesktopProvider,
    parameters: dict[str, object],
    app_id: str,
    state_id: str,
    fallback_kwargs: dict[str, bool],
) -> None:
    reject_unexpected_parameters(
        parameters,
        allowed=frozenset({"app", "state_id", "direction", "pages", "x", "y", "element_index"}),
    )
    if "element_index" in parameters:
        if "x" in parameters or "y" in parameters:
            msg = "scroll cannot combine element_index with x or y coordinates."
            raise DesktopProtocolError(msg)
        element_index = required_int_parameter(parameters, "element_index")
        direction = optional_str_parameter(parameters, "direction")
        pages = optional_int_parameter(parameters, "pages")
        if direction is None and pages is not None:
            msg = "scroll pages requires direction."
            raise DesktopProtocolError(msg)
        await asyncio.to_thread(
            provider.scroll,
            app_id=app_id,
            state_id=state_id,
            direction=direction,
            pages=1 if pages is None else pages,
            x=None,
            y=None,
            element_index=element_index,
        )
        return
    await asyncio.to_thread(
        provider.scroll,
        app_id=app_id,
        state_id=state_id,
        direction=required_str_parameter(parameters, "direction"),
        pages=required_int_parameter(parameters, "pages"),
        x=optional_int_parameter(parameters, "x"),
        y=optional_int_parameter(parameters, "y"),
        **fallback_kwargs,
    )


def _raise_if_interrupted(is_interrupted: Callable[[], bool] | None) -> None:
    if is_interrupted is not None and is_interrupted():
        raise UserInterruptedError(input_sent=False)


def _parse_batch_wait_for_parameters(
    app_id: str,
    step_parameters: dict[str, object],
    pinned_window_id: int | None,
) -> tuple[str | None, str | None, bool, int, int | None]:
    if app_id == PRIMARY_SCREEN_APP_ID:
        msg = "wait_for requires an application with an accessibility tree; primary-screen is not supported."
        raise DesktopProtocolError(msg)
    text = optional_str_parameter(step_parameters, "text")
    role = optional_str_parameter(step_parameters, "role")
    if text is None and role is None:
        msg = "wait_for requires at least one of text or role."
        raise DesktopProtocolError(msg)
    absent = desktop_wait_state(step_parameters.get("state", "present")) == "absent"
    timeout_ms = optional_int_parameter(step_parameters, "timeout_ms")
    resolved_timeout_ms = MAX_BATCH_STEP_WAIT_MS if timeout_ms is None else timeout_ms
    if not 1 <= resolved_timeout_ms <= MAX_BATCH_STEP_WAIT_MS:
        msg = f"Batch wait_for timeout_ms must be between 1 and {MAX_BATCH_STEP_WAIT_MS}."
        raise DesktopProtocolError(msg)
    step_window_id = optional_int_parameter(step_parameters, "window_id")
    effective_window_id = pinned_window_id if step_window_id is None else step_window_id
    return text, role, absent, resolved_timeout_ms, effective_window_id


def _screen_lock_warning() -> str | None:
    return os_safety.SCREEN_LOCKED_ERROR if os_safety.is_macos_screen_locked() else None


async def _execute_batch_wait_for(
    provider: DesktopProvider,
    *,
    app_id: str,
    step_parameters: dict[str, object],
    pinned_window_id: int | None,
    sleep: Callable[[float], Awaitable[None]],
    monotonic_clock: Callable[[], float],
    deadline_monotonic: float | None,
    is_interrupted: Callable[[], bool] | None,
    check_wait: Callable[[], str | None],
) -> None:
    text, role, absent, resolved_timeout_ms, effective_window_id = _parse_batch_wait_for_parameters(
        app_id,
        step_parameters,
        pinned_window_id,
    )
    started_at = monotonic_clock()
    wait_deadline = started_at + resolved_timeout_ms / 1000.0
    if deadline_monotonic is not None:
        wait_deadline = min(wait_deadline, deadline_monotonic)
    backoff = BoundedBackoff(
        delays=_BATCH_WAIT_FOR_BACKOFF_SECONDS,
        budget_seconds=max(0.0, wait_deadline - started_at),
        deadline=wait_deadline,
    )

    def check_poll() -> None:
        _raise_if_interrupted(is_interrupted)
        if (warning := check_wait()) is not None:
            raise AccessibilityError(warning)

    last_state: AccessibilityState | None = None
    while True:
        check_poll()
        if last_state is not None and monotonic_clock() >= wait_deadline:
            break
        polled = await asyncio.to_thread(
            provider.get_app_state,
            app_id,
            include_elements=True,
            window_id=effective_window_id,
            deadline_monotonic=wait_deadline,
            replace_state_id=None if last_state is None else last_state.state_id,
        )
        check_poll()
        last_state = polled
        if matches_wait_condition(last_state, text=text, role=role, absent=absent):
            return
        delay = backoff.next_delay(monotonic_clock(), hard_deadline=deadline_monotonic)
        if delay is None:
            break
        await sleep(delay)
    if absent and last_state is not None and last_state.truncated:
        msg = "Accessibility tree was truncated; wait_for absence could not be confirmed."
        raise AccessibilityError(msg)
    msg = f"Batch wait_for timed out after {resolved_timeout_ms}ms without matching."
    raise AccessibilityError(msg)


async def execute_batch_step(
    provider: DesktopProvider,
    command: DesktopCommand,
    *,
    app_id: str,
    step_action: str,
    step_parameters: dict[str, object],
    state_id: str | None = None,
    allow_window_fallback: bool = False,
    prior_mutated: bool = False,
    allow_value_change: bool = False,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    is_interrupted: Callable[[], bool] | None = None,
    monotonic_clock: Callable[[], float] = time.monotonic,
    deadline_monotonic: float | None = None,
    pinned_window_id: int | None = None,
    check_wait: Callable[[], str | None] = _screen_lock_warning,
) -> None:
    """Run one pre-validated batch step: semantic action, fallback input, wait_for, or bounded wait."""
    if step_action == "wait":
        if is_interrupted is not None and is_interrupted():
            raise UserInterruptedError(input_sent=False)
        await sleep(cast("int", step_parameters["ms"]) / 1000)
        return
    if step_action == "wait_for":
        await _execute_batch_wait_for(
            provider,
            app_id=app_id,
            step_parameters=step_parameters,
            pinned_window_id=pinned_window_id,
            sleep=sleep,
            monotonic_clock=monotonic_clock,
            deadline_monotonic=deadline_monotonic,
            is_interrupted=is_interrupted,
            check_wait=check_wait,
        )
        return
    assert state_id is not None
    step_command = replace(
        command,
        action=cast("DesktopAction", step_action),
        parameters={"app": app_id, "state_id": state_id, **step_parameters},
    )
    if step_action in _SEMANTIC_CONTROL_ACTIONS:
        await execute_semantic_control(
            provider,
            step_command,
            app_id=app_id,
            state_id=state_id,
            allow_value_change=allow_value_change,
        )
        return
    # After an earlier step mutates the AX tree, untargeted keyboard input may still bind to the pinned
    # window (PID/window_id/bounds + normalized chord), while coordinate fallbacks never relax _fresh_state.
    untargeted_keyboard = step_action in {"keypress", "paste", "type_text"} and "element_index" not in step_parameters
    effective_window_fallback = allow_window_fallback or (prior_mutated and untargeted_keyboard)
    await execute_fallback_control(
        provider,
        step_command,
        app_id=app_id,
        state_id=state_id,
        allow_window_fallback=effective_window_fallback,
        allow_value_change=allow_value_change,
        is_interrupted=is_interrupted,
    )


def _required_str_list_parameter(parameters: dict[str, object], key: str) -> list[str]:
    value = parameters.get(key)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        msg = f"Desktop parameter {key} must contain a safe app-local key chord."
        raise DesktopProtocolError(msg)
    try:
        return list(normalize_key_chord(cast("list[str]", value)))
    except ValueError as exc:
        raise DesktopProtocolError(str(exc)) from exc
