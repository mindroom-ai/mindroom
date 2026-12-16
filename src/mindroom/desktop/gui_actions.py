"""Run desktop app input actions through the local GUI provider."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityError,
    BoundedBackoff,
    app_access_refusal,
    matches_wait_condition,
)
from mindroom.desktop.command_parameters import (
    optional_int_parameter,
    optional_str_parameter,
    required_str_parameter,
)
from mindroom.desktop.macos_keycodes import macos_keycode_scope
from mindroom.desktop.os_safety import UserInterruptedError
from mindroom.desktop.protocol import (
    DESKTOP_SEMANTIC_CONTROL_ACTIONS,
    MAX_BATCH_STEP_WAIT_MS,
    DesktopProtocolError,
    desktop_wait_state,
    normalize_gui_control_action,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.desktop.accessibility import AccessibilityState, InputDestination
    from mindroom.desktop.os_safety import AppAccessRefusal
    from mindroom.desktop.protocol import DesktopAction, DesktopCommand
    from mindroom.desktop.provider import DesktopProvider

__all__ = ["execute_batch_step", "execute_fallback_control", "execute_semantic_control"]

_GUI_COMMAND_ENVELOPE_KEYS = frozenset({"app", "state_id"})
_BATCH_WAIT_FOR_BACKOFF_SECONDS = (0.05, 0.1, 0.15, 0.25)


def _drop_default_click_options(args: dict[str, object]) -> None:
    if args.get("click_count") == 1:
        args.pop("click_count")
    if args.get("modifiers") == []:
        args.pop("modifiers")


async def execute_semantic_control(
    provider: DesktopProvider,
    command: DesktopCommand,
    *,
    destination: InputDestination,
    allow_value_change: bool = False,
    is_interrupted: Callable[[], bool] | None = None,
) -> None:
    """Run one accessibility action on an element of the observed app state."""
    semantic_executors: dict[str, Callable[..., None]] = {
        "click_element": provider.click_element,
        "set_value": provider.set_value,
        "scroll_element": provider.scroll_element,
        "perform_action": provider.perform_action,
        "select_text": provider.select_text,
    }
    executor = semantic_executors.get(command.action)
    if executor is None:
        msg = f"Unsupported semantic desktop action: {command.action}."
        raise DesktopProtocolError(msg)
    args = normalize_gui_control_action(
        command.action,
        command.parameters,
        allow_element_ref=False,
        allowed_extra_keys=_GUI_COMMAND_ENVELOPE_KEYS,
    )
    if command.action == "click_element":
        _drop_default_click_options(args)
    elif command.action in {"set_value", "select_text"}:
        args["allow_value_change"] = allow_value_change
    await asyncio.to_thread(executor, destination=destination, is_interrupted=is_interrupted, **args)


async def execute_fallback_control(
    provider: DesktopProvider,
    command: DesktopCommand,
    *,
    destination: InputDestination,
    allow_value_change: bool = False,
    is_interrupted: Callable[[], bool] | None = None,
    deadline_monotonic: float | None = None,
) -> None:
    """Run one pointer, text, paste, scroll, or key-chord input against the observed app state."""
    action = command.action
    fallback_executors: dict[str, Callable[..., None]] = {
        "click": provider.click,
        "double_click": provider.double_click,
        "hover": provider.hover,
        "drag": provider.drag,
        "type_text": provider.type_text,
        "paste": provider.paste,
        "scroll": provider.scroll,
        "keypress": provider.keypress,
    }
    executor = fallback_executors.get(action)
    if executor is None:
        msg = f"Unsupported fallback desktop action: {action}."
        raise DesktopProtocolError(msg)
    args = normalize_gui_control_action(
        action,
        command.parameters,
        allow_element_ref=False,
        allowed_extra_keys=_GUI_COMMAND_ENVELOPE_KEYS,
    )
    keys: Sequence[str] = ()
    if action == "click":
        _drop_default_click_options(args)
    elif action == "paste":
        args["fmt"] = args.pop("format")
        args["deadline_monotonic"] = deadline_monotonic
        keys = ("command", "v")
    elif action == "keypress":
        keys = cast("list[str]", args["keys"])
    if action in {"type_text", "paste"}:
        args["allow_value_change"] = allow_value_change
    args["is_interrupted"] = is_interrupted
    if "element_index" in args and destination.validation == "same_window":
        destination = replace(destination, validation="fresh_state")
    with macos_keycode_scope(keys):
        await asyncio.to_thread(executor, destination=destination, **args)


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
    check_wait: Callable[[], AppAccessRefusal | str | None] | None,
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
        error = app_access_refusal(app_id) if check_wait is None else check_wait()
        if error is not None:
            raise AccessibilityError(error)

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
    step_action: str,
    step_parameters: dict[str, object],
    destination: InputDestination | None = None,
    prior_mutated: bool = False,
    allow_value_change: bool = False,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    is_interrupted: Callable[[], bool] | None = None,
    monotonic_clock: Callable[[], float] = time.monotonic,
    deadline_monotonic: float | None = None,
    wait_window_id: int | None = None,
    check_wait: Callable[[], AppAccessRefusal | str | None] | None = None,
) -> None:
    """Run one pre-validated batch step: semantic action, fallback input, wait_for, or bounded wait."""
    if step_action == "wait":
        _raise_if_interrupted(is_interrupted)
        await sleep(cast("int", step_parameters["ms"]) / 1000)
        _raise_if_interrupted(is_interrupted)
        return
    if step_action == "wait_for":
        await _execute_batch_wait_for(
            provider,
            app_id=required_str_parameter(command.parameters, "app"),
            step_parameters=step_parameters,
            pinned_window_id=wait_window_id,
            sleep=sleep,
            monotonic_clock=monotonic_clock,
            deadline_monotonic=deadline_monotonic,
            is_interrupted=is_interrupted,
            check_wait=check_wait,
        )
        return
    assert destination is not None
    step_command = replace(
        command,
        action=cast("DesktopAction", step_action),
        parameters=step_parameters,
    )
    if step_action in DESKTOP_SEMANTIC_CONTROL_ACTIONS:
        await execute_semantic_control(
            provider,
            step_command,
            destination=destination,
            allow_value_change=allow_value_change,
            is_interrupted=is_interrupted,
        )
        return
    # After an earlier step mutates the AX tree, untargeted keyboard input may still bind to the pinned
    # window (PID/window_id/bounds + normalized chord), while coordinate fallbacks never relax _fresh_state.
    untargeted_keyboard = step_action in {"keypress", "paste", "type_text"} and "element_index" not in step_parameters
    if prior_mutated and untargeted_keyboard and not destination.is_screen:
        destination = replace(destination, validation="same_window")
    await execute_fallback_control(
        provider,
        step_command,
        destination=destination,
        allow_value_change=allow_value_change,
        is_interrupted=is_interrupted,
        deadline_monotonic=deadline_monotonic,
    )
