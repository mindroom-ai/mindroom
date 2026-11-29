"""Run desktop app input actions through the local GUI provider."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from mindroom.desktop.command_parameters import (
    optional_int_parameter,
    optional_str_parameter,
    reject_unexpected_parameters,
    required_int_parameter,
    required_str_parameter,
)
from mindroom.desktop.input import normalize_key_chord
from mindroom.desktop.protocol import MAX_BATCH_STEP_WAIT_MS, DesktopProtocolError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.desktop.protocol import DesktopAction, DesktopCommand
    from mindroom.desktop.provider import DesktopProvider

_SEMANTIC_CONTROL_ACTIONS = frozenset({"click_element", "set_value", "scroll_element", "perform_action"})


async def execute_semantic_control(
    provider: DesktopProvider,
    command: DesktopCommand,
    *,
    app_id: str,
    state_id: str,
) -> None:
    """Run one accessibility action on an element of the observed app state."""
    parameters = command.parameters
    if command.action == "click_element":
        reject_unexpected_parameters(parameters, allowed=frozenset({"app", "state_id", "element_index"}))
        await asyncio.to_thread(
            provider.click_element,
            app_id=app_id,
            state_id=state_id,
            element_index=required_int_parameter(parameters, "element_index"),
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
) -> None:
    """Run one pointer, text, scroll, or key-chord input against the observed app state."""
    parameters = command.parameters
    fallback_kwargs: dict[str, bool] = {"allow_window_fallback": True} if allow_window_fallback else {}
    if command.action in {"click", "double_click"}:
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "x", "y", "button"}),
        )
        await asyncio.to_thread(
            provider.double_click if command.action == "double_click" else provider.click,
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
            allowed=frozenset(
                {
                    "app",
                    "state_id",
                    "start_x",
                    "start_y",
                    "end_x",
                    "end_y",
                    "duration_ms",
                },
            ),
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
            **fallback_kwargs,
        )
    elif command.action == "type_text":
        reject_unexpected_parameters(parameters, allowed=frozenset({"app", "state_id", "text", "element_index"}))
        text = required_str_parameter(parameters, "text")
        if "element_index" in parameters:
            await asyncio.to_thread(
                provider.type_text,
                app_id=app_id,
                state_id=state_id,
                text=text,
                element_index=required_int_parameter(parameters, "element_index"),
            )
        else:
            await asyncio.to_thread(
                provider.type_text,
                app_id=app_id,
                state_id=state_id,
                text=text,
                **fallback_kwargs,
            )
    elif command.action == "scroll":
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "state_id", "direction", "pages", "x", "y"}),
        )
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
    elif command.action == "keypress":
        reject_unexpected_parameters(parameters, allowed=frozenset({"app", "state_id", "keys", "element_index"}))
        keys = _required_str_list_parameter(parameters, "keys")
        if "element_index" in parameters:
            await asyncio.to_thread(
                provider.keypress,
                app_id=app_id,
                state_id=state_id,
                keys=keys,
                element_index=required_int_parameter(parameters, "element_index"),
            )
        else:
            await asyncio.to_thread(
                provider.keypress,
                app_id=app_id,
                state_id=state_id,
                keys=keys,
                **fallback_kwargs,
            )
    else:
        msg = f"Unsupported fallback desktop action: {command.action}."
        raise DesktopProtocolError(msg)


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
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Run one pre-validated batch step: semantic action, fallback input, or bounded wait."""
    if step_action == "wait":
        reject_unexpected_parameters(step_parameters, allowed=frozenset({"ms"}))
        ms = required_int_parameter(step_parameters, "ms")
        if not 1 <= ms <= MAX_BATCH_STEP_WAIT_MS:
            msg = f"Desktop parameter ms must be between 1 and {MAX_BATCH_STEP_WAIT_MS}."
            raise DesktopProtocolError(msg)
        await sleep(ms / 1000)
        return
    if not isinstance(state_id, str) or not state_id:
        msg = "Desktop parameter state_id must be a non-empty string."
        raise DesktopProtocolError(msg)
    step_command = replace(
        command,
        action=cast("DesktopAction", step_action),
        parameters={"app": app_id, "state_id": state_id, **step_parameters},
    )
    if step_action in _SEMANTIC_CONTROL_ACTIONS:
        await execute_semantic_control(provider, step_command, app_id=app_id, state_id=state_id)
        return
    # After an earlier step mutates the AX tree, untargeted keyboard input may still bind to the pinned
    # window (PID/window_id/bounds + normalized chord), while coordinate fallbacks never relax _fresh_state.
    untargeted_keyboard = step_action in {"keypress", "type_text"} and "element_index" not in step_parameters
    effective_window_fallback = allow_window_fallback or (prior_mutated and untargeted_keyboard)
    await execute_fallback_control(
        provider,
        step_command,
        app_id=app_id,
        state_id=state_id,
        allow_window_fallback=effective_window_fallback,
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
