"""Run desktop app input actions through the local GUI provider."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, cast

from mindroom.desktop import macos_input_monitor
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityBlockingSheetError,
    AccessibilityError,
    AccessibilityInputRefusedError,
    AccessibilityMenuShortcutDisabledError,
    BoundedBackoff,
    app_access_refusal,
    command_app_scope,
    matches_wait_condition,
)
from mindroom.desktop.command_parameters import (
    optional_int_parameter,
    optional_str_parameter,
    required_str_parameter,
)
from mindroom.desktop.macos_keycodes import macos_keycode_scope
from mindroom.desktop.os_safety import (
    DesktopGUIError,
    DesktopInputOutcomeUnknownError,
    UserInterruptedError,
    UserTakeoverError,
    input_delivery_scope,
)
from mindroom.desktop.protocol import (
    DESKTOP_SEMANTIC_CONTROL_ACTIONS,
    MAX_BATCH_STEP_WAIT_MS,
    DesktopProtocolError,
    desktop_wait_state,
    normalize_gui_control_action,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Sequence
    from typing import Literal

    from mindroom.desktop.accessibility import AccessibilityState, InputDestination
    from mindroom.desktop.macos_input_monitor import PhysicalInputMonitor
    from mindroom.desktop.os_safety import AppAccessRefusal
    from mindroom.desktop.protocol import DesktopAction, DesktopCommand
    from mindroom.desktop.provider import DesktopProvider

__all__ = [
    "InputAuthority",
    "InputMonitorUnavailableError",
    "InputRefusedError",
    "execute_batch_step",
    "execute_fallback_control",
    "execute_semantic_control",
    "gui_input_scope",
    "run_input",
]

_GUI_COMMAND_ENVELOPE_KEYS = frozenset({"app", "state_id"})
_BATCH_WAIT_FOR_BACKOFF_SECONDS = (0.05, 0.1, 0.15, 0.25)


class InputRefusedError(DesktopGUIError):
    """A live delivery guard refused the step before it had an effect."""


class InputMonitorUnavailableError(DesktopGUIError):
    """Native foreground input has no verified keyboard listener."""

    def __init__(self, *, input_sent: bool = False) -> None:
        super().__init__(
            "Mac foreground input stopped: keyboard monitoring is unavailable. Check Input Monitoring and "
            "Accessibility in System Settings > Privacy & Security, restart the helper, then re-observe. Do not retry automatically.",
        )
        self.input_sent = input_sent


@dataclass(slots=True)
class _WaitFocus:
    # A missing identity at the start of a wait can never authorize a later delivery.
    baseline: tuple[object, ...] | None = None
    origin: Literal["batch", "yield"] | None = None
    agent_selected: bool = False

    def pin(self, origin: Literal["batch", "yield"]) -> None:
        focus = macos_input_monitor.foreground_focus()
        if self.origin is not None:
            if focus != self.baseline:
                self.baseline = None
            return
        self.baseline = focus
        self.origin = origin

    def check(self, *, posted: bool) -> None:
        if self.origin is not None and (
            self.baseline is None or macos_input_monitor.foreground_focus() != self.baseline
        ):
            raise UserTakeoverError(input_sent=posted)


@dataclass(frozen=True, slots=True)
class InputAuthority:
    """One command's original authority, shared across its steps and their worker threads."""

    app_id: str
    check: Callable[[], None]
    deadline: float
    monitor: PhysicalInputMonitor | None
    on_yield: Callable[[bool], None] | None
    wait_focus: _WaitFocus = field(default_factory=_WaitFocus)

    def _require_monitor(self, *, posted: bool = False) -> PhysicalInputMonitor:
        """Require live keyboard protection, not just a successful tap startup."""
        if self.monitor is None or not self.monitor.armed:
            raise InputMonitorUnavailableError(input_sent=posted)
        return self.monitor


_authority: ContextVar[InputAuthority | None] = ContextVar("gui_input_authority", default=None)


@contextmanager
def gui_input_scope(authority: InputAuthority) -> Iterator[None]:
    """Keep a batch bound to one grant, including waits and later steps."""
    token = _authority.set(authority)
    try:
        yield
    finally:
        _authority.reset(token)


@dataclass(slots=True)
class _InputStep:
    authority: InputAuthority | None
    loop: asyncio.AbstractEventLoop
    cancelled: threading.Event
    foreground: bool
    check_display: Callable[[], None] | None = None
    check_consent: Callable[[bool], None] | None = None
    posted: bool = False
    keyboard_target: tuple[DesktopProvider, InputDestination] | None = None
    validate: Callable[[bool], None] | None = None

    def check(self) -> None:
        if self.authority is not None:
            self.authority.check()
            if self.foreground and sys.platform == "darwin":
                self.authority._require_monitor(posted=self.posted)
        if self.cancelled.is_set():
            msg = "Desktop input was cancelled."
            raise DesktopGUIError(msg)

    def notify(self, yielding: bool) -> None:
        if self.authority is None:
            return
        if yielding:
            self.authority.wait_focus.pin("yield")
        if self.authority.on_yield is not None:
            self.loop.call_soon_threadsafe(self.authority.on_yield, yielding)

    def mark_posted(self) -> None:
        self.posted = True

    def _check_target(self) -> None:
        # No bridge lock around potentially slow visibility or focus probes. Check the
        # grant and deadline again afterwards, immediately before the effect.
        if self.authority is not None and (refusal := app_access_refusal(self.authority.app_id)):
            raise InputRefusedError(refusal)
        # A native event can be constructed, or a modifier posted, after the provider's
        # preparation check. Fence each actual effect too, never its mandatory release.
        if self.check_display is not None:
            try:
                self.check_display()
            except DesktopGUIError as exc:
                raise InputRefusedError(exc.refusal or str(exc)) from exc

    def before_delivery(self, pointer_down: bool = False) -> None:
        self.check()
        self._check_target()
        try:
            # PID focus is an effect, not permission for the first move. A foreground
            # drag's initial move is not approval to press after a recipient change.
            if self.check_consent is not None and (not self.foreground or not self.posted or pointer_down):
                self.check_consent(self.posted)
            if self.foreground and self.authority is not None and (not self.posted or self.keyboard_target is not None):
                self.authority.wait_focus.check(posted=self.posted)
            if self.validate is not None:
                self.validate(self.posted)
        except UserTakeoverError:
            self.check()  # Losing the tap or grant is not a physical takeover.
            raise
        self.check()

    def prepare(self, action: str) -> bool:
        """Return whether a delayed keyboard step must also prove its layout."""
        if self.check_consent is not None:
            self.check()
            self.check_consent(False)
        if not self.foreground or sys.platform != "darwin" or (auth := self.authority) is None:
            return False
        auth.check()
        self.validate = auth._require_monitor().wait_for_foreground_quiet(
            action,
            check=self.check,
            deadline=auth.deadline,
            on_yield=self.notify,
        )
        # A wait and a yield share one pin, even if all activity expired during
        # the wait. Until the agent selects a recipient, it must match the observation.
        pin = auth.wait_focus
        if pin.origin is None or self.keyboard_target is None:
            return False
        self.check()
        # After selection only an explicit wait can pin the new field, never a human takeover.
        if pin.baseline is None or (pin.agent_selected and pin.origin == "yield"):
            raise UserTakeoverError
        if not pin.agent_selected:
            provider, destination = self.keyboard_target
            provider.verify_screen_recipient(destination.state_id, pin.baseline[:3])
        return True

    async def run(self, action: str, operation: Callable[[], None], keys: Sequence[str]) -> None:
        # Carbon requires the main thread. Only foreground chords need to return
        # here after quiet; all other steps still use a single worker handoff.
        split = bool(keys) and self.foreground and sys.platform == "darwin"
        require_layout = False
        if split:
            require_layout = await asyncio.to_thread(self.prepare, action)
            self.check()

        def deliver() -> None:
            if not split:
                self.prepare(action)
            self.dispatch(operation)

        with macos_keycode_scope(keys, require_layout=require_layout) as resolved:
            if not resolved:
                msg = "Cannot verify the active Mac keyboard layout after a delay. Re-observe before acting."
                raise InputRefusedError(msg)
            await asyncio.to_thread(deliver)

    def dispatch(self, operation: Callable[[], None]) -> None:
        with input_delivery_scope(self):
            try:
                self.before_delivery()
                operation()
            except (UserInterruptedError, AccessibilityBlockingSheetError) as exc:
                # A keyboard guard can report zero chunks after the step already changed focus.
                if self.posted and not exc.input_sent:
                    raise type(exc)(input_sent=True) from exc
                raise
            except DesktopGUIError as exc:
                # A live target guard can refuse inside the provider before our final
                # post hook. AX focus itself is an effect, even without a text packet.
                if type(exc) is AccessibilityError or isinstance(exc, AccessibilityInputRefusedError):
                    self._check_ax_refusal(exc)
                if self.posted and not isinstance(
                    exc,
                    (UserTakeoverError, InputMonitorUnavailableError, AccessibilityError),
                ):
                    raise DesktopInputOutcomeUnknownError(exc.refusal or str(exc)) from exc
                raise

    def _check_ax_refusal(self, exc: AccessibilityError) -> None:
        if self.posted:
            raise DesktopInputOutcomeUnknownError(exc.refusal or str(exc)) from exc
        # Paste wraps a disabled menu item in AccessibilityError to add format-specific recovery advice.
        if (
            exc.refusal is not None
            or isinstance(exc, AccessibilityInputRefusedError)
            or isinstance(exc.__cause__, AccessibilityMenuShortcutDisabledError)
        ):
            raise InputRefusedError(exc.refusal or str(exc)) from exc
        if self.authority is not None:
            self.authority.check()


async def run_input(
    action: str,
    operation: Callable[[], None],
    *,
    target: tuple[DesktopProvider, InputDestination] | None = None,
    keys: Sequence[str] = (),
    check_consent: Callable[[bool], None] | None = None,
) -> None:
    """Run one mutating step, retaining the interlock and tap until its worker finishes cleanup."""
    foreground = target is not None and target[1].is_screen
    step = _InputStep(
        _authority.get(),
        asyncio.get_running_loop(),
        threading.Event(),
        foreground,
        keyboard_target=target if foreground and action in macos_input_monitor.KEYBOARD_ACTIONS else None,
        check_consent=check_consent,
    )
    if target is not None:
        provider, destination = target
        if destination.topology_id is not None:
            step.check_display = partial(provider.verify_input_display, destination)
    worker = asyncio.create_task(step.run(action, operation, keys))
    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError:
        step.cancelled.set()
        drained = asyncio.gather(worker, return_exceptions=True)
        while not drained.done():
            with suppress(asyncio.CancelledError):
                await asyncio.shield(drained)
        raise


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
    await run_input(
        command.action,
        lambda: executor(destination=destination, is_interrupted=is_interrupted, **args),
        target=(provider, destination),
    )


async def execute_fallback_control(
    provider: DesktopProvider,
    command: DesktopCommand,
    *,
    destination: InputDestination,
    allow_value_change: bool = False,
    is_interrupted: Callable[[], bool] | None = None,
    deadline_monotonic: float | None = None,
    check_consent: Callable[[bool], None] | None = None,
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
    elif action == "drag" and "waypoints" in args:
        points = cast("list[dict[str, int]]", args["waypoints"])
        args["waypoints"] = [(point["x"], point["y"]) for point in points]
    elif action == "paste":
        args["fmt"] = args.pop("format")
        args["deadline_monotonic"] = deadline_monotonic
        keys = ("command", "v")
    elif action == "keypress" and "symbolic_hotkey" in args:
        if not destination.is_screen or command_app_scope() != "computer":
            msg = "Symbolic hotkeys require primary-screen under whole-computer control."
            raise DesktopProtocolError(msg)
    elif action == "keypress":
        keys = cast("list[str]", args["keys"])
    if action in {"type_text", "paste"}:
        args["allow_value_change"] = allow_value_change
    args["is_interrupted"] = is_interrupted
    if "element_index" in args and destination.validation == "same_window":
        destination = replace(destination, validation="fresh_state")
    await run_input(
        action,
        lambda: executor(destination=destination, **args),
        target=(provider, destination),
        keys=keys,
        check_consent=check_consent,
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
            raise InputRefusedError(error)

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


def _selects_recipient(action: str, parameters: dict[str, object]) -> bool:
    # A completed step is not a focus selection. Hover, scroll and edits must
    # preserve both the observed keyboard recipient and any earlier delay pin.
    if action == "keypress":
        if "symbolic_hotkey" in parameters:
            return parameters["symbolic_hotkey"] in ("next_window", "spotlight")
        # Use the validated navigation chord, not the application or its field names.
        keys = cast("list[str]", parameters["keys"])
        return keys[-1] == "tab" or (keys[0] == "command" and keys[-1] in {"f", "l", "k"})
    return action in {"click", "double_click", "drag"}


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
    if authority := _authority.get():
        authority.check()
    keyboard = step_action in macos_input_monitor.KEYBOARD_ACTIONS and "element_index" not in step_parameters
    focus = None
    if authority is not None and sys.platform == "darwin" and authority.app_id == PRIMARY_SCREEN_APP_ID:
        focus = authority.wait_focus
        # Keyboard activity may have aged out while a passive pointer step ran.
        if step_action == "wait" or (prior_mutated and keyboard and not focus.agent_selected and focus.origin is None):
            authority._require_monitor()
            await asyncio.to_thread(focus.pin, "batch")
            authority.check()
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
    if prior_mutated and keyboard and not destination.is_screen:
        destination = replace(destination, validation="same_window")
    await execute_fallback_control(
        provider,
        step_command,
        destination=destination,
        allow_value_change=allow_value_change,
        is_interrupted=is_interrupted,
        deadline_monotonic=deadline_monotonic,
    )
    if focus is not None and _selects_recipient(step_action, step_parameters):
        focus.origin = None
        focus.agent_selected = True
