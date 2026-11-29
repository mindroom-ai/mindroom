"""Bounded caller ownership for desktop observation references."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.desktop.accessibility import MAX_RETAINED_STATES, STATE_TTL_SECONDS, AccessibilityState
from mindroom.desktop.protocol import (
    DESKTOP_CONTROL_ACTIONS,
    DesktopCommand,
    DesktopProtocolError,
    validate_batch_steps,
)

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True)
class _Observation:
    state: AccessibilityState
    scope: tuple[str, str, str, str]
    expires_at: float
    screenshot_captured: bool = False
    tree_captured: bool = True


@dataclass(frozen=True, slots=True)
class ResolvedBatchStep:
    """One validated, observation-bound step in a desktop batch command."""

    action: str
    parameters: dict[str, object]
    state_id: str | None = None
    allow_window_fallback: bool = False


@dataclass
class DesktopObservations:
    """Bind state and element references to one controller, caller, command session, and app."""

    clock: Callable[[], float] = time.monotonic
    _states: OrderedDict[str, _Observation] = field(default_factory=OrderedDict, init=False)

    def remember(
        self,
        state: AccessibilityState,
        command: DesktopCommand,
        *,
        controller_key: str = "",
        screenshot_captured: bool = False,
        tree_captured: bool = True,
    ) -> None:
        """Retain an observed state without extending existing reference lifetimes."""
        self._prune()
        scope = _scope(command, controller_key)
        previous = self._states.get(state.state_id)
        if previous is not None:
            if previous.scope != scope or previous.state != state:
                msg = "Desktop observation reused a state ID with a different scope or content."
                raise DesktopProtocolError(msg)
            return
        self._states[state.state_id] = _Observation(
            state,
            scope,
            self.clock() + STATE_TTL_SECONDS,
            screenshot_captured=screenshot_captured,
            tree_captured=tree_captured,
        )
        while len(self._states) > MAX_RETAINED_STATES:
            self._states.popitem(last=False)

    def resolve(self, command: DesktopCommand, *, controller_key: str = "") -> DesktopCommand:
        """Validate caller scope and map an opaque ref to its original element index."""
        if command.action == "batch":
            resolved_command, _ = self.resolve_batch(command, controller_key=controller_key)
            return resolved_command
        self._prune()
        observed = self._observed_state(command, command.parameters.get("state_id"), controller_key=controller_key)
        resolved_parameters = _resolve_target_parameters(observed, command.action, command.parameters)
        if resolved_parameters is command.parameters:
            return command
        return replace(command, parameters=resolved_parameters)

    def resolve_batch(
        self,
        command: DesktopCommand,
        *,
        controller_key: str = "",
    ) -> tuple[DesktopCommand, tuple[ResolvedBatchStep, ...]]:
        """Validate and resolve every step in a batch command before step 0 executes."""
        self._prune()
        steps = validate_batch_steps(command.parameters.get("steps"))
        batch_state_id = command.parameters.get("state_id")
        if batch_state_id is not None:
            self._observed_state(command, batch_state_id, controller_key=controller_key)
        resolved_steps: list[ResolvedBatchStep] = []
        resolved_payload_steps: list[dict[str, object]] = []
        has_non_wait_step = False
        for step in steps:
            step_action = str(step["action"])
            if step_action == "wait":
                wait_params: dict[str, object] = {"ms": step["ms"]}
                resolved_steps.append(ResolvedBatchStep(action="wait", parameters=wait_params))
                resolved_payload_steps.append({"action": "wait", **wait_params})
                continue
            has_non_wait_step = True
            step_state_id = step.get("state_id", batch_state_id)
            observed = self._observed_state(command, step_state_id, controller_key=controller_key)
            assert isinstance(step_state_id, str)
            step_body = {key: value for key, value in step.items() if key not in {"action", "state_id"}}
            resolved_body = _resolve_target_parameters(observed, step_action, step_body)
            resolved_steps.append(
                ResolvedBatchStep(
                    action=step_action,
                    parameters=resolved_body,
                    state_id=step_state_id,
                    allow_window_fallback=self.allows_window_fallback(step_state_id),
                ),
            )
            resolved_payload_steps.append({"action": step_action, "state_id": step_state_id, **resolved_body})
        if batch_state_id is None and not has_non_wait_step:
            msg = "Desktop observation is missing or expired; request get_app_state before acting."
            raise DesktopProtocolError(msg)
        resolved_command = replace(command, parameters={**command.parameters, "steps": resolved_payload_steps})
        return resolved_command, tuple(resolved_steps)

    def allows_window_fallback(self, state_id: object) -> bool:
        """Return whether this retained returned observation should use window-level screenshot fallback."""
        if not isinstance(state_id, str):
            return False
        observed = self._states.get(state_id)
        return (
            observed is not None
            and observed.screenshot_captured
            and (not observed.tree_captured or observed.state.truncated or observed.state.stability != "stable")
        )

    def _observed_state(
        self,
        command: DesktopCommand,
        state_id: object,
        *,
        controller_key: str = "",
    ) -> _Observation:
        if not isinstance(state_id, str) or state_id not in self._states:
            msg = "Desktop observation is missing or expired; request get_app_state before acting."
            raise DesktopProtocolError(msg)
        observed = self._states[state_id]
        if observed.scope != _scope(command, controller_key) or observed.state.app_id != command.parameters.get("app"):
            msg = "Desktop observation scope does not match this caller, session, or application."
            raise DesktopProtocolError(msg)
        return observed

    def _prune(self) -> None:
        now = self.clock()
        for state_id, observation in list(self._states.items()):
            if now >= observation.expires_at:
                del self._states[state_id]


def _resolve_target_parameters(
    observed: _Observation,
    action: str,
    parameters: dict[str, object],
) -> dict[str, object]:
    if "element_ref" not in parameters:
        if "element_index" in parameters:
            element_index = parameters["element_index"]
            if type(element_index) is not int or not any(
                element.index == element_index for element in observed.state.elements
            ):
                msg = "Desktop element index is unknown in this observation."
                raise DesktopProtocolError(msg)
            return parameters
        if (
            action in DESKTOP_CONTROL_ACTIONS
            and not observed.screenshot_captured
            and (not observed.tree_captured or observed.state.truncated or observed.state.stability != "stable")
        ):
            msg = "Accessibility fallback requires a stable complete observation; request get_app_state again."
            raise DesktopProtocolError(msg)
        return parameters
    reference = parameters["element_ref"]
    index = next(
        (
            element.index
            for element in observed.state.elements
            if observed.state.element_ref(element.index) == reference
        ),
        None,
    )
    if index is None:
        msg = "Desktop element reference is unknown in this observation."
        raise DesktopProtocolError(msg)
    if "element_index" in parameters and (
        type(parameters["element_index"]) is not int or parameters["element_index"] != index
    ):
        msg = "Desktop element reference and index disagree."
        raise DesktopProtocolError(msg)
    return {
        **{key: value for key, value in parameters.items() if key != "element_ref"},
        "element_index": index,
    }


def _scope(command: DesktopCommand, controller_key: str = "") -> tuple[str, str, str, str]:
    return controller_key, command.requester_id, command.agent_name, command.session_id


__all__ = ["DesktopObservations", "ResolvedBatchStep"]
