"""Bounded caller ownership for desktop observation references."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.desktop.accessibility import (
    MAX_RETAINED_STATES,
    STATE_TTL_SECONDS,
    AccessibilityElement,
    AccessibilityState,
)
from mindroom.desktop.protocol import DESKTOP_CONTROL_ACTIONS, DesktopCommand, DesktopProtocolError

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True)
class ObservedRootRef:
    """One validated element reference resolved from a retained caller observation."""

    state_id: str
    element_index: int
    element: AccessibilityElement


@dataclass(frozen=True, slots=True)
class _Observation:
    state: AccessibilityState
    scope: tuple[str, str, str, str]
    expires_at: float
    screenshot_captured: bool = False
    tree_captured: bool = True
    filtered: bool = False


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
        filtered: bool | None = None,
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
        is_filtered = state.filtered if filtered is None else filtered
        self._states[state.state_id] = _Observation(
            state,
            scope,
            self.clock() + STATE_TTL_SECONDS,
            screenshot_captured=screenshot_captured,
            tree_captured=tree_captured,
            filtered=is_filtered,
        )
        while len(self._states) > MAX_RETAINED_STATES:
            self._states.popitem(last=False)

    def resolve(self, command: DesktopCommand, *, controller_key: str = "") -> DesktopCommand:
        """Validate caller scope and map an opaque ref to its original element index."""
        self._prune()
        state_id = command.parameters.get("state_id")
        if not isinstance(state_id, str) or state_id not in self._states:
            msg = "Desktop observation is missing or expired; request get_app_state before acting."
            raise DesktopProtocolError(msg)
        observed = self._states[state_id]
        if observed.scope != _scope(command, controller_key) or observed.state.app_id != command.parameters.get("app"):
            msg = "Desktop observation scope does not match this caller, session, or application."
            raise DesktopProtocolError(msg)
        if "element_ref" not in command.parameters:
            return _resolve_without_ref(command, observed)
        reference = command.parameters["element_ref"]
        refs = observed.state.element_refs()
        index = next(
            (element.index for element in observed.state.elements if refs.get(element.index) == reference),
            None,
        )
        if index is None:
            msg = "Desktop element reference is unknown in this observation."
            raise DesktopProtocolError(msg)
        if "element_index" in command.parameters and (
            type(command.parameters["element_index"]) is not int or command.parameters["element_index"] != index
        ):
            msg = "Desktop element reference and index disagree."
            raise DesktopProtocolError(msg)
        parameters = {key: value for key, value in command.parameters.items() if key != "element_ref"}
        return replace(command, parameters={**parameters, "element_index": index})

    def resolve_root_ref(self, command: DesktopCommand, *, controller_key: str = "") -> ObservedRootRef:
        """Resolve a previously observed ``root_ref`` within the caller's scope, app, and TTL."""
        self._prune()
        root_ref = command.parameters.get("root_ref")
        app_id = command.parameters.get("app")
        if not isinstance(root_ref, str) or not root_ref:
            msg = "Desktop parameter root_ref must be a non-empty string."
            raise DesktopProtocolError(msg)
        scope = _scope(command, controller_key)
        cross_scope_match = False
        for observed in reversed(self._states.values()):
            refs = observed.state.element_refs()
            matched = next(
                (element for element in observed.state.elements if refs.get(element.index) == root_ref),
                None,
            )
            if matched is None:
                continue
            if observed.scope != scope or observed.state.app_id != app_id:
                cross_scope_match = True
                continue
            return ObservedRootRef(
                state_id=observed.state.state_id,
                element_index=matched.index,
                element=matched,
            )
        if cross_scope_match:
            msg = "Desktop observation scope does not match this caller, session, or application."
            raise DesktopProtocolError(msg)
        msg = "Desktop root_ref is unknown or expired; request get_app_state again."
        raise DesktopProtocolError(msg)

    def allows_window_fallback(self, state_id: object) -> bool:
        """Return whether this retained returned observation should use window-level screenshot fallback."""
        if not isinstance(state_id, str):
            return False
        observed = self._states.get(state_id)
        return (
            observed is not None
            and not observed.filtered
            and not observed.state.filtered
            and observed.screenshot_captured
            and (not observed.tree_captured or observed.state.truncated or observed.state.stability != "stable")
        )

    def _prune(self) -> None:
        now = self.clock()
        for state_id, observation in list(self._states.items()):
            if now >= observation.expires_at:
                del self._states[state_id]


def _resolve_without_ref(command: DesktopCommand, observed: _Observation) -> DesktopCommand:
    if "element_index" in command.parameters:
        element_index = command.parameters["element_index"]
        if type(element_index) is not int or not any(
            element.index == element_index for element in observed.state.elements
        ):
            msg = "Desktop element index is unknown in this observation."
            raise DesktopProtocolError(msg)
        return command
    if command.action in DESKTOP_CONTROL_ACTIONS:
        if observed.filtered or observed.state.filtered:
            msg = "Accessibility fallback requires an unfiltered observation; request get_app_state again."
            raise DesktopProtocolError(msg)
        if not observed.screenshot_captured and (
            not observed.tree_captured or observed.state.truncated or observed.state.stability != "stable"
        ):
            msg = "Accessibility fallback requires a stable complete observation; request get_app_state again."
            raise DesktopProtocolError(msg)
    return command


def _scope(command: DesktopCommand, controller_key: str = "") -> tuple[str, str, str, str]:
    return controller_key, command.requester_id, command.agent_name, command.session_id


__all__ = ["DesktopObservations", "ObservedRootRef"]
