"""Bounded caller ownership for desktop observation references."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.desktop.accessibility import MAX_RETAINED_STATES, STATE_TTL_SECONDS, AccessibilityState
from mindroom.desktop.protocol import DESKTOP_CONTROL_ACTIONS, DesktopCommand, DesktopProtocolError

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True)
class ObservedRootRef:
    """One validated element reference resolved from a retained caller observation."""

    state_id: str
    element_index: int


@dataclass(frozen=True, slots=True)
class _Observation:
    state: AccessibilityState
    scope: tuple[str, str, str, str]
    expires_at: float
    screenshot_captured: bool = False
    tree_captured: bool = True
    pinned_window_id: int | None = None
    rendered_full: bool = True
    diff_base_eligible: bool = True
    include_bounds: bool = False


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
        pinned_window_id: int | None = None,
        rendered_full: bool = True,
        include_bounds: bool = False,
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
            pinned_window_id=pinned_window_id,
            rendered_full=rendered_full,
            diff_base_eligible=(
                rendered_full
                and tree_captured
                and not state.truncated
                and not state.filtered
                and state.stability == "stable"
            ),
            include_bounds=include_bounds,
        )
        while len(self._states) > MAX_RETAINED_STATES:
            self._states.popitem(last=False)

    def resolve(self, command: DesktopCommand, *, controller_key: str = "") -> DesktopCommand:
        """Validate caller scope and map an opaque ref to its original element index."""
        self._prune()
        state_id = command.parameters.get("state_id")
        if not isinstance(state_id, str) or state_id not in self._states:
            msg = (
                "Desktop observation is missing or expired; request get_app_state before acting "
                "(pass full_state=True on desktop_read(action='get_app_state') for a complete tree)."
            )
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
        """Resolve a previously observed ``root_ref`` unambiguously within the caller's scope, app, and TTL."""
        self._prune()
        root_ref = command.parameters.get("root_ref")
        app_id = command.parameters.get("app")
        if not isinstance(root_ref, str) or not root_ref:
            msg = "Desktop parameter root_ref must be a non-empty string."
            raise DesktopProtocolError(msg)
        scope = _scope(command, controller_key)
        matches: list[ObservedRootRef] = []
        cross_scope_match = False
        for observed in self._states.values():
            refs = observed.state.element_refs()
            matched_index = next((idx for idx, token in refs.items() if token == root_ref), None)
            if matched_index is None:
                continue
            if observed.scope != scope or observed.state.app_id != app_id:
                cross_scope_match = True
                continue
            matches.append(ObservedRootRef(state_id=observed.state.state_id, element_index=matched_index))
        if len(matches) > 1:
            msg = "Desktop root_ref is ambiguous across retained observations; request get_app_state again."
            raise DesktopProtocolError(msg)
        if len(matches) == 1:
            return matches[0]
        if cross_scope_match:
            msg = "Desktop observation scope does not match this caller, session, or application."
            raise DesktopProtocolError(msg)
        msg = "Desktop root_ref is unknown or expired; request get_app_state again."
        raise DesktopProtocolError(msg)

    def invalidate_diff_bases(self, app_id: str) -> None:
        """Mark all retained observations for ``app_id`` ineligible as future diff bases."""
        for state_id, observation in list(self._states.items()):
            if observation.state.app_id == app_id and observation.diff_base_eligible:
                self._states[state_id] = replace(observation, diff_base_eligible=False)

    def previous_state(
        self,
        app_id: str,
        *,
        command: DesktopCommand | None = None,
        controller_key: str = "",
        include_bounds: bool = False,
        window_id: int | None = None,
        pinned_window_id: int | None = None,
    ) -> AccessibilityState | None:
        """Return the newest eligible full-rendered, complete, unfiltered, stable retained state for ``app_id`` and window."""
        self._prune()
        expected_scope = _scope(command, controller_key) if command is not None else None
        for observation in reversed(self._states.values()):
            state = observation.state
            if (
                state.app_id == app_id
                and (expected_scope is None or observation.scope == expected_scope)
                and state.window_id == window_id
                and observation.pinned_window_id == pinned_window_id
                and observation.rendered_full
                and observation.diff_base_eligible
                and observation.tree_captured
                and not state.truncated
                and not state.filtered
                and state.stability == "stable"
            ):
                return state if (not include_bounds or observation.include_bounds) else None
        return None

    def allows_window_fallback(self, state_id: object) -> bool:
        """Return whether this retained returned observation should use window-level screenshot fallback."""
        if not isinstance(state_id, str):
            return False
        observed = self._states.get(state_id)
        return (
            observed is not None
            and not observed.state.filtered
            and observed.screenshot_captured
            and (not observed.tree_captured or observed.state.truncated or observed.state.stability != "stable")
        )

    def pinned_window_id(self, state_id: object) -> int | None:
        """Return the explicit window_id pinned to this retained observation, if any."""
        if not isinstance(state_id, str):
            return None
        observed = self._states.get(state_id)
        return None if observed is None else observed.pinned_window_id

    def _prune(self) -> None:
        now = self.clock()
        for state_id, observation in list(self._states.items()):
            if now >= observation.expires_at:
                del self._states[state_id]


def _resolve_without_ref(command: DesktopCommand, observed: _Observation) -> DesktopCommand:
    if "element_index" in command.parameters:
        if observed.tree_captured and not observed.rendered_full:
            msg = (
                "Delta observations do not accept bare element_index; pass element_ref "
                "or request desktop_read(action='get_app_state', full_state=True) for a complete tree."
            )
            raise DesktopProtocolError(msg)
        element_index = command.parameters["element_index"]
        if type(element_index) is not int or not any(
            element.index == element_index for element in observed.state.elements
        ):
            msg = "Desktop element index is unknown in this observation."
            raise DesktopProtocolError(msg)
        return command
    if command.action in DESKTOP_CONTROL_ACTIONS:
        if observed.state.filtered:
            msg = (
                "Accessibility fallback requires an unfiltered observation; request get_app_state again "
                "(pass full_state=True on desktop_read(action='get_app_state') for a complete tree)."
            )
            raise DesktopProtocolError(msg)
        if not observed.screenshot_captured and (
            not observed.tree_captured or observed.state.truncated or observed.state.stability != "stable"
        ):
            msg = (
                "Accessibility fallback requires a stable complete observation; request get_app_state again "
                "(pass full_state=True on desktop_read(action='get_app_state') for a complete tree)."
            )
            raise DesktopProtocolError(msg)
    return command


def _scope(command: DesktopCommand, controller_key: str = "") -> tuple[str, str, str, str]:
    return controller_key, command.requester_id, command.agent_name, command.session_id


__all__ = ["DesktopObservations", "ObservedRootRef"]
