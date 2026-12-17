"""Bounded caller ownership for desktop observation references."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.desktop.accessibility import (
    MAX_RETAINED_STATES,
    PRIMARY_SCREEN_APP_ID,
    STATE_TTL_SECONDS,
    AccessibilityElement,
    AccessibilityState,
    DesktopWindowInfo,
    InputDestination,
    state_fingerprint,
)
from mindroom.desktop.os_safety import redact_sensitive_text
from mindroom.desktop.protocol import DESKTOP_CONTROL_ACTIONS, DesktopCommand, DesktopProtocolError

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True)
class ObservedRootRef:
    """One validated element reference resolved from a retained caller observation."""

    state_id: str
    element_index: int


@dataclass(frozen=True, slots=True)
class ResolvedBatchStep:
    """One validated, observation-bound step in a desktop batch command."""

    action: str
    parameters: dict[str, object]
    destination: InputDestination | None = None


@dataclass(frozen=True, slots=True)
class _Observation:
    state: AccessibilityState
    scope: tuple[str, str, str, str]
    expires_at: float
    screenshot_captured: bool = False
    tree_captured: bool = True
    fingerprint_valid: bool = True
    pinned_window_id: int | None = None
    rendered_full: bool = True
    diff_base_eligible: bool = True
    input_valid: bool = True
    delivered: bool = False
    include_bounds: bool = False
    raw_fingerprint: str | None = None

    def input_destination(self) -> InputDestination:
        state = self.state
        window_fallback = (
            state.app_id != PRIMARY_SCREEN_APP_ID
            and not state.filtered
            and self.screenshot_captured
            and (not self.tree_captured or state.truncated or state.stability != "stable")
        )
        return InputDestination(
            state.app_id,
            state.state_id,
            window_id=state.window_id,
            pinned_window_id=self.pinned_window_id,
            display_id=state.display_id,
            topology_id=state.topology_id,
            active_image_rect=state.active_image_rect,
            requires_computer=state.requires_computer,
            validation="same_window" if window_fallback else "fresh_state",
        )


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
        raw_fingerprint: str | None = None,
    ) -> None:
        """Retain a redacted observed state without extending existing reference lifetimes."""
        self._prune()
        scope = _scope(command, controller_key)
        sanitized = redact_accessibility_state(state)
        previous = self._states.get(sanitized.state_id)
        if previous is not None:
            if previous.scope != scope or previous.state != sanitized:
                msg = "Desktop observation reused a state ID with a different scope or content."
                raise DesktopProtocolError(msg)
            return
        fingerprint = (
            raw_fingerprint
            if raw_fingerprint is not None
            else (
                state_fingerprint(state)
                if tree_captured
                and not sanitized.truncated
                and not sanitized.filtered
                and sanitized.app_id != PRIMARY_SCREEN_APP_ID
                else None
            )
        )
        self._states[sanitized.state_id] = _Observation(
            sanitized,
            scope,
            self.clock() + STATE_TTL_SECONDS,
            screenshot_captured=screenshot_captured,
            tree_captured=tree_captured,
            pinned_window_id=pinned_window_id,
            rendered_full=rendered_full,
            diff_base_eligible=(
                rendered_full
                and tree_captured
                and not sanitized.truncated
                and not sanitized.filtered
                and sanitized.stability == "stable"
            ),
            include_bounds=include_bounds,
            raw_fingerprint=fingerprint,
        )
        while len(self._states) > MAX_RETAINED_STATES:
            self._states.popitem(last=False)

    def resolve(self, command: DesktopCommand, *, controller_key: str = "") -> DesktopCommand:
        """Validate caller scope and map an opaque ref to its original element index."""
        self._prune()
        observed = self._observed_state(command, command.parameters.get("state_id"), controller_key=controller_key)
        resolved_parameters = _resolve_target_parameters(observed, command.action, command.parameters)
        if resolved_parameters is command.parameters:
            return command
        return replace(command, parameters=resolved_parameters)

    def resolve_batch(
        self,
        command: DesktopCommand,
        steps: list[dict[str, object]],
        *,
        controller_key: str = "",
    ) -> tuple[ResolvedBatchStep, ...]:
        """Resolve every pre-validated step in a batch command before step 0 executes."""
        self._prune()
        batch_state_id = command.parameters.get("state_id")
        if batch_state_id is not None:
            self._observed_state(command, batch_state_id, controller_key=controller_key)
        resolved_steps: list[ResolvedBatchStep] = []
        has_non_wait_step = False
        for step in steps:
            step_action = str(step["action"])
            if step_action == "wait":
                resolved_steps.append(ResolvedBatchStep(action="wait", parameters={"ms": step["ms"]}))
                continue
            if step_action == "wait_for":
                has_non_wait_step = True
                wait_for_body = {key: value for key, value in step.items() if key != "action"}
                resolved_steps.append(ResolvedBatchStep(action="wait_for", parameters=wait_for_body))
                continue
            has_non_wait_step = True
            step_state_id = step.get("state_id", batch_state_id)
            observed = self._observed_state(command, step_state_id, controller_key=controller_key)
            step_body = {key: value for key, value in step.items() if key not in {"action", "state_id"}}
            resolved_steps.append(
                ResolvedBatchStep(
                    action=step_action,
                    parameters=_resolve_target_parameters(observed, step_action, step_body),
                    destination=observed.input_destination(),
                ),
            )
        if batch_state_id is None and not has_non_wait_step:
            msg = (
                "Desktop observation is missing or expired; request get_app_state before acting "
                "(pass full_state=True on desktop_read(action='get_app_state') for a complete tree)."
            )
            raise DesktopProtocolError(msg)
        return tuple(resolved_steps)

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

    def invalidate_inputs(self, controller_key: str) -> None:
        """Require a fresh observation after takeover, even if the original lease survives."""
        for state_id, observation in list(self._states.items()):
            if observation.scope[0] == controller_key:
                self._states[state_id] = replace(observation, input_valid=False, diff_base_eligible=False)

    def mark_delivered(self, state_id: str, *, controller_key: str = "") -> None:
        """Allow a retained full tree to become a diff base only once sent to its controller."""
        observation = self._states.get(state_id)
        if observation is not None and observation.scope[0] == controller_key and observation.diff_base_eligible:
            self._states[state_id] = replace(observation, delivered=True)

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
        """Return the newest delivered diff base for the same app and window."""
        self._prune()
        expected_scope = _scope(command, controller_key) if command is not None else None
        for observation in reversed(self._states.values()):
            state = observation.state
            if (
                state.app_id == app_id
                and (expected_scope is None or observation.scope == expected_scope)
                and state.window_id == window_id
                and observation.pinned_window_id == pinned_window_id
                and observation.diff_base_eligible
                and observation.delivered
            ):
                return state if (not include_bounds or observation.include_bounds) else None
        return None

    def state_fingerprint(self, state_id: object) -> str | None:
        """Return the structural fingerprint for an unmutated complete unfiltered retained tree observation.

        When ``state_id`` is an earlier diff base whose own fingerprint was invalidated by a prior action,
        reuse the newest unmutated complete tree observation for the exact same scope and window target so
        subsequent actions on unchanged ``diff.base_state_id`` refs still get change-aware auto-wait.
        """
        if not isinstance(state_id, str):
            return None
        observed = self._states.get(state_id)
        if observed is None:
            return None
        target = observed
        if not target.fingerprint_valid:
            target = next(
                (
                    candidate
                    for candidate in reversed(self._states.values())
                    if candidate.scope == observed.scope
                    and candidate.state.app_id == observed.state.app_id
                    and candidate.state.window_id == observed.state.window_id
                    and candidate.pinned_window_id == observed.pinned_window_id
                ),
                observed,
            )
        if (
            not target.fingerprint_valid
            or not target.tree_captured
            or target.state.truncated
            or target.state.filtered
            or target.state.app_id == PRIMARY_SCREEN_APP_ID
        ):
            return None
        return target.raw_fingerprint or state_fingerprint(target.state)

    def invalidate_fingerprints(self, app_id: str) -> None:
        """Mark retained fingerprints for ``app_id`` stale after a mutating control action runs."""
        for state_id, observed in list(self._states.items()):
            if observed.state.app_id == app_id and observed.fingerprint_valid:
                self._states[state_id] = replace(observed, fingerprint_valid=False)

    def input_destination(self, state_id: object) -> InputDestination | None:
        """Return the input binding for a previously validated observation ID, if supplied."""
        observed = self._states.get(state_id) if isinstance(state_id, str) else None
        return None if observed is None else observed.input_destination()

    def _observed_state(
        self,
        command: DesktopCommand,
        state_id: object,
        *,
        controller_key: str = "",
    ) -> _Observation:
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
        if command.action in DESKTOP_CONTROL_ACTIONS:
            if not observed.input_valid:
                msg = "User interrupted control; request get_app_state before acting again."
                raise DesktopProtocolError(msg)
            if observed.state.requires_computer and not observed.screenshot_captured:
                msg = "Display control requires a fresh screenshot of the selected display."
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
            if observed.tree_captured and not observed.rendered_full:
                msg = (
                    "Delta observations do not accept bare element_index; pass element_ref "
                    "or request desktop_read(action='get_app_state', full_state=True) for a complete tree."
                )
                raise DesktopProtocolError(msg)
            element_index = parameters["element_index"]
            if type(element_index) is not int or not any(
                element.index == element_index for element in observed.state.elements
            ):
                msg = "Desktop element index is unknown in this observation."
                raise DesktopProtocolError(msg)
            return parameters
        if action in DESKTOP_CONTROL_ACTIONS:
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
        return parameters
    reference = parameters["element_ref"]
    refs = observed.state.element_refs()
    index = next(
        (element.index for element in observed.state.elements if refs.get(element.index) == reference),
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


def _redact_element(element: AccessibilityElement) -> AccessibilityElement:
    name = redact_sensitive_text(element.name) if element.name is not None else None
    description = redact_sensitive_text(element.description) if element.description is not None else None
    placeholder = redact_sensitive_text(element.placeholder) if element.placeholder is not None else None
    value = element.value
    if isinstance(value, str):
        # Preserve AXSecureTextField masking (already None or bullet glyphs) while still scrubbing any leaked secrets.
        is_secure = element.role == "AXSecureTextField" or element.subrole == "AXSecureTextField"
        if not (is_secure and value and set(value) <= {"•", "*", "●"}):
            value = redact_sensitive_text(value)
    if (
        name == element.name
        and value == element.value
        and description == element.description
        and placeholder == element.placeholder
    ):
        return element
    return replace(element, name=name, value=value, description=description, placeholder=placeholder)


def _redact_window(window: DesktopWindowInfo) -> DesktopWindowInfo:
    if window.title is None:
        return window
    title = redact_sensitive_text(window.title)
    return window if title == window.title else replace(window, title=title)


def redact_accessibility_state(state: AccessibilityState) -> AccessibilityState:
    """Scrub credentials and sensitive tokens from AX state text fields before sending to the model."""
    app_name = redact_sensitive_text(state.app_name)
    window_title = redact_sensitive_text(state.window_title) if state.window_title is not None else None
    windows = tuple(_redact_window(window) for window in state.windows)
    elements = tuple(_redact_element(element) for element in state.elements)
    if (
        app_name == state.app_name
        and window_title == state.window_title
        and all(new is old for new, old in zip(windows, state.windows, strict=True))
        and all(new is old for new, old in zip(elements, state.elements, strict=True))
    ):
        return state
    return replace(state, app_name=app_name, window_title=window_title, windows=windows, elements=elements)


def _scope(command: DesktopCommand, controller_key: str = "") -> tuple[str, str, str, str]:
    return controller_key, command.requester_id, command.agent_name, command.session_id


__all__ = ["DesktopObservations", "ObservedRootRef", "ResolvedBatchStep", "redact_accessibility_state"]
