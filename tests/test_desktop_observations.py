"""Caller ownership and expiry of observed desktop references."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.desktop.accessibility import AccessibilityElement, AccessibilityState, DesktopRect
from mindroom.desktop.observations import DesktopObservations, ResolvedBatchStep
from mindroom.desktop.protocol import DesktopCommand, DesktopProtocolError, validate_batch_steps

ELEMENT = AccessibilityElement(0, 0, None, "AXButton", None, "Save", None, True, False, None, ("AXPress",))
STATE = AccessibilityState("snapshot-1", "com.example.Editor", "Editor", DesktopRect(0, 0, 800, 600), (ELEMENT,), False)
COMMAND = DesktopCommand(
    "request",
    "session",
    1,
    1000,
    31000,
    "click_element",
    "@alice:example.org",
    "computer",
    {"app": "com.example.Editor", "state_id": "snapshot-1", "element_index": 0},
)


@pytest.mark.parametrize(
    "changes",
    [
        {"requester_id": "@bob:example.org"},
        {"agent_name": "other"},
        {"session_id": "another"},
        {"parameters": {"app": "com.example.Other", "state_id": "snapshot-1", "element_index": 0}},
    ],
)
def test_reference_cannot_cross_caller_session_or_application(changes: dict[str, object]) -> None:
    """A valid opaque state is not authority for another caller or app."""
    cache = DesktopObservations()
    cache.remember(STATE, COMMAND)
    with pytest.raises(DesktopProtocolError, match="scope"):
        cache.resolve(replace(COMMAND, **changes))


def test_opaque_element_ref_resolves_only_within_original_snapshot() -> None:
    """A wire ref resolves to its observed index without trusting a supplied index."""
    cache = DesktopObservations()
    cache.remember(STATE, COMMAND)
    element_ref = STATE.to_result()["elements"][0]["ref"]
    command = replace(
        COMMAND,
        parameters={
            "app": "com.example.Editor",
            "state_id": "snapshot-1",
            "element_ref": element_ref,
        },
    )
    assert cache.resolve(command).parameters == {
        "app": "com.example.Editor",
        "state_id": "snapshot-1",
        "element_index": 0,
    }
    with pytest.raises(DesktopProtocolError, match="reference"):
        cache.resolve(replace(command, parameters={**command.parameters, "element_ref": "made-up"}))
    with pytest.raises(DesktopProtocolError, match="index"):
        cache.resolve(replace(command, parameters={**command.parameters, "element_index": 1}))


def test_observation_expiry_uses_monotonic_time() -> None:
    """Expired state IDs require a new observation even if their app looks unchanged."""
    now = 0.0
    cache = DesktopObservations(clock=lambda: now)
    cache.remember(STATE, COMMAND)
    now = 119.0
    assert cache.resolve(COMMAND) == COMMAND
    now = 120.0
    with pytest.raises(DesktopProtocolError, match="expired"):
        cache.resolve(COMMAND)


def test_interleaved_observations_remain_usable_until_bounded_eviction() -> None:
    """New observations must not instantly invalidate another admitted caller's state."""
    cache = DesktopObservations()
    cache.remember(STATE, COMMAND)
    for index in range(127):
        cache.remember(replace(STATE, state_id=f"other-{index}"), COMMAND)
    assert cache.resolve(COMMAND) == COMMAND
    cache.remember(replace(STATE, state_id="last"), COMMAND)
    with pytest.raises(DesktopProtocolError, match="expired"):
        cache.resolve(COMMAND)


def test_controller_key_isolates_identical_caller_and_session() -> None:
    """Two pinned controllers with the same requester, agent, and session cannot cross-resolve state."""
    cache = DesktopObservations()
    cache.remember(STATE, COMMAND, controller_key="ctrl-a")
    assert cache.resolve(COMMAND, controller_key="ctrl-a") == COMMAND
    with pytest.raises(DesktopProtocolError, match="scope"):
        cache.resolve(COMMAND, controller_key="ctrl-b")


def test_resolve_rejects_bare_element_index_outside_observed_elements() -> None:
    """Bare element_index cannot target dropped, omitted, out-of-range, or boolean indexes."""
    cache = DesktopObservations()
    cache.remember(STATE, COMMAND)
    assert cache.resolve(COMMAND) == COMMAND
    for bad_index in (1, -1, True, False, "0"):
        bad = replace(COMMAND, parameters={**COMMAND.parameters, "element_index": bad_index})
        with pytest.raises(DesktopProtocolError, match="index"):
            cache.resolve(bad)

    screenshot_state = replace(STATE, state_id="shot-only", elements=())
    cache.remember(screenshot_state, COMMAND)
    bare = replace(COMMAND, parameters={"app": "com.example.Editor", "state_id": "shot-only", "element_index": 0})
    with pytest.raises(DesktopProtocolError, match="index"):
        cache.resolve(bare)


@pytest.mark.parametrize(
    "state_updates",
    [
        {"truncated": True, "stability": "truncated"},
        {"truncated": False, "stability": "unstable"},
    ],
)
def test_resolve_rejects_fallback_input_on_incomplete_or_unstable_observations(
    state_updates: dict[str, object],
) -> None:
    """Coordinate and untargeted keyboard fallbacks require a stable complete observation."""
    cache = DesktopObservations()
    degraded = replace(STATE, **state_updates)
    cache.remember(degraded, COMMAND)
    fallback = replace(
        COMMAND,
        action="click",
        parameters={"app": "com.example.Editor", "state_id": "snapshot-1", "x": 100, "y": 100, "button": "left"},
    )
    with pytest.raises(DesktopProtocolError, match="stable complete observation"):
        cache.resolve(fallback)
    # Retained semantic element actions remain valid on truncated states.
    assert cache.resolve(COMMAND) == COMMAND


@pytest.mark.parametrize(
    ("state_updates", "tree_captured"),
    [
        ({"truncated": True, "stability": "truncated"}, True),
        ({"truncated": False, "stability": "unstable"}, True),
        ({"elements": (), "truncated": False, "stability": "stable"}, False),
    ],
)
def test_screenshot_backed_observation_allows_fallback_while_screenshotless_rejects(
    state_updates: dict[str, object],
    tree_captured: bool,
) -> None:
    """Delivered screenshots unlock coordinate/keyboard fallback; missing screenshots fail closed."""
    cache = DesktopObservations()
    degraded = replace(STATE, **state_updates)
    cache.remember(degraded, COMMAND, screenshot_captured=True, tree_captured=tree_captured)
    assert cache.allows_window_fallback("snapshot-1") is True
    for action, params in (
        ("click", {"x": 100, "y": 100, "button": "left"}),
        ("type_text", {"text": "hello"}),
        ("keypress", {"keys": ["enter"]}),
    ):
        fallback = replace(
            COMMAND,
            action=action,
            parameters={"app": "com.example.Editor", "state_id": "snapshot-1", **params},
        )
        assert cache.resolve(fallback) == fallback

    no_shot = replace(degraded, state_id="snapshot-no-shot")
    cache.remember(no_shot, COMMAND, screenshot_captured=False, tree_captured=tree_captured)
    assert cache.allows_window_fallback("snapshot-no-shot") is False
    rejected = replace(
        COMMAND,
        action="click",
        parameters={"app": "com.example.Editor", "state_id": "snapshot-no-shot", "x": 100, "y": 100, "button": "left"},
    )
    with pytest.raises(DesktopProtocolError, match="stable complete observation"):
        cache.resolve(rejected)

    complete = replace(STATE, state_id="snapshot-complete", truncated=False, stability="stable")
    cache.remember(complete, COMMAND, screenshot_captured=True, tree_captured=True)
    assert cache.allows_window_fallback("snapshot-complete") is False


def test_batch_resolution_maps_refs_per_step_state_ids_and_window_fallback_flags() -> None:
    """Batch resolution resolves refs across default and per-step states and carries per-step fallback flags."""
    cache = DesktopObservations()
    cache.remember(STATE, COMMAND, screenshot_captured=False, tree_captured=True)
    truncated = replace(STATE, state_id="snapshot-2", truncated=True, stability="truncated")
    cache.remember(truncated, COMMAND, screenshot_captured=True, tree_captured=True)
    ref_1 = STATE.element_ref(0)
    ref_2 = truncated.element_ref(0)

    batch_cmd = replace(
        COMMAND,
        action="batch",
        parameters={
            "app": "com.example.Editor",
            "state_id": "snapshot-1",
            "steps": [
                {"action": "set_value", "element_ref": ref_1, "value": "hello"},
                {"action": "wait", "ms": 200},
                {"action": "keypress", "element_ref": ref_1, "keys": ["Return"]},
                {"action": "click", "state_id": "snapshot-2", "x": 100, "y": 200},
                {"action": "click_element", "state_id": "snapshot-2", "element_ref": ref_2},
            ],
        },
    )
    steps = cache.resolve_batch(batch_cmd, validate_batch_steps(batch_cmd.parameters["steps"]))
    assert steps == (
        ResolvedBatchStep(
            action="set_value",
            parameters={"element_index": 0, "value": "hello"},
            state_id="snapshot-1",
            allow_window_fallback=False,
        ),
        ResolvedBatchStep(action="wait", parameters={"ms": 200}, state_id=None, allow_window_fallback=False),
        ResolvedBatchStep(
            action="keypress",
            parameters={"element_index": 0, "keys": ["return"]},
            state_id="snapshot-1",
            allow_window_fallback=False,
        ),
        ResolvedBatchStep(
            action="click",
            parameters={"x": 100, "y": 200, "button": "left"},
            state_id="snapshot-2",
            allow_window_fallback=True,
        ),
        ResolvedBatchStep(
            action="click_element",
            parameters={"element_index": 0},
            state_id="snapshot-2",
            allow_window_fallback=True,
        ),
    )


def test_batch_resolution_fails_closed_when_any_step_has_bad_ref_scope_app_ttl_or_stability() -> None:
    """Any invalid step in a batch fails resolution before step 0 runs."""
    now = 0.0
    cache = DesktopObservations(clock=lambda: now)
    cache.remember(STATE, COMMAND, screenshot_captured=False, tree_captured=True)
    other_app = replace(STATE, state_id="other-app", app_id="com.example.Other")
    cache.remember(other_app, replace(COMMAND, parameters={"app": "com.example.Other"}))
    other_caller = replace(STATE, state_id="other-caller")
    cache.remember(other_caller, replace(COMMAND, requester_id="@bob:example.org"))
    no_shot_truncated = replace(STATE, state_id="truncated-no-shot", truncated=True, stability="truncated")
    cache.remember(no_shot_truncated, COMMAND, screenshot_captured=False, tree_captured=True)
    ref_0 = STATE.element_ref(0)

    def make_batch(steps: list[dict[str, object]], *, state_id: str | None = "snapshot-1") -> DesktopCommand:
        params: dict[str, object] = {"app": "com.example.Editor", "steps": steps}
        if state_id is not None:
            params["state_id"] = state_id
        return replace(COMMAND, action="batch", parameters=params)

    for cmd, pattern in (
        (
            make_batch(
                [{"action": "click_element", "element_ref": ref_0}, {"action": "click_element", "element_ref": "bad"}],
            ),
            "reference",
        ),
        (
            make_batch([{"action": "click_element", "element_ref": ref_0, "element_index": 1}]),
            "disagree",
        ),
        (
            make_batch(
                [
                    {"action": "click_element", "element_ref": ref_0},
                    {"action": "click_element", "state_id": "other-app", "element_index": 0},
                ],
            ),
            "scope",
        ),
        (
            make_batch([{"action": "click_element", "state_id": "other-caller", "element_index": 0}]),
            "scope",
        ),
        (
            make_batch([{"action": "click", "state_id": "truncated-no-shot", "x": 10, "y": 20}]),
            "stable complete observation",
        ),
        (
            make_batch([{"action": "wait", "ms": 100}], state_id=None),
            "missing or expired",
        ),
        (
            make_batch([{"action": "click_element", "element_ref": ref_0}], state_id="missing"),
            "missing or expired",
        ),
    ):
        with pytest.raises(DesktopProtocolError, match=pattern):
            cache.resolve_batch(cmd, validate_batch_steps(cmd.parameters["steps"]))

    # Expired TTL rejects the batch.
    now = 120.0
    expired_batch = make_batch([{"action": "click_element", "element_ref": ref_0}])
    with pytest.raises(DesktopProtocolError, match="expired"):
        cache.resolve_batch(expired_batch, validate_batch_steps(expired_batch.parameters["steps"]))
