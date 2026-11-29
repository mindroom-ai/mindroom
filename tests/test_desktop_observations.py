"""Caller ownership and expiry of observed desktop references."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.desktop.accessibility import STATE_TTL_SECONDS, AccessibilityElement, AccessibilityState, DesktopRect
from mindroom.desktop.observations import DesktopObservations
from mindroom.desktop.protocol import DesktopCommand, DesktopProtocolError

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


def test_previous_state_returns_newest_complete_stable_observation() -> None:
    """previous_state skips truncated, screenshot-only, unstable, expired, and other-app/scope states."""
    now = 100.0
    cache = DesktopObservations(clock=lambda: now)
    assert cache.previous_state("com.example.Editor") is None

    s1 = replace(STATE, state_id="s1")
    s2 = replace(STATE, state_id="s2")
    other_app = replace(STATE, state_id="other-app", app_id="com.example.Notes")
    truncated = replace(STATE, state_id="trunc", truncated=True, stability="truncated")
    unstable = replace(STATE, state_id="unstable", truncated=False, stability="unstable")
    screenshot_only = replace(STATE, state_id="shot", elements=(), truncated=False, stability="stable")
    other_caller_state = replace(STATE, state_id="other-caller")

    cache.remember(s1, COMMAND)
    cache.remember(s2, COMMAND)
    cache.remember(other_app, COMMAND)
    cache.remember(truncated, COMMAND)
    cache.remember(unstable, COMMAND)
    cache.remember(screenshot_only, COMMAND, screenshot_captured=True, tree_captured=False)
    other_cmd = replace(COMMAND, requester_id="@bob:example.org")
    cache.remember(other_caller_state, other_cmd)

    assert cache.previous_state("com.example.Other") is None
    assert cache.previous_state("com.example.Notes") == other_app
    # Unscoped lookup returns the newest complete matching state.
    assert cache.previous_state("com.example.Editor") == other_caller_state
    # Scoped lookup isolates callers and controllers.
    assert cache.previous_state("com.example.Editor", command=COMMAND) == s2
    assert cache.previous_state("com.example.Editor", command=COMMAND, controller_key="ctrl-b") is None

    # Diff-rendered observations (rendered_full=False) are skipped as diff bases and reject bare element_index.
    diff_only = replace(STATE, state_id="s-diff")
    cache.remember(diff_only, COMMAND, rendered_full=False)
    assert cache.previous_state("com.example.Editor", command=COMMAND) == s2
    with pytest.raises(DesktopProtocolError, match=r"element_ref.*full_state=True"):
        cache.resolve(
            replace(COMMAND, parameters={"app": "com.example.Editor", "state_id": "s-diff", "element_index": 0}),
        )
    resolved_ref = cache.resolve(
        replace(
            COMMAND,
            parameters={"app": "com.example.Editor", "state_id": "s-diff", "element_ref": diff_only.element_ref(0)},
        ),
    )
    assert resolved_ref.parameters["element_index"] == 0

    # Invalidating diff bases makes prior observations ineligible for diffing without breaking resolve().
    cache.invalidate_diff_bases("com.example.Editor")
    assert cache.previous_state("com.example.Editor", command=COMMAND) is None
    assert cache.previous_state("com.example.Notes") == other_app
    assert cache.resolve(replace(COMMAND, parameters={**COMMAND.parameters, "state_id": "s2"})) is not None

    # Expired states are pruned and error messages mention full_state=True.
    now += STATE_TTL_SECONDS + 1.0
    assert cache.previous_state("com.example.Notes") is None
    with pytest.raises(DesktopProtocolError, match="full_state=True"):
        cache.resolve(replace(COMMAND, parameters={**COMMAND.parameters, "state_id": "s2"}))
