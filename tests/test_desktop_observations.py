"""Caller ownership and expiry of observed desktop references."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.desktop.accessibility import AccessibilityElement, AccessibilityState, DesktopRect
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


def test_filtered_observations_disallow_window_fallback_but_allow_returned_element_actions() -> None:
    """Filtered reads never unlock untargeted coordinate fallback, even with screenshots or truncation."""
    cache = DesktopObservations()
    kept = AccessibilityElement(3, 1, 0, "AXButton", None, "Save", None, True, False, None, ("AXPress",))
    filtered_state = replace(
        STATE,
        state_id="filtered-1",
        elements=(kept,),
        truncated=True,
        stability="truncated",
        filtered=True,
    )
    cache.remember(filtered_state, COMMAND, screenshot_captured=True, tree_captured=True)

    assert cache.allows_window_fallback("filtered-1") is False
    for action, params in (
        ("click", {"x": 100, "y": 100, "button": "left"}),
        ("keypress", {"keys": ["enter"]}),
        ("type_text", {"text": "hello"}),
    ):
        fallback = replace(
            COMMAND,
            action=action,
            parameters={"app": "com.example.Editor", "state_id": "filtered-1", **params},
        )
        with pytest.raises(DesktopProtocolError, match="unfiltered observation"):
            cache.resolve(fallback)

    ref = filtered_state.element_ref(3)
    semantic = replace(
        COMMAND,
        action="click_element",
        parameters={"app": "com.example.Editor", "state_id": "filtered-1", "element_ref": ref},
    )
    assert cache.resolve(semantic).parameters["element_index"] == 3

    filtered_out = replace(
        COMMAND,
        action="click_element",
        parameters={"app": "com.example.Editor", "state_id": "filtered-1", "element_index": 0},
    )
    with pytest.raises(DesktopProtocolError, match="index"):
        cache.resolve(filtered_out)


def test_resolve_root_ref_enforces_scope_app_and_ttl() -> None:
    """root_ref resolves only for the owning controller, caller, session, app, and live TTL."""
    now = 0.0
    cache = DesktopObservations(clock=lambda: now)
    cache.remember(STATE, COMMAND, controller_key="ctrl-a")
    root_ref = STATE.element_ref(0)
    get_state_cmd = replace(
        COMMAND,
        action="get_app_state",
        parameters={"app": "com.example.Editor", "root_ref": root_ref},
    )

    resolved = cache.resolve_root_ref(get_state_cmd, controller_key="ctrl-a")
    assert (resolved.state_id, resolved.element_index) == ("snapshot-1", 0)

    for bad_cmd, controller in (
        (get_state_cmd, "ctrl-b"),
        (replace(get_state_cmd, requester_id="@bob:example.org"), "ctrl-a"),
        (replace(get_state_cmd, agent_name="other"), "ctrl-a"),
        (replace(get_state_cmd, session_id="other-session"), "ctrl-a"),
        (replace(get_state_cmd, parameters={"app": "com.example.Other", "root_ref": root_ref}), "ctrl-a"),
    ):
        with pytest.raises(DesktopProtocolError, match="scope"):
            cache.resolve_root_ref(bad_cmd, controller_key=controller)

    with pytest.raises(DesktopProtocolError, match="unknown or expired"):
        cache.resolve_root_ref(
            replace(get_state_cmd, parameters={"app": "com.example.Editor", "root_ref": "deadbeef"}),
            controller_key="ctrl-a",
        )

    now = 120.0
    with pytest.raises(DesktopProtocolError, match="unknown or expired"):
        cache.resolve_root_ref(get_state_cmd, controller_key="ctrl-a")


def test_resolve_root_ref_rejects_ambiguous_cross_snapshot_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    """An 8-char ref colliding across two retained in-scope snapshots fails closed instead of guessing."""
    monkeypatch.setattr(
        "mindroom.desktop.accessibility._raw_element_ref",
        lambda _sid, _idx, *, salt=0: "deadbeef" if salt == 0 else f"{salt:08x}",
    )
    cache = DesktopObservations()
    first = replace(STATE, state_id="snapshot-1")
    second = replace(STATE, state_id="snapshot-2")
    cache.remember(first, COMMAND, controller_key="ctrl-a")
    cache.remember(second, COMMAND, controller_key="ctrl-a")

    get_state_cmd = replace(
        COMMAND,
        action="get_app_state",
        parameters={"app": "com.example.Editor", "root_ref": "deadbeef"},
    )
    with pytest.raises(DesktopProtocolError, match="ambiguous"):
        cache.resolve_root_ref(get_state_cmd, controller_key="ctrl-a")
