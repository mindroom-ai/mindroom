"""Caller ownership and expiry of observed desktop references."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    STATE_TTL_SECONDS,
    AccessibilityElement,
    AccessibilityState,
    DesktopRect,
    DesktopWindowInfo,
    InputDestination,
    state_fingerprint,
)
from mindroom.desktop.observations import DesktopObservations, ResolvedBatchStep, redact_accessibility_state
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
    assert cache.input_destination("snapshot-1") == InputDestination(
        STATE.app_id,
        "snapshot-1",
        validation="same_window",
    )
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
    assert cache.input_destination("snapshot-no-shot") == InputDestination(STATE.app_id, "snapshot-no-shot")
    rejected = replace(
        COMMAND,
        action="click",
        parameters={"app": "com.example.Editor", "state_id": "snapshot-no-shot", "x": 100, "y": 100, "button": "left"},
    )
    with pytest.raises(DesktopProtocolError, match="stable complete observation"):
        cache.resolve(rejected)

    complete = replace(STATE, state_id="snapshot-complete", truncated=False, stability="stable")
    cache.remember(complete, COMMAND, screenshot_captured=True, tree_captured=True)
    assert cache.input_destination("snapshot-complete") == InputDestination(STATE.app_id, "snapshot-complete")


def test_screen_destination_keeps_geometry_validation_for_screenshot_only_observations() -> None:
    """A screen observation is not an unnumbered application window and cannot relax validation."""
    cache = DesktopObservations()
    for app_id in (PRIMARY_SCREEN_APP_ID, STATE.app_id):
        state = replace(STATE, app_id=app_id, state_id=app_id, elements=())
        command = replace(COMMAND, parameters={"app": app_id})
        cache.remember(state, command, screenshot_captured=True, tree_captured=False)

    screen = cache.input_destination(PRIMARY_SCREEN_APP_ID)
    window = cache.input_destination(STATE.app_id)
    assert screen == InputDestination(PRIMARY_SCREEN_APP_ID, PRIMARY_SCREEN_APP_ID)
    assert screen.is_screen
    assert window == InputDestination(STATE.app_id, STATE.app_id, validation="same_window")
    assert not window.is_screen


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

    assert cache.input_destination("filtered-1") == InputDestination(STATE.app_id, "filtered-1")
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
    assert cache.previous_state("com.example.Editor") is None
    for state in (s2, other_app, truncated, unstable, screenshot_only, other_caller_state):
        cache.mark_delivered(state.state_id)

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
    cache.mark_delivered(diff_only.state_id)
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


def test_previous_state_skips_filtered_and_checks_newest_base_include_bounds() -> None:
    """previous_state never selects filtered snapshots and never jumps past a newer include_bounds=False base."""
    cache = DesktopObservations()
    full_with_bounds = replace(STATE, state_id="s-bounds")
    filtered = replace(STATE, state_id="s-filtered", filtered=True)
    full_without_bounds = replace(STATE, state_id="s-plain")

    cache.remember(full_with_bounds, COMMAND, include_bounds=True)
    cache.mark_delivered(full_with_bounds.state_id)
    cache.remember(filtered, COMMAND, include_bounds=True)
    cache.mark_delivered(filtered.state_id)
    assert cache.previous_state("com.example.Editor", command=COMMAND) == full_with_bounds
    assert cache.previous_state("com.example.Editor", command=COMMAND, include_bounds=True) == full_with_bounds

    # A newer full unfiltered state rendered without passive bounds becomes the newest base;
    # asking for include_bounds=True must return None rather than jumping back to s-bounds.
    cache.remember(full_without_bounds, COMMAND, include_bounds=False)
    cache.mark_delivered(full_without_bounds.state_id)
    assert cache.previous_state("com.example.Editor", command=COMMAND) == full_without_bounds
    assert cache.previous_state("com.example.Editor", command=COMMAND, include_bounds=True) is None


def test_previous_state_isolates_windows_pinning_and_filtered_reads() -> None:
    """previous_state separates window IDs and pinning intent while preserving bases across filtered reads."""
    cache = DesktopObservations()
    win_a_unpinned = replace(STATE, state_id="a-unpinned", window_id=101, window_title="Window A")
    win_a_pinned = replace(STATE, state_id="a-pinned", window_id=101, window_title="Window A")
    win_b_pinned = replace(STATE, state_id="b-pinned", window_id=202, window_title="Window B")
    win_a_filtered = replace(STATE, state_id="a-filtered", window_id=101, window_title="Window A", filtered=True)

    cache.remember(win_a_unpinned, COMMAND, pinned_window_id=None)
    cache.mark_delivered(win_a_unpinned.state_id)
    assert cache.previous_state("com.example.Editor", command=COMMAND, window_id=101) == win_a_unpinned
    # Switching to another active window or explicitly pinning must not reuse the mismatched base.
    assert cache.previous_state("com.example.Editor", command=COMMAND, window_id=202) is None
    assert cache.previous_state("com.example.Editor", command=COMMAND, window_id=101, pinned_window_id=101) is None

    cache.remember(win_a_pinned, COMMAND, pinned_window_id=101)
    cache.mark_delivered(win_a_pinned.state_id)
    cache.remember(win_b_pinned, COMMAND, pinned_window_id=202)
    cache.mark_delivered(win_b_pinned.state_id)
    cache.remember(win_a_filtered, COMMAND, pinned_window_id=101)
    cache.mark_delivered(win_a_filtered.state_id)

    # Reading Window B or a filtered view of Window A never clobbers Window A's pinned base.
    assert (
        cache.previous_state("com.example.Editor", command=COMMAND, window_id=101, pinned_window_id=101) == win_a_pinned
    )
    assert (
        cache.previous_state("com.example.Editor", command=COMMAND, window_id=202, pinned_window_id=202) == win_b_pinned
    )
    assert cache.previous_state("com.example.Editor", command=COMMAND, window_id=101) == win_a_unpinned

    # Even when state.window_id is None, distinct pinned_window_id values remain isolated.
    no_wid_101 = replace(STATE, state_id="no-wid-101", window_id=None)
    cache.remember(no_wid_101, COMMAND, pinned_window_id=101)
    cache.mark_delivered(no_wid_101.state_id)
    assert (
        cache.previous_state("com.example.Editor", command=COMMAND, window_id=None, pinned_window_id=101) == no_wid_101
    )
    assert cache.previous_state("com.example.Editor", command=COMMAND, window_id=None, pinned_window_id=202) is None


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
            destination=InputDestination(STATE.app_id, "snapshot-1"),
        ),
        ResolvedBatchStep(action="wait", parameters={"ms": 200}),
        ResolvedBatchStep(
            action="keypress",
            parameters={"element_index": 0, "keys": ["return"]},
            destination=InputDestination(STATE.app_id, "snapshot-1"),
        ),
        ResolvedBatchStep(
            action="click",
            parameters={"x": 100, "y": 200, "button": "left"},
            destination=InputDestination(STATE.app_id, "snapshot-2", validation="same_window"),
        ),
        ResolvedBatchStep(
            action="click_element",
            parameters={"element_index": 0},
            destination=InputDestination(STATE.app_id, "snapshot-2", validation="same_window"),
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


def test_batch_resolution_with_delta_filtered_and_pinned_observations() -> None:
    """Batch resolution honors delta ref-only rules, filtered fallback bans, and pinned window metadata."""
    observations = DesktopObservations(clock=lambda: 100.0)
    search_field = AccessibilityElement(1, 1, 0, "AXSearchField", None, "Search", "", True, True, None, ("AXPress",))
    base_state = AccessibilityState(
        "snapshot-base",
        "com.example.Editor",
        "Editor",
        DesktopRect(0, 0, 800, 600),
        (ELEMENT, search_field),
        False,
        window_id=202,
    )
    delta_state = replace(base_state, state_id="snapshot-delta")
    filtered_state = replace(base_state, state_id="snapshot-filtered", elements=(search_field,), filtered=True)

    observations.remember(base_state, COMMAND, screenshot_captured=True, pinned_window_id=202, rendered_full=True)
    observations.remember(delta_state, COMMAND, screenshot_captured=True, pinned_window_id=202, rendered_full=False)
    observations.remember(filtered_state, COMMAND, screenshot_captured=True, pinned_window_id=202, rendered_full=True)

    # Delta observations accept element_ref (and mix with base_state_id refs) while preserving window pinning.
    delta_batch = replace(
        COMMAND,
        action="batch",
        parameters={"app": "com.example.Editor", "state_id": "snapshot-delta"},
    )
    steps = validate_batch_steps(
        [
            {"action": "set_value", "element_ref": delta_state.element_ref(1), "value": "query"},
            {"action": "keypress", "element_ref": delta_state.element_ref(1), "keys": ["Return"]},
            {"action": "click_element", "state_id": "snapshot-base", "element_ref": base_state.element_ref(0)},
        ],
    )
    resolved = observations.resolve_batch(delta_batch, steps)
    assert resolved == (
        ResolvedBatchStep(
            action="set_value",
            parameters={"element_index": 1, "value": "query"},
            destination=InputDestination(STATE.app_id, "snapshot-delta", window_id=202, pinned_window_id=202),
        ),
        ResolvedBatchStep(
            action="keypress",
            parameters={"element_index": 1, "keys": ["return"]},
            destination=InputDestination(STATE.app_id, "snapshot-delta", window_id=202, pinned_window_id=202),
        ),
        ResolvedBatchStep(
            action="click_element",
            parameters={"element_index": 0},
            destination=InputDestination(STATE.app_id, "snapshot-base", window_id=202, pinned_window_id=202),
        ),
    )

    # Delta observations reject bare element_index inside batch steps.
    with pytest.raises(DesktopProtocolError, match="Delta observations do not accept bare element_index"):
        observations.resolve_batch(
            delta_batch,
            validate_batch_steps([{"action": "keypress", "element_index": 1, "keys": ["return"]}]),
        )

    # Filtered observations allow element-targeted steps (including keypress) but reject untargeted fallbacks.
    filtered_batch = replace(
        COMMAND,
        action="batch",
        parameters={"app": "com.example.Editor", "state_id": "snapshot-filtered"},
    )
    filtered_resolved = observations.resolve_batch(
        filtered_batch,
        validate_batch_steps(
            [{"action": "keypress", "element_ref": filtered_state.element_ref(1), "keys": ["return"]}],
        ),
    )
    assert filtered_resolved[0].parameters == {"element_index": 1, "keys": ["return"]}
    assert filtered_resolved[0].destination == InputDestination(
        STATE.app_id,
        "snapshot-filtered",
        window_id=202,
        pinned_window_id=202,
    )

    with pytest.raises(DesktopProtocolError, match="unfiltered observation"):
        observations.resolve_batch(
            filtered_batch,
            validate_batch_steps(
                [
                    {"action": "set_value", "element_ref": filtered_state.element_ref(1), "value": "q"},
                    {"action": "keypress", "keys": ["return"]},
                ],
            ),
        )


def test_redact_accessibility_state_and_remember_scrub_secrets_and_preserve_secure_masking() -> None:
    """Observations redact secrets from text/title fields, preserve AXSecureTextField masking, and keep raw fingerprint."""
    raw_state = AccessibilityState(
        state_id="snapshot-secrets",
        app_id="com.example.Editor",
        app_name="Editor",
        window=DesktopRect(0, 0, 800, 600),
        window_title="Session Bearer tok_secret_987654",
        windows=(
            DesktopWindowInfo(1, "Key AKIAIOSFODNN7EXAMPLE", True),
            DesktopWindowInfo(2, "Plain Window", False),
        ),
        elements=(
            AccessibilityElement(
                0,
                0,
                None,
                "AXTextField",
                None,
                "Token sk-proj-1234567890abcdef1234",
                "Card 4532-0151-1283-0366",
                True,
                True,
                None,
                (),
                description="DB_PASSWORD=supersecret99",
            ),
            AccessibilityElement(
                1,
                0,
                None,
                "AXSecureTextField",
                None,
                "Password",
                "••••••••••••",
                True,
                False,
                None,
                (),
            ),
            AccessibilityElement(
                2,
                0,
                None,
                "AXSecureTextField",
                None,
                "PIN",
                None,
                True,
                False,
                None,
                (),
            ),
        ),
        truncated=False,
    )

    redacted = redact_accessibility_state(raw_state)
    assert redacted.window_title == "Session [REDACTED_BEARER]"
    assert redacted.windows[0].title == "Key [REDACTED_AWS_KEY]"
    assert redacted.elements[0].name == "Token [REDACTED_API_KEY]"
    assert redacted.elements[0].value == "Card [REDACTED_CREDIT_CARD]"
    assert redacted.elements[0].description == "DB_PASSWORD=[REDACTED_SECRET]"
    # AXSecureTextField masking (bullets and None) is preserved untouched.
    assert redacted.elements[1].value == "••••••••••••"
    assert redacted.elements[2].value is None
    assert redacted.element_refs() == raw_state.element_refs()

    observations = DesktopObservations(clock=lambda: 10.0)
    cmd = replace(COMMAND, parameters={"app": "com.example.Editor", "state_id": "snapshot-secrets", "element_index": 0})
    observations.remember(raw_state, cmd)
    observations.mark_delivered(raw_state.state_id)
    # Retained state is redacted, while structural fingerprint still matches the unredacted backend snapshot.
    retained = observations.previous_state("com.example.Editor", command=cmd)
    assert retained is not None
    assert retained.elements[0].name == "Token [REDACTED_API_KEY]"
    assert observations.state_fingerprint("snapshot-secrets") == state_fingerprint(raw_state)
    # Re-remembering the exact same raw state is idempotent.
    observations.remember(raw_state, cmd)
