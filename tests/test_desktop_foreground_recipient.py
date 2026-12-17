"""Keep delayed global keyboard events bound to the field the agent observed."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import pytest

from mindroom.desktop import macos_input_monitor
from mindroom.desktop.macos_event_source import PhysicalInputConflict
from mindroom.desktop.provider import LocalDesktopProvider
from tests.test_desktop_accessibility import _fake_mac_backend
from tests.test_desktop_macos_input_monitor import mac as mac  # noqa: PLC0414

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.desktop.protocol import DesktopResponse
    from tests.test_desktop_macos_input_monitor import _Mac

pytestmark = pytest.mark.asyncio

_WAIT: dict[str, object] = {"action": "wait", "ms": 1500}
_HOVER = {"action": "hover", "x": 15, "y": 20}


async def _batch(mac: _Mac, *steps: dict[str, object]) -> DesktopResponse:
    async def sleep(seconds: float) -> None:
        mac.clock.now += seconds

    mac.bridge.sleep = sleep
    return await mac.act("batch", steps=list(steps))


def _observe_editor(mac: _Mac, monkeypatch: pytest.MonkeyPatch, *, known: bool = True) -> None:
    assert isinstance(mac.bridge.provider, LocalDesktopProvider)
    backend, services, _ = _fake_mac_backend()
    mac.bridge.provider._accessibility = backend
    monkeypatch.setattr(services, "AXUIElementCreateSystemWide", lambda: "system", raising=False)
    services.attributes["system"] = {"AXFocusedApplication": "app"}
    services.attributes["app"] = {"AXFocusedWindow": "window"}
    if known:
        services.attributes["app"]["AXFocusedUIElement"] = "field"


@pytest.mark.parametrize("activity", ["wait", "shift", "cold_click", "cold_key"])
@pytest.mark.parametrize("recipient", ["changed", "unknown", "same"])
async def test_yield_compares_observed_field_not_just_dispatch_focus(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    activity: str,
    recipient: str,
) -> None:
    """Shift+Tab before dispatch can leave a different, non-secure field focused throughout the wait."""
    _observe_editor(mac, monkeypatch, known=recipient != "unknown")
    field = "other" if recipient == "changed" else "field"
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: ("app", "window", field, ()))
    if activity == "shift":
        conflict = PhysicalInputConflict(modifiers=("shift",))
        monkeypatch.setattr(
            macos_input_monitor,
            "detect_physical_input_conflict",
            lambda **_: None if mac.clock.delays else conflict,
        )
    else:
        kind = 1 if activity == "cold_click" else 10
        mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, event: 0.1 if event == kind else 500
    if activity == "wait":
        response = await _batch(mac, _WAIT, {"action": "type_text", "text": "x"})
        assert not mac.changes
        if recipient != "same":
            assert response.result["completed_steps"] == 1
    else:
        response = await mac.act("type_text", text="x")
        assert mac.changes == [True, False]
    if recipient == "same":
        assert response.ok, response.error
        assert [kind for kind, _ in mac.posts] == [10, 11]
    else:
        assert not response.ok
        assert not mac.posts
        assert response.result["action_outcome"] == "not_sent"
        assert response.result["error_code"] == "user_takeover"
        assert response.result["requires_requery"] is True


@pytest.mark.parametrize(
    ("prefix", "pointer", "event"),
    [
        ([{"action": "scroll", "x": 15, "y": 20, "direction": "down"}, _WAIT], [5, 22], 10),
        ([_WAIT, _HOVER], [5], 10),
        ([_HOVER], [5], 2),
        ([_HOVER], [5], 10),
    ],
    ids=["scroll-wait", "wait-hover", "yield-hover", "quiet-during-hover"],
)
@pytest.mark.parametrize("switched", [True, False])
async def test_passive_pointer_steps_never_select_a_keyboard_recipient(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    prefix: list[dict[str, object]],
    pointer: list[int],
    event: int,
    *,
    switched: bool,
) -> None:
    """The editor can still receive movement and wheel events while Terminal has keyboard focus."""
    _observe_editor(mac, monkeypatch)
    app = "terminal" if switched else "app"
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: (app, "window", "field", ()))
    mac.api.kCGScrollEventUnitLine = 1
    mac.api.CGEventCreateScrollWheelEvent = lambda *_: {"kind": 22}
    mac.api.CGEventSetLocation = lambda *_: None
    mac.on_post = lambda _: setattr(mac.clock, "now", mac.clock.now + 0.15)
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 0.9 if kind == event else 500
    response = await _batch(mac, *prefix, {"action": "type_text", "text": "x"})
    assert [kind for kind, _ in mac.posts] == (pointer if switched else [*pointer, 10, 11])
    assert response.ok is not switched, response.error
    if switched:
        assert response.result["action_outcome"] == "partial"
        assert response.result["completed_steps"] == len(prefix)
        assert response.result["error_code"] == "user_takeover"


@pytest.mark.parametrize("change", ["redirect", "redirect_hover", "unchanged", "wait_and_yield"])
async def test_click_then_type_does_not_reuse_pre_click_recipient(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A fresh switch after a click is not permission to return to the field before the click."""
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 0.8 if kind == 10 else 500
    assert mac.bridge.provider is not None
    monkeypatch.setattr(mac.bridge.provider, "verify_screen_recipient", lambda *_: pytest.fail("pre-click field"))

    def click(kind: int) -> None:
        if kind == 2:
            mac.focus = 2
            if change.startswith("redirect"):
                mac.physical(2 if change == "redirect_hover" else 10)
                mac.focus = 1

    async def sleep(seconds: float) -> None:
        mac.clock.now += seconds
        mac.physical(10)

    mac.on_post = click
    mac.bridge.sleep = sleep
    middle = {"wait_and_yield": [_WAIT], "redirect_hover": [_HOVER]}.get(change, [])
    response = await mac.act(
        "batch",
        steps=[{"action": "click", "x": 1, "y": 1}, *middle, {"action": "type_text", "text": "x"}],
    )
    if change.startswith("redirect"):
        assert [kind for kind, _ in mac.posts] == ([1, 2, 5] if middle else [1, 2])
        assert not response.ok
        assert response.result["action_outcome"] == "partial"
    else:
        assert response.ok, response.error
        assert [kind for kind, _ in mac.posts] == [1, 2, 10, 11]


@pytest.mark.parametrize(
    ("key", "follow"),
    [("l", "wait"), ("f", "immediate"), ("k", "immediate"), ("l", "redirect"), ("f", "yield"), ("a", "edit")],
)
async def test_navigation_shortcut_can_select_a_new_field_but_edits_and_human_input_cannot(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    follow: str,
) -> None:
    """Navigate from the page field to the address bar or search, then type only into the intended field."""
    _observe_editor(mac, monkeypatch)
    field = "field"
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: ("app", "window", field, ()))
    layout = {"l": 37, "f": 3, "k": 40, "a": 0}
    monkeypatch.setattr("mindroom.desktop.macos_keycodes._current_layout_letters", lambda **_: layout)

    def posted(kind: int) -> None:
        nonlocal field
        if kind == 11 and field == "field":
            field = "new"
            if follow == "yield":
                mac.physical(10)
                field = "other"

    async def sleep(seconds: float) -> None:
        nonlocal field
        if follow == "redirect":
            mac.physical(2)
            field = "other"
        mac.clock.now += seconds

    mac.on_post, mac.bridge.sleep = posted, sleep
    wait = [_WAIT] if follow in {"wait", "redirect", "edit"} else []
    steps = [{"action": "keypress", "keys": ["cmd", key]}, *wait, {"action": "type_text", "text": "x"}]
    response = await mac.act("batch", steps=steps)
    allowed = follow in {"wait", "immediate"}
    assert response.ok is allowed, response.result
    assert [kind for kind, _ in mac.posts] == [12, 10, 11, 12] + ([10, 11] if allowed else [])
    if not allowed:
        assert response.result["error_code"] == "user_takeover"
        assert response.result["action_outcome"] == "partial"


@pytest.mark.parametrize("action", ["keypress", "paste"])
@pytest.mark.parametrize("layout", ["switched", "same", "unavailable", "revoke", "redirect"])
@pytest.mark.parametrize("explicit", [True, False])
async def test_post_yield_layout_is_resolved_on_main_before_input(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    layout: str,
    *,
    explicit: bool,
) -> None:
    """A pre-yield Command+A keycode might mean Command+Q on the new layout."""
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 0.9 if kind == 10 else 500
    key, old, new = ("a", 0, 12) if action == "keypress" else ("v", 9, 47)
    lookups: list[float] = []
    sent: list[int] = []
    staged: list[float] = []

    def letters(*, command: bool) -> dict[str, int] | None:
        assert threading.current_thread() is threading.main_thread()
        assert command
        lookups.append(mac.clock.now)
        if mac.clock.now == 10 or layout == "same":
            return {key: old}
        if layout == "revoke":
            mac.bridge.revoke_local_control()
        if layout == "redirect":
            mac.focus = 2
        return None if layout == "unavailable" else {key: new}

    def stage(*, send_paste: Callable[[Callable[[], None]], None], **_kwargs: object) -> None:
        staged.append(mac.clock.now)
        send_paste(lambda: None)

    create = mac.api.CGEventCreateKeyboardEvent

    def event(source: object, code: int, down: bool) -> object:
        if down and code != 55:
            sent.append(code)
        return create(source, code, down)

    mac.api.CGEventCreateKeyboardEvent = event
    monkeypatch.setattr("mindroom.desktop.macos_keycodes._current_layout_letters", letters)
    monkeypatch.setattr("mindroom.desktop.macos_paste.paste_with_clipboard", stage)
    args = {"keys": ["command", key]} if action == "keypress" else {"text": "x"}
    response = await _batch(mac, _WAIT, {"action": action, **args}) if explicit else await mac.act(action, **args)
    ready = pytest.approx(11.5 if explicit else 10.1)
    if layout in {"revoke", "unavailable", "redirect"}:
        assert not response.ok
        assert response.result["action_outcome"] == "not_sent"
        assert not staged
        assert not mac.posts
    else:
        assert response.ok, response.error
        assert sent == [old if layout == "same" else new]
        assert [kind for kind, _ in mac.posts] == [12, 10, 11, 12]
        assert staged == ([ready] if action == "paste" else [])
    assert lookups == [ready]
