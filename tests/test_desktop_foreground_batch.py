"""Integrate explicit waits and delivery refusals with a fully synthetic Mac."""

from __future__ import annotations

import sys
import threading
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.desktop import macos_input_monitor, os_safety
from tests.desktop_helpers import APP_ID
from tests.test_desktop_macos_input_monitor import mac as mac  # noqa: PLC0414

if TYPE_CHECKING:
    from tests.test_desktop_macos_input_monitor import _Mac


_CLICK = {"action": "click", "x": 10, "y": 15}
_WAIT = {"action": "wait", "ms": 1500}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last",
    [
        {"action": "type_text", "text": "x"},
        {"action": "keypress", "keys": ["enter"]},
        {"action": "paste", "text": "x"},
        _CLICK,
    ],
)
@pytest.mark.parametrize("elapsed", [False, True])
async def test_focus_cannot_drift_across_batch_wait(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    last: dict[str, object],
    *,
    elapsed: bool,
) -> None:
    """Never adopt the user's new focus as the baseline, even after all quiet periods expire."""

    def reject_stage(**_kw: object) -> None:
        pytest.fail("clipboard staged after focus changed")

    monkeypatch.setattr("mindroom.desktop.macos_paste.paste_with_clipboard", reject_stage)
    monkeypatch.setattr("mindroom.desktop.macos_keycodes.resolve_macos_keycode", lambda *_args, **_kw: 9)
    mac.on_post = lambda _kind: setattr(mac, "focus", 2)

    async def sleep(seconds: float) -> None:
        mac.focus = 3
        mac.physical(2)
        if elapsed:
            mac.clock.now += seconds

    mac.bridge.sleep = sleep
    response = await mac.act("batch", steps=[_CLICK, _WAIT, last])
    assert not response.ok
    assert [kind for kind, _ in mac.posts] == [1, 2]
    assert response.result["error_code"] == "user_takeover"
    assert response.result["action_outcome"] == "partial"
    assert response.result["completed_steps"] == 2
    assert response.result["failed_step"] == {"index": 2, "action": last["action"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unchanged", "unverifiable", "wait_chain", "in_delivery"])
async def test_wait_uses_post_click_focus_through_real_delivery(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Pin after the preceding agent click and retain the pin across consecutive waits."""
    owner = threading.get_ident()
    mac.on_post = lambda _kind: setattr(mac, "focus", 2)

    def focus() -> tuple[object, ...] | None:
        assert threading.get_ident() != owner
        return None if change == "unverifiable" else (mac.focus,)

    async def sleep(seconds: float) -> None:
        mac.clock.now += seconds
        if change == "wait_chain":
            mac.focus = 3

    mac.bridge.sleep = sleep
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", focus)
    create = mac.api.CGEventCreateKeyboardEvent

    def key(*args: object) -> object:
        if change == "in_delivery":
            mac.focus = 3
        return create(*args)

    mac.api.CGEventCreateKeyboardEvent = key
    response = await mac.act(
        "batch",
        steps=[_CLICK, _WAIT, {"action": "wait", "ms": 20}, {"action": "type_text", "text": "x"}],
    )
    assert response.ok is (change == "unchanged"), response.error
    assert [kind for kind, _ in mac.posts] == ([1, 2, 10, 11] if response.ok else [1, 2])


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["lock", "expiry", "regrant"])
async def test_guard_denials_report_unsent_batch_progress(mac: _Mac, monkeypatch: pytest.MonkeyPatch, end: str) -> None:
    """A completed wait is not a delivered effect. Ordinary guard denials aren't takeovers."""

    async def sleep(_seconds: float) -> None:
        if end == "lock":
            monkeypatch.setattr(os_safety, "is_macos_screen_locked", lambda: True)
        elif end == "expiry":
            mac.clock.now += 20
        else:
            mac.bridge.grant_local_control(computer=True)

    mac.bridge.sleep = sleep
    response = await mac.act("batch", steps=[_WAIT, _CLICK])
    assert not response.ok
    assert not mac.posts
    assert "error_code" not in response.result
    assert response.result["action_outcome"] == "not_sent"
    assert response.result["completed_steps"] == 1
    assert response.result["total_steps"] == 2
    assert response.result["failed_step"] == {"index": 1, "action": "click"}


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["startup", "before_post", "batch", "pid", "portable"])
async def test_native_foreground_alone_requires_verified_monitor(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    """A failed tap never silently downgrades native global input to just the held-key check."""
    if end == "before_post":
        create = mac.api.CGEventCreateMouseEvent

        def lose_permission(*args: object) -> object:
            mac.api.CGEventTapIsEnabled = lambda *_: False
            assert mac.bridge.local_status()["escape_kill_switch_armed"] is False
            return create(*args)

        mac.api.CGEventCreateMouseEvent = lose_permission
    else:
        mac.api.CGEventTapCreate = lambda *_: None
    if end == "pid":
        mac.bridge.sleep = AsyncMock()
        monkeypatch.setattr(
            macos_input_monitor,
            "foreground_focus",
            lambda: pytest.fail("PID must ignore global focus"),
        )
        response = await mac.act("batch", app=APP_ID, steps=[_WAIT, {"action": "type_text", "text": "x"}])
        assert response.ok, response.error
        assert [kind for kind, _ in mac.posts] == [10, 11]
        return
    if end == "portable":
        monkeypatch.setattr(sys, "platform", "linux")
        assert mac.bridge.provider is not None
        monkeypatch.setattr(mac.bridge.provider, "click", lambda **_: None)
        response = await mac.act("click", x=3, y=4)
        assert response.ok, response.error
        return
    response = await mac.act("batch", steps=[_CLICK]) if end == "batch" else await mac.act("click", x=3, y=4)
    assert not response.ok
    assert not mac.posts
    assert response.result["action_outcome"] == "not_sent"
    assert response.result["retryable"] is False
    assert response.result["error_code"] == "input_monitor_unavailable"
    assert "Input Monitoring" in str(response.error)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["lock", "expiry", "regrant"])
async def test_guard_denial_while_queued_preserves_zero_progress(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    """Even before the first batch step starts, the receipt should say nothing ran."""
    pin = AsyncMock()

    async def intervene(*_args: object) -> None:
        if pin.await_count == 2:
            if end == "lock":
                monkeypatch.setattr(os_safety, "is_macos_screen_locked", lambda: True)
            elif end == "expiry":
                mac.bridge.clock = lambda: 21
            else:
                mac.bridge.grant_local_control(computer=True)

    pin.side_effect = intervene
    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", pin)
    response = await mac.act("batch", steps=[_CLICK])
    assert not response.ok
    assert not mac.posts
    assert response.result["action_outcome"] == "not_sent"
    assert response.result["completed_steps"] == 0
    assert response.result["total_steps"] == 1
    assert "error_code" not in response.result


@pytest.mark.asyncio
async def test_unarmed_after_mouse_down_releases_and_reports_uncertainty(mac: _Mac) -> None:
    """Do not call lost monitoring after the first effect an unsent action or a takeover."""
    mac.on_post = lambda kind: setattr(mac.api, "CGEventTapIsEnabled", lambda *_: False) if kind == 1 else None
    response = await mac.act("drag", start_x=1, start_y=2, end_x=800, end_y=900)
    assert not response.ok
    assert [kind for kind, _ in mac.posts] == [5, 1, 2]
    assert mac.posts[-1][1] == mac.posts[-2][1]
    assert response.result["error_code"] == "input_monitor_unavailable"
    assert response.result["action_outcome"] == "unknown"
    assert not mac.clock.delays
