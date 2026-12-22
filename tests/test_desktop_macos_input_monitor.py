"""Exercise physical takeover with synthetic tap, clock and delivery boundaries only."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from mindroom.desktop import macos_input, macos_input_monitor, macos_skylight, os_safety
from mindroom.desktop.accessibility import PRIMARY_SCREEN_APP_ID
from mindroom.desktop.gui_actions import InputMonitorUnavailableError, run_input
from mindroom.desktop.macos_event_source import PhysicalInputConflict
from mindroom.desktop.macos_input_monitor import PhysicalInputMonitor
from mindroom.desktop.os_safety import MINDROOM_SYNTHETIC_EVENT_USER_DATA, UserInterruptedError, UserTakeoverError
from mindroom.desktop.provider import LocalDesktopProvider
from tests.desktop_helpers import APP_ID, NOW_SECONDS, _command
from tests.test_desktop_os_safety import (
    _event,
    _fake_escape_quartz,
    _handle,
    _make_macos_chunked_input_bridge,
    _response,
    _stub_bridge_transport,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from unittest.mock import AsyncMock

    from mindroom.desktop.bridge import DesktopBridge
    from mindroom.desktop.protocol import DesktopResponse


@dataclass
class _Clock:
    now: float = 10.0
    delays: list[float] = field(default_factory=list)
    tick: Callable[[], None] = lambda: None

    def __call__(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        assert 0 < delay <= 0.05
        self.delays.append(delay)
        self.now += delay
        self.tick()


def _quartz() -> SimpleNamespace:
    api, _ = _fake_escape_quartz()
    api.CGEventSourceSecondsSinceLastEventType = lambda *_: 999.0
    api.CGEventGetLocation = lambda ev: SimpleNamespace(x=ev["x"], y=0)
    return api


@pytest.mark.parametrize("failure", ["denied", "mouse-only", "disabled", "unverifiable", "no-source"])
def test_arming_requires_an_enabled_keyboard_listener(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Permission preflight alone and an unrelated full-mask tap cannot certify this listener."""
    api = _quartz()
    api.CGPreflightListenEventAccess = lambda: False
    ax = SimpleNamespace(AXIsProcessTrusted=lambda: failure != "denied")
    monkeypatch.setitem(sys.modules, "ApplicationServices", ax)
    create = api.CGEventTapCreate
    create(api.kCGSessionEventTap, 0, api.kCGEventTapOptionListenOnly, 0xFFFFFFFF, None, None)

    def install(*args: object) -> object:
        tap = create(*args)
        if failure == "mouse-only":
            api.taps[tap].eventsOfInterest &= ~(1 << 10)
        return tap

    api.CGEventTapCreate = install
    if failure == "disabled":
        api.CGEventTapIsEnabled = lambda _: False
    elif failure == "unverifiable":
        api.CGGetEventTapList = lambda *_: (1, (), 0)
    elif failure == "no-source":
        api.CFMachPortCreateRunLoopSource = lambda *_: None
    monitor = PhysicalInputMonitor(lambda: None, quartz_loader=lambda: api)
    try:
        assert not monitor.start()
        assert not monitor.armed
    finally:
        monitor.stop(wait=True)
    assert list(api.taps) == ["fake-tap-1"]


def test_ax_authorized_monitor_rechecks_health_on_disable_and_permission_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """An effective listener can work with Accessibility alone; never request either permission."""
    api = _quartz()
    api.CGPreflightListenEventAccess = lambda: False
    trusted = True
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace(AXIsProcessTrusted=lambda: trusted))
    monitor = PhysicalInputMonitor(lambda: None, quartz_loader=lambda: api)
    assert monitor.start()
    try:
        tap = api.taps["fake-tap-1"]
        tap.eventsOfInterest &= ~(1 << 10)
        assert not monitor.armed
        tap.eventsOfInterest |= 1 << 10
        tap.enabled = False
        assert not monitor.armed
        monitor.handle_event(api.kCGEventTapDisabledByUserInput, None, quartz=api)
        assert monitor.armed
        trusted = False
        assert not monitor.armed
    finally:
        monitor.stop(wait=True)


def test_single_tap_discriminates_physical_events_and_seeds_cold_start() -> None:
    """Include up/drag/flags and a first large displacement, not synthetic events or small drift."""
    api = _quartz()
    clock = _Clock()
    escapes: list[float] = []
    masks = []
    create = api.CGEventTapCreate

    def install(*args: object) -> object:
        masks.append(args[3])
        return create(*args)

    api.CGEventTapCreate = install
    api.CGEventSourceSecondsSinceLastEventType = lambda state, kind: 0.2 if state == 1 and kind == 5 else 999.0
    monitor = PhysicalInputMonitor(lambda: escapes.append(clock()), quartz_loader=lambda: api, monotonic_clock=clock)
    assert monitor.start()
    try:
        assert masks == [sum(1 << kind for kind in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 22, 25, 26, 27))]
        assert monitor.quiet_remaining_seconds("click") == pytest.approx(0.4)
        assert monitor.quiet_remaining_seconds("type_text") == 0
        clock.now += 1
        for source in ({41: os.getpid()}, {42: MINDROOM_SYNTHETIC_EVENT_USER_DATA}, {45: -1}):
            for kind in (1, 5, 10, 12, 22, 27):
                event = {9: 53, 4: 99, "x": 99, **source}
                assert monitor.handle_event(kind, event, quartz=api) is event
        assert not escapes
        assert not monitor.quiet_remaining_seconds("drag")
        for x in (0, 1, 8):
            monitor.handle_event(5, {"x": x}, quartz=api)
        assert not monitor.quiet_remaining_seconds("hover")
        clock.now += 0.3
        monitor.handle_event(5, {"x": 12}, quartz=api)
        assert not monitor.quiet_remaining_seconds("hover")
        monitor.handle_event(5, {"x": 24}, quartz=api)
        assert monitor.quiet_remaining_seconds("scroll") == pytest.approx(0.6)
        clock.now += 1
        monitor.handle_event(5, {"x": 70, 4: 46}, quartz=api)
        assert monitor.quiet_remaining_seconds("scroll") == pytest.approx(0.6)
        clock.now += 1
        for kind in (10, 11, 12):
            monitor.handle_event(kind, {}, quartz=api)
            assert monitor.quiet_remaining_seconds("keypress") == pytest.approx(1.0)
            assert monitor.quiet_remaining_seconds("double_click") == pytest.approx(1.0)
            assert not monitor.quiet_remaining_seconds("scroll")
            clock.now += 2
        for kind in (1, 2, 3, 4, 6, 7, 22, 25, 26, 27):
            monitor.handle_event(kind, {}, quartz=api)
            assert monitor.quiet_remaining_seconds("paste") == pytest.approx(1.2)
            clock.now += 2
        for _ in range(2):
            monitor.handle_event(10, {9: 53}, quartz=api)
        assert escapes == [clock()]
    finally:
        monitor.stop(wait=True)


def test_portable_monitor_has_no_quiet_period(monkeypatch: pytest.MonkeyPatch) -> None:
    """No host APIs outside macOS."""
    monkeypatch.setattr(sys, "platform", "linux")
    monitor = PhysicalInputMonitor(lambda: None)
    assert not monitor.start()
    assert monitor.quiet_remaining_seconds("click") == 0


@pytest.fixture
def activity(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[PhysicalInputMonitor, SimpleNamespace, _Clock]]:
    """Inject every HID, AX and clock operation."""
    api, clock = _quartz(), _Clock()
    monkeypatch.setattr(macos_input_monitor, "detect_physical_input_conflict", lambda **_: None)
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: (1, 2, 3))
    monitor = PhysicalInputMonitor(lambda: None, quartz_loader=lambda: api, monotonic_clock=clock, sleep=clock.sleep)
    assert monitor.start()
    try:
        yield monitor, api, clock
    finally:
        monitor.stop(wait=True)


@pytest.mark.parametrize("end", ["resume", "escape", "timeout", "deadline", "held"])
def test_quiet_wait_is_bounded_and_interruptible(
    activity: tuple[PhysicalInputMonitor, SimpleNamespace, _Clock],
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    """Only wait before the first effect, bounded even when a button stays down."""
    monitor, api, clock = activity
    changes = []

    def check() -> None:
        if clock.delays and end == "escape":
            raise UserInterruptedError

    def wait() -> None:
        monitor.wait_for_foreground_quiet(
            "click",
            check=check,
            deadline=10.125 if end == "deadline" else 15,
            on_yield=changes.append,
        )

    wait()
    assert not changes
    assert not clock.delays
    monitor.handle_event(1, {}, quartz=api)
    if end == "held":
        monkeypatch.setattr(
            macos_input_monitor,
            "detect_physical_input_conflict",
            lambda **_: PhysicalInputConflict(mouse_buttons=("left",)),
        )
        with pytest.raises(UserTakeoverError):
            wait()
        assert clock.now == pytest.approx(12.5)
    elif end == "resume":
        wait()
        assert clock.now == pytest.approx(11.2)
    elif end == "escape":
        with pytest.raises(UserInterruptedError):
            wait()
        assert clock.now == pytest.approx(10.05)
    else:
        clock.tick = lambda: monitor.handle_event(22, {}, quartz=api)
        with pytest.raises(UserTakeoverError):
            wait()
        assert clock.now == pytest.approx(10.125 if end == "deadline" else 12.5)
    assert changes == [True, False]


@pytest.mark.parametrize(
    ("held", "quiet"),
    [(PhysicalInputConflict(modifiers=("shift",)), 1.0), (PhysicalInputConflict(mouse_buttons=("left",)), 1.2)],
)
def test_preexisting_hold_yields_until_quiet_after_release(
    activity: tuple[PhysicalInputMonitor, SimpleNamespace, _Clock],
    monkeypatch: pytest.MonkeyPatch,
    held: PhysicalInputConflict,
    quiet: float,
) -> None:
    """Even if no corresponding tap edge arrives, poll and allow the full quiet window after release."""
    monitor, _, clock = activity
    changes = []
    monkeypatch.setattr(
        macos_input_monitor,
        "detect_physical_input_conflict",
        lambda **_: None if clock.delays else held,
    )
    validate = monitor.wait_for_foreground_quiet("click", check=lambda: None, deadline=15, on_yield=changes.append)
    validate(False)
    assert changes == [True, False]
    assert clock.now == pytest.approx(10.05 + quiet)


@dataclass
class _Mac:
    bridge: DesktopBridge
    clock: _Clock
    api: SimpleNamespace
    send: AsyncMock
    posts: list[tuple[int, object]] = field(default_factory=list)
    changes: list[bool] = field(default_factory=list)
    focus: int = 1
    on_post: Callable[[int], None] = lambda _kind: None

    def post(self, _tap: int, event: dict[str, object]) -> None:
        kind = cast("int", event["kind"])
        self.posts.append((kind, event.get("point")))
        self.on_post(kind)

    async def act(self, action: str, *, app: str = PRIMARY_SCREEN_APP_ID, **body: object) -> DesktopResponse:
        read = _command("get_app_state", parameters={"app": app, "observation": "tree"})
        await _handle(self.bridge, _event(read))
        state = cast("dict[str, object]", _response(self.send).result["state"])
        command = _command(
            action,
            request_id="second",
            sequence=2,
            parameters={"app": app, "state_id": state["state_id"], "observation": "none", **body},
        )
        await _handle(self.bridge, _event(replace(command, expires_at_ms=20_000)))
        return _response(self.send)

    def physical(self, kind: int = 22) -> None:
        self.bridge._escape_monitor.handle_event(kind, {}, quartz=self.api)


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Mac]:
    """Use real command admission, GUI dispatch, provider and event construction against a fake Mac."""
    send = _stub_bridge_transport(monkeypatch)
    bridge, _ = _make_macos_chunked_input_bridge(monkeypatch)
    api, clock = _quartz(), _Clock()
    state = _Mac(bridge, clock, api, send)
    bridge.monotonic_clock = clock
    bridge.display_sleep_assertion = os_safety.DisplaySleepAssertion(create_assertion=lambda _: None)
    bridge._escape_monitor = PhysicalInputMonitor(
        bridge._on_physical_escape,
        quartz_loader=lambda: api,
        monotonic_clock=clock,
        sleep=clock.sleep,
    )
    owner = threading.get_ident()

    def notify(yielding: bool) -> None:
        assert threading.get_ident() == owner
        state.changes.append(yielding)

    bridge.on_foreground_yield_changed = notify
    monkeypatch.setattr(macos_input_monitor, "detect_physical_input_conflict", lambda **_: None)
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: (state.focus, 2, 3))
    assert isinstance(bridge.provider, LocalDesktopProvider)
    monkeypatch.setattr(bridge.provider._accessibility, "verify_screen_recipient", lambda *_: None, raising=False)
    monkeypatch.setitem(sys.modules, "Quartz", api)
    api.kCGEventLeftMouseDown, api.kCGEventLeftMouseUp, api.kCGMouseButtonLeft = 1, 2, 0
    api.kCGEventRightMouseDown, api.kCGEventRightMouseUp, api.kCGMouseButtonRight = 3, 4, 1
    api.kCGEventOtherMouseDown, api.kCGEventOtherMouseUp, api.kCGMouseButtonCenter = 25, 26, 2
    api.kCGEventMouseMoved, api.kCGEventLeftMouseDragged, api.kCGMouseEventClickState = 5, 6, 1
    api.kCGEventFlagsChanged = 12
    api.CGEventSetType = lambda ev, kind: ev.update(kind=kind)
    api.CGEventSetFlags = lambda *_: None
    api.CGEventCreateMouseEvent = lambda _src, kind, point, _button: {"kind": kind, "point": point}
    api.CGEventCreateKeyboardEvent = lambda _src, _key, down: {"kind": 10 if down else 11}
    api.CGEventKeyboardSetUnicodeString = lambda *_: None
    api.CGEventPost = api.CGEventPostToPid = state.post
    try:
        yield state
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["click", "type_text", "keypress"])
@pytest.mark.parametrize("changed", [False, True])
async def test_cold_start_revalidates_focus_before_hid(mac: _Mac, action: str, *, changed: bool) -> None:
    """Block even the first post on a stale focus; a short interruption otherwise resumes."""
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 1.1 if kind == 2 else 500
    if changed:
        mac.clock.tick = lambda: setattr(mac, "focus", 2)
    args = {"click": {"x": 1, "y": 2}, "keypress": {"keys": ["enter"]}, "type_text": {"text": "abc"}}
    response = await mac.act(action, **args[action])
    assert mac.changes == [True, False]
    assert sum(mac.clock.delays) == pytest.approx(0.1)
    if changed:
        assert not mac.posts
        assert not response.ok
        assert response.result["error_code"] == "user_takeover"
        assert response.result["action_outcome"] == "not_sent"
        assert response.result["retryable"] is False
    else:
        assert response.ok, response.error
        assert len(mac.posts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["escape", "lock", "regrant", "expire", "fence"])
async def test_original_authority_required_across_yield(mac: _Mac, monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    """A fresh grant to the same caller does not revive the original operation."""
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 0 if kind == 22 else 500
    loop = asyncio.get_running_loop()
    locked = False
    monkeypatch.setattr(os_safety, "is_macos_screen_locked", lambda: locked)

    async def intervene() -> None:
        nonlocal locked
        if stop == "lock":
            locked = True
        elif stop == "escape":
            mac.bridge._escape_monitor.handle_event(10, {9: 53}, quartz=mac.api)
        elif stop == "regrant":
            mac.bridge.revoke_local_control()
            mac.bridge.grant_local_control(computer=True)
        elif stop == "expire":
            mac.bridge.clock = lambda: NOW_SECONDS + 12
        else:
            mac.bridge.fence()

    def step() -> None:
        mac.clock.tick = lambda: None
        asyncio.run_coroutine_threadsafe(intervene(), loop).result(timeout=2)

    mac.clock.tick = step
    response = await mac.act("type_text", text="not sent")
    assert not response.ok
    assert not mac.posts
    assert mac.changes == [True, False]
    assert response.result["action_outcome"] == "not_sent"
    if stop == "escape":
        assert response.result["interrupted_by_user"] is True
        assert mac.bridge.local_status()["control_available"] is True


@pytest.mark.asyncio
async def test_batch_does_not_erase_completed_input_on_takeover(mac: _Mac) -> None:
    """Do not repeat earlier steps or follow up with a new screenshot on takeover."""
    mac.on_post = lambda kind: mac.physical() if kind == 2 else None
    mac.clock.tick = mac.physical
    response = await mac.act("batch", steps=[{"action": "click", "x": 1, "y": 2}] * 2)
    assert [kind for kind, _ in mac.posts] == [1, 2]
    assert mac.changes == [True, False]
    assert not response.ok
    assert response.result["error_code"] == "user_takeover"
    assert response.result["completed_steps"] == 1
    assert response.result["failed_step"] == {"index": 1, "action": "click"}
    assert response.result["action_outcome"] == "partial"
    assert response.screenshot is None


@pytest.mark.asyncio
async def test_takeover_after_press_releases_at_last_point_without_yield(mac: _Mac) -> None:
    """Never wait with the button down and never advance the release point after refusal."""
    mac.on_post = lambda kind: mac.physical(6) if kind == 6 else None
    response = await mac.act("drag", start_x=20, start_y=20, end_x=900, end_y=900)
    assert [kind for kind, _ in mac.posts] == [5, 1, 6, 2]
    assert mac.posts[-1][1] == mac.posts[-2][1]
    assert not mac.changes
    assert not mac.clock.delays
    assert response.result["error_code"] == "user_takeover"
    assert response.result["action_outcome"] == "unknown"


@pytest.mark.asyncio
async def test_quiet_is_not_reentered_for_second_unicode_chunk(mac: _Mac) -> None:
    """The key-up is mandatory; a second chunk is not."""
    mac.on_post = lambda _: mac.physical(11)
    response = await mac.act("type_text", text="x" * 32)
    assert [kind for kind, _ in mac.posts] == [10, 11]
    assert not mac.changes
    assert not mac.clock.delays
    assert response.result["action_outcome"] == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [False, True])
async def test_background_pid_ignores_even_held_activity_but_not_loss_of_grant(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stop: bool,
) -> None:
    """PID posting is never gated by unrelated user activity."""
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda *_: 0
    monkeypatch.setattr(macos_input_monitor, "detect_physical_input_conflict", lambda **_: pytest.fail("not HID"))

    def post(kind: int) -> None:
        mac.physical(12)
        if stop and kind == 10:
            mac.clock.now += 15

    mac.on_post = post
    response = await mac.act("type_text", app=APP_ID, text="x" * 32)
    assert not mac.changes
    assert not mac.clock.delays
    assert [kind for kind, _ in mac.posts] == [10, 11] * (1 if stop else 2)
    if stop:
        assert response.result["action_outcome"] == "unknown"
    else:
        assert response.ok


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "args", "activated"),
    [
        ("click", {"x": 10, "y": 20}, True),
        ("batch", {"steps": [{"action": "drag", "start_x": 1, "start_y": 2, "end_x": 3, "end_y": 4}]}, True),
        ("click", {"x": 10, "y": 20}, False),
        ("type_text", {"text": "draft"}, True),
        ("keypress", {"keys": ["enter"]}, True),
    ],
)
async def test_pid_focus_progress_survives_lost_authority_during_settle(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    args: dict[str, object],
    *,
    activated: bool,
) -> None:
    """A delivered focus record counts even if the first pointer or keyboard event is refused."""
    settled = []

    def settle(delay: float) -> None:
        settled.append(delay)
        if action == "keypress":
            mac.clock.now += 15
        else:
            mac.bridge.revoke_local_control()

    monkeypatch.setattr(macos_skylight, "activate_without_raise", lambda *_: activated)
    monkeypatch.setattr(macos_input, "time", SimpleNamespace(monotonic=time.monotonic, sleep=settle))
    response = await mac.act(action, app=APP_ID, **args)
    assert settled == [0.05]
    assert not mac.posts
    assert response.ok is activated, response
    assert response.result["action_outcome"] == ("unknown" if activated else "not_sent")
    if activated:
        assert "do not repeat" in str(response.result["warning"])
    if action == "batch":
        assert response.result["completed_steps"] == 0
        assert response.result["failed_step"] == {"index": 0, "action": "drag"}


@pytest.mark.asyncio
async def test_pid_focus_does_not_consume_first_pointer_consent(mac: _Mac, monkeypatch: pytest.MonkeyPatch) -> None:
    """After activation, loss of confirmation monitoring must still prevent even the move."""
    settled = False

    def settle(_delay: float) -> None:
        nonlocal settled
        settled = True

    def check_consent(posted: bool) -> None:
        if settled:
            raise InputMonitorUnavailableError(input_sent=posted)

    def click() -> None:
        macos_input.click_background(
            42,
            1,
            2,
            button="left",
            count=1,
            window_id=77,
            window_rect=None,
            check=lambda _: None,
        )

    monkeypatch.setattr(macos_input, "time", SimpleNamespace(monotonic=time.monotonic, sleep=settle))
    with pytest.raises(InputMonitorUnavailableError) as exc:
        await run_input("click", click, check_consent=check_consent)
    assert not mac.posts
    assert exc.value.input_sent


@pytest.mark.asyncio
async def test_cancelling_owner_fences_and_drains_pending_worker(mac: _Mac) -> None:
    """Task cancellation is not a reason to leave a to_thread worker armed or release its interlock early."""
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    resume = threading.Event()
    create = mac.api.CGEventCreateMouseEvent

    def hold(*args: object) -> object:
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(timeout=3)
        return create(*args)

    mac.api.CGEventCreateMouseEvent = hold
    async with asyncio.timeout(5):
        task = asyncio.create_task(mac.act("click", x=1, y=2))
        try:
            await started.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert mac.bridge._escape_kill_switch_armed
            assert not task.done()
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not mac.posts
    assert not mac.bridge._escape_kill_switch_armed


@pytest.mark.asyncio
async def test_expiring_after_first_modifier_only_releases_that_modifier(mac: _Mac) -> None:
    """Guard each non-release post, including an in-progress key chord."""
    mac.on_post = lambda _kind: setattr(mac.clock, "now", 21)
    response = await mac.act("keypress", keys=["shift", "tab"])
    assert [kind for kind, _ in mac.posts] == [12, 12]
    assert response.result["action_outcome"] == "unknown"


@pytest.mark.asyncio
async def test_scroll_checks_modifier_again_after_synthetic_move(mac: _Mac, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scroll ignores ordinary typing, not a modifier held just before the wheel event."""
    mac.api.kCGScrollEventUnitLine = 1
    mac.api.CGEventCreateScrollWheelEvent = lambda *_: {"kind": 22}
    mac.api.CGEventSetLocation = lambda *_: None
    held = PhysicalInputConflict(modifiers=("shift",))
    monkeypatch.setattr(macos_input_monitor, "detect_physical_input_conflict", lambda **_: held if mac.posts else None)
    response = await mac.act("scroll", direction="down", pages=1)
    assert [kind for kind, _ in mac.posts] == [5]
    assert response.result["action_outcome"] == "unknown"
    assert not mac.changes
    assert not mac.clock.delays


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["keypress", "paste"])
@pytest.mark.parametrize("changed", [True, False])
async def test_post_yield_chord_stays_bound_through_primary_down(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    *,
    changed: bool,
) -> None:
    """The synthetic modifier isn't human activity, but a new recipient still forbids the primary down."""
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 1.1 if kind == 2 else 500

    def stage(*, send_paste: Callable[[Callable[[], None]], None], **_kwargs: object) -> None:
        send_paste(lambda: None)

    monkeypatch.setattr("mindroom.desktop.macos_keycodes.resolve_macos_keycode", lambda *_args, **_kw: 9)
    monkeypatch.setattr("mindroom.desktop.macos_paste.paste_with_clipboard", stage)
    held = PhysicalInputConflict(modifiers=("command",))
    monkeypatch.setattr(macos_input_monitor, "detect_physical_input_conflict", lambda **_: held if mac.posts else None)
    if changed:
        mac.on_post = lambda _: setattr(mac, "focus", 2)
    args = {"keys": ["shift", "tab"]} if action == "keypress" else {"text": "example"}
    response = await mac.act(action, **args)
    assert [kind for kind, _ in mac.posts] == ([12, 12] if changed else [12, 10, 11, 12])
    assert mac.changes == [True, False]
    assert mac.clock.now == pytest.approx(10.1)
    if changed:
        assert response.result["action_outcome"] == "unknown"
    else:
        assert response.ok, response.error


@pytest.mark.asyncio
async def test_activity_during_clipboard_staging_aborts_without_a_second_wait(
    mac: _Mac,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Foreground paste yields before staging, and only aborts while staged."""
    mac.api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 1.1 if kind == 2 else 500
    entered = []

    def stage(*, send_paste: Callable[[Callable[[], None]], None], **_kwargs: object) -> None:
        entered.append(mac.clock.now)
        mac.physical()
        send_paste(lambda: None)

    monkeypatch.setattr("mindroom.desktop.macos_keycodes.resolve_macos_keycode", lambda *_args, **_kw: 9)
    monkeypatch.setattr("mindroom.desktop.macos_paste.paste_with_clipboard", stage)
    response = await mac.act("paste", text="not pasted")
    assert entered == [pytest.approx(10.1)]
    assert mac.changes == [True, False]
    assert mac.clock.now == pytest.approx(10.1)
    assert not mac.posts
    assert response.result["error_code"] == "user_takeover"
    assert response.result["action_outcome"] == "not_sent"


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["regrant", "deadline"])
async def test_queued_input_never_inherits_a_new_grant_or_lifetime(mac: _Mac, reason: str) -> None:
    """A controller can queue another action while the first is yielding; admission pins both."""
    read = _command("get_app_state", parameters={"app": PRIMARY_SCREEN_APP_ID, "observation": "tree"})
    await _handle(mac.bridge, _event(read))
    state = cast("dict[str, object]", _response(mac.send).result["state"])
    pending = _command(
        "click",
        request_id="queued",
        sequence=2,
        parameters={"app": PRIMARY_SCREEN_APP_ID, "state_id": state["state_id"], "x": 1, "y": 2, "observation": "none"},
    )
    await mac.bridge.on_to_device_event(_event(replace(pending, expires_at_ms=20_000)))
    if reason == "regrant":
        mac.bridge.revoke_local_control()
        mac.bridge.grant_local_control(computer=True)
    else:
        mac.clock.now += 15  # Wall time stands still, monotonic time does not.
    await mac.bridge._execute_pending(shell_starts=False)
    await mac.bridge._deliver_pending()
    response = _response(mac.send)
    assert not response.ok
    assert response.result["action_outcome"] == "not_sent"
    assert not mac.posts
