"""Tests for macOS desktop OS safety guards, redaction, Esc kill-switch, and per-app hints."""

from __future__ import annotations

import asyncio
import os
import re
import sys
import threading
import time
from collections import OrderedDict, UserList
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent
from PIL import Image

from mindroom.desktop import macos_imageio, macos_input, macos_secure_input, macos_skylight
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityCapture,
    AccessibilityElement,
    AccessibilityError,
    AccessibilityState,
    DesktopApp,
    DesktopRect,
    DesktopWindowInfo,
    InputDestination,
    KeyboardTarget,
    _MacAccessibilityBackend,
    _ScreenshotOnlyAccessibilityBackend,
    app_targetable,
)
from mindroom.desktop.bridge import DesktopBridge, DesktopBridgePolicy, DesktopControllerPolicy
from mindroom.desktop.command_journal import controller_journal_key
from mindroom.desktop.displays import DisplayGeometry
from mindroom.desktop.input import normalize_key_chord
from mindroom.desktop.macos_ax_activation import AXEnablementTracker
from mindroom.desktop.macos_event_source import PhysicalInputConflict
from mindroom.desktop.macos_input_monitor import PhysicalInputMonitor
from mindroom.desktop.macos_secure_input import SecureInputState
from mindroom.desktop.os_safety import (
    _PROTECTED_SECURITY_APP_IDS,
    MINDROOM_SYNTHETIC_EVENT_USER_DATA,
    SCREEN_LOCKED_ERROR,
    USER_INTERRUPTED_ERROR,
    DesktopGUIError,
    DisplaySleepAssertion,
    EscapeInterruptMonitor,
    _is_physical_escape_event,
    find_visible_protected_security_app,
    is_macos_screen_locked,
    is_protected_system_app,
    per_app_guidance_hint,
    protected_security_app_error,
    redact_sensitive_text,
    tag_macos_synthetic_event,
)
from mindroom.desktop.protocol import DESKTOP_APP_ACTIONS, DESKTOP_COMMAND_EVENT_TYPE, DesktopCommand, DesktopResponse
from mindroom.desktop.provider import DesktopProviderError, LocalDesktopProvider
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.desktop_helpers import (
    APP_ID,
    MEDIA,
    NOW_SECONDS,
    STATE,
    WINDOW,
    FakeProvider,
    SyntheticDesktopBridge,
    _command,
    virtual_ax_clock,
)
from tests.desktop_helpers import synthetic_macos_input as synthetic_macos_input  # noqa: PLC0414
from tests.test_desktop_accessibility import (
    FakeMacServices,
    FakeRunningApplication,
    FakeWorkspace,
    _fake_mac_backend,
)

_CONTROLLER = PinnedMatrixDevice("@cloud:example.org", "CLOUD", "cloud-fingerprint")


def _event(command: DesktopCommand) -> AuthenticatedToDeviceEvent:
    return AuthenticatedToDeviceEvent(
        source={"content": command.to_content()},
        sender=_CONTROLLER.user_id,
        type=DESKTOP_COMMAND_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice(
            _CONTROLLER.user_id,
            _CONTROLLER.device_id,
            "controller-curve-key",
            _CONTROLLER.ed25519,
        ),
    )


def _response(send: AsyncMock) -> DesktopResponse:
    return DesktopResponse.from_content(send.await_args.kwargs["content"])


def _stub_bridge_transport(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ())
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", AsyncMock())
    monkeypatch.setattr("mindroom.desktop.bridge.upload_encrypted_media", AsyncMock(return_value=MEDIA))
    send = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.bridge.send_encrypted_to_device", send)
    return send


async def _handle(bridge: DesktopBridge, event: AuthenticatedToDeviceEvent) -> None:
    await bridge.on_to_device_event(event)
    await bridge._execute_pending(shell_starts=False)
    await bridge._execute_pending(shell_starts=True)
    await bridge._deliver_pending()


# ---------------------------------------------------------------------------
# 1. Protected macOS security apps (direct + primary-screen)
# ---------------------------------------------------------------------------


def test_protected_security_app_ids_and_targetability() -> None:
    """All five macOS security/credential apps are hard-blocked even when allowlisted or under computer scope."""
    expected = {
        "com.apple.SecurityAgent",
        "com.apple.LocalAuthentication.UIAgent",
        "com.apple.LocalAuthenticationRemoteService",
        "com.apple.Passwords",
        "com.apple.keychainaccess",
    }
    assert expected == _PROTECTED_SECURITY_APP_IDS
    for app_id in expected:
        assert is_protected_system_app(app_id) is True
        assert is_protected_system_app(app_id.lower()) is True
        assert is_protected_system_app(f"  {app_id.upper()}  ") is True
        assert app_targetable(app_id, frozenset({app_id}), all_apps=False) is False
        assert app_targetable(app_id, frozenset({app_id}), all_apps=True) is False
        assert app_targetable(app_id, frozenset(), all_apps=True) is False
    assert is_protected_system_app("com.apple.TextEdit") is False
    assert app_targetable("com.apple.TextEdit", frozenset(), all_apps=True) is True
    assert app_targetable("ch.protonmail.desktop", frozenset(), all_apps=True) is True
    assert app_targetable("com.bitwarden.authenticator", frozenset(), all_apps=True) is True


def _fake_app(bundle_id: str, pid: int) -> SimpleNamespace:
    return SimpleNamespace(bundleIdentifier=lambda: bundle_id, processIdentifier=lambda: pid)


def _fake_appkit(
    *,
    frontmost: SimpleNamespace | None,
    running: list[SimpleNamespace],
    pid_lookup: dict[int, SimpleNamespace] | None = None,
) -> SimpleNamespace:
    lookup = pid_lookup or {}
    workspace = SimpleNamespace(frontmostApplication=lambda: frontmost, runningApplications=lambda: running)
    return SimpleNamespace(
        NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace),
        NSRunningApplication=SimpleNamespace(runningApplicationWithProcessIdentifier_=lambda pid: lookup.get(pid)),
    )


def _fake_window_quartz(windows: list[dict[str, object]]) -> SimpleNamespace:
    return SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        kCGWindowOwnerPID="kCGWindowOwnerPID",
        kCGWindowOwnerName="kCGWindowOwnerName",
        kCGWindowAlpha="kCGWindowAlpha",
        kCGWindowBounds="kCGWindowBounds",
        CGWindowListCopyWindowInfo=lambda _opts, _rel: windows,
    )


def test_find_visible_protected_security_app_checks_frontmost_windows_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Visible protected-app detection checks frontmost app, on-screen window owners, hidden windows, and fails closed."""
    monkeypatch.setattr("mindroom.desktop.os_safety.sys.platform", "linux")
    assert find_visible_protected_security_app() is None

    # Frontmost protected security app detected immediately.
    appkit_front = _fake_appkit(frontmost=_fake_app("com.apple.SecurityAgent", 101), running=[])
    assert (
        find_visible_protected_security_app(
            appkit_loader=lambda: appkit_front,
            quartz_loader=lambda: _fake_window_quartz([]),
        )
        == "com.apple.SecurityAgent"
    )

    # Non-frontmost visible window resolved via runningApplications.
    appkit_win = _fake_appkit(
        frontmost=_fake_app("com.apple.TextEdit", 200),
        running=[_fake_app("com.apple.TextEdit", 200), _fake_app("com.apple.keychainaccess", 301)],
    )
    quartz_win = _fake_window_quartz(
        [
            {"kCGWindowOwnerPID": 200, "kCGWindowAlpha": 1.0, "kCGWindowBounds": {"Width": 800, "Height": 600}},
            {"kCGWindowOwnerPID": 301, "kCGWindowAlpha": 1.0, "kCGWindowBounds": {"Width": 500, "Height": 400}},
        ],
    )
    assert (
        find_visible_protected_security_app(
            appkit_loader=lambda: appkit_win,
            quartz_loader=lambda: quartz_win,
        )
        == "com.apple.keychainaccess"
    )

    # Non-frontmost background agent window resolved via NSRunningApplication PID lookup.
    appkit_xpc = _fake_appkit(
        frontmost=_fake_app("com.apple.TextEdit", 200),
        running=[_fake_app("com.apple.TextEdit", 200)],
        pid_lookup={404: _fake_app("com.apple.LocalAuthentication.UIAgent", 404)},
    )
    quartz_xpc = _fake_window_quartz(
        [{"kCGWindowOwnerPID": 404, "kCGWindowAlpha": 1.0, "kCGWindowBounds": {"Width": 320, "Height": 200}}],
    )
    assert (
        find_visible_protected_security_app(
            appkit_loader=lambda: appkit_xpc,
            quartz_loader=lambda: quartz_xpc,
        )
        == "com.apple.LocalAuthentication.UIAgent"
    )

    # Hidden (zero-alpha or zero-size) protected windows are ignored.
    appkit_hidden = _fake_appkit(
        frontmost=_fake_app("com.apple.TextEdit", 200),
        running=[_fake_app("com.apple.Passwords", 505)],
    )
    quartz_hidden = _fake_window_quartz(
        [
            {"kCGWindowOwnerPID": 505, "kCGWindowAlpha": 0.0, "kCGWindowBounds": {"Width": 400, "Height": 400}},
            {"kCGWindowOwnerPID": 505, "kCGWindowAlpha": 1.0, "kCGWindowBounds": {"Width": 0, "Height": 400}},
        ],
    )
    assert (
        find_visible_protected_security_app(
            appkit_loader=lambda: appkit_hidden,
            quartz_loader=lambda: quartz_hidden,
        )
        is None
    )

    # Framework error fails closed rather than silently permitting primary-screen access.
    def _boom() -> object:
        msg = "window server error"
        raise RuntimeError(msg)

    failed = find_visible_protected_security_app(appkit_loader=_boom, quartz_loader=lambda: _fake_window_quartz([]))
    assert failed is not None
    assert "could not verify" in protected_security_app_error(failed, via_primary_screen=True)


def test_visible_password_manager_blocks_direct_targeting_but_not_primary_screen() -> None:
    """A password manager's visible window does not trigger the Apple-only primary-screen guard."""
    app_id = "COM.1PASSWORD.1PASSWORD"
    assert not app_targetable(app_id, frozenset({app_id}), all_apps=False)
    app = _fake_app(app_id, 101)
    appkit = _fake_appkit(frontmost=app, running=[app])
    quartz = _fake_window_quartz([{"kCGWindowOwnerPID": 101, "kCGWindowAlpha": 1.0}])
    assert find_visible_protected_security_app(appkit_loader=lambda: appkit, quartz_loader=lambda: quartz) is None


@pytest.mark.asyncio
async def test_protected_app_check_off_main_thread_uses_running_application_activity() -> None:
    """The worker-thread check sees a frontmost protected app without asking AppKit for frontmostApplication."""
    app = _fake_app("com.apple.Passwords", 42)
    app.isActive = lambda: True
    workspace = SimpleNamespace(runningApplications=lambda: [app])
    appkit = SimpleNamespace(NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace))
    assert (
        await asyncio.to_thread(
            find_visible_protected_security_app,
            appkit_loader=lambda: appkit,
            quartz_loader=lambda: _fake_window_quartz([]),
        )
        == "com.apple.Passwords"
    )


def test_find_visible_protected_security_app_handles_non_dict_mapping_bounds() -> None:
    """PyObjC NSDictionary-like Mapping bounds with zero width/height are filtered out as invisible windows."""

    class _NSDictionaryLike(Mapping[object, object]):
        def __init__(self, data: dict[object, object]) -> None:
            self._data = data

        def __getitem__(self, key: object) -> object:
            return self._data[key]

        def __iter__(self) -> Iterator[object]:
            return iter(self._data)

        def __len__(self) -> int:
            return len(self._data)

    appkit = _fake_appkit(
        frontmost=_fake_app("com.apple.TextEdit", 200),
        running=[_fake_app("com.apple.Passwords", 505)],
    )
    zero_width_bounds = _NSDictionaryLike({"Width": 0, "Height": 400})
    zero_height_bounds = _NSDictionaryLike({"Width": 400, "Height": 0})
    assert not isinstance(zero_width_bounds, dict)
    assert isinstance(zero_width_bounds, Mapping)

    hidden_windows = [
        _NSDictionaryLike({"kCGWindowOwnerPID": 505, "kCGWindowAlpha": 1.0, "kCGWindowBounds": zero_width_bounds}),
        _NSDictionaryLike({"kCGWindowOwnerPID": 505, "kCGWindowAlpha": 1.0, "kCGWindowBounds": zero_height_bounds}),
    ]
    assert (
        find_visible_protected_security_app(
            appkit_loader=lambda: appkit,
            quartz_loader=lambda: _fake_window_quartz(hidden_windows),  # type: ignore[arg-type]
        )
        is None
    )

    visible_bounds = _NSDictionaryLike({"Width": 420, "Height": 300})
    visible_windows = [
        _NSDictionaryLike({"kCGWindowOwnerPID": 505, "kCGWindowAlpha": 1.0, "kCGWindowBounds": visible_bounds}),
    ]
    assert (
        find_visible_protected_security_app(
            appkit_loader=lambda: appkit,
            quartz_loader=lambda: _fake_window_quartz(visible_windows),  # type: ignore[arg-type]
        )
        == "com.apple.Passwords"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocked_app", "error_label", "computer_scope"),
    [
        pytest.param("COM.1PASSWORD.1PASSWORD", "password manager", False, id="saved-1password"),
        *((app_id, "macOS security app", True) for app_id in sorted(_PROTECTED_SECURITY_APP_IDS)),
        *(
            (app_id, "password manager", True)
            for app_id in (
                "com.1password.1password",
                "com.1password.safari",
                "com.agilebits.onepassword7",
                "com.agilebits.onepassword-osx",
                "com.bitwarden.desktop",
                "com.bitwarden.desktop.beta",
                "com.bitwarden.beta.desktop",
                "org.keepassxc.keepassxc",
                "com.dashlane.dashlanephonefinal",
                "me.proton.pass.electron",
                "me.proton.pass.catalyst",
                "in.sinew.Enpass-Desktop",
            )
        ),
    ],
)
async def test_bridge_blocks_protected_apps_in_saved_and_computer_scopes(
    monkeypatch: pytest.MonkeyPatch,
    blocked_app: str,
    error_label: str,
    computer_scope: bool,
) -> None:
    """Even when in the saved selection, protected apps stay off the list and every direct action is refused."""
    transport = _stub_bridge_transport(monkeypatch)
    provider = FakeProvider(running_apps=[DesktopApp(blocked_app, "Security UI", True)])
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID, blocked_app}),
        ),
        clock=lambda: NOW_SECONDS,
    )
    bridge.grant_local_control(None if computer_scope else 60, computer=computer_scope)

    await _handle(bridge, _event(_command("list_apps", request_id="r-list", sequence=1)))
    list_resp = _response(transport)
    assert list_resp.ok is True
    listed_ids = [app["id"] for app in list_resp.result["apps"]]
    assert APP_ID in listed_ids
    assert blocked_app not in listed_ids

    for seq, action in enumerate(sorted(DESKTOP_APP_ACTIONS), start=2):
        transport.reset_mock()
        await _handle(
            bridge,
            _event(_command(action, request_id=f"r-{seq}", sequence=seq, parameters={"app": blocked_app})),
        )
        resp = _response(transport)
        assert resp.ok is False
        assert resp.error is not None
        assert f"protected {error_label}" in resp.error
        assert blocked_app in resp.error
    assert provider.calls == [("list_apps", None)]
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_blocks_primary_screen_screenshot_and_input_when_protected_app_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """primary-screen screenshots and keyboard/coordinate input fail closed when a protected security app is visible."""
    transport = _stub_bridge_transport(monkeypatch)
    visible_protected: str | None = None
    monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda: visible_protected)
    provider = FakeProvider()
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
    )
    bridge.grant_local_control(computer=True)

    # First observe primary-screen while no protected app is visible to obtain a valid state_id.
    await _handle(
        bridge,
        _event(_command("screenshot", request_id="ps-0", sequence=1, parameters={"app": PRIMARY_SCREEN_APP_ID})),
    )
    first_resp = _response(transport)
    assert first_resp.ok is True
    state_id = first_resp.result["state"]["state_id"]
    provider.calls.clear()

    # Now SecurityAgent appears on screen: screenshot, get_app_state, click, type_text, keypress, and batch all fail closed.
    visible_protected = "com.apple.SecurityAgent"
    cases = (
        ("screenshot", {"app": PRIMARY_SCREEN_APP_ID}),
        ("get_app_state", {"app": PRIMARY_SCREEN_APP_ID}),
        ("click", {"app": PRIMARY_SCREEN_APP_ID, "state_id": state_id, "x": 500, "y": 500}),
        ("type_text", {"app": PRIMARY_SCREEN_APP_ID, "state_id": state_id, "text": "hello"}),
        ("keypress", {"app": PRIMARY_SCREEN_APP_ID, "state_id": state_id, "keys": ["enter"]}),
        (
            "batch",
            {
                "app": PRIMARY_SCREEN_APP_ID,
                "state_id": state_id,
                "steps": [{"action": "click", "x": 500, "y": 500}],
            },
        ),
    )
    for seq, (action, params) in enumerate(cases, start=2):
        transport.reset_mock()
        await _handle(bridge, _event(_command(action, request_id=f"ps-{seq}", sequence=seq, parameters=params)))
        resp = _response(transport)
        assert resp.ok is False, f"{action} should fail closed"
        assert resp.error is not None
        assert "Primary-screen access is blocked" in resp.error
        assert "com.apple.SecurityAgent" in resp.error
    assert provider.calls == []
    bridge.close()


def test_provider_and_accessibility_block_primary_screen_capture_and_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct provider and accessibility primary-screen guards block capture, clicks, and mid-typing keyboard input."""
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    visible_protected: str | None = None
    monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda: visible_protected)

    backend = _ScreenshotOnlyAccessibilityBackend(frozenset({PRIMARY_SCREEN_APP_ID}), lambda: (800, 600))
    state = backend.get_app_state(PRIMARY_SCREEN_APP_ID)

    # 1. Accessibility prepare_capture / prepare_fallback / prepare_keyboard fail closed.
    visible_protected = "com.apple.Passwords"
    with pytest.raises(AccessibilityError, match=r"Primary-screen access is blocked.*com\.apple\.Passwords"):
        backend.prepare_capture(PRIMARY_SCREEN_APP_ID, state.state_id)
    with pytest.raises(AccessibilityError, match=r"Primary-screen access is blocked.*com\.apple\.Passwords"):
        backend.prepare_fallback(InputDestination(PRIMARY_SCREEN_APP_ID, state.state_id))
    with pytest.raises(AccessibilityError, match=r"Primary-screen access is blocked.*com\.apple\.Passwords"):
        backend.prepare_keyboard(InputDestination(PRIMARY_SCREEN_APP_ID, state.state_id))

    # 2. Keyboard guard fails mid-input if a security prompt appears after prepare_keyboard succeeded.
    visible_protected = None
    kb_target = backend.prepare_keyboard(InputDestination(PRIMARY_SCREEN_APP_ID, state.state_id))
    kb_target.guard()
    visible_protected = "com.apple.LocalAuthentication.UIAgent"
    with pytest.raises(AccessibilityError, match=r"Primary-screen access is blocked.*LocalAuthentication\.UIAgent"):
        kb_target.guard()

    # 3. LocalDesktopProvider.screenshot fails closed even on post-capture TOCTOU (security prompt pops during grab).
    visible_protected = None

    def _capture_triggers_prompt() -> Image.Image:
        nonlocal visible_protected
        visible_protected = "com.apple.SecurityAgent"
        return Image.new("RGB", (800, 600), color="white")

    local_input = SimpleNamespace(screen_size=lambda: (800, 600), capture=_capture_triggers_prompt)
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "linux")
    provider = LocalDesktopProvider(
        allowed_app_ids=frozenset({PRIMARY_SCREEN_APP_ID}),
        accessibility_backend=backend,
        local_input=local_input,
    )
    with pytest.raises(DesktopProviderError, match=r"Primary-screen access is blocked.*com\.apple\.SecurityAgent"):
        provider.screenshot(app_id=PRIMARY_SCREEN_APP_ID, state_id=state.state_id)


# ---------------------------------------------------------------------------
# 2. Fail-fast lock-screen detection
# ---------------------------------------------------------------------------


def test_is_macos_screen_locked_non_macos_and_darwin_states(monkeypatch: pytest.MonkeyPatch) -> None:
    """Screen-lock check returns False off macOS and inspects CGSSessionScreenIsLocked on darwin."""
    monkeypatch.setattr("mindroom.desktop.os_safety.sys.platform", "linux")
    assert is_macos_screen_locked() is False

    monkeypatch.setattr("mindroom.desktop.os_safety.sys.platform", "darwin")
    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": 1}),
    )
    assert is_macos_screen_locked() is True

    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": 0}),
    )
    assert is_macos_screen_locked() is False

    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(CGSessionCopyCurrentDictionary=lambda: None),
    )
    assert is_macos_screen_locked() is True

    def _boom() -> dict[str, object]:
        msg = "quartz unavailable"
        raise RuntimeError(msg)

    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGSessionCopyCurrentDictionary=_boom))
    assert is_macos_screen_locked() is True


@pytest.mark.asyncio
async def test_bridge_fails_fast_when_screen_is_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Locked macOS screens fail fast on GUI actions without touching the provider, while status still works."""
    transport = _stub_bridge_transport(monkeypatch)
    locked = False
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: locked)
    provider = FakeProvider()
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
            allow_control=True,
            control_lease_expires_at_ms=(NOW_SECONDS + 60) * 1000,
        ),
        clock=lambda: NOW_SECONDS,
    )

    # First observe while unlocked to obtain a valid state_id.
    await _handle(bridge, _event(_command("get_app_state", request_id="r1", sequence=1)))
    state_id = _response(transport).result["state"]["state_id"]
    provider.calls.clear()

    # Lock the screen: GUI control and GUI reads must fail fast before touching provider.
    locked = True
    for seq, (action, params) in enumerate(
        (
            ("click_element", {"app": APP_ID, "state_id": state_id, "element_index": 0}),
            ("launch_app", {"app": APP_ID}),
            ("get_app_state", {"app": APP_ID}),
        ),
        start=2,
    ):
        transport.reset_mock()
        await _handle(bridge, _event(_command(action, request_id=f"r{seq}", sequence=seq, parameters=params)))
        resp = _response(transport)
        assert resp.ok is False
        assert resp.error == SCREEN_LOCKED_ERROR
    assert provider.calls == []

    # Non-GUI status remains available when screen is locked.
    transport.reset_mock()
    await _handle(bridge, _event(_command("status", request_id="r-status", sequence=5)))
    assert _response(transport).ok is True
    bridge.close()


# ---------------------------------------------------------------------------
# 3. Display-sleep prevention (ref-counted & fault-tolerant)
# ---------------------------------------------------------------------------


def test_display_sleep_assertion_ref_counting_finally_and_error_resilience() -> None:
    """DisplaySleepAssertion ref-counts nested acquires, releases on exceptions, and tolerates OS errors."""
    created: list[str] = []
    released: list[int] = []
    next_id = 100

    def _create(reason: str) -> int:
        nonlocal next_id
        created.append(reason)
        next_id += 1
        return next_id

    assertion = DisplaySleepAssertion(
        reason="test-control",
        create_assertion=_create,
        release_assertion=released.append,
    )

    # Nested acquire creates once, releases only when outer exits.
    with assertion:
        assert created == ["test-control"]
        assert released == []
        with assertion:
            assert len(created) == 1
            assert released == []
        assert released == []
    assert released == [101]

    # Extra release is a safe no-op.
    assertion.release()
    assert released == [101]

    # Exception inside context still releases cleanly in finally.
    def _raise_inside() -> None:
        with assertion:
            assert len(created) == 2
            msg = "boom"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        _raise_inside()
    assert released == [101, 102]

    # Force-release clears even nested acquires (teardown safety).
    assertion.acquire()
    assertion.acquire()
    assertion.release(force_all=True)
    assert released == [101, 102, 103]

    # Fault tolerance: create/release errors never break actions.
    def _fail_create(_reason: str) -> int:
        msg = "iokit create error"
        raise OSError(msg)

    def _fail_release(_aid: int) -> None:
        msg = "iokit release error"
        raise OSError(msg)

    faulty_create = DisplaySleepAssertion(create_assertion=_fail_create, release_assertion=released.append)
    with faulty_create:
        pass

    faulty_release = DisplaySleepAssertion(create_assertion=lambda _r: 55, release_assertion=_fail_release)
    with faulty_release:
        pass


@pytest.mark.asyncio
async def test_bridge_holds_display_sleep_assertion_only_during_control_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DisplaySleepAssertion is acquired during GUI control/batch execution and always released in finally."""
    transport = _stub_bridge_transport(monkeypatch)
    events: list[str] = []
    assertion = DisplaySleepAssertion(
        create_assertion=lambda _r: (events.append("acquire"), 42)[1],
        release_assertion=lambda aid: events.append(f"release:{aid}"),
    )

    class _RecordingProvider(FakeProvider):
        def click_element(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            click_count: int = 1,
            modifiers: Sequence[str] = (),
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            events.append("click_element")
            super().click_element(
                destination=destination,
                element_index=element_index,
                click_count=click_count,
                modifiers=modifiers,
                is_interrupted=is_interrupted,
            )

        def launch_app(self, app_id: str) -> None:
            events.append("launch_app_boom")
            del app_id
            msg = "launch failed"
            raise DesktopProviderError(msg)

    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=_RecordingProvider(),
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
            allow_control=True,
            control_lease_expires_at_ms=(NOW_SECONDS + 60) * 1000,
        ),
        clock=lambda: NOW_SECONDS,
        display_sleep_assertion=assertion,
    )

    # Read-only get_app_state does NOT acquire display-sleep assertion.
    await _handle(bridge, _event(_command("get_app_state", request_id="r1", sequence=1)))
    state_id = _response(transport).result["state"]["state_id"]
    assert events == []

    # Control action acquires before executing and releases right after.
    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                request_id="r2",
                sequence=2,
                parameters={"app": APP_ID, "state_id": state_id, "element_index": 0},
            ),
        ),
    )
    assert _response(transport).ok is True
    assert events == ["acquire", "click_element", "release:42"]

    # Failed control action STILL releases assertion in finally.
    events.clear()
    transport.reset_mock()
    await _handle(bridge, _event(_command("launch_app", request_id="r3", sequence=3)))
    assert _response(transport).ok is False
    assert events == ["acquire", "launch_app_boom", "release:42"]
    bridge.close()


# ---------------------------------------------------------------------------
# 4. Secret/credential regex redaction (including Luhn validation & raw wait_for)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Bearer tokens
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload123.sig456", "Authorization: [REDACTED_BEARER]"),
        ("Header bearer tok_9876543210", "Header [REDACTED_BEARER]"),
        # AWS keys
        ("export AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE", "export AWS_ACCESS_KEY_ID=[REDACTED_AWS_KEY]"),
        ("Temp key ASIA1234567890ABCDEF", "Temp key [REDACTED_AWS_KEY]"),
        # Common API key prefixes (prefixed and high-entropy bare sk-)
        ("key=sk-proj-1234567890abcdef1234", "key=[REDACTED_API_KEY]"),
        ("sk-ant-api03-abcdef1234567890", "[REDACTED_API_KEY]"),
        ("key=sk-AbCdEf1234567890GhIjKl", "key=[REDACTED_API_KEY]"),
        ("token: ghp_1234567890abcdef1234567890abcdef1234", "token: [REDACTED_API_KEY]"),
        ("oauth gho_1234567890abcdef1234567890abcdef1234", "oauth [REDACTED_API_KEY]"),
        ("pat github_pat_11ABCDEFG_1234567890abcdef1234", "pat [REDACTED_API_KEY]"),
        ("slack xoxb-123456789012-123456789012-AbCdEfGhIjKl", "slack [REDACTED_API_KEY]"),
        ("slack xoxp-123456789012-abcdef123456", "slack [REDACTED_API_KEY]"),
        ("google AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeQe", "google [REDACTED_API_KEY]"),
        # Generic inline secrets & PEM keys
        (
            "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "AWS_SECRET_ACCESS_KEY=[REDACTED_SECRET]",
        ),
        ('DB_PASSWORD="super_secret_password"', 'DB_PASSWORD="[REDACTED_SECRET]"'),
        ('DB_PASSWORD="$(helper --api-key="sample-secret-1234")"', 'DB_PASSWORD="[REDACTED_SECRET]"'),
        ("password='four plain words here'", "password='[REDACTED_SECRET]'"),
        ('password="four plain words here"', 'password="[REDACTED_SECRET]"'),
        ("ghs_1234567890abcdef1234", "[REDACTED_API_KEY]"),
        ("ghu_1234567890abcdef1234", "[REDACTED_API_KEY]"),
        ("ghr_1234567890abcdef1234", "[REDACTED_API_KEY]"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.signature", "[REDACTED_JWT]"),
        ("password=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.signature:tail8", "password=[REDACTED_SECRET]"),
        # Outside the JWT, neither assignment has any digits or other secret-like characters.
        ("password: prefix:eyJhbGciOiJIUzI1NiJ9.payload.signature:suffix", "password: [REDACTED_SECRET]"),
        ("password: eyJhbGciOiJIUzI1NiJ9.payload.signature:suffix", "password: [REDACTED_SECRET]"),
        ("password: eyJhbGciOiJIUzI1NiJ9.payload.signature", "password: [REDACTED_JWT]"),
        ('password="ghs_1234567890abcdef1234!tail8"', 'password="[REDACTED_SECRET]"'),
        ("DB_PASSWORD=topsecretvalue99", "DB_PASSWORD=[REDACTED_SECRET]"),
        (
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
            "[REDACTED_PRIVATE_KEY]",
        ),
        # Luhn-valid credit cards (Visa 16, Amex 15, hyphenated, spaced, bare)
        ("Card: 4532-0151-1283-0366", "Card: [REDACTED_CREDIT_CARD]"),
        ("Card: 4532 0151 1283 0366", "Card: [REDACTED_CREDIT_CARD]"),
        ("Pay 4532015112830366 now", "Pay [REDACTED_CREDIT_CARD] now"),
        ("Amex 378282246310005", "Amex [REDACTED_CREDIT_CARD]"),
    ],
)
def test_redact_sensitive_text_true_positives(raw: str, expected: str) -> None:
    """Secrets, API keys, AWS keys, Bearer tokens, and Luhn-valid card numbers are redacted cleanly."""
    assert redact_sensitive_text(raw) == expected


@pytest.mark.parametrize(
    "benign",
    [
        "",
        "Save Document",
        "Password:",
        "password: required",
        "Password: ••••••••••••",
        "Bearer of bad news",
        "Bearer authentication",
        "disk-space-available-12345",
        # Code annotations, UI labels, env lookups, and hyphenated tool names must NOT be mangled.
        "passwordField: UITextField",
        "Change password: Settings",
        "api_key: os.environ.get",
        "sk-learn-classifier-tool",
        # Non-Luhn 16-digit numbers, phones, dates/timestamps, all-zero numbers, UUIDs must NOT be mangled.
        "ID: 4111-1111-1111-1112",
        "Order 1234-5678-9012-3456",
        "Phone: +1-415-555-0199",
        "Timestamp: 2026-11-30 14:25:00",
        "Date-ref: 2026-11-30 123456",
        "Zeros: 0000000000000000",
        "UUID: 550e8400-e29b-41d4-a716-446655440000",
    ],
)
def test_redact_sensitive_text_avoids_false_positives(benign: str) -> None:
    """Ordinary UI labels, code snippets, phone numbers, timestamps, and non-Luhn IDs are left intact."""
    assert redact_sensitive_text(benign) == benign


@pytest.mark.asyncio
async def test_bridge_redacts_ax_observations_before_returning_to_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Secrets in AX names, values, descriptions, and window titles are redacted while AXSecureTextField masking holds."""
    transport = _stub_bridge_transport(monkeypatch)
    secret_state = AccessibilityState(
        state_id="state-secret",
        app_id=APP_ID,
        app_name="Terminal",
        window=WINDOW,
        window_title="env — Bearer tok_secret_12345",
        windows=(
            DesktopWindowInfo(window_id=7, title="Tab AKIAIOSFODNN7EXAMPLE", focused=True),
            DesktopWindowInfo(window_id=8, title="Notes", focused=False),
        ),
        elements=(
            AccessibilityElement(
                index=0,
                depth=0,
                parent_index=None,
                role="AXTextArea",
                subrole=None,
                name="API key sk-proj-1234567890abcdef1234",
                value="Card 4532-0151-1283-0366 and Order 4111-1111-1111-1112",
                enabled=True,
                settable=True,
                bounds=DesktopRect(10, 10, 200, 40),
                actions=(),
                description="DB_PASSWORD=topsecretvalue99",
            ),
            AccessibilityElement(
                index=1,
                depth=0,
                parent_index=None,
                role="AXSecureTextField",
                subrole=None,
                name="Password",
                value=None,
                enabled=True,
                settable=False,
                bounds=DesktopRect(10, 60, 200, 30),
                actions=(),
            ),
        ),
        truncated=False,
    )

    class _SecretProvider(FakeProvider):
        def get_app_state(self, app_id: str, **_kwargs: object) -> AccessibilityState:
            self.calls.append(("get_app_state", app_id))
            self.state_count += 1
            return replace(secret_state, state_id=f"state-secret-{self.state_count}")

    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=_SecretProvider(),
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(bridge, _event(_command("get_app_state", request_id="r-sec", sequence=1)))
    state_payload = _response(transport).result["state"]
    assert state_payload["window_title"] == "env — [REDACTED_BEARER]"
    assert state_payload["windows"][0]["title"] == "Tab [REDACTED_AWS_KEY]"
    assert state_payload["elements"][0]["name"] == "API key [REDACTED_API_KEY]"
    assert state_payload["elements"][0]["value"] == "Card [REDACTED_CREDIT_CARD] and Order 4111-1111-1111-1112"
    assert "value" not in state_payload["elements"][1]
    assert state_payload["elements"][1]["role"] == "AXSecureTextField"

    # The wait predicate sees the same display text as the reply, not the credential.
    for sequence, text, expected in [(1, "sk-proj-1234567890abcdef1234", False), (2, "[REDACTED_API_KEY]", True)]:
        await _handle(
            bridge,
            _event(
                _command(
                    "wait_for",
                    request_id=f"r-wait-{sequence}",
                    sequence=1,
                    session_id=f"wait-session-{sequence}",
                    parameters={"app": APP_ID, "text": text, "timeout_ms": 100},
                ),
            ),
        )
        wait_result = _response(transport).result
        assert wait_result["matched"] is expected
        assert wait_result["state"]["elements"][0]["name"] == "API key [REDACTED_API_KEY]"
    bridge.close()


# ---------------------------------------------------------------------------
# 5. Global pass-through macOS CGEventTap physical Esc kill-switch
# ---------------------------------------------------------------------------


def _fake_escape_quartz(
    *,
    tap_available: bool = True,
    release_gates: list[threading.Event] | None = None,
) -> tuple[SimpleNamespace, dict[str, object]]:
    """Build a controllable fake Quartz module for EscapeInterruptMonitor unit tests."""
    tap_counter = 0
    counter_lock = threading.Lock()
    tls = threading.local()
    loop_stops: dict[str, threading.Event] = {}
    invalidated_events: dict[str, threading.Event] = {}
    taps: dict[str, SimpleNamespace] = {}
    state: dict[str, object] = {
        "callbacks": [],
        "tap_options": [],
        "tap_enabled": [],
        "invalidated": [],
        "invalidated_events": invalidated_events,
        "removed": [],
        "stopped": [],
    }

    def _create_tap(point: int, _place: int, opt: int, mask: int, callback: object, _ref: object) -> object | None:
        nonlocal tap_counter
        state["tap_options"].append((point, opt))  # type: ignore[union-attr]
        if not tap_available:
            return None
        with counter_lock:
            tap_counter += 1
            idx = tap_counter
        tap_id = f"fake-tap-{idx}"
        taps[tap_id] = SimpleNamespace(
            eventTapID=idx,
            tappingProcess=os.getpid(),
            tapPoint=point,
            options=opt,
            eventsOfInterest=mask,
            enabled=True,
        )
        tls.idx = idx
        invalidated_events[tap_id] = threading.Event()
        state["callbacks"].append(callback)  # type: ignore[union-attr]
        return tap_id

    def _get_current() -> str:
        loop_id = f"fake-loop-{tls.idx}"
        loop_stops[loop_id] = threading.Event()
        return loop_id

    def _run() -> None:
        idx = int(tls.idx)
        loop_id = f"fake-loop-{idx}"
        loop_stops[loop_id].wait(timeout=2.0)
        if release_gates is not None and idx - 1 < len(release_gates):
            release_gates[idx - 1].wait(timeout=2.0)

    def _stop(loop_id: str) -> None:
        state["stopped"].append(loop_id)  # type: ignore[union-attr]
        if loop_id in loop_stops:
            loop_stops[loop_id].set()

    def _invalidate(tap: str) -> None:
        taps.pop(tap)
        state["invalidated"].append(tap)  # type: ignore[union-attr]
        invalidated_events[tap].set()

    def _enable(tap: str, enabled: bool) -> None:
        taps[tap].enabled = enabled
        state["tap_enabled"].append((tap, enabled))  # type: ignore[union-attr]

    quartz = SimpleNamespace(
        taps=taps,
        kCGHIDEventTap=0,
        kCGSessionEventTap=1,
        kCGHeadInsertEventTap=0,
        kCGEventTapOptionDefault=0,
        kCGEventTapOptionListenOnly=1,
        kCGEventKeyDown=10,
        kCGKeyboardEventKeycode=9,
        kCGEventSourceUserData=42,
        kCGEventSourceUnixProcessID=41,
        kCGEventSourceStateID=45,
        kCGEventSourceStatePrivate=-1,
        kCGEventTapDisabledByTimeout=0xFFFFFFFE,
        kCGEventTapDisabledByUserInput=0xFFFFFFFF,
        kCFRunLoopCommonModes="common",
        CGEventMaskBit=lambda kind: 1 << kind,
        CGPreflightListenEventAccess=lambda: True,
        CGGetEventTapList=lambda *_: (0, tuple(taps.values()), len(taps)),
        CGEventTapCreate=_create_tap,
        CFMachPortCreateRunLoopSource=lambda _alloc, tap, _order: f"source-{tap}",
        CFRunLoopGetCurrent=_get_current,
        CFRunLoopAddSource=lambda _loop, _source, _mode: None,
        CFRunLoopRemoveSource=lambda _loop, source, _mode: state["removed"].append(source),  # type: ignore[union-attr]
        CFRunLoopRun=_run,
        CFRunLoopStop=_stop,
        CGEventTapEnable=_enable,
        CGEventTapIsEnabled=lambda tap: taps[tap].enabled,
        CFMachPortInvalidate=_invalidate,
        CGEventGetIntegerValueField=lambda ev, field_id: ev.get(field_id, 0),
        CGEventSetIntegerValueField=lambda ev, field_id, value: ev.__setitem__(field_id, value),
    )
    return quartz, state


def test_is_physical_escape_event_filters_synthetic_and_non_escape() -> None:
    """Only physical Escape key-down events trigger; MindRoom synthetic and other keys are ignored."""
    quartz, _ = _fake_escape_quartz()
    physical_esc = {9: 53, 42: 0, 41: 0, 45: 1}
    assert _is_physical_escape_event(quartz, quartz.kCGEventKeyDown, physical_esc, own_pid=9999) is True

    # Tagged synthetic Esc is ignored.
    tagged_esc = dict(physical_esc)
    tag_macos_synthetic_event(quartz, tagged_esc)
    assert tagged_esc[42] == MINDROOM_SYNTHETIC_EVENT_USER_DATA
    assert _is_physical_escape_event(quartz, quartz.kCGEventKeyDown, tagged_esc, own_pid=9999) is False

    # Same-PID synthetic Esc is ignored.
    assert (
        _is_physical_escape_event(quartz, quartz.kCGEventKeyDown, {9: 53, 42: 0, 41: 9999, 45: 1}, own_pid=9999)
        is False
    )
    # Private event-source synthetic Esc is ignored.
    assert (
        _is_physical_escape_event(quartz, quartz.kCGEventKeyDown, {9: 53, 42: 0, 41: 0, 45: -1}, own_pid=9999) is False
    )
    # Non-Esc key or key-up is ignored.
    assert (
        _is_physical_escape_event(quartz, quartz.kCGEventKeyDown, {9: 36, 42: 0, 41: 0, 45: 1}, own_pid=9999) is False
    )
    assert _is_physical_escape_event(quartz, 11, physical_esc, own_pid=9999) is False


def test_escape_interrupt_monitor_passive_tap_debounce_restart_race_and_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only listen at the non-root session tap, debouncing and discarding callbacks from previous generations."""
    now = 10.0
    fired: list[float] = []
    gate1 = threading.Event()
    gate2 = threading.Event()
    gate2.set()
    quartz, state = _fake_escape_quartz(tap_available=True, release_gates=[gate1, gate2])
    monitor = EscapeInterruptMonitor(
        lambda: fired.append(now),
        debounce_seconds=0.25,
        monotonic_clock=lambda: now,
        quartz_loader=lambda: quartz,
    )

    assert monitor.start() is True
    assert state["tap_options"] == [(quartz.kCGSessionEventTap, quartz.kCGEventTapOptionListenOnly)]
    cb1 = state["callbacks"][0]  # type: ignore[index]
    assert callable(cb1)

    physical_esc = {9: 53, 42: 0, 41: 0, 45: 1}
    # Pass-through callback returns event untouched so Esc continues to target app.
    assert cb1(None, quartz.kCGEventKeyDown, physical_esc, None) is physical_esc
    assert fired == [10.0]

    # Rapid repeat within debounce window is ignored.
    now = 10.1
    cb1(None, quartz.kCGEventKeyDown, physical_esc, None)
    assert fired == [10.0]

    # After debounce window, triggers again.
    now = 10.3
    cb1(None, quartz.kCGEventKeyDown, physical_esc, None)
    assert fired == [10.0, 10.3]

    # Tap disabled by timeout re-enables itself.
    cb1(None, quartz.kCGEventTapDisabledByTimeout, physical_esc, None)
    assert ("fake-tap-1", True) in state["tap_enabled"]  # type: ignore[operator]

    # Non-blocking stop followed immediately by restart while thread 1 is still finishing cleanup:
    # thread 1's finally MUST NOT clear thread 2's tap/run_loop handles!
    monitor.stop(wait=False)
    assert monitor.start() is True
    gate1.set()  # Allow thread 1 to finish its finally block AFTER thread 2 started.
    assert state["invalidated_events"]["fake-tap-1"].wait(timeout=1.0)  # type: ignore[index]

    # Stale callback from thread 1 must NOT fire; thread 2's callback MUST still fire!
    now = 11.0
    cb1(None, quartz.kCGEventKeyDown, physical_esc, None)
    assert fired == [10.0, 10.3]
    cb2 = state["callbacks"][1]  # type: ignore[index]
    cb2(None, quartz.kCGEventKeyDown, physical_esc, None)
    assert fired == [10.0, 10.3, 11.0]

    monitor.stop(wait=True)
    assert "fake-tap-1" in state["invalidated"]  # type: ignore[operator]
    assert "fake-tap-2" in state["invalidated"]  # type: ignore[operator]
    assert ("fake-tap-2", False) in state["tap_enabled"]  # type: ignore[operator]

    # Unavailable tap (missing Accessibility permission) returns False gracefully.
    unavail_quartz, _ = _fake_escape_quartz(tap_available=False)
    unavail_monitor = EscapeInterruptMonitor(lambda: None, quartz_loader=lambda: unavail_quartz)
    assert unavail_monitor.start() is False
    unavail_monitor.stop(wait=True)

    # Non-macOS without injected loader is a clean no-op.
    monkeypatch.setattr("mindroom.desktop.os_safety.sys.platform", "linux")
    noop_monitor = EscapeInterruptMonitor(lambda: None)
    assert noop_monitor.start() is False
    noop_monitor.stop(wait=True)


def _make_escape_bridge(
    *,
    start_succeeds: bool,
    interrupt_on_click: bool = False,
) -> tuple[DesktopBridge, FakeProvider, list[str], list[object], list[bool]]:
    monitor_events: list[str] = []
    captured_callback: list[object] = []
    armed_during_click: list[bool] = []
    bridge_ref: list[DesktopBridge] = []

    class _FakeMonitor(EscapeInterruptMonitor):
        def start(self) -> bool:
            monitor_events.append("start")
            return start_succeeds

        def stop(self, *, wait: bool = False) -> None:
            monitor_events.append(f"stop:{wait}")

    class _InterruptingProvider(FakeProvider):
        def click_element(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            click_count: int = 1,
            modifiers: Sequence[str] = (),
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            armed_during_click.append(bool(bridge_ref[0].local_status()["escape_kill_switch_armed"]))
            super().click_element(
                destination=destination,
                element_index=element_index,
                click_count=click_count,
                modifiers=modifiers,
                is_interrupted=is_interrupted,
            )
            if interrupt_on_click and callable(captured_callback[0]):
                captured_callback[0]()

    provider = _InterruptingProvider()
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
        escape_monitor_factory=lambda cb: (captured_callback.append(cb), _FakeMonitor(cb))[1],
    )
    bridge_ref.append(bridge)
    return bridge, provider, monitor_events, captured_callback, armed_during_click


@pytest.mark.asyncio
async def test_bridge_escape_kill_switch_never_arms_idle_and_reports_unarmed_honestly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle Full Control never arms Esc monitoring, ignores idle Esc, and reports unarmed when tap creation fails."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, _provider, monitor_events, captured_callback, armed_during_click = _make_escape_bridge(start_succeeds=False)
    bridge.grant_local_control(computer=True)

    assert monitor_events == []
    assert bridge.local_status()["escape_kill_switch_armed"] is False
    assert callable(captured_callback[0])
    captured_callback[0]()
    assert bridge._user_interrupted is False
    assert bridge.local_status()["control_available"] is True
    assert bridge.local_status()["control_scope"] == "computer"

    await _handle(bridge, _event(_command("get_app_state", request_id="r1", sequence=1)))
    state_id = _response(transport).result["state"]["state_id"]
    assert monitor_events == []

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                request_id="r2",
                sequence=2,
                parameters={"app": APP_ID, "state_id": state_id, "element_index": 0},
            ),
        ),
    )
    assert _response(transport).ok is True
    assert armed_during_click == [False]
    assert bridge.local_status()["escape_kill_switch_armed"] is False
    assert monitor_events == ["start", "stop:False"]
    bridge.close()
    assert monitor_events[-1] == "stop:True"


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["computer", "saved_apps"])
async def test_bridge_escape_kill_switch_aborts_in_flight_batch_and_resumes_after_requery(
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
) -> None:
    """Physical Esc aborts remaining steps without revoking the grant or changing the saved-apps allowlist."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, provider, monitor_events, _cb, armed_during_click = _make_escape_bridge(
        start_succeeds=True,
        interrupt_on_click=True,
    )
    if scope == "saved_apps":
        bridge.grant_local_control(60)
    else:
        bridge.grant_local_control(computer=True)

    await _handle(bridge, _event(_command("get_app_state", request_id="r1", sequence=1)))
    state_id = _response(transport).result["state"]["state_id"]
    ref0 = replace(STATE, state_id=state_id).element_ref(0)

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "batch",
                request_id="r2",
                sequence=2,
                parameters={
                    "app": APP_ID,
                    "state_id": state_id,
                    "steps": [
                        {"action": "click_element", "element_ref": ref0},
                        {"action": "click_element", "element_ref": ref0},
                    ],
                },
            ),
        ),
    )
    batch_resp = _response(transport)
    assert armed_during_click == [True]
    assert batch_resp.ok is False
    assert batch_resp.error == USER_INTERRUPTED_ERROR
    assert batch_resp.result["interrupted_by_user"] is True
    assert batch_resp.result["requires_requery"] is True
    assert batch_resp.result["completed_steps"] == 1
    assert batch_resp.result["total_steps"] == 2
    assert len([call for call in provider.calls if call[0] == "click_element"]) == 1
    assert bridge._user_interrupted is True
    assert bridge.local_status()["control_available"] is True
    assert bridge.local_status()["control_scope"] == scope
    assert bridge.local_status()["escape_kill_switch_armed"] is False
    assert bridge.local_status()["interrupted_by_user"] is True

    # Immediate control without re-observing is rejected with user-interrupted flags.
    transport.reset_mock()
    await _handle(bridge, _event(_command("launch_app", request_id="r3", sequence=3)))
    next_resp = _response(transport)
    assert next_resp.ok is False
    assert next_resp.error == USER_INTERRUPTED_ERROR
    assert next_resp.result["interrupted_by_user"] is True
    assert next_resp.result["requires_requery"] is True

    if scope == "saved_apps":
        unsaved = _command("get_app_state", request_id="unsaved", sequence=4, parameters={"app": "com.example.Other"})
        await _handle(bridge, _event(unsaved))
        refused = _response(transport)
        assert refused.error == "Desktop command must target an application in the local allowlist."
        assert "requires_requery" not in refused.result

    # Re-observing satisfies requires_requery and clears user_interrupted cleanly.
    transport.reset_mock()
    await _handle(bridge, _event(_command("get_app_state", request_id="r5", sequence=5)))
    assert _response(transport).ok is True
    assert bridge._user_interrupted is False

    # Control resumes with the existing grant.
    transport.reset_mock()
    await _handle(bridge, _event(_command("launch_app", request_id="r6", sequence=6)))
    assert _response(transport).ok is True
    assert bridge.local_status()["escape_kill_switch_armed"] is False
    bridge.close()
    assert monitor_events[-1] == "stop:True"


def test_escape_interrupt_monitor_callback_never_swallows_event_on_exception() -> None:
    """Unexpected exceptions in the CGEventTap callback still return the event untouched."""
    quartz, state = _fake_escape_quartz(tap_available=True)

    def _boom_field(_event: object, _field: int) -> int:
        msg = "quartz field read error"
        raise RuntimeError(msg)

    def _boom_enable(_tap: object, _enabled: bool) -> None:
        msg = "quartz tap enable error"
        raise RuntimeError(msg)

    quartz.CGEventGetIntegerValueField = _boom_field
    monitor = EscapeInterruptMonitor(lambda: None, quartz_loader=lambda: quartz)
    assert monitor.start() is True
    cb = state["callbacks"][0]  # type: ignore[index]
    assert callable(cb)

    sentinel_key = object()
    assert cb(None, quartz.kCGEventKeyDown, sentinel_key, None) is sentinel_key

    quartz.CGEventTapEnable = _boom_enable
    sentinel_timeout = object()
    assert cb(None, quartz.kCGEventTapDisabledByTimeout, sentinel_timeout, None) is sentinel_timeout
    assert not monitor.armed
    monitor.stop(wait=True)


def _make_macos_chunked_input_bridge(
    monkeypatch: pytest.MonkeyPatch,
    *,
    allowed_app_ids: frozenset[str] = frozenset({APP_ID}),
) -> tuple[DesktopBridge, list[object]]:
    """Build a DesktopBridge backed by a real LocalDesktopProvider on simulated macOS."""
    captured_callback: list[object] = []

    clock = virtual_ax_clock(monkeypatch)
    api, _ = _fake_escape_quartz()
    api.CGEventSourceSecondsSinceLastEventType = lambda *_: 999.0
    monkeypatch.setattr("mindroom.desktop.macos_input_monitor.detect_physical_input_conflict", lambda **_: None)

    def fake_monitor(callback: Callable[[], None]) -> PhysicalInputMonitor:
        captured_callback.append(callback)
        return PhysicalInputMonitor(callback, quartz_loader=lambda: api, monotonic_clock=clock)

    class _FakeMacAccessibility:
        def __init__(self) -> None:
            self._count = 0

        def availability(self) -> dict[str, object]:
            return {"available": True, "backend": "fake-macos"}

        def get_app_state(self, app_id: str, **_kwargs: object) -> AccessibilityState:
            self._count += 1
            return replace(
                STATE,
                app_id=app_id,
                state_id=f"state-{self._count}",
                window_id=None if app_id == PRIMARY_SCREEN_APP_ID else 77,
            )

        def prepare_keyboard(
            self,
            destination: InputDestination,
        ) -> KeyboardTarget:
            app_id = destination.app_id
            if app_id == PRIMARY_SCREEN_APP_ID:
                return KeyboardTarget(guard=lambda: None, process_id=None, window_id=None, window=None)
            return KeyboardTarget(guard=lambda: None, process_id=42, window_id=77, window=WINDOW)

        def prepare_fallback(
            self,
            destination: InputDestination,
        ) -> AccessibilityCapture:
            app_id = destination.app_id
            if app_id == PRIMARY_SCREEN_APP_ID:
                return AccessibilityCapture(
                    replace(STATE, app_id=app_id, window_id=None),
                    process_id=None,
                    window_id=None,
                )
            return AccessibilityCapture(replace(STATE, app_id=app_id, window_id=77), process_id=42, window_id=77)

    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda: None)
    monkeypatch.setattr(macos_secure_input, "secure_input_state", lambda: SecureInputState(enabled=False))
    monkeypatch.setattr("mindroom.desktop.provider.detect_physical_input_conflict", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 77 if expected_window_id is None else expected_window_id,
    )
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.time",
        SimpleNamespace(monotonic=time.monotonic, sleep=lambda _delay: None),
    )
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.activate_without_raise", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.post_to_pid", lambda *_args, **_kw: False)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.set_integer_field", lambda *_args: False)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.set_window_location", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.window_location_is_window_local", lambda: False)

    provider = LocalDesktopProvider(
        allowed_app_ids=allowed_app_ids,
        accessibility_backend=_FakeMacAccessibility(),  # type: ignore[arg-type]
    )
    provider._display_geometry = lambda: (DisplayGeometry("primary", DesktopRect(0, 0, 1920, 1080), 1920, 1080),)
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=allowed_app_ids,
        ),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=clock,
        escape_monitor_factory=fake_monitor,
    )
    bridge.grant_local_control(computer=True)
    return bridge, captured_callback


def _watch_system_wide_focus(
    monkeypatch: pytest.MonkeyPatch,
    services: FakeMacServices,
    on_focus: Callable[[], None],
) -> None:
    services.attributes["system-wide"] = {services.kAXFocusedUIElementAttribute: "button"}
    copy_attribute = services.AXUIElementCopyAttributeValue

    def watch_focus(reference: object, attribute: str, unused: object) -> tuple[int, object | None]:
        if reference == "system-wide" and attribute == services.kAXFocusedUIElementAttribute:
            on_focus()
        return copy_attribute(reference, attribute, unused)

    monkeypatch.setattr(services, "AXUIElementCreateSystemWide", lambda: "system-wide", raising=False)
    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", watch_focus)


def _assert_typing_blocked(response: DesktopResponse, reason: str, *, input_posted: bool) -> None:
    if input_posted:
        assert response.ok
        assert response.result["action_outcome"] == "unknown"
        warning = str(response.result["warning"])
        assert reason in warning
        assert "do not repeat" in warning
    else:
        assert not response.ok
        assert response.error == reason
        assert response.result["action_outcome"] == "not_sent"


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("lease_expires", [False, True], ids=["active-lease", "expired-lease"])
async def test_portable_typing_rechecks_control_lease_between_writes(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    lease_expires: bool,
) -> None:
    """A valid lease sends all text; expiry after the first write prevents sending the suffix."""
    transport = _stub_bridge_transport(monkeypatch)
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", platform)
    now = NOW_SECONDS
    writes: list[str] = []

    def type_chunks(text: str, *, before_chunk: Callable[[], None]) -> None:
        nonlocal now
        for offset in range(0, len(text), 32):
            before_chunk()
            writes.append(text[offset : offset + 32])
            if lease_expires and len(writes) == 1:
                now += 60

    local_input = SimpleNamespace(
        screen_size=lambda: (1920, 1080),
        capture=lambda: pytest.fail("Tree-only typing must not capture the screen"),
        type_text=type_chunks,
    )
    allowed_app_ids = frozenset({PRIMARY_SCREEN_APP_ID})
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=LocalDesktopProvider(allowed_app_ids=allowed_app_ids, local_input=local_input),
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=allowed_app_ids,
        ),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now,
    )
    try:
        bridge.grant_local_control(60)
        target: dict[str, object] = {"app": PRIMARY_SCREEN_APP_ID, "observation": "tree"}
        read = _command("get_app_state", request_id="portable-read", sequence=1, parameters=target)
        await _handle(bridge, _event(read))
        prefix, suffix = "A" * 32, "suffix"
        target.update(state_id=_response(transport).result["state"]["state_id"], text=prefix + suffix)
        await _handle(bridge, _event(_command("type_text", request_id="portable-type", sequence=2, parameters=target)))

        response = _response(transport)
        if lease_expires:
            assert writes == [prefix]
            _assert_typing_blocked(response, "Local desktop control lease has expired.", input_posted=True)
        else:
            assert writes == [prefix, suffix]
            assert response.ok
            assert response.result["action_completed"] is True
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["type_text", "batch"])
@pytest.mark.parametrize(
    ("backend", "stop"),
    [
        ("ax", "lock"),
        ("screenshot_only", "lock"),
        ("ax", "lock_during_focus"),
        ("ax", "revoke"),
        ("screenshot_only", "revoke"),
    ],
)
async def test_primary_screen_typing_stops_when_live_policy_changes(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    backend: str,
    stop: str,
) -> None:
    """Stop after the first chunk even if Primary Screen remains saved or the lock arrives during AX focus validation."""
    transport = _stub_bridge_transport(monkeypatch)
    allowed_app_ids = frozenset({PRIMARY_SCREEN_APP_ID})
    bridge, _ = _make_macos_chunked_input_bridge(monkeypatch, allowed_app_ids=allowed_app_ids)
    assert isinstance(bridge.provider, LocalDesktopProvider)
    posted: list[dict[str, object]] = []
    locked = False

    def post(_tap: object, event: dict[str, object]) -> None:
        nonlocal locked
        posted.append(event)
        if len(posted) == 2:
            if stop == "lock":
                locked = True
            elif stop == "revoke":
                bridge.revoke_local_control()

    if backend == "ax":
        ax_backend, services, _ = _fake_mac_backend()
        ax_backend._allowed_app_ids = allowed_app_ids
        bridge.provider._accessibility = ax_backend
        if stop == "lock_during_focus":

            def lock_on_focus() -> None:
                nonlocal locked
                locked = bool(posted)

            _watch_system_wide_focus(monkeypatch, services, lock_on_focus)
    else:
        bridge.provider._accessibility = _ScreenshotOnlyAccessibilityBackend(allowed_app_ids, lambda: (1920, 1080))

    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: locked)
    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(
            CGEventCreateKeyboardEvent=lambda _src, _code, down: {"down": down},
            CGEventSetIntegerValueField=lambda *_args: None,
            CGEventKeyboardSetUnicodeString=lambda event, _length, text: event.update(text=text),
            CGEventPost=post,
            kCGHIDEventTap=0,
        ),
    )

    try:
        target: dict[str, object] = {"app": PRIMARY_SCREEN_APP_ID, "observation": "tree"}
        await _handle(bridge, _event(_command("get_app_state", request_id="lock-read", sequence=1, parameters=target)))
        target["state_id"] = _response(transport).result["state"]["state_id"]
        prefix = "A" * 16
        text = prefix + "B" * 16
        if action == "batch":
            target["steps"] = [{"action": "type_text", "text": text}, {"action": "type_text", "text": "later"}]
        else:
            target["text"] = text
        await _handle(bridge, _event(_command(action, request_id="lock-type", sequence=2, parameters=target)))

        response = _response(transport)
        assert [(event["down"], event["text"]) for event in posted] == [(True, prefix), (False, prefix)]
        expected = "this bridge is observe-only" if stop == "revoke" else SCREEN_LOCKED_ERROR
        _assert_typing_blocked(response, expected, input_posted=True)
        if action == "batch":
            assert response.result["completed_steps"] == 0
            assert response.result["failed_step"] == {"index": 0, "action": "type_text"}
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["lock", "revoke", "narrow_scope", "stop_access"])
@pytest.mark.parametrize("chunks_before_stop", [0, 1])
@pytest.mark.parametrize("stop_during_guard", [False, True], ids=["before-guard", "during-guard"])
async def test_window_typing_stops_at_live_policy_boundary(
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
    chunks_before_stop: int,
    stop_during_guard: bool,
) -> None:
    """Recheck lock, grant and target scope at delivery even when they change during AX revalidation."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, _ = _make_macos_chunked_input_bridge(monkeypatch)
    assert isinstance(bridge.provider, LocalDesktopProvider)
    backend, services, workspace = _fake_mac_backend()
    bridge.provider._accessibility = backend
    app_id = APP_ID
    if stop == "narrow_scope":
        app_id = workspace.applications[0].bundle_id = "com.example.UnsavedEditor"
    posted: list[dict[str, object]] = []
    events_created = 0
    locked = threading.Event()
    stopped = False

    end_access = {
        "lock": locked.set,
        "revoke": bridge.revoke_local_control,
        "stop_access": bridge.fence,
        "narrow_scope": lambda: bridge.grant_local_control(60),
    }[stop]

    def stop_before_delivery() -> None:
        nonlocal stopped
        if stopped or events_created <= 2 * chunks_before_stop:
            return
        stopped = True
        end_access()

    def create_key_event(_source: object, _code: int, down: bool) -> dict[str, object]:
        nonlocal events_created
        events_created += 1
        if not stop_during_guard:
            stop_before_delivery()
        return {"down": down}

    if stop_during_guard:
        services.collection_hook = lambda _count: stop_before_delivery()
    activate = Mock(return_value=True)
    monkeypatch.setattr(macos_skylight, "activate_without_raise", activate)
    if stop == "stop_access" and not stop_during_guard:
        copy_attribute = services.AXUIElementCopyAttributeValue

        def check_ax_read(reference: object, attribute: str, unused: object) -> tuple[int, object | None]:
            assert not stopped, "Started a new AX read after Stop Access"
            return copy_attribute(reference, attribute, unused)

        monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", check_ax_read)
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", locked.is_set)
    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(
            CGEventCreateKeyboardEvent=create_key_event,
            CGEventSetFlags=lambda *_args: None,
            CGEventSetIntegerValueField=lambda *_args: None,
            CGEventKeyboardSetUnicodeString=lambda event, _length, text: event.update(text=text),
            CGEventPostToPid=lambda _pid, event: posted.append(event),
        ),
    )

    try:
        target: dict[str, object] = {"app": app_id, "observation": "tree"}
        await _handle(bridge, _event(_command("get_app_state", request_id="app-read", sequence=1, parameters=target)))
        prefix = "A" * 16
        target.update(state_id=_response(transport).result["state"]["state_id"], text=prefix + "B" * 16)
        await _handle(bridge, _event(_command("type_text", request_id="app-type", sequence=2, parameters=target)))

        response = _response(transport)
        expected = {
            "lock": SCREEN_LOCKED_ERROR,
            "revoke": "Desktop control is disabled; this bridge is observe-only.",
            "narrow_scope": "Desktop command must target an application in the local allowlist.",
            "stop_access": "Desktop access stopped before a new observation could be taken.",
        }[stop]
        assert [(event["down"], event["text"]) for event in posted] == [
            (True, prefix),
            (False, prefix),
        ] * chunks_before_stop
        # The AX guard runs after PID activation, even for the first chunk. Event
        # construction happens earlier and can still be refused without any effect.
        assert activate.call_count == int(stop_during_guard or bool(chunks_before_stop))
        _assert_typing_blocked(response, expected, input_posted=activate.called)
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_window_typing_policy_boundary_survives_monotonic_jump(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stall after the bridge sets its deadline must not make the fake AX observation unstable."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, _ = _make_macos_chunked_input_bridge(monkeypatch)
    assert isinstance(bridge.provider, LocalDesktopProvider)
    backend, services, _ = _fake_mac_backend()
    bridge.provider._accessibility = backend

    # By the first AX walk, the bridge has already computed the read's deadline.
    real_monotonic = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + (10.0 if services.collection_count else 0.0))

    def revoke_before_chunk(*_args: object, before_chunk: Callable[[], None], **_kwargs: object) -> None:
        bridge.revoke_local_control()
        before_chunk()
        pytest.fail("Typing guard allowed delivery after revocation")

    monkeypatch.setattr("mindroom.desktop.macos_input.type_text_background", revoke_before_chunk)
    try:
        target: dict[str, object] = {"app": APP_ID, "observation": "tree"}
        await _handle(bridge, _event(_command("get_app_state", request_id="stall-read", sequence=1, parameters=target)))
        read = _response(transport)
        assert read.ok
        state = read.result["state"]
        assert state["stability"] == "stable"

        target.update(state_id=state["state_id"], text="draft")
        await _handle(bridge, _event(_command("type_text", request_id="stall-type", sequence=2, parameters=target)))
        _assert_typing_blocked(
            _response(transport),
            "Desktop control is disabled; this bridge is observe-only.",
            input_posted=False,
        )
    finally:
        bridge.close()


def _assert_element_typing_scope_refusal(
    response: DesktopResponse,
    error: AccessibilityError,
    *,
    ending: str,
    input_posted: bool,
) -> None:
    assert type(error) is (AccessibilityActionOutcomeUnknownError if input_posted else AccessibilityError)
    assert error.refusal is not None
    if ending == "stop_access":
        assert error.refusal.reason == "desktop_stopped"
        expected = "Desktop access stopped before a new observation could be taken."
    elif ending == "hud_stop":
        assert error.refusal.reason == "computer_control_ended"
        expected = "Whole-computer control is no longer active. Ask the user to resume control."
    else:
        assert error.refusal.reason == "allowlist"
        expected = "Desktop command must target an application in the local allowlist."
    assert "state" not in response.result
    # A native AX focus change already ran even when the first text chunk was blocked.
    _assert_typing_blocked(response, expected, input_posted=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["type_text", "batch"])
@pytest.mark.parametrize("ending", ["hud_stop", "scoped_revoke", "narrow_scope", "stop_access"])
@pytest.mark.parametrize("chunks_before_revoke", [0, 1])
async def test_element_typing_preserves_policy_refusal_when_live_grant_ends(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    ending: str,
    chunks_before_revoke: int,
) -> None:
    """Distinguish shutdown, HUD Stop, and narrower scope before and after text delivery."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, _ = _make_macos_chunked_input_bridge(monkeypatch)
    assert isinstance(bridge.provider, LocalDesktopProvider)
    backend, services, workspace = _fake_mac_backend()
    bridge.provider._accessibility = backend
    app_id = workspace.applications[0].bundle_id = APP_ID if ending == "stop_access" else "com.example.UnsavedEditor"
    services.attributes["button"].update(role="AXTextField", settable=True)
    chunks = ["A" * 16, "B" * 16]
    posted: list[str] = []
    delivery_errors: list[AccessibilityError] = []
    end_access = {
        "stop_access": bridge.fence,
        "hud_stop": bridge.revoke_local_control,
        "scoped_revoke": lambda: bridge.revoke_local_control(controller_key=controller_journal_key(_CONTROLLER)),
        "narrow_scope": lambda: bridge.grant_local_control(60),
    }[ending]

    def type_chunks(
        _pid: int,
        _window_id: int | None,
        text: str,
        *,
        before_chunk: Callable[[], None],
        before_focus: Callable[[], None],
        on_focus: Callable[[], None],
    ) -> None:
        before_focus()
        on_focus()
        assert text == "".join(chunks)
        for chunk in chunks:
            if len(posted) == chunks_before_revoke:
                end_access()
            try:
                before_chunk()
            except AccessibilityError as exc:
                delivery_errors.append(exc)
                raise
            posted.append(chunk)

    monkeypatch.setattr("mindroom.desktop.macos_input.type_text_background", type_chunks)
    try:
        target: dict[str, object] = {"app": app_id, "observation": "tree"}
        await _handle(bridge, _event(_command("get_app_state", request_id="app-read", sequence=1, parameters=target)))
        state = _response(transport).result["state"]
        field_ref = next(el["ref"] for el in state["elements"] if el["name"] == "Save")
        target["state_id"] = state["state_id"]
        typing = {"element_ref": field_ref, "text": "".join(chunks)}
        if action == "batch":
            target["steps"] = [{"action": "type_text", **typing}, {"action": "type_text", "text": "later"}]
        else:
            target.update(typing)
        await _handle(bridge, _event(_command(action, request_id="app-type", sequence=2, parameters=target)))

        assert posted == chunks[:chunks_before_revoke]
        assert services.focused_element == "button"
        (error,) = delivery_errors
        response = _response(transport)
        _assert_element_typing_scope_refusal(
            response,
            error,
            ending=ending,
            input_posted=bool(chunks_before_revoke),
        )
        if action == "batch" and chunks_before_revoke:
            assert response.result["completed_steps"] == 0
            assert response.result["failed_step"] == {"index": 0, "action": "type_text"}
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_bridge_escape_aborts_in_flight_multichunk_type_text_before_next_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physical Esc after chunk 1 of multi-chunk type_text stops remaining chunks on both background and Unicode paths."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, captured_callback = _make_macos_chunked_input_bridge(monkeypatch)
    pid_posted: list[dict[str, object]] = []
    hid_posted: list[dict[str, object]] = []

    def _fire_escape() -> None:
        cb = captured_callback[0]
        assert callable(cb)
        cb()

    def _post_to_pid(_pid: int, event: dict[str, object]) -> None:
        pid_posted.append(event)
        # Fire physical Esc right after chunk 1's key-up completes.
        if event.get("down") is False and len(pid_posted) == 2:
            _fire_escape()

    def _post_hid(_tap: object, event: dict[str, object]) -> None:
        hid_posted.append(event)
        if event.get("down") is False and len(hid_posted) == 2:
            _fire_escape()

    quartz = SimpleNamespace(
        CGEventCreateKeyboardEvent=lambda _src, code, down: {"code": code, "down": down},
        CGEventSetFlags=lambda _event, _flags: None,
        CGEventSetIntegerValueField=lambda *_args: None,
        CGEventKeyboardSetUnicodeString=lambda event, _length, text: event.update(text=text),
        CGEventPostToPid=_post_to_pid,
        CGEventPost=_post_hid,
        kCGHIDEventTap=0,
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    # 1. Background PID-routed multi-chunk type_text (16-char chunks; 48 chars = 3 chunks).
    await _handle(
        bridge,
        _event(
            _command("get_app_state", request_id="t1", sequence=1, parameters={"app": APP_ID, "observation": "tree"}),
        ),
    )
    app_state_id = _response(transport).result["state"]["state_id"]

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "type_text",
                request_id="t2",
                sequence=2,
                parameters={"app": APP_ID, "state_id": app_state_id, "text": "A" * 16 + "B" * 16 + "C" * 16},
            ),
        ),
    )
    resp = _response(transport)
    assert [ev["text"] for ev in pid_posted] == ["A" * 16, "A" * 16]
    assert resp.ok is False
    assert resp.error == USER_INTERRUPTED_ERROR
    assert resp.result["interrupted_by_user"] is True
    assert resp.result["requires_requery"] is True
    assert resp.result["action_outcome"] == "unknown"
    assert bridge._user_interrupted is True

    # 2. Re-observe primary-screen, clear user_interrupted, then interrupt the HID route after 16 UTF-16 units.
    first_chunk = "X" * 14 + "🙂"
    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "get_app_state",
                request_id="t3",
                sequence=3,
                parameters={"app": PRIMARY_SCREEN_APP_ID, "observation": "tree"},
            ),
        ),
    )
    ps_state_id = _response(transport).result["state"]["state_id"]
    assert bridge._user_interrupted is False

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "type_text",
                request_id="t4",
                sequence=4,
                parameters={
                    "app": PRIMARY_SCREEN_APP_ID,
                    "state_id": ps_state_id,
                    "text": first_chunk + "Y" * 16 + "Z" * 16,
                },
            ),
        ),
    )
    ps_resp = _response(transport)
    assert [ev["text"] for ev in hid_posted] == [first_chunk, first_chunk]
    assert ps_resp.ok is False
    assert ps_resp.error == USER_INTERRUPTED_ERROR
    assert ps_resp.result["interrupted_by_user"] is True
    assert ps_resp.result["requires_requery"] is True
    assert ps_resp.result["action_outcome"] == "unknown"

    bridge.close()


@pytest.mark.asyncio
async def test_bridge_escape_aborts_in_flight_batch_multichunk_type_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physical Esc after chunk 1 of a batch type_text stops remaining chunks and subsequent batch steps."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, captured_callback = _make_macos_chunked_input_bridge(monkeypatch)
    pid_posted: list[dict[str, object]] = []

    def _post_to_pid(_pid: int, event: dict[str, object]) -> None:
        pid_posted.append(event)
        if event.get("down") is False and len(pid_posted) == 2:
            cb = captured_callback[0]
            assert callable(cb)
            cb()

    quartz = SimpleNamespace(
        CGEventCreateKeyboardEvent=lambda _src, code, down: {"code": code, "down": down},
        CGEventSetFlags=lambda _event, _flags: None,
        CGEventSetIntegerValueField=lambda *_args: None,
        CGEventKeyboardSetUnicodeString=lambda event, _length, text: event.update(text=text),
        CGEventPostToPid=_post_to_pid,
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    await _handle(
        bridge,
        _event(
            _command("get_app_state", request_id="b1", sequence=1, parameters={"app": APP_ID, "observation": "tree"}),
        ),
    )
    batch_state_id = _response(transport).result["state"]["state_id"]

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "batch",
                request_id="b2",
                sequence=2,
                parameters={
                    "app": APP_ID,
                    "state_id": batch_state_id,
                    "steps": [
                        {"action": "type_text", "text": "M" * 16 + "N" * 16},
                        {"action": "type_text", "text": "P" * 16},
                    ],
                },
            ),
        ),
    )
    batch_resp = _response(transport)
    assert [ev["text"] for ev in pid_posted] == ["M" * 16, "M" * 16]
    assert batch_resp.ok is False
    assert batch_resp.error == USER_INTERRUPTED_ERROR
    assert batch_resp.result["interrupted_by_user"] is True
    assert batch_resp.result["requires_requery"] is True
    assert batch_resp.result["action_outcome"] == "unknown"
    assert batch_resp.result["completed_steps"] == 0
    assert batch_resp.result["total_steps"] == 2
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_escape_aborts_in_flight_drag_and_releases_mouse_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physical Esc mid-drag stops remaining drag steps immediately, releases MouseUp cleanly, and reports unknown outcome."""
    transport = _stub_bridge_transport(monkeypatch)
    bridge, captured_callback = _make_macos_chunked_input_bridge(monkeypatch)
    pid_mouse_kinds: list[int] = []
    hid_mouse_kinds: list[int] = []

    def _fire_escape() -> None:
        cb = captured_callback[0]
        assert callable(cb)
        cb()

    def _post_to_pid(_pid: int, event: dict[str, object]) -> None:
        kind = int(event["kind"])  # type: ignore[arg-type]
        pid_mouse_kinds.append(kind)
        if kind == 6 and pid_mouse_kinds.count(6) == 1:  # First kCGEventLeftMouseDragged
            _fire_escape()

    def _post_hid(_tap: object, event: dict[str, object]) -> None:
        kind = int(event["kind"])  # type: ignore[arg-type]
        hid_mouse_kinds.append(kind)
        if kind == 6 and hid_mouse_kinds.count(6) == 1:  # First kCGEventLeftMouseDragged
            _fire_escape()

    quartz = SimpleNamespace(
        kCGEventLeftMouseDown=1,
        kCGEventLeftMouseUp=2,
        kCGEventRightMouseDown=3,
        kCGEventOtherMouseDown=25,
        kCGEventMouseMoved=5,
        kCGEventLeftMouseDragged=6,
        kCGMouseButtonLeft=0,
        kCGMouseEventClickState=1,
        kCGHIDEventTap=0,
        CGEventCreateMouseEvent=lambda _src, kind, point, button: {"kind": kind, "point": point, "button": button},
        CGEventSetIntegerValueField=lambda *_args: None,
        CGEventSetFlags=lambda *_args: None,
        CGEventPostToPid=_post_to_pid,
        CGEventPost=_post_hid,
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    # 1. Background PID-routed drag aborts after step 1 (out of 20) and releases MouseUp.
    await _handle(
        bridge,
        _event(
            _command("get_app_state", request_id="d1", sequence=1, parameters={"app": APP_ID, "observation": "tree"}),
        ),
    )
    app_state_id = _response(transport).result["state"]["state_id"]

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "drag",
                request_id="d2",
                sequence=2,
                parameters={
                    "app": APP_ID,
                    "state_id": app_state_id,
                    "start_x": 100,
                    "start_y": 100,
                    "end_x": 900,
                    "end_y": 900,
                    "duration_ms": 200,
                },
            ),
        ),
    )
    drag_resp = _response(transport)
    assert pid_mouse_kinds.count(6) == 1  # Only 1 of 20 drag steps sent.
    assert pid_mouse_kinds[-1] == 2  # LeftMouseUp released cleanly in finally.
    assert drag_resp.ok is False
    assert drag_resp.error == USER_INTERRUPTED_ERROR
    assert drag_resp.result["interrupted_by_user"] is True
    assert drag_resp.result["requires_requery"] is True
    assert drag_resp.result["action_outcome"] == "unknown"

    # 2. Primary-screen global HID drag also aborts after step 1 and releases MouseUp.
    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "get_app_state",
                request_id="d3",
                sequence=3,
                parameters={"app": PRIMARY_SCREEN_APP_ID, "observation": "tree"},
            ),
        ),
    )
    ps_state_id = _response(transport).result["state"]["state_id"]

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "drag",
                request_id="d4",
                sequence=4,
                parameters={
                    "app": PRIMARY_SCREEN_APP_ID,
                    "state_id": ps_state_id,
                    "start_x": 100,
                    "start_y": 100,
                    "end_x": 900,
                    "end_y": 900,
                    "duration_ms": 200,
                },
            ),
        ),
    )
    ps_drag_resp = _response(transport)
    assert hid_mouse_kinds.count(6) == 1
    assert hid_mouse_kinds[-1] == 2
    assert ps_drag_resp.ok is False
    assert ps_drag_resp.error == USER_INTERRUPTED_ERROR
    assert ps_drag_resp.result["interrupted_by_user"] is True
    assert ps_drag_resp.result["requires_requery"] is True
    assert ps_drag_resp.result["action_outcome"] == "unknown"
    bridge.close()


# ---------------------------------------------------------------------------
# 6. Per-app first-access hints (deduplicated once per app per session)
# ---------------------------------------------------------------------------


def test_per_app_guidance_hint_returns_concise_hints_for_supported_apps() -> None:
    """Built-in hints cover Slack, Notion, Numbers, and Finder and return None for other apps."""
    slack = per_app_guidance_hint("com.tinyspeck.slackmacgap")
    notion = per_app_guidance_hint("notion.id")
    numbers = per_app_guidance_hint("com.apple.iWork.Numbers")
    finder = per_app_guidance_hint("com.apple.finder")

    assert slack is not None
    assert "\\n" in slack
    assert "\n" not in slack
    assert notion is not None
    assert "\n" not in notion
    assert numbers is not None
    assert "\n" not in numbers
    assert finder is not None
    assert "\n" not in finder
    assert per_app_guidance_hint("com.apple.TextEdit") is None


def test_per_app_guidance_hint_covers_expanded_macos_app_families() -> None:
    """Expanded per-app hints cover common macOS app families with concise single-line shared guidance."""
    shared_families: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
        "messaging": (
            ("com.apple.MobileSMS", "com.hnc.Discord", "ru.keepcoder.Telegram", "net.whatsapp.WhatsApp"),
            ("Return/Enter", "confirm"),
        ),
        "mail": (
            ("com.apple.mail", "com.microsoft.Outlook"),
            ("confirm with the user before sending",),
        ),
        "terminal": (
            ("com.apple.Terminal", "com.googlecode.iterm2", "com.mitchellh.ghostty", "dev.warp.Warp-Stable"),
            ("shell tool", "destructive"),
        ),
        "editor": (
            ("com.microsoft.VSCode", "com.todesktop.230313mzl4w4u92"),
            ("file/shell", "menu"),
        ),
        "document_deck": (
            ("com.apple.iWork.Pages", "com.apple.iWork.Keynote"),
            ("canvas", "screenshot"),
        ),
        "browser": (
            ("com.apple.Safari", "org.mozilla.firefox"),
            ("non-Chromium", "desktop browser target", "Cmd+L"),
        ),
        "workspace": (
            ("md.obsidian", "com.linear"),
            ("AX", "Cmd+K"),
        ),
    }
    for app_ids, expected_terms in shared_families.values():
        hints = [per_app_guidance_hint(app_id) for app_id in app_ids]
        assert all(hint is not None and "\n" not in hint for hint in hints)
        assert len(set(hints)) == 1
        shared_hint = hints[0]
        assert shared_hint is not None
        for term in expected_terms:
            assert term in shared_hint
        for chord in re.findall(r"\bCmd(?:\+\w+)+", shared_hint):
            normalize_key_chord(chord.split("+"))

    individual_apps = {
        "com.microsoft.Excel": ("cell", "Return or Tab"),
        "com.apple.Notes": ("note body", "Return"),
        "com.apple.iCal": ("date", "confirm"),
        "com.apple.Preview": ("file tools", "screenshot"),
        "com.figma.Desktop": ("screenshot", "AX"),
        "com.apple.systempreferences": ("search", "confirm"),
    }
    for app_id, expected_terms in individual_apps.items():
        hint = per_app_guidance_hint(app_id)
        assert hint is not None
        assert "\n" not in hint
        for term in expected_terms:
            assert term in hint

    assert per_app_guidance_hint("com.apple.TextEdit") is None


@pytest.mark.asyncio
async def test_bridge_injects_per_app_hint_once_on_first_get_app_state_per_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-app hints appear on first get_app_state for each hinted app per session, not on repeat reads or screenshot."""
    transport = _stub_bridge_transport(monkeypatch)
    slack_id = "com.tinyspeck.slackmacgap"
    finder_id = "com.apple.finder"
    provider = FakeProvider()
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({slack_id, finder_id, APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
    )

    # screenshot does NOT consume or inject the first-access get_app_state hint.
    await _handle(
        bridge,
        _event(_command("screenshot", request_id="s0", sequence=1, parameters={"app": slack_id})),
    )
    assert "app_hint" not in _response(transport).result

    # First get_app_state for Slack injects Slack hint.
    transport.reset_mock()
    await _handle(
        bridge,
        _event(_command("get_app_state", request_id="s1", sequence=2, parameters={"app": slack_id})),
    )
    first_slack = _response(transport).result
    assert first_slack["app_hint"] == per_app_guidance_hint(slack_id)

    # Second get_app_state for Slack in the same session omits app_hint.
    transport.reset_mock()
    await _handle(
        bridge,
        _event(_command("get_app_state", request_id="s2", sequence=3, parameters={"app": slack_id})),
    )
    assert "app_hint" not in _response(transport).result

    # First get_app_state for Finder in the same session injects Finder hint.
    transport.reset_mock()
    await _handle(
        bridge,
        _event(_command("get_app_state", request_id="s3", sequence=4, parameters={"app": finder_id})),
    )
    assert _response(transport).result["app_hint"] == per_app_guidance_hint(finder_id)

    # Non-hinted app omits app_hint.
    transport.reset_mock()
    await _handle(
        bridge,
        _event(_command("get_app_state", request_id="s4", sequence=5, parameters={"app": APP_ID})),
    )
    assert "app_hint" not in _response(transport).result

    # A new command session receives Slack's first-access hint once again.
    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "get_app_state",
                request_id="s5",
                sequence=1,
                session_id="session-2",
                parameters={"app": slack_id},
            ),
        ),
    )
    assert _response(transport).result["app_hint"] == per_app_guidance_hint(slack_id)
    bridge.close()


# ---------------------------------------------------------------------------
# 7. Integration with AX v2 actions (placeholder redaction, paste, select_text,
#    batch wait_for, fast primary-screen capture, and bridge teardown)
# ---------------------------------------------------------------------------


def test_redact_accessibility_state_redacts_element_placeholder() -> None:
    """Secrets in AccessibilityElement.placeholder are scrubbed while benign placeholders remain untouched."""
    from mindroom.desktop.observations import redact_accessibility_state  # noqa: PLC0415

    secret_el = AccessibilityElement(
        index=0,
        depth=0,
        parent_index=None,
        role="AXTextField",
        subrole=None,
        name="API Key",
        value=None,
        enabled=True,
        settable=True,
        bounds=WINDOW,
        actions=(),
        placeholder="Example: sk-proj-abc1234567890def",
    )
    benign_el = AccessibilityElement(
        index=1,
        depth=0,
        parent_index=None,
        role="AXTextField",
        subrole=None,
        name="Search",
        value=None,
        enabled=True,
        settable=True,
        bounds=WINDOW,
        actions=(),
        placeholder="Type to search...",
    )
    state = AccessibilityState("st-ph", APP_ID, "Editor", WINDOW, (secret_el, benign_el), False)
    redacted = redact_accessibility_state(state)
    assert redacted.elements[0].placeholder == "Example: [REDACTED_API_KEY]"
    assert redacted.elements[1].placeholder == "Type to search..."


def test_bridge_close_releases_safety_guards_and_resets_provider_even_on_errors() -> None:
    """DesktopBridge.close() tears down Esc monitor, display-sleep assertion, provider.close(), and journal."""
    events: list[str] = []

    class _FailingStopMonitor(EscapeInterruptMonitor):
        def stop(self, *, wait: bool = False) -> None:
            events.append(f"esc_stop:{wait}")
            msg = "tap cleanup failed"
            raise RuntimeError(msg)

    class _ClosingProvider(FakeProvider):
        def close(self) -> None:
            events.append("provider_close")
            msg = "ax reset failed"
            raise RuntimeError(msg)

    sleep_assertion = DisplaySleepAssertion(
        create_assertion=lambda _reason: 77,
        release_assertion=lambda aid: events.append(f"sleep_release:{aid}"),
    )
    sleep_assertion.acquire()
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=_ClosingProvider(),
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
        display_sleep_assertion=sleep_assertion,
        escape_monitor_factory=lambda cb: _FailingStopMonitor(cb),
    )
    original_close_journal = bridge._journal.close

    def _track_journal_close() -> None:
        events.append("journal_close")
        original_close_journal()

    bridge._journal.close = _track_journal_close  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="ax reset failed"):
        bridge.close()
    assert events == ["esc_stop:True", "sleep_release:77", "provider_close", "journal_close"]


@pytest.mark.asyncio
async def test_bridge_guards_select_text_and_paste_for_screen_lock_sleep_assertion_and_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """select_text and paste go through screen-lock, protected-app, sleep-assertion, and Esc guards."""
    transport = _stub_bridge_transport(monkeypatch)
    assertion_events: list[str] = []
    sleep_assertion = DisplaySleepAssertion(
        create_assertion=lambda _reason: (assertion_events.append("acquire"), 42)[1],
        release_assertion=lambda aid: assertion_events.append(f"release:{aid}"),
    )
    provider = FakeProvider()
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
            allow_control=True,
            control_lease_expires_at_ms=round((NOW_SECONDS + 300) * 1000),
        ),
        clock=lambda: NOW_SECONDS,
        display_sleep_assertion=sleep_assertion,
        escape_monitor_factory=lambda _: SimpleNamespace(start=lambda: True, stop=lambda **_: None),
    )
    try:
        # Prime an observed state first.
        await _handle(
            bridge,
            _event(_command("get_app_state", request_id="obs-1", sequence=1, parameters={"app": APP_ID})),
        )
        state_id = _response(transport).result["state"]["state_id"]
        provider.calls.clear()

        # Screen locked blocks both select_text and paste before provider is called.
        monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: True)
        for idx, (action, extra) in enumerate(
            (
                ("select_text", {"element_index": 0, "text": "hello"}),
                ("paste", {"text": "hello", "format": "text"}),
            ),
            start=2,
        ):
            transport.reset_mock()
            await _handle(
                bridge,
                _event(
                    _command(
                        action,
                        request_id=f"locked-{idx}",
                        sequence=idx,
                        parameters={"app": APP_ID, "state_id": state_id, **extra},
                    ),
                ),
            )
            resp = _response(transport)
            assert resp.ok is False
            assert resp.error == SCREEN_LOCKED_ERROR
        assert provider.calls == []

        # Unlocked: select_text and paste each acquire and release DisplaySleepAssertion.
        monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
        for idx, (action, extra) in enumerate(
            (
                ("select_text", {"element_index": 0, "text": "hello", "observation": "none"}),
                ("paste", {"text": "hello", "format": "text", "observation": "none"}),
            ),
            start=4,
        ):
            transport.reset_mock()
            await _handle(
                bridge,
                _event(
                    _command(
                        action,
                        request_id=f"ok-{idx}",
                        sequence=idx,
                        parameters={"app": APP_ID, "state_id": state_id, **extra},
                    ),
                ),
            )
            assert _response(transport).ok is True
        assert assertion_events == ["acquire", "release:42", "acquire", "release:42"]
        assert [name for name, _ in provider.calls] == ["select_text", "paste"]

        # Protected security app is rejected for select_text and paste.
        transport.reset_mock()
        await _handle(
            bridge,
            _event(
                _command(
                    "paste",
                    request_id="sec-6",
                    sequence=6,
                    parameters={"app": "com.apple.Passwords", "state_id": state_id, "text": "x"},
                ),
            ),
        )
        assert _response(transport).ok is False
        assert "protected macOS security app" in (_response(transport).error or "")

        # A controller's interruption persists after the native input scope has exited.
        with bridge._active_control_scope(bridge._primary_controller_key()):
            bridge._on_physical_escape()
        transport.reset_mock()
        await _handle(
            bridge,
            _event(
                _command(
                    "select_text",
                    request_id="esc-7",
                    sequence=7,
                    parameters={"app": APP_ID, "state_id": state_id, "element_index": 0, "text": "hello"},
                ),
            ),
        )
        esc_resp = _response(transport)
        assert esc_resp.ok is False
        assert esc_resp.error == USER_INTERRUPTED_ERROR
        assert esc_resp.result["interrupted_by_user"] is True
    finally:
        bridge.close()


class _TestPasteboardItem:
    def __init__(self, data: dict[str, bytes] | None = None) -> None:
        self._data: dict[str, bytes] = dict(data or {})

    @classmethod
    def alloc(cls) -> _TestPasteboardItem:
        return cls()

    def init(self) -> _TestPasteboardItem:
        return self

    def types(self) -> list[str]:
        return list(self._data)

    def dataForType_(self, pb_type: str) -> bytes | None:  # noqa: N802
        return self._data.get(pb_type)

    def setString_forType_(self, text: str, pb_type: str) -> None:  # noqa: N802
        self._data[pb_type] = text.encode("utf-8")

    def setData_forType_(self, raw: bytes, pb_type: str) -> None:  # noqa: N802
        self._data[pb_type] = bytes(raw)


class _TestPasteboard:
    def __init__(self, items: list[_TestPasteboardItem]) -> None:
        self.items = list(items)
        self._count = 1

    def types(self) -> list[str]:
        return [t for item in self.items for t in item.types()]

    def pasteboardItems(self) -> list[_TestPasteboardItem]:  # noqa: N802
        return list(self.items)

    def changeCount(self) -> int:  # noqa: N802
        return self._count

    def clearContents(self) -> None:  # noqa: N802
        self.items.clear()
        self._count += 1

    def writeObjects_(self, items: list[_TestPasteboardItem]) -> bool:  # noqa: N802
        self.items = list(items)
        self._count += 1
        return True


@pytest.mark.parametrize("block", ["secure-input", "held-shift", "late-shift"])
def test_primary_paste_preflights_keyboard_safety_without_touching_clipboard(
    monkeypatch: pytest.MonkeyPatch,
    block: str,
) -> None:
    """An existing conflict leaves private clipboard items untouched; a late conflict still prevents delivery."""
    monkeypatch.setattr(sys, "platform", "darwin")
    original = {"public.utf8-plain-text": b"original-clipboard"}
    if block != "late-shift":
        marker = "ConcealedType" if block == "secure-input" else "TransientType"
        original[f"org.nspasteboard.{marker}"] = b""
    item = _TestPasteboardItem(original)
    pb = _TestPasteboard([item])
    initial_count = pb.changeCount()
    clipboard_accessed = False

    def clipboard() -> _TestPasteboard:
        nonlocal clipboard_accessed
        clipboard_accessed = True
        return pb

    monkeypatch.setitem(
        sys.modules,
        "AppKit",
        SimpleNamespace(
            NSPasteboard=SimpleNamespace(generalPasteboard=clipboard),
            NSPasteboardItem=_TestPasteboardItem,
            NSData=SimpleNamespace(dataWithBytes_length_=lambda raw, _n: bytes(raw)),
        ),
    )
    monkeypatch.setattr(
        macos_secure_input,
        "secure_input_state",
        lambda: SecureInputState(enabled=block == "secure-input"),
    )

    shift_held = block == "held-shift"
    monkeypatch.setattr(
        "mindroom.desktop.provider.detect_physical_input_conflict",
        lambda **_kwargs: PhysicalInputConflict(modifiers=("shift",)) if shift_held else None,
    )

    def keypress(_keys: tuple[str, ...], *, before_deliver: Callable[[], None]) -> None:
        nonlocal shift_held
        shift_held = block == "late-shift"  # Shift is pressed while Quartz prepares the events.
        before_deliver()
        pytest.fail("Unexpected paste keystroke")

    monkeypatch.setattr(macos_input, "keypress", keypress)
    provider = LocalDesktopProvider(
        allowed_app_ids=frozenset({PRIMARY_SCREEN_APP_ID}),
        accessibility_backend=SimpleNamespace(  # type: ignore[arg-type]
            prepare_keyboard=lambda _destination: KeyboardTarget(guard=lambda: None),
        ),
    )
    error, reason = (
        (DesktopGUIError, "Secure Event Input") if block == "secure-input" else (DesktopProviderError, "physical Shift")
    )
    with pytest.raises(error, match=reason):
        provider.paste(destination=InputDestination(PRIMARY_SCREEN_APP_ID, "s1"), text="payload")

    if block == "late-shift":
        assert clipboard_accessed
        assert pb.items[0]._data == original
    else:
        assert not clipboard_accessed
        assert pb.changeCount() == initial_count
        assert pb.items == [item]


def test_provider_paste_aborts_on_escape_and_restores_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """LocalDesktopProvider.paste aborts before Cmd+V when Esc fires and restores NSPasteboard immediately."""
    from mindroom.desktop.os_safety import UserInterruptedError  # noqa: PLC0415

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    pb = _TestPasteboard([_TestPasteboardItem({"public.utf8-plain-text": b"original-clipboard"})])
    fake_appkit = SimpleNamespace(
        NSPasteboard=SimpleNamespace(generalPasteboard=lambda: pb),
        NSPasteboardItem=_TestPasteboardItem,
        NSPasteboardTypeString="public.utf8-plain-text",
        NSPasteboardTypeHTML="public.html",
        NSData=SimpleNamespace(dataWithBytes_length_=lambda raw, _n: bytes(raw)),
    )
    monkeypatch.setitem(sys.modules, "AppKit", fake_appkit)
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_a, **_kw: 7)

    paste_sent = False

    def _fail_if_sent(*_a: object, **_kw: object) -> bool:
        nonlocal paste_sent
        paste_sent = True
        return True

    fake_ax = SimpleNamespace(
        prepare_keyboard=lambda _destination: KeyboardTarget(
            guard=lambda: None,
            process_id=42,
            window_id=7,
            window=WINDOW,
        ),
        perform_menu_shortcut=_fail_if_sent,
        paste_selected_text=lambda *_args, **_kwargs: False,
    )
    provider = LocalDesktopProvider(
        allowed_app_ids=frozenset({APP_ID}),
        accessibility_backend=fake_ax,  # type: ignore[arg-type]
    )

    # (a) Interrupted before clipboard write: clipboard is never touched.
    initial_count = pb.changeCount()
    with pytest.raises(UserInterruptedError) as pre_exc:
        provider.paste(
            destination=InputDestination(APP_ID, "s1"),
            text="payload",
            fmt="text",
            is_interrupted=lambda: True,
        )
    assert pre_exc.value.input_sent is False
    assert pb.changeCount() == initial_count
    assert paste_sent is False

    # (b) Interrupted after clipboard write, right before send_paste: Cmd+V never sent, clipboard restored.
    checks = 0

    def _interrupt_after_write() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    with pytest.raises(UserInterruptedError) as mid_exc:
        provider.paste(
            destination=InputDestination(APP_ID, "s1"),
            text="payload",
            fmt="text",
            is_interrupted=_interrupt_after_write,
        )
    assert mid_exc.value.input_sent is False
    assert paste_sent is False
    assert pb.items[0]._data == {"public.utf8-plain-text": b"original-clipboard"}


@pytest.mark.asyncio
async def test_bridge_batch_wait_for_aborts_immediately_on_escape_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pressing physical Esc during a batch wait_for step aborts cleanly with partial outcome."""
    transport = _stub_bridge_transport(monkeypatch)
    now = [100.0]
    polls = 0
    bridge_ref: list[DesktopBridge] = []

    class _BatchWaitProvider(FakeProvider):
        def get_app_state(self, app_id: str, **_kwargs: object) -> AccessibilityState:
            nonlocal polls
            polls += 1
            if polls == 2:
                # Simulate physical Esc arriving during wait_for polling.
                bridge_ref[0]._user_interrupted_event.set()
            el = AccessibilityElement(0, 0, None, "AXButton", None, "Loading", None, True, False, WINDOW, ("AXPress",))
            return AccessibilityState(f"st-{polls}", app_id, "Editor", WINDOW, (el,), False)

    provider = _BatchWaitProvider()

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
            allow_control=True,
            control_lease_expires_at_ms=round((NOW_SECONDS + 300) * 1000),
        ),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_sleep,
    )
    bridge_ref.append(bridge)
    try:
        await _handle(
            bridge,
            _event(_command("get_app_state", request_id="obs-1", sequence=1, parameters={"app": APP_ID})),
        )
        state_id = _response(transport).result["state"]["state_id"]

        transport.reset_mock()
        await _handle(
            bridge,
            _event(
                replace(
                    _command(
                        "batch",
                        request_id="batch-esc",
                        sequence=2,
                        parameters={
                            "app": APP_ID,
                            "state_id": state_id,
                            "observation": "none",
                            "steps": [
                                {"action": "click_element", "element_index": 0},
                                {"action": "wait_for", "text": "NeverAppears", "timeout_ms": 2_000},
                            ],
                        },
                    ),
                    expires_at_ms=round((NOW_SECONDS + 30) * 1000),
                ),
            ),
        )
        resp = _response(transport)
        assert resp.ok is False
        assert resp.error == USER_INTERRUPTED_ERROR
        assert resp.result["interrupted_by_user"] is True
        assert resp.result["requires_requery"] is True
        assert resp.result["action_outcome"] == "partial"
        assert resp.result["completed_steps"] == 1
        assert resp.result["total_steps"] == 2
        assert polls == 2
    finally:
        bridge.close()


def test_primary_screen_fast_capture_enforces_pre_and_post_protected_app_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary-screen ImageIO fast-path screenshots fail closed if a protected security app is visible before or after."""
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.macos_input.screen_size", lambda: (1440, 900))

    screen_state = AccessibilityState(
        "ps-1",
        PRIMARY_SCREEN_APP_ID,
        "Primary Screen",
        DesktopRect(0, 0, 1440, 900),
        (),
        False,
    )
    fake_ax = SimpleNamespace(
        prepare_capture=lambda _app, _sid: AccessibilityCapture(screen_state, None),
    )
    provider = LocalDesktopProvider(
        allowed_app_ids=frozenset({PRIMARY_SCREEN_APP_ID}),
        accessibility_backend=fake_ax,  # type: ignore[arg-type]
    )
    provider._display_geometry = lambda: (
        DisplayGeometry(display_id=1, bounds=DesktopRect(0, 0, 1440, 900), pixel_width=2880, pixel_height=1800),
    )

    fast_calls = 0

    def _fake_fast_capture(*_a: object, **_kw: object) -> tuple[macos_imageio.EncodedCapture, None]:
        nonlocal fast_calls
        fast_calls += 1
        return (
            macos_imageio.EncodedCapture(
                content=b"\xff\xd8\xff\xd9",
                source_width=2880,
                source_height=1800,
                image_width=1280,
                image_height=800,
            ),
            None,
        )

    monkeypatch.setattr("mindroom.desktop.provider._capture_macos_primary_screen_fast", _fake_fast_capture)

    # Pre-capture protected app visible -> fast capture never runs.
    monkeypatch.setattr(
        "mindroom.desktop.os_safety.find_visible_protected_security_app",
        lambda: "com.apple.SecurityAgent",
    )
    with pytest.raises(DesktopProviderError, match=r"com\.apple\.SecurityAgent"):
        provider.screenshot(app_id=PRIMARY_SCREEN_APP_ID, state_id="ps-1")
    assert fast_calls == 0

    # Protected app appears during capture (TOCTOU) -> fast capture runs once, result discarded with error.
    checks = iter((None, "com.apple.Passwords"))
    monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda: next(checks))
    with pytest.raises(DesktopProviderError, match=r"com\.apple\.Passwords"):
        provider.screenshot(app_id=PRIMARY_SCREEN_APP_ID, state_id="ps-1")
    assert fast_calls == 1


# ---------------------------------------------------------------------------
# 7. Targeted review fixes: select_text redaction guard, truncated PEM keys,
#    stop() drain ordering, locked-screen follow-up skip, per-controller Esc
# ---------------------------------------------------------------------------


def test_select_text_rejects_numeric_offsets_on_redacted_fields_and_allows_plain_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Numeric select_text(start, end) rejects fields with redacted secrets and succeeds on plain text."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)

    class _SelectTextMacServices(FakeMacServices):
        kAXSelectedTextRangeAttribute = "AXSelectedTextRange"  # noqa: N815
        kAXNumberOfCharactersAttribute = "AXNumberOfCharacters"  # noqa: N815
        kAXValueCFRangeType = 4  # noqa: N815

        def __init__(self) -> None:
            super().__init__()
            self.set_attribute_calls: list[tuple[object, str, object]] = []
            self.settable_attributes: dict[object, set[str]] = {}

        @staticmethod
        def CFRange(location: int, length: int) -> SimpleNamespace:  # noqa: N802
            return SimpleNamespace(location=location, length=length)

        @staticmethod
        def AXValueCreate(kind: int, value: object) -> SimpleNamespace:  # noqa: N802
            return SimpleNamespace(kind=kind, value=value)

        def AXUIElementIsAttributeSettable(  # noqa: N802
            self,
            reference: object,
            attribute: str,
            _unused: object,
        ) -> tuple[int, bool]:
            if reference in self.settable_attributes:
                return 0, attribute in self.settable_attributes[reference]
            return super().AXUIElementIsAttributeSettable(reference, attribute, _unused)

        def AXUIElementSetAttributeValue(  # noqa: N802
            self,
            reference: object,
            attribute: str,
            value: object,
        ) -> int:
            self.set_attribute_calls.append((reference, attribute, value))
            return super().AXUIElementSetAttributeValue(reference, attribute, value)

    services = _SelectTextMacServices()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    services.attributes["window-1"]["children"] = UserList(["bearer_field", "api_key_field", "plain_field"])
    services.attributes["bearer_field"] = {
        "role": "AXTextField",
        "title": "Auth Header",
        "value": "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload123.sig456",
        "enabled": True,
        "settable": True,
    }
    services.attributes["api_key_field"] = {
        "role": "AXTextField",
        "title": "API Key",
        "value": "key=sk-proj-1234567890abcdef1234",
        "enabled": True,
        "settable": True,
    }
    services.attributes["plain_field"] = {
        "role": "AXTextArea",
        "title": "Notes",
        "value": "Hello brave world!",
        "enabled": True,
        "settable": True,
    }
    for ref in ("bearer_field", "api_key_field", "plain_field"):
        services.settable_attributes[ref] = {"value", "focused", "AXSelectedTextRange"}

    backend = object.__new__(_MacAccessibilityBackend)
    backend._allowed_app_ids = frozenset({"com.example.Editor"})
    backend._screen_size = lambda: (1920, 1080)
    backend._services = services
    backend._workspace = FakeWorkspace(FakeRunningApplication())
    backend._states = OrderedDict()
    backend._ax_tracker = AXEnablementTracker.create()
    backend._ax_enabled_pids = backend._ax_tracker.enabled_pids

    state = backend.get_app_state("com.example.Editor")
    bearer_el = next(el for el in state.elements if el.name == "Auth Header")
    api_key_el = next(el for el in state.elements if el.name == "API Key")
    plain_el = next(el for el in state.elements if el.name == "Notes")

    with pytest.raises(AccessibilityError, match="redacted sensitive content"):
        backend.select_text("com.example.Editor", state.state_id, bearer_el.index, start=0, end=15)
    with pytest.raises(AccessibilityError, match="redacted sensitive content"):
        backend.select_text("com.example.Editor", state.state_id, api_key_el.index, start=0, end=10)
    assert [call for call in services.set_attribute_calls if call[1] == "AXSelectedTextRange"] == []

    backend.select_text("com.example.Editor", state.state_id, plain_el.index, start=6, end=11)
    range_calls = [
        val for ref, attr, val in services.set_attribute_calls if ref == "plain_field" and attr == "AXSelectedTextRange"
    ]
    assert len(range_calls) == 1
    assert (range_calls[0].value.location, range_calls[0].value.length) == (6, 5)  # type: ignore[attr-defined]


def test_redact_sensitive_text_redacts_truncated_pem_private_key() -> None:
    """A 160-character truncated PEM private key without -----END is redacted cleanly while certificates stay intact."""
    full_pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + "\n".join("MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7" for _ in range(6))
        + "\n-----END RSA PRIVATE KEY-----"
    )
    truncated_160 = full_pem[:160]
    assert len(truncated_160) == 160
    assert "-----END" not in truncated_160

    assert redact_sensitive_text(truncated_160) == "[REDACTED_PRIVATE_KEY]"
    assert redact_sensitive_text(f"Key: {truncated_160}") == "Key: [REDACTED_PRIVATE_KEY]"
    assert redact_sensitive_text(f"before\n{full_pem}\nafter") == "before\n[REDACTED_PRIVATE_KEY]\nafter"

    public_cert = "-----BEGIN CERTIFICATE-----\nMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8A\n-----END CERTIFICATE-----"
    assert redact_sensitive_text(public_cert) == public_cert


@pytest.mark.asyncio
async def test_bridge_stop_keeps_escape_monitor_and_sleep_assertion_armed_until_execution_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stop() keeps Esc monitoring and display-sleep assertion active while an in-flight chunked worker drains."""
    transport = _stub_bridge_transport(monkeypatch)
    monitor_events: list[str] = []
    assertion_events: list[str] = []
    loop = asyncio.get_running_loop()
    worker_entered = asyncio.Event()
    worker_release = threading.Event()

    class _TrackingMonitor(EscapeInterruptMonitor):
        def start(self) -> bool:
            monitor_events.append("start")
            return True

        def stop(self, *, wait: bool = False) -> None:
            monitor_events.append(f"stop:{wait}")

    class _SlowChunkedProvider(FakeProvider):
        def type_text(
            self,
            *,
            destination: InputDestination,
            text: str,
            element_index: int | None = None,
            allow_value_change: bool = False,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            loop.call_soon_threadsafe(worker_entered.set)
            assert worker_release.wait(timeout=5.0)
            super().type_text(
                destination=destination,
                text=text,
                element_index=element_index,
                allow_value_change=allow_value_change,
                is_interrupted=is_interrupted,
            )

    sleep_assertion = DisplaySleepAssertion(
        create_assertion=lambda _reason: (assertion_events.append("acquire"), 77)[1],
        release_assertion=lambda aid: assertion_events.append(f"release:{aid}"),
    )
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=_SlowChunkedProvider(),
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
        display_sleep_assertion=sleep_assertion,
        escape_monitor_factory=_TrackingMonitor,
    )
    bridge.grant_local_control(computer=True)
    try:
        await _handle(bridge, _event(_command("get_app_state", request_id="obs-1", sequence=1)))
        state_id = _response(transport).result["state"]["state_id"]
        assert monitor_events == []
        assert assertion_events == []

        await bridge.on_to_device_event(
            _event(
                _command(
                    "type_text",
                    request_id="slow-type-2",
                    sequence=2,
                    parameters={
                        "app": APP_ID,
                        "state_id": state_id,
                        "element_index": 0,
                        "text": "hello world",
                        "observation": "none",
                    },
                ),
            ),
        )
        exec_task = asyncio.create_task(bridge._execute_pending(shell_starts=False))
        await asyncio.wait_for(worker_entered.wait(), timeout=5.0)

        stop_task = asyncio.create_task(bridge.stop())
        for _ in range(5):
            await asyncio.sleep(0.005)

        # While the worker still holds _execution_lock, stop() must NOT disarm Esc or drop the sleep assertion.
        assert not stop_task.done()
        assert bridge.local_status()["escape_kill_switch_armed"] is True
        assert monitor_events == ["start"]
        assert assertion_events == ["acquire"]

        worker_release.set()
        await exec_task
        await stop_task

        assert bridge.local_status()["escape_kill_switch_armed"] is False
        assert monitor_events == ["start", "stop:False", "stop:True"]
        assert assertion_events == ["acquire", "release:77"]
    finally:
        worker_release.set()
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ["screen_lock", "password_manager"])
async def test_bridge_batch_access_refusal_skips_follow_up(
    monkeypatch: pytest.MonkeyPatch,
    block: str,
) -> None:
    """After a policy refusal, preserve the partial receipt without any follow-up AX or screenshot."""
    transport = _stub_bridge_transport(monkeypatch)
    locked = False
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: locked)

    blocked_app = "com.1password.1password"
    backend = _ScreenshotOnlyAccessibilityBackend(frozenset({blocked_app}), lambda: (800, 600))

    class _BlockingProvider(FakeProvider):
        def click_element(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            click_count: int = 1,
            modifiers: Sequence[str] = (),
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            nonlocal locked
            if block == "password_manager" and self.calls:
                # Simulate a lower-layer refusal on the second step; the bridge's own target is still allowed.
                backend.get_app_state(blocked_app)
            super().click_element(
                destination=destination,
                element_index=element_index,
                click_count=click_count,
                modifiers=modifiers,
                is_interrupted=is_interrupted,
            )
            locked = block == "screen_lock"

    provider = _BlockingProvider()
    bridge = SyntheticDesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
    )
    bridge.grant_local_control(computer=True)
    try:
        await _handle(bridge, _event(_command("get_app_state", request_id="obs-1", sequence=1)))
        state_id = _response(transport).result["state"]["state_id"]
        ref0 = replace(STATE, state_id=state_id).element_ref(0)
        provider.calls.clear()
        transport.reset_mock()

        await _handle(
            bridge,
            _event(
                _command(
                    "batch",
                    request_id="batch-lock-2",
                    sequence=2,
                    parameters={
                        "app": APP_ID,
                        "state_id": state_id,
                        "observation": "both",
                        "steps": [
                            {"action": "click_element", "element_ref": ref0},
                            {"action": "click_element", "element_ref": ref0},
                        ],
                    },
                ),
            ),
        )
        resp = _response(transport)
        assert resp.ok is True
        assert resp.result["action_completed"] is False
        assert resp.result["action_outcome"] == "partial"
        assert resp.result["completed_steps"] == 1
        assert resp.result["total_steps"] == 2
        assert resp.result["failed_step"]["index"] == 1
        assert resp.result["follow_up_state"] == "skipped"
        assert resp.result["failed_step"]["error"] == (
            SCREEN_LOCKED_ERROR if block == "screen_lock" else protected_security_app_error(blocked_app)
        )
        assert "state" not in resp.result
        assert resp.screenshot is None
        assert [call[0] for call in provider.calls] == ["click_element"]

        if block == "screen_lock":
            # A follow-up guard must also fail closed without touching provider.get_app_state.
            provider.calls.clear()
            with pytest.raises(DesktopProviderError, match="Screen is locked"):
                await bridge._observe_follow_up_state(APP_ID, include_elements=True, pinned_window_id=None)
            assert provider.calls == []
    finally:
        bridge.close()


def _controller_event(controller: PinnedMatrixDevice, command: DesktopCommand) -> AuthenticatedToDeviceEvent:
    return AuthenticatedToDeviceEvent(
        source={"content": command.to_content()},
        sender=controller.user_id,
        type=DESKTOP_COMMAND_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice(
            controller.user_id,
            controller.device_id,
            f"curve-{controller.device_id}",
            controller.ed25519,
        ),
    )


def _make_multi_controller_escape_bridge(
    ctrl_a: PinnedMatrixDevice,
    ctrl_b: PinnedMatrixDevice,
) -> DesktopBridge:
    captured_callback: list[object] = []

    class _FakeMonitor(EscapeInterruptMonitor):
        def start(self) -> bool:
            return True

        def stop(self, *, wait: bool = False) -> None:
            del wait

    class _InterruptOnClickProvider(FakeProvider):
        def click_element(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            click_count: int = 1,
            modifiers: Sequence[str] = (),
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            super().click_element(
                destination=destination,
                element_index=element_index,
                click_count=click_count,
                modifiers=modifiers,
                is_interrupted=is_interrupted,
            )
            if callable(captured_callback[0]):
                captured_callback[0]()

    return SyntheticDesktopBridge(
        client=object(),
        provider=_InterruptOnClickProvider(),
        policy=DesktopBridgePolicy(
            controller=ctrl_a,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
            controllers=(
                DesktopControllerPolicy(ctrl_a, frozenset({"@alice:example.org"}), frozenset({"computer"})),
                DesktopControllerPolicy(ctrl_b, frozenset({"@alice:example.org"}), frozenset({"computer"})),
            ),
        ),
        clock=lambda: NOW_SECONDS,
        escape_monitor_factory=lambda cb: (captured_callback.append(cb), _FakeMonitor(cb))[1],
    )


@pytest.mark.asyncio
async def test_bridge_escape_requery_gate_is_scoped_per_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Controller B observing or receiving a grant never clears Controller A's Esc re-observation gate."""
    transport = _stub_bridge_transport(monkeypatch)
    ctrl_a = PinnedMatrixDevice("@cloud-a:example.org", "CLOUD_A", "fp-a")
    ctrl_b = PinnedMatrixDevice("@cloud-b:example.org", "CLOUD_B", "fp-b")
    key_a, key_b = controller_journal_key(ctrl_a), controller_journal_key(ctrl_b)
    monkeypatch.setattr(
        "mindroom.desktop.bridge.authenticated_sender_matches",
        lambda _client, event, controller: (
            event.sender == controller.user_id and event.authenticated_sender.device_id == controller.device_id
        ),
    )
    bridge = _make_multi_controller_escape_bridge(ctrl_a, ctrl_b)
    bridge.grant_local_control(computer=True, controller_key=key_a)

    async def send(controller: PinnedMatrixDevice, command: DesktopCommand) -> DesktopResponse:
        transport.reset_mock()
        await _handle(bridge, _controller_event(controller, command))
        return _response(transport)

    try:
        # Controller A observes and starts a batch that gets interrupted by physical Esc on step 0.
        state_id_a = (await send(ctrl_a, _command("get_app_state", request_id="a-1", sequence=1))).result["state"][
            "state_id"
        ]
        ref0 = replace(STATE, state_id=state_id_a).element_ref(0)
        batch_cmd = _command(
            "batch",
            request_id="a-2",
            sequence=2,
            parameters={
                "app": APP_ID,
                "state_id": state_id_a,
                "steps": [
                    {"action": "click_element", "element_ref": ref0},
                    {"action": "click_element", "element_ref": ref0},
                ],
            },
        )
        assert (await send(ctrl_a, batch_cmd)).error == USER_INTERRUPTED_ERROR
        assert bridge._user_interrupted is True
        assert bridge.local_status()["controllers"][key_a]["interrupted_by_user"] is True
        assert "interrupted_by_user" not in bridge.local_status()["controllers"][key_b]

        # Remote status scopes interrupted_by_user per controller.
        assert (
            "interrupted_by_user"
            not in (await send(ctrl_b, _command("status", request_id="b-1", sequence=1, parameters={}))).result[
                "bridge"
            ]
        )
        assert (await send(ctrl_a, _command("status", request_id="a-3", sequence=3, parameters={}))).result["bridge"][
            "interrupted_by_user"
        ] is True

        # Controller B observing via get_app_state and screenshot must NOT clear Controller A's gate.
        assert (await send(ctrl_b, _command("get_app_state", request_id="b-2", sequence=2))).ok is True
        assert (await send(ctrl_b, _command("screenshot", request_id="b-3", sequence=3))).ok is True

        # Granting control to Controller B also leaves Controller A blocked, while B can act.
        bridge.grant_local_control(60, controller_key=key_b)
        assert (await send(ctrl_b, _command("launch_app", request_id="b-4", sequence=4))).ok is True

        blocked_a = await send(ctrl_a, _command("launch_app", request_id="a-4", sequence=4))
        assert blocked_a.ok is False
        assert blocked_a.error == USER_INTERRUPTED_ERROR
        assert blocked_a.result["interrupted_by_user"] is True
        assert blocked_a.result["requires_requery"] is True

        # Controller A's own get_app_state clears Controller A's gate so A can resume control.
        assert (await send(ctrl_a, _command("get_app_state", request_id="a-5", sequence=5))).ok is True
        assert bridge._user_interrupted is False
        assert "interrupted_by_user" not in bridge.local_status()["controllers"][key_a]
        assert (await send(ctrl_a, _command("launch_app", request_id="a-6", sequence=6))).ok is True
    finally:
        bridge.close()
