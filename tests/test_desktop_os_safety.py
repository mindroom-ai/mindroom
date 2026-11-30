"""Tests for macOS desktop OS safety guards, redaction, Esc kill-switch, and per-app hints."""

from __future__ import annotations

import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent

from mindroom.desktop.accessibility import (
    AccessibilityElement,
    AccessibilityState,
    DesktopApp,
    DesktopRect,
    DesktopWindowInfo,
    app_targetable,
)
from mindroom.desktop.bridge import DesktopBridge, DesktopBridgePolicy
from mindroom.desktop.os_safety import (
    MINDROOM_SYNTHETIC_EVENT_USER_DATA,
    PROTECTED_SECURITY_APP_IDS,
    SCREEN_LOCKED_ERROR,
    USER_INTERRUPTED_ERROR,
    DisplaySleepAssertion,
    EscapeInterruptMonitor,
    is_macos_screen_locked,
    is_physical_escape_event,
    is_protected_system_app,
    per_app_guidance_hint,
    redact_sensitive_text,
    tag_macos_synthetic_event,
)
from mindroom.desktop.protocol import DESKTOP_COMMAND_EVENT_TYPE, DesktopCommand, DesktopResponse
from mindroom.desktop.provider import DesktopProviderError
from mindroom.matrix.olm_to_device import PinnedMatrixDevice
from tests.desktop_helpers import (
    APP_ID,
    MEDIA,
    NOW_SECONDS,
    STATE,
    WINDOW,
    FakeProvider,
    _command,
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
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", AsyncMock())
    monkeypatch.setattr("mindroom.desktop.bridge.upload_encrypted_media", AsyncMock(return_value=MEDIA))
    send = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.bridge.send_encrypted_to_device", send)
    return send


async def _handle(bridge: DesktopBridge, event: AuthenticatedToDeviceEvent) -> None:
    await bridge.on_to_device_event(event)
    await bridge.execute_pending(shell_starts=False)
    await bridge.execute_pending(shell_starts=True)
    await bridge.deliver_pending()


# ---------------------------------------------------------------------------
# 1. Protected macOS security apps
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
    assert expected == PROTECTED_SECURITY_APP_IDS
    for app_id in expected:
        assert is_protected_system_app(app_id) is True
        assert is_protected_system_app(app_id.lower()) is True
        assert is_protected_system_app(f"  {app_id.upper()}  ") is True
        assert app_targetable(app_id, frozenset({app_id}), all_apps=False) is False
        assert app_targetable(app_id, frozenset({app_id}), all_apps=True) is False
        assert app_targetable(app_id, frozenset(), all_apps=True) is False
    assert is_protected_system_app("com.apple.TextEdit") is False
    assert app_targetable("com.apple.TextEdit", frozenset(), all_apps=True) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_app", sorted(PROTECTED_SECURITY_APP_IDS))
async def test_bridge_blocks_protected_security_apps_even_under_computer_scope(
    monkeypatch: pytest.MonkeyPatch,
    blocked_app: str,
) -> None:
    """Protected macOS security apps are refused for read/control and filtered out of list_apps under computer scope."""
    transport = _stub_bridge_transport(monkeypatch)
    provider = FakeProvider(running_apps=[DesktopApp(blocked_app, "Security UI", True)])
    bridge = DesktopBridge(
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
    bridge.grant_local_control(computer=True)

    await _handle(bridge, _event(_command("list_apps", request_id="r-list", sequence=1)))
    list_resp = _response(transport)
    assert list_resp.ok is True
    listed_ids = [app["id"] for app in list_resp.result["apps"]]
    assert APP_ID in listed_ids
    assert blocked_app not in listed_ids

    for seq, action in enumerate(("get_app_state", "launch_app"), start=2):
        transport.reset_mock()
        await _handle(
            bridge,
            _event(_command(action, request_id=f"r-{seq}", sequence=seq, parameters={"app": blocked_app})),
        )
        resp = _response(transport)
        assert resp.ok is False
        assert resp.error is not None
        assert "protected macOS security app" in resp.error
        assert blocked_app in resp.error
    assert provider.calls == [("list_apps", None)]
    bridge.close()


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
    assert is_macos_screen_locked() is False

    def _boom() -> dict[str, object]:
        msg = "quartz unavailable"
        raise RuntimeError(msg)

    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGSessionCopyCurrentDictionary=_boom))
    assert is_macos_screen_locked() is False


@pytest.mark.asyncio
async def test_bridge_fails_fast_when_screen_is_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Locked macOS screens fail fast on GUI actions without touching the provider, while status still works."""
    transport = _stub_bridge_transport(monkeypatch)
    locked = False
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: locked)
    provider = FakeProvider()
    bridge = DesktopBridge(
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
        def click_element(self, *, app_id: str, state_id: str, element_index: int) -> None:
            events.append("click_element")
            super().click_element(app_id=app_id, state_id=state_id, element_index=element_index)

        def launch_app(self, app_id: str) -> None:
            events.append("launch_app_boom")
            del app_id
            msg = "launch failed"
            raise DesktopProviderError(msg)

    bridge = DesktopBridge(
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
# 4. Secret/credential regex redaction (including Luhn validation)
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
        # Common API key prefixes
        ("key=sk-proj-1234567890abcdef1234", "key=[REDACTED_API_KEY]"),
        ("sk-ant-api03-abcdef1234567890", "[REDACTED_API_KEY]"),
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
        (
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
            "[REDACTED_SECRET]",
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
    """Ordinary UI labels, phone numbers, timestamps, and non-Luhn numeric IDs are left intact."""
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
            return secret_state

    bridge = DesktopBridge(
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
    bridge.close()


# ---------------------------------------------------------------------------
# 5. Global passive macOS CGEventTap physical Esc kill-switch
# ---------------------------------------------------------------------------


def _fake_escape_quartz(*, tap_available: bool = True) -> tuple[SimpleNamespace, dict[str, object]]:
    """Build a synchronous controllable fake Quartz module for EscapeInterruptMonitor unit tests."""
    run_stop = threading.Event()
    state: dict[str, object] = {
        "callback": None,
        "tap_enabled": [],
        "invalidated": False,
        "removed": False,
        "stopped": False,
    }

    def _create_tap(_tap: int, _place: int, _opt: int, _mask: int, callback: object, _ref: object) -> object | None:
        if not tap_available:
            return None
        state["callback"] = callback
        return "fake-tap"

    def _run() -> None:
        run_stop.wait(timeout=2.0)

    def _stop(_loop: object) -> None:
        state["stopped"] = True
        run_stop.set()

    quartz = SimpleNamespace(
        kCGHIDEventTap=0,
        kCGHeadInsertEventTap=0,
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
        CGEventTapCreate=_create_tap,
        CFMachPortCreateRunLoopSource=lambda _alloc, _tap, _order: "fake-source",
        CFRunLoopGetCurrent=lambda: "fake-loop",
        CFRunLoopAddSource=lambda _loop, _source, _mode: None,
        CFRunLoopRemoveSource=lambda _loop, _source, _mode: state.__setitem__("removed", True),
        CFRunLoopRun=_run,
        CFRunLoopStop=_stop,
        CGEventTapEnable=lambda _tap, enabled: state["tap_enabled"].append(enabled),  # type: ignore[union-attr]
        CFMachPortInvalidate=lambda _tap: state.__setitem__("invalidated", True),
        CGEventGetIntegerValueField=lambda ev, field_id: ev.get(field_id, 0),
        CGEventSetIntegerValueField=lambda ev, field_id, value: ev.__setitem__(field_id, value),
    )
    return quartz, state


def test_is_physical_escape_event_filters_synthetic_and_non_escape() -> None:
    """Only physical Escape key-down events trigger; MindRoom synthetic and other keys are ignored."""
    quartz, _ = _fake_escape_quartz()
    physical_esc = {9: 53, 42: 0, 41: 0, 45: 1}
    assert is_physical_escape_event(quartz, quartz.kCGEventKeyDown, physical_esc, own_pid=9999) is True

    # Tagged synthetic Esc is ignored.
    tagged_esc = dict(physical_esc)
    tag_macos_synthetic_event(quartz, tagged_esc)
    assert tagged_esc[42] == MINDROOM_SYNTHETIC_EVENT_USER_DATA
    assert is_physical_escape_event(quartz, quartz.kCGEventKeyDown, tagged_esc, own_pid=9999) is False

    # Same-PID synthetic Esc (e.g. pyautogui) is ignored.
    assert (
        is_physical_escape_event(quartz, quartz.kCGEventKeyDown, {9: 53, 42: 0, 41: 9999, 45: 1}, own_pid=9999) is False
    )
    # Private event-source synthetic Esc is ignored.
    assert (
        is_physical_escape_event(quartz, quartz.kCGEventKeyDown, {9: 53, 42: 0, 41: 0, 45: -1}, own_pid=9999) is False
    )
    # Non-Esc key or key-up is ignored.
    assert is_physical_escape_event(quartz, quartz.kCGEventKeyDown, {9: 36, 42: 0, 41: 0, 45: 1}, own_pid=9999) is False
    assert is_physical_escape_event(quartz, 11, physical_esc, own_pid=9999) is False


def test_escape_interrupt_monitor_lifecycle_debounce_and_unavailable_tap(monkeypatch: pytest.MonkeyPatch) -> None:
    """EscapeInterruptMonitor arms, debounces, re-enables timed-out taps, stops cleanly, and no-ops if unavailable."""
    now = 10.0
    fired: list[float] = []
    quartz, state = _fake_escape_quartz(tap_available=True)
    monitor = EscapeInterruptMonitor(
        lambda: fired.append(now),
        debounce_seconds=0.25,
        monotonic_clock=lambda: now,
        quartz_loader=lambda: quartz,
    )

    assert monitor.start() is True
    cb = state["callback"]
    assert callable(cb)

    physical_esc = {9: 53, 42: 0, 41: 0, 45: 1}
    cb(None, quartz.kCGEventKeyDown, physical_esc, None)
    assert fired == [10.0]

    # Rapid repeat within debounce window is ignored.
    now = 10.1
    cb(None, quartz.kCGEventKeyDown, physical_esc, None)
    assert fired == [10.0]

    # After debounce window, triggers again.
    now = 10.3
    cb(None, quartz.kCGEventKeyDown, physical_esc, None)
    assert fired == [10.0, 10.3]

    # Tap disabled by timeout re-enables itself.
    cb(None, quartz.kCGEventTapDisabledByTimeout, physical_esc, None)
    assert state["tap_enabled"] == [True, True]

    monitor.stop()
    assert state["stopped"] is True
    assert state["removed"] is True
    assert state["invalidated"] is True
    assert state["tap_enabled"][-1] is False  # type: ignore[index]

    # Unavailable tap (missing permission) returns False gracefully.
    unavail_quartz, _ = _fake_escape_quartz(tap_available=False)
    unavail_monitor = EscapeInterruptMonitor(lambda: None, quartz_loader=lambda: unavail_quartz)
    assert unavail_monitor.start() is False
    unavail_monitor.stop()

    # Non-macOS without injected loader is a clean no-op.
    monkeypatch.setattr("mindroom.desktop.os_safety.sys.platform", "linux")
    noop_monitor = EscapeInterruptMonitor(lambda: None)
    assert noop_monitor.start() is False
    noop_monitor.stop()


@pytest.mark.asyncio
async def test_bridge_escape_kill_switch_revokes_control_and_aborts_in_flight_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physical Esc immediately revokes control, aborts in-flight batch/control, and sets interrupted_by_user."""
    transport = _stub_bridge_transport(monkeypatch)
    monitor_events: list[str] = []
    captured_callback: list[object] = []

    class _FakeMonitor(EscapeInterruptMonitor):
        def start(self) -> bool:
            monitor_events.append("start")
            return True

        def stop(self) -> None:
            monitor_events.append("stop")

    def _factory(on_escape: object) -> EscapeInterruptMonitor:
        captured_callback.append(on_escape)
        return _FakeMonitor(on_escape)  # type: ignore[arg-type]

    class _InterruptingProvider(FakeProvider):
        def click_element(self, *, app_id: str, state_id: str, element_index: int) -> None:
            super().click_element(app_id=app_id, state_id=state_id, element_index=element_index)
            # Simulate user pressing physical Esc right after step 0 runs.
            if callable(captured_callback[0]):
                captured_callback[0]()

    provider = _InterruptingProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=_CONTROLLER,
            allowed_requester_ids=frozenset({"@alice:example.org"}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
        ),
        clock=lambda: NOW_SECONDS,
        escape_monitor_factory=_factory,
    )
    assert monitor_events == ["stop"]

    # Granting control arms the Esc monitor.
    bridge.grant_local_control(computer=True)
    assert monitor_events[-1] == "start"
    assert bridge.user_interrupted is False

    # Observe state before running a 2-step batch.
    await _handle(bridge, _event(_command("get_app_state", request_id="r1", sequence=1)))
    state_id = _response(transport).result["state"]["state_id"]
    ref0 = replace(STATE, state_id=state_id).element_ref(0)

    # Batch step 0 triggers physical Esc; step 1 must NOT execute!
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
    assert batch_resp.ok is False
    assert batch_resp.error == USER_INTERRUPTED_ERROR
    assert batch_resp.result["interrupted_by_user"] is True
    assert batch_resp.result["requires_requery"] is True
    assert batch_resp.result["completed_steps"] == 1
    assert batch_resp.result["total_steps"] == 2
    assert len([call for call in provider.calls if call[0] == "click_element"]) == 1
    assert bridge.user_interrupted is True
    assert bridge.local_status()["control_available"] is False
    assert bridge.local_status()["interrupted_by_user"] is True
    assert monitor_events[-1] == "stop"

    # Subsequent control action also reports user-interrupted error with structured flags.
    transport.reset_mock()
    await _handle(bridge, _event(_command("launch_app", request_id="r3", sequence=3)))
    next_resp = _response(transport)
    assert next_resp.ok is False
    assert next_resp.error == USER_INTERRUPTED_ERROR
    assert next_resp.result["interrupted_by_user"] is True
    assert next_resp.result["requires_requery"] is True

    # Read-only re-observation still works after Esc takeover.
    transport.reset_mock()
    await _handle(bridge, _event(_command("get_app_state", request_id="r4", sequence=4)))
    assert _response(transport).ok is True

    # Re-granting control clears user_interrupted and re-arms the monitor.
    bridge.grant_local_control(60)
    assert bridge.user_interrupted is False
    assert monitor_events[-1] == "start"
    bridge.close()
    assert monitor_events[-1] == "stop"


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


@pytest.mark.asyncio
async def test_bridge_injects_per_app_hint_once_on_first_get_app_state_per_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-app hints appear on first get_app_state for each hinted app per session, not on repeat reads or screenshot."""
    transport = _stub_bridge_transport(monkeypatch)
    slack_id = "com.tinyspeck.slackmacgap"
    finder_id = "com.apple.finder"
    provider = FakeProvider()
    bridge = DesktopBridge(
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
