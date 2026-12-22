"""Tests for local desktop policy and accessibility-first execution."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import sys
import threading
from collections import UserDict, UserList
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, Mock

import nio
import pytest
import pytest_asyncio
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent

from mindroom import __version__
from mindroom.browser import cdp_targeting, page_act, page_snapshot
from mindroom.browser.input_authority import (
    dispatch_atomic_browser_gesture,
    dispatch_browser_input,
    mark_browser_dispatch,
)
from mindroom.browser.page_snapshot import BrowserTabState, record_active_dialog, run_interruptible_by_dialog
from mindroom.desktop import bridge as desktop_bridge_module
from mindroom.desktop import local_browser as local_browser_module
from mindroom.desktop import windows_input
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityElement,
    AccessibilityError,
    AccessibilityState,
    AccessibilityWindowChangedError,
    DesktopApp,
    DesktopRect,
    DesktopWindowInfo,
    InputDestination,
    _filter_accessibility_state,
    _MacAccessibilityBackend,
)
from mindroom.desktop.bridge import (
    DesktopBridgePolicy,
    DesktopControllerPolicy,
    _DesktopBridgeStoppedError,
    _run_macos_application_events,
)
from mindroom.desktop.bridge_session import DesktopBridgeSession
from mindroom.desktop.browser_contract import (
    BrowserImage,
    BrowserProviderResult,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    browser_action_requires_control,
)
from mindroom.desktop.command_journal import (
    DesktopCommandJournalError,
    DesktopCommandJournalFullError,
    check_controller_binding,
    controller_journal_key,
    desktop_journal_path,
)
from mindroom.desktop.displays import DisplayGeometry, DisplayMappingError, macos_displays
from mindroom.desktop.filesystem import DesktopFilesystem
from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser
from mindroom.desktop.local_browser_runtime import write_pdf_artifact
from mindroom.desktop.media import DesktopMediaError, download_encrypted_media
from mindroom.desktop.os_safety import (
    DisplaySleepAssertion,
    EscapeInterruptMonitor,
    UserInterruptedError,
    protected_security_app_error,
)
from mindroom.desktop.protocol import (
    DESKTOP_COMMAND_EVENT_TYPE,
    DESKTOP_SHELL_PROTOCOL_VERSION,
    MAX_INLINE_RESPONSE_BYTES,
    DesktopCommand,
    DesktopProtocolError,
    DesktopResponse,
    EncryptedDesktopMedia,
)
from mindroom.desktop.provider import (
    BackgroundClickEffectUnverifiedError,
    DesktopProvider,
    DesktopProviderError,
    LocalDesktopProvider,
    ScreenCapture,
)
from mindroom.desktop.reply_fitting import _WIDEST_METRICS, fits_inline, success_response
from mindroom.desktop.shell import DesktopShell, DesktopShellError
from mindroom.desktop.windows_input import WindowsInput
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.olm_to_device import OlmToDeviceError
from tests.desktop_helpers import (
    _LARGE_OUTPUT,
    _LONGEST_SESSION_ID,
    _MAX_PROTOCOL_IDENTIFIER_LENGTH,
    ALICE,
    APP_ID,
    BOB,
    MEDIA,
    NOW_SECONDS,
    PRIVATE_COMMAND,
    STATE,
    WINDOW,
    FakeProvider,
    _ArmedEscapeMonitor,
    _assert_upload_fallback,
    _command,
    _handle_command,
    _local_shell,
    _longest_request_id,
    _root_id,
    _run_shell,
    _stall_output_uploads,
    virtual_ax_clock,
)
from tests.desktop_helpers import SyntheticDesktopBridge as DesktopBridge
from tests.desktop_helpers import selected_root as selected_root  # noqa: PLC0414
from tests.desktop_helpers import synthetic_macos_input as synthetic_macos_input  # noqa: PLC0414
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_desktop_accessibility import _fake_mac_backend
from tests.test_desktop_displays import quartz as quartz  # noqa: PLC0414
from tests.test_desktop_local_browser import (
    _FakeBrowser,
    _FakeContext,
    _FakePage,
    _FakePlaywrightManager,
    _install_fake_extension_start,
    _install_public_url_validator,
)
from tests.test_olm_to_device import decrypt_peer_put, olm_transport, pin_for, wire_puts

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mindroom.desktop.browser_contract import BrowserProvider

# The Matrix spec sets no to-device or EDU size limit (matrix-org/matrix-doc#3121). Synapse 1.148 caps
# request bodies at 200 * 65,536 bytes and Tuwunel at 24 MiB, and one federation transaction carries up to
# 50 PDUs and 100 EDUs within that cap. Each encrypted to-device request therefore stays within the
# 65,536-byte event limit, so a full transaction of them still fits. Only this test checks it: production
# never reads this value, so it lives here rather than in mindroom.desktop.protocol.
_MAX_TO_DEVICE_BYTES = 65_536


CONTROLLER = PinnedMatrixDevice("@cloud:example.org", "CLOUD", "cloud-fingerprint")


@dataclass
class FakeBrowserProvider:
    """Record browser actions handled inside the local Matrix bridge."""

    result: BrowserProviderResult = field(
        default_factory=lambda: BrowserProviderResult(
            {"action": "snapshot", "provider": "playwright_mcp_extension", "result": "snapshot", "status": "ok"},
        ),
    )
    calls: list[tuple[str, dict[str, object]]] = field(default_factory=list)
    error: Exception | None = None

    def capabilities(self) -> dict[str, object]:
        """Opt the bridge scheduling double in to explicit target parallelism."""
        return {"parallel_explicit_targets": True}

    async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
        """Record and return the planned result."""
        self.calls.append((action, parameters))
        if self.error is not None:
            raise self.error
        return self.result

    async def close(self) -> None:
        """Satisfy the provider lifecycle contract."""


def _event(command: DesktopCommand, controller: PinnedMatrixDevice = CONTROLLER) -> AuthenticatedToDeviceEvent:
    return AuthenticatedToDeviceEvent(
        source={"content": command.to_content()},
        sender=controller.user_id,
        type=DESKTOP_COMMAND_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice(
            controller.user_id,
            controller.device_id,
            "controller-curve-key",
            controller.ed25519,
        ),
    )


def _policy(*, allow_control: bool = False, browser_enabled: bool = False) -> DesktopBridgePolicy:
    return DesktopBridgePolicy(
        controller=CONTROLLER,
        allowed_requester_ids=frozenset({"@alice:example.org"}),
        allowed_agent_names=frozenset({"computer"}),
        allowed_app_ids=frozenset({APP_ID}),
        allow_control=allow_control,
        control_lease_expires_at_ms=20_000 if allow_control else None,
        browser_enabled=browser_enabled,
    )


def _response(send: AsyncMock) -> DesktopResponse:
    content = send.await_args.kwargs["content"]
    return DesktopResponse.from_content(content)


@pytest.fixture(autouse=True)
def _stub_macos_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake-provider tests assume an unlocked desktop with all required permissions."""
    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ())
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda **_: None)


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Accept the exact controller identity while capturing encrypted responses."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", AsyncMock())
    upload = AsyncMock(return_value=MEDIA)
    monkeypatch.setattr("mindroom.desktop.bridge.upload_encrypted_media", upload)
    monkeypatch.setattr("mindroom.desktop.shell_actions.upload_encrypted_media", upload)
    send = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.bridge.send_encrypted_to_device", send)
    return send


async def _execute(bridge: desktop_bridge_module.DesktopBridge) -> None:
    """Drain both executor lanes once, as the bridge's two worker loops would."""
    await asyncio.gather(bridge._execute_pending(shell_starts=False), bridge._execute_pending(shell_starts=True))


async def _handle(bridge: desktop_bridge_module.DesktopBridge, event: AuthenticatedToDeviceEvent) -> None:
    """Drive stages with the preobserved state assumed by the fake OS provider."""
    command = DesktopCommand.from_content(event.source["content"])
    state_id = command.parameters.get("state_id")
    if isinstance(state_id, str):
        controller_key = bridge._match_controller(event)
        if controller_key is not None:
            bridge._observations.remember(
                replace(STATE, state_id=state_id),
                command,
                controller_key=controller_key,
            )
            bridge._observations.invalidate_diff_bases(STATE.app_id)
    await bridge.on_to_device_event(event)
    await _execute(bridge)
    await bridge._deliver_pending()


def _local_bridge(
    *,
    filesystem: DesktopFilesystem | None = None,
    shell: DesktopShell | None = None,
    journal_path: Path | None = None,
) -> DesktopBridge:
    """Build a bridge with only folder and shell capabilities and no GUI provider."""
    roots = tuple(Path(str(folder["path"])) for folder in filesystem.list_folders()["folders"]) if filesystem else ()
    policy = replace(
        _policy(),
        allowed_requester_ids=frozenset({ALICE, BOB}),
        allowed_app_ids=frozenset(),
        allowed_file_roots=roots,
        shell_enabled=shell is not None,
    )
    return DesktopBridge(
        client=object(),
        provider=None,
        policy=policy,
        filesystem=filesystem,
        shell=shell,
        clock=lambda: NOW_SECONDS,
        journal_path=journal_path,
    )


async def _wait_for_pending_shell(bridge: DesktopBridge) -> dict[str, object]:
    for _ in range(200):
        pending = bridge.local_status()["shell"]["pending"]
        if pending is not None:
            return pending
        await asyncio.sleep(0.005)
    pytest.fail("shell approval never became pending")


@pytest.mark.asyncio
async def test_file_only_bridge_lists_and_reads_selected_folder_without_gui(
    transport: AsyncMock,
    selected_root: Path,
) -> None:
    """Folder actions work through the remote channel without any GUI provider or app selection."""
    files = DesktopFilesystem((selected_root,))
    bridge = _local_bridge(filesystem=files)
    root_id = _root_id(files)

    await _handle(bridge, _event(_command("list_folders")))
    assert _response(transport).result["folders"] == [{"id": root_id, "name": "selected", "path": str(selected_root)}]
    await _handle(bridge, _event(_command("status", request_id="r2", sequence=2)))
    status = _response(transport).result
    assert status["gui_available"] is False
    assert status["bridge"]["gui_available"] is False
    assert status["bridge"]["file_roots"] == [{"id": root_id, "name": "selected", "path": str(selected_root)}]
    assert status["bridge"]["shell"] == {
        "enabled": False,
        "pending": False,
        "auto_approve_remaining_seconds": 0,
        "auto_approve_until_revoked": False,
        "active_request_id": None,
        "handles": [],
    }
    assert type(status["bridge"]["shell"]["auto_approve_remaining_seconds"]) is int
    await _handle(bridge, _event(_command("list_apps", request_id="r3", sequence=3)))
    assert _response(transport).result == {
        "apps": [],
        "apps_truncated": False,
        "metrics": _response(transport).result["metrics"],
    }
    await _handle(bridge, _event(_command("get_app_state", request_id="r4", sequence=4)))
    assert _response(transport).error == "Desktop command must target an application in the local allowlist."
    bridge.close()


@pytest.mark.asyncio
async def test_remote_status_file_roots_is_bounded_while_local_status_keeps_every_root(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """The remote status reply's file_roots must fit the envelope; the local view is never trimmed."""
    base = tmp_path / ("a" * 200) / ("b" * 200)
    base.mkdir(parents=True)
    roots = []
    for number in range(80):
        leaf = base / f"root-{number:03}-{'c' * 200}"
        leaf.mkdir()
        roots.append(leaf)
    files = DesktopFilesystem(tuple(roots))
    bridge = _local_bridge(filesystem=files)
    command = _command(
        "status",
        request_id="r" * _MAX_PROTOCOL_IDENTIFIER_LENGTH,
        session_id="s" * _MAX_PROTOCOL_IDENTIFIER_LENGTH,
    )
    await _handle(bridge, _event(command))
    response = _response(transport)
    assert response.content_bytes() <= MAX_INLINE_RESPONSE_BYTES
    file_roots = response.result["bridge"]["file_roots"]
    assert isinstance(file_roots, list)
    assert response.result["bridge"]["file_roots_truncated"] is True
    assert 0 < len(file_roots) < len(roots)
    # The native NDJSON channel the Mac app reads has no to-device limit, so it keeps every root.
    assert len(bridge.local_status()["file_roots"]) == len(roots)
    bridge.close()


@pytest.mark.asyncio
async def test_truncated_read_file_reply_is_recorded_as_sent_within_the_budget(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """A read trimmed to the inline budget is sent exactly as recorded, metrics included, within one reply."""
    root = (tmp_path / "selected").resolve()
    root.mkdir()
    content = ("é" * 20_000 + "€" * 5_000 + "\U0001f600" * 3_000 + '"\\\t\n' * 2_000).encode()
    (root / "notes.txt").write_bytes(content)
    files = DesktopFilesystem((root,))
    bridge = _local_bridge(filesystem=files)
    request_id = _longest_request_id("read-")
    command = _command(
        "read_file",
        request_id=request_id,
        session_id=_LONGEST_SESSION_ID,
        parameters={"root_id": _root_id(files), "path": "notes.txt"},
    )
    await _handle(bridge, _event(command))
    sent = _response(transport)
    assert sent.to_content() == bridge._journal.get(request_id).response.to_content()
    assert "metrics" in sent.result
    assert sent.content_bytes() <= MAX_INLINE_RESPONSE_BYTES
    assert sent.result["truncated"] is True
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("requester_id", "agent_name"), [("@eve:example.org", "computer"), (ALICE, "other")])
async def test_denied_callers_get_no_file_bytes_or_shell_process(
    transport: AsyncMock,
    selected_root: Path,
    tmp_path: Path,
    requester_id: str,
    agent_name: str,
) -> None:
    """Caller policy rejects file and shell work before either local provider runs."""
    files = DesktopFilesystem((selected_root,))
    shell = _local_shell()
    bridge = _local_bridge(filesystem=files, shell=shell)
    bridge.grant_local_shell(60)
    caller = {"requester_id": requester_id, "agent_name": agent_name}
    await _handle(
        bridge,
        _event(_command("read_file", parameters={"root_id": _root_id(files), "path": "note.txt"}, **caller)),
    )
    denied_read = _response(transport)
    await _handle(
        bridge,
        _event(
            _command(
                "run_shell",
                request_id="r2",
                sequence=2,
                parameters={"command": PRIVATE_COMMAND, "cwd": str(tmp_path)},
                **caller,
            ),
        ),
    )
    denied_shell = _response(transport)
    for response in (denied_read, denied_shell):
        assert response.error == "Desktop command requester or agent is not allowed by local policy."
        assert response.result == {}
    assert "private text" not in json.dumps(denied_read.to_content())
    assert not (tmp_path / "marker").exists()
    assert bridge.local_status()["shell"]["active_request_id"] is None
    bridge.close()


@pytest.mark.asyncio
async def test_disabled_local_capability_is_rejected_before_provider(
    transport: AsyncMock,
    selected_root: Path,
    tmp_path: Path,
) -> None:
    """A folder-only bridge has no shell, and a shell-only bridge has no folder reads."""
    files_only = _local_bridge(filesystem=DesktopFilesystem((selected_root,)))
    await _handle(files_only, _event(_command("run_shell", parameters={"command": PRIVATE_COMMAND})))
    assert _response(transport).error == "Local shell access is disabled."
    files_only.close()
    shell_only = _local_bridge(shell=_local_shell())
    await _handle(shell_only, _event(_command("list_folders")))
    assert _response(transport).error == "Local file access is disabled."
    assert shell_only.local_status()["shell"]["pending"] is None
    shell_only.close()
    assert not (tmp_path / "marker").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "parameters"),
    [
        ("list_folders", {"observation": "both"}),
        ("run_shell", {"command": PRIVATE_COMMAND, "observation": "both"}),
    ],
)
async def test_local_actions_reject_the_observation_parameter(
    transport: AsyncMock,
    selected_root: Path,
    tmp_path: Path,
    action: str,
    parameters: dict[str, object],
) -> None:
    """Folder and shell actions take no observation mode; the bridge rejects one before any read or approval."""
    files = DesktopFilesystem((selected_root,))
    shell = _local_shell()
    bridge = _local_bridge(filesystem=files, shell=shell)
    if action == "run_shell":
        parameters = {**parameters, "cwd": str(tmp_path)}
    await _handle(bridge, _event(_command(action, parameters=parameters)))
    assert _response(transport).error == "Unexpected desktop parameters: observation."
    assert shell.status()["pending"] is None
    assert not (tmp_path / "marker").exists()
    bridge.close()


@pytest.mark.asyncio
async def test_exact_local_approval_runs_shell_once_and_restart_never_replays(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """Only the exact pending ID starts the process, and redelivery returns the saved receipt."""
    journal = tmp_path / "commands.sqlite3"
    bridge = _local_bridge(shell=_local_shell(), journal_path=journal)
    command = _run_shell(PRIVATE_COMMAND, tmp_path, request_id="request-1")
    await bridge.on_to_device_event(_event(command))
    execution = asyncio.create_task(_execute(bridge))
    approval_id = str((await _wait_for_pending_shell(bridge))["approval_id"])
    with pytest.raises(DesktopShellError):
        bridge.decide_local_shell("another-request", approved=True, auto_approve_seconds=0)
    assert not (tmp_path / "marker").exists()
    bridge.decide_local_shell(approval_id, approved=True, auto_approve_seconds=0)
    await execution
    await bridge._deliver_pending()
    completed = _response(transport)
    assert completed.result["exit_code"] == 0
    assert (tmp_path / "marker").read_text() == "private-shell-text"
    with pytest.raises(DesktopShellError):
        bridge.decide_local_shell(approval_id, approved=True, auto_approve_seconds=0)
    await _handle(bridge, _event(command))
    assert _response(transport).to_content() == completed.to_content()
    await bridge.stop()
    bridge.close()

    restarted = _local_bridge(shell=_local_shell(), journal_path=journal)
    restarted._recover_interrupted()
    await _handle(restarted, _event(command))
    assert _response(transport).to_content() == completed.to_content()
    assert restarted.local_status()["shell"]["pending"] is None
    assert (tmp_path / "marker").read_text() == "private-shell-text"
    restarted.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["pending", "running"])
async def test_stop_settles_shell_work_promptly_without_replay(
    transport: AsyncMock,
    tmp_path: Path,
    phase: str,
) -> None:
    """Stop closes the shell before draining, so neither approval nor a process holds it open."""
    journal = tmp_path / "commands.sqlite3"
    started = tmp_path / "started"
    expected_runs = "started" if phase == "running" else None
    shell = _local_shell()
    bridge = _local_bridge(shell=shell, journal_path=journal)
    if phase == "running":
        bridge.grant_local_shell(60)
    command = _run_shell("printf started >> started; sleep 30", tmp_path, request_id="request-1")
    await bridge.on_to_device_event(_event(command))
    execution = asyncio.create_task(_execute(bridge))
    if phase == "pending":
        await _wait_for_pending_shell(bridge)
    else:
        # Wait for the marker's content, not just its creation: `>>` opens (and so creates) the
        # file before the write lands, so `exists()` alone can observe it empty.
        for _ in range(200):
            if started.exists() and started.read_text() == expected_runs:
                break
            await asyncio.sleep(0.005)
        else:
            pytest.fail("shell command never finished writing its started marker")
    assert (started.read_text() if started.exists() else None) == expected_runs
    await asyncio.wait_for(bridge.stop(), timeout=3)
    await execution
    # Native shutdown closes the transport as soon as stop returns. No caller-side flush.
    assert transport.await_args is not None, "Stop must deliver the cancellation before closing transport"
    stopped = _response(transport)
    assert stopped.error is not None
    assert ("did not run" if phase == "pending" else "was stopped") in stopped.error
    bridge.close()

    restarted = _local_bridge(shell=_local_shell(), journal_path=journal)
    restarted._recover_interrupted()
    await _handle(restarted, _event(command))
    assert _response(transport).to_content() == stopped.to_content()
    assert restarted.local_status()["shell"]["pending"] is None
    assert (started.read_text() if started.exists() else None) == expected_runs
    restarted.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["offline", "unexpected", "stalled", "sender_busy"])
async def test_stop_preserves_undelivered_cancellation_when_delivery_fails(
    transport: AsyncMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Stop stays bounded even if delivery is already blocked, and restart delivers without executing."""
    monkeypatch.setattr("mindroom.desktop.bridge._STOP_DELIVERY_TIMEOUT_SECONDS", 0.05)
    journal = tmp_path / "commands.sqlite3"
    bridge = _local_bridge(shell=_local_shell(), journal_path=journal)
    command = _run_shell(PRIVATE_COMMAND, tmp_path, request_id="request-1")
    await bridge.on_to_device_event(_event(command))
    execution = asyncio.create_task(_execute(bridge))
    await _wait_for_pending_shell(bridge)
    sending = asyncio.Event()

    async def failed_send(*_args: object, **_kwargs: object) -> None:
        sending.set()
        if failure == "offline":
            message = "Offline"
            raise OlmToDeviceError(message)
        if failure == "unexpected":
            message = "Unexpected encrypted delivery failure"
            raise RuntimeError(message)
        await asyncio.Event().wait()

    transport.side_effect = failed_send
    sender = None
    if failure == "sender_busy":
        await bridge.on_to_device_event(_event(_command("status", request_id="status", sequence=2)))
        await bridge._execute_pending(shell_starts=False)
        sender = asyncio.create_task(bridge._deliver_pending())
        await asyncio.wait_for(sending.wait(), 1)
    try:
        await asyncio.wait_for(bridge.stop(), 1)
        await execution
        assert sending.is_set(), "Shutdown must attempt delivery"
        assert not (tmp_path / "marker").exists()
    finally:
        if sender is not None:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        bridge.close()

    transport.side_effect = None
    transport.reset_mock()
    restarted = _local_bridge(shell=_local_shell(), journal_path=journal)
    try:
        restarted._recover_interrupted()
        await restarted._deliver_pending()
        replies = [DesktopResponse.from_content(call.kwargs["content"]) for call in transport.await_args_list]
        cancellation = next(reply for reply in replies if reply.request_id == command.request_id)
        assert "did not run" in (cancellation.error or "")
        assert not (tmp_path / "marker").exists()
        assert not restarted._journal._pending_responses()
    finally:
        restarted.close()


@pytest.mark.asyncio
async def test_other_callers_see_shell_state_without_pending_command(transport: AsyncMock, tmp_path: Path) -> None:
    """Remote status and receipts expose no pending command text to another allowed caller."""
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    command = _command(
        "run_shell",
        parameters={"command": PRIVATE_COMMAND, "cwd": str(tmp_path), "shell_protocol": DESKTOP_SHELL_PROTOCOL_VERSION},
    )
    await bridge.on_to_device_event(_event(command))
    execution = asyncio.create_task(_execute(bridge))
    pending = await _wait_for_pending_shell(bridge)
    receipt = _command(
        "request_status",
        request_id="query",
        sequence=2,
        requester_id=BOB,
        parameters={"request_id": "request-1"},
    )
    await bridge.on_to_device_event(_event(receipt))
    await bridge._deliver_pending()
    assert _response(transport).result == {"request_id": "request-1", "state": "not_found"}
    # Shell starts wait for approval in their own lane, so status still runs while this request is pending.
    await _handle(bridge, _event(_command("status", request_id="status", sequence=3, requester_id=BOB)))
    status = _response(transport)
    assert status.result["bridge"]["shell"] == {
        "enabled": True,
        "pending": True,
        "auto_approve_remaining_seconds": 0,
        "auto_approve_until_revoked": False,
        "active_request_id": None,
        "handles": [],
    }
    assert "private-shell-text" not in json.dumps(status.to_content())
    assert pending["command"] == PRIVATE_COMMAND
    bridge.decide_local_shell(str(pending["approval_id"]), approved=False, auto_approve_seconds=0)
    await execution
    assert not (tmp_path / "marker").exists()
    bridge.close()


_APP_INPUTS = [
    ("click", {"x": 100, "y": 200, "button": "left"}),
    ("double_click", {"x": 100, "y": 200, "button": "left"}),
    ("hover", {"x": 100, "y": 200}),
    ("drag", {"start_x": 100, "start_y": 200, "end_x": 400, "end_y": 500, "duration_ms": 500}),
    ("scroll", {"direction": "down", "pages": 1}),
    ("type_text", {"text": "a"}),
    ("keypress", {"keys": ["enter"]}),
    ("click_element", {"element_index": 0}),
    ("set_value", {"element_index": 0, "value": "a"}),
    ("scroll_element", {"element_index": 0, "direction": "down", "pages": 1}),
    ("perform_action", {"element_index": 0, "action_name": "AXPress"}),
]


def _control_shell_bridge(provider: FakeProvider, shell: DesktopShell) -> DesktopBridge:
    """Build a bridge with a live control lease and shell requests, as a Mac with both enabled runs."""
    return DesktopBridge(
        client=object(),
        provider=provider,
        policy=replace(_policy(allow_control=True), shell_enabled=True),
        shell=shell,
        clock=lambda: NOW_SECONDS,
    )


def _app_input(action: str, parameters: dict[str, object], *, sequence: int) -> DesktopCommand:
    return _command(
        action,
        request_id=f"{action}-{sequence}",
        sequence=sequence,
        parameters={"app": APP_ID, "state_id": "state-1", **parameters},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "parameters"), _APP_INPUTS)
async def test_app_input_is_refused_while_a_shell_command_awaits_approval(
    transport: AsyncMock,
    tmp_path: Path,
    action: str,
    parameters: dict[str, object],
) -> None:
    """Agent input could press the approval card's buttons or answer the terminal prompt, so it waits its turn."""
    provider = FakeProvider()
    bridge = _control_shell_bridge(provider, _local_shell())
    await bridge.on_to_device_event(_event(_run_shell(PRIVATE_COMMAND, tmp_path, expires_at_ms=120_000)))
    shell_lane = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    pending = await _wait_for_pending_shell(bridge)
    await _handle(bridge, _event(_app_input(action, parameters, sequence=2)))
    refused = _response(transport)
    assert not refused.ok
    assert "waiting for local approval" in str(refused.error)
    assert provider.calls == []
    bridge.decide_local_shell(str(pending["approval_id"]), approved=False, auto_approve_seconds=0)
    await shell_lane
    await _handle(bridge, _event(_app_input(action, parameters, sequence=3)))
    assert _response(transport).ok
    assert provider.calls[0][0] == action
    assert not (tmp_path / "marker").exists()
    bridge.close()


@dataclass
class _BlockingClickProvider(FakeProvider):
    """Hold one click inside the provider until the test releases it."""

    started: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    def click(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        button: str,
        **_extra: object,
    ) -> None:
        """Block like slow activation and input posting do on a real Mac."""
        self.started.set()
        assert self.release.wait(5)
        super().click(
            destination=destination,
            x=x,
            y=y,
            button=button,
        )


@pytest.mark.asyncio
async def test_launch_and_browser_control_are_interlocked_with_shell_approval(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """No app launch or browser mutation runs while a local shell approval is live, but reads stay available."""
    provider, browser = FakeProvider(), FakeBrowserProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=replace(_policy(allow_control=True, browser_enabled=True), shell_enabled=True),
        shell=_local_shell(),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )
    await bridge.on_to_device_event(_event(_run_shell(PRIVATE_COMMAND, tmp_path)))
    shell_lane = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    pending = await _wait_for_pending_shell(bridge)
    launch = _command("launch_app", request_id="launch", sequence=2)
    focus = _command(
        "browser_control",
        request_id="focus",
        sequence=3,
        parameters={"browser_action": "focus", "browser_parameters": {"targetId": "tab-1"}},
    )
    for command in (launch, focus):
        await _handle(bridge, _event(command))
        response = _response(transport)
        assert not response.ok
        assert "waiting for local approval" in str(response.error)
    assert provider.calls == browser.calls == []
    await _send(bridge, "browser_observe", 4, browser_action="tabs", browser_parameters={})
    assert _response(transport).ok
    assert browser.calls == [("tabs", {})]
    bridge.decide_local_shell(str(pending["approval_id"]), approved=False, auto_approve_seconds=0)
    await shell_lane
    for sequence, command in enumerate((launch, focus), 5):
        await _handle(bridge, _event(replace(command, sequence=sequence, request_id=f"after-{sequence}")))
        assert _response(transport).ok
    assert provider.calls[0] == ("launch_app", APP_ID)
    assert browser.calls[-1] == ("focus", {"targetId": "tab-1"})
    bridge.close()


@pytest.mark.asyncio
async def test_shell_approval_is_shown_only_after_app_input_in_progress_finishes(
    transport: AsyncMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request arriving mid-click waits, so the click cannot land on a card that appeared under it."""
    monkeypatch.setattr("mindroom.desktop.shell._AGENT_INPUT_SETTLE_SECONDS", 0.01)
    provider = _BlockingClickProvider()
    bridge = _control_shell_bridge(provider, _local_shell())
    click = _app_input("click", {"x": 100, "y": 200, "button": "left"}, sequence=1)
    bridge._observations.remember(
        replace(STATE, state_id="state-1"),
        click,
        controller_key=bridge._primary_controller_key(),
    )
    await bridge.on_to_device_event(_event(click))
    input_lane = asyncio.create_task(bridge._execute_pending(shell_starts=False))
    try:
        assert await asyncio.to_thread(provider.started.wait, 5)
        run = _run_shell(PRIVATE_COMMAND, tmp_path, sequence=2, expires_at_ms=120_000)
        await bridge.on_to_device_event(_event(run))
        shell_lane = asyncio.create_task(bridge._execute_pending(shell_starts=True))
        for _ in range(20):
            await asyncio.sleep(0.01)
            assert bridge.local_status()["shell"]["pending"] is None
    finally:
        provider.release.set()
    await input_lane
    pending = await _wait_for_pending_shell(bridge)
    assert pending["request_id"] == "run"
    bridge.decide_local_shell(str(pending["approval_id"]), approved=False, auto_approve_seconds=0)
    await shell_lane
    await bridge._deliver_pending()
    assert _response(transport).error == "Shell command denied locally."
    assert provider.calls[0][0] == "click"
    bridge.close()


@pytest.mark.asyncio
async def test_interrupted_shell_command_reports_unknown_outcome_after_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport: AsyncMock,
) -> None:
    """A shell command started before a crash is reported as uncertain and never rerun."""
    journal = tmp_path / "commands.sqlite3"
    shell = _local_shell()
    bridge = _local_bridge(shell=shell, journal_path=journal)
    bridge.grant_local_shell(60)
    command = _command(
        "run_shell",
        parameters={"command": PRIVATE_COMMAND, "cwd": str(tmp_path), "shell_protocol": DESKTOP_SHELL_PROTOCOL_VERSION},
    )
    monkeypatch.setattr(bridge, "_execute_safely", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await _handle(bridge, _event(command))
    bridge.close()

    restarted_shell = _local_shell()
    restarted = _local_bridge(shell=restarted_shell, journal_path=journal)
    restarted.grant_local_shell(60)
    await _handle(restarted, _event(command))
    response = _response(transport)
    assert response.result["action_outcome"] == "unknown"
    assert "do not repeat it automatically" in str(response.result["warning"])
    assert not (tmp_path / "marker").exists()
    restarted.close()


def _without_metrics(result: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in result.items() if key != "metrics"}


async def _check_until_finished(
    bridge: DesktopBridge,
    transport: AsyncMock,
    handle: str,
    *,
    first_sequence: int,
    **parameters: object,
) -> tuple[dict[str, object], int]:
    for sequence in range(first_sequence, first_sequence + 600):
        await _handle(bridge, _event(_handle_command("check_shell", handle, sequence=sequence, **parameters)))
        result = _response(transport).result
        if result["state"] != "running":
            return result, sequence
        await asyncio.sleep(0.01)
    pytest.fail("shell handle never finished")


async def _wait_until_gone(pid: int) -> None:
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return
                await asyncio.sleep(0.01)
    except TimeoutError:
        pytest.fail(f"process {pid} survived")


def _kill_recorded(pid_file: Path) -> None:
    if pid_file.exists() and pid_file.read_text().strip():
        with suppress(ProcessLookupError):
            os.kill(int(pid_file.read_text()), signal.SIGKILL)


@pytest.mark.asyncio
async def test_request_status_recovers_the_reply_of_a_consumed_handle_check(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """A finished check hands its handle over once, and request_status still returns that recorded reply."""
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    bridge.grant_local_shell(60)
    await _handle(bridge, _event(_run_shell("while [ ! -f release ]; do sleep 0.05; done; printf done", tmp_path)))
    handle = _response(transport).result["handle"]
    assert isinstance(handle, str)
    (tmp_path / "release").touch()
    completed, sequence = await _check_until_finished(bridge, transport, handle, first_sequence=2)
    assert completed["state"] == "completed"
    await _handle(bridge, _event(_handle_command("check_shell", handle, sequence=sequence + 1)))
    assert _response(transport).error == "Unknown shell handle."

    query = _command(
        "request_status",
        request_id="query",
        sequence=sequence + 2,
        parameters={"request_id": f"check_shell-{sequence}"},
    )
    await _handle(bridge, _event(query))

    recovered = _response(transport).result
    assert recovered["state"] == "completed"
    assert recovered["response"]["result"] == completed
    assert completed["output"] == "done"
    await bridge.stop()
    bridge.close()


@pytest.mark.asyncio
async def test_other_callers_cannot_kill_a_handle(transport: AsyncMock, tmp_path: Path) -> None:
    """Another allowed requester gets exactly the error reply of a handle that never existed."""
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    bridge.grant_local_shell(60)
    await _handle(bridge, _event(_run_shell("sleep 30", tmp_path)))
    handle = _response(transport).result["handle"]
    assert isinstance(handle, str)
    await _handle(bridge, _event(_handle_command("kill_shell", handle, sequence=2, requester_id=BOB)))
    response = _response(transport)
    assert (response.ok, response.error, _without_metrics(response.result)) == (False, "Unknown shell handle.", {})
    await bridge.stop()
    bridge.close()


@pytest.mark.asyncio
async def test_local_handle_kill_reaches_the_agent_as_killed(transport: AsyncMock, tmp_path: Path) -> None:
    """After the person at the computer kills a handle, the agent's next check reports killed, not unknown."""
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    bridge.grant_local_shell(60)
    await _handle(bridge, _event(_run_shell("printf before; sleep 30", tmp_path)))
    handle = _response(transport).result["handle"]
    assert isinstance(handle, str)
    assert [entry["handle"] for entry in bridge.kill_local_shell_handle(handle)["shell"]["handles"]] == [handle]
    killed, _ = await _check_until_finished(bridge, transport, handle, first_sequence=2)
    assert (killed["state"], killed["exit_code"], killed["output"]) == ("killed", -signal.SIGKILL, "before")
    await bridge.stop()
    bridge.close()


@pytest.mark.parametrize("stop", ["revoke", "stop"])
@pytest.mark.asyncio
async def test_revoke_and_bridge_stop_kill_running_handles(transport: AsyncMock, tmp_path: Path, stop: str) -> None:
    """Handles outlive their inline wait but never local revocation or bridge stop."""
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    bridge.grant_local_shell(60)
    pid_file = tmp_path / "leader.pid"
    try:
        # The leader outlives any wait below, so only a real kill makes it disappear.
        await _handle(bridge, _event(_run_shell(f"echo $$ > {pid_file}; sleep 3600", tmp_path)))
        handle = _response(transport).result["handle"]
        assert isinstance(handle, str)
        leader = int(pid_file.read_text())
        if stop == "revoke":
            assert bridge.revoke_local_shell()["shell"]["handles"] == []
        else:
            await asyncio.wait_for(bridge.stop(), timeout=3)
        await _wait_until_gone(leader)
        if stop == "revoke":
            await _handle(bridge, _event(_handle_command("check_shell", handle, sequence=2)))
            assert _response(transport).error == "Unknown shell handle."
            await bridge.stop()
    finally:
        _kill_recorded(pid_file)
    bridge.close()


@pytest.mark.asyncio
async def test_status_and_handle_controls_do_not_wait_behind_pending_approval(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """Approval can take two minutes, so status, checks, and kills answer while a start is pending."""
    bridge = _local_bridge(shell=_local_shell())
    responses: list[DesktopResponse] = []
    answered = asyncio.Event()

    def record(*_args: object, **kwargs: object) -> None:
        responses.append(DesktopResponse.from_content(kwargs["content"]))
        if len(responses) == 3:
            answered.set()

    transport.side_effect = record
    worker = asyncio.create_task(bridge.run())
    try:
        pending = _run_shell(PRIVATE_COMMAND, tmp_path, request_id="request-1", expires_at_ms=120_000)
        await bridge.on_to_device_event(_event(pending))
        approval = await _wait_for_pending_shell(bridge)
        await bridge.on_to_device_event(_event(_command("status", request_id="status", sequence=2, requester_id=BOB)))
        await bridge.on_to_device_event(_event(_handle_command("check_shell", "shell:00000000", sequence=3)))
        await bridge.on_to_device_event(_event(_handle_command("kill_shell", "shell:00000000", sequence=4)))
        await asyncio.wait_for(answered.wait(), timeout=2)
        assert [response.request_id for response in responses] == ["status", "check_shell-3", "kill_shell-4"]
        assert responses[0].result["bridge"]["shell"]["pending"] is True
        assert bridge.local_status()["shell"]["pending"]["request_id"] == "request-1"
        bridge.decide_local_shell(str(approval["approval_id"]), approved=False, auto_approve_seconds=0)
    finally:
        await bridge.stop()
        await asyncio.wait_for(worker, timeout=2)
    assert not (tmp_path / "marker").exists()
    bridge.close()


@pytest.mark.asyncio
async def test_undeliverable_run_shell_reply_stays_recoverable_until_revoke_and_stop(
    transport: AsyncMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """request_status returns the first page of an undeliverable run_shell; revoke drops its handle and stop its spool."""
    monkeypatch.setattr(
        "mindroom.desktop.shell_actions.upload_encrypted_media",
        AsyncMock(side_effect=DesktopMediaError("Matrix media upload failed: offline")),
    )
    (tmp_path / "log").write_bytes(b"".join(f"line {number:05}\n".encode() for number in range(9_000)))
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    bridge.grant_local_shell(60)
    await _handle(bridge, _event(_run_shell("cat log", tmp_path)))
    first = _response(transport)
    handle = first.result["handle"]
    assert isinstance(handle, str)
    spool = Path(str(shell._directory))
    await _handle(
        bridge,
        _event(_command("request_status", request_id="query", sequence=2, parameters={"request_id": "run"})),
    )
    assert _response(transport).result["response"] == first.to_content()
    assert bridge.revoke_local_shell()["shell"]["handles"] == []
    await _handle(
        bridge,
        _event(_handle_command("check_shell", handle, sequence=3, offset=first.result["next_offset"])),
    )
    assert _response(transport).error == "Unknown shell handle."
    await bridge.stop()
    assert not spool.exists()
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("transport")
async def test_bridge_stop_during_a_stalled_output_upload_returns_within_the_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop drains the in-flight reply, and a stalled upload bounds that drain instead of hanging it."""
    started, released = _stall_output_uploads(monkeypatch)
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    bridge.grant_local_shell(60)
    worker = asyncio.create_task(bridge.run())
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(_LARGE_OUTPUT)}"
    await bridge.on_to_device_event(_event(_run_shell(command, tmp_path)))
    await asyncio.wait_for(started.wait(), timeout=3)
    await asyncio.wait_for(bridge.stop(), timeout=2)
    await asyncio.wait_for(worker, timeout=2)
    _assert_upload_fallback(bridge._journal.get("run").response.result)
    assert [output.closed for output in released] == [True]
    bridge.close()


def _inline_content_bytes(command: DesktopCommand, output: str) -> int:
    """Size the exact completed reply shape the bridge measures, with the metrics room it reserves."""
    result: dict[str, object] = {
        "state": "completed",
        "handle": None,
        "exit_code": 0,
        "output": output,
        "output_bytes": len(output.encode()),
        "output_truncated": False,
        "output_attachment": None,
        "output_start": 0,
        "next_offset": len(output.encode()),
        "stderr": "",
        "stderr_bytes": 0,
        "stderr_truncated": False,
        "stderr_attachment": None,
        "stderr_start": 0,
        "stderr_next_offset": 0,
        "metrics": _WIDEST_METRICS,
    }
    return DesktopResponse(
        request_id=command.request_id,
        session_id=command.session_id,
        ok=True,
        result=result,
    ).content_bytes()


def _largest_inline_count(command: DesktopCommand, character: str) -> int:
    count = (MAX_INLINE_RESPONSE_BYTES - _inline_content_bytes(command, "")) // len(json.dumps(character))
    while _inline_content_bytes(command, character * (count + 1)) <= MAX_INLINE_RESPONSE_BYTES:
        count += 1
    while _inline_content_bytes(command, character * count) > MAX_INLINE_RESPONSE_BYTES:
        count -= 1
    return count


@pytest.mark.parametrize("character", ["\x01", "€", "😀"], ids=["control", "bmp", "astral"])
@pytest.mark.asyncio
async def test_worst_case_escaped_output_is_inline_only_while_the_encrypted_reply_fits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    character: str,
) -> None:
    """Measured through real Olm encryption, the largest inline reply and its receipt stay one to-device message."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_args: True)
    uploaded: list[bytes] = []

    async def upload(_client: object, content: bytes, *, content_type: str, filename: str) -> nio.UploadResponse:
        del content_type, filename
        uploaded.append(content)
        return nio.UploadResponse("mxc://example.org/shell-output")

    monkeypatch.setattr("mindroom.desktop.media.upload_media_bytes", upload)
    desktop_user = "@" + "d" * 240 + ":example.org"
    controller_user = "@" + "c" * 240 + ":example.org"
    async with olm_transport(sender=desktop_user, recipient=controller_user) as (client, peer, requests, _):
        assert peer.olm is not None
        controller = PinnedMatrixDevice(controller_user, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        shell = _local_shell()
        bridge = DesktopBridge(
            client=client,
            provider=None,
            policy=replace(_policy(), controller=controller, allowed_app_ids=frozenset(), shell_enabled=True),
            shell=shell,
            clock=lambda: NOW_SECONDS,
        )
        bridge.grant_local_shell(60)
        inline_id, attached_id = "i" * _MAX_PROTOCOL_IDENTIFIER_LENGTH, "a" * _MAX_PROTOCOL_IDENTIFIER_LENGTH
        probe = replace(
            _run_shell("true", tmp_path, request_id=inline_id, expires_at_ms=120_000),
            session_id=_LONGEST_SESSION_ID,
        )
        count = _largest_inline_count(probe, character)
        results = []
        for sequence, (request_id, repeat) in enumerate(((inline_id, count), (attached_id, count + 1)), start=1):
            script = f"import sys; sys.stdout.buffer.write(({character!r} * {repeat}).encode())"
            command = _run_shell(
                f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}",
                tmp_path,
                request_id=request_id,
                sequence=sequence,
                timeout_seconds=30,
                expires_at_ms=120_000,
            )
            await bridge.on_to_device_event(_event(replace(command, session_id=_LONGEST_SESSION_ID)))
            await _execute(bridge)
            await bridge._deliver_pending()
            body = requests[-1]["body"]
            assert "/sendToDevice/m.room.encrypted/" in requests[-1]["path"]
            assert len(json.dumps(body, separators=(",", ":")).encode()) <= _MAX_TO_DEVICE_BYTES
            recorded = bridge._journal.get(request_id).response
            assert recorded.content_bytes() <= MAX_INLINE_RESPONSE_BYTES
            results.append(recorded.result)
        receipt = _command(
            "request_status",
            request_id="q" * _MAX_PROTOCOL_IDENTIFIER_LENGTH,
            session_id=_LONGEST_SESSION_ID,
            sequence=3,
            parameters={"request_id": inline_id},
        )
        await bridge.on_to_device_event(_event(receipt))
        await bridge._deliver_pending()
        assert len(json.dumps(requests[-1]["body"], separators=(",", ":")).encode()) <= _MAX_TO_DEVICE_BYTES
        await bridge.stop()
        bridge.close()

    inline, attached = results
    assert (inline["output"], inline["output_attachment"]) == (character * count, None)
    assert attached["output"] == ""
    media = EncryptedDesktopMedia.from_content(attached["output_attachment"], kind="output_attachment")
    download = AsyncMock(spec=nio.AsyncClient)
    download.download.return_value = nio.DownloadResponse(uploaded[0], "application/octet-stream", None)
    assert await download_encrypted_media(download, media, timeout_seconds=1) == (character * (count + 1)).encode()


@pytest.mark.asyncio
async def test_bridge_without_apps_never_starts_gui_event_pump(
    transport: AsyncMock,
    selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Folder-only runs must work headless, without Cocoa or other GUI calls."""

    async def forbidden_pump() -> None:
        pytest.fail("GUI event pump started without application access")

    monkeypatch.setattr("mindroom.desktop.bridge._run_macos_application_events", forbidden_pump)
    bridge = _local_bridge(filesystem=DesktopFilesystem((selected_root,)))
    responded = asyncio.Event()
    transport.side_effect = lambda *_args, **_kwargs: responded.set()
    worker = asyncio.create_task(bridge.run())
    try:
        await bridge.on_to_device_event(_event(_command("list_folders")))
        await asyncio.wait_for(responded.wait(), timeout=1)
        assert _response(transport).ok
    finally:
        await bridge.stop()
        await asyncio.wait_for(worker, timeout=1)
        bridge.close()


def test_local_capabilities_require_matching_policy_and_providers(selected_root: Path) -> None:
    """Every enabled capability needs its own provider."""
    files = DesktopFilesystem((selected_root,))
    no_gui = replace(_policy(), allowed_app_ids=frozenset(), allowed_file_roots=(selected_root,))
    for arguments, message in (
        ({"provider": FakeProvider(), "policy": no_gui, "filesystem": files}, "GUI provider"),
        ({"provider": None, "policy": no_gui}, "filesystem provider"),
        ({"provider": None, "policy": replace(no_gui, shell_enabled=True), "filesystem": files}, "shell provider"),
        ({"provider": FakeProvider(), "policy": _policy(), "shell": _local_shell()}, "shell provider"),
    ):
        with pytest.raises(ValueError, match=message):
            DesktopBridge(client=object(), **arguments)
    files.close()


@pytest.mark.asyncio
async def test_local_shell_controls_require_enabled_running_shell() -> None:
    """Local decisions and grants need an enabled shell on a bridge that is still accepting work."""
    gui_only = DesktopBridge(client=object(), provider=FakeProvider(), policy=_policy(), clock=lambda: NOW_SECONDS)
    for control in (
        lambda: gui_only.decide_local_shell("approval:1", approved=True, auto_approve_seconds=0),
        lambda: gui_only.grant_local_shell(60),
    ):
        with pytest.raises(ValueError, match="shell access is disabled"):
            control()
    with pytest.raises(ValueError, match="shell access is disabled"):
        gui_only.revoke_local_shell()
    with pytest.raises(ValueError, match="shell access is disabled"):
        gui_only.kill_local_shell_handle("shell:1")
    assert gui_only.local_status()["shell"] == {
        "enabled": False,
        "pending": None,
        "auto_approve_remaining_seconds": 0,
        "auto_approve_until_revoked": False,
        "active_request_id": None,
        "handles": [],
    }
    gui_only.close()
    bridge = _local_bridge(shell=_local_shell())
    assert bridge.grant_local_shell(60)["shell"]["auto_approve_remaining_seconds"] == 60
    assert bridge.grant_local_shell(until_revoked=True)["shell"]["auto_approve_until_revoked"] is True
    revoked = bridge.revoke_local_shell()["shell"]
    assert (revoked["auto_approve_remaining_seconds"], revoked["auto_approve_until_revoked"]) == (0, False)
    with pytest.raises(DesktopShellError, match="Unknown shell handle"):
        bridge.kill_local_shell_handle("shell:missing")
    await bridge.stop()
    with pytest.raises(ValueError, match="stopping"):
        bridge.grant_local_shell(60)
    bridge.close()


@pytest.fixture
def macos_event_pump(monkeypatch: pytest.MonkeyPatch, quartz: SimpleNamespace) -> SimpleNamespace:
    """Provide a fake CF turn and a windowless AppKit queue without consulting the host session."""
    cf = Mock()
    app = SimpleNamespace(
        activationPolicy=Mock(return_value=0),
        isRunning=lambda: False,
        nextEventMatchingMask_untilDate_inMode_dequeue_=Mock(return_value=None),
        sendEvent_=Mock(),
    )

    def set_policy(policy: int) -> bool:
        app.activationPolicy.return_value = policy
        return True

    app.setActivationPolicy_ = Mock(side_effect=set_policy)
    create_application = Mock(return_value=app)
    appkit = SimpleNamespace(
        NSApp=lambda: app if create_application.called else None,
        NSApplication=SimpleNamespace(sharedApplication=create_application),
        NSApplicationActivationPolicyProhibited=2,
        NSScreen=SimpleNamespace(screens=Mock()),
        NSEventMaskAppKitDefined=8192,
        NSEventSubtypeScreenChanged=8,
    )
    quartz.CGSessionCopyCurrentDictionary = Mock(return_value={"session": True})
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "objc", SimpleNamespace(autorelease_pool=nullcontext))
    monkeypatch.setitem(
        sys.modules,
        "CoreFoundation",
        SimpleNamespace(CFRunLoopRunInMode=cf, kCFRunLoopDefaultMode="default"),
    )
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(
        sys.modules,
        "Foundation",
        SimpleNamespace(NSDate=SimpleNamespace(distantPast=lambda: "past"), NSDefaultRunLoopMode="default"),
    )
    return SimpleNamespace(cf=cf, app=app, appkit=appkit)


@pytest.mark.asyncio
async def test_macos_event_pump_refreshes_a_stale_worker_display_mode(
    macos_event_pump: SimpleNamespace,
    quartz: SimpleNamespace,
) -> None:
    """Quartz still refuses missing modes until a bounded main-thread turn refreshes them."""
    app = macos_event_pump.app
    appkit = macos_event_pump.appkit
    wait_for_turn = asyncio.Event()
    polls: list[int] = []

    def pump(*_args: object) -> None:
        polls.append(0)
        wait_for_turn.set()

    screen_changed = SimpleNamespace(subtype=lambda: appkit.NSEventSubtypeScreenChanged)
    unrelated = SimpleNamespace(subtype=lambda: -1)
    events = iter([unrelated] * 8 + [screen_changed])

    def next_event(mask: int, until: str, mode: str, dequeue: bool) -> object:
        assert threading.current_thread() is threading.main_thread()
        assert app.activationPolicy() == appkit.NSApplicationActivationPolicyProhibited
        assert (mask, until, mode, dequeue) == (appkit.NSEventMaskAppKitDefined, "past", "default", True)
        polls[-1] += 1
        event = next(events, None)
        if event is screen_changed:
            quartz.CGDisplayCopyDisplayMode = lambda display: display
        return event

    macos_event_pump.cf.side_effect = pump
    quartz.CGGetActiveDisplayList = lambda *_: (0, (1,), 1)
    task = asyncio.create_task(_run_macos_application_events())
    try:
        await asyncio.wait_for(wait_for_turn.wait(), timeout=1)
        baseline = await asyncio.to_thread(macos_displays)
        quartz.CGGetActiveDisplayList = lambda *_: (0, (1, 2), 2)
        quartz.CGDisplayCopyDisplayMode = lambda display: display if display == 1 else None
        with pytest.raises(DisplayMappingError, match="mode is unavailable"):
            await asyncio.to_thread(macos_displays)

        app.nextEventMatchingMask_untilDate_inMode_dequeue_.side_effect = next_event
        for _ in range(2):
            wait_for_turn.clear()
            await asyncio.wait_for(wait_for_turn.wait(), timeout=1)
        primary, added = await asyncio.to_thread(macos_displays)
        assert (primary, added.pixel_width, added.pixel_height) == (baseline[0], 3840, 2160)
        assert max(polls) == 8
        app.sendEvent_.assert_called_once_with(screen_changed)
        app.setActivationPolicy_.assert_called_once_with(appkit.NSApplicationActivationPolicyProhibited)
        appkit.NSScreen.screens.assert_called_once()
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", ["headless", "host_owned", "init_failure"])
async def test_macos_event_pump_keeps_shell_available_without_appkit_refresh(
    transport: AsyncMock,
    macos_event_pump: SimpleNamespace,
    quartz: SimpleNamespace,
    tmp_path: Path,
    unavailable: str,
) -> None:
    """A GUI provider does not require taking over a host app or starting AppKit headless."""
    app = macos_event_pump.app
    appkit = macos_event_pump.appkit
    if unavailable == "headless":
        quartz.CGSessionCopyCurrentDictionary.return_value = None
    elif unavailable == "host_owned":
        appkit.NSApp = lambda: app  # An existing foreground host must stay as it is.
    else:
        appkit.NSApplication.sharedApplication.side_effect = RuntimeError("AppKit could not initialize")

    bridge = DesktopBridge(
        object(),
        FakeProvider(),
        replace(_policy(), shell_enabled=True),
        shell=_local_shell(),
        clock=lambda: NOW_SECONDS,
    )
    bridge.grant_local_shell(60)
    responded = asyncio.Event()
    transport.side_effect = lambda *_args, **_kwargs: responded.set()
    worker = asyncio.create_task(bridge.run())
    try:
        await bridge.on_to_device_event(_event(_run_shell("printf ok", tmp_path)))
        await asyncio.wait_for(responded.wait(), timeout=1)
        assert _response(transport).result["output"] == "ok"
        macos_event_pump.cf.assert_called()
        app.nextEventMatchingMask_untilDate_inMode_dequeue_.assert_not_called()
        app.setActivationPolicy_.assert_not_called()
        if unavailable != "init_failure":
            appkit.NSApplication.sharedApplication.assert_not_called()
    finally:
        await bridge.stop()
        await asyncio.wait_for(worker, timeout=1)
        bridge.close()


@pytest.mark.asyncio
async def test_bridge_refreshes_macos_apps_during_worker_launch(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    macos_event_pump: SimpleNamespace,
) -> None:
    """A background-launched app becomes visible while native work waits without requesting activation."""
    launch_requested = threading.Event()
    launch_published = threading.Event()
    activation_requested = threading.Event()
    activates_flags: list[bool] = []
    application = SimpleNamespace(
        bundleIdentifier=lambda: APP_ID,
        localizedName=lambda: "Editor",
        isActive=lambda: False,
        activateWithOptions_=lambda _options: activation_requested.set() or True,
    )

    def open_app(_url: object, _config: object, handler: object) -> None:
        launch_requested.set()
        assert callable(handler)
        handler(None, None)

    workspace = SimpleNamespace(
        runningApplications=lambda: [application] if launch_published.is_set() else [],
        URLForApplicationWithBundleIdentifier_=lambda _app_id: "file:///Applications/Editor.app",
        openApplicationAtURL_configuration_completionHandler_=open_app,
    )
    open_config = SimpleNamespace(
        setActivates_=activates_flags.append,
        setHides_=lambda _v: None,
        setCreatesNewApplicationInstance_=lambda _v: None,
    )

    def pump(mode: str, seconds: float, _return_after_source: bool) -> None:
        assert threading.current_thread() is threading.main_thread()
        assert mode == "default"
        assert 0 <= seconds <= 0.01
        if launch_requested.is_set():
            launch_published.set()

    macos_event_pump.cf.side_effect = pump
    macos_event_pump.appkit.NSWorkspace = SimpleNamespace(sharedWorkspace=lambda: workspace)
    macos_event_pump.appkit.NSWorkspaceOpenConfiguration = SimpleNamespace(configuration=lambda: open_config)
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace())
    monkeypatch.setattr("mindroom.desktop.accessibility._LAUNCH_ATTEMPTS", 6)
    backend = _MacAccessibilityBackend(frozenset({APP_ID}), lambda: (1920, 1080))
    provider = FakeProvider()
    monkeypatch.setattr(provider, "launch_app", backend.launch_app)
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    responded = asyncio.Event()
    transport.side_effect = lambda *_args, **_kwargs: responded.set()
    worker = asyncio.create_task(bridge.run())
    try:
        await bridge.on_to_device_event(_event(_command("launch_app")))
        await asyncio.wait_for(responded.wait(), timeout=2)
        assert _response(transport).ok
        assert _response(transport).result.get("action_completed") is True
        assert backend.list_apps() == [DesktopApp(APP_ID, "Editor", True)]
        assert launch_published.is_set()
        assert activates_flags == [False]
        assert not activation_requested.is_set()
    finally:
        await bridge.stop()
        await asyncio.wait_for(worker, timeout=1)
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["stop", "cancel", "worker_failure"])
async def test_bridge_stops_macos_event_pump_with_workers(
    monkeypatch: pytest.MonkeyPatch,
    macos_event_pump: SimpleNamespace,
    shutdown: str,
) -> None:
    """No Cocoa callback continues after normal, cancelled, or failed bridge exit."""
    pumped = asyncio.Event()

    async def fail_worker(_bridge: DesktopBridge) -> None:
        await pumped.wait()
        msg = "worker failed"
        raise RuntimeError(msg)

    macos_event_pump.cf.side_effect = lambda *_: pumped.set()
    if shutdown == "worker_failure":
        monkeypatch.setattr(DesktopBridge, "_deliver_loop", fail_worker)
    bridge = DesktopBridge(object(), FakeProvider(), _policy(), clock=lambda: NOW_SECONDS)
    worker = asyncio.create_task(bridge.run())
    try:
        await asyncio.wait_for(pumped.wait(), timeout=1)
        if shutdown == "stop":
            await bridge.stop()
            await asyncio.wait_for(worker, timeout=1)
        elif shutdown == "cancel":
            worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker
        else:
            with pytest.raises(ExceptionGroup) as exc_info:
                await worker
            assert [str(error) for error in exc_info.value.exceptions] == ["worker failed"]
        appkit_poll = macos_event_pump.app.nextEventMatchingMask_untilDate_inMode_dequeue_
        final_ticks = (macos_event_pump.cf.call_count, appkit_poll.call_count)
        assert final_ticks[0] == final_ticks[1] > 0
        await asyncio.sleep(0.1)
        assert (macos_event_pump.cf.call_count, appkit_poll.call_count) == final_ticks
        if shutdown == "stop":
            pumped.clear()
            restart = asyncio.create_task(_run_macos_application_events())
            try:
                await asyncio.wait_for(pumped.wait(), timeout=1)
                assert appkit_poll.call_count == final_ticks[1] + 1
            finally:
                restart.cancel()
                with suppress(asyncio.CancelledError):
                    await restart
            macos_event_pump.appkit.NSApplication.sharedApplication.assert_called_once()
            macos_event_pump.app.setActivationPolicy_.assert_called_once()
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        bridge.close()


@pytest.mark.asyncio
async def test_bridge_runs_without_cocoa_on_other_platforms(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Portable desktop actions and shutdown do not require macOS frameworks."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "CoreFoundation", None)
    monkeypatch.setitem(sys.modules, "AppKit", None)
    bridge = DesktopBridge(object(), FakeProvider(), _policy(), clock=lambda: NOW_SECONDS)
    responded = asyncio.Event()
    transport.side_effect = lambda *_args, **_kwargs: responded.set()
    worker = asyncio.create_task(bridge.run())
    try:
        await bridge.on_to_device_event(_event(_command("list_apps")))
        await asyncio.wait_for(responded.wait(), timeout=1)
        assert _response(transport).result["apps"] == [{"id": APP_ID, "name": "Editor", "running": True}]
    finally:
        await bridge.stop()
        await asyncio.wait_for(worker, timeout=1)
        bridge.close()


@pytest.mark.asyncio
async def test_macos_application_events_reject_background_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker event loop cannot silently pump the wrong Cocoa run loop."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "CoreFoundation", None)
    with pytest.raises(RuntimeError, match="main thread"):
        await asyncio.to_thread(asyncio.run, _run_macos_application_events())


@pytest.mark.asyncio
async def test_request_status_reports_queued_work_without_executing_it(transport: AsyncMock) -> None:
    """Recovery queries bypass a blocked action executor without repeating work."""
    provider = FakeProvider()
    bridge = DesktopBridge(object(), provider, _policy(), clock=lambda: NOW_SECONDS)
    bridge._journal._max_entries = 1
    await bridge.on_to_device_event(_event(_command()))
    query = _command("request_status", request_id="query", sequence=2, parameters={"request_id": "request-1"})
    await bridge.on_to_device_event(_event(query))
    await bridge._deliver_pending()
    assert _response(transport).result == {"request_id": "request-1", "state": "queued"}
    assert provider.calls == []


@pytest.mark.asyncio
async def test_request_status_restores_completed_result_for_original_caller(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """A new command session can recover its caller's persisted outcome."""
    provider = FakeProvider()
    path = tmp_path / "commands.sqlite3"
    bridge = DesktopBridge(object(), provider, _policy(), clock=lambda: NOW_SECONDS, journal_path=path)
    await _handle(bridge, _event(_command("status")))
    original = _response(transport)
    bridge.close()
    bridge = DesktopBridge(object(), provider, _policy(), clock=lambda: NOW_SECONDS, journal_path=path)
    query = replace(
        _command("request_status", request_id="query", sequence=2, parameters={"request_id": "request-1"}),
        session_id="recovery-session",
    )
    bridge._journal._max_entries = 1
    await bridge.on_to_device_event(_event(query))
    await bridge._deliver_pending()
    result = _response(transport).result
    assert result == {"request_id": "request-1", "state": "completed", "response": original.to_content()}
    assert provider.calls == [("status", None)]
    bridge.close()


@pytest.mark.asyncio
async def test_request_status_hides_another_allowed_callers_receipt(transport: AsyncMock) -> None:
    """Being allowlisted does not grant access to another caller's result."""
    policy = replace(_policy(), allowed_requester_ids=frozenset({"@alice:example.org", "@bob:example.org"}))
    bridge = DesktopBridge(object(), FakeProvider(), policy, clock=lambda: NOW_SECONDS)
    await bridge.on_to_device_event(_event(_command()))
    query = _command(
        "request_status",
        request_id="query",
        sequence=2,
        requester_id="@bob:example.org",
        parameters={"request_id": "request-1"},
    )
    await bridge.on_to_device_event(_event(query))
    await bridge._deliver_pending()
    assert _response(transport).result == {"request_id": "request-1", "state": "not_found"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "parameters"),
    [
        ("double_click", {"x": 100, "y": 200, "button": "left"}),
        ("hover", {"x": 100, "y": 200}),
        ("drag", {"start_x": 100, "start_y": 200, "end_x": 400, "end_y": 500, "duration_ms": 500}),
        ("keypress", {"keys": ["command", "a"]}),
    ],
)
async def test_extended_inputs_keep_app_state_and_local_lease(
    transport: AsyncMock,
    action: str,
    parameters: dict[str, object],
) -> None:
    """New inputs use the same state-bound execution and fresh observation path."""
    provider = FakeProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    await _handle(
        bridge,
        _event(
            _command(
                action,
                parameters={
                    "app": APP_ID,
                    "state_id": "state-1",
                    "observation": "tree",
                    **parameters,
                },
            ),
        ),
    )
    assert _response(transport).ok
    assert provider.calls[0][0] == action
    assert provider.calls[-1] == ("get_app_state", APP_ID)
    assert _response(transport).screenshot is None


@pytest.mark.asyncio
async def test_observe_only_bridge_returns_state_and_window_screenshot(transport: AsyncMock) -> None:
    """Observation returns semantic state and captures only that app window."""
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)

    await _handle(bridge, _event(_command()))

    response = _response(transport)
    assert response.ok
    assert response.screenshot == MEDIA
    assert response.result["state"] == STATE.to_result()
    assert response.result["capture"] == WINDOW.to_result()
    assert response.result["image"] == {"width": 800, "height": 600}
    assert provider.calls == [("get_app_state", APP_ID), ("screenshot", (APP_ID, "state-1"))]


@pytest.mark.asyncio
async def test_bridge_rejects_command_from_unpinned_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge wiring drops a valid command unless its Olm sender matches the exact controller pin."""
    provider = FakeProvider()
    send = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_args: False)
    monkeypatch.setattr("mindroom.desktop.bridge.send_encrypted_to_device", send)
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)

    await _handle(bridge, _event(_command()))

    assert provider.calls == []
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_apps_and_status_expose_only_coarse_local_authority(transport: AsyncMock) -> None:
    """The agent can discover allowed apps and local mode without a screenshot."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(bridge, _event(_command("list_apps")))
    assert _response(transport).result["apps"] == [DesktopApp(APP_ID, "Editor", True).to_result()]

    await _handle(bridge, _event(_command("status", request_id="request-2", sequence=2)))
    assert _response(transport).result["bridge"] == {
        "gui_mode": "control",
        "control_available": True,
        "control_scope": "saved_apps",
        "allowed_app_count": 1,
        "browser_enabled": False,
        "gui_available": True,
        "gui_permissions_ready": True,
        "file_roots": [],
        "file_roots_truncated": False,
        "shell": {
            "enabled": False,
            "pending": False,
            "auto_approve_remaining_seconds": 0,
            "auto_approve_until_revoked": False,
            "active_request_id": None,
            "handles": [],
        },
        "control_lease_expires_at_ms": 20_000,
        "version": __version__,
        "observation_modes": ["tree", "screenshot", "both", "none"],
        "max_settle_ms": 2000,
        "batch_max_steps": 10,
        "durable_commands": True,
        "escape_kill_switch_armed": False,
    }


@pytest.mark.asyncio
async def test_status_names_gui_mode_so_shell_access_never_reads_as_read_only(transport: AsyncMock) -> None:
    """Observe-only describes only app control; live shell auto-approval is reported beside it."""
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    bridge.grant_local_shell(60)
    await _handle(bridge, _event(_command("status")))
    for status in (_response(transport).result["bridge"], bridge.local_status()):
        assert "mode" not in status
        assert status["gui_mode"] == "observe_only"
        assert status["shell"]["auto_approve_remaining_seconds"] > 0
    await bridge.stop()
    assert bridge.local_status()["gui_mode"] == "stopped"
    bridge.close()


@pytest.mark.asyncio
async def test_launch_app_requires_control_and_returns_fresh_state(transport: AsyncMock) -> None:
    """Launching stays behind the local lease and returns state bound to the resulting app window."""
    provider = FakeProvider()
    observe_bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(observe_bridge, _event(_command("launch_app")))

    assert _response(transport).error == "Desktop control is disabled; this bridge is observe-only."
    assert provider.calls == []
    transport.reset_mock()
    control_bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(control_bridge, _event(_command("launch_app")))

    response = _response(transport)
    assert response.ok
    assert response.result["state"] == STATE.to_result()
    assert provider.calls == [
        ("launch_app", APP_ID),
        ("get_app_state", APP_ID),
        ("screenshot", (APP_ID, "state-1")),
    ]


@pytest.mark.asyncio
async def test_browser_observation_uses_optional_provider_without_control_lease(transport: AsyncMock) -> None:
    """Tabs and accessibility snapshots remain available in observe-only mode."""
    browser = FakeBrowserProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )
    command = _command(
        "browser_observe",
        parameters={"browser_action": "snapshot", "browser_parameters": {}},
    )

    await _handle(bridge, _event(command))

    response = _response(transport)
    assert response.ok
    assert response.result["provider"] == "playwright_mcp_extension"
    assert browser.calls == [("snapshot", {})]


@pytest.mark.asyncio
async def test_rejected_browser_tab_selection_does_not_upgrade_observation_to_control(transport: AsyncMock) -> None:
    """A forbidden targetId cannot turn an otherwise observational action into control."""
    browser = FakeBrowserProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "browser_control",
                parameters={"browser_action": "snapshot", "browser_parameters": {"targetId": "1"}},
            ),
        ),
    )

    assert _response(transport).error == "Desktop browser command used the wrong observe/control classification."
    assert browser.calls == []


@pytest.mark.asyncio
async def test_browser_control_requires_same_local_lease_as_accessibility(transport: AsyncMock) -> None:
    """Installing the extension does not bypass the bridge's local control authority."""
    browser = FakeBrowserProvider()
    parameters = {
        "browser_action": "act",
        "browser_parameters": {"request": {"kind": "click", "ref": "e3"}},
    }
    observe_only = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )

    await _handle(observe_only, _event(_command("browser_control", parameters=parameters)))

    assert _response(transport).error == "Desktop control is disabled; this bridge is observe-only."
    assert browser.calls == []
    transport.reset_mock()

    controlled = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=True, browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )
    await _handle(controlled, _event(_command("browser_control", parameters=parameters)))

    assert _response(transport).ok
    assert browser.calls == [("act", {"request": {"kind": "click", "ref": "e3"}})]


@pytest.mark.asyncio
async def test_browser_control_failure_requires_fresh_observation(transport: AsyncMock) -> None:
    """A dispatched browser mutation is never presented as safe to retry automatically."""
    browser = FakeBrowserProvider(error=PlaywrightActionOutcomeUnknownError("extension disconnected"))
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=True, browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "browser_control",
                parameters={"browser_action": "navigate", "browser_parameters": {"targetUrl": "https://example.com"}},
            ),
        ),
    )

    response = _response(transport)
    assert response.ok
    assert response.result["action_outcome"] == "unknown"
    warning = str(response.result["warning"])
    # The provider's reason comes first, ahead of the fixed recovery advice.
    assert warning.startswith("extension disconnected ")
    assert "outcome is unknown" in warning
    assert "browser_read(action='tabs' or 'snapshot', target='desktop')" in warning


@pytest.mark.asyncio
async def test_active_browser_request_keeps_original_response_owner(transport: AsyncMock) -> None:
    """An active request ignores exact replays while rejecting changed content."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingBrowserProvider(FakeBrowserProvider):
        async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
            entered.set()
            await release.wait()
            return await super().execute(action, parameters)

    browser = BlockingBrowserProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=True, browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )
    command = _command(
        "browser_control",
        parameters={"browser_action": "navigate", "browser_parameters": {"targetUrl": "https://example.org"}},
    )
    task = asyncio.create_task(_handle(bridge, _event(command)))

    try:
        await entered.wait()
        await _handle(bridge, _event(command))
        transport.assert_not_awaited()

        changed_command = _command(
            "browser_control",
            parameters={"browser_action": "navigate", "browser_parameters": {"targetUrl": "https://example.net"}},
        )
        await _handle(bridge, _event(changed_command))
        assert len(transport.await_args_list) == 1
        assert "reused with different command content" in (_response(transport).error or "")
    finally:
        release.set()
        await task

    responses = [DesktopResponse.from_content(call.kwargs["content"]) for call in transport.await_args_list]
    assert len(responses) == 2
    assert responses[-1].ok
    assert responses[-1].result.get("action_outcome") != "unknown"
    assert browser.calls == [("navigate", {"targetUrl": "https://example.org"})]


def _browser_command(
    action: str,
    sequence: int,
    target: str,
    *,
    kind: str = "batch",
    steps: list[dict[str, str]] | None = None,
) -> DesktopCommand:
    control = action == "act"
    params = (
        {"request": {"kind": kind, "targetId": target, **({"steps": steps} if steps is not None else {})}}
        if control
        else {"targetId": target}
    )
    return _browser_action(action, sequence, **params)


def _make_browser_bridge(
    resources: AsyncExitStack,
    browser: BrowserProvider,
    *,
    policy: DesktopBridgePolicy | None = None,
    provider: FakeProvider | None = None,
    clock: Callable[[], float] = lambda: NOW_SECONDS,
    monitor: Callable[[Callable[[], None]], EscapeInterruptMonitor] = _ArmedEscapeMonitor,
    journal_path: Path | None = None,
) -> DesktopBridge:
    bridge = DesktopBridge(
        object(),
        FakeProvider() if provider is None else provider,
        policy or _policy(allow_control=True, browser_enabled=True),
        browser,
        clock=clock,
        escape_monitor_factory=monitor,
        display_sleep_assertion=DisplaySleepAssertion(create_assertion=lambda _reason: None),
        journal_path=journal_path,
    )
    resources.callback(bridge.close)
    resources.push_async_callback(browser.close)
    resources.push_async_callback(bridge.stop)
    return bridge


@pytest_asyncio.fixture
async def browser_bridge(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[partial[DesktopBridge]]:
    """Build a deterministic bridge with automatic reverse-order cleanup."""
    monkeypatch.setattr(desktop_bridge_module, "_run_macos_application_events", AsyncMock())
    async with AsyncExitStack() as resources:
        yield partial(_make_browser_bridge, resources)


def _browser_action(verb: str, sequence: int = 1, **parameters: object) -> DesktopCommand:
    return _command(
        "browser_control" if browser_action_requires_control(verb) else "browser_observe",
        request_id=f"request-{sequence}",
        sequence=sequence,
        parameters={"browser_action": verb, "browser_parameters": parameters},
    )


def _fake_playwright_browser(
    monkeypatch: pytest.MonkeyPatch,
    output_dir: Path,
    page: _FakePage | None = None,
    *,
    mode: Literal["profile", "cdp"] = "profile",
    call_timeout_seconds: float = 90,
) -> tuple[_LocalPlaywrightDesktopBrowser, _FakePlaywrightManager]:
    context = _FakeContext([page] if page is not None else None)
    manager = _FakePlaywrightManager(profile_context=context, cdp_browser=_FakeBrowser([context]))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    return _LocalPlaywrightDesktopBrowser(
        mode=mode,
        output_dir=output_dir,
        cdp_url="ws://127.0.0.1:9222" if mode == "cdp" else None,
        call_timeout_seconds=call_timeout_seconds,
    ), manager


@asynccontextmanager
async def _run_browser_bridge(
    bridge: DesktopBridge,
    transport: AsyncMock,
) -> AsyncIterator[asyncio.Queue[DesktopResponse]]:
    replies: asyncio.Queue[DesktopResponse] = asyncio.Queue()
    transport.side_effect = lambda *_, content, **_kw: replies.put_nowait(DesktopResponse.from_content(content))
    worker = asyncio.create_task(bridge.run())
    try:
        async with asyncio.timeout(3):
            yield replies
    finally:
        await bridge.stop()
        await asyncio.wait_for(worker, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "dispatched"),
    [("tabs", False), ("start", False), ("start", True), ("pdf", True)],
    ids=["observe", "before-handoff", "after-handoff", "pdf-after-attach"],
)
async def test_provider_owned_browser_cancellation_settles_and_executor_keeps_serving(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    action: str,
    *,
    dispatched: bool,
) -> None:
    """A provider cancelling its own work must not cancel the global command executor."""

    class Browser(FakeBrowserProvider):
        guarded_dispatch = True

        async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
            result = await super().execute(action, parameters)
            if len(self.calls) == 1:
                if dispatched:
                    mark_browser_dispatch()
                work = asyncio.create_task(asyncio.sleep(0))
                work.cancel()
                await work
            return result

    browser = Browser()
    bridge = browser_bridge(browser)
    cancelled = _event(_browser_action(action))
    async with _run_browser_bridge(bridge, transport) as replies:
        await bridge.on_to_device_event(cancelled)
        reply = await replies.get()
        reason = "Desktop browser operation was cancelled."
        assert reply.request_id == "request-1"
        unknown = dispatched and action != "pdf"
        assert reply.ok is unknown  # Unknown controls use a wire-OK safety warning.
        assert reply.result.get("action_outcome") == ("unknown" if unknown else None)
        assert str(reply.result.get("warning") if unknown else reply.error).startswith(reason)
        await bridge.on_to_device_event(cancelled)
        assert await replies.get() == reply  # Replay the settled receipt, not the provider call.
        await bridge.on_to_device_event(_event(_browser_action("tabs", 2)))
        following = await replies.get()
        assert (following.request_id, following.ok) == ("request-2", True)
        assert browser.calls == [(action, {}), ("tabs", {})]


@pytest.mark.asyncio
@pytest.mark.parametrize("barrier", ["native", "stop"])
async def test_browser_executor_admits_staggered_tabs_but_never_crosses_a_global_barrier(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    barrier: str,
) -> None:
    """Distinct tabs overlap; a same-tab successor and a global command retain their positions."""
    entered, release, stopping, finish_stop = (asyncio.Event() for _ in range(4))
    provider = FakeProvider()

    class Browser(FakeBrowserProvider):
        async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
            if not self.calls:
                self.calls.append((action, parameters))
                entered.set()
                await release.wait()
                return self.result
            if action == "stop":
                stopping.set()
                await finish_stop.wait()
            if parameters.get("targetId") == "after-barrier" and barrier == "native":
                assert ("list_apps", None) in provider.calls
            return await super().execute(action, parameters)

    browser = Browser()
    bridge = browser_bridge(browser, provider=provider)
    first = _browser_command("snapshot", 1, "tab-a")
    global_command = (
        _command("list_apps", request_id="request-4", sequence=4) if barrier == "native" else _browser_action("stop", 4)
    )
    async with _run_browser_bridge(bridge, transport) as replies:
        try:
            await bridge.on_to_device_event(_event(first))
            await entered.wait()
            for command in (
                _browser_command("screenshot", 2, "tab-a"),
                _browser_command("snapshot", 3, "tab-b"),
                global_command,
                _browser_command("snapshot", 5, "after-barrier"),
                first,  # Exact in-flight replay must not dispatch again.
            ):
                await bridge.on_to_device_event(_event(command))
            assert (await replies.get()).request_id == "request-3"
            status = _command("request_status", sequence=6, parameters={"request_id": first.request_id})
            await bridge.on_to_device_event(_event(replace(status, request_id="status")))
            assert (await replies.get()).result["state"] == "running"
            assert bridge.local_status()["active_action"] == "browser_observe"
            assert browser.calls == [("snapshot", {"targetId": "tab-a"}), ("snapshot", {"targetId": "tab-b"})]
            assert not provider.calls
            release.set()
            if barrier == "stop":
                await stopping.wait()
                await asyncio.to_thread(bridge._on_physical_escape)
                assert len(browser.calls) == 3  # Stop holds the barrier until its teardown has finished.
                finish_stop.set()
            completed = [await replies.get() for _ in range(4)]
            assert [reply.request_id for reply in completed] == [
                "request-1",
                "request-2",
                global_command.request_id,
                "request-5",
            ]
            assert all(reply.ok for reply in completed)
            assert bridge.local_status()["active_action"] is None
        finally:
            release.set()
            finish_stop.set()


def _browser_controller_policy(monkeypatch: pytest.MonkeyPatch, *pins: PinnedMatrixDevice) -> DesktopBridgePolicy:
    monkeypatch.setattr(
        desktop_bridge_module,
        "authenticated_sender_matches",
        lambda _client, event, pin: event.sender == pin.user_id,
    )
    return replace(
        _policy(allow_control=True, browser_enabled=True),
        controllers=tuple(DesktopControllerPolicy(pin, frozenset({ALICE}), frozenset({"computer"})) for pin in pins),
    )


@pytest.mark.asyncio
async def test_esc_stops_both_browser_batches_and_gates_each_controller_until_reobservation(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Esc stops running and queued input, without interrupting cleanup or idle controllers."""
    second, mixed, idle = (
        PinnedMatrixDevice(f"@{name}:example.org", name.upper(), f"{name}-fingerprint")
        for name in ("second", "mixed", "idle")
    )
    entered = {target: asyncio.Event() for target in ("a", "b")}
    unwinding, release = asyncio.Event(), asyncio.Event()
    presses: list[tuple[str, str]] = []

    class Browser(FakeBrowserProvider):
        async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
            if action != "act":
                assert not unwinding.is_set() or release.is_set()
                return await super().execute(action, parameters)
            request = parameters["request"]
            target = request["targetId"]

            async def press(key: str) -> None:
                presses.append((target, key))
                if key != "hold":
                    return
                entered[target].set()
                try:
                    await asyncio.Future()
                finally:
                    if target == "a":
                        unwinding.set()
                        await release.wait()

            tab = page_snapshot.BrowserTabState(target, SimpleNamespace(keyboard=SimpleNamespace(press=press)))
            _, payload = await page_act.execute_act(tab, request, observation="none", settle_ms=0)
            return BrowserProviderResult(payload)

    def batch(sequence: int, target: str, *keys: str) -> DesktopCommand:
        return _browser_command("act", sequence, target, steps=[{"kind": "press", "key": key} for key in keys])

    bridge = browser_bridge(Browser(), policy=_browser_controller_policy(monkeypatch, CONTROLLER, second, mixed, idle))
    first_key, second_key, mixed_key, idle_key = map(controller_journal_key, (CONTROLLER, second, mixed, idle))
    native = _command("launch_app", request_id="queued-native", sequence=5)
    async with _run_browser_bridge(bridge, transport) as replies:
        try:
            for pin, command in (
                (CONTROLLER, batch(1, "a", "hold", "never")),
                (second, batch(2, "b", "hold", "never")),
                (mixed, _browser_command("snapshot", 3, "a")),
                (mixed, batch(4, "a", "never")),
                (mixed, native),
                (idle, _browser_action("stop", 5)),
            ):
                await bridge.on_to_device_event(_event(command, pin))
            await asyncio.gather(*(event.wait() for event in entered.values()))
            await asyncio.to_thread(bridge._on_physical_escape)
            await unwinding.wait()
            outcomes = {reply.request_id: reply.result for reply in [await replies.get() for _ in range(3)]}
            assert outcomes["request-2"]["action_outcome"] == "unknown"
            assert outcomes["request-2"]["interrupted_by_user"] is True
            assert {outcomes[key]["action_outcome"] for key in ("request-4", "queued-native")} == {"not_sent"}
            with pytest.raises(ValueError, match="Wait for interrupted"):
                bridge.grant_local_control(60, controller_key=first_key)
            assert not bridge._is_controller_interrupted(idle_key)
            await bridge.on_to_device_event(_event(_browser_action("stop", 6), second))
            await bridge.on_to_device_event(_event(_browser_command("snapshot", 7, "a")))
            status = _command("request_status", request_id="status", sequence=8, parameters={"request_id": "request-1"})
            await bridge.on_to_device_event(_event(status))
            assert (await replies.get()).result["state"] == "running"
            release.set()
            interrupted = await replies.get()
            assert interrupted.request_id == "request-1"
            assert (interrupted.result["action_outcome"], interrupted.result["requires_requery"]) == ("unknown", True)
            assert [(reply.request_id, reply.ok) for reply in [await replies.get() for _ in range(4)]] == [
                ("request-3", True),
                ("request-5", True),
                ("request-6", True),
                ("request-7", True),
            ]
            assert sorted(presses) == [("a", "hold"), ("b", "hold")]
            assert not bridge._is_controller_interrupted(first_key)
            assert bridge._is_controller_interrupted(second_key)
            assert bridge._is_controller_interrupted(mixed_key)
            for command in (batch(6, "a", "never"), replace(native, request_id="blocked-native", sequence=7)):
                await bridge.on_to_device_event(_event(command, mixed))
                assert (await replies.get()).result["requires_requery"] is True
            await bridge.on_to_device_event(
                _event(_command("get_app_state", request_id="native-read", sequence=8), mixed),
            )
            assert (await replies.get()).ok
            assert not bridge._is_controller_interrupted(mixed_key)
            await bridge.on_to_device_event(_event(batch(7, "fresh", "fresh"), idle))
            assert (await replies.get()).ok
            assert presses[-1] == ("fresh", "fresh")
        finally:
            release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("rotate", [False, True], ids=["unpair", "rotate"])
@pytest.mark.parametrize("unpair_before_escape", [False, True], ids=["already-interrupted", "later-escape"])
async def test_interrupted_pairing_retires_its_latch_only_after_settlement(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    monkeypatch: pytest.MonkeyPatch,
    *,
    rotate: bool,
    unpair_before_escape: bool,
) -> None:
    """Unpairing before Esc or during unwind must not reopen work or leave an orphaned interruption."""
    monkeypatch.setattr(
        desktop_bridge_module,
        "authenticated_sender_matches",
        lambda _client, event, pin: event.sender == pin.user_id,
    )
    entered, unwinding, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    browser = FakeBrowserProvider()

    async def act(action: str, parameters: dict[str, object]) -> BrowserProviderResult:
        browser.calls.append((action, parameters))
        entered.set()
        try:
            await asyncio.Future()
        finally:
            unwinding.set()
            await release.wait()

    monkeypatch.setattr(browser, "execute", act)
    first = DesktopControllerPolicy(CONTROLLER, frozenset({ALICE}), frozenset({"computer"}), pairing_id="first")
    second = replace(first, controller=PinnedMatrixDevice("@second:example.org", "SECOND", "second-fingerprint"))
    second_key = controller_journal_key(second.controller)
    next_pairings = (second, replace(first, pairing_id="replacement")) if rotate else (second,)
    bridge = browser_bridge(
        browser,
        policy=replace(_policy(allow_control=True, browser_enabled=True), controllers=(first, second)),
    )
    command = _browser_command("act", 1, "a", steps=[{"kind": "press", "key": "Tab"}])
    event = _event(command)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        group.create_task(_handle(bridge, event))
        await entered.wait()
        await bridge.on_to_device_event(_event(command, second.controller))  # Queued in the same tab lane.
        if unpair_before_escape:
            bridge.update_controllers(next_pairings)
            assert not bridge._user_interrupted
            if rotate:
                with pytest.raises(ValueError, match="Wait for interrupted desktop control"):
                    bridge.grant_local_control(60, controller_key=controller_journal_key(first.controller))
        await asyncio.to_thread(bridge._on_physical_escape)
        await unwinding.wait()
        if not unpair_before_escape:
            assert bridge.update_controllers(next_pairings)["interrupted_by_user"] is True
        assert bridge._is_controller_interrupted(controller_journal_key(first.controller), "browser")
        assert bridge.local_status()["active_action"] == "browser_control"
        release.set()
    assert bridge.local_status()["controllers"][second_key]["interrupted_by_user"] is True
    assert "interrupted_by_user" not in bridge.grant_local_control(60, controller_key=second_key)
    assert not bridge._user_interrupted
    if not rotate:
        bridge.update_controllers((second, first))
    await _handle(bridge, event)
    assert _response(transport).result["action_outcome"] == "unknown"
    assert _response(transport).result["interrupted_by_user"] is True
    assert len(browser.calls) == 1


async def _escape_during_browser_start(bridge: DesktopBridge, entered: asyncio.Event, release: asyncio.Event) -> None:
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        group.create_task(_handle(bridge, _event(_browser_action("start"))))
        await entered.wait()
        await asyncio.to_thread(bridge._on_physical_escape)
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("inventory", ["failed", "offline", "stopped", "empty", "populated", "hidden"])
async def test_browser_escape_recovery_requires_an_authoritative_empty_inventory(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    monkeypatch: pytest.MonkeyPatch,
    inventory: str,
) -> None:
    """An empty public listing cannot clear Esc unless the provider confirmed no live tabs."""
    entered, release = asyncio.Event(), asyncio.Event()
    browser = FakeBrowserProvider()

    async def execute(action: str, _parameters: dict[str, object]) -> BrowserProviderResult:
        if action == "start" and not entered.is_set():
            entered.set()
            await release.wait()
        if action == "snapshot" or (action == "tabs" and inventory == "failed"):
            msg = "Browser observation failed."
            raise PlaywrightBrowserError(msg)
        return BrowserProviderResult(
            {
                "status": "ok",
                "provider": "local_playwright_profile" if inventory == "stopped" else "local_playwright_extension",
                "running": inventory not in {"offline", "stopped"},
                "tabs": [{"targetId": "a"}] if inventory == "populated" else [],
            },
            authoritative_empty_tabs=inventory in {"empty", "stopped"},
        )

    monkeypatch.setattr(browser, "execute", execute)
    bridge = browser_bridge(browser)
    await _escape_during_browser_start(bridge, entered, release)
    assert _response(transport).result["action_outcome"] == "unknown"
    for sequence, command in enumerate((_command("get_app_state"), _browser_action("snapshot")), 2):
        await _handle(bridge, _event(replace(command, request_id=f"observe-{sequence}", sequence=sequence)))
        assert _response(transport).ok is (sequence == 2)
        assert bridge.local_status()["interrupted_by_user"] is True
    await _handle(bridge, _event(_browser_action("tabs", 4)))
    assert _response(transport).ok is (inventory != "failed")
    if inventory == "hidden":
        assert _response(transport).result["tabs"] == []
        assert bridge.local_status()["interrupted_by_user"] is True
    await _handle(bridge, _event(_browser_action("start", 5)))
    recovered = inventory in {"empty", "stopped"}
    assert _response(transport).ok is recovered
    assert _response(transport).result.get("requires_requery") is (None if recovered else True)


@pytest.mark.asyncio
@pytest.mark.parametrize("user_tab", [False, True], ids=["empty-browser", "user-tab"])
async def test_escape_recovers_stopped_local_cdp_by_observing_chrome(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    user_tab: bool,
) -> None:
    """Esc permits CDP observation after Stop without creating a context or taking a new control grant."""
    page = _FakePage(url="https://example.org/kept") if user_tab else None
    browser, manager = _fake_playwright_browser(monkeypatch, tmp_path, page, mode="cdp")
    contexts = manager.cdp_browser.contexts if user_tab else []
    entered, release = asyncio.Event(), asyncio.Event()
    start_driver = manager.start

    async def start() -> object:
        entered.set()
        await release.wait()
        return await start_driver()

    monkeypatch.setattr(manager, "start", start)
    bridge = browser_bridge(browser)
    await _escape_during_browser_start(bridge, entered, release)
    assert _response(transport).result["interrupted_by_user"] is True
    await _handle(bridge, _event(_browser_action("stop", 2)))
    assert _response(transport).ok
    assert not browser.running
    manager.cdp_browser = _FakeBrowser(contexts)

    await _handle(bridge, _event(_browser_action("tabs", 3)))
    result = _response(transport)
    assert result.ok
    assert result.result["running"] is True
    assert len(manager.cdp_browser.contexts) == int(user_tab)
    if user_tab:
        assert page is not None
        assert not page.is_closed()
        assert bridge.local_status()["interrupted_by_user"] is True
        [entry] = result.result["tabs"]
        await _handle(bridge, _event(_browser_command("snapshot", 4, entry["targetId"])))
        assert _response(transport).ok
    else:
        assert result.result["tabs"] == []
    assert not bridge._user_interrupted
    await _handle(bridge, _event(_browser_action("start", 5)))
    assert _response(transport).ok


@pytest.mark.asyncio
@pytest.mark.parametrize("landing", ["allowed", "blocked", "uncommitted"])
async def test_esc_checks_committed_redirect_without_navigating_again(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    landing: str,
) -> None:
    """A committed blocked redirect cannot serve the snapshot that clears the Esc latch."""
    page = _FakePage(url="https://example.org/user")
    browser, _manager = _fake_playwright_browser(monkeypatch, tmp_path, page, mode="cdp")
    bridge = browser_bridge(browser)
    [entry] = (await browser.execute("start", {})).payload["tabs"]
    target = entry["targetId"]
    requested = "https://93.184.216.34/start"
    committed = asyncio.Event()

    async def commit_redirect(_url: str, **_kwargs: object) -> None:
        if landing != "uncommitted":
            page.url = "http://127.0.0.1/landing" if landing == "blocked" else "https://93.184.216.34/landing"
        committed.set()
        await asyncio.Future()

    goto = AsyncMock(side_effect=commit_redirect)
    monkeypatch.setattr(page, "goto", goto)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        navigate = _browser_action("navigate", targetId=target, targetUrl=requested, settleMs=0)
        group.create_task(_handle(bridge, _event(navigate)))
        await committed.wait()
        await asyncio.to_thread(bridge._on_physical_escape)
    interrupted = _response(transport)
    assert interrupted.result["interrupted_by_user"] is True
    assert interrupted.result["action_outcome"] == "unknown"
    if landing == "uncommitted":
        # Chrome can commit after its Playwright waiter was cancelled.
        page.url = "http://127.0.0.1/landing"
    await _handle(bridge, _event(_browser_command("snapshot", 2, target)))
    assert _response(transport).ok is (landing == "allowed")
    assert bridge._user_interrupted is (landing != "allowed")
    goto.assert_awaited_once_with(requested, wait_until="domcontentloaded", timeout=page_snapshot.DEFAULT_TIMEOUT_MS)
    assert not page.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("fence", ["stop", "escape", "regrant", "expired-command"])
async def test_prearmed_browser_dialog_uses_live_control_at_dispatch(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fence: str,
) -> None:
    """A dialog response must still have the authority that armed it when actually sent."""
    page = _FakePage()
    browser, _ = _fake_playwright_browser(monkeypatch, tmp_path, page)
    peer = PinnedMatrixDevice("@peer:example.org", "PEER", "peer-fingerprint")
    now = NOW_SECONDS
    bridge = browser_bridge(
        browser,
        policy=_browser_controller_policy(monkeypatch, CONTROLLER, peer),
        clock=lambda: now,
    )
    target = str((await browser.execute("start", {})).payload["activeTargetId"])
    arm = _browser_action("dialog", targetId=target, accept=True, promptText="fixture-answer")
    await _handle(bridge, _event(arm, peer))
    assert _response(transport).result["armed"] is True
    dialog = SimpleNamespace(
        type="prompt",
        message="Fixture prompt",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    if fence != "escape":
        page.emit("dialog", dialog)
    if fence == "stop":
        await bridge.stop()
    elif fence == "escape":
        with bridge._active_control_scope(controller_journal_key(CONTROLLER), "browser_setup"):
            await asyncio.to_thread(bridge._on_physical_escape)
        await _handle(bridge, _event(_browser_command("snapshot", 2, target)))
        assert _response(transport).ok
        page.emit("dialog", dialog)  # Re-observation must not resurrect old consent.
    elif fence == "regrant":
        key = controller_journal_key(peer)
        bridge.revoke_local_control(key)
        bridge.grant_local_control(60, controller_key=key)
    elif fence == "expired-command":
        now += 1  # Only the command has expired, not the grant that armed the one-shot answer.
    await asyncio.sleep(0)
    if fence == "expired-command":
        dialog.accept.assert_awaited_once_with("fixture-answer")
        page.emit("dialogclosed", dialog)
        return
    dialog.accept.assert_not_awaited()
    dialog.dismiss.assert_not_awaited()
    tab = browser.registry.tabs[target]
    assert tab.active_dialog is not None
    assert tab.active_dialog.dialog is dialog
    page.emit("dialogclosed", dialog)  # The human can still dismiss it in the browser.
    assert tab.active_dialog is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phase", "expire"),
    [("url", True), ("proxy", False), ("manager", False), ("manager", True), ("guards", False), ("guards", True)],
)
async def test_stop_access_fences_input_while_bounded_browser_setup_drains(  # noqa: C901, PLR0915 - common teardown across setup phases
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    phase: str,
    *,
    expire: bool,
) -> None:
    """Stop fences input immediately and reaps the resources acquired before the setup deadline."""
    monkeypatch.setattr(desktop_bridge_module, "_run_macos_application_events", AsyncMock())
    setup_timeout = SETTLE_TIMEOUT_SECONDS
    entered, release, expire_setup = asyncio.Event(), asyncio.Event(), asyncio.Event()
    real_within_seconds = page_snapshot.within_seconds

    async def expire_first_call[T](seconds: float, call: Awaitable[T]) -> T:
        # Restore the real timeout before starting setup so teardown calls use it.
        monkeypatch.setattr(page_snapshot, "within_seconds", real_within_seconds)
        assert seconds == setup_timeout
        task = asyncio.ensure_future(call)
        waiter = asyncio.create_task(expire_setup.wait())
        try:
            done, _ = await asyncio.wait((task, waiter), return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return await task
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            raise TimeoutError
        finally:
            waiter.cancel()
            with suppress(asyncio.CancelledError):
                await waiter
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    if expire:
        monkeypatch.setattr(page_snapshot, "within_seconds", expire_first_call)

    async def stall() -> None:
        entered.set()
        await release.wait()

    _install_public_url_validator(monkeypatch)
    context = _FakeContext()
    manager = _FakePlaywrightManager(profile_context=context, cdp_browser=_FakeBrowser([context]))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    relay = None
    if phase in {"manager", "guards"}:
        browser, relay = _install_fake_extension_start(monkeypatch, tmp_path, context, timeout=setup_timeout)
    else:
        browser = _LocalPlaywrightDesktopBrowser(
            mode="profile",
            output_dir=tmp_path,
            call_timeout_seconds=setup_timeout,
        )
    proxy = SimpleNamespace(endpoint="socks5://127.0.0.1:1234", start=stall, close=AsyncMock())
    open_tab = AsyncMock(side_effect=AssertionError("browser setup must not run"))
    if phase == "url":

        async def validate(url: str) -> str:
            await stall()
            return url

        monkeypatch.setattr(browser, "validate_url", validate)
        monkeypatch.setattr(browser, "open_tab", open_tab)
    elif phase == "proxy":
        monkeypatch.setattr("mindroom.desktop.local_browser.BrowserDestinationProxy", lambda **_kw: proxy)
    else:
        owner, method = (
            (manager, "start") if phase == "manager" else (local_browser_module, "install_browser_page_guards")
        )
        original = getattr(owner, method)

        async def paused(*args: object, **kwargs: object) -> object:
            await stall()
            return await original(*args, **kwargs)

        monkeypatch.setattr(owner, method, paused)
    command = (
        _browser_action("open", targetUrl="https://example.org/", focus=True)
        if phase in {"url", "guards"}
        else _browser_action("start")
    )
    resources = AsyncExitStack()
    bridge = _make_browser_bridge(resources, browser)
    session = DesktopBridgeSession(bridge, browser, (asyncio.create_task(bridge.run()),), resources)
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await bridge.on_to_device_event(_event(command))
            await entered.wait()
            await bridge.on_to_device_event(_event(_browser_command("act", 2, "queued", kind="wait")))
            await bridge.on_to_device_event(_event(_browser_action("stop", 3)))
            stop = asyncio.create_task(session.close())
            await asyncio.sleep(0)
            assert bridge.local_status()["gui_mode"] == "stopped"
            assert not stop.done()
            if expire:
                expire_setup.set()
            else:
                release.set()
            await stop
        assert manager.stopped == int(phase not in {"url", "manager"} or (phase == "manager" and not expire))
        assert all(not page.actions for page in context.pages)
        if relay is not None:
            relay.stop.assert_awaited_once_with(close_agent_tabs=True)
        if phase == "proxy":
            assert not manager.launch_calls
            proxy.close.assert_awaited_once()
        open_tab.assert_not_awaited()
        transport.assert_awaited_once()
        response = _response(transport)
        assert response.result.get("action_outcome") == ("unknown" if phase == "guards" else None)
        assert "interrupted_by_user" not in response.result
        if expire:
            detail = response.result.get("warning", response.error)
            assert f"did not finish within {setup_timeout:g} seconds" in str(detail)
    finally:
        release.set()
        expire_setup.set()
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "fence"),
    [
        ("locator", "stop"),
        ("cdp", "stop"),
        ("locator", "none"),
        ("locator", "ttl"),
        ("locator", "regrant"),
        ("locator", "reobserve"),
        ("cdp", "escape"),
    ],
)
async def test_parked_browser_input_still_needs_live_authority(  # noqa: PLR0915
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path: str,
    fence: str,
) -> None:
    """Parked input needs the original unexpired command and grant, not unrelated bridge authority."""
    resume = asyncio.Event()
    page = _FakePage()
    dialog = SimpleNamespace(
        type="alert",
        message="Fixture dialog",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    browser, _ = _fake_playwright_browser(monkeypatch, tmp_path, page, mode="cdp")
    now = NOW_SECONDS
    monitor = Mock(spec=EscapeInterruptMonitor)
    monitor.start.return_value = True
    bridge = browser_bridge(browser, clock=lambda: now, monitor=lambda _: monitor)

    async def fill_and_open_dialog(*_args: object, **_kwargs: object) -> None:
        page.actions.append(("fill",))  # Already sent before the browser opens its modal.
        page.emit("dialog", dialog)
        await resume.wait()

    try:
        async with asyncio.timeout(4):
            (entry,) = (await browser.execute("start", {})).payload["tabs"]
            target = entry["targetId"]
            tab = browser.registry.tabs[target]
            if path == "cdp":
                monkeypatch.setattr("mindroom.browser.cdp_targeting._cdp_fill", fill_and_open_dialog)
                tab.ref_targets["e1"] = cdp_targeting.ResolvedRef(ref="e1", selector=None, backend_dom_node_id=1)
                ref, submit = "e1", ("press", "Enter")
            else:
                monkeypatch.setattr("mindroom.browser.page_act.resilient_fill", fill_and_open_dialog)
                ref, submit = "#field", ("locator_press", "#field", "Enter")
            command = _browser_action(
                "act",
                targetId=target,
                request={"kind": "type", "ref": ref, "text": "fixture", "submit": True},
                observation="none",
                settle_ms=0,
            )
            await _handle(bridge, _event(command))
            assert _response(transport).result["interruptedByDialog"] is True
            assert tab.active_dialog is not None
            parked = tab.active_dialog.interrupted_task
            assert parked is not None
            assert page.actions == [("fill",)]
            assert not bridge._active_controls
            assert bridge._escape_kill_switch_armed
            monitor.stop.assert_not_called()
            if fence == "stop":
                await bridge.stop()
                assert parked.cancelling() or parked.done()
            elif fence == "ttl":
                now = command.expires_at_ms / 1000
            elif fence == "regrant":
                bridge.revoke_local_control()
                assert not bridge._escape_kill_switch_armed
                bridge.grant_local_control(60)
            elif fence in {"reobserve", "escape"}:
                key = controller_journal_key(CONTROLLER)
                await asyncio.to_thread(bridge._on_physical_escape)
                assert not bridge._user_interrupted_event.is_set()
                monitor.stop.assert_called_once_with(wait=False)
                assert bridge._is_controller_interrupted(key, "browser")
                assert not parked.cancelling()
                if fence == "reobserve":
                    await _handle(bridge, _event(_browser_action("snapshot", 2, targetId=target)))
                    assert _response(transport).ok
                    assert not bridge._is_controller_interrupted(key, "browser")
                    await _send(bridge, "launch_app", 3, app=APP_ID, observation="none")
                    assert _response(transport).ok
                    assert not parked.done()
            page.emit("dialogclosed", dialog)
            resume.set()
            await asyncio.gather(parked, return_exceptions=True)
            assert page.actions == ([("fill",), submit] if fence == "none" else [("fill",)])
            if fence != "stop":
                assert not bridge._escape_kill_switch_armed
            dialog.accept.assert_not_awaited()
            dialog.dismiss.assert_not_awaited()
    finally:
        resume.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["command", "lease", "removed", "done", "handoff"])
async def test_parked_control_only_keeps_escape_armed_while_live(
    browser_bridge: partial[DesktopBridge],
    ending: str,
) -> None:
    """Expiry or removal disarms without Esc, and a done child is stale before its cleanup callback."""
    loop = asyncio.get_running_loop()
    start = loop.time()
    clock = (lambda: NOW_SECONDS + loop.time() - start) if ending == "command" else lambda: NOW_SECONDS
    stopped, resume = asyncio.Event(), asyncio.Event()
    monitor = Mock(spec=EscapeInterruptMonitor)
    monitor.start.return_value = True
    monitor.stop.side_effect = lambda **_: stopped.set()
    bridge = browser_bridge(FakeBrowserProvider(), clock=clock, monitor=lambda _: monitor)
    key = controller_journal_key(CONTROLLER)
    command = _browser_action("act")
    if ending == "command":
        command = replace(command, expires_at_ms=round(NOW_SECONDS * 1000) + 100)
    if ending == "lease":
        bridge._control_grants[key] = replace(bridge._control_grants[key], deadline=bridge.monotonic_clock() + 0.1)
    if ending == "removed":
        # The grant is still live even when rounding would say it expired.
        bridge.clock = lambda: NOW_SECONDS - 0.00025
        bridge._control_grants[key] = replace(bridge._control_grants[key], expires_at_ms=round(NOW_SECONDS * 1000))
    child = asyncio.create_task(resume.wait())
    if ending == "done":
        child.add_done_callback(lambda _: bridge._on_physical_escape())
    try:
        with bridge._active_control_scope(key):
            bridge._browser_input_guard(command, key, control=True).park(child)
        assert bridge._escape_kill_switch_armed
        if ending == "removed":
            bridge.update_controllers(())
        elif ending in {"done", "handoff"}:
            with bridge._active_control_scope(key) if ending == "handoff" else nullcontext():
                resume.set()
                await child
                if ending == "handoff":
                    monitor.start.assert_called_once_with()
                    monitor.stop.assert_not_called()
        await asyncio.wait_for(stopped.wait(), 2)
        assert not bridge._escape_kill_switch_armed
        assert not bridge._user_interrupted
        if ending in {"command", "lease", "removed"}:
            assert not child.done()
            assert child in bridge._parked_browser_input
    finally:
        resume.set()
        await child


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_failed_escape_start_is_cleaned_up_before_overlapping_scope_exits(
    browser_bridge: partial[DesktopBridge],
    raises: bool,
) -> None:
    """A failed start must not leave cleanup to the last scope, which did not start the tap."""
    monitor = Mock(spec=EscapeInterruptMonitor)
    bridge = browser_bridge(FakeBrowserProvider(), monitor=lambda _: monitor)
    key = controller_journal_key(CONTROLLER)
    with ExitStack() as overlapping:

        def start() -> bool:
            overlapping.enter_context(bridge._active_control_scope(key, "browser_setup"))
            if raises:
                msg = "tap start failed"
                raise RuntimeError(msg)
            return False

        monitor.start.side_effect = start
        expectation = pytest.raises(RuntimeError, match="tap start failed") if raises else nullcontext()
        with expectation, bridge._active_control_scope(key):
            monitor.stop.assert_called_once_with(wait=False)
        monitor.stop.assert_called_once_with(wait=False)
    monitor.stop.assert_called_once_with(wait=False)


@pytest.mark.asyncio
async def test_escape_while_parked_finishes_atomic_release_but_denies_fresh_input(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
) -> None:
    """Esc invalidates the parked guard without cancelling the already authorized press/release."""
    tab = BrowserTabState("tab", _FakePage())
    resume = asyncio.Event()
    actions: list[str] = []
    fresh = AsyncMock()

    async def gesture() -> None:
        actions.append("press")
        record_active_dialog(tab, SimpleNamespace(type="alert", message="Fixture dialog", default_value=""))
        await resume.wait()
        actions.append("release")

    async def input_action() -> None:
        await dispatch_atomic_browser_gesture(gesture)
        await dispatch_browser_input(fresh)

    class Browser(FakeBrowserProvider):
        async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
            del action, parameters
            _, dialog = await run_interruptible_by_dialog(tab, input_action())
            return BrowserProviderResult({"status": "ok", "interruptedByDialog": dialog is not None})

    bridge = browser_bridge(Browser())
    try:
        await _handle(bridge, _event(_browser_command("act", 1, "tab")))
        assert _response(transport).result["interruptedByDialog"] is True
        parked = tab.active_dialog.interrupted_task
        bridge._on_physical_escape()
        assert not parked.cancelling()
        assert actions == ["press"]
        resume.set()
        await asyncio.wait_for(asyncio.gather(parked, return_exceptions=True), 2)
        assert actions == ["press", "release"]
        fresh.assert_not_awaited()
    finally:
        resume.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["stop", "cancel"])
async def test_browser_workers_drain_or_leave_started_receipts_without_replay(
    transport: AsyncMock,
    tmp_path: Path,
    shutdown: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop records unknown receipts; cancelled workers leave started entries that recover as unknown."""
    monkeypatch.setattr(desktop_bridge_module, "_run_macos_application_events", AsyncMock())
    started: asyncio.Queue[None] = asyncio.Queue()
    release = asyncio.Event()

    class Browser(FakeBrowserProvider):
        async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
            self.calls.append((action, parameters))
            started.put_nowait(None)
            await release.wait()
            return self.result

    browser = Browser()
    journal_path = tmp_path / "commands.sqlite3"
    async with AsyncExitStack() as resources:
        bridge = _make_browser_bridge(resources, browser, journal_path=journal_path)
        worker = asyncio.create_task(bridge.run())
        try:
            async with asyncio.timeout(3):
                for sequence, target in enumerate(("a", "b"), 1):
                    await bridge.on_to_device_event(_event(_browser_command("act", sequence, target, kind="wait")))
                await started.get()
                await started.get()
                if shutdown == "stop":
                    await bridge.stop()
                    await worker
                    assert len(transport.await_args_list) == 2
                else:
                    worker.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await worker
                    transport.assert_not_awaited()
        finally:
            release.set()

    transport.reset_mock()
    async with AsyncExitStack() as resources:
        restarted = _make_browser_bridge(resources, browser, journal_path=journal_path)
        restarted._recover_interrupted()
        for sequence in (1, 2):
            await _handle(restarted, _event(_browser_command("act", sequence, "ab"[sequence - 1], kind="wait")))
            assert _response(transport).result["action_outcome"] == "unknown"
            assert "interrupted_by_user" not in _response(transport).result
        assert len(browser.calls) == 2


@pytest.mark.asyncio
async def test_browser_screenshot_is_uploaded_as_encrypted_matrix_media(transport: AsyncMock) -> None:
    """Browser-native screenshots use the same encrypted media path as desktop captures."""
    browser = FakeBrowserProvider(
        BrowserProviderResult(
            {"action": "screenshot", "result": "captured", "status": "ok"},
            BrowserImage(b"\x89PNGbrowser", "image/png"),
        ),
    )
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "browser_observe",
                parameters={"browser_action": "screenshot", "browser_parameters": {}},
            ),
        ),
    )

    response = _response(transport)
    assert response.ok
    assert response.screenshot == MEDIA
    upload = pytest.importorskip("mindroom.desktop.bridge").upload_encrypted_media
    upload.assert_awaited_once_with(
        bridge.client,
        b"\x89PNGbrowser",
        mime_type="image/png",
        filename="browser-request-1.png",
        timeout_seconds=30.0,
    )


@pytest.mark.parametrize(("action", "route"), [("screenshot", "browser_observe"), ("pdf", "browser_control")])
@pytest.mark.asyncio
async def test_browser_capture_during_prompt_is_a_failed_bridge_call(
    monkeypatch: pytest.MonkeyPatch,
    transport: AsyncMock,
    tmp_path: Path,
    action: str,
    route: str,
) -> None:
    """A known pre-dispatch refusal must not become ok=True or an unknown outcome on the wire."""
    page = SimpleNamespace(is_closed=lambda: False, screenshot=AsyncMock(), pdf=AsyncMock())
    tab = BrowserTabState(target_id="tab-1", page=page)
    record_active_dialog(tab, SimpleNamespace(type="prompt", message="Continue?", default_value=""))
    browser = _LocalPlaywrightDesktopBrowser(mode="profile", output_dir=tmp_path)
    browser.registry.tabs[tab.target_id] = tab
    monkeypatch.setattr(browser, "require_bound_tab", AsyncMock(return_value=(tab.target_id, tab)))
    upload = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.bridge.upload_encrypted_media", upload)
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=True, browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )

    parameters = {"browser_action": action, "browser_parameters": {"targetId": tab.target_id}}
    await _handle(bridge, _event(_command(route, parameters=parameters)))

    response = _response(transport)
    assert not response.ok
    assert "active JavaScript prompt dialog" in (response.error or "")
    assert "action_outcome" not in response.result
    assert "path" not in response.result
    assert response.screenshot is None
    assert not list(tmp_path.iterdir())
    page.screenshot.assert_not_awaited()
    page.pdf.assert_not_awaited()
    upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_pdf_write_failure_is_a_definite_bridge_error(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rendering a PDF does not make an output directory failure an unknown mutation."""
    (tmp_path / "pdfs").touch()
    page = _FakePage()
    browser, _ = _fake_playwright_browser(monkeypatch, tmp_path, page)
    bridge = browser_bridge(browser)
    started = await browser.execute("start", {})

    await _handle(bridge, _event(_browser_action("pdf", targetId=started.payload["activeTargetId"])))

    response = _response(transport)
    assert not response.ok
    assert "Could not save the desktop browser PDF" in (response.error or "")
    assert ("pdf",) in page.actions
    assert "action_outcome" not in response.result
    assert "path" not in response.result


@pytest.mark.asyncio
async def test_escape_during_pdf_write_removes_the_artifact(
    transport: AsyncMock,
    browser_bridge: partial[DesktopBridge],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted PDF write must not leave an artifact that the agent never receives."""
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def blocked_write(output_dir: Path, content: bytes) -> Path:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return write_pdf_artifact(output_dir, content)

    monkeypatch.setattr("mindroom.desktop.local_browser_actions.write_pdf_artifact", blocked_write)
    browser, _ = _fake_playwright_browser(monkeypatch, tmp_path, _FakePage())
    bridge = browser_bridge(browser)
    started = await browser.execute("start", {})
    event = _event(_browser_action("pdf", targetId=started.payload["activeTargetId"]))
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        group.create_task(_handle(bridge, event))
        try:
            await entered.wait()
            await asyncio.to_thread(bridge._on_physical_escape)
        finally:
            release.set()

    response = _response(transport)
    assert not response.ok
    assert response.result["interrupted_by_user"] is True
    assert not list((tmp_path / "pdfs").glob("*.pdf"))


@pytest.mark.asyncio
async def test_disallowed_app_is_rejected_before_provider_access(transport: AsyncMock) -> None:
    """Payload parameters cannot broaden the exact local app allowlist."""
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)

    await _handle(bridge, _event(_command(parameters={"app": "com.example.Secret"})))

    response = _response(transport)
    assert not response.ok
    assert "local allowlist" in (response.error or "")
    assert provider.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("issued_at_ms", "expires_at_ms", "expected_error"),
    [
        (8_000, 10_000, "expired before local execution"),
        (40_001, 41_000, "too far in the future"),
    ],
)
async def test_command_time_window_is_enforced(
    transport: AsyncMock,
    issued_at_ms: int,
    expires_at_ms: int,
    expected_error: str,
) -> None:
    """Expired and implausibly future commands fail before any local observation or input."""
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)
    command = replace(_command(), issued_at_ms=issued_at_ms, expires_at_ms=expires_at_ms)

    await _handle(bridge, _event(command))

    assert expected_error in (_response(transport).error or "")
    assert provider.calls == []


@pytest.mark.asyncio
async def test_get_state_survives_window_screenshot_failure(transport: AsyncMock) -> None:
    """A useful accessibility tree is returned even when pixels cannot be captured."""
    provider = FakeProvider(screenshot_error=True)
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)

    await _handle(bridge, _event(_command("get_app_state")))

    response = _response(transport)
    assert response.ok
    assert response.screenshot is None
    assert response.result["state"] == STATE.to_result()
    assert "warning" in response.result


@pytest.mark.asyncio
async def test_screenshot_action_still_requires_pixels(transport: AsyncMock) -> None:
    """An explicit screenshot request remains a normal retryable observation failure."""
    provider = FakeProvider(screenshot_error=True)
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)

    await _handle(bridge, _event(_command("screenshot")))

    response = _response(transport)
    assert not response.ok
    assert response.error == "Screenshot failed."


@pytest.mark.asyncio
async def test_screenshot_preserves_native_capture_error(transport: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge reports a native capture refusal instead of its unexpected-error fallback."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(windows_input, "_user32", Mock(return_value=Mock(GetSystemMetrics=lambda _: 320)))
    grab = Mock(side_effect=OSError("capture unavailable"))
    monkeypatch.setattr("PIL.ImageGrab.grab", grab)
    apps = frozenset({PRIMARY_SCREEN_APP_ID})
    provider = LocalDesktopProvider(allowed_app_ids=apps)
    bridge = DesktopBridge(object(), provider, replace(_policy(), allowed_app_ids=apps), clock=lambda: NOW_SECONDS)
    try:
        await _handle(bridge, _event(_command("screenshot", parameters={"app": PRIMARY_SCREEN_APP_ID})))
        response = _response(transport)
        assert not response.ok
        assert response.error == "Could not capture the Windows primary screen."
        grab.assert_called_once_with(all_screens=False)
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_control_is_denied_without_local_lease(transport: AsyncMock) -> None:
    """Cloud configuration alone cannot enable semantic or fallback control."""
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)
    command = _command(
        "click_element",
        parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0},
    )

    await _handle(bridge, _event(command))

    response = _response(transport)
    assert not response.ok
    assert response.error == "Desktop control is disabled; this bridge is observe-only."
    assert provider.calls == []


@pytest.mark.asyncio
async def test_control_lease_uses_monotonic_deadline(transport: AsyncMock) -> None:
    """Rolling the wall clock backward cannot extend locally granted control."""
    wall_clock = [NOW_SECONDS]
    monotonic_clock = [100.0]
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: wall_clock[0],
        monotonic_clock=lambda: monotonic_clock[0],
    )
    wall_clock[0] = 5.0
    monotonic_clock[0] = 111.0

    await _handle(
        bridge,
        _event(
            _command(
                "click",
                parameters={"app": APP_ID, "state_id": "state-1", "x": 10, "y": 20, "button": "left"},
            ),
        ),
    )

    assert _response(transport).error == "Local desktop control lease has expired."
    assert provider.calls == []


@pytest.mark.asyncio
async def test_control_lease_expires_across_system_sleep(transport: AsyncMock) -> None:
    """Wall time expiry revokes control even when the macOS monotonic clock paused during sleep."""
    wall_clock = [NOW_SECONDS]
    monotonic_clock = [100.0]
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: wall_clock[0],
        monotonic_clock=lambda: monotonic_clock[0],
    )
    wall_clock[0] = 21.0
    command = replace(
        _command(
            "click",
            parameters={"app": APP_ID, "state_id": "state-1", "x": 10, "y": 20, "button": "left"},
        ),
        issued_at_ms=20_000,
        expires_at_ms=22_000,
    )

    await _handle(bridge, _event(command))

    assert _response(transport).error == "Local desktop control lease has expired."
    assert provider.calls == []


@pytest.mark.asyncio
async def test_semantic_action_returns_fresh_state_and_window_capture(transport: AsyncMock) -> None:
    """A leased semantic action is followed by new indexes and app-scoped visual feedback."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0},
            ),
        ),
    )

    response = _response(transport)
    assert response.ok
    assert response.result["state"] == STATE.to_result()
    assert provider.calls == [
        ("click_element", (APP_ID, "state-1", 0)),
        ("get_app_state", APP_ID),
        ("screenshot", (APP_ID, "state-1")),
    ]


@pytest.mark.asyncio
async def test_stale_state_is_a_safe_rejection_not_unknown_input(transport: AsyncMock) -> None:
    """Local stale-state validation happens before fallback input is attempted."""
    provider = FakeProvider(stale_state=True)
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "click",
                parameters={"app": APP_ID, "state_id": "old", "x": 10, "y": 20, "button": "left"},
            ),
        ),
    )

    response = _response(transport)
    assert not response.ok
    assert "stale" in (response.error or "")


@pytest.mark.asyncio
async def test_completed_action_is_partial_when_follow_up_state_fails(transport: AsyncMock) -> None:
    """A post-action observation failure warns against retrying known-completed input."""
    provider = FakeProvider(state_error_after=0)
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0},
            ),
        ),
    )

    response = _response(transport)
    assert response.ok
    assert response.screenshot is None
    assert response.result["action_completed"] is True
    assert response.result["follow_up_state"] == "failed"
    assert "do not repeat" in str(response.result["warning"])


@pytest.mark.asyncio
async def test_completed_action_is_partial_when_follow_up_capture_fails(transport: AsyncMock) -> None:
    """A capture failure after fresh state warns against retrying the action."""
    provider = FakeProvider(screenshot_error=True)
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0},
            ),
        ),
    )

    response = _response(transport)
    assert response.ok
    assert response.screenshot is None
    assert response.result["action_completed"] is True
    assert response.result["follow_up_screenshot"] == "failed"


@pytest.mark.asyncio
async def test_unexpected_control_failure_reports_unknown_outcome(transport: AsyncMock) -> None:
    """An input exception cannot make a potentially completed action look retryable."""
    provider = FakeProvider(click_error=True)
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "click",
                parameters={"app": APP_ID, "state_id": "state-1", "x": 10, "y": 20, "button": "left"},
            ),
        ),
    )

    response = _response(transport)
    assert response.ok
    assert response.result["action_outcome"] == "unknown"
    assert "do not repeat" in str(response.result["warning"])


@pytest.mark.asyncio
async def test_completed_action_is_partial_when_upload_fails(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An encrypted-media upload failure cannot make completed input look retryable."""
    monkeypatch.setattr(
        "mindroom.desktop.bridge.upload_encrypted_media",
        AsyncMock(side_effect=DesktopMediaError("Upload failed.")),
    )
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0},
            ),
        ),
    )

    response = _response(transport)
    assert response.ok
    assert response.screenshot is None
    assert response.result["action_completed"] is True


@pytest.mark.asyncio
async def test_requester_agent_replay_and_sequence_are_enforced(transport: AsyncMock) -> None:
    """Provenance and idempotency remain enforced before reading the allowed app."""
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)

    await _handle(bridge, _event(_command(requester_id="@mallory:example.org")))
    assert not _response(transport).ok
    assert provider.calls == []

    await _handle(bridge, _event(_command(request_id="bad-agent", agent_name="other")))
    assert not _response(transport).ok
    assert provider.calls == []

    first = _command(request_id="request-2", sequence=2)
    await _handle(bridge, _event(first))
    first_response_content = transport.await_args.kwargs["content"]
    await _handle(bridge, _event(first))
    assert transport.await_args.kwargs["content"] == first_response_content
    assert provider.calls == [("get_app_state", APP_ID), ("screenshot", (APP_ID, "state-1"))]

    await _handle(bridge, _event(_command("status", request_id="request-2", sequence=2)))
    assert "reused with different command content" in (_response(transport).error or "")
    assert provider.calls == [("get_app_state", APP_ID), ("screenshot", (APP_ID, "state-1"))]

    await _handle(bridge, _event(_command(request_id="request-3", sequence=2)))
    assert "sequence" in (_response(transport).error or "")


@pytest.mark.asyncio
async def test_escape_settles_queued_input_without_replaying_started_control_after_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport: AsyncMock,
) -> None:
    """Graceful stop persists exact queued refusals, preserving started uncertainty and unrelated reads."""
    journal_path = tmp_path / "desktop_bridge" / "command_journal.json"
    provider = FakeProvider()
    command = _command(
        "click",
        parameters={"app": APP_ID, "state_id": "state-1", "x": 10, "y": 20, "button": "left"},
    )
    first_bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        journal_path=journal_path,
        escape_monitor_factory=lambda _: SimpleNamespace(start=lambda: True, stop=lambda **_: None),
        display_sleep_assertion=DisplaySleepAssertion(create_assertion=lambda _reason: None),
    )
    monkeypatch.setattr(first_bridge, "_execute_safely", AsyncMock(side_effect=asyncio.CancelledError))

    with pytest.raises(asyncio.CancelledError):
        await _handle(first_bridge, _event(command))

    transport.assert_not_awaited()
    queued = _command("launch_app", request_id="queued", sequence=2)
    read = _command("get_app_state", request_id="read", sequence=3, parameters={"app": APP_ID, "observation": "tree"})
    await first_bridge.on_to_device_event(_event(queued))
    [stale] = first_bridge._journal.queued()
    await first_bridge.on_to_device_event(_event(read))
    with first_bridge._active_control_scope(controller_journal_key(CONTROLLER)):
        await asyncio.to_thread(first_bridge._on_physical_escape)
    await first_bridge.stop()
    assert transport.await_count == 1
    rejected = _response(transport)
    assert rejected.request_id == "queued"
    assert not rejected.ok
    assert rejected.result == {"action_outcome": "not_sent", "requires_requery": True, "interrupted_by_user": True}
    first_bridge.close()

    restarted_bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        journal_path=journal_path,
    )
    try:
        await restarted_bridge._execute_entry(stale)
        assert provider.calls == []
        await _handle(restarted_bridge, _event(queued))
        replies = [DesktopResponse.from_content(call.kwargs["content"]) for call in transport.await_args_list]
        assert replies.count(rejected) == 2
        assert any(reply.ok and reply.request_id == "read" for reply in replies)
        await _handle(restarted_bridge, _event(command))
        assert _response(transport).result["action_outcome"] == "unknown"
        assert provider.calls == [("get_app_state", APP_ID)]
    finally:
        restarted_bridge.close()


@pytest.mark.asyncio
async def test_completed_response_is_replayed_after_bridge_restart(tmp_path: Path, transport: AsyncMock) -> None:
    """A completed durable record returns its cached response without repeating local work."""
    journal_path = tmp_path / "desktop_bridge" / "command_journal.json"
    provider = FakeProvider()
    command = _command()
    first_bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
        journal_path=journal_path,
    )
    await _handle(first_bridge, _event(command))
    first_response_content = transport.await_args.kwargs["content"]

    restarted_bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
        journal_path=journal_path,
    )
    await _handle(restarted_bridge, _event(command))

    assert transport.await_args.kwargs["content"] == first_response_content
    assert provider.calls == [("get_app_state", APP_ID), ("screenshot", (APP_ID, "state-1"))]


@pytest.mark.skipif(os.name == "nt", reason="Unix permission bits are not authoritative on Windows")
@pytest.mark.asyncio
async def test_bridge_refuses_permissive_command_journal(tmp_path: Path, transport: AsyncMock) -> None:
    """A restored journal cannot expose retained desktop or browser response content."""
    journal_path = tmp_path / "desktop_bridge" / "command_journal.json"
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
        journal_path=journal_path,
    )
    await _handle(bridge, _event(_command()))
    transport.assert_awaited_once()
    journal_path.chmod(0o644)

    with pytest.raises(DesktopCommandJournalError, match="group or other users"):
        DesktopBridge(
            client=object(),
            provider=FakeProvider(),
            policy=_policy(),
            clock=lambda: NOW_SECONDS,
            journal_path=journal_path,
        )


def test_setup_binding_check_rejects_corrupt_journal(tmp_path: Path) -> None:
    """Setup's read-only pre-check accepts a valid journal and fails closed on corruption."""
    journal_path = desktop_journal_path(tmp_path)
    DesktopBridge(object(), FakeProvider(), _policy(), journal_path=journal_path).close()

    check_controller_binding(tmp_path)
    journal_path.write_bytes(b"corrupt")
    with pytest.raises(DesktopCommandJournalError):
        check_controller_binding(tmp_path)


OTHER_APP_ID = "com.example.Terminal"
CLICK = {"state_id": "state-1", "x": 10, "y": 20, "button": "left"}


def _granting_bridge(provider: FakeProvider, now: list[float]) -> DesktopBridge:
    """Return an observe-only bridge, as every bridge starts, whose monotonic clock reads ``now[0]``."""
    return DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
    )


async def _app_error(
    bridge: DesktopBridge,
    transport: AsyncMock,
    action: str,
    app_id: str,
    sequence: int,
) -> str | None:
    """Run one app command against the states the fake provider itself returned, and return its refusal."""
    parameters = {"app": app_id, **(CLICK if action == "click" else {})}
    command = _command(action, request_id=f"r{sequence}", sequence=sequence, parameters=parameters)
    await bridge.on_to_device_event(_event(command))
    await _execute(bridge)
    await bridge._deliver_pending()
    return _response(transport).error


@pytest.mark.asyncio
async def test_computer_control_never_expires_and_a_timed_lease_keeps_to_the_saved_apps(transport: AsyncMock) -> None:
    """Control of the computer has no lease and outlives any duration; a timed lease reaches no unsaved app."""
    now = [NOW_SECONDS]
    provider = FakeProvider()
    bridge = _granting_bridge(provider, now)

    bridge.grant_local_control(60)
    assert bridge.local_status()["control_scope"] == "saved_apps"
    assert "allowlist" in (await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 1) or "")
    status = bridge.grant_local_control(computer=True)
    now[0] += 10_000_000

    assert (status["gui_mode"], status["lease_expires_at_ms"], status["lease_remaining_seconds"]) == (
        "control",
        None,
        0.0,
    )
    assert json.loads(json.dumps(bridge.local_status(), allow_nan=False))["control_scope"] == "computer"
    assert await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 2) is None
    assert await _app_error(bridge, transport, "click", OTHER_APP_ID, 3) is None
    assert bridge.revoke_local_control()["gui_mode"] == "observe_only"
    assert "no longer active" in (await _app_error(bridge, transport, "click", OTHER_APP_ID, 4) or "")
    assert "observe-only" in (await _app_error(bridge, transport, "click", APP_ID, 5) or "")


class _EndingProvider(FakeProvider):
    """End control while an input is in flight, as Revoke does without interrupting it."""

    bridge: DesktopBridge
    fence_after_click = False

    def click(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        button: str,
        **_extra: object,
    ) -> None:
        super().click(
            destination=destination,
            x=x,
            y=y,
            button=button,
        )
        if self.fence_after_click:
            self.bridge.fence()
        else:
            self.bridge.revoke_local_control()


@pytest.mark.asyncio
@pytest.mark.parametrize(("app_id", "observed"), [(OTHER_APP_ID, False), (APP_ID, True)])
async def test_no_new_observation_starts_once_the_app_left_the_scope(
    transport: AsyncMock,
    app_id: str,
    observed: bool,
) -> None:
    """Revoke during an input keeps its receipt, and only a saved app is read again afterwards, as on main."""
    provider = _EndingProvider()
    bridge = provider.bridge = _granting_bridge(provider, [NOW_SECONDS])
    bridge.grant_local_control(computer=True)
    assert await _app_error(bridge, transport, "get_app_state", app_id, 1) is None
    calls = len(provider.calls)

    assert await _app_error(bridge, transport, "click", app_id, 2) is None

    result = _response(transport).result
    assert result["action_completed"] is True
    assert ("state" in result, _response(transport).screenshot is not None) == (observed, observed)
    assert ("warning" in result) is not observed
    assert [name for name, _ in provider.calls[calls:]] == ["click", *(["get_app_state", "screenshot"] * observed)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app_id", "stop", "expected"),
    [
        (OTHER_APP_ID, False, "Whole-computer control is no longer active. Ask the user to resume control."),
        (APP_ID, True, "Desktop access stopped before a new observation could be taken."),
    ],
    ids=["hud-stop", "stop-access"],
)
async def test_batch_stop_keeps_partial_receipt_without_follow_up(
    transport: AsyncMock,
    app_id: str,
    *,
    stop: bool,
    expected: str,
) -> None:
    """Both stop paths block the next step and follow-up without losing the posted step's receipt."""
    provider = _EndingProvider()
    provider.fence_after_click = stop
    bridge = provider.bridge = _granting_bridge(provider, [NOW_SECONDS])
    bridge.grant_local_control(computer=True)
    assert await _app_error(bridge, transport, "get_app_state", app_id, 1) is None
    state_id = _response(transport).result["state"]["state_id"]
    provider.calls.clear()

    step = {"action": "click", "x": 10, "y": 10, "button": "left"}
    await _send(bridge, "batch", 2, app=app_id, state_id=state_id, steps=[step, step])

    response = _response(transport)
    assert response.ok
    assert response.result["action_outcome"] == "partial"
    assert response.result["completed_steps"] == 1
    assert response.result["failed_step"]["error"] == expected
    assert response.result["follow_up_state"] == "skipped"
    assert "no follow-up observation was taken" in response.result["warning"]
    assert "state" not in response.result
    assert response.screenshot is None
    assert [name for name, _ in provider.calls] == ["click"]
    bridge.close()


@pytest.mark.asyncio
async def test_computer_scope_targets_every_app_but_mindroom(transport: AsyncMock) -> None:
    """Computer scope lists, observes, launches, and controls any app, but never MindRoom itself."""
    now = [NOW_SECONDS]
    provider = FakeProvider(running_apps=[DesktopApp(OTHER_APP_ID, "Terminal", True)])
    bridge = _granting_bridge(provider, now)

    assert "allowlist" in (await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 1) or "")  # As on main.
    bridge.grant_local_control(computer=True)

    await _handle(bridge, _event(_command("list_apps", request_id="r2", sequence=2)))
    assert [app["id"] for app in _response(transport).result["apps"]] == [APP_ID, OTHER_APP_ID]
    for sequence, action in enumerate(("get_app_state", "launch_app", "click"), start=3):
        assert await _app_error(bridge, transport, action, OTHER_APP_ID, sequence) is None
        assert "allowlist" in (
            await _app_error(bridge, transport, action, "chat.mindroom.menubar", sequence + 10) or ""
        )
    await _handle(bridge, _event(_command("status", request_id="r20", sequence=20)))
    assert _response(transport).result["bridge"]["control_scope"] == "computer"
    assert "control_lease_expires_at_ms" not in _response(transport).result["bridge"]
    assert "chat.mindroom.menubar" not in repr(provider.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["revoke", "stop", "saved_apps_grant"])
async def test_computer_scope_ends_with_its_grant(transport: AsyncMock, ending: str) -> None:
    """Revoke, stop, and a later saved-apps lease all return to the saved apps, for the provider too."""
    now = [NOW_SECONDS]
    provider = FakeProvider(running_apps=[DesktopApp(OTHER_APP_ID, "Terminal", True)])
    bridge = _granting_bridge(provider, now)
    bridge.grant_local_control(computer=True)
    assert await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 1) is None
    calls = list(provider.calls)

    if ending == "revoke":
        bridge.revoke_local_control()
    elif ending == "saved_apps_grant":
        bridge.grant_local_control(60)
    else:
        await bridge.stop()

    assert bridge.local_status()["control_scope"] == "saved_apps"
    if ending == "stop":
        return
    expected = "no longer active" if ending == "revoke" else "allowlist"
    assert expected in (await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 2) or "")
    assert provider.calls == calls
    await _handle(bridge, _event(_command("list_apps", request_id="r3", sequence=3)))
    assert _response(transport).result["apps"] == [DesktopApp(APP_ID, "Editor", True).to_result()]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["get_app_state", "keypress"])
@pytest.mark.parametrize("queued", [False, True], ids=["admission", "execution"])
async def test_revoked_computer_scope_asks_user_to_resume(transport: AsyncMock, action: str, queued: bool) -> None:
    """The HUD's unscoped revoke denies new and queued commands without asking for an allowlist edit."""
    provider = FakeProvider()
    bridge = _granting_bridge(provider, [NOW_SECONDS])
    bridge.grant_local_control(computer=True)
    assert await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 1) is None
    calls = list(provider.calls)
    parameters: dict[str, object] = {"app": OTHER_APP_ID}
    if action == "keypress":
        parameters |= {"state_id": _response(transport).result["state"]["state_id"], "keys": ["enter"]}
    event = _event(_command(action, request_id="r2", sequence=2, parameters=parameters))
    if queued:
        await bridge.on_to_device_event(event)

    status = bridge.revoke_local_control()
    assert status["control_available"] is False
    assert "interrupted_by_user" not in status
    if not queued:
        await bridge.on_to_device_event(event)
    await _execute(bridge)
    await bridge._deliver_pending()

    response = _response(transport)
    assert response.error == "Whole-computer control is no longer active. Ask the user to resume control."
    assert "requires_requery" not in response.result
    assert provider.calls == calls
    bridge.grant_local_control(computer=True, controller_key=controller_journal_key(CONTROLLER))
    assert await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 3) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("paused_first", [False, True])
async def test_controller_scoped_revoke_keeps_the_allowlist_error(transport: AsyncMock, paused_first: bool) -> None:
    """Edit limits revokes Full Access, including any previous HUD pause for that controller."""
    provider = FakeProvider()
    bridge = _granting_bridge(provider, [NOW_SECONDS])
    bridge.grant_local_control(computer=True)
    if paused_first:
        bridge.revoke_local_control()
        assert "no longer active" in (await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 1) or "")

    bridge.revoke_local_control(controller_key=controller_journal_key(CONTROLLER))
    assert await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 2) == (
        "Desktop command must target an application in the local allowlist."
    )
    assert provider.calls == []


@pytest.mark.asyncio
async def test_expired_saved_apps_lease_keeps_allowlist_after_computer_scope(transport: AsyncMock) -> None:
    """A bounded saved-apps grant replaces the previous computer scope, even after the lease expires."""
    now = [NOW_SECONDS]
    provider = FakeProvider()
    bridge = _granting_bridge(provider, now)
    bridge.grant_local_control(computer=True)
    bridge.revoke_local_control()
    bridge.grant_local_control(60)
    assert await _app_error(bridge, transport, "get_app_state", APP_ID, 1) is None

    calls = list(provider.calls)
    now[0] += 61
    assert await _app_error(bridge, transport, "get_app_state", OTHER_APP_ID, 2) == (
        "Desktop command must target an application in the local allowlist."
    )
    assert await _app_error(bridge, transport, "click", APP_ID, 3) == "Local desktop control lease has expired."
    assert provider.calls == calls


@pytest.mark.asyncio
async def test_revoked_computer_scope_keeps_hard_block_errors(transport: AsyncMock) -> None:
    """A revoke does not change the errors for apps that computer scope cannot reach."""
    bridge = _granting_bridge(FakeProvider(), [NOW_SECONDS])
    bridge.grant_local_control(computer=True)
    bridge.revoke_local_control()

    assert await _app_error(bridge, transport, "get_app_state", "chat.mindroom.menubar", 1) == (
        "Desktop command must target an application in the local allowlist."
    )
    protected_app = "com.apple.SecurityAgent"
    assert await _app_error(bridge, transport, "get_app_state", protected_app, 2) == protected_security_app_error(
        protected_app,
    )


def test_control_can_never_be_granted_remotely() -> None:
    """Granting control exists only on the local native channel; no remote command names it."""
    for action in ("grant_control", "grant_local_control", "revoke_control"):
        with pytest.raises(DesktopProtocolError, match="Unsupported desktop action"):
            DesktopCommand.from_content({**_command("status").to_content(), "action": action})


def test_control_without_expiry_exists_only_as_a_local_grant() -> None:
    """A policy naming control with no lease grants nothing: only the local grant makes control without expiry."""
    policy = replace(_policy(), allow_control=True)
    bridge = DesktopBridge(client=object(), provider=FakeProvider(), policy=policy, clock=lambda: NOW_SECONDS)

    assert bridge.local_status()["control_available"] is False
    assert bridge._control_policy_error() == "Local desktop control lease has expired."


@pytest.mark.asyncio
async def test_computer_scope_app_list_fits_one_reply_and_keeps_the_primary_screen(transport: AsyncMock) -> None:
    """Every running app may not fit one reply, so the list is trimmed, says so, and still offers the primary screen."""
    running = [DesktopApp(f"com.example.App{index:05d}", f"App {index}", True) for index in range(5_000)]
    provider = FakeProvider(running_apps=[*running, DesktopApp("primary-screen", "Primary Screen", True)])
    bridge = _granting_bridge(provider, [NOW_SECONDS])
    bridge.grant_local_control(computer=True)

    await _handle(bridge, _event(_command("list_apps")))

    response = _response(transport)
    assert response.content_bytes() <= MAX_INLINE_RESPONSE_BYTES
    assert response.result["apps_truncated"] is True
    assert response.result["apps"][0]["id"] == "primary-screen"
    assert 1 < len(response.result["apps"]) < len(running)


@pytest.mark.asyncio
async def test_admission_persists_without_running_the_desktop(transport: AsyncMock, tmp_path: Path) -> None:
    """The sync consumer can acknowledge an admitted command before desktop work starts."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
        journal_path=tmp_path / "commands.sqlite3",
    )
    await bridge.on_to_device_event(_event(_command("status")))
    assert provider.calls == []
    transport.assert_not_awaited()

    await _execute(bridge)
    assert provider.calls == [("status", None)]
    transport.assert_not_awaited()
    await bridge._deliver_pending()
    assert _response(transport).ok


@pytest.mark.asyncio
async def test_failed_response_delivery_retries_without_repeating_action(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """An unavailable Matrix connection leaves an exact result pending for a later send."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
        journal_path=tmp_path / "commands.sqlite3",
    )
    await bridge.on_to_device_event(_event(_command("status")))
    await _execute(bridge)
    transport.side_effect = OlmToDeviceError("offline")
    await bridge._deliver_pending()
    first_content = transport.await_args.kwargs["content"]
    transport.side_effect = None
    await bridge._deliver_pending()
    assert transport.await_args.kwargs["content"] == first_content
    assert provider.calls == [("status", None)]
    assert _response(transport).ok


@pytest.mark.asyncio
async def test_queued_command_rechecks_expiry_before_execution(transport: AsyncMock) -> None:
    """Admission does not grant permission to act after the command expires."""
    now = NOW_SECONDS
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: now)
    await bridge.on_to_device_event(_event(_command("status")))
    now += 120
    await _execute(bridge)
    await bridge._deliver_pending()
    assert provider.calls == []
    assert not _response(transport).ok
    assert "expired" in (_response(transport).error or "")


@pytest.mark.asyncio
async def test_slow_action_does_not_block_new_durable_admission(transport: AsyncMock) -> None:
    """The Matrix consumer can retain new commands while a browser action is running."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowBrowser(FakeBrowserProvider):
        async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
            entered.set()
            await release.wait()
            return await super().execute(action, parameters)

    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=True, browser_enabled=True),
        browser_provider=SlowBrowser(),
        clock=lambda: NOW_SECONDS,
    )
    first = _command(
        "browser_control",
        parameters={"browser_action": "navigate", "browser_parameters": {"url": "https://example.org"}},
    )
    await bridge.on_to_device_event(_event(first))
    worker = asyncio.create_task(_execute(bridge))
    try:
        await entered.wait()
        await bridge.on_to_device_event(_event(first))
        await bridge.on_to_device_event(_event(_command("status", request_id="request-2", sequence=2)))
        assert [entry.command.request_id for entry in bridge._journal.queued()] == ["request-2"]
        transport.assert_not_awaited()
    finally:
        release.set()
        await worker
    await _execute(bridge)
    await bridge._deliver_pending()
    assert transport.await_count == 2


@pytest.mark.asyncio
async def test_controller_revocation_between_admission_and_execution_blocks_action(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued command must not use a device identity revoked after its admission."""
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)
    await bridge.on_to_device_event(_event(_command("status")))
    monkeypatch.setattr(
        "mindroom.desktop.bridge.resolve_pinned_device",
        AsyncMock(side_effect=OlmToDeviceError("Controller identity changed.")),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    assert provider.calls == []
    assert not _response(transport).ok


@pytest.mark.asyncio
async def test_tree_observation_skips_pixels_and_returns_fresh_semantics(transport: AsyncMock) -> None:
    """A semantic-only read must not capture or upload the desktop."""
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=_policy(), clock=lambda: NOW_SECONDS)
    await _handle(bridge, _event(_command("get_app_state", parameters={"app": APP_ID, "observation": "tree"})))
    response = _response(transport)
    assert response.ok
    assert response.screenshot is None
    assert response.result["state"]["state_id"] == "state-1"
    assert response.result["observation"]["mode"] == "tree"
    assert response.result["metrics"]["screenshot_bytes"] == 0
    assert provider.calls == [("get_app_state", APP_ID)]


@pytest.mark.asyncio
async def test_tree_followup_preserves_completed_action_without_capture(transport: AsyncMock) -> None:
    """Semantic control returns fresh state without an unnecessary image round trip."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )
    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0, "observation": "tree"},
            ),
        ),
    )
    response = _response(transport)
    assert response.ok
    assert response.result["action_completed"] is True
    assert response.screenshot is None
    assert response.result["state"]["state_id"] == "state-1"
    assert provider.calls == [("click_element", (APP_ID, "state-1", 0)), ("get_app_state", APP_ID)]


def test_local_control_grant_expiry_and_revocation() -> None:
    """Only explicit local grants create a bounded lease, and revocation is immediate."""
    now = 10.0
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(),
        clock=lambda: now,
        monotonic_clock=lambda: now,
    )
    assert bridge.local_status()["control_available"] is False
    assert bridge.grant_local_control(60)["lease_remaining_seconds"] == 60
    now += 61
    assert bridge.local_status()["control_available"] is False
    bridge.grant_local_control(60)
    assert bridge.revoke_local_control()["control_available"] is False
    for duration in (True, 0, 3601, None):
        with pytest.raises(ValueError, match="60 to 3600 seconds over the saved apps"):
            bridge.grant_local_control(duration)
    # The computer is granted only until revoked, and only by the exact flag.
    for duration, computer in ((60, True), (None, 1), (None, "yes")):
        with pytest.raises(ValueError, match="60 to 3600 seconds over the saved apps"):
            bridge.grant_local_control(duration, computer=computer)
    assert bridge.local_status()["control_available"] is False


@pytest.mark.asyncio
async def test_local_stop_fences_admission_without_consuming_command(transport: AsyncMock) -> None:
    """A shutting-down helper cannot silently acknowledge unexecuted commands."""
    bridge = DesktopBridge(client=object(), provider=FakeProvider(), policy=_policy(), clock=lambda: NOW_SECONDS)
    await bridge.stop()
    with pytest.raises(_DesktopBridgeStoppedError):
        await bridge.on_to_device_event(_event(_command("status")))
    transport.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["get_app_state", "list_apps"])
async def test_local_stop_fences_app_read_waiting_for_pin(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Neither a saved-app read nor an inventory can start after Stop fences the bridge."""
    provider = FakeProvider()
    bridge = _granting_bridge(provider, [NOW_SECONDS])
    verifying, release = asyncio.Event(), asyncio.Event()

    async def verify_pin(*_args: object) -> None:
        verifying.set()
        await release.wait()

    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", verify_pin)
    parameters = {"app": APP_ID, "observation": "tree"} if action == "get_app_state" else {}
    command = _command(action, parameters=parameters)
    try:
        await bridge.on_to_device_event(_event(command))
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(bridge._execute_pending(shell_starts=False))
            await verifying.wait()
            bridge.fence()
            release.set()
        await bridge.stop()

        assert provider.calls == []
        entry = bridge._journal.get(command.request_id)
        assert entry is not None
        assert entry.state == "queued"
        transport.assert_not_awaited()
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [True, False], ids=["stop", "revoke"])
async def test_local_stop_discards_fresh_inventory_from_an_in_flight_provider(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stop: bool,
) -> None:
    """Fence a collection already in flight, not a recorded inventory waiting for delivery."""
    provider = FakeProvider()
    bridge = _granting_bridge(provider, [NOW_SECONDS])
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    saved = DesktopApp(APP_ID, "Fresh Editor Name", True)

    def collect_after_fence() -> list[DesktopApp]:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return [saved, DesktopApp(OTHER_APP_ID, "Unsaved Terminal", True)]

    monkeypatch.setattr(provider, "list_apps", collect_after_fence)
    try:
        bridge.grant_local_control(computer=True)
        await bridge.on_to_device_event(_event(_command("list_apps")))
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(bridge._execute_pending(shell_starts=False))
            try:
                await entered.wait()
                if stop:
                    bridge.fence()
                else:
                    bridge.revoke_local_control()
            finally:
                release.set()

        if stop:
            await bridge.stop()
            response = _response(transport)
            assert not response.ok
            assert response.error == "Desktop access stopped before a new observation could be taken."
            assert "apps" not in response.result
        else:
            await bridge._deliver_pending()
            response = _response(transport)
            assert response.ok
            assert response.result["apps"] == [saved.to_result()]
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [True, False], ids=["stop", "revoke"])
async def test_local_stop_drains_posted_click_without_follow_up(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stop: bool,
) -> None:
    """Stop keeps the posted click receipt but skips a new observation; Revoke still permits saved-app reads."""
    provider = FakeProvider()
    bridge = _granting_bridge(provider, [NOW_SECONDS])
    posted, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    click = provider.click

    def hold_click(*, destination: InputDestination, x: int, y: int, button: str, **_kwargs: object) -> None:
        click(destination=destination, x=x, y=y, button=button)
        loop.call_soon_threadsafe(posted.set)
        assert release.wait(5)

    monkeypatch.setattr(provider, "click", hold_click)
    try:
        bridge.grant_local_control(60)
        assert await _app_error(bridge, transport, "get_app_state", APP_ID, 1) is None
        state_id = _response(transport).result["state"]["state_id"]
        provider.calls.clear()
        transport.reset_mock()
        command = _command(
            "click",
            request_id="posted-click",
            sequence=2,
            parameters={"app": APP_ID, **CLICK, "state_id": state_id, "button": "left", "observation": "tree"},
        )
        await bridge.on_to_device_event(_event(command))
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(bridge._execute_pending(shell_starts=False))
            try:
                await posted.wait()
                if stop:
                    bridge.fence()
                else:
                    bridge.revoke_local_control()
            finally:
                release.set()
        if stop:
            await bridge.stop()
        else:
            await bridge._deliver_pending()

        transport.assert_awaited_once()
        response = _response(transport)
        assert response.ok
        assert response.result["action_completed"] is True
        assert ("state" in response.result) is not stop
        assert [name for name, _ in provider.calls] == (["click"] if stop else ["click", "get_app_state"])
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_observed_opaque_ref_drives_exact_semantic_target(transport: AsyncMock) -> None:
    """A ref returned through the wire must resolve before the provider receives input."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )
    await _handle(bridge, _event(_command("get_app_state", parameters={"app": APP_ID, "observation": "tree"})))
    observed = _response(transport).result["state"]
    command = _command(
        "click_element",
        request_id="next",
        sequence=2,
        parameters={
            "app": APP_ID,
            "state_id": observed["state_id"],
            "element_ref": observed["elements"][0]["ref"],
            "observation": "tree",
        },
    )
    await bridge.on_to_device_event(_event(command))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert _response(transport).ok
    assert ("click_element", (APP_ID, "state-1", 0)) in provider.calls
    assert _response(transport).result["state"]["state_id"] == "state-2"


@pytest.mark.asyncio
async def test_bridge_rejects_reference_observed_by_another_allowed_requester(transport: AsyncMock) -> None:
    """Being allowlisted does not grant access to another caller's observed targets."""
    provider = FakeProvider()
    policy = replace(
        _policy(allow_control=True),
        allowed_requester_ids=frozenset({"@alice:example.org", "@bob:example.org"}),
    )
    bridge = DesktopBridge(client=object(), provider=provider, policy=policy, clock=lambda: NOW_SECONDS)
    await _handle(bridge, _event(_command("get_app_state", parameters={"app": APP_ID, "observation": "tree"})))
    command = _command(
        "click_element",
        request_id="next",
        sequence=2,
        requester_id="@bob:example.org",
        parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0},
    )
    await bridge.on_to_device_event(_event(command))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "scope" in _response(transport).error
    assert provider.calls == [("get_app_state", APP_ID)]


def _controller_event(controller: PinnedMatrixDevice, command: DesktopCommand) -> AuthenticatedToDeviceEvent:
    return AuthenticatedToDeviceEvent(
        source={"content": command.to_content()},
        sender=controller.user_id,
        type=DESKTOP_COMMAND_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice(
            controller.user_id,
            controller.device_id,
            "controller-curve-key",
            controller.ed25519,
        ),
    )


def _match_pinned(_client: object, event: AuthenticatedToDeviceEvent, expected: PinnedMatrixDevice) -> bool:
    sender = event.authenticated_sender
    return (sender.user_id, sender.device_id, sender.ed25519) == (
        expected.user_id,
        expected.device_id,
        expected.ed25519,
    )


def _two_controller_bridge(
    *,
    provider: FakeProvider,
    shell: DesktopShell | None = None,
    journal_path: Path | None = None,
) -> tuple[DesktopBridge, PinnedMatrixDevice, PinnedMatrixDevice, DesktopControllerPolicy, DesktopControllerPolicy]:
    ctrl_a = PinnedMatrixDevice("@ctrl-a:example.org", "DEV_A", "key-a")
    ctrl_b = PinnedMatrixDevice("@ctrl-b:example.org", "DEV_B", "key-b")
    policy_a = DesktopControllerPolicy(ctrl_a, frozenset({ALICE}), frozenset({"agent_a"}))
    policy_b = DesktopControllerPolicy(ctrl_b, frozenset({BOB}), frozenset({"agent_b"}))
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=ctrl_a,
            allowed_requester_ids=frozenset({ALICE}),
            allowed_agent_names=frozenset({"agent_a"}),
            allowed_app_ids=frozenset({APP_ID}),
            shell_enabled=shell is not None,
            controllers=(policy_a, policy_b),
        ),
        shell=shell,
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: NOW_SECONDS,
        journal_path=journal_path,
    )
    return bridge, ctrl_a, ctrl_b, policy_a, policy_b


def test_controller_removal_revokes_shell_even_if_journal_retirement_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed journal write must not leave a removed controller with local shell authority."""
    shell = Mock(spec=DesktopShell)
    bridge, removed, _, _, remaining = _two_controller_bridge(provider=FakeProvider(), shell=shell)
    retire = Mock(side_effect=DesktopCommandJournalError("Journal write failed."))
    monkeypatch.setattr(bridge._journal, "retire_controller", retire)
    try:
        with pytest.raises(DesktopCommandJournalError, match="Journal write failed"):
            bridge.update_controllers((remaining,))
        shell.cancel_disallowed_pending.assert_called_once()
        shell.revoke.assert_called_once_with(controller_key=controller_journal_key(removed))
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_shutdown_drain_allows_removal_but_not_new_pairing(transport: AsyncMock) -> None:
    """Removal during shutdown retires only that controller's work."""
    bridge, a, b, policy_a, _ = _two_controller_bridge(provider=FakeProvider())
    a_key, b_key = map(controller_journal_key, (a, b))
    try:
        for key in (a_key, b_key):
            bridge._journal.queue_response(DesktopResponse("status", "session", True, {}), key)
        bridge.fence()
        with pytest.raises(ValueError, match="stopping"):
            bridge.update_controllers((replace(policy_a, pairing_id="new"),))
        bridge.update_controllers((policy_a,))
        with pytest.raises(ValueError, match="stopping"):
            bridge.update_controllers((policy_a, replace(policy_a, controller=b)))
        assert all(key == a_key for _, key, _ in bridge._journal.pending_responses_with_controller())
        await bridge.stop()
        transport.assert_awaited_once()
        assert transport.await_args.args[1] == a
        assert not bridge._journal.pending_responses_with_controller()
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True], ids=["selected", "started"])
async def test_removed_pairing_retires_unsent_work_and_never_delivers_old_outcome(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    started: bool,
) -> None:
    """Selection doesn't cross a removal; a started executor records its actual outcome privately."""
    monkeypatch.setattr(desktop_bridge_module, "authenticated_sender_matches", _match_pinned)
    provider = FakeProvider()
    bridge, a, _, policy_a, policy_b = _two_controller_bridge(provider=provider)
    key = controller_journal_key(a)
    entered, resume = asyncio.Event(), asyncio.Event()
    execute = bridge._execute_safely

    async def hold(*args: Any) -> object:  # noqa: ANN401 - share the async gate across verification and execution
        result = await execute(*args) if started else None
        entered.set()
        await resume.wait()
        return result

    if started:
        monkeypatch.setattr(bridge, "_execute_safely", hold)
    else:
        monkeypatch.setattr(desktop_bridge_module, "resolve_pinned_device", hold)
    command = _command("status", requester_id=ALICE, agent_name="agent_a")
    await bridge.on_to_device_event(_event(command, a))
    try:
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            group.create_task(_execute(bridge))
            await entered.wait()
            bridge.update_controllers((policy_b,))
            retired = bridge._journal.get(command.request_id, key)
            assert retired.state == ("started" if started else "completed")
            bridge.update_controllers((policy_b, replace(policy_a, pairing_id="repaired")))
            resume.set()
        receipt = bridge._journal.get(command.request_id, key)
        assert receipt.state == "completed"
        assert receipt.response.ok is started
        if not started:
            assert receipt == retired
            assert receipt.response.result["action_outcome"] == "not_sent"
        assert provider.calls == ([("status", None)] if started else [])
        await bridge._deliver_pending()
        transport.assert_not_awaited()
        await _handle(bridge, _event(command, a))
        assert _response(transport) == receipt.response
    finally:
        resume.set()
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reopen", [False, True], ids=["blocked-admission", "orphan-outbox"])
async def test_removed_controller_releases_shared_journal_capacity(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reopen: bool,
) -> None:
    """Live retirement and a reopened orphan outbox both wake blocked admission."""
    monkeypatch.setattr(desktop_bridge_module, "authenticated_sender_matches", _match_pinned)
    path = tmp_path / "journal.sqlite3"
    provider = FakeProvider()
    bridge, a, b, _, policy_b = _two_controller_bridge(provider=provider, journal_path=path)
    a_key = controller_journal_key(a)
    old = _command("status", requester_id=ALICE, agent_name="agent_a")
    remaining = _command("status", request_id="new", requester_id=BOB, agent_name="agent_b")
    bridge._journal.admit(old, "old", a_key)
    if reopen:
        bridge._journal.remember_response(old, "old", DesktopResponse(old.request_id, old.session_id, True), a_key)
        policy = DesktopBridgePolicy(
            b,
            policy_b.allowed_requester_ids,
            policy_b.allowed_agent_names,
            frozenset({APP_ID}),
        )
        bridge.close()
        bridge = DesktopBridge(object(), provider, policy, journal_path=path, clock=lambda: NOW_SECONDS)
    bridge._journal._max_entries = 1
    try:
        with pytest.raises(DesktopCommandJournalFullError):
            await bridge.on_to_device_event(_event(remaining, b))
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            waiting = group.create_task(bridge.wait_for_capacity())
            await asyncio.sleep(0)
            assert not waiting.done()
            if reopen:
                await bridge._deliver_pending()
            else:
                bridge.update_controllers((policy_b,))
            await waiting
        assert not bridge._journal.has_pending_responses()
        assert bridge._journal.get(old.request_id, a_key).response.ok is reopen
        transport.assert_not_awaited()
        await bridge.on_to_device_event(_event(remaining, b))
        assert bridge._journal.get(old.request_id, a_key) is None
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_queued_shell_request_with_same_id_needs_its_own_local_approval(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Killing the first controller's request never transfers its approval to the queued controller."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", _match_pinned)
    bridge, ctrl_a, ctrl_b, _, _ = _two_controller_bridge(provider=FakeProvider(), shell=_local_shell())
    key_a, key_b = controller_journal_key(ctrl_a), controller_journal_key(ctrl_b)
    run_a = replace(_run_shell("touch a.txt", tmp_path), agent_name="agent_a")
    run_b = replace(_run_shell("printf second > b.txt", tmp_path, requester_id=BOB), agent_name="agent_b")
    await bridge.on_to_device_event(_controller_event(ctrl_a, run_a))
    await bridge.on_to_device_event(_controller_event(ctrl_b, run_b))
    start_lane = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    try:
        first = await _wait_for_pending_shell(bridge)
        assert (first["controller_key"], first["request_id"]) == (key_a, run_a.request_id)
        cancel = _command(
            "kill_shell",
            request_id="cancel",
            sequence=2,
            agent_name="agent_a",
            parameters={"request_id": run_a.request_id},
        )
        await _handle(bridge, _controller_event(ctrl_a, cancel))
        [cancelled] = [
            call.kwargs["content"]
            for call in transport.await_args_list
            if call.kwargs["content"]["request_id"] == "cancel"
        ]
        assert DesktopResponse.from_content(cancelled).result["state"] == "cancelled"

        second = await _wait_for_pending_shell(bridge)
        assert (second["controller_key"], second["request_id"]) == (key_b, run_a.request_id)
        for stale_id in (str(first["approval_id"]), run_a.request_id):
            with pytest.raises(DesktopShellError, match="No matching pending shell command"):
                bridge.decide_local_shell(stale_id, approved=True, auto_approve_seconds=300)
        status = bridge.local_status()
        assert status["shell"]["pending"] == second
        assert status["controllers"][key_b]["shell"]["auto_approve_remaining_seconds"] == 0
        assert not (tmp_path / "b.txt").exists()

        bridge.decide_local_shell(str(second["approval_id"]), approved=True, auto_approve_seconds=0)
        await asyncio.wait_for(start_lane, timeout=2)
        assert (tmp_path / "b.txt").read_text() == "second"
        assert not (tmp_path / "a.txt").exists()
    finally:
        await bridge.stop()
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requester", "agent", "held"),
    [(BOB, "agent_a", False), (ALICE, "other_agent", False), (BOB, "agent_a", True), (ALICE, "agent_a", False)],
    ids=["requester-removed", "agent-removed", "held-behind-input", "still-allowed"],
)
async def test_controller_update_withdraws_only_disallowed_shell_approvals(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    requester: str,
    agent: str,
    *,
    held: bool,
) -> None:
    """A still-paired controller cannot get a withdrawn command approved after narrowing its allowlist."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", _match_pinned)
    shell = _local_shell()
    bridge, ctrl_a, _, policy_a, policy_b = _two_controller_bridge(provider=FakeProvider(), shell=shell)
    broader = replace(
        policy_a,
        allowed_requester_ids=frozenset({ALICE, BOB}),
        allowed_agent_names=frozenset({"agent_a", "other_agent"}),
    )
    bridge.update_controllers((broader, policy_b))
    run = replace(_run_shell("touch marker", tmp_path, requester_id=requester), agent_name=agent)
    await bridge.on_to_device_event(_controller_event(ctrl_a, run))
    allowed = (requester, agent) == (ALICE, "agent_a")
    try:
        with shell.agent_input() if held else nullcontext():
            start_lane = asyncio.create_task(bridge._execute_pending(shell_starts=True))
            if held:
                await asyncio.sleep(0)
                with pytest.raises(DesktopShellError, match="waiting for local approval"), shell.agent_input():
                    pytest.fail("the request never reached the approval gate")
                assert shell.status()["pending"] is None
                approval_id = None
            else:
                approval_id = str((await _wait_for_pending_shell(bridge))["approval_id"])

            status = bridge.update_controllers((policy_a, policy_b))
            if allowed:
                assert approval_id is not None
                assert status["shell"]["pending"]["approval_id"] == approval_id
                bridge.decide_local_shell(approval_id, approved=True, auto_approve_seconds=0)
            else:
                assert status["shell"]["pending"] is None
                if approval_id is not None:
                    with pytest.raises(DesktopShellError, match="No matching pending shell command"):
                        bridge.decide_local_shell(approval_id, approved=True, auto_approve_seconds=300)

        await asyncio.wait_for(start_lane, timeout=3)
        await bridge._deliver_pending()
        response = _response(transport)
        assert response.ok is allowed
        assert (tmp_path / "marker").exists() is allowed
        if not allowed:
            assert "cancelled before approval" in str(response.error)
    finally:
        await bridge.stop()
        bridge.close()


@pytest.mark.asyncio
async def test_two_controllers_per_controller_full_access_isolation(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GUI control, computer scope, and shell auto-approval granted to controller A never leak to controller B."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", _match_pinned)
    provider = FakeProvider(running_apps=[DesktopApp(OTHER_APP_ID, "Terminal", True)])
    bridge, ctrl_a, ctrl_b, _, _ = _two_controller_bridge(provider=provider, shell=_local_shell())
    key_a, key_b = controller_journal_key(ctrl_a), controller_journal_key(ctrl_b)

    async def send(ctrl: PinnedMatrixDevice, command: DesktopCommand) -> DesktopResponse:
        await _handle(bridge, _controller_event(ctrl, command))
        return _response(transport)

    try:
        # Cross-controller allowlist must not form a cross-product.
        cross = await send(
            ctrl_a,
            _command("status", request_id="cross", sequence=1, requester_id=BOB, agent_name="agent_b"),
        )
        assert not cross.ok
        assert "not allowed" in cross.error

        # Grant full computer control + shell auto-approve ONLY to controller A.
        bridge.grant_control(computer=True, controller_key=key_a)
        bridge.grant_local_shell(until_revoked=True, controller_key=key_a)

        launch_a = await send(
            ctrl_a,
            _command(
                "launch_app",
                request_id="la",
                sequence=2,
                requester_id=ALICE,
                agent_name="agent_a",
                parameters={"app": OTHER_APP_ID},
            ),
        )
        assert launch_a.ok
        assert ("launch_app", OTHER_APP_ID) in provider.calls

        shell_a = replace(
            _run_shell("printf from-a > a.txt", tmp_path, request_id="sh-a", sequence=3, requester_id=ALICE),
            agent_name="agent_a",
        )
        assert (await send(ctrl_a, shell_a)).ok
        assert (tmp_path / "a.txt").read_text() == "from-a"

        # Agent-facing status reflects each controller's own live grants.
        st_a = (
            await send(
                ctrl_a,
                _command("status", request_id="st-a", sequence=4, requester_id=ALICE, agent_name="agent_a"),
            )
        ).result["bridge"]
        st_b = (
            await send(
                ctrl_b,
                _command("status", request_id="st-b", sequence=1, requester_id=BOB, agent_name="agent_b"),
            )
        ).result["bridge"]
        assert (st_a["control_available"], st_a["control_scope"], st_a["shell"]["auto_approve_until_revoked"]) == (
            True,
            "computer",
            True,
        )
        assert (st_b["control_available"], st_b["control_scope"], st_b["shell"]["auto_approve_until_revoked"]) == (
            False,
            "saved_apps",
            False,
        )

        # Controller B is refused GUI control on both unsaved and saved apps.
        for seq, target_app, expected_error in ((2, OTHER_APP_ID, "allowlist"), (3, APP_ID, "observe-only")):
            refused = await send(
                ctrl_b,
                _command(
                    "launch_app",
                    request_id=f"lb-{seq}",
                    sequence=seq,
                    requester_id=BOB,
                    agent_name="agent_b",
                    parameters={"app": target_app},
                ),
            )
            assert not refused.ok
            assert expected_error in refused.error

        # Controller B shell still awaits approval; approve one background handle for B and start one for A.
        bg_b = replace(
            _run_shell("sleep 30", tmp_path, request_id="bg-b", sequence=4, requester_id=BOB),
            agent_name="agent_b",
            expires_at_ms=round((NOW_SECONDS + 60) * 1000),
        )
        await bridge.on_to_device_event(_controller_event(ctrl_b, bg_b))
        exec_b = asyncio.create_task(bridge._execute_pending(shell_starts=True))
        approval_id = str((await _wait_for_pending_shell(bridge))["approval_id"])
        bridge.decide_local_shell(approval_id, approved=True, auto_approve_seconds=0)
        await exec_b
        await bridge._deliver_pending()
        handle_b = str(_response(transport).result["handle"])

        bg_a = replace(
            _run_shell("sleep 30", tmp_path, request_id="bg-a", sequence=5, requester_id=ALICE),
            agent_name="agent_a",
            expires_at_ms=round((NOW_SECONDS + 60) * 1000),
        )
        assert (await send(ctrl_a, bg_a)).result["handle"] != handle_b

        # Grant B, revoke ONLY A: A loses GUI & shell handle while B's grant and handle survive.
        bridge.grant_control(60, controller_key=key_b)
        bridge.revoke_control(controller_key=key_a)
        bridge.revoke_local_shell(controller_key=key_a)

        after_a = await send(
            ctrl_a,
            _command(
                "launch_app",
                request_id="la-after",
                sequence=6,
                requester_id=ALICE,
                agent_name="agent_a",
                parameters={"app": APP_ID},
            ),
        )
        assert not after_a.ok
        assert "observe-only" in after_a.error
        check_b = await send(
            ctrl_b,
            replace(_handle_command("check_shell", handle_b, sequence=5, requester_id=BOB), agent_name="agent_b"),
        )
        assert check_b.ok
        assert check_b.result["state"] == "running"
        assert bridge.local_status()["controllers"][key_b]["control_available"] is True
    finally:
        await bridge.stop()
        bridge.close()


@pytest.mark.asyncio
async def test_responses_route_back_to_issuing_controller(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Responses deliver to the exact controller that issued each command, even for matching request/session IDs."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", _match_pinned)
    bridge, ctrl_a, ctrl_b, _, policy_b = _two_controller_bridge(provider=FakeProvider())
    try:
        cmd_a = _command(
            "status",
            request_id="same-req",
            session_id="same-sess",
            sequence=1,
            requester_id=ALICE,
            agent_name="agent_a",
        )
        cmd_b = _command(
            "status",
            request_id="same-req",
            session_id="same-sess",
            sequence=1,
            requester_id=BOB,
            agent_name="agent_b",
        )
        await bridge.on_to_device_event(_controller_event(ctrl_a, cmd_a))
        await bridge.on_to_device_event(_controller_event(ctrl_b, cmd_b))
        await _execute(bridge)
        await bridge._deliver_pending()
        assert [call.args[1] for call in transport.await_args_list] == [ctrl_a, ctrl_b]

        # Removing controller A revokes its access and ignores further commands from A while B continues working.
        bridge.grant_control(computer=True, controller_key=controller_journal_key(ctrl_a))
        bridge.update_controllers((policy_b,))
        transport.reset_mock()
        await bridge.on_to_device_event(
            _controller_event(ctrl_a, replace(cmd_a, request_id="after-remove", sequence=2)),
        )
        await bridge.on_to_device_event(
            _controller_event(ctrl_b, replace(cmd_b, request_id="after-remove", sequence=2)),
        )
        await _execute(bridge)
        await bridge._deliver_pending()
        assert [call.args[1] for call in transport.await_args_list] == [ctrl_b]
    finally:
        await bridge.stop()
        bridge.close()


@pytest.mark.asyncio
async def test_omitted_controller_key_grants_only_primary_while_revoke_clears_all(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """grant_control()/grant_local_shell() without controller_key grant ONLY primary; revoke() clears both."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", _match_pinned)
    shell = _local_shell()
    bridge, ctrl_a, ctrl_b, _, _ = _two_controller_bridge(provider=FakeProvider(), shell=shell)
    key_a, key_b = controller_journal_key(ctrl_a), controller_journal_key(ctrl_b)
    try:
        bridge.grant_control(computer=True)
        bridge.grant_local_shell(until_revoked=True)
        local = bridge.local_status()
        assert local["controllers"][key_a]["control_available"] is True
        assert local["controllers"][key_a]["control_scope"] == "computer"
        assert local["controllers"][key_a]["shell"]["auto_approve_until_revoked"] is True
        assert local["controllers"][key_b]["control_available"] is False
        assert local["controllers"][key_b]["shell"]["auto_approve_until_revoked"] is False

        # Controller B is still rejected for control actions.
        await bridge.on_to_device_event(
            _controller_event(
                ctrl_b,
                _command(
                    "launch_app",
                    request_id="b-denied",
                    sequence=1,
                    requester_id=BOB,
                    agent_name="agent_b",
                    parameters={"app": APP_ID},
                ),
            ),
        )
        await _execute(bridge)
        await bridge._deliver_pending()
        assert not _response(transport).ok
        assert "observe-only" in (_response(transport).error or "")

        # Grant B explicitly, then revoking without controller_key clears BOTH A and B.
        bridge.grant_control(60, controller_key=key_b)
        bridge.grant_local_shell(60, controller_key=key_b)
        bridge.revoke_control()
        bridge.revoke_local_shell()
        revoked = bridge.local_status()
        assert revoked["controllers"][key_a]["control_available"] is False
        assert revoked["controllers"][key_b]["control_available"] is False
        assert revoked["controllers"][key_a]["shell"]["auto_approve_until_revoked"] is False
        assert revoked["controllers"][key_b]["shell"]["auto_approve_remaining_seconds"] == 0

        for controller, requester, agent, error in (
            (ctrl_a, ALICE, "agent_a", "Whole-computer control is no longer active. Ask the user to resume control."),
            (ctrl_b, BOB, "agent_b", "Desktop command must target an application in the local allowlist."),
        ):
            command = _command(
                "get_app_state",
                request_id=f"read-after-revoke-{agent}",
                sequence=2,
                requester_id=requester,
                agent_name=agent,
                parameters={"app": OTHER_APP_ID},
            )
            await _handle(bridge, _controller_event(controller, command))
            assert _response(transport).error == error
    finally:
        await bridge.stop()
        bridge.close()


def test_bridge_policy_rejects_mismatched_single_element_controllers_tuple() -> None:
    """DesktopBridgePolicy never silently ignores a 1-element controllers tuple that disagrees with top-level fields."""
    other = PinnedMatrixDevice("@other:example.org", "OTHER", "other-key")
    with pytest.raises(ValueError, match=r"controllers\[0\]"):
        DesktopBridgePolicy(
            controller=CONTROLLER,
            allowed_requester_ids=frozenset({ALICE}),
            allowed_agent_names=frozenset({"computer"}),
            allowed_app_ids=frozenset({APP_ID}),
            controllers=(DesktopControllerPolicy(other, frozenset({BOB}), frozenset({"agent_b"})),),
        )


@pytest.mark.asyncio
async def test_agent_status_exposes_gui_permissions_ready(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent-facing bridge.status() exposes gui_permissions_ready so agents detect missing macOS permissions."""
    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ("Accessibility",))
    gui_bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(),
        clock=lambda: NOW_SECONDS,
    )
    await _handle(gui_bridge, _event(_command("status", request_id="s1", sequence=1)))
    missing_status = _response(transport).result["bridge"]
    assert missing_status["gui_available"] is True
    assert missing_status["gui_permissions_ready"] is False

    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ())
    await _handle(gui_bridge, _event(_command("status", request_id="s2", sequence=2)))
    ready_status = _response(transport).result["bridge"]
    assert ready_status["gui_available"] is True
    assert ready_status["gui_permissions_ready"] is True

    no_gui_bridge = _local_bridge(shell=_local_shell())
    await _handle(no_gui_bridge, _event(_command("status", request_id="s3", sequence=1)))
    no_gui_status = _response(transport).result["bridge"]
    assert no_gui_status["gui_available"] is False
    assert no_gui_status["gui_permissions_ready"] is False
    await no_gui_bridge.stop()
    no_gui_bridge.close()


@pytest.mark.asyncio
async def test_oversized_ax_state_fits_inline_and_drops_unreturned_elements(
    transport: AsyncMock,
) -> None:
    """Wire fitting preserves a tail focus path and its refs while dropping ordinary breadth."""
    big_elements = tuple(
        AccessibilityElement(
            index=i,
            depth=0 if i == 0 else 1,
            parent_index=None if i == 0 else 0,
            role="AXButton",
            subrole=None,
            name=f"button-{i:03d}-" + ("n" * 140),
            value="v" * 150,
            enabled=True,
            settable=False,
            bounds=WINDOW,
            actions=("AXPress",),
        )
        for i in range(128)
    )
    focus_parent = replace(big_elements[-2], role="AXGroup", name="Composer")
    focus = replace(
        big_elements[-1],
        depth=2,
        parent_index=focus_parent.index,
        role="AXTextArea",
        name="Distant note",
        focused=True,
    )
    big_elements = (*big_elements[:-2], focus_parent, focus)
    state_seq = iter(f"big-state-{n}" for n in range(1, 5))
    provider = FakeProvider()
    provider.get_app_state = lambda _app_id, *, include_elements=True, **_kwargs: AccessibilityState(  # type: ignore[method-assign]
        next(state_seq),
        APP_ID,
        "Editor",
        WINDOW,
        big_elements if include_elements else (),
        False,
    )
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _handle(bridge, _event(_command("get_app_state", request_id="r1", sequence=1, parameters={"app": APP_ID})))
    response = _response(transport)
    assert response.ok
    assert response.screenshot == MEDIA
    assert response.content_bytes() <= MAX_INLINE_RESPONSE_BYTES
    returned_state = response.result["state"]
    kept = {element["index"]: element for element in returned_state["elements"]}
    assert kept[focus.index]["focused"] is True
    assert kept[focus.index]["parent_index"] == focus_parent.index
    assert kept[focus_parent.index]["parent_index"] == 0
    assert 0 in kept
    dropped_index = next(element.index for element in big_elements if element.index not in kept)
    assert returned_state["truncated"] is True
    assert returned_state["stability"] == "truncated"
    assert not bridge._observations._states["big-state-1"].diff_base_eligible

    # A dropped element is rejected even with bare element_index; a kept element succeeds.
    dropped_cmd = _command(
        "click_element",
        request_id="r2",
        sequence=2,
        parameters={"app": APP_ID, "state_id": "big-state-1", "element_index": dropped_index, "observation": "tree"},
    )
    await bridge.on_to_device_event(_event(dropped_cmd))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "index" in (_response(transport).error or "")

    # Coordinate fallback succeeds on a wire-truncated observation when its screenshot was delivered.
    fallback_cmd = _command(
        "click",
        request_id="r2b",
        sequence=3,
        parameters={
            "app": APP_ID,
            "state_id": "big-state-1",
            "x": 100,
            "y": 100,
            "button": "left",
            "observation": "tree",
        },
    )
    await bridge.on_to_device_event(_event(fallback_cmd))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert _response(transport).ok
    assert provider.window_fallback_calls == [("click", True)]
    tree_only_state_id = _response(transport).result["state"]["state_id"]

    # Tree-only wire-truncated follow-up (no screenshot delivered) still rejects coordinate fallback.
    tree_fallback_cmd = _command(
        "click",
        request_id="r2c",
        sequence=4,
        parameters={
            "app": APP_ID,
            "state_id": tree_only_state_id,
            "x": 100,
            "y": 100,
            "button": "left",
            "observation": "tree",
        },
    )
    await bridge.on_to_device_event(_event(tree_fallback_cmd))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "stable complete observation" in (_response(transport).error or "")

    kept_cmd = _command(
        "click_element",
        request_id="r3",
        sequence=5,
        parameters={
            "app": APP_ID,
            "state_id": "big-state-1",
            "element_ref": kept[focus.index]["ref"],
            "observation": "tree",
        },
    )
    await bridge.on_to_device_event(_event(kept_cmd))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert _response(transport).ok
    assert _response(transport).content_bytes() <= MAX_INLINE_RESPONSE_BYTES

    assert ("click_element", (APP_ID, "big-state-1", focus.index)) in provider.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["tree", "both"])
@pytest.mark.parametrize(("app_id", "stop"), [(APP_ID, False), (OTHER_APP_ID, False), (APP_ID, True)])
async def test_app_read_rechecks_live_scope_after_collection(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    app_id: str,
    *,
    stop: bool,
) -> None:
    """Neither a fenced bridge nor a revoked unsaved app may retain fresh state returned by the provider."""
    provider = FakeProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    collect = provider.get_app_state

    def collect_then_end_access(app: str, **kwargs: object) -> AccessibilityState:
        state = collect(app, **kwargs)
        if stop:
            bridge.fence()
        else:
            bridge.revoke_local_control()
        return state

    monkeypatch.setattr(provider, "get_app_state", collect_then_end_access)
    bridge.grant_local_control(computer=True)
    await _send(bridge, "get_app_state", 1, app=app_id, observation=mode)
    response = _response(transport)
    assert response.ok
    if app_id == APP_ID and not stop:
        assert "state" in response.result
    else:
        assert "state" not in response.result
        assert not bridge._observations._states
        assert response.screenshot is None
        assert "Access to this application ended" in response.result["warning"]
    bridge.close()


def _synthetic_ax_provider(backend: _MacAccessibilityBackend) -> LocalDesktopProvider:
    provider = LocalDesktopProvider(allowed_app_ids=backend._allowed_app_ids, accessibility_backend=backend)
    provider._display_geometry = lambda: (DisplayGeometry("1", DesktopRect(0, 0, 1920, 1080), 1920, 1080),)
    return provider


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["get_app_state", "click"])
@pytest.mark.parametrize("stop", [True, False], ids=["stop", "revoke"])
async def test_live_policy_between_mac_ax_walks(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    *,
    stop: bool,
) -> None:
    """Stop bars additional AX walks during stabilization, including after input was already sent."""
    backend, services, _ = _fake_mac_backend()
    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )
    loop = asyncio.get_running_loop()
    walking, release = asyncio.Event(), threading.Event()

    def hold_first_walk(count: int) -> None:
        if count == 1:
            loop.call_soon_threadsafe(walking.set)
            assert release.wait(5)

    try:
        bridge.grant_local_control(computer=True)
        params: dict[str, object] = {"app": APP_ID, "observation": "tree"}
        if action == "click":
            await _send(bridge, "get_app_state", 1, **params)
            params.update(CLICK)
        monkeypatch.setattr(provider, "get_app_state", _synthetic_ax_provider(backend).get_app_state)
        services.collection_hook = hold_first_walk
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(_send(bridge, action, 2, **params))
            try:
                await walking.wait()
                if stop:
                    bridge.fence()
                else:
                    bridge.revoke_local_control()
            finally:
                release.set()

        response = _response(transport)
        if action == "click":
            assert response.ok
            assert response.result["action_completed"] is True
        assert ("state" in response.result) is not stop
        if stop:
            assert services.collection_count == 1
            assert not backend._states
        else:
            assert services.collection_count > 1
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_pending_app_inventory_and_recovered_receipt_use_live_scope(transport: AsyncMock) -> None:
    """Revoke before first delivery removes unsaved apps from the reply and later receipt recovery."""
    saved = DesktopApp(APP_ID, "Editor", True).to_result()
    unsaved = DesktopApp(OTHER_APP_ID, "Terminal", True)
    provider = FakeProvider(running_apps=[unsaved])
    bridge = _granting_bridge(provider, [NOW_SECONDS])
    key = controller_journal_key(CONTROLLER)
    command = _command("list_apps", request_id="inventory", sequence=1)
    try:
        bridge.grant_local_control(computer=True)
        await bridge.on_to_device_event(_event(command))
        await _execute(bridge)
        transport.assert_not_awaited()
        entry = bridge._journal.get(command.request_id, key)
        assert entry is not None
        assert entry.response is not None
        assert entry.response.result["apps"] == [saved, unsaved.to_result()]
        original_size = entry.response.result["metrics"]["structured_bytes"]

        bridge.revoke_local_control()
        await bridge._deliver_pending()
        response = _response(transport)

        await _send(bridge, "request_status", 2, request_id=command.request_id)
        receipt = DesktopResponse.from_content(_response(transport).result["response"])
        for delivered in (response, receipt):
            assert delivered.ok
            assert delivered.result["apps"] == [saved]
            wire_data = {field: value for field, value in delivered.result.items() if field != "metrics"}
            wire_size = len(json.dumps(wire_data, ensure_ascii=False).encode())
            assert delivered.result["metrics"]["structured_bytes"] == wire_size
        assert provider.calls == [("list_apps", None)]

        retained = bridge._journal.get(command.request_id, key)
        assert retained is not None
        assert retained.response is not None
        assert retained.response.result["apps"] == [saved, unsaved.to_result()]
        assert retained.response.result["metrics"]["structured_bytes"] == original_size
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_late_ack_does_not_ack_explicit_replay_after_repair() -> None:
    """The old HTTP success cannot consume a requeued receipt or mark its diff base delivered."""

    def replay_before_ack(path: str) -> None:
        if "/sendToDevice/" in path and len(wire_puts(requests)) == 1:
            bridge.update_controllers(())
            bridge.update_controllers((replace(pairing, pairing_id="repaired"),))
            assert bridge._replay_cached(command, "fingerprint", key)

    async with olm_transport(on_request=replay_before_ack) as (client, peer, requests, _):
        target = pin_for(peer)
        key = controller_journal_key(target)
        bridge = DesktopBridge(client, FakeProvider(), replace(_policy(), controller=target), clock=lambda: NOW_SECONDS)
        pairing = bridge._controllers[key]
        command = _command("get_app_state")
        receipt = DesktopResponse(command.request_id, command.session_id, True, {"state": STATE.to_result()})
        try:
            bridge._observations.remember(STATE, command, controller_key=key)
            bridge._journal.remember_response(command, "fingerprint", receipt, key)
            await bridge._deliver_pending()
            assert bridge._journal.has_pending_responses()
            assert not bridge._observations._states[STATE.state_id].delivered
            await bridge._deliver_pending()
            old, replay = wire_puts(requests)
            assert old["path"] != replay["path"]
            assert not bridge._journal.has_pending_responses()
            assert bridge._observations._states[STATE.state_id].delivered
        finally:
            bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["ordinary-revoke", "durable-revoke", "remove-during-claim"])
async def test_screenshot_scope_is_rechecked_during_real_encrypted_delivery(tmp_path: Path, case: str) -> None:
    """Revoking media scope or removing a pin cannot send the stale ciphertext."""
    changed = False
    remove = case == "remove-during-claim"

    def change_policy() -> None:
        nonlocal changed
        assert not wire_puts(requests)
        changed = True
        if remove:
            bridge.update_controllers(())
        else:
            bridge.revoke_local_control()

    def on_request(path: str) -> None:
        if remove and path.endswith("/keys/claim"):
            change_policy()

    class Headers(UserDict[str, str]):
        async def prepare(self) -> None:
            if not remove and not changed and requests and requests[-1]["path"].endswith("/keys/claim"):
                await asyncio.sleep(0)
                change_policy()

    async with olm_transport(
        durable_path=tmp_path / "crypto" if case == "durable-revoke" else None,
        on_request=on_request,
    ) as (client, peer, requests, _):
        target = pin_for(peer)
        key = controller_journal_key(target)
        client.config = replace(client.config, custom_headers=Headers())
        bridge = DesktopBridge(client, FakeProvider(), replace(_policy(), controller=target), clock=lambda: NOW_SECONDS)
        bridge.grant_local_control(computer=True)
        screenshot = DesktopResponse("capture", "session", True, {"screenshot_app_id": OTHER_APP_ID}, screenshot=MEDIA)
        try:
            assert bridge._scope_observation_reply(screenshot, key)[0].screenshot == MEDIA
            pairing = bridge._controllers[key]
            bridge._journal.queue_response(screenshot, key)
            assert await bridge._deliver_pending()
            assert changed
            assert not wire_puts(requests)
            assert bridge._journal.has_pending_responses() is not remove
            if remove:
                bridge.update_controllers((replace(pairing, pairing_id="repaired"),))
                bridge._journal.queue_response(DesktopResponse("next", "session", True, {}), key)
            await bridge._deliver_pending()
            assert not bridge._journal.has_pending_responses()
            (put,) = wire_puts(requests)
            assert sum(req["path"].endswith("/keys/claim") for req in requests) == 1
            reply = await decrypt_peer_put(client, peer, put)
            assert "screenshot" not in reply.source["content"]
            assert reply.source["content"]["request_id"] == ("next" if remove else "capture")
        finally:
            bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["tree", "oversized_tree", "oversized_wait", "oversized_both", "legacy_screenshot"])
async def test_pending_app_observation_and_receipt_are_withheld_after_revoke(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    """Delivery, including a request_status lookup, must use current scope, not journal admission scope."""
    provider = FakeProvider()
    if variant.startswith("oversized_"):
        collect = provider.get_app_state
        windows = tuple(DesktopWindowInfo(index, "🌿" * 160, focused=False) for index in range(32))
        monkeypatch.setattr(provider, "get_app_state", lambda app, **kw: replace(collect(app, **kw), windows=windows))
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    bridge.grant_local_control(computer=True)
    parameters = {"app": OTHER_APP_ID, "observation": "both" if variant == "oversized_both" else "tree"}
    action = "get_app_state"
    if variant == "oversized_wait":
        action = "wait_for"
        parameters["text"] = "Save"
    cmd = _command(action, request_id="pending-tree", sequence=1, parameters=parameters)
    if variant == "legacy_screenshot":
        legacy = DesktopResponse(cmd.request_id, cmd.session_id, True, {"action": action}, screenshot=MEDIA)
        bridge._journal.remember_response(cmd, "legacy", legacy, controller_journal_key(CONTROLLER))
    else:
        await bridge.on_to_device_event(_event(cmd))
        await _execute(bridge)
    if variant == "oversized_both":
        entry = bridge._journal.get(cmd.request_id, controller_journal_key(CONTROLLER))
        assert entry is not None
        assert entry.response is not None
        assert entry.response.screenshot == MEDIA
    # Queue a status reply while the observation is still in scope, then revoke before either delivery.
    status = _command("request_status", request_id="receipt", sequence=2, parameters={"request_id": cmd.request_id})
    await bridge.on_to_device_event(_event(status))
    bridge.revoke_local_control()
    await bridge._deliver_pending()
    sent = [DesktopResponse.from_content(call.kwargs["content"]) for call in transport.await_args_list]
    assert len(sent) == 2
    replies = {reply.request_id: reply for reply in sent}
    for response in (replies[cmd.request_id], DesktopResponse.from_content(replies["receipt"].result["response"])):
        assert response.ok
        assert "state" not in response.result
        assert response.screenshot is None
        assert "screenshot_app_id" not in response.result
        assert "matched" not in response.result
        warning = (
            "inline reply size limit"
            if variant in {"oversized_tree", "oversized_wait"}
            else "Access to this application ended"
        )
        assert warning in response.result["warning"]
    if variant == "tree":
        bridge.grant_local_control(computer=True)
        await _send(bridge, "get_app_state", 3, app=OTHER_APP_ID, observation="tree")
        fresh = _response(transport).result["state"]
        assert "diff" not in fresh
        assert fresh["elements"]
        await _send(bridge, "get_app_state", 4, app=OTHER_APP_ID, observation="tree")
        assert _response(transport).result["state"]["diff"]["base_state_id"] == fresh["state_id"]
    bridge.close()


@pytest.mark.asyncio
async def test_denied_app_receipt_does_not_use_browser_screenshot_exception(transport: AsyncMock) -> None:
    """A browser command reusing the request ID cannot change the scope of an already queued app receipt."""
    bridge = DesktopBridge(object(), FakeProvider(), _policy(), clock=lambda: NOW_SECONDS)
    controller_key = controller_journal_key(CONTROLLER)
    command = _command("browser_observe")
    browser_reply = success_response(command, result={}, screenshot=MEDIA)
    app_receipt = replace(browser_reply, result={"screenshot_app_id": OTHER_APP_ID})
    try:
        bridge._journal.remember_response(command, "browser", browser_reply, controller_key)
        bridge._queue_response(
            DesktopResponse("query", "session-1", True, {"response": app_receipt.to_content()}),
            controller_key,
        )
        await bridge._deliver_pending()
        sent = [DesktopResponse.from_content(call.kwargs["content"]) for call in transport.await_args_list]
        replies = {reply.request_id: reply for reply in sent}
        assert replies[command.request_id].screenshot == MEDIA
        recovered = DesktopResponse.from_content(replies["query"].result["response"])
        assert recovered.screenshot is None
        assert "screenshot_app_id" not in recovered.result
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_screenshot_mode_omits_elements_and_rejects_bare_element_index(
    transport: AsyncMock,
) -> None:
    """observation=screenshot omits elements from the reply and blocks element targeting on that state_id."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )
    await _handle(
        bridge,
        _event(
            _command(
                "screenshot",
                request_id="shot-1",
                sequence=1,
                parameters={"app": APP_ID, "observation": "screenshot"},
            ),
        ),
    )
    response = _response(transport)
    assert response.ok
    assert response.result["observation"] == {"mode": "screenshot"}
    assert "elements" not in response.result["state"]
    state_id = response.result["state"]["state_id"]

    click_el = _command(
        "click_element",
        request_id="el-1",
        sequence=2,
        parameters={"app": APP_ID, "state_id": state_id, "element_index": 0, "observation": "tree"},
    )
    await bridge.on_to_device_event(_event(click_el))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "index" in (_response(transport).error or "")

    # Coordinate fallback still works with the screenshot-mode state_id.
    click_xy = _command(
        "click",
        request_id="xy-1",
        sequence=3,
        parameters={"app": APP_ID, "state_id": state_id, "x": 100, "y": 100, "button": "left", "observation": "tree"},
    )
    await bridge.on_to_device_event(_event(click_xy))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert _response(transport).ok


@pytest.mark.asyncio
async def test_oversized_capture_warning_and_error_response_are_bounded(
    transport: AsyncMock,
) -> None:
    """Huge capture warnings fall back within MAX_INLINE_RESPONSE_BYTES and _error_response caps at 2048 chars."""
    provider = FakeProvider()

    def failing_screenshot(*, app_id: str, state_id: str) -> object:
        del app_id, state_id
        msg = "E" * 60_000
        raise AccessibilityError(msg)

    provider.screenshot = failing_screenshot  # type: ignore[method-assign]
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )
    await _handle(
        bridge,
        _event(
            _command(
                "click_element",
                request_id="c1",
                sequence=1,
                parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0},
            ),
        ),
    )
    response = _response(transport)
    assert response.ok
    assert response.content_bytes() <= MAX_INLINE_RESPONSE_BYTES
    assert response.result["action"] == "click_element"
    assert response.result["action_completed"] is True
    assert response.result["warning"] == "Desktop state exceeded the inline reply size limit and was omitted."

    # Direct error responses cap at 2,048 chars.
    await _handle(
        bridge,
        _event(_command("screenshot", request_id="s1", sequence=2, parameters={"app": APP_ID})),
    )
    err_response = _response(transport)
    assert not err_response.ok
    assert err_response.error is not None
    assert len(err_response.error) == 2048
    assert err_response.error.endswith("...")


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_bytes", [0, 1])
async def test_bounded_app_reply_shortens_warning_before_dropping_screenshot(
    transport: AsyncMock,
    extra_bytes: int,
) -> None:
    """The reserved envelope fits the shorter warning and media exactly, but not one extra byte."""
    command = _command("batch")
    omitted = desktop_bridge_module._OMITTED_STATE_WARNING
    receipt = {"action_outcome": "partial", "completed_steps": 1}
    base = success_response(
        command,
        result={**receipt, "warning": omitted, "metrics": _WIDEST_METRICS},
        screenshot=MEDIA,
    )
    screenshot = replace(MEDIA, url=MEDIA.url + "a" * (MAX_INLINE_RESPONSE_BYTES - base.content_bytes() + extra_bytes))
    result = {**receipt, "warning": "Do not repeat.", "debug": "x" * MAX_INLINE_RESPONSE_BYTES}
    bridge = DesktopBridge(object(), FakeProvider(), _policy(), clock=lambda: NOW_SECONDS)
    controller_key = controller_journal_key(CONTROLLER)
    try:
        bounded = bridge._finalize_app_response(
            command,
            result,
            observed_state=STATE,
            mode="both",
            controller_key=controller_key,
            screenshot=screenshot,
        )
        executed = replace(bounded, result={**bounded.result, "metrics": _WIDEST_METRICS})
        bridge._journal.remember_response(command, "fixture", executed, controller_key)
        await bridge._deliver_pending()
        response = _response(transport)
        assert response.screenshot == (None if extra_bytes else screenshot)
        assert response.result == {
            **receipt,
            "warning": f"Do not repeat. {omitted}" if extra_bytes else omitted,
            "metrics": _WIDEST_METRICS,
        }
        assert fits_inline(command, response.result, screenshot=response.screenshot)
        if not extra_bytes:
            assert response.content_bytes() == MAX_INLINE_RESPONSE_BYTES
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_two_controllers_cannot_cross_reference_observations(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identical (requester_id, agent_name, session_id) across two controllers cannot share state_id."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", _match_pinned)
    other = PinnedMatrixDevice("@cloud2:example.org", "CLOUD2", "cloud2-fingerprint")
    policy = replace(
        _policy(allow_control=True),
        controllers=(
            DesktopControllerPolicy(CONTROLLER, frozenset({ALICE}), frozenset({"computer"})),
            DesktopControllerPolicy(other, frozenset({ALICE}), frozenset({"computer"})),
        ),
    )
    bridge = DesktopBridge(client=object(), provider=FakeProvider(), policy=policy, clock=lambda: NOW_SECONDS)
    await _handle(
        bridge,
        _controller_event(
            CONTROLLER,
            _command("get_app_state", request_id="a1", sequence=1, parameters={"app": APP_ID, "observation": "tree"}),
        ),
    )
    state_id = _response(transport).result["state"]["state_id"]

    other_cmd = _command(
        "click_element",
        request_id="b1",
        sequence=1,
        parameters={"app": APP_ID, "state_id": state_id, "element_index": 0, "observation": "tree"},
    )
    await bridge.on_to_device_event(_controller_event(other, other_cmd))
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "scope" in (_response(transport).error or "")


@pytest.mark.asyncio
async def test_screenshot_observation_skips_elements_and_failed_screenshot_blocks_fallback(
    transport: AsyncMock,
) -> None:
    """mode=screenshot passes include_elements=False on read and follow-up; failed capture rejects fallback."""
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    # 1. screenshot + follow-up click both pass include_elements=False and unlock window fallback.
    await _handle(
        bridge,
        _event(
            _command(
                "screenshot",
                request_id="shot-1",
                sequence=1,
                parameters={"app": APP_ID, "observation": "screenshot"},
            ),
        ),
    )
    state_id = _response(transport).result["state"]["state_id"]
    await bridge.on_to_device_event(
        _event(
            _command(
                "click",
                request_id="click-1",
                sequence=2,
                parameters={"app": APP_ID, "state_id": state_id, "x": 100, "y": 100, "observation": "screenshot"},
            ),
        ),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    assert _response(transport).ok
    assert provider.include_elements_calls == [False, False]
    assert provider.window_fallback_calls == [("click", True)]

    # 2. get_app_state(observation=screenshot) whose capture fails remembers screenshot_captured=False -> rejects fallback.
    provider.screenshot_error = True
    await bridge.on_to_device_event(
        _event(
            _command(
                "get_app_state",
                request_id="obs-fail",
                sequence=3,
                parameters={"app": APP_ID, "observation": "screenshot"},
            ),
        ),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    failed_state_id = _response(transport).result["state"]["state_id"]
    assert _response(transport).screenshot is None

    provider.screenshot_error = False
    await bridge.on_to_device_event(
        _event(
            _command(
                "click",
                request_id="click-fail",
                sequence=4,
                parameters={
                    "app": APP_ID,
                    "state_id": failed_state_id,
                    "x": 100,
                    "y": 100,
                    "observation": "screenshot",
                },
            ),
        ),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "stable complete observation" in (_response(transport).error or "")


@pytest.mark.asyncio
async def test_wire_trimmed_screenshot_backed_click_succeeds_after_unrelated_ax_change(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wire-trimmed screenshot-backed observations use window revalidation even when the local AX tree was untruncated."""
    backend, services, _ = _fake_mac_backend()
    children = UserList([f"button-{index}" for index in range(120)])
    services.attributes["window-1"]["children"] = children
    for index, child in enumerate(children):
        services.attributes[child] = {
            "role": "AXButton",
            "title": f"button-{index:03d}-" + ("n" * 140),
            "value": "v" * 150,
            "actions": ["AXPress"],
        }

    class _MacBackedProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                window_id=window_id,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )

        def click(
            self,
            *,
            destination: InputDestination,
            x: int,
            y: int,
            button: str,
            **_extra: object,
        ) -> None:
            backend.prepare_fallback(destination)
            super().click(
                destination=destination,
                x=x,
                y=y,
                button=button,
            )

    provider = _MacBackedProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )

    # 1. Local AX state is untruncated/stable, but bridge wire-trims it while delivering a screenshot.
    await _handle(
        bridge,
        _event(_command("get_app_state", request_id="wire-1", sequence=1, parameters={"app": APP_ID})),
    )
    response = _response(transport)
    assert response.ok
    assert response.screenshot == MEDIA
    returned_state = response.result["state"]
    assert returned_state["truncated"] is True
    assert returned_state["stability"] == "truncated"
    state_id = returned_state["state_id"]
    assert backend._states[state_id].public.truncated is False

    # 2. Unrelated AX element changes while PID/window/bounds stay unchanged -> click still succeeds.
    services.attributes["button-0"]["title"] = "changed-button-title"
    await bridge.on_to_device_event(
        _event(
            _command(
                "click",
                request_id="wire-click-1",
                sequence=2,
                parameters={"app": APP_ID, "state_id": state_id, "x": 100, "y": 100, "observation": "screenshot"},
            ),
        ),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    assert _response(transport).ok
    assert provider.window_fallback_calls == [("click", True)]

    # 3. Window bounds drift on a wire-trimmed state is still rejected.
    services.attributes["window-1"]["size"] = SimpleNamespace(width=900, height=600)
    await bridge.on_to_device_event(
        _event(
            _command(
                "click",
                request_id="wire-click-drift",
                sequence=3,
                parameters={"app": APP_ID, "state_id": state_id, "x": 100, "y": 100, "observation": "screenshot"},
            ),
        ),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "window geometry changed" in (_response(transport).error or "")

    # 4. A small untruncated tree that fits inline keeps strict AX revalidation.
    services.attributes["window-1"]["size"] = SimpleNamespace(width=800, height=600)
    services.attributes["window-1"]["children"] = UserList(["button"])
    await bridge.on_to_device_event(
        _event(_command("get_app_state", request_id="small-1", sequence=4, parameters={"app": APP_ID})),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    small_response = _response(transport)
    assert small_response.ok
    assert small_response.result["state"]["truncated"] is False
    small_state_id = small_response.result["state"]["state_id"]

    services.attributes["button"]["title"] = "Save Changed"
    await bridge.on_to_device_event(
        _event(
            _command(
                "click",
                request_id="small-click-1",
                sequence=5,
                parameters={"app": APP_ID, "state_id": small_state_id, "x": 100, "y": 100, "observation": "screenshot"},
            ),
        ),
    )
    await _execute(bridge)
    await bridge._deliver_pending()
    assert not _response(transport).ok
    assert "Accessibility state changed" in (_response(transport).error or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        DesktopProviderError("macOS display mapping is unavailable; reconnect displays and request fresh app state."),
        AccessibilityError("Accessibility unavailable while lid is closed."),
    ],
)
async def test_status_succeeds_with_shell_and_folders_when_gui_display_probe_fails(
    transport: AsyncMock,
    selected_root: Path,
    exc: Exception,
) -> None:
    """Headless/lid-closed GUI probe errors degrade status gracefully instead of failing shell/folder discovery."""
    provider = FakeProvider()

    def failing_status() -> dict[str, object]:
        raise exc

    provider.status = failing_status  # type: ignore[method-assign]
    filesystem = DesktopFilesystem([selected_root])
    shell = _local_shell()
    policy = replace(_policy(), shell_enabled=True, allowed_file_roots=(selected_root,))
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=policy,
        filesystem=filesystem,
        shell=shell,
        clock=lambda: NOW_SECONDS,
    )
    await _handle(bridge, _event(_command("status")))
    response = _response(transport)
    assert response.ok
    assert response.result["gui_available"] is False
    assert response.result["gui_error"] == str(exc)
    bridge_status = response.result["bridge"]
    assert bridge_status["gui_available"] is False
    assert bridge_status["gui_permissions_ready"] is False
    assert bridge_status["shell"]["enabled"] is True
    assert len(bridge_status["file_roots"]) == 1
    await shell.close()
    bridge.close()


@pytest.mark.asyncio
async def test_kill_shell_by_request_id_dismisses_pending_approval_in_parallel_bridge_lane(
    transport: AsyncMock,
    tmp_path: Path,
) -> None:
    """kill_shell(request_id=...) runs on the non-start bridge lane to dismiss pending approval immediately."""
    shell = _local_shell()
    bridge = _local_bridge(shell=shell)
    marker = tmp_path / "never-run"
    start_cmd = _run_shell(f"touch {marker}", tmp_path, request_id="run-pending", sequence=1)
    await bridge.on_to_device_event(_event(start_cmd))
    start_lane = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    for _ in range(100):
        if shell.status()["pending"] is not None:
            break
        await asyncio.sleep(0.01)
    assert shell.status()["pending"] is not None

    cancel_cmd = _command("kill_shell", request_id="cancel-1", sequence=2, parameters={"request_id": "run-pending"})
    await bridge.on_to_device_event(_event(cancel_cmd))
    await bridge._execute_pending(shell_starts=False)
    await asyncio.wait_for(start_lane, timeout=2)
    await bridge._deliver_pending()

    assert shell.status()["pending"] is None
    assert not marker.exists()
    cancel_resp = bridge._journal.get("cancel-1").response
    run_resp = bridge._journal.get("run-pending").response
    assert cancel_resp.ok is True
    assert cancel_resp.result["state"] == "cancelled"
    assert run_resp.ok is False
    assert "cancelled before approval" in (run_resp.error or "")
    assert transport.await_count == 2
    await shell.close()
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("checking_pin", [False, True])
async def test_kill_shell_retires_a_queued_start_in_the_durable_journal(
    transport: AsyncMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    checking_pin: bool,
) -> None:
    """The correct owner can cancel a start even if the shell lane snapshotted it or is verifying its pin."""
    path = tmp_path / "commands.sqlite3"
    bridge = _local_bridge(shell=_local_shell(), journal_path=path)
    entered, release = asyncio.Event(), asyncio.Event()
    if checking_pin:

        async def hold_first_pin(*_args: object) -> None:
            if not entered.is_set():
                entered.set()
                await release.wait()

        monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", hold_first_pin)
    else:
        await bridge.on_to_device_event(_event(_run_shell(PRIVATE_COMMAND, tmp_path)))
    marker = tmp_path / "never-run"
    queued = _run_shell(f"touch {marker}", tmp_path, request_id="queued", sequence=2)
    await bridge.on_to_device_event(_event(queued))
    lane = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    pending = None
    if checking_pin:
        await asyncio.wait_for(entered.wait(), timeout=2)
    else:
        pending = await _wait_for_pending_shell(bridge)
        assert pending["request_id"] == "run"
    kill = _command(
        "kill_shell",
        request_id="wrong-owner",
        sequence=3,
        requester_id=BOB,
        parameters={"request_id": queued.request_id},
    )
    await _handle(bridge, _event(kill))
    assert _response(transport).result["state"] == "not_found"
    await _handle(bridge, _event(replace(kill, requester_id=ALICE, sequence=4, request_id="kill-queued")))
    assert bridge._journal.get("kill-queued").response.result["state"] == "cancelled"
    if pending is not None:
        bridge.decide_local_shell(str(pending["approval_id"]), approved=False, auto_approve_seconds=0)
    release.set()
    await asyncio.wait_for(lane, timeout=2)
    await bridge._deliver_pending()
    transport.reset_mock()
    bridge.close()

    reopened = _local_bridge(shell=_local_shell(), journal_path=path)
    reopened.grant_local_shell(60)
    await _handle(reopened, _event(queued))
    response = _response(transport)
    assert response.request_id == "queued"
    assert not response.ok
    assert "was cancelled" in str(response.error)
    assert not marker.exists()
    reopened.close()


async def _send(
    bridge: DesktopBridge,
    action: str,
    seq: int,
    *,
    session_id: str | None = None,
    expires_at_ms: int | None = None,
    **params: object,
) -> None:
    cmd = _command(action, request_id=f"{action}-{seq}", sequence=seq, parameters=params)
    if session_id is not None:
        cmd = replace(cmd, session_id=session_id)
    if expires_at_ms is not None:
        cmd = replace(cmd, expires_at_ms=expires_at_ms)
    await bridge.on_to_device_event(_event(cmd))
    await _execute(bridge)
    await bridge._deliver_pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("after_delivery", [False, True])
async def test_native_typing_failure_is_retained_in_request_status(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    after_delivery: bool,
) -> None:
    """A mid-text Win32 short write retains an unknown receipt; a first-packet refusal does not."""
    api = Mock()
    api.SendInput.side_effect = [1, 1, 0] if after_delivery else [0]
    monkeypatch.setattr(windows_input, "_user32", lambda: api)

    class _NativeTypingProvider(FakeProvider):
        def type_text(self, *, destination: InputDestination, text: str, **kwargs: object) -> None:
            del destination, kwargs
            WindowsInput().type_text(text)

    bridge = DesktopBridge(object(), _NativeTypingProvider(), _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    try:
        await _send(bridge, "get_app_state", 1, app=APP_ID)
        state_id = _response(transport).result["state"]["state_id"]
        await _send(bridge, "type_text", 2, app=APP_ID, state_id=state_id, text="ab", observation="none")
        response = _response(transport)
        assert api.SendInput.call_count == (3 if after_delivery else 1)
        assert response.ok == after_delivery
        if after_delivery:
            assert response.result["action_outcome"] == "unknown"
        else:
            assert "SendInput" in str(response.error)
            assert "action_outcome" not in response.result
        await _send(bridge, "request_status", 3, request_id=response.request_id)
        retained = _response(transport).result
        assert retained["state"] == ("unknown" if after_delivery else "completed")
        assert retained["response"] == response.to_content()
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_chained_observation_none_and_settle_ms_sequence(transport: AsyncMock) -> None:
    """Chained control actions reuse S1 with 0 intermediate captures, then settle before the final capture."""
    timeline: list[tuple[str, object]] = []

    class _TimelineProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            timeline.append(("get_app_state", app_id))
            return super().get_app_state(
                app_id,
                include_elements=include_elements,
                window_id=window_id,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )

        def screenshot(self, *, app_id: str, state_id: str) -> ScreenCapture:
            timeline.append(("screenshot", state_id))
            return super().screenshot(app_id=app_id, state_id=state_id)

        def click(self, *, destination: InputDestination, **kwargs: object) -> None:
            timeline.append(("click", destination.state_id))
            super().click(destination=destination, **kwargs)  # type: ignore[arg-type]

        def type_text(self, *, destination: InputDestination, **kwargs: object) -> None:
            timeline.append(("type_text", destination.state_id))
            super().type_text(destination=destination, **kwargs)  # type: ignore[arg-type]

        def keypress(self, *, destination: InputDestination, **kwargs: object) -> None:
            timeline.append(("keypress", destination.state_id))
            super().keypress(destination=destination, **kwargs)  # type: ignore[arg-type]

    async def fake_sleep(seconds: float) -> None:
        timeline.append(("sleep", seconds))

    bridge = DesktopBridge(
        object(),
        _TimelineProvider(),
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        sleep=fake_sleep,
    )
    await _send(bridge, "screenshot", 1, app=APP_ID, observation="screenshot")
    s1 = _response(transport).result["state"]["state_id"]
    assert _response(transport).screenshot is not None

    await _send(bridge, "click", 2, app=APP_ID, state_id=s1, x=100, y=200, observation="none")
    click_resp = _response(transport)
    assert (click_resp.ok, click_resp.screenshot, click_resp.result["action_completed"]) == (True, None, True)
    assert click_resp.result["observation"] == {"mode": "none"}
    assert "state" not in click_resp.result

    await _send(bridge, "type_text", 3, app=APP_ID, state_id=s1, text="hello", observation="none")
    assert (_response(transport).ok, _response(transport).screenshot) == (True, None)

    await _send(bridge, "keypress", 4, app=APP_ID, state_id=s1, keys=["enter"], observation="screenshot", settle_ms=500)
    key_resp = _response(transport)
    assert key_resp.ok is True
    assert key_resp.screenshot is not None
    s2 = key_resp.result["state"]["state_id"]
    assert s2 != s1
    assert timeline == [
        ("get_app_state", APP_ID),
        ("screenshot", s1),
        ("click", s1),
        ("type_text", s1),
        ("keypress", s1),
        ("sleep", 0.5),
        ("get_app_state", APP_ID),
        ("screenshot", s2),
    ]
    bridge.close()


@pytest.mark.asyncio
async def test_none_and_settle_ms_validation_and_stale_or_cross_scope_fail_closed(
    transport: AsyncMock,
    selected_root: Path,
) -> None:
    """Invalid options, short TTL, stale S1, and cross-scope S1 fail before any input or sleep."""
    monotonic, slept = [100.0], []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        replace(_policy(allow_control=True), allowed_file_roots=(selected_root,)),
        filesystem=DesktopFilesystem((selected_root,)),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: monotonic[0],
        sleep=fake_sleep,
    )
    bridge.grant_local_control(600)
    bad_cases = (
        ("list_folders", {"settle_ms": 100}, "Unexpected desktop parameters: settle_ms."),
        ("screenshot", {"app": APP_ID, "observation": "none"}, "requires a screenshot observation"),
        ("get_app_state", {"app": APP_ID, "observation": "none"}, "get_app_state action requires an observation"),
        (
            "click",
            {"app": APP_ID, "state_id": "s", "x": 1, "y": 1, "observation": "none", "settle_ms": 100},
            "cannot be positive",
        ),
    )
    for seq, (action, params, expected) in enumerate(bad_cases, start=1):
        await _send(bridge, action, seq, **params)
        assert _response(transport).ok is False
        assert expected in (_response(transport).error or "")

    await _send(
        bridge,
        "click",
        10,
        expires_at_ms=round(NOW_SECONDS * 1000) + 1000,
        app=APP_ID,
        state_id="s",
        x=1,
        y=1,
        settle_ms=1500,
    )
    assert "exceeds the remaining command lifetime" in (_response(transport).error or "")
    assert (provider.calls, slept) == ([], [])

    await _send(bridge, "get_app_state", 11, app=APP_ID, observation="tree")
    s1 = _response(transport).result["state"]["state_id"]
    await _send(bridge, "click", 12, session_id="other-session", app=APP_ID, state_id=s1, x=1, y=1, observation="none")
    assert "scope does not match" in (_response(transport).error or "")

    monotonic[0] += 300.0
    calls_before = len(provider.calls)
    await _send(bridge, "click", 13, app=APP_ID, state_id=s1, x=1, y=1, observation="none")
    assert (_response(transport).ok, provider.calls[calls_before:]) == (False, [])
    assert "missing or expired" in (_response(transport).error or "")
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("observation", ["both", "tree", "screenshot"])
async def test_settle_ms_sleep_revocation_and_expiry_return_completed_receipts(
    transport: AsyncMock,
    observation: str,
) -> None:
    """Revocation or expiry during settle sleep or change-aware wait discards fresh state and returns a receipt."""
    now, on_wait = [NOW_SECONDS], []

    async def fake_sleep(_seconds: float) -> None:
        if on_wait:
            on_wait.pop(0)()

    class _HookedProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            state = super().get_app_state(
                app_id,
                include_elements=include_elements,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )
            if previous_fingerprint is not None and on_wait:
                on_wait.pop(0)()
            return state

    provider = _HookedProvider(running_apps=[DesktopApp(OTHER_APP_ID, "Terminal", True)])
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: now[0], sleep=fake_sleep)
    seq = 1

    # Revocation during post-action wait discards fresh state and never remembers it in DesktopObservations.
    bridge.grant_local_control(computer=True)
    await _send(bridge, "get_app_state", seq, app=OTHER_APP_ID, observation="tree")
    seq += 1
    s1 = _response(transport).result["state"]["state_id"]
    retained_before = set(bridge._observations._states)
    on_wait.append(bridge.revoke_local_control)
    await _send(
        bridge,
        "click",
        seq,
        app=OTHER_APP_ID,
        state_id=s1,
        x=10,
        y=10,
        observation=observation,
        settle_ms=200,
    )
    seq += 1
    rev_resp = _response(transport)
    assert (rev_resp.ok, rev_resp.result["action_completed"], "warning" in rev_resp.result, rev_resp.screenshot) == (
        True,
        True,
        True,
        None,
    )
    assert "state" not in rev_resp.result
    assert set(bridge._observations._states) == retained_before

    # Command TTL expiry during post-action wait also discards fresh state and returns follow_up_state='expired'.
    bridge.grant_local_control(computer=True)
    await _send(bridge, "get_app_state", seq, app=OTHER_APP_ID, observation="tree")
    seq += 1
    s2 = _response(transport).result["state"]["state_id"]
    retained_before = set(bridge._observations._states)
    on_wait.append(lambda: now.__setitem__(0, NOW_SECONDS + 100.0))
    await _send(
        bridge,
        "click",
        seq,
        app=OTHER_APP_ID,
        state_id=s2,
        x=10,
        y=10,
        observation=observation,
        settle_ms=200,
    )
    exp_resp = _response(transport)
    assert (
        exp_resp.ok,
        exp_resp.result["action_completed"],
        exp_resp.result["follow_up_state"],
        exp_resp.screenshot,
    ) == (True, True, "expired", None)
    assert "state" not in exp_resp.result
    assert set(bridge._observations._states) == retained_before
    bridge.close()


@pytest.mark.asyncio
async def test_launch_app_with_observation_none_invalidates_prior_state_id(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """launch_app(observation='none') skips capture while backend launch still invalidates prior state_id."""
    from tests.test_desktop_accessibility import _install_fake_appkit  # noqa: PLC0415

    backend, _, _ = _fake_mac_backend()
    _install_fake_appkit(monkeypatch)

    class _BackendBackedProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            self.calls.append(("get_app_state", app_id))
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                window_id=window_id,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )

        def launch_app(self, app_id: str) -> None:
            self.calls.append(("launch_app", app_id))
            backend.launch_app(app_id)

        def click(self, *, destination: InputDestination, **kwargs: object) -> None:
            backend.prepare_fallback(destination)
            super().click(destination=destination, **kwargs)  # type: ignore[arg-type]

    provider = _BackendBackedProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )
    await _send(bridge, "screenshot", 1, app=APP_ID, observation="screenshot")
    s1 = _response(transport).result["state"]["state_id"]

    await _send(bridge, "launch_app", 2, app=APP_ID, observation="none")
    launch_resp = _response(transport)
    assert (launch_resp.ok, launch_resp.screenshot, launch_resp.result["observation"]) == (True, None, {"mode": "none"})
    assert "state" not in launch_resp.result

    await _send(bridge, "click", 3, app=APP_ID, state_id=s1, x=50, y=50, observation="none")
    assert _response(transport).ok is False
    assert "request get_app_state" in (_response(transport).error or "")
    assert [name for name, _ in provider.calls] == ["get_app_state", "screenshot", "launch_app"]
    bridge.close()


@pytest.mark.asyncio
async def test_follow_up_passes_pre_action_fingerprint_adaptive_budget_and_strict_deadline(
    transport: AsyncMock,
) -> None:
    """Tree/both follow-ups use change-aware wait_budget_ms with zero blind sleep; screenshot/launch keep bounded sleep."""
    sleeps: list[float] = []
    monotonic = [500.0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))

    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: monotonic[0],
        sleep=fake_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # 1) Direct get_app_state receives a monotonic deadline strictly earlier than command expiry.
    await _send(bridge, "get_app_state", 1, expires_at_ms=expires, app=APP_ID, observation="tree")
    s1 = _response(transport).result["state"]["state_id"]
    direct_kwargs = provider.get_app_state_kwargs[-1]
    assert direct_kwargs["previous_fingerprint"] is None
    assert direct_kwargs["wait_budget_ms"] == 0
    assert isinstance(direct_kwargs["deadline_monotonic"], float)
    assert monotonic[0] < direct_kwargs["deadline_monotonic"] < monotonic[0] + 10.0

    # 2) Default control follow-up passes pre-action fingerprint and default 450ms budget without blind sleep.
    expected_fp = replace(STATE, app_id=APP_ID, state_id=s1).fingerprint
    await _send(bridge, "click_element", 2, expires_at_ms=expires, app=APP_ID, state_id=s1, element_index=0)
    default_kwargs = provider.get_app_state_kwargs[-1]
    assert default_kwargs["previous_fingerprint"] == expected_fp
    assert default_kwargs["wait_budget_ms"] == 450
    assert isinstance(default_kwargs["deadline_monotonic"], float)
    assert monotonic[0] < default_kwargs["deadline_monotonic"] < monotonic[0] + 10.0
    assert sleeps == []

    # 3) Explicit settle_ms overrides wait_budget_ms on tree/both without blind asyncio.sleep.
    s2 = _response(transport).result["state"]["state_id"]
    await _send(
        bridge,
        "click_element",
        3,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s2,
        element_ref=replace(STATE, app_id=APP_ID, state_id=s2).element_ref(0),
        observation="tree",
        settle_ms=1500,
    )
    override_kwargs = provider.get_app_state_kwargs[-1]
    assert (
        _response(transport).ok,
        override_kwargs["previous_fingerprint"],
        override_kwargs["wait_budget_ms"],
        sleeps,
    ) == (
        True,
        expected_fp,
        1500,
        [],
    )

    # 4) Explicit settle_ms=0 on tree sets wait_budget_ms=0.
    s3 = _response(transport).result["state"]["state_id"]
    await _send(
        bridge,
        "click_element",
        4,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s3,
        element_ref=replace(STATE, app_id=APP_ID, state_id=s3).element_ref(0),
        observation="tree",
        settle_ms=0,
    )
    assert (_response(transport).ok, provider.get_app_state_kwargs[-1]["wait_budget_ms"], sleeps) == (True, 0, [])

    # 5) observation="screenshot" keeps bounded sleep honoring settle_ms and passes previous_fingerprint=None.
    await _send(
        bridge,
        "click",
        5,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s3,
        x=10,
        y=10,
        observation="screenshot",
        settle_ms=600,
    )
    assert sleeps == [0.6]
    assert provider.get_app_state_kwargs[-1]["previous_fingerprint"] is None
    assert provider.get_app_state_kwargs[-1]["wait_budget_ms"] == 0

    # 6) launch_app has no pre-action state_id -> bounded sleep when settle_ms > 0.
    sleeps.clear()
    await _send(bridge, "launch_app", 6, expires_at_ms=expires, app=APP_ID, observation="tree", settle_ms=300)
    assert sleeps == [0.3]
    assert provider.get_app_state_kwargs[-1]["previous_fingerprint"] is None
    assert provider.get_app_state_kwargs[-1]["wait_budget_ms"] == 0

    # 7) Screenshot-only pre-action observation has no tree fingerprint -> bounded sleep even with observation="both".
    sleeps.clear()
    await _send(bridge, "screenshot", 7, expires_at_ms=expires, app=APP_ID, observation="screenshot")
    s_shot = _response(transport).result["state"]["state_id"]
    await _send(
        bridge,
        "click",
        8,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s_shot,
        x=10,
        y=10,
        observation="both",
        settle_ms=250,
    )
    assert sleeps == [0.25]
    assert provider.get_app_state_kwargs[-1]["previous_fingerprint"] is None
    assert provider.get_app_state_kwargs[-1]["wait_budget_ms"] == 0
    bridge.close()


@pytest.mark.asyncio
async def test_change_aware_settle_ms_exits_early_with_mac_backend(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With tree observation, settle_ms=1500 exits immediately when the dialog appears at 80ms."""
    now = [100.0]
    ax_sleeps: list[float] = []
    bridge_sleeps: list[float] = []

    def fake_ax_sleep(seconds: float) -> None:
        ax_sleeps.append(round(seconds, 4))
        now[0] += seconds

    async def fake_bridge_sleep(seconds: float) -> None:
        bridge_sleeps.append(seconds)

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_ax_sleep)
    backend, services, _ = _fake_mac_backend()
    services.attributes["dialog"] = {"role": "AXSheet", "title": "Confirm Export"}

    class _DelayedDialogProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )

        def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
            backend.click_element(destination.app_id, destination.state_id, element_index)
            services.collection_count = 0

            def open_dialog_on_third_walk(count: int) -> None:
                if count == 3:
                    services.attributes["window-1"]["children"] = UserList(["button", "password", "dialog"])

            services.collection_hook = open_dialog_on_third_walk

    bridge = DesktopBridge(
        object(),
        _DelayedDialogProvider(),
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_bridge_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)
    await _send(bridge, "get_app_state", 1, expires_at_ms=expires, app=APP_ID, observation="tree")
    state1 = _response(transport).result["state"]
    button_ref = next(el["ref"] for el in state1["elements"] if el["role"] == "AXButton")

    ax_sleeps.clear()
    await _send(
        bridge,
        "click_element",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=state1["state_id"],
        element_ref=button_ref,
        observation="tree",
        settle_ms=1500,
    )
    resp = _response(transport)
    assert resp.ok is True
    assert any(el["role"] == "AXSheet" and el["name"] == "Confirm Export" for el in resp.result["state"]["elements"])
    assert resp.result["state"]["stability"] == "stable"
    assert bridge_sleeps == []
    assert ax_sleeps == [0.04, 0.08, 0.04]
    assert sum(ax_sleeps) < 0.25
    bridge.close()


@pytest.mark.asyncio
async def test_wait_for_observe_only_matches_and_remembers_actionable_refs(transport: AsyncMock) -> None:
    """wait_for works without a control lease, polls until present/absent, and stores actionable refs."""
    now = [100.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    spinner = AccessibilityElement(1, 1, 0, "AXProgressIndicator", None, "Loading", 50, True, False, None, ())
    confirm = AccessibilityElement(1, 1, 0, "AXButton", None, "Confirm Export", None, True, False, WINDOW, ("AXPress",))
    states = [
        AccessibilityState("w-1", APP_ID, "Editor", WINDOW, (STATE.elements[0], spinner), False),
        AccessibilityState("w-2", APP_ID, "Editor", WINDOW, (STATE.elements[0], spinner), False),
        AccessibilityState("w-3", APP_ID, "Editor", WINDOW, (STATE.elements[0], confirm), False),
    ]

    class _SequenceProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            self.calls.append(("get_app_state", app_id))
            self.include_elements_calls.append(include_elements)
            self.get_app_state_kwargs.append(
                {
                    "include_elements": include_elements,
                    "previous_fingerprint": previous_fingerprint,
                    "wait_budget_ms": wait_budget_ms,
                    "deadline_monotonic": deadline_monotonic,
                    "replace_state_id": replace_state_id,
                },
            )
            return states.pop(0) if len(states) > 1 else states[0]

    provider = _SequenceProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=False),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # Disallowed app is rejected like get_app_state.
    await _send(bridge, "wait_for", 1, expires_at_ms=expires, app=OTHER_APP_ID, text="Confirm")
    assert _response(transport).ok is False
    assert "allowlist" in (_response(transport).error or "")

    # Matches on third poll in observe-only mode with observation="both" (default) -> includes screenshot & refs.
    await _send(
        bridge,
        "wait_for",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        text="confirm",
        role="AXButton",
        timeout_ms=2000,
    )
    resp = _response(transport)
    assert resp.ok is True
    assert resp.screenshot is not None
    assert resp.result["matched"] is True
    assert resp.result["elapsed_ms"] == 150
    assert resp.result["observation"] == {"mode": "both"}
    assert sleeps == [0.05, 0.1]
    assert provider.include_elements_calls == [True, True, True]
    confirm_el = next(el for el in resp.result["state"]["elements"] if el["name"] == "Confirm Export")
    matched_state_id = resp.result["state"]["state_id"]

    # State from wait_for is remembered in DesktopObservations so refs are immediately actionable once control is granted.
    bridge.grant_local_control(600)
    await _send(
        bridge,
        "click_element",
        3,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=matched_state_id,
        element_ref=confirm_el["ref"],
        observation="none",
    )
    assert _response(transport).ok is True
    assert ("click_element", (APP_ID, matched_state_id, 1)) in provider.calls

    # state="absent" matches immediately once spinner is gone, with observation="tree" skipping screenshot.
    sleeps.clear()
    await _send(
        bridge,
        "wait_for",
        4,
        expires_at_ms=expires,
        app=APP_ID,
        role="AXProgressIndicator",
        state="absent",
        observation="tree",
    )
    absent_resp = _response(transport)
    assert (absent_resp.ok, absent_resp.screenshot, absent_resp.result["matched"]) == (True, None, True)
    assert absent_resp.result["observation"] == {"mode": "tree"}
    assert sleeps == []
    bridge.close()


@pytest.mark.asyncio
async def test_wait_for_timeout_ttl_bound_screenshot_mode_and_validation(transport: AsyncMock) -> None:
    """wait_for returns matched=False cleanly at timeout/TTL bound, supports screenshot mode, and validates params."""
    now = [200.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=False),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_sleep,
    )

    # Validation errors fail closed before polling.
    for seq, params, expected in (
        (1, {"app": APP_ID}, "at least one of text or role"),
        (2, {"app": APP_ID, "text": "Save", "state": "gone"}, "present or absent"),
        (3, {"app": APP_ID, "text": "Save", "timeout_ms": 0}, "integer from 1 to 10000"),
        (4, {"app": APP_ID, "text": "Save", "observation": "none"}, "wait_for action requires an observation"),
        (5, {"app": APP_ID, "text": "Save", "settle_ms": 100}, "requires an application control action"),
        (6, {"app": APP_ID, "text": "Save", "bogus": 1}, "Unexpected desktop parameters: bogus."),
    ):
        await _send(bridge, "wait_for", seq, **params)
        assert _response(transport).ok is False
        assert expected in (_response(transport).error or "")
    assert provider.calls == []

    # Timeout capped strictly earlier than command.expires_at_ms even when timeout_ms=10_000 (1s TTL -> 0.75s ceiling).
    short_expires = round((NOW_SECONDS + 1.0) * 1000)
    await _send(
        bridge,
        "wait_for",
        7,
        expires_at_ms=short_expires,
        app=APP_ID,
        text="Never Appears",
        timeout_ms=10_000,
        observation="tree",
    )
    timeout_resp = _response(transport)
    assert timeout_resp.ok is True
    assert timeout_resp.result["matched"] is False
    assert timeout_resp.result["elapsed_ms"] == 750
    assert "state" in timeout_resp.result
    assert round(sum(sleeps), 4) == 0.75
    assert all(
        isinstance(kw["deadline_monotonic"], float) and kw["deadline_monotonic"] < 200.0 + 1.0
        for kw in provider.get_app_state_kwargs
    )

    # observation="screenshot" evaluates AX tree condition, attaches screenshot, and omits elements from state.
    sleeps.clear()
    long_expires = round((NOW_SECONDS + 10.0) * 1000)
    await _send(
        bridge,
        "wait_for",
        8,
        expires_at_ms=long_expires,
        app=APP_ID,
        text="Save",
        observation="screenshot",
    )
    shot_resp = _response(transport)
    assert shot_resp.ok is True
    assert shot_resp.screenshot is not None
    assert shot_resp.result["matched"] is True
    assert "elements" not in shot_resp.result["state"]

    # Screenshot capture failure degrades cleanly with warning while keeping matched/elapsed_ms/state.
    provider.screenshot_error = True
    await _send(
        bridge,
        "wait_for",
        9,
        expires_at_ms=long_expires,
        app=APP_ID,
        text="Save",
        observation="both",
    )
    degraded = _response(transport)
    assert degraded.ok is True
    assert degraded.screenshot is None
    assert degraded.result["matched"] is True
    assert degraded.result["follow_up_screenshot"] == "failed"
    assert "warning" in degraded.result
    assert "state" in degraded.result
    bridge.close()


@pytest.mark.asyncio
async def test_reused_state_id_invalidates_fingerprint_and_falls_back_to_bounded_settle(
    transport: AsyncMock,
) -> None:
    """Mutating an app invalidates retained fingerprints so a reused state_id honors settle_ms instead of exiting early."""
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))

    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        sleep=fake_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)
    await _send(bridge, "get_app_state", 1, expires_at_ms=expires, app=APP_ID, observation="tree")
    s1 = _response(transport).result["state"]["state_id"]

    # First control action against s1 runs with observation="none" and invalidates s1's stored fingerprint.
    await _send(
        bridge,
        "type_text",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s1,
        text="hello",
        observation="none",
    )
    assert _response(transport).ok is True

    # Reusing s1 on the next action must NOT pass the stale pre-type_text fingerprint; it honors settle_ms=1000.
    await _send(
        bridge,
        "click",
        3,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s1,
        x=10,
        y=10,
        observation="tree",
        settle_ms=1000,
    )
    assert _response(transport).ok is True
    assert sleeps == [1.0]
    assert provider.get_app_state_kwargs[-1]["previous_fingerprint"] is None
    assert provider.get_app_state_kwargs[-1]["wait_budget_ms"] == 0
    bridge.close()


@pytest.mark.asyncio
async def test_explicit_settle_ms_zero_skips_phase_one_wait_with_mac_backend(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit settle_ms=0 disables phase-1 wait (2 walks / 40ms) whereas omitted settle_ms runs the 450ms wait."""
    now = [100.0]
    ax_sleeps: list[float] = []

    def fake_ax_sleep(seconds: float) -> None:
        ax_sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_ax_sleep)
    backend, _, _ = _fake_mac_backend()

    class _NoopMacProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )

        def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
            backend.click_element(destination.app_id, destination.state_id, element_index)

    bridge = DesktopBridge(
        object(),
        _NoopMacProvider(),
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # 1) Explicit settle_ms=0 skips phase-1 wait on an unchanged tree (only 40ms phase-2 confirmation).
    await _send(bridge, "get_app_state", 1, expires_at_ms=expires, app=APP_ID, observation="tree")
    state1 = _response(transport).result["state"]
    btn_ref = next(el["ref"] for el in state1["elements"] if el["role"] == "AXButton")
    ax_sleeps.clear()
    await _send(
        bridge,
        "click_element",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=state1["state_id"],
        element_ref=btn_ref,
        observation="tree",
        settle_ms=0,
    )
    assert _response(transport).ok is True
    assert ax_sleeps == [0.04]

    # 2) Omitting settle_ms runs the default 450ms phase-1 change-detection wait on an unchanged tree
    # (even when clicking an unchanged element via diff.base_state_id after a delta follow-up).
    state2 = _response(transport).result["state"]
    assert state2["diff"]["base_state_id"] == state1["state_id"]
    ax_sleeps.clear()
    await _send(
        bridge,
        "click_element",
        3,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=state2["diff"]["base_state_id"],
        element_ref=btn_ref,
        observation="tree",
    )
    assert _response(transport).ok is True
    assert round(sum(ax_sleeps), 4) == 0.45
    bridge.close()


@pytest.mark.asyncio
async def test_wait_for_rejects_primary_screen_and_never_proves_absence_on_truncated_tree(
    transport: AsyncMock,
) -> None:
    """wait_for fails closed on primary-screen and refuses to match absent on truncated trees."""
    now = [300.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    truncated_state = AccessibilityState("t-1", APP_ID, "Editor", WINDOW, (STATE.elements[0],), True, "truncated")
    complete_state = AccessibilityState("t-2", APP_ID, "Editor", WINDOW, (STATE.elements[0],), False, "stable")
    queued_states: list[AccessibilityState] = [truncated_state, truncated_state]

    class _TruncatedProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            del include_elements, previous_fingerprint, wait_budget_ms, deadline_monotonic, replace_state_id
            self.calls.append(("get_app_state", app_id))
            return queued_states.pop(0) if len(queued_states) > 1 else queued_states[0]

    provider = _TruncatedProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_sleep,
    )
    bridge.grant_local_control(computer=True)
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # primary-screen is rejected cleanly before polling.
    await _send(bridge, "wait_for", 1, expires_at_ms=expires, app="primary-screen", text="Save")
    primary_resp = _response(transport)
    assert primary_resp.ok is False
    assert "primary-screen is not supported" in (primary_resp.error or "")
    assert provider.calls == []

    # Truncated tree stays matched=False for state="absent" and includes a clear warning at timeout.
    await _send(
        bridge,
        "wait_for",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        role="AXProgressIndicator",
        state="absent",
        timeout_ms=150,
        observation="tree",
    )
    trunc_resp = _response(transport)
    assert trunc_resp.ok is True
    assert trunc_resp.result["matched"] is False
    assert "truncated" in str(trunc_resp.result.get("warning", "")).lower()
    assert len(provider.calls) >= 2

    # Once the tree becomes non-truncated without the element, state="absent" matches cleanly without warning.
    queued_states[:] = [truncated_state, complete_state]
    await _send(
        bridge,
        "wait_for",
        3,
        expires_at_ms=expires,
        app=APP_ID,
        role="AXProgressIndicator",
        state="absent",
        timeout_ms=500,
        observation="tree",
    )
    ok_resp = _response(transport)
    assert ok_resp.ok is True
    assert ok_resp.result["matched"] is True
    assert "warning" not in ok_resp.result
    bridge.close()


@pytest.mark.asyncio
async def test_wait_for_multi_poll_adds_at_most_one_retained_backend_state(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-poll wait_for replaces intermediate poll states so live refs in the 128-entry backend cache are not evicted."""
    now = [400.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    # Share the deadline's clock, but let only the bridge's backoff advance it to exercise multiple polls.
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.time",
        SimpleNamespace(monotonic=lambda: now[0], sleep=lambda _seconds: None),
    )
    backend, _, _ = _fake_mac_backend()
    preserved = [backend.get_app_state(APP_ID).state_id for _ in range(127)]
    assert len(backend._states) == 127

    class _MacWaitProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            self.calls.append(("get_app_state", app_id))
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )

    provider = _MacWaitProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=False),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)
    await _send(
        bridge,
        "wait_for",
        1,
        expires_at_ms=expires,
        app=APP_ID,
        text="Never Appears",
        timeout_ms=600,
        observation="tree",
    )
    resp = _response(transport)
    assert resp.ok is True
    assert resp.result["matched"] is False
    assert len(provider.calls) >= 5
    assert len(backend._states) == 128
    assert all(state_id in backend._states for state_id in preserved)
    assert resp.result["state"]["state_id"] in backend._states
    bridge.close()


@pytest.mark.asyncio
async def test_wait_for_does_not_poll_or_match_after_timeout_elapses(transport: AsyncMock) -> None:
    """wait_for starts no new poll after wait_deadline, but evaluates any in-flight poll that started before it."""
    wall = [NOW_SECONDS]
    monotonic = [500.0]
    on_sleep, on_poll = [], []
    confirm = AccessibilityElement(1, 1, 0, "AXButton", None, "Confirm", None, True, False, WINDOW, ("AXPress",))
    states = [
        AccessibilityState("w-init", APP_ID, "Editor", WINDOW, (STATE.elements[0],), False),
        AccessibilityState("w-match", APP_ID, "Editor", WINDOW, (STATE.elements[0], confirm), False),
    ]

    async def fake_sleep(seconds: float) -> None:
        if on_sleep:
            on_sleep.pop(0)(seconds)
        else:
            monotonic[0] += seconds

    class _TimedProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            del include_elements, previous_fingerprint, wait_budget_ms, deadline_monotonic, replace_state_id
            self.calls.append(("get_app_state", app_id))
            if on_poll:
                on_poll.pop(0)()
            return states.pop(0) if len(states) > 1 else states[0]

    provider = _TimedProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=False),
        clock=lambda: wall[0],
        monotonic_clock=lambda: monotonic[0],
        sleep=fake_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # 1) Backoff sleep overshoots timeout_ms=50 (60ms elapsed): must NOT start poll 2 or match w-match.
    on_sleep.append(lambda _seconds: monotonic.__setitem__(0, monotonic[0] + 0.06))
    await _send(
        bridge,
        "wait_for",
        1,
        expires_at_ms=expires,
        app=APP_ID,
        text="Confirm",
        timeout_ms=50,
        observation="tree",
    )
    resp1 = _response(transport)
    assert (resp1.ok, resp1.result["matched"], resp1.result["elapsed_ms"]) == (True, False, 60)
    assert resp1.result["state"]["state_id"] == "w-init"
    assert len(provider.calls) == 1

    # 2) Poll started before wait_deadline takes > timeout_ms=50 and returns a matching state -> reports matched=True.
    on_poll.append(lambda: monotonic.__setitem__(0, monotonic[0] + 0.06))
    await _send(
        bridge,
        "wait_for",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        text="Confirm",
        timeout_ms=50,
        observation="tree",
    )
    resp2 = _response(transport)
    assert (resp2.ok, resp2.result["matched"], resp2.result["state"]["state_id"]) == (True, True, "w-match")

    # 3) If command TTL expires during a matching poll, state is still discarded with matched=False and expiry warning.
    retained_before = set(bridge._observations._states)
    on_poll.append(lambda: wall.__setitem__(0, NOW_SECONDS + 20.0))
    await _send(
        bridge,
        "wait_for",
        3,
        expires_at_ms=expires,
        app=APP_ID,
        text="Confirm",
        timeout_ms=50,
        observation="tree",
    )
    resp3 = _response(transport)
    assert (resp3.ok, resp3.result["matched"], "state" in resp3.result) == (True, False, False)
    assert "expired" in str(resp3.result.get("warning", "")).lower()
    assert set(bridge._observations._states) == retained_before
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app_id", "stop", "expected"),
    [
        (OTHER_APP_ID, False, "Whole-computer control is no longer active. Ask the user to resume control."),
        (APP_ID, True, "Desktop access stopped before a new observation could be taken."),
    ],
    ids=["unsaved-app-revoked", "saved-app-fenced"],
)
async def test_batch_wait_for_does_not_repoll_after_access_ends(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    app_id: str,
    *,
    stop: bool,
    expected: str,
) -> None:
    """A batch wait cannot poll again after shutdown or after the app leaves observation scope."""
    provider = FakeProvider()
    collect = provider.get_app_state

    def poll(app: str, **kwargs: object) -> AccessibilityState:
        state = collect(app, **kwargs)
        return replace(state, elements=()) if provider.state_count == 1 else state

    async def end_access_on_backoff(_seconds: float) -> None:
        if stop:
            bridge.fence()
        else:
            bridge.revoke_local_control()

    monkeypatch.setattr(provider, "get_app_state", poll)
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        sleep=end_access_on_backoff,
    )
    bridge.grant_local_control(computer=True)
    await _send(
        bridge,
        "batch",
        1,
        app=app_id,
        observation="none",
        steps=[{"action": "wait_for", "text": "Save", "timeout_ms": 100}],
    )
    response = _response(transport)
    assert not response.ok
    assert response.error == expected
    assert provider.calls == [("get_app_state", app_id)]
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pairing_id", "requesters"),
    [
        ("replacement", frozenset({"@bob:example.org"})),
        ("replacement", frozenset({"@alice:example.org"})),
        ("original", frozenset({"@bob:example.org"})),
    ],
    ids=["new-pairing-and-caller", "new-pairing", "removed-caller"],
)
async def test_wait_for_does_not_repoll_for_a_stale_pairing_or_caller(
    transport: AsyncMock,
    pairing_id: str,
    requesters: frozenset[str],
) -> None:
    """Replacing a pairing or removing the requester during backoff ends even saved-app observation."""
    policy = _policy()
    original = DesktopControllerPolicy(CONTROLLER, policy.allowed_requester_ids, policy.allowed_agent_names, "original")
    provider = FakeProvider(state_error_after=1)

    async def reload_on_backoff(_seconds: float) -> None:
        bridge.update_controllers((replace(original, pairing_id=pairing_id, allowed_requester_ids=requesters),))

    bridge = DesktopBridge(
        object(),
        provider,
        replace(policy, controllers=(original,)),
        clock=lambda: NOW_SECONDS,
        sleep=reload_on_backoff,
    )
    try:
        command = _command(
            "wait_for",
            parameters={"app": APP_ID, "text": "Never", "timeout_ms": 500, "observation": "tree"},
        )
        await _handle(bridge, _event(command))
        response = bridge._journal.get(command.request_id).response
        if pairing_id == original.pairing_id:
            assert _response(transport) == response
        else:
            transport.assert_not_awaited()
        assert response.ok
        assert response.result["matched"] is False
        assert response.result["warning"] == "Desktop command requester or agent is no longer allowed by local policy."
        assert "state" not in response.result
        assert not bridge._observations._states
        assert provider.calls == [("get_app_state", APP_ID)]
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_wait_for_tree_discards_state_on_backoff_revocation_and_ttl_expiry(transport: AsyncMock) -> None:
    """Revocation or command TTL expiry during wait_for backoff sleep discards last_state and warns in tree mode."""
    wall = [NOW_SECONDS]
    monotonic = [600.0]
    on_sleep = []

    async def fake_sleep(seconds: float) -> None:
        monotonic[0] += seconds
        if on_sleep:
            on_sleep.pop(0)()

    provider = FakeProvider(running_apps=[DesktopApp(OTHER_APP_ID, "Terminal", True)])
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: wall[0],
        monotonic_clock=lambda: monotonic[0],
        sleep=fake_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # 1) Access revoked during backoff sleep in tree mode: clears last_state and returns access-ended warning.
    bridge.grant_local_control(computer=True)
    retained_before = set(bridge._observations._states)
    on_sleep.append(bridge.revoke_local_control)
    await _send(
        bridge,
        "wait_for",
        1,
        expires_at_ms=expires,
        app=OTHER_APP_ID,
        text="Never",
        timeout_ms=500,
        observation="tree",
    )
    rev_resp = _response(transport)
    assert (rev_resp.ok, rev_resp.result["matched"], "state" in rev_resp.result) == (True, False, False)
    assert "Access to this application ended" in str(rev_resp.result.get("warning", ""))
    assert set(bridge._observations._states) == retained_before

    # 2) Command TTL expires during backoff sleep: discards last_state cleanly with expiry warning.
    retained_before = set(bridge._observations._states)
    on_sleep.append(lambda: wall.__setitem__(0, NOW_SECONDS + 20.0))
    await _send(
        bridge,
        "wait_for",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        text="Never",
        timeout_ms=500,
        observation="tree",
    )
    exp_resp = _response(transport)
    assert (exp_resp.ok, exp_resp.result["matched"], "state" in exp_resp.result) == (True, False, False)
    assert "expired" in str(exp_resp.result.get("warning", "")).lower()
    assert set(bridge._observations._states) == retained_before
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", [True, False], ids=["scope-revoked", "unrelated-ax-error"])
async def test_wait_for_preserves_no_match_receipt_when_native_ax_poll_is_refused(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    *,
    revoked: bool,
) -> None:
    """A native scope refusal has the same receipt as revocation between polls, unlike unrelated AX failures."""
    backend, services, workspace = _fake_mac_backend()
    workspace.applications[0].bundle_id = OTHER_APP_ID
    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )

    def interrupt_ax_poll(_count: int) -> None:
        if not revoked:
            msg = "No readable AX window."
            raise AccessibilityError(msg)
        bridge.revoke_local_control()

    services.collection_hook = interrupt_ax_poll
    monkeypatch.setattr(provider, "get_app_state", _synthetic_ax_provider(backend).get_app_state)
    try:
        bridge.grant_local_control(computer=True)
        await _send(bridge, "wait_for", 1, app=OTHER_APP_ID, text="Never", timeout_ms=500, observation="tree")

        response = _response(transport)
        assert services.collection_count == 1
        assert not bridge._observations._states
        assert "state" not in response.result
        if revoked:
            assert response.ok
            assert response.result["matched"] is False
            assert "Access to this application ended" in response.result["warning"]
        else:
            assert not response.ok
            assert response.error == "No readable AX window."
            assert "matched" not in response.result
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("lock_during", ["collection", "backoff"])
async def test_wait_for_stops_polling_and_withholds_state_when_screen_locks(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    lock_during: str,
) -> None:
    """A lock discards both a matching in-flight result and the last poll before another read."""
    provider = FakeProvider()
    collect = provider.get_app_state
    locked = False

    def poll(app: str, **kwargs: object) -> AccessibilityState:
        nonlocal locked
        state = collect(app, **kwargs)
        locked = lock_during == "collection"
        return state

    async def lock_on_backoff(_seconds: float) -> None:
        nonlocal locked
        locked = True

    monkeypatch.setattr(provider, "get_app_state", poll)
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: locked)
    bridge = DesktopBridge(object(), provider, _policy(), clock=lambda: NOW_SECONDS, sleep=lock_on_backoff)
    await _send(
        bridge,
        "wait_for",
        1,
        app=APP_ID,
        text="Save" if lock_during == "collection" else "Not ready",
        observation="tree",
    )
    response = _response(transport)
    assert response.ok
    assert response.result["matched"] is False
    assert "Screen is locked" in response.result["warning"]
    assert "state" not in response.result
    assert not bridge._observations._states
    assert provider.calls == [("get_app_state", APP_ID)]
    bridge.close()


@pytest.mark.asyncio
async def test_follow_up_screenshot_retries_once_on_window_change_without_repeating_action(
    transport: AsyncMock,
) -> None:
    """Post-action window/geometry change re-observes and screenshots once without repeating the action."""

    class _RaceProvider(FakeProvider):
        def __init__(self, fail_times: int) -> None:
            super().__init__()
            self.fail_times = fail_times
            self.screenshot_attempts: list[str] = []

        def screenshot(self, *, app_id: str, state_id: str) -> ScreenCapture:
            self.screenshot_attempts.append(state_id)
            if self.fail_times > 0:
                self.fail_times -= 1
                msg = "Accessibility target window changed; request get_app_state again before capture."
                raise AccessibilityWindowChangedError(msg)
            return super().screenshot(app_id=app_id, state_id=state_id)

    # One transient window change recovers cleanly with fresh state_id + screenshot and never repeats click_element.
    provider = _RaceProvider(fail_times=0)
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    await _send(bridge, "get_app_state", 1, app=APP_ID)
    s1 = _response(transport).result["state"]["state_id"]

    provider.fail_times = 1
    provider.screenshot_attempts.clear()
    await _send(bridge, "click_element", 2, app=APP_ID, state_id=s1, element_index=0)
    reply = _response(transport)
    assert reply.ok is True
    assert reply.screenshot is not None
    assert "warning" not in reply.result
    assert "follow_up_screenshot" not in reply.result
    s3 = reply.result["state"]["state_id"]
    assert s3 == "state-3"
    assert provider.screenshot_attempts == ["state-2", "state-3"]
    assert [name for name, _ in provider.calls].count("click_element") == 1

    # Retried state_id is remembered by the bridge and usable for the next action.
    await _send(bridge, "click_element", 3, app=APP_ID, state_id=s3, element_index=0, observation="none")
    assert _response(transport).ok is True

    # A second consecutive window change stops after one retry and returns partial warning without repeating action.
    provider.fail_times = 2
    provider.screenshot_attempts.clear()
    await _send(bridge, "click_element", 4, app=APP_ID, state_id=s3, element_index=0)
    partial = _response(transport)
    assert partial.ok is True
    assert partial.screenshot is None
    assert partial.result["follow_up_screenshot"] == "failed"
    assert provider.screenshot_attempts == ["state-4", "state-5"]
    assert [name for name, _ in provider.calls].count("click_element") == 3
    bridge.close()


@pytest.mark.asyncio
async def test_follow_up_retry_respects_ttl_error_type_action_kind_and_scope(
    transport: AsyncMock,
) -> None:
    """Retry never fires when TTL expired, on non-window-change errors, during reads/action execution, or after revoke."""
    now = [NOW_SECONDS]

    class _ControlledProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.next_screenshot_error: Exception | None = None
            self.fail_click_error: Exception | None = None
            self.on_screenshot: Callable[[], None] | None = None
            self.screenshot_calls = 0

        def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
            if self.fail_click_error is not None:
                err = self.fail_click_error
                self.fail_click_error = None
                raise err
            super().click_element(destination=destination, element_index=element_index)

        def screenshot(self, *, app_id: str, state_id: str) -> ScreenCapture:
            self.screenshot_calls += 1
            if self.on_screenshot is not None:
                self.on_screenshot()
            if self.next_screenshot_error is not None:
                err = self.next_screenshot_error
                self.next_screenshot_error = None
                raise err
            return super().screenshot(app_id=app_id, state_id=state_id)

    provider = _ControlledProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: now[0])
    await _send(bridge, "get_app_state", 1, app=APP_ID)
    s1 = _response(transport).result["state"]["state_id"]

    # 1. Non-follow-up get_app_state never retries on AccessibilityWindowChangedError.
    provider.screenshot_calls = 0
    provider.next_screenshot_error = AccessibilityWindowChangedError("window changed")
    await _send(bridge, "get_app_state", 2, app=APP_ID)
    assert _response(transport).result["follow_up_screenshot"] == "failed"
    assert provider.screenshot_calls == 1

    # 2. Action execution failure never retries.
    provider.fail_click_error = AccessibilityWindowChangedError("window changed")
    await _send(bridge, "click_element", 3, app=APP_ID, state_id=s1, element_index=0)
    assert _response(transport).ok is False
    assert "window changed" in (_response(transport).error or "")

    # 3. Non-window-change AccessibilityError during follow-up screenshot does not retry.
    provider.screenshot_calls = 0
    provider.next_screenshot_error = AccessibilityError("Screen Recording denied")
    await _send(bridge, "click_element", 4, app=APP_ID, state_id=s1, element_index=0)
    assert _response(transport).result["follow_up_screenshot"] == "failed"
    assert provider.screenshot_calls == 1

    # 4. Expired command TTL skips retry.
    provider.screenshot_calls = 0
    provider.next_screenshot_error = AccessibilityWindowChangedError("window changed")
    provider.on_screenshot = lambda: now.__setitem__(0, NOW_SECONDS + 100.0)
    await _send(bridge, "click_element", 5, app=APP_ID, state_id=s1, element_index=0)
    assert _response(transport).result["follow_up_screenshot"] == "failed"
    assert provider.screenshot_calls == 1

    # 5. Revoked computer scope before retry refuses new observation without re-calling get_app_state.
    now[0] = NOW_SECONDS
    provider.on_screenshot = None
    bridge.grant_local_control(computer=True)
    await _send(bridge, "get_app_state", 6, app="com.other.App")
    other_state = _response(transport).result["state"]["state_id"]
    state_reads_before = provider.state_count
    provider.screenshot_calls = 0
    provider.next_screenshot_error = AccessibilityWindowChangedError("window changed")
    provider.on_screenshot = lambda: bridge.revoke_local_control()
    await _send(bridge, "click_element", 7, app="com.other.App", state_id=other_state, element_index=0)
    revoked_reply = _response(transport)
    assert "Access to this application ended" in str(revoked_reply.result.get("warning", ""))
    assert provider.screenshot_calls == 1
    assert provider.state_count == state_reads_before + 1
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_window_id_selection_pinning_and_fallback_when_closed(transport: AsyncMock) -> None:
    """Bridge validates window_id, keeps pinned follow-ups on that window, and falls back if that window closes."""

    class _PinningProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.closed_window_ids: set[int] = set()

        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            if window_id is not None and window_id in self.closed_window_ids:
                msg = f"Allowed application has no accessible window with window_id {window_id}."
                raise AccessibilityError(msg)
            return super().get_app_state(app_id, include_elements=include_elements, window_id=window_id)

    provider = _PinningProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)

    # Invalid window_id or disallowed actions are rejected before touching the provider.
    for seq, action, params in (
        (1, "get_app_state", {"app": APP_ID, "window_id": 0}),
        (2, "screenshot", {"app": APP_ID, "window_id": True}),
        (3, "list_apps", {"window_id": 202}),
    ):
        await _send(bridge, action, seq, **params)
        assert _response(transport).ok is False
    assert provider.calls == []

    # Explicit window_id=202 pins both initial observation and subsequent follow-ups.
    await _send(bridge, "get_app_state", 4, app=APP_ID, window_id=202)
    reply1 = _response(transport)
    assert reply1.ok is True
    assert reply1.result["state"]["window_id"] == 202
    s1 = reply1.result["state"]["state_id"]

    save_ref = reply1.result["state"]["elements"][0]["ref"]
    await _send(bridge, "click_element", 5, app=APP_ID, state_id=s1, element_index=0)
    reply2 = _response(transport)
    assert reply2.ok is True
    assert reply2.result["state"]["window_id"] == 202
    assert reply2.result["state"]["diff"]["base_state_id"] == s1
    s2 = reply2.result["state"]["state_id"]
    assert (destination := bridge._observations.input_destination(s2)) is not None
    assert destination.pinned_window_id == 202
    assert provider.window_id_calls == [202, 202]

    # When the pinned window closes after an action, follow-up falls back to the active window with a concise warning.
    provider.closed_window_ids.add(202)
    await _send(bridge, "click_element", 6, app=APP_ID, state_id=s1, element_ref=save_ref)
    reply3 = _response(transport)
    assert reply3.ok is True
    assert "window_id" not in reply3.result["state"]
    assert "Pinned window 202 closed" in str(reply3.result.get("warning", ""))
    assert provider.window_id_calls == [202, 202, None]
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_scoped_and_filtered_get_app_state_end_to_end(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bridge threads interactive_only, query, root_ref, and include_bounds while blocking fallback on filtered states."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["window-1"]["children"] = UserList(["status", "sidebar"])
    services.attributes["status"] = {
        "role": "AXStaticText",
        "title": "Idle",
        "position": SimpleNamespace(x=20, y=30),
        "size": SimpleNamespace(width=100, height=20),
    }
    services.attributes["sidebar"] = {
        "role": "AXGroup",
        "title": "Sidebar",
        "position": SimpleNamespace(x=10, y=20),
        "size": SimpleNamespace(width=200, height=600),
        "children": UserList(["nav-text", "button"]),
    }
    services.attributes["nav-text"] = {
        "role": "AXStaticText",
        "title": "Workspace",
        "position": SimpleNamespace(x=20, y=60),
        "size": SimpleNamespace(width=120, height=20),
    }

    class _MacFilteredProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            interactive_only: bool = False,
            query: str | None = None,
            root_state_id: str | None = None,
            root_element_index: int | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                window_id=window_id,
                interactive_only=interactive_only,
                query=query,
                root_state_id=root_state_id,
                root_element_index=root_element_index,
            )

        def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
            backend.click_element(destination.app_id, destination.state_id, element_index)

    bridge = DesktopBridge(
        client=object(),
        provider=_MacFilteredProvider(),
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )

    # 1. Initial full state omits passive bounds by default.
    await _handle(bridge, _event(_command("get_app_state", request_id="f1", sequence=1, parameters={"app": APP_ID})))
    full_resp = _response(transport)
    assert full_resp.ok
    full_elements = full_resp.result["state"]["elements"]
    status_el = next(el for el in full_elements if el.get("name") == "Idle")
    sidebar_el = next(el for el in full_elements if el.get("name") == "Sidebar")
    assert "bounds" not in status_el
    assert "filtered" not in full_resp.result["state"]

    # 2. include_bounds=True emits compact bounds on passive nodes too.
    await _handle(
        bridge,
        _event(
            _command(
                "get_app_state",
                request_id="f2",
                sequence=2,
                parameters={"app": APP_ID, "include_bounds": True, "observation": "tree"},
            ),
        ),
    )
    bounds_resp = _response(transport)
    assert bounds_resp.ok
    status_with_bounds = next(el for el in bounds_resp.result["state"]["elements"] if el.get("name") == "Idle")
    assert isinstance(status_with_bounds["bounds"], list)
    assert len(status_with_bounds["bounds"]) == 4

    # 3. root_ref + query scopes to sidebar subtree, emits filtered=True, and fresh element_ref clicks cleanly.
    await _handle(
        bridge,
        _event(
            _command(
                "get_app_state",
                request_id="f3",
                sequence=3,
                parameters={"app": APP_ID, "root_ref": sidebar_el["ref"], "interactive_only": True, "query": "save"},
            ),
        ),
    )
    filtered_resp = _response(transport)
    assert filtered_resp.ok
    filtered_state = filtered_resp.result["state"]
    assert filtered_state["filtered"] is True
    assert [el["name"] for el in filtered_state["elements"]] == ["Save"]
    save_ref = filtered_state["elements"][0]["ref"]
    filtered_state_id = filtered_state["state_id"]

    async def dispatch(cmd: DesktopCommand) -> DesktopResponse:
        await bridge.on_to_device_event(_event(cmd))
        await _execute(bridge)
        await bridge._deliver_pending()
        return _response(transport)

    # Untargeted coordinate fallback is blocked on the filtered state even though a screenshot was captured.
    fallback_resp = await dispatch(
        _command(
            "click",
            request_id="f4",
            sequence=4,
            parameters={"app": APP_ID, "state_id": filtered_state_id, "x": 500, "y": 500, "button": "left"},
        ),
    )
    assert not fallback_resp.ok
    assert "unfiltered observation" in (fallback_resp.error or "")

    # Semantic click_element using the filtered observation's fresh element_ref succeeds.
    click_resp = await dispatch(
        _command(
            "click_element",
            request_id="f5",
            sequence=5,
            parameters={
                "app": APP_ID,
                "state_id": filtered_state_id,
                "element_ref": save_ref,
                "observation": "none",
            },
        ),
    )
    assert click_resp.ok
    assert services.performed_actions == [("button", "AXPress")]

    # Cross-session root_ref is rejected before execution.
    cross_session_resp = await dispatch(
        replace(
            _command(
                "get_app_state",
                request_id="f6",
                sequence=6,
                parameters={"app": APP_ID, "root_ref": sidebar_el["ref"]},
            ),
            session_id="other-session",
        ),
    )
    assert not cross_session_resp.ok
    assert "scope" in (cross_session_resp.error or "")

    # Tree filters with observation="screenshot" fail protocol validation.
    bad_mode_resp = await dispatch(
        _command(
            "get_app_state",
            request_id="f7",
            sequence=7,
            parameters={"app": APP_ID, "observation": "screenshot", "interactive_only": True},
        ),
    )
    assert not bad_mode_resp.ok
    assert "tree observation" in (bad_mode_resp.error or "")


@pytest.mark.asyncio
async def test_bridge_diffs_repeated_reads_and_after_action_tree_while_retaining_full_state(
    transport: AsyncMock,
) -> None:
    """Repeated reads and follow-up tree observations return deltas while full_state=True returns full trees."""
    win = AccessibilityElement(0, 0, None, "AXWindow", None, "Editor", None, True, False, WINDOW, ())
    save = AccessibilityElement(
        1,
        1,
        0,
        "AXButton",
        None,
        "Save",
        None,
        True,
        False,
        DesktopRect(10, 10, 60, 24),
        ("AXPress",),
    )
    field_v1 = AccessibilityElement(
        2,
        1,
        0,
        "AXTextField",
        None,
        "Title",
        "draft",
        True,
        True,
        DesktopRect(10, 50, 200, 24),
        (),
    )
    old_btn = AccessibilityElement(
        3,
        1,
        0,
        "AXButton",
        None,
        "Discard",
        None,
        True,
        False,
        DesktopRect(80, 10, 60, 24),
        ("AXPress",),
    )

    field_v2 = replace(field_v1, value="final")
    new_btn = AccessibilityElement(
        3,
        1,
        0,
        "AXButton",
        None,
        "Publish",
        None,
        True,
        False,
        DesktopRect(80, 10, 60, 24),
        ("AXPress",),
    )
    field_v3 = replace(field_v1, value="published")

    states = iter(
        [
            AccessibilityState("s1", APP_ID, "Editor", WINDOW, (win, save, field_v1, old_btn), False),
            AccessibilityState("s2", APP_ID, "Editor", WINDOW, (win, save, field_v2, new_btn), False),
            AccessibilityState("s3", APP_ID, "Editor", WINDOW, (win, save, field_v3, new_btn), False),
            AccessibilityState("s4", APP_ID, "Editor", WINDOW, (win, save, field_v3, new_btn), False),
        ],
    )

    class _SequenceProvider(FakeProvider):
        def get_app_state(self, app_id: str, *, include_elements: bool = True, **_kw: object) -> AccessibilityState:
            self.calls.append(("get_app_state", app_id))
            self.include_elements_calls.append(include_elements)
            return next(states)

    provider = _SequenceProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    # 1. First read returns the full tree.
    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    first = _response(transport)
    assert first.ok
    assert "diff" not in first.result["state"]
    assert len(first.result["state"]["elements"]) == 4
    save_ref_s1 = first.result["state"]["elements"][1]["ref"]

    # 2. Second read returns only the delta (Title changed, Publish added, Discard removed).
    await _send(bridge, "get_app_state", 2, app=APP_ID, observation="tree")
    second = _response(transport)
    assert second.ok
    second_state = second.result["state"]
    assert second_state["state_id"] == "s2"
    assert second_state["diff"] == {
        "base_state_id": "s1",
        "added": 1,
        "changed": 1,
        "removed": 1,
        "unchanged": 2,
    }
    assert second_state["removed"] == [
        {
            "role": "AXButton",
            "name": "Discard",
            "path": [["AXWindow", "Editor"], ["AXButton", "Discard"]],
        },
    ]
    assert [el["name"] for el in second_state["elements"]] == ["Title", "Publish"]
    assert all(
        "index" not in el and "parent_index" not in el and el["path"] == [["AXWindow", "Editor"]]
        for el in second_state["elements"]
    )
    # Remembered state s2 must retain the full element list, not the diff-trimmed list.
    assert len(bridge._observations._states["s2"].state.elements) == 4

    # 3a. Bare element_index against delta observation s2 is rejected; base s1 + base index still resolves.
    await _send(bridge, "click_element", 3, app=APP_ID, state_id="s2", element_index=1, observation="tree")
    err = _response(transport).error or ""
    assert (not _response(transport).ok, "element_ref" in err, "full_state=True" in err) == (True, True, True)

    await _send(bridge, "click_element", 4, app=APP_ID, state_id="s1", element_index=1, observation="none")
    assert (_response(transport).ok, ("click_element", (APP_ID, "s1", 1)) in provider.calls) == (True, True)

    # 3b. Unchanged ref from full-rendered base s1 resolves; follow-up s3 diffs against s1.
    await _send(bridge, "click_element", 5, app=APP_ID, state_id="s1", element_ref=save_ref_s1, observation="tree")
    acted_state = _response(transport).result["state"]
    assert (_response(transport).ok, acted_state["state_id"]) == (True, "s3")
    assert acted_state["diff"] == {"base_state_id": "s1", "added": 1, "changed": 1, "removed": 1, "unchanged": 2}
    assert [el["name"] for el in acted_state["elements"]] == ["Title", "Publish"]

    # 4. full_state=True returns the full tree; invalid full_state fails closed before provider access.
    await _send(bridge, "get_app_state", 6, app=APP_ID, observation="tree", full_state=True)
    full_state = _response(transport).result["state"]
    assert (_response(transport).ok, full_state["state_id"], "diff" not in full_state, len(full_state["elements"])) == (
        True,
        "s4",
        True,
        4,
    )
    calls_before = len(provider.calls)
    await _send(bridge, "get_app_state", 7, app=APP_ID, observation="tree", full_state="yes")
    assert not _response(transport).ok
    await _send(bridge, "screenshot", 8, app=APP_ID, observation="screenshot", full_state=True)
    assert (not _response(transport).ok, len(provider.calls) == calls_before) == (True, True)
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_diff_isolates_callers_and_falls_back_when_over_budget(transport: AsyncMock) -> None:
    """Different callers never diff against each other, and an over-budget diff falls back to full/drop fitting."""
    policy = replace(
        _policy(allow_control=False),
        allowed_requester_ids=frozenset({ALICE, BOB}),
    )
    provider = FakeProvider()
    bridge = DesktopBridge(client=object(), provider=provider, policy=policy, clock=lambda: NOW_SECONDS)

    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    assert "diff" not in _response(transport).result["state"]

    bob_cmd = _command(
        "get_app_state",
        request_id="bob-1",
        sequence=2,
        requester_id=BOB,
        parameters={"app": APP_ID, "observation": "tree"},
    )
    await bridge.on_to_device_event(_event(bob_cmd))
    await _execute(bridge)
    await bridge._deliver_pending()
    bob_resp = _response(transport)
    assert bob_resp.ok
    assert "diff" not in bob_resp.result["state"]
    assert len(bob_resp.result["state"]["elements"]) == 1

    # When a diff itself exceeds the inline wire budget, _fit_observed_state falls back to dropping trailing elements.
    prev_huge = AccessibilityState(
        "prev-small",
        APP_ID,
        "Editor",
        WINDOW,
        (AccessibilityElement(0, 0, None, "AXWindow", None, "Editor", None, True, False, WINDOW, ()),),
        False,
    )
    huge_elements = tuple(
        AccessibilityElement(
            index=i,
            depth=1 if i > 0 else 0,
            parent_index=0 if i > 0 else None,
            role="AXWindow" if i == 0 else "AXButton",
            subrole=None,
            name="Editor" if i == 0 else f"Button-{i}-" + ("x" * 180),
            value=None,
            enabled=True,
            settable=False,
            bounds=DesktopRect(0, i, 100, 20),
            actions=("AXPress",) if i > 0 else (),
        )
        for i in range(400)
    )
    curr_huge = AccessibilityState("curr-huge", APP_ID, "Editor", WINDOW, huge_elements, False)
    fitted = DesktopBridge._fit_observed_state(
        _command("get_app_state", parameters={"app": APP_ID, "observation": "tree"}),
        {"action": "get_app_state", "observation": {"mode": "tree"}},
        observed_state=curr_huge,
        mode="tree",
        screenshot=None,
        previous=prev_huge,
    )
    assert fitted is not None
    fitted_state, candidate, rendered_full = fitted
    assert rendered_full is True
    assert fitted_state.truncated is True
    assert "diff" not in candidate["state"]
    assert len(fitted_state.elements) < len(huge_elements)
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_diff_base_invalidates_on_launch_expiry_and_stale_error(transport: AsyncMock) -> None:
    """launch_app, base expiry, and provider stale errors all force a fresh full render on the next read."""
    from mindroom.desktop.accessibility import STATE_TTL_SECONDS  # noqa: PLC0415

    now = NOW_SECONDS
    provider = FakeProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=replace(_policy(allow_control=True), control_lease_expires_at_ms=round((NOW_SECONDS + 300) * 1000)),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now,
    )

    # 1. First read is full; second read diffs against state-1.
    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    assert "diff" not in _response(transport).result["state"]
    await _send(bridge, "get_app_state", 2, app=APP_ID, observation="tree")
    assert _response(transport).result["state"]["diff"]["base_state_id"] == "state-1"

    # 2. launch_app invalidates prior diff bases -> next read is a fresh full render.
    await _send(bridge, "launch_app", 3, app=APP_ID, observation="none")
    assert _response(transport).ok
    await _send(bridge, "get_app_state", 4, app=APP_ID, observation="tree")
    after_launch = _response(transport).result["state"]
    assert "diff" not in after_launch
    full_after_launch_id = after_launch["state_id"]

    # 3. A diff is emitted before TTL expiry, then after base expiry re-reading recovers a full render.
    now += STATE_TTL_SECONDS - 10.0
    await _send(bridge, "get_app_state", 5, app=APP_ID, observation="tree")
    assert _response(transport).result["state"]["diff"]["base_state_id"] == full_after_launch_id

    now += 15.0
    await _send(bridge, "get_app_state", 6, app=APP_ID, observation="tree")
    recovered = _response(transport).result["state"]
    assert "diff" not in recovered
    recovered_id = recovered["state_id"]

    # 4. Provider stale-state error mentions full_state=True and invalidates diff bases for the app.
    provider.stale_state = True
    await _send(
        bridge,
        "click",
        7,
        app=APP_ID,
        state_id=recovered_id,
        x=10,
        y=10,
        observation="tree",
    )
    stale_resp = _response(transport)
    assert not stale_resp.ok
    assert "full_state=True" in (stale_resp.error or "")

    provider.stale_state = False
    await _send(bridge, "get_app_state", 8, app=APP_ID, observation="tree")
    assert "diff" not in _response(transport).result["state"]
    bridge.close()


def test_bridge_fit_prefers_full_render_when_delta_covers_every_element() -> None:
    """When inserting a top unnamed row marks every element changed/added, fall back to a full render."""
    prev_rows = tuple(
        AccessibilityElement(
            i,
            0,
            None,
            "AXRow",
            None,
            None,
            f"row-{i}",
            True,
            False,
            DesktopRect(0, i * 20, 100, 20),
            (),
        )
        for i in range(4)
    )
    curr_rows = (
        AccessibilityElement(0, 0, None, "AXRow", None, None, "new-top", True, False, DesktopRect(0, 0, 100, 20), ()),
        *(
            AccessibilityElement(
                i + 1,
                0,
                None,
                "AXRow",
                None,
                None,
                f"row-{i}",
                True,
                False,
                DesktopRect(0, (i + 1) * 20, 100, 20),
                (),
            )
            for i in range(4)
        ),
    )
    prev_state = AccessibilityState("s-prev", APP_ID, "Editor", WINDOW, prev_rows, False)
    curr_state = AccessibilityState("s-curr", APP_ID, "Editor", WINDOW, curr_rows, False)

    fitted = DesktopBridge._fit_observed_state(
        _command("get_app_state", parameters={"app": APP_ID, "observation": "tree"}),
        {"action": "get_app_state", "observation": {"mode": "tree"}},
        observed_state=curr_state,
        mode="tree",
        screenshot=None,
        previous=prev_state,
    )
    assert fitted is not None
    fitted_state, candidate, rendered_full = fitted
    assert fitted_state == curr_state
    assert rendered_full is True
    assert "diff" not in candidate["state"]
    assert len(candidate["state"]["elements"]) == 5


@pytest.mark.asyncio
async def test_bridge_window_geometry_change_forces_full_render_with_actionable_refs(
    transport: AsyncMock,
) -> None:
    """Moving or resizing a window forces a full render so fresh refs stay actionable."""
    moved_window = DesktopRect(200, 120, 900, 700)
    win_a = AccessibilityElement(0, 0, None, "AXWindow", None, "Editor", None, True, False, WINDOW, ())
    save_a = AccessibilityElement(
        1,
        1,
        0,
        "AXButton",
        None,
        "Save",
        None,
        True,
        False,
        DesktopRect(120, 80, 80, 30),
        ("AXPress",),
    )
    win_b = AccessibilityElement(0, 0, None, "AXWindow", None, "Editor", None, True, False, moved_window, ())
    save_b = AccessibilityElement(
        1,
        1,
        0,
        "AXButton",
        None,
        "Save",
        None,
        True,
        False,
        DesktopRect(220, 150, 80, 30),
        ("AXPress",),
    )

    states = iter(
        [
            AccessibilityState("w1", APP_ID, "Editor", WINDOW, (win_a, save_a), False),
            AccessibilityState("w2", APP_ID, "Editor", moved_window, (win_b, save_b), False),
            AccessibilityState("w3", APP_ID, "Editor", moved_window, (win_b, save_b), False),
        ],
    )

    class _WindowMoveProvider(FakeProvider):
        def get_app_state(self, app_id: str, *, include_elements: bool = True, **_kw: object) -> AccessibilityState:
            self.calls.append(("get_app_state", app_id))
            self.include_elements_calls.append(include_elements)
            return next(states)

    provider = _WindowMoveProvider()
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
    )

    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    assert "diff" not in _response(transport).result["state"]

    # Window moved/resized -> full render with fresh refs, becoming the new diff base.
    await _send(bridge, "get_app_state", 2, app=APP_ID, observation="tree")
    moved = _response(transport).result["state"]
    assert moved["state_id"] == "w2"
    assert "diff" not in moved
    assert len(moved["elements"]) == 2
    fresh_save_ref = moved["elements"][1]["ref"]

    # Fresh ref from w2 works, and the follow-up on the same moved window diffs against w2.
    await _send(
        bridge,
        "click_element",
        3,
        app=APP_ID,
        state_id="w2",
        element_ref=fresh_save_ref,
        observation="tree",
    )
    clicked = _response(transport)
    assert clicked.ok
    assert ("click_element", (APP_ID, "w2", 1)) in provider.calls
    assert clicked.result["state"]["diff"]["base_state_id"] == "w2"
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_diff_interaction_with_filtered_reads_delta_root_ref_and_include_bounds(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filtered reads skip/preserve diff bases, delta refs work as root_ref, and include_bounds stays consistent."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["window-1"]["children"] = UserList(["status", "sidebar"])
    services.attributes["status"] = {
        "role": "AXStaticText",
        "title": "Status",
        "value": "Idle",
        "position": SimpleNamespace(x=20, y=30),
        "size": SimpleNamespace(width=100, height=20),
    }
    services.attributes["sidebar"] = {
        "role": "AXGroup",
        "title": "Sidebar",
        "position": SimpleNamespace(x=10, y=20),
        "size": SimpleNamespace(width=200, height=600),
        "children": UserList(["button"]),
    }

    class _MacInteractionProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            interactive_only: bool = False,
            query: str | None = None,
            root_state_id: str | None = None,
            root_element_index: int | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                window_id=window_id,
                interactive_only=interactive_only,
                query=query,
                root_state_id=root_state_id,
                root_element_index=root_element_index,
            )

    bridge = DesktopBridge(
        client=object(),
        provider=_MacInteractionProvider(),
        policy=_policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )

    async def read_state(seq: int, **kwargs: object) -> dict[str, object]:
        await _send(bridge, "get_app_state", seq, app=APP_ID, observation="tree", **kwargs)
        resp = _response(transport)
        assert resp.ok
        return resp.result["state"]

    # 1. Initial unfiltered read becomes the include_bounds=False diff base.
    base_state = await read_state(1)
    assert "diff" not in base_state
    base_state_id = base_state["state_id"]

    # 2. Filtered read on the unchanged tree returns matching elements (no diff) and preserves base_state_id.
    filtered_state = await read_state(2, interactive_only=True, query="save")
    assert ("diff" not in filtered_state, filtered_state["filtered"]) == (True, True)
    assert [el["name"] for el in filtered_state["elements"]] == ["Save"]

    # 3. A new container + button appears -> unfiltered read returns condensed delta relative to base_state_id.
    services.attributes["window-1"]["children"] = UserList(["status", "sidebar", "banner"])
    services.attributes["banner"] = {
        "role": "AXGroup",
        "title": "Banner",
        "position": SimpleNamespace(x=20, y=100),
        "size": SimpleNamespace(width=300, height=40),
        "children": UserList(["dismiss"]),
    }
    services.attributes["dismiss"] = {
        "role": "AXButton",
        "title": "Dismiss",
        "actions": ["AXPress"],
        "position": SimpleNamespace(x=240, y=105),
        "size": SimpleNamespace(width=60, height=24),
    }
    delta_state = await read_state(3)
    assert delta_state["diff"]["base_state_id"] == base_state_id
    by_name = {el.get("name"): el for el in delta_state["elements"]}
    assert "bounds" not in by_name["Banner"]
    assert (isinstance(by_name["Dismiss"]["bounds"], list), len(by_name["Dismiss"]["bounds"])) == (True, 4)

    # 4. A ref returned in a delta observation works as root_ref and returns an undiffed filtered subtree.
    subtree_state = await read_state(4, root_ref=by_name["Banner"]["ref"])
    assert ("diff" not in subtree_state, subtree_state["filtered"]) == (True, True)
    assert [el["name"] for el in subtree_state["elements"]] == ["Banner", "Dismiss"]

    # 5. include_bounds=True after an include_bounds=False base forces a full render with passive bounds,
    #    and a follow-up include_bounds=True read diffs against it with passive bounds included.
    bounds_base = await read_state(5, include_bounds=True)
    assert "diff" not in bounds_base
    assert isinstance(next(el for el in bounds_base["elements"] if el.get("name") == "Status")["bounds"], list)

    services.attributes["status"]["value"] = "Updated"
    bounds_delta = await read_state(6, include_bounds=True)
    assert bounds_delta["diff"]["base_state_id"] == bounds_base["state_id"]
    assert len(bounds_delta["elements"]) == 1
    assert bounds_delta["elements"][0]["name"] == "Status"
    assert isinstance(bounds_delta["elements"][0]["bounds"], list)

    # 6. full_state=True without include_bounds resets the newest base; a subsequent include_bounds=True
    #    must emit a full tree rather than diffing against the older bounds_base.
    assert "diff" not in await read_state(7, full_state=True)
    reset_bounds_full = await read_state(8, include_bounds=True)
    assert "diff" not in reset_bounds_full
    assert any(
        el.get("name") == "Status" and isinstance(el.get("bounds"), list) for el in reset_bounds_full["elements"]
    )

    bridge.close()


@pytest.mark.asyncio
async def test_bridge_diff_cache_isolates_window_pinning_active_switches_title_drift_and_filters(
    transport: AsyncMock,
) -> None:
    """Multi-window pinning, active-window switches, title drift, and filtered reads never falsely diff or clobber bases."""
    win_el = AccessibilityElement(0, 0, None, "AXWindow", None, "Doc", None, True, False, WINDOW, ())
    save_el = AccessibilityElement(
        1,
        1,
        0,
        "AXButton",
        None,
        "Save",
        None,
        True,
        False,
        DesktopRect(10, 10, 80, 30),
        ("AXPress",),
    )
    status_v1 = AccessibilityElement(
        2,
        1,
        0,
        "AXStaticText",
        None,
        "Status",
        "draft",
        True,
        False,
        DesktopRect(10, 50, 200, 24),
        (),
    )

    class _MultiWindowProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.active_window_id = 101
            self.window_titles: dict[int, str] = {101: "Doc A", 202: "Doc B"}
            self.window_status: dict[int, str] = {101: "draft", 202: "draft"}

        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            interactive_only: bool = False,
            query: str | None = None,
            root_state_id: str | None = None,
            root_element_index: int | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            del root_state_id
            self.state_count += 1
            resolved_wid = self.active_window_id if window_id is None else window_id
            status_el = replace(status_v1, value=self.window_status[resolved_wid])
            base = AccessibilityState(
                state_id=f"mw-{self.state_count}",
                app_id=app_id,
                app_name="Editor",
                window=WINDOW,
                elements=(win_el, save_el, status_el) if include_elements else (),
                truncated=False,
                window_id=resolved_wid,
                window_title=self.window_titles[resolved_wid],
            )
            return _filter_accessibility_state(
                base,
                interactive_only=interactive_only,
                query=query,
                root_index=root_element_index,
            )

    provider = _MultiWindowProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)

    async def read(seq: int, **kwargs: object) -> dict[str, object]:
        await _send(bridge, "get_app_state", seq, app=APP_ID, observation="tree", **kwargs)
        resp = _response(transport)
        assert resp.ok is True
        return resp.result["state"]

    # 1. Pinned Window 101 -> full; pinned Window 202 (identical rect & elements!) -> full, never diffed against 101.
    s_a1 = await read(1, window_id=101)
    assert "diff" not in s_a1
    assert s_a1["window_id"] == 101

    s_b1 = await read(2, window_id=202)
    assert "diff" not in s_b1
    assert s_b1["window_id"] == 202

    # 2. Filtered read of Window 101 bypasses diff and does not clobber Window 101's diff base.
    s_a_filtered = await read(3, window_id=101, interactive_only=True)
    assert s_a_filtered["filtered"] is True
    assert "diff" not in s_a_filtered
    assert [el["name"] for el in s_a_filtered["elements"]] == ["Save"]

    # 3. Unfiltered reads of Window 101 and Window 202 each diff against their own pinned base.
    provider.window_status[101] = "edited"
    s_a2 = await read(4, window_id=101)
    assert s_a2["diff"] == {"base_state_id": s_a1["state_id"], "added": 0, "changed": 1, "removed": 0, "unchanged": 2}
    assert s_a2["elements"][0]["value"] == "edited"

    provider.window_status[202] = "saved"
    s_b2 = await read(5, window_id=202)
    assert s_b2["diff"] == {"base_state_id": s_b1["state_id"], "added": 0, "changed": 1, "removed": 0, "unchanged": 2}
    assert s_b2["elements"][0]["value"] == "saved"

    # 4. Unpinned reads isolate active-window switches and title drift.
    provider.active_window_id = 101
    provider.window_status[101] = "same"
    provider.window_status[202] = "same"
    s_u1 = await read(6)
    assert "diff" not in s_u1
    assert s_u1["window_id"] == 101

    provider.active_window_id = 202
    s_u2 = await read(7)
    assert "diff" not in s_u2
    assert s_u2["window_id"] == 202

    s_u2_again = await read(8)
    assert s_u2_again["diff"] == {
        "base_state_id": s_u2["state_id"],
        "added": 0,
        "changed": 0,
        "removed": 0,
        "unchanged": 3,
    }

    provider.window_titles[202] = "Doc B - Tab 2"
    s_u3 = await read(9)
    assert "diff" not in s_u3
    assert s_u3["window_title"] == "Doc B - Tab 2"
    bridge.close()


@pytest.mark.asyncio
async def test_batch_executes_all_steps_with_single_follow_up_and_supports_observation_none(
    transport: AsyncMock,
) -> None:
    """A valid batch runs steps in order, honors waits/settle, and captures at most one follow-up observation."""
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    provider = FakeProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS, sleep=fake_sleep)
    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    state = _response(transport).result["state"]
    s1 = state["state_id"]
    ref0 = state["elements"][0]["ref"]

    calls_before = len(provider.calls)
    await _send(
        bridge,
        "batch",
        2,
        app=APP_ID,
        state_id=s1,
        steps=[
            {"action": "set_value", "element_ref": ref0, "value": "hello"},
            {"action": "wait", "ms": 200},
            {"action": "keypress", "element_ref": ref0, "keys": ["Return"]},
        ],
        settle_ms=300,
    )
    resp = _response(transport)
    assert resp.ok is True
    assert resp.result["action"] == "batch"
    assert resp.result["action_completed"] is True
    assert (resp.result["completed_steps"], resp.result["total_steps"]) == (3, 3)
    assert resp.result["observation"] == {"mode": "both"}
    assert resp.screenshot is not None
    assert resp.result["state"]["state_id"] == "state-2"
    assert sleeps == [0.2, 0.3]
    assert provider.calls[calls_before:] == [
        ("set_value", (APP_ID, s1, 0, "hello")),
        ("keypress", (APP_ID, s1, ["return"], 0)),
        ("get_app_state", APP_ID),
        ("screenshot", (APP_ID, "state-2")),
    ]

    # observation="none" skips follow-up state and screenshot on full success.
    calls_before = len(provider.calls)
    await _send(
        bridge,
        "batch",
        3,
        app=APP_ID,
        state_id=s1,
        steps=[
            {"action": "click_element", "element_ref": ref0},
            {"action": "keypress", "keys": ["tab"]},
        ],
        observation="none",
    )
    none_resp = _response(transport)
    assert (none_resp.ok, none_resp.screenshot, none_resp.result["observation"]) == (True, None, {"mode": "none"})
    assert (
        none_resp.result["action_completed"],
        none_resp.result["completed_steps"],
        none_resp.result["total_steps"],
    ) == (
        True,
        2,
        2,
    )
    assert "state" not in none_resp.result
    assert provider.calls[calls_before:] == [
        ("click_element", (APP_ID, s1, 0)),
        ("keypress", (APP_ID, s1, ["tab"])),
    ]
    bridge.close()


@pytest.mark.asyncio
async def test_batch_fails_closed_before_step_zero_on_validation_resolution_or_ttl_errors(
    transport: AsyncMock,
) -> None:
    """Invalid refs, unexpected top-level params, or excessive wait/settle durations fail before step 0 runs."""
    provider = FakeProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    state = _response(transport).result["state"]
    s1 = state["state_id"]
    ref0 = state["elements"][0]["ref"]
    calls_before = len(provider.calls)

    for seq, params, pattern in (
        (
            2,
            {
                "app": APP_ID,
                "state_id": s1,
                "steps": [
                    {"action": "click_element", "element_ref": ref0},
                    {"action": "click_element", "element_ref": "bad-ref"},
                ],
            },
            "reference",
        ),
        (
            3,
            {"app": APP_ID, "state_id": s1, "x": 10, "steps": [{"action": "click_element", "element_ref": ref0}]},
            "Unexpected desktop parameters: x",
        ),
        (
            4,
            {
                "app": APP_ID,
                "state_id": s1,
                "steps": [{"action": "wait", "ms": 2_000}, {"action": "wait", "ms": 1_100}],
            },
            "exceed 3000ms",
        ),
        (
            5,
            {
                "app": APP_ID,
                "state_id": s1,
                "steps": [
                    {"action": "drag", "start_x": 10, "start_y": 10, "end_x": 20, "end_y": 20, "duration_ms": 700},
                ],
                "settle_ms": 400,
            },
            "remaining command lifetime",
        ),
    ):
        await _send(bridge, "batch", seq, **params)
        resp = _response(transport)
        assert resp.ok is False
        assert pattern in (resp.error or "")

    # With a longer command TTL, sum(wait.ms) + settle_ms > MAX_BATCH_TOTAL_WAIT_MS still fails before step 0.
    long_cmd = replace(
        _command(
            "batch",
            request_id="batch-6",
            sequence=6,
            parameters={
                "app": APP_ID,
                "state_id": s1,
                "steps": [{"action": "wait", "ms": 2_000}],
                "settle_ms": 1_500,
            },
        ),
        expires_at_ms=20_000,
    )
    await _handle(bridge, _event(long_cmd))
    long_resp = _response(transport)
    assert long_resp.ok is False
    assert "exceed 3000ms" in (long_resp.error or "")

    assert provider.calls[calls_before:] == []
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("wait_action", "prior_click"), [("wait", False), ("wait_for", False), ("wait", True)])
async def test_escape_wakes_batch_wait_without_counting_it_as_completed(
    transport: AsyncMock,
    wait_action: str,
    prior_click: bool,
) -> None:
    """Esc wakes a pending wait, stops later input, and preserves the receipt for any earlier input."""
    sleeping = asyncio.Event()

    async def block_sleep(_seconds: float) -> None:
        sleeping.set()
        await asyncio.Event().wait()  # Only interruption can end this sleep.

    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        Mock(spec_set=DesktopProvider, wraps=provider),
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        sleep=block_sleep,
        escape_monitor_factory=_ArmedEscapeMonitor,
        display_sleep_assertion=DisplaySleepAssertion(create_assertion=lambda _: None),
    )
    try:
        await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
        state = _response(transport).result["state"]
        assert isinstance(state, dict)
        state_id = state["state_id"]
        click = {"action": "click_element", "element_ref": state["elements"][0]["ref"]}
        wait = (
            {"action": "wait", "ms": 1_500}
            if wait_action == "wait"
            else {"action": "wait_for", "text": "Never shown", "timeout_ms": 1_500}
        )
        steps = [click, wait, click] if prior_click else [wait, click]
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            group.create_task(
                _send(bridge, "batch", 2, expires_at_ms=20_000, app=APP_ID, state_id=state_id, steps=steps),
            )
            await sleeping.wait()
            await asyncio.to_thread(bridge._on_physical_escape)

        response = _response(transport)
        assert not response.ok
        assert response.result["interrupted_by_user"] is response.result["requires_requery"] is True
        assert response.result["action_outcome"] == ("partial" if prior_click else "not_sent")
        assert (response.result["completed_steps"], response.result["total_steps"]) == (int(prior_click), len(steps))
        expected_input = [("click_element", (APP_ID, state_id, 0))] if prior_click else []
        assert [call for call in provider.calls if call[0] == "click_element"] == expected_input

        await _send(bridge, "get_app_state", 3, app=APP_ID, observation="tree")
        refreshed = _response(transport).result["state"]
        assert isinstance(refreshed, dict)
        assert "diff" not in refreshed  # A delta cannot use the revoked pre-Esc input refs.
        assert refreshed["elements"]
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_escape_after_read_only_batch_steps_keeps_known_outcome(transport: AsyncMock) -> None:
    """Esc can arrive after the last step completes but before the active scope disarms."""

    def escape_on_scope_exit(_assertion_id: int) -> None:
        bridge._on_physical_escape()

    provider = FakeProvider()
    bridge = DesktopBridge(
        object(),
        Mock(spec_set=DesktopProvider, wraps=provider),
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        escape_monitor_factory=_ArmedEscapeMonitor,
        display_sleep_assertion=DisplaySleepAssertion(
            create_assertion=lambda _: 1,
            release_assertion=escape_on_scope_exit,
        ),
    )
    try:
        await _send(bridge, "batch", 1, app=APP_ID, steps=[{"action": "wait_for", "text": "Save", "timeout_ms": 100}])
        response = _response(transport)
        assert not response.ok
        assert response.result["interrupted_by_user"] is response.result["requires_requery"] is True
        assert response.result["action_outcome"] == "not_sent"
        assert (response.result["completed_steps"], response.result["total_steps"]) == (1, 1)
        assert provider.calls == [("get_app_state", APP_ID)]

        await _send(bridge, "request_status", 2, request_id=response.request_id)
        assert _response(transport).result["state"] == "completed"
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["single", "capture-failed", "single-escape", "batch", "batch-escape"])
async def test_dispatched_click_with_unverified_effect_is_not_reported_as_completed(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Unknown single clicks observe where possible, batches stop, and physical Esc wins over either receipt."""
    provider = FakeProvider()
    double_click = provider.double_click

    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        escape_monitor_factory=_ArmedEscapeMonitor,
    )
    in_batch = scenario.startswith("batch")
    escape = scenario.endswith("escape")

    def post_double_click(**parameters: object) -> None:
        double_click(**parameters)
        if escape:
            bridge._on_physical_escape()
        msg = "Background click events were posted to the app, but their effect is unverified."
        raise BackgroundClickEffectUnverifiedError(msg)

    monkeypatch.setattr(provider, "double_click", post_double_click)
    provider.screenshot_error = scenario == "capture-failed"
    try:
        await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
        state_id = _response(transport).result["state"]["state_id"]
        click = {"x": 100, "y": 200, "button": "left"}
        if in_batch:
            await _send(
                bridge,
                "batch",
                2,
                app=APP_ID,
                state_id=state_id,
                steps=[
                    {"action": "wait", "ms": 1},
                    {"action": "double_click", **click},
                    {"action": "type_text", "text": "not sent"},
                ],
            )
        else:
            await _send(bridge, "double_click", 2, app=APP_ID, state_id=state_id, **click)

        response = _response(transport)
        assert response.ok is not escape
        assert response.result["action_outcome"] == "unknown"
        assert response.result.get("action_completed") is not True
        assert ("state" in response.result) == (not escape and not in_batch)
        if escape:
            assert (response.result["interrupted_by_user"], response.result["requires_requery"]) == (True, True)
            assert response.screenshot is None
        else:
            warning = str(response.result["warning"])
            assert "effect is unverified" in warning
            assert "do not repeat" in warning.lower()
            assert "get_app_state" in warning
        assert [action for action, _ in provider.calls if action in {"double_click", "type_text"}] == ["double_click"]
        if in_batch:
            assert (response.result["completed_steps"], response.result["total_steps"]) == (1, 3)
            if not escape:
                assert response.result["failed_step"] == {"index": 1, "action": "double_click"}
        elif not escape:
            assert response.result["state"]["state_id"] != state_id
            if scenario == "capture-failed":
                assert response.result["follow_up_screenshot"] == "failed"
                assert "The desktop action completed" not in warning
            else:
                assert response.screenshot is not None
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["double_click", "batch"])
async def test_oversized_follow_up_preserves_recovery_warning(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Keep receipt guidance when window metadata alone exceeds the observation limit."""
    provider = FakeProvider()
    collect = provider.get_app_state
    windows = tuple(DesktopWindowInfo(index, "🌿" * 160, focused=False) for index in range(32))
    monkeypatch.setattr(
        provider,
        "double_click",
        Mock(side_effect=BackgroundClickEffectUnverifiedError("Do not retry.")),
    )
    monkeypatch.setattr(provider, "keypress", Mock(side_effect=AccessibilityError("Second step failed.")))
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    try:
        await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
        state_id = _response(transport).result["state"]["state_id"]
        monkeypatch.setattr(
            provider,
            "get_app_state",
            lambda app, **kw: replace(collect(app, **kw), windows=windows),
        )
        if action == "batch":
            await _send(
                bridge,
                action,
                2,
                app=APP_ID,
                state_id=state_id,
                steps=[{"action": "click", "x": 100, "y": 200}, {"action": "keypress", "keys": ["return"]}],
            )
        else:
            await _send(bridge, action, 2, app=APP_ID, state_id=state_id, x=100, y=200)

        response = _response(transport)
        assert response.ok
        assert response.result["action_outcome"] == ("partial" if action == "batch" else "unknown")
        assert "state" not in response.result
        assert response.screenshot == MEDIA
        assert "screenshot_app_id" not in response.result
        assert response.result["metrics"]["screenshot_bytes"] == MEDIA.size
        shown = {key: value for key, value in response.result.items() if key != "metrics"}
        assert response.result["metrics"]["structured_bytes"] == len(json.dumps(shown, ensure_ascii=False).encode())
        assert list(bridge._observations._states) == [state_id]
        warning = str(response.result["warning"])
        assert "inline reply size limit" in warning
        assert "get_app_state" in warning
        if action == "batch":
            assert response.result["failed_step"] == {"index": 1, "action": "keypress", "error": "Second step failed."}
            assert "1 of 2 steps" in warning
            assert "Do not repeat the completed steps automatically" in warning
            assert "inspect the fresh app state" not in warning
        else:
            assert "Do not retry." in warning
        await _send(bridge, "request_status", 3, request_id=response.request_id)
        recorded = DesktopResponse.from_content(_response(transport).result["response"])
        assert recorded == response
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("batch", "prior_step", "input_sent", "outcome"),
    [
        (False, None, False, "not_sent"),
        (False, None, True, "unknown"),
        (True, "wait", False, "not_sent"),
        (True, "click_element", False, "partial"),
        (True, "click_element", True, "unknown"),
    ],
)
async def test_interrupted_input_counts_only_confirmed_batch_steps(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    *,
    batch: bool,
    prior_step: str | None,
    input_sent: bool,
    outcome: str,
) -> None:
    """A wait counts as a completed step but not as input; unconfirmed input remains unknown."""
    provider = FakeProvider()

    def interrupted_click(**_kwargs: object) -> None:
        raise UserInterruptedError(input_sent=input_sent)

    monkeypatch.setattr(provider, "click", interrupted_click)
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    try:
        await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
        state = _response(transport).result["state"]
        assert isinstance(state, dict)
        state_id = state["state_id"]
        x, y = 10, 20
        if batch:
            prior = {"ms": 1} if prior_step == "wait" else {"element_index": 0}
            await _send(
                bridge,
                "batch",
                2,
                app=APP_ID,
                state_id=state_id,
                steps=[{"action": prior_step, **prior}, {"action": "click", "x": x, "y": y, "button": "left"}],
                observation="none",
            )
        else:
            await _send(bridge, "click", 2, app=APP_ID, state_id=state_id, observation="none", x=x, y=y, button="left")
        response = _response(transport)
        assert not response.ok
        assert response.result["action_outcome"] == outcome
        assert response.result["interrupted_by_user"] is True
        assert "action_completed" not in response.result
        assert response.result.get("completed_steps") == (1 if batch else None)
        assert response.result.get("total_steps") == (2 if batch else None)
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_batch_reports_step_zero_error_partial_with_fresh_state_and_unknown_outcomes(
    transport: AsyncMock,
) -> None:
    """Batch reports exact completed_steps boundaries for step-0 safe errors, step>0 partial errors, and unknown outcomes."""

    class _FaultyProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.fail_on: dict[str, Exception] = {}

        def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
            if "click_element" in self.fail_on:
                raise self.fail_on["click_element"]
            super().click_element(destination=destination, element_index=element_index)

        def click(self, *, destination: InputDestination, **kwargs: object) -> None:
            if "click" in self.fail_on:
                raise self.fail_on["click"]
            super().click(destination=destination, **kwargs)  # type: ignore[arg-type]

        def keypress(self, *, destination: InputDestination, **kwargs: object) -> None:
            if "keypress" in self.fail_on:
                raise self.fail_on["keypress"]
            super().keypress(destination=destination, **kwargs)  # type: ignore[arg-type]

    provider = _FaultyProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)
    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    state = _response(transport).result["state"]
    s1 = state["state_id"]
    ref0 = state["elements"][0]["ref"]

    # 1. Step 0 safe error -> standard ok=False error response.
    provider.fail_on = {"click_element": AccessibilityError("Element disabled.")}
    await _send(
        bridge,
        "batch",
        2,
        app=APP_ID,
        state_id=s1,
        steps=[{"action": "click_element", "element_ref": ref0}, {"action": "keypress", "keys": ["return"]}],
    )
    resp0 = _response(transport)
    assert resp0.ok is False
    assert "Element disabled." in (resp0.error or "")

    # 2. Step k > 0 safe error (even when observation="none"!) -> ok=True, action_outcome="partial" + fresh state & screenshot.
    provider.fail_on = {"click": AccessibilityError("Accessibility state changed.")}
    await _send(
        bridge,
        "batch",
        3,
        app=APP_ID,
        state_id=s1,
        observation="none",
        steps=[
            {"action": "click_element", "element_ref": ref0},
            {"action": "click", "x": 100, "y": 200},
            {"action": "keypress", "keys": ["return"]},
        ],
    )
    partial_resp = _response(transport)
    assert partial_resp.ok is True
    assert partial_resp.result["action_completed"] is False
    assert partial_resp.result["action_outcome"] == "partial"
    assert (partial_resp.result["completed_steps"], partial_resp.result["total_steps"]) == (1, 3)
    assert partial_resp.result["failed_step"] == {
        "index": 1,
        "action": "click",
        "error": "Accessibility state changed.",
    }
    assert "1 of 3 steps" in str(partial_resp.result["warning"])
    assert partial_resp.screenshot is not None
    assert "state" in partial_resp.result

    # 3. Step k > 0 indeterminate error (AccessibilityActionOutcomeUnknownError) -> action_outcome="unknown".
    provider.fail_on = {"keypress": AccessibilityActionOutcomeUnknownError("Focus changed mid-keypress.")}
    await _send(
        bridge,
        "batch",
        4,
        app=APP_ID,
        state_id=s1,
        steps=[
            {"action": "click_element", "element_ref": ref0},
            {"action": "keypress", "keys": ["return"]},
            {"action": "wait", "ms": 50},
        ],
    )
    unk_resp = _response(transport)
    assert unk_resp.ok is True
    assert unk_resp.result["action_outcome"] == "unknown"
    assert (unk_resp.result["completed_steps"], unk_resp.result["total_steps"]) == (1, 3)
    assert unk_resp.result["failed_step"] == {"index": 1, "action": "keypress"}
    assert "Focus changed mid-keypress." in str(unk_resp.result["warning"])
    assert unk_resp.screenshot is None

    # 4. Step k unexpected Exception -> action_outcome="unknown" without leaking exception text.
    provider.fail_on = {"click": RuntimeError("secret-internal-boom")}
    await _send(
        bridge,
        "batch",
        5,
        app=APP_ID,
        state_id=s1,
        steps=[{"action": "click_element", "element_ref": ref0}, {"action": "click", "x": 10, "y": 10}],
    )
    boom_resp = _response(transport)
    assert boom_resp.ok is True
    assert boom_resp.result["action_outcome"] == "unknown"
    assert (boom_resp.result["completed_steps"], boom_resp.result["total_steps"]) == (1, 2)
    assert boom_resp.result["failed_step"] == {"index": 1, "action": "click"}
    assert "secret-internal-boom" not in str(boom_resp.result["warning"])

    # 5. Step 0 indeterminate error -> action_outcome="unknown" with completed_steps=0.
    provider.fail_on = {"click_element": AccessibilityActionOutcomeUnknownError("AXPress error -25200.")}
    await _send(
        bridge,
        "batch",
        6,
        app=APP_ID,
        state_id=s1,
        steps=[{"action": "click_element", "element_ref": ref0}, {"action": "wait", "ms": 50}],
    )
    unk0_resp = _response(transport)
    assert unk0_resp.ok is True
    assert unk0_resp.result["action_outcome"] == "unknown"
    assert (unk0_resp.result["completed_steps"], unk0_resp.result["total_steps"]) == (0, 2)
    assert unk0_resp.result["failed_step"] == {"index": 0, "action": "click_element"}
    bridge.close()


@pytest.mark.asyncio
async def test_batch_rechecks_control_policy_app_scope_and_deadline_before_every_step(
    transport: AsyncMock,
) -> None:
    """Mid-batch revocation, scope loss, or deadline expiry stops safely before dispatching the next step."""
    now = [NOW_SECONDS]
    on_sleep = []

    async def fake_sleep(_seconds: float) -> None:
        if on_sleep:
            on_sleep.pop(0)()

    provider = FakeProvider(running_apps=[DesktopApp(OTHER_APP_ID, "Terminal", True)])
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: now[0],
        sleep=fake_sleep,
    )
    bridge.grant_local_control(computer=True)
    await _send(bridge, "get_app_state", 1, app=OTHER_APP_ID, observation="tree")
    state = _response(transport).result["state"]
    s1 = state["state_id"]
    ref0 = state["elements"][0]["ref"]

    # 1. Revoking control during a leading wait (zero side effects) returns standard ok=False.
    calls_before = len(provider.calls)
    on_sleep.append(bridge.revoke_local_control)
    await _send(
        bridge,
        "batch",
        2,
        app=OTHER_APP_ID,
        state_id=s1,
        steps=[{"action": "wait", "ms": 50}, {"action": "click_element", "element_ref": ref0}],
    )
    wait_only_resp = _response(transport)
    assert wait_only_resp.ok is False
    assert provider.calls[calls_before:] == []

    # 2. Revoking control after a real mutation halts before step 2, returns partial, and refuses follow-up observation.
    bridge.grant_local_control(computer=True)
    calls_before = len(provider.calls)
    on_sleep.append(bridge.revoke_local_control)
    await _send(
        bridge,
        "batch",
        3,
        app=OTHER_APP_ID,
        state_id=s1,
        steps=[
            {"action": "click_element", "element_ref": ref0},
            {"action": "wait", "ms": 50},
            {"action": "click_element", "element_ref": ref0},
        ],
    )
    rev_resp = _response(transport)
    assert (rev_resp.ok, rev_resp.result["action_outcome"], rev_resp.result["completed_steps"]) == (True, "partial", 2)
    assert rev_resp.result["failed_step"]["index"] == 2
    assert rev_resp.result["failed_step"]["action"] == "click_element"
    assert rev_resp.screenshot is None
    assert provider.calls[calls_before:] == [("click_element", (OTHER_APP_ID, s1, 0))]

    # 3. Expiring command deadline after a real mutation halts before step 2 with partial outcome and expired follow-up.
    bridge.grant_local_control(computer=True)
    calls_before = len(provider.calls)
    on_sleep.append(lambda: now.__setitem__(0, NOW_SECONDS + 10.0))
    await _send(
        bridge,
        "batch",
        4,
        app=OTHER_APP_ID,
        state_id=s1,
        steps=[
            {"action": "click_element", "element_ref": ref0},
            {"action": "wait", "ms": 50},
            {"action": "click_element", "element_ref": ref0},
        ],
    )
    exp_resp = _response(transport)
    assert (exp_resp.ok, exp_resp.result["action_outcome"], exp_resp.result["completed_steps"]) == (True, "partial", 2)
    assert "expired" in str(exp_resp.result["failed_step"]["error"]).lower()
    assert exp_resp.result["follow_up_state"] == "expired"
    assert provider.calls[calls_before:] == [("click_element", (OTHER_APP_ID, s1, 0))]
    bridge.close()


@pytest.mark.asyncio
async def test_batch_with_mac_backend_chains_text_edits_and_keypress_and_blocks_post_mutation_click(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-ref edits and keys use the exact AXTextArea; coordinate clicks still need fresh state."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(role="AXTextArea", settable=True, value="")
    settable = services.AXUIElementIsAttributeSettable
    monkeypatch.setattr(
        services,
        "AXUIElementIsAttributeSettable",
        lambda ref, attr, unused: (0, True) if attr == "AXSelectedTextRange" else settable(ref, attr, unused),
    )
    monkeypatch.setattr(services, "AXValueCreate", lambda _kind, span: span, raising=False)
    monkeypatch.setattr(services, "CFRange", lambda start, length: (start, length), raising=False)

    class _MacBackedProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            self.calls.append(("get_app_state", app_id))
            return backend.get_app_state(app_id, include_elements=include_elements, window_id=window_id)

        def set_value(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            value: str,
            allow_value_change: bool = False,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            backend.set_value(
                destination.app_id,
                destination.state_id,
                element_index,
                value,
                allow_value_change=allow_value_change,
                is_interrupted=is_interrupted,
            )
            super().set_value(
                destination=destination,
                element_index=element_index,
                value=value,
                allow_value_change=allow_value_change,
            )

        def select_text(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            text: str | None = None,
            start: int | None = None,
            end: int | None = None,
            allow_value_change: bool = False,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            backend.select_text(
                destination.app_id,
                destination.state_id,
                element_index,
                text=text,
                start=start,
                end=end,
                allow_value_change=allow_value_change,
                is_interrupted=is_interrupted,
            )

        def type_text(self, *, destination: InputDestination, **kwargs: object) -> None:
            target = backend.prepare_typing(
                destination.app_id,
                destination.state_id,
                kwargs["element_index"],
                allow_value_change=kwargs["allow_value_change"],
            )
            target()
            services.attributes["button"]["value"] = kwargs["text"]

        def keypress(
            self,
            *,
            destination: InputDestination,
            keys: list[str],
            element_index: int | None = None,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            target = (
                backend.prepare_element_keypress(destination.app_id, destination.state_id, element_index)
                if element_index is not None
                else backend.prepare_keyboard(destination)
            )
            target()
            super().keypress(
                destination=destination,
                keys=keys,
                element_index=element_index,
                is_interrupted=is_interrupted,
            )

        def click(
            self,
            *,
            destination: InputDestination,
            x: int,
            y: int,
            button: str,
            **_extra: object,
        ) -> None:
            backend.prepare_fallback(destination)
            super().click(
                destination=destination,
                x=x,
                y=y,
                button=button,
            )

    provider = _MacBackedProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )

    # 1. Repeated writes, selection and typing all reuse the original ref.
    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    state1 = _response(transport).result["state"]
    field_ref1 = next(el["ref"] for el in state1["elements"] if el["role"] == "AXTextArea")
    await _send(
        bridge,
        "batch",
        2,
        app=APP_ID,
        state_id=state1["state_id"],
        observation="tree",
        steps=[
            {"action": "set_value", "element_ref": field_ref1, "value": "intermediate"},
            {"action": "set_value", "element_ref": field_ref1, "value": "first query"},
            {"action": "select_text", "element_ref": field_ref1, "text": "query"},
            {"action": "type_text", "element_ref": field_ref1, "text": "typed text"},
            {"action": "select_text", "element_ref": field_ref1, "text": "text"},
            {"action": "keypress", "element_ref": field_ref1, "keys": ["return"]},
        ],
    )
    resp1 = _response(transport)
    assert (resp1.ok, resp1.result["action_completed"], resp1.result["completed_steps"]) == (True, True, 6)
    assert services.attributes["button"]["AXSelectedTextRange"] == (6, 4)
    assert services.focused_element == "button"

    # 2. set_value -> untargeted keypress succeeds via prior_mutated window binding.
    state2 = resp1.result["state"]
    field_ref2 = next(el["ref"] for el in state2["elements"] if el["role"] == "AXTextArea")
    await _send(
        bridge,
        "batch",
        3,
        app=APP_ID,
        state_id=state2["state_id"],
        observation="tree",
        steps=[
            {"action": "set_value", "element_ref": field_ref2, "value": "second query"},
            {"action": "keypress", "keys": ["return"]},
        ],
    )
    resp2 = _response(transport)
    assert (resp2.ok, resp2.result["action_completed"], resp2.result["completed_steps"]) == (True, True, 2)

    # 3. set_value -> coordinate click fails safely at step 1 because coordinate steps never relax _fresh_state.
    state3 = resp2.result["state"]
    field_ref3 = next(el["ref"] for el in state3["elements"] if el["role"] == "AXTextArea")
    await _send(
        bridge,
        "batch",
        4,
        app=APP_ID,
        state_id=state3["state_id"],
        observation="tree",
        steps=[
            {"action": "set_value", "element_ref": field_ref3, "value": "third query"},
            {"action": "click", "x": 100, "y": 100},
        ],
    )
    resp3 = _response(transport)
    assert (resp3.ok, resp3.result["action_completed"], resp3.result["action_outcome"]) == (True, False, "partial")
    assert (resp3.result["completed_steps"], resp3.result["total_steps"]) == (1, 2)
    assert resp3.result["failed_step"]["index"] == 1
    assert "Accessibility state changed" in str(resp3.result["failed_step"]["error"])
    assert resp3.result["state"]["state_id"] != state3["state_id"]
    bridge.close()


class _DiffWindowBatchProvider(FakeProvider):
    """Multi-window FakeProvider for batch AX diffing and failure-invalidation tests."""

    def __init__(self) -> None:
        super().__init__()
        self.window_values: dict[int, str] = {101: "main-0", 202: "prefs-0"}
        self.window_titles: dict[int, str] = {101: "Main", 202: "Preferences"}
        self.window_sheets: dict[int, bool] = {101: False, 202: False}
        self.fail_on_call: dict[tuple[str, int], Exception] = {}
        self.call_counts: dict[str, int] = {}

    def _next_call(self, action: str) -> int:
        count = self.call_counts.get(action, 0) + 1
        self.call_counts[action] = count
        return count

    def get_app_state(
        self,
        app_id: str,
        *,
        include_elements: bool = True,
        window_id: int | None = None,
        **_kw: object,
    ) -> AccessibilityState:
        self.calls.append(("get_app_state", (app_id, window_id)))
        self.state_count += 1
        active_wid = 101 if window_id is None else window_id
        elements = (
            (
                AccessibilityElement(
                    0,
                    0,
                    None,
                    "AXWindow",
                    None,
                    self.window_titles[active_wid],
                    None,
                    True,
                    False,
                    DesktopRect(0, 0, 800, 600),
                    (),
                ),
                AccessibilityElement(
                    1,
                    1,
                    0,
                    "AXSearchField",
                    None,
                    "Query",
                    self.window_values[active_wid],
                    True,
                    True,
                    DesktopRect(10, 10, 200, 28),
                    ("AXPress",),
                ),
                AccessibilityElement(
                    2,
                    1,
                    0,
                    "AXButton",
                    None,
                    "Apply",
                    None,
                    True,
                    False,
                    DesktopRect(220, 10, 80, 28),
                    ("AXPress",),
                ),
            )
            if include_elements
            else ()
        )
        return AccessibilityState(
            state_id=f"state-{self.state_count}",
            app_id=app_id,
            app_name="Editor",
            window=DesktopRect(0, 0, 800, 600),
            elements=elements,
            truncated=False,
            window_id=active_wid,
            window_title=self.window_titles[active_wid],
            has_attached_sheet=self.window_sheets[active_wid],
        )

    def set_value(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        value: str,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        if ("set_value", self._next_call("set_value")) in self.fail_on_call:
            raise self.fail_on_call[("set_value", self.call_counts["set_value"])]
        self.window_values[202] = value
        super().set_value(
            destination=destination,
            element_index=element_index,
            value=value,
            allow_value_change=allow_value_change,
            is_interrupted=is_interrupted,
        )

    def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
        if ("click_element", self._next_call("click_element")) in self.fail_on_call:
            raise self.fail_on_call[("click_element", self.call_counts["click_element"])]
        super().click_element(destination=destination, element_index=element_index)

    def keypress(
        self,
        *,
        destination: InputDestination,
        keys: list[str],
        element_index: int | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        if ("keypress", self._next_call("keypress")) in self.fail_on_call:
            raise self.fail_on_call[("keypress", self.call_counts["keypress"])]
        super().keypress(
            destination=destination,
            keys=keys,
            element_index=element_index,
            is_interrupted=is_interrupted,
        )


def _mac_multi_window_batch_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    DesktopBridge,
    FakeProvider,
    object,
    list[Callable[[], None]],
    list[int],
    list[str],
]:
    backend, services, _ = _fake_mac_backend()
    window_ids = {"window-1": 101, "window-2": 202, "modal-sheet": 303}
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda ref: window_ids.get(ref))

    services.attributes["window-1"]["title"] = "Dashboard - Browser"
    services.attributes["window-1"]["children"] = UserList(["search-box", "row-item", "trigger-btn"])
    services.attributes["search-box"] = {
        "role": "AXSearchField",
        "title": "Search",
        "value": "",
        "enabled": True,
        "settable": True,
        "position": SimpleNamespace(x=20, y=20),
        "size": SimpleNamespace(width=200, height=28),
    }
    services.attributes["row-item"] = {
        "role": "AXRow",
        "title": "Project Alpha",
        "enabled": True,
        "position": SimpleNamespace(x=20, y=80),
        "size": SimpleNamespace(width=220, height=32),
    }
    services.attributes["trigger-btn"] = {
        "role": "AXButton",
        "title": "Trigger",
        "enabled": True,
        "position": SimpleNamespace(x=250, y=20),
        "size": SimpleNamespace(width=90, height=28),
    }
    services.actions["trigger-btn"] = UserList(["AXPress"])
    services.attributes["window-2"] = {
        "role": "AXWindow",
        "title": "Preferences",
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=500, height=400),
        "children": UserList(["pref-input", "close-prefs"]),
    }
    services.attributes["pref-input"] = {
        "role": "AXTextField",
        "title": "Host",
        "value": "old",
        "enabled": True,
        "settable": True,
        "position": SimpleNamespace(x=120, y=130),
        "size": SimpleNamespace(width=200, height=28),
    }
    services.attributes["close-prefs"] = {
        "role": "AXButton",
        "title": "Close Prefs",
        "enabled": True,
        "position": SimpleNamespace(x=120, y=180),
        "size": SimpleNamespace(width=100, height=28),
    }
    services.actions["close-prefs"] = UserList(["AXPress"])
    services.attributes["modal-sheet"] = {
        "role": "AXSheet",
        "title": "Confirm",
        "position": SimpleNamespace(x=40, y=40),
        "size": SimpleNamespace(width=320, height=200),
    }
    services.windows = ["window-1", "window-2"]

    on_press_effect: list[Callable[[], None]] = []
    screenshot_fail_count = [0]
    screenshot_attempts: list[str] = []

    class _MacBatchProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            **_kw: object,
        ) -> AccessibilityState:
            self.calls.append(("get_app_state", (app_id, window_id)))
            return backend.get_app_state(app_id, include_elements=include_elements, window_id=window_id)

        def screenshot(self, *, app_id: str, state_id: str) -> ScreenCapture:
            screenshot_attempts.append(state_id)
            if screenshot_fail_count[0] > 0:
                screenshot_fail_count[0] -= 1
                msg = "Accessibility target window geometry changed; request get_app_state again before capture."
                raise AccessibilityWindowChangedError(msg)
            return super().screenshot(app_id=app_id, state_id=state_id)

        def set_value(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            value: str,
            allow_value_change: bool = False,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            backend.set_value(
                destination.app_id,
                destination.state_id,
                element_index,
                value,
                allow_value_change=allow_value_change,
                is_interrupted=is_interrupted,
            )
            super().set_value(
                destination=destination,
                element_index=element_index,
                value=value,
                allow_value_change=allow_value_change,
            )

        def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
            fallback = backend.click_element(destination.app_id, destination.state_id, element_index)
            if fallback is None and on_press_effect:
                on_press_effect.pop(0)()
            super().click_element(destination=destination, element_index=element_index)

        def keypress(
            self,
            *,
            destination: InputDestination,
            keys: list[str],
            element_index: int | None = None,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            target = (
                backend.prepare_element_keypress(destination.app_id, destination.state_id, element_index)
                if element_index is not None
                else backend.prepare_keyboard(destination)
            )
            target()
            super().keypress(
                destination=destination,
                keys=keys,
                element_index=element_index,
                is_interrupted=is_interrupted,
            )

    provider = _MacBatchProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=virtual_ax_clock(monkeypatch),
    )
    return bridge, provider, services, on_press_effect, screenshot_fail_count, screenshot_attempts


@pytest.mark.asyncio
async def test_batch_follow_up_diffing_window_isolation_and_transitions(transport: AsyncMock) -> None:
    """Batch follow-up diffing isolates by window/pinning and renders full on sheet or title transitions."""
    provider = _DiffWindowBatchProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)

    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    assert "diff" not in _response(transport).result["state"]

    await _send(bridge, "get_app_state", 2, app=APP_ID, window_id=202, observation="tree")
    state_prefs = _response(transport).result["state"]
    assert "diff" not in state_prefs
    query_ref_prefs = next(el["ref"] for el in state_prefs["elements"] if el["role"] == "AXSearchField")
    apply_ref_prefs = next(el["ref"] for el in state_prefs["elements"] if el["name"] == "Apply")

    # 1. Batch on pinned window 202 returns a delta isolated to window 202's baseline.
    await _send(
        bridge,
        "batch",
        3,
        app=APP_ID,
        state_id=state_prefs["state_id"],
        observation="tree",
        steps=[
            {"action": "set_value", "element_ref": query_ref_prefs, "value": "prefs-1"},
            {"action": "keypress", "element_ref": query_ref_prefs, "keys": ["return"]},
        ],
    )
    delta_resp = _response(transport)
    assert (delta_resp.ok, delta_resp.result["state"]["window_id"]) == (True, 202)
    assert delta_resp.result["state"]["diff"] == {
        "base_state_id": state_prefs["state_id"],
        "added": 0,
        "changed": 1,
        "removed": 0,
        "unchanged": 2,
    }
    assert provider.calls[-1] == ("get_app_state", (APP_ID, 202))

    # 2. Attached sheet transition forces a full follow-up render.
    provider.window_sheets[202] = True
    delta_query_ref = delta_resp.result["state"]["elements"][0]["ref"]
    await _send(
        bridge,
        "batch",
        4,
        app=APP_ID,
        state_id=delta_resp.result["state"]["state_id"],
        observation="tree",
        steps=[
            {"action": "set_value", "element_ref": delta_query_ref, "value": "prefs-2"},
            {"action": "click_element", "state_id": state_prefs["state_id"], "element_ref": apply_ref_prefs},
        ],
    )
    sheet_state = _response(transport).result["state"]
    assert ("diff" not in sheet_state, len(sheet_state["elements"])) == (True, 3)

    # 3. Window title transition also forces a full follow-up render.
    provider.window_titles[202] = "Preferences — Network"
    title_query_ref = next(el["ref"] for el in sheet_state["elements"] if el["role"] == "AXSearchField")
    await _send(
        bridge,
        "batch",
        5,
        app=APP_ID,
        state_id=sheet_state["state_id"],
        observation="tree",
        steps=[{"action": "set_value", "element_ref": title_query_ref, "value": "prefs-3"}],
    )
    title_state = _response(transport).result["state"]
    assert (title_state["window_title"], "diff" not in title_state, len(title_state["elements"])) == (
        "Preferences — Network",
        True,
        3,
    )
    bridge.close()


@pytest.mark.asyncio
async def test_batch_failures_invalidate_diff_bases_and_render_full_recovery_state(
    transport: AsyncMock,
) -> None:
    """Partial, step-0, and unknown batch failures invalidate diff bases and never emit recovery deltas."""
    provider = _DiffWindowBatchProvider()
    bridge = DesktopBridge(object(), provider, _policy(allow_control=True), clock=lambda: NOW_SECONDS)

    await _send(bridge, "get_app_state", 1, app=APP_ID, window_id=202, observation="tree")
    base_state = _response(transport).result["state"]
    query_ref = next(el["ref"] for el in base_state["elements"] if el["role"] == "AXSearchField")
    apply_ref = next(el["ref"] for el in base_state["elements"] if el["name"] == "Apply")

    # 1. Partial failure invalidates prior diff bases and renders a FULL fresh recovery state.
    provider.fail_on_call[("click_element", 1)] = AccessibilityError("Apply disappeared")
    await _send(
        bridge,
        "batch",
        2,
        app=APP_ID,
        state_id=base_state["state_id"],
        observation="tree",
        steps=[
            {"action": "set_value", "element_ref": query_ref, "value": "prefs-1"},
            {"action": "click_element", "element_ref": apply_ref},
        ],
    )
    partial_resp = _response(transport)
    assert (partial_resp.ok, partial_resp.result["action_outcome"], partial_resp.result["completed_steps"]) == (
        True,
        "partial",
        1,
    )
    assert ("diff" not in partial_resp.result["state"], len(partial_resp.result["state"]["elements"])) == (True, 3)

    # 2. Step-0 AccessibilityError with per-step state_id (no top-level state_id) invalidates diff bases.
    fresh_state = partial_resp.result["state"]
    fresh_apply_ref = next(el["ref"] for el in fresh_state["elements"] if el["name"] == "Apply")
    provider.fail_on_call[("click_element", 2)] = AccessibilityError("Target became stale")
    await _send(
        bridge,
        "batch",
        3,
        app=APP_ID,
        observation="tree",
        steps=[{"action": "click_element", "state_id": fresh_state["state_id"], "element_ref": fresh_apply_ref}],
    )
    assert _response(transport).ok is False
    await _send(bridge, "get_app_state", 4, app=APP_ID, window_id=202, observation="tree")
    after_step0 = _response(transport).result["state"]
    assert "diff" not in after_step0

    # 3. Unknown outcome inside a batch also invalidates diff bases for the next read.
    unknown_query_ref = next(el["ref"] for el in after_step0["elements"] if el["role"] == "AXSearchField")
    provider.fail_on_call[("keypress", 1)] = AccessibilityActionOutcomeUnknownError("focus moved")
    await _send(
        bridge,
        "batch",
        5,
        app=APP_ID,
        state_id=after_step0["state_id"],
        observation="tree",
        steps=[
            {"action": "set_value", "element_ref": unknown_query_ref, "value": "prefs-2"},
            {"action": "keypress", "element_ref": unknown_query_ref, "keys": ["return"]},
        ],
    )
    unknown_resp = _response(transport)
    assert (unknown_resp.ok, unknown_resp.result["action_outcome"], unknown_resp.result["completed_steps"]) == (
        True,
        "unknown",
        1,
    )
    await _send(bridge, "get_app_state", 6, app=APP_ID, window_id=202, observation="tree")
    assert "diff" not in _response(transport).result["state"]
    bridge.close()


@pytest.mark.asyncio
async def test_batch_preserves_pinned_window_retry_and_closed_window_fallback_warning(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pinned-window batches retry transient follow-up capture races and preserve both warnings if the pinned window closes."""
    bridge, provider, services, on_press_effect, screenshot_fail_count, screenshot_attempts = (
        _mac_multi_window_batch_harness(monkeypatch)
    )

    # 1. Pinned window 202 succeeds while window-1 is focused, retrying one transient follow-up capture race without repeating steps.
    await _send(bridge, "get_app_state", 1, app=APP_ID, window_id=202)
    win2_state = _response(transport).result["state"]
    host_ref = next(el["ref"] for el in win2_state["elements"] if el["name"] == "Host")
    screenshot_fail_count[0] = 1
    screenshot_attempts.clear()
    await _send(
        bridge,
        "batch",
        2,
        app=APP_ID,
        state_id=win2_state["state_id"],
        steps=[
            {"action": "set_value", "element_ref": host_ref, "value": "new.host"},
            {"action": "keypress", "element_ref": host_ref, "keys": ["return"]},
        ],
    )
    retried_ok = _response(transport)
    assert (retried_ok.ok, retried_ok.result["action_completed"], retried_ok.result["completed_steps"]) == (
        True,
        True,
        2,
    )
    assert (retried_ok.screenshot is not None, "warning" not in retried_ok.result) == (True, True)
    assert (retried_ok.result["state"]["window_id"], "diff" not in retried_ok.result["state"]) == (202, True)
    assert (len(screenshot_attempts), [name for name, _ in provider.calls].count("set_value")) == (2, 1)

    # 2. Pinned window 202 closes in step 0 -> step 1 stops safely and follow-up falls back to window 101 preserving BOTH warnings.
    win2_fresh = retried_ok.result["state"]
    close_ref = next(el["ref"] for el in win2_fresh["elements"] if el["name"] == "Close Prefs")
    host_ref2 = next(el["ref"] for el in win2_fresh["elements"] if el["name"] == "Host")
    on_press_effect.append(lambda: setattr(services, "windows", ["window-1"]))
    await _send(
        bridge,
        "batch",
        3,
        app=APP_ID,
        state_id=win2_fresh["state_id"],
        observation="tree",
        steps=[
            {"action": "click_element", "element_ref": close_ref},
            {"action": "keypress", "element_ref": host_ref2, "keys": ["return"]},
        ],
    )
    closed_partial = _response(transport)
    assert (closed_partial.ok, closed_partial.result["action_outcome"], closed_partial.result["completed_steps"]) == (
        True,
        "partial",
        1,
    )
    assert "window changed" in str(closed_partial.result["failed_step"]["error"]).lower()
    assert "completed 1 of 2 steps" in str(closed_partial.result["warning"])
    assert "Pinned window 202 closed; follow-up fell back to the active window." in str(
        closed_partial.result["warning"],
    )
    assert (closed_partial.result["state"]["window_id"], "diff" not in closed_partial.result["state"]) == (101, True)
    bridge.close()


@pytest.mark.asyncio
async def test_native_press_refuses_new_blocking_sheet_without_sending_input(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unchanged semantic element does not bypass sheet drift between observation and AXPress."""
    bridge, provider, services, effects, *_ = _mac_multi_window_batch_harness(monkeypatch)
    await _send(bridge, "get_app_state", 1, app=APP_ID, observation="tree")
    state = _response(transport).result["state"]
    trigger = next(el["ref"] for el in state["elements"] if el["name"] == "Trigger")
    services.attributes["window-1"]["sheets"] = ["modal-sheet"]  # type: ignore[attr-defined]
    effects.append(lambda: pytest.fail("AXPress was sent behind the blocking sheet"))

    await _send(bridge, "click_element", 2, app=APP_ID, state_id=state["state_id"], element_ref=trigger)
    response = _response(transport)
    assert not response.ok
    assert (response.result["refusal_reason"], response.result["action_outcome"]) == ("blocking_sheet", "not_sent")
    assert "No input for this action was sent" in (response.error or "")
    assert not any(action == "click_element" for action, _ in provider.calls)
    bridge.close()


@pytest.mark.asyncio
async def test_batch_stops_safely_on_title_and_sheet_drift_across_click_fallback_and_keypress(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Title or sheet drift inside a batch halts click_element coordinate fallback, element keypress, and untargeted keypress safely."""
    bridge, _provider, services, on_press_effect, screenshot_fail_count, screenshot_attempts = (
        _mac_multi_window_batch_harness(monkeypatch)
    )
    attributes = services.attributes  # type: ignore[attr-defined]

    # 1. Title drift halts click_element coordinate fallback (AXRow without AXPress) AND partial follow-up retries once cleanly.
    await _send(bridge, "get_app_state", 1, app=APP_ID)
    main_state = _response(transport).result["state"]
    trigger_ref = next(el["ref"] for el in main_state["elements"] if el["name"] == "Trigger")
    row_ref = next(el["ref"] for el in main_state["elements"] if el["name"] == "Project Alpha")
    on_press_effect.append(lambda: attributes["window-1"].__setitem__("title", "Inbox - Browser"))
    screenshot_fail_count[0] = 1
    screenshot_attempts.clear()
    await _send(
        bridge,
        "batch",
        2,
        app=APP_ID,
        state_id=main_state["state_id"],
        steps=[
            {"action": "click_element", "element_ref": trigger_ref},
            {"action": "click_element", "element_ref": row_ref},
        ],
    )
    title_partial = _response(transport)
    assert (title_partial.ok, title_partial.result["action_outcome"], title_partial.result["completed_steps"]) == (
        True,
        "partial",
        1,
    )
    assert "window title changed" in str(title_partial.result["failed_step"]["error"]).lower()
    assert "completed 1 of 2 steps" in str(title_partial.result["warning"])
    assert (title_partial.screenshot is not None, len(screenshot_attempts)) == (True, 2)
    assert (title_partial.result["state"]["window_title"], "diff" not in title_partial.result["state"]) == (
        "Inbox - Browser",
        True,
    )

    # 2. Attached sheet opening during step 0 halts step 1 element-targeted keypress safely.
    main_state2 = title_partial.result["state"]
    trigger_ref2 = next(el["ref"] for el in main_state2["elements"] if el["name"] == "Trigger")
    search_ref2 = next(el["ref"] for el in main_state2["elements"] if el["name"] == "Search")
    on_press_effect.append(lambda: attributes["window-1"].__setitem__("sheets", UserList(["modal-sheet"])))
    await _send(
        bridge,
        "batch",
        3,
        app=APP_ID,
        state_id=main_state2["state_id"],
        observation="tree",
        steps=[
            {"action": "click_element", "element_ref": trigger_ref2},
            {"action": "keypress", "element_ref": search_ref2, "keys": ["return"]},
        ],
    )
    sheet_partial = _response(transport)
    assert (sheet_partial.ok, sheet_partial.result["action_outcome"], sheet_partial.result["completed_steps"]) == (
        True,
        "partial",
        1,
    )
    assert (
        sheet_partial.result["refusal_reason"],
        "No input for this action was sent" in sheet_partial.result["failed_step"]["error"],
        "diff" not in sheet_partial.result["state"],
    ) == (
        "blocking_sheet",
        True,
        True,
    )

    # 3. Window title drift during step 0 halts step 1 untargeted keypress safely (even with prior_mutated fallback).
    attributes["window-1"]["sheets"] = UserList([])
    await _send(bridge, "get_app_state", 4, app=APP_ID, observation="tree")
    main_state3 = _response(transport).result["state"]
    trigger_ref3 = next(el["ref"] for el in main_state3["elements"] if el["name"] == "Trigger")
    on_press_effect.append(lambda: attributes["window-1"].__setitem__("title", "Settings - Browser"))
    await _send(
        bridge,
        "batch",
        5,
        app=APP_ID,
        state_id=main_state3["state_id"],
        observation="tree",
        steps=[
            {"action": "click_element", "element_ref": trigger_ref3},
            {"action": "keypress", "keys": ["return"]},
        ],
    )
    untargeted_partial = _response(transport)
    assert (
        untargeted_partial.ok,
        untargeted_partial.result["action_outcome"],
        untargeted_partial.result["completed_steps"],
    ) == (True, "partial", 1)
    assert "window title changed" in str(untargeted_partial.result["failed_step"]["error"]).lower()
    assert (untargeted_partial.result["state"]["window_title"], "diff" not in untargeted_partial.result["state"]) == (
        "Settings - Browser",
        True,
    )
    bridge.close()


@pytest.mark.asyncio
async def test_wait_for_preserves_diff_base_isolates_pinned_windows_and_handles_sheets(
    transport: AsyncMock,
) -> None:
    """wait_for intermediate polls never overwrite diff bases; window_id isolation, filtered reads, full_state, and sheets work cleanly."""
    now = [100.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    win_101 = AccessibilityElement(0, 0, None, "AXWindow", None, "Main", None, True, False, WINDOW, ())
    save_101 = AccessibilityElement(1, 1, 0, "AXButton", None, "Save", None, True, False, None, ("AXPress",))
    win_202 = AccessibilityElement(0, 0, None, "AXWindow", None, "Prefs", None, True, False, WINDOW, ())
    apply_202 = AccessibilityElement(1, 1, 0, "AXButton", None, "Apply", None, True, False, None, ("AXPress",))

    queued_by_window: dict[int, list[tuple[str, bool]]] = {
        101: [
            ("idle", False),  # 1: initial full read
            ("idle", False),  # 2: filtered read
            ("loading-1", False),  # 3: wait_for poll 1 (intermediate)
            ("loading-2", False),  # 4: wait_for poll 2 (intermediate)
            ("ready", False),  # 5: wait_for poll 3 (matched)
            ("ready", False),  # 6: full_state=True read
        ],
        202: [
            ("prefs-loading", False),  # 1: pinned wait_for poll 1 (intermediate)
            ("prefs-ready", False),  # 2: pinned wait_for poll 2 (matched -> full render)
            ("prefs-after-click", False),  # 3: follow-up after click on wait_for state_id
            ("prefs-after-click", True),  # 4: pinned wait_for sheet present (full render)
            ("prefs-after-click", False),  # 5: pinned wait_for sheet absent (full render)
        ],
    }

    class _MultiWindowWaitProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            interactive_only: bool = False,
            query: str | None = None,
            root_state_id: str | None = None,
            root_element_index: int | None = None,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            display_id: str | None = None,
            primary_only: bool = False,
        ) -> AccessibilityState:
            del root_state_id, previous_fingerprint, wait_budget_ms, deadline_monotonic, replace_state_id
            assert display_id is None
            assert not primary_only
            self.calls.append(("get_app_state", (app_id, window_id)))
            self.window_id_calls.append(window_id)
            self.state_count += 1
            wid = 101 if window_id is None else window_id
            queue = queued_by_window[wid]
            status_text, has_sheet = queue.pop(0) if len(queue) > 1 else queue[0]
            root_el, btn_el = (win_101, save_101) if wid == 101 else (win_202, apply_202)
            status_el = AccessibilityElement(
                2,
                1,
                0,
                "AXStaticText",
                None,
                "Status",
                status_text,
                True,
                False,
                None,
                (),
            )
            elements: tuple[AccessibilityElement, ...] = (root_el, btn_el, status_el)
            if has_sheet:
                sheet_el = AccessibilityElement(3, 1, 0, "AXSheet", None, "Confirm", None, True, False, None, ())
                elements = (*elements, sheet_el)
            base = AccessibilityState(
                state_id=f"mw-{self.state_count}",
                app_id=app_id,
                app_name="Editor",
                window=WINDOW,
                elements=elements if include_elements else (),
                truncated=False,
                window_id=wid,
                window_title=root_el.name,
                has_attached_sheet=has_sheet,
            )
            return _filter_accessibility_state(
                base,
                interactive_only=interactive_only,
                query=query,
                root_index=root_element_index,
            )

    provider = _MultiWindowWaitProvider()
    bridge = DesktopBridge(
        object(),
        provider,
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_sleep,
    )
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # 1. Full read on unpinned window 101 sets diff base S1.
    await _send(bridge, "get_app_state", 1, expires_at_ms=expires, app=APP_ID, observation="tree")
    s1 = _response(transport).result["state"]
    assert ("diff" not in s1, s1["window_id"], len(s1["elements"])) == (True, 101, 3)

    # 2. Filtered read does not overwrite diff base S1.
    await _send(
        bridge,
        "get_app_state",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        interactive_only=True,
        observation="tree",
    )
    filtered = _response(transport).result["state"]
    assert (filtered["filtered"], "diff" not in filtered) == (True, True)

    # 3. Multi-poll wait_for on unpinned window 101 diffs against S1 (not intermediate polls or filtered read).
    await _send(bridge, "wait_for", 3, expires_at_ms=expires, app=APP_ID, text="ready", observation="tree")
    wait_101 = _response(transport)
    assert (wait_101.ok, wait_101.result["matched"]) == (True, True)
    wait_101_state = wait_101.result["state"]
    assert wait_101_state["diff"] == {
        "base_state_id": s1["state_id"],
        "added": 0,
        "changed": 1,
        "removed": 0,
        "unchanged": 2,
    }
    assert len(wait_101_state["elements"]) == 1
    assert wait_101_state["elements"][0]["value"] == "ready"

    # 4. Pinned wait_for on window 202 forwards window_id=202 on every poll, renders full (isolated from 101), and pins follow-ups.
    calls_before = len(provider.window_id_calls)
    await _send(
        bridge,
        "wait_for",
        4,
        expires_at_ms=expires,
        app=APP_ID,
        window_id=202,
        text="prefs-ready",
        observation="tree",
    )
    wait_202 = _response(transport)
    assert (wait_202.ok, wait_202.result["matched"]) == (True, True)
    assert provider.window_id_calls[calls_before:] == [202, 202]
    wait_202_state = wait_202.result["state"]
    assert ("diff" not in wait_202_state, wait_202_state["window_id"], len(wait_202_state["elements"])) == (
        True,
        202,
        3,
    )

    apply_ref = next(el["ref"] for el in wait_202_state["elements"] if el["name"] == "Apply")
    await _send(
        bridge,
        "click_element",
        5,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=wait_202_state["state_id"],
        element_ref=apply_ref,
        observation="tree",
    )
    click_202 = _response(transport)
    assert (click_202.ok, provider.window_id_calls[-1]) == (True, 202)
    assert click_202.result["state"]["diff"]["base_state_id"] == wait_202_state["state_id"]

    # 5. Sheet appearance and dismissal on pinned window 202 via wait_for both render full (never diff across sheet state).
    await _send(
        bridge,
        "wait_for",
        6,
        expires_at_ms=expires,
        app=APP_ID,
        window_id=202,
        role="AXSheet",
        observation="tree",
    )
    sheet_present = _response(transport)
    assert (sheet_present.ok, sheet_present.result["matched"], "diff" not in sheet_present.result["state"]) == (
        True,
        True,
        True,
    )
    assert any(el["role"] == "AXSheet" for el in sheet_present.result["state"]["elements"])

    await _send(
        bridge,
        "wait_for",
        7,
        expires_at_ms=expires,
        app=APP_ID,
        window_id=202,
        role="AXSheet",
        state="absent",
        observation="tree",
    )
    sheet_absent = _response(transport)
    assert (sheet_absent.ok, sheet_absent.result["matched"], "diff" not in sheet_absent.result["state"]) == (
        True,
        True,
        True,
    )

    # 6. full_state=True on window 101 forces full render without disturbing pinned window 202.
    await _send(bridge, "get_app_state", 8, expires_at_ms=expires, app=APP_ID, full_state=True, observation="tree")
    full_101 = _response(transport).result["state"]
    assert ("diff" not in full_101, full_101["window_id"], len(full_101["elements"])) == (True, 101, 3)
    bridge.close()


def _mac_autowait_cross_pr_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DesktopBridge, object, list[float], list[float]]:
    now = [200.0]
    ax_sleeps: list[float] = []
    bridge_sleeps: list[float] = []

    def fake_ax_sleep(seconds: float) -> None:
        ax_sleeps.append(round(seconds, 4))
        now[0] += seconds

    async def fake_bridge_sleep(seconds: float) -> None:
        bridge_sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_ax_sleep)

    backend, services, _ = _fake_mac_backend()
    window_ids = {"window-1": 101, "window-2": 202, "modal-sheet": 303}
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: window_ids.get(ref),
    )
    services.attributes["window-1"].update(title="Main", children=UserList(["search-box", "submit-btn"]))
    services.attributes.update(
        {
            "search-box": {
                "role": "AXSearchField",
                "title": "Search",
                "value": "",
                "enabled": True,
                "settable": True,
                "position": SimpleNamespace(x=20, y=20),
                "size": SimpleNamespace(width=200, height=28),
            },
            "submit-btn": {
                "role": "AXButton",
                "title": "Submit",
                "enabled": True,
                "position": SimpleNamespace(x=230, y=20),
                "size": SimpleNamespace(width=80, height=28),
            },
            "window-2": {
                "role": "AXWindow",
                "title": "Prefs",
                "position": SimpleNamespace(x=100, y=100),
                "size": SimpleNamespace(width=500, height=400),
                "children": UserList(["close-btn"]),
            },
            "close-btn": {"role": "AXButton", "title": "Close", "enabled": True},
            "modal-sheet": {
                "role": "AXSheet",
                "title": "Saved Sheet",
                "position": SimpleNamespace(x=40, y=40),
                "size": SimpleNamespace(width=300, height=180),
                "children": UserList(["sheet-done"]),
            },
            "sheet-done": {"role": "AXButton", "title": "Done", "enabled": True},
        },
    )
    services.actions.update(
        {
            "submit-btn": UserList(["AXPress"]),
            "close-btn": UserList(["AXPress"]),
            "sheet-done": UserList(["AXPress"]),
        },
    )
    services.windows = ["window-1", "window-2"]

    class _FullMacProvider(FakeProvider):
        def get_app_state(
            self,
            app_id: str,
            *,
            include_elements: bool = True,
            window_id: int | None = None,
            interactive_only: bool = False,
            query: str | None = None,
            root_state_id: str | None = None,
            root_element_index: int | None = None,
            previous_fingerprint: str | None = None,
            wait_budget_ms: int = 0,
            deadline_monotonic: float | None = None,
            replace_state_id: str | None = None,
            display_id: str | None = None,
            primary_only: bool = False,
        ) -> AccessibilityState:
            assert display_id is None
            assert not primary_only
            return backend.get_app_state(
                app_id,
                include_elements=include_elements,
                window_id=window_id,
                interactive_only=interactive_only,
                query=query,
                root_state_id=root_state_id,
                root_element_index=root_element_index,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                replace_state_id=replace_state_id,
            )

        def click_element(self, *, destination: InputDestination, element_index: int, **_extra: object) -> None:
            backend.click_element(destination.app_id, destination.state_id, element_index)
            super().click_element(destination=destination, element_index=element_index)

        def set_value(
            self,
            *,
            destination: InputDestination,
            element_index: int,
            value: str,
            allow_value_change: bool = False,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            backend.set_value(
                destination.app_id,
                destination.state_id,
                element_index,
                value,
                allow_value_change=allow_value_change,
                is_interrupted=is_interrupted,
            )
            super().set_value(
                destination=destination,
                element_index=element_index,
                value=value,
                allow_value_change=allow_value_change,
            )

        def keypress(
            self,
            *,
            destination: InputDestination,
            keys: list[str],
            element_index: int | None = None,
            is_interrupted: Callable[[], bool] | None = None,
        ) -> None:
            target = (
                backend.prepare_element_keypress(destination.app_id, destination.state_id, element_index)
                if element_index is not None
                else backend.prepare_keyboard(destination)
            )
            target()
            super().keypress(
                destination=destination,
                keys=keys,
                element_index=element_index,
                is_interrupted=is_interrupted,
            )

    bridge = DesktopBridge(
        object(),
        _FullMacProvider(),
        _policy(allow_control=True),
        clock=lambda: NOW_SECONDS,
        monotonic_clock=lambda: now[0],
        sleep=fake_bridge_sleep,
    )
    return bridge, services, ax_sleeps, bridge_sleeps


@pytest.mark.asyncio
async def test_batch_and_diff_base_reuse_with_change_aware_autowait(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-step batch exits early on delayed AXSheet, multi-step batch honors settle, and diff.base_state_id reuses fresh fingerprint."""
    bridge, services, ax_sleeps, bridge_sleeps = _mac_autowait_cross_pr_harness(monkeypatch)
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # 1. Single-mutation batch with settle_ms=1500 exits early at 120ms when delayed AXSheet opens and renders full.
    await _send(bridge, "get_app_state", 1, expires_at_ms=expires, app=APP_ID, observation="tree")
    s1 = _response(transport).result["state"]
    submit_ref1 = next(el["ref"] for el in s1["elements"] if el["name"] == "Submit")
    ax_sleeps.clear()
    bridge_sleeps.clear()
    services.collection_count = 0  # type: ignore[attr-defined]
    services.collection_hook = (  # type: ignore[attr-defined]
        lambda count: (
            services.attributes["window-1"].__setitem__("sheets", UserList(["modal-sheet"]))  # type: ignore[attr-defined]
            if count == 4
            else None
        )
    )
    await _send(
        bridge,
        "batch",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s1["state_id"],
        observation="tree",
        settle_ms=1500,
        steps=[{"action": "click_element", "element_ref": submit_ref1}],
    )
    batch1 = _response(transport)
    assert (batch1.ok, batch1.result["completed_steps"], "diff" not in batch1.result["state"]) == (True, 1, True)
    assert any(el["role"] == "AXSheet" for el in batch1.result["state"]["elements"])
    assert (bridge_sleeps, ax_sleeps) == ([], [0.04, 0.08, 0.04])

    # 2. Multi-mutation batch invalidates pre-batch fingerprint and honors bounded settle_ms.
    services.collection_hook = None  # type: ignore[attr-defined]
    services.attributes["window-1"]["sheets"] = UserList([])  # type: ignore[attr-defined]
    await _send(bridge, "get_app_state", 3, expires_at_ms=expires, app=APP_ID, observation="tree")
    s2 = _response(transport).result["state"]
    search_ref2 = next(el["ref"] for el in s2["elements"] if el["role"] == "AXSearchField")
    submit_ref2 = next(el["ref"] for el in s2["elements"] if el["name"] == "Submit")
    ax_sleeps.clear()
    bridge_sleeps.clear()
    await _send(
        bridge,
        "batch",
        4,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s2["state_id"],
        observation="tree",
        settle_ms=250,
        steps=[
            {"action": "set_value", "element_ref": search_ref2, "value": "Alice"},
            {"action": "wait", "ms": 100},
            {"action": "keypress", "element_ref": search_ref2, "keys": ["Return"]},
        ],
    )
    batch2 = _response(transport)
    assert (batch2.ok, batch2.result["completed_steps"], batch2.result["state"]["diff"]["base_state_id"]) == (
        True,
        3,
        s2["state_id"],
    )
    assert bridge_sleeps == [0.1, 0.25]

    # 3. Clicking unchanged Submit via diff.base_state_id (s2) uses post-batch fingerprint ("Alice"), catching delayed sheet at 120ms.
    ax_sleeps.clear()
    bridge_sleeps.clear()
    services.collection_count = 0  # type: ignore[attr-defined]
    services.collection_hook = (  # type: ignore[attr-defined]
        lambda count: (
            services.attributes["window-1"].__setitem__("sheets", UserList(["modal-sheet"]))  # type: ignore[attr-defined]
            if count == 4
            else None
        )
    )
    await _send(
        bridge,
        "click_element",
        5,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=batch2.result["state"]["diff"]["base_state_id"],
        element_ref=submit_ref2,
        observation="tree",
        settle_ms=1500,
    )
    base_click = _response(transport)
    assert (base_click.ok, "diff" not in base_click.result["state"], bridge_sleeps, ax_sleeps) == (
        True,
        True,
        [],
        [0.04, 0.08, 0.04],
    )
    assert any(el["role"] == "AXSheet" for el in base_click.result["state"]["elements"])
    bridge.close()


@pytest.mark.asyncio
async def test_filtered_read_and_mid_wait_pinned_window_close_with_change_aware_autowait(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filtered reads skip bogus fingerprints (bounded settle_ms) and mid-wait pinned window close falls back with warning and full render."""
    bridge, services, _, bridge_sleeps = _mac_autowait_cross_pr_harness(monkeypatch)
    expires = round((NOW_SECONDS + 10.0) * 1000)

    # 1. Filtered observation skips bogus filtered previous_fingerprint and uses bounded settle_ms sleep.
    await _send(
        bridge,
        "get_app_state",
        1,
        expires_at_ms=expires,
        app=APP_ID,
        interactive_only=True,
        observation="tree",
    )
    s_filt = _response(transport).result["state"]
    filt_submit_ref = next(el["ref"] for el in s_filt["elements"] if el["name"] == "Submit")
    bridge_sleeps.clear()
    await _send(
        bridge,
        "click_element",
        2,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s_filt["state_id"],
        element_ref=filt_submit_ref,
        observation="tree",
        settle_ms=200,
    )
    assert (_response(transport).ok, bridge_sleeps) == (True, [0.2])

    # 2. Pinned window 202 closes during Phase 1 change-aware wait -> falls back to active window 101 with warning & full render.
    await _send(bridge, "get_app_state", 3, expires_at_ms=expires, app=APP_ID, window_id=202, observation="tree")
    s_win2 = _response(transport).result["state"]
    close_ref = next(el["ref"] for el in s_win2["elements"] if el["name"] == "Close")
    services.collection_count = 0  # type: ignore[attr-defined]
    services.collection_hook = (  # type: ignore[attr-defined]
        lambda count: setattr(services, "windows", ["window-1"]) if count == 3 else None
    )
    await _send(
        bridge,
        "click_element",
        4,
        expires_at_ms=expires,
        app=APP_ID,
        state_id=s_win2["state_id"],
        element_ref=close_ref,
        observation="tree",
        settle_ms=1000,
    )
    closed_resp = _response(transport)
    assert closed_resp.ok is True
    assert "Pinned window 202 closed; follow-up fell back to the active window." in str(
        closed_resp.result.get("warning"),
    )
    assert (closed_resp.result["state"]["window_id"], "diff" not in closed_resp.result["state"]) == (101, True)
    bridge.close()


@pytest.mark.asyncio
async def test_bridge_status_advertises_helper_version_and_development_fallback(
    transport: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both remote and local bridge status expose the helper version with a development fallback."""
    bridge = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=False),
        clock=lambda: NOW_SECONDS,
    )
    await _handle(bridge, _event(_command("status", request_id="ver-1", sequence=1)))
    assert _response(transport).result["bridge"]["version"] == __version__
    assert bridge.local_status()["version"] == __version__

    def _missing(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr(desktop_bridge_module, "package_version", _missing)
    await _handle(bridge, _event(_command("status", request_id="ver-2", sequence=2)))
    assert _response(transport).result["bridge"]["version"] == "development"
    assert bridge.local_status()["version"] == "development"
    bridge.close()


class _FakeStableBrowserProvider(FakeBrowserProvider):
    def __init__(self, *, mode: str = "profile") -> None:
        super().__init__(
            BrowserProviderResult(
                {
                    "action": "ok",
                    "mode": mode,
                    "provider": f"local_playwright_{mode}",
                    "running": True,
                    "stable_targeting": True,
                    "status": "ok",
                },
            ),
        )
        self.mode = mode
        self.stable_targeting = True
        self.running = True

    def capabilities(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "stable_targeting": True,
            "supported_control_actions": [
                "start",
                "stop",
                "open",
                "focus",
                "close",
                "navigate",
                "pdf",
                "upload",
                "dialog",
                "act",
            ],
            "running": self.running,
        }


@pytest.mark.asyncio
async def test_status_advertises_stable_browser_capabilities_and_chromium_hint(transport: AsyncMock) -> None:
    """Bridge status exposes stable_targeting/mode/supported_control_actions and Chromium AX actions include a non-blocking hint."""
    chrome_id = "com.google.Chrome"
    provider = FakeProvider()
    browser = _FakeStableBrowserProvider(mode="profile")
    policy = DesktopBridgePolicy(
        controller=CONTROLLER,
        allowed_requester_ids=frozenset({"@alice:example.org"}),
        allowed_agent_names=frozenset({"computer"}),
        allowed_app_ids=frozenset({APP_ID, chrome_id}),
        allow_control=True,
        control_lease_expires_at_ms=(NOW_SECONDS + 10) * 1000,
        browser_enabled=True,
    )
    bridge = DesktopBridge(
        client=object(),
        provider=provider,
        policy=policy,
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )

    await _handle(bridge, _event(_command("status", request_id="s1", sequence=1)))
    status_bridge = _response(transport).result["bridge"]
    assert status_bridge["version"] == __version__
    assert (
        status_bridge["browser"]["stable_targeting"],
        status_bridge["browser"].get("parallel_explicit_targets"),
    ) == (True, None)
    assert status_bridge["browser"]["mode"] == "profile"
    assert "act" in status_bridge["browser"]["supported_control_actions"]
    assert "browser_read/browser_control(target='desktop')" in str(status_bridge["browser"]["hint"])

    # Calling get_app_state on Chrome succeeds (non-blocking) AND includes browser_hint.
    transport.reset_mock()
    await _handle(bridge, _event(_command("get_app_state", request_id="s2", sequence=2, parameters={"app": chrome_id})))
    chrome_resp = _response(transport)
    assert chrome_resp.ok is True
    assert "browser_read/browser_control(target='desktop')" in str(chrome_resp.result.get("browser_hint"))

    # Native AX actions on Chrome (e.g. OS dialogs) continue to work with a non-blocking hint.
    chrome_state_id = chrome_resp.result["state"]["state_id"]
    transport.reset_mock()
    click_event = _event(
        _command(
            "click_element",
            request_id="s3",
            sequence=3,
            parameters={"app": chrome_id, "state_id": chrome_state_id, "element_index": 0},
        ),
    )
    await bridge.on_to_device_event(click_event)
    await _execute(bridge)
    await bridge._deliver_pending()
    click_resp = _response(transport)
    assert click_resp.ok is True
    assert click_resp.result["action_completed"] is True
    assert "browser_hint" in click_resp.result

    # Batch and wait_for on Chrome also preserve the non-blocking hint.
    batch_state_id = click_resp.result["state"]["state_id"]
    transport.reset_mock()
    batch_event = _event(
        _command(
            "batch",
            request_id="s4",
            sequence=4,
            parameters={
                "app": chrome_id,
                "state_id": batch_state_id,
                "steps": [
                    {
                        "action": "click_element",
                        "element_ref": replace(STATE, app_id=chrome_id, state_id=batch_state_id).element_ref(0),
                    },
                ],
            },
        ),
    )
    await bridge.on_to_device_event(batch_event)
    await _execute(bridge)
    await bridge._deliver_pending()
    batch_resp = _response(transport)
    assert batch_resp.ok is True
    assert batch_resp.result["action_completed"] is True
    assert "browser_hint" in batch_resp.result

    transport.reset_mock()
    await _handle(
        bridge,
        _event(
            _command(
                "wait_for",
                request_id="s5",
                sequence=5,
                parameters={"app": chrome_id, "role": "AXButton"},
            ),
        ),
    )
    wait_resp = _response(transport)
    assert wait_resp.ok is True
    assert wait_resp.result["matched"] is True
    assert "browser_hint" in wait_resp.result

    # Non-Chromium apps do not receive browser_hint.
    transport.reset_mock()
    await _handle(bridge, _event(_command("get_app_state", request_id="s6", sequence=6, parameters={"app": APP_ID})))
    editor_resp = _response(transport)
    assert editor_resp.ok is True
    assert "browser_hint" not in editor_resp.result
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("browser_action", "browser_parameters"),
    [
        ("stop", {}),
        ("focus", {"targetId": "tab-1"}),
        ("close", {"targetId": "tab-1"}),
        ("navigate", {"targetId": "tab-1", "targetUrl": "https://example.org"}),
        ("act", {"targetId": "tab-1", "request": {"kind": "click", "ref": "e1"}}),
        ("dialog", {"targetId": "tab-1", "accept": True}),
        ("pdf", {"targetId": "tab-1"}),
        ("upload", {"targetId": "tab-1", "paths": ["/allowed/a.txt"], "ref": "e1"}),
    ],
)
async def test_stable_browser_control_actions_enforce_control_lease(
    transport: AsyncMock,
    browser_action: str,
    browser_parameters: dict[str, object],
) -> None:
    """Every mutating stable browser action requires an active desktop control lease."""
    browser = _FakeStableBrowserProvider(mode="cdp")
    observe_only = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=False, browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )
    command = _command(
        "browser_control",
        parameters={"browser_action": browser_action, "browser_parameters": browser_parameters},
    )
    await _handle(observe_only, _event(command))
    assert _response(transport).error == "Desktop control is disabled; this bridge is observe-only."
    assert browser.calls == []

    transport.reset_mock()
    controlled = DesktopBridge(
        client=object(),
        provider=FakeProvider(),
        policy=_policy(allow_control=True, browser_enabled=True),
        browser_provider=browser,
        clock=lambda: NOW_SECONDS,
    )
    await _handle(controlled, _event(command))
    assert _response(transport).ok is True
    assert browser.calls == [(browser_action, browser_parameters)]
