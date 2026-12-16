"""Shared scaffolding for desktop bridge and action tests: commands, fake providers, folders, and shells."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field, replace
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.desktop import macos_input_monitor, macos_keycodes, macos_secure_input, macos_skylight
from mindroom.desktop.accessibility import (
    AccessibilityElement,
    AccessibilityError,
    AccessibilityState,
    DesktopApp,
    DesktopRect,
    InputDestination,
    _computer_scope_active,
    _filter_accessibility_state,
)
from mindroom.desktop.bridge import DesktopBridge
from mindroom.desktop.bridge_session import DesktopBridgeSessionDeps
from mindroom.desktop.media import upload_encrypted_media
from mindroom.desktop.os_safety import DisplaySleepAssertion, EscapeInterruptMonitor
from mindroom.desktop.protocol import (
    DESKTOP_APP_ACTIONS,
    DESKTOP_SHELL_PROTOCOL_VERSION,
    DesktopCommand,
    EncryptedDesktopMedia,
)
from mindroom.desktop.provider import DesktopProviderError, ScreenCapture
from mindroom.desktop.session import DesktopMatrixSession
from mindroom.desktop.shell import DesktopShell
from mindroom.shell.output import SpoolCapture

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.desktop.filesystem import DesktopFilesystem
    from mindroom.matrix.device_identity import PinnedMatrixDevice

NOW_SECONDS = 10.0
APP_ID = "com.example.Editor"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
PRIVATE_COMMAND = "printf private-shell-text >> marker"
WINDOW = DesktopRect(100, 50, 800, 600)
ELEMENT = AccessibilityElement(
    index=0,
    depth=0,
    parent_index=None,
    role="AXButton",
    subrole=None,
    name="Save",
    value=None,
    enabled=True,
    settable=False,
    bounds=DesktopRect(120, 80, 80, 30),
    actions=("AXPress",),
)
STATE = AccessibilityState("state-1", APP_ID, "Editor", WINDOW, (ELEMENT,), False)
SCREENSHOT = ScreenCapture(
    b"\xff\xd8\xffimage",
    "image/jpeg",
    1920,
    1080,
    800,
    600,
    100,
    50,
    800,
    600,
)
MEDIA = EncryptedDesktopMedia(
    url="mxc://example.org/screenshot",
    key="key",
    iv="iv",
    sha256="hash",
    mime_type="image/jpeg",
    size=len(SCREENSHOT.content),
)
SAVED_SESSION = DesktopMatrixSession("https://matrix.example.org", "@desktop:example.org", "DESKTOP", "token")


def virtual_ax_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[], float]:
    """Share virtual monotonic time between bridge deadlines and AX worker threads."""
    now = 100.0
    lock = Lock()

    def monotonic() -> float:
        with lock:
            return now

    def sleep(seconds: float) -> None:
        nonlocal now
        with lock:
            now += seconds

    # Replace only AX's time reference, not the process-wide clock used by asyncio.
    monkeypatch.setattr("mindroom.desktop.accessibility.time", SimpleNamespace(monotonic=monotonic, sleep=sleep))
    return monotonic


class IdleSource:
    """Durable source with no Matrix traffic."""

    async def run(self) -> None:
        """Idle until cancelled."""
        await asyncio.Event().wait()

    async def wait_for_work(self) -> None:
        """Never report work."""
        await asyncio.Event().wait()


class FailingSource(IdleSource):
    """Durable source whose sync fails once the test sets `fail`."""

    def __init__(self) -> None:
        self.fail = asyncio.Event()

    async def run(self) -> None:
        """Fail the sync once `fail` is set."""
        await self.fail.wait()
        msg = "transport failed"
        raise RuntimeError(msg)


class FakeMatrixOwner:
    """Owned Matrix session stand-in over a real offline client that records opening and closing."""

    def __init__(self, lifecycle: list[str] | None = None, source: object | None = None) -> None:
        self.client = nio.AsyncClient(
            "https://matrix.example.org",
            config=nio.AsyncClientConfig(encryption_enabled=False),
        )
        self.source = source or IdleSource()
        self.lifecycle = lifecycle
        self.closes = 0
        self.closed = asyncio.Event()
        self.close_error: Exception | None = None

    async def open(self, *_args: object) -> FakeMatrixOwner:
        """Stand in for opening the saved session."""
        if self.lifecycle is not None:
            self.lifecycle.append("open")
        return self

    async def close(self) -> None:
        """Count the release, close the client, then raise `close_error` if set."""
        self.closes += 1
        if self.lifecycle is not None:
            self.lifecycle.append("owner_close")
        self.closed.set()
        await self.client.close()
        if self.close_error is not None:
            raise self.close_error


def offline_session_deps(
    owner: FakeMatrixOwner,
    prepare_client: Callable[[nio.AsyncClient, PinnedMatrixDevice], Awaitable[None]] | None = None,
    verify_controller: Callable[[nio.AsyncClient, PinnedMatrixDevice], Awaitable[None]] | None = None,
) -> DesktopBridgeSessionDeps:
    """Open `owner` instead of Matrix; the controller check passes unless `prepare_client` says otherwise."""
    return DesktopBridgeSessionDeps(
        open_client=cast("Callable", owner.open),
        prepare_client=prepare_client or AsyncMock(),
        verify_controller=verify_controller or AsyncMock(),
    )


class _ArmedEscapeMonitor(EscapeInterruptMonitor):
    @property
    def armed(self) -> bool:
        return self._active

    def start(self) -> bool:
        self._active = True
        return True

    def stop(self, *, wait: bool = False) -> None:
        del wait
        self._active = False


@dataclass
class SyntheticDesktopBridge(DesktopBridge):
    """Use the real bridge with per-instance, replaceable guards that never touch the host session."""

    escape_monitor_factory: Callable[[Callable[[], None]], EscapeInterruptMonitor] | None = _ArmedEscapeMonitor
    display_sleep_assertion: DisplaySleepAssertion = field(
        default_factory=lambda: DisplaySleepAssertion(create_assertion=lambda _: None),
    )


@pytest.fixture(autouse=True)
def synthetic_macos_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep synthetic AX references and key chords out of the host's window server and keyboard layout."""
    monkeypatch.setattr(macos_skylight, "_sym", lambda name: pytest.fail(f"Unexpected native symbol: {name}"))
    monkeypatch.setattr(macos_skylight, "ax_window_id", lambda _: None)
    monkeypatch.setattr(macos_skylight, "activate_without_raise", lambda *_: False)
    monkeypatch.setattr(macos_skylight, "window_location_is_window_local", lambda: False)
    monkeypatch.setattr(macos_keycodes, "_current_layout_letters", lambda **_: None)
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: (1, 2, 3, ()))
    monkeypatch.setattr(
        macos_secure_input,
        "secure_input_state",
        lambda: macos_secure_input.SecureInputState(enabled=False),
    )


class ManualBridge(DesktopBridge):
    """Real bridge whose workers idle, so tests execute and deliver its commands by hand."""

    async def run(self) -> None:
        """Idle until cancelled."""
        await asyncio.Event().wait()


def runtime_paths(tmp_path: Path) -> RuntimePaths:
    """Return runtime paths rooted at `tmp_path` with no environment values."""
    return cast("RuntimePaths", SimpleNamespace(storage_root=tmp_path, env_value=lambda *_: None))


@pytest.fixture
def login_environment(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Replace the account login-shell capture with a fixed environment."""
    capture = AsyncMock(return_value={"PATH": os.environ["PATH"], "MINDROOM_CAPTURED": "from-login-shell"})
    monkeypatch.setattr("mindroom.desktop.login_environment.capture_login_environment", capture)
    return capture


def fake_cloudflare_access(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace Cloudflare Access login with a fixed token and return the application URLs it was created for."""
    applications: list[str] = []

    def create(app_url: str) -> SimpleNamespace:
        applications.append(app_url)
        return SimpleNamespace(current_token=lambda: "access-token")

    monkeypatch.setattr("mindroom.desktop.cloudflare_access._CloudflareAccessTokenProvider.create", create)
    return applications


@dataclass
class FakeProvider:
    """Record the local operations requested of the GUI provider."""

    calls: list[tuple[str, object]] = field(default_factory=list)
    running_apps: list[DesktopApp] = field(default_factory=list)
    screenshot_error: bool = False
    click_error: bool = False
    stale_state: bool = False
    state_error_after: int | None = None
    state_count: int = 0
    include_elements_calls: list[bool] = field(default_factory=list)
    get_app_state_kwargs: list[dict[str, object]] = field(default_factory=list)
    window_id_calls: list[int | None] = field(default_factory=list)
    window_fallback_calls: list[tuple[str, bool]] = field(default_factory=list)
    paste_deadlines: list[float | None] = field(default_factory=list)
    windows: frozenset[int] = frozenset()
    interactive: frozenset[int] = frozenset()

    def set_excluded_window_ids(self, window_ids: frozenset[int], interactive_window_ids: frozenset[int]) -> None:
        """Record the complete HUD snapshot installed when an account attaches or the panel set changes."""
        self.windows = window_ids
        self.interactive = interactive_window_ids

    def status(self) -> dict[str, object]:
        """Record status."""
        self.calls.append(("status", None))
        return {
            "screen": {"width": 1920, "height": 1080},
            "accessibility": {"available": True, "backend": "fake"},
        }

    def list_apps(self) -> list[DesktopApp]:
        """Return the configured fake application, and with every app in scope the other running ones."""
        self.calls.append(("list_apps", None))
        return [DesktopApp(APP_ID, "Editor", True), *(self.running_apps if _computer_scope_active() else [])]

    def launch_app(self, app_id: str) -> None:
        """Record one exact allowlisted application launch."""
        self.calls.append(("launch_app", app_id))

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
        """Return a fresh state or fail after the configured number of reads."""
        del root_state_id, display_id, primary_only
        self.calls.append(("get_app_state", app_id))
        self.include_elements_calls.append(include_elements)
        self.get_app_state_kwargs.append(
            {
                "include_elements": include_elements,
                "window_id": window_id,
                "previous_fingerprint": previous_fingerprint,
                "wait_budget_ms": wait_budget_ms,
                "deadline_monotonic": deadline_monotonic,
                "replace_state_id": replace_state_id,
            },
        )
        self.window_id_calls.append(window_id)
        if self.state_error_after is not None and self.state_count >= self.state_error_after:
            msg = "App state failed."
            raise AccessibilityError(msg)
        self.state_count += 1
        base = replace(
            STATE,
            app_id=app_id,
            state_id=f"state-{self.state_count}",
            elements=STATE.elements if include_elements else (),
            window_id=window_id,
        )
        return _filter_accessibility_state(
            base,
            interactive_only=interactive_only,
            query=query,
            root_index=root_element_index,
        )

    def screenshot(self, *, app_id: str, state_id: str) -> ScreenCapture:
        """Record the exact window crop."""
        self.calls.append(("screenshot", (app_id, state_id)))
        if self.screenshot_error:
            msg = "Screenshot failed."
            raise DesktopProviderError(msg)
        return SCREENSHOT

    def click_element(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        click_count: int = 1,
        modifiers: Sequence[str] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record one semantic press."""
        del is_interrupted
        if click_count != 1 or modifiers:
            self.calls.append(
                (
                    "click_element",
                    (destination.app_id, destination.state_id, element_index, click_count, list(modifiers)),
                ),
            )
        else:
            self.calls.append(("click_element", (destination.app_id, destination.state_id, element_index)))

    def set_value(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        value: str,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record one semantic value change."""
        del allow_value_change, is_interrupted
        self.calls.append(("set_value", (destination.app_id, destination.state_id, element_index, value)))

    def scroll_element(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        direction: str,
        pages: int,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record one element-scoped scroll."""
        del is_interrupted
        self.calls.append(
            ("scroll_element", (destination.app_id, destination.state_id, element_index, direction, pages)),
        )

    def perform_action(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        action_name: str,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record one advertised accessibility action."""
        del is_interrupted
        self.calls.append(("perform_action", (destination.app_id, destination.state_id, element_index, action_name)))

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
        """Record one semantic text selection."""
        del allow_value_change, is_interrupted
        self.calls.append(("select_text", (destination.app_id, destination.state_id, element_index, text, start, end)))

    def paste(
        self,
        *,
        destination: InputDestination,
        text: str,
        fmt: str = "text",
        element_index: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
        deadline_monotonic: float | None = None,
    ) -> None:
        """Record one rich paste action."""
        del is_interrupted, allow_value_change
        self.calls.append(("paste", (destination.app_id, destination.state_id, text, fmt, element_index)))
        self.window_fallback_calls.append(("paste", destination.validation == "same_window"))
        self.paste_deadlines.append(deadline_monotonic)

    def click(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        button: str,
        click_count: int = 1,
        modifiers: Sequence[str] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record one normalized fallback click."""
        del is_interrupted
        if click_count != 1 or modifiers:
            self.calls.append(
                ("click", (destination.app_id, destination.state_id, x, y, button, click_count, list(modifiers))),
            )
        else:
            self.calls.append(("click", (destination.app_id, destination.state_id, x, y, button)))
        self.window_fallback_calls.append(("click", destination.validation == "same_window"))
        if self.stale_state:
            msg = "Accessibility state is stale; request get_app_state again before acting."
            raise AccessibilityError(msg)
        if self.click_error:
            msg = "Unexpected click failure."
            raise RuntimeError(msg)

    def type_text(
        self,
        *,
        destination: InputDestination,
        text: str,
        element_index: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record fallback text and the element it targets, if any."""
        del is_interrupted, allow_value_change
        self.calls.append(("type_text", (destination.app_id, destination.state_id, text, element_index)))
        self.window_fallback_calls.append(("type_text", destination.validation == "same_window"))

    def scroll(
        self,
        *,
        destination: InputDestination,
        direction: str | None = None,
        pages: int = 1,
        pixels: int | None = None,
        x: int | None = None,
        y: int | None = None,
        element_index: int | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record fallback or element-targeted scroll."""
        del is_interrupted
        amount = pages if pixels is None else {"pixels": pixels}
        target = (element_index,) if element_index is not None else (x, y)
        self.calls.append(("scroll", (destination.app_id, destination.state_id, direction, amount, *target)))
        self.window_fallback_calls.append(("scroll", destination.validation == "same_window"))

    def keypress(
        self,
        *,
        destination: InputDestination,
        keys: list[str],
        element_index: int | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Record fallback or element-targeted keypress."""
        del is_interrupted
        if element_index is None:
            self.calls.append(("keypress", (destination.app_id, destination.state_id, keys)))
        else:
            self.calls.append(("keypress", (destination.app_id, destination.state_id, keys, element_index)))
        self.window_fallback_calls.append(("keypress", destination.validation == "same_window"))

    def double_click(self, *, is_interrupted: Callable[[], bool] | None = None, **parameters: object) -> None:
        """Record a double click."""
        del is_interrupted
        self.calls.append(("double_click", parameters))

    def hover(self, *, is_interrupted: Callable[[], bool] | None = None, **parameters: object) -> None:
        """Record a hover."""
        del is_interrupted
        self.calls.append(("hover", parameters))

    def drag(
        self,
        *,
        is_interrupted: Callable[[], bool] | None = None,
        **parameters: object,
    ) -> None:
        """Record a drag."""
        del is_interrupted
        self.calls.append(("drag", parameters))


def _command(
    action: str = "screenshot",
    *,
    request_id: str = "request-1",
    session_id: str = "session-1",
    sequence: int = 1,
    requester_id: str = ALICE,
    agent_name: str = "computer",
    parameters: dict[str, object] | None = None,
) -> DesktopCommand:
    if parameters is None:
        parameters = {"app": APP_ID} if action in DESKTOP_APP_ACTIONS else {}
    return DesktopCommand(
        request_id=request_id,
        session_id=session_id,
        sequence=sequence,
        issued_at_ms=9_000,
        expires_at_ms=11_000,
        action=action,
        requester_id=requester_id,
        agent_name=agent_name,
        parameters=parameters,
    )


@pytest.fixture
def selected_root(tmp_path: Path) -> Path:
    """Create one selected folder with a text file, a subfolder, and a link that escapes it."""
    root = tmp_path / "selected"
    (root / "docs").mkdir(parents=True)
    (root / "note.txt").write_text("private text", encoding="utf-8")
    (root / "docs" / "readme.md").write_text("# Notes\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("outside secret", encoding="utf-8")
    (root / "link").symlink_to(tmp_path / "outside.txt")
    return root.resolve()


@pytest.fixture
def empty_selected_root(tmp_path: Path) -> Path:
    """Create one empty selected folder."""
    root = (tmp_path / "selected").resolve()
    root.mkdir()
    return root


def _local_shell() -> DesktopShell:
    return DesktopShell(environment={"PATH": os.environ["PATH"]}, clock=lambda: NOW_SECONDS)


def _root_id(filesystem: DesktopFilesystem) -> str:
    return str(filesystem.list_folders()["folders"][0]["id"])


# DesktopCommand/DesktopResponse identifiers are bounded to this many characters
# (protocol.py's ``_bounded_identifier``); the worst case pads both to this length.
_MAX_PROTOCOL_IDENTIFIER_LENGTH = 128


def _run_shell(
    command: str,
    cwd: Path,
    *,
    request_id: str = "run",
    sequence: int = 1,
    requester_id: str = ALICE,
    timeout_seconds: int = 1,
    expires_at_ms: int = 120_000,
    max_runtime_seconds: object | None = None,
) -> DesktopCommand:
    params: dict[str, object] = {
        "command": command,
        "cwd": str(cwd),
        "timeout_seconds": timeout_seconds,
        "shell_protocol": DESKTOP_SHELL_PROTOCOL_VERSION,
    }
    if max_runtime_seconds is not None:
        params["max_runtime_seconds"] = max_runtime_seconds
    return replace(
        _command(
            "run_shell",
            request_id=request_id,
            sequence=sequence,
            requester_id=requester_id,
            parameters=params,
        ),
        expires_at_ms=expires_at_ms,
    )


def _handle_command(
    action: str,
    handle: str,
    *,
    sequence: int,
    requester_id: str = ALICE,
    **parameters: object,
) -> DesktopCommand:
    return _command(
        action,
        request_id=f"{action}-{sequence}",
        sequence=sequence,
        requester_id=requester_id,
        parameters={"handle": handle, **parameters},
    )


_LONGEST_SESSION_ID = "s" * _MAX_PROTOCOL_IDENTIFIER_LENGTH


def _longest_request_id(prefix: str) -> str:
    return prefix + "x" * (_MAX_PROTOCOL_IDENTIFIER_LENGTH - len(prefix))


def _stall_output_uploads(monkeypatch: pytest.MonkeyPatch) -> tuple[asyncio.Event, list[SpoolCapture]]:
    """Use the real encrypted upload against a homeserver that never answers, with a short bound."""
    started = asyncio.Event()
    released: list[SpoolCapture] = []
    close = SpoolCapture.close

    async def stalled(*_args: object, **_kwargs: object) -> nio.UploadResponse:
        started.set()
        await asyncio.Event().wait()
        pytest.fail("stalled upload returned")

    def record_release(output: SpoolCapture) -> None:
        released.append(output)
        close(output)

    monkeypatch.setattr("mindroom.desktop.shell_actions.MEDIA_UPLOAD_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr("mindroom.desktop.shell_actions.upload_encrypted_media", upload_encrypted_media)
    monkeypatch.setattr("mindroom.desktop.media.upload_media_bytes", stalled)
    monkeypatch.setattr(SpoolCapture, "close", record_release)
    return started, released


_LARGE_OUTPUT = "import sys; sys.stdout.write('x' * 100_000 + 'tail')"


def _assert_upload_fallback(result: dict[str, object]) -> None:
    assert (result["state"], result["exit_code"], result["output_attachment"]) == ("completed", 0, None)
    assert isinstance(result["handle"], str)
    assert (result["output_start"], set(str(result["output"]))) == (0, {"x"})
    assert result["next_offset"] == len(str(result["output"]))
    assert (result["output_bytes"], result["output_truncated"]) == (100_004, True)
    assert "upload did not finish within 0.2 seconds" in str(result["warning"])
