"""Tests for the Desktop bridge session shared by the native app helper and the terminal bridge."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent
from nio.durable import RecordKind, SyncBatch, SyncRecord

from mindroom.desktop import native_config
from mindroom.desktop.bridge import DesktopBridge
from mindroom.desktop.bridge_session import (
    DesktopBridgeSession,
    DesktopBridgeSessionDeps,
    DesktopWorkerStoppedError,
    first_worker_exit,
    start_desktop_bridge_session,
)
from mindroom.desktop.command_journal import DesktopCommandJournalError
from mindroom.desktop.filesystem import DesktopFilesystem, DesktopFilesystemError
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeCaptureConfig,
    NativeConfigError,
    NativeControllerEntry,
    NativeDesktopConfig,
    NativeFilesConfig,
    NativeShellConfig,
)
from mindroom.desktop.protocol import (
    DESKTOP_COMMAND_EVENT_TYPE,
    DESKTOP_SHELL_PROTOCOL_VERSION,
    DesktopCommand,
    DesktopResponse,
)
from mindroom.desktop.shell import DesktopShell, DesktopShellError, DesktopShellRequest
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.desktop_helpers import (
    SAVED_SESSION,
    FakeMatrixOwner,
    FakeProvider,
    IdleSource,
    ManualBridge,
    offline_session_deps,
    runtime_paths,
)
from tests.desktop_helpers import empty_selected_root as empty_selected_root  # noqa: PLC0414
from tests.desktop_helpers import login_environment as login_environment  # noqa: PLC0414

_CONTROLLER = PinnedMatrixDevice("@controller:example.org", "CLOUD", "fingerprint")


@pytest.fixture(scope="module")
def _browser_relay_socket_root() -> object:
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-bs-") as sock_dir:
        yield Path(sock_dir)


@pytest.fixture(autouse=True)
def _isolate_browser_relay_socket(
    _browser_relay_socket_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uuid import uuid4  # noqa: PLC0415

    monkeypatch.setenv(
        "MINDROOM_BROWSER_RELAY_SOCKET",
        str(_browser_relay_socket_root / f"{uuid4().hex[:8]}" / "r.sock"),
    )


def _config(
    *roots: Path,
    apps: tuple[str, ...] = (),
    browser: bool = False,
    shell: bool = True,
) -> NativeDesktopConfig:
    return NativeDesktopConfig(
        revision=3,
        enabled=True,
        controller=_CONTROLLER,
        allowed_requester_ids=("@person:example.org",),
        allowed_agent_names=("mind",),
        allowed_app_ids=apps,
        capture=NativeCaptureConfig(),
        browser=NativeBrowserConfig(enabled=browser),
        files=NativeFilesConfig(roots),
        shell=NativeShellConfig(enabled=shell),
    )


async def _start(
    tmp_path: Path,
    config: NativeDesktopConfig,
    deps: DesktopBridgeSessionDeps,
    **grants: int,
) -> DesktopBridgeSession:
    return await start_desktop_bridge_session(
        config,
        SAVED_SESSION,
        runtime_paths=runtime_paths(tmp_path),
        http_headers=None,
        deps=deps,
        **grants,
    )


class _RecordingBrowser:
    def __init__(self, lifecycle: list[str]) -> None:
        self.lifecycle = lifecycle

    async def close(self) -> None:
        self.lifecycle.append("browser_close")


def _patch_browser(monkeypatch: pytest.MonkeyPatch, browser: object) -> None:
    monkeypatch.setattr(
        "mindroom.desktop.local_browser.build_desktop_browser_provider",
        lambda *_args, **_kwargs: browser,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_failed_construction_closes_every_built_provider_and_the_matrix_owner(
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bridge that cannot open its journal leaves no pinned folder, shell, browser, or Matrix owner behind."""
    lifecycle: list[str] = []

    class RecordingFilesystem(DesktopFilesystem):
        def close(self) -> None:
            lifecycle.append("filesystem_close")
            super().close()

    class RecordingShell(DesktopShell):
        async def close(self) -> None:
            lifecycle.append("shell_close")
            await super().close()

    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopFilesystem", RecordingFilesystem)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopShell", RecordingShell)
    _patch_browser(monkeypatch, _RecordingBrowser(lifecycle))
    (tmp_path / "desktop_bridge" / "commands.sqlite3").mkdir(parents=True, mode=0o700)
    owner = FakeMatrixOwner(lifecycle)

    with pytest.raises(DesktopCommandJournalError, match="must be a regular file"):
        await _start(tmp_path, _config(empty_selected_root, browser=True), offline_session_deps(owner))

    assert lifecycle == ["open", "shell_close", "browser_close", "filesystem_close", "owner_close"]
    assert owner.client.to_device_callbacks == []


@pytest.mark.asyncio
async def test_saved_capabilities_define_the_bridge_without_a_gui_provider(
    tmp_path: Path,
    empty_selected_root: Path,
    login_environment: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Folder and shell runs build no GUI provider; a control lease is the only way to start with app input."""

    def forbidden_gui_provider(**_kwargs: object) -> None:
        pytest.fail("GUI provider constructed without application access")

    monkeypatch.setattr("mindroom.desktop.bridge_session.PyAutoGuiDesktopProvider", forbidden_gui_provider)

    session = await _start(
        tmp_path,
        _config(empty_selected_root),
        offline_session_deps(FakeMatrixOwner()),
        control_lease_seconds=600,
    )

    bridge = session.bridge
    try:
        assert bridge.provider is None
        assert session.browser is None
        assert bridge.policy.allowed_file_roots == (empty_selected_root,)
        assert bridge.policy.shell_enabled is True
        assert bridge.policy.allow_control is True
        assert bridge.policy.control_lease_expires_at_ms is not None
        assert 590 < bridge.policy.control_lease_expires_at_ms / 1000 - time.time() <= 600
        assert bridge.journal_path == tmp_path / "desktop_bridge" / "commands.sqlite3"
        assert bridge.legacy_journal_path == tmp_path / "desktop_bridge" / "command_journal.json"
        login_environment.assert_awaited_once()
        assert bridge.shell is not None
        bridge.shell.grant(60)
        request = DesktopShellRequest(
            "captured",
            "@person:example.org",
            "mind",
            'printf "$MINDROOM_CAPTURED"',
            str(tmp_path),
            round(time.time() * 1000) + 60_000,
        )
        result = await bridge.shell.execute(request)
        assert result.output.stdout.pread() == b"from-login-shell"
        result.output.close()
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("folders", "shell"), [(True, False), (False, True), (True, True)])
async def test_without_posix_folder_and_shell_access_are_refused_before_building_them(
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    folders: bool,
    shell: bool,
) -> None:
    """Folder and shell access need POSIX, so Windows names the fix instead of failing inside a provider."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Built folder or shell access for a run that must be refused")

    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopFilesystem", forbidden)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopShell", forbidden)
    monkeypatch.setattr(native_config, "_LOCAL_ACCESS_SUPPORTED", False)
    roots = (empty_selected_root,) if folders else ()
    lifecycle: list[str] = []

    with pytest.raises(NativeConfigError, match="need macOS or Linux") as refused:
        await _start(
            tmp_path,
            _config(*roots, apps=("primary-screen",), shell=shell),
            offline_session_deps(FakeMatrixOwner(lifecycle)),
        )

    assert "`mindroom desktop access --clear-folders --no-shell`" in str(refused.value)
    assert lifecycle == ["open", "owner_close"]


@pytest.mark.asyncio
async def test_without_posix_screenshot_only_app_observation_still_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Screenshot-only app observation is the Windows target and loads no POSIX-only shell module."""
    provider = object()
    gui_provider = Mock(return_value=provider)
    monkeypatch.setattr("mindroom.desktop.bridge_session.PyAutoGuiDesktopProvider", gui_provider)
    monkeypatch.setattr(native_config, "_LOCAL_ACCESS_SUPPORTED", False)
    monkeypatch.setitem(sys.modules, "mindroom.desktop.login_environment", None)
    # App observation reads the session's macOS application events, which this test does not need.
    monkeypatch.setattr("mindroom.desktop.bridge._run_macos_application_events", asyncio.Event().wait)

    session = await _start(
        tmp_path,
        _config(apps=("primary-screen",), shell=False),
        offline_session_deps(FakeMatrixOwner()),
    )

    bridge = session.bridge
    try:
        assert bridge.provider is provider
        assert gui_provider.call_args_list[0].kwargs["allowed_app_ids"] == frozenset({"primary-screen"})
        assert (bridge.filesystem, bridge.shell, session.browser) == (None, None, None)
        assert (bridge.policy.allowed_file_roots, bridge.policy.shell_enabled) == ((), False)
        assert bridge.policy.allow_control is False
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_session_admits_before_acknowledging_and_closes_in_dependency_order(  # noqa: C901
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission is registered before the controller check, persists before ack, and close drains before releasing."""
    lifecycle: list[str] = []
    admitted = asyncio.Event()
    acked = asyncio.Event()
    ready = asyncio.Event()
    ready.set()
    event = AuthenticatedToDeviceEvent(
        source={"content": {}},
        sender="@cloud:example.org",
        type=DESKTOP_COMMAND_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice("@cloud:example.org", "CLOUD", "curve", "fingerprint"),
    )
    batch = SyncBatch(uuid4(), 1, (SyncRecord(RecordKind.TO_DEVICE, None, event.source),))

    class Source(IdleSource):
        async def wait_for_work(self) -> None:
            await ready.wait()

        async def next_batch(self) -> SyncBatch:
            ready.clear()
            return batch

        async def dispatch(self, _record: SyncRecord) -> None:
            await owner.client._on_to_device(event)

        async def ack(self, _batch: SyncBatch) -> None:
            assert admitted.is_set()
            lifecycle.append("ack")
            acked.set()

    class Bridge(ManualBridge):
        async def on_to_device_event(self, event: object) -> None:  # noqa: ARG002
            lifecycle.append("admit")
            admitted.set()

        async def run(self) -> None:
            try:
                await super().run()
            finally:
                lifecycle.append("workers_cancelled")

        async def wait_for_capacity(self) -> None:
            msg = "unexpected capacity pressure"
            raise AssertionError(msg)

        async def stop(self) -> None:
            lifecycle.append("stop")
            await super().stop()

        def close(self) -> None:
            lifecycle.append("bridge_close")
            super().close()

    owner = FakeMatrixOwner(lifecycle, Source())

    async def prepare(prepared_client: object, controller: PinnedMatrixDevice) -> None:
        assert prepared_client is owner.client
        assert controller == _CONTROLLER
        assert owner.client.to_device_callbacks
        lifecycle.append("prepare")

    monkeypatch.setitem(sys.modules, "mindroom.desktop.login_environment", None)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", Bridge)

    session = await _start(
        tmp_path,
        _config(empty_selected_root, shell=False),
        offline_session_deps(owner, prepare),
    )
    await asyncio.wait_for(acked.wait(), 5)
    assert session.live
    await session.close()

    assert lifecycle == ["open", "prepare", "admit", "ack", "stop", "workers_cancelled", "bridge_close", "owner_close"]
    assert owner.client.to_device_callbacks == []
    assert not session.live


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_startup_failure_before_workers_releases_everything_without_stopping_the_bridge(
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that never verified its controller delivers nothing, yet closes its shell, folders, browser, and owner."""
    lifecycle: list[str] = []
    bridges: list[DesktopBridge] = []

    class Bridge(DesktopBridge):
        def __post_init__(self) -> None:
            super().__post_init__()
            bridges.append(self)

        async def stop(self) -> None:
            pytest.fail("A bridge whose controller was never verified must not deliver replies")

    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", Bridge)
    _patch_browser(monkeypatch, _RecordingBrowser(lifecycle))
    owner = FakeMatrixOwner(lifecycle)
    prepare = AsyncMock(side_effect=RuntimeError("controller device changed"))

    with pytest.raises(RuntimeError, match="controller device changed"):
        await _start(tmp_path, _config(empty_selected_root, browser=True), offline_session_deps(owner, prepare))

    [bridge] = bridges
    assert lifecycle == ["open", "browser_close", "owner_close"]
    assert owner.client.to_device_callbacks == []
    assert bridge.shell is not None
    with pytest.raises(DesktopShellError, match="closed"):
        bridge.shell.grant(60)
    assert bridge.filesystem is not None
    with pytest.raises(DesktopFilesystemError, match="closed"):
        bridge.filesystem.list_folders()


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_concurrent_closes_share_one_teardown_that_a_cancelled_caller_cannot_cut_short(
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop that cancels a closing supervisor still waits for that same close to finish."""
    lifecycle: list[str] = []
    stopping = asyncio.Event()
    release_stop = asyncio.Event()

    class Bridge(DesktopBridge):
        async def stop(self) -> None:
            lifecycle.append("stop")
            stopping.set()
            await release_stop.wait()
            await super().stop()

    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", Bridge)
    session = await _start(tmp_path, _config(empty_selected_root), offline_session_deps(FakeMatrixOwner(lifecycle)))
    first = asyncio.create_task(session.close())
    await stopping.wait()
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    second = asyncio.create_task(session.close())
    await asyncio.sleep(0)
    assert not second.done()
    release_stop.set()
    await second
    await session.close()

    assert lifecycle == ["open", "stop", "owner_close"]


@pytest.mark.asyncio
async def test_close_fences_admission_and_ends_control_before_it_yields(
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing revokes the control lease and stops the bridge at once, before any release step can yield."""
    monkeypatch.setitem(sys.modules, "mindroom.desktop.login_environment", None)
    session = await _start(
        tmp_path,
        _config(empty_selected_root, shell=False),
        offline_session_deps(FakeMatrixOwner()),
        control_lease_seconds=600,
    )
    assert session.bridge.local_status()["control_available"] is True

    closing = asyncio.create_task(session.close())
    await asyncio.sleep(0)

    assert session.bridge.local_status()["control_available"] is False
    assert session.bridge.local_status()["gui_mode"] == "stopped"
    await closing


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_a_failing_release_still_releases_the_rest_and_is_the_close_outcome(
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One release that raises never keeps the Matrix owner open, and every caller learns of the failure."""
    lifecycle: list[str] = []

    class FailingBrowser(_RecordingBrowser):
        async def close(self) -> None:
            await super().close()
            msg = "browser would not close"
            raise RuntimeError(msg)

    _patch_browser(monkeypatch, FailingBrowser(lifecycle))
    session = await _start(
        tmp_path,
        _config(empty_selected_root, browser=True),
        offline_session_deps(FakeMatrixOwner(lifecycle)),
    )

    with pytest.raises(RuntimeError, match="browser would not close"):
        await session.close()
    with pytest.raises(RuntimeError, match="browser would not close"):
        await session.close()

    assert lifecycle == ["open", "browser_close", "owner_close"]
    assert not session.live


@pytest.mark.asyncio
async def test_first_worker_exit_reports_the_failure_and_treats_a_normal_return_as_unexpected() -> None:
    """A lifetime worker never ends on its own, so a normal return is a failure too; cancellation stays cancellation."""

    async def fail() -> None:
        msg = "transport failed"
        raise RuntimeError(msg)

    async def finish() -> None:
        return

    idle = asyncio.create_task(asyncio.Event().wait())
    failure = await first_worker_exit((asyncio.create_task(fail()), idle))
    assert str(failure) == "transport failed"
    assert isinstance(await first_worker_exit((asyncio.create_task(finish()), idle)), DesktopWorkerStoppedError)
    cancelled = asyncio.create_task(asyncio.Event().wait())
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_worker_exit((cancelled, idle))
    idle.cancel()


@pytest.mark.asyncio
async def test_default_matrix_preparation_checks_the_pinned_controller_before_publishing_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run publishes this device's encryption keys only after checking the pinned controller."""
    client = object()
    controller = PinnedMatrixDevice("@cloud:example.org", "CLOUD", "fingerprint")
    calls: list[tuple[object, ...]] = []

    async def resolve(*args: object) -> None:
        calls.append(("resolve", *args))

    async def prepare(*args: object) -> None:
        calls.append(("prepare", *args))

    monkeypatch.setattr("mindroom.desktop.bridge_session.resolve_pinned_device", resolve)
    monkeypatch.setattr("mindroom.desktop.bridge_session.prepare_desktop_client", prepare)

    await DesktopBridgeSessionDeps().prepare_client(client, controller)

    assert calls == [("resolve", client, controller), ("prepare", client)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_shell_first_start_succeeds_without_gui_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shell-first startup succeeds with primary-screen + shell even when macOS GUI permissions are missing."""
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace(AXIsProcessTrusted=lambda: False))
    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(
            CGPreflightScreenCaptureAccess=lambda: False,
            CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": False},
        ),
    )
    monkeypatch.setattr("mindroom.desktop.bridge_session.PyAutoGuiDesktopProvider", lambda **_kw: FakeProvider())
    monkeypatch.setattr("mindroom.desktop.bridge._run_macos_application_events", asyncio.Event().wait)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ManualBridge)
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_a: True)
    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", AsyncMock())
    sent = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.bridge.send_encrypted_to_device", sent)

    session = await _start(
        tmp_path,
        _config(apps=("primary-screen",)),
        offline_session_deps(FakeMatrixOwner()),
    )
    bridge = session.bridge
    try:
        # Both full computer control and shell auto-approve grants succeed immediately while TCC is pending.
        assert bridge.grant_control(computer=True)["control_scope"] == "computer"
        assert bridge.grant_local_shell(until_revoked=True)["shell"]["auto_approve_until_revoked"] is True

        async def run_command(action: str, seq: int, parameters: dict[str, object]) -> DesktopResponse:
            now_ms = round(time.time() * 1000)
            cmd = DesktopCommand(
                f"req-{seq}",
                "sess-1",
                seq,
                now_ms,
                now_ms + 60_000,
                action,
                "@person:example.org",
                "mind",
                parameters,
            )
            event = AuthenticatedToDeviceEvent(
                source={"content": cmd.to_content()},
                sender=_CONTROLLER.user_id,
                type=DESKTOP_COMMAND_EVENT_TYPE,
                authenticated_sender=AuthenticatedDevice(
                    _CONTROLLER.user_id,
                    _CONTROLLER.device_id,
                    "curve",
                    _CONTROLLER.ed25519,
                ),
            )
            await bridge.on_to_device_event(event)
            await asyncio.gather(
                bridge._execute_pending(shell_starts=False),
                bridge._execute_pending(shell_starts=True),
            )
            await bridge._deliver_pending()
            return DesktopResponse.from_content(sent.await_args.kwargs["content"])

        shell_resp = await run_command(
            "run_shell",
            1,
            {
                "command": "printf ok",
                "cwd": str(tmp_path),
                "timeout_seconds": 5,
                "shell_protocol": DESKTOP_SHELL_PROTOCOL_VERSION,
            },
        )
        assert shell_resp.ok
        assert shell_resp.result["output"] == "ok"

        for seq, action in ((2, "get_app_state"), (3, "screenshot")):
            gui_resp = await run_command(action, seq, {"app": "primary-screen"})
            assert not gui_resp.ok
            assert "Screen Recording" in gui_resp.error
            assert "shell commands remain available" in gui_resp.error.lower()

        # Shell continues working after GUI permission errors.
        after_resp = await run_command(
            "run_shell",
            4,
            {
                "command": "printf still-live",
                "cwd": str(tmp_path),
                "timeout_seconds": 5,
                "shell_protocol": DESKTOP_SHELL_PROTOCOL_VERSION,
            },
        )
        assert after_resp.ok
        assert after_resp.result["output"] == "still-live"
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_start_verifies_all_configured_controllers_before_publishing_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup verifies every pinned controller's device keys before publishing local encryption keys."""
    ctrl_2 = PinnedMatrixDevice("@controller2:example.org", "CLOUD2", "fingerprint-2")
    config = _config(apps=()).with_upserted_controller(
        NativeControllerEntry(ctrl_2, ("@bob:example.org",), ("helper",)),
    )
    calls: list[tuple[str, object]] = []

    async def fake_resolve(_client: object, device: PinnedMatrixDevice) -> None:
        calls.append(("resolve", device))

    async def fake_prepare(_client: object) -> None:
        calls.append(("prepare", None))

    monkeypatch.setattr("mindroom.desktop.bridge_session.resolve_pinned_device", fake_resolve)
    monkeypatch.setattr("mindroom.desktop.bridge_session.prepare_desktop_client", fake_prepare)
    owner = FakeMatrixOwner()
    deps = DesktopBridgeSessionDeps(open_client=owner.open)
    session = await _start(tmp_path, config, deps)
    try:
        resolved = [item[1] for item in calls if item[0] == "resolve"]
        assert set(resolved) == {_CONTROLLER, ctrl_2}
        assert calls[-1] == ("prepare", None)
    finally:
        await session.close()


@pytest.mark.parametrize("browser_enabled", [False, True])
def test_bridge_session_imports_and_starts_without_playwright_installed(
    tmp_path: Path,
    empty_selected_root: Path,
    browser_enabled: bool,
) -> None:
    """Extension-mode and browser-disabled desktop bridges start cleanly in a fresh Python process without playwright."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    script = f"""
import asyncio, sys
from pathlib import Path

sys.modules["playwright"] = None
sys.modules["playwright.async_api"] = None

from mindroom.constants import resolve_primary_runtime_paths
from mindroom.desktop.bridge_session import start_desktop_bridge_session
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeCaptureConfig,
    NativeDesktopConfig,
    NativeFilesConfig,
    NativeShellConfig,
)
from mindroom.desktop.session import DesktopMatrixSession
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.desktop_helpers import FakeMatrixOwner, offline_session_deps


async def main() -> None:
    config = NativeDesktopConfig(
        revision=3,
        enabled=True,
        controller=PinnedMatrixDevice("@controller:example.org", "CTRL1234", "ed25519-key"),
        allowed_requester_ids=("@person:example.org",),
        allowed_agent_names=("mind",),
        allowed_app_ids=(),
        capture=NativeCaptureConfig(),
        browser=NativeBrowserConfig(enabled={browser_enabled!r}),
        files=NativeFilesConfig((Path({str(empty_selected_root)!r}),)),
        shell=NativeShellConfig(enabled=True),
    )
    session = await start_desktop_bridge_session(
        config,
        DesktopMatrixSession("https://matrix.example.org", "@me:example.org", "LOCAL", "secret"),
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path({str(tmp_path / "config.yaml")!r}),
            storage_path=Path({str(tmp_path)!r}),
        ),
        http_headers=None,
        deps=offline_session_deps(FakeMatrixOwner()),
    )
    try:
        assert session.live is True
        assert (session.browser is not None) is {browser_enabled!r}
        assert sys.modules["playwright"] is None
    finally:
        await session.close()


asyncio.run(main())
"""
    repo_root = Path(__file__).resolve().parents[1]
    proc_env = {**os.environ, "PYTHONPATH": f"{repo_root / 'src'}{os.pathsep}{repo_root}"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=proc_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


@pytest.mark.asyncio
async def test_start_session_filters_protected_security_apps_from_provider_and_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Protected macOS security bundle IDs are stripped before constructing GUI provider and bridge policy."""
    gui_provider = Mock(return_value=FakeProvider())
    monkeypatch.setattr("mindroom.desktop.bridge_session.PyAutoGuiDesktopProvider", gui_provider)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ManualBridge)
    owner = FakeMatrixOwner()
    config = _config(apps=("com.apple.TextEdit", "com.apple.keychainaccess", "com.apple.SecurityAgent"))
    session = await start_desktop_bridge_session(
        config,
        SAVED_SESSION,
        runtime_paths=runtime_paths(tmp_path),
        http_headers=None,
        deps=offline_session_deps(owner),
    )
    try:
        assert gui_provider.call_args.kwargs["allowed_app_ids"] == frozenset({"com.apple.TextEdit"})
        assert session.bridge.policy.allowed_app_ids == frozenset({"com.apple.TextEdit"})
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_bridge_session_degrades_browser_extension_when_relay_socket_is_occupied(
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another active extension relay socket degrades only extension mode instead of crashing the whole bridge."""
    import tempfile  # noqa: PLC0415

    from mindroom.desktop.browser_contract import PlaywrightBrowserError  # noqa: PLC0415
    from mindroom.desktop.browser_extension_hub import BrowserExtensionHub  # noqa: PLC0415
    from mindroom.desktop.session import DesktopMatrixSession  # noqa: PLC0415

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-occ-") as sock_dir:
        occupied_socket = Path(sock_dir) / "relay.sock"
        existing_hub = BrowserExtensionHub(socket_path=occupied_socket)
        await existing_hub.start()
        try:
            monkeypatch.setenv("MINDROOM_BROWSER_RELAY_SOCKET", str(occupied_socket))
            paths = runtime_paths(tmp_path)
            session = await start_desktop_bridge_session(
                _config(empty_selected_root, browser=True, shell=False),
                DesktopMatrixSession("https://matrix.example.org", "@me:example.org", "LOCAL", "secret"),
                runtime_paths=paths,
                http_headers=None,
                deps=offline_session_deps(FakeMatrixOwner()),
            )
            try:
                assert session.live is True
                assert session.browser is not None
                with pytest.raises(PlaywrightBrowserError, match="Failed to start browser extension relay hub"):
                    await session.browser.execute("start", {})
            finally:
                await session.close()
        finally:
            await existing_hub.stop()
