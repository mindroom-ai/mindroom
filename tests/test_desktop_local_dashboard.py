"""The native dashboard handoff reads local credentials without exposing them in status."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING
from unittest.mock import Mock
from uuid import uuid4

import pytest

from mindroom.constants import resolve_runtime_paths
from mindroom.desktop import local_dashboard
from mindroom.desktop.native_host import _NativeDesktopHost, _serve_native_stream
from mindroom.desktop.native_protocol import (
    NATIVE_PROTOCOL_VERSION,
    NativeProtocolError,
    NativeRequest,
    parse_native_request,
)
from mindroom.desktop.overlay import OverlayHost
from mindroom.services.config import ServiceStatus
from mindroom.services.launchd import manager as launchd_manager

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_REUSE_PORT_LISTENER = (
    "import socket, sys\n"
    "listener = socket.socket()\n"
    "listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)\n"
    "listener.bind(('127.0.0.1', int(sys.argv[1])))\n"
    "listener.listen()\n"
    "print(flush=True)\n"
    "sys.stdin.read()\n"
)


@contextmanager
def _foreign_listener(port: int) -> Iterator[None]:
    """Listen on the port from another same-user process that is not the service's child."""
    process = subprocess.Popen(
        [sys.executable, "-c", _REUSE_PORT_LISTENER, str(port)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    process.stdout.readline()
    try:
        yield
    finally:
        process.stdin.close()
        process.wait(timeout=5)


@pytest.mark.asyncio
async def test_dashboard_key_reaches_only_a_port_that_the_mindroom_service_alone_listens_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another program on the dashboard port, alone or beside the service, must never receive the API key."""
    lsof = shutil.which("lsof", path=f"{os.environ.get('PATH', '')}{os.pathsep}/usr/sbin")
    if lsof is None:
        pytest.skip("lsof is unavailable")
    monkeypatch.setattr(local_dashboard, "_LSOF", lsof)
    # This test process plays the service's runtime child; its parent plays the launchd job.
    service = ServiceStatus(installed=True, running=True, pid=os.getppid())
    monkeypatch.setattr(
        local_dashboard,
        "launchd_manager",
        launchd_manager._replace(get_service_status=lambda: service),
    )
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MINDROOM_URL": f"http://127.0.0.1:{port}", "MINDROOM_API_KEY": "service-only-key"},
    )
    host = _NativeDesktopHost(paths, helper_version="test")
    request = NativeRequest(str(uuid4()), "dashboard_configuration", {})

    assert await host.handle(request) == {"url": f"http://127.0.0.1:{port}", "api_key": "service-only-key"}
    refused = []
    with _foreign_listener(port):
        with pytest.raises(NativeProtocolError) as beside_service:
            await host.handle(request)
        refused.append(beside_service.value)
        listener.close()
        with pytest.raises(NativeProtocolError) as alone:
            await host.handle(request)
        refused.append(alone.value)
    with pytest.raises(NativeProtocolError) as unbound:
        await host.handle(request)
    refused.append(unbound.value)

    assert {error.code for error in refused} == {"dashboard_unavailable"}
    assert all("service-only-key" not in str(error) for error in refused)


def test_dashboard_withholds_credentials_when_launchctl_times_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unknown service state cannot authorize sending a key to a local listener."""
    plist = tmp_path / "installed.plist"
    plist.touch()
    monkeypatch.setattr("mindroom.services.launchd._get_plist_path", lambda: plist)
    run = Mock(side_effect=subprocess.TimeoutExpired("launchctl", 5))
    monkeypatch.setattr(subprocess, "run", run)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={"MINDROOM_API_KEY": "test-key"})

    with pytest.raises(NativeProtocolError) as caught:
        local_dashboard.local_dashboard_configuration(paths)

    assert caught.value.code == "dashboard_unavailable"
    assert "test-key" not in str(caught.value)
    run.assert_called_once()
    assert run.call_args.args[0][:2] == ["launchctl", "print"]


@pytest.mark.asyncio
async def test_dashboard_reads_and_refreshes_config_adjacent_env_without_pairing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running helper must pick up edited credentials, without including them in normal status."""
    monkeypatch.setattr(local_dashboard, "_service_owns_port", lambda _port: True)
    env = tmp_path / ".env"
    env.write_text('MINDROOM_API_KEY="test-first-key"\nMINDROOM_URL=http://localhost:8877\n')
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    host = _NativeDesktopHost(paths, helper_version="test")
    request = NativeRequest(str(uuid4()), "dashboard_configuration", {})
    assert await host.handle(request) == {"url": "http://127.0.0.1:8877", "api_key": "test-first-key"}
    env.write_text("MINDROOM_API_KEY='test-rotated-key'\n")
    assert await host.handle(request) == {"url": "http://127.0.0.1:8765", "api_key": "test-rotated-key"}
    assert "test-first-key" not in json.dumps(host.status())
    assert "test-rotated-key" not in json.dumps(host.status())


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://127.0.0.1.example.com",
        "file:///etc/passwd",
        "http://user:secret@127.0.0.1",
        "http://127.0.0.1?api_key=secret",
        "http://127.0.0.1/#secret",
        "http://127.0.0.1/remote",
        "http://127.0.0.1:bad",
        "http://127.0.0.1:0",
        "http://127.0.0.1\n.example.com",
    ],
)
@pytest.mark.asyncio
async def test_dashboard_rejects_nonlocal_or_ambiguous_destination(tmp_path: Path, url: str) -> None:
    """Configuration cannot direct the local key to another server or hide credentials in a URL."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={
            "MINDROOM_URL": url,
            "MINDROOM_API_KEY": "do-not-echo-this-key",
        },
    )
    host = _NativeDesktopHost(paths, helper_version="test")
    with pytest.raises(NativeProtocolError) as caught:
        await host.handle(NativeRequest(str(uuid4()), "dashboard_configuration", {}))
    assert caught.value.code == "dashboard_configuration_invalid"
    assert "do-not-echo-this-key" not in str(caught.value)
    assert "secret" not in str(caught.value)


@pytest.mark.asyncio
async def test_dashboard_supports_no_key_and_ipv6(tmp_path: Path) -> None:
    """An open local dashboard needs no synthetic credential."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={
            "MINDROOM_URL": "http://[::1]:8877/",
        },
    )
    result = await _NativeDesktopHost(paths, helper_version="test").handle(
        NativeRequest(str(uuid4()), "dashboard_configuration", {}),
    )
    assert result == {"url": "http://[::1]:8877", "api_key": None}


def test_dashboard_request_is_only_a_native_protocol_action() -> None:
    """The desktop device's private parent pipe accepts the dashboard action."""
    raw = {
        "v": NATIVE_PROTOCOL_VERSION,
        "request_id": str(uuid4()),
        "action": "dashboard_configuration",
        "parameters": {},
    }
    assert parse_native_request(json.dumps(raw).encode()).action == "dashboard_configuration"


@pytest.mark.asyncio
async def test_dashboard_configuration_does_not_wait_for_lifecycle_lock(tmp_path: Path) -> None:
    """A slow login or bridge start must not delay this local config read."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    host = _NativeDesktopHost(paths, helper_version="test")
    await host._setup_lock.acquire()
    try:
        result = await asyncio.wait_for(
            host.handle(NativeRequest(str(uuid4()), "dashboard_configuration", {})),
            timeout=0.1,
        )
    finally:
        host._setup_lock.release()
    assert result == {"url": "http://127.0.0.1:8765", "api_key": None}


@pytest.mark.asyncio
async def test_dashboard_port_check_keeps_the_helper_loop_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The port-owner check runs subprocesses, so the bridge tasks on the helper's loop must keep running meanwhile."""
    loop_ran = threading.Event()
    monkeypatch.setattr(local_dashboard, "_service_owns_port", lambda _port: loop_ran.wait(timeout=5))
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={"MINDROOM_API_KEY": "test-key"})
    host = _NativeDesktopHost(paths, helper_version="test")

    async def bridge_work() -> None:
        await asyncio.sleep(0)
        loop_ran.set()

    bridge_task = asyncio.create_task(bridge_work())
    result = await host.handle(NativeRequest(str(uuid4()), "dashboard_configuration", {}))
    await bridge_task
    assert result == {"url": "http://127.0.0.1:8765", "api_key": "test-key"}


def test_dashboard_configuration_bypasses_saturated_regular_stdio_lane() -> None:
    """Four waiting regular requests must not make the dashboard handoff busy."""

    class SaturatedHost:
        def __init__(self) -> None:
            self.release = asyncio.Event()
            self._overlays = OverlayHost()

        def hello(self) -> dict[str, object]:
            return {"v": NATIVE_PROTOCOL_VERSION, "type": "hello"}

        def status(self) -> dict[str, object]:
            return {}

        async def handle(self, request: NativeRequest) -> dict[str, object]:
            if request.action == "dashboard_configuration":
                self.release.set()
                return {"url": "http://127.0.0.1:8765", "api_key": None}
            await self.release.wait()
            return {}

        def _add_status_change_listener(self, _callback: object) -> object:
            return lambda: None

        async def _start_extension_hub(self) -> None:
            return None

        async def shutdown(self) -> None:
            self.release.set()

    requests = [NativeRequest(str(uuid4()), "login", {}) for _ in range(5)]
    dashboard_request = NativeRequest(str(uuid4()), "dashboard_configuration", {})
    requests.append(dashboard_request)
    records = b"".join(
        json.dumps(
            {
                "v": NATIVE_PROTOCOL_VERSION,
                "request_id": request.request_id,
                "action": request.action,
                "parameters": {},
            },
        ).encode()
        + b"\n"
        for request in requests
    )
    output = io.BytesIO()
    asyncio.run(_serve_native_stream(SaturatedHost(), input_stream=io.BytesIO(records), output_stream=output))  # type: ignore[arg-type]
    responses = {
        message["request_id"]: message
        for line in output.getvalue().splitlines()
        if (message := json.loads(line)).get("type") == "response"
    }
    assert responses[dashboard_request.request_id]["result"] == {"url": "http://127.0.0.1:8765", "api_key": None}
    assert sum(response.get("error", {}).get("code") == "busy" for response in responses.values()) == 1


@pytest.mark.asyncio
async def test_dashboard_one_shot_caller_gets_reply_after_closing_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal EOF starts shutdown immediately without discarding a slow dashboard response."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={"MINDROOM_API_KEY": "test-key"})
    host = _NativeDesktopHost(paths, helper_version="test")
    shutdown = host.shutdown
    shutdown_started = asyncio.Event()
    release_port_check = threading.Event()

    async def notify_shutdown() -> None:
        shutdown_started.set()
        await shutdown()

    monkeypatch.setattr(host, "shutdown", notify_shutdown)
    monkeypatch.setattr(local_dashboard, "_service_owns_port", lambda _port: release_port_check.wait(timeout=3))
    request = {"v": 1, "request_id": str(uuid4()), "action": "dashboard_configuration", "parameters": {}}
    output = io.BytesIO()
    serving = asyncio.create_task(
        _serve_native_stream(host, input_stream=io.BytesIO(json.dumps(request).encode() + b"\n"), output_stream=output),
    )
    try:
        await asyncio.wait_for(shutdown_started.wait(), timeout=2)
        assert not serving.done()
    finally:
        release_port_check.set()
        await serving

    responses = [msg for line in output.getvalue().splitlines() if (msg := json.loads(line))["type"] == "response"]
    assert responses == [
        {
            "v": 1,
            "type": "response",
            "request_id": request["request_id"],
            "ok": True,
            "result": {"url": "http://127.0.0.1:8765", "api_key": "test-key"},
        },
    ]
