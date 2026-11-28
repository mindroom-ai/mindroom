"""Exercise the actual bubblewrap and Seatbelt launchers, not substitutes."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.shell import local_sandbox
from mindroom.shell.local_sandbox import (
    LocalSandboxError,
    LocalSandboxMode,
    LocalSandboxNetwork,
    LocalSandboxPolicy,
    local_sandbox_environment,
    probe_local_sandbox,
)
from mindroom.shell.registry import ProcessRegistry
from mindroom.shell.runner import run_foreground
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.toolkits import toolkit_function

if TYPE_CHECKING:
    from mindroom.shell.runner import ShellRunResult

pytestmark = pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="local OS sandbox is POSIX-only")


@pytest.fixture(scope="module")
def real_backend() -> None:
    """Run on hosts with a working backend; CI without user namespaces can still run the policy tests."""
    try:
        probe_local_sandbox()
    except LocalSandboxError as exc:
        if os.environ.get("MINDROOM_TEST_REQUIRE_LOCAL_SANDBOX") == "1":
            pytest.fail(str(exc))
        pytest.skip(str(exc))


@pytest.fixture
def policy(tmp_path: Path) -> LocalSandboxPolicy:
    """Real temporary mounts that do not contain any host account data."""
    home, storage, config = (tmp_path / name for name in ("home", "storage", "config"))
    workspace = storage / "agents" / "current" / "workspace"
    for path in (home, config, workspace):
        path.mkdir(parents=True)
    return LocalSandboxPolicy(
        mode="workspace_write",
        network="off",
        host_home=home,
        storage_root=storage,
        workspace=workspace,
        config_dir=config,
    )


async def _run(policy: LocalSandboxPolicy, code: str, *args: str) -> ShellRunResult:
    return await run_foreground(
        argv=[str(Path(sys.executable).resolve()), "-I", "-c", code, *args],
        env=local_sandbox_environment(os.environ, policy=policy, extra_env_passthrough=None, path_prepend=()),
        sandbox=policy,
        cwd=None,
        tail=100,
        timeout=10,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("mode", ["read_only", "workspace_write"])
async def test_filesystem(policy: LocalSandboxPolicy, mode: LocalSandboxMode, tmp_path: Path) -> None:
    """RO/RW workspace, per-call temporary storage, RO/RW shares, and nested deny masks."""
    ro, rw = tmp_path / "shared-ro", tmp_path / "shared-rw"
    ro.mkdir()
    rw.mkdir()
    denied = (
        policy.host_home / ".ssh" / "identity",
        policy.host_home / ".aws" / "credentials",
        policy.host_home / ".config" / "account",
        policy.config_dir / ".env",
        policy.storage_root / "agents" / "sibling" / "workspace" / "private",
        policy.workspace / "nested-private" / "secret",
        policy.workspace / "denied-file",
    )
    for path in denied:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic secret")
    (policy.workspace / "existing").write_text("visible")
    policy = replace(
        policy,
        mode=mode,
        shared_roots=((ro, False), (rw, True)),
        deny_paths=(denied[-2].parent, denied[-1]),
    )
    result = await _run(
        policy,
        """
import os, pathlib, sys, tempfile
mode, ro, rw, *denied = sys.argv[1:]
assert pathlib.Path('existing').read_text() == 'visible'
assert pathlib.Path(os.environ['MINDROOM_AGENT_WORKSPACE']) == pathlib.Path.cwd()
for path in [pathlib.Path('written'), pathlib.Path(ro) / 'written', pathlib.Path(rw) / 'written']:
    try:
        path.write_text('new')
    except OSError:
        assert path.parent == pathlib.Path(ro) or (path.parent == pathlib.Path('.') and mode == 'read_only')
    else:
        assert path.parent == pathlib.Path(rw) or (path.parent == pathlib.Path('.') and mode == 'workspace_write')
for name in denied:
    try:
        assert 'synthetic secret' not in pathlib.Path(name).read_text()
    except (FileNotFoundError, PermissionError):
        pass
with tempfile.TemporaryFile() as f:
    f.write(b'private')
assert os.environ['HOME'] == (os.environ['TMPDIR'] if mode == 'read_only' else str(pathlib.Path.cwd()))
print(os.environ['TMPDIR'])
""",
        mode,
        str(ro),
        str(rw),
        *map(str, denied),
    )
    assert not result.failed, result.message
    assert (policy.workspace / "written").exists() == (mode == "workspace_write")
    assert not (ro / "written").exists()
    assert (rw / "written").exists()


class _Proxy(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.headers.get("Proxy-Authorization") != "Basic ZmFrZS10b2tlbjpzZWNyZXQ=":
            self.send_error(407)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"proxied")


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("network", ["off", "broker_only", "full"])
async def test_network(policy: LocalSandboxPolicy, network: LocalSandboxNetwork) -> None:
    """Only broker_only reaches exactly one approved host endpoint; off has no host network."""
    with ThreadingHTTPServer(("127.0.0.1", 0), _Proxy) as proxy, ThreadingHTTPServer(("127.0.0.1", 0), _Proxy) as other:
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        ca = policy.storage_root / "egress_broker" / "primary_ca" / "test.pem"
        ca.parent.mkdir(parents=True)
        ca.write_text("public test certificate")
        proxy_url = f"http://fake-token:secret@127.0.0.1:{proxy.server_port}"
        policy = replace(
            policy,
            network=network,
            broker_env={
                "HTTPS_PROXY": proxy_url,
                "http_proxy": proxy_url,
                "SSL_CERT_FILE": str(ca),
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.proxy",
                "GIT_CONFIG_VALUE_0": proxy_url,
            },
        )
        try:
            result = await _run(
                policy,
                """
import http.client, os, pathlib, socket, sys
from urllib.parse import urlsplit
mode, proxy_port, other_port = sys.argv[1:]
for port, allowed in [(proxy_port, mode == 'full' or (mode == 'broker_only' and sys.platform == 'darwin')),
                      (other_port, mode == 'full')]:
    try:
        with socket.create_connection(('127.0.0.1', int(port)), timeout=.5):
            assert allowed, f'unexpected host TCP connection to {port}'
    except OSError:
        assert not allowed, f'could not reach allowed port {port}'
if mode != 'full':
    try:
        with socket.create_connection(('192.0.2.1', 80), timeout=.25):
            raise AssertionError('external connection unexpectedly succeeded')
    except OSError:
        pass
if mode == 'off':
    assert 'HTTPS_PROXY' not in os.environ and 'SSL_CERT_FILE' not in os.environ
else:
    assert os.environ['HTTPS_PROXY'] == os.environ['http_proxy'] == os.environ['GIT_CONFIG_VALUE_0']
    url = urlsplit(os.environ['HTTPS_PROXY'])
    assert url.username == 'fake-token' and url.password == 'secret'
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=2)
    conn.request('GET', 'http://sandbox-test.invalid/', headers={'Proxy-Authorization': 'Basic ZmFrZS10b2tlbjpzZWNyZXQ='})
    assert conn.getresponse().read() == b'proxied'
    ca = pathlib.Path(os.environ['SSL_CERT_FILE'])
    assert ca.read_text() == 'public test certificate'
    try:
        ca.write_text('changed')
    except OSError:
        pass
    else:
        raise AssertionError('broker CA was writable')
""",
                network,
                str(proxy.server_port),
                str(other.server_port),
            )
            assert not result.failed, result.message
        finally:
            proxy.shutdown()
            thread.join(timeout=2)
    assert ca.read_text() == "public test certificate"


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.skipif(sys.platform != "linux", reason="PID namespaces are Linux-only")
async def test_pid_namespace_hides_the_parent(policy: LocalSandboxPolicy) -> None:
    """A sandbox process cannot read its pytest parent's environment."""
    result = await _run(
        policy,
        """
import pathlib, sys
assert not pathlib.Path('/proc', sys.argv[1], 'environ').exists()
""",
        str(os.getpid()),
    )
    assert not result.failed, result.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("stop", ["timeout", "cancel", "registry", "natural"])
async def test_process_lifecycle_removes_private_stage(policy: LocalSandboxPolicy, stop: str) -> None:
    """Wait for command startup, then exercise each process owner's cleanup path."""
    # This exercises both the private temp directory and, on Linux, the relay's socket and listener.
    policy = replace(policy, network="broker_only", broker_env={"HTTPS_PROXY": "http://127.0.0.1:12345"})
    ready = policy.workspace / "ready"
    code = """
import os, pathlib, subprocess, sys, time
if sys.argv[1] != 'natural':
    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])
pathlib.Path('ready').write_text(os.environ['TMPDIR'])
if sys.argv[1] != 'natural':
    time.sleep(20)
"""

    async def until_started() -> None:
        async with asyncio.timeout(5):
            while not ready.exists():  # noqa: ASYNC110 - readiness is signaled by an external process.
                await asyncio.sleep(0.01)

    argv = [str(Path(sys.executable).resolve()), "-I", "-c", code, stop]
    child = local_sandbox_environment(os.environ, policy=policy, extra_env_passthrough=None, path_prepend=())
    if stop == "registry":
        registry = ProcessRegistry()
        try:
            result = await registry.run_or_background(
                namespace="test",
                timeout=0,
                argv=argv,
                env=child,
                sandbox=policy,
                cwd=None,
                tail=100,
            )
            assert result.handle is not None, result.message
            await until_started()
        finally:
            await registry.close()
    else:
        async with asyncio.TaskGroup() as group:
            task = group.create_task(
                run_foreground(
                    timeout=1 if stop == "timeout" else 8,
                    argv=argv,
                    env=child,
                    sandbox=policy,
                    cwd=None,
                    tail=100,
                ),
            )
            if stop == "cancel":
                await until_started()
                task.cancel()
        if stop == "timeout":
            assert task.result().timed_out, task.result().message
        if stop == "natural":
            assert not task.result().failed, task.result().message
    stage = Path(ready.read_text()).parent
    assert not stage.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [FileNotFoundError("missing backend"), RuntimeError("probe failed")])
async def test_backend_unavailable_never_runs_unsandboxed(
    policy: LocalSandboxPolicy,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
) -> None:
    """A sandbox setup error is not a command exit status, and the actual payload never starts."""

    def unavailable() -> tuple[str, bool]:
        raise failure

    monkeypatch.setattr(local_sandbox, "_probe_backend", unavailable)
    marker = policy.workspace / "must-not-run"
    result = await _run(policy, "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()", str(marker))
    assert result.execution_error
    assert result.return_code is None
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
async def test_read_only_does_not_write_from_parent(policy: LocalSandboxPolicy) -> None:
    """Both explicit redirects and automatic result saving must honor the command's read-only workspace."""
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={"HOME": str(policy.host_home), "PATH": os.environ["PATH"]},
    )
    toolkit = get_tool_by_name(
        "shell",
        paths,
        tools=builtin_tool_registry(),
        worker_target=None,
        runs_in_worker=False,
        runtime_config=Config.model_validate({"defaults": {"allow_shell_without_worker": True}}),
        tool_config_overrides={"local_sandbox": "read_only"},
        tool_init_overrides={"base_dir": policy.workspace},
        tool_output_workspace_root=policy.workspace,
        tool_output_auto_save_threshold_bytes=32,
    )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    command = [str(Path(sys.executable).resolve()), "-I", "-c", "print('output' * 10000)"]
    refused = await function.entrypoint(args=command, mindroom_output_path="refused.txt")
    assert isinstance(refused, ToolOutcome)
    assert "read_only mode" in refused.content
    output = await function.entrypoint(args=command)
    assert isinstance(output, str)
    assert "outputoutput" in output
    assert not list(policy.workspace.iterdir())
