"""Exercise the actual bubblewrap and Seatbelt launchers, not substitutes."""

from __future__ import annotations

import asyncio
import errno
import os
import resource
import socket
import subprocess
import sys
import threading
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths, resolve_session_state_root
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.shell import _bwrap, _seatbelt, runner
from mindroom.shell.environment import sandbox_command_environment
from mindroom.shell.local_sandbox import (
    LocalSandboxError,
    LocalSandboxMode,
    LocalSandboxNetwork,
    LocalSandboxPolicy,
    PreparedLocalSandbox,
    _probe_local_sandbox,
    local_sandbox_launch_settings,
    prepare_local_sandbox,
)
from mindroom.shell.runner import run_foreground
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import tool_workdir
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
        _probe_local_sandbox()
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
        env=sandbox_command_environment(
            os.environ,
            workspace=policy.workspace,
            workspace_writable=policy.mode == "workspace_write",
            full_network=policy.network == "full",
            extra_env_passthrough=None,
            path_prepend=(),
        ),
        sandbox=policy,
        cwd=None,
        tail=100,
        timeout=10,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
async def test_shell_runs_python_without_host_python_environment(
    policy: LocalSandboxPolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sandboxed shell can start Python normally without inheriting the host Python settings."""
    monkeypatch.setenv("VIRTUAL_ENV", str(policy.host_home / ".mindroom-chat" / ".venv"))
    monkeypatch.setenv("PYTHONPATH", str(policy.host_home / "python"))
    code = "import os; assert 'VIRTUAL_ENV' not in os.environ; assert 'PYTHONPATH' not in os.environ"
    result = await run_foreground(
        argv=["/bin/sh", "-c", 'exec "$@"', "sh", str(Path(sys.executable).resolve()), "-c", code],
        env=sandbox_command_environment(
            os.environ,
            workspace=policy.workspace,
            workspace_writable=True,
            full_network=False,
            extra_env_passthrough="VIRTUAL_*, PYTHONPATH*",
            path_prepend=(),
        ),
        sandbox=policy,
        cwd=None,
        tail=100,
        timeout=10,
    )
    assert not result.failed, result.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("mode", ["read_only", "workspace_write"])
async def test_filesystem(policy: LocalSandboxPolicy, mode: LocalSandboxMode, tmp_path: Path) -> None:
    """RO/RW workspace, per-call temporary storage, RO/RW shares, and runtime secrets outside the grants."""
    ro, rw = tmp_path / "shared-ro", tmp_path / "shared-rw"
    ro.mkdir()
    rw.mkdir()
    denied = (
        policy.host_home / ".ssh" / "identity",
        policy.host_home / ".aws" / "credentials",
        policy.host_home / ".config" / "account",
        policy.config_dir / ".env",
        policy.storage_root / "agents" / "sibling" / "workspace" / "private",
    )
    for path in denied:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic secret")
    (policy.workspace / "existing").write_text("visible")
    policy = replace(
        policy,
        mode=mode,
        shared_roots=((ro, False), (rw, True)),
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
@pytest.mark.parametrize("stop", ["timeout", "cancel", "natural"])
async def test_process_lifecycle_removes_private_stage(policy: LocalSandboxPolicy, stop: str) -> None:
    """Wait for command startup, then exercise each process owner's cleanup path."""
    # This exercises both the private temp directory and, on Linux, the relay's socket and listener.
    policy = replace(policy, network="broker_only", broker_env={"HTTPS_PROXY": "http://127.0.0.1:12345"})
    ready = policy.workspace / "ready"
    code = """
import os, pathlib, subprocess, sys, time
if sys.argv[1] != 'natural':
    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])
tmp_ready = pathlib.Path('ready.tmp')
tmp_ready.write_text(os.environ['TMPDIR'])
tmp_ready.replace('ready')
if sys.argv[1] != 'natural':
    time.sleep(20)
"""

    async def until_started() -> None:
        async with asyncio.timeout(5):
            while not ready.exists():  # noqa: ASYNC110 - readiness is signaled by an external process.
                await asyncio.sleep(0.01)

    argv = [str(Path(sys.executable).resolve()), "-I", "-c", code, stop]
    child = sandbox_command_environment(
        os.environ,
        workspace=policy.workspace,
        workspace_writable=True,
        full_network=False,
        extra_env_passthrough=None,
        path_prepend=(),
    )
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

    monkeypatch.setattr(_bwrap if sys.platform == "linux" else _seatbelt, "probe", unavailable)
    marker = policy.workspace / "must-not-run"
    result = await _run(policy, "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()", str(marker))
    assert result.execution_error
    assert result.not_started
    assert result.return_code is None
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("session_root", ["storage", ".", " \t "], ids=["storage-root", "hidden-parent", "blank"])
async def test_read_only_does_not_write_from_parent(policy: LocalSandboxPolicy, session_root: str) -> None:
    """Normal workspaces remain usable without letting the primary save output in read-only mode."""
    build = policy.workspace / "build"
    build.mkdir()
    paths = resolve_runtime_paths(
        config_path=policy.storage_root.parent / "config.yaml",
        storage_path=policy.storage_root,
        process_env={"HOME": str(policy.host_home), "PATH": os.environ["PATH"], SESSION_STORAGE_PATH_ENV: session_root},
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
    code = "import os; assert os.environ['HOME'] == os.environ['TMPDIR']; print('output' * 10000); print(os.getcwd())"
    command = [str(Path(sys.executable).resolve()), "-I", "-c", code]
    refused = await function.entrypoint(args=command, mindroom_output_path="refused.txt")
    assert isinstance(refused, ToolOutcome)
    assert "read_only mode" in refused.content
    output = await function.entrypoint(args=command, workdir="~/build")
    assert isinstance(output, str)
    assert "outputoutput" in output
    assert output.endswith(f"\n{build.resolve()}")
    assert list(policy.workspace.iterdir()) == [build]
    assert not list(build.iterdir())


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("layout", ["desktop", "chat", "private", "xdg"])
async def test_system_parent_hides_runtime_state_except_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    """Use a disposable system RO parent instead of writing fixtures into the real /opt or /usr/local."""
    system = tmp_path / "system"
    backend = _bwrap if sys.platform == "linux" else _seatbelt
    monkeypatch.setattr(backend, "_SYSTEM", (*backend._SYSTEM, str(system)))
    home = system / "home"
    config = {
        "desktop": home / ".mindroom",
        "chat": home / ".mindroom-chat" / "config",
        "private": system / "install" / "config",
        "xdg": home / ".config" / "mindroom",
    }[layout]
    # Chat and private layouts keep storage outside the config dir; the desktop layout nests it.
    storage = (config if layout == "desktop" else config.parent) / "mindroom_data"
    workspace = storage / ("private_instances/scope/my_data" if layout == "private" else "agents/a/workspace")
    workspace.mkdir(parents=True)
    config.mkdir(parents=True, exist_ok=True)
    home.mkdir(exist_ok=True)
    (workspace / "visible").write_text("workspace")
    sentinel = system / "sentinel"
    sentinel.write_text("system")
    denied = [storage / "matrix_state.yaml", config / "mindroom.db", storage / "encryption_keys" / "key"]
    if layout == "chat":
        denied.append(home / ".mindroom-chat" / "settings")
    if layout == "private":
        denied.append(storage / "private_instances" / "sibling" / "my_data" / "file")
    for item in denied:
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text("synthetic secret")
    policy = LocalSandboxPolicy(
        mode="workspace_write",
        network="off",
        workspace=workspace,
        host_home=home,
        storage_root=storage,
        config_dir=config,
    )
    result = await _run(
        policy,
        """
import pathlib, sys
assert pathlib.Path(sys.argv[1]).read_text() == 'system'
assert pathlib.Path('visible').read_text() == 'workspace'
pathlib.Path('created').touch()
for item in map(pathlib.Path, sys.argv[2:]):
    try:
        item.read_bytes()
    except (FileNotFoundError, PermissionError):
        pass
    else:
        raise AssertionError(f'host state was readable: {item.name}')
""",
        str(sentinel),
        *map(str, denied),
    )
    assert not result.failed, result.message
    assert (workspace / "created").is_file()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("saved_output", ["missing", "external_symlink", "directory"])
async def test_thread_shell_does_not_mount_saved_outputs_outside_workspace(
    policy: LocalSandboxPolicy,
    tmp_path: Path,
    saved_output: str,
) -> None:
    """The real metadata builder supplies these roots; only an existing workspace child is mounted RO."""
    workdir = tmp_path / "thread-workdir"
    workdir.mkdir()
    outputs = policy.workspace / "mindroom_tool_outputs"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").touch()
    if saved_output == "external_symlink":
        outputs.symlink_to(outside, target_is_directory=True)
    elif saved_output == "directory":
        outputs.mkdir()
        (outputs / "saved").touch()
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={"HOME": str(policy.host_home), "PATH": os.environ["PATH"]},
    )
    with tool_workdir(workdir):
        toolkit = get_tool_by_name(
            "shell",
            paths,
            tools=builtin_tool_registry(),
            worker_target=None,
            runs_in_worker=False,
            runtime_config=Config.model_validate({"defaults": {"allow_shell_without_worker": True}}),
            tool_config_overrides={"local_sandbox": "workspace_write"},
            tool_init_overrides={"base_dir": workdir},
            tool_output_workspace_root=policy.workspace,
        )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    payload = """
import pathlib, sys
outputs, outside = map(pathlib.Path, sys.argv[1:3])
for root in (outside, outputs):
    try:
        (root / 'secret').read_bytes()
    except (FileNotFoundError, PermissionError):
        pass
    else:
        raise AssertionError('a saved output symlink exposed an external file')
if sys.argv[3] == 'directory':
    assert (outputs / 'saved').is_file()
    try:
        (outputs / 'written').touch()
    except OSError:
        pass
    else:
        raise AssertionError('saved outputs should be read-only')
pathlib.Path('started').touch()
"""
    result = await function.entrypoint(
        args=[str(Path(sys.executable).resolve()), "-I", "-c", payload, str(outputs), str(outside), saved_output],
    )
    assert isinstance(result, str), result
    assert (workdir / "started").is_file()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt-specific network policy")
async def test_seatbelt_full_permits_loopback_tcp_but_not_host_unix_sockets(policy: LocalSandboxPolicy) -> None:
    """Exercise IP and filesystem sockets without depending on a public DNS or network."""
    location = policy.workspace / "host.sock"
    # Bind using a short relative address: Darwin sockaddr_un has a 104-byte pathname limit.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener, socket.socket() as tcp:
        tcp.bind(("127.0.0.1", 0))
        tcp.listen(1)
        saved = Path.cwd()
        os.chdir(policy.workspace)
        try:
            listener.bind("host.sock")
        finally:
            os.chdir(saved)
        listener.listen(1)
        assert location.is_socket()
        result = await _run(
            replace(policy, network="full"),
            """
import socket, sys
with socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=2):
    pass
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
    try:
        sock.connect('host.sock')
    except PermissionError:
        pass
    else:
        raise AssertionError('full network exposed a host Unix socket')
""",
            str(tcp.getsockname()[1]),
        )
    assert not result.failed, result.message


class _LargeProxyResponse(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        for _ in range(128):
            self.wfile.write(b"a" * 65536)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.skipif(sys.platform != "linux", reason="only Linux relays broker connections")
@pytest.mark.parametrize("reserved_fds", [0, 1024], ids=["ordinary-fds", "high-fds"])
async def test_broker_relay_allows_a_slow_reader(policy: LocalSandboxPolicy, reserved_fds: int) -> None:
    """Pause consumption while a large response fills the relay's buffers, including above FD_SETSIZE."""
    if reserved_fds and 0 <= resource.getrlimit(resource.RLIMIT_NOFILE)[0] < reserved_fds + 64:
        pytest.skip("requires a file descriptor limit above FD_SETSIZE")
    with ExitStack() as resources:
        for _ in range(reserved_fds):
            resources.enter_context(Path(os.devnull).open("rb"))  # noqa: ASYNC230 - /dev/null only.
        proxy = resources.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), _LargeProxyResponse))
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            policy = replace(
                policy,
                network="broker_only",
                broker_env={"HTTPS_PROXY": f"http://127.0.0.1:{proxy.server_port}"},
            )
            result = await _run(
                policy,
                """
import http.client, os, time
from urllib.parse import urlsplit
url = urlsplit(os.environ['HTTPS_PROXY'])
client = http.client.HTTPConnection(url.hostname, url.port, timeout=6)
client.request('GET', 'http://sandbox-test.invalid/')
time.sleep(2.4)
assert len(client.getresponse().read()) == 8 * 1024 * 1024
""",
            )
        finally:
            proxy.shutdown()
            thread.join(timeout=2)
    assert not result.failed, result.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
async def test_private_runtime_files_are_hidden_on_a_readable_system_mount(
    policy: LocalSandboxPolicy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hide private files without masking public certificates or required devices."""
    system = tmp_path / "system"
    system.mkdir()
    backend = _bwrap if sys.platform == "linux" else _seatbelt
    monkeypatch.setattr(backend, "_SYSTEM", (*backend._SYSTEM, str(system)))
    token = system / "token"
    alias = system / "token-link"
    dotenv_token = system / "token-from-dotenv"
    public = system / "public-ca.pem"
    for path in (token, dotenv_token):
        path.write_text("test-only credential")
    alias.symlink_to(token.name)
    public.write_text("public")
    (policy.config_dir / ".env").write_text("MATRIX_APPSERVICE_TOKEN_FILE=../system/token-from-dotenv\n")
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={
            "MATRIX_APPSERVICE_TOKEN_FILE": str(alias),
            "PIP_CONFIG_FILE": "/dev/null",
            "SSL_CERT_FILE": str(public),
            SESSION_STORAGE_PATH_ENV: "../system/relocated-sessions",
        },
    )
    session_db = resolve_session_state_root(policy.workspace.parent, paths) / "sessions" / "history.db"
    session_db.parent.mkdir(parents=True)
    session_db.write_text("test-only conversation")
    toolkit = get_tool_by_name(
        "shell",
        paths,
        tools=builtin_tool_registry(),
        worker_target=None,
        runs_in_worker=False,
        runtime_config=Config.model_validate({"defaults": {"allow_shell_without_worker": True}}),
        tool_config_overrides={"local_sandbox": "read_only"},
        tool_init_overrides={"base_dir": policy.workspace},
    )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    payload = """
import pathlib, subprocess, sys
public, *denied = map(pathlib.Path, sys.argv[1:])
assert public.read_text() == 'public'
subprocess.run(['/bin/sh', '-c', ': >/dev/null'], check=True)
for path in denied:
    try:
        assert path.read_bytes() == b'', f'private file was readable: {path.name}'
    except (FileNotFoundError, PermissionError):
        pass
print('protected')
"""
    result = await function.entrypoint(
        args=[
            str(Path(sys.executable).resolve()),
            "-I",
            "-c",
            payload,
            *map(str, (public, token, alias, dotenv_token, session_db)),
        ],
    )
    assert isinstance(result, str), result
    assert "protected" in result
    assert token.read_text() == dotenv_token.read_text() == "test-only credential"


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("pinned", ["workspace", "workdir"])
async def test_sandbox_refuses_a_retargeted_authorized_root(
    policy: LocalSandboxPolicy,
    tmp_path: Path,
    pinned: str,
) -> None:
    """Keep the same toolkit across calls while a disposable directory fixture changes."""
    workdir = policy.workspace / "thread" if pinned == "workdir" else None
    base_dir = workdir or policy.workspace
    base_dir.mkdir(exist_ok=True)
    sibling = tmp_path / "ungranted"
    sibling.mkdir()
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={},
    )
    with tool_workdir(workdir):
        toolkit = get_tool_by_name(
            "shell",
            paths,
            tools=builtin_tool_registry(),
            worker_target=None,
            runs_in_worker=False,
            runtime_config=Config.model_validate({"defaults": {"allow_shell_without_worker": True}}),
            tool_config_overrides={"local_sandbox": "workspace_write"},
            tool_init_overrides={"base_dir": base_dir},
            tool_output_workspace_root=policy.workspace,
        )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    argv = [str(Path(sys.executable).resolve()), "-I", "-c", "print('started')"]
    assert "started" in await function.entrypoint(args=argv)
    if workdir is None:
        await function.entrypoint(args=argv, mindroom_output_path="ordinary.txt")
        assert (policy.workspace / "ordinary.txt").read_text() == "started\n"
    base_dir.rename(base_dir.with_name(base_dir.name + "-original"))
    base_dir.symlink_to(sibling, target_is_directory=True)
    result = await function.entrypoint(args=argv)
    assert isinstance(result, ToolOutcome)
    assert "authorized local shell sandbox root changed" in result.content


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("output_path", ["test-token", "subdir/test-token", "TEST-TOKEN", "linked-token"])
async def test_sandbox_refuses_workspace_containing_a_credential(policy: LocalSandboxPolicy, output_path: str) -> None:
    """Reject the mount before either the child or the primary output writer can touch the workspace."""
    credential = policy.workspace / output_path.lower()
    credential.parent.mkdir(exist_ok=True)
    target = policy.config_dir / "outside-token" if output_path == "linked-token" else credential
    target.write_text("original")
    if target != credential:
        credential.symlink_to(target)
    configured_credential = credential
    if output_path == "TEST-TOKEN":
        if sys.platform != "darwin" or not (policy.workspace / output_path).exists():
            pytest.skip("requires a case-insensitive macOS volume")
        # Neither the configured credential's parent nor the output filename uses its original spelling.
        configured_credential = policy.workspace.with_name("WORKSPACE") / credential.name
        assert configured_credential.samefile(credential)
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={"MATRIX_APPSERVICE_TOKEN_FILE": os.path.relpath(configured_credential, policy.config_dir)},
    )
    toolkit = get_tool_by_name(
        "shell",
        paths,
        tools=builtin_tool_registry(),
        worker_target=None,
        runs_in_worker=False,
        runtime_config=Config.model_validate({"defaults": {"allow_shell_without_worker": True}}),
        tool_config_overrides={"local_sandbox": "workspace_write"},
        tool_init_overrides={"base_dir": policy.workspace},
        tool_output_workspace_root=policy.workspace,
        tool_output_auto_save_threshold_bytes=1,
    )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    argv = [
        str(Path(sys.executable).resolve()),
        "-I",
        "-c",
        "import pathlib; pathlib.Path('started').touch(); print('ok')",
    ]
    destinations = (None, "ordinary.txt") if credential.is_symlink() else (None, "ordinary.txt", output_path)
    for destination in destinations:
        result = await function.entrypoint(args=argv, mindroom_output_path=destination)
        assert isinstance(result, ToolOutcome)
        assert result.is_error
        assert "Unsafe local shell sandbox root" in result.content
    assert not (policy.workspace / "started").exists()
    assert not (policy.workspace / "ordinary.txt").exists()
    assert not (policy.workspace / "mindroom_tool_outputs").exists()
    assert credential.is_symlink() == (target != credential)
    assert credential.read_text() == target.read_text() == "original"

    # The configured path remains protected before the credential exists too.
    credential.unlink()
    result = await function.entrypoint(args=argv, mindroom_output_path="ordinary.txt")
    assert isinstance(result, ToolOutcome)
    assert "Unsafe local shell sandbox root" in result.content
    assert not (policy.workspace / "started").exists()
    assert not (policy.workspace / "ordinary.txt").exists()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("read_only", [False, True])
async def test_directory_subagent_mount(policy: LocalSandboxPolicy, tmp_path: Path, *, read_only: bool) -> None:
    """Only the requested project is writable, and HOME is private even on a writeable mount."""
    project = policy.workspace / "project"
    project.mkdir()
    sibling = policy.workspace / "sibling"
    ssh = policy.host_home / ".ssh"
    ssh.mkdir()
    for path in (sibling, policy.host_home / "private", ssh / "key"):
        path.write_text("hidden")
    uv_python = policy.host_home / ".local/share/uv/python"
    uv_python.mkdir(parents=True)
    (uv_python / "installed").touch()
    (project / ".venv").symlink_to(uv_python, target_is_directory=True)
    child = replace(
        policy,
        workspace=project,
        directory_sandbox=policy.workspace,
        mode="read_only" if read_only else "workspace_write",
    )
    result = await _run(
        child,
        """
import os, pathlib, pwd, socket, sys
with socket.socket() as listener:
    listener.bind(('localhost', 0))
    assert listener.getsockname()[0] == '127.0.0.1'
assert pwd.getpwuid(os.getuid()).pw_name
home = pathlib.Path.home()
assert home != pathlib.Path.cwd() and str(home).startswith('/tmp/')
assert all(not pathlib.Path(x).exists() for x in sys.argv[2:])
assert pathlib.Path('.venv/installed').exists()
(home / 'marker').touch()
for dest in (pathlib.Path('.venv/new'), pathlib.Path('written')):
    try:
        dest.write_text('from child')
    except OSError:
        assert dest.parent == pathlib.Path('.venv') or sys.argv[1] == 'True'
    else:
        assert dest.parent == pathlib.Path('.') and sys.argv[1] == 'False'
""",
        str(read_only),
        str(sibling),
        str(policy.host_home / "private"),
        str(ssh / "key"),
    )
    assert not result.failed, result.message
    assert (project / "written").exists() is not read_only
    assert not (await _run(child, "import pathlib; assert not (pathlib.Path.home() / 'marker').exists()")).failed
    hidden = policy.workspace / ".hidden"
    hidden.mkdir()
    # A mount that contains a Python folder would let one command redirect what the next one mounts.
    python_parents = (uv_python, uv_python.parents[1], Path(sys.prefix))
    for root in (policy.workspace, hidden, policy.host_home, ssh, tmp_path, *python_parents):
        refused = await _run(replace(child, workspace=root), "raise AssertionError('must not start')")
        assert refused.failed
        assert "Unsafe local shell sandbox root" in refused.message


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize(
    ("install_dir", "xdg_data_home", "relative_python_root"),
    [
        ("{root}/custom/uv-python", "{root}/xdg-data", "custom/uv-python"),
        ("~/custom/uv-python", "", "home/custom/uv-python"),
        ("", "{root}/xdg-data", "xdg-data/uv/python"),
        ("relative", "{root}/xdg-data", "xdg-data/uv/python"),
        ("", "relative", "home/.local/share/uv/python"),
    ],
    ids=["install-dir-wins", "host-home-tilde", "xdg", "relative-install-dir", "relative-xdg"],
)
@pytest.mark.parametrize("overlap", [False, True], ids=["read-only-mount", "unsafe-grant"])
async def test_directory_subagent_uv_python_root(
    policy: LocalSandboxPolicy,
    tmp_path: Path,
    install_dir: str,
    xdg_data_home: str,
    relative_python_root: str,
    *,
    overlap: bool,
) -> None:
    """Use the configured uv interpreter through a project venv without granting writes to its install tree."""
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={
            "HOME": str(policy.host_home),
            "UV_PYTHON_INSTALL_DIR": install_dir.format(root=tmp_path),
            "XDG_DATA_HOME": xdg_data_home.format(root=tmp_path),
        },
    )
    uv_python = tmp_path / relative_python_root
    installed = uv_python / "cpython-3.13.18" / "bin" / "python3.13"
    installed.parent.mkdir(parents=True)
    installed.write_text("installed interpreter")
    (uv_python / "cpython-3.13").symlink_to("cpython-3.13.18", target_is_directory=True)
    project = policy.workspace / "project"
    venv_bin = project / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(uv_python / "cpython-3.13" / "bin" / "python3.13")
    with pytest.raises(LocalSandboxError, match="Unsafe local shell sandbox root") if overlap else nullcontext():
        child, _ = local_sandbox_launch_settings(
            paths,
            mode="workspace_write",
            network="off",
            workspace=uv_python.parent if overlap else project,
            directory_sandbox=policy.workspace,
        )
    if overlap:
        return
    result = await _run(
        child,
        """
from contextlib import suppress
from pathlib import Path
python = Path('.venv/bin/python')
assert python.read_text() == 'installed interpreter'
with suppress(OSError):
    python.write_text('modified')
assert python.read_text() == 'installed interpreter'
""",
    )
    assert not result.failed, result.message


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("source", ["git", "mount"])
async def test_directory_subagent_binds_keep_the_prepared_source(
    policy: LocalSandboxPolicy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """Replacing a prepared source cannot change what the child reads, and cleanup closes the pinned sources."""
    project = policy.workspace / "project"
    project.mkdir()
    bind = project / ".git" if source == "git" else project
    bind.mkdir(exist_ok=True)
    (bind / "original").touch()
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "private").write_text("synthetic secret")
    child = replace(policy, workspace=project, directory_sandbox=policy.workspace)
    fds: list[int] = []

    def prepare(
        policy: LocalSandboxPolicy,
        argv: list[str],
        env: dict[str, str],
        cwd: str | None,
    ) -> PreparedLocalSandbox:
        plan = prepare_local_sandbox(policy, argv, env, cwd)
        assert any(os.path.samestat(os.fstat(fd), bind.stat()) for fd in plan.pass_fds)
        fds.extend(plan.pass_fds)
        bind.rename(bind.with_name(f"{bind.name}-original"))
        bind.symlink_to(replacement, target_is_directory=True)
        return plan

    monkeypatch.setattr(runner, "prepare_local_sandbox", prepare)
    result = await _run(
        child,
        "import pathlib, sys; path = pathlib.Path(sys.argv[1]); "
        "assert (path / 'original').is_file(); assert not (path / 'private').exists()",
        str(bind),
    )
    if source == "git" and result.failed:
        # The symlink remains visible at the destination in the already mounted project.
        assert "bwrap:" in result.message
        assert str(bind) in result.message
    else:
        assert not result.failed, result.message
    assert fds
    for fd in fds:
        with pytest.raises(OSError, match="Bad file descriptor") as exc:
            os.fstat(fd)
        assert exc.value.errno == errno.EBADF


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("clone_in_workspace", [False, True])
async def test_directory_subagent_git(
    policy: LocalSandboxPolicy,
    tmp_path: Path,
    *,
    clone_in_workspace: bool,
) -> None:
    """Read Git metadata in clones and real linked worktrees, never its config or a forged grant."""
    storage = policy.storage_root.rename(tmp_path / ".mindroom-chat")
    workspace = storage / policy.workspace.relative_to(policy.storage_root)
    policy = replace(policy, storage_root=storage, workspace=workspace)
    clone = (workspace if clone_in_workspace else tmp_path) / "clone"
    linked, forged = workspace / "linked", workspace / "forged"
    clone.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(clone), *args], text=True)

    git("init", "-q")
    (clone / "tracked").write_text("before\n")
    git("add", "tracked")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "baseline")
    git("worktree", "add", "-qb", "linked", str(linked))
    git("config", "test.hidden", "sensitive config")
    common = clone / ".git"
    (common / "modules").mkdir()
    (common / "modules/hidden").touch()
    worktree_git = common / "worktrees" / linked.name
    (worktree_git / "config.worktree").write_text("[test]\n\thidden = synthetic\n")
    module = worktree_git / "modules" / "nested"
    module.mkdir(parents=True)
    (module / "config").write_text("[test]\n\thidden = synthetic\n")
    for project in (clone, linked):
        (project / "tracked").write_text("after\n")
        child = replace(policy, workspace=project, directory_sandbox=policy.workspace)
        result = await _run(
            child,
            """
import pathlib, subprocess, sys

def git(*args):
    return subprocess.check_output(['git', *args], text=True)

assert ' M tracked' in git('status', '--porcelain')
assert '+after' in git('diff')
assert git('log', '-1', '--format=%s').strip() == 'baseline'
common = pathlib.Path(sys.argv[1])
assert (common / 'config').read_text() == ''
assert not list((common / 'modules').iterdir())
worktree_git = common / 'worktrees' / 'linked'
assert (worktree_git / 'config.worktree').read_text() == ''
assert not list((worktree_git / 'modules').iterdir())
for path in (pathlib.Path('.git'), common / 'config'):
    try:
        (path / 'new' if path.is_dir() else path).write_text('no')
    except OSError:
        pass
    else:
        raise AssertionError(path)
""",
            str(common),
        )
        assert not result.failed, result.message
    forged.mkdir()
    (forged / ".git").write_text((linked / ".git").read_text())
    child = replace(policy, workspace=forged, directory_sandbox=policy.workspace)
    result = await _run(child, "import pathlib, sys; assert not pathlib.Path(sys.argv[1]).exists()", str(common))
    assert not result.failed, result.message
    (forged / ".git").unlink()
    (forged / ".git").symlink_to(common, target_is_directory=True)
    result = await _run(child, "raise AssertionError('must not start')")
    assert result.failed
    assert "symlink at .git" in result.message


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
@pytest.mark.usefixtures("real_backend")
@pytest.mark.parametrize("oversized", ["pointer", "backlink"])
async def test_directory_subagent_ignores_oversized_git_pointers(
    policy: LocalSandboxPolicy,
    tmp_path: Path,
    oversized: str,
) -> None:
    """Even a syntactically valid pointer is ignored if it exceeds the read limit."""
    common = tmp_path / "common"
    target = common / "worktrees" / "project"
    target.mkdir(parents=True)
    pointer, backlink = policy.workspace / ".git", target / "gitdir"
    padding = " " * 65536
    pointer.write_text(f"gitdir: {target}\n" + (padding if oversized == "pointer" else ""))
    backlink.write_text(f"{pointer}\n" + (padding if oversized == "backlink" else ""))
    child = replace(policy, directory_sandbox=tmp_path)
    result = await _run(child, "import pathlib, sys; assert not pathlib.Path(sys.argv[1]).exists()", str(common))
    assert not result.failed, result.message
