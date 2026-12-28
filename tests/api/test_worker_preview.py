"""A dedicated worker's runner relays the primary's requests and WebSockets to the apps its worker runs, and nothing else."""

from __future__ import annotations

import asyncio
import errno
import gc
import os
import shlex
import signal
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass
from subprocess import DEVNULL, PIPE
from typing import TYPE_CHECKING
from unittest.mock import Mock

import aiohttp
import pytest
import uvicorn
from aiohttp import web
from starlette.requests import Request
from yarl import URL

from mindroom.api import sandbox_runner_app, worker_preview
from mindroom.api.sandbox_runner import initialize_sandbox_runner_app
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.previews import listeners
from mindroom.previews.relay import no_redirects

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pytest_mock import MockerFixture
    from starlette.types import Message

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason="The relay reads sockets and their holders from Linux."),
    # The runner serves WebSockets with uvicorn's default implementation, the deprecated websockets.legacy one.
    pytest.mark.filterwarnings(r"ignore:websockets\.legacy is deprecated.*:DeprecationWarning:websockets\.legacy"),
    pytest.mark.filterwarnings(
        r"ignore:websockets\.server\.WebSocketServerProtocol is deprecated:DeprecationWarning:uvicorn\.protocols\.websockets\.websockets_impl",
    ),
    pytest.mark.filterwarnings(
        r"ignore:remove second argument of ws_handler:DeprecationWarning:websockets\.legacy\.server",
    ),
]

# The runner's refusals carry this header, so a caller tells them from an app's answers.
_REFUSED = "x-mindroom-relay-refused"
_TOKEN = "runner-secret"  # noqa: S105 - isolated test credential
_AUTH = {"X-Mindroom-Sandbox-Token": _TOKEN}
_CLOSE_CODES = web.AppKey("close_codes", asyncio.Queue[int | None])


@dataclass(frozen=True)
class _Runner:
    port: int

    @property
    def root(self) -> str:
        return f"http://127.0.0.1:{self.port}/api/sandbox-runner/ports"


@asynccontextmanager
async def _runner(
    tmp_path: Path,
    *,
    dedicated: bool = True,
    env: dict[str, str] | None = None,
) -> AsyncIterator[_Runner]:
    """Serve the sandbox runner app over real TCP with ``env``, as a dedicated worker's runner unless told otherwise."""
    env = {**({"MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "v1:tenant:shared:coder"} if dedicated else {}), **(env or {})}
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env=env)
    initialize_sandbox_runner_app(sandbox_runner_app.app, paths, config=Config(), runner_token=_TOKEN)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(
        uvicorn.Config(sandbox_runner_app.app, lifespan="off", log_level="error"),
    )
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        async with asyncio.timeout(10):
            while not server.started:
                if serving.done():
                    await serving
                await asyncio.sleep(0.01)
        yield _Runner(listener.getsockname()[1])
    finally:
        server.should_exit = True
        await serving
        listener.close()


async def _echo(request: web.Request) -> web.Response:
    """Answer with what the app received, two cookies, and a hop-by-hop header and a refusal marker the relay must drop.

    ``status`` sets the answer's status, ``location`` its Location header, and ``gzip`` compresses it.
    """
    response = web.json_response(
        {
            "method": request.method,
            "path": request.raw_path,
            "headers": [[name.lower(), value] for name, value in request.headers.items()],
            "body": (await request.read()).decode(),
        },
        status=int(request.query.get("status", "200")),
    )
    response.headers.add("Set-Cookie", "a=1")
    response.headers.add("Set-Cookie", "b=2")
    response.headers["Proxy-Authenticate"] = "Basic"
    # Only the runner marks its refusals; an app's own marker never reaches the caller.
    response.headers[_REFUSED] = "1"
    if "location" in request.query:
        response.headers["Location"] = request.query["location"]
    if "gzip" in request.query:
        response.enable_compression(web.ContentCoding.gzip)
    return response


async def _socket(request: web.Request) -> web.WebSocketResponse:  # noqa: C901 - one branch per scripted command
    """Greet with the path and handshake headers the app received, and echo each message.

    "big" asks for a 5 MiB message, "flood" for messages until the socket closes, "bye" closes with 4001, "restart"
    with 1012, "quiet" without a code, "crash" drops the connection without closing, and the client's own close code
    is recorded.
    """
    websocket = web.WebSocketResponse(protocols=("chat",))
    await websocket.prepare(request)
    await websocket.send_json(
        {"path": request.raw_path, "headers": {name.lower(): value for name, value in request.headers.items()}},
    )
    flooding: list[asyncio.Task[None]] = []

    async def flood() -> None:
        with suppress(ConnectionError):
            while not websocket.closed:
                await websocket.send_str("x" * 1024)

    async for message in websocket:
        if message.type == aiohttp.WSMsgType.BINARY:
            await websocket.send_bytes(message.data)
            continue
        match message.data:
            case "bye":
                await websocket.close(code=4001)
            case "restart":
                await websocket.close(code=1012)
            case "quiet":
                # A close frame without a status code, as a browser's close() sends; aiohttp has no public call for it.
                await websocket._writer.send_frame(b"", aiohttp.WSMsgType.CLOSE)
                assert request.transport is not None
                request.transport.close()
            case "crash":
                assert request.transport is not None
                request.transport.close()
            case "big":
                await websocket.send_bytes(b"x" * 5 * 1024 * 1024)
            case "flood":
                flooding.append(asyncio.create_task(flood()))
            case _:
                await websocket.send_str(message.data)
    for task in flooding:
        await task
    request.app[_CLOSE_CODES].put_nowait(websocket.close_code)
    return websocket


@asynccontextmanager
async def _app(
    host: str = "127.0.0.1",
    *,
    port: int = 0,
    released: asyncio.Event | None = None,
    close_codes: asyncio.Queue[int | None] | None = None,
) -> AsyncIterator[int]:
    """Serve the test app on ``host`` at ``port``, or any free one, and yield its port."""

    async def stream(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"first;")
        assert released is not None
        await released.wait()
        await response.write(b"second")
        return response

    app = web.Application()
    app[_CLOSE_CODES] = close_codes if close_codes is not None else asyncio.Queue()
    app.router.add_get("/socket", _socket)
    app.router.add_get("/stream", stream)
    app.router.add_route("*", "/{tail:.*}", _echo)
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.SockSite(runner, listener).start()
            yield listener.getsockname()[1]
        finally:
            await runner.cleanup()


@pytest.mark.asyncio
async def test_relay_passes_a_request_and_its_answer_without_the_runner_token(tmp_path: Path) -> None:
    """Method, encoded path, query, body, and duplicate answer headers pass; the token and hop-by-hop headers do not."""
    async with (
        _app() as port,
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
        client.post(
            URL(f"{runner.root}/{port}/a%3Fb/../c%2Fd?x=%20&y=1+2", encoded=True),
            data=b"payload",
            headers={**_AUTH, "Cookie": "session=app", "Connection": "keep-alive, X-Private", "X-Private": "hop"},
            # Headers the caller leaves out stay out: the relay adds no Accept, User-Agent, Accept-Encoding or Content-Type.
            skip_auto_headers=("Accept", "User-Agent", "Accept-Encoding", "Content-Type"),
        ) as response,
    ):
        assert response.status == 200
        assert _REFUSED not in response.headers
        assert response.headers.getall("Set-Cookie") == ["a=1", "b=2"]
        assert len(response.headers.getall("Date")) == len(response.headers.getall("Server")) == 1
        assert "Proxy-Authenticate" not in response.headers
        seen = await response.json()
    headers = dict(seen.pop("headers"))
    assert seen == {"method": "POST", "path": "/a%3Fb/../c%2Fd?x=%20&y=1+2", "body": "payload"}
    assert headers["host"] == f"127.0.0.1:{port}"
    assert headers["cookie"] == "session=app"
    assert headers["content-length"] == "7"
    assert {
        "x-mindroom-sandbox-token",
        "x-private",
        "accept",
        "user-agent",
        "accept-encoding",
        "content-type",
    }.isdisjoint(
        headers,
    )


@pytest.mark.asyncio
async def test_relay_passes_a_chunked_upload(tmp_path: Path) -> None:
    """A body sent without a length, in chunks, reaches the app whole."""

    async def chunks() -> AsyncIterator[bytes]:
        for part in (b"first;", b"second"):
            yield part

    async with (
        _app() as port,
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
        client.put(f"{runner.root}/{port}/upload", data=chunks(), headers=_AUTH) as response,
    ):
        seen = await response.json()
    assert dict(seen["headers"])["transfer-encoding"] == "chunked"
    assert seen["body"] == "first;second"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["complete", "cancel"])
async def test_relay_closes_the_upstream_once_when_streaming_ends(mocker: MockerFixture, cancel: bool) -> None:
    """Both upstream resources stay open through streaming and close once when it ends."""
    close_session = mocker.spy(aiohttp.ClientSession, "close")
    close_response = mocker.spy(aiohttp.ClientResponse, "close")
    released = asyncio.Event()
    chunks = bytearray()

    async def send(message: Message) -> None:
        if not (body := message.get("body", b"")):
            return
        close_session.assert_not_called()
        close_response.assert_not_called()
        chunks.extend(body)
        if chunks == b"first;":
            if cancel:
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
            else:
                released.set()

    async with _app(released=released) as port, asyncio.timeout(5):
        scope = {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}
        request = Request(scope)
        response = await worker_preview._relay(request, URL(f"http://127.0.0.1:{port}/stream"), None, nullcontext())
        streaming = asyncio.create_task(response(scope, request.receive, send))
        try:
            with pytest.raises(asyncio.CancelledError) if cancel else nullcontext():
                await streaming
            assert chunks == (b"first;" if cancel else b"first;second")
            close_response.assert_called_once()
            close_session.assert_awaited_once()
        finally:
            released.set()


@pytest.mark.asyncio
async def test_relay_passes_an_apps_answer_as_the_app_sent_it(tmp_path: Path) -> None:
    """An app's own 502 stays unmarked, a redirect is not followed, a compressed answer stays compressed, and HEAD gets no body."""
    async with _app() as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        async with client.get(f"{runner.root}/{port}/?status=502", headers=_AUTH) as response:
            assert response.status == 502
            assert _REFUSED not in response.headers
            headers = dict((await response.json())["headers"])
            # A request without a body goes out without one.
            assert {"content-length", "transfer-encoding"}.isdisjoint(headers)
        async with client.get(
            f"{runner.root}/{port}/?status=302&location=/elsewhere",
            headers=_AUTH,
            allow_redirects=False,
        ) as response:
            assert response.status == 302
            assert response.headers["Location"] == "/elsewhere"
        async with client.get(f"{runner.root}/{port}/zipped?gzip=1", headers=_AUTH) as response:
            assert response.headers["Content-Encoding"] == "gzip"
            assert (await response.json())["path"] == "/zipped?gzip=1"
        async with client.head(f"{runner.root}/{port}/", headers=_AUTH) as response:
            assert response.status == 200
            assert int(response.headers["Content-Length"]) > 0
            assert await response.read() == b""


async def _enter_ipv6_app(stack: AsyncExitStack, host: str) -> int:
    """Keep another listener from winning the relay's IPv4-first probe for an IPv6-only app."""
    try:
        with socket.socket(socket.AF_INET6) as probe:
            v6only = bool(probe.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY))
    except OSError as error:
        if error.errno not in {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT}:
            raise
        pytest.skip("No IPv6 on this host.")
    if v6only and host == "::ffff:127.0.0.1":
        pytest.skip("IPv4-mapped IPv6 binds are disabled on this host.")

    reserve_ipv4 = host == "::1" or (host == "::" and v6only)
    retries_left = 7
    while True:
        port = 0
        if reserve_ipv4:
            # Bind without listening or reuse, and keep rejected ports bound so retries pick distinct ports.
            loopback = stack.enter_context(socket.socket())
            loopback.bind(("127.0.0.1", 0))
            port = loopback.getsockname()[1]
        try:
            bound_port = await stack.enter_async_context(_app(host, port=port))
        except OSError as error:
            if error.errno == errno.EADDRNOTAVAIL:
                pytest.skip("No IPv6 on this host.")
            if error.errno != errno.EADDRINUSE or not reserve_ipv4 or retries_left == 0:
                raise
            retries_left -= 1
            continue
        return bound_port


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["::1", "::", "::ffff:127.0.0.1"])
async def test_relay_reaches_an_app_on_an_ipv6_socket_that_takes_loopback(tmp_path: Path, host: str) -> None:
    """An app on ``[::1]``, every IPv6 address, or ``::ffff:127.0.0.1`` (as Java binds localhost) is listed and reached.

    Requests and WebSockets both reach it.
    """
    async with AsyncExitStack() as stack:
        port = await _enter_ipv6_app(stack, host)
        runner = await stack.enter_async_context(_runner(tmp_path))
        client = await stack.enter_async_context(aiohttp.ClientSession())
        async with client.get(runner.root, headers=_AUTH) as response:
            assert port in await response.json()
        async with client.get(f"{runner.root}/{port}/hello", headers=_AUTH) as response:
            assert response.status == 200
            assert (await response.json())["path"] == "/hello"
        async with client.ws_connect(f"{runner.root}/{port}/socket", headers=_AUTH) as websocket:
            assert (await websocket.receive_json())["path"] == "/socket"


def _reserve_elsewhere_port(stack: AsyncExitStack) -> socket.socket:
    """Listen on 127.0.0.2 and return a socket bound to the same port on 127.0.0.1."""
    while True:
        # Keep rejected loopback ports reserved so a retry picks a different one.
        loopback = stack.enter_context(socket.socket())
        loopback.bind(("127.0.0.1", 0))
        elsewhere = stack.enter_context(socket.socket())
        try:
            elsewhere.bind(("127.0.0.2", loopback.getsockname()[1]))
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            elsewhere.close()
            continue
        elsewhere.listen()
        return loopback


def _fixture_listeners(pids: set[int]) -> list[listeners._Listener]:
    """Keep only real listeners held by the processes in this test."""
    found = listeners.listening_sockets()
    holders = listeners._holders(frozenset(item.inode for item in found))
    return [item for item in found if holders[item.inode] & pids]


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [False, True], ids=["local-only", "cached-sibling"])
async def test_port_list_shows_loopback_apps_and_leaves_out_the_runner_and_other_addresses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sibling: bool,
) -> None:
    """The list holds apps on loopback or every address, never the runner, a client socket, or another address."""
    if sibling and os.getpid() == 1:
        pytest.skip("PID 1 adopts the detached listener, so it cannot be outside the test's process tree.")
    async with (
        AsyncExitStack() as stack,
        _app() as port,
        _app("0.0.0.0") as everywhere,  # noqa: S104 - a server on every address is reached at loopback too
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
    ):
        loopback = _reserve_elsewhere_port(stack)
        elsewhere = loopback.getsockname()[1]
        # A foreign listener on another address can otherwise veto a fixture app at the same port.
        fixture_pids = {os.getpid()}
        monkeypatch.setattr(worker_preview, "listening_sockets", lambda: _fixture_listeners(fixture_pids))
        monkeypatch.setattr(worker_preview, "_found_workers_sockets", {})
        if sibling:
            pid = await stack.enter_async_context(_detached_listener(loopback))
            assert not listeners._of_this_worker(pid, os.getpid(), cgroup=None)
            fixture_pids.add(pid)
            async with client.get(runner.root, headers=_AUTH) as response:
                assert response.status == 200
                assert elsewhere in await response.json()
        # Sibling pytest workers share our cgroup. Use the real PID tree and discard any earlier ownership decisions.
        owns = listeners._of_this_worker
        monkeypatch.setattr(listeners, "_of_this_worker", lambda pid, runner, _: owns(pid, runner, cgroup=None))
        worker_preview._found_workers_sockets.clear()
        _, connected = await asyncio.open_connection("127.0.0.1", port)
        try:
            async with client.get(runner.root, headers=_AUTH) as response:
                assert response.status == 200
                ports = await response.json()
        finally:
            connected.close()
            await connected.wait_closed()
    assert {port, everywhere} <= set(ports)
    assert {runner.port, elsewhere, connected.get_extra_info("sockname")[1]}.isdisjoint(ports)
    assert ports == sorted(ports)


@pytest.mark.asyncio
async def test_port_list_reads_every_ports_holders_in_one_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Listing ports not yet found to be the worker's reads which processes hold their sockets once, not once per port."""
    passes = Mock(wraps=listeners.workers_sockets)
    monkeypatch.setattr(worker_preview, "workers_sockets", passes)
    async with (
        _app() as first,
        _app() as second,
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
        client.get(runner.root, headers=_AUTH) as response,
    ):
        assert {first, second} <= set(await response.json())
    passes.assert_called_once()


@pytest.mark.asyncio
async def test_relay_answers_while_tool_calls_hold_every_default_thread(tmp_path: Path) -> None:
    """Blocking tool calls on all of the loop's default threads delay neither a relayed request nor the port list."""
    loop = asyncio.get_running_loop()
    busy = ThreadPoolExecutor(1)
    loop.set_default_executor(busy)
    release = threading.Event()
    blocked = loop.run_in_executor(None, release.wait)
    try:
        async with _app() as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
            async with asyncio.timeout(5):
                async with client.get(f"{runner.root}/{port}/", headers=_AUTH) as response:
                    assert response.status == 200
                async with client.get(runner.root, headers=_AUTH) as response:
                    assert port in await response.json()
    finally:
        release.set()
        await blocked
        busy.shutdown()


async def _assert_refused(client: aiohttp.ClientSession, runner: _Runner, port: int, status: int, detail: str) -> None:
    """Requests and WebSocket handshakes to ``port`` are marked refusals with ``status``."""
    async with client.get(f"{runner.root}/{port}/", headers=_AUTH) as response:
        assert response.status == status
        assert response.headers[_REFUSED] == "1"
        assert await response.json() == {"detail": detail}
    with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
        await client.ws_connect(f"{runner.root}/{port}/socket", headers=_AUTH)
    assert refused.value.status == status
    assert refused.value.headers is not None
    assert refused.value.headers[_REFUSED] == "1"


@pytest.mark.asyncio
async def test_relay_refuses_a_port_no_app_listens_on_at_loopback(tmp_path: Path) -> None:
    """A closed port, a server only on another address, and no port at all are marked refusals."""
    async with (
        AsyncExitStack() as stack,
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
    ):
        closed = stack.enter_context(socket.socket())
        closed.bind(("127.0.0.1", 0))
        elsewhere = _reserve_elsewhere_port(stack).getsockname()[1]
        for port in (closed.getsockname()[1], elsewhere, 0, 70000):
            await _assert_refused(
                client,
                runner,
                port,
                502,
                f"No app listens on port {port} at this worker's loopback.",
            )


async def _wait_listening(port: int) -> None:
    async with asyncio.timeout(10):
        while True:
            with suppress(OSError):
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                await writer.wait_closed()
                return
            await asyncio.sleep(0.05)


async def _start_detached(command: list[str], *, pass_fds: tuple[int, ...] = ()) -> int:
    """Start a command and return its PID after the launching shell exits."""
    shell = await asyncio.create_subprocess_shell(
        f"{shlex.join(command)} >/dev/null 2>&1 & echo $!",
        stdout=PIPE,
        pass_fds=pass_fds,
    )
    return int((await shell.communicate())[0])


@asynccontextmanager
async def _detached_listener(listener: socket.socket) -> AsyncIterator[int]:
    """Hand a previously reserved port to a detached process without releasing the bind."""
    listener.listen()
    fd = listener.fileno()
    inode = os.fstat(fd).st_ino
    pid = await _start_detached([sys.executable, "-c", "import signal; signal.pause()"], pass_fds=(fd,))
    try:
        listener.close()
        assert listeners._holders(frozenset({inode}))[inode] == {pid}
        yield pid
    finally:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)


@asynccontextmanager
async def _python_server(root: Path, port: int, *, detached: bool) -> AsyncIterator[int]:
    """Run Python's HTTP server for ``root`` on ``port``, as the runner's child or left behind by the shell that started it."""
    command = [sys.executable, "-m", "http.server", "--bind", "127.0.0.1", "--directory", str(root), str(port)]
    if detached:
        pid = await _start_detached(command)
    else:
        server = await asyncio.create_subprocess_exec(*command, stdout=DEVNULL, stderr=DEVNULL)
        pid = server.pid
    try:
        await _wait_listening(port)
        yield pid
    finally:
        os.kill(pid, signal.SIGTERM)
        if not detached:
            await server.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("detached", [False, True], ids=["child", "left-behind"])
async def test_relay_reaches_a_server_the_worker_started(tmp_path: Path, unused_tcp_port: int, detached: bool) -> None:
    """A server a command of the runner started is listed and relayed, and so is one that outlived the command."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("hello from the worker")
    async with (
        _python_server(site, unused_tcp_port, detached=detached),
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
    ):
        async with client.get(f"{runner.root}/{unused_tcp_port}/", headers=_AUTH) as response:
            assert response.status == 200
            assert await response.text() == "hello from the worker"
        async with client.get(runner.root, headers=_AUTH) as response:
            assert unused_tcp_port in await response.json()


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["MINDROOM_PORT", "MINDROOM_SCRIPT_GATEWAY_PORT", "MINDROOM_EGRESS_BROKER_PORT"])
async def test_relay_reaches_the_workers_app_on_a_port_the_primarys_servers_use(tmp_path: Path, setting: str) -> None:
    """The API, script gateway, and egress broker listen in the primary, so a worker's app on their port is relayed."""
    async with (
        _app() as port,
        _runner(tmp_path, env={setting: str(port)}) as runner,
        aiohttp.ClientSession() as client,
    ):
        async with client.get(f"{runner.root}/{port}/hello", headers=_AUTH) as response:
            assert response.status == 200
            assert (await response.json())["path"] == "/hello"
        async with client.get(runner.root, headers=_AUTH) as response:
            assert port in await response.json()


@pytest.mark.asyncio
async def test_relay_refuses_the_runners_own_port(tmp_path: Path) -> None:
    """The runner's own port is a marked refusal."""
    async with _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        await _assert_refused(
            client,
            runner,
            runner.port,
            403,
            f"Port {runner.port} is this runner's own, which the relay never reaches.",
        )


@pytest.mark.asyncio
async def test_relay_refuses_a_server_no_process_of_the_worker_holds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An app the runner sees no process of its own holding, as a pod sidecar in its own PID namespace, is refused."""
    # A /proc with no processes, as a pod sidecar's processes in their own PID namespace are hidden.
    proc = tmp_path / "proc"
    proc.mkdir()
    monkeypatch.setattr(listeners, "_PROC", proc)
    async with _app() as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        await _assert_refused(client, runner, port, 403, f"The server on port {port} is not one this worker runs.")
        async with client.get(runner.root, headers=_AUTH) as response:
            assert response.status == 200
            assert port not in await response.json()


@pytest.mark.asyncio
async def test_relay_refuses_a_port_where_another_process_holds_one_of_its_sockets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A port is the worker's only when its processes hold every socket listening there, as a sidecar on [::1] may not."""
    async with AsyncExitStack() as stack:
        port = await stack.enter_async_context(_app())
        try:
            await stack.enter_async_context(_app("::1", port=port))
        except OSError:
            pytest.skip("No IPv6 on this host.")
        sidecars = {
            found.inode for found in listeners.listening_sockets() if (found.port, str(found.address)) == (port, "::1")
        }
        monkeypatch.setattr(
            worker_preview,
            "workers_sockets",
            lambda sockets: listeners.workers_sockets(sockets) - sidecars,
        )
        runner = await stack.enter_async_context(_runner(tmp_path))
        client = await stack.enter_async_context(aiohttp.ClientSession())
        await _assert_refused(client, runner, port, 403, f"The server on port {port} is not one this worker runs.")
        async with client.get(runner.root, headers=_AUTH) as response:
            assert port not in await response.json()


@pytest.mark.asyncio
async def test_relay_refuses_every_port_when_proc_cannot_say(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``/proc`` to tell whose server listens on a port, the relay and the port list refuse and say why."""
    monkeypatch.setattr(listeners, "_PROC", tmp_path / "missing")
    cannot_tell = "This runner can't tell which processes hold its ports, so it relays to none."
    async with _app() as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        await _assert_refused(client, runner, port, 403, cannot_tell)
        async with client.get(runner.root, headers=_AUTH) as response:
            assert response.status == 403
            assert response.headers[_REFUSED] == "1"
            assert await response.json() == {"detail": cannot_tell}


@pytest.mark.asyncio
async def test_relay_reads_a_ports_holders_again_only_once_another_socket_listens_there(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A port found to be the worker's is relayed without reading its holders again, until its listening socket changes."""
    async with _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        async with _app() as port:
            async with client.get(f"{runner.root}/{port}/", headers=_AUTH) as response:
                assert response.status == 200
            monkeypatch.setattr(listeners, "_PROC", tmp_path / "missing")
            async with client.get(f"{runner.root}/{port}/", headers=_AUTH) as response:
                assert response.status == 200
        async with _app(port=port), client.get(f"{runner.root}/{port}/", headers=_AUTH) as response:
            assert response.status == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("times_out", [False, True], ids=["hang-up", "timeout"])
async def test_relay_refuses_when_the_app_does_not_answer(
    tmp_path: Path,
    mocker: MockerFixture,
    times_out: bool,
) -> None:
    """An app that closes or times out before answering is a marked refusal."""
    if times_out:
        mocker.patch.object(worker_preview, "_TIMEOUT", aiohttp.ClientTimeout(sock_read=0.1))
    close_session = mocker.spy(aiohttp.ClientSession, "close")

    async def no_answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            if times_out:
                await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(no_answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with (
        server,
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
        client.get(f"{runner.root}/{port}/", headers=_AUTH) as response,
    ):
        assert response.status == 502
        assert response.headers[_REFUSED] == "1"
        assert await response.json() == {"detail": f"The app on port {port} did not answer."}
        close_session.assert_awaited_once()


@pytest.mark.asyncio
async def test_shared_runner_relays_nothing(tmp_path: Path) -> None:
    """The shared runner refuses to list or relay, to ports or services, since its loopback is not one worker's."""
    async with _app() as port, _runner(tmp_path, dedicated=False) as runner, aiohttp.ClientSession() as client:
        services = runner.root.removesuffix("/ports") + "/services/demo/hello/"
        for url in (runner.root, f"{runner.root}/{port}/", services):
            async with client.get(url, headers=_AUTH) as response:
                assert response.status == 403
                assert response.headers[_REFUSED] == "1"
        for url in (f"{runner.root}/{port}/socket", services):
            with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
                await client.ws_connect(url, headers=_AUTH)
            assert refused.value.status == 403


@pytest.mark.asyncio
async def test_relay_requires_the_runner_token(tmp_path: Path) -> None:
    """Without the runner's token, nothing is listed or relayed."""
    async with _app() as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        for url in (runner.root, f"{runner.root}/{port}/"):
            async with client.get(url, headers={"X-Mindroom-Sandbox-Token": "wrong"}) as response:
                assert response.status == 401
        with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
            await client.ws_connect(f"{runner.root}/{port}/socket", headers={"X-Mindroom-Sandbox-Token": "wrong"})
        assert refused.value.status == 401


@pytest.mark.asyncio
async def test_relay_passes_a_websocket_both_ways_without_the_runner_token(tmp_path: Path) -> None:
    """The path and query, messages up to 16 MiB, the subprotocol, and the app's close code pass; the token does not."""
    async with (
        _app() as port,
        _runner(tmp_path) as runner,
        # Headers the caller leaves out stay out: the relay adds no User-Agent, Accept or Accept-Encoding.
        aiohttp.ClientSession(skip_auto_headers=("User-Agent", "Accept", "Accept-Encoding")) as client,
        client.ws_connect(
            f"{runner.root}/{port}/socket?room=1",
            headers={**_AUTH, "Cookie": "session=app"},
            protocols=("chat",),
            max_msg_size=16 * 1024 * 1024,
        ) as websocket,
    ):
        assert websocket.protocol == "chat"
        greeting = await websocket.receive_json()
        assert greeting["path"] == "/socket?room=1"
        handshake = greeting["headers"]
        assert handshake["cookie"] == "session=app"
        assert handshake["host"] == f"127.0.0.1:{port}"
        assert {"x-mindroom-sandbox-token", "user-agent", "accept", "accept-encoding"}.isdisjoint(handshake)
        await websocket.send_str("hello")
        assert await websocket.receive_str() == "hello"
        await websocket.send_bytes(b"\x00\x01")
        assert await websocket.receive_bytes() == b"\x00\x01"
        await websocket.send_str("big")
        assert len(await websocket.receive_bytes()) == 5 * 1024 * 1024
        await websocket.send_str("bye")
        assert (await websocket.receive()).type == aiohttp.WSMsgType.CLOSE
        assert websocket.close_code == 4001


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "close_code"), [("restart", 1012), ("quiet", 1000), ("crash", 1011)])
async def test_relay_tells_the_caller_how_the_app_ended_its_websocket(
    tmp_path: Path,
    message: str,
    close_code: int,
) -> None:
    """An app's own code reaches the caller, a close without one is normal, and a dropped connection is an error."""
    async with (
        _app() as port,
        _runner(tmp_path) as runner,
        aiohttp.ClientSession() as client,
        client.ws_connect(f"{runner.root}/{port}/socket", headers=_AUTH) as websocket,
    ):
        await websocket.receive_json()
        await websocket.send_str(message)
        assert (await websocket.receive()).type == aiohttp.WSMsgType.CLOSE
        assert websocket.close_code == close_code


@pytest.mark.asyncio
async def test_relay_passes_the_callers_close_code_to_the_app(tmp_path: Path) -> None:
    """A caller that closes with an application code closes the app's socket with the same code."""
    close_codes: asyncio.Queue[int | None] = asyncio.Queue()
    async with _app(close_codes=close_codes) as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        async with client.ws_connect(f"{runner.root}/{port}/socket", headers=_AUTH) as websocket:
            await websocket.receive_json()
            await websocket.close(code=4002)
        async with asyncio.timeout(5):
            assert await close_codes.get() == 4002


@pytest.mark.asyncio
async def test_relay_closes_the_app_normally_when_the_caller_closes_without_a_code(tmp_path: Path) -> None:
    """A caller's close frame without a status code, as a browser's close() sends, closes the app's socket with 1000."""
    close_codes: asyncio.Queue[int | None] = asyncio.Queue()
    async with _app(close_codes=close_codes) as port, _runner(tmp_path) as runner:
        reader, writer = await asyncio.open_connection("127.0.0.1", runner.port)
        writer.write(
            (
                f"GET /api/sandbox-runner/ports/{port}/socket HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n"
                f"X-Mindroom-Sandbox-Token: {_TOKEN}\r\n\r\n"
            ).encode(),
        )
        assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 101")
        # A masked close frame with an empty payload; like a browser, hang up once the runner has closed its side.
        writer.write(b"\x88\x80\x00\x00\x00\x00")
        async with asyncio.timeout(5):
            await reader.read()
        writer.close()
        await writer.wait_closed()
        async with asyncio.timeout(5):
            assert await close_codes.get() == 1000


@pytest.mark.asyncio
async def test_relay_ends_the_apps_websocket_in_an_error_when_the_caller_drops_mid_stream(tmp_path: Path) -> None:
    """A caller that drops its connection while the app streams to it ends the app's socket with 1011, not a normal 1000."""
    close_codes: asyncio.Queue[int | None] = asyncio.Queue()
    async with _app(close_codes=close_codes) as port, _runner(tmp_path) as runner:
        async with aiohttp.ClientSession() as client:
            websocket = await client.ws_connect(f"{runner.root}/{port}/socket", headers=_AUTH)
            await websocket.receive_json()
            await websocket.send_str("flood")
            assert await websocket.receive_str() == "x" * 1024
            # Drop the connection without a close frame.
            assert websocket._response.connection is not None
            websocket._response.connection.transport.abort()
        async with asyncio.timeout(5):
            assert await close_codes.get() == 1011


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["the app", "another address", "the runner"])
async def test_relay_hands_a_websocket_redirect_back_without_following_it(tmp_path: Path, target: str) -> None:
    """A handshake the app redirects, within loopback, elsewhere, or to a port the relay refuses, gets the app's redirect."""
    async with (
        _app() as port,
        _app("127.0.0.2") as elsewhere,
        _runner(tmp_path) as runner,
        # Like the primary's client of the relay, the caller follows no redirect either.
        aiohttp.ClientSession(middlewares=(no_redirects,)) as client,
    ):
        location = {
            "the app": f"http://127.0.0.1:{port}/socket",
            "another address": f"http://127.0.0.2:{elsewhere}/socket",
            "the runner": f"http://127.0.0.1:{runner.port}/api/sandbox-runner/ports",
        }[target]
        with pytest.raises(aiohttp.WSServerHandshakeError) as redirected:
            await client.ws_connect(
                f"{runner.root}/{port}/hop",
                params={"status": "307", "location": location},
                headers=_AUTH,
            )
    assert redirected.value.status == 307
    headers = redirected.value.headers
    assert headers is not None
    assert headers["Location"] == location
    assert headers.getall("Set-Cookie") == ["a=1", "b=2"]
    assert len(headers.getall("Date")) == 1
    assert {_REFUSED, "Proxy-Authenticate"}.isdisjoint(headers)


@pytest.mark.asyncio
async def test_relay_refuses_a_websocket_to_an_app_path_that_takes_none_unmarked(tmp_path: Path) -> None:
    """The app's own handshake refusal reaches the caller as a 403 without the relay's mark."""
    async with _app() as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
            await client.ws_connect(f"{runner.root}/{port}/plain", headers=_AUTH)
        assert refused.value.status == 403
        assert refused.value.headers is not None
        assert _REFUSED not in refused.value.headers


@pytest.mark.asyncio
async def test_relay_closes_its_app_connection_after_each_answer(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each relayed answer closes its connection to the app, so none is left for garbage collection to report."""
    async with _app() as port, _runner(tmp_path) as runner, aiohttp.ClientSession() as client:
        for _ in range(3):
            async with client.get(f"{runner.root}/{port}/", headers=_AUTH) as response:
                await response.read()
    gc.collect()
    assert "Unclosed" not in caplog.text
