"""Answer health probes on the API address while `mindroom run` waits before the API starts."""

from __future__ import annotations

import errno
import json
import socket
import threading
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.api.api_socket_holder import borrow_listening_sockets
from mindroom.startup_errors import PermanentStartupError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

__all__ = ["serve_startup_probes"]


class _ProbeHandler(BaseHTTPRequestHandler):
    """Report liveness and not-ready readiness; the real API replaces this server once the wait ends."""

    server: _ProbeServer  # ty: ignore[incompatible-mutable-override]  # socketserver assigns the serving server

    def parse_request(self) -> bool:
        """Answer here because ordinary method dispatch would refuse unknown methods with 501."""
        if super().parse_request():
            if self.command == "GET" and urlsplit(self.path).path == "/api/health":
                self._send_json(200, {"status": "healthy"})
            else:
                self._send_json(503, {"status": "starting", "detail": self.server.detail})
        return False

    def _send_json(self, status: int, payload: dict[str, str]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep probe requests out of what the terminal shows meanwhile, such as the pairing instructions."""


class _ProbeServer(ThreadingHTTPServer):
    def __init__(self, family: socket.AddressFamily, address: tuple, detail: str) -> None:
        self.address_family = family
        self.detail = detail
        # The caller either binds the socket or replaces it with a borrowed listener.
        super().__init__(address, _ProbeHandler, bind_and_activate=False)

    def server_bind(self) -> None:
        # Like asyncio's create_server behind Uvicorn, an IPv6 listener leaves IPv4 to its own listener.
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()


def _start_probe_server(server: _ProbeServer, servers: ExitStack) -> None:
    threading.Thread(target=server.serve_forever, name="startup_probes", daemon=True).start()
    servers.callback(server.shutdown)


def _start_borrowed_probes(socket_holder: str | Path, host: str, detail: str, servers: ExitStack) -> None:
    try:
        borrowed = servers.enter_context(borrow_listening_sockets(socket_holder, api_host=host))
        for sock in borrowed.sockets:
            # Uvicorn leaves the underlying open file description nonblocking across restarts.
            sock.setblocking(True)
            server = _ProbeServer(sock.family, sock.getsockname(), detail)
            server.socket.close()
            server.socket = sock
            servers.callback(server.server_close)
            _start_probe_server(server, servers)
    except OSError as exc:
        msg = f"Cannot borrow API listeners from {socket_holder} ({exc.strerror or exc}); check --api-socket-holder."
        raise PermanentStartupError(msg) from exc


@contextmanager
def serve_startup_probes(
    host: str,
    port: int,
    *,
    detail: str,
    socket_holder: str | Path | None = None,
) -> Iterator[None]:
    """Serve `/api/health` and a `/api/ready` not ready for ``detail`` on the API address until the block exits.

    Container probes then see a live process that is waiting, for pairing or for the conversation storage conversion,
    instead of a closed port. Raises PermanentStartupError naming the address when it cannot be resolved or bound,
    before the wait.
    """
    with ExitStack() as servers:
        if socket_holder is not None:
            _start_borrowed_probes(socket_holder, host, detail, servers)
            yield
            return
        try:
            # Bind every resolved address in resolver order, as the real API server does,
            # so `localhost` answers on both loopbacks.
            addresses = dict.fromkeys(
                (family, address)
                for family, _type, _proto, _canonname, address in socket.getaddrinfo(
                    host,
                    port,
                    type=socket.SOCK_STREAM,
                    flags=socket.AI_PASSIVE,
                )
            )
            listening = 0
            for family, address in addresses:
                # Like asyncio's create_server, skip a family this host cannot create sockets for
                # and an address it has not configured, such as `::1` with IPv6 disabled.
                try:
                    server = _ProbeServer(family, address, detail)
                except OSError:
                    continue
                servers.callback(server.server_close)
                try:
                    server.server_bind()
                except OSError as exc:
                    if exc.errno == errno.EADDRNOTAVAIL:
                        continue
                    raise
                server.server_activate()
                _start_probe_server(server, servers)
                listening += 1
            if not listening:
                raise OSError(errno.EADDRNOTAVAIL, "could not bind on any resolved address")  # noqa: TRY301
        except OSError as exc:
            msg = (
                f"Cannot listen on the API address {host}:{port} ({exc.strerror or exc}); "
                "change --api-host or --api-port, or pass --no-api."
            )
            raise PermanentStartupError(msg) from exc
        yield
