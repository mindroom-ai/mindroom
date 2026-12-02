"""Answer health probes on the API address while `mindroom run` waits before the API starts."""

from __future__ import annotations

import errno
import json
import socket
import threading
from contextlib import ExitStack, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os.path import samestat
from pathlib import Path
from stat import S_ISSOCK
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.startup_errors import PermanentStartupError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from os import stat_result


class _ProbeHandler(BaseHTTPRequestHandler):
    """Report liveness and not-ready readiness; the real API replaces this server once the wait ends."""

    server: _ProbeServer  # ty: ignore[incompatible-mutable-override]  # socketserver assigns the serving server

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/health":
            self._send_json(200, {"status": "healthy"})
        elif path == "/api/ready":
            self._send_json(503, {"status": "starting", "detail": self.server.detail})
        else:
            self._send_json(404, {"detail": "Not Found"})

    def _send_json(self, status: int, payload: dict[str, str]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep probe requests out of what the terminal shows meanwhile, such as the pairing instructions."""


class _ProbeServer(ThreadingHTTPServer):
    def __init__(self, family: socket.AddressFamily, address: tuple | str, detail: str) -> None:
        self.address_family = family
        self.detail = detail
        # Binding is deferred to the caller; our server_bind also handles Unix paths.
        super().__init__(address, _ProbeHandler, bind_and_activate=False)  # ty: ignore[invalid-argument-type]

    def server_bind(self) -> None:
        if self.address_family == socket.AF_UNIX:
            self.socket.bind(self.server_address)
            return  # HTTPServer.server_bind assumes a TCP host and port.
        # Like asyncio's create_server behind Uvicorn, an IPv6 listener leaves IPv4 to its own listener.
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()


def prepare_api_socket(uds: Path) -> None:
    """Create the API socket directory and discard a socket left by an unclean exit."""
    uds.parent.mkdir(parents=True, exist_ok=True)
    with suppress(FileNotFoundError):
        if S_ISSOCK(uds.lstat().st_mode):
            uds.unlink()


def unlink_api_socket(uds: Path, identity: stat_result) -> None:
    """Remove the API socket only if the path still names the one we bound."""
    with suppress(FileNotFoundError):
        if samestat(uds.lstat(), identity):
            uds.unlink()


def _start_probe_server(server: _ProbeServer, servers: ExitStack) -> None:
    server.server_activate()
    threading.Thread(target=server.serve_forever, name="startup_probes", daemon=True).start()
    servers.callback(server.shutdown)


@contextmanager
def serve_startup_probes(host: str, port: int, *, detail: str, uds: str | Path | None = None) -> Iterator[None]:
    """Serve `/api/health` and a `/api/ready` not ready for ``detail`` on the API address until the block exits.

    Container probes then see a live process that is waiting, for pairing or for the conversation storage conversion,
    instead of a closed port. Raises PermanentStartupError naming the address when it cannot be resolved or bound,
    before the wait.
    """
    with ExitStack() as servers:
        if uds is not None:
            path = Path(uds)
            try:
                prepare_api_socket(path)
                server = _ProbeServer(socket.AF_UNIX, str(path), detail)
                servers.callback(server.server_close)
                server.server_bind()
                servers.callback(unlink_api_socket, path, path.lstat())
                path.chmod(0o600)
                _start_probe_server(server, servers)
            except OSError as exc:
                msg = f"Cannot listen on the API socket {path} ({exc.strerror or exc}); change --api-uds or pass --no-api."
                raise PermanentStartupError(msg) from exc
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
