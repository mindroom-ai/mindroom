"""Record real listening sockets for teardown checks independent of port reuse."""

from __future__ import annotations

import socket
from typing import TYPE_CHECKING, Any

from mindroom.api import listener as listener_api
from mindroom.api import startup_probes

if TYPE_CHECKING:
    import pytest


def record_listener_sockets(monkeypatch: pytest.MonkeyPatch) -> list[tuple[socket.socket, int]]:
    """Record sockets and bound ports without patching the stdlib socket module."""
    created: list[tuple[socket.socket, int]] = []

    class _ListenerSocket:
        def __getattr__(self, name: str) -> object:
            return getattr(socket, name)

        @staticmethod
        def create_server(*args: Any, **kwargs: Any) -> socket.socket:  # noqa: ANN401 - forward socket options
            sock = socket.create_server(*args, **kwargs)
            created.append((sock, int(sock.getsockname()[1])))
            return sock

    monkeypatch.setattr(listener_api, "socket", _ListenerSocket())
    return created


def record_probe_sockets(monkeypatch: pytest.MonkeyPatch) -> list[tuple[socket.socket, int]]:
    """Record each successful startup probe bind before the socket closes."""
    created: list[tuple[socket.socket, int]] = []
    server_bind = startup_probes._ProbeServer.server_bind

    def record_server_bind(server: startup_probes._ProbeServer) -> None:
        server_bind(server)
        created.append((server.socket, int(server.server_address[1])))

    monkeypatch.setattr(startup_probes._ProbeServer, "server_bind", record_server_bind)
    return created
