"""Borrow API listeners from the socket holder over a private Unix socket."""

from __future__ import annotations

import errno
import os
import socket
import sys
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["borrow_listening_sockets"]

_MAX_LISTENERS = 16  # Keep in sync with the standalone holder's bind limit.


@dataclass(slots=True)
class _BorrowedApiSockets:
    """TCP listener duplicates and the exclusive lease that keeps them ours."""

    sockets: list[socket.socket]
    lease: socket.socket

    def __enter__(self) -> Self:
        """Keep the listeners and lease open for the context's lifetime."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Release the TCP duplicates and lease together."""
        self.close()

    def close(self) -> None:
        """Close our duplicates before allowing the next borrower to accept connections."""
        for sock in (*self.sockets, self.lease):
            with suppress(OSError):
                sock.close()


def borrow_listening_sockets(control_socket: str | Path, *, api_host: str | None = None) -> _BorrowedApiSockets:
    """Borrow TCP listeners, refusing external listeners if startup assumes a loopback bind."""
    from mindroom.origins import is_loopback_host  # noqa: PLC0415
    from mindroom.startup_errors import PermanentStartupError  # noqa: PLC0415

    borrowed = _BorrowedApiSockets([], socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    conn = borrowed.lease
    fds: list[int] = []
    try:
        conn.settimeout(5)
        conn.connect(str(control_socket))
        conn.sendall(b"B")
        cloexec = socket.MSG_CMSG_CLOEXEC if sys.platform == "linux" else 0
        message, fds, flags, _ = socket.recv_fds(conn, 16, _MAX_LISTENERS, cloexec)
        if message == b"BUSY":
            raise OSError(errno.EBUSY, "API socket holder already has an active primary")  # noqa: TRY301
        if message != b"OK" or not fds or flags & socket.MSG_CTRUNC:
            raise OSError(errno.EPROTO, "Invalid response from the API socket holder")  # noqa: TRY301
        for fd in fds:
            try:
                sock = socket.socket(fileno=fd)
            except OSError as exc:
                raise OSError(errno.EPROTO, "Invalid descriptor from the API socket holder") from exc
            borrowed.sockets.append(sock)
            sock.set_inheritable(False)
            if sock.family not in {socket.AF_INET, socket.AF_INET6} or sock.type != socket.SOCK_STREAM:
                raise OSError(errno.EPROTO, "API socket holder did not provide a TCP socket")  # noqa: TRY301
            if api_host is not None and is_loopback_host(api_host) and not is_loopback_host(sock.getsockname()[0]):
                msg = (
                    f"--api-host {api_host} is loopback, but the API socket holder at {control_socket} "
                    f"listens on {sock.getsockname()[0]}. Use a loopback holder or set --api-host to a non-loopback bind."
                )
                raise PermanentStartupError(msg)  # noqa: TRY301
    except BaseException:
        for fd in fds[len(borrowed.sockets) :]:
            with suppress(OSError):
                os.close(fd)
        borrowed.close()
        raise
    return borrowed


if __name__ == "__main__":
    # Older charts invoke the holder as a module.
    from mindroom.api.socket_holder_cli import main

    main()
