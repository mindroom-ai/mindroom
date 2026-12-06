"""Keep API listeners bound and lend duplicates to the primary over a private Unix socket."""

from __future__ import annotations

import argparse
import asyncio
import errno
import os
import signal
import socket
import sys
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from os.path import samestat
from pathlib import Path
from stat import S_ISSOCK
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Self

from mindroom.origins import is_loopback_host
from mindroom.startup_errors import PermanentStartupError

if sys.platform != "win32":
    import fcntl

if TYPE_CHECKING:
    from os import stat_result

__all__ = ["borrow_listening_sockets"]

_MAX_LISTENERS = 16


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


def _bind_listeners(host: str, port: int, stack: ExitStack) -> list[socket.socket]:
    addresses = dict.fromkeys(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE))
    listeners = []
    for family, kind, protocol, _, address in addresses:
        try:
            sock = stack.enter_context(socket.socket(family, kind, protocol))
        except OSError as exc:
            if exc.errno not in {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT}:
                raise
            continue
        # SO_REUSEADDR permits restart after TIME_WAIT, not another listener on a held port.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            sock.bind(address)
        except OSError as exc:
            if exc.errno != errno.EADDRNOTAVAIL:
                raise
            sock.close()
            continue
        sock.listen(socket.SOMAXCONN)
        listeners.append(sock)
    if not listeners:
        raise OSError(errno.EADDRNOTAVAIL, f"Cannot bind the API listener on {host}:{port}")
    if len(listeners) > _MAX_LISTENERS:
        raise OSError(errno.E2BIG, f"Too many API listeners on {host}:{port}")
    return listeners


def _require_replaceable(path: Path) -> None:
    try:
        existing = path.lstat()
    except FileNotFoundError:
        return
    if not S_ISSOCK(existing.st_mode):
        raise OSError(errno.EEXIST, "Control path must not be a symlink or other non-socket file", str(path))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(2)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            return  # A dead holder's socket file can be replaced.
    raise OSError(errno.EADDRINUSE, "Control socket already has a listener", str(path))


def _publish_control_socket(listener: socket.socket, path: Path) -> stat_result:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".mh-") as scratch:
        candidate = Path(scratch) / "s"
        listener.bind(str(candidate))
        listener.listen()
        candidate.chmod(0o600)
        identity = candidate.lstat()
        # Serialize the check and publication even for holders configured for different TCP ports.
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _require_replaceable(path)
            candidate.replace(path)
        finally:
            os.close(directory_fd)
    return identity


def _unlink_owned_socket(path: Path, identity: stat_result) -> None:
    with suppress(FileNotFoundError):
        if samestat(path.lstat(), identity):
            path.unlink()


def _lease_open(lease: socket.socket, flags: int) -> bool:
    try:
        return bool(lease.recv(1, flags))  # Extra data never releases a still-open lease.
    except BlockingIOError:
        return True
    except OSError:
        return False


async def _serve_control(listener: socket.socket, fds: list[int]) -> None:
    loop = asyncio.get_running_loop()
    active_lease: socket.socket | None = None

    def drop_lease() -> None:
        nonlocal active_lease
        if active_lease is not None:
            loop.remove_reader(active_lease)
            active_lease.close()
            active_lease = None

    def reap_lease(flags: int = 0) -> None:
        if active_lease is not None and not _lease_open(active_lease, flags):
            drop_lease()

    try:
        while True:
            conn, _ = await loop.sock_accept(listener)
            try:
                with suppress(OSError):  # A client that times out or disconnects cannot stop the holder.
                    op = await asyncio.wait_for(loop.sock_recv(conn, 1), timeout=2)
                    if op == b"P":
                        await loop.sock_sendall(conn, b"OK")
                    elif op == b"B":
                        reap_lease(socket.MSG_PEEK)  # A borrow can arrive before the old lease's EOF callback.
                        if active_lease is not None:
                            await loop.sock_sendall(conn, b"BUSY")
                            continue
                        conn.settimeout(2)
                        socket.send_fds(conn, [b"OK"], fds)
                        conn.setblocking(False)
                        loop.add_reader(conn, reap_lease)
                        active_lease = conn
            finally:
                if conn is not active_lease:
                    conn.close()
    finally:
        drop_lease()


async def _run(host: str, port: int, path: Path) -> None:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    with ExitStack() as stack:
        fds = [sock.fileno() for sock in _bind_listeners(host, port, stack)]
        listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        listener.setblocking(False)
        identity = _publish_control_socket(listener, path)
        stack.callback(_unlink_owned_socket, path, identity)
        with suppress(asyncio.CancelledError):
            await _serve_control(listener, fds)


def borrow_listening_sockets(control_socket: str | Path, *, api_host: str | None = None) -> _BorrowedApiSockets:
    """Borrow TCP listeners, refusing external listeners if startup assumes a loopback bind."""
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


def _probe_control_socket(control_socket: str | Path) -> None:
    """Check that the holder is live without taking the borrower lease."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(2)
        conn.connect(str(control_socket))
        conn.sendall(b"P")
        if conn.recv(2) != b"OK":
            raise OSError(errno.EPROTO, "Invalid response from the API socket holder")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host")
    parser.add_argument("--listen-port", type=int)
    parser.add_argument("--control-socket", type=Path)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    listener_args = (args.listen_host, args.listen_port, args.control_socket)
    if args.probe is not None:
        if any(arg is not None for arg in listener_args):
            parser.error("--probe cannot be combined with listener options")
        _probe_control_socket(args.probe)
    else:
        if None in listener_args:
            parser.error("--listen-host, --listen-port, and --control-socket are required without --probe")
        asyncio.run(_run(*listener_args))


if __name__ == "__main__":
    _main()
