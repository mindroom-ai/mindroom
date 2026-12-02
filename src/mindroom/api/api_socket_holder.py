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
from os.path import samestat
from pathlib import Path
from stat import S_ISSOCK
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if sys.platform != "win32":
    import fcntl

if TYPE_CHECKING:
    from os import stat_result

_MAX_LISTENERS = 16
_MESSAGE = b"1"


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
        try:
            while True:
                conn, _ = await loop.sock_accept(listener)
                with conn, suppress(OSError):
                    conn.settimeout(2)
                    socket.send_fds(conn, [_MESSAGE], fds)
        except asyncio.CancelledError:
            return


def borrow_listening_sockets(control_socket: str | Path) -> list[socket.socket]:
    """Borrow listening TCP sockets; callers own and close the duplicates, never shut them down."""
    sockets: list[socket.socket] = []
    fds: list[int] = []
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(5)
            conn.connect(str(control_socket))
            cloexec = socket.MSG_CMSG_CLOEXEC if sys.platform == "linux" else 0
            message, fds, flags, _ = socket.recv_fds(conn, 16, _MAX_LISTENERS, cloexec)
        if message != _MESSAGE or not fds or flags & socket.MSG_CTRUNC:
            raise OSError(errno.EPROTO, "Invalid response from the API socket holder")  # noqa: TRY301
        for fd in fds:
            sock = socket.socket(fileno=fd)
            sockets.append(sock)
            sock.set_inheritable(False)
            if sock.family not in {socket.AF_INET, socket.AF_INET6} or sock.type != socket.SOCK_STREAM:
                raise OSError(errno.EPROTO, "API socket holder did not provide a TCP socket")  # noqa: TRY301
    except BaseException:
        for sock in sockets:
            with suppress(OSError):
                sock.close()
        for fd in fds[len(sockets) :]:
            with suppress(OSError):
                os.close(fd)
        raise
    return sockets


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", required=True)
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--control-socket", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(_run(args.listen_host, args.listen_port, args.control_socket))


if __name__ == "__main__":
    _main()
