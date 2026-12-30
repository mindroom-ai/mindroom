"""Keep API listeners bound and lend duplicates to the primary over a private Unix socket."""

# Use os instead of pathlib so the standalone CLI stays within its import budget.
# ruff: noqa: PTH101, PTH102, PTH103, PTH105, PTH106, PTH108, PTH118, PTH120

from __future__ import annotations

import errno
import os
import socket
import sys

__all__ = ["main", "probe_control_socket"]

_MAX_LISTENERS = 16  # Keep in sync with the borrower's SCM_RIGHTS receive limit.


def _bind_listeners(host: str, port: int, listeners: list[socket.socket]) -> None:
    addresses = dict.fromkeys(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE))
    for family, kind, protocol, _, address in addresses:
        try:
            sock = socket.socket(family, kind, protocol)
        except OSError as exc:
            if exc.errno not in {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT}:
                raise
            continue
        listeners.append(sock)
        # SO_REUSEADDR permits restart after TIME_WAIT, not another listener on a held port.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            sock.bind(address)
        except OSError as exc:
            if exc.errno != errno.EADDRNOTAVAIL:
                raise
            listeners.pop().close()
            continue
        sock.listen(socket.SOMAXCONN)
    if not listeners:
        raise OSError(errno.EADDRNOTAVAIL, f"Cannot bind the API listener on {host}:{port}")
    if len(listeners) > _MAX_LISTENERS:
        raise OSError(errno.E2BIG, f"Too many API listeners on {host}:{port}")


def _require_replaceable(path: str) -> None:
    from stat import S_ISSOCK  # noqa: PLC0415

    try:
        existing = os.lstat(path)
    except FileNotFoundError:
        return
    if not S_ISSOCK(existing.st_mode):
        raise OSError(errno.EEXIST, "Control path must not be a symlink or other non-socket file", path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(2)
        try:
            probe.connect(path)
        except ConnectionRefusedError:
            return  # A dead holder's socket file can be replaced.
    raise OSError(errno.EADDRINUSE, "Control socket already has a listener", path)


def _publish_control_socket(listener: socket.socket, path: str) -> os.stat_result:
    import fcntl  # noqa: PLC0415

    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    scratch = os.path.join(parent, ".mh-" + os.urandom(4).hex())
    os.mkdir(scratch, 0o700)
    candidate = os.path.join(scratch, "s")
    try:
        listener.bind(candidate)
        listener.listen()
        os.chmod(candidate, 0o600)
        identity = os.lstat(candidate)
        # Serialize the check and publication even for holders configured for different TCP ports.
        directory_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _require_replaceable(path)
            os.replace(candidate, path)
        finally:
            os.close(directory_fd)
    finally:
        try:  # noqa: SIM105 - keep the executable's imports minimal.
            os.unlink(candidate)
        except OSError:
            pass
        try:  # noqa: SIM105 - do not let cleanup hide a publication error.
            os.rmdir(scratch)
        except OSError:
            pass
    return identity


def _unlink_owned_socket(path: str, identity: os.stat_result) -> None:
    try:
        if os.path.samestat(os.lstat(path), identity):
            os.unlink(path)
    except FileNotFoundError:
        pass


def _reap_lease(lease: socket.socket | None, flags: int = 0) -> socket.socket | None:
    if lease is None:
        return None
    try:
        if lease.recv(1, flags):  # Extra data never releases a still-open lease.
            return lease
    except BlockingIOError:
        return lease
    except OSError:
        pass
    lease.close()
    return None


def _reply(conn: socket.socket, fds: list[int], lease: socket.socket | None) -> socket.socket | None:
    try:
        op = conn.recv(1)
        if op == b"P":
            conn.sendall(b"OK")
        elif op == b"B":
            lease = _reap_lease(lease, socket.MSG_PEEK)
            if lease is None:
                socket.send_fds(conn, [b"OK"], fds)
                conn.setblocking(False)
                return conn
            conn.sendall(b"BUSY")
    except OSError:  # A client that times out or disconnects cannot stop the holder.
        pass
    return lease


def _serve_control(listener: socket.socket, fds: list[int], wakeup: int) -> None:
    from select import select  # noqa: PLC0415

    active_lease: socket.socket | None = None
    try:
        while True:
            watched: list[int | socket.socket] = (
                [wakeup, listener] if active_lease is None else [wakeup, listener, active_lease]
            )
            ready, _, _ = select(watched, [], [])
            if wakeup in ready:
                return
            if active_lease in ready:
                active_lease = _reap_lease(active_lease)
            if listener not in ready:
                continue

            try:
                conn, _ = listener.accept()
            except BlockingIOError:
                continue
            try:
                conn.settimeout(2)
                # A silent client must not delay shutdown until the socket timeout.
                watched = [wakeup, conn]
                ready, _, _ = select(watched, [], [], 2)
                if wakeup in ready:
                    return
                if conn in ready:
                    active_lease = _reply(conn, fds, active_lease)
            finally:
                if conn is not active_lease:
                    conn.close()
    finally:
        if active_lease is not None:
            active_lease.close()


def _run(host: str, port: int, path: str) -> None:
    import signal  # noqa: PLC0415

    wakeup, write_fd = os.pipe()
    listeners: list[socket.socket] = []
    try:
        os.set_blocking(wakeup, False)
        os.set_blocking(write_fd, False)
        previous_wakeup = signal.set_wakeup_fd(write_fd)
        handlers = {sig: signal.signal(sig, lambda *_: None) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            _bind_listeners(host, port, listeners)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.setblocking(False)
                identity = _publish_control_socket(listener, path)
                try:
                    _serve_control(listener, [sock.fileno() for sock in listeners], wakeup)
                finally:
                    _unlink_owned_socket(path, identity)
        finally:
            signal.set_wakeup_fd(previous_wakeup)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    finally:
        for listener in listeners:
            listener.close()
        os.close(wakeup)
        os.close(write_fd)


def probe_control_socket(control_socket: str | os.PathLike[str]) -> None:
    """Check that the holder is live without taking the borrower lease."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(2)
        conn.connect(os.fspath(control_socket))
        conn.sendall(b"P")
        if conn.recv(2) != b"OK":
            raise OSError(errno.EPROTO, "Invalid response from the API socket holder")


_USAGE = "usage: socket_holder_cli.py (--probe PATH | --listen-host HOST --listen-port PORT --control-socket PATH)"


def _cli_error(message: str) -> SystemExit:
    print(f"{_USAGE}\nerror: {message}", file=sys.stderr)
    return SystemExit(2)


def main() -> None:
    """Run the holder or probe an existing one without importing MindRoom."""
    listener_options = {"--listen-host", "--listen-port", "--control-socket"}
    options: dict[str, str] = {}
    argv = iter(sys.argv[1:])
    for arg in argv:
        if arg in {"-h", "--help"}:
            print(f"{_USAGE}\n\n{__doc__}")
            return
        option, equals, value = arg.partition("=")
        if option not in listener_options and option != "--probe":
            raise _cli_error(f"unrecognized argument: {arg}")  # noqa: TRY003, EM102
        if not equals:
            following = next(argv, None)
            if following is None or (following.startswith("-") and following != "-" and not following[1:].isdecimal()):
                raise _cli_error(f"{option}: expected one argument")  # noqa: TRY003, EM102
            value = following
        options[option] = value
    if "--probe" in options:
        if listener_options & options.keys():
            raise _cli_error("--probe cannot be combined with listener options")  # noqa: TRY003, EM101
        probe_control_socket(options["--probe"])
        return
    if not listener_options <= options.keys():
        raise _cli_error("--listen-host, --listen-port, and --control-socket are required without --probe")  # noqa: TRY003, EM101
    try:
        port = int(options["--listen-port"])
    except ValueError as exc:
        raise _cli_error(f"--listen-port: invalid int value: {options['--listen-port']!r}") from exc  # noqa: TRY003, EM102
    _run(options["--listen-host"], port, options["--control-socket"])


if __name__ == "__main__":
    main()
