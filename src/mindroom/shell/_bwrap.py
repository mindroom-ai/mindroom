"""Bubblewrap's filesystem layout, launcher probe, and per-command broker relay."""

from __future__ import annotations

import inspect
import os
import select
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import threading
from contextlib import suppress
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from contextlib import ExitStack

__all__ = ["broker_relay", "command", "probe"]

_SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/etc", "/opt", "/nix/store")
_SYSTEM_LINKS = ("/run/current-system", "/run/booted-system", "/run/opengl-driver")


# A half-close must not lose the response to a finished request.
def _relay(source: socket.socket, target: socket.socket, stop: Callable[[], bool]) -> None:
    peers = {source.fileno(): (source, target), target.fileno(): (target, source)}
    poller = select.poll()
    for fd in peers:
        poller.register(fd, select.POLLIN)
    while peers and not stop():
        for fd, _events in poller.poll(200):
            sock, peer = peers[fd]
            data = sock.recv(65536)
            if data:
                peer.sendall(data)
            else:
                poller.unregister(fd)
                del peers[fd]
                peer.shutdown(socket.SHUT_WR)


def _inner_proxy() -> str:
    return (
        """
from __future__ import annotations
import os, select, socket, socketserver, subprocess, sys, threading
from contextlib import suppress
from urllib.parse import urlsplit
"""
        + inspect.getsource(_relay)
        + """
class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        with suppress(OSError), socket.socket(socket.AF_UNIX) as target:
            target.connect(sys.argv[1])
            _relay(self.request, target, lambda: False)

with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    original = os.environ["HTTPS_PROXY"]
    auth, sep, _ = urlsplit(original).netloc.rpartition("@")
    proxy = f"{urlsplit(original).scheme}://{auth}{sep}127.0.0.1:{server.server_address[1]}"
    for name, value in os.environ.copy().items():
        if name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy") or (
            name.startswith("GIT_CONFIG_VALUE_") and value == original
        ):
            os.environ[name] = proxy
    code = subprocess.call(sys.argv[2:])
    sys.exit(code if code >= 0 else 128 - code)
"""
    )


def _pin_bind_source(path: Path, resources: ExitStack) -> int:
    """Pin a validated source, refusing symlinks in the leaf or its parents."""
    assert sys.platform == "linux"
    fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    resources.callback(os.close, fd)
    if stat.S_ISLNK(os.fstat(fd).st_mode) or Path(f"/proc/self/fd/{fd}").readlink() != path:
        msg = f"Local sandbox bind source changed: {path}"
        raise OSError(msg)
    return fd


def _bind(path: Path, *, writable: bool = False, target: Path | None = None) -> list[str]:
    return ["--bind" if writable else "--ro-bind", str(path), str(target or path)]


def _system_mounts(roots: Iterable[str]) -> list[str]:
    args: list[str] = []
    for name in roots:
        path = Path(name)
        if path.is_symlink():
            args.extend(["--symlink", str(path.readlink()), name])
        elif path.exists():
            args.extend(_bind(path))
    return args


def _base(executable: str, *, unshare_user: bool, network: bool) -> list[str]:
    return [
        executable,
        *(["--unshare-user"] if unshare_user else []),
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        *([] if network else ["--unshare-net"]),
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",  # noqa: S108 - private mount, not host scratch.
    ]


@cache
def _probe(executable: str, mtime_ns: int) -> bool:  # noqa: ARG001 - a replaced binary must prove itself again.
    # Setuid-root builds create the namespaces without an unprivileged user namespace.
    info = Path(executable).stat()
    unshare_user = not (info.st_uid == 0 and info.st_mode & stat.S_ISUID)
    base = _base(executable, unshare_user=unshare_user, network=False) + _system_mounts((*_SYSTEM, *_SYSTEM_LINKS))
    result = subprocess.run(
        [*base, "--", "/bin/sh", "-c", ":"],
        env={},
        cwd="/",
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=5,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or f"exit {result.returncode}")
    return unshare_user


def probe() -> tuple[str, bool]:
    """Locate the host launcher and prove it can start all required namespaces."""
    found = shutil.which("bwrap")
    if not found or not Path(found).is_absolute():
        msg = "bwrap is not installed on the host PATH"
        raise RuntimeError(msg)
    # Preserve the entrypoint name for wrapper binaries and multicall executables.
    return found, _probe(found, Path(found).stat().st_mtime_ns)


def _mask_targets(paths: Iterable[Path], visible: Iterable[Path]) -> list[Path]:
    """Find the outermost denies intersecting the directories currently visible in the sandbox."""
    targets = {
        path if path.is_relative_to(root) else root
        for path in paths
        for root in visible
        if path.is_relative_to(root) or root.is_relative_to(path)
    }
    return [path for path in sorted(targets) if path.exists() and not targets.intersection(path.parents)]


def _system_masks(
    masks: tuple[Path, ...],
    mounts: Iterable[tuple[Path, bool]],
    stage: Path,
    roots: Iterable[str],
) -> list[str]:
    args: list[str] = []
    system_roots = [Path(name).resolve() for name in roots if Path(name).exists()]
    for index, path in enumerate(_mask_targets(masks, system_roots)):
        mask = Path("/dev/null")
        if path.is_dir():
            mask = stage / f"mask-{index}"
            mask.mkdir()
            # Bubblewrap needs real mountpoints inside the read-only mask, not the host parent's contents.
            for leaf, _ in mounts:
                if leaf.is_relative_to(path):
                    (mask / leaf.relative_to(path)).mkdir(parents=True, exist_ok=True)
        args.extend(_bind(mask, target=path))
    return args


def command(  # noqa: C901 - bind and mask order is significant.
    launcher: tuple[str, bool],
    argv: list[str],
    *,
    cwd: Path,
    mounts: Iterable[tuple[Path, bool]],
    hidden: tuple[Path, ...],
    deny: tuple[Path, ...],
    stage: Path,
    temp: Path,
    network: str,
    certs: Iterable[Path],
    broker_socket: Path | None,
    interpreter: str,
    loader_env: dict[str, str] | None = None,
    extra_binds: Mapping[Path, Path] | None = None,
    pin_sources: ExitStack | None = None,
) -> tuple[list[str], tuple[int, ...]]:
    """Mask host trees before mounting only the authorized leaves, then mask nested secrets."""
    roots = tuple(root for root in (*_SYSTEM, *_SYSTEM_LINKS) if root != "/opt" or extra_binds is None)
    args = _base(launcher[0], unshare_user=launcher[1], network=network == "full") + _system_mounts(roots)
    args.extend(["--perms", "0700", "--dir", str(temp)])
    fds: list[int] = []

    def bind_source(path: Path, *, writable: bool = False, target: Path | None = None) -> list[str]:
        if pin_sources is None or (target is not None and target != path):
            return _bind(path, writable=writable, target=target)
        fd = _pin_bind_source(path, pin_sources)
        fds.append(fd)
        return ["--bind-fd" if writable else "--ro-bind-fd", str(fd), str(path)]

    mounts = tuple(mounts)
    masks = (*hidden, *deny)
    args.extend(_system_masks(masks, mounts, stage, roots))
    for path, writable in mounts:
        args.extend(bind_source(path, writable=writable))
    if network == "full":
        resolver = Path("/etc/resolv.conf").resolve()
        if (
            resolver.is_relative_to("/run")
            and resolver.is_file()
            and not any(resolver.is_relative_to(path) for path in masks)
        ):
            args.extend(_bind(resolver))
    empty = stage / "empty"
    empty.mkdir()
    for path in _mask_targets(deny, tuple(path for path, _ in mounts)):
        args.extend(_bind(empty if path.is_dir() else Path("/dev/null"), target=path))
    for target, source in (extra_binds or {}).items():
        args.extend(bind_source(source, target=target))
    for cert in certs:
        args.extend(_bind(cert))
    if broker_socket is not None:
        args.extend(_bind(broker_socket))
        argv = [interpreter, "-I", "-c", _inner_proxy(), str(broker_socket), *argv]
    for name, value in (loader_env or {}).items():
        args.extend(["--setenv", name, value])
    return [*args, "--chdir", str(cwd), "--", *argv], tuple(fds)


class _ThreadingUnixServer(socketserver.ThreadingUnixStreamServer):
    """A private broker listener whose connection threads do not block shutdown."""

    daemon_threads = True


def broker_relay(path: Path, endpoint: tuple[str, int]) -> Callable[[], None]:  # noqa: C901 - one listener owns its sockets.
    """Forward only to the broker; shutdown wakes either side without waiting for I/O or joining workers."""
    stopping = threading.Event()
    slots = threading.BoundedSemaphore(32)
    lock = threading.Lock()
    active: set[socket.socket] = set()

    def track(sock: socket.socket) -> bool:
        with lock:
            if stopping.is_set():
                return False
            active.add(sock)
            return True

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            if not slots.acquire(blocking=False):
                return
            try:
                if not track(self.request):
                    return
                with socket.create_connection(endpoint, timeout=2) as target:
                    if not track(target):
                        return
                    try:
                        target.settimeout(None)  # Bound only the connection setup, not an ongoing HTTP request.
                        _relay(self.request, target, stopping.is_set)
                    finally:
                        with lock:
                            active.discard(target)
            except OSError:
                pass  # A disconnected client is normal, including on command cancellation.
            finally:
                with lock:
                    active.discard(self.request)
                slots.release()

    server = _ThreadingUnixServer(str(path), Handler)
    server.timeout = 0.05

    def serve() -> None:
        with server:
            while not stopping.is_set():
                server.handle_request()

    try:
        threading.Thread(target=serve, daemon=True).start()
    except RuntimeError:
        server.server_close()
        raise

    def cleanup() -> None:
        with lock:
            stopping.set()
            sockets = tuple(active)
        for sock in sockets:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    return cleanup
