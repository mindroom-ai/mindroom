"""Bubblewrap's filesystem layout, launcher probe, and per-command broker relay."""

from __future__ import annotations

import inspect
import select
import shutil
import socket
import socketserver
import stat
import subprocess
import threading
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

_SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/etc", "/opt", "/nix/store")
_SYSTEM_LINKS = ("/run/current-system", "/run/booted-system", "/run/opengl-driver")


# A half-close must not lose the response to a finished request.
def _relay(source: socket.socket, target: socket.socket, stop: Callable[[], bool]) -> None:
    peers = {source: target, target: source}
    while peers and not stop():
        for sock in select.select(list(peers), [], [], 0.2)[0]:
            data = sock.recv(65536)
            if data:
                peers[sock].sendall(data)
            else:
                peers.pop(sock).shutdown(socket.SHUT_WR)


def _inner_proxy() -> str:
    return (
        """
from __future__ import annotations
import os, select, socket, socketserver, subprocess, sys, threading
from urllib.parse import urlsplit
"""
        + inspect.getsource(_relay)
        + """
class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX) as target:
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


def _bind(path: Path, *, writable: bool = False, target: Path | None = None) -> list[str]:
    return ["--bind" if writable else "--ro-bind", str(path), str(target or path)]


def _system_mounts() -> list[str]:
    args: list[str] = []
    for name in (*_SYSTEM, *_SYSTEM_LINKS):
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
        *_system_mounts(),
    ]


@cache
def _probe(executable: str, mtime_ns: int) -> bool:  # noqa: ARG001 - a replaced binary must prove itself again.
    # Setuid-root builds create the namespaces without an unprivileged user namespace.
    info = Path(executable).stat()
    unshare_user = not (info.st_uid == 0 and info.st_mode & stat.S_ISUID)
    result = subprocess.run(
        [*_base(executable, unshare_user=unshare_user, network=False), "--", "/bin/sh", "-c", ":"],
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


def command(
    launcher: tuple[str, bool],
    argv: list[str],
    *,
    cwd: Path,
    mounts: Iterable[tuple[Path, bool]],
    deny: tuple[Path, ...],
    stage: Path,
    temp: Path,
    network: str,
    certs: Iterable[Path],
    broker_socket: Path | None,
    interpreter: str,
    loader_env: dict[str, str] | None = None,
) -> list[str]:
    """Build from an empty root, applying masks after all directory mounts."""
    args = _base(launcher[0], unshare_user=launcher[1], network=network == "full")
    args.extend(["--perms", "0700", "--dir", str(temp)])
    mount_roots = [Path(name).resolve() for name in (*_SYSTEM, *_SYSTEM_LINKS) if Path(name).exists()]
    for path, writable in mounts:
        args.extend(_bind(path, writable=writable))
        mount_roots.append(path)
    if network == "full":
        resolver = Path("/etc/resolv.conf").resolve()
        if resolver.is_relative_to("/run") and resolver.is_file():
            args.extend(_bind(resolver))
    empty = stage / "empty"
    empty.mkdir()
    for path in sorted(deny):
        if not any(path.is_relative_to(root) for root in mount_roots) or not path.exists():
            continue
        if path.is_symlink():
            continue  # Canonical targets are checked separately; never mount by following a lexical alias.
        args.extend(_bind(empty if path.is_dir() else Path("/dev/null"), target=path))
    for cert in certs:
        args.extend(_bind(cert))
    if broker_socket is not None:
        args.extend(_bind(broker_socket))
        argv = [interpreter, "-I", "-c", _inner_proxy(), str(broker_socket), *argv]
    for name, value in (loader_env or {}).items():
        args.extend(["--setenv", name, value])
    return [*args, "--chdir", str(cwd), "--", *argv]


def broker_relay(path: Path, endpoint: tuple[str, int]) -> Callable[[], None]:
    """Forward this private socket only to the broker, and close active connections on cleanup."""
    stopping = threading.Event()
    slots = threading.BoundedSemaphore(32)

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            if not slots.acquire(blocking=False):
                return
            try:
                with socket.create_connection(endpoint, timeout=2) as target:
                    self.request.settimeout(2)
                    _relay(self.request, target, stopping.is_set)
            except OSError:
                pass  # A disconnected client is normal, including on command cancellation.
            finally:
                slots.release()

    server = socketserver.ThreadingUnixStreamServer(str(path), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    try:
        thread.start()
    except RuntimeError:
        server.server_close()
        raise

    def cleanup() -> None:
        stopping.set()
        server.shutdown()
        server.server_close()
        thread.join()

    return cleanup
