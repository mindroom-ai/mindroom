"""Warm-template forkserver for sandbox subprocess dispatch.

Spawning a fresh ``python -m mindroom.api.sandbox_runner`` per tool call pays
the full runtime import (~11-17 s on a 2-CPU worker pod) on every request.
This module keeps one long-lived *template* process per interpreter that pays
that import once and then blocks on a unix socket. Each request forks the
template; the fork child applies the per-request env and cwd, executes the
already-prepared envelope, streams its progress and then the response back
over the socket, and exits. Isolation semantics match spawn-per-call - every request still runs in
its own fresh process - at ~ms fork cost instead of the import cost.

The template must stay fork-safe: it only imports modules and then blocks on
``accept()``; it never starts threads, event loops, or network clients.

The template's stderr file collects raw-fd output from fork children (native
libraries or tool subprocesses writing to fd 2); Python-level tool output is
captured per request. The file lives for the template's lifetime and is
removed on recycle, shutdown, or orphan exit.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = [
    "PRELOAD_ENV",
    "TEMPLATE_ARG",
    "ForkserverError",
    "ForkserverStartupError",
    "ForkserverTimeoutError",
    "ForkserverUnreachableError",
    "SandboxForkserver",
    "abandon_preload",
    "forkserver_supported",
    "get_sandbox_forkserver",
    "preloading_forkserver",
    "serve_template",
    "start_preloading_forkserver",
    "threads_and_open_files",
]

logger = get_logger(__name__)

TEMPLATE_ARG = "--sandbox-forkserver-template"
# What a template imports before it serves, as JSON; the template removes it from its environment at startup.
PRELOAD_ENV = "MINDROOM_SANDBOX_FORKSERVER_PRELOAD"

_TEMPLATE_LISTEN_BACKLOG = 64
_TEMPLATE_ACCEPT_POLL_SECONDS = 1.0
_TEMPLATE_TERMINATE_WAIT_SECONDS = 5.0
_CHILD_REQUEST_READ_TIMEOUT_SECONDS = 30.0
_CHILD_RESPONSE_WRITE_TIMEOUT_SECONDS = 60.0
_CHILD_TIMEOUT_GRACE_SECONDS = 5.0
_STARTUP_FAILURE_COOLDOWN_SECONDS = 300.0
_READY_PROBE_INTERVAL_SECONDS = 0.05
_STDERR_TAIL_BYTES = 4096
_RECV_CHUNK_BYTES = 65536


class ForkserverError(RuntimeError):
    """One forkserver-dispatched request failed; message maps to a worker failure."""


class ForkserverStartupError(ForkserverError):
    """The template process failed to start; callers should fall back to spawn-per-call."""


class ForkserverUnreachableError(ForkserverError):
    """Connecting to the template failed, so no part of the request was sent to it."""


class ForkserverTimeoutError(ForkserverError):
    """One forkserver-dispatched request exceeded the sandbox subprocess timeout."""


def forkserver_supported() -> bool:
    """Return whether warm-template fork dispatch is available on this platform."""
    return hasattr(os, "fork") and hasattr(socket, "AF_UNIX")


def _template_fingerprint(python_executable: str, template_env: Mapping[str, str] | None) -> str:
    """Fingerprint the interpreter and base env that bake the template's import graph.

    The interpreter stat stamp changes when a worker venv is rebuilt in place,
    so a stale template is recycled even when the env values are unchanged.
    """
    try:
        stat_result = Path(python_executable).stat()
        interpreter_stamp = f"{stat_result.st_ino}:{stat_result.st_mtime_ns}:{stat_result.st_size}"
    except OSError:
        interpreter_stamp = "missing"
    env_items = sorted(template_env.items()) if template_env is not None else None
    payload = json.dumps([python_executable, interpreter_stamp, env_items])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _default_template_command(python_executable: str, socket_path: str) -> list[str]:
    return [python_executable, "-P", "-s", "-m", "mindroom.api.sandbox_runner", TEMPLATE_ARG, socket_path]


@dataclass
class _Template:
    fingerprint: str
    process: subprocess.Popen[bytes]
    socket_path: str
    stderr_path: Path
    runtime_dir: Path
    # Set once the socket accepts connections; mutated only under the key lock.
    ready: bool = False
    # A template that preloads plugins leads a process group of its own, which holds whatever their import started.
    leads_group: bool = False


@dataclass(frozen=True)
class _ChildRequest:
    """One parent-to-child request line, authored by `_request`."""

    env: dict[str, str] | None
    cwd: str | None
    envelope: str
    timeout_seconds: float | None


@dataclass
class _RequestChild:
    """The child serving one request, signalled only while that request runs.

    The template reaps children as they exit, so after its request ended a child's PID may name another process.
    """

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _pid: int | None = None
    _ended: bool = False

    def started(self, pid: int) -> None:
        with self._lock:
            if not self._ended:
                self._pid = pid

    def end(self) -> None:
        with self._lock:
            self._ended = True
            self._pid = None

    def kill(self) -> None:
        """Kill the child's process group, which also stops what its tool started."""
        with self._lock:
            # The pid is deserialized from the child's socket message; never let a
            # degenerate value reach os.killpg, where 0 targets this process's own group.
            if self._pid is not None and self._pid > 0:
                with suppress(OSError):
                    os.killpg(self._pid, signal.SIGKILL)


def _stderr_tail(stderr_path: Path) -> str:
    try:
        raw = stderr_path.read_bytes()
    except OSError:
        return ""
    return raw[-_STDERR_TAIL_BYTES:].decode("utf-8", errors="replace").strip()


def _terminate_template(template: _Template) -> None:
    process = template.process
    if template.leads_group:
        # The group outlives a leader that ended already, such as one its preload timer ended.
        with suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=_TEMPLATE_TERMINATE_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    shutil.rmtree(template.runtime_dir, ignore_errors=True)


class _ConnectionClosedError(RuntimeError):
    """The socket closed before a full protocol line arrived."""


class _SocketLineReader:
    """Read newline-framed protocol lines from a socket under one deadline, or none."""

    def __init__(self, conn: socket.socket, deadline: float | None) -> None:
        self._conn = conn
        self._deadline = deadline
        self._buffer = bytearray()

    def read_line(self) -> bytes:
        while b"\n" not in self._buffer:
            remaining = None if self._deadline is None else self._deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError
            self._conn.settimeout(remaining)
            chunk = self._conn.recv(_RECV_CHUNK_BYTES)
            if not chunk:
                raise _ConnectionClosedError
            self._buffer.extend(chunk)
        line, _, rest = bytes(self._buffer).partition(b"\n")
        self._buffer = bytearray(rest)
        return line


class SandboxForkserver:
    """Runner-side manager for warm template processes keyed by interpreter."""

    def __init__(
        self,
        template_command: Callable[[str, str], list[str]] | None = None,
        *,
        startup_failure_cooldown_seconds: float = _STARTUP_FAILURE_COOLDOWN_SECONDS,
        template_preload: str | None = None,
    ) -> None:
        self._template_command = template_command or _default_template_command
        self._startup_failure_cooldown_seconds = startup_failure_cooldown_seconds
        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._templates: dict[str, _Template] = {}
        self._failed_fingerprints: dict[str, tuple[str, float]] = {}
        self._template_preload = template_preload
        self._may_spawn = True
        self._closed = False
        # The plugin paths a request must opt in to, exactly, to run in a preloading manager's template: None until
        # the worker's setup succeeded, so that no request waits for a preload or runs beside a failed setup.
        self.serves: tuple[str, ...] | None = None

    def warm(self, python_executable: str | None, template_env: dict[str, str] | None, timeout_seconds: float) -> None:
        """Start one template ahead of the first request and wait until it serves."""
        self._warm_template(python_executable or sys.executable, template_env, time.monotonic() + timeout_seconds)

    def execute(
        self,
        *,
        python_executable: str | None,
        template_env: dict[str, str] | None,
        request_env: dict[str, str] | None,
        request_cwd: str | None,
        envelope: str,
        timeout_seconds: float | None,
        startup_timeout_seconds: float,
        bind_stop: Callable[[Callable[[], None]], None],
        on_progress: Callable[[str], None],
    ) -> subprocess.CompletedProcess[str]:
        """Execute one prepared envelope in a fresh fork of the warm template.

        ``timeout_seconds`` of ``None`` lets the request run however long it takes; getting a warm template still
        has ``startup_timeout_seconds``. ``bind_stop`` receives a function that stops the request by hanging up on
        its forked child. ``on_progress`` receives each progress report the child sends before its response.
        """
        now = time.monotonic()
        deadline = None if timeout_seconds is None else now + timeout_seconds
        startup_deadline = deadline if deadline is not None else now + startup_timeout_seconds
        key = python_executable or sys.executable
        return self._request(
            key,
            self._warm_template(key, template_env, startup_deadline),
            request_env=request_env,
            request_cwd=request_cwd,
            envelope=envelope,
            deadline=deadline,
            bind_stop=bind_stop,
            on_progress=on_progress,
        )

    def shutdown(self) -> None:
        """Terminate all template processes and clear cached state."""
        with self._lock:
            templates = list(self._templates.values())
            self._templates.clear()
            self._failed_fingerprints.clear()
            # A preloading manager that shut down starts no template again and keeps none that is starting now.
            self._closed = self._template_preload is not None
            self._may_spawn = not self._closed
        for template in templates:
            _terminate_template(template)

    def _key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def _warm_template(self, key: str, template_env: dict[str, str] | None, deadline: float) -> _Template:
        key_lock = self._key_lock(key)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not key_lock.acquire(timeout=remaining):
            msg = "Timed out waiting for the sandbox forkserver template."
            raise ForkserverTimeoutError(msg)
        try:
            return self._ready_template(
                key=key,
                fingerprint=_template_fingerprint(key, template_env),
                template_env=template_env,
                deadline=deadline,
            )
        finally:
            key_lock.release()

    def _ready_template(
        self,
        *,
        key: str,
        fingerprint: str,
        template_env: dict[str, str] | None,
        deadline: float,
    ) -> _Template:
        template = self._templates.get(key)
        if template is not None and template.process.poll() is not None:
            logger.warning("sandbox_forkserver_template_died", python_executable=key)
            self._discard(key, template)
            template = None
        # A pinned fingerprint must bail out before the recycle check so it
        # cannot tear down a healthy template of another fingerprint.
        failure = self._failed_fingerprints.get(fingerprint)
        if failure is not None:
            message, failed_at = failure
            if time.monotonic() - failed_at < self._startup_failure_cooldown_seconds:
                raise ForkserverStartupError(message)
            self._failed_fingerprints.pop(fingerprint, None)
        if template is not None and template.fingerprint != fingerprint:
            logger.info("sandbox_forkserver_template_recycled", python_executable=key)
            self._discard(key, template)
            template = None
        if template is None:
            template = self._launch_template(key, fingerprint, template_env)
        try:
            self._wait_template_ready(key=key, template=template, deadline=deadline)
        except ForkserverStartupError as exc:
            with self._lock:
                if self._templates.get(key) is template:
                    self._templates.pop(key)
            _terminate_template(template)
            self._failed_fingerprints[fingerprint] = (str(exc), time.monotonic())
            logger.warning("sandbox_forkserver_template_startup_failed", error=str(exc))
            raise
        return template

    def _launch_template(self, key: str, fingerprint: str, template_env: dict[str, str] | None) -> _Template:
        """Start a template outside the manager's lock, which another template's request or a shutdown may need."""
        msg = "The template that preloaded plugins ended, and a preload is tried once."
        with self._lock:
            if not self._may_spawn:
                raise ForkserverStartupError(msg)
            # A preloading manager starts one template in its life: no preload runs twice or under a request.
            self._may_spawn = self._template_preload is None
        template = self._spawn_template(key=key, fingerprint=fingerprint, template_env=template_env)
        with self._lock:
            if not self._closed:
                self._templates[key] = template
                return template
        _terminate_template(template)
        raise ForkserverStartupError(msg)

    def _discard(self, key: str, template: _Template) -> None:
        with self._lock:
            if self._templates.get(key) is template:
                self._templates.pop(key)
        _terminate_template(template)

    def _spawn_template(
        self,
        *,
        key: str,
        fingerprint: str,
        template_env: dict[str, str] | None,
    ) -> _Template:
        runtime_dir = Path(tempfile.mkdtemp(prefix="mindroom-fs-"))
        socket_path = str(runtime_dir / "template.sock")
        stderr_path = runtime_dir / "template.err"
        if self._template_preload is not None:
            template_env = {
                **(os.environ if template_env is None else template_env),
                PRELOAD_ENV: self._template_preload,
            }
        logger.info("sandbox_forkserver_template_spawning", python_executable=key)
        try:
            with stderr_path.open("wb") as stderr_file:
                process = subprocess.Popen(
                    self._template_command(key, socket_path),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                    env=template_env,
                    process_group=None if self._template_preload is None else 0,
                )
        except OSError as exc:
            shutil.rmtree(runtime_dir, ignore_errors=True)
            msg = f"Failed to start sandbox forkserver template: {exc}"
            self._failed_fingerprints[fingerprint] = (msg, time.monotonic())
            raise ForkserverStartupError(msg) from exc
        return _Template(
            fingerprint=fingerprint,
            process=process,
            socket_path=socket_path,
            stderr_path=stderr_path,
            runtime_dir=runtime_dir,
            leads_group=self._template_preload is not None,
        )

    def _wait_template_ready(self, *, key: str, template: _Template, deadline: float) -> None:
        if template.ready:
            return
        while True:
            if template.process.poll() is not None:
                stderr_tail = _stderr_tail(template.stderr_path)
                msg = (
                    f"Sandbox forkserver template exited during startup "
                    f"(code {template.process.returncode}): {stderr_tail}"
                )
                raise ForkserverStartupError(msg)
            if time.monotonic() >= deadline:
                # Startup outlasting one request's budget is not a template
                # failure: keep it importing so a later request finds it warm,
                # and report the same timeout spawn-per-call would have hit.
                logger.info("sandbox_forkserver_template_still_importing", python_executable=key)
                raise ForkserverTimeoutError
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(1.0)
                    probe.connect(template.socket_path)
            except OSError:
                time.sleep(_READY_PROBE_INTERVAL_SECONDS)
            else:
                template.ready = True
                logger.info(
                    "sandbox_forkserver_template_ready",
                    python_executable=key,
                    template_pid=template.process.pid,
                )
                return

    def _send_request(
        self,
        conn: socket.socket,
        key: str,
        template: _Template,
        request_payload: bytes,
        bind_stop: Callable[[Callable[[], None]], None],
        child: _RequestChild,
    ) -> None:
        stopped = threading.Event()

        def stop() -> None:
            # Killing reaches a tool that holds the GIL, which the child's own hang-up
            # watcher cannot; the hang-up still ends a child whose PID is not known yet.
            stopped.set()
            child.kill()
            _hang_up(conn)

        connected = False
        try:
            conn.connect(template.socket_path)
            connected = True
            # Armed before the envelope leaves: a stop accepted while the template warmed
            # up hangs up at once, so sending fails and the request never starts.
            bind_stop(stop)
            conn.sendall(request_payload)
        except TimeoutError as exc:
            raise ForkserverTimeoutError from exc
        except OSError as exc:
            if stopped.is_set():
                raise ForkserverError(_STOPPED_BEFORE_DISPATCH) from exc
            self._discard(key, template)
            msg = f"Failed to reach the sandbox forkserver template: {exc}"
            raise (ForkserverError if connected else ForkserverUnreachableError)(msg) from exc

    def _request(
        self,
        key: str,
        template: _Template,
        *,
        request_env: dict[str, str] | None,
        request_cwd: str | None,
        envelope: str,
        deadline: float | None,
        bind_stop: Callable[[Callable[[], None]], None],
        on_progress: Callable[[str], None],
    ) -> subprocess.CompletedProcess[str]:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            # Never deliver a request the caller has no budget left for; a
            # delivered request forks a child the parent may not learn about.
            raise ForkserverTimeoutError
        request_payload = (
            json.dumps(
                {"env": request_env, "cwd": request_cwd, "envelope": envelope, "timeout_seconds": remaining},
            ).encode("utf-8")
            + b"\n"
        )
        try:
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        except OSError as exc:
            msg = f"Failed to open a sandbox forkserver connection: {exc}"
            raise ForkserverError(msg) from exc
        child = _RequestChild()
        try:
            # Handing a job's request over still has a bound; only waiting for its response does not.
            conn.settimeout(remaining if remaining is not None else _CHILD_REQUEST_READ_TIMEOUT_SECONDS)
            self._send_request(conn, key, template, request_payload, bind_stop, child)
            reader = _SocketLineReader(conn, deadline)
            try:
                child.started(int(json.loads(reader.read_line())["pid"]))
                while "progress" in (response := json.loads(reader.read_line())):
                    on_progress(str(response["progress"]))
                returncode = int(response["returncode"])
                stdout_text = str(response["stdout"])
                stderr_text = str(response["stderr"])
            except TimeoutError as exc:
                # At its deadline the child is still running, maybe holding the GIL in a
                # long C call that a hang-up cannot interrupt, so kill it as before.
                child.kill()
                raise ForkserverTimeoutError from exc
            except (_ConnectionClosedError, OSError, ValueError, KeyError, TypeError) as exc:
                if template.process.poll() is not None:
                    self._discard(key, template)
                msg = "Sandbox forkserver child exited without returning a response."
                raise ForkserverError(msg) from exc
        finally:
            child.end()
            conn.close()
        return subprocess.CompletedProcess(
            args=["sandbox-forkserver", key],
            returncode=returncode,
            stdout=stdout_text,
            stderr=stderr_text,
        )


_STOPPED_BEFORE_DISPATCH = "Sandbox forkserver request was stopped before it was sent."


def _hang_up(conn: socket.socket) -> None:
    """Stop one request; after the request ended its socket is closed and this does nothing."""
    with suppress(OSError):
        conn.shutdown(socket.SHUT_RDWR)


_forkserver: SandboxForkserver | None = None
_forkserver_lock = threading.Lock()


def get_sandbox_forkserver() -> SandboxForkserver:
    """Return the process-wide forkserver manager, creating it on first use."""
    global _forkserver
    with _forkserver_lock:
        if _forkserver is None:
            _forkserver = SandboxForkserver()
            atexit.register(_forkserver.shutdown)
        return _forkserver


# The manager whose one template imports the worker's opt-in plugins first, until that preload is given up.
_preloading_forkserver: SandboxForkserver | None = None


def start_preloading_forkserver(template_preload: str) -> SandboxForkserver:
    """Add and return this process's manager of the one template that imports ``template_preload`` before it serves.

    The plain manager's templates never import it, for the requests it does not suit and once it is given up.
    """
    global _preloading_forkserver
    with _forkserver_lock:
        _preloading_forkserver = SandboxForkserver(template_preload=template_preload)
        atexit.register(_preloading_forkserver.shutdown)
        return _preloading_forkserver


def preloading_forkserver() -> SandboxForkserver | None:
    """Return the manager of the preloading template, or None when there is no preload or it was given up."""
    return _preloading_forkserver


def abandon_preload(error: str | None) -> None:
    """Give the preload up for good, killing its template and group; a worker that shuts down has no ``error``."""
    global _preloading_forkserver
    with _forkserver_lock:
        forkserver, _preloading_forkserver = _preloading_forkserver, None
    if forkserver is not None:
        if error is not None:
            logger.warning("sandbox_forkserver_plugin_preload_failed", error=error)
        forkserver.shutdown()


def threads_and_open_files() -> tuple[int, int]:
    """Return how many threads and open files this process has, which every process forked from it would share.

    Where the system does not tell, only the threads Python started count.
    """
    try:
        return len(list(Path("/proc/self/task").iterdir())), len(list(Path("/proc/self/fd").iterdir()))
    except OSError:
        return threading.active_count(), 0


def serve_template(
    socket_path: str,
    run_payload: Callable[[str, Callable[[str], None]], tuple[int, str, str]],
) -> int:
    """Template process main loop: accept one connection per request and fork.

    ``run_payload`` executes one envelope and receives the function that sends its progress to the runner.

    Runs inside ``python -m mindroom.api.sandbox_runner --sandbox-forkserver-template``
    after the heavy runtime import has completed. Must stay fork-safe: no
    threads, event loops, or network clients before forking.
    """
    if (thread_count := threading.active_count()) > 1:
        msg = (
            f"Sandbox forkserver template must be single-threaded before forking; "
            f"found {thread_count} threads after the runtime import."
        )
        raise RuntimeError(msg)
    parent_pid = os.getppid()
    # Auto-reap forked request children; each child restores SIG_DFL for its
    # own tool subprocesses immediately after fork.
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(socket_path)
        server.listen(_TEMPLATE_LISTEN_BACKLOG)
        server.settimeout(_TEMPLATE_ACCEPT_POLL_SECONDS)
        while True:
            try:
                conn, _addr = server.accept()
            except TimeoutError:
                if os.getppid() != parent_pid:
                    # Orphaned: the runner died without running its cleanup
                    # (e.g. SIGKILL), so remove our runtime dir ourselves.
                    shutil.rmtree(Path(socket_path).parent, ignore_errors=True)
                    return 0
                continue
            try:
                child_pid = os.fork()
            except OSError:
                # Fork pressure (e.g. EAGAIN) fails this one request via EOF on
                # the connection; the template keeps serving.
                conn.close()
                continue
            if child_pid == 0:
                server.close()
                _child_main(conn, run_payload)
            conn.close()
    finally:
        server.close()


def _child_main(
    conn: socket.socket,
    run_payload: Callable[[str, Callable[[str], None]], tuple[int, str, str]],
) -> NoReturn:
    """Fork-child request handler; never returns to the template loop."""
    # Lead a process group, outside the template's, so stopping the request stops what its tool started.
    os.setsid()
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    exit_code = 1
    try:
        _send_json(conn, {"pid": os.getpid()})
        reader = _SocketLineReader(conn, time.monotonic() + _CHILD_REQUEST_READ_TIMEOUT_SECONDS)
        try:
            request_line = reader.read_line()
        except _ConnectionClosedError:
            # Ready-wait probe connections close without sending a request line.
            request_line = b""
        if request_line.strip():
            exit_code = _run_child_request(conn, _parse_child_request(request_line), run_payload)
    except BaseException:
        with suppress(Exception):
            _send_json(
                conn,
                {
                    "returncode": 1,
                    "stdout": "",
                    "stderr": f"Sandbox forkserver child failed: {traceback.format_exc()}",
                },
            )
    with suppress(Exception):
        conn.close()
    os._exit(exit_code)


def _parse_child_request(request_line: bytes) -> _ChildRequest:
    payload = json.loads(request_line)
    return _ChildRequest(
        env=payload["env"],
        cwd=payload["cwd"],
        envelope=payload["envelope"],
        timeout_seconds=payload["timeout_seconds"],
    )


def _run_child_request(
    conn: socket.socket,
    request: _ChildRequest,
    run_payload: Callable[[str, Callable[[str], None]], tuple[int, str, str]],
) -> int:
    if request.timeout_seconds is not None:
        # Self-destruct backstop for the rare case where the runner never learned
        # this child's pid; the grace keeps the runner-side SIGKILL primary.
        signal.alarm(max(1, math.ceil(request.timeout_seconds + _CHILD_TIMEOUT_GRACE_SECONDS)))
    if request.env is not None:
        os.environ.clear()
        os.environ.update(request.env)
    if request.cwd is not None:
        os.chdir(request.cwd)
    if _wait_until_readable(conn, timeout=0):
        # The runner hung up while handing this request over; never start it.
        return 1
    answered = threading.Event()
    threading.Thread(target=_exit_when_runner_hangs_up, args=(conn, answered), daemon=True).start()
    # Tool threads report progress too; one lock keeps every line whole and the response last.
    lines = threading.Lock()

    def report(text: str) -> None:
        with lines, suppress(OSError):
            _send_json(conn, {"progress": text})

    returncode, stdout_text, stderr_text = run_payload(request.envelope, report)
    with lines:
        answered.set()
        conn.settimeout(_CHILD_RESPONSE_WRITE_TIMEOUT_SECONDS)
        _send_json(conn, {"returncode": returncode, "stdout": stdout_text, "stderr": stderr_text})
    return 0


def _exit_when_runner_hangs_up(conn: socket.socket, answered: threading.Event) -> None:
    """Exit when the runner stops this request; it sends nothing after the request line, so readable means hung up.

    A stopped request also kills what its tool started; a hang-up after the response keeps what the tool left running.
    """
    _wait_until_readable(conn, timeout=None)
    if not answered.is_set():
        with suppress(OSError):
            os.killpg(0, signal.SIGKILL)
    os._exit(1)


def _wait_until_readable(conn: socket.socket, *, timeout: float | None) -> bool:
    """Wait for socket readability without select()'s descriptor limit."""
    with selectors.DefaultSelector() as selector:
        selector.register(conn, selectors.EVENT_READ)
        return bool(selector.select(timeout))


def _send_json(conn: socket.socket, payload: dict[str, object]) -> None:
    conn.sendall(json.dumps(payload).encode("utf-8") + b"\n")
