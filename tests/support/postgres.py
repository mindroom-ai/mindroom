"""Disposable Postgres infrastructure for store parity tests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager
    from uuid import UUID

    from psycopg import Connection
    from xdist.workermanage import WorkerController

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.postgres_utils import PostgresPoolSettings


_POSTGRES_STARTUP_TIMEOUT_SECONDS = 30

# The event journal orders text in SQL, in SQLite, and in Python, and those
# three must agree. An Alpine image cannot show a disagreement: every musl
# locale sorts like C, so a missing `COLLATE "C"` looks correct there and
# breaks against a glibc server. The journal's server is therefore glibc.
_POSTGRES_JOURNAL_RUN_ID_STASH_KEY = pytest.StashKey[str]()
_POSTGRES_OWNER_FD_STASH_KEY = pytest.StashKey[int]()
_POSTGRES_JOURNAL_CONTAINER_PREFIX = "mindroom-postgres-journal-test-"
_POSTGRES_JOURNAL_IMAGE = "postgres:16"
_POSTGRES_JOURNAL_LOCALE = "en_US.utf8"

# `postgres:16` declares `VOLUME /var/lib/postgresql/data`, so every container
# started from it is handed an anonymous volume. That volume does not die with
# the container: `docker rm -f` without `-v` removes the container and orphans
# the volume, and only a container that exits on its own reaches `--rm`'s
# volume-removing path. A suite that starts a server per run therefore left one
# dangling ~50 MB data directory behind per run forever -- observed here at 742
# volumes and 169 GB, which filled the root filesystem.
#
# Mounting a tmpfs over the data directory means no volume is ever created, so
# there is nothing to leak down any exit path: clean teardown, `rm -f`, SIGKILL,
# or a reboot. The database is thrown away at the end of the run either way, so
# nothing of value was on disk.
#
# If this ever regresses, know that it is deliberately hard to see: the volumes
# live under Docker's storage root, which is unreadable without privileges, so
# `du -x /` under-reports by the entire leak while `df` counts it. Trust `df`
# and `docker system df -v`, not `du`.
_POSTGRES_JOURNAL_DATA_DIR = "/var/lib/postgresql/data"
# A cap, not an allocation: tmpfs pages are only backed as they are written.
# Each test drops its schemas, but the shared server retains WAL and catalogs.
# Docker's default of half of host RAM is left behind on purpose -- an uncapped
# runaway on a shared machine is the same class of failure as the disk leak.
_POSTGRES_JOURNAL_TMPFS_SIZE = "4g"

# A killed run reaches no teardown, so its container outlives it forever. The
# tmpfs above means such a container no longer strands storage, but it still
# holds memory and a published port, and nothing ever collects it.
#
# Nothing outside the run may collect it either. Up to seventeen worktrees run
# this suite at once on this host, so a sweeper that matched on the name prefix,
# the image, or the label would destroy a live run's server. Recording the
# owning PID does not fix that -- PIDs are recycled -- and a lifetime cap just
# picks a different run to kill. Every one of those needs a guess about whether
# an owner is alive, and a wrong guess kills someone's suite.
#
# With same-kernel Docker the container watches its owner. The owner holds
# the write end of a FIFO open for the whole session and never sends
# anything through it. The kernel closes that end when the owning process dies,
# however it dies, and the container's read then returns EOF. The container
# shuts itself down, which is also the only exit path `--rm` collects, so a
# killed run's container removes itself with no sweeper in sight.
#
# Ordering is what makes the fact exact. The owner opens its end *before*
# `docker run`, so from the container's first instant "no writer" can only mean
# a dead owner, never one that has not arrived yet. That is why the watcher
# opens with O_NONBLOCK, which on a FIFO succeeds whether or not a writer is
# present, and only then reads blocking: an owner that died during container
# startup reports EOF immediately instead of blocking the open forever.
# With VM-backed Docker even a shared FIFO path cannot share kernel state;
# in that case a detached watcher reads the same FIFO on the host instead.
_POSTGRES_OWNER_MOUNT_DIR = "/mindroom-run-owner"
_POSTGRES_OWNER_PIPE_NAME = "alive"
# A watcher that cannot open the pipe exits without signalling anything, so its
# `&&` never fires. Losing the reaper leaks one container; signalling on
# anything other than the owner's death would kill a live server, and that is
# the outcome worth spending a leak to avoid.
_POSTGRES_OWNER_WATCH_COMMAND = (
    "perl -e '"
    "use Fcntl;"
    " sysopen(my $pipe, $ARGV[0], O_RDONLY | O_NONBLOCK) or exit 1;"
    " fcntl($pipe, F_SETFL, 0) or exit 1;"
    " 1 while sysread($pipe, my $ignored, 4096) > 0;"
    f"' {_POSTGRES_OWNER_MOUNT_DIR}/{_POSTGRES_OWNER_PIPE_NAME}"
)
# The server deliberately does not run as PID 1, and that is the whole point of
# this shell. Orphaned processes are reparented to PID 1, so a postmaster in
# that slot ends up reaping this watcher -- and `CleanupBackend` reads any child
# exiting with a status other than 0 or 1 as a crashed backend. Measured against
# `postgres:16`: an unrelated child exiting 2 produced "server process (PID 7)
# exited with exit code 2", then "terminating any other active server processes"
# and "all server processes terminated; reinitializing". Every live connection
# died. A watcher SIGKILLed under memory pressure would do that to a healthy
# run, which is exactly the harm this whole mechanism exists to prevent. Keeping
# a shell at PID 1 puts the watcher outside the postmaster's sight completely.
#
# The shell waits only on the server, so a server that exits on its own still
# ends the container exactly as it did before.
#
# SIGINT alone is not enough, and this was measured rather than reasoned about.
# Once the postmaster is serving, SIGINT is its fast shutdown and the image's
# own STOPSIGNAL, and the container exits within a second of the owner dying.
# During bootstrap the signal goes to `docker-entrypoint.sh` instead, which is
# running `initdb` and a temporary server, and it survives: an owner killed in
# that window left the container running, still up ninety seconds later and
# serving happily, which is precisely the leak this mechanism exists to stop.
# A pytest run killed in its first couple of seconds is not a rare shape.
#
# So the watcher escalates. SIGINT first, so a live cluster still gets its
# clean fast shutdown, then SIGKILL if the process is still there. SIGKILL
# cannot be refused by any bootstrap phase, `wait` then returns, PID 1 exits,
# and `--rm` collects the container. Losing a fast shutdown costs nothing here:
# the data directory is a throwaway tmpfs that the container is about to drop.
_POSTGRES_OWNER_SHUTDOWN_GRACE_SECONDS = 5

# One shared server serves every xdist worker, and `postgres:16` ships
# `max_connections = 100`. `PostgresBackend.open` takes five connections per
# store -- one serialized writer plus a four-connection reader pool -- so the
# default is exhausted by twenty concurrent stores. `-n auto` on this host is
# thirty-two workers, which is a hundred and sixty.
#
# Measured, with only `-n` differing over the same 348 tests: `-n 32` produced
# 137 errors and 1 failure, every one `FATAL: sorry, too many clients already`,
# and `-n 16` produced none. That is a property of the worker count and not of
# any test, which is why it has been read as flakiness so many times.
#
# The cap is a slot count, not an allocation: an unused slot costs a few hundred
# bytes of shared memory, while a backend process only exists once something
# connects. Five hundred leaves room for a bigger `-n auto` and for several
# stores per worker without ever being the reason a run goes red.
_POSTGRES_JOURNAL_MAX_CONNECTIONS = 500
_POSTGRES_JOURNAL_ENTRYPOINT_SCRIPT = f"""\
docker-entrypoint.sh postgres -c max_connections={_POSTGRES_JOURNAL_MAX_CONNECTIONS} &
server=$!
({_POSTGRES_OWNER_WATCH_COMMAND} && {{
    kill -INT "$server" 2>/dev/null
    sleep {_POSTGRES_OWNER_SHUTDOWN_GRACE_SECONDS}
    kill -KILL "$server" 2>/dev/null
}}) &
wait "$server"
"""
_test_postgres_schemas: list[tuple[str, str]] = []
_test_postgres_schemas_lock = Lock()


@contextmanager
def trace_protocol(conn: Connection, path: Path) -> Iterator[None]:
    """Capture libpq traffic across checkouts of one connection."""
    with path.open("wb") as trace:
        conn.pgconn.trace(trace.fileno())
        try:
            yield
        finally:
            conn.pgconn.untrace()


def _wait_for_postgres_container(database_url: str) -> None:
    import psycopg  # noqa: PLC0415

    deadline = time.monotonic() + _POSTGRES_STARTUP_TIMEOUT_SECONDS
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with psycopg.connect(database_url, connect_timeout=1):
                return
        except psycopg.OperationalError as exc:
            last_error = exc
            time.sleep(0.25)
    msg = "Postgres test container did not become ready"
    raise RuntimeError(msg) from last_error


def _create_postgres_worker_database(database_url: str, worker_id: str) -> str:
    """Create an isolated database for one worker on the shared Postgres server."""
    import psycopg  # noqa: PLC0415
    from psycopg import sql  # noqa: PLC0415

    database_name = f"mindroom_{worker_id}"
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name)))
    return f"{database_url.rsplit('/', 1)[0]}/{database_name}"


def _wait_for_postgres_container_port(docker: str, container_name: str) -> str:
    """Wait for Docker to publish a shared container's random host port."""
    deadline = time.monotonic() + _POSTGRES_STARTUP_TIMEOUT_SECONDS
    last_error = ""
    while time.monotonic() < deadline:
        result = subprocess.run(
            [docker, "port", container_name, "5432/tcp"],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            mapped_port = result.stdout.strip().splitlines()[-1]
            _, port = mapped_port.rsplit(":", 1)
            return f"postgresql://cache:test@127.0.0.1:{port}/mindroom"
        last_error = result.stderr.strip()
        time.sleep(0.05)
    msg = f"Postgres test container did not publish a port: {last_error}"
    raise RuntimeError(msg)


def _wait_for_conflicting_postgres_container(docker: str, container_name: str) -> str:
    """Return the state of the container that already holds ``container_name``.

    Docker reserves a container's name when ``create`` starts and registers the
    container itself only when ``create`` finishes. Every worker that loses the
    race to create the shared server therefore sees ``Conflict`` from ``run``
    and ``no such object`` from ``inspect`` until the winner's create completes
    -- a window that widens under load, which is precisely when the whole suite
    is running. One inspect samples that window and reads a race as a broken
    machine. The name is known to be taken, so wait for the container behind it.
    """
    deadline = time.monotonic() + _POSTGRES_STARTUP_TIMEOUT_SECONDS
    last_error = ""
    while time.monotonic() < deadline:
        result = subprocess.run(
            [docker, "inspect", "--format", "{{.State.Status}}", container_name],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return result.stdout.strip()
        last_error = result.stderr.strip()
        time.sleep(0.05)
    msg = f"Postgres journal container {container_name} never became inspectable: {last_error}"
    raise RuntimeError(msg)


def _postgres_container_name(run_id: str, prefix: str) -> str:
    """Return the deterministic disposable Postgres container name for one test run."""
    return f"{prefix}{run_id}"


# The controller creates the pipe and every worker mounts it, so they must agree
# on its directory. Use the root conftest captured before pytest-shm contains each process's temp files.
_OWNER_PIPE_ROOT: Path = getattr(
    sys.modules.get("tests.conftest") or sys.modules.get("conftest"),
    "_HOST_TEMP_ROOT",
    None,
) or Path(tempfile.gettempdir())
_DOCKER_IMAGE_MIRROR_PREFIXES = ("mirror.gcr.io/library", "public.ecr.aws/docker/library")
_DOCKER_PULL_MAX_ROUNDS = 3
_DOCKER_PULL_BASE_DELAY_SECONDS = 1.0
_DOCKER_PULL_TRANSIENT_ERROR = re.compile(
    r"\b(?:429|500|502|503|504)\b|too many requests|toomanyrequests|tls handshake timeout|i/o timeout|"
    r"connection reset|unexpected eof|temporary failure|service unavailable|bad gateway|gateway timeout",
    re.IGNORECASE,
)


def _cached_docker_image(docker: str, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if subprocess.run([docker, "image", "inspect", candidate], check=False, capture_output=True).returncode == 0:
            return candidate
    return None


def ensure_docker_library_image(docker: str, image: str) -> str:
    """Return a cached official image ref, serializing cold pulls across pytest workers."""
    candidates = tuple(f"{prefix}/{image}" for prefix in _DOCKER_IMAGE_MIRROR_PREFIXES)
    if cached := _cached_docker_image(docker, candidates):
        return cached

    from mindroom.file_locks import advisory_file_lock  # noqa: PLC0415

    # Use the temp root captured before pytest-shm redirects each worker's TMPDIR.
    user = os.getuid()
    key = hashlib.sha256("\n".join(candidates).encode()).hexdigest()
    lock_path = _OWNER_PIPE_ROOT / f"mindroom-pytest-docker-images-{user}" / f"{key}.lock"
    errors: list[str] = []
    with advisory_file_lock(lock_path, exclusive=True):
        if cached := _cached_docker_image(docker, candidates):
            return cached

        for round_index in range(_DOCKER_PULL_MAX_ROUNDS):
            transient = False
            for candidate in candidates:
                command = [docker, "pull", "--quiet", candidate]
                result = subprocess.run(command, check=False, capture_output=True, text=True)
                if result.returncode == 0:
                    return candidate
                error = f"{result.stderr}\n{result.stdout}".strip()
                label = f"{candidate} (round {round_index + 1}, exit {result.returncode})"
                errors.append(f"{label}: {error or 'no output'}")
                transient = transient or _DOCKER_PULL_TRANSIENT_ERROR.search(error) is not None

            if not transient or round_index + 1 == _DOCKER_PULL_MAX_ROUNDS:
                break
            time.sleep(_DOCKER_PULL_BASE_DELAY_SECONDS * (2**round_index))

    details = "\n".join(errors)
    msg = f"Could not pull official Docker image {image}:\n{details}"
    raise RuntimeError(msg)


def _owner_pipe_dir(run_id: str) -> Path:
    """Return the host directory holding one run's owner pipe."""
    return _OWNER_PIPE_ROOT / f"mindroom-pytest-owner-{run_id}"


def _hold_owner_pipe(run_id: str) -> int:
    """Return the FIFO writer held by this run until teardown or process death.

    Opening read-write avoids waiting for a reader that has not started yet.
    The watcher sees EOF when the kernel closes the final writer, even under
    SIGKILL, or when ordinary teardown closes it explicitly.
    """
    directory = _owner_pipe_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    pipe = directory / _POSTGRES_OWNER_PIPE_NAME
    os.mkfifo(pipe)
    return os.open(pipe, os.O_RDWR)


def _docker_shares_host_kernel(docker: str) -> bool | None:
    result = subprocess.run(
        [docker, "info", "--format", "{{.OSType}}\t{{.KernelVersion}}\t{{.Name}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        return None
    docker_host = os.environ.get("DOCKER_HOST", "")
    fields = result.stdout.strip().split("\t")
    if len(fields) != 3:
        return False
    os_type, kernel, name = fields
    if sys.platform != "linux" or os.environ.get("DOCKER_CONTEXT", "") not in {"", "default"}:
        return False
    host = os.uname()
    return (
        (not docker_host or docker_host.startswith("unix://"))
        and os_type.lower() == "linux"
        and (kernel, name) == (host.release, host.nodename)
        and name.lower() != "docker-desktop"
    )


def _postgres_run_command(
    docker: str,
    container_name: str,
    run_id: str,
    image: str,
    *,
    use_container_owner_watch: bool = True,
) -> list[str]:
    """Return the argv that starts one disposable Postgres journal server."""
    # The same-kernel watcher only needs read access to the host FIFO.
    owner_mount = (
        ["-v", f"{_owner_pipe_dir(run_id)}:{_POSTGRES_OWNER_MOUNT_DIR}:ro"] if use_container_owner_watch else []
    )
    entrypoint = (
        ["--entrypoint", "bash", image, "-c", _POSTGRES_JOURNAL_ENTRYPOINT_SCRIPT]
        if use_container_owner_watch
        else [image, "postgres", "-c", f"max_connections={_POSTGRES_JOURNAL_MAX_CONNECTIONS}"]
    )
    return [
        docker, "run", "--rm", "-d",
        "--name", container_name,
        "--label", f"mindroom.pytest.run={run_id}",
        # Keeps the image's declared anonymous volume from ever existing.
        "--tmpfs", f"{_POSTGRES_JOURNAL_DATA_DIR}:size={_POSTGRES_JOURNAL_TMPFS_SIZE}",
        *owner_mount,
        "-e", "POSTGRES_USER=cache",
        "-e", "POSTGRES_PASSWORD=test",
        "-e", "POSTGRES_DB=mindroom",
        "-e", f"LANG={_POSTGRES_JOURNAL_LOCALE}",
        "-e", f"POSTGRES_INITDB_ARGS=--locale={_POSTGRES_JOURNAL_LOCALE}",
        "-p", "127.0.0.1::5432",
        *entrypoint,
    ]  # fmt: skip


def _remove_postgres_container(docker: str, container_name: str) -> None:
    """Remove one disposable Postgres container, and anything it owns, if it exists."""
    # `-v` because a bare `rm -f` orphans a container's anonymous volumes. The
    # data directory is a tmpfs so today there are none, but a removal that
    # takes the container's storage with it is what the caller means, and it
    # keeps a future mount from quietly reopening the leak this replaced.
    result = subprocess.run(
        [docker, "rm", "-f", "-v", container_name],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 or "No such container" in result.stderr:
        return
    msg = f"Could not remove Postgres test container {container_name}: {result.stderr.strip()}"
    raise RuntimeError(msg)


def configure_postgres_worker(node: WorkerController) -> None:
    """Own the shared Postgres server's run from the xdist controller.

    The controller holds the owner pipe rather than a worker because it is the
    only participant that outlives all of them: a worker that runs out of work
    shuts down while the others are still querying the server, and the worker
    that happened to create the container is not special in that respect.

    Nodes are configured before they run tests, so the pipe exists before any
    worker can start the container -- the ordering the watcher depends on.
    """
    if _POSTGRES_JOURNAL_RUN_ID_STASH_KEY in node.config.stash:
        return
    run_id = node.workerinput["testrunuid"]
    node.config.stash[_POSTGRES_OWNER_FD_STASH_KEY] = _hold_owner_pipe(run_id)
    node.config.stash[_POSTGRES_JOURNAL_RUN_ID_STASH_KEY] = run_id


def finish_postgres_session(session: pytest.Session) -> None:
    """Release the shared Postgres server once every xdist worker has finished."""
    if hasattr(session.config, "workerinput"):
        return
    stash = session.config.stash
    run_id = stash.get(_POSTGRES_JOURNAL_RUN_ID_STASH_KEY, None)
    if run_id is None:
        return
    owner_fd = stash[_POSTGRES_OWNER_FD_STASH_KEY]
    del stash[_POSTGRES_JOURNAL_RUN_ID_STASH_KEY]
    del stash[_POSTGRES_OWNER_FD_STASH_KEY]
    remove_dir = False
    try:
        docker = shutil.which("docker")
        if docker is not None and subprocess.run([docker, "info"], check=False, capture_output=True).returncode == 0:
            _remove_postgres_container(docker, _postgres_container_name(run_id, _POSTGRES_JOURNAL_CONTAINER_PREFIX))
        remove_dir = True
    except RuntimeError as exc:
        warnings.warn(pytest.PytestWarning(str(exc)), stacklevel=1)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    finally:
        _release_owner_pipe(run_id, owner_fd, remove_dir=remove_dir)


def _release_owner_pipe(run_id: str, owner_fd: int, *, remove_dir: bool = True) -> None:
    try:
        # An unresolved Docker operation can leave a watcher that still
        # needs to open this path to observe EOF from the closed writer.
        if remove_dir:
            shutil.rmtree(_owner_pipe_dir(run_id), ignore_errors=True)
    finally:
        os.close(owner_fd)


def _ignore_tia_harness_spawns() -> AbstractContextManager[None]:
    probe = sys.modules.get("scripts.testing.pytest_probe")
    return nullcontext() if probe is None else probe.ignore_harness_spawns()


def _run_with_host_owner_watch(command: list[str], run_id: str) -> subprocess.CompletedProcess[str]:
    from tests.support import postgres_owner_watch  # noqa: PLC0415

    pipe = _owner_pipe_dir(run_id) / _POSTGRES_OWNER_PIPE_NAME
    result_r, result_w = os.pipe()
    with os.fdopen(result_r, encoding="utf-8") as reader, os.fdopen(result_w, "wb") as writer:
        watcher_argv = [
            sys.executable, "-I", postgres_owner_watch.__file__, str(pipe), str(result_w),
            str(_POSTGRES_STARTUP_TIMEOUT_SECONDS), *command,
        ]  # fmt: skip
        # The launcher forks and exits immediately, leaving only the detached
        # watcher running, with no inherited FIFO writer from the test owner.
        with subprocess.Popen(
            watcher_argv,
            start_new_session=True,
            close_fds=True,
            pass_fds=(result_w,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ):
            writer.close()
        msg = "Postgres test owner watcher did not report a valid Docker launch result"
        try:
            result = json.load(reader)
        except ValueError as exc:
            raise RuntimeError(msg) from exc
        match result:
            case {"returncode": int(code), "stdout": str(stdout), "stderr": str(stderr)}:
                return subprocess.CompletedProcess(command, code, stdout, stderr)
        raise RuntimeError(msg)


def postgres_journal_server(worker_id: str, testrun_uid: str) -> Iterator[str]:
    """Start or reuse one glibc Postgres server for event-journal parity tests.

    Only a machine that cannot run Docker at all skips. Every other failure
    raises, because a skip here silently deletes the PostgreSQL half of a suite
    whose entire claim is that its rules hold on both backends, and a suite that
    proves half of what it says it proves still exits 0.
    """
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker is required for Postgres event-journal parity tests")
    with _ignore_tia_harness_spawns():
        use_container_owner_watch = _docker_shares_host_kernel(docker)
        if use_container_owner_watch is None:
            pytest.skip("Docker daemon is unavailable for Postgres event-journal parity tests")
        image = ensure_docker_library_image(docker, _POSTGRES_JOURNAL_IMAGE)

    shared_across_workers = worker_id != "master"
    run_id = testrun_uid if shared_across_workers else uuid.uuid4().hex
    container_name = _postgres_container_name(run_id, _POSTGRES_JOURNAL_CONTAINER_PREFIX)
    # Under xdist the controller already owns the FIFO before workers start.
    owner_fd = None if shared_across_workers else _hold_owner_pipe(run_id)
    launch_resolved = False
    created_container = False
    try:
        with _ignore_tia_harness_spawns():
            command = _postgres_run_command(
                docker,
                container_name,
                run_id,
                image,
                use_container_owner_watch=use_container_owner_watch,
            )
            run_result = (
                subprocess.run(command, check=False, capture_output=True, text=True)
                if use_container_owner_watch
                else _run_with_host_owner_watch(command, run_id)
            )
            created_container = run_result.returncode == 0
            launch_resolved = True
            if not created_container:
                if "is already in use by container" not in run_result.stderr:
                    msg = f"Could not start Postgres journal container: {run_result.stderr.strip()}"
                    raise RuntimeError(msg)
                status = _wait_for_conflicting_postgres_container(docker, container_name)
                if status in {"dead", "exited"}:
                    msg = f"Shared Postgres journal container is {status}"
                    raise RuntimeError(msg)

        with _ignore_tia_harness_spawns():
            database_url = _wait_for_postgres_container_port(docker, container_name)
        _wait_for_postgres_container(database_url)
        if shared_across_workers:
            database_url = _create_postgres_worker_database(database_url, worker_id)
        yield database_url
    finally:
        if owner_fd is not None:
            remove_dir = launch_resolved and not created_container
            try:
                # Only the run that created the container may destroy it.
                if created_container:
                    with _ignore_tia_harness_spawns():
                        _remove_postgres_container(docker, container_name)
                    remove_dir = True
            finally:
                _release_owner_pipe(run_id, owner_fd, remove_dir=remove_dir)


@dataclass(frozen=True, slots=True)
class PostgresSchemaTarget:
    """One isolated schema, usable with explicit qualification or a scoped test DSN."""

    database_url: str = field(repr=False)
    schema: str
    scoped_url: str = field(repr=False)

    def store_database(
        self,
        *,
        pool: PostgresPoolSettings | None = None,
        expected_generation: UUID | None = None,
    ) -> ResolvedStoreDatabase:
        """Resolve this target for a store that explicitly qualifies its relations."""
        from mindroom.config.database import ResolvedStoreDatabase  # noqa: PLC0415
        from mindroom.postgres_utils import PostgresPoolSettings  # noqa: PLC0415

        return ResolvedStoreDatabase(
            backend="postgres",
            database_url=self.database_url,
            postgres_schema=self.schema,
            pool=pool if pool is not None else PostgresPoolSettings(),
            expected_generation=expected_generation,
        )


def postgres_schema_target(database_url: str, *, prefix: str) -> PostgresSchemaTarget:
    """Create a fresh schema on the shared Postgres test server."""
    from psycopg import connect, sql  # noqa: PLC0415

    from mindroom.postgres_utils import validate_postgres_schema_name  # noqa: PLC0415

    schema = validate_postgres_schema_name(f"{prefix}_{uuid.uuid4().hex}")
    with connect(database_url, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    register_test_postgres_schema(database_url, schema)
    separator = "&" if "?" in database_url else "?"
    return PostgresSchemaTarget(database_url, schema, f"{database_url}{separator}options=-csearch_path%3D{schema}")


def register_test_postgres_schema(database_url: str, schema: str) -> None:
    """Claim a schema on this worker's test database, even if the test will create it later."""
    with _test_postgres_schemas_lock:
        _test_postgres_schemas.append((database_url, schema))


def cleanup_test_postgres_schemas() -> None:
    """Release this case's storage while leaving the session server available for the next case."""
    with _test_postgres_schemas_lock:
        targets = _test_postgres_schemas.copy()
        _test_postgres_schemas.clear()
    if not targets:
        return

    from psycopg import connect, errors, sql  # noqa: PLC0415

    if (postgres_utils := sys.modules.get("mindroom.postgres_utils")) is not None:
        postgres_utils.close_all_postgres_pools()

    schemas_by_url: dict[str, list[str]] = {}
    for database_url, schema in targets:
        schemas_by_url.setdefault(database_url, []).append(schema)
    for database_url, schemas in schemas_by_url.items():
        statement = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.SQL(", ").join(map(sql.Identifier, schemas)))
        with connect(database_url, autocommit=True, connect_timeout=5) as db:
            db.execute("SET lock_timeout = '1s'")
            try:
                db.execute(statement)
            except errors.LockNotAvailable:
                # A failed test can leave a transaction open. Each worker owns its own database.
                db.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = current_database() AND pid <> pg_backend_pid()",
                )
                db.execute(statement)


def postgres_journal_schema_url(database_url: str) -> str:
    """Return a DSN onto one fresh, empty schema of ``database_url``.

    The Postgres server is shared by every test in a worker, so isolation has
    to come from somewhere. A private schema pinned into the DSN gives it
    without a private server, and because the pin travels with the DSN rather
    than with a connection, two stores opened from the same string see the
    same tables -- which is what a test about two connections racing needs.
    """
    return postgres_schema_target(database_url, prefix="journal").scoped_url
