"""Tests for the disposable Postgres pytest harness."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import time
import uuid
from contextlib import closing, contextmanager, nullcontext, suppress
from errno import EBADF
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tests.support import postgres

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from psycopg import Connection
    from pytest_mock import MockerFixture


@pytest.fixture(scope="module")
def check_postgres_storage(postgres_journal_url: str) -> Iterator[Callable[[int], None]]:
    """Measure storage outside the function-scoped cleanup, with an unrelated schema to preserve."""
    from psycopg import connect  # noqa: PLC0415

    def storage() -> tuple[set[str], int]:
        with connect(postgres_journal_url) as db:
            schemas = db.execute("SELECT nspname FROM pg_namespace WHERE nspname !~ '^pg_'").fetchall()
            size = db.execute("SELECT pg_database_size(current_database())").fetchone()
        assert size is not None
        return {name for (name,) in schemas}, size[0]

    with connect(postgres_journal_url, autocommit=True) as db:
        db.execute("CREATE SCHEMA harness_untracked")
    try:
        original_schemas, original_size = storage()

        def check(active: int) -> None:
            schemas, size = storage()
            assert original_schemas <= schemas
            assert len(schemas - original_schemas) == active
            # Catalogs may grow a little, but even one retained payload below exceeds this budget.
            assert size < original_size + 4 * 1024**2

        yield check
        check(0)
    finally:
        with connect(postgres_journal_url, autocommit=True) as db:
            db.execute("DROP SCHEMA harness_untracked")


@pytest.mark.usefixtures("journal_store", "conversation_database", "workflow_database")
@pytest.mark.parametrize(
    ("journal_database", "conversation_database", "workflow_database"),
    [("postgres",) * 3],
    indirect=True,
)
@pytest.mark.parametrize("rows", [80_000, 81_000, 82_000, 83_000])
def test_postgres_schema_storage_is_reclaimed_between_cases(
    postgres_journal_url: str,
    check_postgres_storage: Callable[[int], None],
    request: pytest.FixtureRequest,
    rows: int,
) -> None:
    """Only this case's fixture schemas should be present before allocating a new payload."""
    from psycopg import connect  # noqa: PLC0415

    check_postgres_storage(3)
    target = postgres.postgres_schema_target(postgres_journal_url, prefix="harness_payload")
    with connect(target.scoped_url, autocommit=True) as db:
        db.execute("CREATE TABLE payload AS SELECT md5(i::text) FROM generate_series(1, %s) AS i", (rows,))

    def check_fixture_teardown() -> None:
        with connect(target.scoped_url) as db:
            assert db.execute("SELECT 1 FROM payload LIMIT 1").fetchone() == (1,)

    request.addfinalizer(check_fixture_teardown)


@pytest.fixture(scope="module")
def leaked_postgres_connection(postgres_journal_url: str) -> Iterator[Connection]:
    """Keep the locking connection alive until after function teardown has reclaimed the schema."""
    from psycopg import OperationalError, connect  # noqa: PLC0415

    with closing(connect(postgres_journal_url)) as db:
        yield db
        with pytest.raises(OperationalError):
            db.execute("SELECT 1")


@pytest.fixture
def fail_after_locking_postgres_schema(postgres_journal_url: str, leaked_postgres_connection: Connection) -> None:
    """Simulate a fixture setup failure that leaves a transaction open on a tracked schema."""
    from psycopg import connect, sql  # noqa: PLC0415

    target = postgres.postgres_schema_target(postgres_journal_url, prefix="harness_locked")
    table = sql.Identifier(target.schema, "locked")
    with connect(target.scoped_url, autocommit=True) as db:
        db.execute("CREATE TABLE locked (id integer)")
    leaked_postgres_connection.execute(sql.SQL("SELECT * FROM {}").format(table))
    msg = "fixture failed with an open transaction"
    raise RuntimeError(msg)


@pytest.mark.usefixtures("check_postgres_storage", "fail_after_locking_postgres_schema")
@pytest.mark.xfail(raises=RuntimeError, strict=True, reason="Deliberate setup failure exercises autouse teardown")
def test_postgres_schema_cleanup_after_failed_setup() -> None:
    """Even a test whose setup never completes must release its schema."""


def test_postgres_port_url_uses_explicit_loopback_binding(mocker: MockerFixture) -> None:
    """Docker's reported host must not override the explicit IPv4 binding."""
    mocker.patch.object(
        postgres.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="[::1]:54321\n",
            stderr="",
        ),
    )

    database_url = postgres._wait_for_postgres_container_port("docker", "postgres-test")

    assert database_url == "postgresql://cache:test@127.0.0.1:54321/mindroom"


def test_postgres_server_keeps_its_data_directory_off_disk() -> None:
    """The image's declared volume must be covered, or every run orphans one."""
    command = postgres._postgres_run_command("docker", "postgres-test", "run-id", postgres._POSTGRES_JOURNAL_IMAGE)

    tmpfs = command[command.index("--tmpfs") + 1]
    assert tmpfs.startswith(f"{postgres._POSTGRES_JOURNAL_DATA_DIR}:")
    mounts = [command[index + 1] for index, argument in enumerate(command) if argument == "-v"]
    assert all(postgres._POSTGRES_JOURNAL_DATA_DIR not in mount for mount in mounts)


def test_postgres_server_watches_the_run_that_owns_it() -> None:
    """A killed run reaches no teardown, so its server must end itself instead."""
    command = postgres._postgres_run_command("docker", "postgres-test", "run-id", postgres._POSTGRES_JOURNAL_IMAGE)
    owner_pipe_dir = postgres._owner_pipe_dir("run-id")

    assert f"{owner_pipe_dir}:{postgres._POSTGRES_OWNER_MOUNT_DIR}:ro" in command
    assert command[command.index("--entrypoint") + 1] == "bash"
    assert command[-1] == postgres._POSTGRES_JOURNAL_ENTRYPOINT_SCRIPT


@pytest.mark.parametrize(
    ("platform", "docker_host", "docker_context", "server", "returncode", "expected"),
    [
        ("linux", "", "", "linux\tkernel\tlocal", 0, True),
        ("linux", "", "default", "linux\tkernel\tlocal", 0, True),
        ("linux", "", "remote", "linux\tkernel\tlocal", 0, False),
        ("linux", "", "", "linux\tkernel\tremote", 0, False),
        ("linux", "unix:///run/user/docker.sock", "", "linux\tkernel\tlocal", 0, True),
        ("linux", "ssh://remote", "", "linux\tkernel\tlocal", 0, False),
        ("linux", "tcp://remote:2376", "", "linux\tkernel\tlocal", 0, False),
        ("linux", "", "", "linux\tkernel\tdocker-desktop", 0, False),
        ("linux", "", "", "linux\tvm-kernel\tvm", 0, False),
        ("linux", "", "", "windows\tkernel\tlocal", 0, False),
        ("darwin", "", "", "linux\tkernel\tcolima", 0, False),
        ("linux", "", "", "", 0, False),
        ("linux", "", "", "", 1, None),
    ],
)
def test_postgres_detects_same_kernel_docker(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str,
    docker_host: str,
    docker_context: str,
    server: str,
    returncode: int,
    expected: bool | None,
) -> None:
    """A local Docker client does not imply a shared kernel."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "uname", lambda: os.uname_result(("Linux", "local", "kernel", "", "")))
    monkeypatch.setenv("DOCKER_HOST", docker_host)
    monkeypatch.setenv("DOCKER_CONTEXT", docker_context)
    mocker.patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess([], returncode, stdout=server, stderr=""),
    )

    assert postgres._docker_shares_host_kernel("docker") is expected


def test_vm_postgres_starts_with_default_entrypoint_and_without_fifo_mount() -> None:
    """The VM must not try to read the host's pipe, even if its path is shared."""
    image = postgres._POSTGRES_JOURNAL_IMAGE
    command = postgres._postgres_run_command("docker", "exact-name", "run-id", image, use_container_owner_watch=False)

    assert "-v" not in command
    assert "--entrypoint" not in command
    assert command[-4:] == [image, "postgres", "-c", f"max_connections={postgres._POSTGRES_JOURNAL_MAX_CONNECTIONS}"]
    assert command[command.index("--label") + 1] == "mindroom.pytest.run=run-id"
    assert command[command.index("--tmpfs") + 1] == f"{postgres._POSTGRES_JOURNAL_DATA_DIR}:size=4g"
    assert "--rm" in command


def test_owner_death_escalates_past_a_bootstrap_that_ignores_sigint() -> None:
    """SIGINT alone leaks a container when the owner dies early, and that is measured.

    Once the postmaster is serving, SIGINT is its fast shutdown and the
    container goes within a second. During bootstrap the signal lands on
    `docker-entrypoint.sh` running `initdb`, which survives it: an owner killed
    in that window left the container up and still serving ninety seconds
    later. With the escalation it goes after the grace period instead.
    """
    script = postgres._POSTGRES_JOURNAL_ENTRYPOINT_SCRIPT
    interrupt, kill = script.index('kill -INT "$server"'), script.index('kill -KILL "$server"')

    assert interrupt < kill
    assert f"sleep {postgres._POSTGRES_OWNER_SHUTDOWN_GRACE_SECONDS}" in script[interrupt:kill]


def test_postgres_server_admits_every_worker_n_auto_starts() -> None:
    """The default cap turns worker count alone into a wall of red.

    `postgres:16` allows a hundred connections and `PostgresBackend.open` takes
    `_POOL_SIZE` readers plus one writer for every store, so twenty concurrent
    stores exhaust the default and `-n auto` asks for one per worker before a
    single test opens a second. Measured over the same 348 tests with only `-n`
    differing: thirty-two workers gave 137 errors, all `sorry, too many clients
    already`, and sixteen gave none.

    The demand is derived from the pool size and this host rather than written
    down, so a wider reader pool or a bigger machine fails here instead of
    resurfacing as unexplained red somewhere else. It follows that the check is
    only meaningful where the bug is: a four-core runner needs twenty
    connections and would be fine on the stock hundred.
    """
    # Deferred because it imports psycopg, which is an optional extra, and the
    # rest of this file must still be collectable without it.
    from mindroom.event_journal.postgres_backend import _POOL_SIZE  # noqa: PLC0415

    connections_per_store = _POOL_SIZE + 1
    n_auto_demand = (os.cpu_count() or 1) * connections_per_store

    assert n_auto_demand <= postgres._POSTGRES_JOURNAL_MAX_CONNECTIONS
    assert (
        f"-c max_connections={postgres._POSTGRES_JOURNAL_MAX_CONNECTIONS}"
        in postgres._POSTGRES_JOURNAL_ENTRYPOINT_SCRIPT
    )


def test_postgres_server_actually_starts_with_the_raised_cap(postgres_journal_url: str) -> None:
    """Only the running server can say the flag reached the postmaster.

    The entrypoint hands the argument to `docker-entrypoint.sh`, which passes
    its arguments on to `postgres`. An argument dropped anywhere along that
    path leaves a server quietly running on the default hundred, which is
    indistinguishable from the fix working until a full `-n auto` run.
    """
    import psycopg  # noqa: PLC0415

    with psycopg.connect(postgres_journal_url) as db:
        cap = db.execute("SHOW max_connections").fetchone()

    assert cap is not None
    assert int(cap[0]) == postgres._POSTGRES_JOURNAL_MAX_CONNECTIONS


def test_owner_pipe_reports_the_owner_s_death_and_nothing_else() -> None:
    """The whole fix rests on this pipe meaning exactly one thing.

    Read the way the container's watcher reads it: a living owner must never
    look like a dead one, because that mistake destroys another agent's suite
    mid-run, and a dead owner must be reported without anything having to ask.
    """
    run_id = f"harness-{uuid.uuid4().hex}"
    ready_read, ready_write = os.pipe()
    owner = os.fork()
    if owner == 0:  # pragma: no cover - the child is killed, never measured
        try:
            os.close(ready_read)
            postgres._hold_owner_pipe(run_id)
            os.write(ready_write, b"1")
            while True:
                signal.pause()
        finally:
            # A forked child must never unwind back into pytest, which would
            # report and tear down the rest of the session a second time.
            os._exit(1)

    os.close(ready_write)
    reaped = False
    try:
        assert os.read(ready_read, 1) == b"1"
        pipe = postgres._owner_pipe_dir(run_id) / postgres._POSTGRES_OWNER_PIPE_NAME
        # O_NONBLOCK so that opening cannot block on a writer, exactly as the
        # watcher opens it -- an owner that died first must report, not hang.
        watcher = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
        try:
            with pytest.raises(BlockingIOError):
                os.read(watcher, 4096)

            with selectors.DefaultSelector() as selector:
                selector.register(watcher, selectors.EVENT_READ)
                assert not selector.select(0.05), "A live owner must not wake the FIFO reader"
                os.kill(owner, signal.SIGKILL)
                os.waitpid(owner, 0)
                reaped = True
                # Darwin can miss the wakeup; only the nonblocking read is
                # authoritative. The Docker regression also checks the reaper.
                ready = selector.select(0.25)
                assert ready or sys.platform == "darwin"
                assert os.read(watcher, 4096) == b""
        finally:
            os.close(watcher)
    finally:
        if not reaped:
            with suppress(ProcessLookupError):
                os.kill(owner, signal.SIGKILL)
            os.waitpid(owner, 0)
        os.close(ready_read)
        shutil.rmtree(postgres._owner_pipe_dir(run_id), ignore_errors=True)


_REPO_ROOT = Path(__file__).resolve().parents[1]
_OWNER_PROCESS = """\
import signal
import sys
from pathlib import Path

from tests.support import postgres

root, run_id, stage = sys.argv[1:]
postgres._OWNER_PIPE_ROOT = Path(root)
owner_fd = postgres._hold_owner_pipe(run_id)
if stage == "serving-host":
    postgres._docker_shares_host_kernel = lambda _: False
if stage == "before-readiness":
    # docker run completed, but don't wait for the database to accept queries.
    def pause_before_ready(*args):
        print("started", flush=True)
        while True:
            signal.pause()

    postgres._wait_for_postgres_container_port = pause_before_ready

for url in postgres.postgres_journal_server("harness", run_id):
    print(url, flush=True)
    while True:
        signal.pause()
"""


@contextmanager
def _disposable_owner(docker: str, run_id: str, stage: str) -> Iterator[tuple[subprocess.Popen[str], str]]:
    name = postgres._POSTGRES_JOURNAL_CONTAINER_PREFIX + run_id
    with subprocess.Popen(
        [sys.executable, "-c", _OWNER_PROCESS, str(postgres._OWNER_PIPE_ROOT), run_id, stage],
        cwd=_REPO_ROOT,
        stdout=subprocess.PIPE,
        text=True,
    ) as owner:
        try:
            assert owner.stdout is not None
            with selectors.DefaultSelector() as selector:
                selector.register(owner.stdout, selectors.EVENT_READ)
                assert selector.select(35), f"Owner never reached {stage}"
            message = owner.stdout.readline().strip()
            assert message, f"Owner exited before reaching {stage}"
            yield owner, message
        finally:
            owner.kill()
            owner.wait(timeout=5)
            postgres._remove_postgres_container(docker, name)
            shutil.rmtree(postgres._owner_pipe_dir(run_id), ignore_errors=True)


def _wait_for_container_removal(docker: str, run_id: str) -> None:
    name = postgres._POSTGRES_JOURNAL_CONTAINER_PREFIX + run_id
    deadline = time.monotonic() + postgres._POSTGRES_OWNER_SHUTDOWN_GRACE_SECONDS + 5
    while time.monotonic() < deadline:
        result = subprocess.run(
            [docker, "container", "inspect", name],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if result.returncode:
            assert "No such container" in result.stderr, result.stderr
            return
        time.sleep(0.1)
    pytest.fail(f"Postgres container {name} survived SIGKILL of its owner")


def _query_postgres(url: str) -> None:
    import psycopg  # noqa: PLC0415

    with psycopg.connect(url, connect_timeout=2) as db:
        assert db.execute("SELECT 1").fetchone() == (1,)


@pytest.mark.parametrize("stage", ["serving", "serving-host", "before-readiness"])
def test_postgres_owner_sigkill_across_docker(postgres_journal_url: str, testrun_uid: str, stage: str) -> None:
    """The reaper removes only its own container, at startup and while serving."""
    docker = shutil.which("docker")
    assert docker is not None  # The sibling fixture already started Docker.
    run_id = f"{testrun_uid}-harness-{uuid.uuid4().hex}"
    with _disposable_owner(docker, run_id, stage) as (owner, message):
        if stage.startswith("serving"):
            _query_postgres(message)
            if stage == "serving":
                time.sleep(postgres._POSTGRES_OWNER_SHUTDOWN_GRACE_SECONDS + 1)
                _query_postgres(message)
        owner.kill()
        assert owner.wait(timeout=5) == -signal.SIGKILL
        _wait_for_container_removal(docker, run_id)
        _query_postgres(postgres_journal_url)


_FAKE_CONTAINER_ID = "a" * 64


@pytest.fixture
def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real CLI process with a controllable docker run response."""
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        """\
import json
import os
import sys
import time
from pathlib import Path

root = Path(__file__).parent
args = sys.argv[1:]
with (root / "calls").open("a") as stream:
    print(json.dumps(args), file=stream)
if args[0] == "run":
    (root / "watcher-pid").write_text(str(os.getppid()))
    deadline = time.monotonic() + 20
    while (root / "block-start").exists():
        if time.monotonic() >= deadline:
            sys.exit("test did not release the launch barrier")
        time.sleep(0.02)
"""
        f"    print({_FAKE_CONTAINER_ID!r})\n",
        encoding="utf-8",
    )
    docker.chmod(0o700)
    monkeypatch.setattr(postgres, "_OWNER_PIPE_ROOT", tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    return docker


def _fake_calls(docker: Path) -> list[list[str]]:
    log = docker.with_name("calls")
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _wait_until(check: Callable[[], bool], message: str) -> None:
    deadline = time.monotonic() + 10
    while not check():
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.05)


def _watcher_exited(docker: Path) -> bool:
    pid = docker.with_name("watcher-pid").read_text(encoding="utf-8")
    status = subprocess.run(["ps", "-p", pid, "-o", "stat="], capture_output=True, check=False, text=True)
    return not status.stdout.strip() or status.stdout.lstrip().startswith("Z")


def test_host_watcher_resolves_slow_docker_run_after_owner_sigkill(fake_docker: Path) -> None:
    """Even after the old five-second window, reap the exact ID from docker run."""
    barrier = fake_docker.with_name("block-start")
    barrier.touch()
    run_id = "slow-owner"
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "from tests.support import postgres; import sys; from pathlib import Path; "
                "postgres._OWNER_PIPE_ROOT = Path(sys.argv[1]); fd = postgres._hold_owner_pipe(sys.argv[2]); "
                "postgres._run_with_host_owner_watch([sys.argv[3], 'run'], sys.argv[2])"
            ),
            str(fake_docker.parent),
            run_id,
            str(fake_docker),
        ],
        cwd=_REPO_ROOT,
    ) as owner:
        try:
            _wait_until(fake_docker.with_name("watcher-pid").exists, "Docker launch did not reach the barrier")
            owner.kill()
            assert owner.wait(timeout=5) == -signal.SIGKILL
            time.sleep(5.25)
            assert _fake_calls(fake_docker) == [["run"]]
        finally:
            owner.kill()
            barrier.unlink()
    _wait_until(lambda: _watcher_exited(fake_docker), "Detached watcher did not exit after the slow launch")
    assert _fake_calls(fake_docker) == [["run"], ["rm", "-f", "-v", _FAKE_CONTAINER_ID]]
    assert not postgres._owner_pipe_dir(run_id).exists()


def test_host_watcher_skips_launch_if_owner_already_dead(fake_docker: Path) -> None:
    """An already-closed FIFO never reaches Docker."""
    run_id = "before-start"
    os.close(postgres._hold_owner_pipe(run_id))
    result = postgres._run_with_host_owner_watch([str(fake_docker), "run"], run_id)

    assert result.returncode != 0
    assert "owner already exited" in result.stderr
    assert not _fake_calls(fake_docker)
    _wait_until(lambda: not postgres._owner_pipe_dir(run_id).exists(), "Dead owner's directory was not removed")


@pytest.mark.parametrize("controller", [False, True])
def test_clean_postgres_teardown_releases_owner_and_watcher(
    fake_docker: Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    *,
    controller: bool,
) -> None:
    """Keeping the Python process alive after teardown must not keep its FIFO open."""
    run_id = "clean-owner"
    hold = mocker.spy(postgres, "_hold_owner_pipe")
    if controller:
        config = SimpleNamespace(stash=pytest.Stash())
        session = SimpleNamespace(config=config, exitstatus=0)
        postgres.configure_postgres_worker(SimpleNamespace(config=config, workerinput={"testrunuid": run_id}))
        try:
            result = postgres._run_with_host_owner_watch([str(fake_docker), "run"], run_id)
            assert result.returncode == 0
            assert not _watcher_exited(fake_docker)
        finally:
            postgres.finish_postgres_session(session)
            postgres.finish_postgres_session(session)  # Must not double-close.
    else:
        monkeypatch.setattr(postgres, "_docker_shares_host_kernel", lambda _: False)
        monkeypatch.setattr(postgres, "_wait_for_postgres_container_port", lambda *_: "test-url")
        monkeypatch.setattr(postgres, "_wait_for_postgres_container", lambda _: None)
        with closing(postgres.postgres_journal_server("master", run_id)) as server:
            assert next(server) == "test-url"
            assert not _watcher_exited(fake_docker)
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(hold.spy_return)
    _wait_until(lambda: _watcher_exited(fake_docker), "Detached watcher survived clean teardown")
    assert _fake_calls(fake_docker)[-1] == ["rm", "-f", "-v", _FAKE_CONTAINER_ID]
    assert not postgres._owner_pipe_dir(hold.call_args.args[0]).exists()


@pytest.mark.parametrize(
    ("outcome", "error", "keep_fifo"),
    [
        ("interrupted", KeyboardInterrupt, True),
        ("not-created", RuntimeError, False),
        ("remove-failed", RuntimeError, True),
        ("removed", None, False),
    ],
)
def test_native_launch_releases_owner_without_stranding_a_late_container(
    fake_docker: Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome: str,
    error: type[BaseException] | None,
    keep_fifo: bool,
) -> None:
    """The FIFO must remain openable until Docker has resolved launch and removal."""
    monkeypatch.setattr(postgres, "_docker_shares_host_kernel", lambda _: True)
    monkeypatch.setattr(postgres, "ensure_docker_library_image", lambda _docker, image: image)
    monkeypatch.setattr(postgres, "_wait_for_postgres_container_port", lambda *_: "test-url")
    monkeypatch.setattr(postgres, "_wait_for_postgres_container", lambda _: None)
    hold = mocker.spy(postgres, "_hold_owner_pipe")
    launch = subprocess.CompletedProcess([str(fake_docker), "run"], int(outcome == "not-created"), "", "start failed")
    remove = subprocess.CompletedProcess([str(fake_docker), "rm"], int(outcome == "remove-failed"), "", "remove failed")
    mocker.patch.object(
        subprocess,
        "run",
        side_effect=KeyboardInterrupt if outcome == "interrupted" else [launch, remove],
    )

    with pytest.raises(error) if error is not None else nullcontext():
        list(postgres.postgres_journal_server("master", "test-run"))

    with pytest.raises(OSError, match=os.strerror(EBADF)):
        os.fstat(hold.spy_return)
    directory = postgres._owner_pipe_dir(hold.call_args.args[0])
    if keep_fifo:
        pipe = directory / postgres._POSTGRES_OWNER_PIPE_NAME
        assert pipe.is_fifo()
        # A watcher that starts only now must be able to open and see EOF.
        with os.fdopen(os.open(pipe, os.O_RDONLY | os.O_NONBLOCK), "rb", buffering=0) as reader:
            assert reader.read(1) == b""
    else:
        assert not directory.exists()


def test_controller_removal_failure_leaves_fifo_for_the_watcher(fake_docker: Path, mocker: MockerFixture) -> None:
    """If normal removal fails, the native reaper must still be able to open the FIFO."""
    run_id = "failed-controller-removal"
    config = SimpleNamespace(stash=pytest.Stash())
    session = SimpleNamespace(config=config, exitstatus=0)
    postgres.configure_postgres_worker(SimpleNamespace(config=config, workerinput={"testrunuid": run_id}))
    owner_fd = config.stash[postgres._POSTGRES_OWNER_FD_STASH_KEY]
    removal = mocker.patch.object(postgres, "_remove_postgres_container", side_effect=RuntimeError("remove failed"))

    with pytest.warns(pytest.PytestWarning, match="remove failed"):
        postgres.finish_postgres_session(session)

    removal.assert_called_once_with(str(fake_docker), postgres._POSTGRES_JOURNAL_CONTAINER_PREFIX + run_id)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    assert (postgres._owner_pipe_dir(run_id) / postgres._POSTGRES_OWNER_PIPE_NAME).is_fifo()
    with pytest.raises(OSError, match=os.strerror(EBADF)):
        os.fstat(owner_fd)


def test_removing_the_postgres_server_takes_its_storage_with_it(mocker: MockerFixture) -> None:
    """A bare ``rm -f`` leaves the container's anonymous volumes behind."""
    run = mocker.patch.object(
        postgres.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=""),
    )

    postgres._remove_postgres_container("docker", "postgres-test")

    assert run.call_args.args[0] == ["docker", "rm", "-f", "-v", "postgres-test"]


def test_remove_postgres_container_accepts_missing_container(mocker: MockerFixture) -> None:
    """Docker auto-removal racing controller cleanup is expected."""
    mocker.patch.object(
        postgres.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="Error response from daemon: No such container: postgres-test",
        ),
    )

    postgres._remove_postgres_container("docker", "postgres-test")


def test_remove_postgres_container_rejects_cleanup_failure(mocker: MockerFixture) -> None:
    """Unexpected cleanup failures must not silently leak containers."""
    mocker.patch.object(
        postgres.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="permission denied",
        ),
    )

    with pytest.raises(RuntimeError, match="permission denied"):
        postgres._remove_postgres_container("docker", "postgres-test")
