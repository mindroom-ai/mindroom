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
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING

import pytest

from tests.support import postgres, postgres_owner_watch

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pytest_mock import MockerFixture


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
    ("platform", "docker_host", "server", "returncode", "expected"),
    [
        ("linux", "", "linux\tkernel\tlocal", 0, True),
        ("linux", "unix:///run/user/docker.sock", "linux\tkernel\tlocal", 0, True),
        ("linux", "ssh://remote", "linux\tkernel\tlocal", 0, False),
        ("linux", "tcp://remote:2376", "linux\tkernel\tlocal", 0, False),
        ("linux", "", "linux\tkernel\tdocker-desktop", 0, False),
        ("linux", "", "linux\tvm-kernel\tvm", 0, False),
        ("linux", "", "windows\tkernel\tlocal", 0, False),
        ("darwin", "", "linux\tkernel\tcolima", 0, False),
        ("linux", "", "", 0, False),
        ("linux", "", "", 1, None),
    ],
)
def test_postgres_detects_same_kernel_docker(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str,
    docker_host: str,
    server: str,
    returncode: int,
    expected: bool | None,
) -> None:
    """A local Docker client does not imply a shared kernel."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "uname", lambda: os.uname_result(("Linux", "local", "kernel", "", "")))
    monkeypatch.setenv("DOCKER_HOST", docker_host)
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


# In the early case, hand the real Docker argv to the parent instead of waiting
# for docker run in the owner. This makes the registration-after-death window
# deterministic without slowing Postgres down or changing its entrypoint.
_OWNER_PROCESS = """\
import json
import signal
import sys
from pathlib import Path

from tests.support import postgres

root, run_id, stage = sys.argv[1:]
postgres._OWNER_PIPE_ROOT = Path(root)
postgres._hold_owner_pipe(run_id)
if stage != "serving":
    run = postgres.subprocess.run

    def hold_create_result(argv, **kwargs):
        if argv[1] == "run":
            if stage == "bootstrap":
                run(argv, **kwargs).check_returncode()
            print(json.dumps(argv), flush=True)
            while True:
                signal.pause()
        return run(argv, **kwargs)

    postgres.subprocess.run = hold_create_result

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


@pytest.mark.parametrize("stage", ["serving", "bootstrap", "early"])
def test_postgres_owner_sigkill_across_docker(postgres_journal_url: str, testrun_uid: str, stage: str) -> None:
    """An owner is watched across Docker, before bootstrap and while serving."""
    docker = shutil.which("docker")
    assert docker is not None  # The sibling fixture already started Docker.
    run_id = f"{testrun_uid}-harness-{uuid.uuid4().hex}"
    with _disposable_owner(docker, run_id, stage) as (owner, message):
        if stage == "serving":
            _query_postgres(message)
            time.sleep(postgres._POSTGRES_OWNER_SHUTDOWN_GRACE_SECONDS + 1)
            _query_postgres(message)
        owner.kill()
        assert owner.wait(timeout=5) == -signal.SIGKILL
        if stage == "early":
            # The creator vanished before it could report success (or failure).
            # Docker can still finish the in-flight create/start request.
            result = subprocess.run(json.loads(message), check=False, capture_output=True, text=True, timeout=15)
            # The host reaper can already have removed the registered container
            # while the Docker CLI was still waiting for its start response.
            assert result.returncode == 0 or "No such container" in result.stderr, result.stderr
        _wait_for_container_removal(docker, run_id)
        _query_postgres(postgres_journal_url)


@pytest.mark.parametrize("label", ["this-run", "sibling-run"])
def test_host_watcher_only_removes_a_verified_container(mocker: MockerFixture, label: str) -> None:
    """A different run must not be removed, even if the name has been reused."""
    run = mocker.patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess([], 0, stdout=f"container-id\t{label}\n", stderr=""),
    )
    assert postgres_owner_watch._remove_if_owned("docker", "exact-name", "this-run")
    commands = [call.args[0] for call in run.call_args_list]
    assert commands[0][-1] == "exact-name"
    assert commands[1:] == ([["docker", "rm", "-f", "-v", "container-id"]] if label == "this-run" else [])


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
