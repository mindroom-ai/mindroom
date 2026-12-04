"""Tests for the sandbox forkserver warm-template dispatch."""

from __future__ import annotations

import fcntl
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import TYPE_CHECKING

import pytest

import mindroom.api.sandbox_exec as sandbox_exec_module
import mindroom.api.sandbox_forkserver as sandbox_forkserver_module
import mindroom.api.sandbox_protocol as sandbox_protocol_module
import mindroom.api.sandbox_runner as sandbox_runner_module
from mindroom.api.sandbox_forkserver import (
    ForkserverError,
    ForkserverStartupError,
    ForkserverTimeoutError,
    _SandboxForkserver,
)
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.workers.protocol import ExecuteResponse
from tests.api.sandbox_runner_support import execute_call

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

pytestmark = pytest.mark.skipif(
    not sandbox_forkserver_module.forkserver_supported(),
    reason="forkserver dispatch requires os.fork and unix sockets",
)

_STUB_TEMPLATE = '''\
"""Lightweight forkserver template used to test the manager transport."""

import os
import subprocess
import sys
import time
from pathlib import Path

from mindroom.api.sandbox_forkserver import serve_template


def _run_payload(payload: str, report) -> tuple[int, str, str]:
    if payload.startswith("progress:"):
        for text in payload.removeprefix("progress:").split(","):
            report(text)
    if payload.startswith("nap:"):
        time.sleep(float(payload.removeprefix("nap:")))
    if payload.startswith("sleep:"):
        pid_file = Path(payload.removeprefix("sleep:"))
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
        time.sleep(30)
    if payload.startswith("spin:"):
        Path(payload.removeprefix("spin:")).write_text(str(os.getpid()), encoding="utf-8")
        # One long C call that never releases the GIL.
        sum(range(10**15))
    if payload.startswith("group:"):
        member = subprocess.Popen(["sleep", "300"])
        Path(payload.removeprefix("group:")).write_text(str(member.pid), encoding="utf-8")
        time.sleep(30)
    marker = os.environ.get("FORKSERVER_TEST_MARKER", "")
    return 0, f"{os.getppid()}|{os.getcwd()}|{marker}", "stderr:" + payload


sys.exit(serve_template(sys.argv[1], _run_payload))
'''


def test_runtime_template_preloads_tool_modules_without_starting_threads() -> None:
    """Fork children must inherit preloaded tool imports, not live background threads."""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
import threading
from mindroom.api import sandbox_runner

def ready(socket_path, handler):
    before = set(sys.modules)
    print(json.dumps({
        "preloaded_modules": sorted(
            name
            for name in ("mindroom.tool_system.plugins", "mindroom.mcp.registry", "mindroom.tools")
            if name in before
        ),
        "threads": threading.active_count(),
    }))
    return 0

sandbox_runner.sandbox_forkserver.serve_template = ready
sys.argv = ["runner", "--sandbox-forkserver-template", "unused-test-socket"]
sandbox_runner._run_forkserver_template()
""",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "preloaded_modules": ["mindroom.mcp.registry", "mindroom.tool_system.plugins", "mindroom.tools"],
        "threads": 1,
    }


@pytest.fixture
def stub_manager(tmp_path: Path) -> Iterator[tuple[_SandboxForkserver, list[str]]]:
    """Manager whose template runs a fast stub instead of the full runtime import."""
    script = tmp_path / "stub_template.py"
    script.write_text(_STUB_TEMPLATE, encoding="utf-8")
    spawned: list[str] = []

    def _command(python_executable: str, socket_path: str) -> list[str]:
        spawned.append(socket_path)
        return [python_executable, str(script), socket_path]

    manager = _SandboxForkserver(template_command=_command)
    yield manager, spawned
    manager.shutdown()


def _stub_execute(
    manager: _SandboxForkserver,
    *,
    template_env: dict[str, str] | None = None,
    request_env: dict[str, str] | None = None,
    request_cwd: str | None = None,
    envelope: str = "payload",
    timeout_seconds: float | None = 30.0,
    bind_stop: Callable[[Callable[[], None]], None] = lambda _stop: None,
    on_progress: Callable[[str], None] = lambda _text: None,
) -> subprocess.CompletedProcess[str]:
    return manager.execute(
        python_executable=None,
        template_env=template_env,
        request_env=request_env,
        request_cwd=request_cwd,
        envelope=envelope,
        timeout_seconds=timeout_seconds,
        startup_timeout_seconds=30.0,
        bind_stop=bind_stop,
        on_progress=on_progress,
    )


def _template_pid(completed: subprocess.CompletedProcess[str]) -> int:
    return int(completed.stdout.split("|")[0])


def test_execute_round_trips_and_reuses_one_template(
    stub_manager: tuple[_SandboxForkserver, list[str]],
    tmp_path: Path,
) -> None:
    """Repeated calls must fork the same warm template instead of respawning it."""
    manager, spawned = stub_manager
    workdir = tmp_path / "request-cwd"
    workdir.mkdir()

    first = _stub_execute(
        manager,
        request_env={"FORKSERVER_TEST_MARKER": "marker-1"},
        request_cwd=str(workdir),
        envelope="payload-1",
    )
    second = _stub_execute(manager, request_env={"FORKSERVER_TEST_MARKER": "marker-2"}, envelope="payload-2")

    assert first.returncode == 0
    assert first.stdout.split("|")[1] == str(workdir.resolve())
    assert first.stdout.split("|")[2] == "marker-1"
    assert first.stderr == "stderr:payload-1"
    assert second.stdout.split("|")[2] == "marker-2"
    assert _template_pid(first) == _template_pid(second)
    assert len(spawned) == 1


def test_a_forked_child_sends_its_progress_before_its_response(
    stub_manager: tuple[_SandboxForkserver, list[str]],
) -> None:
    """Progress the child reports reaches the runner in order, and the response still arrives."""
    manager, _spawned = stub_manager
    reports: list[str] = []

    completed = _stub_execute(manager, envelope="progress:one,two", on_progress=reports.append)

    assert reports == ["one", "two"]
    assert completed.returncode == 0


def test_a_request_without_a_timeout_runs_past_any_limit(
    stub_manager: tuple[_SandboxForkserver, list[str]],
) -> None:
    """A job's request has no deadline, while the same request with one times out."""
    manager, _spawned = stub_manager
    assert _stub_execute(manager).returncode == 0

    with pytest.raises(ForkserverTimeoutError):
        _stub_execute(manager, envelope="nap:1.0", timeout_seconds=0.5)
    assert _stub_execute(manager, envelope="nap:1.0", timeout_seconds=None).returncode == 0


def test_stop_after_its_request_ended_never_signals_the_reaped_child(
    stub_manager: tuple[_SandboxForkserver, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The template reaps finished children, so a late stop must not signal a process that reuses the PID."""
    manager, _spawned = stub_manager
    stops: list[Callable[[], None]] = []

    completed = _stub_execute(manager, bind_stop=stops.append)
    signals: list[tuple[int, int]] = []
    with monkeypatch.context() as patched:
        patched.setattr(sandbox_forkserver_module.os, "kill", lambda pid, sig: signals.append((pid, sig)))
        patched.setattr(sandbox_forkserver_module.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
        stops[0]()

    assert completed.returncode == 0
    assert signals == []


def test_stopping_a_request_kills_its_child_and_hangs_up(
    stub_manager: tuple[_SandboxForkserver, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Stopping kills the running child's group and hangs up, so the child also exits when the kill cannot reach it."""
    manager, _spawned = stub_manager
    pid_file = tmp_path / "child.pid"
    stops: list[Callable[[], None]] = []
    signals: list[tuple[int, int]] = []

    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(_stub_execute, manager, envelope=f"sleep:{pid_file}", bind_stop=stops.append)
        deadline = time.monotonic() + 10
        while not pid_file.exists() or not pid_file.read_text(encoding="utf-8"):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        with monkeypatch.context() as patched:
            patched.setattr(sandbox_forkserver_module.os, "kill", lambda pid, sig: signals.append((pid, sig)))
            patched.setattr(sandbox_forkserver_module.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
            stops[0]()
            with pytest.raises(ForkserverError):
                running.result(timeout=10)

    assert signals == [(child_pid, signal.SIGKILL)]
    deadline = time.monotonic() + 10
    while True:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_stopping_a_request_kills_a_child_whose_tool_holds_the_gil(
    stub_manager: tuple[_SandboxForkserver, list[str]],
    tmp_path: Path,
) -> None:
    """A stop reaches a child busy in one long C call, which the child's own hang-up watcher cannot interrupt."""
    manager, _spawned = stub_manager
    pid_file = tmp_path / "child.pid"
    stops: list[Callable[[], None]] = []
    child_pid = None
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(
                _stub_execute,
                manager,
                envelope=f"spin:{pid_file}",
                timeout_seconds=None,
                bind_stop=stops.append,
            )
            deadline = time.monotonic() + 10
            while not pid_file.exists() or not pid_file.read_text(encoding="utf-8"):
                assert time.monotonic() < deadline
                time.sleep(0.05)
            child_pid = int(pid_file.read_text(encoding="utf-8"))
            stops[0]()
            with pytest.raises(ForkserverError):
                running.result(timeout=10)

        deadline = time.monotonic() + 10
        while True:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, "the stopped child kept running its C call"
            time.sleep(0.05)
    finally:
        if child_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)


@pytest.mark.parametrize("ending", ["stop", "timeout"])
def test_ending_a_request_kills_every_process_its_child_started(
    stub_manager: tuple[_SandboxForkserver, list[str]],
    tmp_path: Path,
    ending: str,
) -> None:
    """A stopped or timed-out request leaves nothing its child started running, as a spawned child's group does."""
    manager, _spawned = stub_manager
    # Warm the template so the short deadline covers only the request.
    assert _stub_execute(manager).returncode == 0
    pid_file = tmp_path / "member.pid"
    stops: list[Callable[[], None]] = []
    member_pid = None
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(
                _stub_execute,
                manager,
                envelope=f"group:{pid_file}",
                timeout_seconds=None if ending == "stop" else 2.0,
                bind_stop=stops.append,
            )
            deadline = time.monotonic() + 10
            while not pid_file.exists() or not pid_file.read_text(encoding="utf-8"):
                assert time.monotonic() < deadline
                time.sleep(0.05)
            member_pid = int(pid_file.read_text(encoding="utf-8"))
            if ending == "stop":
                stops[0]()
            with pytest.raises(ForkserverError):
                running.result(timeout=10)

        deadline = time.monotonic() + 10
        while True:
            try:
                os.kill(member_pid, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, "a process the child started survived its request"
            time.sleep(0.05)
    finally:
        if member_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(member_pid, signal.SIGKILL)


def test_request_stopped_before_dispatch_never_runs_and_keeps_the_template(
    stub_manager: tuple[_SandboxForkserver, list[str]],
    tmp_path: Path,
) -> None:
    """A stop accepted while the template warmed up keeps the request from starting, without retiring the template."""
    manager, spawned = stub_manager
    pid_file = tmp_path / "child.pid"

    # An already cancelled request stops as soon as its stop is bound.
    with pytest.raises(ForkserverError, match="stopped before it was sent"):
        _stub_execute(manager, envelope=f"sleep:{pid_file}", bind_stop=lambda stop: stop())

    assert _stub_execute(manager).returncode == 0
    assert not pid_file.exists()
    assert len(spawned) == 1


@pytest.fixture(params=["default-fd", "high-fd"])
def runner_child_sockets(request: pytest.FixtureRequest) -> Iterator[tuple[socket.socket, socket.socket]]:
    """Provide a socket pair, optionally with a child descriptor too high for select()."""
    runner_end, child_end = socket.socketpair()
    with runner_end, child_end:
        if request.param == "default-fd":
            yield runner_end, child_end
            return

        min_fd = 1024  # FD_SETSIZE on Linux and macOS.
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft <= min_fd:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (min_fd + 1, hard))
            except (OSError, ValueError):
                pytest.skip("Cannot raise RLIMIT_NOFILE above FD_SETSIZE")
        try:
            high_fd = fcntl.fcntl(child_end.fileno(), fcntl.F_DUPFD_CLOEXEC, min_fd)
            with socket.socket(fileno=high_fd) as high_child_end:
                child_end.close()
                yield runner_end, high_child_end
        finally:
            if soft <= min_fd:
                resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.parametrize("runner_hung_up", [False, True])
def test_child_checks_for_runner_hang_up_before_running_request(
    monkeypatch: pytest.MonkeyPatch,
    runner_child_sockets: tuple[socket.socket, socket.socket],
    runner_hung_up: bool,
) -> None:
    """A child only starts a request if its runner is still connected."""
    # The watcher would end this test process; exercise only the check before the payload.
    monkeypatch.setattr(sandbox_forkserver_module, "_exit_when_runner_hangs_up", lambda _conn, _answered: None)
    runner_end, child_end = runner_child_sockets
    if runner_hung_up:
        runner_end.close()
    ran: list[str] = []

    def run_payload(envelope: str, _report: Callable[[str], None]) -> tuple[int, str, str]:
        ran.append(envelope)
        return 0, "", ""

    request = sandbox_forkserver_module._ChildRequest(env=None, cwd=None, envelope="payload", timeout_seconds=None)
    returncode = sandbox_forkserver_module._run_child_request(child_end, request, run_payload)

    assert returncode == (1 if runner_hung_up else 0)
    assert ran == ([] if runner_hung_up else ["payload"])


@pytest.mark.parametrize(("answered", "group_killed"), [(False, True), (True, False)])
def test_a_hang_up_kills_the_childs_group_only_before_it_answered(
    monkeypatch: pytest.MonkeyPatch,
    runner_child_sockets: tuple[socket.socket, socket.socket],
    answered: bool,
    group_killed: bool,
) -> None:
    """A stopped request takes what its tool started with it; once it answered, what the tool left running stays."""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(sandbox_forkserver_module.os, "killpg", lambda pgid, sig: calls.append(("killpg", pgid, sig)))
    monkeypatch.setattr(sandbox_forkserver_module.os, "_exit", lambda code: calls.append(("exit", code)))
    runner_end, child_end = runner_child_sockets
    runner_end.close()
    response_sent = threading.Event()
    if answered:
        response_sent.set()
    sandbox_forkserver_module._exit_when_runner_hangs_up(child_end, response_sent)

    group_kill = [("killpg", 0, signal.SIGKILL)] if group_killed else []
    assert calls == [*group_kill, ("exit", 1)]


def test_template_recycled_when_env_fingerprint_changes(
    stub_manager: tuple[_SandboxForkserver, list[str]],
) -> None:
    """A changed template env must terminate the old template and spawn a fresh one."""
    manager, spawned = stub_manager
    base_env = dict(os.environ)

    first = _stub_execute(manager, template_env=base_env)
    changed = _stub_execute(manager, template_env={**base_env, "FORKSERVER_FINGERPRINT": "changed"})

    assert _template_pid(first) != _template_pid(changed)
    assert len(spawned) == 2
    with pytest.raises(ProcessLookupError):
        os.kill(_template_pid(first), 0)


def test_crashed_template_respawns_transparently(
    stub_manager: tuple[_SandboxForkserver, list[str]],
) -> None:
    """A killed template must be detected and replaced on the next call."""
    manager, spawned = stub_manager

    first_pid = _template_pid(_stub_execute(manager))
    os.kill(first_pid, signal.SIGKILL)

    deadline = time.monotonic() + 10.0
    while True:
        try:
            completed = _stub_execute(manager)
            break
        except ForkserverError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)

    assert _template_pid(completed) != first_pid
    assert len(spawned) == 2


def test_timeout_kills_child_and_keeps_template_alive(
    stub_manager: tuple[_SandboxForkserver, list[str]],
    tmp_path: Path,
) -> None:
    """A timed-out request must SIGKILL the fork child without recycling the template."""
    manager, spawned = stub_manager
    pid_file = tmp_path / "child.pid"
    # Warm the template first so the short deadline below covers only the
    # request, not stub startup on a loaded CI machine.
    assert _stub_execute(manager).returncode == 0

    with pytest.raises(ForkserverTimeoutError):
        _stub_execute(manager, envelope=f"sleep:{pid_file}", timeout_seconds=0.5)

    pid_deadline = time.monotonic() + 2.0
    while not (pid_file.exists() and pid_file.read_text(encoding="utf-8")) and time.monotonic() < pid_deadline:
        time.sleep(0.01)
    assert pid_file.exists(), "forked child did not start before the request timeout"
    child_pid_text = pid_file.read_text(encoding="utf-8")
    assert child_pid_text, "forked child did not record its pid before the request timeout"
    child_pid = int(child_pid_text)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("forked child survived the request timeout")

    assert _stub_execute(manager).returncode == 0
    assert len(spawned) == 1


def test_template_startup_failure_pins_fingerprint() -> None:
    """A template that dies during startup must not be respawned on every call."""
    attempts: list[str] = []

    def _command(python_executable: str, socket_path: str) -> list[str]:
        attempts.append(socket_path)
        return [python_executable, "-c", "import sys; sys.exit(3)"]

    manager = _SandboxForkserver(template_command=_command)
    try:
        with pytest.raises(ForkserverStartupError):
            _stub_execute(manager)
        with pytest.raises(ForkserverStartupError):
            _stub_execute(manager)
    finally:
        manager.shutdown()

    assert len(attempts) == 1


def test_slow_template_warmup_survives_request_timeouts(tmp_path: Path) -> None:
    """A ready-wait timeout must leave the template importing instead of killing and pinning it."""
    script = tmp_path / "slow_template.py"
    release_file = tmp_path / "release-template"
    script.write_text(
        "import sys\nimport time\nfrom pathlib import Path\n\n"
        "while not Path(sys.argv[2]).exists():\n"
        "    time.sleep(0.01)\n\n" + _STUB_TEMPLATE,
        encoding="utf-8",
    )
    spawned: list[str] = []

    def _command(python_executable: str, socket_path: str) -> list[str]:
        spawned.append(socket_path)
        return [python_executable, str(script), socket_path, str(release_file)]

    manager = _SandboxForkserver(template_command=_command)
    try:
        with pytest.raises(ForkserverTimeoutError):
            _stub_execute(manager, timeout_seconds=0.05)

        release_file.touch()
        assert _stub_execute(manager, timeout_seconds=30.0).returncode == 0
    finally:
        manager.shutdown()

    assert len(spawned) == 1


def _manager_whose_launch_waits(
    tmp_path: Path,
    waits_for: str,
    *,
    template_preload: str | None = None,
) -> tuple[_SandboxForkserver, threading.Event, threading.Event]:
    """Return a stub manager whose template launch for interpreter ``waits_for`` stalls until it is released."""
    script = tmp_path / "stub_template.py"
    script.write_text(_STUB_TEMPLATE, encoding="utf-8")
    launching = threading.Event()
    may_launch = threading.Event()

    def _command(python_executable: str, socket_path: str) -> list[str]:
        if python_executable == waits_for:
            launching.set()
            may_launch.wait(timeout=6)
        return [python_executable, str(script), socket_path]

    manager = _SandboxForkserver(template_command=_command, template_preload=template_preload)
    return manager, launching, may_launch


def test_a_stalled_template_launch_does_not_delay_a_request_for_a_warm_template(tmp_path: Path) -> None:
    """Starting one interpreter's template holds nothing that a request for another, warm template needs."""
    other_python = tmp_path / "other-python"
    other_python.symlink_to(sys.executable)
    manager, launching, may_launch = _manager_whose_launch_waits(tmp_path, str(other_python))

    def warm_other() -> None:
        # Whether that template then starts is not what this test is about.
        with suppress(ForkserverError):
            manager.warm(str(other_python), None, 30.0)

    stalled = threading.Thread(target=warm_other)
    try:
        assert _stub_execute(manager).returncode == 0
        stalled.start()
        assert launching.wait(timeout=10)

        started_at = time.monotonic()
        assert _stub_execute(manager).returncode == 0
        answered_in = time.monotonic() - started_at
    finally:
        may_launch.set()
        stalled.join(timeout=30)
        manager.shutdown()

    assert answered_in < 3.0


def test_a_preloading_template_launched_while_its_manager_shut_down_is_ended(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Giving a preload up never waits for a launch in progress, and ends the template that launch brings."""
    manager, launching, may_launch = _manager_whose_launch_waits(tmp_path, sys.executable, template_preload="{}")
    launched: list[sandbox_forkserver_module._Template] = []
    spawn = _SandboxForkserver._spawn_template

    def recording_spawn(self: _SandboxForkserver, **kwargs: object) -> sandbox_forkserver_module._Template:
        launched.append(spawn(self, **kwargs))
        return launched[-1]

    monkeypatch.setattr(_SandboxForkserver, "_spawn_template", recording_spawn)
    errors: list[BaseException] = []

    def warm() -> None:
        try:
            manager.warm(None, None, 30.0)
        except ForkserverStartupError as exc:
            errors.append(exc)

    warming = threading.Thread(target=warm)
    warming.start()
    try:
        assert launching.wait(timeout=10)
        started_at = time.monotonic()
        manager.shutdown()
        shut_down_in = time.monotonic() - started_at
    finally:
        may_launch.set()
        warming.join(timeout=30)

    assert shut_down_in < 3.0
    assert len(errors) == 1
    (template,) = launched
    assert template.process.wait(timeout=10) is not None
    assert not template.runtime_dir.exists()


def test_template_startup_failure_retries_after_cooldown() -> None:
    """A transient startup failure must not disable the forkserver forever."""
    attempts: list[str] = []

    def _command(python_executable: str, socket_path: str) -> list[str]:
        attempts.append(socket_path)
        return [python_executable, "-c", "import sys; sys.exit(3)"]

    manager = _SandboxForkserver(template_command=_command, startup_failure_cooldown_seconds=0.0)
    try:
        with pytest.raises(ForkserverStartupError):
            _stub_execute(manager)
        with pytest.raises(ForkserverStartupError):
            _stub_execute(manager)
    finally:
        manager.shutdown()

    assert len(attempts) == 2


def test_pinned_fingerprint_leaves_healthy_template_of_other_fingerprint_alone(tmp_path: Path) -> None:
    """A pinned fingerprint must fail fast without recycling another fingerprint's warm template."""
    script = tmp_path / "stub_template.py"
    script.write_text(_STUB_TEMPLATE, encoding="utf-8")
    attempts: list[str] = []
    broken = {"active": False}

    def _command(python_executable: str, socket_path: str) -> list[str]:
        attempts.append(socket_path)
        if broken["active"]:
            return [python_executable, "-c", "import sys; sys.exit(3)"]
        return [python_executable, str(script), socket_path]

    manager = _SandboxForkserver(template_command=_command)
    healthy_env = dict(os.environ)
    broken_env = {**healthy_env, "FORKSERVER_FINGERPRINT": "broken"}
    try:
        broken["active"] = True
        with pytest.raises(ForkserverStartupError):
            _stub_execute(manager, template_env=broken_env)

        broken["active"] = False
        healthy_pid = _template_pid(_stub_execute(manager, template_env=healthy_env))

        with pytest.raises(ForkserverStartupError):
            _stub_execute(manager, template_env=broken_env)

        assert _template_pid(_stub_execute(manager, template_env=healthy_env)) == healthy_pid
    finally:
        manager.shutdown()

    assert len(attempts) == 2


def _forkserver_runtime(tmp_path: Path) -> tuple[RuntimePaths, Config]:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE": "forkserver"},
    )
    return runtime_paths, sandbox_runner_module._runtime_config_or_empty(runtime_paths)


def test_forkserver_mode_routes_through_subprocess_dispatch(tmp_path: Path) -> None:
    """Forkserver mode must count as a per-request child-process mode for dispatch routing."""
    runtime_paths, _config = _forkserver_runtime(tmp_path)

    assert sandbox_exec_module.runner_uses_subprocess(runtime_paths) is True
    assert sandbox_exec_module.runner_uses_forkserver(runtime_paths) is True


def test_forkserver_mode_reuses_one_template_across_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Warm-path acceptance: repeated non-shell tool calls must not re-pay the runtime import."""
    runtime_paths, config = _forkserver_runtime(tmp_path)
    spawned: list[str] = []

    def _command(python_executable: str, socket_path: str) -> list[str]:
        spawned.append(socket_path)
        return sandbox_forkserver_module._default_template_command(python_executable, socket_path)

    manager = _SandboxForkserver(template_command=_command)
    monkeypatch.setattr(sandbox_forkserver_module, "get_sandbox_forkserver", lambda: manager)
    try:
        for _ in range(2):
            response = sandbox_runner_module._execute_request_subprocess_sync(
                execute_call(
                    runtime_paths,
                    config,
                    tool_name="calculator",
                    function_name="calculate",
                    args=["add", 1, 2],
                    kwargs={},
                ),
            )
            assert response.ok is True
            assert '"result": 3' in str(response.result)

        workdir = tmp_path / "files"
        workdir.mkdir()
        response = sandbox_runner_module._execute_request_subprocess_sync(
            execute_call(
                runtime_paths,
                config,
                tool_name="file",
                function_name="write_file",
                kwargs={"content": "hello forkserver", "path": "out.txt"},
                base_dir=str(workdir),
            ),
        )
        assert response.ok is True
        assert (workdir / "out.txt").read_text(encoding="utf-8") == "hello forkserver"

    finally:
        manager.shutdown()

    assert len(spawned) == 1


def test_forkserver_template_ignores_package_planted_in_its_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A `mindroom` package in the template's cwd must not replace the installed runtime."""
    runtime_paths, config = _forkserver_runtime(tmp_path)
    planted_cwd = tmp_path / "planted-cwd"
    (planted_cwd / "mindroom").mkdir(parents=True)
    marker = tmp_path / "planted-package-ran"
    (planted_cwd / "mindroom" / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(planted_cwd)
    manager = _SandboxForkserver()
    monkeypatch.setattr(sandbox_forkserver_module, "get_sandbox_forkserver", lambda: manager)
    try:
        response = sandbox_runner_module._execute_request_subprocess_sync(
            execute_call(
                runtime_paths,
                config,
                tool_name="calculator",
                function_name="calculate",
                args=["add", 1, 2],
                kwargs={},
            ),
        )
    finally:
        manager.shutdown()

    assert response.ok is True, response.error
    assert '"result": 3' in str(response.result)
    assert not marker.exists()


def test_forkserver_timeout_maps_to_worker_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Forkserver timeouts must surface the same worker failure as spawn-per-call timeouts."""
    runtime_paths, config = _forkserver_runtime(tmp_path)

    class _TimeoutForkserver:
        def execute(self, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            raise ForkserverTimeoutError

    monkeypatch.setattr(sandbox_forkserver_module, "get_sandbox_forkserver", lambda: _TimeoutForkserver())

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            config,
            tool_name="calculator",
            function_name="calculate",
            args=["add", 1, 2],
            kwargs={},
        ),
    )

    assert response.ok is False
    assert response.error == "Sandbox subprocess timed out."
    assert response.failure_kind == "worker"


def test_forkserver_startup_failure_falls_back_to_spawn_per_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A broken template must not break tool calls; dispatch falls back to spawn-per-call."""
    runtime_paths, config = _forkserver_runtime(tmp_path)

    class _BrokenForkserver:
        def execute(self, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            msg = "template import crashed"
            raise ForkserverStartupError(msg)

    monkeypatch.setattr(sandbox_forkserver_module, "get_sandbox_forkserver", lambda: _BrokenForkserver())

    def _fake_run(*_args: object, **run_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert json.loads(str(run_kwargs["input"]))["request"]["tool_name"] == "calculator"
        response = ExecuteResponse(ok=True, result="spawned")
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module._RESPONSE_MARKER + response.model_dump_json(),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", _fake_run)

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            config,
            tool_name="calculator",
            function_name="calculate",
            args=["add", 1, 2],
            kwargs={},
        ),
    )

    assert response.ok is True
    assert response.result == "spawned"
