"""Exercise the POSIX worker handoff and session locks across real CLI processes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from mindroom.cli import headless_runs
from mindroom.file_locks import file_lock_is_held, try_exclusive_file_lock
from tests.providers.golden_support import ndjson_response

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Detached workers require inherited POSIX file descriptors.")
_COMMAND = (sys.executable, "-P", "-m", "mindroom.cli.main", "headless")


@dataclass(frozen=True)
class ModelServer:
    """A local Ollama wire peer which can pause after streaming one text fragment."""

    url: str
    release: threading.Event
    hold_first_delta: threading.Event
    requests: list[dict[str, Any]]


@pytest.fixture
def model_server() -> Iterator[ModelServer]:
    """Real provider HTTP streaming, only the server is faked."""
    release = threading.Event()
    hold_first_delta = threading.Event()
    requests: list[dict[str, Any]] = []
    first = {"model": "stub:8b", "done": False, "message": {"role": "assistant", "content": "answer"}}
    final = {
        **first,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 8,
        "eval_count": 1,
        "message": {"role": "assistant", "content": ""},
    }
    head = ndjson_response([first]).content
    tail = ndjson_response([final]).content

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - match the server handler signature.
            pass

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                if hold_first_delta.is_set() and not release.wait(25):
                    return
                self.wfile.write(head)
                self.wfile.flush()
                if release.wait(25):
                    self.wfile.write(tail)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield ModelServer(f"http://127.0.0.1:{server.server_port}", release, hold_first_delta, requests)
        finally:
            release.set()
            server.shutdown()
            thread.join(timeout=5)


@dataclass
class Terminal:
    """Run each command in a fresh interpreter, isolating its state and child processes."""

    root: Path
    config: Path
    workers: dict[int, Path]

    def command(self, *args: str) -> tuple[str, ...]:
        """Build a command with this test's storage root."""
        return (*_COMMAND, args[0], "-s", str(self.root), *args[1:])

    def invoke(self, *args: str, code: int = 0) -> dict[str, Any]:
        """Invoke a command that returns public JSON run state."""
        result = self.raw(*args, code=code)
        run = json.loads(result.stdout)
        assert run["schema"] == "mindroom.headless/v1"
        return run

    def raw(self, *args: str, code: int = 0) -> subprocess.CompletedProcess[str]:
        """Capture both streams and check the exit code."""
        result = subprocess.run(self.command(*args), capture_output=True, text=True, timeout=20, check=False)
        assert result.returncode == code, (result.stdout, result.stderr)
        return result

    def launch(self, *options: str, target: tuple[str, ...] = ("-a", "coder")) -> dict[str, Any]:
        """Launch a detached turn and ensure it can be cleaned up."""
        run = self.invoke("run", "Remember this prompt", "-d", "-c", str(self.config), *target, *options)
        self.workers[run["pid"]] = self.directory(run)
        return run

    def directory(self, run: dict[str, Any]) -> Path:
        """Locate the persistent session from public state."""
        return self.root / "sessions" / run["session_id"].removeprefix("headless:")


@pytest.fixture
def terminal(tmp_path: Path, model_server: ModelServer, monkeypatch: pytest.MonkeyPatch) -> Iterator[Terminal]:
    """Model settings come from the config file's directory, not from the worker's cwd."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / ".env").write_text(f"OLLAMA_HOST={model_server.url}\n")
    config = bundle / "my-models.yaml"
    config.write_text("""\
administrators: ['@local:localhost']
memory: none
models:
  default: {provider: ollama, id: 'stub:8b'}
agents:
  coder: {display_name: Coder, include_default_tools: false}
teams:
  crew: {display_name: Crew, role: 'Work together', agents: [coder]}
""")
    cli = Terminal(tmp_path / "headless", config, {})
    try:
        yield cli
    finally:
        for pid, directory in cli.workers.items():
            if directory.exists() and file_lock_is_held(directory / "lock"):
                current = json.loads((directory / "run.json").read_text())
                if current["pid"] == pid:
                    with suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)


def _await_text_delta(run: dict[str, Any]) -> None:
    path = Path(run["events_path"])
    deadline = time.monotonic() + 10
    while '"type": "text_delta"' not in path.read_text():
        assert time.monotonic() < deadline, path.read_text()
        time.sleep(0.05)


def test_detach_holds_lock_while_parent_has_exited_and_wait_returns_result(
    terminal: Terminal,
    model_server: ModelServer,
) -> None:
    """An accepted worker owns the lock, status isn't the request, and a wait timeout never stops it."""
    run = terminal.launch()
    session = run["session_id"]
    assert run["status"] == "running"
    assert run["ok"] is None
    directory = terminal.directory(run)
    assert file_lock_is_held(directory / "lock")
    _await_text_delta(run)
    assert terminal.invoke("status", session) == run
    assert terminal.invoke("wait", session, "--timeout", "0.1", code=3) == run
    assert terminal.invoke("run", "next", "--resume", session, code=3)["error"]["type"] == "session_busy"
    assert terminal.invoke("run", "next", "--resume", session, "--detach", code=3)["error"]["type"] == "session_busy"
    assert "Remember this prompt" not in json.dumps(run)
    assert not (directory / "turn_request.json").exists()

    model_server.release.set()
    done = terminal.invoke("wait", session, "--timeout", "8")
    assert (done["status"], done["ok"], done["text"], done["model"]) == ("finished", True, "answer", "stub:8b")
    assert done["usage"]["input_tokens"] == 8
    assert terminal.invoke("cancel", session) == done
    assert not file_lock_is_held(directory / "lock")

    # Both launch paths use the same durable conversation. A quick detached turn may finish before its parent reads it.
    next_turn = terminal.invoke("run", "follow-up", "--resume", session, "--detach")
    terminal.workers[next_turn["pid"]] = directory
    assert next_turn["turn"] == 2
    assert terminal.invoke("wait", session)["ok"] is True
    assert [(m["role"], m["content"]) for m in model_server.requests[-1]["messages"] if m["role"] != "system"] == [
        ("user", "Remember this prompt"),
        ("assistant", "answer"),
        ("user", "follow-up"),
    ]


def test_cancel_escalates_and_preserves_streamed_text(terminal: Terminal) -> None:
    """A stalled stream may need SIGTERM; the partial answer must still survive."""
    text = terminal.raw("run", "hello", "-a", "coder", "-c", str(terminal.config), "-d", "-f", "text")
    assert text.stdout == ""
    session_id = next(
        line.removeprefix("session_id: ") for line in text.stderr.splitlines() if line.startswith("session_id: ")
    )
    run = terminal.invoke("status", session_id)
    terminal.workers[run["pid"]] = terminal.directory(run)
    _await_text_delta(run)
    done = terminal.invoke("cancel", session_id, code=130)
    assert (done["status"], done["stop_reason"], done["text"]) == ("finished", "interrupted", "answer")
    assert terminal.invoke("cancel", run["session_id"], code=130) == done
    assert terminal.invoke("wait", run["session_id"], code=130) == done
    assert terminal.invoke("status", run["session_id"]) == done


def test_cancel_gracefully_interrupts_an_uncommitted_request(terminal: Terminal, model_server: ModelServer) -> None:
    """Before the first delta, SIGINT lets the SDK settle the in-flight request without escalating."""
    model_server.hold_first_delta.set()
    run = terminal.launch()
    deadline = time.monotonic() + 8
    while not model_server.requests:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    done = terminal.invoke("cancel", run["session_id"], code=130)
    assert (done["status"], done["stop_reason"], done["text"]) == ("finished", "interrupted", "")
    assert done["model_calls"] == 1  # A hard task cancel cannot return SDK turn accounting.


def test_team_worker_applies_turn_timeout(terminal: Terminal) -> None:
    """A detached team reports readiness after opening and times out a stalled leader."""
    run = terminal.launch("--timeout", "3", target=("-t", "crew"))
    _await_text_delta(run)
    done = terminal.invoke("wait", run["session_id"], code=130)
    assert done["target"] == {"kind": "team", "name": "crew"}
    assert done["status"] == "finished"
    assert done["stop_reason"] == "timeout"
    assert done["error"]["type"] == "timeout"
    assert (
        terminal.invoke("run", "try", "-r", run["session_id"], "--max-cost-usd", "0.5", code=2)["status"] == "rejected"
    )


@pytest.mark.parametrize("target", [("-a", "unknown"), ("-t", "unknown")])
@pytest.mark.parametrize("detach", [True, False])
def test_preflight_rejects_without_orphan(
    terminal: Terminal,
    model_server: ModelServer,
    target: tuple[str, str],
    *,
    detach: bool,
) -> None:
    """Success is not acknowledged until the actual worker's setup has passed preflight."""
    mode = ("-d",) if detach else ()
    failed = terminal.invoke("run", "hello", "-c", str(terminal.config), *target, *mode, code=2)
    assert failed["status"] == "rejected"
    assert failed["session_id"] is None
    assert failed["events_path"] is None
    assert "no " in failed["error"]["problems"][0]
    assert list((terminal.root / "sessions").iterdir()) == []
    assert not model_server.requests


def test_detached_team_rejects_unavailable_required_mcp(terminal: Terminal, model_server: ModelServer) -> None:
    """A member's required MCP server must be discovered before the launcher reports success."""
    data = yaml.safe_load(terminal.config.read_text())
    data["agents"]["coder"]["tools"] = ["mcp_missing"]
    data["mcp_servers"] = {
        "missing": {"transport": "stdio", "command": str(terminal.config.parent / "absent"), "required": True},
    }
    terminal.config.write_text(yaml.safe_dump(data))
    failed = terminal.invoke("run", "hello", "-d", "-c", str(terminal.config), "-t", "crew", code=2)
    assert failed["status"] == "rejected"
    assert "Required MCP servers failed discovery: missing" in failed["error"]["message"]
    assert list((terminal.root / "sessions").iterdir()) == []
    assert not model_server.requests


@pytest.mark.parametrize("target", [("-a", "coder", "--minimal"), ("-t", "crew")])
def test_detached_rejects_listener_bind_failure(
    terminal: Terminal,
    model_server: ModelServer,
    monkeypatch: pytest.MonkeyPatch,
    target: tuple[str, ...],
) -> None:
    """Bind failure in the inherited-lock worker is a startup rejection, not an accepted launch."""
    data = yaml.safe_load(terminal.config.read_text())
    coder = data["agents"]["coder"]
    if "--minimal" in target:
        coder["tools"] = ["shell"]
    else:
        coder["delegate_to"] = ["helper"]
        data["agents"]["helper"] = {"display_name": "Helper", "tools": ["shell"], "include_default_tools": False}
    terminal.config.write_text(yaml.safe_dump(data))

    # The worker is a fresh interpreter. Fail only the ephemeral loopback bind used by its CLI listener.
    site = terminal.config.parent
    (site / "sitecustomize.py").write_text("""\
import errno
import socket

create_server = socket.create_server

def refuse_cli_listener(address, *args, **kwargs):
    if address == ("127.0.0.1", 0):
        raise OSError(errno.EADDRINUSE, "test agent CLI listener bind failure")
    return create_server(address, *args, **kwargs)

socket.create_server = refuse_cli_listener
""")
    monkeypatch.setenv("PYTHONPATH", str(site), prepend=os.pathsep)

    failed = terminal.invoke("run", "hello", "-d", "-c", str(terminal.config), "--local-tools", *target, code=2)
    assert failed["status"] == "rejected"
    assert "test agent CLI listener bind failure" in failed["error"]["message"]
    assert list((terminal.root / "sessions").iterdir()) == []
    assert not model_server.requests


@pytest.mark.parametrize("signum", [signal.SIGKILL, signal.SIGTERM])
def test_worker_aborts_if_launcher_is_interrupted_before_ready(
    terminal: Terminal,
    model_server: ModelServer,
    monkeypatch: pytest.MonkeyPatch,
    signum: signal.Signals,
) -> None:
    """A disconnected launcher prevents model work; SIGTERM also reports the interrupted turn."""
    data = yaml.safe_load(terminal.config.read_text())
    data["agents"]["coder"]["tools"] = ["shell"]
    terminal.config.write_text(yaml.safe_dump(data))
    site = terminal.config.parent
    if signum == signal.SIGTERM:
        (site / "exit_without_result").touch()
    (site / "sitecustomize.py").write_text("""\
import os
import signal
import socket
import sys
import time
from pathlib import Path

site = Path(__file__).parent
create_server = socket.create_server

def pause_startup():
    (site / "paused").touch()
    deadline = time.monotonic() + 10
    while not (site / "release").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("test did not release paused startup")
        time.sleep(0.02)

def pause_cli_listener(address, *args, **kwargs):
    if address == ("127.0.0.1", 0):
        pause_startup()
    return create_server(address, *args, **kwargs)

if "--ready-fd" in sys.argv and (site / "exit_without_result").exists():
    signal.signal(signal.SIGINT, lambda *_: os._exit(130))
    pause_startup()
socket.create_server = pause_cli_listener
""")
    monkeypatch.setenv("PYTHONPATH", str(site), prepend=os.pathsep)
    options = ("-d", "-a", "coder", "-c", str(terminal.config), "--minimal", "--local-tools")
    args = terminal.command("run", "hello", *options)
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as launcher:
        try:
            deadline = time.monotonic() + 10
            while not (site / "paused").exists():
                assert launcher.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.02)
            (directory,) = (terminal.root / "sessions").iterdir()
            state = json.loads((directory / "run.json").read_bytes())
            assert state["status"] == "starting"
            if signum == signal.SIGTERM:
                assert not Path(state["events_path"]).exists()
            else:
                terminal.workers[state["pid"]] = directory
            launcher.send_signal(signum)
            stdout, stderr = launcher.communicate(timeout=8)
            assert launcher.returncode == (130 if signum == signal.SIGTERM else -signal.SIGKILL), stderr
        finally:
            (site / "release").touch()
            if launcher.poll() is None:
                launcher.kill()
    done = terminal.invoke("wait", state["session_id"], "--timeout", "5", code=130)
    assert (done["status"], done["stop_reason"], done["model_calls"]) == ("finished", "interrupted", 0)
    if signum == signal.SIGTERM:
        reported = json.loads(stdout)
        assert done == reported
        assert reported["session_id"] == state["session_id"]
        assert reported["error"] == {"type": "interrupted", "message": "Turn interrupted."}
        events = Path(reported["events_path"])
        assert events.is_file()
        assert [json.loads(line) for line in events.read_text().splitlines()] == [{"type": "result", **reported}]
    assert not model_server.requests


def test_detached_worker_ignores_cwd_module_shadowing(
    terminal: Terminal,
    model_server: ModelServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both the launcher used by the test and its new interpreter exclude the cwd from Python's search path."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    (Path.cwd() / "mindroom.py").write_text('raise RuntimeError("must not import from the cwd")\n')
    model_server.release.set()
    run = terminal.launch()
    assert terminal.invoke("wait", run["session_id"])["text"] == "answer"


def test_closed_stdout_exits_without_retrying_output(terminal: Terminal, model_server: ModelServer) -> None:
    """No error JSON or traceback is written when the output reader disconnects."""
    model_server.release.set()
    args = terminal.command("run", "hello", "-a", "coder", "-c", str(terminal.config), "--ephemeral")
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout is not None
        assert process.stderr is not None
        process.stdout.close()
        assert process.wait(timeout=10) == 1
        assert b"BrokenPipeError" not in process.stderr.read()


@pytest.mark.parametrize(("settled", "code"), [(True, 0), (False, 3)])
def test_cancel_reports_completed_or_still_owned_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    settled: bool,
    code: int,
) -> None:
    """Cancel returns the actual outcome if settled, and pending if neither signal frees the lock."""
    lock = try_exclusive_file_lock(tmp_path / "lock")
    assert lock is not None
    run = headless_runs.new_run(tmp_path)
    run.update(status="running", pid=os.getpid())
    snapshot = tmp_path / "run.json"
    headless_runs.write_json(snapshot, run)
    signals = []

    def kill(pid: int, signum: signal.Signals) -> None:
        assert pid == run["pid"]
        signals.append(signum)
        if settled:
            run.update(status="finished", ok=True, stop_reason="completed")
            headless_runs.write_json(snapshot, run)
            lock.close()

    monkeypatch.setattr(headless_runs, "_GRACE", 0)
    monkeypatch.setattr(os, "kill", kill)
    with lock:
        assert headless_runs.cancel_run(tmp_path) == (run, code)
        assert file_lock_is_held(tmp_path / "lock") is not settled
    assert signals == ([signal.SIGINT] if settled else [signal.SIGINT, signal.SIGTERM])


def test_killed_worker_is_persistently_lost_and_can_be_resumed(terminal: Terminal, model_server: ModelServer) -> None:
    """SIGKILL releases the inherited lock, and status reconciles stale running state without an exit failure."""
    run = terminal.launch()
    _await_text_delta(run)
    os.kill(run["pid"], signal.SIGKILL)
    deadline = time.monotonic() + 5
    while file_lock_is_held(terminal.directory(run) / "lock"):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    lost = terminal.invoke("status", run["session_id"])
    assert (lost["status"], lost["ok"], lost["error"]["type"]) == ("lost", False, "worker_lost")
    assert json.loads((terminal.directory(run) / "run.json").read_text()) == lost
    assert terminal.invoke("wait", run["session_id"], code=1) == lost
    model_server.release.set()
    resumed = terminal.invoke("run", "recover", "--resume", run["session_id"])
    assert resumed["turn"] == 2
    assert resumed["ok"] is True


def test_stdout_streams_before_blocking_turn_finishes(terminal: Terminal, model_server: ModelServer) -> None:
    """NDJSON is actually live over a subprocess pipe, not buffered until the command exits."""
    args = terminal.command("run", "hello", "-a", "coder", "-c", str(terminal.config), "-f", "ndjson")
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            assert process.stdout is not None
            start = json.loads(process.stdout.readline())
            delta = json.loads(process.stdout.readline())
            assert start["type"] == "run_started"
            assert delta["type"] == "text_delta"
            assert process.poll() is None
            model_server.release.set()
            remaining, stderr = process.communicate(timeout=8)
            assert process.returncode == 0, stderr
            (done,) = map(json.loads, remaining.splitlines())
            assert done["type"] == "result"
            assert done["text"] == "answer"
        finally:
            if process.poll() is None:
                process.kill()
