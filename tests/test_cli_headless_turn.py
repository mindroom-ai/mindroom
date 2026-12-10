"""Regression tests for headless CLI config selection and turn settlement."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import TypeAdapter

from mindroom import _headless_gateway
from mindroom import headless as sdk
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.cli import headless_runs, headless_worker
from mindroom.cli.headless_turn import _result_fields
from mindroom.config.resolution import resolve_scope
from mindroom.constants import AI_RUN_METADATA_KEY
from mindroom.providers import registry
from mindroom.runtime_env_policy import CONTROL_STATE_PATH_ENV
from tests.budget_helpers import priced_model
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.headless_cli_helpers import (
    cli_fixture,  # noqa: F401 - pytest fixture.
    configured_agent,
    run_state,
)
from tests.minimal_agent_fixtures import ScriptedProvider
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from typing import TextIO

    from starlette.types import ASGIApp

    from mindroom._headless_config import ValidatedConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from tests.headless_cli_helpers import Cli


def test_missing_explicit_env_config_does_not_fall_back(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing MINDROOM_CONFIG_PATH is reported even when the cwd config would work."""
    cli.config(configured_agent())
    missing = cli.home / "missing.yaml"
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", f"  {missing}  ")
    model = ScriptedProvider(["must not run"])
    model.install(monkeypatch)
    result = run_state(cli.invoke("run", "hello", "-a", "coder"), 2)
    assert result["error"]["type"] == "config_error"
    assert str(missing) in result["error"]["message"]
    assert not model.requests


def test_ad_hoc_provider_id_skips_unrelated_config(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A standalone provider model neither loads implicit YAML nor attaches it to the session."""
    (cli.home / "config.yaml").write_text("unclosed: [\n")
    ScriptedProvider(["standalone"]).install(monkeypatch)
    result = cli.invoke("run", "hello", "-m", "openai:scripted")
    run = run_state(result)
    assert run["text"] == "standalone"
    assert (run["model_calls"], run["cost_usd"], run["cost_unknown"]) == (1, None, True)
    assert "Compaction unavailable for this run" not in result.stderr
    assert json.loads((cli.directory(run) / "session.json").read_bytes())["config_path"] is None


@pytest.mark.parametrize(
    ("target", "model_ref", "settings", "enabled"),
    [
        ("agent", "default", {}, True),
        ("coder", "openai:scripted", {}, False),
        ("coder", "openai:scripted", {"defaults": {"compaction": None}}, False),
        (
            "coder",
            "openai:scripted",
            {"defaults": {"compaction": None}, "agent": {"compaction": {"enabled": True}}},
            False,
        ),
        (
            "coder",
            "openai:scripted",
            {"defaults": {"compaction": {"enabled": True}}, "agent": {"compaction": None}},
            False,
        ),
        ("coder", "openai:scripted", {"defaults": {"compaction": {"model": "default"}}}, True),
        ("coder", "openai:scripted", {"agent": {"compaction": {"model": "default"}}}, True),
        (
            "coder",
            "openai:scripted",
            {"defaults": {"compaction": {"model": "default"}}, "agent": {"compaction": {"model": None}}},
            False,
        ),
    ],
)
def test_compaction_for_model_override(
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    model_ref: str,
    settings: dict[str, Any],
    *,
    enabled: bool,
) -> None:
    """Only implicit compaction without a window is suppressed for a model override."""
    data = configured_agent(**settings.get("agent", {})) | {"defaults": settings.get("defaults", {})}
    data["models"]["default"]["context_window"] = 64_000
    cli.config(data)

    def model(config: Config, _paths: RuntimePaths, _name: str, **_kwargs: object) -> ScriptedModel:
        history = resolve_scope(config, target).history_settings
        assert history.automatic_compaction is enabled
        return ScriptedModel([answer("done")])

    monkeypatch.setattr(registry, "build_model_provider", model)
    options = () if target == "agent" else ("-a", target)
    result = cli.invoke("run", "hello", "--ephemeral", "-m", model_ref, *options)
    assert run_state(result)["text"] == "done"
    assert "Compaction unavailable for this run" not in result.stderr


@pytest.mark.parametrize("model", ["default", "openai:scripted"])
@pytest.mark.parametrize("cost_limit", [(), ("--max-cost-usd", "1")])
def test_ad_hoc_respects_selected_config_ai_policy(
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    cost_limit: tuple[str, ...],
) -> None:
    """The selected config can deny model calls even on a synthetic ad-hoc agent."""
    path = cli.config(configured_agent() | {"ai_policy": {"default": []}})
    adapter = ScriptedModel([answer("must not reach the provider")])
    monkeypatch.setattr(registry, "_build_adapter", lambda *_args, **_kwargs: adapter)

    run = run_state(cli.invoke("run", "hello", "-c", str(path), "-m", model, *cost_limit), 1)
    assert "blocked for chat" in run["error"]["message"]
    assert (run["model_calls"], run["cost_usd"], run["cost_unknown"]) == (0, None, False)
    assert not adapter.requests


@pytest.mark.parametrize("target", [(), ("-a", "coder")])
@pytest.mark.parametrize("level", ["xhigh", "invalid"])
def test_configured_model_reasoning_level(
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
    target: tuple[str, ...],
    level: str,
) -> None:
    """Both configured and ad-hoc agents use the requested alias variant."""
    data = configured_agent()
    data["models"]["sol"] = priced_model() | {"reasoning": {"levels": ["low", "xhigh"], "default": "low"}}
    cli.config(data)

    def model(config: Config, _paths: RuntimePaths, name: str, **_kwargs: object) -> ScriptedModel:
        assert name == "sol@xhigh"
        reasoning = config.models[name].reasoning
        assert reasoning is not None
        assert reasoning.default == "xhigh"
        return ScriptedModel([answer("resolved")])

    monkeypatch.setattr(registry, "build_model_provider", model)
    result = cli.invoke("run", "hello", "-m", f"sol@{level}", *target)
    if level == "invalid":
        error = run_state(result, 2)["error"]
        assert error["type"] == "config_error"
        assert "unsupported level" in error["message"]
    else:
        assert run_state(result)["text"] == "resolved"


@pytest.mark.parametrize("with_env", [True, False])
def test_control_state_stays_private(cli: Cli, monkeypatch: pytest.MonkeyPatch, *, with_env: bool) -> None:
    """Neither the process environment nor the config's .env can redirect control state."""
    cli.config(configured_agent())
    external = str(cli.home / "live-control")
    monkeypatch.delenv(CONTROL_STATE_PATH_ENV, raising=False)
    if with_env:
        monkeypatch.setenv(CONTROL_STATE_PATH_ENV, external)
    (cli.home / ".env").write_text(f"{CONTROL_STATE_PATH_ENV}={external}\n")
    seen = []

    def model(_config: Config, paths: RuntimePaths, _name: str, **_kwargs: object) -> ScriptedModel:
        seen.append(paths.control_state_root)
        return ScriptedModel([answer("private")])

    monkeypatch.setattr(registry, "build_model_provider", model)
    run = run_state(cli.invoke("run", "hello", "-a", "coder"))
    assert seen == [cli.directory(run) / "store" / "control_state"]
    assert os.getenv(CONTROL_STATE_PATH_ENV) == (external if with_env else None)


@pytest.mark.parametrize("kind", ["value", "validation"])
def test_runtime_value_error_is_not_a_rejection(cli: Cli, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """A ValueError raised after readiness is an ordinary turn failure."""
    cli.config(configured_agent())

    async def fail(*_args: object, **_kwargs: object) -> None:
        if kind == "validation":
            TypeAdapter(int).validate_python("private input")
        msg = "mid-turn failure"
        raise ValueError(msg)

    monkeypatch.setattr(sdk, "ai_response", fail)
    run = run_state(cli.invoke("run", "hello", "-a", "coder"), 1)
    assert run["status"] == "finished"
    assert run["error"]["type"] == "run_error"
    assert ("valid integer" if kind == "validation" else "mid-turn failure") in run["error"]["message"]
    assert "private input" not in run["error"]["message"]
    assert cli.directory(run).is_dir()
    assert run_state(cli.invoke("status", run["session_id"])) == run


def test_lost_startup_discards_unread_request(tmp_path: Path) -> None:
    """Reconciliation after worker EOF removes a private request left before worker setup."""
    (tmp_path / "lock").touch()
    headless_runs.write_json(tmp_path / "run.json", headless_runs.new_run(tmp_path))
    request = tmp_path / "turn_request.json"
    headless_runs.write_json(request, {"prompt": "private input"})
    assert headless_runs.status_run(tmp_path)["status"] == "lost"
    assert not request.exists()


def test_list_tolerates_concurrent_discard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session can disappear after selection but before its status is reconciled."""
    directory = headless_runs.session_dir(tmp_path)
    launch = headless_runs.Launch(kind="agent", name="coder", workdir=str(tmp_path))
    run = headless_runs.new_run(directory, launch)
    headless_runs.publish_start(directory, run, launch)
    assert headless_runs.session_dir(tmp_path, "latest") == directory
    assert headless_runs.read_json(directory / "run.json")["status"] == "starting"
    status_run = headless_runs.status_run

    def discard_then_inspect(path: Path) -> headless_runs.Run:
        headless_runs.discard_session(path, run)
        return status_run(path)

    monkeypatch.setattr(headless_runs, "status_run", discard_then_inspect)
    assert headless_runs.list_sessions(tmp_path) == []
    assert not directory.exists()


def test_detached_resume_reports_publication_error(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed publication must not report the previous turn as this launch's result."""
    cli.config(configured_agent())
    ScriptedProvider(["first answer"]).install(monkeypatch)
    first = run_state(cli.invoke("run", "hello", "-a", "coder"))
    path = cli.directory(first) / "run.json"
    before = path.read_bytes()

    def disk_full(*_args: object) -> None:
        msg = "No space left on device"
        raise OSError(errno.ENOSPC, msg)

    monkeypatch.setattr(headless_worker, "publish_start", disk_full)
    failed = run_state(cli.invoke("run", "continue", "--detach", "--resume", first["session_id"]), 2)
    assert failed["ok"] is False
    assert failed["text"] == ""
    assert "No space left on device" in failed["error"]["message"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("options", [(), ("--detach",)])
def test_new_session_publication_error_leaves_no_orphan(
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
    options: tuple[str, ...],
) -> None:
    """A failed starting snapshot removes the new session, including its already written settings."""
    original = headless_runs.write_json

    def disk_full(path: Path, document: headless_runs.Run) -> None:
        if path.name == "run.json":
            assert (path.parent / "session.json").is_file()
            msg = "No space left on device"
            raise OSError(errno.ENOSPC, msg)
        original(path, document)

    monkeypatch.setattr(headless_runs, "write_json", disk_full)
    run = run_state(cli.invoke("run", "hello", "-m", "openai:scripted", *options), 2)
    assert "No space left on device" in run["error"]["message"]
    assert not list((cli.root / "sessions").iterdir())


def test_detach_returns_accepted_snapshot(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fast worker's later result cannot replace its accepted turn in the launcher response."""
    path = cli.config(configured_agent() | {"ai_policy": {"default": []}})
    load = json.load

    def receive_after_settlement(pipe: TextIO) -> headless_runs.Run:
        message = load(pipe)
        (directory,) = (cli.root / "sessions").iterdir()
        settled, code = headless_runs.wait_run(directory, 10)
        assert code == 1
        assert settled["status"] == "finished"
        return message

    monkeypatch.setattr(json, "load", receive_after_settlement)
    accepted = run_state(cli.invoke("run", "hello", "-a", "coder", "-c", str(path), "--detach"))
    assert accepted["status"] == "running"
    assert accepted["ok"] is None
    settled = run_state(cli.invoke("wait", accepted["session_id"]), 1)
    assert (accepted["pid"], accepted["turn"], accepted["events_path"]) == (
        settled["pid"],
        settled["turn"],
        settled["events_path"],
    )


@pytest.mark.parametrize("boundary", ["sdk-import", "first-write", "start-published", "worker-spawn"])
def test_sigterm_during_startup_settles_before_running(cli: Cli, boundary: str) -> None:
    """SIGTERM before SDK setup or worker creation prints and persists an interrupted snapshot."""
    script = """\
import builtins
import os
import signal
import subprocess
import sys

from mindroom.cli import headless_runs, headless_turn, headless_worker
from mindroom.cli.main import main

boundary = sys.argv.pop(1)
original_import = builtins.__import__
original_popen = subprocess.Popen
original_write_json = headless_runs.write_json
original_publish_start = headless_worker.publish_start

def import_with_interrupt(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "mindroom" and "headless" in (fromlist or ()):
        builtins.__import__ = original_import
        os.kill(os.getpid(), signal.SIGTERM)
    return original_import(name, globals, locals, fromlist, level)

def spawn_with_interrupt(args, *positional, **kwargs):
    if "mindroom.cli.headless_worker" in args:
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("expected SIGTERM to interrupt the launch before spawning")
    return original_popen(args, *positional, **kwargs)

def unexpected_turn(*args, **kwargs):
    raise AssertionError("turn setup ran before the startup interrupt was handled")

def write_with_interrupt(path, document):
    if path.name == "session.json":
        os.kill(os.getpid(), signal.SIGTERM)
    original_write_json(path, document)

def publish_with_interrupt(*args):
    original_publish_start(*args)
    os.kill(os.getpid(), signal.SIGTERM)

headless_turn._turn_config = unexpected_turn
if boundary == "sdk-import":
    builtins.__import__ = import_with_interrupt
elif boundary == "worker-spawn":
    subprocess.Popen = spawn_with_interrupt
elif boundary == "start-published":
    headless_worker.publish_start = publish_with_interrupt
else:
    headless_runs.write_json = write_with_interrupt
main()
"""
    detach = () if boundary == "sdk-import" else ("--detach",)
    command = [sys.executable, "-P", "-c", script, boundary, "headless", "run", "hello", "-m", "ollama:unused", *detach]
    process = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    assert process.returncode == 130, (process.stdout, process.stderr)
    run = json.loads(process.stdout)
    assert (run["status"], run["stop_reason"], run["model_calls"]) == ("finished", "interrupted", 0)
    assert (run["pid"] is None) == bool(detach)
    if boundary == "first-write":
        assert run["session_id"] is None
        assert run["events_path"] is None
        assert not list((cli.root / "sessions").iterdir())
        return
    events = Path(run["events_path"]).read_text().splitlines()
    assert [json.loads(line) for line in events] == [{"type": "result", **run}]
    assert not (cli.directory(run) / "turn_request.json").exists()
    assert run_state(cli.invoke("wait", run["session_id"], "--timeout", "0.1"), 130) == run


@pytest.mark.parametrize("reason", ["completed", "max_model_calls"])
def test_signal_during_close_preserves_settled_result(cli: Cli, monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    """An interrupt during awaited teardown cannot erase an already settled answer or limit."""
    cli.config(configured_agent(tools=["file"]))
    if reason == "completed":
        model = ScriptedModel([answer("answer")])
    else:
        call = tool_call("write_file", "call1", path="note.txt", content="note")
        model = ScriptedModel([calls(call, content="answer")])
    install_model_providers(monkeypatch, {"default": model})
    close = sdk.HeadlessSession.close

    async def signal_then_close(session: sdk.HeadlessSession) -> None:
        try:
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.Future()
        finally:
            await close(session)

    monkeypatch.setattr(sdk.HeadlessSession, "close", signal_then_close)
    run = run_state(cli.invoke("run", "hello", "-a", "coder", "--max-model-calls", "1"), int(reason != "completed"))
    assert (run["stop_reason"], run["text"], run["model_calls"], run["tool_calls"]) == (
        reason,
        "answer",
        1,
        int(reason == "max_model_calls"),
    )


def test_timeout_during_close_preserves_interrupted_accounting(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A timeout can settle the SDK turn before the hard-cancel reaches teardown."""
    cli.config(configured_agent())
    interrupted = asyncio.Event()
    close = sdk.HeadlessSession.close

    def interrupt(_session: sdk.HeadlessSession) -> bool:
        interrupted.set()
        return True

    async def send(_session: sdk.HeadlessSession, _prompt: str, **_kwargs: object) -> sdk.HeadlessResult:
        await interrupted.wait()
        return sdk.HeadlessResult(
            "partial answer",
            False,
            False,
            2,
            {AI_RUN_METADATA_KEY: {"usage": {"input_tokens": 3}, "cost": {"usd": "0.01"}}},
            stop_reason="interrupted",
            model_calls=1,
        )

    async def close_until_cancelled(session: sdk.HeadlessSession) -> None:
        try:
            await asyncio.Future()
        finally:
            await close(session)

    monkeypatch.setattr(sdk.HeadlessSession, "interrupt", interrupt)
    monkeypatch.setattr(sdk.HeadlessSession, "send", send)
    monkeypatch.setattr(sdk.HeadlessSession, "close", close_until_cancelled)
    run = run_state(cli.invoke("run", "hello", "-a", "coder", "--timeout", "1"), 130)
    assert (run["stop_reason"], run["model_calls"], run["tool_calls"], run["text"]) == (
        "timeout",
        1,
        2,
        "partial answer",
    )
    assert run["usage"] == {"input_tokens": 3}
    assert run["cost_usd"] == 0.01


@pytest.mark.parametrize("close", ["team-session", "team-listener", "agent-listener"])
def test_signal_during_turn_close_keeps_completed_result(cli: Cli, monkeypatch: pytest.MonkeyPatch, close: str) -> None:
    """Settled team and agent results survive cancellation during awaited cleanup."""
    if close.startswith("team"):
        config = configured_agent(delegate_to=["helper"])
        config["agents"]["helper"] = {"display_name": "Helper", "tools": ["shell"], "include_default_tools": False}
        config["teams"] = {"crew": {"display_name": "Crew", "role": "Work", "agents": ["coder"]}}
        target: tuple[str, ...] = ("-t", "crew")
    else:
        config = configured_agent(tools=["shell"])
        target = ("-a", "coder", "--minimal")
    cli.config(config)
    ScriptedProvider(["completed answer"]).install(monkeypatch)
    open_session = sdk._open_session
    listener = _headless_gateway.headless_listener
    closed = []

    async def signal_during_close() -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(0.01)
        closed.append(True)

    async def with_interrupting_close(
        validate: Callable[..., ValidatedConfig],
        storage: str | Path | None,
        *,
        session_id: str,
    ) -> sdk._OpenSession:
        opened = await open_session(validate, storage, session_id=session_id)
        opened.stack.push_async_callback(signal_during_close)
        return opened

    @asynccontextmanager
    async def with_interrupting_listener(app: ASGIApp, name: str) -> AsyncIterator[int]:
        async with listener(app, name) as port:
            try:
                yield port
            finally:
                await run_coroutine_until_complete(signal_during_close())

    if close.endswith("listener"):
        monkeypatch.setattr(_headless_gateway, "headless_listener", with_interrupting_listener)
    else:
        monkeypatch.setattr(sdk, "_open_session", with_interrupting_close)
    run = run_state(cli.invoke("run", "hello", *target, "--local-tools"))
    assert run["status"] == "finished"
    assert run["ok"] is True
    assert (run["stop_reason"], run["text"], run["model_calls"]) == ("completed", "completed answer", 1)
    assert closed == [True]


@pytest.mark.parametrize(
    ("cost", "budget_unknown", "metadata_unknown", "expected"),
    [
        ({}, False, False, (None, True)),
        ({"usd": "0"}, False, False, (0.0, False)),
        ({"usd": "0.1", "subagents_usd": "0.2", "workflows_usd": "0.3"}, False, False, (0.6, False)),
        ({"usd": "0.1"}, True, False, (0.1, True)),
        ({"workflows_usd": "0.00"}, False, True, (0.0, True)),
    ],
)
def test_total_turn_cost(
    cost: dict[str, str],
    budget_unknown: bool,
    metadata_unknown: bool,
    expected: tuple[float | None, bool],
) -> None:
    """Sum all known spend without float drift and preserve any unknown components."""
    metadata = {
        AI_RUN_METADATA_KEY: {"cost": cost, "cost_unknown": metadata_unknown},
        "run_cost_budget": {"cost_unknown": budget_unknown},
    }
    fields = _result_fields(sdk.HeadlessResult("done", True, False, 0, metadata, model_calls=1))
    assert (fields["cost_usd"], fields["cost_unknown"]) == expected
