"""Headless CLI behavior with the real SDK and SQLite and a scripted model."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml
from click.testing import _NamedTextIOWrapper
from typer.testing import CliRunner

from mindroom.cli import headless_runs
from mindroom.cli.main import app
from mindroom.file_locks import file_lock_is_held
from mindroom.llm.provider import ModelIdentity
from mindroom.providers import registry
from mindroom.providers.live_sessions import LiveProcess, SessionRegistry
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from tests.budget_helpers import priced_model
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.headless_cli_helpers import cli_fixture  # noqa: F401 - pytest fixture.
from tests.headless_cli_helpers import configured_agent as _config
from tests.headless_cli_helpers import run_state as _run
from tests.minimal_agent_fixtures import ScriptedProvider
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from tests.headless_cli_helpers import Cli


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-a", "coder", "-t", "crew"], "either --agent or --team"),
        (["-a", "coder", "--instructions", "do this"], "only for ad-hoc"),
        (["-t", "crew", "-T", "file"], "only for ad-hoc"),
        (["-t", "crew", "--minimal"], "Teams do not support"),
        (["-t", "crew", "--max-cost-usd", "1"], "Teams do not support"),
        (["-t", "crew", "-m", "openai:model"], "Teams do not support"),
        (["--ephemeral", "-d"], "--detach requires"),
        (["-d", "-f", "ndjson"], "--detach requires"),
        (["--timeout", "nan"], "positive"),
        (["--max-model-calls", "0"], "positive"),
        (["--max-cost-usd", "-1"], "positive"),
        (["-C", "missing"], "existing directory"),
        (["-c", "missing"], "Config file not found"),
        (["-a", "coder"], "require a config"),
        (["--log-level", "noise"], "Unknown level"),
    ],
)
def test_rejects_invalid_launches_before_creating_storage(cli: Cli, args: list[str], message: str) -> None:
    """Validation is non-interactive and machine-readable with no side effects."""
    result = cli.invoke("run", "hello", *args)
    if "ndjson" in args:
        assert json.loads(result.stdout)["type"] == "result"
    assert message in _run(result, 2)["error"]["message"]
    assert not cli.root.exists()


@pytest.mark.parametrize(
    "flag",
    [
        ["-a", "coder"],
        ["-t", "crew"],
        ["-m", "default"],
        ["-T", "file"],
        ["--instructions", "s"],
        ["-C", "."],
        ["--minimal"],
        ["--local-tools"],
        ["-c", "config.yaml"],
        ["--ephemeral"],
    ],
)
def test_resume_rejects_session_settings(cli: Cli, flag: list[str]) -> None:
    """Even when supplied settings match, resume cannot override the launch spec."""
    run = _run(cli.invoke("run", "next", "--resume", "a" * 32, *flag), 2)
    assert "--resume keeps session settings" in run["error"]["message"]


@pytest.mark.parametrize(
    ("args", "input_", "expected"),
    [
        ([], "piped\n", "piped\n"),
        (["-"], "piped\n", "piped\n"),
        (["body", "--stdin"], "piped\n", "body\n\npiped\n"),
        (["body"], "ignored", "body"),
        ([], " \n", None),
    ],
)
def test_piped_prompt(
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    input_: str,
    expected: str | None,
) -> None:
    """Piped input is explicit with a positional prompt, otherwise it supplies the whole prompt."""
    cli.config(_config())
    model = ScriptedProvider(["reply"])
    model.install(monkeypatch)
    result = cli.invoke("run", "--ephemeral", *args, input_=input_)
    if expected is None:
        assert "non-empty PROMPT" in _run(result, 2)["error"]["message"]
        assert not model.requests
    else:
        assert _run(result)["session_id"] is None
        assert model.requests[0].messages[-1].content == expected
        assert not cli.root.exists()


@pytest.mark.parametrize("arg", [[], ["-"], ["--stdin"]])
def test_tty_is_never_read(cli: Cli, monkeypatch: pytest.MonkeyPatch, arg: list[str]) -> None:
    """Even explicit stdin input may not hang on a terminal."""

    def read(*_args: object) -> str:
        pytest.fail("attempted to read the live terminal")

    # Click swaps stdin for its own TextIOWrapper subclass.
    monkeypatch.setattr(_NamedTextIOWrapper, "isatty", lambda _self: True)
    monkeypatch.setattr(_NamedTextIOWrapper, "read", read)
    assert _run(cli.invoke("run", *arg), 2)["status"] == "rejected"


@pytest.mark.parametrize(
    ("options", "provider", "model_id"),
    [
        ([], "openai", "scripted"),
        (["-m", "ollama:alias"], "openai", "shadowed"),
        (["-m", "ollama:llama3:8b"], "ollama", "llama3:8b"),
        (["-m", "gemini:flash"], "gemini", "flash"),
        (["-a", "coder", "-m", "ollama:alias"], "openai", "shadowed"),
        (["-a", "coder", "-m", "ollama:llama3:8b"], "ollama", "llama3:8b"),
        (["-m", "fast"], "openai", "speedy"),
    ],
)
def test_model_resolution(
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    provider: str,
    model_id: str,
) -> None:
    """Exact aliases beat provider parsing, retaining the entire fallback graph."""
    data = _config()
    data["models"]["ollama:alias"] = {"provider": "openai", "id": "shadowed", "fallbacks": ["default"]}
    if options == ["-m", "fast"]:
        data["models"] = {"fast": priced_model("speedy") | {"fallbacks": ["backup"]}, "backup": priced_model()}
        data["agents"]["coder"]["model"] = "fast"
        data["router"] = {"model": "fast"}
    path = cli.config(data)
    if options == ["-m", "ollama:alias"]:
        options = [*options, "-c", str(path)]

    def model(config: Config, _paths: object, name: str, **_kwargs: object) -> ScriptedModel:
        chosen = config.models[name]
        assert (chosen.provider, chosen.id) == (provider, model_id)
        return ScriptedModel([answer("resolved")], identity=ModelIdentity(provider=provider, id=model_id))

    monkeypatch.setattr(registry, "build_model_provider", model)
    assert _run(cli.invoke("run", "hello", "--ephemeral", *options))["text"] == "resolved"


@pytest.mark.parametrize("model", [[], ["-m", "unknown:model"], ["-m", "openai:"]])
def test_missing_default_and_unknown_provider(cli: Cli, model: list[str]) -> None:
    """Without an explicit provider:id or config alias the error describes both syntaxes."""
    error = _run(cli.invoke("run", "hello", "--ephemeral", *model), 2)["error"]
    assert error["type"] == "model_error"
    assert "exact config alias or provider:id" in error["message"]


def test_discovery_precedence_and_explicit_override(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment config beats cwd, then home, but an explicit path beats all three."""
    cwd_config = cli.config(_config())
    home_config = cli.home / ".mindroom" / "config.yaml"
    home_config.parent.mkdir()
    cwd_config.rename(home_config)
    assert _run(cli.invoke("run", "hello", "-a", "home_agent", "--ephemeral"), 2)["error"]["problems"]
    cli.config(_config())
    preferred = cli.home / "preferred.yaml"
    preferred.write_text("{}")
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(preferred))
    model = ScriptedProvider(["explicit", "cwd", "home"])
    model.install(monkeypatch)
    assert _run(cli.invoke("run", "hello", "--ephemeral"), 2)["error"]["type"] == "model_error"
    assert _run(cli.invoke("run", "hello", "-c", str(cwd_config), "--ephemeral"))["text"] == "explicit"
    monkeypatch.delenv("MINDROOM_CONFIG_PATH")
    assert _run(cli.invoke("run", "hello", "--ephemeral"))["text"] == "cwd"
    cwd_config.unlink()
    assert _run(cli.invoke("run", "hello", "--ephemeral"))["text"] == "home"


def test_resume_keeps_history_config_identity_and_private_sqlite(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI cannot reuse live storage, even with Postgres config and an ambient SQLite override."""
    live = cli.home / "live"
    live.mkdir()
    (live / "matrix_state.yaml").touch()
    outside_db = cli.home / "outside-sqlite"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(live))
    monkeypatch.setenv(SESSION_STORAGE_PATH_ENV, str(outside_db))
    data = _config()
    data.update(session_storage={"backend": "postgres"}, workflow_runs={"backend": "postgres"})
    path = cli.home / "config.yaml"
    includes = cli.home / "agents.yaml"
    includes.write_text(yaml.safe_dump(data.pop("agents")))
    # An .env override also cannot redirect the SQLite path.
    (cli.home / ".env").write_text(f"{SESSION_STORAGE_PATH_ENV}={outside_db}\n")
    path.write_text(yaml.safe_dump(data) + "agents: !include agents.yaml\n")
    model = ScriptedModel(
        [answer("one", usage(10, 5)), answer("two")],
        identity=ModelIdentity(provider="OpenAI", id="scripted"),
    )
    install_model_providers(monkeypatch, {"default": model})

    collision = _run(cli.invoke("run", "hello", "-a", "coder", "-s", str(live)), 2)
    assert collision["error"]["type"] == "storage_collision"
    first = _run(cli.invoke("run", "Remember me", "-a", "coder"))
    directory = cli.directory(first)
    immutable = (directory / "session.json").read_bytes()
    assert directory.stat().st_mode & 0o777 == 0o700
    assert first["model"] == "scripted"
    assert first["usage"]["input_tokens"] == 10
    assert first["cost_usd"] == pytest.approx(0.000015)
    assert first["cost_unknown"] is False
    includes.write_text(includes.read_text() + "# a changed include\n")
    second = _run(cli.invoke("run", "And this", "-r", directory.name, "--timeout", "15", "--max-model-calls", "2"))
    assert second["session_id"] == first["session_id"]
    assert second["turn"] == 2
    assert "Config has changed" in second["warnings"][0]
    assert [m.content for m in model.requests[-1].messages if m.role in {"assistant", "user"}] == [
        "Remember me",
        "one",
        "And this",
    ]
    assert first["events_path"] != second["events_path"]
    assert (directory / "session.json").read_bytes() == immutable
    assert json.loads(immutable)["config_path"] == str(path)
    for name in ("session.json", "run.json", "events-turn-1.ndjson", "events-turn-2.ndjson"):
        assert stat.S_IMODE((directory / name).stat().st_mode) == 0o600
    assert (directory / "store" / "agent_state" / "agents" / "coder" / "sessions" / "coder.db").is_file()
    assert not outside_db.exists()
    assert list(live.iterdir()) == [live / "matrix_state.yaml"]
    assert os.getenv(SESSION_STORAGE_PATH_ENV) == str(outside_db)
    path.unlink()
    rejected = _run(cli.invoke("run", "missing config", "-r", first["session_id"]), 2)
    assert rejected["error"]["type"] == "config_error"
    assert rejected["session_id"] == first["session_id"]
    assert Path(rejected["events_path"]).is_file()
    assert _run(cli.invoke("status", first["session_id"])) == rejected
    assert len(model.requests) == 2


def test_foreground_resume_discards_stale_turn_request(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reusing a session does not keep private input left by a previously crashed launcher."""
    cli.config(_config())
    ScriptedProvider(["first turn", "second turn"]).install(monkeypatch)
    first = _run(cli.invoke("run", "hello", "-a", "coder"))
    stale = cli.directory(first) / "turn_request.json"
    stale.write_text(json.dumps({"prompt": "abandoned request", "schema": {"type": "object"}}))

    second = _run(cli.invoke("run", "continue", "--resume", first["session_id"]))
    assert (second["turn"], second["text"]) == (2, "second turn")
    assert not stale.exists()


def test_resume_follows_retargeted_config_symlink(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """Persist the logical config path so a resumed turn sees the newly deployed release."""
    release_a, release_b = cli.home / "a", cli.home / "b"
    release_a.mkdir()
    release_b.mkdir()
    data = _config()
    (release_a / "config.yaml").write_text(yaml.safe_dump(data))
    data["models"]["release_b"] = priced_model()
    data["agents"]["coder"]["model"] = "release_b"
    (release_b / "config.yaml").write_text(yaml.safe_dump(data))
    current = cli.home / "current"
    current.symlink_to(release_a, target_is_directory=True)
    models = {"default": ScriptedModel([answer("old")]), "release_b": ScriptedModel([answer("new")])}
    install_model_providers(monkeypatch, models)

    first = _run(cli.invoke("run", "hello", "-a", "coder", "--config", "current/config.yaml"))
    assert first["text"] == "old"
    current.unlink()
    current.symlink_to(release_b, target_is_directory=True)
    second = _run(cli.invoke("run", "continue", "--resume", first["session_id"]))
    assert second["text"] == "new"
    assert "Config has changed" in second["warnings"][0]
    launch = json.loads((cli.directory(first) / "session.json").read_bytes())
    assert launch["config_path"] == str(current / "config.yaml")


def test_storage_env_override_and_id_validation(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """All inspectors accept the dedicated storage option and refuse traversal or missing sessions."""
    cli.config(_config())
    model = ScriptedProvider(["hello"])
    model.install(monkeypatch)
    override = cli.home / "override"
    monkeypatch.setenv("MINDROOM_HEADLESS_STORAGE_PATH", str(override))
    state = _run(cli.invoke("run", "hello"))
    assert override.is_dir()
    assert not cli.root.exists()
    assert _run(cli.invoke("status", "../outside"), 2)["error"]["type"] == "invalid_session_id"
    assert _run(cli.invoke("wait", "a" * 32), 2)["error"]["type"] == "session_not_found"
    assert (
        _run(cli.invoke("cancel", state["session_id"], "-s", str(cli.root)), 2)["error"]["type"] == "session_not_found"
    )
    assert _run(cli.invoke("status", state["session_id"])) == state


def test_list_and_lookups_do_not_create_storage(cli: Cli) -> None:
    """Empty listings are successful, and missing or invalid selectors do not create anything."""
    assert _run(cli.invoke("list"))["sessions"] == []
    text = cli.invoke("list", "-f", "text")
    assert (text.exit_code, text.stdout, text.stderr) == (0, "", "No headless sessions found.\n")
    assert "--limit must be" in _run(cli.invoke("list", "-n", "0"), 2)["error"]["message"]
    assert _run(cli.invoke("status", "latest"), 2)["error"] == {
        "type": "session_not_found",
        "message": "No headless sessions found.",
    }
    assert _run(cli.invoke("status", "12345678"), 2)["error"]["type"] == "session_not_found"
    for selector in ("", "a" * 7, "A" * 8, "../outside", "headless:latest", "a" * 33):
        assert _run(cli.invoke("status", selector), 2)["error"]["type"] == "invalid_session_id"
    assert not cli.root.exists()


def test_prefix_and_list_skip_symlinked_sessions(cli: Cli) -> None:
    """Prefix matching requires session settings, and listing also requires a turn snapshot."""
    prefix = "abcdef12"
    directory = cli.root / "sessions" / (prefix + "0" * 24)
    directory.mkdir(parents=True)
    launch = headless_runs.Launch(kind="agent", name="coder", workdir=str(cli.home))
    state = headless_runs.new_run(directory, launch) | {"status": "finished"}
    headless_runs.publish_start(directory, state, launch)
    (directory.parent / (prefix + "1" * 24)).symlink_to(directory, target_is_directory=True)
    (directory.parent / (prefix + "2" * 24)).mkdir()
    (directory.parent / (prefix + "-invalid")).mkdir()
    (directory.parent / (prefix + "-invalid") / "session.json").touch()
    assert _run(cli.invoke("status", f"headless:{prefix}")) == state

    partial = directory.parent / (prefix + "3" * 24)
    partial.mkdir()
    (partial / "session.json").touch()
    error = _run(cli.invoke("status", prefix), 2)["error"]
    assert error["type"] == "ambiguous_session_id"
    assert "2 matches" in error["message"]
    assert _run(cli.invoke("status", "latest")) == state
    assert _run(cli.invoke("list"))["sessions"] == [state]

    other_root = cli.home / "other"
    other_root.mkdir()
    (other_root / "sessions").symlink_to(directory.parent, target_is_directory=True)
    for args in (("list",), ("status", "latest"), ("status", prefix)):
        assert "must not be a symbolic link" in _run(cli.invoke(*args, "-s", str(other_root)), 2)["error"]["message"]


def test_list_and_latest_follow_resumed_turns(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """Selectors use the latest turn, not the session's creation timestamp."""
    cli.config(_config())
    ScriptedProvider(["first", "second", "resumed", "latest"]).install(monkeypatch)
    first = _run(cli.invoke("run", "one", "-a", "coder"))
    second = _run(cli.invoke("run", "two", "-a", "coder"))
    assert _run(cli.invoke("status", "latest")) == second
    resumed = _run(cli.invoke("run", "again", "-r", cli.directory(first).name[:12]))
    assert (resumed["session_id"], resumed["turn"]) == (first["session_id"], 2)
    assert _run(cli.invoke("wait", "latest")) == resumed
    assert _run(cli.invoke("list"))["sessions"] == [resumed, second]
    listed = cli.invoke("list", "-n", "1", "-f", "text", "-s", str(cli.root))
    assert (listed.exit_code, listed.stderr) == (0, "")
    assert listed.stdout == (
        f"{resumed['session_id']} finished turn=2 agent:coder {resumed['model']} {resumed['started_at']}\n"
    )
    latest = _run(cli.invoke("run", "continue latest", "--resume", "latest"))
    assert (latest["session_id"], latest["turn"]) == (first["session_id"], 3)


def test_list_orders_utc_timestamps_and_falls_back_to_mtime(cli: Cli) -> None:
    """Use nanosecond mtimes for missing/invalid timestamps and break ties deterministically."""
    timestamps = [
        (None, 3_000_000_001),
        ("invalid", 3_000_000_000),
        ("1969-12-31T19:00:02-05:00", 4_000_000_000),
        ("1970-01-01T00:00:02", 4_000_000_000),
        ("1970-01-01T00:00:02Z", 3_000_000_000),
        *((None, 1_000_000_000),) * 16,
    ]
    states = []
    for index, (started, mtime) in enumerate(timestamps):
        directory = cli.root / "sessions" / f"{index:032x}"
        directory.mkdir(parents=True)
        (directory / "session.json").touch()
        state = headless_runs.new_run(directory) | {"status": "finished"}
        if started is None:
            del state["started_at"]
        else:
            state["started_at"] = started
        path = directory / "run.json"
        headless_runs.write_json(path, state)
        os.utime(path, ns=(mtime, mtime))
        states.append(state)
    assert _run(cli.invoke("list"))["sessions"] == [states[index] for index in (0, 1, 3, 2, 4, *range(20, 5, -1))]


@pytest.mark.parametrize("target", ["ad_hoc", "agent", "team"])
def test_opt_in_to_local_tools(cli: Cli, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    """The opt-in really runs a local tool, without modifying the authored config."""
    data = _config(tools=["shell"], worker_tools=["shell"])
    data["defaults"] = {"worker_tools": ["shell"]}
    data["teams"] = {"crew": {"display_name": "Crew", "role": "Work", "agents": ["coder"]}}
    work = cli.home / "work"
    work.mkdir()
    path = cli.config(data).rename(work / "review.yaml")
    config_flags = ("-c", str(path))
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "all")
    target_flag = {"agent": ("-a", "coder"), "team": ("-t", "crew"), "ad_hoc": ()}[target]
    if target_flag:
        rejected = _run(cli.invoke("run", "hello", "--ephemeral", *config_flags, *target_flag), 2)
        assert "runs shell in a worker" in rejected["error"]["message"]
    shell_call = ("run_shell_command", {"args": 'printf "%s\\n" "$MINDROOM_CONFIG_PATH" > marker'})
    steps = ["done"] if target == "team" else [[shell_call], "done"]
    ScriptedProvider(steps).install(monkeypatch)
    options = ["-T", "shell,file", "-T", "file"] if not target_flag else [*target_flag, "--local-tools"]
    state = _run(cli.invoke("run", "hello", "--ephemeral", "-C", str(work), *config_flags, *options))
    assert state["target"]["kind"] == target
    if target != "team":
        assert state["tool_calls"] == 1
        assert (work / "marker").read_text() == f"{path}\n"
    assert yaml.safe_load(path.read_text()) == data


def test_local_tools_keeps_strict_headless_preflight(cli: Cli) -> None:
    """Opt-in is only about placement, not silently removing daemon-dependent features."""
    data = _config(tools=["shell"], worker_tools=["shell"])
    agent = data["agents"]["coder"]
    data["knowledge_bases"] = {"docs": {"path": str(cli.home)}}
    data["knowledge_graph"] = {"model": "default"}
    data["mcp_servers"] = {
        "docs": {"transport": "streamable-http", "url": "https://example.com/mcp", "auth": {"type": "oauth"}},
    }
    agent.update(
        knowledge_bases=["docs"],
        memory_backend="file",
        memory_search={"mode": "semantic"},
        knowledge_graph=True,
    )
    agent["tools"].append("mcp_docs")
    cli.config(data)
    state = _run(cli.invoke("run", "hello", "-a", "coder", "--local-tools", "--ephemeral"), 2)
    assert "need" in state["error"]["message"]
    problems = state["error"]["problems"]
    assert len(problems) == 4
    for feature in ("knowledge bases", "semantic memory_search", "knowledge graph", "OAuth-backed"):
        assert any(feature in problem for problem in problems)
    assert not any("shell" in problem for problem in problems)


@pytest.mark.parametrize("source", ["inline", "file", "bad json", "bad schema"])
def test_schema_parsing(cli: Cli, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    """Validate before any model dispatch; parsed output comes from the SDK's real structured-output loop."""
    cli.config(_config())
    model = ScriptedProvider(['```json\n{"count": 2}\n```'])
    model.install(monkeypatch)
    schema = '{"type":"object","required":["count"],"properties":{"count":{"type":"integer"}}}'
    if source == "file":
        path = cli.home / "schema.json"
        path.write_text(schema)
        schema = str(path)
    elif source == "bad json":
        schema = "{bad"
    elif source == "bad schema":
        schema = '{"type":"not-real"}'
    result = cli.invoke("run", "hello", "--schema", schema)
    if source.startswith("bad"):
        assert _run(result, 2)["ok"] is False
        assert not model.requests
        assert not cli.root.exists()
    else:
        assert _run(result)["parsed"] == {"count": 2}


def test_deeply_nested_schema_is_rejected(cli: Cli) -> None:
    """Excessive JSON nesting is a schema error rather than a traceback."""
    depth = sys.getrecursionlimit() + 10
    schema = '{"not":' * depth + "{}" + "}" * depth
    run = _run(cli.invoke("run", "hello", "--schema", schema), 2)
    assert run["error"] == {"type": "schema_error", "message": "--schema is too deeply nested."}


def test_streamed_events_and_terminal_limit(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stdout and the persisted event stream agree, including tool events on a limit stop."""
    cli.config(_config(tools=["file"]))
    model = ScriptedModel(
        [calls(tool_call("write_file", "call1", path="note.txt", content="note"), content="Working.")],
    )
    install_model_providers(monkeypatch, {"default": model})
    result = cli.invoke("run", "hello", "-a", "coder", "-f", "ndjson", "--max-model-calls", "1")
    assert result.exit_code == 1, result.output
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert [record["type"] for record in records] == [
        "run_started",
        "text_delta",
        "tool_started",
        "tool_completed",
        "result",
    ]
    assert records[1] == {"type": "text_delta", "text": "Working.", "separate": False, "member": None}
    assert records[2]["tool_call_id"] == records[3]["tool_call_id"] == "call1"
    assert records[2]["arguments"] == {"path": "note.txt", "content": "note"}
    run = records[-1]
    assert run["ok"] is False
    assert run["stop_reason"] == "max_model_calls"
    assert [json.loads(line) for line in Path(run["events_path"]).read_text().splitlines()] == records
    assert _run(cli.invoke("status", run["session_id"]))["ok"] is False
    assert _run(cli.invoke("wait", run["session_id"]), 1)["stop_reason"] == "max_model_calls"


def test_stdout_purity_and_text_inspection(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both Python writes and fd-level output stay out of Click-captured JSON stdout."""
    cli.config(_config())
    original = sys.stdout

    async def noisy() -> None:
        print("unstructured stdout")
        os.write(1, b"unstructured fd output\n")
        logging.getLogger(__name__).info("debug provider logging")

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(noisy), *answer("hello")]])})
    result = CliRunner(capture="fd").invoke(app, ["headless", "run", "prompt", "--log-level", "INFO"])
    run = _run(result)
    assert "unstructured stdout" in result.stderr
    assert "unstructured fd output" in result.stderr
    assert "debug provider logging" in result.stderr
    assert sys.stdout is original
    text = cli.invoke("status", run["session_id"], "-f", "text")
    assert text.exit_code == 0
    assert text.stdout == "hello\n"
    assert text.stderr == f"session_id: {run['session_id']}\n"


def test_blocking_timeout(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn timeout is distinct from a wait timeout and keeps settled text."""
    cli.config(_config())

    async def stalled() -> None:
        await asyncio.Future()

    model = ScriptedModel([[answer("partial", chunk=99)[0], Await(stalled)]])
    install_model_providers(monkeypatch, {"default": model})
    state = _run(cli.invoke("run", "hello", "--timeout", "0.8"), 130)
    assert state["status"] == "finished"
    assert state["stop_reason"] == "timeout"
    assert state["text"] == "partial"
    assert _run(cli.invoke("wait", state["session_id"]), 130) == state


def test_turn_drains_live_provider_before_publication_and_unlock(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parked provider must close while its CLI turn still owns the session."""
    cli.config(_config())
    sessions = SessionRegistry[LiveProcess]("test", "Test Provider")
    observed: list[tuple[bool, str]] = []

    async def park() -> None:
        (directory,) = (cli.root / "sessions").iterdir()

        class Process(LiveProcess):
            async def close(self) -> None:
                run = json.loads((directory / "run.json").read_bytes())
                observed.append((file_lock_is_held(directory / "lock"), run["status"]))

        async def launch() -> Process:
            return Process()

        process = await sessions.open("test", launch, storage_root=directory / "store")
        assert process is not None
        sessions.rest(("conversation", "reply", ("held_call",)), process)

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(park), *answer("done")]])})
    state = _run(cli.invoke("run", "hello"))
    assert observed == [(True, "running")]
    assert not file_lock_is_held(cli.directory(state) / "lock")
