"""Plugin commands use the same parsing, ownership, and recovery paths as built-ins."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.commands.parsing import CommandType, builtin_command_specs, command_parser, get_command_help
from mindroom.commands.registry import BUILTIN_COMMAND_REGISTRY, CommandRegistry, iter_module_commands
from mindroom.config.commit import ConfigCommit
from mindroom.config.main import ConfigRuntimeValidationError
from mindroom.config.plugin import PluginEntryConfig
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_scope
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.matrix.journal_ingress import _inbound_event
from mindroom.plugin_api import CommandContext, command
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import config_plugins, prepare_plugins, publish_plugins
from mindroom.turn_record import TurnRecord
from tests.conftest import make_visible_message, runtime_paths_for
from tests.test_turns_focused import (
    _SENDER,
    _THREAD_ROOT,
    _build_harness,
    _room_with_members,
    _serve_conversation,
    _serve_degraded_history,
    _text_event,
)
from tests.test_turns_focused import config as config  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.delivery_gateway import SendTextRequest


def _write_command_plugin(root: Path, name: str, source: str, *, hooks: bool = False) -> Path:
    root.mkdir(exist_ok=True, parents=True)
    module = "hooks.py" if hooks else "tools.py"
    (root / "mindroom.plugin.json").write_text(
        json.dumps({"name": name, "mindroom_plugin_api": "1.57", "hooks_module" if hooks else "tools_module": module}),
    )
    path = root / module
    path.write_text("from mindroom.plugin_api import CommandContext, command\n" + source)
    return path


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"name": "0bad"}, "names and aliases"),
        ({"name": "x" * 65}, "names and aliases"),
        ({"aliases": ("bad.name",)}, "names and aliases"),
        ({"aliases": ("now", "NOW")}, "duplicate"),
        ({"aliases": ("EXAMPLE",)}, "duplicate"),
        ({"description": " "}, "description"),
        ({"description": "🌐" * 301}, "description"),
        ({"syntax": "!example"}, "syntax"),
        ({"syntax": "/" + "🌐" * 160}, "syntax"),
    ],
)
def test_command_declarations_validate_metadata(overrides: dict[str, object], match: str) -> None:
    """Invalid plugin declarations fail at decoration rather than entering the catalog."""
    with pytest.raises(ValueError, match=match):
        command(**({"name": "example", "description": "Demo"} | overrides))


def test_command_accepts_wire_metadata_at_exact_limits() -> None:
    """Count Unicode code points, not UTF-8 bytes or UTF-16 code units."""
    aliases = tuple(f"alias{i}" for i in range(16))
    syntax = "/" + "🌐" * 159
    description = "🌐" * 300

    @command("demo", aliases=aliases, syntax=syntax, description=description)
    async def demo(ctx: CommandContext) -> str:
        return ctx.args_text

    module = ModuleType("tools")
    module.demo = demo
    entry = CommandRegistry(iter_module_commands(module)).catalog_entries()[-1]
    assert entry == {
        "name": "demo",
        "syntax": syntax,
        "description": description,
        "builtin": False,
        "aliases": list(aliases),
    }


def test_command_rejects_more_than_sixteen_aliases() -> None:
    """A single overlong alias list would make Chat discard the entire catalog."""
    with pytest.raises(PluginValidationError, match="at most 16 aliases"):
        command("demo", description="Demo", aliases=tuple(f"alias{i}" for i in range(17)))


def test_command_rejects_non_async_or_uninvokable_handlers() -> None:
    """A handler must be callable with one positional context and be async."""
    decorate = command("example", description="Demo")
    with pytest.raises(TypeError, match="must be async"):
        decorate(lambda ctx: ctx.raw_text)

    async def no_context() -> None:
        return None

    with pytest.raises(TypeError, match="single positional CommandContext"):
        decorate(no_context)


def test_registry_drives_alias_parsing_help_and_catalog() -> None:
    """One immutable registry drives both spellings and docs without changing unknown-command semantics."""

    @command("Say-Hello", description="Say hello", aliases=("Greet",))
    async def greet(ctx: CommandContext) -> str:
        return ctx.args_text

    tools, hooks = ModuleType("tools"), ModuleType("hooks")
    tools.first = tools.second = hooks.imported = greet
    [discovered] = iter_module_commands(tools)
    assert discovered.handler is greet
    plugins = iter_module_commands(tools, hooks, plugin_name="greeter")
    assert len(plugins) == 1
    registry = CommandRegistry(plugins)
    assert registry.match_plugin_command("GREET") is registry.match_plugin_command("say-hello") is plugins[0]
    assert registry.match_plugin_command("say_hello") is None  # Normalized collisions do not create aliases.

    parse = registry.canonical_plugin_name
    for raw in ("/GREET world\n  again", "!SaY-HeLLo world\n  again"):
        parsed = command_parser.parse(f"@Research Expert {raw}", ("Research Expert",), resolve_plugin_name=parse)
        assert parsed is not None
        assert (parsed.type, parsed.args, parsed.raw_text) == (
            CommandType.PLUGIN,
            {"name": "say-hello", "args_text": "world\n  again"},
            raw,
        )
    assert command_parser.parse("/unknown", resolve_plugin_name=parse) is None
    assert command_parser.parse("!unknown", resolve_plugin_name=parse).type is CommandType.UNKNOWN
    assert command_parser.parse("/goal hello", resolve_plugin_name=parse) is None
    assert command_parser.parse("/help", resolve_plugin_name=lambda _: "say-hello").type is CommandType.HELP
    assert "**Plugin commands**\n- `/say-hello` - Say hello" in registry.format_help()
    assert registry.format_help("/GREET") == "`/say-hello` - Say hello\n\nAliases: `/greet`"
    assert registry.format_help("goal") == get_command_help("goal")

    builtins = BUILTIN_COMMAND_REGISTRY.catalog_entries()
    assert registry.catalog_entries()[:-1] == builtins
    assert builtins[-1]["name"] == "goal"
    for spec in builtin_command_specs():
        for alias in spec.aliases:
            suffix = " id" if spec.type in {CommandType.CANCEL_JOB, CommandType.CANCEL_SCHEDULE} else ""
            assert command_parser.parse(f"/{alias}{suffix}").type is spec.type
    entry = registry.catalog_entries()[-1]
    assert entry == {
        "name": "say-hello",
        "syntax": "/say-hello",
        "description": "Say hello",
        "builtin": False,
        "aliases": ["greet"],
    }
    revision = registry.catalog_revision()
    assert revision != BUILTIN_COMMAND_REGISTRY.catalog_revision()
    assert revision == CommandRegistry(plugins).catalog_revision()
    entry["name"] = "changed"
    assert registry.catalog_revision() == revision
    with pytest.raises(FrozenInstanceError):
        plugins[0].metadata.name = "changed"


@pytest.mark.parametrize(("alias", "other"), [("go-al", "built-in /goal"), ("PING_", "plugin 'first' /ping")])
def test_collision_during_staging_preserves_published_commands(
    config: Config,
    tmp_path: Path,
    alias: str,
    other: str,
) -> None:
    """A collision, even with a turn modifier, leaves the previous generation and its revision live."""
    template = "@command({name!r}, description='Demo', aliases={aliases!r})\nasync def demo(ctx): return {name!r}\n"
    _write_command_plugin(tmp_path / "first", "first", template.format(name="ping", aliases=()))
    second = _write_command_plugin(tmp_path / "second", "second", template.format(name="pong", aliases=()), hooks=True)
    config.plugins = [PluginEntryConfig(path=str(tmp_path / "first")), PluginEntryConfig(path=str(second.parent))]
    paths = runtime_paths_for(config)
    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    previous = config_plugins(config, paths)
    assert previous.commands is generation.command_registry
    assert previous.commands.match_plugin_command("pong") is not None

    second.write_text("from mindroom.plugin_api import command\n" + template.format(name="pong", aliases=(alias,)))
    with pytest.raises(PluginValidationError) as error:
        prepare_plugins(config, paths)
    assert "plugin 'second' /pong" in str(error.value)
    assert other in str(error.value)
    assert config_plugins(config, paths) is previous


@pytest.mark.parametrize(
    ("name", "aliases", "topic"),
    [
        ("schedule", (), "schedule"),
        ("demo", ("Sche-dule",), "schedule"),
        ("cancel", (), "cancel"),
        ("demo", ("encryption",), "encryption"),
    ],
)
def test_plugins_cannot_use_builtin_help_topics(name: str, aliases: tuple[str, ...], topic: str) -> None:
    """Help-only topics reserve the spelling and its collision key, as commands do."""

    @command(name, description="Demo", aliases=aliases)
    async def demo(ctx: CommandContext) -> str:
        return ctx.args_text

    module = ModuleType("tools")
    module.demo = demo
    with pytest.raises(PluginValidationError, match=rf"collides with built-in help topic /{topic}"):
        CommandRegistry(iter_module_commands(module))
    assert BUILTIN_COMMAND_REGISTRY.format_help(f"/{topic.upper()}") == get_command_help(topic)


@pytest.mark.parametrize("structured", [False, True], ids=["raw-source", "structured"])
@pytest.mark.parametrize(
    ("aliases", "error"),
    [
        pytest.param(("PI-NG",), "collides with plugin 'first' /ping", id="command-collision"),
        pytest.param(tuple(f"alias{i}" for i in range(17)), "at most 16 aliases", id="invalid-command-metadata"),
    ],
)
def test_config_save_refuses_invalid_plugin_commands(
    config: Config,
    tmp_path: Path,
    structured: bool,
    aliases: tuple[str, ...],
    error: str,
) -> None:
    """Both config commit builders validate commands from reused and newly discovered plugins together."""
    template = "@command({name!r}, description='Demo', aliases={aliases!r})\nasync def demo(ctx): return 'ok'\n"
    first, second = tmp_path / "first", tmp_path / "second"
    _write_command_plugin(first, "first", template.format(name="ping", aliases=()))
    _write_command_plugin(second, "second", template.format(name="pong", aliases=aliases), hooks=True)
    paths = runtime_paths_for(config)
    config.plugins = [PluginEntryConfig(path=str(first))]
    publish_plugins(prepare_plugins(config, paths))
    payload = {"plugins": [str(first), str(second)]}

    build_commit = (
        partial(ConfigCommit.from_payload, payload, paths)
        if structured
        else partial(ConfigCommit.from_source, json.dumps(payload), paths)
    )
    with pytest.raises(ConfigRuntimeValidationError, match=error):
        build_commit()


@pytest.mark.asyncio
@pytest.mark.parametrize("history_degraded", [False, True], ids=["history", "journal-fallback"])
async def test_replay_keeps_older_prompt_when_claimed_command_is_removed(
    config: Config,
    tmp_path: Path,
    history_degraded: bool,
) -> None:
    """A newer command awaiting delivery must not supersede the older queued prompt after a restart."""
    root = tmp_path / "counter"
    _write_command_plugin(
        root,
        "counter",
        """
@command("record", description="Make a record", aliases=("log-it",), side_effects=True)
async def record(ctx: CommandContext) -> str:
    path = ctx.plugin_context.state_root / "calls"
    with path.open("a") as calls:
        calls.write(ctx.sender_id + "\\n")
    return f"{ctx.command_name} {ctx.args_text}: {ctx.plugin_context.settings['word']}"
""",
    )
    config.plugins = [PluginEntryConfig(path=str(root), settings={"word": "saved"})]
    paths = runtime_paths_for(config)
    publish_plugins(prepare_plugins(config, paths))
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    harness.runtime.orchestrator.journal_store = harness.journal_store
    older = _text_event("Please answer this", thread_id=_THREAD_ROOT)
    event = _text_event(
        "/LOG-IT this",
        event_id="$plugin-record:localhost",
        thread_id=_THREAD_ROOT,
        origin_server_ts=2_000_000,
    )
    for source in (older, event):
        await harness.journal_principal.admit(
            _inbound_event(room.room_id, source, EventKind.MESSAGE, EventClass.ACTIONABLE),
        )

    async def fail_send(_request: SendTextRequest) -> None:
        return None

    with (
        patch.object(harness.gateway, "send_text", new=fail_send),
        pytest.raises(RuntimeError, match="did not return a Matrix event ID"),
    ):
        await harness.deliver(room, event)
    pending = await harness.turn_store.get_turn_record(event.event_id)
    assert pending is not None
    assert pending.command_execution_started
    assert not pending.completed
    assert pending.command_result_text == "record this: saved"

    await harness.journal_store.close()
    config.plugins = []
    publish_plugins(prepare_plugins(config, paths))
    restarted = _build_harness(config, tmp_path)
    restarted.runtime.orchestrator.journal_store = restarted.journal_store
    assert await restarted.journal_principal.is_pending(older.event_id)
    assert await restarted.journal_principal.is_pending(event.event_id)
    assert await restarted.journal_store.room_event_owner(room.room_id, event.event_id, "command") is not None
    if history_degraded:
        _serve_degraded_history(restarted)
    else:
        _serve_conversation(
            restarted,
            [
                make_visible_message(
                    sender=event.sender,
                    body=event.body,
                    event_id=event.event_id,
                    timestamp=event.server_timestamp,
                    content=event.source["content"],
                ),
            ],
        )

    with turn_dispatch_recovery_scope(active=True):
        await restarted.deliver(room, older)
        await restarted.deliver(room, event)
    assert len(restarted.gate_batches) == 1
    assert len(restarted.runner.requests) == 1
    assert restarted.ignored_dispatch_sources == []
    assert [sent.response_text for sent in restarted.gateway.sent] == ["record this: saved"]
    assert (paths.storage_root / "plugins" / "counter" / "calls").read_text().splitlines() == [_SENDER]
    assert await restarted.turn_store.handled_among(room.room_id, [older.event_id, event.event_id]) == {
        older.event_id,
        event.event_id,
    }


@pytest.mark.asyncio
async def test_admin_entity_and_error_policies_and_silent_completion(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commands run with the expected identity and never expose exceptions or leave silent turns pending."""
    root = tmp_path / "policies"
    _write_command_plugin(
        root,
        "policies",
        """
import asyncio

@command("admin-act", description="Privileged command", admin_only=True)
async def admin_act(ctx: CommandContext) -> str:
    return f"{ctx.is_admin}:{ctx.agent_name}:{ctx.room_id}:{ctx.thread_id}:{ctx.event_id}:{ctx.raw_text}"

@command("quiet", description="Respond silently", allow_entity_for_human=True, side_effects=True)
async def quiet(ctx: CommandContext) -> None:
    (ctx.plugin_context.state_root / "requester").write_text(ctx.requester_id)

@command("fails", description="Raises an error")
async def fails(ctx: CommandContext) -> str:
    raise ValueError("secret details")

@command("slow", description="Waits forever")
async def slow(ctx: CommandContext) -> None:
    await asyncio.Event().wait()
""",
    )
    config.plugins = [PluginEntryConfig(path=str(root))]
    paths = runtime_paths_for(config)
    publish_plugins(prepare_plugins(config, paths))
    plugins = config_plugins(config, paths)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")

    await harness.deliver(room, _text_event("/help ADMIN-ACT", event_id="$help:localhost"))
    assert "Platform administrators only" in harness.gateway.sent[-1].response_text
    await harness.deliver(room, _text_event("/admin-act", event_id="$refused:localhost"))
    assert harness.gateway.sent[-1].response_text == "❌ Admin only."

    config.administrators = [_SENDER]
    await harness.deliver(room, _text_event("!admin-act", event_id="$allowed:localhost", thread_id="$root:localhost"))
    assert harness.gateway.sent[-1].response_text == (
        f"True:general:{room.room_id}:$root:localhost:$allowed:localhost:!admin-act"
    )

    async def execute_for_human(body: str, event_id: str) -> None:
        event = _text_event(body, event_id=event_id, sender=room.own_user_id)
        parsed = command_parser.parse(event.body, resolve_plugin_name=plugins.commands.canonical_plugin_name)
        assert parsed is not None
        target = harness.ingress.deps.resolver.build_message_target(
            room_id=room.room_id,
            thread_id=None,
            reply_to_event_id=event.event_id,
            event_source=event.source,
        )
        await harness.dispatcher.deps.command_executor.execute(
            room,
            event,
            _SENDER,
            parsed,
            target=target,
            handled_turn=TurnRecord.create([event_id]),
            acts_for_requester=True,
            plugins=plugins,
        )

    await execute_for_human("/admin-act", "$agent-refused:localhost")
    assert "Agents cannot run this command" in harness.gateway.sent[-1].response_text
    response_count = len(harness.gateway.sent)
    await execute_for_human("/quiet", "$agent-quiet:localhost")
    assert len(harness.gateway.sent) == response_count
    assert (paths.storage_root / "plugins" / "policies" / "requester").read_text() == _SENDER
    record = await harness.turn_store.get_turn_record("$agent-quiet:localhost")
    assert record is not None
    assert record.completed
    assert record.response_event_id is None

    monkeypatch.setattr("mindroom.commands.handler._PLUGIN_COMMAND_TIMEOUT_SECONDS", 0.01)
    for label in ("fails", "slow"):
        await harness.deliver(room, _text_event(f"/{label}", event_id=f"${label}:localhost"))
        assert harness.gateway.sent[-1].response_text == "❌ The plugin command failed."
