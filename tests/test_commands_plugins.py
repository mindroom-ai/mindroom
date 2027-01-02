"""Plugin commands use the same parsing, ownership, and recovery paths as built-ins."""

from __future__ import annotations

import json
import sys
from dataclasses import FrozenInstanceError
from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
from nio import RoomSendResponse

from mindroom import constants
from mindroom import matrix_content_keys as content_keys
from mindroom.command_registry import BUILTIN_COMMAND_REGISTRY, CommandRegistry, iter_module_commands
from mindroom.commands.parsing import CommandType, builtin_command_specs, command_parser, get_command_help
from mindroom.config.commit import ConfigCommit
from mindroom.config.main import ConfigRuntimeValidationError
from mindroom.config.plugin import PluginEntryConfig
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.matrix.journal_ingress import _inbound_event
from mindroom.matrix.thread_membership import ThreadMembershipLookupError
from mindroom.matrix.users import AgentMatrixUser
from mindroom.plugin_api import CommandContext, command
from mindroom.reply_lifecycle import WriteStage
from mindroom.router.judgment import ResponderSelection
from mindroom.thread_utils import has_multiple_non_agent_users_in_thread
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import ConfigPlugins, config_plugins, prepare_plugins, publish_plugins
from mindroom.turn_record import TurnRecord
from mindroom.turn_restrictions import SLACK_WRITE_CAPABILITY
from tests.bot_helpers import make_test_agent_bot
from tests.journal_helpers import admit_dispatch_event
from tests.runtime_fixture_helpers import make_matrix_client_mock, runtime_paths_for
from tests.support.plugins import publish_test_plugins
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import make_visible_message
from tests.test_turns_focused import (
    _SENDER,
    _THREAD_ROOT,
    _build_harness,
    _entity_user_id,
    _joined_room,
    _obligation_runner,
    _room_with_members,
    _serve_conversation,
    _serve_degraded_history,
    _text_event,
)
from tests.test_turns_focused import config as config  # noqa: PLC0414
from tests.test_turns_focused import contact_voice as contact_voice  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    import nio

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


def test_stop_is_available_to_plugins() -> None:
    """Neither spelling is reserved for goal control."""

    @command("stop", description="Stop playback")
    async def stop(ctx: CommandContext) -> str:
        return ctx.args_text

    module = ModuleType("tools")
    module.stop = stop
    registry = CommandRegistry(iter_module_commands(module))
    for text in ("/stop", "!stop"):
        parsed = command_parser.parse(text, resolve_plugin_name=registry.canonical_plugin_name)
        assert parsed
        assert parsed.type is CommandType.PLUGIN
        assert parsed.args["name"] == "stop"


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
    entries = registry.catalog_entries()
    entry = entries[-1]
    assert entry == {
        "name": "say-hello",
        "syntax": "/say-hello",
        "description": "Say hello",
        "builtin": False,
        "aliases": ["greet"],
    }
    assert tuple(entry) == ("name", "syntax", "description", "builtin", "aliases")
    revision = registry.catalog_revision(entries)
    assert revision != registry.catalog_revision(builtins)
    assert revision == registry.catalog_revision(CommandRegistry(plugins).catalog_entries())
    entry["name"] = "changed"
    assert registry.catalog_revision(registry.catalog_entries()) == revision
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
    commands = previous.commands
    assert commands.catalog_entries() == ConfigPlugins.of(generation, config, paths).commands.catalog_entries()
    assert commands.match_plugin_command("pong") is not None

    second.write_text("from mindroom.plugin_api import command\n" + template.format(name="pong", aliases=(alias,)))
    with pytest.raises(PluginValidationError) as error:
        prepare_plugins(config, paths)
    assert "plugin 'second' /pong" in str(error.value)
    assert other in str(error.value)
    assert config_plugins(config, paths) is previous
    assert previous.commands is commands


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


@pytest.mark.parametrize("nested", [False, True], ids=["standalone", "inside-another-plugin"])
def test_packaged_plugin_validates_and_loads_one_imported_command(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nested: bool,
) -> None:
    """A decorator imported from the package's hooks is the same declaration in both entry modules."""
    bundle_name = "nested_command_bundle" if nested else "command_bundle"
    package_name = f"{bundle_name}.demo_commands"
    package = tmp_path / bundle_name / "demo_commands"
    _write_command_plugin(
        package,
        "demo",
        "@command('ping', description='Ping')\nasync def ping(ctx): return 'pong'\n",
        hooks=True,
    )
    (package / "__init__.py").touch()
    if nested:
        _write_command_plugin(package.parent, "bundle", "")
        (package.parent / "__init__.py").write_text("raise RuntimeError('Do not import the containing plugin')\n")
    else:
        (package.parent / "__init__.py").touch()
    hooks_module = ".hooks" if nested else f"{package_name}.hooks"
    (package / "tools.py").write_text(f"from {hooks_module} import ping\n")
    manifest = package / "mindroom.plugin.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "tools_module": "tools.py"}))
    monkeypatch.syspath_prepend(str(tmp_path))
    paths = runtime_paths_for(config)
    payload = {"plugins": [f"python:{package_name}"]}

    commit = ConfigCommit.from_payload(payload, paths)
    assert bundle_name not in sys.modules
    generation = prepare_plugins(commit.config, paths)
    assert generation.skipped == ()
    assert ConfigPlugins.of(generation, commit.config, paths).commands.match_plugin_command("ping") is not None

    # Re-exporting is not a collision, but an independent declaration under the same spelling still is.
    (package / "tools.py").write_text(
        "from mindroom.plugin_api import command\n"
        "@command('ping', description='Another ping')\nasync def another(ctx): return 'other'\n",
    )
    with pytest.raises(ConfigRuntimeValidationError, match="collides with plugin 'demo' /ping"):
        ConfigCommit.from_payload(payload, paths)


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

    first_dispatcher = _obligation_runner(harness, matrix_user_id=room.own_user_id, entity_name="general", room=room)
    first_dispatcher.release_turn_replay()
    pending_command = await harness.journal_principal.load_event(event.event_id)
    assert pending_command is not None

    async def fail_send(_request: SendTextRequest) -> None:
        return None

    with (
        patch.object(harness.gateway, "send_text", new=fail_send),
        pytest.raises(RuntimeError, match="did not return a Matrix event ID"),
    ):
        await first_dispatcher._run_event(pending_command)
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

    dispatcher = _obligation_runner(restarted, matrix_user_id=room.own_user_id, entity_name="general", room=room)
    dispatcher.release_turn_replay()
    pending_older = await restarted.journal_principal.load_event(older.event_id)
    assert pending_older is not None
    await dispatcher._run_event(pending_older)
    await restarted.gate.drain_all()
    await restarted.runner.settle_inbox_responses()
    assert await restarted.journal_principal.is_pending(event.event_id)
    assert [request.prompt for request in restarted.runner.requests] == [older.body]

    await dispatcher.drain_once()

    [batch] = restarted.gate_batches
    assert batch.handled_turn.source_event_ids == (older.event_id,)
    assert restarted.ignored_dispatch_sources == []
    assert [sent.response_text for sent in restarted.gateway.sent] == ["record this: saved"]
    assert (paths.storage_root / "plugins" / "counter" / "calls").read_text().splitlines() == [_SENDER]
    assert await restarted.turn_store.handled_among(room.room_id, [older.event_id, event.event_id]) == {
        older.event_id,
        event.event_id,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("park_before_release", [False, True], ids=["already-released", "parked-before-release"])
async def test_unclaimed_slash_is_conversation(config: Config, tmp_path: Path, *, park_before_release: bool) -> None:
    """An unknown plugin spelling is not a recovered command without its room/event claim."""
    harness = _build_harness(config, tmp_path)
    harness.runtime.orchestrator.journal_store = harness.journal_store
    room = _room_with_members(config, "general")
    event = _text_event("/log-it this", thread_id=_THREAD_ROOT)
    dispatcher = _obligation_runner(harness, matrix_user_id=room.own_user_id, entity_name="general", room=room)
    if not park_before_release:
        dispatcher.release_turn_replay()
    await admit_dispatch_event(dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
    assert not await harness.policy.has_command_claim(room.room_id, event.event_id)
    if park_before_release:
        queued = await harness.journal_principal.load_event(event.event_id)
        assert queued is not None
        assert not await dispatcher._run_event(queued)
        assert await harness.journal_principal.is_pending(event.event_id)
        assert not harness.gate_batches
    await dispatcher.drain_once()
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()

    assert [request.prompt for request in harness.runner.requests] == [event.body]
    assert not harness.gateway.sent
    assert not await harness.policy.has_command_claim(room.room_id, event.event_id)
    assert await harness.turn_store.is_handled(room.room_id, event.event_id)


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

from mindroom.tool_system.plugins import PluginInactiveError

@command("admin-act", description="Privileged command", admin_only=True)
async def admin_act(ctx: CommandContext) -> str:
    return f"{ctx.is_admin}:{ctx.agent_name}:{ctx.room_id}:{ctx.thread_id}:{ctx.event_id}:{ctx.raw_text}"

@command("quiet", description="Respond silently", allow_entity_for_human=True, side_effects=True)
async def quiet(ctx: CommandContext) -> None:
    (ctx.plugin_context.state_root / "requester").write_text(ctx.requester_id)

@command("fails", description="Raises an error")
async def fails(ctx: CommandContext) -> str:
    raise ValueError("secret details")

@command("inactive", description="Loses access to its plugin context")
async def inactive(ctx: CommandContext) -> str:
    raise PluginInactiveError("policies")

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

    await harness.deliver(room, _text_event("/inactive", event_id="$inactive:localhost"))
    assert harness.gateway.sent[-1].response_text == "❌ This plugin command is no longer available."


def _install_privileged_command(config: Config, root: Path, admin: str, *, side_effects: bool = False) -> Path:
    _write_command_plugin(
        root,
        "privileged",
        f"""
@command("admin-act", description="Privileged", admin_only=True, allow_entity_for_human=True, side_effects={side_effects})
async def admin_act(ctx: CommandContext) -> str:
    (ctx.plugin_context.state_root / "called").touch()
    return "ran"
""",
    )
    config.administrators = [admin]
    config.plugins = [PluginEntryConfig(path=str(root))]
    paths = runtime_paths_for(config)
    publish_plugins(prepare_plugins(config, paths))
    return paths.storage_root / "plugins" / "privileged" / "called"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("local_owner", "side_effects", "target_ready"),
    [
        pytest.param(False, False, True, id="contact-command"),
        pytest.param(True, False, True, id="owner-command"),
        pytest.param(True, True, True, id="owner-side-effects"),
        pytest.param(True, False, False, id="target-not-ready"),
    ],
)
async def test_guarded_contact_commands_never_reach_the_outbox(
    contact_voice: tuple[Config, nio.MatrixRoom, nio.RoomMessageAudio],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    local_owner: bool,
    side_effects: bool,
    target_ready: bool,
) -> None:
    """Even an owner's command result or an unresolved-target notice must not be retried outside the guard."""
    config, room, contact_message = contact_voice
    owner = "@owner:localhost"
    called = _install_privileged_command(config, tmp_path / "privileged", owner, side_effects=side_effects)
    user_id = _entity_user_id(config, "mind_owner")
    agent = AgentMatrixUser(agent_name="mind_owner", user_id=user_id, display_name="Mind", password=None)
    bot = make_test_agent_bot(agent, config, rooms=[room.room_id])
    room.own_user_id = user_id
    room.add_member(owner, None, None)
    client = make_matrix_client_mock(user_id=user_id)
    client.rooms = {room.room_id: room}
    client.room_send.return_value = RoomSendResponse("$command-result:localhost", room.room_id)
    bot.client = client
    event = _text_event(
        "/admin-act" if target_ready else "!help",
        sender=owner if local_owner else contact_message.sender,
    )
    event.source["room_id"] = room.room_id
    event.source["content"]["m.mentions"] = {"user_ids": [user_id]}

    if not target_ready:
        monkeypatch.setattr(
            bot._conversation_resolver,
            "coalescing_thread_id",
            AsyncMock(side_effect=ThreadMembershipLookupError),
        )

    await admit_dispatch_event(bot._journal_dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
    await bot._journal_dispatcher.drain_once()
    await drain_coalescing(bot)

    principal = bot.journal_principal()
    final = await principal.load_matrix_delivery(delivery_id=event.event_id, stage=WriteStage.FINAL)
    sends_before_recovery = client.room_send.await_count
    recovery_complete = await bot._recover_unacknowledged_matrix_deliveries()

    assert final is None
    assert recovery_complete
    assert await principal.load_matrix_delivery(delivery_id=event.event_id, stage=WriteStage.FINAL) is None
    assert sends_before_recovery == 0
    client.room_send.assert_not_awaited()
    assert not called.exists()
    assert not await principal.is_pending(event.event_id)
    if target_ready:
        record = await bot._turn_store.get_turn_record(event.event_id)
        assert record is not None
        assert record.completed
        assert not record.command_execution_started
        assert record.response_event_id is None


@pytest.mark.asyncio
async def test_delegated_plugin_command_requires_an_unrestricted_turn(config: Config, tmp_path: Path) -> None:
    """A trusted delegation from a managed reply is insufficient when its turn carried a denial."""
    called = _install_privileged_command(config, tmp_path / "privileged", _SENDER)
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research", requester=_SENDER)
    sender = _entity_user_id(config, "research")
    delegated = {
        "m.mentions": {"user_ids": [room.own_user_id]},
        constants.ACTING_REQUESTER_KEY: _SENDER,
    }
    event = _text_event("/admin-act", sender=sender)
    event.source["content"].update(delegated)
    event.source["content"][constants.TURN_RESTRICTIONS_KEY] = {"denied": [SLACK_WRITE_CAPABILITY]}
    await harness.deliver(room, event)
    assert not called.exists()
    assert [response.response_text for response in harness.gateway.sent] == [
        "❌ Plugin commands are not available on restricted turns.",
    ]

    allowed = _text_event("/admin-act", sender=sender, event_id="$unrestricted:localhost")
    allowed.source["content"].update(delegated)
    await harness.deliver(room, allowed)
    assert called.exists()
    assert harness.gateway.sent[-1].response_text == "ran"


@pytest.mark.parametrize("claimed", [False, True], ids=["conversation", "command-claim"])
def test_plugin_install_does_not_reclassify_thread_history(config: Config, tmp_path: Path, *, claimed: bool) -> None:
    """An installed command spelling is not evidence that a historical message was a command."""
    status = make_visible_message(sender="@bob:localhost", body="/status", event_id="$status:localhost")
    root = tmp_path / "demo"
    _write_command_plugin(root, "demo", "@command('status', description='Check status')\nasync def status(ctx): pass\n")
    config.plugins = [PluginEntryConfig(path=str(root))]
    paths = runtime_paths_for(config)
    plugins = publish_test_plugins(config, paths)
    assert plugins.commands.match_plugin_command("status") is not None

    assert has_multiple_non_agent_users_in_thread(
        [status],
        config,
        paths,
        current_sender_id="@alice:localhost",
        command_event_ids=frozenset({status.event_id}) if claimed else frozenset(),
    ) is (not claimed)


@pytest.mark.asyncio
@pytest.mark.parametrize("steward", [False, True], ids=["agent-continuation", "steward-relay"])
async def test_removed_plugin_command_does_not_add_a_thread_participant(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    steward: bool,
) -> None:
    """Both routing paths use journal claims even when a silent command has no reply in Matrix history."""
    root = tmp_path / "demo"
    _write_command_plugin(root, "demo", "@command('status-check', description='Check')\nasync def check(ctx): pass\n")
    config.plugins = [PluginEntryConfig(path=str(root))]
    paths = runtime_paths_for(config)
    publish_plugins(prepare_plugins(config, paths))
    room = _room_with_members(config, "general")
    bob = "@bob:localhost"
    room.add_member(bob, None, None)
    command_event = _text_event("/status-check", event_id="$check:localhost", thread_id=_THREAD_ROOT, sender=bob)
    first = _build_harness(config, tmp_path)
    first.runtime.orchestrator.journal_store = first.journal_store
    await first.deliver(room, command_event)
    assert not first.gateway.sent
    assert await first.turn_store.is_handled(room.room_id, command_event.event_id)
    await first.journal_store.close()

    config.plugins = []
    publish_plugins(prepare_plugins(config, paths))
    responder = constants.ROUTER_AGENT_NAME if steward else "research"
    for name in ("research", responder):
        user_id = _entity_user_id(config, name)
        room.add_member(user_id, None, None)
    history = [
        make_visible_message(sender=_SENDER, body="Start here", event_id=_THREAD_ROOT),
        make_visible_message(sender=bob, body=command_event.body, event_id=command_event.event_id),
        make_visible_message(sender=_entity_user_id(config, "research"), body="Here's my answer"),
    ]
    if steward:
        history.append(make_visible_message(sender=room.own_user_id, body="Here's another answer"))
    second = _build_harness(config, tmp_path, agent_name=responder)
    second.runtime.orchestrator.journal_store = second.journal_store
    if steward:
        second.runtime.orchestrator.steward = responder
    _serve_conversation(second, history)
    judge = AsyncMock(return_value=ResponderSelection("research"))
    monkeypatch.setattr("mindroom.router.relay.judge_thread_responder", judge)
    await second.deliver(room, _text_event("What about this?", thread_id=_THREAD_ROOT))

    if steward:
        judge.assert_awaited_once()
        [route] = second.gateway.routes
        assert route[content_keys.ROUTE_EVENT_TYPE]["entity"] == _entity_user_id(config, "research")
    else:
        [request] = second.runner.requests
        assert request.user_id == _SENDER
