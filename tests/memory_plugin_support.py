"""Temporary, public-API-only memory plugins for integration tests."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import nio

from mindroom.config.main import Config
from mindroom.hooks.context import HookBindings
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.state import build_hook_room_state_events_querier, build_hook_room_state_snapshot_querier
from mindroom.hooks.types import EVENT_MESSAGE_AFTER_RESPONSE, EVENT_MESSAGE_BEFORE_RESPONSE
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.message_target import MessageTarget
from mindroom.tool_system.plugins import ConfigPlugins, prepare_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.bot_helpers import _hook_plugin
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_plugin_check import _write_plugin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import AfterResponseContext, BeforeResponseContext
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


SYNTHETIC_PLUGIN = "paper_index"

_MEMORY_SOURCE = """\
from pathlib import Path
from mindroom.plugin_api import MemoryProvider, RuntimePaths

Path(__file__).with_name('imported').touch()

async def create_memory_backend(settings, runtime_paths: RuntimePaths) -> MemoryProvider:
    Path(__file__).with_name('opened').touch()
    raise AssertionError('validation opened storage')
"""


LIFECYCLE_SOURCE = """\
import asyncio
from pathlib import Path
from mindroom.plugin_api import MemoryCapabilities, MemoryProvider, RuntimePaths

root = Path(__file__).parent
closing = asyncio.Event()
release = asyncio.Event()

def record(action, name):
    with (root.parent / 'events').open('a') as f:
        print(f'{action}:{name}', file=f)

record('import', root.name)

class Backend(MemoryProvider):
    context_label = 'notes'
    capabilities = MemoryCapabilities()

    def __init__(self, name, settings):
        self.name, self.settings = name, settings
        self.loop = asyncio.get_running_loop()
        if settings.get('cancel_child'):
            self.child = asyncio.create_task(asyncio.Event().wait())

    async def _unexpected(self, *args, **kwargs):
        raise AssertionError("Lifecycle test should not access memory")

    add = search = list_all = get = update = delete = _unexpected
    store_conversation = load_entrypoint_context = _unexpected

    async def aclose(self):
        assert asyncio.get_running_loop() is self.loop
        if self.settings.get('block_close'):
            closing.set()
            await release.wait()
        record('close', self.name)
        if self.settings.get('cancel_child'):
            self.child.cancel()
            await self.child
        if self.settings.get('cancel_self'):
            asyncio.current_task().cancel()
        if self.settings.get('fail_close'):
            raise RuntimeError('private-value')

async def create_memory_backend(settings, runtime_paths: RuntimePaths) -> MemoryProvider:
    name = settings.get('name', root.name)
    record('open', name)
    if settings.get('fail'):
        raise RuntimeError('private-value')
    if settings.get('missing_return'):
        return None
    backend = Backend(name, settings)
    if settings.get('invalid'):
        backend.search = None
    return backend
"""


PROVIDER_SOURCE = """\
from uuid import uuid4

from mindroom.plugin_api import (
    MemoryAddResult, MemoryProvider, MemoryCapabilities, MemoryEntrypointContext,
    MemoryNotFoundError, MemorySearchOutcome, RuntimePaths,
)

class Backend:
    context_label = 'notebook'
    failure = degraded = None
    read_state = closed = False
    entrypoint = MemoryEntrypointContext()
    result = None

    def __init__(self, settings):
        self.capabilities = MemoryCapabilities(**settings.get('capabilities', {}))
        self.calls = []
        self.states = []
        self.notes = {}
        self.failures = {}

    def record(self, action, ctx, *data):
        assert not self.closed
        self.calls.append((action, ctx, *data))
        if self.failure:
            raise self.failure
        # A queued None lets this call succeed.
        if (failures := self.failures.get(action)) and (failure := failures.pop(0)):
            raise failure
        if action in ('recall', 'entrypoint', 'search', 'list', 'get'):
            ctx.expose(action)
        if action == 'add' and self.result is not None and self.result.status == 'similar':
            ctx.expose('similar')

    def save(self, ctx, content):
        self.notes[uuid4().hex] = (ctx.caller, ctx.team_name, content)

    def visible(self, ctx, caller, team_name):
        if (caller, team_name) == (ctx.caller, ctx.team_name):
            return True
        team = ctx.config.teams.get(team_name) if team_name is not None else None
        return team is not None and ctx.agent_name in team.agents and tuple(sorted(team.agents)) == caller

    async def search(self, ctx, query, *, limit, editable=False, recall=False):
        self.record('recall' if recall else 'search', ctx, query, limit, editable)
        if self.read_state:
            state = await ctx.query_room_state_events(ctx.room_id, 'notes')
            rows = [{'memory': event.content['note']} for event in state.values()] if state is not None else []
            self.states.append(state)
        else:
            rows = [
                {'id': memory_id, 'memory': content}
                for memory_id, (caller, team_name, content) in self.notes.items()
                if self.visible(ctx, caller, team_name) and query.casefold() in content.casefold()
            ]
        return MemorySearchOutcome(rows[:limit], self.degraded)

    async def add(self, ctx, content, *, metadata=None):
        self.record('add', ctx, content, metadata)
        if self.result is not None:
            return self.result
        self.save(ctx, content)
        return MemoryAddResult('created')

    async def list_all(self, ctx, *, limit):
        self.record('list', ctx, limit)
        return [
            {'id': memory_id, 'memory': content}
            for memory_id, (caller, team_name, content) in self.notes.items()
            if (caller, team_name) == (ctx.caller, ctx.team_name)
        ][:limit]

    def visible_note(self, ctx, memory_id):
        note = self.notes.get(memory_id)
        return note if note is not None and self.visible(ctx, *note[:2]) else None

    async def get(self, ctx, memory_id):
        self.record('get', ctx, memory_id)
        note = self.visible_note(ctx, memory_id)
        return {'id': memory_id, 'memory': note[2]} if note is not None else None

    def editable_note(self, ctx, memory_id):
        note = self.visible_note(ctx, memory_id)
        if note is None:
            raise MemoryNotFoundError(memory_id)
        return note

    async def update(self, ctx, memory_id, content):
        self.record('update', ctx, memory_id, content)
        caller, team_name, _ = self.editable_note(ctx, memory_id)
        self.notes[memory_id] = (caller, team_name, content)

    async def delete(self, ctx, memory_id):
        self.record('delete', ctx, memory_id)
        self.editable_note(ctx, memory_id)
        del self.notes[memory_id]

    async def load_entrypoint_context(self, ctx):
        self.record('entrypoint', ctx)
        return self.entrypoint

    async def store_conversation(self, ctx, messages):
        self.record('store', ctx, messages)
        if messages and self.capabilities.stores_conversations:
            if isinstance(ctx.caller, tuple):
                assert tuple(sorted(ctx.caller)) == ctx.caller
            self.save(ctx, messages[-1]['content'])

    async def aclose(self):
        self.closed = True

async def create_memory_backend(settings, runtime_paths: RuntimePaths) -> MemoryProvider:
    return Backend(settings)
"""


def record_reply_hooks(bot: AgentBot) -> tuple[list[BeforeResponseContext], list[AfterResponseContext]]:
    """Capture the reply snapshots to compare with the memory backend's operation contexts."""
    drafts: list[BeforeResponseContext] = []
    delivered: list[AfterResponseContext] = []

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE)
    async def before(ctx: BeforeResponseContext) -> None:
        drafts.append(ctx)

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        delivered.append(ctx)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("refs", [before, after])])
    return drafts, delivered


def note_state(note: str) -> nio.RoomGetStateResponse:
    """Current notes event at the Matrix state boundary."""
    event = {"type": "notes", "state_key": "", "sender": "@user:test", "content": {"note": note}}
    return nio.RoomGetStateResponse([event], "!room:test")


def memory_provider(plugins: ConfigPlugins, name: str = "notes") -> Any:  # noqa: ANN401
    """Inspect the instance of the temporary plugin, not the module or its factory."""
    assert plugins.generation.memory is not None
    return plugins.generation.memory.backend(name, plugins)


def loaded_plugins(config: Config, paths: RuntimePaths) -> ConfigPlugins:
    """Load plugin code without opening storage."""
    return ConfigPlugins.of(prepare_plugins(config, paths), config, paths)


@asynccontextmanager
async def bound_memory_plugins(config: Config, paths: RuntimePaths) -> AsyncIterator[ConfigPlugins]:
    """Load real modules and own their selected provider instances for the test."""
    plugins = await bind_memory(config, loaded_plugins(config, paths))
    try:
        yield plugins
    finally:
        await retire_memory(plugins.generation)


@asynccontextmanager
async def memory_turn(
    tmp_path: Path,
    *,
    name: str = "notes",
    **capabilities: bool,
) -> AsyncIterator[ToolRuntimeContext]:
    """Serve a private plugin view inside an ordinary Matrix turn."""
    paths = test_runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "general": {"display_name": "General"},
                "helper": {"display_name": "Helper"},
                "other": {"display_name": "Other", "memory_backend": "plugin:other"},
            },
            "plugins": [
                {
                    "path": str(write_memory_plugin(tmp_path / plugin_name, PROVIDER_SOURCE)),
                    "settings": {"capabilities": capabilities},
                }
                for plugin_name in (name, "other")
            ],
            "memory": {"backend": f"plugin:{name}"},
        },
    )
    persist_entity_accounts(config, paths)
    async with bound_memory_plugins(config, paths) as plugins:
        client = AsyncMock(spec=nio.AsyncClient)
        turn = make_test_tool_runtime_context(
            agent_name="general",
            config=config,
            runtime_paths=paths,
            plugins=plugins,
            client=client,
            target=MessageTarget("!room:test", "$src", "$resolved", None, "session"),
            requester_id="@user:test",
            conversation_reader=MagicMock(),
            relations=MagicMock(),
            hooks=HookBindings(
                room_state_events_querier=build_hook_room_state_events_querier(client),
                room_state_snapshot_querier=build_hook_room_state_snapshot_querier(client),
            ),
        )
        with tool_runtime_context(turn):
            yield turn


def memory_events(tmp_path: Path) -> list[str]:
    """Return the ordered storage events, including imports."""
    return (tmp_path / "events").read_text().splitlines()


def write_memory_plugin(root: Path, source: str = _MEMORY_SOURCE, **manifest: object) -> Path:
    """Write one plugin with separate import and activation markers by default."""
    return _write_plugin(
        root,
        manifest={"name": root.name, "mindroom_plugin_api": "1.67", "memory_module": "memory.py", **manifest},
        modules={"memory.py": source},
    )
