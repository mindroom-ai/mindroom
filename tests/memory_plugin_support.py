"""Temporary, public-API-only memory plugins for integration tests."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import nio

from mindroom.config.main import Config
from mindroom.hooks.context import HookBindings
from mindroom.hooks.state import build_hook_room_state_events_querier
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.message_target import MessageTarget
from mindroom.tool_system.plugins import ConfigPlugins, prepare_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_plugin_check import _write_plugin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext


_MEMORY_SOURCE = """\
from pathlib import Path
from mindroom.plugin_api import MemoryBackend, RuntimePaths

Path(__file__).with_name('imported').touch()

async def create_memory_backend(settings, runtime_paths: RuntimePaths) -> MemoryBackend:
    Path(__file__).with_name('opened').touch()
    raise AssertionError('validation opened storage')
"""


LIFECYCLE_SOURCE = """\
import asyncio
from pathlib import Path
from mindroom.plugin_api import MemoryBackend, RuntimePaths

root = Path(__file__).parent
closing = asyncio.Event()
release = asyncio.Event()

def record(action, name):
    with (root.parent / 'events').open('a') as f:
        print(f'{action}:{name}', file=f)

record('import', root.name)

class Backend:
    def __init__(self, name, settings, paths):
        self.name, self.settings, self.paths = name, settings, paths
        self.loop = asyncio.get_running_loop()

    async def aclose(self):
        assert asyncio.get_running_loop() is self.loop
        if self.settings.get('block_close'):
            closing.set()
            await release.wait()
        record('close', self.name)
        if self.settings.get('fail_close'):
            raise RuntimeError('private-value')

async def create_memory_backend(settings, runtime_paths: RuntimePaths) -> MemoryBackend:
    name = settings.get('name', root.name)
    record('open', name)
    if settings.get('fail'):
        raise RuntimeError('private-value')
    return Backend(name, settings, runtime_paths)
"""


PROVIDER_SOURCE = """\
from mindroom.plugin_api import (
    MemoryAddResult, MemoryCapabilities, MemoryEntrypointContext, MemorySearchOutcome,
)

class Backend:
    context_label = 'notebook'
    failure = degraded = None
    read_state = closed = False
    entrypoint = MemoryEntrypointContext()
    result = MemoryAddResult('created')

    def __init__(self, settings):
        self.settings = settings
        self.capabilities = MemoryCapabilities(**settings.get('capabilities', {}))
        self.calls = []
        self.states = []

    def record(self, action, ctx, *data):
        assert not self.closed
        self.calls.append((action, ctx, *data))
        if self.failure:
            raise self.failure
        if action in ('recall', 'entrypoint', 'search', 'list', 'get'):
            ctx.expose(action)
        if action == 'add' and self.result.status == 'similar':
            ctx.expose('similar')

    async def search(self, ctx, query, *, limit, editable=False, recall=False):
        self.record('recall' if recall else 'search', ctx, query, limit, editable)
        rows = [{'id': 'm', 'memory': 'safe note'}]
        if self.read_state:
            state = await ctx.query_room_state_events(ctx.room_id, 'notes')
            rows = [{'memory': event.content['note']} for event in state.values()] if state is not None else []
            self.states.append(state)
        return MemorySearchOutcome(rows[:limit], self.degraded)

    async def add(self, ctx, content, *, metadata=None):
        self.record('add', ctx, content, metadata)
        return self.result

    async def list_all(self, ctx, *, limit):
        self.record('list', ctx, limit)
        return []

    async def get(self, ctx, memory_id):
        self.record('get', ctx, memory_id)

    async def update(self, ctx, memory_id, content):
        self.record('update', ctx, memory_id, content)

    async def delete(self, ctx, memory_id):
        self.record('delete', ctx, memory_id)

    async def load_entrypoint_context(self, ctx):
        self.record('entrypoint', ctx)
        return self.entrypoint

    async def store_conversation(self, ctx, messages):
        self.record('store', ctx, messages)

    async def aclose(self):
        self.closed = True

async def create_memory_backend(settings, runtime_paths):
    return Backend(settings)
"""


def note_state(note: str) -> nio.RoomGetStateResponse:
    """Current notes event at the Matrix state boundary."""
    event = {"type": "notes", "state_key": "", "sender": "@user:test", "content": {"note": note}}
    return nio.RoomGetStateResponse([event], "!room:test")


def memory_provider(plugins: ConfigPlugins, name: str = "notes") -> Any:  # noqa: ANN401
    """Inspect the instance of the temporary plugin, not the module or its factory."""
    assert plugins.generation.memory is not None
    return plugins.generation.memory.backend(name, plugins)


@asynccontextmanager
async def memory_turn(tmp_path: Path, **capabilities: bool) -> AsyncIterator[ToolRuntimeContext]:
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
                    "path": str(write_memory_plugin(tmp_path / name, PROVIDER_SOURCE)),
                    "settings": {"capabilities": capabilities},
                }
                for name in ("notes", "other")
            ],
            "memory": {"backend": "plugin:notes"},
        },
    )
    plugins = await bind_memory(config, ConfigPlugins.of(prepare_plugins(config, paths), config, paths))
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
        hooks=HookBindings(room_state_events_querier=build_hook_room_state_events_querier(client)),
    )
    try:
        with tool_runtime_context(turn):
            yield turn
    finally:
        await retire_memory(plugins.generation)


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
