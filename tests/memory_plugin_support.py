"""Temporary, public-API-only memory plugins for integration tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.test_plugin_check import _write_plugin

if TYPE_CHECKING:
    from pathlib import Path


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
