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


def write_memory_plugin(root: Path, source: str = _MEMORY_SOURCE, **manifest: object) -> Path:
    """Write one plugin with separate import and activation markers by default."""
    return _write_plugin(
        root,
        manifest={"name": root.name, "mindroom_plugin_api": "1.67", "memory_module": "memory.py", **manifest},
        modules={"memory.py": source},
    )
