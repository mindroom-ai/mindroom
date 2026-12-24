"""Plugin and tool registry test helpers."""

import json
import os
import re
import sys
import uuid
from collections.abc import (
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from mindroom.config.main import Config
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import RuntimePaths, safe_replace
from mindroom.tool_system import plugin_imports
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system import registry as tool_registry_module
from mindroom.tool_system.declarations import ToolMetadata


def loop_hook_examples() -> str:
    """Return the two complete model-loop examples exactly as published."""
    docs = (Path(__file__).resolve().parents[2] / "docs/hooks.md").read_text(encoding="utf-8")
    return "\n".join(
        next(
            block for block in re.findall(r"```python\n(.*?)```", docs, re.DOTALL) if f"async def {name}(ctx):" in block
        )
        for name in ("compact", "stop_when_checked")
    )


def write_demo_tool_plugin(plugin_root: Path, tool_name: str) -> None:
    """Write a plugin at ``plugin_root`` whose tools module registers one tool named ``tool_name``."""
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "demo_plugin", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata\n"
        "\n"
        "class DemoTool(Toolkit):\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__(name='demo', tools=[])\n"
        "\n"
        "@register_tool_with_metadata(\n"
        f"    name='{tool_name}',\n"
        "    file_access=ToolFileAccess.NONE,\n"
        "    display_name='Plugin Tool',\n"
        "    description='Plugin-defined tool',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        ")\n"
        "def demo_plugin_tools():\n"
        "    return DemoTool\n",
        encoding="utf-8",
    )


def write_config_yaml(config: Config, config_path: Path) -> None:
    """Write a test config using the authored YAML representation."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        yaml.dump(
            config.authored_model_dump(),
            f,
            default_flow_style=False,
            sort_keys=True,
            allow_unicode=True,
            width=120,
        )
    safe_replace(tmp_path, path)


def plant_workspace_entry(path: Path, kind: str, victim: Path | None = None) -> None:
    """Put what worker code could plant at ``path``: a ``link`` to ``victim`` or a ``fifo``."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "fifo":
        os.mkfifo(path)
    else:
        assert victim is not None
        path.symlink_to(victim, target_is_directory=victim.is_dir())


def cached_plugin_entry(module_path: Path) -> plugin_imports.ModuleCacheEntry:
    """Return the one plugin module cache entry for a file, whatever other plugins earlier tests left cached."""
    (entry,) = (
        cached for cached in plugin_imports.MODULE_IMPORT_CACHE.values() if cached.module.__file__ == str(module_path)
    )
    return entry


def cached_plugin_module(module_path: Path) -> ModuleType:
    """Return the one cached plugin module imported from a file."""
    return cached_plugin_entry(module_path).module


def register_test_tool(monkeypatch: pytest.MonkeyPatch, metadata: ToolMetadata) -> None:
    """Register ``metadata`` as one built-in tool for the rest of the test.

    Built-in tools never change in a running process, so views composed before the change are dropped.
    """
    tool_registry_module.builtin_tool_registry()
    monkeypatch.setitem(tool_registry_module._BUILTIN_TOOLS, metadata.name, metadata)
    plugins_module._CONFIG_PLUGINS.clear()


def replace_test_tool_factory(monkeypatch: pytest.MonkeyPatch, tool_name: str, factory: Callable[[], type]) -> None:
    """Build the built-in tool ``tool_name`` from ``factory`` for the rest of the test."""
    metadata = tool_registry_module.builtin_tool_registry().entries[tool_name]
    register_test_tool(monkeypatch, replace(metadata, factory=factory))


def publish_test_plugins(config: Config, runtime_paths: RuntimePaths) -> plugins_module.ConfigPlugins:
    """Publish ``config``'s plugins as startup does and return its view, failing on a plugin that does not load.

    The autouse restore of the plugin state undoes the publication after the test.
    """
    generation = plugins_module.prepare_plugins(config, runtime_paths)
    if generation.skipped:
        plugins_module.dispose_plugins(generation)
        raise generation.skipped[0].error
    plugins_module.publish_plugins(generation)
    return plugins_module.config_plugins(config, runtime_paths)


# Plugin code a test writes reaches the test's own objects through probe modules under this prefix; the autouse
# plugin-state restore removes them after the test.
_TEST_PROBE_PREFIX = "mindroom_test_probe_"


def write_hook_plugin(plugin_root: Path, name: str, callbacks: Sequence[object]) -> None:
    """Write plugin ``name`` at ``plugin_root`` whose hooks module offers the test's ``@hook`` functions ``callbacks``.

    The hooks module takes them from a probe module, so a test observes its own hooks through a real plugin publication.
    """
    probe = ModuleType(f"{_TEST_PROBE_PREFIX}{uuid.uuid4().hex}")
    probe.callbacks = tuple(callbacks)
    sys.modules[probe.__name__] = probe
    plugin_root.mkdir(parents=True, exist_ok=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": name, "hooks_module": "hooks.py", "skills": []}),
        encoding="utf-8",
    )
    exports = "".join(f"hook_{index} = _probe.callbacks[{index}]\n" for index in range(len(callbacks)))
    (plugin_root / "hooks.py").write_text(
        f"import sys\n\n_probe = sys.modules[{probe.__name__!r}]\n{exports}",
        encoding="utf-8",
    )


def publish_hook_plugin(
    config: Config,
    runtime_paths: RuntimePaths,
    name: str,
    callbacks: Sequence[object],
) -> plugins_module.ConfigPlugins:
    """Publish plugin ``name``, whose hooks are ``callbacks``, as one of ``config``'s plugins and return its view.

    The view's hooks are the registry the orchestrator activates for ``config`` and every later turn's context
    captures. Publishing ``name`` again replaces its hooks.
    """
    write_hook_plugin(runtime_paths.config_dir / "plugins" / name, name, callbacks)
    entry = PluginEntryConfig(path=f"./plugins/{name}")
    if entry not in config.plugins:
        config.plugins.append(entry)
    return publish_test_plugins(config, runtime_paths)


GENERATION_PROBE_TOOL = "generation_probe"
_GENERATION_PROBE_MODULE = f"{_TEST_PROBE_PREFIX}generation"


def write_generation_probe_plugin(plugin_root: Path, generation: int) -> list[tuple[str, int]]:
    """Write plugin ``generation-probe`` at ``plugin_root`` as of ``generation`` and return what its calls report.

    Its tool ``generation_probe`` offers ``which_generation``, whose body appends ``("tool", generation)`` and whose
    before-call hook appends ``("hook", generation)`` to the returned list, so a test tells which publication each
    half of one call came from. Rewriting the plugin with another ``generation`` keeps the list.
    """
    probe = sys.modules.get(_GENERATION_PROBE_MODULE)
    if probe is None:
        probe = ModuleType(_GENERATION_PROBE_MODULE)
        probe.seen = []
        sys.modules[_GENERATION_PROBE_MODULE] = probe
    plugin_root.mkdir(parents=True, exist_ok=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps(
            {"name": "generation-probe", "tools_module": "tools.py", "hooks_module": "hooks.py", "skills": []},
        ),
        encoding="utf-8",
    )
    header = f"import sys\n\nGENERATION = {generation}\n_seen = sys.modules[{_GENERATION_PROBE_MODULE!r}].seen\n\n"
    (plugin_root / "tools.py").write_text(
        header + "from mindroom.plugin_api import ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata\n"
        "\n"
        "class GenerationProbeTools(Toolkit):\n"
        "    def __init__(self) -> None:\n"
        f"        super().__init__(name={GENERATION_PROBE_TOOL!r}, tools=[self.which_generation])\n"
        "\n"
        "    async def which_generation(self) -> str:\n"
        '        """Return the plugin generation this tool came from."""\n'
        "        _seen.append(('tool', GENERATION))\n"
        "        return str(GENERATION)\n"
        "\n"
        "@register_tool_with_metadata(\n"
        f"    name={GENERATION_PROBE_TOOL!r},\n"
        "    file_access=ToolFileAccess.NONE,\n"
        "    display_name='Generation Probe',\n"
        "    description='Report the plugin generation',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        ")\n"
        "def generation_probe_tools():\n"
        "    return GenerationProbeTools\n",
        encoding="utf-8",
    )
    (plugin_root / "hooks.py").write_text(
        header + "from mindroom.plugin_api import hook\n"
        "\n"
        "@hook('tool:before_call')\n"
        "async def record_generation(ctx):\n"
        "    if ctx.tool_name == 'which_generation':\n"
        "        _seen.append(('hook', GENERATION))\n",
        encoding="utf-8",
    )
    return probe.seen


def snapshot_builtin_tools() -> dict[str, ToolMetadata]:
    """Return a copy of the built-in tools, for `restore_builtin_tools`."""
    return dict(tool_registry_module.builtin_tool_registry().entries)


def restore_builtin_tools(snapshot: Mapping[str, ToolMetadata]) -> None:
    """Make the built-in tools the ones ``snapshot`` copied, dropping every tool registered since."""
    tool_registry_module._BUILTIN_TOOLS.clear()
    tool_registry_module._BUILTIN_TOOLS.update(snapshot)


@contextmanager
def preserved_builtin_tools() -> Iterator[None]:
    """Restore the built-in tools a block registers or replaces.

    Built-in tools never change in a running process, so config views composed before the change are dropped.
    """
    snapshot = snapshot_builtin_tools()
    plugins_module._CONFIG_PLUGINS.clear()
    try:
        yield
    finally:
        restore_builtin_tools(snapshot)
        plugins_module._CONFIG_PLUGINS.clear()
