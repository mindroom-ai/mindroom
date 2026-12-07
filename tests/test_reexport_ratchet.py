"""Check defining-module access outside `src/` and pin the hooks and memory facades.

`privata --no-reexports` and `[tool.privata.allow-reexports]` in `pyproject.toml`
cover re-exports and defining-module imports within `src/`.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

from tests.reexport_ratchet_helpers import (
    import_source,
    literal_exports,
    mindroom_sources,
    module_attribute_reads,
    module_definitions,
    module_scope,
    source_package,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
MINDROOM_SOURCE = REPO_ROOT / "src" / "mindroom"

SDK_FACADES = ("mindroom.headless", "mindroom.plugin_api", "mindroom.plugin_http")


def test_hooks_facade_exposes_only_supported_symbols() -> None:
    """Pin the public names independently of Privata's re-export policy."""
    source = MINDROOM_SOURCE / "hooks" / "__init__.py"
    assert literal_exports(ast.parse(source.read_bytes(), filename=str(source))) == {
        "AfterResponseContext",
        "CancelledResponseContext",
        "CancelledResponseInfo",
        "EnrichmentItem",
        "HookBindings",
        "HookRegistry",
        "HookRegistryState",
        "HookRoomStateEventsQuerier",
        "MessageEnrichContext",
        "MessageEnvelope",
        "ResponseResult",
        "RoomStateEvent",
        "SenderKind",
        "SystemEnrichContext",
        "ToolAfterCallContext",
        "ToolResultTransformContext",
        "TurnIntent",
        "TurnOrigin",
        "TurnTrust",
        "build_hook_room_state_events_querier",
        "emit",
        "hook",
    }


def test_memory_facade_exposes_only_documented_plugin_helpers() -> None:
    """Require both plugin helpers to be listed in the public export list."""
    source = MINDROOM_SOURCE / "memory" / "__init__.py"
    assert literal_exports(ast.parse(source.read_bytes(), filename=str(source))) == {
        "refresh_agent_memory_search",
        "write_scope_markdown_file",
    }


def test_module_definitions_distinguish_local_definitions_from_type_only_imports() -> None:
    """A fallback class and a type alias are local; a type-only import is not."""
    tree = ast.parse(
        "try:\n"
        "    from optional_dependency import Client\n"
        "except ImportError:\n"
        "    class Client: ...\n"
        "if TYPE_CHECKING:\n"
        "    from typing import Iterable\n"
        "type ClientList = list[Client]\n",
    )
    assert module_definitions(module_scope(tree)) == {"Client", "ClientList"}


def test_module_attribute_reads_track_lexical_shadowing() -> None:
    """Dotted, relative and local imports resolve, but parameters and local bindings hide outer modules."""
    tree = ast.parse(
        "import mindroom.pkg.lib\n"
        "from . import lib as local\n"
        "mindroom.pkg.lib.first\n"
        "def f(local):\n"
        "    local.parameter\n"
        "    import mindroom.pkg.lib as other\n"
        "    other.second\n"
        "    other.skipped_write = 1\n"
        "    del other.skipped_delete\n"
        "def g():\n"
        "    local = object()\n"
        "    local.variable\n"
        "    def nested():\n"
        "        local.closure\n"
        "[local.loop_variable for local in local.third]\n"
        "local.last\n",
    )
    modules = {"mindroom", "mindroom.pkg", "mindroom.pkg.lib"}
    assert [
        (node.attr, module)
        for node, module in sorted(
            module_attribute_reads(tree, "mindroom.pkg", modules),
            key=lambda read: read[0].lineno,
        )
        if module == "mindroom.pkg.lib"
    ] == [(attr, "mindroom.pkg.lib") for attr in ("first", "second", "third", "last")]


def _indirect_symbol_accesses(
    tree: ast.Module,
    definitions: dict[str, set[str]],
    sdk_exports: Mapping[str, Collection[str]],
) -> Iterator[tuple[int, str, str]]:
    """Find imports and reads other than definitions, submodules, or permitted SDK exports."""

    def allowed(module: str, name: str) -> bool:
        return (
            name in {"__dict__", "__file__", "__name__", "__path__"}  # Supplied by Python.
            or name in definitions[module]
            or f"{module}.{name}" in definitions
            or name in sdk_exports.get(module, ())
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (module := import_source(node, None)) in definitions:
            for alias in node.names:
                if not allowed(module, alias.name):
                    yield alias.lineno, module, alias.name
    for attribute, module in module_attribute_reads(tree, None, definitions):
        if not allowed(module, attribute.attr):
            yield attribute.lineno, module, attribute.attr


def test_facade_access_allows_only_definitions_and_permitted_sdk_exports() -> None:
    """A facade never grants access to incidental imports, and compat shims are not SDKs."""
    tree = ast.parse(
        "from mindroom.headless import HeadlessSession, HeadlessConfigError\n"
        "from mindroom.hooks import HookBindings\n"
        "from mindroom import headless as facade\n"
        "facade.HeadlessConfigError\n"
        "facade.load_and_check_plugins\n"
        "import mindroom.memory as memory\n"
        "memory.refresh_agent_memory_search\n",
    )
    definitions = {
        "mindroom": set(),
        "mindroom.headless": {"HeadlessSession"},
        "mindroom.hooks": set(),
        "mindroom.memory": set(),
    }
    sdk_exports = {"mindroom.headless": {"HeadlessConfigError"}}
    assert sorted(_indirect_symbol_accesses(tree, definitions, sdk_exports)) == [
        (2, "mindroom.hooks", "HookBindings"),
        (5, "mindroom.headless", "load_and_check_plugins"),
        (7, "mindroom.memory", "refresh_agent_memory_search"),
    ]


def test_non_src_mindroom_symbol_imports_use_defining_modules() -> None:
    """Outside `src/`, allow only definitions, submodules, and explicitly exported SDK names."""
    sources = mindroom_sources(MINDROOM_SOURCE)
    trees = {module: ast.parse(path.read_bytes(), filename=str(path)) for module, path in sources.items()}
    definitions = {
        module: module_definitions(module_scope(trees[module]), sources, source_package(path, MINDROOM_SOURCE))
        for module, path in sources.items()
    }
    # The root exposes a lazy __version__ via __getattr__, not a module-scope assignment.
    definitions["mindroom"].add("__version__")
    sdk_exports = {module: literal_exports(trees[module]) for module in SDK_FACADES}

    violations = set()
    for tree_root in ("tests", "scripts", "evals", "cluster", "test_plugin"):
        for source in sorted((REPO_ROOT / tree_root).rglob("*.py")):
            tree = ast.parse(source.read_bytes(), filename=str(source))
            violations.update(
                (source, line, module, name)
                for line, module, name in _indirect_symbol_accesses(tree, definitions, sdk_exports)
            )
    messages = [
        f"{source.relative_to(REPO_ROOT)}:{line}: {name} is not defined in {module}"
        for source, line, module, name in sorted(violations)
    ]
    assert not messages, "Import symbols from their defining modules:\n" + "\n".join(messages)
