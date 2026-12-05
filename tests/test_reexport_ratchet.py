"""Keep internal imports and attribute reads pointed at their defining modules."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

from tests.reexport_ratchet_helpers import (
    import_source,
    listed_reexports,
    mindroom_sources,
    module_attribute_reads,
    module_bindings,
    module_scope,
    source_package,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
MINDROOM_SOURCE = REPO_ROOT / "src" / "mindroom"

PLUGIN_API_FACADE = "plugin_api.py"
ALLOWED_REEXPORTS: dict[str, frozenset[str]] = {
    "headless.py": frozenset({"HeadlessConfigError", "validate_config"}),
    "plugin_http.py": frozenset({"AgentWorkspace", "RoomHistory", "TerminalError", "WorkerRelay", "WorkerTerminals"}),
    "hooks/__init__.py": frozenset(
        {
            "AfterResponseContext",
            "CancelledResponseContext",
            "CancelledResponseInfo",
            "EnrichmentItem",
            "HookBindings",
            "HookRegistry",
            "HookRegistryState",
            "MessageEnrichContext",
            "MessageEnvelope",
            "ResponseResult",
            "SenderKind",
            "SystemEnrichContext",
            "ToolAfterCallContext",
            "ToolResultTransformContext",
            "TurnIntent",
            "TurnOrigin",
            "TurnTrust",
            "emit",
            "hook",
        },
    ),
    "memory/__init__.py": frozenset({"refresh_agent_memory_search", "write_scope_markdown_file"}),
}


def test_listed_reexports_follow_aliases_and_ignore_bare_annotations() -> None:
    """A bare annotation leaves an import bound, while a value can replace it."""
    tree = ast.parse(
        "from example import Imported, Source, Local\n"
        "Imported: int\n"
        "Alias = Source\n"
        "AnnotatedAlias: int = Source\n"
        "ChainedAlias = Alias\n"
        "Local: int = 42\n"
        '__all__ = ["Imported", "Alias", "AnnotatedAlias", "ChainedAlias", "Local"]\n',
    )
    assert listed_reexports(module_scope(tree), "<example>") == {
        "Imported",
        "Alias",
        "AnnotatedAlias",
        "ChainedAlias",
    }


def test_listed_reexports_include_imported_attributes() -> None:
    """Attribute aliases (including chained and annotated ones) do not define new symbols."""
    tree = ast.parse(
        "import mindroom.pkg\n"
        "from . import pkg as module\n"
        "import third_party\n"
        "A = module.symbol\n"
        "B: int = mindroom.pkg.symbol\n"
        "C = A\n"
        "D = module.symbol + 1\n"
        "E = third_party.Attr\n"
        '__all__ = ["A", "B", "C", "D", "E"]\n',
    )
    nodes = module_scope(tree)
    modules = {"mindroom", "mindroom.pkg"}
    assert listed_reexports(nodes, "<example>", modules, "mindroom") == {"A", "B", "C"}
    assert module_bindings(nodes, modules, "mindroom")[0] >= {"D", "E"}


def test_module_bindings_distinguish_local_definitions_from_type_only_imports() -> None:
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
    defined, imported = module_bindings(module_scope(tree))
    assert defined == {"Client", "ClientList"}
    assert imported == {"Client", "Iterable"}


def test_only_allowlisted_modules_reexport_imported_names() -> None:
    """The versioned plugin API and exact compatibility exports are the only exceptions."""
    violations = []
    plugin_api_reexports = set()
    allowed_reexports = {}
    sources = mindroom_sources(MINDROOM_SOURCE)
    for source in sorted(sources.values()):
        name = source.relative_to(MINDROOM_SOURCE).as_posix()
        tree = ast.parse(source.read_bytes(), filename=name)
        listed = listed_reexports(module_scope(tree), name, sources, source_package(source, MINDROOM_SOURCE))
        if name == PLUGIN_API_FACADE:
            plugin_api_reexports = listed
            continue
        if name in ALLOWED_REEXPORTS:
            allowed_reexports[name] = listed
        else:
            violations.extend(f"{name}: __all__ re-exports {symbol}" for symbol in sorted(listed))
        violations.extend(
            f"{name}:{alias.lineno}: explicit self-re-export of {alias.name}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
            if alias.name == alias.asname
        )

    assert not violations, "Import symbols from their defining modules:\n" + "\n".join(violations)
    assert plugin_api_reexports, "The versioned plugin API must actively re-export symbols"
    assert allowed_reexports == ALLOWED_REEXPORTS, "Keep exactly the allowlisted re-exports"


def test_module_attribute_reads_resolve_imports_without_following_shadowed_names() -> None:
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
    package: str | None,
    definitions: dict[str, set[str]],
    sdk_reexports: Mapping[str, Collection[str]],
) -> Iterator[tuple[int, str, str]]:
    """Find imports and reads other than definitions, submodules, or permitted SDK exports."""

    def allowed(module: str, name: str) -> bool:
        return (
            name in {"__dict__", "__file__", "__name__", "__path__"}  # Supplied by Python.
            or name in definitions[module]
            or f"{module}.{name}" in definitions
            or name in sdk_reexports.get(module, ())
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (module := import_source(node, package)) in definitions:
            for alias in node.names:
                if not allowed(module, alias.name):
                    yield alias.lineno, module, alias.name
    for attribute, module in module_attribute_reads(tree, package, definitions):
        if not allowed(module, attribute.attr):
            yield attribute.lineno, module, attribute.attr


def test_facade_access_allows_only_definitions_and_permitted_sdk_reexports() -> None:
    """A facade never grants access to incidental imports, and compat shims are not SDKs."""
    tree = ast.parse(
        "from mindroom.headless import HeadlessSession, HeadlessConfigError\n"
        "from mindroom.hooks import HookBindings\n"
        "from mindroom import headless as facade\n"
        "facade.HeadlessConfigError\n"
        "facade.load_and_check_plugins\n",
    )
    definitions = {"mindroom": set(), "mindroom.headless": {"HeadlessSession"}, "mindroom.hooks": set()}
    always_invalid = [(2, "mindroom.hooks", "HookBindings"), (5, "mindroom.headless", "load_and_check_plugins")]
    assert sorted(_indirect_symbol_accesses(tree, None, definitions, {})) == sorted(
        [
            *always_invalid,
            (1, "mindroom.headless", "HeadlessConfigError"),
            (4, "mindroom.headless", "HeadlessConfigError"),
        ],
    )
    sdk_reexports = {"mindroom.headless": ALLOWED_REEXPORTS["headless.py"]}
    assert sorted(_indirect_symbol_accesses(tree, None, definitions, sdk_reexports)) == always_invalid


def test_mindroom_symbol_imports_use_defining_modules() -> None:
    """Production imports definitions; other callers may also use explicitly exported SDK names."""
    sources = mindroom_sources(MINDROOM_SOURCE)
    trees = {path: ast.parse(path.read_bytes(), filename=str(path)) for path in sources.values()}
    definitions = {
        module: module_bindings(module_scope(trees[path]), sources, source_package(path, MINDROOM_SOURCE))[0]
        for module, path in sources.items()
    }
    # The root exposes a lazy __version__ via __getattr__, not a module-scope assignment.
    definitions["mindroom"].add("__version__")
    sdk_reexports = {
        "mindroom.plugin_api": listed_reexports(
            module_scope(trees[MINDROOM_SOURCE / PLUGIN_API_FACADE]),
            PLUGIN_API_FACADE,
            sources,
            "mindroom",
        ),
        "mindroom.plugin_http": ALLOWED_REEXPORTS["plugin_http.py"],
        "mindroom.headless": ALLOWED_REEXPORTS["headless.py"],
    }

    violations = set()
    for tree_root in ("src", "tests", "scripts", "evals", "cluster", "test_plugin"):
        for source in sorted((REPO_ROOT / tree_root).rglob("*.py")):
            tree = trees.get(source) or ast.parse(source.read_bytes(), filename=str(source))
            package = source_package(source, MINDROOM_SOURCE) if source in trees else None
            allowed_sdk = {} if tree_root == "src" else sdk_reexports
            violations.update(
                (source, line, module, name)
                for line, module, name in _indirect_symbol_accesses(tree, package, definitions, allowed_sdk)
            )
    messages = [
        f"{source.relative_to(REPO_ROOT)}:{line}: {name} is not defined in {module}"
        for source, line, module, name in sorted(violations)
    ]
    assert not messages, "Import symbols from their defining modules:\n" + "\n".join(messages)
