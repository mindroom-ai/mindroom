"""Keep internal imports and attribute reads pointed at their defining modules."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

from tests.reexport_ratchet_helpers import (
    access_path,
    import_source,
    module_aliases,
    module_attribute_reads,
    module_scope,
)

if TYPE_CHECKING:
    from collections.abc import Collection

REPO_ROOT = Path(__file__).resolve().parents[1]
MINDROOM_SOURCE = REPO_ROOT / "src" / "mindroom"

SDK_FACADES = frozenset(
    {
        "automations/__init__.py",
        "headless.py",
        "hooks/__init__.py",
        "plugin_api.py",
        "plugin_http.py",
        "tool_system/authoring.py",
    },
)


DOCUMENTED_PLUGIN_REEXPORTS = {
    "memory/__init__.py": frozenset({"refresh_agent_memory_search", "write_scope_markdown_file"}),
}


def _module_bindings(
    nodes: list[ast.AST],
    modules: Collection[str] = (),
    package: str | None = None,
) -> tuple[set[str], set[str]]:
    """Return locally defined names and names bound by imports or aliases of imports."""
    imported = set()
    defined = set()
    assignments: list[tuple[str, str, bool]] = []
    for node in nodes:
        match node:
            case ast.Import(names=names):
                imported.update(alias.asname or alias.name.split(".", 1)[0] for alias in names)
            case ast.ImportFrom(names=names):
                imported.update(alias.asname or alias.name for alias in names)
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                defined.add(name)
            case ast.Name(id=name, ctx=ast.Store()):
                defined.add(name)
            case ast.Assign(value=value) | ast.AnnAssign(value=value):
                if path := access_path(value):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    assignments.extend(
                        (target.id, path[0], len(path) > 1) for target in targets if isinstance(target, ast.Name)
                    )
    mindroom_aliases = set(module_aliases(nodes, package, modules)[0])
    aliases: set[str] = set()
    while True:
        bound = imported | aliases
        new = {alias for alias, root, attribute in assignments if root in (mindroom_aliases if attribute else bound)}
        if new <= aliases:
            break
        aliases.update(new)
        mindroom_aliases.update(alias for alias, root, _ in assignments if root in mindroom_aliases)
    return defined - aliases, imported | aliases


def _listed_reexports(
    nodes: list[ast.AST],
    source: str,
    modules: Collection[str] = (),
    package: str | None = None,
) -> set[str]:
    """Find imported names and their aliases in literal module-scope `__all__` lists."""
    defined, imported = _module_bindings(nodes, modules, package)
    exports = set()
    export_targets = set()
    export_mentions = set()
    for node in nodes:
        match node:
            case ast.Name(id="__all__"):
                export_mentions.add(node)
            case (
                ast.Assign(targets=[ast.Name(id="__all__") as target], value=value)
                | ast.AnnAssign(
                    target=ast.Name(id="__all__") as target,
                    value=value,
                )
            ):
                assert isinstance(value, ast.List | ast.Tuple), f"{source}:{node.lineno}: keep __all__ literal"
                assert all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in value.elts), (
                    f"{source}:{node.lineno}: __all__ must contain literal names"
                )
                export_targets.add(target)
                exports.update(item.value for item in value.elts if isinstance(item, ast.Constant))
    assert export_mentions == export_targets, f"{source}: keep __all__ as an explicit list of exported names"
    return (exports if "*" in imported else exports & imported) - defined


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
    assert _listed_reexports(module_scope(tree), "<example>") == {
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
    assert _listed_reexports(nodes, "<example>", modules, "mindroom") == {"A", "B", "C"}
    assert _module_bindings(nodes, modules, "mindroom")[0] >= {"D", "E"}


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
    defined, imported = _module_bindings(module_scope(tree))
    assert defined == {"Client", "ClientList"}
    assert imported == {"Client", "Iterable"}


def _mindroom_sources() -> dict[str, Path]:
    return {
        ".".join(path.relative_to(MINDROOM_SOURCE.parent).with_suffix("").parts).removesuffix(".__init__"): path
        for path in MINDROOM_SOURCE.rglob("*.py")
    }


def _package(source: Path) -> str:
    return ".".join(source.parent.relative_to(MINDROOM_SOURCE.parent).parts)


def test_only_sdk_facades_reexport_imported_names() -> None:
    """Internal callers must import from the defining module; SDK exceptions must remain in use."""
    violations = []
    active_facades = set()
    documented_reexports = {}
    sources = _mindroom_sources()
    for source in sorted(sources.values()):
        name = source.relative_to(MINDROOM_SOURCE).as_posix()
        tree = ast.parse(source.read_bytes(), filename=name)
        nodes = module_scope(tree)
        listed = _listed_reexports(nodes, name, sources, _package(source))
        if name in SDK_FACADES:
            if listed or any(
                alias.name == alias.asname
                for node in nodes
                if isinstance(node, ast.Import | ast.ImportFrom)
                for alias in node.names
            ):
                active_facades.add(name)
            continue
        explicit = {
            (alias.lineno, alias.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
            if alias.name == alias.asname
        }
        if name in DOCUMENTED_PLUGIN_REEXPORTS:
            documented_reexports[name] = listed
        else:
            violations.extend(f"{name}: __all__ re-exports {symbol}" for symbol in sorted(listed))
        violations.extend(f"{name}:{line}: explicit self-re-export of {symbol}" for line, symbol in sorted(explicit))

    assert not violations, "Import symbols from their defining modules:\n" + "\n".join(violations)
    assert active_facades == SDK_FACADES, (
        f"Remove missing or stale SDK exceptions: {sorted(SDK_FACADES - active_facades)}"
    )
    assert documented_reexports == DOCUMENTED_PLUGIN_REEXPORTS, "Keep exactly the documented plugin re-exports"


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


def _is_direct_access(
    module: str,
    name: str,
    definitions: dict[str, set[str]],
    documented: dict[str, frozenset[str]],
) -> bool:
    """Allow definitions, real submodules, and the pinned external compatibility names."""
    return (
        name in {"__dict__", "__file__", "__name__", "__path__"}  # Supplied by Python.
        or name in definitions[module]
        or name in documented.get(module, ())
        or f"{module}.{name}" in definitions
    )


def test_mindroom_symbol_imports_use_defining_modules() -> None:
    """Disallow reaching through another module's incidental imports, including type-only ones."""
    sources = _mindroom_sources()
    trees = {path: ast.parse(path.read_bytes(), filename=str(path)) for path in sources.values()}
    definitions = {
        module: _module_bindings(module_scope(trees[path]), sources, _package(path))[0]
        for module, path in sources.items()
    }
    facades = {
        module for module, path in sources.items() if path.relative_to(MINDROOM_SOURCE).as_posix() in SDK_FACADES
    }
    documented = {
        module: DOCUMENTED_PLUGIN_REEXPORTS.get(path.relative_to(MINDROOM_SOURCE).as_posix(), frozenset())
        for module, path in sources.items()
    }
    # The root exposes a lazy __version__ via __getattr__, not a module-scope assignment.
    definitions["mindroom"].add("__version__")

    violations = []
    for tree_root in ("src", "tests", "scripts", "evals", "cluster"):
        for source in sorted((REPO_ROOT / tree_root).rglob("*.py")):
            tree = trees.get(source) or ast.parse(source.read_bytes(), filename=str(source))
            package = _package(source) if source in trees else None
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                module = import_source(node, package)
                if module not in definitions or module in facades:
                    continue
                violations.extend(
                    (source, alias.lineno, module, alias.name)
                    for alias in node.names
                    if not _is_direct_access(module, alias.name, definitions, documented)
                )
            for node, module in module_attribute_reads(tree, package, sources):
                if module not in facades and not _is_direct_access(module, node.attr, definitions, documented):
                    violations.append((source, node.lineno, module, node.attr))
    messages = [
        f"{source.relative_to(REPO_ROOT)}:{line}: {name} is not defined in {module}"
        for source, line, module, name in sorted(set(violations))
    ]
    assert not messages, "Import symbols from their defining modules:\n" + "\n".join(messages)
