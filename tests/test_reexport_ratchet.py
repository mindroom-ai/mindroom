"""Check defining-module access outside `src/` and pin the hooks and memory facades.

`privata --no-reexports` and `[tool.privata.allow-reexports]` in `pyproject.toml`
cover re-exports and defining-module imports within `src/`.
"""

from __future__ import annotations

import ast
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

from tests.reexport_ratchet_helpers import (
    import_bindings,
    import_source,
    literal_exports,
    mindroom_sources,
    module_attribute_reads,
    module_definitions,
    module_scope,
    source_package,
    statement_nodes,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
MINDROOM_SOURCE = REPO_ROOT / "src" / "mindroom"

SDK_FACADES = ("mindroom.headless", "mindroom.plugin_api", "mindroom.plugin_http")


def test_hooks_facade_exposes_only_fleet_plugin_compat_symbols() -> None:
    """Pin the legacy public names independently of Privata's re-export policy."""
    source = MINDROOM_SOURCE / "hooks" / "__init__.py"
    assert literal_exports(ast.parse(source.read_bytes(), filename=str(source))) == {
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
        "def deleted():\n"
        "    del local\n"
        "    local.deleted\n"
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


def test_module_attribute_reads_separate_class_and_enclosing_bindings() -> None:
    """Class bindings affect the class suite, but methods close over the enclosing alias."""
    tree = ast.parse(
        dedent("""
        import mindroom.pkg.lib as lib
        @lib.class_decorator
        class Container[T: lib.class_bound](lib.base, metaclass=lib.meta):
            lib = object()
            lib.hidden_in_class
            from mindroom.pkg import lib as class_lib
            class_lib.class_read
            def method(self):
                lib.method_read
                class_lib.hidden_in_method
    """),
    )
    assert sorted(node.attr for node, _ in module_attribute_reads(tree, None, {"mindroom.pkg.lib"})) == [
        "base",
        "class_bound",
        "class_decorator",
        "class_read",
        "meta",
        "method_read",
    ]


def test_module_attribute_reads_visit_signatures_but_respect_local_captures() -> None:
    """Read signatures and the first comprehension iterable in the outer scope."""
    tree = ast.parse(
        dedent("""
        import mindroom.pkg.lib as lib
        @lib.decorator
        def f[T: lib.bound](lib: lib.annotation = lib.default) -> lib.result:
            lib.hidden_parameter
        (lambda lib=lib.lambda_default: lib.hidden_lambda_parameter)()
        [lib.hidden_comp_target for lib in lib.iterable]
        def handler():
            try:
                pass
            except ValueError as lib:
                lib.hidden_except
        def pattern(value):
            match value:
                case {"key": captured, **lib}:
                    lib.hidden_match
    """),
    )
    assert sorted(node.attr for node, _ in module_attribute_reads(tree, None, {"mindroom.pkg.lib"})) == [
        "annotation",
        "bound",
        "decorator",
        "default",
        "iterable",
        "lambda_default",
        "result",
    ]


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

    has_module_import = False
    for node in statement_nodes(tree.body, descend_scopes=True):
        kind = type(node)
        if kind is ast.ImportFrom and (module := import_source(node, None)) in definitions:
            for alias in node.names:
                if not allowed(module, alias.name):
                    yield alias.lineno, module, alias.name
        if not has_module_import and kind in (ast.Import, ast.ImportFrom):
            has_module_import = any(target in definitions for _, target in import_bindings(node, None))
    if has_module_import:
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


def test_indirect_accesses_in_nested_statement_suites_without_module_level_imports() -> None:
    """Descend into inactive scopes without exposing an import shadowed by a parameter."""
    tree = ast.parse(
        dedent("""\
        def outer():
            def inner(hidden):
                if condition:
                    try:
                        match value:
                            case 0:
                                import mindroom.pkg.lib as module
                                import mindroom.pkg.lib as hidden
                                module.indirect_read
                                hidden.skipped_read
                            case _:
                                from mindroom.pkg.lib import IndirectImport
                    except* Exception:
                        from mindroom.pkg.lib import HandlerImport
    """),
    )
    assert sorted(_indirect_symbol_accesses(tree, {"mindroom.pkg.lib": set()}, {})) == [
        (9, "mindroom.pkg.lib", "indirect_read"),
        (12, "mindroom.pkg.lib", "IndirectImport"),
        (14, "mindroom.pkg.lib", "HandlerImport"),
    ]


def test_non_src_mindroom_symbol_imports_use_defining_modules() -> None:
    """Outside `src/`, allow only definitions, submodules, and explicitly exported SDK names."""
    sources = mindroom_sources(MINDROOM_SOURCE)
    definitions = {}
    sdk_exports = {}
    for module, path in sources.items():
        tree = ast.parse(path.read_bytes(), filename=str(path))
        definitions[module] = module_definitions(module_scope(tree), sources, source_package(path, MINDROOM_SOURCE))
        if module in SDK_FACADES:
            sdk_exports[module] = literal_exports(tree)
    # The root exposes a lazy __version__ via __getattr__, not a module-scope assignment.
    definitions["mindroom"].add("__version__")
    assert sdk_exports.keys() == set(SDK_FACADES), "Each SDK facade must be present"

    violations = set()
    for tree_root in ("tests", "scripts", "evals", "cluster", "test_plugin"):
        for source in sorted((REPO_ROOT / tree_root).rglob("*.py")):
            raw = source.read_bytes()
            # Non-ASCII identifiers can normalize to "mindroom", and a coding cookie can change decoding.
            if raw.isascii() and b"mindroom" not in raw and b"coding" not in raw:
                continue
            tree = ast.parse(raw, filename=str(source))
            violations.update(
                (source, line, module, name)
                for line, module, name in _indirect_symbol_accesses(tree, definitions, sdk_exports)
            )
    messages = [
        f"{source.relative_to(REPO_ROOT)}:{line}: {name} is not defined in {module}"
        for source, line, module, name in sorted(violations)
    ]
    assert not messages, "Import symbols from their defining modules:\n" + "\n".join(messages)
