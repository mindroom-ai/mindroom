"""Ratchet Tach coverage and keep the exact module graph acyclic.

Tach checks each import as made by the nearest declared module that contains the importing file, and it has no exact
mode for `visibility`, so an entry naming an undeclared module matches nothing.
A grant to a declared module whose `depends_on` lacks the granting module pre-approves an import that no code makes,
because `exact = true` keeps every `depends_on` list equal to the module's runtime imports.
This test fails on both, so a module's `visibility` list names exactly the declared modules that import it.
Tach likewise ignores an `[[interfaces]]` block whose `from` names an undeclared module, so the tests also require a declared one.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

TACH_CONFIG = Path(__file__).resolve().parents[1] / "tach.toml"
MINDROOM_SOURCE = TACH_CONFIG.parent / "src" / "mindroom"

INTENTIONALLY_BUNDLED_PACKAGES = frozenset(
    {
        "mindroom.agent_loop",
        "mindroom.call_transcripts",
        "mindroom.egress",
        "mindroom.egress_broker",
        "mindroom.event_journal",
        "mindroom.llm",
        "mindroom.providers.claude_code",
        "mindroom.providers.gemini",
        "mindroom.providers.openai",
        "mindroom.providers.pipeline",
        "mindroom.report_publishing",
        "mindroom.teams",
    },
)
UNDECLARED_INIT_ALLOWLIST = frozenset(
    {
        "mindroom",  # Declaring the root would catch all otherwise undeclared modules.
        "mindroom.tools",  # Built-in tool registration manifest, imported lazily by the tool registry.
    },
)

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


def _module_scope(tree: ast.Module) -> list[ast.AST]:
    """Include conditional imports and definitions, but not bindings in nested scopes."""
    pending: list[ast.AST] = [tree]
    nodes = []
    while pending:
        node = pending.pop()
        nodes.append(node)
        if isinstance(node, ast.AnnAssign) and node.value is None:
            pending.append(node.annotation)  # A bare annotation does not bind its target.
        elif not isinstance(
            node,
            ast.FunctionDef
            | ast.AsyncFunctionDef
            | ast.ClassDef
            | ast.Lambda
            | ast.ListComp
            | ast.SetComp
            | ast.DictComp
            | ast.GeneratorExp,
        ):
            pending.extend(ast.iter_child_nodes(node))
    return nodes


def _listed_reexports(tree: ast.Module, source: str) -> set[str]:
    """Find imported names and their aliases in literal module-scope `__all__` lists."""
    imported = set()
    defined = set()
    assignments: list[tuple[str, str]] = []
    exports = set()
    export_targets = set()
    export_mentions = set()
    for node in _module_scope(tree):
        match node:
            case ast.Import(names=names):
                imported.update(alias.asname or alias.name.split(".", 1)[0] for alias in names)
            case ast.ImportFrom(names=names):
                imported.update(alias.asname or alias.name for alias in names)
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                defined.add(name)
            case ast.Name(id="__all__"):
                export_mentions.add(node)
            case ast.Name(id=name, ctx=ast.Store()):
                defined.add(name)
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
            case ast.Assign(value=ast.Name(id=original)) | ast.AnnAssign(value=ast.Name(id=original)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                assignments.extend((target.id, original) for target in targets if isinstance(target, ast.Name))
    assert export_mentions == export_targets, f"{source}: keep __all__ as an explicit list of exported names"
    aliases: set[str] = set()
    while new := {alias for alias, name in assignments if name in imported or name in aliases} - aliases:
        aliases.update(new)
    return exports & (aliases | ((exports if "*" in imported else imported) - defined))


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
    assert _listed_reexports(tree, "<example>") == {"Imported", "Alias", "AnnotatedAlias", "ChainedAlias"}


def test_only_sdk_facades_reexport_imported_names() -> None:
    """Internal callers must import from the defining module; SDK exceptions must remain in use."""
    violations = []
    active_facades = set()
    documented_reexports = {}
    for source in sorted(MINDROOM_SOURCE.rglob("*.py")):
        name = source.relative_to(MINDROOM_SOURCE).as_posix()
        tree = ast.parse(source.read_bytes(), filename=name)
        listed = _listed_reexports(tree, name)
        if name in SDK_FACADES:
            if listed or any(
                alias.name == alias.asname
                for node in _module_scope(tree)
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


def _is_trivial_init(source: Path) -> bool:
    """Ignore only the module docstring, future imports and an empty export list."""
    tree = ast.parse(source.read_bytes(), filename=str(source))
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    for statement in body:
        match statement:
            case ast.ImportFrom(module="__future__", level=0):
                continue
            case ast.Assign(targets=[ast.Name(id="__all__")], value=ast.List(elts=[])):
                continue
            case _:
                return False
    return True


def test_all_mindroom_modules_are_governed_by_tach() -> None:
    """Require explicit coverage outside intentional bundles and initializer exceptions."""
    config = tomllib.loads(TACH_CONFIG.read_text(encoding="utf-8"))
    declared = {module["path"] for module in config["modules"]}
    modules = set()
    nontrivial_inits = set()
    for source in MINDROOM_SOURCE.rglob("*.py"):
        relative = source.relative_to(MINDROOM_SOURCE.parent)
        if source.name != "__init__.py":
            modules.add(".".join(relative.with_suffix("").parts))
        elif not _is_trivial_init(source):
            nontrivial_inits.add(".".join(relative.parent.parts))

    undeclared = modules - declared
    bundled = {
        package: {module for module in undeclared if module.startswith(f"{package}.")}
        for package in INTENTIONALLY_BUNDLED_PACKAGES
    }
    assert not (INTENTIONALLY_BUNDLED_PACKAGES - declared), "Every intentional bundle must itself be declared"
    empty_bundles = sorted(package for package, descendants in bundled.items() if not descendants)
    assert not empty_bundles, "Remove fully unbundled packages from INTENTIONALLY_BUNDLED_PACKAGES"
    uncovered = sorted(undeclared.difference(*bundled.values()))
    assert not uncovered, "Declare uncovered modules in tach.toml"

    stale_exceptions = sorted(UNDECLARED_INIT_ALLOWLIST - (nontrivial_inits - declared))
    assert not stale_exceptions, "Each initializer exception must still exist, be non-trivial, and be undeclared"
    uncovered_inits = sorted(nontrivial_inits - declared - UNDECLARED_INIT_ALLOWLIST)
    assert not uncovered_inits, "Declare uncovered non-trivial package initializers in tach.toml"


def test_tach_enforces_exact_and_acyclic_graph() -> None:
    """Keep exact edges and cycle rejection enabled in Tach itself."""
    config = tomllib.loads(TACH_CONFIG.read_text(encoding="utf-8"))
    assert config["exact"] is True
    assert config["forbid_circular_dependencies"] is True


def test_visibility_names_only_declared_importers() -> None:
    """Every module and interface `visibility` entry names a declared module that depends on the granting module."""
    config = tomllib.loads(TACH_CONFIG.read_text(encoding="utf-8"))
    depends_on = {module["path"]: set(module.get("depends_on", [])) for module in config["modules"]}
    grants = [({module["path"]}, module.get("visibility", [])) for module in config["modules"]]
    grants += [(set(interface["from"]), interface.get("visibility", [])) for interface in config["interfaces"]]
    stale = [
        f"{grantee} in the visibility of {', '.join(sorted(granting))}"
        for granting, visibility in grants
        for grantee in visibility
        if not depends_on.get(grantee, set()) & granting
    ]
    assert stale == [], "Each entry must name a declared module whose depends_on lists the granting module"


def test_interfaces_name_only_declared_modules() -> None:
    """Every interface `from` entry names a declared module, so no interface block is silently unenforced."""
    config = tomllib.loads(TACH_CONFIG.read_text(encoding="utf-8"))
    declared = {module["path"] for module in config["modules"]}
    undeclared = sorted({path for interface in config["interfaces"] for path in interface["from"]} - declared)
    assert undeclared == [], "Each interface must name a declared module; delete or redeclare these blocks"


def _strongly_connected_components(graph: dict[str, list[str]]) -> list[list[str]]:
    """Find the strongly connected components using Tarjan's algorithm."""
    indices: dict[str, int] = {}
    low_links: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def visit(module: str) -> None:
        # Only dependencies still on the stack can link back to this component.
        indices[module] = low_links[module] = len(indices)
        stack.append(module)
        on_stack.add(module)
        for dependency in graph[module]:
            if dependency not in indices:
                visit(dependency)
                low_links[module] = min(low_links[module], low_links[dependency])
            elif dependency in on_stack:
                low_links[module] = min(low_links[module], indices[dependency])

        if low_links[module] != indices[module]:
            return
        component = []
        while True:
            member = stack.pop()
            on_stack.remove(member)
            component.append(member)
            if member == module:
                break
        components.append(component)

    for module in graph:
        if module not in indices:
            visit(module)
    return components


def test_tach_module_graph_is_acyclic() -> None:
    """No strongly connected component may contain a dependency cycle, including self-dependencies."""
    config = tomllib.loads(TACH_CONFIG.read_text(encoding="utf-8"))
    graph = {module["path"]: module.get("depends_on", []) for module in config["modules"]}
    cycles = [
        sorted(component)
        for component in _strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]
    assert cycles == [], "Tach modules must form a directed acyclic graph"
