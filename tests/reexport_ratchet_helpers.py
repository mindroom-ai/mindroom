"""AST helpers for checking defining-module imports, exports, and Tach interfaces."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Sequence
    from pathlib import Path

# These nodes introduce their own local bindings, even when nested in a conditional.
_DEFINITIONS = {ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef}
_NESTED_SCOPES = {*_DEFINITIONS, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp}
_NAMED_BINDINGS = {*_DEFINITIONS, ast.ExceptHandler, ast.MatchAs, ast.MatchStar}
_IMPORTS = {ast.Import, ast.ImportFrom}
_LEAVES = {ast.Constant, str, type(None)}  # Global/nonlocal names and missing dict keys or keyword defaults.

type _ChildScope = tuple[ast.AST, Sequence[ast.AST], set[str]]


def owning_module(name: str, declared: set[str]) -> str | None:
    """Return the nearest declared Tach module that contains a source module."""
    while name:
        if name in declared:
            return name
        name = name.rpartition(".")[0]
    return None


def is_type_checking_guard(test: ast.expr) -> bool:
    """Recognize a bare or qualified TYPE_CHECKING guard."""
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def statement_nodes(
    body: Sequence[ast.stmt],
    *,
    descend_scopes: bool = False,
    runtime_only: bool = False,
) -> Iterator[ast.stmt]:
    """Walk statement suites without visiting expressions, optionally skipping type-only branches."""
    pending = list(body)
    while pending:
        node = pending.pop()
        yield node
        kind = type(node)
        if kind in (ast.If, ast.For, ast.AsyncFor, ast.While):
            if not (runtime_only and kind is ast.If and is_type_checking_guard(node.test)):
                pending.extend(node.body)
            pending.extend(node.orelse)
        elif kind in (ast.Try, ast.TryStar):
            pending.extend(node.body)
            for handler in node.handlers:
                pending.extend(handler.body)
            pending.extend(node.orelse)
            pending.extend(node.finalbody)
        elif kind is ast.Match:
            for case in node.cases:
                pending.extend(case.body)
        elif kind in (ast.With, ast.AsyncWith) or (descend_scopes and kind in _DEFINITIONS):
            pending.extend(node.body)


def mindroom_sources(source_root: Path) -> dict[str, Path]:
    """Index source files by their fully qualified module names."""
    return {
        ".".join(path.relative_to(source_root.parent).with_suffix("").parts).removesuffix(".__init__"): path
        for path in source_root.rglob("*.py")
    }


def source_package(source: Path, source_root: Path) -> str:
    """Return the package that resolves a source file's relative imports."""
    return ".".join(source.parent.relative_to(source_root.parent).parts)


def module_scope(tree: ast.Module) -> list[ast.AST]:
    """Include conditional imports and definitions, but not bindings in nested scopes."""
    pending: list[ast.AST] = [tree]
    nodes = []
    while pending:
        node = pending.pop()
        nodes.append(node)
        if isinstance(node, ast.AnnAssign) and node.value is None:
            pending.append(node.annotation)  # A bare annotation does not bind its target.
        elif type(node) not in _NESTED_SCOPES:
            pending.extend(ast.iter_child_nodes(node))
    return nodes


def access_path(value: ast.expr | None) -> tuple[str, ...]:
    """Return the dotted path of a name or attribute chain, or empty for a computed value."""
    parts = []
    while isinstance(value, ast.Attribute):
        parts.append(value.attr)
        value = value.value
    return (value.id, *reversed(parts)) if isinstance(value, ast.Name) else ()


def import_source(node: ast.ImportFrom, package: str | None) -> str:
    """Resolve relative imports when their containing package is known."""
    if not node.level:
        return node.module or ""
    return resolve_name("." * node.level + (node.module or ""), package) if package else ""


def import_bindings(node: ast.Import | ast.ImportFrom, package: str | None) -> Iterator[tuple[str, str]]:
    """Yield the local name and candidate module bound by each import alias."""
    if type(node) is ast.Import:
        for alias in node.names:
            target = alias.name if alias.asname else alias.name.split(".", 1)[0]
            yield alias.asname or target, target
    else:
        origin = import_source(node, package)
        for alias in node.names:
            yield alias.asname or alias.name, f"{origin}.{alias.name}"


def _parameter_names(args: ast.arguments) -> set[str]:
    parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return {arg.arg for arg in parameters if arg is not None}


def _scope_parts(node: ast.AST) -> tuple[list[ast.AST], Sequence[ast.AST], set[str]]:
    """Separate a nested body's bindings from expressions evaluated in its enclosing scope."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            outer: list[ast.AST] = [node.args, *node.decorator_list]
            if node.returns is not None:
                outer.append(node.returns)
            outer.extend(node.type_params)
            return outer, node.body, _parameter_names(node.args)
        case ast.Lambda(args=args, body=expression):
            return [args], [expression], _parameter_names(args)
        case ast.ClassDef():
            return [*node.bases, *node.keywords, *node.decorator_list, *node.type_params], node.body, set()
        case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
            first, *rest = node.generators
            value = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            return [first.iter], [first.target, *first.ifs, *rest, *value], set()
        case _:
            msg = f"Not a nested scope: {type(node).__name__}"
            raise TypeError(msg)


def module_aliases(
    nodes: list[ast.AST],
    package: str | None,
    modules: Collection[str],
) -> tuple[dict[str, str], set[str]]:
    """Find module imports and other local bindings that can shadow an outer import."""
    if not isinstance(modules, dict | set | frozenset):
        modules = set(modules)
    return _collect_bindings(nodes, package, modules)


def _collect_bindings(
    nodes: Iterable[ast.AST],
    package: str | None,
    modules: Collection[str],
) -> tuple[dict[str, str], set[str]]:
    aliases = {}
    shadowed = set()
    for node in nodes:
        kind = type(node)
        if kind in _IMPORTS:
            for name, target in import_bindings(node, package):
                if target in modules:
                    aliases[name] = target
                else:
                    shadowed.add(name)
        elif kind is ast.Name and type(node.ctx) in (ast.Store, ast.Del):
            shadowed.add(node.id)
        elif kind in _NAMED_BINDINGS and node.name is not None:
            shadowed.add(node.name)
        elif kind is ast.MatchMapping and node.rest is not None:
            shadowed.add(node.rest)
    return aliases, shadowed


def _scope_bindings(  # noqa: C901, PLR0912 -- One AST pass collects bindings, reads, and nested scopes.
    body: Sequence[ast.AST],
    children: list[_ChildScope],
    attr_loads: list[ast.Attribute],
) -> Iterator[ast.AST]:
    pending = list(body)
    while pending:
        node = pending.pop()
        kind = type(node)
        if kind is ast.Name:
            if type(node.ctx) is not ast.Load:
                yield node
        elif kind is ast.Attribute:
            pending.append(node.value)
            if type(node.ctx) is ast.Load:
                attr_loads.append(node)
        elif kind in _IMPORTS:
            yield node
        elif kind in _LEAVES:
            continue
        else:
            if kind in _NESTED_SCOPES:
                outer, inner, names = _scope_parts(node)
                pending.extend(outer)
                children.append((node, inner, names))
            else:
                for value in node.__dict__.values():
                    if type(value) is list:
                        pending.extend(value)
                    elif isinstance(value, ast.AST):
                        pending.append(value)
            if kind in _NAMED_BINDINGS or kind is ast.MatchMapping:
                yield node


def _visible_reads(
    attr_loads: list[ast.Attribute],
    visible: dict[str, str],
    modules: Collection[str],
) -> Iterator[tuple[ast.Attribute, str]]:
    for node in attr_loads:
        value = node.value
        if type(value) is ast.Name:
            if (target := visible.get(value.id)) is not None:
                yield node, target
        elif (path := access_path(value)) and (root := visible.get(path[0])) is not None:
            target = ".".join((root, *path[1:]))
            if target in modules:
                yield node, target


def module_attribute_reads(
    tree: ast.Module,
    package: str | None,
    modules: Collection[str],
) -> Iterator[tuple[ast.Attribute, str]]:
    """Resolve attribute loads through unambiguous lexical module aliases, not variable values."""
    modules = modules if isinstance(modules, dict | set | frozenset) else set(modules)

    def visit(
        body: Sequence[ast.AST],
        enclosing: dict[str, str],
        parameters: set[str],
        *,
        class_body: bool = False,
    ) -> Iterator[tuple[ast.Attribute, str]]:
        if not enclosing:
            # Only statement scopes can be visited without a closure. If there are no module imports
            # here, expressions cannot read a module, and only nested statement scopes can import one.
            statement_children = []
            for node in statement_nodes(cast("Sequence[ast.stmt]", body)):
                kind = type(node)
                if kind in _DEFINITIONS:
                    statement_children.append(node)
                elif kind in _IMPORTS and any(target in modules for _, target in import_bindings(node, package)):
                    break
            else:
                for child in statement_children:
                    class_scope = type(child) is ast.ClassDef
                    names = set() if class_scope else _parameter_names(child.args)
                    yield from visit(child.body, enclosing, names, class_body=class_scope)
                return

        children: list[_ChildScope] = []
        attr_loads: list[ast.Attribute] = []
        aliases, shadowed = _collect_bindings(_scope_bindings(body, children, attr_loads), package, modules)
        hidden = shadowed | parameters
        visible = {name: binding for name, binding in (enclosing | aliases).items() if name not in hidden}
        if visible:
            yield from _visible_reads(attr_loads, visible, modules)
        closure = enclosing if class_body else visible  # Nested scopes do not close over class attributes.
        for child, inner, names in children:
            if closure or type(child) in _DEFINITIONS:
                yield from visit(inner, closure, names, class_body=type(child) is ast.ClassDef)

    yield from visit(tree.body, {}, set())


def module_definitions(
    nodes: list[ast.AST],
    modules: Collection[str] = (),
    package: str | None = None,
) -> set[str]:
    """Return locally defined names, excluding imports and aliases of imports."""
    modules = modules if isinstance(modules, dict | set | frozenset) else set(modules)
    imported = set()
    mindroom_aliases = set()
    defined = set()
    assignments: list[tuple[str, str, bool]] = []
    for node in nodes:
        kind = type(node)
        if kind in _IMPORTS:
            for name, module in import_bindings(node, package):
                imported.add(name)
                if module in modules:
                    mindroom_aliases.add(name)
        elif kind in _DEFINITIONS:
            defined.add(node.name)
        elif kind is ast.Name and type(node.ctx) is ast.Store:
            defined.add(node.id)
        elif kind in (ast.Assign, ast.AnnAssign) and (path := access_path(node.value)):
            targets = node.targets if kind is ast.Assign else [node.target]
            assignments.extend((target.id, path[0], len(path) > 1) for target in targets if type(target) is ast.Name)
    aliases: set[str] = set()
    while True:
        bound = imported | aliases
        new = {alias for alias, root, attribute in assignments if root in (mindroom_aliases if attribute else bound)}
        if new <= aliases:
            break
        aliases.update(new)
        mindroom_aliases.update(alias for alias, root, _ in assignments if root in mindroom_aliases)
    return defined - aliases


def literal_exports(tree: ast.Module, *, required: bool = True) -> set[str]:
    """Read a literal `__all__`, treating an absent optional list as empty."""
    for statement in tree.body:
        match statement:
            case (
                ast.Assign(targets=[ast.Name(id="__all__")], value=value)
                | ast.AnnAssign(target=ast.Name(id="__all__"), value=ast.expr() as value)
            ):
                assert isinstance(value, ast.List | ast.Tuple), "__all__ must be a literal list or tuple"
                names = ast.literal_eval(value)
                assert all(isinstance(name, str) for name in names), "__all__ must contain only names"
                return set(names)
    assert not required, "Module must declare a literal __all__"
    return set()
