"""AST helpers for resolving module imports and lexical bindings in the re-export ratchet."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator
    from pathlib import Path

# These nodes introduce their own local bindings, even when nested in a conditional.
_NESTED_SCOPES = (
    ast.FunctionDef
    | ast.AsyncFunctionDef
    | ast.ClassDef
    | ast.Lambda
    | ast.ListComp
    | ast.SetComp
    | ast.DictComp
    | ast.GeneratorExp
)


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
        elif not isinstance(node, _NESTED_SCOPES):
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


def _scope_parts(node: ast.AST) -> tuple[list[ast.AST], list[ast.AST], set[str]]:
    """Separate a nested body's bindings from expressions evaluated in its enclosing scope."""
    match node:
        case ast.FunctionDef(args=args, body=body) | ast.AsyncFunctionDef(args=args, body=body):
            inner = list(body)
        case ast.Lambda(args=args, body=expression):
            inner = [expression]
        case ast.ClassDef(body=body):
            return [child for child in ast.iter_child_nodes(node) if child not in body], list(body), set()
        case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
            first, *rest = node.generators
            value = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            return [first.iter], [first.target, *first.ifs, *rest, *value], set()
        case _:
            msg = f"Not a nested scope: {type(node).__name__}"
            raise TypeError(msg)
    parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return (
        [child for child in ast.iter_child_nodes(node) if child not in inner],
        inner,
        {arg.arg for arg in parameters if arg is not None},
    )


def module_aliases(
    nodes: list[ast.AST],
    package: str | None,
    modules: Collection[str],
) -> tuple[dict[str, str], set[str]]:
    """Find module imports and other local bindings that can shadow an outer import."""
    aliases = {}
    shadowed = set()
    for node in nodes:
        match node:
            case ast.Import(names=names):
                for alias in names:
                    target = alias.name if alias.asname else alias.name.split(".", 1)[0]
                    if target in modules:
                        aliases[alias.asname or target] = target
                    else:
                        shadowed.add(alias.asname or target)
            case ast.ImportFrom(names=names):
                origin = import_source(node, package)
                for alias in names:
                    if (target := f"{origin}.{alias.name}") in modules:
                        aliases[alias.asname or alias.name] = target
                    else:
                        shadowed.add(alias.asname or alias.name)
            case (
                ast.Name(id=name, ctx=ast.Store() | ast.Del())
                | ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
                | ast.ExceptHandler(name=str() as name)
                | ast.MatchAs(name=str() as name)
                | ast.MatchStar(name=str() as name)
                | ast.MatchMapping(rest=str() as name)
            ):
                shadowed.add(name)
    return aliases, shadowed


def module_attribute_reads(
    tree: ast.Module,
    package: str | None,
    modules: Collection[str],
) -> Iterator[tuple[ast.Attribute, str]]:
    """Resolve attribute loads through unambiguous lexical module aliases, not variable values."""

    def visit(
        pending: list[ast.AST],
        enclosing: dict[str, str],
        parameters: set[str],
        *,
        class_body: bool = False,
    ) -> Iterator[tuple[ast.Attribute, str]]:
        nodes = []
        children = []
        while pending:
            node = pending.pop()
            nodes.append(node)
            if isinstance(node, _NESTED_SCOPES):
                outer, inner, names = _scope_parts(node)
                pending.extend(outer)
                children.append((node, inner, names))
            else:
                pending.extend(ast.iter_child_nodes(node))
        aliases, shadowed = module_aliases(nodes, package, modules)
        hidden = shadowed | parameters
        visible = {name: binding for name, binding in (enclosing | aliases).items() if name not in hidden}
        for node in nodes:
            if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load):
                continue
            if (path := access_path(node.value)) and path[0] in visible:
                target = ".".join((visible[path[0]], *path[1:]))
                if target in modules:
                    yield node, target
        for node, inner, names in children:
            closure = enclosing if class_body else visible  # Nested scopes do not close over class attributes.
            yield from visit(inner, closure, names, class_body=isinstance(node, ast.ClassDef))

    yield from visit(list(tree.body), {}, set())


def module_bindings(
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


def listed_reexports(
    nodes: list[ast.AST],
    source: str,
    modules: Collection[str] = (),
    package: str | None = None,
) -> set[str]:
    """Find imported names and their aliases in literal module-scope `__all__` lists."""
    defined, imported = module_bindings(nodes, modules, package)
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
