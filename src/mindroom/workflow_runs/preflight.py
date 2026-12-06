"""Conservative diagnostics for direct imports of the workflow SDK, without executing source."""

from __future__ import annotations

import ast
import symtable
from difflib import get_close_matches
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["preflight_sdk_issues"]

_SHARED = frozenset(
    {
        "agent_name",
        "model",
        "system_prompt",
        "tools",
        "skills",
        "knowledge",
        "profile",
        "minimal",
        "output_path",
        "dedicated_worker",
        "resource_profile",
        "sandbox",
        "mount_dir",
        "mount_read_only",
    },
)
_AGENT_ALIASES = {"agent_name": "agent", "system_prompt": "system", "output_path": "mindroom_output_path"}
# Kept as module-level tables so tests can check SDK signature parity.
_ALIASES = {"agent": {"task": "prompt", **_AGENT_ALIASES}, "spawn": _AGENT_ALIASES}
_OPTIONS = {
    "agent": _SHARED | {"task", "title", "name", "schema", "timeout", *_ALIASES["agent"].values()},
    "spawn": _SHARED | {"name", "title", *_ALIASES["spawn"].values()},
    "foreach": frozenset({"items", "fn", "max_concurrent", "name", "item_label"}),
    "parallel": frozenset({"fns", "max_concurrent", "name"}),
    "shell": frozenset(
        {
            "command",
            "timeout",
            "tail",
            "cached",
            "worker",
            "resource_profile",
            "sandbox",
            "mount_dir",
            "mount_read_only",
            "workdir",
            "name",
        },
    ),
}
_EAGER = _OPTIONS.keys() | {"tool", "run"}
_POSITIONAL = {"agent": {"task", "prompt"}, "spawn": {"name", "title"}}
_SDK = "mindroom.workflow"
_EAGER_HINT = "Wrap each branch in lambda: ... (e.g. parallel([lambda: agent(...), ...])) or use foreach(items, fn)."
_LOOP_HINT = "Parallel branches capture a loop variable. Use foreach(items, lambda x: ...)."


def _position(node: ast.expr | ast.stmt) -> tuple[int, int]:
    return node.lineno, node.col_offset


def _argument_names(args: ast.arguments) -> list[str]:
    return [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a is not None]


def _type_parameter_names(params: Sequence[ast.type_param]) -> list[str]:
    return [p.name for p in params if isinstance(p, (ast.TypeVar, ast.TypeVarTuple, ast.ParamSpec))]


def _defaults(args: ast.arguments) -> list[ast.expr]:
    return [*args.defaults, *(d for d in args.kw_defaults if d is not None)]


def _target_names(target: ast.expr) -> set[str]:
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


class _Bindings(ast.NodeVisitor):
    """Only an unconditional, unique import in a scope's body is evidence of an SDK binding."""

    def __init__(self, body: Sequence[ast.AST], names: Sequence[str], *, class_scope: bool = False) -> None:
        self.names: dict[str, tuple[str, tuple[int, int]] | None] = dict.fromkeys(names)
        self.direct = {id(node) for node in body}
        self.class_scope = class_scope
        for node in body:
            self.visit(node)

    def _import(self, name: str, path: str, node: ast.Import | ast.ImportFrom) -> None:
        direct = id(node) in self.direct and name not in self.names
        self.names[name] = (path, _position(node)) if direct else None

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            package = alias.name.partition(".")[0]
            path = (alias.name if alias.asname else package) if alias.name == _SDK else ""
            self._import(alias.asname or package, path, node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            path = f"{node.module}.{alias.name}" if not node.level else ""
            self._import(alias.asname or alias.name, path, node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names[node.id] = None

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.names[node.name] = None
        for expr in (*node.decorator_list, *_defaults(node.args)):
            self.visit(expr)

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815 - ast.NodeVisitor dispatch names

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names[node.name] = None
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expr in _defaults(node.args):
            self.visit(expr)

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        self.names.update(dict.fromkeys(node.names))

    visit_Nonlocal = visit_Global  # noqa: N815 - ast.NodeVisitor dispatch names

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.names[node.name] = None
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs | ast.MatchStar) -> None:
        if node.name:
            self.names[node.name] = None
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs  # noqa: N815 - ast.NodeVisitor dispatch names

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest:
            self.names[node.rest] = None
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        # Comprehension targets have their own scope, but walrus targets bind outside it.
        for child in ast.walk(node):
            if isinstance(child, ast.NamedExpr):
                self.visit(child.target)

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp  # noqa: N815 - ast.NodeVisitor dispatch names


def _captures_loop_variable(comp: ast.ListComp | ast.GeneratorExp) -> bool:
    if not isinstance(fn := comp.elt, ast.Lambda):
        return False
    names = set().union(*(_target_names(gen.target) for gen in comp.generators))
    if not names:
        return False
    # Binding the loop names outside the lambda lets symtable distinguish free names from parameters/defaults.
    source = f"def scope():\n    {' = '.join(sorted(names))} = None\n    return {ast.unparse(fn)}"
    try:
        root = symtable.symtable(source, "<parallel branch>", "exec")
    except SyntaxError:
        return False
    scope = root.get_children()[0]
    branch = scope.get_children()[-1]
    return isinstance(branch, symtable.Function) and not names.isdisjoint(branch.get_frees())


class _Check(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scopes: list[_Bindings] = []
        self.issues: list[tuple[tuple[int, int], str]] = []

    def _scope(self, body: Sequence[ast.AST], names: Sequence[str] = (), *, class_scope: bool = False) -> None:
        self.scopes.append(_Bindings(body, names, class_scope=class_scope))
        for node in body:
            self.visit(node)
        self.scopes.pop()

    def visit_Module(self, node: ast.Module) -> None:
        self._scope(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expr in (*node.decorator_list, *_defaults(node.args)):
            self.visit(expr)
        self._scope(node.body, [*_argument_names(node.args), *_type_parameter_names(node.type_params)])

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815 - ast.NodeVisitor dispatch names

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)
        self._scope(node.body, _type_parameter_names(node.type_params), class_scope=True)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expr in _defaults(node.args):
            self.visit(expr)
        self._scope([node.body], _argument_names(node.args))

    def visit_ListComp(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        first, *rest = node.generators
        self.visit(first.iter)
        names = [name for gen in node.generators for name in _target_names(gen.target)]
        values = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        self._scope([*first.ifs, *rest, *values], names)

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp  # noqa: N815 - ast.NodeVisitor dispatch names

    def _path(self, expr: ast.expr) -> str:
        if isinstance(expr, ast.Attribute) and (owner := self._path(expr.value)):
            return f"{owner}.{expr.attr}"
        if isinstance(expr, ast.Name):
            for index, scope in enumerate(reversed(self.scopes)):
                if index and scope.class_scope:
                    continue
                if "*" in scope.names:
                    break
                if expr.id in scope.names:
                    binding = scope.names[expr.id]
                    return binding[0] if binding is not None and binding[1] < _position(expr) else ""
        return ""

    def _sdk_name(self, expr: ast.expr) -> str:
        path = self._path(expr)
        return path.removeprefix(f"{_SDK}.") if path.startswith(f"{_SDK}.") else ""

    def _issue(self, node: ast.expr, message: str) -> None:
        self.issues.append((_position(node), message))

    def _options(self, node: ast.Call, name: str, keys: set[str]) -> None:
        allowed = _OPTIONS[name]
        for key in sorted(keys - allowed):
            guess = get_close_matches(key, sorted(allowed), n=1)
            hint = f" Did you mean {guess[0]}?" if guess else ""
            self._issue(node, f"{name}(): unknown option {key!r}.{hint}")
        pairs = {"name": "title"} if name == "spawn" else {}
        for canonical, alias in (_ALIASES.get(name, {}) | pairs).items():
            if {canonical, alias} <= keys:
                self._issue(node, f"{name}(): pass only {canonical!r}, not both {canonical!r} and {alias!r}.")
        if node.args and not isinstance(node.args[0], ast.Starred):
            for key in sorted(keys & _POSITIONAL.get(name, set())):
                self._issue(node, f"{name}(): remove {key}=; the first positional argument already supplies it.")

    def visit_Call(self, node: ast.Call) -> None:
        name = self._sdk_name(node.func)
        keys = {k.arg for k in node.keywords if k.arg is not None}
        if name in _OPTIONS and len(keys) == len(node.keywords):
            self._options(node, name, keys)
            if name == "parallel":
                for branch in (*node.args, *(k.value for k in node.keywords if k.arg == "fns")):
                    if isinstance(branch, (ast.ListComp, ast.GeneratorExp)) and _captures_loop_variable(branch):
                        self._issue(branch.elt, _LOOP_HINT)
                    for item in branch.elts if isinstance(branch, (ast.List, ast.Tuple)) else (branch,):
                        if isinstance(item, ast.Call) and (
                            self._sdk_name(item.func) in _EAGER
                            or (isinstance(item.func, ast.Attribute) and item.func.attr == "ask")
                        ):
                            self._issue(item, _EAGER_HINT)
        self.generic_visit(node)


def preflight_sdk_issues(tree: ast.Module) -> list[str]:
    """Return all statically evident SDK mistakes in source order."""
    check = _Check()
    check.visit(tree)
    return [f"Line {line}, column {col + 1}: {text}" for (line, col), text in sorted(check.issues, key=lambda i: i[0])]
