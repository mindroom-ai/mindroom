"""Plan CI pytest file selection and duration-balanced shards without importing the application."""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import math
import os
import re
import subprocess
import warnings
import zlib
from collections import defaultdict
from fnmatch import fnmatchcase
from importlib.util import resolve_name
from pathlib import Path, PurePosixPath
from types import CodeType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

_GLOBAL = {
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".github/workflows/pytest.yml",
    "tests/conftest.py",
    "scripts/testing/pytest_plan.py",
    "scripts/testing/pytest_probe.py",
    "hatch_build.py",
}
# Path patterns followed by their audited test consumers. Unlisted paths fail closed, including other skills.
_DOCS_CHECKS = """
    tests/test_docs_*.py tests/test_commands.py tests/test_extra_kwargs.py tests/test_operational_log_events.py
    tests/test_atlassian_oauth_provider.py tests/test_browser_tool.py tests/test_website_tool.py
    tests/test_plugin_agent_file_io.py tests/test_release_workflow.py tests/test_script_docs.py
    tests/test_tools_metadata.py tests/slack/test_manifest_docs.py
"""
_PATH_RULES = {
    "docs/*": _DOCS_CHECKS,
    "zensical.toml": _DOCS_CHECKS,
    "AGENTS.md": "tests/test_agents_md.py",
    "tach.toml": """
        tests/test_config_discovery.py tests/test_matrix_write_boundary.py tests/test_package_boundaries.py
        tests/test_tach_*.py tests/test_tool_system_facade_boundaries.py
    """,
    "frontend/*": """
        tests/test_hatch_build.py tests/test_mindroom_dockerfiles.py tests/test_tools_metadata.py
        tests/test_take_screenshot.py tests/test_config_schema.py tests/test_provider_limits.py tests/providers/test_registry.py
        tests/api/test_egress_credentials_api.py
    """,
    "macos/*": "tests/test_desktop_native_packaging.py tests/test_release_metadata_push.py tests/test_release_workflow.py",
    "saas-platform/*": """
        tests/test_mindroom_dockerfiles.py tests/test_release_workflow.py tests/test_update_api_keys_script.py
        tests/test_ci_workflow_permissions.py
    """,
    ".github/workflows/*": "tests/test_ci_*.py tests/test_release_*.py tests/test_desktop_native_packaging.py",
    "skills/mindroom-docs/*": """
        tests/test_skills.py tests/test_script_docs.py tests/test_skill_learning.py tests/test_cli_config.py
        tests/test_agent_system_prompt.py
    """,
}
_NON_TEST_MODULES = frozenset({"tests/test_helpers.py"})
_TESTS_314 = {
    "tests/test_tool_job_execution.py",
    "tests/test_tool_job_background_after.py",
    "tests/test_tool_hooks.py",
    "tests/test_tool_output_files.py",
}


def _files(root: Path, folder: str, pattern: str) -> set[str]:
    return {path.relative_to(root).as_posix() for path in (root / folder).rglob(pattern) if path.is_file()}


def discover_tests(root: Path) -> set[str]:
    """Match pytest's testpaths and python_files, except for known helper-only files."""
    return _files(root, "tests", "test_*.py") - _NON_TEST_MODULES


def _read_map(path: Path) -> dict:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if (
            data["schema_version"] == 2
            and data["python_version"] == "3.13"
            and data["files"]
            and all(
                all(
                    isinstance(row[key], list) and all(isinstance(edge, str) for edge in row[key])
                    for key in ("executed", "opened", "dirs")
                )
                and isinstance(row["spawns_subprocess"], bool)
                and math.isfinite(row["duration_s"])
                and row["duration_s"] >= 0
                and isinstance(row["test_count"], int)
                and row["test_count"] >= 0
                for row in data["files"].values()
            )
            and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", data["sha"])
        ):
            return data
    except (AttributeError, EOFError, KeyError, OSError, OverflowError, TypeError, ValueError, zlib.error):
        pass
    return {}


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.PIPE)


def _commit(root: Path, ref: str) -> str:
    return _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()


def _changed(root: Path, base: str, head: str) -> set[str]:
    fields = iter(os.fsdecode(_git(root, "diff", "--name-status", "-z", "-M", "-C", base, head, "--")).split("\0")[:-1])
    paths = set()
    for status in fields:
        path = next(fields)
        if not status.startswith("C"):
            paths.add(path)
        if status.startswith(("R", "C")):
            paths.add(next(fields))
    return paths


def _changes(root: Path, event: str, before: str, head: str, map_sha: str) -> set[str]:
    head = _commit(root, head)
    if head != _commit(root, "HEAD"):
        msg = "Diff head is not checked out"
        raise ValueError(msg)
    if event == "pull_request":
        parents = _git(root, "rev-list", "--parents", "-n", "1", head).decode().split()[1:]
        if len(parents) != 2:
            msg = "Pull request checkout is not a two-parent merge commit"
            raise ValueError(msg)
        base = _commit(root, f"{head}^1")
        _commit(root, f"{head}^2")
    else:
        base = _commit(root, before)
        _git(root, "merge-base", "--is-ancestor", base, head)
    _git(root, "merge-base", "--is-ancestor", map_sha, base)
    changed = _changed(root, base, head)
    return changed if map_sha == base else changed | _changed(root, map_sha, base)


def _module(path: str) -> str:
    return path.removeprefix("src/").removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def _module_prefixes(name: str, modules: dict[str, str], *, exclude: str = "") -> Iterator[tuple[str, str]]:
    while name:  # Importing a submodule also imports its parent packages.
        if (path := modules.get(name)) is not None and path != exclude:
            yield name, path
        name = name.rpartition(".")[0]


def _runtime_nodes(tree: ast.AST, *, track_function_scopes: bool = True) -> Iterator[tuple[ast.AST, bool]]:
    pending = [(tree, True)]
    while pending:
        node, top = pending.pop()
        match node:
            case ast.If(test=ast.Name(id="TYPE_CHECKING") | ast.Attribute(attr="TYPE_CHECKING"), orelse=orelse):
                pending.extend((child, top) for child in orelse)
            case ast.If(
                test=ast.Compare(
                    left=ast.Name(id="__name__"),
                    ops=[ast.Eq()],
                    comparators=[ast.Constant(value="__main__")],
                ),
                orelse=orelse,
            ):
                pending.extend((child, top) for child in orelse)
            case ast.FunctionDef() | ast.AsyncFunctionDef() if top and track_function_scopes:
                # Signatures and decorators execute outside the function; its body does not.
                yield node, top
                pending.extend((child, not isinstance(child, ast.stmt)) for child in ast.iter_child_nodes(node))
            case _:
                yield node, top
                if top:
                    pending.extend((child, True) for child in ast.iter_child_nodes(node))
                else:  # Only compound statement blocks can contain nested imports.
                    for field in ("body", "orelse", "finalbody", "handlers", "cases"):
                        if block := getattr(node, field, None):
                            pending.extend((child, False) for child in block)


_ATTRIBUTE_CALLS = {"getattr", "hasattr", "setattr", "delattr"}
_DOTTED_REF = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


def _string_module_refs(code: CodeType, modules: dict[str, str], roots: set[str], exclude: str) -> Iterator[str]:
    """Find dotted targets as folded by Python, without executing repository code."""
    pending: list[object] = [code]
    while pending:
        item = pending.pop()
        if isinstance(item, CodeType):
            pending.extend(item.co_consts)
        elif isinstance(item, (tuple, frozenset)):
            pending.extend(item)
        elif isinstance(item, str) and "." in item and item.partition(".")[0] in roots:
            target = item.partition(":")[0]
            if _DOTTED_REF.fullmatch(target):
                yield from (path for _, path in _module_prefixes(target, modules, exclude=exclude))


def _attribute_chain(expr: ast.expr) -> tuple[ast.expr, list[str]]:
    attrs = []
    while isinstance(expr, ast.Attribute):
        attrs.append(expr.attr)
        expr = expr.value
    return expr, attrs


def _record_module_access(
    bindings: set[str],
    attrs: list[str],
    member: str | None,
    modules: dict[str, str],
    requested: dict[str, set[str]],
) -> Iterator[str]:
    for bound in bindings:
        module = bound
        for attr in reversed(attrs):
            if module not in modules:
                break
            requested[module].add(attr)
            module = f"{module}.{attr}"
        if module not in modules:
            continue
        if member is None:
            yield modules[module]
        else:
            requested[module].add(member)


def _function_bindings(
    bindings: dict[str, set[str]],
    args: ast.arguments,
    local_imports: set[str],
) -> dict[str, set[str]]:
    # A parameter is not the imported module, unless a function can rebind it with an import.
    shadowed = {arg.arg for arg in ast.iter_child_nodes(args) if isinstance(arg, ast.arg)} - local_imports
    if shadowed.isdisjoint(bindings):
        return bindings
    return {name: targets for name, targets in bindings.items() if name not in shadowed}


def _module_reads(
    tree: ast.AST,
    bindings: dict[str, set[str]],
    modules: dict[str, str],
    requested: dict[str, set[str]],
    local_imports: set[str],
) -> set[str]:
    """Record qualified members and return modules passed around as opaque objects."""
    pending = [(tree, bindings)]
    opaque = set()
    while pending:
        node, scope = pending.pop()
        member = None
        match node:
            case ast.If(test=ast.Name(id="TYPE_CHECKING") | ast.Attribute(attr="TYPE_CHECKING"), orelse=orelse):
                pending.extend((child, scope) for child in orelse)
                continue
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                body_scope = _function_bindings(scope, node.args, local_imports)
                pending.extend(
                    (child, body_scope if isinstance(child, ast.stmt) or child is node.body else scope)
                    for child in ast.iter_child_nodes(node)
                )
                continue
            case ast.Call(
                func=ast.Name(id=op) | ast.Attribute(attr=op),
                args=[(ast.Name() | ast.Attribute()) as expr, ast.Constant(value=str(member)), *rest],
            ) if op in _ATTRIBUTE_CALLS or (op == "object" and isinstance(node.func, ast.Attribute)):
                pending.extend((child, scope) for child in (node.func, *rest, *node.keywords))
            case ast.Name() | ast.Attribute():
                expr = node
            case _:
                pending.extend((child, scope) for child in ast.iter_child_nodes(node))
                continue

        expr, attrs = _attribute_chain(expr)
        if not isinstance(expr, ast.Name):
            pending.append((expr, scope))
        elif isinstance(expr.ctx, ast.Load) and (bound := scope.get(expr.id)):
            opaque.update(_record_module_access(bound, attrs, member, modules, requested))
    return opaque


def _import_names(
    node: ast.Import | ast.ImportFrom,
    package: str,
    requested: dict[str, set[str]],
) -> Iterator[tuple[str, str, str]]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.partition(".")[0]
            yield alias.name, alias.asname or root, alias.name if alias.asname else root
            parent, _, member = alias.name.rpartition(".")
            while parent:
                requested[parent].add(member)
                parent, _, member = parent.rpartition(".")
        return
    try:
        base = resolve_name("." * node.level + (node.module or ""), package)
    except ImportError:
        return
    for alias in node.names:
        requested[base].add(alias.name)
        target = f"{base}.{alias.name}"
        yield target, alias.asname or alias.name, target


def _local_call_init(tree: ast.Module, calls: list[ast.expr]) -> tuple[set[str], set[ast.AST]]:
    """Follow module-local helpers that can run while the module is importing."""
    functions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    names, imports = set(), set()
    for target in calls:  # Append newly reachable calls; each local helper is scanned at most once.
        if isinstance(target, ast.Name) and (function := functions.pop(target.id, None)) is not None:
            for node, _ in _runtime_nodes(function, track_function_scopes=False):
                match node:
                    case ast.Name(id=name, ctx=ast.Load()):
                        names.add(name)
                    case ast.Call(func=func):
                        calls.append(func)
                    case ast.Import() | ast.ImportFrom():
                        imports.add(node)
    return names, imports


def _called_modules(
    calls: list[ast.expr],
    imports: list[tuple[str, str, str, bool]],
    modules: dict[str, str],
) -> set[str]:
    bindings: dict[str, set[str]] = defaultdict(set)
    for _, local, bound, top in imports:
        if top:
            bindings[local].add(bound)
    called = set()
    for func in calls:
        root, attrs = _attribute_chain(func)
        if isinstance(root, ast.Name):
            for bound in bindings.get(root.id, ()):
                name = ".".join((bound, *reversed(attrs)))
                if module := next(_module_prefixes(name, modules), None):
                    called.add(module[1])
    return called


def _imports(
    tree: ast.Module,
    package: str,
    modules: dict[str, str],
    requested: dict[str, set[str]],
) -> tuple[list[tuple[str, str, str, bool]], set[str], set[str], set[str]]:
    import_nodes = []
    used = set()
    top_calls: list[ast.expr] = []
    for node, top in _runtime_nodes(tree):
        match node:
            case ast.Import() | ast.ImportFrom():
                import_nodes.append((node, top))
            case ast.Name(id=name, ctx=ast.Load()) if top:
                used.add(name)
            case ast.Call() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() if top:
                # Explicit decorator calls are also visited as their own Call nodes.
                targets = (node.func,) if isinstance(node, ast.Call) else node.decorator_list
                top_calls.extend(target for target in targets if not isinstance(target, ast.Call))
            case (
                ast.Assign(targets=[ast.Name(id="__all__")], value=value)
                | ast.AugAssign(target=ast.Name(id="__all__"), value=value)
                | ast.AnnAssign(target=ast.Name(id="__all__"), value=value)
            ) if top and value is not None:
                used.update(
                    n.value for n in ast.walk(value) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                )
    init_loads, init_imports = _local_call_init(tree, top_calls)
    used.update(init_loads)
    imports = []
    bindings: dict[str, set[str]] = defaultdict(set)
    local_imports: set[str] = set()
    for node, top in import_nodes:
        for target, local, bound in _import_names(node, package, requested):
            imports.append((target, local, bound, top or node in init_imports))
            if local != "*" and bound in modules:
                bindings[local].add(bound)
                if not top:
                    local_imports.add(local)
    opaque = _module_reads(tree, bindings, modules, requested, local_imports) if bindings else set()
    return imports, used, opaque, _called_modules(top_calls, imports, modules)


def _propagate_module_readers(
    bindings: dict[str, list[tuple[str, str]]],
    requested: dict[str, set[str]],
    dynamic: dict[str, set[str]],
) -> None:
    for path, exports in bindings.items():
        module = _module(path)
        for local, dependency in exports:
            if f"{module}.{local}" != _module(dependency) and not requested[module].isdisjoint((local, "*")):
                dynamic[dependency].add(path)  # A requested alias has no physical module to resolve.

    pending = set(dynamic)
    while pending:
        path = pending.pop()
        readers = dynamic[path]
        for _, dependency in bindings.get(path, ()):
            if not readers <= dynamic[dependency]:
                dynamic[dependency].update(readers)
                pending.add(dependency)


def _parse_python(source: bytes, path: str) -> tuple[ast.Module, CodeType]:
    try:
        tree = ast.parse(source, filename=path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            code = compile(tree, path, "exec", dont_inherit=True)
    except (SyntaxError, ValueError) as exc:
        msg = f"Cannot parse Python file {path!r}"
        raise ValueError(msg) from exc
    return tree, code


def _importers(root: Path, paths: set[str]) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    existing = _files(root, "src", "*.py") | _files(root, "tests", "*.py")
    modules = {_module(path): path for path in (*sorted(paths), *sorted(existing))}
    top_packages = {name.partition(".")[0] for name in modules}
    requested: dict[str, set[str]] = defaultdict(set)
    runtime: dict[str, set[str]] = defaultdict(set)
    top_callers: dict[str, set[str]] = defaultdict(set)
    dynamic: dict[str, set[str]] = defaultdict(set)
    bindings: dict[str, list[tuple[str, str]]] = defaultdict(list)
    exposed: dict[str, set[tuple[str, str, bool]]] = defaultdict(set)
    for path in existing:
        module = _module(path)
        package = path.endswith("/__init__.py")
        parent = module if package else module.rpartition(".")[0]
        tree, code = _parse_python((root / path).read_bytes(), path)
        imports, used, opaque, callees = _imports(tree, parent, modules, requested)
        for dependency in _string_module_refs(code, modules, top_packages, path):
            runtime[dependency].add(path)
        for dependency in callees - {path}:
            top_callers[dependency].add(path)
        for dependency in opaque:
            dynamic[dependency].add(path)
        for imported, local, bound, top in imports:
            for target, dependency in _module_prefixes(imported, modules, exclude=path):
                runtime[dependency].add(path)
                if top:
                    # Defer implicit re-exports until all import requests are known.
                    exposed[dependency].add((path, local, package or local == "*" or local in used))
                    if local != "*" and target in (imported, bound):
                        bindings[path].append((local, dependency))
    _propagate_module_readers(bindings, requested, dynamic)
    module_level = {}
    for target, edges in exposed.items():
        exported = {
            path for path, local, explicit in edges if explicit or not requested[_module(path)].isdisjoint((local, "*"))
        }
        # Only the files using this module opaquely depend on all its re-exports.
        readers = {reader for path, _, _ in edges for reader in dynamic.get(path, ())}
        runtime[target].update(readers)
        module_level[target] = exported | readers
    return runtime, module_level, top_callers


def _python_tests(root: Path, paths: set[str], tests: set[str], reverse: dict[str, set[str]]) -> dict[str, set[str]]:
    """Follow module values and initializer calls, expanding ordinary runtime consumers by one hop."""
    runtime, module_level, top_callers = _importers(root, paths)
    matched = {}
    for path in paths:
        pending, seen, consumers = [(path, False)], set(), set()
        while pending:
            edge = pending.pop()
            if edge in seen:
                continue
            seen.add(edge)
            module, via_call = edge
            if module in tests:
                consumers.add(module)
            consumers.update(reverse.get(module, ()))
            importers = runtime.get(module, set())
            consumers.update(importers & tests, *(reverse.get(p, ()) for p in importers))
            pending.extend((p, via_call) for p in module_level.get(module, ()))
            # Cross a runtime edge only to seed initializer calls, including through re-exports.
            callees = {module} if via_call else importers - tests
            if not via_call:
                reexports = list(callees)
                while reexports:
                    new = module_level.get(reexports.pop(), set()).difference(callees, tests)
                    callees.update(new)
                    reexports.extend(new)
            for callee in callees:
                pending.extend((caller, True) for caller in top_callers.get(callee, ()))
        matched[path] = consumers
    return matched


def _reverse(files: dict, mapped: set[str], field: str) -> dict[str, set[str]]:
    reverse: dict[str, set[str]] = defaultdict(set)
    for test in mapped:
        for path in files[test][field]:
            reverse[path].add(test)
    return reverse


def _select(root: Path, changed: set[str], tests: set[str], files: dict) -> tuple[set[str], str]:
    selected = (tests - files.keys()) | (tests & changed)
    mapped = tests & files.keys()
    reverse_exec = _reverse(files, mapped, "executed")
    reverse_opened = _reverse(files, mapped, "opened")
    dir_watchers = _reverse(files, mapped, "dirs")
    python_paths = set()
    for path in sorted(changed):
        selected.update(reverse_opened.get(path, ()))
        selected.update(*(dir_watchers.get(parent.as_posix(), ()) for parent in PurePosixPath(path).parents))
        if path.startswith(("src/", "tests/")) and path.endswith(".py"):
            python_paths.add(path)
        elif rule := next(
            (rule for pattern, rule in _PATH_RULES.items() if fnmatchcase(path, pattern)),
            None,
        ):
            selected.update(test for test in tests if any(fnmatchcase(test, pattern) for pattern in rule.split()))
        else:
            return tests, f"No audited rule for {path!r}"
    if python_paths:
        # A deleted cached test is not a helper, but its consumers still need to run.
        non_test_python = {path for path in python_paths - tests if path not in files or (root / path).is_file()}
        for path, consumers in sorted(_python_tests(root, python_paths, tests, reverse_exec).items()):
            if not consumers and path in non_test_python:
                return tests, f"No tracked test consumers for Python file {path!r}"
            selected.update(consumers)
        # A child process can load runnable test modules as well as source and helpers.
        selected.update(test for test in mapped if files[test]["spawns_subprocess"])
    return selected, "TIA dependency edges and audited path rules" if selected else "No affected test files"


def _selection(root: Path, args: argparse.Namespace, tests: set[str], data: dict) -> tuple[str, str, set[str]]:
    if args.force_full or args.event == "workflow_dispatch":
        return "full", "Full suite requested", tests
    if not data:
        return "full", "Missing or invalid Python 3.13 TIA map", tests
    try:
        changed = _changes(root, args.event, args.before, args.head, data["sha"])
        if invalidators := (changed & _GLOBAL) | {p for p in changed if fnmatchcase(p, "tests/*/conftest.py")}:
            return "full", f"Global invalidator {min(invalidators)!r}", tests
        selected, reason = _select(root, changed, tests, data["files"])
    except ValueError as exc:
        reason = str(exc)
    except subprocess.CalledProcessError:
        reason = "Cannot verify the diff base or TIA map ancestry"
    else:
        if selected and args.event == "push":
            return "full", f"Main push runs the full suite ({reason})", tests
        return ("skip" if not selected else "full" if selected == tests else "tia"), reason, selected
    return "full", reason, tests


def _pack(ordered: list[str], weights: dict[str, float], count: int) -> tuple[list[list[str]], list[float]]:
    shards: list[list[str]] = [[] for _ in range(count)]
    loads = [0.0] * count
    for path in ordered:
        index = loads.index(min(loads))
        shards[index].append(path)
        loads[index] += weights[path]
    return shards, loads


def pack_shards(selected: set[str], tests: set[str], files: dict) -> tuple[dict, float, int]:
    """Minimize rounded billed vCPU-minutes subject to the 178 s wall-clock target."""
    if not selected:
        return {"include": []}, 0.0, 0
    known = sorted(row["duration_s"] for row in files.values() if row["duration_s"] > 0)
    fallback = known[math.ceil(0.75 * len(known)) - 1] if known else 1.0
    weights = {test: files.get(test, {}).get("duration_s", 0) or fallback for test in tests}
    try:
        total = math.fsum(weights.values())
    except OverflowError:
        total = 0.0
    if not math.isfinite(total) or total <= 0:
        weights = dict.fromkeys(tests, 1.0)
        total = len(tests)
    ordered = sorted(selected, key=lambda path: (-weights[path], path))
    candidates = []
    for count in range(1, min(6, len(ordered)) + 1):
        shards, loads = _pack(ordered, weights, count)
        for cores, multiplier in ((4, 2.5), (8, 1.6), (16, 1.0)):
            # 834 is the measured full-suite pytest time across 16-vCPU shards.
            walls = [35 + load / total * 834 * multiplier for load in loads]
            candidates.append((sum(cores * math.ceil(wall / 60) for wall in walls), max(walls), count, cores, shards))
    cost, wall, count, cores, shards = min((row for row in candidates if row[1] <= 178), default=candidates[-1])
    matrix = {
        "include": [
            {"shard": f"{index}/{count}", "shard_index": index, "tier": f"{cores}vcpu", "files": sorted(paths)}
            for index, paths in enumerate(shards, 1)
        ],
    }
    return matrix, wall, cost


def main() -> None:
    """Write job outputs and a human-readable GitHub Actions step summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", choices=("pull_request", "push", "workflow_dispatch"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--tia-map", type=Path, default=Path(".mindroom-ci/tia-map.json.gz"))
    parser.add_argument("--before", default="")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument(
        "--force-full",
        action="store_true",
        default=os.environ.get("MINDROOM_FORCE_FULL_PYTEST") == "true",
    )
    parser.add_argument("--output-github", type=Path)
    parser.add_argument("--summary-file", type=Path)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    tests = discover_tests(root)
    if not tests:
        parser.error("No runnable test files found")
    data = _read_map(root / args.tia_map)
    mode, reason, selected = _selection(root, args, tests, data)
    matrix, wall, cost = pack_shards(selected, tests, data.get("files", {}))
    encoded = json.dumps(matrix, separators=(",", ":"))
    if len(encoded.encode("utf-16-le")) >= 500_000:
        parser.error("Pytest shard matrix exceeds the 500,000 UTF-16 byte budget")
    shards = matrix["include"]
    if any(len(json.dumps(shard["files"], separators=(",", ":")).encode()) >= 100_000 for shard in shards):
        parser.error("Pytest shard file list exceeds the 100,000 byte budget")
    run = "true" if selected else "false"
    run_314 = "true" if mode == "full" or _TESTS_314 - tests or selected & _TESTS_314 else "false"
    publish = "true" if mode == "full" and args.event == "push" else "false"
    output = (
        f"mode={mode}\nreason={reason}\nrun_313={run}\nrun_314={run_314}\npublish_map={publish}\n"
        f"shard_total={len(shards)}\nmatrix={encoded}\n"
    )
    if args.output_github:
        with args.output_github.open("a", encoding="utf-8") as stream:
            stream.write(output)
    else:
        print(output, end="")
    if args.summary_file:
        tier = shards[0]["tier"] if shards else "—"
        with args.summary_file.open("a", encoding="utf-8") as stream:
            stream.write(
                f"### Pytest plan: {mode}\n\n{reason}\n\n"
                f"- Test files: **{len(selected)}/{len(tests)}**\n- Shards: **{len(shards)}** ({tier})\n"
                f"- Estimated Python 3.13 wall-clock on Blacksmith: **{wall:.1f} s**\n- Estimated cost: **{cost} vCPU-min**\n",
            )


if __name__ == "__main__":
    main()
