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
import zlib
from collections import defaultdict
from fnmatch import fnmatchcase
from importlib.util import resolve_name
from pathlib import Path, PurePosixPath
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
    "saas-platform/*": "tests/test_mindroom_dockerfiles.py tests/test_release_workflow.py tests/test_update_api_keys_script.py",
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


def discover_tests(root: Path) -> set[str]:
    """Match pytest's testpaths and python_files, except for known helper-only files."""
    return {
        path.relative_to(root).as_posix() for path in (root / "tests").rglob("test_*.py") if path.is_file()
    } - _NON_TEST_MODULES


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


def _runtime_nodes(tree: ast.AST) -> Iterator[tuple[ast.AST, bool]]:
    pending = [(tree, True)]
    while pending:
        node, top = pending.pop()
        match node:
            case ast.If(test=ast.Name(id="TYPE_CHECKING") | ast.Attribute(attr="TYPE_CHECKING"), orelse=orelse):
                pending.extend((child, top) for child in orelse)
            case ast.FunctionDef() | ast.AsyncFunctionDef() if top:
                # Signatures and decorators execute outside the function; its body does not.
                pending.extend((child, not isinstance(child, ast.stmt)) for child in ast.iter_child_nodes(node))
            case _:
                yield node, top
                # Inside a function, only statements and their containers can hold imports.
                pending.extend(
                    (child, top)
                    for child in ast.iter_child_nodes(node)
                    if top or isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case))
                )


def _imports(file: Path, package: str, requested: dict[str, set[str]]) -> tuple[list[tuple[str, str, bool]], set[str]]:
    imports = []
    used = set()
    for node, top in _runtime_nodes(ast.parse(file.read_bytes(), filename=str(file))):
        match node:
            case ast.Import(names=names):
                for alias in names:
                    imports.append((alias.name, alias.asname or alias.name.partition(".")[0], top))
                    target = alias.name
                    while target:  # Qualified access can reach any member of the imported modules.
                        requested[target].add("*")
                        target = target.rpartition(".")[0]
            case ast.ImportFrom(module=module, level=level, names=names):
                try:
                    base = resolve_name("." * level + (module or ""), package)
                except ImportError:
                    continue
                for alias in names:
                    target = f"{base}.{alias.name}"
                    requested[base].add(alias.name)
                    requested[target].add("*")  # The imported name may be a submodule.
                    imports.append((target, alias.asname or alias.name, top))
            case ast.Name(id=name, ctx=ast.Load()) if top:
                used.add(name)
            case (
                ast.Assign(targets=[ast.Name(id="__all__")], value=value)
                | ast.AugAssign(target=ast.Name(id="__all__"), value=value)
                | ast.AnnAssign(target=ast.Name(id="__all__"), value=value)
            ) if top and value is not None:
                used.update(
                    n.value for n in ast.walk(value) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                )
    return imports, used


def _importers(root: Path, paths: set[str]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    existing = {
        p.relative_to(root).as_posix()
        for folder in ("src", "tests")
        for p in (root / folder).rglob("*.py")
        if p.is_file()
    }
    modules = {_module(path): path for path in existing | paths}
    requested: dict[str, set[str]] = defaultdict(set)
    runtime: dict[str, set[str]] = defaultdict(set)
    exposed: dict[str, set[tuple[str, str, bool]]] = defaultdict(set)
    for path in existing:
        module = _module(path)
        package = path.endswith("/__init__.py")
        imports, used = _imports(root / path, module if package else module.rpartition(".")[0], requested)
        for imported, local, top in imports:
            target = imported
            while target:  # Importing a submodule also imports its parent packages.
                if (dependency := modules.get(target)) is not None and dependency != path:
                    runtime[dependency].add(path)
                    if top:
                        # Defer implicit re-exports until all import requests are known.
                        exposed[dependency].add((path, local, package or local == "*" or local in used))
                target = target.rpartition(".")[0]
    module_level = {
        target: {
            path for path, name, explicit in edges if explicit or not requested[_module(path)].isdisjoint((name, "*"))
        }
        for target, edges in exposed.items()
    }
    return runtime, module_level


def _python_tests(root: Path, paths: set[str], tests: set[str], reverse: dict[str, set[str]]) -> dict[str, set[str]]:
    """Propagate exposed values transitively, then expand runtime consumers by one hop."""
    runtime, module_level = _importers(root, paths)
    matched = {}
    for path in paths:
        pending, seen, consumers = [path], {path}, set()
        while pending:
            module = pending.pop()
            consumers.update(reverse.get(module, ()))
            importers = runtime.get(module, set())
            consumers.update(importers & tests, *(reverse.get(p, ()) for p in importers))
            new = module_level.get(module, set()) - seen
            seen.update(new)
            pending.extend(new)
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
    except (ValueError, subprocess.CalledProcessError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "Cannot verify the diff base or TIA map ancestry"
        return "full", reason, tests
    if invalidators := (changed & _GLOBAL) | {p for p in changed if fnmatchcase(p, "tests/*/conftest.py")}:
        return "full", f"Global invalidator {min(invalidators)!r}", tests
    selected, reason = _select(root, changed, tests, data["files"])
    if selected and args.event == "push":
        return "full", f"Main push runs the full suite ({reason})", tests
    return ("skip" if not selected else "full" if selected == tests else "tia"), reason, selected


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
    seconds_per_weight = 834 / math.fsum(weights.values())  # Measured full-suite pytest seconds across 16-vCPU shards.
    ordered = sorted(selected, key=lambda path: (-weights[path], path))
    candidates = []
    for count in range(1, min(6, len(ordered)) + 1):
        shards, loads = _pack(ordered, weights, count)
        for cores, multiplier in ((4, 2.5), (8, 1.6), (16, 1.0)) if count == 1 else ((16, 1.0),):
            walls = [35 + load * seconds_per_weight * multiplier for load in loads]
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
    run = "true" if selected else "false"
    run_314 = "true" if mode == "full" or selected & _TESTS_314 else "false"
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
