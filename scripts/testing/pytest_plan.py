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
from pathlib import Path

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
# These checks read source or assert imports in a fresh process, outside the probe's view.
_SOURCE_CHECKS = {
    f"tests/{name}.py"
    for name in """
        api/test_api_architecture_boundaries api/test_sandbox_forkserver
        providers/test_provider_layer_imports providers/test_provider_pipeline providers/test_registry
        test_agent_cli_main test_agno_boundary test_cli_config
        test_config_architecture_boundaries test_config_discovery test_conftest_imports test_history_import_boundaries
        test_import_graph test_init test_knowledge_graph_store test_live_matrix_fuzz test_matrix_content_read_boundary
        test_matrix_public_sync_cutover test_matrix_rtc_audio_process test_matrix_rtc_voice_agent
        test_matrix_write_boundary test_moviepy_video_tools_isolation test_oauth_client_imports
        test_package_boundaries test_reexport_ratchet test_runtime_env_policy test_script_gateway_transport
        test_tach_module_attribute_access test_tach_split_matrix_client_boundaries test_tach_visibility
        test_timing test_tool_dependencies test_tool_env_fallback test_tool_system_facade_boundaries
        test_tools_metadata test_worker_log_ids
    """.split()  # noqa: SIM905 (compact audited inventory)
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
_FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_bytes(), filename=str(path))


def discover_tests(root: Path) -> set[str]:
    """Find test modules statically, including parametrized defs but excluding helper-only modules."""
    return {
        path.relative_to(root).as_posix()
        for path in (root / "tests").rglob("test_*.py")
        if any(
            (isinstance(node, _FUNC) and (node.name.startswith("test_") or node.name == "pytest_generate_tests"))
            or (isinstance(node, ast.ClassDef) and node.name.startswith("Test"))
            for node in _tree(path).body
        )
    }


def _read_map(path: Path) -> dict:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if (
            data["schema_version"] == 1
            and data["python_version"] == "3.13"
            and data["files"]
            and all(
                isinstance(row["executed"], list)
                and all(isinstance(edge, str) for edge in row["executed"])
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


def _imports(node: ast.AST, package: str) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        try:
            base = resolve_name("." * node.level + (node.module or ""), package)
        except ImportError:
            return []
        return [base, *(f"{base}.{alias.name}" for alias in node.names)]
    return []


def _python_tests(root: Path, paths: set[str], tests: set[str], reverse: dict[str, set[str]]) -> dict[str, set[str]]:
    modules = {_module(path): path for path in paths}
    one_hop = {
        path
        for path in paths
        if not reverse.get(path)
        or ((root / path).is_file() and not any(isinstance(node, _FUNC) for node in ast.walk(_tree(root / path))))
    }
    matched = {path: set(reverse.get(path, ())) for path in paths}
    for folder in ("src", "tests"):
        for file in (root / folder).rglob("*.py"):
            path = file.relative_to(root).as_posix()
            if path not in tests and path not in reverse:
                continue
            module = _module(path)
            package = module if file.name == "__init__.py" else module.rpartition(".")[0]
            for node in ast.walk(_tree(file)):
                for imported in _imports(node, package):
                    name = imported
                    while name:  # Importing a submodule also imports the parent packages.
                        if (target := modules.get(name)) is not None:
                            if path in tests:
                                matched[target].add(path)
                            if target in one_hop:
                                matched[target].update(reverse.get(path, ()))
                        name = name.rpartition(".")[0]
    return matched


def _select(root: Path, changed: set[str], tests: set[str], files: dict) -> tuple[set[str], str]:
    selected = (tests - files.keys()) | (tests & changed)
    reverse: dict[str, set[str]] = defaultdict(set)
    for test in tests & files.keys():
        for path in files[test]["executed"]:
            reverse[path].add(test)
    python_paths = set()
    for path in sorted(changed):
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
        for path, consumers in sorted(_python_tests(root, python_paths, tests, reverse).items()):
            # A deleted cached test file can only affect its consumers, just like a runnable test.
            if not consumers and path not in tests and (path not in files or (root / path).is_file()):
                return tests, f"No tracked test consumers for Python file {path!r}"
            selected.update(consumers)
        if any(path.startswith("src/") for path in python_paths):
            selected.update(tests & _SOURCE_CHECKS)
    return selected, "TIA execution edges and audited path rules" if selected else "No affected test files"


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
    publish = "true" if mode == "full" and args.event == "push" else "false"
    output = (
        f"mode={mode}\nreason={reason}\nrun_313={run}\nrun_314={run}\npublish_map={publish}\n"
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
