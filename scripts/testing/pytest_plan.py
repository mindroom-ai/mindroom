"""Plan CI pytest file selection and duration-balanced shards without importing the application."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import warnings
import zlib
from collections import defaultdict
from copy import deepcopy
from fnmatch import fnmatchcase
from importlib.util import resolve_name
from pathlib import Path, PurePosixPath
from types import CodeType
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Iterator

_SCHEMA_VERSION = 3
_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_CONFTEST = "tests/conftest.py"
_FIXTURE_PLUGINS = "tests/pytest_fixtures/*"
# Digests of fixture-local module initialization (see _conftest_init_digest).
# Re-audit before updating: even a new import, decorator or default can run global code.
# uv run --python 3.13 python -c 'import ast, sys; from scripts.testing import pytest_plan as p; print(p._conftest_init_digest(ast.parse(sys.stdin.buffer.read())))' < tests/api/conftest.py
_SCOPED_SUBDIR_CONFTESTS = {
    "tests/api/conftest.py": "0fe7d4cccc0adb45e89e6e9c015722825132d265c53fd79bfbe11b993cd9a7e3",
    "tests/egress_broker/conftest.py": "98c1de0ccb035d5c89372986679fefecd47086ea4cb52f7ec70d736a5554cb0d",
    "tests/matrix/conftest.py": "779110b14134bec10aaf7edc17b3ff338ad65e6701816830204310f3ec5992ad",
    "tests/providers/claude_code/conftest.py": "d9f00d94284e30c6594726bf3cc575b772b301680dcc3dd14543eccf861dcd24",
    "tests/providers/github_copilot/conftest.py": "a4f2509d99087b93fc23827c3bce9724c7203d76e4f9e3940f19129c444c0cd5",
    "tests/slack/conftest.py": "d9091ca6a0f8f7d318895f588d54c1044ad53f76573fc63ea8e40a7837b39304",
    "tests/terminal/conftest.py": "399996b1b02316745c4afc91e1d69c37ced1f0066b4c6b90375656ae892a12c5",
}
_GLOBAL = {
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".github/workflows/pytest.yml",
    _CONFTEST,
    "scripts/testing/__init__.py",  # Runs when pytest imports the probe plugin.
    "scripts/testing/pytest_plan.py",
    "scripts/testing/pytest_probe.py",
    "hatch_build.py",
}
# Path patterns followed by their audited test consumers. Unlisted paths fail closed, including other skills.
_DOCS_CHECKS = """
    tests/test_docs_*.py tests/test_generate_skill_references.py tests/test_commands.py tests/test_extra_kwargs.py
    tests/test_operational_log_events.py
    tests/test_atlassian_oauth_provider.py tests/test_browser_tool.py tests/test_website_tool.py
    tests/test_plugin_agent_file_io.py tests/test_release_workflow.py tests/test_script_docs.py
    tests/test_tools_metadata.py tests/slack/test_manifest_docs.py
"""
_PATH_RULES = {
    "README.md": "tests/test_docs_links.py tests/test_release_workflow.py tests/test_ci_test_shards.py",
    "docs/*": _DOCS_CHECKS,
    "zensical.toml": _DOCS_CHECKS,
    "AGENTS.md": "tests/test_agents_md.py",
    "evals/code_mode/*": "tests/evals/test_code_mode.py tests/test_reexport_ratchet.py",
    "evals/memory_recall/*": """
        tests/evals/test_memory_recall_*.py tests/test_prompt_cache_review.py tests/test_reexport_ratchet.py
    """,
    "evals/tool_calling/*": "tests/evals/test_tool_calling.py tests/test_reexport_ratchet.py",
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
    "tailnet-gateway/*": """
        tests/api/test_tailnet_ssh_gateway_api.py tests/test_ci_release_dispatch.py tests/test_tailnet_ssh_headscale_e2e.py
    """,
    "saas-platform/*": """
        tests/test_mindroom_dockerfiles.py tests/test_release_workflow.py tests/test_update_api_keys_script.py
        tests/test_ci_workflow_permissions.py
    """,
    "cluster/k8s/kind/*": """
        tests/test_helm_instance_worker_isolation.py tests/test_kind_*.py tests/test_smoke_tailnet_ssh_worker.py
        tests/test_reexport_ratchet.py
    """,
    "cluster/k8s/runtime/*": """
        tests/test_helm_instance_worker_isolation.py tests/test_kubernetes_worker_trigger_sidecars.py
        tests/test_mindroom_dockerfiles.py tests/test_runtime_chart_*.py tests/test_smoke_tailnet_ssh_worker.py
    """,
    "cluster/k8s/instance/*": """
        tests/test_helm_instance_worker_isolation.py tests/test_foreign_homeserver_authorities.py
        tests/test_mindroom_dockerfiles.py tests/test_model_defaults.py
    """,
    "cluster/k8s/client/*": "tests/test_helm_client_chart*.py",
    "cluster/k8s/platform/*": "tests/test_helm_instance_worker_isolation.py",
    "cluster/k8s/matrixrtc/*": "tests/test_helm_matrixrtc_chart.py",
    "cluster/k8s/tuwunel/*": "tests/test_helm_tuwunel_chart_settings.py tests/test_helm_instance_worker_isolation.py",
    "cluster/terraform/*": "tests/test_helm_instance_worker_isolation.py tests/test_microos_snapshot_template.py",
    "cluster/scripts/*": """
        tests/test_apply_migration_script.py tests/test_deploy_release_script.py tests/test_mindroom_cli_script.py
        tests/test_update_api_keys_script.py tests/test_reexport_ratchet.py
    """,
    "scripts/smoke_*.py": "tests/test_smoke_*.py tests/test_reexport_ratchet.py tests/test_model_defaults.py",
    "scripts/testing/*": """
        tests/test_import_graph.py tests/test_live_matrix_*.py tests/test_model_defaults.py tests/test_prompt_cache_review.py
        tests/test_reexport_ratchet.py tests/test_tool_call_benchmark.py tests/test_tool_dependencies.py
        tests/test_worker_computer_acceptance.py
    """,
    "scripts/utilities/*": """
        tests/test_create_server_emoji_room.py tests/test_import_slack_emoji.py tests/test_model_defaults.py
        tests/test_reexport_ratchet.py tests/test_repair_nested_sidecars.py
    """,
    "scripts/sync_config.py": "tests/test_model_defaults.py tests/test_reexport_ratchet.py",
    "scripts/check_vulture.py": """
        tests/test_vulture_whitelist.py tests/test_model_defaults.py tests/test_reexport_ratchet.py
    """,
    "scripts/check_schema_usage.py": "tests/test_model_defaults.py tests/test_reexport_ratchet.py",
    "scripts/local_mindroom_provisioning_service.py": """
        tests/test_local_mindroom_provisioning_service.py tests/test_cli_setup_matrix.py
        tests/test_model_defaults.py tests/test_reexport_ratchet.py
    """,
    "scripts/local_mindroom_provisioning_service.nix": "tests/test_local_mindroom_provisioning_service.py",
    "scripts/test-worker-computer.py": """
        tests/test_worker_computer_acceptance.py tests/test_model_defaults.py tests/test_reexport_ratchet.py
    """,
    "scripts/README.md": "tests/test_live_matrix_fuzz.py",
    ".github/plugin-fleet.json": "tests/test_plugin_check.py",
    ".github/scripts/*": """
        tests/test_check_dependency_licenses.py tests/test_commit_attribution.py tests/test_config_schema.py
        tests/test_generate_skill_references.py tests/test_release_metadata_push.py tests/test_tool_dependencies.py
    """,
    ".github/workflows/*": "tests/test_ci_*.py tests/test_release_*.py tests/test_desktop_native_packaging.py",
    "skills/mindroom-docs/*": """
        tests/test_generate_skill_references.py tests/test_hatch_build.py tests/test_skills.py tests/test_script_docs.py
        tests/test_skill_learning.py tests/test_cli_config.py
        tests/test_agent_system_prompt.py
    """,
    "vulture_whitelist.py": "tests/test_vulture_whitelist.py",
    "src/mindroom/tools_metadata.json": "tests/test_tools_metadata.py tests/test_model_defaults.py tests/test_hatch_build.py",
    "src/mindroom/desktop/browser_extension/*": "tests/test_desktop_*.py tests/test_hatch_build.py",
    # The first matching pattern wins: keep both exact Dockerfile rules above the deploy glob.
    "local/instances/deploy/Dockerfile.mindroom": """
        tests/test_mindroom_dockerfiles.py tests/test_worker_browser_proxy.py
        tests/test_local_instance_deploy.py tests/test_kind_build_load_images.py tests/test_live_matrix_fuzz.py
    """,
    "local/instances/deploy/Dockerfile.mindroom-minimal": """
        tests/test_mindroom_dockerfiles.py tests/test_kind_build_load_images.py tests/test_live_matrix_fuzz.py
    """,
    "local/instances/deploy/*": """
        tests/test_local_instance_deploy.py tests/test_local_bridge_instructions.py tests/test_live_matrix_fuzz.py
    """,
    "justfile": "tests/test_local_matrix_reset.py tests/test_live_matrix_fuzz.py",
    "tests/live_frames/fixtures/live-frames-v1.json": "tests/live_frames/test_frames.py",
    "tests/live_frames/fixtures/subagent-frames-v1.json": "tests/live_frames/test_subagents.py",
    "tests/live_frames/fixtures/live-markdown-parity-v1.json": "tests/live_frames/test_markdown_parity.py",
    "tests/fixtures/helper_usage_rows.json": "tests/test_helper_usage_rows.py",
    "tests/fixtures/thread-workflow-cases.json": "tests/test_thread_workflow.py",
    "tests/fixtures/tool-positions-v1.json": """
        tests/test_conversation_hydration.py tests/test_matrix_api_tool.py tests/test_matrix_message_tool.py
        tests/test_matrix_user_tool.py tests/test_response_delivery_gateway.py tests/test_thread_export_projected_history.py
        tests/test_thread_move_tool.py tests/test_tool_positions.py
    """,
    "tests/fixtures/dedicated_worker_launch/*": "tests/test_dedicated_worker_launch_goldens.py",
    "tests/fixtures/agno_parity/*": """
        tests/agent_loop/test_*.py tests/api/test_connections_model_accounts.py tests/llm/test_codecs.py
        tests/providers/test_*.py tests/teams/test_prompt_parity.py tests/test_agent_system_prompt.py
        tests/test_ai_run_metadata_goldens.py tests/test_compaction_summary_golden.py tests/test_golden_regeneration.py
        tests/test_history_replay_planning.py tests/test_knowledge_goldens.py tests/test_openai_compat_goldens.py
        tests/test_request_size.py tests/tool_system/test_*.py
    """,
    # Pre-commit has its own workflow; no test reads these guides.
    ".pre-commit-config.yaml": "",
    "tests/README.md": "",
    "tests/workflow_live/README.md": "",
}
_NON_TEST_MODULES = frozenset({"tests/test_helpers.py"})
_TESTS_314 = {
    "tests/test_tool_job_execution.py",
    "tests/test_tool_job_background_after.py",
    "tests/test_tool_hooks.py",
    "tests/test_tool_output_files.py",
}
# AWS Spot measurements from run 48641864556; pytest time summed across six 16-vCPU jobs.
_JOB_OVERHEAD_S = 30.0
_FULL_SUITE_16VCPU_PYTEST_S = 1110.0
_TARGET_WALL_S = 220.0
_MIN_BILLED_S = 60.0


def _files(root: Path, folder: str, pattern: str) -> set[str]:
    return {path.relative_to(root).as_posix() for path in (root / folder).rglob(pattern) if path.is_file()}


def discover_tests(root: Path) -> set[str]:
    """Match pytest's testpaths and python_files, except for known helper-only files."""
    return _files(root, "tests", "test_*.py") - _NON_TEST_MODULES


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _valid_static_entry(row: dict) -> bool:
    return (
        _SHA.fullmatch(row["blob"]) is not None
        and isinstance(row["imports"], list)
        and all(
            isinstance(item, list) and len(item) == 4 and _strings(item[:3]) and isinstance(item[3], bool)
            for item in row["imports"]
        )
        and all(_strings(attrs) for attrs in row["import_requested"].values())
        and isinstance(row["attr_reads"], list)
        and all(
            isinstance(item, list)
            and len(item) == 3
            and isinstance(item[0], str)
            and _strings(item[1])
            and (item[2] is None or isinstance(item[2], str))
            for item in row["attr_reads"]
        )
        and all(_strings(row[key]) for key in ("used_locals", "top_calls", "dotted_strings"))
    )


def _read_map(path: Path) -> dict:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if (
            data["schema_version"] == _SCHEMA_VERSION
            and data["python_version"] == "3.13"
            and data["files"]
            and all(
                all(_strings(row[key]) for key in ("executed", "opened", "dirs"))
                and isinstance(row["spawns_subprocess"], bool)
                and isinstance(row["skipped"], bool)
                and math.isfinite(row["duration_s"])
                and row["duration_s"] >= 0
                and isinstance(row["test_count"], int)
                and row["test_count"] >= 0
                for row in data["files"].values()
            )
            and _SHA.fullmatch(data["sha"])
            and all(
                path.startswith(("src/", "tests/")) and path.endswith(".py") and _valid_static_entry(row)
                for path, row in data["static_analysis"].items()
            )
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
    return set(os.fsdecode(_git(root, "diff", "--name-only", "--no-renames", "-z", base, head, "--")).split("\0")[:-1])


def _changes(root: Path, event: str, before: str, head: str, map_sha: str) -> tuple[set[str], set[str]]:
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
    if map_sha != base:
        changed |= _changed(root, map_sha, base)
    return changed, {map_sha, base, head}


def _module(path: str) -> str:
    return path.removeprefix("src/").removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def _module_prefixes(name: str, modules: dict[str, str], *, exclude: str = "") -> Iterator[tuple[str, str]]:
    while name:  # Importing a submodule also imports its parent packages.
        if (path := modules.get(name)) is not None and path != exclude:
            yield name, path
        name = name.rpartition(".")[0]


def _runtime_nodes(tree: ast.AST, *, track_function_scopes: bool = True) -> Iterator[tuple[ast.AST, bool, ast.AST]]:
    """Walk runtime nodes with their module-level flag and enclosing import scope."""
    pending = [(tree, True, tree)]
    while pending:
        node, top, scope = pending.pop()
        match node:
            case ast.If(test=ast.Name(id="TYPE_CHECKING") | ast.Attribute(attr="TYPE_CHECKING"), orelse=orelse):
                pending.extend((child, top, scope) for child in orelse)
            case ast.If(
                test=ast.Compare(
                    left=ast.Name(id="__name__"),
                    ops=[ast.Eq()],
                    comparators=[ast.Constant(value="__main__")],
                ),
                orelse=orelse,
            ):
                pending.extend((child, top, scope) for child in orelse)
            case ast.FunctionDef() | ast.AsyncFunctionDef() if track_function_scopes:
                # Signatures and decorators execute outside the function; its body does not.
                yield node, top, scope
                pending.extend(
                    (child, False, node) if isinstance(child, ast.stmt) else (child, True, scope)
                    for child in ast.iter_child_nodes(node)
                    if top or isinstance(child, ast.stmt)
                )
            case _:
                yield node, top, scope
                if top:
                    pending.extend((child, True, scope) for child in ast.iter_child_nodes(node))
                else:  # Only compound statement blocks can contain nested imports.
                    for field in ("body", "orelse", "finalbody", "handlers", "cases"):
                        if block := getattr(node, field, None):
                            pending.extend((child, False, scope) for child in block)


_ATTRIBUTE_CALLS = {"getattr", "hasattr", "setattr", "delattr"}
_DOTTED_REF = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


def _dotted_strings(code: CodeType) -> Iterator[str]:
    """Extract dotted targets as folded by Python, without executing repository code."""
    pending: list[object] = [code]
    while pending:
        item = pending.pop()
        if isinstance(item, CodeType):
            pending.extend(item.co_consts)
        elif isinstance(item, (tuple, frozenset)):
            pending.extend(item)
        elif isinstance(item, str) and "." in item:
            target = item.partition(":")[0]
            if _DOTTED_REF.fullmatch(target):
                yield target


def _attribute_chain(expr: ast.expr) -> tuple[ast.expr, list[str]]:
    attrs = []
    while isinstance(expr, ast.Attribute):
        attrs.append(expr.attr)
        expr = expr.value
    return expr, attrs


def _record_module_access(
    module: str,
    attrs: tuple[str, ...],
    member: str | None,
    modules: dict[str, str],
    requested: dict[str, set[str]],
) -> str | None:
    for attr in reversed(attrs):
        if module not in modules:
            return None
        requested[module].add(attr)
        module = f"{module}.{attr}"
    if module in modules:
        if member is None:
            return modules[module]
        requested[module].add(member)
    return None


type _Bindings = dict[str, set[str]]
type _Import = tuple[str, str, str, bool]


def _without_parameters(bindings: _Bindings, args: ast.arguments) -> _Bindings:
    shadowed = {arg.arg for arg in ast.iter_child_nodes(args) if isinstance(arg, ast.arg)}
    if shadowed.isdisjoint(bindings):
        return bindings
    return {name: targets for name, targets in bindings.items() if name not in shadowed}


def _module_reads(tree: ast.Module, bindings: dict[ast.AST, _Bindings]) -> set[tuple[str, tuple[str, ...], str | None]]:
    """Record qualified and opaque reads on imported bindings, even if not yet resolvable."""
    pending: list[tuple[ast.AST, _Bindings]] = [(tree, bindings.get(tree, {}))]
    reads = set()
    while pending:
        node, scope = pending.pop()
        member = None
        match node:
            case ast.If(test=ast.Name(id="TYPE_CHECKING") | ast.Attribute(attr="TYPE_CHECKING"), orelse=orelse):
                pending.extend((child, scope) for child in orelse)
                continue
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                body_scope = _without_parameters(scope, node.args)
                if local := bindings.get(node):
                    body_scope = body_scope | {
                        name: targets | body_scope.get(name, set()) for name, targets in local.items()
                    }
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
            reads.update((target, tuple(attrs), member) for target in bound)
    return reads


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
            for node, _, _ in _runtime_nodes(function, track_function_scopes=False):
                match node:
                    case ast.Name(id=name, ctx=ast.Load()):
                        names.add(name)
                    case ast.Call(func=func):
                        calls.append(func)
                    case ast.Import() | ast.ImportFrom():
                        imports.add(node)
    return names, imports


def _call_targets(calls: list[ast.expr], imports: list[_Import]) -> Iterator[str]:
    bindings: _Bindings = defaultdict(set)
    for _, local, bound, top in imports:
        if top and local != "*":
            bindings[local].add(bound)
    for func in calls:
        root, attrs = _attribute_chain(func)
        if isinstance(root, ast.Name):
            for bound in bindings.get(root.id, ()):
                yield ".".join((bound, *reversed(attrs)))


class _StaticFacts(TypedDict):
    imports: list[_Import]
    import_requested: dict[str, list[str]]
    used_locals: list[str]
    attr_reads: list[tuple[str, tuple[str, ...], str | None]]
    top_calls: list[str]
    dotted_strings: list[str]


class _CachedFacts(_StaticFacts):
    blob: str


def _static_facts(tree: ast.Module, code: CodeType, package: str) -> _StaticFacts:
    import_nodes = []
    used = set()
    top_calls: list[ast.expr] = []
    for node, top, scope in _runtime_nodes(tree):
        match node:
            case ast.Import() | ast.ImportFrom():
                import_nodes.append((node, top, scope))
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
    requested: dict[str, set[str]] = defaultdict(set)
    imports = []
    bindings: dict[ast.AST, _Bindings] = defaultdict(dict)
    for node, top, scope in import_nodes:
        for target, local, bound in _import_names(node, package, requested):
            imports.append((target, local, bound, top or node in init_imports))
            if local != "*":
                bindings[scope].setdefault(local, set()).add(bound)
    reads = _module_reads(tree, bindings) if bindings else set()
    return {
        "imports": imports,
        "import_requested": {name: sorted(attrs) for name, attrs in requested.items()},
        "used_locals": sorted({local for _, local, _, top in imports if top} & used),
        "attr_reads": sorted(reads, key=lambda read: (read[0], read[1], read[2] is not None, read[2] or "")),
        "top_calls": sorted(set(_call_targets(top_calls, imports))),
        "dotted_strings": sorted(set(_dotted_strings(code))),
    }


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


def _compile_python(tree: ast.Module, path: str) -> CodeType:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return compile(tree, path, "exec", dont_inherit=True)


def _parse_python(source: bytes, path: str) -> tuple[ast.Module, CodeType]:
    try:
        tree = ast.parse(source, filename=path)
        code = _compile_python(tree, path)
    except (SyntaxError, ValueError) as exc:
        msg = f"Cannot parse Python file {path!r}"
        raise ValueError(msg) from exc
    return tree, code


def _may_define_pytest_global(node: ast.AST) -> bool:
    match node:
        case ast.Import(names=[ast.alias(name="pytest_asyncio", asname=None)]):
            return False  # The audited async fixture decorator import, not a hook.
        case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
            return any(
                alias.name == "*" or (alias.asname or alias.name.partition(".")[0]).startswith("pytest_")
                for alias in aliases
            )
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            pass
        case (
            ast.Name(id=name, ctx=ast.Store())
            | ast.Attribute(attr=name, ctx=ast.Store())
            | ast.Constant(value=str() as name)
        ):
            pass
        case _:
            return False
    return name.startswith("pytest_")  # Includes pytest_plugins and literal indirect assignments.


def _conftest_init_digest(tree: ast.Module) -> str:
    """Fingerprint the AST, stripping only function bodies the audited init never calls."""
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stmt.body = [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, show_empty=True).encode()).hexdigest()


def _is_scoped_subdir_conftest(root: Path, path: str, revisions: set[str]) -> bool:
    if (audited := _SCOPED_SUBDIR_CONFTESTS.get(path)) is None:
        return False
    # Removing an initializer or hook can affect the whole suite too; check both diff intervals.
    for revision in sorted(revisions):
        if not _git(root, "ls-tree", revision, "--", path).startswith((b"100644 ", b"100755 ")):
            return False  # New, deleted, renamed, or not a regular tracked file.
        tree, _ = _parse_python(_git(root, "show", f"{revision}:{path}"), path)
        if any(_may_define_pytest_global(node) for node in ast.walk(tree)) or _conftest_init_digest(tree) != audited:
            return False
    return True


def _without_passive_refs(tree: ast.Module) -> ast.Module:
    """Neutralize only literal module names passed to audited isolation calls."""
    tree = deepcopy(tree)
    for node in ast.walk(tree):
        match node:
            case ast.Call(
                func=ast.Name(id="when_loaded" | "patch_when_loaded" | "_loaded_module_for_isolation"),
                args=[arg, *_],
            ):
                pass
            # watch.when_loaded callbacks must operate only on the watched module;
            # tests importing it already have their own dependency edge.
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id="watch"), attr="when_loaded")
                | ast.Name(id="_isolate_loaded_module_state"),
                args=[_, arg, *_],
            ):
                pass
            case _:
                continue
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            arg.value = ""
    return tree


def _tracked_blobs(root: Path) -> dict[str, str]:
    """Get clean, regular tracked Python file identities without reading any blobs."""
    try:
        tree = _git(root, "ls-tree", "-r", "-z", "HEAD", "--", "src", "tests")
        status = _git(root, "status", "--porcelain", "--untracked-files=no", "--no-renames", "-z", "--", "src", "tests")
    except subprocess.CalledProcessError:
        return {}  # Non-Git or unborn repository; parse the working files instead.
    dirty = {record[3:] for record in os.fsdecode(status).split("\0")[:-1]}
    blobs = {}
    for entry in os.fsdecode(tree).split("\0")[:-1]:
        metadata, path = entry.split("\t", 1)
        mode, _, sha = metadata.split()
        if mode in {"100644", "100755"} and path.endswith(".py") and path not in dirty:
            blobs[path] = sha
    return blobs


def _live_facts(root: Path, path: str) -> _StaticFacts:
    tree, code = _parse_python((root / path).read_bytes(), path)
    if path == _CONFTEST:
        code = _compile_python(_without_passive_refs(tree), path)
    module = _module(path)
    return _static_facts(tree, code, module if path.endswith("/__init__.py") else module.rpartition(".")[0])


def build_static_analysis(root: Path) -> dict[str, _CachedFacts]:
    """Build reusable static facts for the clean tracked regular files at HEAD."""
    analysis: dict[str, _CachedFacts] = {}
    for path, blob in _tracked_blobs(root).items():
        if not (root / path).is_file() or (root / path).is_symlink():
            continue
        try:
            facts = _live_facts(root, path)
        except ValueError:
            continue  # Invalid test data is not cacheable; a live plan still fails closed.
        analysis[path] = {"blob": blob, **facts}
    return analysis


def _analysis_entries(
    root: Path,
    existing: set[str],
    cache: dict[str, _CachedFacts],
) -> Iterator[tuple[str, _StaticFacts]]:
    blobs = _tracked_blobs(root) if cache else {}
    for path in existing:
        if (cached := cache.get(path)) and cached["blob"] == blobs.get(path) and not (root / path).is_symlink():
            yield path, cached
        else:
            yield path, _live_facts(root, path)


def _string_module_refs(names: list[str], modules: dict[str, str], roots: set[str], path: str) -> Iterator[str]:
    for name in names:
        if name.partition(".")[0] in roots:
            yield from (target for _, target in _module_prefixes(name, modules, exclude=path))


def _called_modules(names: list[str], modules: dict[str, str], path: str) -> Iterator[str]:
    for name in names:
        if (callee := next(_module_prefixes(name, modules), None)) and callee[1] != path:
            yield callee[1]


def _resolve_module_reads(
    facts: _StaticFacts,
    modules: dict[str, str],
    requested: dict[str, set[str]],
) -> Iterator[str]:
    for name, attrs in facts["import_requested"].items():
        requested[name].update(attrs)
    for bound, attrs, member in facts["attr_reads"]:
        if dependency := _record_module_access(bound, attrs, member, modules, requested):
            yield dependency


def _eager_files(existing: set[str], top_deps: dict[str, set[str]]) -> set[str]:
    """Find imports that run during root conftest and fixture plugin initialization."""
    eager_files = {_CONFTEST} | {path for path in existing if fnmatchcase(path, _FIXTURE_PLUGINS)}
    pending = list(eager_files)
    while pending:
        dependencies = top_deps.get(pending.pop(), set()) - eager_files
        eager_files.update(dependencies)
        pending.extend(dependencies)
    return eager_files


def _importers(
    root: Path,
    paths: set[str],
    static_analysis: dict[str, _CachedFacts] | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    existing = _files(root, "src", "*.py") | _files(root, "tests", "*.py")
    modules = {_module(path): path for path in (*sorted(paths), *sorted(existing))}
    top_packages = {name.partition(".")[0] for name in modules}
    requested: dict[str, set[str]] = defaultdict(set)
    runtime: dict[str, set[str]] = defaultdict(set)
    top_callers: dict[str, set[str]] = defaultdict(set)
    dynamic: dict[str, set[str]] = defaultdict(set)
    bindings: dict[str, list[tuple[str, str]]] = defaultdict(list)
    exposed: dict[str, set[tuple[str, str, bool]]] = defaultdict(set)
    top_deps: dict[str, set[str]] = defaultdict(set)
    for path, facts in _analysis_entries(root, existing, static_analysis or {}):
        package = path.endswith("/__init__.py")
        used = set(facts["used_locals"])
        for dependency in _resolve_module_reads(facts, modules, requested):
            dynamic[dependency].add(path)
        for dependency in _string_module_refs(facts["dotted_strings"], modules, top_packages, path):
            runtime[dependency].add(path)
        for dependency in _called_modules(facts["top_calls"], modules, path):
            top_callers[dependency].add(path)
        for imported, local, bound, top in facts["imports"]:
            for target, dependency in _module_prefixes(imported, modules, exclude=path):
                runtime[dependency].add(path)
                if top:
                    # Defer implicit re-exports until all import requests are known.
                    top_deps[path].add(dependency)
                    exposed[dependency].add((path, local, package or local == "*" or local in used))
                    if local != "*" and target in (imported, bound):
                        bindings[path].append((local, dependency))
    eager_files = _eager_files(existing, top_deps)
    _propagate_module_readers(bindings, requested, dynamic)
    module_level = {}
    for target, edges in exposed.items():
        exported = {
            path
            for path, local, explicit in edges
            if explicit or path in eager_files or not requested[_module(path)].isdisjoint((local, "*"))
        }
        # Only the files using this module opaquely depend on all its re-exports.
        readers = {reader for path, _, _ in edges for reader in dynamic.get(path, ())}
        runtime[target].update(readers)
        module_level[target] = exported | readers
    return runtime, module_level, top_callers


def _python_tests(
    root: Path,
    paths: set[str],
    tests: set[str],
    reverse: dict[str, set[str]],
    static_analysis: dict[str, _CachedFacts] | None = None,
) -> dict[str, set[str]]:
    """Follow module values and initializer calls, expanding ordinary runtime consumers by one hop."""
    runtime, module_level, top_callers = _importers(root, paths, static_analysis)
    reverse = reverse | {_CONFTEST: tests}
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


def _select(
    root: Path,
    changed: set[str],
    tests: set[str],
    files: dict,
    static_analysis: dict[str, _CachedFacts] | None = None,
) -> tuple[set[str], str]:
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
        elif match := next(
            ((pattern, rule) for pattern, rule in _PATH_RULES.items() if fnmatchcase(path, pattern)),
            None,
        ):
            pattern, rule = match
            owners = rule.split()
            if pattern == path and (
                missing := {owner for owner in owners if not any(c in owner for c in "*?[")} - tests
            ):
                return tests, f"Missing audited test owner {min(missing)!r} for {path!r}"
            selected.update(test for test in tests if any(fnmatchcase(test, owner) for owner in owners))
        else:
            return tests, f"No audited rule for {path!r}"
    if python_paths:
        # A deleted cached test is not a helper, but its consumers still need to run.
        non_test_python = {path for path in python_paths - tests if path not in files or (root / path).is_file()}
        for path, consumers in sorted(_python_tests(root, python_paths, tests, reverse_exec, static_analysis).items()):
            if path in _SCOPED_SUBDIR_CONFTESTS:
                subtree = path.removesuffix("conftest.py")
                consumers.update(test for test in tests if test.startswith(subtree))
            if not consumers and path in non_test_python:
                return tests, f"No tracked test consumers for Python file {path!r}"
            selected.update(consumers)
        # A child process can load runnable test modules as well as source and helpers.
        # A cached skip can also hide fixture dependencies from the probe, in setup or the test body.
        selected.update(test for test in mapped if files[test]["spawns_subprocess"] or files[test]["skipped"])
    return selected, "TIA dependency edges and audited path rules" if selected else "No affected test files"


def _selection(root: Path, args: argparse.Namespace, tests: set[str], data: dict) -> tuple[str, str, set[str]]:
    if args.force_full or args.event == "workflow_dispatch":
        return "full", "Full suite requested", tests
    if not data:
        return "full", "Missing or invalid Python 3.13 TIA map", tests
    try:
        changed, revisions = _changes(root, args.event, args.before, args.head, data["sha"])
        if invalidators := (changed & _GLOBAL) | {
            p
            for p in changed
            if fnmatchcase(p, _FIXTURE_PLUGINS)
            or (fnmatchcase(p, "tests/*/conftest.py") and not _is_scoped_subdir_conftest(root, p, revisions))
        }:
            return "full", f"Global invalidator {min(invalidators)!r}", tests
        selected, reason = _select(root, changed, tests, data["files"], data["static_analysis"])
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


def pack_shards(selected: set[str], tests: set[str], files: dict) -> tuple[dict, float, float]:
    """Minimize AWS billed vCPU-minutes subject to the wall-clock target."""
    if not selected:
        return {"include": []}, 0.0, 0.0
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
            walls = [_JOB_OVERHEAD_S + load / total * _FULL_SUITE_16VCPU_PYTEST_S * multiplier for load in loads]
            billed = cores * math.fsum(max(_MIN_BILLED_S, wall) for wall in walls) / 60.0
            candidates.append((billed, max(walls), count, cores, shards))
    cost, wall, count, cores, shards = min(
        (row for row in candidates if row[1] <= _TARGET_WALL_S),
        default=candidates[-1],
    )
    matrix = {
        "include": [
            {"shard": f"{index}/{count}", "shard_index": index, "tier": f"{cores}vcpu", "files": sorted(paths)}
            for index, paths in enumerate(shards, 1)
        ],
    }
    return matrix, wall, cost


def main() -> None:
    """Write job outputs and human-readable GitHub Actions summaries."""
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
    tier = shards[0]["tier"] if shards else "—"
    if args.output_github:
        with args.output_github.open("a", encoding="utf-8") as stream:
            stream.write(output)
        print(
            f"Pytest plan: mode={mode} files={len(selected)}/{len(tests)} shards={len(shards)} ({tier}) "
            f"wall={wall:.1f}s cost={cost:.1f}vcpu-min reason={reason}",
        )
    else:
        print(output, end="")
    if args.summary_file:
        with args.summary_file.open("a", encoding="utf-8") as stream:
            stream.write(
                f"### Pytest plan: {mode}\n\n{reason}\n\n"
                f"- Test files: **{len(selected)}/{len(tests)}**\n- Shards: **{len(shards)}** ({tier})\n"
                f"- Estimated Python 3.13 wall-clock on AWS Spot: **{wall:.1f} s**\n"
                f"- Estimated cost: **{cost:.1f} vCPU-min**\n",
            )


if __name__ == "__main__":
    main()
