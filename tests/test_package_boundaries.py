"""Ratchet package boundaries on top of Tach's exact module graph.

Acyclic modules can still form cycles once grouped by top-level package. Treat existing cycles and upward dependencies
as debt: each allowlist must shrink as fixes land and must never silently absorb a new violation.
"""

from __future__ import annotations

import tomllib
from collections import defaultdict
from pathlib import Path

TACH_CONFIG = Path(__file__).resolve().parents[1] / "tach.toml"
MINDROOM_SOURCE = TACH_CONFIG.parent / "src" / "mindroom"

PACKAGES_BY_LAYER = {
    "foundation": """
        agent_activity attachments budgets callbacks config contacts credentials embeddings event_journal llm matrix
        mcp oauth previews private_storage providers session_storage shared_directories token_counting
        usage workspace_files
    """,
    "execution_runtime": """
        agent_cli agent_loop approval automations browser delegation egress egress_broker history hooks
        judgment knowledge knowledge_graph listening live_frames mcp_gateway memory participation personal_status reminders
        room_activity room_tree scheduling script_runs shell teams terminal thread_summary tool_jobs tool_system
        worker_computer workers workflow_runs
    """,
    "integrations_and_tools": """
        call_transcripts custom_tools desktop email_invites external_triggers matrix_rtc reactive_triggers
        report_publishing skill_learning slack tailnet_ssh thread_export tools voice
    """,
    "orchestration": """
        coalescing commands orchestration reply_turn router services turns
    """,
    "entrypoints": "api cli headless_runtime",
}
LAYER_NAMES = tuple(PACKAGES_BY_LAYER)
PACKAGE_LAYERS: dict[str, int] = {
    package: layer for layer, packages in enumerate(PACKAGES_BY_LAYER.values()) for package in packages.split()
}

# Prefer feature packages; adding a shared root module requires explicit ownership justification.
LOOSE_MODULE_NAMES = """
access_policy active_runs agent_cli_launchers agent_descriptions agent_modes agent_policy agent_reply_membership
agent_reply_membership_sync agents ai ai_policy ai_policy_audit ai_run_metadata ai_runtime asgi_scope atomic_file
authorization avatar_generation background_tasks bot bot_room_lifecycle bot_runtime_view bounded_bytes cancellation
claude_sdk_process command_catalog_receiver command_registry command_turn_executor constants conversation_resolver
conversation_state_writer database_runtime debug_report delivery_gateway delivery_replay detached_run
dispatch_callback_outcome dispatch_handoff dispatch_recovery_context dispatch_replay_guard dispatch_source
durable_write edit_regenerator entity_directory entity_resolution entity_rooms error_handling event_loop_stall
event_sources execution_preparation failure_text file_access file_locks file_watcher final_delivery frontend_assets
git_invocation git_urls github_app_auth github_client goal_admission goal_mode goal_rules headless heap_probe
helper_usage homeassistant_requests homeassistant_url_validation http_error_detail http_pool http_validation
inbound_turn_normalizer ingress_validation inline_byte_limits integrations interactive interactive_models
journal_dispatch json_utils legacy_delivery_replay legacy_room_settings legacy_state_root_records legacy_streaming
legacy_thread_tags logging_config loop_hooks managed_avatars managed_room_notice matrix_content_keys
matrix_filtered_state matrix_identifiers matrix_openid media_delivery media_inputs memory_scope_ids message_target
metadata_merge mid_turn mid_turn_judgment model_catalog model_catalog_receiver model_defaults model_selection
model_selection_scope model_usage monty_runtime native_compaction nested_callability orchestrator origins
owner_run_options path_confinement path_globs path_safety pending_event_worker personal_agents
personal_room_lifecycle plugin_api plugin_check plugin_context plugin_http plugin_install plugin_lifecycle
plugin_loop_hooks plugin_testing plugin_worker_relay plugin_worker_services post_response_effects postgres_utils
pre_model_preparation preload_cap prompt_message_tags prompt_templates prompts public_fetch reaction_dispatch
redaction reply_ai_run_progress reply_lifecycle reply_presentation reply_scope requester_identity
responder_availability response_activity response_admission response_lifecycle response_payload_preparation
response_runner response_shutdown_diagnostics response_sources response_turn room_agent_access room_settings
room_steward run_metadata_keys run_storage run_telemetry runtime_env_policy runtime_protocols runtime_resolution
runtime_shutdown runtime_state script_sdk secret_request_cards secret_requests server_fetch_httpx2 server_fetch_url
session_ids sqlite_utils startup_errors startup_maintenance startup_pinned_settings steward_duties stop
storage_format streaming streaming_warmup system_prompt thread_auto_reopen thread_models thread_snooze thread_tags
thread_utils thread_workflow timestamp_formatting timing tls_trust tool_approval_grants topic_generator
trafilatura_call_limit turn_continuation turn_model turn_origin turn_plan turn_policy turn_record turn_rerun
turn_restrictions turn_store user_stop_reconciliation user_turn_time vendor_telemetry
visible_response_reconciliation voice_calls workflow workflow_constants workspaces yaml_io
"""
ALLOWED_LOOSE_MODULES = frozenset(LOOSE_MODULE_NAMES.split())

ALLOWED_BIDIRECTIONAL_PACKAGE_PAIRS = frozenset(
    {
        ("agent_cli", "approval"),
        ("agent_cli", "config"),
        ("agent_cli", "tool_system"),
        ("agent_loop", "tool_system"),
        ("api", "call_transcripts"),
        ("api", "custom_tools"),
        ("api", "orchestration"),
        ("api", "slack"),
        ("approval", "delegation"),
        ("approval", "teams"),
        ("approval", "tool_jobs"),
        ("attachments", "matrix"),
        ("automations", "history"),
        ("automations", "knowledge_graph"),
        ("automations", "tool_system"),
        ("budgets", "providers"),
        ("budgets", "usage"),
        ("coalescing", "turns"),
        ("config", "delegation"),
        ("config", "matrix"),
        ("config", "mcp"),
        ("config", "providers"),
        ("config", "tool_system"),
        ("contacts", "matrix"),
        ("credentials", "providers"),
        ("credentials", "tool_system"),
        ("custom_tools", "skill_learning"),
        ("custom_tools", "tool_jobs"),
        ("custom_tools", "tool_system"),
        ("custom_tools", "tools"),
        ("delegation", "live_frames"),
        ("delegation", "session_storage"),
        ("delegation", "tool_jobs"),
        ("egress_broker", "tool_system"),
        ("event_journal", "matrix"),
        ("history", "session_storage"),
        ("history", "usage"),
        ("hooks", "tool_system"),
        ("judgment", "tool_system"),
        ("matrix", "router"),
        ("mcp", "oauth"),
        ("mcp", "tool_system"),
        ("oauth", "slack"),
        ("oauth", "tool_system"),
        ("private_storage", "workers"),
        ("providers", "usage"),
        ("session_storage", "usage"),
        ("shared_directories", "tool_system"),
        ("shared_directories", "workers"),
        ("shell", "tool_jobs"),
        ("shell", "tool_system"),
        ("tool_jobs", "tool_system"),
        ("tool_system", "workers"),
    },
)

CYCLIC_PACKAGE_NAMES = """
agent_cli agent_loop api approval attachments automations budgets call_transcripts coalescing commands
config contacts credentials custom_tools delegation desktop egress egress_broker email_invites embeddings
event_journal external_triggers history hooks judgment knowledge knowledge_graph live_frames matrix mcp
mcp_gateway memory oauth orchestration private_storage providers reactive_triggers reply_turn router
scheduling script_runs session_storage shared_directories shell skill_learning slack tailnet_ssh teams
terminal thread_export thread_summary tool_jobs tool_system tools turns usage voice worker_computer
workers workflow_runs
"""
ALLOWED_CYCLIC_PACKAGES = frozenset(CYCLIC_PACKAGE_NAMES.split())

ALLOWED_UPWARD_LAYER_EDGES = frozenset(
    {
        ("agent_cli", "tools"),
        ("approval", "desktop"),
        ("approval", "reply_turn"),
        ("call_transcripts", "api"),
        ("commands", "api"),
        ("config", "agent_cli"),
        ("config", "delegation"),
        ("config", "history"),
        ("config", "tool_system"),
        ("contacts", "hooks"),
        ("contacts", "judgment"),
        ("contacts", "tool_system"),
        ("credentials", "tool_system"),
        ("custom_tools", "api"),
        ("desktop", "services"),
        ("embeddings", "tool_system"),
        ("event_journal", "history"),
        ("event_journal", "tool_system"),
        ("matrix", "router"),
        ("matrix", "tool_system"),
        ("mcp", "tool_system"),
        ("oauth", "slack"),
        ("oauth", "tool_system"),
        ("orchestration", "api"),
        ("private_storage", "tool_system"),
        ("private_storage", "workers"),
        ("providers", "tool_system"),
        ("room_tree", "custom_tools"),
        ("session_storage", "delegation"),
        ("session_storage", "history"),
        ("shared_directories", "api"),
        ("shared_directories", "tool_system"),
        ("shared_directories", "workers"),
        ("slack", "api"),
        ("tool_jobs", "custom_tools"),
        ("tool_jobs", "desktop"),
        ("tool_system", "custom_tools"),
        ("usage", "history"),
        ("usage", "tool_system"),
        ("voice", "coalescing"),
    },
)

type Edge = tuple[str, str]
type ModuleEdgesByPackageEdge = dict[Edge, set[Edge]]


def _discover_packages() -> set[str]:
    """Find top-level directories containing Python source."""
    return {
        directory.name
        for directory in MINDROOM_SOURCE.iterdir()
        if directory.is_dir()
        and directory.name != "__pycache__"
        and any(path.is_file() for path in directory.rglob("*.py"))
    }


def _subpackage(module: str, packages: set[str]) -> str | None:
    """Identify the owning subpackage, including Tach modules declared at package granularity."""
    parts = module.split(".", 2)
    return parts[1] if len(parts) > 1 and parts[0] == "mindroom" and parts[1] in packages else None


def _package_edges(packages: set[str]) -> ModuleEdgesByPackageEdge:
    """Project declared module edges onto distinct subpackages, keeping the underlying edges for diagnostics."""
    config = tomllib.loads(TACH_CONFIG.read_text(encoding="utf-8"))
    edges: ModuleEdgesByPackageEdge = defaultdict(set)
    for module in config["modules"]:
        paths = module["paths"] if "paths" in module else [module["path"]]
        for src in paths:
            src_package = _subpackage(src, packages)
            if src_package is None:
                continue
            for dst in module.get("depends_on", []):
                dst_package = _subpackage(dst, packages)
                if dst_package is not None and src_package != dst_package:
                    edges[src_package, dst_package].add((src, dst))
    return edges


def _bidirectional_pairs(edges: set[Edge]) -> set[Edge]:
    """Find both-way package dependencies, reporting each pair once in sorted order."""
    return {(src, dst) for src, dst in edges if src < dst and (dst, src) in edges}


def _cyclic_packages(graph: dict[str, set[str]]) -> set[str]:
    """Use Tarjan's algorithm to find packages in any multi-package strongly connected component."""
    indices: dict[str, int] = {}
    low_links: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cyclic: set[str] = set()

    def visit(package: str) -> None:
        indices[package] = low_links[package] = len(indices)
        stack.append(package)
        on_stack.add(package)
        for dependency in graph[package]:
            if dependency not in indices:
                visit(dependency)
                low_links[package] = min(low_links[package], low_links[dependency])
            elif dependency in on_stack:
                low_links[package] = min(low_links[package], indices[dependency])

        if low_links[package] != indices[package]:
            return
        component = {stack.pop()}
        while package not in component:
            component.add(stack.pop())
        on_stack.difference_update(component)
        if len(component) > 1:
            cyclic.update(component)

    for package in graph:
        if package not in indices:
            visit(package)
    return cyclic


def _upward_edges(edges: set[Edge], layers: dict[str, int]) -> set[Edge]:
    """Find dependencies on higher layers; package coverage is checked separately."""
    return {(src, dst) for src, dst in edges if src in layers and dst in layers and layers[src] < layers[dst]}


def _format_module_edges(edges: set[Edge]) -> str:
    """Show the exact Tach module edges behind a package dependency."""
    return "\n".join(f"    {src} -> {dst}" for src, dst in sorted(edges))


def _assert_exact(allowlist: str, new: list[str], stale: list[str]) -> None:
    """Reject both regressions and lingering exceptions for violations that were fixed."""
    violations = [
        *(f"  New violation: {entry}" for entry in new),
        *(f"  Remove stale entry: {entry}" for entry in stale),
    ]
    assert not violations, f"{allowlist} must only shrink:\n" + "\n".join(violations)


def test_exact_loose_modules() -> None:
    """Require exact root module names, including when one name is swapped for another."""
    actual = {path.stem for path in MINDROOM_SOURCE.glob("*.py") if path.is_file() and path.stem != "__init__"}
    _assert_exact(
        "ALLOWED_LOOSE_MODULES",
        sorted(actual - ALLOWED_LOOSE_MODULES),
        sorted(ALLOWED_LOOSE_MODULES - actual),
    )


def test_every_package_has_a_layer() -> None:
    """Every top-level Python subpackage must have exactly one layer."""
    assert len(PACKAGE_LAYERS) == sum(len(names.split()) for names in PACKAGES_BY_LAYER.values()), (
        "Assign each package to only one layer"
    )
    packages = _discover_packages()
    missing = sorted(packages - PACKAGE_LAYERS.keys())
    stale = sorted(PACKAGE_LAYERS.keys() - packages)
    assert packages == PACKAGE_LAYERS.keys(), f"Update PACKAGE_LAYERS: missing {missing}; stale {stale}"


def test_exact_bidirectional_package_pairs() -> None:
    """No new bidirectional pairs; delete any exceptions that no longer apply."""
    edges = _package_edges(_discover_packages())
    actual = _bidirectional_pairs(set(edges))
    new = [
        f"{a} <-> {b}\n{_format_module_edges(edges[a, b] | edges[b, a])}"
        for a, b in sorted(actual - ALLOWED_BIDIRECTIONAL_PACKAGE_PAIRS)
    ]
    stale = [str(pair) for pair in sorted(ALLOWED_BIDIRECTIONAL_PACKAGE_PAIRS - actual)]
    _assert_exact("ALLOWED_BIDIRECTIONAL_PACKAGE_PAIRS", new, stale)


def test_exact_cyclic_packages() -> None:
    """No package may join a cycle or remain allowlisted once it has left all cycles."""
    packages = _discover_packages()
    graph: dict[str, set[str]] = {package: set() for package in packages}
    for src, dst in _package_edges(packages):
        graph[src].add(dst)
    actual = _cyclic_packages(graph)
    _assert_exact(
        "ALLOWED_CYCLIC_PACKAGES",
        sorted(actual - ALLOWED_CYCLIC_PACKAGES),
        sorted(ALLOWED_CYCLIC_PACKAGES - actual),
    )


def test_exact_upward_layer_edges() -> None:
    """No new upward dependencies; delete any exceptions for edges that are gone."""
    edges = _package_edges(_discover_packages())
    actual = _upward_edges(set(edges), PACKAGE_LAYERS)
    new = [
        f"{src} ({LAYER_NAMES[PACKAGE_LAYERS[src]]}) -> {dst} ({LAYER_NAMES[PACKAGE_LAYERS[dst]]})\n"
        f"{_format_module_edges(edges[src, dst])}"
        for src, dst in sorted(actual - ALLOWED_UPWARD_LAYER_EDGES)
    ]
    stale = [str(edge) for edge in sorted(ALLOWED_UPWARD_LAYER_EDGES - actual)]
    _assert_exact("ALLOWED_UPWARD_LAYER_EDGES", new, stale)


def test_bidirectional_pairs_find_two_package_cycle() -> None:
    """Only the edges with reversals participate in the two-package cycle."""
    assert _bidirectional_pairs({("a", "b"), ("b", "a"), ("b", "c")}) == {("a", "b")}


def test_cyclic_packages_find_three_package_cycle() -> None:
    """A longer cycle does not need a bidirectional pair and excludes incoming and outgoing neighbors."""
    graph = {"a": {"b"}, "b": {"c", "out"}, "c": {"a"}, "in": {"a"}, "out": set()}
    assert _cyclic_packages(graph) == {"a", "b", "c"}


def test_upward_edges_find_only_lower_to_higher_dependencies() -> None:
    """Edges within a layer and downward edges are not violations."""
    edges = {("low", "high"), ("high", "low"), ("high", "peer")}
    assert _upward_edges(edges, {"low": 0, "high": 1, "peer": 1}) == {("low", "high")}
