"""Agent loader that reads agent configurations from YAML file."""

from __future__ import annotations

import asyncio
import functools
import inspect
from collections.abc import Buffer, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mindroom.tools  # noqa: F401
from mindroom import constants
from mindroom.agent_cli.cli_shell_window import (
    STANDARD_CLI_NOTE,
    cli_callable,
    standard_cli_eligible,
    wrap_native_shell_window,
)
from mindroom.agent_loop.build import AgentBuild, AgentSurface
from mindroom.agent_loop.prompt import (
    MARKDOWN_OUTPUT_FORMAT,
    PromptSpec,
    join_sections,
    matrix_markdown_output_format,
)
from mindroom.agent_loop.spec import AgentSpec
from mindroom.agent_loop.tools import offered_toolkits, toolkit_instructions
from mindroom.ai_policy import with_agent_ai_policy_scope
from mindroom.approval.tool_approval import (
    ToolApprovalScriptError,
    approval_policy_names,
    evaluate_tool_approval,
    tool_may_require_approval,
    toolkit_approval_alias,
)
from mindroom.config.judgment_resolution import participation
from mindroom.config.models import EffectiveToolConfig
from mindroom.config.resolution import memory_backend
from mindroom.config.worker_backend import (
    WorkerBackendKind,
    auxiliary_scratch_selected,
    scratch_workers_enabled,
    worker_backend_kind,
)
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.code_mode import code_mode_callable
from mindroom.custom_tools.computer_announcement import computer_announcement_middleware
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.local_subagent_shell import LocalSubagentShell
from mindroom.custom_tools.subagent_parent import SubagentParentTools
from mindroom.custom_tools.tool_payloads import custom_tool_payload
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation.lifecycle import (
    active_delegation_edges,
    execution_caller_access,
    live_delegation_config,
    reauthorize_child,
    running_child_job_turn,
    running_child_run,
)
from mindroom.delegation.personas import (
    caller_toolkit_names,
    persona_allows,
    persona_tool_policy,
    require_built_persona_tools,
)
from mindroom.delegation.state import child_execution_identity, is_delegation_function
from mindroom.delegation.workers import local_sandbox_caller_root
from mindroom.desktop.credentials import has_ready_self_service_desktop
from mindroom.egress_broker.env import egress_broker_serves_workers
from mindroom.entity_resolution import entity_identity_registry
from mindroom.error_handling import MinimalModeUnavailableError, minimal_mode_failure_message
from mindroom.failure_text import failure_text
from mindroom.goal_mode import REFUSED_GOAL_START_TOOL_OFFER, START_GOAL_TOOL_OFFER
from mindroom.hooks.context import HookBindings
from mindroom.knowledge.search import KNOWLEDGE_SEARCH_TOOL_NAME
from mindroom.llm.provider import (
    DeferredTools,
    ModelRequest,
    RequestOverrides,
)
from mindroom.logging_config import get_logger
from mindroom.mcp.registry import cached_mcp_function_names
from mindroom.mcp.toolkit import MindRoomMCPToolkit
from mindroom.path_confinement import read_regular_file_within_root
from mindroom.preload_cap import cap_preload_text
from mindroom.prompt_templates import openai_compat_identity, render_prompt_template
from mindroom.providers import registry as provider_registry
from mindroom.runtime_resolution import (
    ResolvedAgentRuntime,
    resolve_agent_execution,
    resolve_agent_runtime,
    resolve_agent_storage,
)
from mindroom.scheduling.scheduled_tool_calls import SCHEDULED_CALL_READERS, bind_live_tools, unschedulable_reason
from mindroom.shared_directories.paths import describe_agent_pending_invitations, describe_agent_shared_directories
from mindroom.system_prompt import render_session_context
from mindroom.timing import timed, timed_block
from mindroom.tool_jobs.authorization import authority_snapshot
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_jobs.execution import (
    JobActor,
    approval_can_run_as_job,
    assembled_job_tools,
    bind_inline_call_authority,
    with_job_admission,
)
from mindroom.tool_jobs.settings import background_tool_jobs_enabled, toolkit_is_background_excluded
from mindroom.tool_system import toolkit_builder
from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit
from mindroom.tool_system.agent_tools import AgentTools, offered_without_room, turn_keeps_room_tools
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.declarations import ToolFileAccess
from mindroom.tool_system.dynamic_toolkits import DeferredToolkit, ToolDeferral, defer_toolkit
from mindroom.tool_system.output_files import ToolOutputFilePolicy, current_tool_workdir
from mindroom.tool_system.owner_tools import (
    OwnerToolOffer,
    reserved_owner_tool_names,
    tool_output_offer,
    without_reserved_tools,
)
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.skills import SKILL_FUNCTION_NAMES, build_skills_toolkit
from mindroom.tool_system.sync_entrypoint import run_sync_tool_entrypoint
from mindroom.tool_system.tool_environment import current_shell_scratch
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT, AdaptedToolkit, ToolGate, ToolOutcome
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkit_connections import run_connection
from mindroom.tool_system.toolkits import (
    adapt_toolkit,
    with_offered_instructions,
)
from mindroom.tool_system.worker_routing import (
    agent_workspace_root_path,
    execution_channel,
    resolve_agent_owned_path,
)
from mindroom.tools.filesystem import with_view_file_hint
from mindroom.workers.backend_kinds import worker_mounts_agent_workspace
from mindroom.workspaces import MIND_TEMPLATE_CONTEXT_FILES, MIND_WORKSPACE_TEMPLATE, ensure_workspace_template

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from contextlib import AbstractContextManager

    from mindroom.agent_loop.build import InlineToolApproval
    from mindroom.agent_modes import AgentMode
    from mindroom.config.agent import AgentConfig
    from mindroom.config.main import Config
    from mindroom.config.models import FileAccess
    from mindroom.config.resolution import ResolvedAgent
    from mindroom.delegation.state import DelegationExecutor, SubagentPersona
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.knowledge.search import AgentKnowledge
    from mindroom.llm.provider import ModelProvider
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.declarations import ApprovalAlias
    from mindroom.tool_system.invocation import ToolCall, ToolMiddleware, ToolNext
    from mindroom.tool_system.placement import ToolPlacement
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.skills import RefusedWorkspaceSkill, SkillsToolkit
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import (
        ExecutionChannel,
        ResolvedWorkerTarget,
        ToolExecutionIdentity,
        WorkerScope,
    )
    from mindroom.turn_model import TurnModel
    from mindroom.workers.models import WorkerSandboxConfig

logger = get_logger(__name__)

_DEFAULT_MIND_AGENT_NAME = "mind"
_PROJECTED_WORKER_ASSET_PATH_PREFIXES = (
    "./.mindroom-worker-assets/",
    ".mindroom-worker-assets/",
)
_MAX_WORKSPACE_CONTEXT_FILE_BYTES = 1 << 20
_NO_OUTPUT_REDIRECT_TOOLKITS = frozenset(
    {
        "calculator",
        "compact_context",
        "dynamic_tools",
        "egress_credentials",
        "oauth_connections",
        "personal_status",
        "polls",
        "python_sandbox",
        "react",
        "reminders",
        "report_publishing",
        "shared_directories",
        "skill_manage",
        "sleep",
        "stop_reply",
        "temporary_secrets",
        "thread_links",
        "thread_model",
        "thread_move",
        "thread_resolution",
        "thread_snooze",
        "thread_summary",
        "todo",
    },
)


@dataclass(frozen=True)
class _PreloadChunk:
    """One preloaded context file: its path as ``title`` and its text; the preload cuts only what it renders."""

    title: str
    body: str


@dataclass(frozen=True)
class _ToolkitEntry:
    """One toolkit an agent's run offers: what the run offers of it and, for a configured one, the toolkit built for it.

    ``adapted`` holds the functions a run may offer of the toolkit, adapted once right after the toolkit was built,
    each naming the authored toolkit it is offered from; every assembly step leaves functions out of it, never out of
    the built toolkit, and once the assembly resolved names across toolkits it holds only the functions a run offers.
    ``toolkit`` is the concrete toolkit built for a configured entry, which tool jobs check a call's grant and
    exclusions by; None for a toolkit generated for the agent, the knowledge search and the skills. ``deferral`` is set
    for a toolkit whose functions stay off the provider request until tool search finds them.
    """

    adapted: AdaptedToolkit
    toolkit: Toolkit | None = None
    deferral: ToolDeferral | None = None

    owner_offer: OwnerToolOffer | None = None


@dataclass(frozen=True)
class _PromptToolCapabilities:
    """Which optional instructions match the tool surface the agent can use."""

    output_redirect: bool = False
    skill_authoring: bool = False
    egress_credentials: bool = False
    temporary_secrets: bool = False


@dataclass(frozen=True)
class _AgentToolAssembly:
    """Toolkits and dynamic-tool visibility assembled for one agent instance."""

    # Every toolkit a run offers, in offer order: the configured ones, then the ones generated beside them, each
    # holding only the functions a run offers of it.
    entries: tuple[_ToolkitEntry, ...]
    # The instructions the prompt shows of them.
    instructions: tuple[str, ...]
    local_tool_names: tuple[str, ...]
    worker_routed_tool_names: tuple[str, ...]
    cli_deferred: tuple[DeferredAgentToolkit, ...]
    cli_shell: bool
    private_shell_scratch: bool
    named_workers: bool
    prompt_tools: _PromptToolCapabilities
    skills: SkillsToolkit | None
    # The tool-call policy the loop runs around every call, the hook bridge; a browser's computer announcement is
    # its functions' own.
    tool_middleware: tuple[ToolMiddleware, ...]

    @property
    def has_offered_tools(self) -> bool:
        """Return whether the assembly offers any tool function or CLI-deferred toolkit."""
        return any(entry.adapted.functions for entry in self.entries) or bool(self.cli_deferred)

    @property
    def toolkits(self) -> tuple[AdaptedToolkit, ...]:
        """Return the toolkits a run offers, in offer order."""
        return tuple(entry.adapted for entry in self.entries)

    def job_sources(self) -> tuple[tuple[Toolkit, ToolFunction], ...]:
        """Return each function a run offers of a configured toolkit with the toolkit built for it, as tool jobs see it."""
        return tuple(
            (entry.toolkit, function)
            for entry in self.entries
            if entry.toolkit is not None
            for function in entry.adapted.functions
        )

    @cached_property
    def deferred_toolkits(self) -> tuple[DeferredToolkit, ...]:
        """Return each deferred toolkit with the functions a run offers of it, which only tool search shows."""
        return tuple(
            DeferredToolkit(entry.deferral, entry.adapted.functions)
            for entry in self.entries
            if entry.deferral is not None
        )

    @cached_property
    def prompt_deferred_toolkits(self) -> tuple[DeferredToolkit, ...]:
        """The deferred toolkits listed in discovery guidance, excluding private owner offers."""
        return tuple(
            DeferredToolkit(entry.deferral, entry.adapted.functions)
            for entry in self.entries
            if entry.deferral is not None and entry.adapted.functions and entry.owner_offer is None
        )

    @property
    def deferred_tool_names(self) -> tuple[str, ...]:
        """Return deferred domains named in the native discovery guidance."""
        return tuple(dict.fromkeys(toolkit.deferral.domain_name for toolkit in self.prompt_deferred_toolkits))

    @property
    def deferred_wire_tool_names(self) -> frozenset[str]:
        """Return deferred wire names from the final projected toolkit surface."""
        return frozenset(
            function_name for deferred in self.deferred_toolkits for function_name in deferred.wire_function_names
        )

    @cached_property
    def code_mode_only_functions(self) -> dict[str, list[ToolFunction]]:
        """Group nested-only functions by their discovery namespace, in offer order."""
        grouped: dict[str, list[ToolFunction]] = {}
        for entry in self.entries:
            if not entry.adapted.model_visible:
                for function in entry.adapted.functions:
                    grouped.setdefault(function.registered_toolkit or "agent", []).append(function)
        return grouped


@dataclass(frozen=True)
class _AgentRoleContext:
    """The fully rendered role prompt for one agent instance and the preload files it was rendered from."""

    role: str
    context_documents: tuple[_PreloadChunk, ...]

    def workspace_context_files(self, workspace_root: Path) -> list[str]:
        """List loaded context files that Bash can read relative to its workspace."""
        paths = (Path(document.title) for document in self.context_documents)
        return [path.relative_to(workspace_root).as_posix() for path in paths if path.is_relative_to(workspace_root)]


def _workspace_template(config: Config, agent_name: str) -> str | None:
    """Return the template an agent's workspace starts from: 'mind', a config-relative directory, or None."""
    if (instance := config.personal_agent_instance(agent_name)) is not None:
        return config.personal_agents[instance.template].workspace_template
    agent_config = config.agents[agent_name]
    uses_mind_starter = (
        agent_name == _DEFAULT_MIND_AGENT_NAME
        and agent_config.private is None
        and memory_backend(config, agent_name) == "file"
        and tuple(agent_config.context_files) == MIND_TEMPLATE_CONTEXT_FILES
    )
    return MIND_WORKSPACE_TEMPLATE if uses_mind_starter else None


def _ensure_agent_workspace(config: Config, agent_name: str, runtime_paths: constants.RuntimePaths) -> None:
    """Copy the files an agent's workspace template has that its workspace lacks, overwriting nothing."""
    template = _workspace_template(config, agent_name)
    if template is None:
        return
    workspace_path = agent_workspace_root_path(runtime_paths.storage_root, agent_name)
    try:
        ensure_workspace_template(
            workspace_path,
            template=template
            if template == MIND_WORKSPACE_TEMPLATE
            else constants.config_relative_path(template, runtime_paths),
        )
    except (OSError, ValueError) as exc:
        # Worker code writes the workspace; a planted entry must not fail every agent build.
        logger.warning("agent_workspace_scaffold_skipped", agent=agent_name, path=str(workspace_path), error=str(exc))


def ensure_default_agent_workspaces(config: Config, runtime_paths: constants.RuntimePaths) -> None:
    """Materialize every agent's workspace template under the active runtime storage root."""
    for agent_name in config.agents:
        _ensure_agent_workspace(config, agent_name, runtime_paths)


def agent_build_can_overlap_file_memory(agent_name: str, config: Config, storage_path: Path) -> bool:
    """Return True when it is safe to overlap agent construction with file-memory reads."""
    if _workspace_template(config, agent_name) is None:
        return True
    memory_path = agent_workspace_root_path(storage_path, agent_name) / "MEMORY.md"
    return memory_path.is_file()


def _get_mind_runtime_context(agent_name: str, config: Config, runtime_paths: constants.RuntimePaths) -> str:
    """Render live installation facts for the default Mind agent and agents given its starter files."""
    if agent_name != _DEFAULT_MIND_AGENT_NAME and _workspace_template(config, agent_name) != MIND_WORKSPACE_TEMPLATE:
        return ""
    homeserver = constants.runtime_matrix_homeserver(runtime_paths=runtime_paths)
    return f"\n## MindRoom Runtime\n- Active Matrix homeserver: `{homeserver}`\n"


def _load_context_files(
    context_files: list[Path | str],
    runtime_paths: constants.RuntimePaths,
    agent_name: str | None = None,
    storage_path: Path | None = None,
    *,
    workspace_root: Path,
) -> list[_PreloadChunk]:
    """Load configured context files; ``Path`` entries and agent-owned strings are workspace files."""
    loaded_parts: list[_PreloadChunk] = []
    for raw_path in context_files:
        owning_workspace: Path | None = None
        if isinstance(raw_path, Path):
            resolved_path = raw_path
            owning_workspace = workspace_root
        elif raw_path.startswith(_PROJECTED_WORKER_ASSET_PATH_PREFIXES):
            resolved_path = constants.resolve_config_relative_path(raw_path, runtime_paths)
        elif agent_name is not None and storage_path is not None:
            try:
                resolved_path = resolve_agent_owned_path(
                    raw_path,
                    agent_name=agent_name,
                    base_storage_path=storage_path,
                )
            except ValueError:
                # A link agent code planted out of the workspace is refused, not an agent-build failure.
                logger.warning("context_file_refused", agent=agent_name, path=raw_path, error_type="ValueError")
                continue
            owning_workspace = agent_workspace_root_path(storage_path, agent_name).resolve()
        else:
            resolved_path = constants.resolve_config_relative_path(raw_path, runtime_paths)
        body = _read_context_file(resolved_path, workspace_root=owning_workspace, agent_name=agent_name)
        if body is None:
            continue
        loaded_parts.append(
            # The title is the full path so the rendered prompt tells the
            # model exactly which file on disk each part came from.
            _PreloadChunk(
                title=str(resolved_path),
                body=body,
            ),
        )
    return loaded_parts


@timed("system_prompt_assembly.agent_create.context_file_read")
def _read_context_file(resolved_path: Path, *, workspace_root: Path | None, agent_name: str | None) -> str | None:
    """Return one context file's text, or warn and return ``None`` when it is missing or refused."""
    try:
        if workspace_root is None:
            payload = resolved_path.read_bytes()
        else:
            relative_path = resolved_path.relative_to(workspace_root)
            payload = read_regular_file_within_root(
                workspace_root,
                relative_path,
                max_bytes=_MAX_WORKSPACE_CONTEXT_FILE_BYTES,
                truncate=True,
            )
    except FileNotFoundError:
        logger.warning("context_file_not_found", agent=agent_name, path=str(resolved_path))
        return None
    except (OSError, ValueError) as exc:
        logger.warning("context_file_refused", agent=agent_name, path=str(resolved_path), error_type=type(exc).__name__)
        return None
    if len(payload) >= _MAX_WORKSPACE_CONTEXT_FILE_BYTES:
        logger.warning("context_file_truncated", agent=agent_name, path=str(resolved_path))
    # The preload counts the file as it is, so nothing is stripped before its cut.
    return payload.decode("utf-8", errors="replace")


def _render_context_chunks(
    chunks: list[_PreloadChunk],
    *,
    agent_name: str,
    section_heading: str,
    max_chars: int,
    cut_marker_template: str,
) -> str:
    """Render each non-empty file under its path, cut on its own to ``max_chars`` and marked where it was cut."""
    rendered: list[str] = []
    for chunk in chunks:
        kept, cut = cap_preload_text(chunk.body, max_chars)
        parts = [kept.strip()]
        if cut:
            logger.warning(
                "context_file_preload_cut",
                agent=agent_name,
                path=chunk.title,
                max_preload_file_chars=max_chars,
            )
            parts.append(render_prompt_template(cut_marker_template, path=chunk.title, max_chars=max_chars))
        if block := "\n".join(part for part in parts if part):
            rendered.append(f"### {chunk.title}\n{block}")
    if not rendered:
        return ""
    return f"{section_heading}\n" + "\n\n".join(rendered) + "\n\n"


@timed("system_prompt_assembly.agent_create.preloaded_files")
def _render_preloaded_files(
    agent_name: str,
    agent_config: AgentConfig,
    max_preload_file_chars: int,
    *,
    personality_section_heading: str,
    cut_marker_template: str,
    workspace_context_files: tuple[Path, ...],
    workspace_root: Path,
    context_documents: list[_PreloadChunk],
    storage_path: Path,
    runtime_paths: constants.RuntimePaths,
) -> str:
    """Render the configured and workspace context files as the role's preload section, each cut on its own.

    This is evaluated each time one agent instance is created.
    The normal Matrix and OpenAI-compatible request paths build fresh agent
    instances per reply/request, so edits in the canonical agent workspace are
    reflected on the next reply without a process restart.
    """
    personality_chunks: list[_PreloadChunk] = []
    context_files: list[Path | str] = [*agent_config.context_files, *workspace_context_files]
    if context_files:
        personality_chunks = _load_context_files(
            context_files,
            runtime_paths,
            agent_name,
            storage_path,
            workspace_root=workspace_root,
        )

    # CLI reads get each whole file stripped, as before; the preload cuts the text as it is.
    context_documents.extend(replace(chunk, body=chunk.body.strip()) for chunk in personality_chunks)
    return _render_context_chunks(
        personality_chunks,
        agent_name=agent_name,
        section_heading=personality_section_heading,
        max_chars=max_preload_file_chars,
        cut_marker_template=cut_marker_template,
    )


def _file_mode_knowledge_instruction_block(
    knowledge_base_ids: tuple[str, ...],
    config: Config,
    workspace_root: Path,
) -> str | None:
    """Describe workspace-accessible file-only knowledge bases to the model."""
    lines = [
        "File-only knowledge bases are available in the workspace.",
        "Use filesystem tools such as grep, ls, and read_file instead of search_knowledge_base for these sources.",
        "Available file-only sources:",
    ]
    source_lines: list[str] = []
    for base_id in knowledge_base_ids:
        base_config = config.get_knowledge_base_config(base_id)
        if base_config.mode != "files":
            continue
        relative_path = Path("knowledge") / base_id
        resolved_path = workspace_root / relative_path
        if not resolved_path.exists():
            continue
        description = " ".join(base_config.description.split()) or "No description configured."
        source_lines.append(f"- {base_id}: `{relative_path.as_posix()}`. {description}")
    if not source_lines:
        return None
    return "\n".join([*lines, *source_lines])


def _offered_entries(
    entries: Sequence[_ToolkitEntry],
    *,
    agent_name: str,
    owner_tool_offers: tuple[OwnerToolOffer, ...] = (),
) -> tuple[tuple[_ToolkitEntry, ...], dict[str, set[str]]]:
    """Return ``entries``, each holding only the functions a run offers of it, and by tool the functions left out.

    A run offers one function per name. An MCP function leaves whenever another toolkit offers its name, because its
    server's catalog chooses that name and can change it without anyone editing the config, so a new remote tool
    never shadows a local function or another server's; every other
    name keeps its first function (``offered_toolkits``). A configured toolkit whose every function another took is
    reported. A ``filesystem`` read that cannot decode an image names ``view_file`` when the run offers it and it finds the file.
    """
    viewer = next((entry.toolkit for entry in entries if isinstance(entry.toolkit, AttachmentTools)), None)
    reserved = reserved_owner_tool_names(owner_tool_offers)
    projected = tuple(replace(entry, adapted=without_reserved_tools(entry.adapted, reserved)) for entry in entries)
    owner_entries = tuple(_ToolkitEntry(offer.project(), owner_offer=offer) for offer in owner_tool_offers)
    project = _without_colliding_mcp_functions((*projected, *owner_entries), agent_name=agent_name)
    entries = (*entries, *owner_entries)
    offered = with_view_file_hint(
        offered_toolkits(project, agent=agent_name),
        viewer.views if viewer is not None else None,
    )
    offered_entries: list[_ToolkitEntry] = []
    left_out: dict[str, set[str]] = {}
    for entry, toolkit in zip(entries, offered, strict=True):
        offered_entries.append(replace(entry, adapted=toolkit))
        if entry.toolkit is not None and entry.adapted.functions and not toolkit.functions:
            logger.warning(
                "Configured toolkit exposes no unique model functions because function names collide",
                agent=agent_name,
                toolkit=toolkit.name,
                function_names=sorted(function.name for function in entry.adapted.functions),
            )
        offered_names = {function.name for function in toolkit.functions}
        for function in entry.adapted.functions:
            if function.name not in offered_names and function.registered_toolkit is not None:
                left_out.setdefault(function.registered_toolkit, set()).add(function.name)
    return tuple(offered_entries), left_out


def _without_colliding_mcp_functions(entries: Sequence[_ToolkitEntry], *, agent_name: str) -> list[AdaptedToolkit]:
    """Return the toolkits of ``entries``, each MCP one without the functions whose name another toolkit offers."""
    owners: dict[str, list[_ToolkitEntry]] = {}
    for entry in entries:
        for function in entry.adapted.functions:
            owners.setdefault(function.name, []).append(entry)
    toolkits: list[AdaptedToolkit] = []
    for entry in entries:
        toolkit = entry.adapted
        if isinstance(entry.toolkit, MindRoomMCPToolkit):
            kept: list[ToolFunction] = []
            for function in toolkit.functions:
                others = [*dict.fromkeys(owner.adapted.name for owner in owners[function.name] if owner is not entry)]
                if not others:
                    kept.append(function)
                    continue
                logger.warning(
                    "Hiding an MCP function whose name another toolkit offers",
                    agent=agent_name,
                    toolkit=toolkit.name,
                    function_name=function.name,
                    colliding_toolkits=others,
                )
            toolkit = replace(toolkit, functions=tuple(kept))
        toolkits.append(toolkit)
    return toolkits


@timed("system_prompt_assembly.agent_create.model_instance")
def _build_agent_model_provider(
    config: Config,
    runtime_paths: constants.RuntimePaths,
    model_name: str,
    execution_identity: ToolExecutionIdentity | None,
) -> ModelProvider:
    """Build one agent's model provider while preserving prompt-assembly timing attribution."""
    return provider_registry.build_model_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
    )


def _has_path_tools(tool_names: tuple[str, ...], *, tools: ToolRegistry) -> bool:
    """Return whether any offered tool honors the agent's ``file_access`` setting."""
    return any(
        (metadata := tools.get(name)) is not None and metadata.file_access is ToolFileAccess.AGENT
        for name in tool_names
    )


def _format_tool_list(names: tuple[str, ...]) -> str:
    return ", ".join(f"`{name}`" for name in names) if names else "none"


def _file_access_environment_lines(
    *,
    show_file_access: bool,
    file_access: FileAccess,
    workdir: Path | None,
    workspace_root: Path,
    unconfined_tool_names: tuple[str, ...],
    primary_only_unconfined_tool_names: tuple[str, ...],
    shared_directories: tuple[str, ...],
    pending_shared_directory_invitations: tuple[str, ...],
) -> list[str]:
    """Build actionable file-access, workdir, shared-directory, and unconfined-tool lines."""
    lines: list[str] = []
    if show_file_access:
        file_access_description = {
            "workspace": "agent workspace and attachments only"
            if workdir is None
            else "`filesystem`: the workdir and your saved tool outputs, read-only outside the workdir; "
            "`view_file`: the workdir; other path tools: agent workspace and attachments only",
            "unrestricted": "any path the tool's process can reach",
        }[file_access]
        lines.append(f"- File access for path tools: `{file_access}` ({file_access_description}).")
    if workdir is not None:
        # The prompt and the tools name workspace files by relative paths, which the workdir's tools resolve there.
        lines.append(
            f"- Workdir: `{workdir}`, where `shell` runs and `filesystem` resolves relative paths; "
            "code that `python` runs uses this process's current directory, so give it absolute paths. "
            "Your workspace, which holds your skills, subagent profiles, saved tool outputs, and delegation records, "
            f"is `{workspace_root}`; name files there by absolute path.",
        )
    if shared_directories:
        lines.append(f"- Shared directories: {', '.join(shared_directories)}.")
    if pending_shared_directory_invitations:
        lines.append(
            "- Pending shared directory invitations; ask your user before accepting or declining: "
            f"{', '.join(pending_shared_directory_invitations)}.",
        )
    if file_access == "workspace":
        confinement = "by file_access" if show_file_access else "to the agent workspace"
        if unconfined_tool_names:
            lines.append(
                f"- Not confined {confinement} (only a worker isolates them): {_format_tool_list(unconfined_tool_names)}.",
            )
        if primary_only_unconfined_tool_names:
            lines.append(
                f"- Not confined {confinement} and unable to run in a worker (trusted primary runtime only): "
                f"{_format_tool_list(primary_only_unconfined_tool_names)}.",
            )
    return lines


def _render_tool_execution_environment(
    *,
    runtime_paths: constants.RuntimePaths,
    local_tool_names: tuple[str, ...],
    worker_routed_tool_names: tuple[str, ...],
    has_path_tools: bool,
    has_other_tools: bool = False,
    worker_scope: WorkerScope | None,
    file_access: FileAccess,
    workdir: Path | None,
    workspace_root: Path,
    unconfined_tool_names: tuple[str, ...],
    primary_only_unconfined_tool_names: tuple[str, ...],
    shared_directories: tuple[str, ...],
    pending_shared_directory_invitations: tuple[str, ...],
) -> str:
    """Describe effective per-tool execution routing and file access to the model, and where a workdir moves them."""
    has_tools = bool(local_tool_names or worker_routed_tool_names or has_other_tools)
    file_access_lines = _file_access_environment_lines(
        show_file_access=has_tools
        and bool(worker_routed_tool_names or has_path_tools or workdir is not None or shared_directories),
        file_access=file_access,
        workdir=workdir if has_tools else None,
        workspace_root=workspace_root,
        unconfined_tool_names=unconfined_tool_names if has_tools else (),
        primary_only_unconfined_tool_names=primary_only_unconfined_tool_names if has_tools else (),
        shared_directories=shared_directories,
        pending_shared_directory_invitations=pending_shared_directory_invitations,
    )

    if not worker_routed_tool_names:
        if not file_access_lines:
            return ""
        return "\n".join(["## Tool Execution Environment", *file_access_lines])

    backend = worker_backend_kind(runtime_paths)
    lines = [
        "## Tool Execution Environment",
        f"- Local tools (primary MindRoom runtime): {_format_tool_list(local_tool_names)}.",
        f"- Worker-routed tools: {_format_tool_list(worker_routed_tool_names)}.",
        f"- Worker backend: `{backend.value}`.",
    ]
    if backend is WorkerBackendKind.STATIC_RUNNER:
        lines.append(
            "- Worker reuse: requests use the configured static runner; no per-user or per-agent "
            "worker state boundary is selected.",
        )
    else:
        scope_description = {
            None: "one runtime for this agent within the current tenant or account",
            "shared": "one runtime for this agent, shared by all users",
            "user": "one runtime for this user, shared across this user's agents",
            "user_agent": "one runtime used only by this user-agent pair",
        }[worker_scope]
        lines.extend(
            (
                f"- Worker reuse: {scope_description}.",
                "- Worker state persists across turns for that scope "
                "(stopped/scaled down when idle; persisted files and caches are kept).",
            ),
        )
    lines.extend(file_access_lines)
    lines.append("- Execution location is determined per tool; this agent is not sandboxed as a whole.")
    return "\n".join(lines)


def _unconfined_tool_names(
    tool_names: tuple[str, ...],
    *,
    tools: ToolRegistry,
    requires_primary_runtime: bool,
) -> tuple[str, ...]:
    """Return sorted tools not confined by file_access, split by whether a worker can isolate them."""
    return tuple(
        sorted(
            name
            for name in tool_names
            if (metadata := tools.get(name)) is not None
            and metadata.file_access is ToolFileAccess.UNCONFINED
            and metadata.requires_primary_runtime is requires_primary_runtime
        ),
    )


def _build_dynamic_tooling_instruction_block(
    config: Config,
    deferred_toolkits: Sequence[DeferredToolkit],
) -> str | None:
    """Return the static deferred-tool catalog for portable tool search."""
    catalog = {
        deferred.deferral.domain_name: deferred.deferral.description.strip()
        for deferred in deferred_toolkits
        if deferred.wire_function_names
    }
    if not catalog:
        return None
    return config.render_prompt(
        "DYNAMIC_TOOLING_INSTRUCTION_TEMPLATE",
        tool_catalog="\n".join(
            f"{name} - {description}" if description else name for name, description in catalog.items()
        ),
    )


def _keep_functions(toolkit: AdaptedToolkit, keep: Callable[[ToolFunction], bool]) -> AdaptedToolkit:
    """Return ``toolkit`` offering only the functions ``keep`` accepts."""
    return replace(toolkit, functions=tuple(function for function in toolkit.functions if keep(function)))


def _approval_may_gate(
    config: Config,
    tools: ToolRegistry,
    function_name: str,
    registered_tool_name: str,
    *,
    agent_name: str | None = None,
) -> bool:
    """Return whether a config approval rule may gate one function of the tool registered as this name in ``tools``."""
    return any(
        tool_may_require_approval(config, name, agent_name=agent_name)
        for name in approval_policy_names(config, tools, registered_tool_name, function_name)
    )


async def non_resumable_alias_refusal_message(
    function_name: str,
    call_args: Mapping[str, Any],
    *,
    config: Config,
    alias: ApprovalAlias,
) -> str | None:
    """Return a refusal message if a non-resumable opt-in alias call requires approval, or None to proceed."""
    context = get_tool_runtime_context()
    if context is not None:
        try:
            requires_approval, _ = await evaluate_tool_approval(
                context.current_config,
                context.runtime_paths,
                function_name,
                dict(call_args),
                context.agent_name,
                alias,
            )
        except ToolApprovalScriptError as exc:
            return (
                f"{function_name} call refused because approval evaluation failed in this non-resumable context: {exc}"
            )
    elif tool_may_require_approval(config, function_name):
        requires_approval = True
    else:
        try:
            judged = await asyncio.to_thread(alias.judge, call_args)
        except Exception:
            requires_approval = True
        else:
            requires_approval = not (
                isinstance(judged, Sequence) and not isinstance(judged, str | Buffer) and len(judged) == 0
            )
    if not requires_approval:
        return None
    return (
        f"{function_name} call requires approval under {alias.judged_as!r} rules "
        "and cannot run in this non-resumable context."
    )


def _wrap_non_resumable_alias_entrypoint(
    function: ToolFunction,
    *,
    config: Config,
    alias: ApprovalAlias,
) -> ToolFunction:
    """Guard an opt-in alias-gated function on a non-resumable surface, refusing only calls needing approval."""
    original = function.entrypoint

    def _refuse(message: str) -> ToolOutcome:
        return ToolOutcome(
            content=custom_tool_payload(function.name, "error", message=message),
            is_error=True,
            refused_by="approval",
        )

    @functools.wraps(original)
    async def guarded(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if args:
            try:
                call_args = dict(inspect.signature(original).bind_partial(*args, **kwargs).arguments)
            except TypeError:
                return _refuse(
                    f"{function.name} call requires approval under {alias.judged_as!r} rules "
                    "and cannot run in this non-resumable context.",
                )
        else:
            call_args = dict(kwargs)

        if (
            refusal := await non_resumable_alias_refusal_message(
                function.name,
                call_args,
                config=config,
                alias=alias,
            )
        ) is not None:
            return _refuse(refusal)
        if inspect.iscoroutinefunction(original) or inspect.isasyncgenfunction(original):
            result = original(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result
        return await run_sync_tool_entrypoint(partial(original, *args, **kwargs))

    return replace(function, entrypoint=guarded)


def _apply_tool_approval_capability(
    adapted: AdaptedToolkit,
    toolkit: Toolkit,
    config: Config,
    *,
    tools: ToolRegistry,
    registered_tool_name: str,
    resumable: bool,
    inline_approval: bool = False,
    approvals_as_jobs: bool,
    agent_name: str | None = None,
) -> AdaptedToolkit:
    """Apply the approval rules to the functions of ``adapted``, the toolkit ``toolkit`` was adapted to.

    Without approval support, hide functions that can ask for confirmation, including through an approval alias.
    An alias that opts into non-resumable passthrough stays available but refuses calls that need approval.
    When approvals are supported, a policy gate asks on the calling turn unless ``approvals_as_jobs`` lets the call
    ask as its job's first phase. A subagent call's own approval stays with the calling turn.
    """

    def offered_non_resumable(function: ToolFunction, *, own_may_gate: bool, may_gate: bool) -> ToolFunction | None:
        if function.gate is ToolGate.CONFIRM or own_may_gate:
            return None
        if not may_gate:
            return function
        alias = toolkit_approval_alias(config, tools, registered_tool_name, function.name)
        return (
            _wrap_non_resumable_alias_entrypoint(function, config=config, alias=alias)
            if alias is not None and alias.allow_non_resumable_passthrough
            else None
        )

    def offered(function: ToolFunction) -> ToolFunction | None:
        if function.require_explicit_approval and job_owns_execution():
            return None
        policy_names = approval_policy_names(config, tools, registered_tool_name, function.name)
        own_may_gate = function.name in policy_names and tool_may_require_approval(
            config,
            function.name,
            agent_name=agent_name,
        )
        may_gate = any(tool_may_require_approval(config, name, agent_name=agent_name) for name in policy_names)
        if not resumable and not inline_approval:
            return offered_non_resumable(function, own_may_gate=own_may_gate, may_gate=may_gate)
        delegation = is_delegation_function(function)
        # A function that asks for its own confirmation keeps it; a rule may gate any other.
        if function.gate is ToolGate.CONFIRM or not may_gate:
            return function
        # A subagent call pauses the reply for its own approval, so its job only ever waits for its child's.
        if resumable and approvals_as_jobs and not delegation and approval_can_run_as_job(function, toolkit):
            return replace(function, gate=ToolGate.JOB)
        return replace(function, gate=ToolGate.POLICY)

    functions = (offered(function) for function in adapted.functions)
    return replace(adapted, functions=tuple(function for function in functions if function is not None))


def _matrix_automation_lines(config: Config, agent_name: str) -> tuple[str, ...]:
    """Return cache-stable Matrix dispatch facts enabled for the agent."""
    lines: list[str] = []
    if participation(config, agent_name) is not None:
        lines.append(
            "In multi-human threads where you already replied, "
            "MindRoom judges unmentioned messages before starting a reply.",
        )
    agent = config.agents.get(agent_name)
    if agent is not None and agent.listen is not None:
        lines.append(
            "You also run separate silent listening turns in configured rooms "
            "(output is not posted; only listen-allowed tools run).",
        )
    return tuple(lines)


def _render_agent_identity_context(
    agent_name: str,
    agent_config: AgentConfig,
    config: Config,
    runtime_paths: constants.RuntimePaths,
    *,
    model_provider: str,
    model_id: str,
    channel: ExecutionChannel,
) -> str:
    """Render the agent's channel-specific identity."""
    matrix_prompt = "AGENT_IDENTITY_CONTEXT_TEMPLATE"
    # Headless can resume sessions but never uses the /v1 fallback history format.
    fields = {
        "display_name": agent_config.display_name,
        "model_provider": model_provider,
        "model_id": model_id,
        "openai_compat_history_guidance": (
            config.get_prompt("OPENAI_COMPAT_HISTORY_GUIDANCE") if channel == "openai_compat" else ""
        ),
    }
    if channel in ("openai_compat", "headless"):
        headless = channel == "headless"
        prompt_name = (
            "HEADLESS_AGENT_IDENTITY_CONTEXT_TEMPLATE" if headless else "OPENAI_COMPAT_AGENT_IDENTITY_CONTEXT_TEMPLATE"
        )
        matrix_id = "not available in a headless run" if headless else "not available in OpenAI-compatible API"
        return openai_compat_identity(
            config.prompts,
            openai_identity=config.render_prompt(prompt_name, agent_name=agent_name, **fields),
            matrix_identity=config.render_prompt(matrix_prompt, matrix_id=matrix_id, **fields),
            openai_prompt_name=prompt_name,
            matrix_prompt_name=matrix_prompt,
        )

    matrix_id = entity_identity_registry(config, runtime_paths).current_id(agent_name).full_id
    identity = config.render_prompt(matrix_prompt, matrix_id=matrix_id, **fields)
    if matrix_prompt in config.prompts:
        return identity
    automation_lines = _matrix_automation_lines(config, agent_name)
    if not automation_lines:
        return identity
    return f"{identity.rstrip()}\n" + "\n".join(automation_lines)


_load_agent_skills = timed("system_prompt_assembly.agent_create.skills_load")(build_skills_toolkit)


def _generated_function_visible(
    config: Config,
    tool_function_filter: Callable[[ToolFunction], bool] | None,
    function: ToolFunction,
    *,
    agent_name: str | None = None,
) -> bool:
    """Hide generated functions an approval rule may gate, because they have no toolkit origin to pause and resume."""
    return not tool_may_require_approval(config, function.name, agent_name=agent_name) and (
        tool_function_filter is None or tool_function_filter(function)
    )


def _discoverable_functions(
    entries: Sequence[_ToolkitEntry],
    *,
    portable_deferred_tools: bool,
) -> tuple[ToolFunction, ...]:
    """Return every final offered function the model can call directly or discover through tool search."""
    portable_search_available = not portable_deferred_tools or (
        _offers_function(entries, "tool_search") and _offers_function(entries, "call_tool")
    )
    return tuple(
        function
        for entry in entries
        if entry.adapted.model_visible and (entry.deferral is None or portable_search_available)
        for function in entry.adapted.functions
    )


def _function_accepts_output_path(function: ToolFunction) -> bool:
    properties = function.parameters.get("properties")
    return isinstance(properties, Mapping) and OUTPUT_PATH_ARGUMENT in properties


def _is_workspace_writer(function: ToolFunction, tools: ToolRegistry) -> bool:
    """Return whether ``function`` can write workspace files according to its registered tool metadata."""
    if function.registered_toolkit is None or (metadata := tools.get(function.registered_toolkit)) is None:
        return False
    if metadata.workspace_writers:
        return function.name in metadata.workspace_writers
    return metadata.executes_code


def _standard_cli_reaches(function: ToolFunction, *, cli_shell: bool) -> bool:
    """Return whether the standard shell window can dispatch an assembled function."""
    return cli_shell and cli_callable(function)


def _nested_routes(fns: Sequence[ToolFunction], tools: ToolRegistry, *, monty: bool, cli: bool) -> tuple[bool, bool]:
    """Return whether any of these functions can be called via Monty and via the standard CLI, respectively."""
    return (
        monty and any(code_mode_callable(fn, tools=tools) for fn in fns),
        any(_standard_cli_reaches(fn, cli_shell=cli) for fn in fns),
    )


def _is_schedulable_gated_function(function: ToolFunction) -> bool:
    """Return whether ``function`` is a non-scheduler approval-gated function that can be scheduled."""
    # A scheduler function offered through a preset cannot make its own helpers visible.
    return (
        function.registered_toolkit != "scheduler"
        and unschedulable_reason(function.name, function) is None
        and function.gate is not None
    )


def _deferred_entry_has_schedulable_gated_function(
    entry: EffectiveToolConfig,
    *,
    agent_tools: AgentTools,
    runtime_paths: constants.RuntimePaths,
    worker_target: ResolvedWorkerTarget,
    room_tools: bool,
    narrowed_tools: tuple[str, ...] | None,
    supports_native_tool_approval: bool,
) -> bool:
    """Return whether a CLI-deferred toolkit entry may offer any policy-gated schedulable function."""
    config = agent_tools.config
    agent_name = agent_tools.agent_name
    if (
        not supports_native_tool_approval
        or entry.name in {"scheduler", "delegate"}
        or config.is_tool_preset(entry.name)
        or agent_tools.tools.get(entry.name) is None
    ):
        return False
    try:
        functions, _ = agent_tools.functions_for(entry, runtime_paths, worker_target)
    except (OSError, ValueError, TypeError):
        return False
    if functions is None:
        return config.tool_approval.default == "require_approval" or any(
            rule.action != "auto_approve" and rule.matches_agent(agent_name) for rule in config.tool_approval.rules
        )
    return any(
        (room_tools or offered_without_room(entry.name, name))
        and (narrowed_tools is None or persona_allows(narrowed_tools, entry.name, name))
        and _approval_may_gate(config, agent_tools.tools, name, entry.name, agent_name=agent_name)
        for name in functions
    )


def _without_unneeded_scheduled_call_helpers(
    adapted: AdaptedToolkit,
    *,
    explicit_includes: frozenset[str],
) -> AdaptedToolkit:
    """Omit ``schedule_tool_call`` and ``run_scheduled_call`` unless explicitly requested via ``include_tools``."""
    return _keep_functions(
        adapted,
        lambda function: (
            function.registered_toolkit != "scheduler"
            or function.name not in SCHEDULED_CALL_READERS
            or function.name in explicit_includes
        ),
    )


def _prompt_tool_capabilities(
    offered: Sequence[_ToolkitEntry],
    deferred_configs: Mapping[str, EffectiveToolConfig],
    *,
    agent_tools: AgentTools,
    runtime_paths: constants.RuntimePaths,
    placement: ToolPlacement,
    worker_target: ResolvedWorkerTarget,
    portable_deferred_tools: bool,
    narrowed_tools: tuple[str, ...] | None,
    supports_native_tool_approval: bool,
    cli_shell: bool,
) -> _PromptToolCapabilities:
    """Return the optional prompt capabilities of the final offered surface."""

    def writes_agent_workspace(toolkit_name: str | None) -> bool:
        return toolkit_name is not None and (
            not agent_tools.runs_in_worker(toolkit_name, placement) or worker_mounts_agent_workspace(runtime_paths)
        )

    def deferred_entry_offers(entry: EffectiveToolConfig, *, function_name: str | None = None) -> bool:
        """Return whether a CLI-deferred entry offers ``function_name``, or any workspace writer when omitted."""
        metadata = agent_tools.tools.get(entry.name)
        if metadata is None:
            return False
        if function_name is None and not metadata.workspace_writers and not metadata.executes_code:
            return False
        try:
            functions, writes = agent_tools.functions_for(entry, runtime_paths, worker_target)
        except (OSError, ValueError, TypeError):
            return False
        if function_name is not None:
            candidates: Iterable[str] = (function_name,)
        else:
            if not writes or (functions is not None and not functions):
                return False
            candidates = metadata.workspace_writers or (functions or ())
            if not candidates:
                return True
        return any(
            (functions is None or name in functions)
            and (narrowed_tools is None or persona_allows(narrowed_tools, entry.name, name))
            and (
                supports_native_tool_approval
                or not _approval_may_gate(
                    agent_tools.config,
                    agent_tools.tools,
                    name,
                    entry.name,
                    agent_name=agent_tools.agent_name,
                )
            )
            for name in candidates
        )

    discoverable = _discoverable_functions(offered, portable_deferred_tools=portable_deferred_tools)
    function_keys = {(function.registered_toolkit, function.name) for function in discoverable}
    has_code_mode = ("code_mode", "code_mode") in function_keys
    nested_reachable = tuple(
        function
        for entry in offered
        for function in entry.adapted.functions
        if _standard_cli_reaches(function, cli_shell=cli_shell)
        or (has_code_mode and code_mode_callable(function, tools=agent_tools.tools))
    )
    skill_functions = (*discoverable, *nested_reachable)
    has_skill_manage = any(
        function.name == function.registered_toolkit == "skill_manage" for function in skill_functions
    ) or (
        (skill_manage_entry := deferred_configs.get("skill_manage")) is not None
        and deferred_entry_offers(skill_manage_entry, function_name="skill_manage")
    )
    has_workspace_skill_writer = any(
        _is_workspace_writer(function, agent_tools.tools) and writes_agent_workspace(function.registered_toolkit)
        for function in skill_functions
    ) or any(writes_agent_workspace(entry.name) and deferred_entry_offers(entry) for entry in deferred_configs.values())
    supports_output_redirect = any(_function_accepts_output_path(function) for function in discoverable) or any(
        name not in _NO_OUTPUT_REDIRECT_TOOLKITS for name in deferred_configs
    )
    # The shell toolkit exposes only command functions, which receive both kinds of secrets.
    has_shell = any(toolkit == "shell" for toolkit, _ in function_keys)
    # Secret-card requests can be reachable through the shell CLI without model-visible schemas.
    secret_tool_keys = function_keys | {
        (function.registered_toolkit, function.name)
        for entry in offered
        for function in entry.adapted.functions
        if _standard_cli_reaches(function, cli_shell=cli_shell)
    }
    return _PromptToolCapabilities(
        output_redirect=supports_output_redirect,
        skill_authoring=not has_skill_manage and has_workspace_skill_writer,
        egress_credentials=(
            has_shell
            and ("egress_credentials", "request_secret") in secret_tool_keys
            and (egress_broker_serves_workers(runtime_paths) or not agent_tools.runs_in_worker("shell", placement))
        ),
        temporary_secrets=has_shell and ("temporary_secrets", "request_temporary_secret") in secret_tool_keys,
    )


def _agent_create_timing(label: str, **event_data: object) -> AbstractContextManager[None]:
    return timed_block(f"system_prompt_assembly.agent_create.{label}", scope=None, **event_data)


def _assemble_agent_toolkits(  # noqa: C901, PLR0912, PLR0915 - eager and deferred tools share one construction path
    agent_tools: AgentTools,
    runtime_paths: constants.RuntimePaths,
    agent_runtime: ResolvedAgentRuntime,
    *,
    execution_identity: ToolExecutionIdentity | None,
    disabled_tool_names: frozenset[str],
    tool_function_filter: Callable[[ToolFunction], bool] | None,
    delegation_depth: int,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    supports_native_tool_approval: bool,
    inline_approval: bool,
    wire_deferred_tools: bool,
    portable_deferred_tools: bool,
    eager_deferred_tools: bool,
    required_tool_names: tuple[str, ...],
    minimal_mode: bool,
    inline_tools: bool,
    persona: SubagentPersona | None,
    narrowed_tools: tuple[str, ...] | None,
    output_file_policy: ToolOutputFilePolicy | None,
    plugins: ConfigPlugins,
    knowledge: AgentKnowledge | None,
    load_skills: Callable[[bool], SkillsToolkit | None] | None = None,
    worker_sandbox: WorkerSandboxConfig | None = None,
    delegation_executor: DelegationExecutor | None = None,
    owns_run_tools: bool = True,
    owner_tool_offers: tuple[OwnerToolOffer, ...] = (),
    window_shell: bool = False,
    require_persona_tool_routes: bool = True,
) -> _AgentToolAssembly:
    """Assemble the toolkits one agent instance offers and its dynamic-tool visibility.

    The configured toolkits come first and the knowledge search and skills generated beside them after, so a
    generated function never displaces a configured one; the names across all of them are resolved once, here.
    ``narrowed_tools`` keeps only the toolkits and functions it names; an authored persona's list also refuses to start
    without every entry it names.
    """
    config = agent_tools.config
    agent_name = agent_tools.agent_name
    sandboxed = worker_sandbox is not None
    # A chat agent's calls can become jobs. A managed subagent can run only delegations as jobs.
    jobs_available = (
        background_tool_jobs_enabled(config, runtime_paths) and not minimal_mode and not inline_tools and not sandboxed
    )
    calls_as_jobs = jobs_available and delegation_depth == 0
    leads_jobs = jobs_available and running_child_job_turn() is not None
    persona_tools = persona.tools if persona is not None else None
    hook_middleware = build_tool_hook_middleware(HookBindings(registry=plugins.hooks), config, runtime_paths)
    room_tools = turn_keeps_room_tools(execution_identity)
    # Roomless turns use inline approval because durable reply approval and jobs need a room.
    resumable = supports_native_tool_approval and room_tools
    inline_approval = inline_approval or (supports_native_tool_approval and not room_tools)
    detached = get_detached_requester_context()
    headless_workflow = (
        detached is not None
        and detached.workflow_host is not None
        and execution_identity is not None
        and execution_identity.channel == "headless"
    )
    if minimal_mode or (execution_identity is not None and execution_identity.channel == "openai_compat"):
        # Neither minimal CLI calls nor detached OpenAI-compatible turns have native dispatch authority.
        disabled_tool_names |= {name for name, tool in agent_tools.tools.entries.items() if tool.requires_native_run}
    placement = tool_placement(runtime_paths, agent_tools.tools)
    if sandboxed:
        complete = agent_tools.candidates(depth=delegation_depth, room_tools=room_tools)
        resolved_tool_configs = {
            entry.name: entry
            for entry in complete
            if (not minimal_mode or entry.name == "shell")
            and entry.name not in disabled_tool_names
            and agent_tools.runs_in_sandbox(entry.name, placement)
        }
        deferred_configs: dict[str, EffectiveToolConfig] = {}
    else:
        if scratch_workers_enabled(runtime_paths):
            disabled_tool_names |= {
                name for name in agent_tools.tool_names if agent_tools.ordinary_tool_route(name, placement) is None
            }
        selected = agent_tools.candidates(
            depth=delegation_depth,
            room_tools=room_tools,
            headless_workflow=headless_workflow,
            deferred=required_tool_names if minimal_mode and not eager_deferred_tools else None,
            portable_search=portable_deferred_tools,
            runtime_paths=runtime_paths,
        )
        resolved_tool_configs = {entry.name: entry for entry in selected if entry.name not in disabled_tool_names}
        deferred_configs = {}
        if minimal_mode:
            complete = agent_tools.candidates(
                depth=delegation_depth,
                room_tools=room_tools,
                headless_workflow=headless_workflow,
            )
            deferred_configs = {
                entry.name: entry
                for entry in complete
                if entry.name not in resolved_tool_configs and entry.name not in disabled_tool_names
            }
        if (
            narrowed_tools is None
            and "desktop" not in resolved_tool_configs
            and "desktop" not in deferred_configs
            and "desktop" not in disabled_tool_names
            and "desktop" not in agent_tools.facts.disabled
            and agent_tools.tools.available("desktop")
            and execution_identity is not None
            and turn_keeps_room_tools(execution_identity)
            and has_ready_self_service_desktop(config, runtime_paths, agent_name, execution_identity.requester_id)
        ):
            resolved_tool_configs["desktop"] = EffectiveToolConfig(
                name="desktop",
                tool_config_overrides={},
                authored_order=len(resolved_tool_configs) + len(deferred_configs),
                authored_name="desktop",
            )
    workspace_in_worker = agent_tools.workspace_in_worker([*resolved_tool_configs, *deferred_configs], placement)
    entries: list[_ToolkitEntry] = []
    searchable_toolkits: tuple[DeferredToolkit, ...] = ()
    search_has_code_mode = False

    def code_mode_offered(offered: Sequence[_ToolkitEntry]) -> bool:
        return any(
            function.name == function.registered_toolkit == "code_mode"
            for entry in offered
            if entry.adapted.model_visible and entry.deferral is None
            for function in entry.adapted.functions
        )

    persona_built: dict[str, frozenset[str]] = {}

    def build_entry(tool_entry: EffectiveToolConfig) -> _ToolkitEntry | None:
        """Build and adapt one configured toolkit; what the agent records of it waits until both succeeded."""
        tool_name = tool_entry.name
        authored_name = tool_entry.authored_name or tool_name
        toolkit_calls_as_jobs = (
            (calls_as_jobs or (tool_name == "delegate" and leads_jobs))
            and not headless_workflow
            and not toolkit_is_background_excluded(tool_name, config, runtime_paths)
        )
        with _agent_create_timing("toolkit_build.one", tool_name=tool_name):
            toolkit = toolkit_builder.build_agent_toolkit(
                tool_name,
                agent_tools=agent_tools,
                placement=placement,
                runtime_paths=runtime_paths,
                agent_runtime=agent_runtime,
                tool_config_overrides=tool_entry.tool_config_overrides,
                execution_identity=execution_identity,
                workspace_in_worker=workspace_in_worker,
                delegation_depth=delegation_depth,
                refresh_scheduler=refresh_scheduler,
                persona=persona,
                deferred_toolkits=None if sandboxed else lambda: searchable_toolkits,
                code_mode_offered=lambda: search_has_code_mode,
                calls_as_jobs=toolkit_calls_as_jobs,
                worker_sandbox=worker_sandbox,
                delegation_executor=delegation_executor,
            )
        if toolkit is None:
            return None
        # Adapted once, right after it is built; every step below works on the functions it offers.
        adapted = adapt_toolkit(toolkit, key=authored_name, registered=tool_name)
        if not room_tools:
            adapted = _keep_functions(adapted, lambda function: offered_without_room(tool_name, function.name))
        if narrowed_tools is not None:
            # Match the concrete toolkit; a preset's or implied tool's functions name the tool bringing them in.
            adapted = _keep_functions(
                adapted,
                lambda function: persona_allows(narrowed_tools, tool_name, function.name),
            )
        if tool_function_filter is not None:
            adapted = _keep_functions(adapted, tool_function_filter)
        if not adapted.functions:
            return None
        # What survives the caller's filters; the approval policy below may still hide gated calls.
        filtered = frozenset(function.name for function in adapted.functions)
        adapted = _apply_tool_approval_capability(
            adapted,
            toolkit,
            config,
            tools=agent_tools.tools,
            registered_tool_name=tool_name,
            resumable=resumable,
            inline_approval=inline_approval,
            approvals_as_jobs=toolkit_calls_as_jobs,
            agent_name=agent_name,
        )
        # Instructions describe only the functions offered by the toolkit.
        adapted = with_offered_instructions(toolkit, adapted)
        entry = offered_entry(toolkit, adapted, tool_entry, authored_name) if adapted.functions else None
        if persona_tools is not None:
            persona_built[tool_name] = filtered
        return entry

    def defer_entry(name: str, adapted: AdaptedToolkit) -> tuple[ToolDeferral, AdaptedToolkit]:
        metadata = agent_tools.tools.get(name)
        return defer_toolkit(
            name,
            metadata.description if metadata else "",
            adapted,
            portable_search=portable_deferred_tools,
        )

    def offered_entry(
        toolkit: Toolkit,
        adapted: AdaptedToolkit,
        tool_entry: EffectiveToolConfig,
        authored_name: str,
    ) -> _ToolkitEntry:
        """Return the entry of a toolkit that offers ``adapted``'s functions: deferred or eager, with its own policy."""
        tool_name = tool_entry.name
        deferral = None
        # initial deferred tools stay in the rendered prompt prefix as plain non-deferred tools.
        if tool_entry.defer == "code_mode" and not minimal_mode:
            adapted = replace(adapted, instructions=None, model_visible=False)
        elif wire_deferred_tools and tool_entry.defer is True and not tool_entry.initial:
            deferral, adapted = defer_entry(authored_name, adapted)
        announcement = computer_announcement_middleware(
            toolkit,
            tool_name,
            agent_name=agent_name,
            config=config,
            runtime_paths=runtime_paths,
        )
        if announcement is not None:
            # The browser's own calls announce the computer, so they do whoever offers them, a deferred one's too.
            functions = tuple(
                replace(function, middleware=(*function.middleware, announcement)) for function in adapted.functions
            )
            adapted = replace(adapted, functions=functions)
        adapted = replace(adapted, connect=run_connection(toolkit))
        return _ToolkitEntry(adapted=adapted, toolkit=toolkit, deferral=deferral)

    dynamic_tools_entry = resolved_tool_configs.pop("dynamic_tools", None)
    # Auto-injected skill_manage (from skill_learning.enabled, not authored) is built eagerly first and deferred only
    # after collision resolution if another deferred toolkit still survives with offered functions.
    auto_injected_skill_manage = (
        "skill_manage" in resolved_tool_configs and "skill_manage" not in agent_tools.facts.tool_names
    )
    auto_skill_manage_toolkit: Toolkit | None = None

    def try_build_entry(tool_entry: EffectiveToolConfig) -> _ToolkitEntry | None:
        try:
            return build_entry(tool_entry)
        except Exception as exc:
            # One toolkit's construction or adaptation failure must never stop the agent.
            if minimal_mode:
                raise MinimalModeUnavailableError(
                    minimal_mode_failure_message(failure_text(exc), agent_name, subagent=delegation_depth > 0),
                ) from exc
            logger.warning(
                "Could not load tool for agent construction",
                tool=tool_entry.name,
                agent=agent_name,
                error=str(exc),
                exc_info=not isinstance(exc, ValueError | ImportError),
            )
            return None

    implicit_shell_deferral: ToolDeferral | None = None
    for tool_name, tool_entry in resolved_tool_configs.items():
        if (entry := try_build_entry(tool_entry)) is not None:
            if (
                wire_deferred_tools
                and not minimal_mode
                and tool_name == "shell"
                and not tool_entry.initial
                and entry.adapted.model_visible
                and entry.deferral is None
            ):
                worker = _keep_functions(entry.adapted, lambda fn: fn.name == "run_worker_command")
                if worker.functions:
                    ordinary = _keep_functions(entry.adapted, lambda fn: fn.name != "run_worker_command")
                    if ordinary.functions:
                        entries.append(replace(entry, adapted=ordinary))
                        # Both entries share the same toolkit connection and registered identity.
                        worker = replace(worker, connect=None, instructions=None)
                    implicit_shell_deferral, worker = defer_entry(entry.adapted.name, worker)
                    entry = replace(entry, adapted=worker, deferral=implicit_shell_deferral)
            entries.append(entry)
            if auto_injected_skill_manage and tool_name == "skill_manage":
                auto_skill_manage_toolkit = entry.toolkit

    has_pre_collision_deferred = any(entry.deferral is not None for entry in entries)
    # Only portable tool search rewrites call_tool, so dynamic_tools is ignored everywhere else and when nothing defers.
    built_dynamic_tools = (
        try_build_entry(dynamic_tools_entry)
        if dynamic_tools_entry is not None and portable_deferred_tools and has_pre_collision_deferred
        else None
    )
    if built_dynamic_tools is not None:
        entries.append(built_dynamic_tools)
    manages_children = (
        leads_jobs
        and not toolkit_is_background_excluded("delegate", config, runtime_paths)
        and any(is_delegation_function(function) for entry in entries for function in entry.adapted.functions)
    )
    controls = JobTools.build(
        {function.name for entry in entries for function in entry.adapted.functions},
        runtime_paths,
        execution_identity,
        depth=delegation_depth,
        enabled=not sandboxed
        and (manages_children if delegation_depth else narrowed_tools is None)
        and background_tool_jobs_enabled(config, runtime_paths)
        and (not headless_workflow or (calls_as_jobs and tool_function_filter is None)),
        output_file_policy=output_file_policy,
    )
    if controls is not None:
        entries.append(_job_controls_entry(controls))
    parent_tools = SubagentParentTools.build(enabled=not sandboxed)
    if parent_tools is not None:
        adapted = adapt_toolkit(parent_tools, key=parent_tools.name)
        if tool_function_filter is not None:
            adapted = _keep_functions(adapted, tool_function_filter)
        if adapted.functions:
            entries.append(_ToolkitEntry(adapted=adapted, toolkit=parent_tools))
    peer_tools = WorkflowPeerTools.build(enabled=not sandboxed)
    if peer_tools is not None:
        peer_adapted = adapt_toolkit(peer_tools, key=peer_tools.name)
        if tool_function_filter is not None:
            peer_adapted = _keep_functions(peer_adapted, tool_function_filter)
        peer_adapted = _apply_tool_approval_capability(
            peer_adapted,
            peer_tools,
            config,
            tools=agent_tools.tools,
            registered_tool_name=peer_tools.name,
            resumable=resumable,
            inline_approval=inline_approval,
            approvals_as_jobs=False,
            agent_name=agent_name,
        )
        if peer_adapted.functions:
            entries.append(_ToolkitEntry(adapted=peer_adapted, toolkit=peer_tools))
    # Wire-deferred tools are built in entries; minimal mode must bind its CLI-deferred shell before it can run.
    discoverable = _discoverable_functions(entries, portable_deferred_tools=portable_deferred_tools)
    # A writable terminal already resolved a worker shell, independently of whether the shell itself is offered.
    if any(
        function.registered_toolkit == "terminal" and function.name == "terminal_write" for function in discoverable
    ):
        skills_in_worker = True
    elif "shell" in deferred_configs or any(function.registered_toolkit == "shell" for function in discoverable):
        skills_in_worker = agent_tools.runs_in_worker("shell", placement)
    else:
        # Include built workspace tools without top-level schemas: Code Mode can call them too.
        workspace_tools = {
            name
            for entry in entries
            for function in entry.adapted.functions
            if (name := function.registered_toolkit) is not None and name != "shell"
        }
        skills_in_worker = agent_tools.workspace_in_worker(workspace_tools | deferred_configs.keys(), placement)
    skills = load_skills(skills_in_worker) if load_skills is not None else None
    built = [
        *entries,
        *_generated_entries(
            entries,
            knowledge,
            skills,
            partial(_generated_function_visible, config, tool_function_filter, agent_name=agent_name),
        ),
    ]
    if not owns_run_tools or delegation_depth:
        owner_tool_offers = ()
    # A delegated run can still look up its own scoped history, never its parent's owner-option tools.
    if owns_run_tools and (built or deferred_configs):
        owner_tool_offers = (*owner_tool_offers, tool_output_offer())
    else:
        owner_tool_offers = tuple(
            offer for offer in owner_tool_offers if offer not in (START_GOAL_TOOL_OFFER, REFUSED_GOAL_START_TOOL_OFFER)
        )
    if tool_function_filter is not None:
        owner_tool_offers = tuple(
            replace(offer, toolkit=_keep_functions(offer.toolkit, tool_function_filter)) for offer in owner_tool_offers
        )
    owner_tool_offers = tuple(offer for offer in owner_tool_offers if offer.toolkit.functions)
    reserved = reserved_owner_tool_names(owner_tool_offers)
    offered, left_out = _offered_entries(built, agent_name=agent_name, owner_tool_offers=owner_tool_offers)
    # Only a retained native shell command can open a standard CLI window, including in a managed subagent's run.
    windowed_toolkits = wrap_native_shell_window(tuple(entry.adapted for entry in offered)) if window_shell else None
    cli_shell = windowed_toolkits is not None
    if windowed_toolkits is not None:
        offered = tuple(
            replace(entry, adapted=adapted) if adapted is not entry.adapted else entry
            for entry, adapted in zip(offered, windowed_toolkits, strict=True)
        )
    scheduler_entry = resolved_tool_configs.get("scheduler") or deferred_configs.get("scheduler")
    has_schedulable_gated_tool = False
    if scheduler_entry is not None:
        explicit_scheduler_includes = agent_tools.explicit_include_tools(
            scheduler_entry,
            runtime_paths,
            agent_runtime.execution.worker_target,
        )
        has_schedulable_gated_tool = any(
            _is_schedulable_gated_function(function)
            for entry in offered
            if entry.adapted.model_visible
            for function in entry.adapted.functions
        ) or any(
            _deferred_entry_has_schedulable_gated_function(
                entry,
                agent_tools=agent_tools,
                runtime_paths=runtime_paths,
                worker_target=agent_runtime.execution.worker_target,
                room_tools=room_tools,
                narrowed_tools=narrowed_tools,
                supports_native_tool_approval=supports_native_tool_approval,
            )
            for entry in deferred_configs.values()
        )
        pruned_offered: list[_ToolkitEntry] = []
        for entry in offered:
            adapted = entry.adapted
            if not any(
                function.registered_toolkit == "scheduler" and function.name in SCHEDULED_CALL_READERS
                for function in adapted.functions
            ):
                pruned_offered.append(entry)
                continue
            if not has_schedulable_gated_tool:
                adapted = _without_unneeded_scheduled_call_helpers(
                    adapted,
                    explicit_includes=explicit_scheduler_includes,
                )
            # Monty can schedule a call but cannot run it. A hidden scheduler needs its runner in the CLI window.
            if not adapted.model_visible and not any(
                function.name == "run_scheduled_call" and _standard_cli_reaches(function, cli_shell=cli_shell)
                for function in adapted.functions
            ):
                adapted = _without_unneeded_scheduled_call_helpers(adapted, explicit_includes=frozenset())
            if adapted.functions:
                pruned_offered.append(replace(entry, adapted=adapted))
        offered = tuple(pruned_offered)
    has_surviving_deferred = any(entry.deferral is not None and bool(entry.adapted.functions) for entry in offered)
    if wire_deferred_tools and has_surviving_deferred:
        can_use_portable_search = built_dynamic_tools is not None and any(
            entry.toolkit is built_dynamic_tools.toolkit
            and {"tool_search", "call_tool"}.issubset(
                {function.name for function in entry.adapted.functions if function.gate is None},
            )
            for entry in offered
        )
        if portable_deferred_tools and not can_use_portable_search and implicit_shell_deferral is not None:
            # The ordinary shell was eager, so keep its worker command reachable if search is disabled or filtered.
            offered = tuple(
                replace(entry, deferral=None) if entry.deferral is implicit_shell_deferral else entry
                for entry in offered
            )
        if not portable_deferred_tools or can_use_portable_search:
            deferred_offered: list[_ToolkitEntry] = []
            for entry in offered:
                auto_skill = auto_skill_manage_toolkit is not None and entry.toolkit is auto_skill_manage_toolkit
                auto_owner = (
                    entry.owner_offer is not None and entry.owner_offer.defer_with_tools and not eager_deferred_tools
                )
                if (auto_skill or auto_owner) and entry.deferral is None and entry.adapted.functions:
                    deferral, adapted = defer_entry(entry.adapted.name, entry.adapted)
                    deferred_offered.append(replace(entry, adapted=adapted, deferral=deferral))
                else:
                    deferred_offered.append(entry)
            offered = tuple(deferred_offered)
    elif not has_surviving_deferred and built_dynamic_tools is not None:
        offered = tuple(entry for entry in offered if entry.toolkit is not built_dynamic_tools.toolkit)
    if persona_tools is not None:
        if require_persona_tool_routes:
            routes = partial(_nested_routes, tools=agent_tools.tools, monty=code_mode_offered(offered), cli=cli_shell)
            reachable = {
                (fn.registered_toolkit, fn.name)
                for entry in offered
                for fn in entry.adapted.functions
                if entry.adapted.model_visible or any(routes((fn,)))
            }
            # Compare only built functions so tools hidden by approval policy still count toward admission.
            for entry in built:
                for fn in entry.adapted.functions:
                    if (
                        (name := fn.registered_toolkit) is not None
                        and name in persona_built
                        and (name, fn.name) not in reachable
                    ):
                        persona_built[name] -= {fn.name}
            persona_built = {name: names for name, names in persona_built.items() if names}
        require_built_persona_tools(persona_tools, persona_built, left_out)

    # Configured functions carry their concrete registration even when a preset authored the toolkit.
    configured_names = (
        name
        for entry in offered
        if entry.toolkit is not None
        and not isinstance(entry.toolkit, JobTools | SubagentParentTools | WorkflowPeerTools)
        and entry.adapted.functions
        and (name := entry.adapted.functions[0].registered_toolkit) is not None
    )
    configured_routes = {
        name: sandboxed or agent_tools.runs_in_worker(name, placement)
        for name in (*configured_names, *(name for name in deferred_configs if not config.is_tool_preset(name)))
    }
    # Keep surviving parent and peer tools local, after configured and CLI-lazy tools.
    local_tool_names = (
        *(name for name, in_worker in configured_routes.items() if not in_worker),
        *(
            entry.toolkit.name
            for entry in offered
            if isinstance(entry.toolkit, SubagentParentTools | WorkflowPeerTools) and entry.adapted.functions
        ),
    )
    worker_routed_tool_names = tuple(name for name, in_worker in configured_routes.items() if in_worker)

    cli_deferred = []
    for deferred_entry in deferred_configs.values():

        async def materialize(tool_entry: EffectiveToolConfig = deferred_entry) -> AdaptedToolkit:
            entry = await asyncio.to_thread(build_entry, tool_entry)
            if entry is None:
                msg = f"Configured toolkit {tool_entry.name!r} is unavailable"
                raise ValueError(msg)
            adapted = without_reserved_tools(entry.adapted, reserved)
            if tool_entry.name == "scheduler" and not has_schedulable_gated_tool:
                adapted = _without_unneeded_scheduled_call_helpers(
                    adapted,
                    explicit_includes=agent_tools.explicit_include_tools(
                        tool_entry,
                        runtime_paths,
                        agent_runtime.execution.worker_target,
                    ),
                )
            return adapted

        name = deferred_entry.name
        metadata = agent_tools.tools.get(name)
        declared = metadata.function_names or None if metadata and name not in {"apify", "composio"} else None
        if metadata is not None and metadata.mcp_server_id is not None:
            declared = cached_mcp_function_names(metadata, worker_target=agent_runtime.execution.worker_target)
        if config.is_tool_preset(name):
            declared = ()
        names = None if declared is None else frozenset(declared)
        cli_deferred.append(DeferredAgentToolkit(name, metadata.description if metadata else "", materialize, names))
    prompt_tools = (
        _PromptToolCapabilities()
        if sandboxed
        else _prompt_tool_capabilities(
            offered,
            deferred_configs,
            agent_tools=agent_tools,
            runtime_paths=runtime_paths,
            placement=placement,
            worker_target=agent_runtime.execution.worker_target,
            portable_deferred_tools=portable_deferred_tools,
            narrowed_tools=narrowed_tools,
            supports_native_tool_approval=supports_native_tool_approval,
            cli_shell=cli_shell,
        )
    )
    private_shell_scratch = False
    if not sandboxed and "shell" in local_tool_names and current_shell_scratch() is not None:
        private_shell_scratch = any(
            getattr(entry.toolkit, "uses_private_scratch", False)
            for entry in offered
            if any(fn.registered_toolkit == "shell" for fn in entry.adapted.functions)
        )
        if (lazy_shell := deferred_configs.get("shell")) is not None:
            private_shell_scratch = agent_tools.deferred_shell_uses_private_scratch(
                lazy_shell,
                runtime_paths,
                agent_runtime.execution.worker_target,
            )
    assembly = _AgentToolAssembly(
        entries=offered,
        instructions=toolkit_instructions(entry.adapted for entry in offered),
        cli_deferred=tuple(cli_deferred),
        cli_shell=cli_shell,
        private_shell_scratch=private_shell_scratch,
        named_workers=False
        if sandboxed
        else (
            any(
                (function.registered_toolkit, function.name) == ("shell", "run_worker_command")
                for entry in offered
                for function in entry.adapted.functions
            )
            or (
                # A deferred shell is not built yet; use the same routing and policy checks as its schema.
                (deferred_shell := deferred_configs.get("shell")) is not None
                and (narrowed_tools is None or persona_allows(narrowed_tools, "shell", "run_worker_command"))
                and agent_tools.offers_named_worker_command(
                    deferred_shell,
                    runtime_paths,
                    agent_runtime.execution.worker_target,
                )
            )
        ),
        prompt_tools=prompt_tools,
        skills=skills,
        local_tool_names=local_tool_names,
        worker_routed_tool_names=worker_routed_tool_names,
        tool_middleware=(hook_middleware,),
    )
    # Discovery must not own the assembly: it contains both the eager search toolkit and the lazy factories.
    # The deferred projection cannot include the search toolkit itself, which is always eager.
    if built_dynamic_tools is not None:
        searchable_toolkits = assembly.deferred_toolkits
        search_has_code_mode = code_mode_offered(offered)
    return assembly


def _subagent_context(
    config: Config,
    agent_name: str,
    depth: int,
    toolkit_names: Sequence[str],
    *,
    channel: ExecutionChannel,
    minimal: bool = False,
    peer_messages: bool = False,
    private_shell_scratch: bool = False,
) -> str:
    """Describe the immediate caller and the private channel this particular child can use."""
    if depth == 0:
        return ""
    obs = running_child_run()
    caller = f"`{obs.child.caller_agent_name}`" if obs is not None else "your calling agent"
    guidance = (
        "Return your result in your final answer, not in the inherited Matrix conversation."
        if channel == "matrix"
        else "Return your result in your final answer."
    )
    if "subagent" in toolkit_names:
        guidance += (
            ' Use `mindroom-agent tools call subagent.notify_parent \'{"message":"...","kind":"update"}\'` '
            "for private updates, blockers or registered attachments."
            if minimal
            else ' Use `notify_parent` for updates or blockers and pass IDs from `attachment(action="register")` to hand off files.'
        )
        if minimal and peer_messages:
            guidance += " Use `subagent.list_peers` and `subagent.send_peer_message` to reach other running subagents."
    elif "workflow_peers" in toolkit_names:
        guidance += (
            " Use `mindroom-agent tools call workflow_peers.send_peer_message` to message the script or peers."
            if minimal
            else ' Use `workflow_peers.send_peer_message(to="script", ...)` to message the script.'
        )
    if private_shell_scratch and (scratch := current_shell_scratch()) is not None:
        retention = (
            "pruned with the workflow run" if obs and obs.child.workflow_run_id else "retained with the child session"
        )
        guidance += f"\nUnsandboxed shell uses private scratch `TMPDIR` `{scratch}`; it survives continuations and is {retention}."
    return config.render_prompt(
        "SUBAGENT_IDENTITY_CONTEXT_TEMPLATE",
        display_name=config.agents[agent_name].display_name,
        agent_name=agent_name,
        caller=caller,
        guidance=guidance,
    )


def _build_agent_role_context(
    agent_name: str,
    agent_config: AgentConfig,
    config: Config,
    runtime_paths: constants.RuntimePaths,
    agent_runtime: ResolvedAgentRuntime,
    *,
    model_name: str,
    channel: ExecutionChannel,
    local_tool_names: tuple[str, ...],
    worker_routed_tool_names: tuple[str, ...],
    unreachable_toolkits: Sequence[str],
    has_other_tools: bool,
    tools: ToolRegistry,
    file_access: FileAccess,
    include_identity: bool,
    subagent_context: str,
) -> _AgentRoleContext:
    """Render the identity, the runtime facts, the preloaded files, and the authored role into the role, as sections.

    Without ``include_identity``, as for an authored subagent whose prompt replaces it, the role holds only the
    runtime facts.
    """
    local_tool_names = tuple(name for name in local_tool_names if name not in unreachable_toolkits)
    worker_routed_tool_names = tuple(name for name in worker_routed_tool_names if name not in unreachable_toolkits)
    runtime_facts = join_sections(
        (
            _get_mind_runtime_context(agent_name, config, runtime_paths),
            _render_tool_execution_environment(
                runtime_paths=runtime_paths,
                local_tool_names=local_tool_names,
                worker_routed_tool_names=worker_routed_tool_names,
                has_path_tools=_has_path_tools((*local_tool_names, *worker_routed_tool_names), tools=tools),
                has_other_tools=has_other_tools,
                worker_scope=agent_runtime.execution.execution_scope,
                file_access=file_access,
                workdir=current_tool_workdir(),
                workspace_root=agent_runtime.workspace.root,
                unconfined_tool_names=_unconfined_tool_names(
                    (*local_tool_names, *worker_routed_tool_names),
                    tools=tools,
                    requires_primary_runtime=False,
                ),
                primary_only_unconfined_tool_names=_unconfined_tool_names(
                    (*local_tool_names, *worker_routed_tool_names),
                    tools=tools,
                    requires_primary_runtime=True,
                ),
                shared_directories=describe_agent_shared_directories(config, runtime_paths, agent_name),
                pending_shared_directory_invitations=describe_agent_pending_invitations(
                    config,
                    runtime_paths,
                    agent_name,
                ),
            ),
        ),
    )
    if not include_identity:
        return _AgentRoleContext(role=join_sections((subagent_context, runtime_facts)), context_documents=())

    model_config = config.models.get(model_name)
    model_provider = model_config.provider.title() if model_config is not None else "AI"
    model_id = model_config.id if model_config is not None else model_name
    with _agent_create_timing("identity_context"):
        identity_context = subagent_context or _render_agent_identity_context(
            agent_name,
            agent_config,
            config,
            runtime_paths,
            model_provider=model_provider,
            model_id=model_id,
            channel=channel,
        )

    context_documents: list[_PreloadChunk] = []
    workspace = agent_runtime.workspace
    preloaded_files = _render_preloaded_files(
        agent_name,
        agent_config,
        config.defaults.max_preload_file_chars,
        personality_section_heading=config.get_prompt("PERSONALITY_CONTEXT_SECTION_HEADING"),
        cut_marker_template=config.get_prompt("PRELOAD_FILE_CUT_MARKER_TEMPLATE"),
        workspace_context_files=workspace.context_files,
        workspace_root=workspace.root,
        context_documents=context_documents,
        storage_path=runtime_paths.storage_root,
        runtime_paths=runtime_paths,
    )

    return _AgentRoleContext(
        role=join_sections((identity_context, runtime_facts, preloaded_files, agent_config.role)),
        context_documents=tuple(context_documents),
    )


def _skill_usage_instructions(
    config: Config,
    skills: SkillsToolkit | None,
    *,
    skill_hidden: bool,
    refused: Sequence[RefusedWorkspaceSkill],
) -> list[str]:
    """Return the skill-function guidance for an agent offered skills.

    Each workspace skill in ``refused`` gets a line saying why it did not load, also when no skill loads.
    """
    if skill_hidden:
        return []
    refusals = [
        f"Workspace skill `{skill.path}` did not load. {skill.reason}. Fix the file and it loads on your next run."
        for skill in refused
    ]
    if skills is None or not skills.skills:
        return refusals
    usage = config.get_prompt("SKILLS_TOOL_USAGE_PROMPT")
    return [*((usage,) if usage.strip() else ()), *refusals]


def _build_agent_instructions(
    agent: ResolvedAgent,
    configured_instructions: Sequence[str],
    config: Config,
    workspace_root: Path,
    *,
    skill_instructions: Sequence[str],
    include_interactive_questions: bool,
    native_deferred_tool_names: tuple[str, ...],
    portable_deferred_toolkits: Sequence[DeferredToolkit],
    prompt_tools: _PromptToolCapabilities,
    allow_skill_authoring: bool,
    include_secret_cards: bool,
    agent_mode: AgentMode,
) -> list[str]:
    """Accumulate the configured and runtime instruction blocks for one agent instance.

    ``prompt_tools`` gates the output redirect, workspace skill authoring, and secret-card hints.
    """
    instructions = [*configured_instructions, *skill_instructions]
    if native_deferred_tool_names:
        # Compact discovery guidance for provider-native deferred tools.
        instructions.append(
            config.render_prompt(
                "NATIVE_TOOL_SEARCH_INSTRUCTION_TEMPLATE",
                tool_domains=", ".join(native_deferred_tool_names),
            ),
        )

    dynamic_tooling_block = _build_dynamic_tooling_instruction_block(config, portable_deferred_toolkits)
    if dynamic_tooling_block is not None:
        instructions.append(dynamic_tooling_block)

    # Beside a workdir the tools resolve relative paths there, so notes on writing into the workspace would misdirect.
    if current_tool_workdir() is None:
        instructions.extend(
            prompt_text
            for name, enabled in (
                ("OUTPUT_REDIRECT_PROMPT", prompt_tools.output_redirect),
                ("WORKSPACE_SKILL_AUTHORING_PROMPT", allow_skill_authoring and prompt_tools.skill_authoring),
            )
            if enabled and (prompt_text := config.get_prompt(name)).strip()
        )

    if agent_mode == "standard" and include_secret_cards:
        prompt_name = {
            (True, True): "SECRET_TOOLS_PROMPT",
            (True, False): "EGRESS_CREDENTIALS_PROMPT",
            (False, True): "TEMPORARY_SECRETS_PROMPT",
        }.get((prompt_tools.egress_credentials, prompt_tools.temporary_secrets))
        if prompt_name is not None and (prompt_text := config.get_prompt(prompt_name)).strip():
            instructions.append(prompt_text)

    file_mode_knowledge_instruction = _file_mode_knowledge_instruction_block(
        agent.knowledge_base_ids,
        config,
        workspace_root,
    )
    if file_mode_knowledge_instruction is not None:
        instructions.append(file_mode_knowledge_instruction)

    if not agent.show_tool_calls and (prompt_text := config.get_prompt("HIDDEN_TOOL_CALLS_PROMPT")).strip():
        instructions.append(prompt_text)

    if include_interactive_questions and (prompt_text := config.get_prompt("INTERACTIVE_QUESTION_PROMPT")).strip():
        instructions.append(prompt_text)

    return instructions


def _job_controls_entry(controls: Toolkit) -> _ToolkitEntry:
    """Assemble the job controls as their own authored toolkit, which no approval rule gates.

    The loop runs the caller's tool hooks around their calls as around any other, but they never ask for approval:
    they act only on the caller's own jobs, each of which passed its own.
    """
    return _ToolkitEntry(adapted=adapt_toolkit(controls, key=controls.name), toolkit=controls)


@dataclass(frozen=True)
class LeaderJobs:
    """A team leader's job controls as the agent loop offers them, the tool-call policy they run under, and the team.

    ``middleware`` runs outermost first, job admission before the hook bridge, which only the job controls' calls
    pass; ``actor`` is the team as tool jobs see it, whose leader hears of the jobs that ended.
    """

    controls: AdaptedToolkit
    middleware: tuple[ToolMiddleware, ...]
    actor: JobActor


def team_background_jobs(
    config: Config,
    runtime_paths: constants.RuntimePaths,
    owner: ToolExecutionIdentity | None,
    plugins: ConfigPlugins,
) -> LeaderJobs | None:
    """Return a team leader's job controls while the instance runs managed jobs for a Matrix owner.

    The team owns the jobs its members start for it: its leader collects them through these controls; their tool
    hooks come from ``plugins``, the view the team turn captured.
    """
    if not background_tool_jobs_enabled(config, runtime_paths) or owner is None:
        return None
    controls = JobTools.build((), runtime_paths, owner, depth=0, enabled=True)
    if controls is None:
        return None
    hooks = build_tool_hook_middleware(HookBindings(registry=plugins.hooks), config, runtime_paths)
    entry = _job_controls_entry(controls)
    control_names = frozenset(function.name for function in entry.adapted.functions)

    async def control_hooks(call: ToolCall, call_next: ToolNext) -> object:
        # The leader's delegations run without the tool-call policy, as they do with jobs off.
        if call.function.name not in control_names:
            return await call_next(call.arguments)
        return await hooks(call, call_next)

    actor = JobActor(
        name=owner.recipient,
        team=True,
        depth=0,
        # A team has no execution scope of its own, so its calls run under the grants of the work around them.
        tools=assembled_job_tools(((controls, function) for function in entry.adapted.functions), {}),
    )
    return LeaderJobs(controls=entry.adapted, middleware=with_job_admission(actor, (control_hooks,)), actor=actor)


_MEMORY_SEARCH_TOOL_NAME = "memory"


def _offers_function(entries: Sequence[_ToolkitEntry], function_name: str) -> bool:
    return any(
        function.name == function_name
        for entry in entries
        if entry.adapted.model_visible
        for function in entry.adapted.functions
    )


def _generated_entries(
    entries: Sequence[_ToolkitEntry],
    knowledge: AgentKnowledge | None,
    skills: SkillsToolkit | None,
    generated_visible: Callable[[ToolFunction], bool],
) -> list[_ToolkitEntry]:
    """Return the toolkits generated beside the configured ``entries``, which a run offers after them.

    The knowledge search and skill functions get the approval and persona policy here that configured functions got
    while their toolkits were built.
    """
    generated: list[AdaptedToolkit] = []
    if knowledge is not None:
        search = knowledge.search_function(memory_search_available=_offers_function(entries, _MEMORY_SEARCH_TOOL_NAME))
        if generated_visible(search):
            generated.append(AdaptedToolkit(name=KNOWLEDGE_SEARCH_TOOL_NAME, functions=(search,), instructions=None))
    if skills is not None and (visible_skills := _keep_functions(adapt_toolkit(skills), generated_visible)).functions:
        generated.append(visible_skills)
    return [_ToolkitEntry(adapted=toolkit) for toolkit in generated]


def _render_sandbox_system_role(
    worker_sandbox: WorkerSandboxConfig,
    *,
    worker_routed_tool_names: tuple[str, ...],
    has_persona: bool,
) -> str:
    """Build an allowlisted system role for a sandboxed subagent (no ambient agent/Matrix/workspace leaks)."""
    tools_line = (
        f"Sandbox tools: {', '.join(worker_routed_tool_names)}." if worker_routed_tool_names else "Sandbox tools: none."
    )
    lines = [
        *([] if has_persona else ["You are a sandboxed subagent running in an isolated Kubernetes worker."]),
        worker_sandbox.workspace_description(),
        tools_line,
        "Confinement: file access is restricted to this sandbox workspace. No credentials, memory, knowledge bases, "
        "skills, shared directories, or workspace files outside the mounted directory are available.",
    ]
    return "\n".join(lines)


def _create_sandbox_agent(
    agent_name: str,
    config: Config,
    runtime_paths: constants.RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    *,
    model: TurnModel,
    provider: ModelProvider | None,
    plugins: ConfigPlugins,
    tool_function_filter: Callable[[ToolFunction], bool] | None,
    delegation_depth: int,
    supports_native_tool_approval: bool,
    agent_mode: AgentMode,
    persona: SubagentPersona | None,
    tool_names: tuple[str, ...] | None,
    worker_sandbox: WorkerSandboxConfig,
    owns_run_tools: bool = True,
    owner_tool_offers: tuple[OwnerToolOffer, ...] = (),
    require_persona_tool_routes: bool = True,
) -> AgentBuild:
    """Build a sandboxed subagent strictly by allowlist (no workspace scaffold, memory, skills, knowledge, or ambient prompt)."""
    agent_config = config.get_agent(agent_name)
    if provider is None:
        provider = _build_agent_model_provider(config, runtime_paths, model.model_name, execution_identity)
    persona_prompt = persona.system_prompt if persona is not None else None
    agent = config.resolve_agent(agent_name)
    channel = execution_channel(execution_identity)
    request_template = ModelRequest(
        messages=(),
        overrides=RequestOverrides(wait_for_connectivity=channel == "matrix"),
    )
    if worker_sandbox.network is not None:
        obs = running_child_run()
        if obs is None or obs.child.child_agent_name != agent_name or obs.child.worker_sandbox != worker_sandbox:
            msg = "A local directory sandbox requires a matching running subagent."
            raise ValueError(msg)
        child = obs.child
        target_identity = child_execution_identity(child)
        caller_identity = replace(target_identity, agent_name=child.caller_agent_name)

        def authorize_launch() -> tuple[Path, ResolvedWorkerTarget] | None:
            edges = active_delegation_edges(target_identity)
            if not edges:
                return None
            authorized = reauthorize_child(
                child,
                child.task,
                config=live_delegation_config(config),
                runtime_paths=runtime_paths,
                execution_identity=caller_identity,
                purpose="live_shell",
            )
            if isinstance(authorized, str):
                return None
            if (context := get_tool_runtime_context()) is not None:
                membership_index = context.require_agent_reply_memberships()
            elif (detached := get_detached_requester_context()) is not None:
                membership_index = detached.agent_reply_memberships
            else:
                return None
            caller_failure, _ = execution_caller_access(
                authorized,
                target_identity,
                edges,
                runtime_paths,
                membership_index,
            )
            if caller_failure is not None:
                return None
            return (
                local_sandbox_caller_root(child.caller_agent_name, authorized, runtime_paths, caller_identity),
                resolve_agent_execution(
                    agent_name,
                    authorized,
                    runtime_paths,
                    execution_identity=target_identity,
                ).worker_target,
            )

        toolkit = LocalSubagentShell(runtime_paths, worker_sandbox, authorize_launch)
        internet = "Public internet via the HTTP/HTTPS proxy." if worker_sandbox.network else "Internet is disabled."
        confinement = (
            f"{worker_sandbox.workspace_description()} Shell only; other host projects are not visible. "
            f"Git is read-only: leave changes uncommitted. HOME is temporary per command. {internet}"
        )
        prompt = (
            PromptSpec(
                role=join_sections(
                    (
                        _subagent_context(config, agent_name, delegation_depth, (), channel=channel),
                        agent_config.role,
                        confinement,
                        "Sandbox limits override any assumptions in your role or instructions about other tools, "
                        "workspace context, skills, or memory.",
                    ),
                ),
                instructions=tuple(agent_config.instructions),
            )
            if child.caller_agent_name != agent_name
            else PromptSpec(persona=persona_prompt, role=confinement, instructions=())
        )
        return AgentBuild(
            spec=AgentSpec(
                id=agent_name,
                name=agent_config.display_name,
                model=provider,
                system_messages=(),
                toolkits=(adapt_toolkit(toolkit, key="shell"),),
                max_tool_calls_per_turn=agent.max_tool_calls_per_turn,
                max_model_calls_per_turn=agent.max_model_calls_per_turn,
            ),
            model_name=model.model_name,
            prompt=prompt,
            request_template=request_template,
            history_settings=agent.history_settings,
            surface=AgentSurface(mode="standard", worker_sandbox=worker_sandbox),
            tool_policy=(),
            tool_jobs=None,
        )
    with _agent_create_timing("resolve_runtime"):
        storage = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity=execution_identity)
        agent_runtime = storage.with_workspace(storage.workspace(config, runtime_paths, create=False))
    narrowed_tools = persona.tools if persona is not None else tool_names
    agent_tools = AgentTools(config=config, facts=agent.tools, tools=plugins.tools)
    tool_function_filter, disabled_tool_names = persona_tool_policy(
        narrowed_tools,
        lambda: caller_toolkit_names(agent_name, config, plugins.tools, delegation_depth=delegation_depth),
        tool_function_filter,
    )
    tool_assembly = _assemble_agent_toolkits(
        agent_tools,
        runtime_paths,
        agent_runtime,
        execution_identity=execution_identity,
        disabled_tool_names=disabled_tool_names,
        tool_function_filter=tool_function_filter,
        delegation_depth=delegation_depth,
        refresh_scheduler=None,
        supports_native_tool_approval=supports_native_tool_approval,
        inline_approval=False,
        wire_deferred_tools=False,
        portable_deferred_tools=False,
        eager_deferred_tools=True,
        required_tool_names=(),
        minimal_mode=agent_mode == "minimal",
        inline_tools=False,
        persona=persona,
        narrowed_tools=narrowed_tools,
        output_file_policy=None,
        plugins=plugins,
        knowledge=None,
        worker_sandbox=worker_sandbox,
        owns_run_tools=owns_run_tools,
        owner_tool_offers=owner_tool_offers,
        require_persona_tool_routes=require_persona_tool_routes,
    )
    spec = AgentSpec(
        id=agent_name,
        name=agent_config.display_name,
        model=provider,
        system_messages=(),
        toolkits=tool_assembly.toolkits,
        max_tool_calls_per_turn=agent.max_tool_calls_per_turn,
        max_model_calls_per_turn=agent.max_model_calls_per_turn,
    )
    subagent_context = _subagent_context(config, agent_name, delegation_depth, (), channel=channel)
    prompt = PromptSpec(
        persona=persona_prompt,
        role=_render_sandbox_system_role(
            worker_sandbox,
            worker_routed_tool_names=tuple(
                name
                for name in tool_assembly.worker_routed_tool_names
                if name not in tool_assembly.code_mode_only_functions
            ),
            has_persona=persona_prompt is not None,
        ),
        instructions=(subagent_context,) if subagent_context else (),
        tool_instructions=tool_assembly.instructions,
        turn_context=render_session_context(config, agent.timezone),
    )
    surface = AgentSurface(
        mode=agent_mode,
        identity=persona_prompt,
        subagent_context=subagent_context,
        worker_sandbox=worker_sandbox,
    )
    logger.info(
        "Created sandboxed agent",
        agent=agent_name,
        model_provider=provider.identity.provider,
        model_id=provider.identity.id,
        tool_count=sum(entry.toolkit is not None for entry in tool_assembly.entries),
    )
    # Sandboxed children omit JobTools, so their calls stay inline while retaining per-call authorization checks.
    tools = assembled_job_tools(tool_assembly.job_sources(), authority_snapshot(config, agent_name), sandboxed=True)
    tool_jobs = (
        JobActor(name=agent_name, team=False, depth=delegation_depth, tools=tools, inline_only=True)
        if background_tool_jobs_enabled(config, runtime_paths)
        else None
    )
    # Detached calls never enter job admission, even on an instance with jobs enabled.
    middleware = (bind_inline_call_authority(tools), *tool_assembly.tool_middleware)
    return AgentBuild(
        model_name=model.model_name,
        spec=spec,
        prompt=prompt,
        request_template=request_template,
        history_settings=agent.history_settings,
        tool_policy=bind_live_tools(spec.model_functions, middleware),
        tool_jobs=tool_jobs,
        surface=surface,
        tool_hook_registry=plugins.hooks,
    )


_MAX_PROMPT_TOOLKIT_FUNCTIONS = 8
_MAX_PROMPT_ACTION_ENUM = 6
_MAX_PROMPT_ACTION_CHARS = 48


def _format_nested_function_summary(functions: Sequence[ToolFunction]) -> str:
    """Summarize reachable registered function names (and concise action enums) for nested-only toolkits."""
    unique: list[ToolFunction] = []
    seen: set[str] = set()
    for function in functions:
        if function.name not in seen:
            seen.add(function.name)
            unique.append(function)
    if not unique:
        return ""
    if len(unique) > _MAX_PROMPT_TOOLKIT_FUNCTIONS:
        return f"{len(unique)} functions"
    show_actions = len(unique) <= 2
    parts: list[str] = []
    for function in unique:
        action_spec = ""
        if show_actions and isinstance(properties := function.parameters.get("properties"), Mapping):
            action_schema = properties.get("action")
            enum = action_schema.get("enum") if isinstance(action_schema, Mapping) else None
            if (
                isinstance(enum, list)
                and 1 <= len(enum) <= _MAX_PROMPT_ACTION_ENUM
                and all(isinstance(item, str) for item in enum)
            ):
                joined = "|".join(enum)
                if len(joined) <= _MAX_PROMPT_ACTION_CHARS:
                    action_spec = f"(action={joined})"
        parts.append(f"{function.name}{action_spec}")
    return ", ".join(parts)


def _append_tool_access_instructions(
    instructions: list[str],
    spec: AgentSpec,
    code_mode_only_functions: Mapping[str, Sequence[ToolFunction]],
    *,
    tools: ToolRegistry,
    cli_shell: bool,
) -> list[str]:
    """Describe the nested routes and return the toolkits none of those routes can reach."""
    if cli_shell:
        instructions.append(STANDARD_CLI_NOTE)
    code_mode = spec.model_functions.get("code_mode")
    has_code_mode = code_mode is not None and code_mode.registered_toolkit == "code_mode"
    monty_route = "`code_mode` (use `search_tools()` and `describe_tool()`)"
    route_names = {
        (True, True): f"{monty_route} or `mindroom-agent python` in the shell",
        (True, False): monty_route,
        (False, True): "`mindroom-agent` in the shell",
    }
    by_route: dict[str, list[str]] = {}
    unreachable = []
    for toolkit, functions in code_mode_only_functions.items():
        grouped: dict[str, list[ToolFunction]] = {}
        for fn in functions:
            route = route_names.get(
                (has_code_mode and code_mode_callable(fn, tools=tools), _standard_cli_reaches(fn, cli_shell=cli_shell)),
            )
            if route is not None:
                grouped.setdefault(route, []).append(fn)
        if not grouped:
            unreachable.append(toolkit)
            continue
        metadata = tools.get(toolkit)
        description = " ".join(metadata.description.split()) if metadata is not None else ""
        for route, route_functions in grouped.items():
            fn_summary = _format_nested_function_summary(route_functions)
            label = f"{toolkit} [{fn_summary}]" if fn_summary else toolkit
            row_description = description if len(route_functions) == len(functions) else ""
            row = f"- {label} - {row_description}" if row_description else f"- {label}"
            by_route.setdefault(route, []).append(row)
    instructions.extend(
        "\n".join((f"Discover and call these toolkits only through {route}:", *rows))
        for route, rows in by_route.items()
    )
    if unreachable:
        logger.warning("code_mode_deferred_tools_unreachable", agent=spec.id, toolkits=unreachable)
    return unreachable


@with_agent_ai_policy_scope
@timed("system_prompt_assembly.agent_create")
def create_agent(
    agent_name: str,
    config: Config,
    runtime_paths: constants.RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    *,
    knowledge: AgentKnowledge | None,
    model: TurnModel,
    plugins: ConfigPlugins,
    include_interactive_questions: bool = True,
    tool_function_filter: Callable[[ToolFunction], bool] | None = None,
    delegation_depth: int = 0,
    refresh_scheduler: KnowledgeRefreshScheduler | None = None,
    supports_native_tool_approval: bool = False,
    inline_tool_approval: InlineToolApproval | None = None,
    eager_deferred_tools: bool = False,
    required_tool_names: tuple[str, ...] = (),
    agent_mode: AgentMode = "standard",
    agent_cli_in_shell: bool = False,
    inline_tools: bool = False,
    persona: SubagentPersona | None = None,
    tool_names: tuple[str, ...] | None = None,
    provider: ModelProvider | None = None,
    worker_sandbox: WorkerSandboxConfig | None = None,
    delegation_executor: DelegationExecutor | None = None,
    owns_run_tools: bool = True,
    owner_tool_offers: tuple[OwnerToolOffer, ...] = (),
    require_persona_tool_routes: bool = True,
) -> AgentBuild:
    """Build an agent from configuration: its model, tools, prompt, request settings, and surface.

    Args:
        agent_name: Name of the agent to create
        config: Application configuration
        runtime_paths: Explicit runtime context for paths, env, and credentials.
        execution_identity: Request execution identity used to resolve scoped
            state, workspaces, worker routing, and requester-local storage.
        knowledge: The shared knowledge of a RAG-enabled agent, or None; for a persona, callers resolve
            it narrowed to the persona's kept knowledge bases. A graph-enabled agent's graph is added to it,
            unless a persona names the bases it keeps.
        model: The model this agent's turn runs, which the caller resolved for the turn.
        provider: ``model``'s provider, when the caller already built it for the turn.
        delegation_executor: Execution callbacks for the delegation paths this build supports.
        plugins: The plugin view the caller captured for this operation: the build's tools, placement, skills, and
            tool hooks all come from it, deferred toolkits included.
        include_interactive_questions: Whether to include the interactive
            question authoring prompt. Set to False for channels that do not
            support Matrix reaction-based question flows.
        tool_function_filter: Optional policy applied to each fully resolved
            function after normal toolkit construction.
        delegation_depth: Current delegation nesting depth. Used to prevent
            infinite recursion when agents delegate to each other.
        refresh_scheduler: Optional runtime-owned shared knowledge refresh scheduler
            passed through to delegated child agents.
        supports_native_tool_approval: Whether the caller can persist and resume
            confirmation pauses. Gated functions are hidden when false.
        eager_deferred_tools: Whether to load `defer: true` toolkits up front, for runtimes such as voice calls.
            Models with native tool search keep `defer: true` deferral; Code Mode-only tools stay hidden in standard mode.
        agent_mode: Operating mode frozen by the response owner; standard by default.
        agent_cli_in_shell: Offer `mindroom-agent` inside standard shell commands when the shell can
            reach MindRoom; only callers that bind the response turn to the agent pass True.
        inline_tools: Whether every tool call finishes inside the turn that made it, as a voice call's and a
            contact turn's do, so none can become a background job.
        persona: Authored subagent presentation: its authored prompt, which replaces the configured identity, and optional tool, skill, and knowledge base subsets.
        require_persona_tool_routes: Check that the persona's tools are reachable in the final build. An approval
            resume skips this admission check because it cannot reopen the original shell CLI window.
        tool_names: The agent's own toolkits or ``toolkit.function`` entries the build may offer, as a contact turn
            narrows them; unlike a persona it keeps the agent's identity, instructions, and memory, but loads no
            skills or knowledge, and a listed toolkit that fails to build is left out like in any other build.
        required_tool_names: Authored toolkits needed by a saved approval, which a minimal-mode agent
            attaches directly instead of through mindroom-agent.
        worker_sandbox: Kubernetes sandbox isolation config for sandboxed subagents; builds an
            allowlisted prompt and strips ambient context, memory, skills, and knowledge.
        owns_run_tools: Offer built-in lookup beside other tools. Team members own only their run-local folds;
            voice calls and helper runs without recall pass False.
        inline_tool_approval: A foreground headless batch resolver, with no durable resume authority.
        owner_tool_offers: Additional native or nested tools for this invocation, never inherited by children.

    Returns:
        The agent build the agent loop runs.

    Raises:
        ValueError: If agent_name is not found in configuration

    """
    if worker_sandbox is not None:
        return _create_sandbox_agent(
            agent_name,
            config,
            runtime_paths,
            execution_identity,
            model=model,
            provider=provider,
            plugins=plugins,
            tool_function_filter=tool_function_filter,
            delegation_depth=delegation_depth,
            supports_native_tool_approval=supports_native_tool_approval,
            agent_mode=agent_mode,
            persona=persona,
            tool_names=tool_names,
            worker_sandbox=worker_sandbox,
            owns_run_tools=owns_run_tools,
            owner_tool_offers=owner_tool_offers,
            require_persona_tool_routes=require_persona_tool_routes,
        )
    channel = execution_channel(execution_identity)
    if channel != "headless" or agent_mode != "standard":
        inline_tool_approval = None
    outside_matrix = channel in ("openai_compat", "headless")
    with _agent_create_timing("resolve_runtime"):
        agent_runtime = resolve_agent_runtime(
            agent_name,
            config,
            runtime_paths,
            execution_identity=execution_identity,
            create=True,
            for_tools=True,
        )

    agent_config = config.get_agent(agent_name)
    _ensure_agent_workspace(config, agent_name, runtime_paths)

    if provider is None:
        provider = _build_agent_model_provider(config, runtime_paths, model.model_name, execution_identity)
    # An authored persona's prompt replaces the agent's identity; it gets only the caller skills and knowledge bases
    # its persona keeps, and a narrowed build none.
    # An explicit tool list loads its toolkits up front and hides generated functions without an owning toolkit,
    # other than kept skills and knowledge. It does not expose Code Mode-only tools to the model.
    persona_prompt = persona.system_prompt if persona is not None else None
    narrowed_tools = persona.tools if persona is not None else tool_names
    kept_skills = persona.kept_skills if persona is not None else (None if tool_names is None else ())
    kept_knowledge = persona.kept_knowledge if persona is not None else (None if tool_names is None else ())
    eager_deferred_tools = eager_deferred_tools or narrowed_tools is not None
    native_deferred_tools = (
        agent_mode == "standard" and narrowed_tools is None and provider.capabilities.native_tool_search
    )
    portable_deferred_tools = agent_mode == "standard" and not eager_deferred_tools and not native_deferred_tools

    agent = config.resolve_agent(agent_name)
    agent_tools = AgentTools(config=config, facts=agent.tools, tools=plugins.tools)
    tool_function_filter, disabled_tool_names = persona_tool_policy(
        narrowed_tools,
        lambda: caller_toolkit_names(agent_name, config, plugins.tools, delegation_depth=delegation_depth),
        tool_function_filter,
    )
    workspace = agent_runtime.workspace
    output_file_policy = ToolOutputFilePolicy.for_current_tools(
        workspace.root,
        runtime_paths,
        auto_save_threshold_bytes=config.defaults.tool_output_auto_save_threshold_bytes,
    )
    # Approval rules hide generated functions, so skill guidance and the catalog are omitted when approval hides `skill`.
    skill_hidden = any(tool_may_require_approval(config, name, agent_name=agent_name) for name in SKILL_FUNCTION_NAMES)
    refused_skills: list[RefusedWorkspaceSkill] = []

    def load_skills(worker_isolated: bool) -> SkillsToolkit | None:
        return _load_agent_skills(
            agent_name,
            config,
            workspace_root=workspace.root,
            plugin_skill_roots=plugins.skill_roots,
            output_file_policy=output_file_policy,
            worker_isolated=worker_isolated,
            worker_mounts_workspace=worker_isolated and worker_mounts_agent_workspace(runtime_paths),
            only=kept_skills,
            refused=refused_skills,
        )

    # The graph is one more source of the knowledge search, which agents call far more than knowledge_graph.
    # A persona that names its knowledge bases searches only those, as it skips file memory.
    if agent.knowledge_graph and kept_knowledge is None:
        from mindroom.custom_tools.knowledge_graph import with_knowledge_graph  # noqa: PLC0415

        knowledge = with_knowledge_graph(knowledge, agent_name, config, runtime_paths, execution_identity)
    enabled_knowledge = (
        knowledge
        if kept_knowledge != ()
        and not tool_may_require_approval(config, KNOWLEDGE_SEARCH_TOOL_NAME, agent_name=agent_name)
        else None
    )
    tool_assembly = _assemble_agent_toolkits(
        agent_tools,
        runtime_paths,
        agent_runtime,
        execution_identity=execution_identity,
        disabled_tool_names=disabled_tool_names,
        tool_function_filter=tool_function_filter,
        delegation_depth=delegation_depth,
        refresh_scheduler=refresh_scheduler,
        supports_native_tool_approval=supports_native_tool_approval,
        inline_approval=inline_tool_approval is not None,
        wire_deferred_tools=native_deferred_tools or portable_deferred_tools,
        portable_deferred_tools=portable_deferred_tools,
        eager_deferred_tools=eager_deferred_tools,
        required_tool_names=required_tool_names,
        minimal_mode=agent_mode == "minimal",
        inline_tools=inline_tools,
        persona=persona,
        narrowed_tools=narrowed_tools,
        output_file_policy=output_file_policy,
        plugins=plugins,
        knowledge=enabled_knowledge,
        load_skills=None if skill_hidden else load_skills,
        delegation_executor=delegation_executor,
        owns_run_tools=owns_run_tools,
        owner_tool_offers=owner_tool_offers,
        require_persona_tool_routes=require_persona_tool_routes,
        window_shell=agent_cli_in_shell
        and agent_mode == "standard"
        and standard_cli_eligible(
            config,
            runtime_paths,
            agent_name,
            execution_identity,
            worker_target=agent_runtime.execution.worker_target,
        ),
    )
    prompt_skills = tool_assembly.skills
    deferred_names = tool_assembly.deferred_wire_tool_names
    deferred_tools = DeferredTools(names=deferred_names, portable=portable_deferred_tools and bool(deferred_names))
    logger.info(
        "create_agent",
        agent=agent_name,
        model_provider=provider.identity.provider,
        model_id=provider.identity.id,
        deferred_tool_search=("portable" if deferred_tools.portable else "native") if deferred_names else None,
        deferred_tools=sorted(deferred_names),
        code_mode_only_tools=list(tool_assembly.code_mode_only_functions),
    )

    instructions = _build_agent_instructions(
        agent,
        agent_config.instructions if persona is None else (),
        config,
        workspace.root,
        # Only the agent that owns the workspace is told which of its skills did not load, not a persona borrowing them.
        skill_instructions=_skill_usage_instructions(
            config,
            prompt_skills,
            skill_hidden=skill_hidden,
            refused=refused_skills if persona is None else (),
        ),
        include_interactive_questions=include_interactive_questions,
        native_deferred_tool_names=() if portable_deferred_tools else tool_assembly.deferred_tool_names,
        portable_deferred_toolkits=tool_assembly.prompt_deferred_toolkits if portable_deferred_tools else (),
        prompt_tools=tool_assembly.prompt_tools,
        allow_skill_authoring=persona is None and tool_names is None,
        include_secret_cards=not outside_matrix and turn_keeps_room_tools(execution_identity),
        agent_mode=agent_mode,
    )

    spec = AgentSpec(
        id=agent_name,
        name=agent_config.display_name,
        model=provider,
        system_messages=(),
        toolkits=tool_assembly.toolkits,
        thread_worker_key=agent_runtime.execution.worker_target.thread_worker_key,
        max_tool_calls_per_turn=agent.max_tool_calls_per_turn,
        max_model_calls_per_turn=agent.max_model_calls_per_turn,
    )
    unreachable_toolkits = _append_tool_access_instructions(
        instructions,
        spec,
        tool_assembly.code_mode_only_functions,
        tools=plugins.tools,
        cli_shell=tool_assembly.cli_shell,
    )
    role_context = _build_agent_role_context(
        agent_name,
        agent_config,
        config,
        runtime_paths,
        agent_runtime,
        model_name=model.model_name,
        channel=channel,
        local_tool_names=tool_assembly.local_tool_names,
        tools=plugins.tools,
        worker_routed_tool_names=tool_assembly.worker_routed_tool_names,
        unreachable_toolkits=unreachable_toolkits,
        has_other_tools=tool_assembly.has_offered_tools
        and not (tool_assembly.local_tool_names or tool_assembly.worker_routed_tool_names),
        file_access=agent.file_access,
        include_identity=persona is None,
        subagent_context=_subagent_context(
            config,
            agent_name,
            delegation_depth,
            tool_assembly.local_tool_names,
            channel=channel,
            private_shell_scratch=tool_assembly.private_shell_scratch,
        ),
    )
    prompt = PromptSpec(
        persona=persona_prompt,
        role=role_context.role,
        instructions=tuple(instructions),
        markdown=agent.markdown,
        markdown_format=(
            MARKDOWN_OUTPUT_FORMAT
            if outside_matrix
            else matrix_markdown_output_format(has_tools=tool_assembly.has_offered_tools)
        ),
        tool_instructions=tool_assembly.instructions,
        turn_context=render_session_context(config, agent.timezone),
        skills_block=None if prompt_skills is None else prompt_skills.prompt_block(),
        knowledge_block=None if enabled_knowledge is None else enabled_knowledge.prompt_block(),
    )

    surface = AgentSurface(
        mode=agent_mode,
        cli_shell=tool_assembly.cli_shell,
        deferred=tool_assembly.cli_deferred,
        context_documents=tuple(document.body for document in role_context.context_documents),
        context_files=tuple(role_context.workspace_context_files(workspace.root)),
        knowledge_sources=()
        if enabled_knowledge is None
        else tuple(source.description for source in enabled_knowledge.sources),
        output_file_policy=output_file_policy,
    )
    if agent_mode == "minimal":
        # Name only the filtered toolkits the agent CLI can reach.
        roster = (
            *tool_assembly.local_tool_names,
            *tool_assembly.worker_routed_tool_names,
            *(entry.name for entry in tool_assembly.cli_deferred),
        )
        roster += tuple(
            entry.adapted.name
            for entry in tool_assembly.entries
            if entry.owner_offer is not None and any(not function.direct_only for function in entry.adapted.functions)
        )
        surface = replace(
            surface,
            identity=persona_prompt,
            subagent_context=_subagent_context(
                config,
                agent_name,
                delegation_depth,
                tool_assembly.local_tool_names,
                channel=channel,
                minimal=True,
                peer_messages="send_peer_message" in spec.functions,
                private_shell_scratch=tool_assembly.private_shell_scratch,
            ),
            toolkit_names=tuple(dict.fromkeys(roster)),
            memory_root=(
                workspace.file_memory_path.relative_to(workspace.root)
                if workspace.file_memory_path is not None
                else None
            ),
            runtime_context=_get_mind_runtime_context(agent_name, config, runtime_paths),
            # Minimal Bash stays ordinary; its prompt names the explicit worker CLI when available.
            named_worker_mode=(
                "scratch"
                if scratch_workers_enabled(runtime_paths) or auxiliary_scratch_selected(runtime_paths)
                else "workspace"
            )
            if tool_assembly.named_workers
            else None,
            minimal_instructions=tuple(agent_config.minimal_instructions) if persona is None else (),
            interactive_prompt=config.get_prompt("INTERACTIVE_QUESTION_PROMPT")
            if include_interactive_questions
            else "",
            skill_toolkit=prompt_skills,
        )

    logger.info(
        "Created agent",
        agent=agent_name,
        display_name=agent_config.display_name,
        tool_count=sum(entry.toolkit is not None for entry in tool_assembly.entries),
    )
    # Explicit worker calls still need exact authority for workspace transfers when jobs are disabled.
    jobs_enabled = background_tool_jobs_enabled(config, runtime_paths)
    tool_jobs = (
        JobActor(
            name=agent_name,
            team=False,
            depth=delegation_depth,
            tools=assembled_job_tools(tool_assembly.job_sources(), authority_snapshot(config, agent_name)),
            inline_only=not jobs_enabled
            or (delegation_depth > 0 and "job" not in spec.functions)
            or (
                execution_identity is not None
                and execution_identity.channel == "headless"
                and (
                    inline_tools
                    or agent_mode == "minimal"
                    or narrowed_tools is not None
                    or tool_function_filter is not None
                )
            ),
        )
        if jobs_enabled or tool_assembly.named_workers
        else None
    )
    # A minimal CLI scheduler may not be materialized yet. Neither CLI route adds scheduling targets.
    cli_scheduler = any(entry.name == "scheduler" for entry in tool_assembly.cli_deferred) or any(
        _standard_cli_reaches(function, cli_shell=tool_assembly.cli_shell)
        for name in SCHEDULED_CALL_READERS
        if (function := spec.functions.get(name)) is not None
    )
    return AgentBuild(
        model_name=model.model_name,
        spec=spec,
        prompt=prompt,
        request_template=ModelRequest(
            messages=(),
            deferred_tools=deferred_tools,
            overrides=RequestOverrides(wait_for_connectivity=channel == "matrix"),
        ),
        history_settings=agent.history_settings,
        tool_policy=bind_live_tools(
            spec.model_functions,
            tool_assembly.tool_middleware,
            has_reader=cli_scheduler,
            target_authority=bind_inline_call_authority({"run_worker_command": worker_tool})
            if (
                tool_jobs is not None
                and (worker_tool := tool_jobs.tools.get("run_worker_command")) is not None
                and worker_tool.function.registered_toolkit == "shell"
            )
            else None,
        ),
        tool_jobs=tool_jobs,
        surface=surface,
        tool_hook_registry=plugins.hooks,
        inline_tool_approval=inline_tool_approval,
    )


__all__ = [
    "LeaderJobs",
    "agent_build_can_overlap_file_memory",
    "create_agent",
    "ensure_default_agent_workspaces",
    "non_resumable_alias_refusal_message",
    "team_background_jobs",
]
