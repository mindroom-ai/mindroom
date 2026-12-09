"""Minimal mode: the agent's build behind one provider-facing Bash function.

Ordinary minimal turns reach their tools and context through `mindroom-agent` inside Bash. Private owner offers
can also project tools directly beside Bash; sandboxed Bash has no CLI.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, NoReturn

from mindroom.agent_cli.bash import minimal_bash_toolkit
from mindroom.agent_cli.context import minimal_system_message
from mindroom.agent_cli.lifetime import current_cli_lifetime
from mindroom.agent_cli.response_owner import bind_response_owner, tool_catalog
from mindroom.agent_cli.session import headless_agent_cli_endpoint
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.prompt import join_sections
from mindroom.error_handling import MinimalModeUnavailableError, minimal_mode_failure_message
from mindroom.failure_text import failure_text
from mindroom.hooks.enrichment import (
    render_enrichment_block,
    render_system_enrichment_block,
    render_transient_context,
)
from mindroom.llm.messages import Message, system_text
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.runtime_context import DetachedToolRuntime, current_execution_identity
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.toolkit_run_state import ToolkitRunState, aload_toolkit_run_state

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.agent_cli.turn import ContextDocument, LiveTurnTools
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import LoopHooks
    from mindroom.agent_loop.spec import AgentSpec, RunContext
    from mindroom.delegation.state import ChildResponseRunner
    from mindroom.hooks.types import EnrichmentItem
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.llm.runs import RunRecord
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.run_storage import RunStorage
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
    from mindroom.tool_system.invocation import ToolMiddleware
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.tool_system.skills import SkillsToolkit
    from mindroom.tool_system.tool_function import AdaptedToolkit
    from mindroom.tool_system.toolkit_run_state import InitialToolkitState

__all__ = [
    "MinimalTurn",
    "bind_minimal_owner",
    "minimal_attempt",
    "minimal_context_documents",
    "minimal_turn",
    "prepare_minimal_catalog",
    "presented_build",
]


_SKILL_TOOL = ToolKey("agent", "skill")


@dataclass(frozen=True)
class MinimalTurn:
    """One minimal turn's prompt: the system messages, the transient context, and the documents Bash can read."""

    system_messages: tuple[Message, ...]
    transient_context: str
    context_documents: dict[str, ContextDocument]


def minimal_context_documents(
    build: AgentBuild,
    *,
    memory: str = "",
    enrichment: list[EnrichmentItem] | None = None,
) -> dict[str, ContextDocument]:
    """Return the agent's context `mindroom-agent context` reads: what the standard prompt would hold, piece by piece.

    ``agent-context`` is the build's whole standard system prompt, its stable and turn system messages a blank line
    apart, toolkit and skill guidance included. A supplied turn's enrichment is readable even when empty.
    """
    surface = build.surface
    documents: dict[str, ContextDocument] = {
        "role": build.prompt.role or "",
        "instructions": "\n\n".join(build.prompt.instructions),
        "interactive": surface.interactive_prompt,
        "knowledge": "\n".join(f"{source.base_id}: {source.description}" for source in surface.knowledge_sources),
    }
    for index, document in enumerate(surface.context_documents):
        documents[f"context-{index + 1}"] = document
    reader = build.spec.functions.get(_SKILL_TOOL.function)
    has_skill_reader = (
        reader is not None
        and not reader.direct_only
        and ToolKey(reader.registered_toolkit or "agent", reader.name) == _SKILL_TOOL
    )
    if (skills := surface.skill_toolkit) is not None:
        for skill in skills.skills:
            documents[f"skill:{skill.name}"] = partial(
                _skill_document,
                skills,
                skill.name,
                has_skill_reader=has_skill_reader,
            )
    for index, toolkit in enumerate(build.spec.toolkits):
        if toolkit.guidance:
            documents[f"toolkit-{index + 1}"] = toolkit.guidance
    documents["agent-context"] = system_text(prompt_for_turn(build))
    if memory:
        documents["memory"] = memory
    if enrichment is not None:
        documents["enrichment"] = render_enrichment_block(enrichment)
    return documents


def _skill_document(skills: SkillsToolkit, name: str, *, has_skill_reader: bool) -> str:
    """Render skill context from the same payload as the tool, without redirecting paged context reads."""
    payload = skills.instructions_payload(name)
    lines = [name]
    if (directory := payload.get("directory")) is not None:
        lines.append(f"Directory: {directory}")
    if files := payload["files"]:
        lines.append("Files: " + ", ".join(map(repr, files)))
    files_truncated = payload.get("files_truncated", False)
    if files_truncated:
        lines.append("File listing truncated.")
    if has_skill_reader and (files or files_truncated):
        arguments = json.dumps({"name": name, "path": "<file>"})
        lines.append(f"Read with `mindroom-agent tools call agent.skill --json {shlex.quote(arguments)}`.")
    return "\n".join([*lines, "", payload["content"]])


def _minimal_sandbox_note(build: AgentBuild) -> str:
    sandbox = build.surface.worker_sandbox
    assert sandbox is not None
    bash = "Bash runs" if _minimal_direct_toolkits(build) else "Bash is your only tool and runs"
    return (
        f"{bash} inside an isolated Kubernetes sandbox.\n"
        f"{sandbox.workspace_description()}\n"
        "No credentials, memory, knowledge bases, skills, shared directories, workspace outside the mounted "
        "directory, or external CLI exist in this sandbox."
    )


def minimal_turn(
    build: AgentBuild,
    *,
    session_preamble: str,
    transient_memory: str,
    system_enrichment: Sequence[EnrichmentItem],
    transient_enrichment: Sequence[EnrichmentItem],
    owner_enrichment: Sequence[EnrichmentItem] = (),
) -> MinimalTurn:
    """Keep optional current context discoverable and trusted runtime assignments inline.

    Only enrichment marked ``minimal_required`` reaches the model directly: system items in the turn part after the
    date and session context, transient ones in the transient context. Everything else, memory included, is a context
    document. Sandboxed minimal turns render only the allowlisted sandbox prompt and drop all ambient context.
    """
    surface = build.surface
    if surface.worker_sandbox is not None:
        bootstrap = minimal_system_message(
            agent_name=build.spec.id,
            display_name=build.spec.name,
            identity=surface.identity,
            toolkit_names=(),
            instructions=(),
            sandbox_note=_minimal_sandbox_note(build),
            subagent_context=surface.subagent_context,
        )
        turn = join_sections((build.prompt.turn_context, render_system_enrichment_block(owner_enrichment)))
        return MinimalTurn(
            system_messages=tuple(Message(role="system", content=text) for text in (bootstrap, turn) if text),
            transient_context="",
            context_documents={},
        )
    bootstrap = minimal_system_message(
        agent_name=build.spec.id,
        display_name=build.spec.name,
        identity=surface.identity,
        toolkit_names=surface.toolkit_names,
        instructions=surface.minimal_instructions,
        context_files=surface.context_files,
        skill_names=[skill.name for skill in surface.skill_toolkit.skills] if surface.skill_toolkit is not None else (),
        memory_root=surface.memory_root,
        runtime_context=surface.runtime_context,
        named_workers=surface.named_workers,
        subagent_context=surface.subagent_context,
    )
    required = [item for item in system_enrichment if item.minimal_required]
    turn = join_sections((build.prompt.turn_context, render_system_enrichment_block((*required, *owner_enrichment))))
    return MinimalTurn(
        system_messages=tuple(Message(role="system", content=text) for text in (bootstrap, turn) if text),
        transient_context=render_transient_context(
            (render_enrichment_block([item for item in transient_enrichment if item.minimal_required]),),
        ),
        context_documents=minimal_context_documents(
            build,
            memory=render_transient_context((session_preamble, transient_memory)),
            enrichment=[*system_enrichment, *transient_enrichment],
        ),
    )


def _minimal_direct_toolkits(build: AgentBuild) -> tuple[AdaptedToolkit, ...]:
    sandboxed = build.surface.worker_sandbox is not None
    return tuple(
        toolkit
        for toolkit in build.spec.toolkits
        if toolkit.functions
        and (toolkit.minimal_wire_policy == "always" or (sandboxed and toolkit.minimal_wire_policy == "sandbox_only"))
    )


def _minimal_wire_toolkits(
    build: AgentBuild,
    bash: AdaptedToolkit,
    middleware: tuple[ToolMiddleware, ...] = (),
) -> tuple[AdaptedToolkit, ...]:
    return (
        bash,
        *(
            replace(
                toolkit,
                run_state=None,  # The Bash catalog owns checkpointing for all tools.
                functions=tuple(
                    replace(function, middleware=(*middleware, *function.middleware)) for function in toolkit.functions
                ),
            )
            for toolkit in _minimal_direct_toolkits(build)
        ),
    )


def presented_build(build: AgentBuild) -> AgentBuild:
    """Return the provider-facing build: Bash plus the owner tools offered directly in minimal mode."""
    bash = minimal_bash_toolkit(sandboxed=build.surface.worker_sandbox is not None)
    return replace(build, spec=replace(build.spec, toolkits=_minimal_wire_toolkits(build, bash)))


def _failure(build: AgentBuild, delegation_depth: int, reason: str) -> str:
    return minimal_mode_failure_message(reason, build.spec.id, subagent=delegation_depth > 0)


def _raise_failure(build: AgentBuild, delegation_depth: int, exc: BaseException) -> NoReturn:
    if not isinstance(exc, Exception):
        raise exc
    raise MinimalModeUnavailableError(_failure(build, delegation_depth, failure_text(exc))) from exc


def _minimal_tool_authority(build: AgentBuild, run: RunContext, delegation_depth: int) -> ToolExecutionContext:
    runtime = get_tool_runtime_context()
    if runtime is not None and run.user_id == runtime.requester_id:
        return runtime
    if (
        runtime is None
        and (detached := get_detached_requester_context()) is not None
        and (identity := current_execution_identity()) is not None
        and run.user_id == detached.requester_id == identity.requester_id
        and headless_agent_cli_endpoint(identity) is not None
    ):
        return DetachedToolRuntime(detached, identity)
    raise MinimalModeUnavailableError(
        _failure(build, delegation_depth, "Minimal catalog requires its authenticated requester"),
    )


async def prepare_minimal_catalog(
    build: AgentBuild,
    *,
    run: RunContext,
    storage: RunStorage,
    delegation_depth: int,
    record: RunRecord | None = None,
    initial_toolkit_state: InitialToolkitState | None = None,
    defer_connect: bool = False,
    allow_toolkit_checkpoint_io: bool = True,
) -> PreparedAgentToolCatalog:
    """Prepare the build's tools behind Bash, without starting a shell worker.

    The effective surface is checked before a catalog is published or gains authority: the agent's own shell must be
    offered.
    """
    authority = _minimal_tool_authority(build, run, delegation_depth)
    catalog = tool_catalog(build, run=run, authority=authority, storage=storage, record=record)
    try:
        await catalog.prepare(build.spec.toolkits)
        loaded = {item["toolkit"] for item in catalog.metadata()}
        for deferred in build.surface.deferred:
            if deferred.name not in loaded:
                catalog.add_deferred(deferred)
        # A deferred plugin can expose checkpoint callbacks at bind time without declaring them in metadata.
        if record is not None:
            states = None
            if allow_toolkit_checkpoint_io:
                states = await aload_toolkit_run_state(
                    catalog.runtime_paths,
                    session_id=run.session_id,
                    run_id=run.run_id,
                    agent_id=build.spec.id,
                )
            catalog.restore_run_state(states)
        elif initial_toolkit_state is not None:
            catalog.restore_initial_state(initial_toolkit_state)
        if not defer_connect:
            await catalog.connect(build.spec.toolkits)
        try:
            await catalog.bind(ToolKey("shell", SHELL_FUNCTION))
        except ValueError as exc:
            msg = f"Minimal mode requires the agent's `{SHELL_FUNCTION}` shell permission."
            raise RuntimeError(msg) from exc
    except BaseException as exc:
        await catalog.close()
        _raise_failure(build, delegation_depth, exc)
    return catalog


def bind_minimal_owner(
    build: AgentBuild,
    catalog: PreparedAgentToolCatalog,
    *,
    response_context: ResponseTurnContext,
    context_documents: Mapping[str, ContextDocument],
    delegation_depth: int,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    run_child: ChildResponseRunner | None = None,
) -> LiveTurnTools:
    """Bind the real managed turn to ``catalog``: its owner and grant on the first attempt, its catalog afterwards."""
    sandbox_only = build.surface.worker_sandbox is not None
    lifetime = current_cli_lifetime()
    if lifetime is None:
        msg = "Minimal Bash requires an active managed response owner"
        raise RuntimeError(msg)
    return bind_response_owner(
        catalog,
        lifetime=lifetime,
        response_context=response_context,
        context_documents=context_documents,
        output_file_policy=build.surface.output_file_policy,
        delegation_depth=delegation_depth,
        refresh_scheduler=refresh_scheduler,
        reload_ends_run=True,
        sandbox_only=sandbox_only,
        run_child=run_child,
    )


async def minimal_attempt(
    build: AgentBuild,
    spec: AgentSpec,
    hooks: LoopHooks,
    *,
    run: RunContext,
    storage: RunStorage,
    response_context: ResponseTurnContext,
    context_documents: Mapping[str, ContextDocument],
    delegation_depth: int,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    run_child: ChildResponseRunner | None = None,
) -> tuple[AgentSpec, LoopHooks]:
    """Bind the attempt's CLI owner, then return the spec and hooks with the provider-facing tools.

    Each provider batch is checkpointed before its calls run. The build's tool policy runs around the calls Bash
    makes through the CLI and any direct lookup, not around Bash itself.
    """
    sandbox_only = build.surface.worker_sandbox is not None
    runtime = get_tool_runtime_context()
    if current_cli_lifetime() is None or (runtime is not None and not sandbox_only and runtime.orchestrator is None):
        raise MinimalModeUnavailableError(
            _failure(build, delegation_depth, "Minimal Bash requires an active managed response owner"),
        )
    catalog = await prepare_minimal_catalog(
        build,
        run=run,
        storage=storage,
        delegation_depth=delegation_depth,
        initial_toolkit_state=response_context.initial_toolkit_state,
        defer_connect=True,
        allow_toolkit_checkpoint_io=response_context.allow_toolkit_checkpoint_io,
    )
    try:
        owner = bind_minimal_owner(
            build,
            catalog,
            response_context=response_context,
            context_documents=context_documents,
            delegation_depth=delegation_depth,
            refresh_scheduler=refresh_scheduler,
            run_child=run_child,
        )
    except BaseException as exc:
        await catalog.close()
        _raise_failure(build, delegation_depth, exc)

    async def connect() -> None:
        try:
            await catalog.connect(build.spec.toolkits)
        except BaseException as exc:
            await catalog.close()
            _raise_failure(build, delegation_depth, exc)

    bash = replace(
        minimal_bash_toolkit(owner.execute_bash, sandboxed=sandbox_only),
        connect=connect,
        run_state=ToolkitRunState(
            None,
            catalog.snapshot_run_state,
            catalog.restore_run_state,
            catalog.refused_run_state_keys,
        )
        if catalog.has_stateful_toolkits or catalog.has_deferred_toolkits
        else None,
    )
    return (
        replace(spec, toolkits=_minimal_wire_toolkits(build, bash, hooks.tool_middleware)),
        replace(
            hooks,
            tool_middleware=(),
            before_dispatch=owner.checkpoint.capture,
            preserve_cancelled_toolkit_state=owner.checkpoint.preserve_cancelled_toolkit_state,
        ),
    )
