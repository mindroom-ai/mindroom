"""What ``create_agent`` builds for the agent loop: the agent's spec, prompt, request settings, and surface."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindroom.agent_loop.prompt import render_system_messages

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.agent_loop.prompt import PromptSpec
    from mindroom.agent_loop.spec import AgentSpec
    from mindroom.agent_loop.tools import ToolBatch
    from mindroom.agent_modes import AgentMode
    from mindroom.history.types import ResolvedHistorySettings
    from mindroom.hooks.registry import HookRegistry
    from mindroom.knowledge.search import KnowledgeSourceDescription
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelRequest
    from mindroom.tool_jobs.execution import JobActor
    from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit
    from mindroom.tool_system.invocation import ToolMiddleware
    from mindroom.tool_system.output_files import ToolOutputFilePolicy
    from mindroom.tool_system.skills import SkillsToolkit
    from mindroom.workers.models import WorkerSandboxConfig


type InlineToolApproval = Callable[[str, LoopState, ToolBatch], Awaitable[ToolBatch]]


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentSurface:
    """How the agent presents its tools to the model.

    Standard mode offers the spec's tools; ``cli_shell`` says the agent's shell commands can call its other tools
    through ``mindroom-agent``. Minimal mode offers one Bash function through which the agent reaches the spec's
    tools and the toolkits in ``deferred`` once it materializes them, and reads ``context_documents``, the complete
    preload files before the prompt cap, listed as ``context_files`` relative to its workspace, and
    ``knowledge_sources``, the knowledge bases its search reaches after the persona and approval gating.

    Minimal mode's bootstrap message names the agent by ``identity`` when an authored persona replaces it, lists
    ``toolkit_names`` as its roster, points at its file memory under ``memory_root``, names the CLI command that runs
    in a named worker when ``named_worker_mode`` says its shell offers them, and ends with the Mind agent's
    ``runtime_context`` and the ``minimal_instructions``; ``interactive_prompt`` and ``skill_toolkit`` provide context documents
    beside the role and instructions. ``output_file_policy`` saves large CLI results and their media in the agent's
    workspace.
    """

    mode: AgentMode
    cli_shell: bool = False
    deferred: tuple[DeferredAgentToolkit, ...] = ()
    context_documents: tuple[str, ...] = ()
    context_files: tuple[str, ...] = ()
    knowledge_sources: tuple[KnowledgeSourceDescription, ...] = ()
    identity: str | None = None
    subagent_context: str = ""
    toolkit_names: tuple[str, ...] = ()
    memory_root: Path | None = None
    runtime_context: str = ""
    named_worker_mode: Literal["workspace", "scratch"] | None = None
    minimal_instructions: tuple[str, ...] = ()
    interactive_prompt: str = ""
    skill_toolkit: SkillsToolkit | None = None
    output_file_policy: ToolOutputFilePolicy | None = None
    worker_sandbox: WorkerSandboxConfig | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentBuild:
    """One configured agent as ``create_agent`` built it.

    ``spec`` carries no system messages: ``prompt_for_turn`` renders them per turn from ``prompt``, whose
    ``turn_context`` is the build's own context, the date and session context. ``request_template`` holds the
    settings of every request of a run, such as the deferred tool names. Each function a run offers names the
    authored toolkit it comes from, which approvals check (``tool_owners_by_agent``); a function generated for the
    agent, such as the knowledge search, names none. ``tool_policy`` is the agent's tool-call policy, outermost
    first: the binding through which a scheduled call runs one of the build's functions (for a build that offers the
    scheduler), plugin before and after hooks, call recording, and the computer announcement. ``tool_jobs`` is the agent
    as tool jobs see it while the instance runs them, which the loop's hooks offer the wait budget of its managed calls
    and the notices of its ended jobs for. Every call runs through ``tool_policy`` behind tool-job admission when
    ``tool_jobs`` is set (``agent_tool_middleware``), and admission runs a managed job's call through ``tool_policy``
    again in the job's own task, so a step that must reach every call joins ``tool_policy``.
    """

    spec: AgentSpec
    prompt: PromptSpec
    request_template: ModelRequest
    history_settings: ResolvedHistorySettings
    surface: AgentSurface
    tool_policy: tuple[ToolMiddleware, ...]
    tool_jobs: JobActor | None
    # Batch planning uses the same snapshot the build bound into its per-call policy.
    tool_hook_registry: HookRegistry | None = None
    # The configured model name that supplied spec.model, independent of the provider's model ID.
    model_name: str | None = None
    inline_tool_approval: InlineToolApproval | None = None

    @property
    def has_compact_context(self) -> bool:
        """Whether this build offers the compaction tool to the model, via search or the CLI if needed.

        A tool filter can remove portable search's ``call_tool`` while ``compact_context`` stays in ``model_functions``
        as a deferred function. Its schema is hidden from the model, so without the wrapper it cannot be called.
        """
        if self.surface.mode == "minimal":
            return self.surface.worker_sandbox is None and "compact_context" in self.surface.toolkit_names
        tools, deferred = self.spec.model_functions, self.request_template.deferred_tools
        return "compact_context" in tools and (
            not deferred.portable or "compact_context" not in deferred.names or "call_tool" in tools
        )


def tool_owners_by_agent(build: AgentBuild) -> dict[tuple[str, str], str]:
    """Return the authored toolkit of each function the build offers, keyed ``(agent id, function)`` as approvals look it up.

    A function generated for the agent names no toolkit and is left out.
    """
    return {
        (build.spec.id, name): function.toolkit
        for name, function in build.spec.functions.items()
        if function.toolkit is not None
    }


def prompt_for_turn(build: AgentBuild, *context: str, meter_instructions: str | None = None) -> tuple[Message, ...]:
    """Render the system messages of one turn: the build's prompt with the turn's context blocks appended in order.

    The blocks join the turn part, so the stable part stays the build's own. Each block follows the context so far
    after one blank line, trailing whitespace of the earlier text dropped; an empty block adds nothing.
    """
    turn_context = build.prompt.turn_context
    for block in context:
        turn_context = appended_context(turn_context, block)
    prompt = replace(build.prompt, turn_context=turn_context, meter_instructions=meter_instructions)
    return render_system_messages(prompt)


def appended_context[Context: (str, str | None)](existing: Context, block: str) -> Context:
    """Return ``existing``, stripped, then ``block`` after one blank line; an empty block adds nothing.

    A context that is None stays None until a block is appended.
    """
    if not block:
        return existing
    stripped = (existing or "").strip()
    return f"{stripped}\n\n{block}" if stripped else block


__all__ = [
    "AgentBuild",
    "AgentSurface",
    "InlineToolApproval",
    "appended_context",
    "prompt_for_turn",
    "tool_owners_by_agent",
]
