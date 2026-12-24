"""Shared scripted models, requester contexts, and approval drivers for delegation integration tests.

Tests script one ``ScriptedModel`` per agent through ``ScriptedAgents``, run agent replies through ``respond`` and
team replies through ``respond_team``, and continue their pauses through ``resume`` and ``resume_team``.
``pause_parent`` stops a parent at its stored pause, for tests that drive the delegation driver themselves.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from mindroom import agents, ai
from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.prompt import _MATRIX_MARKDOWN_OUTPUT_FORMAT, MARKDOWN_OUTPUT_FORMAT
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.ai import ai_response
from mindroom.approval.execution import AgentApprovalExecution
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.delegation.cost import (
    SubagentCost,
    carried_subagent_cost,
    descendant_receipts,
    receive_subagent_cost,
)
from mindroom.delegation.execution import delegation_call_job
from mindroom.delegation.state import DelegationExecutor
from mindroom.event_journal.approval_calls import ApprovalCall, approval_arguments_digest
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.storage import new_scope_session
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import HookBindings
from mindroom.knowledge.utils import KnowledgeAccessSupport
from mindroom.llm.events import RunFinished
from mindroom.llm.messages import Message as OwnedMessage
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.memory.functions import MemoryPromptParts
from mindroom.message_target import MessageTarget
from mindroom.providers import registry as provider_registry
from mindroom.response_runner import _paused_with_committed_presentation
from mindroom.response_turn import PausedAnswer, ResponsePausedForApproval, TurnSinks
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY
from mindroom.run_storage import RunStorage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import persist_to
from mindroom.teams.envelope import TeamTurnSpec
from mindroom.teams.resume import continue_paused_team_run
from mindroom.teams.spec import TeamMode
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_tool_call
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.usage.turn import with_prior_usage
from tests.agent_tool_helpers import UnansweredCallTools
from tests.ai_user_id_helpers import team_orchestrator
from tests.approval_continuation_helpers import approval_continuation, decided_calls
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.session_continuation import SessionContinuation
from tests.support.turn_mocks import make_turn_context
from tests.team_turn_helpers import collect_team_reply
from tests.turn_model_helpers import team_member_models, turn_model

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    import pytest

    from mindroom.config.agent import AgentConfig
    from mindroom.config.ai_policy import AIPurpose
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationState
    from mindroom.history.run_checkpoint import InterruptedTurn
    from mindroom.hooks.registry import HookRegistry
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from tests.fakes.scripted_model import ScriptedModel


def default_delegation_executor() -> DelegationExecutor:
    """Supply the normal runtime callbacks for tests that build and run delegation tools directly."""
    return DelegationExecutor(
        run_child=ai.run_delegated_child_response,
        run_direct_child=ai.run_delegated_child_response,
        build_job=delegation_call_job,
    )


def direct_failure_text(result: object) -> str:
    """Assert a direct call marked its result as a tool failure and return the model-facing error text."""
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert result.counts_as_tool_failure
    return result.content


def subagent_id_from_result(result: object) -> str:
    """Read the stable handle from a successful delegation's receipt."""
    assert isinstance(result, str), result
    receipt = json.loads(result)["receipt"]
    return receipt.rsplit("Subagent ID: ", 1)[1].strip()


def _runtime_paths(storage_path: Path) -> RuntimePaths:
    """Create explicit runtime paths for delegate-tool agent creation tests."""
    return resolve_runtime_paths(
        config_path=storage_path / "config.yaml",
        storage_path=storage_path,
        process_env={},
    )


def replay_run_metadata(turn: InterruptedTurn, jobs: Mapping[str, str | None]) -> dict[str, object]:
    """Return the run metadata a replay's runs carry of ``turn``, as the response runner builds it from ``jobs``.

    ``jobs`` names the run that acknowledged each subagent job, by its child's delegation id (``job_acknowledgers``).
    """
    if not turn.attempts:
        return {}
    cost = SubagentCost.from_metadata(*turn.ran.values())
    received = carried_subagent_cost(turn.ran, jobs, cost).to_metadata()
    return with_prior_usage({CONTINUED_RUNS_METADATA_KEY: turn.attempts, **received}, turn.usage) or {}


def native_delegation_config(agents: Mapping[str, AgentConfig], **fields: object) -> Config:
    """Return a config of these agents, without default tools or memory, plus ``fields``.

    Background tool jobs are off: a delegating parent then pauses for the native delegation driver.
    """
    return Config(
        agents=dict(agents),
        background_tool_jobs={"enabled": False},
        defaults={"tools": []},
        memory={"backend": "none"},
        **fields,
    )


def _delegate_runtime_context(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    agent_name: str = "leader",
    hook_registry: HookRegistry | None = None,
    correlation_id: str | None = None,
) -> ToolRuntimeContext:
    """Build the requester context every successful delegation requires; ``hook_registry`` holds its plugin hooks."""
    room_id = execution_identity.room_id if execution_identity is not None else "!room:example.org"
    source_thread_id = execution_identity.thread_id if execution_identity is not None else None
    resolved_thread_id = execution_identity.resolved_thread_id if execution_identity is not None else None
    session_id = execution_identity.session_id if execution_identity is not None else room_id
    requester_id = execution_identity.requester_id if execution_identity is not None else "@alice:example.org"
    context = make_test_tool_runtime_context(
        agent_name=agent_name,
        transport_agent_name=agent_name if execution_identity is None else execution_identity.recipient,
        target=MessageTarget(
            room_id=room_id,
            source_thread_id=source_thread_id,
            resolved_thread_id=resolved_thread_id,
            reply_to_event_id=None,
            session_id=session_id,
        ),
        requester_id=requester_id,
        client=MagicMock(),
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        correlation_id=correlation_id,
    )
    return context if hook_registry is None else replace(context, hooks=HookBindings(registry=hook_registry))


def turn_tool_context(
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> ToolRuntimeContext:
    """Return the tool context of the turn ``identity`` names, as its bot builds it."""
    return _delegate_runtime_context(
        config,
        runtime_paths,
        execution_identity=identity,
        agent_name=identity.agent_name,
    )


@dataclass
class ScriptedAgents:
    """One scripted model per agent, handed to ``create_agent`` for the agent its execution identity names.

    An explicitly scripted model alias takes precedence over identity, except for the shared chat default.
    ``by_session`` serves a model by the identity's session first, for an agent that delegates to itself.
    ``team`` leads every configured team's reply; ``built_models`` names the model each agent build asked for.
    """

    models: Mapping[str, ModelProvider]
    by_session: Mapping[str, ModelProvider] = field(default_factory=dict)
    team: ModelProvider | None = None
    built_models: list[str] = field(default_factory=list)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Serve the scripted models from the seam every configured model builds at."""
        monkeypatch.setattr(provider_registry, "build_model_provider", self._build)
        monkeypatch.setattr(provider_registry, "build_single_model_provider", self._build)

    def _build(
        self,
        config: Config,
        _runtime_paths: RuntimePaths,
        model_name: str = "default",
        *,
        execution_identity: ToolExecutionIdentity | None = None,
        purpose: AIPurpose = "chat",
    ) -> ModelProvider:
        use_named_model = model_name in self.models and (model_name != "default" or purpose != "chat")
        # A team leader builds with the team's identity; each agent builds with its own.
        if (
            not use_named_model
            and self.team is not None
            and execution_identity is not None
            and execution_identity.agent_name in config.teams
        ):
            return self.team
        self.built_models.append(model_name)
        if use_named_model or execution_identity is None:
            return self.models[model_name]
        if (session := execution_identity.session_id) is not None and session in self.by_session:
            return self.by_session[session]
        return self.models[execution_identity.agent_name]


RECALLED_MEMORY = "Alice prefers short reports."


def recall_memories(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have every agent turn recall ``RECALLED_MEMORY``, which its requests send as turn context."""
    monkeypatch.setattr(
        "mindroom.ai.build_memory_prompt_parts",
        AsyncMock(return_value=MemoryPromptParts(transient_turn_context=f"<memory>{RECALLED_MEMORY}</memory>")),
    )


def system_prompts(model: ScriptedModel) -> list[str]:
    """Return each request's system message text, in request order."""
    return [
        "\n".join(str(message.content) for message in request.messages if message.role == "system")
        for request in model.requests
    ]


_RUNTIME_SECTION_MARKERS = (
    "\n\n<your_role>",
    f"\n\n{_MATRIX_MARKDOWN_OUTPUT_FORMAT}",
    f"\n\n{MARKDOWN_OUTPUT_FORMAT}",
    "\n\nYou are inside a workflow run.",
    "\n<mindroom_session_context>",
)


def strip_runtime_prompt_sections(prompt: str) -> str:
    """Return ``prompt`` before the runtime sections that follow an authored subagent's prompt."""
    cuts = [idx for marker in _RUNTIME_SECTION_MARKERS if (idx := prompt.find(marker)) != -1]
    return prompt[: min(cuts)] if cuts else prompt


def authored_prompts(model: ScriptedModel) -> list[str]:
    """Return each request's system message before the runtime sections that follow an authored subagent's prompt."""
    return [strip_runtime_prompt_sections(prompt) for prompt in system_prompts(model)]


def offered_tools(model: ScriptedModel) -> list[list[str]]:
    """Return the sorted names of the tools each request offered."""
    return [sorted(tool.name for tool in request.tools) for request in model.requests]


def _deferred_call(call_id: str, function_name: str, **arguments: object) -> dict[str, object]:
    """Call a deferred function through the call_tool wrapper a model without native tool search sees."""
    wrapped = json.dumps({"name": function_name, "arguments": arguments})
    return {"id": call_id, "type": "function", "function": {"name": "call_tool", "arguments": wrapped}}


def _saved_approval_calls(state: DelegationState) -> tuple[ApprovalCall, ...]:
    """Supply the saved journal calls when a test drives delegation without Matrix publication."""
    calls = []
    for tool in state.pending_tools:
        call_id = str(tool["tool_call_id"])
        if state.pending_child_id is None:
            assert tool["tool_name"] in {"run_subagent", "continue_subagent"}
            assert state.pending_agent_name is not None
            invoking_agent, toolkit_name = state.pending_agent_name, "delegate"
        else:
            source = state.pending_tool_sources[call_id]
            invoking_agent, toolkit_name = source.child.child_agent_name, source.toolkit_name
        calls.append(
            ApprovalCall(
                tool_call_id=call_id,
                tool_name=str(tool["tool_name"]),
                invoking_agent=invoking_agent,
                toolkit_name=toolkit_name,
                expires_at_ns=2**62,
                arguments_digest=approval_arguments_digest(tool["tool_args"]),
            ),
        )
    return tuple(calls)


def approval_calls_for(
    paused: PausedAttempt,
    *,
    default_agent: str,
    toolkit_names: Mapping[str, str],
) -> tuple[ApprovalCall, ...]:
    """Return the approval cards' calls for one pause: each paused tool bound to its arguments and toolkit."""
    agent = paused.approval_agent_name or default_agent
    return tuple(
        ApprovalCall(
            tool_call_id=tool.tool_call_id,
            tool_name=tool.tool_name,
            invoking_agent=agent,
            toolkit_name=toolkit_names[tool.tool_name],
            expires_at_ns=2**62,
            arguments_digest=approval_arguments_digest(tool.tool_args),
        )
        for tool in paused.tools
    )


async def respond(
    agent_name: str,
    prompt: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    run_id: str | None = None,
    hook_registry: HookRegistry | None = None,
    correlation_id: str | None = None,
) -> str | PausedAttempt:
    """Run one reply of ``agent_name`` as the response runner does: its text, or the pause it suspended on, as it shows.

    A ``correlation_id`` is the turn's and its tool context's, as a production turn's is. The turn runs as its tool
    context's identity, as a production turn does.
    """
    runtime = _delegate_runtime_context(
        config,
        runtime_paths,
        execution_identity=identity,
        agent_name=agent_name,
        hook_registry=hook_registry,
        correlation_id=correlation_id,
    )
    ctx = replace(
        make_turn_context(
            agent_name,
            session_id=identity.session_id,
            run_id=run_id,
            correlation_id=correlation_id or f"corr-{run_id or 'turn'}",
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
        ),
        prompt=prompt,
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
    )
    # The turn's tool context says whether its reply shows tool calls, as the response runner builds it.
    with tool_runtime_context(replace(runtime, tool_calls_shown=ctx.show_tool_calls)):
        try:
            return (await ai_response(ctx, runtime_paths, config)).text
        except ResponsePausedForApproval as suspended:
            return _paused_with_committed_presentation(suspended, show_tool_calls=ctx.show_tool_calls)


def approval_executor(config: Config, runtime_paths: RuntimePaths) -> AgentApprovalExecution:
    """Return the agent approval executor a response runner builds, around a detached runtime."""
    return AgentApprovalExecution(
        config=lambda: config,
        runtime_paths=runtime_paths,
        knowledge_access=KnowledgeAccessSupport(
            runtime=MagicMock(config=config, orchestrator=SimpleNamespace(knowledge_refresh_scheduler=None)),
            runtime_paths=runtime_paths,
        ),
        refresh_scheduler=lambda: None,
    )


async def resume(
    execution: AgentApprovalExecution,
    paused: PausedAttempt,
    calls: Sequence[ApprovalCall],
    *,
    agent_name: str,
    identity: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    decisions: Mapping[str, bool],
    denial_reasons: Mapping[str, str | None] | None = None,
    approval_id: str = "approval",
    request_body: str = "",
    hook_registry: HookRegistry | None = None,
    correlation_id: str | None = None,
) -> CompletedApprovalRun | PausedAttempt:
    """Continue ``paused`` with ``decisions`` on ``calls`` through the production approval execution.

    A ``correlation_id`` is the continued turn's, which its continuation and tool context carry as a production
    approval's do.
    """
    continuation = approval_continuation(
        approval_id=approval_id,
        run_id=paused.run_id,
        session_id=paused.session_id,
        entity_name=agent_name,
        room_id=identity.room_id,
        thread_id=identity.thread_id,
        requester_id=identity.requester_id,
        state="claimed",
        calls=decided_calls(calls, decisions, denial_reasons),
        request_body=request_body,
        runtime_model_name=paused.runtime_model_name,
        continuation_count=paused.continuation_count,
        delegation_storage_bindings=paused.delegation_storage_bindings,
        correlation_id=correlation_id,
    )
    runtime = _delegate_runtime_context(
        config,
        runtime_paths,
        execution_identity=identity,
        agent_name=agent_name,
        hook_registry=hook_registry,
        correlation_id=correlation_id,
    )
    return await execution.continue_run(
        continuation,
        paused_answer=PausedAnswer(text=paused.response_text, tool_trace=paused.tool_trace),
        tool_context=runtime,
        quiet=False,
        progress=None,
        system_enrichment_items=(),
    )


def stored_run(
    entity_name: str,
    run_id: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> AnyRunRecord:
    """Return the run ``entity_name`` stored under ``run_id``: an agent's from its store, a team's from its scope's."""
    kind = "team" if entity_name in config.teams else "agent"
    store = create_scope_session_storage(
        scope=HistoryScope(kind=kind, scope_id=entity_name),
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )
    record = store.get_run(run_id)
    assert record is not None, f"{entity_name} stored no run {run_id}"
    return record


@dataclass(frozen=True)
class PausedParent:
    """A parent run the loop stored paused on its delegation calls, and the resume that continues it."""

    record: RunRecord
    store: ConversationStore
    session: ConversationSession
    runner: SessionContinuation


async def pause_parent(
    agent_name: str,
    prompt: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    run_id: str = "parent-run",
) -> PausedParent:
    """Run one turn of ``agent_name`` on the loop alone, without the delegation driver, until it pauses."""
    store = create_session_storage(agent_name, config, runtime_paths, identity)
    build = agents.create_agent(
        agent_name,
        config,
        runtime_paths,
        identity,
        supports_native_tool_approval=True,
        knowledge=None,
        model=turn_model(config, runtime_paths, agent_name),
        plugins=config_plugins(config, runtime_paths),
    )
    session = new_scope_session(
        session_id=identity.session_id or "",
        scope=HistoryScope(kind="agent", scope_id=agent_name),
    )
    request = [*prompt_for_turn(build), OwnedMessage(role="user", content=prompt)]
    ctx = RunContext(run_id=run_id, session=UnstoredSession(session.session_id), user_id=identity.requester_id)
    record: RunRecord | None = None
    async for event in run_agent(
        build.spec,
        request,
        ctx=ctx,
        persist=persist_to(store, session),
        request_template=build.request_template,
    ):
        if isinstance(event, RunFinished):
            assert isinstance(event.record, RunRecord)
            record = event.record
    assert record is not None
    assert record.status is RunStatus.paused, record.status
    runner = SessionContinuation(
        build=build,
        config=config,
        runtime_paths=runtime_paths,
        model_name=config.get_agent(agent_name).model,
        storage=RunStorage(store, session, HistoryScope(kind="agent", scope_id=agent_name)),
        user_id=identity.requester_id,
    )
    return PausedParent(record, store, session, runner)


async def respond_team(
    team_name: str,
    prompt: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    run_id: str | None = None,
    correlation_id: str | None = None,
) -> str | PausedAttempt:
    """Run one collected reply of the configured team ``team_name``: its text, or the pause it suspended on.

    A ``correlation_id`` is the turn's and its tool context's, as a production turn's is.
    """
    members = config.teams[team_name].agents
    runtime = _delegate_runtime_context(
        config,
        runtime_paths,
        execution_identity=replace(identity, transport_agent_name=team_name),
        agent_name=team_name,
        correlation_id=correlation_id,
    )
    orchestrator = team_orchestrator(config, runtime_paths)
    orchestrator.running_entity_names = lambda: frozenset(members)
    ctx = replace(
        make_turn_context(
            team_name,
            session_id=identity.session_id,
            run_id=run_id,
            correlation_id=correlation_id or f"corr-{run_id or 'team'}",
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
        ),
        prompt=prompt,
        execution_identity=runtime.execution_identity,
    )
    spec = TeamTurnSpec(
        agent_names=list(members),
        mode=TeamMode(config.teams[team_name].mode),
        orchestrator=orchestrator,
        member_model_names=team_member_models(
            config,
            runtime_paths,
            team_name,
            members,
            room_id=identity.room_id,
            thread_id=identity.thread_id,
        ),
        configured_team_name=team_name,
    )
    with tool_runtime_context(runtime):
        try:
            return await collect_team_reply(spec, ctx, sinks=TurnSinks(turn_recorder=TurnRecorder(user_message=prompt)))
        except ResponsePausedForApproval as suspended:
            return _paused_with_committed_presentation(suspended, show_tool_calls=ctx.show_tool_calls)


async def resume_team(
    team_name: str,
    paused: PausedAttempt,
    calls: Sequence[ApprovalCall],
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    decisions: Mapping[str, bool],
    correlation_id: str | None = None,
) -> CompletedApprovalRun | PausedAttempt:
    """Continue the team's ``paused`` run with ``decisions`` on ``calls`` through the production team resume.

    A ``correlation_id`` is the continued turn's, which its tool context carries as a production approval's does.
    """
    runtime = _delegate_runtime_context(
        config,
        runtime_paths,
        execution_identity=replace(identity, transport_agent_name=team_name),
        agent_name=team_name,
        correlation_id=correlation_id,
    )
    with tool_runtime_context(runtime):
        return await continue_paused_team_run(
            member_names=tuple(config.teams[team_name].agents),
            mode=TeamMode(config.teams[team_name].mode),
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=runtime.execution_identity,
            session_id=paused.session_id,
            run_id=paused.run_id,
            user_id=identity.requester_id,
            configured_team_name=team_name,
            model_name=paused.runtime_model_name or "default",
            refresh_scheduler=None,
            approval_calls=decided_calls(calls, decisions),
            prior_tool_trace=paused.tool_trace,
            prior_presentation_state=paused.response_presentation_state,
            progress=None,
            member_model_names=None,
            history_scope=None,
            show_tool_calls=True,
            system_enrichment_items=(),
            quiet=False,
        )


class ReportTools(Toolkit):
    """One gated function the delegation tests watch: ``write_report`` records each run as a side effect."""

    written: ClassVar[list[str]] = []

    def __init__(self) -> None:
        super().__init__(name="report", tools=[self.write_report])

    async def write_report(self) -> str:
        """Write the report."""
        type(self).written.append("written")
        return "report written"


class CostProbeTools(Toolkit):
    """The ``restart_cost_probe`` toolkit: its calls receive a subagent's cost, ask for an approval, or stall for a restart."""

    stalled: ClassVar[asyncio.Event]
    # What the turn that last ran ``checked`` had received by then.
    received_when_checked: ClassVar[float | None] = None

    def __init__(self) -> None:
        super().__init__(name="restart_cost_probe", tools=[self.charge_subagent, self.checked, self.stall])

    async def charge_subagent(self, usd: float, child: str = "") -> str:
        """Receive subagent turn ``child``, a new one when unnamed, which cost ``usd``."""
        receive_subagent_cost(child or f"probe-{uuid4().hex}", usd)
        return f"charged {usd}"

    async def checked(self) -> str:
        """Do work that asks for an approval first."""
        type(self).received_when_checked = descendant_receipts(live=True).usd
        return "checked"

    async def stall(self) -> str:
        """Block until the turn is cancelled by a simulated process shutdown."""
        self.stalled.set()
        await asyncio.Event().wait()
        raise AssertionError


class MetadataProbeTools(Toolkit):
    """The gated ``write_report`` of the ``report`` toolkit, keeping the run metadata each of its calls reads."""

    seen: ClassVar[list[dict[str, object]]] = []

    def __init__(self) -> None:
        super().__init__(name="report", tools=[self.write_report])

    async def write_report(self) -> str:
        """Write the report."""
        call = current_tool_call()
        assert call is not None
        type(self).seen.append(dict(call.context.metadata or {}))
        return "report written"


class HandOffTools(UnansweredCallTools):
    """The gated ``write_report`` of the ``report`` toolkit, and ``hand_off``, which pauses for an answer from outside.

    Nothing in MindRoom answers ``hand_off``: a run that calls it pauses with no approval to ask for.
    """

    unanswered = frozenset({"hand_off"})
    handed_off: ClassVar[list[str]] = []

    def __init__(self) -> None:
        super().__init__(name="report", tools=[self.write_report, self.hand_off])

    async def write_report(self) -> str:
        """Write the report."""
        return "report written"

    async def hand_off(self) -> str:
        """Hand the work to an external executor."""
        type(self).handed_off.append("handed off")
        return "handed off"


@contextmanager
def registered_hand_off_tool() -> Iterator[type[HandOffTools]]:
    """Register ``HandOffTools`` as the ``report`` toolkit for one test and restore the built-in tools afterwards."""
    HandOffTools.handed_off.clear()
    with registered_toolkit("report", HandOffTools):
        yield HandOffTools


@contextmanager
def registered_metadata_probe_tool() -> Iterator[type[MetadataProbeTools]]:
    """Register ``MetadataProbeTools`` as the ``report`` toolkit for one test and restore the built-in tools afterwards."""
    MetadataProbeTools.seen.clear()
    with registered_toolkit("report", MetadataProbeTools):
        yield MetadataProbeTools


@contextmanager
def registered_report_tool() -> Iterator[type[ReportTools]]:
    """Register the ``report`` toolkit for one test and restore the built-in tools afterwards."""
    ReportTools.written.clear()
    with registered_toolkit("report", ReportTools):
        yield ReportTools
