"""CLI approval recovery uses the existing claim and normal response driver."""

# ruff: noqa: ANN001, ANN002, ANN003, ANN202, ARG002, PLR0915

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import nio
import pytest

from mindroom import agents, ai
from mindroom.agent_cli import cli_approval_recovery, response_owner
from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.agent_cli.bash import minimal_bash_toolkit
from mindroom.agent_cli.checkpoint import BatchCheckpoint
from mindroom.agent_cli.lifetime import current_cli_lifetime, response_cli_lifetime
from mindroom.agent_cli.minimal_agent import bind_minimal_owner, prepare_minimal_catalog
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.session import CONFIG_RELOAD_CALL, RELOAD_STOPPED, CliAuthenticationError, TurnToolRegistry
from mindroom.agent_cli.shell_access import agent_cli_shell_env
from mindroom.agent_cli.shell_contract import current_agent_cli_shell_env
from mindroom.agent_loop.spec import RunContext
from mindroom.agent_loop.tools import PlannedCall, dispatch_tool_calls
from mindroom.ai import stream_agent_response as ai_stream_agent_response
from mindroom.approval import execution as approval_execution
from mindroom.approval import tool_owners as approval_tools
from mindroom.approval.placement import approval_card_arguments
from mindroom.approval.receipt_readers import add_approval_receipt_reader, approval_receipt_context
from mindroom.approval.response import identify_approval_tools, plan_approval_calls
from mindroom.attachments.storage import register_bytes_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import CompactionConfig, ModelConfig, ModelPricing, ModelPricingTier
from mindroom.delegation.cost import SubagentCost
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, CallKey, approval_arguments_digest
from mindroom.goal_mode import GOAL_CONTINUATION_NOTICE_TEXT, GOAL_INSTRUCTIONS
from mindroom.history.conversation_text import is_draft_run
from mindroom.history.run_checkpoint import link_response_event, recover_interrupted_turn
from mindroom.history.storage import read_fold_basis, remove_history_of_redacted_events, update_pruned_tool_outputs
from mindroom.history.summary_message import compaction_summary_message, is_scope_summary, summary_follows
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.history.types import HistoryScope
from mindroom.hooks.types import EnrichmentItem
from mindroom.knowledge.read_protocol import SearchHit
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.llm.errors import InvalidRequest
from mindroom.llm.events import ToolCallOrigin
from mindroom.llm.media import Audio, Image, Video
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_continuation_notice, render_transient_context, system_text
from mindroom.llm.runs import RunRecord, RunRequirement, RunStatus, ToolExecution, VideoBudget
from mindroom.llm.usage import ProviderCall, RunMetrics
from mindroom.matrix.users import AgentMatrixUser
from mindroom.media_inputs import MediaInputs
from mindroom.message_target import MessageTarget
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
    owner_run_metadata,
    resolve_owner_run,
    restore_owner_run,
    resume_owner_run,
)
from mindroom.prompts import BACKGROUND_JOBS_FOLLOW_UP_PROMPT
from mindroom.providers.identity import model_identity
from mindroom.providers.openai.client_video import MAX_VIDEO_RESULT_BYTES, read_video
from mindroom.reply_scope import current_span
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import (
    CompletedApprovalRun,
    PausedAnswer,
    PausedAttempt,
    ResponsePausedForApproval,
    apply_exact_approval_decisions,
)
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    MATRIX_RESPONSE_EVENT_ID_METADATA_KEY,
    MATRIX_SOURCE_EVENT_IDS_METADATA_KEY,
)
from mindroom.run_storage import RunStorage
from mindroom.run_telemetry import TurnTelemetry
from mindroom.session_storage.agent_storage import create_agent_state_storage, create_session_storage
from mindroom.session_storage.store import persist_to
from mindroom.session_storage.summary_rows import append_summary
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.cli_events import emit_cli_suspension
from mindroom.tool_system.context_scope import current_call, current_tool_call, get_tool_runtime_context
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolGate, ToolOutcome, ToolValue
from mindroom.tool_system.toolkits import adapt_callable, adapt_toolkit
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import NO_TOOLS_DENIAL_MESSAGE, TurnRestrictions
from mindroom.usage.turn import with_prior_usage
from mindroom.workers import named
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.access_schema_support import with_responder_access
from tests.approval_continuation_helpers import (
    RECEIPT_CALLS,
    RECEIPT_TEXT,
    approval_continuation,
    carries_approval_receipt,
    claim_continuation,
    decided_calls,
    receipts,
    resumed_approval,
)
from tests.bot_helpers import make_test_agent_bot
from tests.delegation_helpers import ScriptedAgents
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.goal_helpers import goal_context
from tests.history_helpers import SummaryCalls, store_fold
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    ScriptedProvider,
    agent_cli_api,
    capture_bash_batch,
    checkpoint_loop_state,
    cli_window,
    install_scripted_shell,
    offered_tools,
    settled_receipt,
    shell_cli_owner,
)
from tests.providers.golden_support import pipeline_provider, streamed_reply
from tests.providers.openai_family_support import offered_video_ids, video_adapter, video_metadata_call
from tests.reply_span_helpers import reply_span, response_span
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import _bot
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock
from tests.support.common import TEST_PASSWORD
from tests.support.sessions import stored_session_state
from tests.support.turn_deps import install_runtime_journal_support, unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import install_model_providers
from tests.support.video import clip_bytes
from tests.test_agent_cli_authority import _runtime_context, _turn_context
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.test_agent_cli_standard_mode import _call_and_wait
from tests.test_named_workers import _FakeBackend, _retired, _route_through, _static_worker_manager_lease
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_origin import TurnOrigin
    from tests.minimal_agent_fixtures import Step


def _job_follow_up_origin(runtime: ToolRuntimeContext) -> TurnOrigin:
    return replace(message_origin(sender_id=runtime.requester_id), intent=TurnIntent.JOB_FOLLOW_UP)


def _minimal_build(runtime: ToolRuntimeContext, **options) -> AgentBuild:
    """Build the helper as approval recovery rebuilds a minimal agent."""
    return agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        supports_native_tool_approval=True,
        **(
            {
                "knowledge": None,
                "model": turn_model(runtime.config, runtime.runtime_paths, "helper"),
                "plugins": config_plugins(runtime.config, runtime.runtime_paths),
            }
            | options
        ),
    )


def _with_toolkit(build: AgentBuild, toolkit: AdaptedToolkit) -> AgentBuild:
    """Return ``build`` also offering ``toolkit``, each of its functions authored under its name."""
    authored = replace(
        toolkit,
        functions=tuple(
            replace(function, toolkit=toolkit.name, registered_toolkit=toolkit.name) for function in toolkit.functions
        ),
    )
    return replace(build, spec=replace(build.spec, toolkits=(*build.spec.toolkits, authored)))


def _saved(
    store: ConversationStore,
    session_id: str,
    record: RunRecord,
    *,
    record_usage: bool = False,
) -> tuple[RunRecord, ConversationSession]:
    """Store ``record`` and return it with its session as recovery reads them."""
    store.save_run(
        ConversationSession(session_id=session_id, kind="agent", owner_id="helper"),
        record,
        record_usage=record_usage,
    )
    session = store.load_session(session_id)
    persisted = store.get_run(record.run_id)
    assert session is not None
    assert isinstance(persisted, RunRecord)
    return persisted, session


def _helper_runtime(tmp_path: Path, *, cli_registry: TurnToolRegistry | None = None, **helper) -> ToolRuntimeContext:
    runtime = _runtime_context(tmp_path, cli_registry=cli_registry)
    runtime.config.agents["helper"] = AgentConfig(display_name="Helper", memory_backend="file", **helper)
    runtime.config.administrators = [runtime.requester_id]
    return runtime


def test_cli_handoff_keeps_the_worker_placement_that_was_approved(tmp_path: Path) -> None:
    """Forward the ledger's binding, not one recomputed after the human wait or read from a run row."""
    _runtime_context(tmp_path)
    tool = ToolExecution(
        tool_call_id="command",
        tool_name="run_worker_command",
        tool_args={"args": "true", "worker": "box"},
        requires_confirmation=True,
    )
    paused = PausedAttempt(
        session_id="session",
        run_id="run",
        requirements=(RunRequirement(tool),),
        toolkit_owners={("helper", tool.tool_name): "shell"},
    )
    approved = ApprovalCall(
        tool.tool_call_id,
        tool.tool_name,
        "helper",
        0,
        decision=ApprovalDecision.APPROVED,
        toolkit_name="shell",
        arguments_digest="original-placement-digest",
    )
    resolved = apply_exact_approval_decisions(paused.requirements, (approved,))
    [forwarded] = resolved
    assert forwarded.tool_execution.approved_worker_digest == approved.arguments_digest
    assert "approved_worker_digest" not in tool.to_dict()
    restored = ToolExecution.from_dict({**tool.to_dict(), "approved_worker_digest": "forged"})
    assert restored.approved_worker_digest is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
async def test_cli_worker_follow_up_uses_its_approved_inherited_environment(tmp_path, monkeypatch, restart) -> None:
    """A CLI approval preserves the selected image without adding an environment to the authored call."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(
        tmp_path,
        cli_registry=registry,
        tools=["shell"],
        named_workers=1,
        worker_scope="user_agent",
    )
    environments = {"tools": {"image": "runner/tools@sha256:" + "a" * 64, "description": "Extra tools"}}
    paths = replace(
        runtime.runtime_paths,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "runner/default:test",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
            "MINDROOM_API_KEY": "test-only-api-key-not-used-outside-this-test",
            "MINDROOM_AGENT_CLI_PRIMARY_URL": "https://primary.example.test",
            "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON": json.dumps(environments),
        },
    )
    config = bind_runtime_paths(runtime.config, paths)
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="run_worker_command", action="require_approval")],
    )
    follow_up = {"args": ["printf", "follow-up"], "worker": "build"}
    approvals: list[tuple[PausedAttempt, ApprovalCall]] = []
    contexts = []
    waiting = asyncio.Event()

    def respond(_url, _payload):
        call = current_tool_call()
        assert call is not None
        contexts.append((dict(call.arguments), call.context.worker_approval_options))
        return {"ok": True, "result": "ran"}

    async def approve(paused):
        [tool] = paused.tools
        preview, digest = approval_card_arguments(
            tool.tool_name,
            tool.tool_args,
            paths,
            toolkit_name="shell",
            agent_name="helper",
            worker_options=tool.worker_approval_options,
        )
        assert preview["environment"] == "tools"
        assert digest is not None
        approval = ApprovalCall(
            tool.tool_call_id,
            tool.tool_name,
            "helper",
            expires_at_ns=2**62,
            decision=ApprovalDecision.APPROVED,
            toolkit_name="shell",
            arguments_digest=digest,
            human_approval_required=True,
        )
        approvals.append((paused, approval))
        if len(approvals) == 2 and restart:
            waiting.set()
            await asyncio.Future()
        return tuple(apply_exact_approval_decisions(paused.requirements, (approval,)))

    async def run_shell_command(args: str) -> str:
        assert args == "scripted parent"
        owner = shell_cli_owner(registry)
        for arguments in ({"args": ["printf", "first"], "worker": "build", "environment": "tools"}, follow_up):
            queued = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="shell",
                    function="run_worker_command",
                    arguments=arguments,
                ),
            )
            receipt = await settled_receipt(owner, queued["call_id"])
            assert receipt["status"] == "completed", receipt["outcome"]
        return "Bash finished"

    backend = _FakeBackend()
    _route_through(monkeypatch, backend, respond)
    monkeypatch.setattr(
        named,
        "lease_configured_primary_worker_manager",
        lambda _, **_kwargs: _static_worker_manager_lease(backend),
    )
    monkeypatch.setattr(response_owner, "authorize_prepared_tool_call", AsyncMock())
    runtime = replace(
        runtime,
        runtime_paths=paths,
        config=config,
        config_provider=lambda: config,
        turn_id="turn",
        cli_approval_handler=approve,
    )
    store = create_session_storage("helper", config, paths, runtime.execution_identity)
    session = ConversationSession(session_id=runtime.session_id, kind="agent", owner_id="helper")
    run = RunContext(run_id="run", user_id=runtime.requester_id, session=session)
    with idle_worker_cleanup_owner(), tool_runtime_context(runtime):
        build = _minimal_build(runtime)
        assert "run_worker_command" in build.spec.functions
        toolkits = tuple(
            replace(
                toolkit,
                functions=tuple(
                    replace(fn, entrypoint=run_shell_command) if fn.name == "run_shell_command" else fn
                    for fn in toolkit.functions
                ),
            )
            for toolkit in build.spec.toolkits
        )
        scripted = replace(build, spec=replace(build.spec, toolkits=toolkits))
        async with execution_resources(response=True), response_cli_lifetime():
            catalog = await prepare_minimal_catalog(
                scripted,
                run=run,
                storage=RunStorage(store, session, None),
                delegation_depth=0,
            )
            owner = bind_minimal_owner(
                build,
                catalog,
                response_context=_turn_context(),
                context_documents={},
                delegation_depth=0,
            )
            await capture_bash_batch(owner, ("outer", {"command": "scripted parent"}))
            bash = asyncio.create_task(
                owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "scripted parent"}, "outer"),
            )
            if restart:
                try:
                    await asyncio.wait_for(waiting.wait(), timeout=5)
                finally:
                    bash.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await bash
            else:
                assert (await bash).content == "Bash finished"

        assert await _retired(backend) == [backend.specs[0].worker_key]
        paused, approval = approvals[-1]
        assert paused.cli_call is not None
        assert paused.cli_call["arguments"] == follow_up
        if restart:
            persisted, session = store.get_run(run.run_id), store.load_session(runtime.session_id)
            assert isinstance(persisted, RunRecord)
            assert session is not None
            payload = CliApprovalCall.from_dict(paused.cli_call)
            continuation = approval_continuation(
                run_id=run.run_id,
                session_id=session.session_id,
                entity_name="helper",
                state="claimed",
                calls=(approval,),
                requester_id=runtime.requester_id,
                room_id=runtime.room_id,
                thread_id=runtime.resolved_thread_id,
                correlation_id=runtime.correlation_id,
            )
            async with execution_resources(response=True):
                result = await cli_approval_recovery.continue_cli_approval(
                    build,
                    continuation,
                    payload,
                    persisted,
                    RunStorage(store, session, None),
                    paused_answer=PausedAnswer(),
                    runtime_context=runtime,
                    authorize=AsyncMock(),
                    progress=None,
                )
            assert isinstance(result, cli_approval_recovery.ApprovalTurn)
            assert "ran" in result.ctx.runtime_context_messages[0].get_content_string()

    assert len(contexts) == 2
    assert contexts[-1] == (
        follow_up,
        {"environment": "tools", "sandbox": True, "mount_dir": None, "mount_read_only": False},
    )
    assert backend.specs[-1].environment == backend.specs[0].environment
    assert backend.specs[-1].sandbox == backend.specs[0].sandbox


@pytest.mark.asyncio
async def test_approval_tool_restore_requires_current_tool_search_assignment(tmp_path: Path) -> None:
    """A saved approval owned by the search toolkit restores only while deferred tools remain assigned."""
    runtime = _runtime_context(tmp_path)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=["shell", {"sleep": {"defer": True}}],
    )
    call = ApprovalCall("search", "tool_search", "helper", 100, toolkit_name="dynamic_tools")
    identity = runtime.execution_identity
    required = await approval_tools.required_approval_tool_names(
        "helper",
        (call,),
        config=runtime.config,
        runtime_paths=runtime.runtime_paths,
        tools=config_plugins(runtime.config, runtime.runtime_paths).tools,
        execution_identity=identity,
        delegation_depth=0,
    )
    assert required == ("dynamic_tools",)
    runtime.config.agents["helper"].tools = ["shell"]
    with pytest.raises(RuntimeError, match="no longer permitted"):
        await approval_tools.required_approval_tool_names(
            "helper",
            (call,),
            config=runtime.config,
            runtime_paths=runtime.runtime_paths,
            tools=config_plugins(runtime.config, runtime.runtime_paths).tools,
            execution_identity=identity,
            delegation_depth=0,
        )


class _Index:
    """A published index whose every search is recorded and answered with one chunk."""

    def __init__(self, searches: list[str]) -> None:
        self.searches = searches

    async def asearch(self, query: str, *, limit: int) -> list[SearchHit]:
        self.searches.append(query)
        return [SearchHit(content="saved generated memory")]


def _knowledge(searches: list[str]) -> AgentKnowledge:
    description = KnowledgeSourceDescription(base_id="notes", description="Saved notes")
    return AgentKnowledge(sources=(KnowledgeSource(description=description, index=_Index(searches)),))


def _approval_execution(tmp_path: Path, runtime: ToolRuntimeContext, monkeypatch, knowledge: AgentKnowledge | None):
    runner = unwrap_extracted_collaborator(_bot(tmp_path / "runner")._response_runner)
    execution = replace(
        runner.approvals._approval_execution,
        config=lambda: runtime.config,
        runtime_paths=runtime.runtime_paths,
    )
    monkeypatch.setattr(
        execution.knowledge_access,
        "resolve_for_agent_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=knowledge)),
    )
    return execution


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("continuation_count", "prompt_state"),
    [(2, "ordinary"), (2, "unfolded"), (2, "folded"), (2, "restarted"), (4, "ordinary")],
)
async def test_recovered_model_switch_call_retains_response_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    continuation_count: int,
    prompt_state: Literal["ordinary", "unfolded", "folded", "restarted"],
) -> None:
    """Recovery preserves knowledge, cancellation registration and the remaining budget.

    The follow-up turn, built afresh after the switch, sends the approval receipt the runner binds and the resume's
    system enrichment.
    """
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell", "thread_model"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    identity = runtime.execution_identity
    knowledge = _knowledge([])
    builds = []
    real_create = agents.create_agent

    def build(*args, **kwargs):
        built = real_create(*args, **kwargs)
        builds.append(built)
        return built

    monkeypatch.setattr(ai, "create_agent", build)
    model = ScriptedModel([answer("Recovered with knowledge.")])
    install_model_providers(monkeypatch, {"default": model})
    resumed_counts = []
    real_shell_env = agent_cli_shell_env

    def shell_env(config, runtime_paths, agent_name, token, *, headless_base_url=None):
        # The resumed response issues its grant with the remaining continuation budget.
        lifetime = current_cli_lifetime()
        assert lifetime is not None
        resumed_counts.append(lifetime.continuation_count)
        return real_shell_env(config, runtime_paths, agent_name, token, headless_base_url=headless_base_url)

    monkeypatch.setattr(response_owner, "agent_cli_shell_env", shell_env)
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, identity)
    prompt = {
        "ordinary": "Keep this model and answer using knowledge",
        "unfolded": BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        "folded": BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        "restarted": "[SYSTEM NOTICE - INTERRUPTED TURN RESUMED] Continue from the compacted history.",
    }[prompt_state]
    clock = Mock()
    clock.now.side_effect = lambda tz: datetime(2026, 3, 20, 12, tzinfo=tz)
    monkeypatch.setattr("mindroom.system_prompt.datetime", clock)
    _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="saved-run",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={"agent_mode": "minimal"},
            messages=[
                compaction_summary_message("Job was already collected.", run_local=True)
                if prompt_state == "folded"
                else Message(
                    role="user",
                    content=prompt,
                    meta=MessageMeta(runtime_event="wake" if prompt_state == "unfolded" else None),
                ),
                *(
                    [Message(role="user", content="Saved turn context without a date.", is_turn_context=True)]
                    if prompt_state == "ordinary"
                    else []
                ),
            ],
        ),
    )
    switch_arguments = {"action": "switch", "model_name": "default", "when": "after-toolcall"}
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="switch",
            tool_name="thread_model",
            tool_args=switch_arguments,
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        correlation_id=runtime.correlation_id,
        run_id="saved-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.thread_id,
        requester_id=runtime.requester_id,
        sources=ResponseSources((runtime.reply_to_event_id,), (runtime.reply_to_event_id,)),
        state="claimed",
        request_body=prompt,
        origin=_job_follow_up_origin(runtime)
        if prompt_state in {"folded", "unfolded"}
        else message_origin(sender_id=runtime.requester_id),
        continuation_count=continuation_count,
        calls=(
            ApprovalCall(
                "switch",
                "thread_model",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="thread_model",
                arguments_digest=approval_arguments_digest(switch_arguments),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "toolkit": "thread_model",
            "function": "thread_model",
            "call_id": "switch",
            "parent_bash_call_id": "interrupted-bash",
            "arguments": switch_arguments,
            "pending_calls": [requirement.tool_execution.to_dict()],
            "delegation_depth": 2,
        },
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, knowledge)
    run_ids: list[str] = []

    async def note_attempt(run_id: str, _model_name: str) -> None:
        run_ids.append(run_id)

    stream_agent_response = ai_stream_agent_response
    monkeypatch.setattr(
        approval_execution,
        "stream_agent_response",
        lambda *args, sinks, **kwargs: stream_agent_response(
            *args,
            sinks=replace(sinks, on_attempt_start=note_attempt),
            **kwargs,
        ),
    )
    instruction = EnrichmentItem(key="plugin", text="Answer in one sentence.", minimal_required=True)
    with approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id):
        result = await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(),
            tool_context=runtime,
            quiet=False,
            progress=None,
            system_enrichment_items=(instruction,),
        )
    if continuation_count == 4:
        assert "Model switching did not produce a final answer" in result.response_text
        assert model.requests == []
        assert run_ids == []
    else:
        assert "Recovered with knowledge." in result.response_text
        assert len(model.requests) == 1
        assert carries_approval_receipt(model.requests[0])
        contents = [message.get_content_string() for message in model.requests[0].messages]
        assert any(BACKGROUND_JOBS_FOLLOW_UP_PROMPT in text for text in contents) == (prompt_state == "unfolded")
        if prompt_state == "ordinary":
            saved_context = contents.index("Saved turn context without a date.")
            assert contents[saved_context + 1] == _SAVED_SESSION_DATE
        if prompt_state == "unfolded":
            assert any(m.meta.runtime_event == "wake" for m in model.requests[0].messages if not m.from_history)
        [notice] = [m for m in model.requests[0].messages if '<item key="model_switch"' in m.get_content_string()]
        assert notice.meta.runtime_event == "attempt"
        assert "MODEL SWITCH TOOL CALL COMPLETED" in notice.get_content_string()
        assert instruction.text in system_text(model.requests[0].messages)
        assert len(builds) == 2
        # The fresh minimal turn is built with the knowledge the recovery resolved.
        assert [source.description for source in builds[-1].surface.knowledge_sources] == ["Saved notes"]
        assert resumed_counts == [3]
        assert len(run_ids) == 1
        assert run_ids[0] != "saved-run"
    assert all(built.surface.mode == "minimal" for built in builds)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_a_recovered_call_s_follow_up_publishes_the_usage_its_turn_spent_before_the_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
) -> None:
    """The follow-up turn of a call recovered after a restart publishes the attempts its turn spent before the pause.

    The checkpointed run's record carries that usage, as the turn stored it on the run, such as a model switch the
    turn continued.
    """
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell", "thread_model"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    configured = runtime.config.models["default"]
    configured.pricing = ModelPricing(
        input=1,
        output=0,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=10, output=0)],
    )
    model = model_identity(configured)
    provisional = []

    async def snapshot_before_answer() -> None:
        span = current_span()
        assert span is not None
        provisional.append(span.ai_run_progress.payload())

    provider = ScriptedModel([[Await(snapshot_before_answer), *answer("Recovered.", usage(30, 3))]], identity=model)
    install_model_providers(monkeypatch, {"default": pipeline_provider(provider)})
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, runtime.execution_identity)
    spent = RunMetrics()
    spent.add(usage(100, 5), model_id=model.id, provider=model.provider)
    paused_usage = usage(120_000, 1)
    paused_metrics = RunMetrics()
    paused_metrics.add(paused_usage, model_id=model.id, provider=model.provider)
    _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="run-1",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.completed,
            model=model.id,
            model_provider=model.provider,
            metrics=spent,
        ),
        record_usage=True,
    )
    _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="saved-run",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.cancelled,
            model=model.id,
            model_provider=model.provider,
            metrics=paused_metrics,
            provider_calls=[
                ProviderCall(
                    provider_attempt_id="paused-call",
                    provider=model.provider,
                    model_id=model.id,
                    run_id="saved-run",
                    started_at=100,
                    duration_ms=1,
                    outcome="completed",
                    tokens=paused_usage.tokens,
                ),
            ],
            metadata=with_prior_usage({"agent_mode": "minimal"}, {"run-1": spent}),
            messages=[Message(role="user", content="Switch, then answer")],
        ),
    )
    switch_arguments = {"action": "switch", "model_name": "default", "when": "after-toolcall"}
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="switch",
            tool_name="thread_model",
            tool_args=switch_arguments,
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        correlation_id=runtime.correlation_id,
        run_id="saved-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.thread_id,
        requester_id=runtime.requester_id,
        sources=ResponseSources((runtime.reply_to_event_id,), (runtime.reply_to_event_id,)),
        state="claimed",
        request_body="Switch, then answer",
        calls=(
            ApprovalCall(
                "switch",
                "thread_model",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="thread_model",
                arguments_digest=approval_arguments_digest(switch_arguments),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "toolkit": "thread_model",
            "function": "thread_model",
            "call_id": "switch",
            "parent_bash_call_id": "interrupted-bash",
            "arguments": switch_arguments,
            "pending_calls": [requirement.tool_execution.to_dict()],
            "delegation_depth": 0,
        },
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, _knowledge([]))

    with approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id):
        async with reply_span(
            journal_store.principal("helper"),
            source_event_id=runtime.reply_to_event_id,
            room_id=runtime.room_id,
            thread_id=runtime.thread_id,
            entity_name="helper",
        ):
            result = await execution.continue_run(
                continuation,
                paused_answer=PausedAnswer(),
                tool_context=runtime,
                quiet=False,
                progress=None,
                system_enrichment_items=(),
                turn_recorder=TurnRecorder(telemetry=TurnTelemetry(runtime.config, "default", None)),
            )

    assert isinstance(result, CompletedApprovalRun)
    assert "Recovered." in result.response_text
    [live] = provisional
    assert live is not None
    assert live["cost"] == {"usd": "1.2001"}
    assert "cost_unknown" not in live
    published = result.metadata_content[AI_RUN_METADATA_KEY]
    assert (published["usage"]["input_tokens"], published["usage"]["output_tokens"]) == (120_130, 9)
    assert published["cost"] == {"usd": "1.20013"}
    assert "cost_unknown" not in published


@pytest.mark.asyncio
@pytest.mark.parametrize("named_build", [True, False], ids=["named", "unnamed"])
async def test_a_reusable_build_only_serves_its_own_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_build: bool,
) -> None:
    """The first attempt uses the supplied build, but a later model switch builds and invokes the new provider."""
    runtime = _helper_runtime(tmp_path, tools=["thread_model"])
    config, paths = runtime.config, runtime.runtime_paths
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    switch = tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")
    default = ScriptedModel([calls(switch), answer("Wrong provider after switching.")])
    alternate = ScriptedModel([answer("Switched provider.")])
    install_model_providers(monkeypatch, {"default": default, "alternate": alternate})
    build = agents.create_agent(
        "helper",
        config,
        paths,
        runtime.execution_identity,
        model=turn_model(config, paths, "helper"),
        plugins=config_plugins(config, paths),
        knowledge=None,
    )
    if not named_build:
        build = replace(build, model_name=None)
    built_models: list[str] = []

    def create_agent(*args, **kwargs):
        built_models.append(kwargs["model"].model_name)
        return agents.create_agent(*args, **kwargs)

    monkeypatch.setattr(ai, "create_agent", create_agent)
    turn = replace(
        _turn_context(),
        execution_identity=runtime.execution_identity,
        active_model_name="default",
        prompt="Switch models, then answer.",
        reusable_build=build,
        show_tool_calls=False,
    )
    with tool_runtime_context(runtime):
        result = await ai.ai_response(turn, paths, config)

    assert result.text == "Switched provider."
    assert built_models == ["alternate"]
    assert len(default.requests) == len(alternate.requests) == 1


def _actions(
    name: str,
    entrypoint,
    *,
    requires_confirmation: bool = False,
    stop_after_tool_call: bool = False,
) -> AdaptedToolkit:
    adapted = replace(
        adapt_callable(entrypoint),
        name=name,
        gate=ToolGate.CONFIRM if requires_confirmation else None,
        stop_after_call=stop_after_tool_call,
    )
    return AdaptedToolkit(name="actions", functions=(adapted,), instructions=None)


# A decision the requester took on a call, as (approved, the reason given, the note the call is denied with).
APPROVED = (True, None, None)
DENIED = (False, "Denied", "Denied")
DENIED_WITHOUT_A_REASON = (False, None, "Not approved by requester")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("approved", "reason", "denial", "no_tools"),
    [
        (*APPROVED, False),
        (*DENIED, False),
        (*DENIED_WITHOUT_A_REASON, False),
        pytest.param(True, None, NO_TOOLS_DENIAL_MESSAGE, True, id="approved-but-no-tools"),
    ],
)
@pytest.mark.parametrize("control", [None, "after-toolcall", "next-turn", "invalid"])
async def test_restart_resolves_hidden_call_and_never_replays_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved: bool,
    reason: str | None,
    denial: str | None,
    control: str | None,
    *,
    no_tools: bool,
) -> None:
    """Real prepared execution keeps arguments, while normal response gets an honest notice."""
    effects = []
    control_result = json.dumps(
        {
            "tool": "thread_model",
            "action": "switch",
            "status": "error" if control == "invalid" else "ok",
            "model": "new-model",
            "when": control,
        },
    )

    def action(value: str) -> str:
        call = current_tool_call()
        assert call is not None
        assert call.context.metadata == {"source": "original"}
        effects.append(value)
        return control_result if control else "action result: " + "x" * 600

    name = "thread_model" if control else "action"
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    catalog = AsyncMock(side_effect=AssertionError("Must not prepare CLI tools during a no-tools recovery"))
    if no_tools:
        runtime = replace(runtime, turn_restrictions=TurnRestrictions(no_tools=True))
        monkeypatch.setattr(cli_approval_recovery, "prepare_minimal_catalog", catalog)
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _with_toolkit(
        _minimal_build(runtime),
        _actions(name, action, requires_confirmation=True, stop_after_tool_call=bool(control)),
    )
    has_folded_wake = Mock(return_value=True)
    monkeypatch.setattr("mindroom.history.run_checkpoint.has_folded_wake", has_folded_wake)
    store = create_agent_state_storage("helper", tmp_path)
    prepared_prompt = "Current message:\nHello, with attachment notes."
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={"source": "original"},
            messages=[
                Message(role="user", content=prepared_prompt),
                Message(
                    role="assistant",
                    tool_calls=[
                        {
                            "id": "bash-parent",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"never replay"}'},
                        },
                        {
                            "id": "bash-sibling",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"also interrupted"}'},
                        },
                    ],
                    provider_data={"signature": "kept"},
                ),
            ],
        ),
    )
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="hidden",
            tool_name=name,
            tool_args={"value": "exact\nargument"},
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        request_body="Hello",
        state="claimed",
        calls=(
            ApprovalCall(
                "hidden",
                name,
                "helper",
                100,
                decision=ApprovalDecision.APPROVED if approved else ApprovalDecision.DENIED,
                reason=reason,
                toolkit_name="actions",
                arguments_digest=approval_arguments_digest({"value": "exact\nargument"}),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "delegation_depth": 0,
            "toolkit": "actions",
            "function": name,
            "arguments": {"value": "exact\nargument"},
            "call_id": "hidden",
            "parent_bash_call_id": "bash-parent",
            "pending_calls": [requirement.tool_execution.to_dict()],
        },
    )

    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(
        requirement.tool_execution.call,
        origin=ToolCallOrigin("bash-parent", "actions"),
    )
    published = []

    async def publish(chunk) -> None:
        published.append(chunk)

    async def authorize(binding) -> None:
        assert binding.key.function == name

    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            authorize=authorize,
            progress=publish,
        )
    assert isinstance(follow_up, cli_approval_recovery.ApprovalTurn)
    assert follow_up.ctx.prompt_meta.runtime_event is None
    # The turn after the recovered call answers the event its tools answer, which a routed turn's source is not.
    assert follow_up.ctx.reply_to_event_id == runtime.reply_to_event_id != continuation.source_event_ids[0]
    executed = approved and not no_tools
    if no_tools:
        catalog.assert_not_called()
    if control == "after-toolcall" and executed:
        assert follow_up.ctx.reusable_build is None
        assert follow_up.ctx.active_model_name == "new-model"
        assert "SYSTEM NOTICE" in (follow_up.resume.notice or "")
        assert follow_up.ctx.prompt == prepared_prompt
    else:
        # Any other call's result reaches the follow-up turn on its build through the recovery notice below.
        assert follow_up.ctx.reusable_build is build
        assert follow_up.ctx.prompt == prepared_prompt
    has_folded_wake.assert_not_called()
    trace = follow_up.presentation.tool_trace
    assert len(trace) == 1
    assert trace[0].type == "tool_call_completed"
    assert trace[0].tool_call_id == "hidden"
    assert trace[0].parent_bash_call_id == "bash-parent"
    assert trace[0].toolkit_name == "actions"
    # The turn's completed tools keep where the recovered call ran as well.
    [completed] = follow_up.presentation.tool_tracker.completed_tools
    assert (completed.tool_call_id, completed.parent_bash_call_id, completed.toolkit_name) == (
        "hidden",
        "bash-parent",
        "actions",
    )
    assert "⏳" not in follow_up.presentation.final_text()
    if not executed:
        assert trace[0].result_preview == denial
    else:
        # The hidden call's own start and completion reach the continued reply live.
        assert published[-1].tool_trace[0].type == "tool_call_completed"
    assert effects == (["exact\nargument"] if executed else [])
    notice = follow_up.ctx.runtime_context_messages[0].get_content_string()
    assert "interrupted" in notice
    assert ((control_result if control else "action result") if executed else denial) in notice
    saved = store.get_run("run")
    assert saved is not None
    assert is_draft_run(saved) is no_tools
    assert is_draft_run(replace(persisted, metadata=follow_up.ctx.matrix_run_metadata)) is no_tools
    assert persisted.metadata == {"source": "original"}
    assert saved.metadata["mindroom_replay_state"] == "interrupted"
    assert all(not message.tool_calls for message in saved.messages)
    assert saved.messages[0].role == "user"
    assert saved.messages[0].content == prepared_prompt
    replayed = saved.messages[-1].get_content_string()
    assert "turn stopped before completion" in replayed
    # Later turns see the recovered call whole, as the tool got and returned it.
    outcome, result_kind = ("finished", "output") if executed else ("failed", "error")
    recovered = (control_result if control else "action result: " + "x" * 600) if executed else denial
    arguments = json.dumps({"value": "exact\nargument"})
    assert (
        f"- The `{name}` tool {outcome} with input {arguments} and {result_kind} {json.dumps(recovered)}." in replayed
    )


@pytest.mark.asyncio
async def test_a_later_save_of_the_recovered_session_keeps_the_state_the_recovered_call_wrote(tmp_path: Path) -> None:
    """The recovered call changes the session's own state, so a later run save of that session stores it too."""

    def action(value: str) -> str:
        call = current_call()
        assert call is not None
        context = get_tool_runtime_context()
        assert context is not None
        call.session_state["model"] = context.active_model_name
        call.session_state["recovered"] = value
        return "action result"

    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _with_toolkit(_minimal_build(runtime), _actions("action", action, requires_confirmation=True))
    store = create_agent_state_storage("helper", tmp_path)
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            messages=[
                Message(
                    role="assistant",
                    tool_calls=[
                        {
                            "id": "bash-parent",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"never replay"}'},
                        },
                    ],
                ),
            ],
        ),
    )
    requirement = RunRequirement(
        ToolExecution(tool_call_id="hidden", tool_name="action", tool_args={"value": "v"}, requires_confirmation=True),
    )
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        state="claimed",
        runtime_model_name=None,
        calls=(
            ApprovalCall(
                "hidden",
                "action",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="actions",
                arguments_digest=approval_arguments_digest({"value": "v"}),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "delegation_depth": 0,
            "toolkit": "actions",
            "function": "action",
            "arguments": {"value": "v"},
            "call_id": "hidden",
            "parent_bash_call_id": "bash-parent",
            "pending_calls": [requirement.tool_execution.to_dict()],
        },
    )

    async def authorize(binding) -> None:
        assert binding.key.function == "action"

    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text="", tool_trace=()),
            runtime_context=runtime,
            authorize=authorize,
            progress=None,
        )
    assert isinstance(follow_up, cli_approval_recovery.ApprovalTurn)

    await persist_to(store, session)(RunRecord(run_id="later", session_id="session", agent_id="helper"))

    assert (stored_session_state(store, "session"), follow_up.ctx.active_model_name) == (
        {"recovered": "v", "model": "default"},
        "default",
    )


def _outer_bash_approval(arguments: dict[str, object]) -> RunRequirement:
    """Return the waiting approval of the outer Bash's own shell command."""
    return RunRequirement(
        ToolExecution(
            tool_call_id="bash",
            tool_name="run_shell_command",
            tool_args=arguments,
            requires_confirmation=True,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("approved", "reason", "denial"), [APPROVED, DENIED, DENIED_WITHOUT_A_REASON])
async def test_restart_settles_outer_bash_approval_without_running_it(
    tmp_path: Path,
    approved: bool,
    reason: str | None,
    denial: str | None,
) -> None:
    """A shell approval rule on the outer Bash recovers as an honest notice, never a replay."""
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _minimal_build(runtime)
    store = create_agent_state_storage("helper", tmp_path)
    marker = tmp_path / "ran"
    arguments = {"command": f"touch {marker}"}
    requirement = _outer_bash_approval(arguments)
    persisted, session = _saved(
        store,
        "session",
        RunRecord(run_id="run", session_id="session", agent_id="helper", status=RunStatus.cancelled),
    )
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(requirement.tool_execution.call, origin=ToolCallOrigin("bash", "shell"))
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        state="claimed",
        calls=(
            ApprovalCall(
                "bash",
                "run_shell_command",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED if approved else ApprovalDecision.DENIED,
                reason=reason,
                toolkit_name="shell",
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call=CliApprovalCall(
            toolkit="shell",
            function="run_shell_command",
            arguments=arguments,
            call_id="bash",
            parent_bash_call_id="bash",
            requirements=(requirement,),
            delegation_depth=0,
        ).to_dict(),
    )
    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            authorize=AsyncMock(),
            progress=None,
        )
    assert isinstance(follow_up, cli_approval_recovery.ApprovalTurn)
    trace = follow_up.presentation.tool_trace
    assert [(entry.tool_call_id, entry.type) for entry in trace] == [("bash", "tool_call_completed")]
    assert not marker.exists()
    assert ("saved command was not resumed" if approved else denial) in follow_up.ctx.runtime_context_messages[
        0
    ].get_content_string()


@pytest.mark.asyncio
async def test_a_recovered_approval_keeps_the_thread_messages_its_paused_turn_read(tmp_path: Path) -> None:
    """The saved record keeps what others posted before the agent was addressed, which the paused run marked seen.

    It keeps them before the prompt, as the paused run sent them, and no other message the paused request held.
    """
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _minimal_build(runtime)
    store = create_agent_state_storage("helper", tmp_path)
    arguments = {"command": "touch never"}
    requirement = _outer_bash_approval(arguments)
    earlier = Message(
        role="user",
        content='<msg event_id="$alice" from="@alice:localhost"><![CDATA[The deploy key is in vault slot 7.]]></msg>',
    )
    bash_call = {"id": "bash", "type": "function", "function": {"name": "bash", "arguments": json.dumps(arguments)}}
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={
                "requester_id": runtime.requester_id,
                "matrix_event_id": "$source",
                "matrix_seen_event_ids": ["$source", "$alice"],
            },
            messages=[
                earlier,
                Message(
                    role="user",
                    content=f'<msg event_id="$source" from="{runtime.requester_id}"><![CDATA[Hello]]></msg>',
                ),
                Message(role="user", content="Jobs: none.", is_turn_context=True),
                Message(role="assistant", tool_calls=[bash_call]),
            ],
        ),
    )
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(requirement.tool_execution.call, origin=ToolCallOrigin("bash", "shell"))
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        state="claimed",
        request_body="Hello",
        calls=(
            ApprovalCall(
                "bash",
                "run_shell_command",
                "helper",
                100,
                decision=ApprovalDecision.DENIED,
                reason="Denied",
                toolkit_name="shell",
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call=CliApprovalCall(
            toolkit="shell",
            function="run_shell_command",
            arguments=arguments,
            call_id="bash",
            parent_bash_call_id="bash",
            requirements=(requirement,),
            delegation_depth=0,
        ).to_dict(),
    )

    with tool_runtime_context(runtime):
        await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            authorize=AsyncMock(),
            progress=None,
        )

    saved = store.get_run("run")
    assert saved is not None
    context, prompt, answer = [(message.id, message.get_content_string()) for message in saved.messages]
    assert context == (earlier.id, earlier.content)
    assert prompt[1] == f'<msg event_id="$source" from="{runtime.requester_id}"><![CDATA[Hello]]></msg>'
    assert "turn stopped before completion" in answer[1]


@pytest.mark.asyncio
async def test_a_recovered_approval_saves_no_tool_call_its_fold_already_summarized(tmp_path: Path) -> None:
    """The paused reply's trace still lists the folded shell call and its nested tool; the saved record does not."""
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _minimal_build(runtime)
    store = create_agent_state_storage("helper", tmp_path)
    folded = ToolExecution(
        tool_call_id="folded-bash",
        tool_name="run_shell_command",
        tool_args={"command": "echo folded"},
        result="folded shell output",
        is_error=False,
    )
    nested = ToolExecution(
        tool_call_id="nested-call",
        tool_name="read_file",
        tool_args={"path": "notes.md"},
        result="nested tool output",
        is_error=False,
    )
    # A fold took the earlier shell call's result out of the run's replay view, and its summary holds it.
    store_fold(store, "session", HistoryScope(kind="agent", scope_id="helper"), "run", tool_call_ids=["folded-bash"])
    arguments = {"command": "touch never"}
    requirement = _outer_bash_approval(arguments)
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            tools=[folded],
            messages=[compaction_summary_message("Job was already collected.", run_local=True)],
        ),
    )
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    for execution, parent in ((folded, None), (nested, "folded-bash")):
        origin = ToolCallOrigin(parent, "shell")
        presentation.start_tool(execution.call, origin=origin)
        presentation.complete_tool(execution.call, origin=origin)
    presentation.start_tool(requirement.tool_execution.call, origin=ToolCallOrigin("bash", "shell"))
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        request_body=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        origin=_job_follow_up_origin(runtime),
        state="claimed",
        calls=(
            ApprovalCall(
                "bash",
                "run_shell_command",
                "helper",
                100,
                decision=ApprovalDecision.DENIED,
                reason="Denied",
                toolkit_name="shell",
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call=CliApprovalCall(
            toolkit="shell",
            function="run_shell_command",
            arguments=arguments,
            call_id="bash",
            parent_bash_call_id="bash",
            requirements=(requirement,),
            delegation_depth=0,
        ).to_dict(),
    )

    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            authorize=AsyncMock(),
            progress=None,
        )

    stored = store.load_session("session")
    assert stored is not None
    saved = "\n".join(
        message.get_content_string() for run in stored.runs if run.run_id == "run" for message in run.messages
    )
    # The denied call is recorded, and no folded result returns beside the summary that holds it.
    assert "Denied" in saved
    assert "folded shell output" not in saved
    assert "nested tool output" not in saved
    assert BACKGROUND_JOBS_FOLLOW_UP_PROMPT not in saved
    assert isinstance(follow_up, cli_approval_recovery.ApprovalTurn)
    assert follow_up.ctx.prompt.startswith("[SYSTEM NOTICE - HISTORY COMPACTED]")
    assert BACKGROUND_JOBS_FOLLOW_UP_PROMPT not in follow_up.ctx.prompt


_SAVED_SESSION_CONTEXT = (
    "<mindroom_session_context>\nCurrent date: Friday, March 20, 2026 (UTC, UTC).\n</mindroom_session_context>"
)
_SAVED_SESSION_DATE = render_transient_context((_SAVED_SESSION_CONTEXT,))
_SAVED_SESSION_DATE_WITH_ENRICHMENT = render_transient_context((_SAVED_SESSION_CONTEXT, "Saved turn context."))
_NEXT_SESSION_DATE = _SAVED_SESSION_DATE.replace("Friday, March 20", "Saturday, March 21")


async def _checkpointed_batch(
    runtime: ToolRuntimeContext,
    store: ConversationStore,
    sibling_image: Image,
    *,
    goal: Literal["active", "completed"] | None = None,
    sibling_video: Video | None = None,
    prompt_videos: list[Video] | None = None,
    video_budget: VideoBudget | None = None,
) -> tuple[RunRecord, ConversationSession]:
    """Checkpoint the waiting Bash with a finished Bash sibling and optionally a native goal receipt."""
    owner = None
    if goal is not None:
        assert runtime.reply_to_event_id is not None
        owner = OwnerRun(OwnerRunOption.GOAL, runtime.reply_to_event_id)
    session = ConversationSession(session_id=runtime.session_id, kind="agent", owner_id="helper")
    record = RunRecord(
        run_id="saved-run",
        session_id=runtime.session_id,
        agent_id="helper",
        status=RunStatus.running,
        metadata=owner_run_metadata({"agent_mode": "minimal"}, owner),
        video_budget=video_budget or VideoBudget(),
    )
    catalog = PreparedAgentToolCatalog(
        run=RunContext(
            run_id="saved-run",
            user_id=runtime.requester_id,
            session=session,
        ),
        authority=runtime,
        store=store,
        middleware=(),
        max_tool_calls_per_turn=None,
    )
    checkpoint = BatchCheckpoint(catalog)
    batch = [("call_completed", "completed sibling"), ("old-bash", "never replay outer")]
    assistant = Message(
        role="assistant",
        tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": c})}}
            for call_id, c in batch
        ],
    )
    [bash] = minimal_bash_toolkit().functions
    planned = [
        PlannedCall(
            function=bash,
            execution=ToolExecution(tool_call_id=call_id, tool_name="bash", tool_args={"command": command}),
        )
        for call_id, command in batch
    ]
    completion = None
    if goal == "completed":
        [offer] = resolve_owner_run(owner).owner_tool_offers
        [function] = offer.project().functions
        completion = PlannedCall(function=function, execution=function.planned_execution("goal-receipt", {}))
        assert assistant.tool_calls is not None
        assistant.tool_calls.append(tool_call("complete_goal", "goal-receipt"))
        planned.append(completion)
    prompt = Message(
        role="user",
        content="recover actual request",
        images=[Image(url="https://example.test/request.png")],
        videos=prompt_videos,
    )
    date = Message(role="user", content=_SAVED_SESSION_DATE_WITH_ENRICHMENT, is_turn_context=True)
    state = checkpoint_loop_state([prompt, date, assistant], catalog.run, record)
    await checkpoint.capture(state, planned)
    checkpoint.complete(
        "call_completed",
        ToolOutcome(
            content="completed sibling result",
            images=(sibling_image,),
            videos=(sibling_video,) if sibling_video else (),
        ),
    )
    completed_receipt = None
    if completion is not None:
        [(_, result)] = [item async for item in dispatch_tool_calls([completion], run=catalog.run, middleware=())]
        assert isinstance(result, Message)
        assert (result.role, result.tool_call_error) == ("tool", False)
        completed_receipt = result
    await checkpoint.persist_approval("old-bash")
    persisted = store.get_run("saved-run")
    saved_session = store.load_session(runtime.session_id)
    assert isinstance(persisted, RunRecord)
    assert saved_session is not None
    expected = replace(owner, fulfilled=True) if owner and goal == "completed" else owner
    assert restore_owner_run(persisted) == expected
    if completed_receipt is not None:
        receipt = next(message for message in persisted.messages if message.tool_call_id == "goal-receipt")
        assert receipt.to_dict() == completed_receipt.to_dict()
    return persisted, saved_session


@pytest.mark.asyncio
async def test_bash_approval_checkpoint_keeps_finished_direct_sibling_and_its_result(tmp_path: Path) -> None:
    """A direct call's exact result is already recoverable while its Bash sibling waits."""
    runtime = _helper_runtime(tmp_path)
    store = create_agent_state_storage("helper", tmp_path)
    session = ConversationSession(session_id=runtime.session_id, kind="agent", owner_id="helper")
    catalog = PreparedAgentToolCatalog(
        run=RunContext(run_id="siblings", user_id=runtime.requester_id, session=session),
        authority=runtime,
        store=store,
        middleware=(),
        max_tool_calls_per_turn=None,
    )
    checkpoint = BatchCheckpoint(catalog)
    image = Image(id="image", content=b"sibling media", mime_type="image/png")

    def lookup() -> ToolValue:
        """Return one direct result with media."""
        return ToolValue(content="finished direct result", images=(image,))

    [bash] = minimal_bash_toolkit().functions
    direct = PlannedCall(
        function=adapt_callable(lookup),
        execution=ToolExecution(tool_call_id="direct", tool_name="lookup"),
    )
    waiting = PlannedCall(function=bash, execution=ToolExecution(tool_call_id="shell", tool_name="bash"))
    record = RunRecord(
        run_id="siblings",
        session_id=session.session_id,
        agent_id="helper",
        tools=[direct.execution, waiting.execution],
    )
    assistant = Message(role="assistant", tool_calls=[tool_call("lookup", "direct"), tool_call("bash", "shell")])
    await checkpoint.capture(checkpoint_loop_state([assistant], catalog.run, record), [direct, waiting])
    [(_, result)] = [item async for item in dispatch_tool_calls([direct], run=catalog.run, middleware=())]
    await checkpoint.persist_approval("shell")

    saved = store.get_run(record.run_id)
    assert isinstance(saved, RunRecord)
    assert [(tool.tool_call_id, tool.result, tool.is_error) for tool in saved.tools or ()] == [
        ("direct", "finished direct result", False),
        ("shell", None, None),
    ]
    assert isinstance(result, Message)
    assert saved.messages[-1].to_dict() == result.to_dict()
    assert saved.messages[-1].images == [image]


def _claimed_attachment_view(
    runtime: ToolRuntimeContext,
    persisted: RunRecord,
    attachment_id: str,
) -> ApprovalContinuation:
    """Approve the exact hidden attachment view inside the checkpointed Bash call."""
    arguments = {"action": "get", "attachment_id": attachment_id, "view": True}
    requirement = RunRequirement(
        ToolExecution(tool_call_id="hidden", tool_name="attachment", tool_args=arguments, requires_confirmation=True),
    )
    payload = CliApprovalCall(
        toolkit="attachments",
        function="attachment",
        arguments=arguments,
        call_id="hidden",
        parent_bash_call_id="old-bash",
        requirements=(requirement,),
        delegation_depth=0,
    )
    return approval_continuation(
        run_id=persisted.run_id,
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.resolved_thread_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        state="claimed",
        calls=(
            ApprovalCall(
                "hidden",
                "attachment",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="attachments",
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call=payload.to_dict(),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("parent_granted", "budget_limit", "overlap"),
    [
        (False, "calls", None),
        (True, "bytes", None),
        *(
            pytest.param(
                True,
                None,
                overlap,
                marks=pytest.mark.skipif(sys.platform != "linux", reason="The video decoder requires Linux"),
            )
            for overlap in ("completed", "approved", "mismatch")
        ),
    ],
)
async def test_cli_recovery_rechecks_saved_videos_and_keeps_the_checkpoint_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_granted: bool,
    budget_limit: Literal["calls", "bytes"] | None,
    overlap: Literal["completed", "approved", "mismatch"] | None,
) -> None:
    """Only vetted prompt and sibling videos reach the reporting attempt, with the reply's remaining budget."""
    parent = ("!parent:test", "$parent")
    payload_bytes = clip_bytes() if overlap else b"local video"
    clip = Video(id="att_parent", content=b"parent video", mime_type="video/mp4")
    sibling = replace(clip, id="att_sibling", content=payload_bytes if overlap else clip.content)
    local = replace(clip, id="att_local", content=payload_bytes)
    overlap_id = local.id if overlap == "approved" else sibling.id if overlap else None
    inline = Video(content=payload_bytes if overlap else b"inline video")
    prompt_videos = [clip, inline]
    storage = tmp_path / "attachments"
    runtime = replace(
        _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell", "attachments"]),
        storage_path=storage,
        attachment_ids=(local.id, *((clip.id, sibling.id) if parent_granted else ())),
        fork_parent_scopes=frozenset({parent}),
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    for video, (room, thread) in (
        (clip, parent),
        (sibling, parent),
        (local, (runtime.room_id, runtime.resolved_thread_id)),
    ):
        assert isinstance(video.content, bytes)
        record = register_bytes_attachment(
            storage,
            video.content,
            kind="video",
            attachment_id=video.id,
            filename=f"{video.id}.mp4",
            mime_type=video.mime_type,
            room_id=room,
            thread_id=thread,
            sender=runtime.requester_id,
        )
        assert record is not None
        if video.id == overlap_id:
            prompt_videos.insert(0, replace(video, filepath=str(record.local_path), content=None))
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, runtime.execution_identity)
    budget = VideoBudget(
        calls={"calls": 8, "bytes": 1}.get(budget_limit or "", 0),
        result_bytes=MAX_VIDEO_RESULT_BYTES if budget_limit == "bytes" else 0,
    )
    if overlap == "mismatch":
        sibling = replace(sibling, content=b"different sibling bytes")
    persisted, session = await _checkpointed_batch(
        runtime,
        store,
        Image(url="https://example.test/completed-sibling.png"),
        sibling_video=sibling,
        prompt_videos=prompt_videos,
        video_budget=budget,
    )
    assert persisted.video_budget == budget
    source = "$video-reply-source"
    assert store.patch_run_metadata(
        session.session_id,
        persisted.run_id,
        {MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [source]},
    )
    continuation = _claimed_attachment_view(runtime, persisted, local.id)
    sent: list[dict[str, Any]] = []
    decoder = AsyncMock(wraps=read_video) if overlap else AsyncMock(return_value={"duration_seconds": 1.0})
    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", decoder)

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        index = len(sent)
        if index == 1:
            # The approved Bash has been replaced, but its reporting attempt has no checkpoint yet.
            recovered = recover_interrupted_turn(
                store,
                session.session_id,
                HistoryScope("agent", "helper"),
                {source},
                natively=True,
            )
            assert recovered.video_budget == budget
            refs = offered_video_ids(body)
            assert len(refs) == (4 if parent_granted else 2) - int(overlap == "mismatch")
            assert "https://example.test/completed-sibling.png" in json.dumps(body)
            # A verified pair leaves the original prompt slot readable; an ambiguous pair is not offered.
            ref = refs[0] if overlap in {"completed", "approved"} else refs[-1]
            output = [video_metadata_call(ref, "vmc_1", "call_meta_1")]
        elif index == 4:
            output = [video_metadata_call(offered_video_ids(body)[-1], f"vmc_{index}", f"call_meta_{index}")]
        elif index == 2:
            output = []  # The resumed reply must retry its empty answer without resetting the budget.
        else:
            output = [
                {
                    "type": "message",
                    "id": f"msg_{index}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Done", "annotations": []}],
                },
            ]
        return streamed_reply({"object": "response", "status": "completed", "id": f"resp_{index}", "output": output})

    model = video_adapter(tmp_path, respond, "video-recovery", store=False)
    install_model_providers(monkeypatch, {"default": model})
    execution = _approval_execution(tmp_path, runtime, monkeypatch, None)
    with approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id):
        result = await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(),
            tool_context=runtime,
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )
    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("Done")
    assert len(sent) == 3
    [receipt] = [item for item in sent[1]["input"] if item.get("type") == "video_metadata_call_output"]
    if overlap:
        assert receipt["output"] == {
            "duration_seconds": 2,
            "width": 64,
            "height": 32,
            "source_fps": 4,
            "has_audio": False,
        }
        decoder.assert_awaited_once_with(payload_bytes, None, limit=MAX_VIDEO_RESULT_BYTES)
        decoder.reset_mock()
    else:
        assert "exhausted" in receipt["output"]
        decoder.assert_not_awaited()
    saved = store.get_run(persisted.run_id)
    assert saved is not None
    assert saved.video_budget == budget
    completed = store.list_runs(runtime.session_id)[-1]
    if overlap:
        assert completed.video_budget.calls == 1
        assert completed.video_budget.result_bytes > 0
    else:
        expected = replace(budget, overflowed=True) if budget_limit == "calls" else replace(budget, calls=2)
        assert completed.video_budget == expected
    link_response_event(store, session.session_id, completed.run_id, "$response")
    scope = HistoryScope("agent", "helper")
    assert recover_interrupted_turn(store, session.session_id, scope, {source}, natively=True).video_budget is None

    with tool_runtime_context(runtime):
        result = await ai.ai_response(
            replace(
                _turn_context(),
                run_id="next-reply",
                prompt="Inspect another clip",
                media=MediaInputs(videos=[inline]),
            ),
            runtime.runtime_paths,
            runtime.config,
        )
    assert result.text == "Done"
    decoder.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("ending", ["provider_400", "stop"])
async def test_redacting_an_interrupted_cli_approval_reply_removes_its_earlier_partial_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
    ending: Literal["provider_400", "stop"],
) -> None:
    """A reporting attempt cut short before text still names the earlier run of its Matrix reply."""
    runtime = replace(
        _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell", "attachments"]),
        storage_path=tmp_path / "attachments",
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, runtime.execution_identity)
    persisted, session = await _checkpointed_batch(runtime, store, Image(content=b"sibling image"))
    continuation = _claimed_attachment_view(runtime, persisted, "att_missing")
    response_id = "$response"
    partial_text = "Text sent before the approval"
    provider_started = asyncio.Event()

    def reject(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "Bad request", "type": "invalid_request_error"}})

    async def wait_for_stop() -> None:
        provider_started.set()
        await asyncio.Event().wait()

    model = (
        video_adapter(tmp_path, reject, "recovery-400", store=False)
        if ending == "provider_400"
        else ScriptedModel(turns=[[Await(wait_for_stop)]])
    )
    install_model_providers(monkeypatch, {"default": model})
    execution = _approval_execution(tmp_path, runtime, monkeypatch, None)

    async def resume() -> CompletedApprovalRun | PausedAttempt:
        return await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(text=partial_text),
            tool_context=runtime,
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )

    assert runtime.reply_to_event_id is not None
    with approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id):
        async with reply_span(
            journal_store.principal("helper"),
            source_event_id=runtime.reply_to_event_id,
            room_id=runtime.room_id,
            thread_id=runtime.thread_id,
            entity_name="helper",
            placeholder_event_id=response_id,
        ) as span:
            if ending == "provider_400":
                with pytest.raises(InvalidRequest) as failure:
                    await resume()
                assert failure.value.status_code == 400
            else:
                async with asyncio.TaskGroup() as tasks:
                    task = tasks.create_task(resume())
                    span.register(task)
                    async with asyncio.timeout(5):
                        await provider_started.wait()
                    span.runtime.spans.stop(span.span_id)
                    assert span.runtime.spans.cancel(span.span_id, cancel_source="user_stop")
                assert task.cancelled()

    before, reporting = store.list_runs(session.session_id)
    assert before.run_id == persisted.run_id
    assert (before.metadata or {}).get(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY) is None
    assert (reporting.metadata or {}).get(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY) == response_id
    assert any(partial_text in message.get_content_string() for message in before.messages)

    async def redacted(event_ids: tuple[str, ...]) -> dict[str, str | None]:
        return {response_id: None} if response_id in event_ids else {}

    reloaded = store.load_session(session.session_id)
    assert reloaded is not None
    assert await remove_history_of_redacted_events(store, reloaded, redacted) == [response_id]
    assert store.get_run(persisted.run_id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("shell", "missing_shell_function", "nested", "preset", "goal"),
    [(shell, missing, None, False, None) for shell in (False, True) for missing in (None, "run_shell_command")]
    + [(True, None, nested, False, None) for nested in ("media", "approval", "suspend", "reload", "saved_stop")]
    + [(True, None, None, True, None)]
    + [(False, None, None, False, goal) for goal in ("active", "completed")],
)
async def test_minimal_recovery_keeps_mode_media_and_uses_fresh_shell_grant(  # noqa: C901 - checkpoint through real resumed provider
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shell: bool,
    missing_shell_function: str | None,
    nested: str | None,
    preset: bool,
    goal: Literal["active", "completed"] | None,
) -> None:
    """An approved saved call keeps its exact owner, and its old Bash stays interrupted.

    The follow-up turn reads the approval receipt the runner binds after its input and keeps it for its later
    requests. A shell that ``openclaw_compat`` brings in is approved under the preset and still runs as the agent's
    shell.
    """
    clock = Mock()
    clock.now.side_effect = lambda tz: datetime(2026, 3, 20, 12, tzinfo=tz)
    monkeypatch.setattr("mindroom.system_prompt.datetime", clock)
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["openclaw_compat"] if preset else ["shell"])
    runtime = replace(runtime, storage_path=tmp_path / "attachments")
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    effects = []
    shell_tokens = []
    reloaded: list[Config] = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        assert args in {"exact approved shell", "later model shell"}
        effects.append(args)
        token = current_agent_cli_shell_env().token
        if token not in shell_tokens:
            shell_tokens.append(token)
        if nested == "reload":
            # The config reloads while the recovered command runs, before its CLI call.
            updated = runtime.config.model_copy(deep=True)
            updated.defaults.file_access = "unrestricted"
            reloaded.append(updated)
        if nested:
            owner = shell_cli_owner(registry)
            queued = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="media",
                    function="media",
                    arguments={"value": "nested media"},
                ),
            )
            async with asyncio.timeout(5):
                receipt = await settled_receipt(owner, queued["call_id"])
            if nested not in {"suspend", "reload"}:
                assert receipt["status"] == "completed"
        return "fresh shell result"

    def assert_fresh_grant_revoked() -> None:
        # The recovery's Bash ran with its own grant, which ended with the recovery.
        assert len(shell_tokens) == 1
        with pytest.raises(CliAuthenticationError):
            registry.resolve("Bearer " + shell_tokens[0], now_ns=time.time_ns())

    install_scripted_shell(monkeypatch, run_shell_command)
    sibling_image = Image(url="https://example.test/completed-sibling.png")
    image = Image(content=b"saved-image", mime_type="image/png")
    audio = Audio(content=b"saved-audio", mime_type="audio/wav")

    def media(value: str) -> ToolValue:
        effects.append(value)
        return ToolValue(
            content="media result",
            images=(Image(content=image.content, mime_type=image.mime_type),),
            audios=(Audio(content=audio.content, mime_type=audio.mime_type),),
        )

    media_toolkit = adapt_toolkit(Toolkit(name="media", tools=[media]))
    if nested in {"approval", "suspend"}:
        media_toolkit = replace(
            media_toolkit,
            functions=tuple(replace(fn, gate=ToolGate.CONFIRM) for fn in media_toolkit.functions),
        )
    name = "run_shell_command" if shell else "media"
    namespace = "shell" if shell else "media"
    approval_toolkit = "openclaw_compat" if preset else namespace
    arguments = {"args": "exact approved shell"} if shell else {"value": "exact approved media"}
    tool = ToolExecution(tool_call_id="hidden", tool_name=name, tool_args=arguments, requires_confirmation=True)
    requirement = RunRequirement(tool)
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(tool.call, origin=ToolCallOrigin("old-bash", namespace))
    store = create_session_storage(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
    )
    persisted, session = await _checkpointed_batch(runtime, store, sibling_image, goal=goal)
    owner = restore_owner_run(persisted)
    # Only a top-level reply owns a goal; the other cases keep testing delegated CLI recovery.
    delegation_depth = 0 if owner is not None else 2
    if nested == "saved_stop":
        # A reload refused a sibling call of the paused command before the restart, which the saved run records.
        persisted.metadata = {**(persisted.metadata or {}), CONFIG_RELOAD_CALL: RELOAD_STOPPED}
    continuation = approval_continuation(
        approval_id="approved",
        run_id="saved-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.resolved_thread_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        correlation_id=runtime.correlation_id,
        sources=ResponseSources((runtime.reply_to_event_id,), (runtime.reply_to_event_id,)),
        state="claimed",
        show_tool_calls=True,
        request_body="recover actual request",
        runtime_model_name="default",
        calls=(
            ApprovalCall(
                "hidden",
                name,
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name=approval_toolkit,
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "toolkit": approval_toolkit,
            "function": name,
            "arguments": arguments,
            "call_id": "hidden",
            "parent_bash_call_id": "old-bash",
            "pending_calls": [requirement.tool_execution.to_dict()],
            "delegation_depth": delegation_depth,
        },
    )
    approvals = []
    pauses = []
    responses = []

    async def approve(paused):
        # The batch of the Bash call waiting for approval is saved before the wait.
        stored = store.load_session(runtime.session_id)
        assert stored is not None
        assert any(
            item.get("id") == paused.cli_call["parent_bash_call_id"]
            for message in stored.runs[-1].messages
            for item in message.tool_calls or ()
        )
        approvals.append(paused.cli_call["call_id"])
        if nested == "suspend":
            pauses.append(paused)
            error = ResponsePausedForApproval(paused)
            emit_cli_suspension(error)
            raise error
        return tuple(
            apply_exact_approval_decisions(
                list(paused.requirements),
                (
                    ApprovalCall(
                        paused.cli_call["call_id"],
                        paused.cli_call["function"],
                        "helper",
                        100,
                        decision=ApprovalDecision.APPROVED,
                    ),
                ),
            ),
        )

    runtime = replace(
        runtime,
        cli_approval_handler=approve,
        config_provider=lambda: reloaded[-1] if reloaded else runtime.config,
    )
    if missing_shell_function:
        runtime.config.agents["helper"].tools = [{"shell": {"exclude_tools": [missing_shell_function]}}]
    steps: list[Step] = []
    if nested == "approval":
        steps.append([("bash", {"command": "later model shell"})])
    if goal == "active":
        steps.extend(["Checked the result.", [("complete_goal", {})]])
    provider = ScriptedProvider(steps=[*steps, "finished"])
    provider.install(monkeypatch)
    owner_effects = await resume_owner_run(persisted)
    build = _with_toolkit(_minimal_build(runtime, owner_tool_offers=owner_effects.owner_tool_offers), media_toolkit)

    def check_follow_up(follow_up: cli_approval_recovery.ApprovalTurn) -> None:
        assert follow_up.ctx.agent_mode == "minimal"
        assert follow_up.ctx.owner_run == owner
        assert follow_up.ctx.delegation_depth == delegation_depth
        trace = follow_up.presentation.tool_trace
        assert len(trace) == (2 if nested else 1)
        assert trace[0].type == "tool_call_completed"
        assert trace[0].parent_bash_call_id == "old-bash"
        if nested:
            assert trace[1].tool_name == "media"
            assert trace[1].type == "tool_call_completed"
            assert trace[1].toolkit_name == "media"
            assert trace[1].parent_bash_call_id == "old-bash"
        if shell:
            assert_fresh_grant_revoked()
        if not shell or nested:
            assert follow_up.ctx.media.images[-1].content == image.content
            assert follow_up.ctx.media.audio[0].content == b"saved-audio"
            assert runtime.runtime_attachment_ids

    async def authorize(binding, **_kwargs):
        assert binding.catalog.runtime_context.requester_id == runtime.requester_id

    if nested:
        monkeypatch.setattr(response_owner, "authorize_prepared_tool_call", authorize)
    published = []

    async def publish(chunk) -> None:
        published.append(chunk)

    async def recover():
        recovered = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.response_text, tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            authorize=authorize,
            progress=publish,
        )
        if not isinstance(recovered, cli_approval_recovery.ApprovalTurn):
            return recovered
        responses.append(recovered.ctx)
        check_follow_up(recovered)
        run_id = str(uuid4())
        add_approval_receipt_reader(run_id)
        return await approval_execution._stream_continuation_turn(
            replace(
                recovered.ctx,
                run_id=run_id,
                execution_identity=runtime.execution_identity,
                show_tool_calls=recovered.presentation.show_tool_calls,
            ),
            recovered.presentation,
            resume=recovered.resume,
            config=runtime.config,
            runtime_paths=runtime.runtime_paths,
            progress=publish,
            subagent_cost=SubagentCost(),
        )

    def stored_runs() -> list[dict]:
        stored = store.load_session(runtime.session_id)
        assert stored is not None
        return [run.to_dict() for run in stored.runs]

    with (
        tool_runtime_context(runtime),
        approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id),
    ):
        if missing_shell_function:
            saved_before = stored_runs()
            # A saved shell call loses its own toolkit first; any other call loses minimal mode's shell.
            with pytest.raises(RuntimeError, match=r"no longer has its original toolkit|`run_shell_command` shell"):
                await recover()
            assert shell_tokens == []
            assert provider.requests == []
            assert effects == []
            assert stored_runs() == saved_before
            assert continuation.state == "claimed"
            return
        result = await recover()
    if nested == "suspend":
        assert len(pauses) == 1
        assert result == pauses[0]
        # The recovered run keeps the model its approval was saved with, which a second approval saves again.
        assert result.runtime_model_name == "default"
        assert result.cli_call["parent_bash_call_id"] == "old-bash"
        assert result.cli_call["toolkit"] == "media"
        assert result.cli_call["arguments"] == {"value": "nested media"}
        assert result.cli_call["call_id"] == approvals[0]
        assert responses == []
        assert effects == ["exact approved shell"]
        assert_fresh_grant_revoked()
        saved = store.get_run("saved-run")
        assert saved is not None
        assert any(item.get("id") == "old-bash" for message in saved.messages for item in message.tool_calls or ())
        return
    if nested in {"reload", "saved_stop"}:
        # A call the reload refused, now or before the restart, ends the recovered turn with the reason: the model is
        # not asked again.
        assert RELOAD_STOPPED in result.response_text
        expected_trace = ["run_shell_command", *(["media"] if nested == "saved_stop" else [])]
        assert [entry.tool_name for entry in result.tool_trace] == expected_trace
        assert provider.requests == []
        assert responses == []
        assert effects == ["exact approved shell", *(["nested media"] if nested == "saved_stop" else [])]
        return
    assert "finished" in result.response_text
    # Like a standard recovery, the hidden call and the fresh model text stream into the continued reply.
    assert published[0].tool_trace
    assert any("finished" in chunk.content for chunk in published)
    assert len(provider.requests) == (3 if goal == "active" else 2 if nested == "approval" else 1)
    # The follow-up run reads the receipt after its input and keeps it, unchanged, in its later request.
    first = provider.requests[0]
    contents = [message.get_content_string() for message in first.messages]
    assert [text for text in contents if "Current date:" in text] == [_SAVED_SESSION_DATE_WITH_ENRICHMENT]
    assert (first.messages[-1].role, first.messages[-1].content) == ("user", RECEIPT_TEXT)
    assert all(request.messages[: len(first.messages)] == first.messages for request in provider.requests[1:])
    assert [len(receipts(request)) for request in provider.requests] == [1] * len(provider.requests)
    assert offered_tools(first) == ["bash", *(["complete_goal"] if goal == "active" else [])]
    assert goal_context(first.messages).count(GOAL_INSTRUCTIONS) == int(goal == "active")
    [recovery_note] = [m for m in first.messages if '<item key="cli_approval_recovery"' in m.get_content_string()]
    assert recovery_note.meta.runtime_event == "attempt"
    if goal == "active":
        notice = provider.requests[1].messages[-1]
        assert is_continuation_notice(notice)
        assert GOAL_CONTINUATION_NOTICE_TEXT in notice.get_content_string()
        assert "Checked the result." in result.response_text
    if goal == "completed":
        receipt = next(message for message in persisted.messages if message.tool_call_id == "goal-receipt")
        assert receipt.get_content_string() in "\n".join(message.get_content_string() for message in first.messages)
    assert sibling_image.url in str(first.messages)
    assert [image.url for message in first.messages for image in message.images or ()].count(
        "https://example.test/request.png",
    ) == 1
    assert "completed sibling result" in str(first.messages)
    assert "interrupted" in str(first.messages)
    assert effects == (
        ["exact approved shell", "nested media", "later model shell", "nested media"]
        if nested == "approval"
        else ["exact approved shell", "nested media"]
        if nested
        else ["exact approved shell" if shell else "exact approved media"]
    )
    assert len(approvals) == (2 if nested == "approval" else 0)
    saved = store.get_run("saved-run")
    assert saved is not None
    assert restore_owner_run(saved) == owner
    if owner is not None:
        [follow_up_run] = [run for run in store.list_runs(runtime.session_id) if run.run_id != saved.run_id]
        assert restore_owner_run(follow_up_run) == replace(owner, fulfilled=True)
    assert saved.metadata["mindroom_replay_state"] == "interrupted"
    assert all(not message.tool_calls for message in saved.messages)
    assert "turn stopped before completion" in saved.messages[-1].get_content_string()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("available", [True, False])
@pytest.mark.parametrize("permitted", [True, False])
async def test_generated_cli_approval_rebuilds_and_authorizes_exact_function(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    available: bool,
    permitted: bool,
) -> None:
    """Generated approvals bypass toolkit restoration only, never rebuilt binding authorization."""
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell"])
    runtime = replace(
        runtime,
        tool_function_filter=lambda function: permitted or function.name != "search_knowledge_base",
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    identity = runtime.execution_identity
    searches: list[str] = []
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, identity)
    _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="generated-run",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={"agent_mode": "minimal"},
            messages=[Message(role="user", content="Search my notes")],
        ),
    )
    arguments = {"query": "exact saved note"}
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="search-id",
            tool_name="search_knowledge_base",
            tool_args=arguments,
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        approval_id="generated-approval",
        run_id="generated-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.thread_id,
        requester_id=runtime.requester_id,
        state="claimed",
        calls=(
            ApprovalCall(
                "search-id",
                "search_knowledge_base",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="agent",
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "delegation_depth": 0,
            "toolkit": "agent",
            "function": "search_knowledge_base",
            "call_id": "search-id",
            "parent_bash_call_id": "interrupted-bash",
            "arguments": arguments,
            "pending_calls": [requirement.tool_execution.to_dict()],
        },
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, _knowledge(searches) if available else None)
    provider = ScriptedProvider(steps=["Recovered generated call"])
    provider.install(monkeypatch)

    async def recover():
        return await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(),
            tool_context=runtime,
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )

    if available and permitted:
        result = await recover()
        assert result.response_text.endswith("Recovered generated call")
        assert searches == ["exact saved note"]
        assert len(provider.requests) == 1
    else:
        with pytest.raises((ValueError, PermissionError)):
            await recover()
        assert searches == []
        assert provider.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("deferred", "saved_trace"),
    [(True, True), (False, True), (False, False)],
    ids=["deferred", "eager", "eager-without-saved-trace"],
)
async def test_an_approved_call_of_an_implied_toolkit_runs_after_its_bash_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deferred: bool,
    saved_trace: bool,
) -> None:
    """A toolkit an authored tool brings in is called under its own name and approved under that tool.

    The model calls ``attachments``, which ``matrix_message`` brings in, and the approval arrives after its Bash
    stopped waiting, so the call runs in the rebuilt agent, which attaches ``matrix_message`` and offers the call as
    ``attachments`` again. The saved approval names ``matrix_message`` as approvals saved before toolkits answered
    to their own tool name did, so those resume the same way. The resumed call keeps that name in the reply's tool
    trace, also when the reply's records lost the paused trace.
    """
    registry = TurnToolRegistry()
    runtime = _helper_runtime(
        tmp_path,
        cli_registry=registry,
        tools=["shell", {"matrix_message": {"defer": deferred}}],
    )
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="attachment", action="require_approval")],
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    identity = runtime.execution_identity

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(registry)
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="attachments",
                function="attachment",
                arguments={"action": "list"},
            ),
        )
        await settled_receipt(owner, queued["call_id"])
        return "Bash stopped waiting"

    install_scripted_shell(monkeypatch, run_shell_command)

    async def stop_waiting(paused):
        error = ResponsePausedForApproval(paused)
        emit_cli_suspension(error)
        raise error

    runtime = replace(runtime, cli_approval_handler=stop_waiting)
    ScriptedProvider(steps=[[("bash", {"command": "list my attachments"})]]).install(monkeypatch)
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode="minimal",
                run_id=None,
                prompt="list my attachments",
                execution_identity=identity,
                supports_native_tool_approval=True,
            ),
            runtime.runtime_paths,
            runtime.config,
        )
    paused = raised.value.paused
    assert paused.cli_call is not None
    # The call is shown under the toolkit the model called; its approval names the tool that brings it in.
    assert [entry.toolkit_name for entry in paused.tool_trace] == ["attachments"]
    assert paused.toolkit_owners == {("helper", "attachment"): "matrix_message"}
    assert (paused.cli_call["toolkit"], paused.cli_call["function"]) == ("matrix_message", "attachment")
    [waiting] = paused.requirements
    continuation = approval_continuation(
        approval_id="implied-approval",
        run_id=paused.run_id,
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.resolved_thread_id,
        requester_id=runtime.requester_id,
        state="claimed",
        calls=(
            ApprovalCall(
                waiting.tool_execution.tool_call_id,
                waiting.tool_execution.tool_name,
                "helper",
                0,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="matrix_message",
                arguments_digest=approval_arguments_digest(waiting.tool_execution.tool_args),
            ),
        ),
        cli_call=paused.cli_call,
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, None)
    provider = ScriptedProvider(steps=["Listed"])
    provider.install(monkeypatch)

    with tool_runtime_context(runtime):
        result = await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(text=paused.response_text, tool_trace=paused.tool_trace if saved_trace else ()),
            tool_context=runtime,
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )

    assert result.response_text.endswith("Listed")
    [request] = provider.requests
    text = "\n".join(message.get_content_string() for message in request.messages)
    assert "Exact saved tool attachments.attachment decision/result:" in text
    assert [entry.toolkit_name for entry in result.tool_trace] == ["attachments"]
    assert '"status": "ok"' in text


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [False, True], ids=["live", "recovered"])
@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
async def test_minimal_cli_approves_the_delegation_call_itself(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    *,
    recover: bool,
    approved: bool,
) -> None:
    """`mindroom-agent` waits on the delegate call, not a call of a child that has already started."""
    runtime = _helper_runtime(tmp_path, cli_registry=running_api, tools=["shell"], delegate_to=["code"])
    config, paths = runtime.config, runtime.runtime_paths
    config.memory.backend = "none"
    config.agents["code"] = AgentConfig(display_name="Code", tools=[])
    with_responder_access(config, "code", users=[runtime.requester_id])
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="run_subagent", action="require_approval")],
    )
    persist_entity_accounts(config, paths)
    call_id = str(uuid4())
    arguments = {"agent_name": "code", "task": "Read the report", "title": "Read report"}
    bash = _call_and_wait(call_id, "delegate", "run_subagent", arguments)
    parent = ScriptedModel([calls(tool_call("bash", "parent-bash", command=bash)), answer("Done")])
    child = ScriptedModel([answer("The child read the report.")])
    ScriptedAgents({"helper": parent, "code": child}).install(monkeypatch)
    decisions: list[ApprovalCall] = []

    async def decide(paused: PausedAttempt) -> tuple[RunRequirement, ...]:
        assert not child.requests
        assert paused.cli_call is not None
        assert (paused.cli_call["call_id"], paused.cli_call["parent_bash_call_id"]) == (call_id, "parent-bash")
        plan = await plan_approval_calls(
            identify_approval_tools(paused, default_agent_name="helper"),
            config=config,
            runtime_paths=paths,
            requester_id=runtime.requester_id,
            toolkit_owners=paused.toolkit_owners,
            room_id=runtime.room_id,
            thread_id=runtime.thread_id,
        )
        [card] = plan.calls
        [tool] = plan.tools
        assert (card.tool_call_id, card.toolkit_name, card.tool_name, card.invoking_agent) == (
            call_id,
            "delegate",
            "run_subagent",
            "helper",
        )
        assert card.human_approval_required
        assert card.decision is None
        assert tool.tool_args == arguments
        decisions.extend(decided_calls((card,), {call_id: approved}, {call_id: "Not this time"}))
        if recover:
            error = ResponsePausedForApproval(paused)
            emit_cli_suspension(error)
            raise error
        return tuple(apply_exact_approval_decisions(paused.requirements, tuple(decisions)))

    turn = replace(
        _turn_context(),
        agent_mode="minimal",
        run_id=None,
        prompt="Ask the child",
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
    )
    live = replace(runtime, cli_approval_handler=decide)
    if recover:
        with tool_runtime_context(live), pytest.raises(ResponsePausedForApproval) as raised:
            await ai.ai_response(turn, paths, config)
        paused = raised.value.paused
        assert len(parent.requests) == 1
        assert not child.requests
        assert not running_api._owners
        payload_path = tmp_path / "cli-approval.json"
        payload_path.write_text(json.dumps(paused.cli_call))
        continuation = approval_continuation(
            state="claimed",
            run_id=paused.run_id,
            session_id=runtime.session_id,
            entity_name="helper",
            room_id=runtime.room_id,
            thread_id=runtime.resolved_thread_id,
            requester_id=runtime.requester_id,
            calls=tuple(decisions),
            cli_call=json.loads(payload_path.read_text()),
        )
        replacement = ScriptedModel([answer("Done")])
        ScriptedAgents({"helper": replacement, "code": child}).install(monkeypatch)
        runtime = replace(
            runtime,
            orchestrator=SimpleNamespace(config=config, agent_cli_registry=TurnToolRegistry(), budgets=None),
        )
        user = AgentMatrixUser(
            agent_name="helper",
            user_id="@mindroom_helper:example.test",
            display_name="Helper",
            password=TEST_PASSWORD,
        )
        bot = make_test_agent_bot(user, config, paths)
        execution = unwrap_extracted_collaborator(bot._response_runner).approvals._approval_execution
        with tool_runtime_context(runtime):
            result = await execution.continue_run(
                continuation,
                paused_answer=PausedAnswer(text=paused.response_text, tool_trace=paused.tool_trace),
                tool_context=runtime,
                quiet=False,
                progress=None,
                system_enrichment_items=(),
            )
        assert isinstance(result, CompletedApprovalRun)
        assert result.response_text.endswith("Done")
        [request] = replacement.requests
        assert len(parent.requests) == 1
        assert not any(message.tool_calls for message in request.messages)
        received = "\n".join(message.get_content_string() for message in request.messages)
        assert "Exact saved tool delegate.run_subagent decision/result:" in received
        [completed] = [entry for entry in result.tool_trace if entry.type == "tool_call_completed"]
        assert (completed.tool_call_id, completed.parent_bash_call_id, completed.is_error) == (
            call_id,
            "parent-bash",
            not approved,
        ), received
    else:
        with tool_runtime_context(live):
            assert (await ai.ai_response(turn, paths, config)).text.endswith("Done")
        _, request = parent.requests
        [output] = [
            message.get_content_string() for message in request.messages if message.tool_call_id == "parent-bash"
        ]
        [*_, receipt] = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
        assert (receipt["call_id"], receipt["status"]) == (call_id, "completed" if approved else "failed")
        received = str(receipt["outcome"])

    assert len(decisions) == 1
    assert len(child.requests) == int(approved)
    assert ("The child read the report." if approved else "Not this time") in received
    records = list(paths.storage_root.glob("agents/code/workspace/.mindroom/delegations/*/*/run.json"))
    assert len(records) == int(approved)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(("mode", "crossed_midnight"), [("standard", False), ("minimal", False), ("minimal", True)])
async def test_scheduled_zero_history_stays_local_through_saved_approval_and_model_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["standard", "minimal"],
    crossed_midnight: bool,
) -> None:
    """Journal the real pause; neither the resumed call nor any replacement attempt may read old pruned outputs."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["shell", "calculator", "thread_model"])
    config, paths = runtime.config, runtime.runtime_paths
    config.background_tool_jobs.enabled = False
    config.models["alternate"] = ModelConfig(provider="synthetic", id="alternate")
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
    )
    source = "$schedule"
    budget = ScheduledHistoryBudget(limit=0, source_event_id=source)
    marker = "prior retained copper"
    miss = "No matches in retained tool output."

    async def stop_waiting(paused):
        error = ResponsePausedForApproval(paused)
        emit_cli_suspension(error)
        raise error

    runtime = replace(
        runtime,
        target=MessageTarget.resolve(runtime.room_id, runtime.resolved_thread_id, None),
        membership_turn_id=source,
        cli_approval_handler=stop_waiting,
    )
    persist_entity_accounts(config, paths)
    store = create_session_storage("helper", config, paths, runtime.execution_identity)
    result_message = Message(role="tool", tool_call_id="old", tool_name="probe", content=(marker + " ") * 200)
    _, session = _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="prior",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.completed,
            messages=[result_message],
        ),
    )
    update_pruned_tool_outputs(store, session=session, add_ids=[result_message.id])
    cli_recovery_reads = []
    prepare = prepare_minimal_catalog

    async def observe_recovered_catalog(*args, **kwargs):
        catalog = await prepare(*args, **kwargs)
        reader = catalog.run.tool_output_reader
        assert reader is not None
        cli_recovery_reads.append(await reader.search(re.compile(marker), 0, None, 1))
        return catalog

    monkeypatch.setattr(cli_approval_recovery, "prepare_minimal_catalog", observe_recovered_catalog)

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        toolkit, function, arguments = json.loads(args)
        owner = shell_cli_owner(registry)
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit=toolkit,
                function=function,
                arguments=arguments,
            ),
        )
        receipt = await settled_receipt(owner, queued["call_id"])
        assert receipt["status"] == "completed"
        return str(receipt["outcome"])

    install_scripted_shell(monkeypatch, run_shell_command)

    def call(toolkit: str, function: str, **arguments):
        return (
            [("bash", {"command": json.dumps([toolkit, function, arguments])})]
            if mode == "minimal"
            else [(function, arguments)]
        )

    lookup = call("read_tool_output", "read_tool_output", query=marker)
    default = ScriptedProvider(
        steps=[
            lookup,
            call("calculator", "calculate", action="add", a=2, b=3),
            lookup,
            call("thread_model", "thread_model", action="switch", model_name="alternate", when="after-toolcall"),
        ],
    )
    alternate = ScriptedProvider(steps=[lookup, "Done."])
    install_model_providers(monkeypatch, {"default": default, "alternate": alternate})
    user = AgentMatrixUser(
        agent_name="helper",
        user_id="@mindroom_helper:example.test",
        display_name="Helper",
        password=TEST_PASSWORD,
    )
    bot = make_test_agent_bot(user, config, paths, rooms=[runtime.room_id])
    bot.client = make_matrix_client_mock(user_id=user.user_id)
    bot.client.room_send.side_effect = lambda *_args, **_kwargs: nio.RoomSendResponse(
        event_id=f"$approval-edit-{uuid4().hex}",
        room_id=runtime.room_id,
    )
    install_direct_response_admission(bot)
    install_runtime_journal_support(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    approvals = bot.journal_principal().approvals
    prompt = "Run the scheduled check."
    request = replace(
        runner._job_follow_up_request(
            ConversationKey("helper", runtime.room_id, runtime.resolved_thread_id, runtime.requester_id, silent=False),
            source,
        ),
        scheduled_history_budget=budget,
        correlation_id=runtime.correlation_id,
        prompt=prompt,
    )
    request = replace(
        request,
        response_envelope=replace(
            request.response_envelope,
            body=prompt,
            origin=replace(request.response_envelope.origin, intent=TurnIntent.SCHEDULED_FIRE),
        ),
    )
    clock = Mock()
    clock.now.side_effect = lambda tz: datetime(2026, 3, 20, 23, 59, tzinfo=tz)
    monkeypatch.setattr("mindroom.system_prompt.datetime", clock)
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode=mode,
                session_id=runtime.session_id,
                reply_to_event_id=runtime.reply_to_event_id,
                prompt=prompt,
                execution_identity=runtime.execution_identity,
                supports_native_tool_approval=True,
                scheduled_history_budget=budget,
            ),
            paths,
            config,
        )
    pause = raised.value.paused
    before_recovery = len(default.requests)
    resumed_at = (21, 0, 1) if crossed_midnight else (20, 23, 59)
    clock.now.side_effect = lambda tz: datetime(2026, 3, *resumed_at, tzinfo=tz)

    async def publish_cards(continuation, *_args, **_kwargs):
        await approvals.activate_approval_continuation(
            continuation.approval_id,
            expected_generation=continuation.generation,
        )

    monkeypatch.setattr("mindroom.approval.response._publish_cards", publish_cards)
    async with response_span(runner, request, placeholder_event_id="$waiting", show_tool_calls=False):
        await runner.approvals.suspend_for_approval(
            pause,
            request=request,
            target=runtime.target,
            execution_identity=runtime.execution_identity,
            entity_kind="agent",
            history_scope=runner.deps.state_writer.history_scope(),
            show_tool_calls=False,
        )
        if mode == "minimal":
            await runner.approvals._end_expired_in_place_wait()
    waiting = await approvals.approval_continuation_for_source(source)
    assert waiting is not None
    [saved_call] = waiting.calls
    decision = await approvals.resolve_approval_call(
        CallKey(waiting.approval_id, waiting.generation, saved_call.tool_call_id),
        requested_status="approved",
        reason=None,
    )
    assert decision.continuation_ready
    ready = await approvals.approval_continuation(waiting.approval_id)
    assert ready is not None
    assert ready.scheduled_history_budget == budget
    execution = _approval_execution(tmp_path / "restart", runtime, monkeypatch, None)
    async with resumed_approval(bot, ready) as claimed:
        result = await execution.continue_run(
            claimed,
            paused_answer=PausedAnswer(text=pause.response_text, tool_trace=pause.tool_trace),
            tool_context=runtime,
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )
    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("Done.")
    assert cli_recovery_reads == ([[]] if mode == "minimal" else [])
    if mode == "minimal":
        original = [(message.role, message.get_content_string()) for message in default.requests[0].messages]
        start = next(index for index, (_, text) in enumerate(original) if prompt in text)
        assert original[start + 1] == ("user", _SAVED_SESSION_DATE)
        for index, model_request in enumerate((*default.requests, *alternate.requests)):
            today = [_NEXT_SESSION_DATE] if crossed_midnight and index >= before_recovery else []
            contents = [(message.role, message.get_content_string()) for message in model_request.messages]
            assert contents[: start + 2] == original[: start + 2]
            assert [text for _, text in contents if "Current date:" in text] == [_SAVED_SESSION_DATE, *today]
            assert contents[start + 2 : start + 2 + len(today)] == [("user", text) for text in today]
    for provider, expected in ((default, 2), (alternate, 1)):
        recalls = {
            message.id: message.content
            for req in provider.requests
            for message in req.messages
            if message.role == "tool" and isinstance(message.content, str) and miss in message.content
        }
        assert len(recalls) == expected
        assert all(message.id != result_message.id for req in provider.requests for message in req.messages)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("placement_change", ["unchanged", "turn-context", "live-config"])
async def test_a_chained_cli_approval_recovers_the_folded_wake_on_the_new_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    placement_change: Literal["unchanged", "turn-context", "live-config"],
) -> None:
    """Recover the paused switch attempt's own compacted prefix without repeating the source's folded wake."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(
        tmp_path,
        cli_registry=registry,
        tools=["shell", "matrix_message", "compact_context", "thread_model"],
        thread_workers=True,
    )
    runtime.config.defaults.compaction = CompactionConfig(model="summary")
    runtime.config.models["default"].context_window = 48_000
    runtime.config.models["alternate"] = ModelConfig(provider="synthetic", id="alternate", context_window=48_000)
    runtime.config.models["summary"] = ModelConfig(provider="synthetic", id="summary", context_window=48_000)
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="attachment", action="require_approval")],
    )

    async def stop_waiting(paused):
        error = ResponsePausedForApproval(paused)
        emit_cli_suspension(error)
        raise error

    source = "$job-wake"
    runtime = replace(
        runtime,
        runtime_paths=replace(
            runtime.runtime_paths,
            process_env={
                **runtime.runtime_paths.process_env,
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                "MINDROOM_API_KEY": "test-api-key",
                "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://mindroom.example.test:8765",
            },
        ),
        turn_id="cli-turn",
        target=MessageTarget.resolve(runtime.room_id, runtime.resolved_thread_id, None),
        membership_turn_id=source,
        cli_approval_handler=stop_waiting,
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    store = create_session_storage(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        execution_identity=runtime.execution_identity,
    )
    original_output = "retained disk output from an earlier turn"
    _, prior_session = _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="previous-turn",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.completed,
            messages=[Message(role="tool", tool_name="probe", tool_call_id="original", content=original_output)],
        ),
    )
    basis = read_fold_basis(store, prior_session)
    assert basis is not None
    assert (
        append_summary(
            store,
            session_id=runtime.session_id,
            scope_key="agent:helper",
            proof=basis.proof,
            summary="An earlier turn was summarized.",
        )
        is not None
    )
    recall_outcomes: list[str] = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        toolkit, function, arguments = {
            "attachments": ("attachments", "attachment", {"action": "list"}),
            "compact": ("compact_context", "compact_context", {}),
            "switch": (
                "thread_model",
                "thread_model",
                {"action": "switch", "model_name": "alternate", "when": "after-toolcall"},
            ),
        }[args]
        owner = shell_cli_owner(registry)
        if args in {"attachments", "compact"}:
            read = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="read_tool_output",
                    function="read_tool_output",
                    arguments={"tool_call_id": "original"},
                ),
            )
            receipt = await settled_receipt(owner, read["call_id"])
            assert receipt["status"] == "completed"
            recall_outcomes.append(str(receipt["outcome"]))
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit=toolkit,
                function=function,
                arguments=arguments,
            ),
        )
        await settled_receipt(owner, queued["call_id"])
        return "Bash stopped waiting"

    install_scripted_shell(monkeypatch, run_shell_command)
    default = ScriptedProvider(steps=[[("bash", {"command": cmd})] for cmd in ("attachments", "compact", "switch")])
    alternate = ScriptedProvider(steps=[[("bash", {"command": cmd})] for cmd in ("compact", "attachments")] + ["Done."])
    install_model_providers(monkeypatch, {"default": default, "alternate": alternate, "summary": summary_model()})
    summaries = SummaryCalls()
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", summaries)
    user = AgentMatrixUser(
        agent_name="helper",
        user_id="@mindroom_helper:example.test",
        display_name="Helper",
        password=TEST_PASSWORD,
    )
    bot = make_test_agent_bot(user, runtime.config, runtime.runtime_paths, rooms=[runtime.room_id])
    client = make_matrix_client_mock(user_id=user.user_id)
    client.room_send.side_effect = lambda *_args, **_kwargs: nio.RoomSendResponse(
        event_id=f"$approval-edit-{uuid4().hex}",
        room_id=runtime.room_id,
    )
    bot.client = client
    install_direct_response_admission(bot)
    install_runtime_journal_support(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    principal = bot.journal_principal()
    approvals = principal.approvals
    request = replace(
        runner._job_follow_up_request(
            ConversationKey("helper", runtime.room_id, runtime.resolved_thread_id, runtime.requester_id, silent=False),
            source,
        ),
        correlation_id=runtime.correlation_id,
    )
    wake = request.response_envelope.body
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode="minimal",
                session_id=runtime.session_id,
                reply_to_event_id=None,
                matrix_run_metadata=request.matrix_run_metadata,
                prompt=wake,
                prompt_meta=MessageMeta(runtime_event="wake"),
                execution_identity=runtime.execution_identity,
                supports_native_tool_approval=True,
            ),
            runtime.runtime_paths,
            runtime.config,
        )
    first = raised.value.paused
    assert not summaries.inputs

    async def publish_cards(continuation: ApprovalContinuation, *_args: object, **_kwargs: object) -> None:
        # Matrix cards are outside this fixture, but publication, activation and the decision use the real journal.
        activated = await approvals.activate_approval_continuation(
            continuation.approval_id,
            expected_generation=continuation.generation,
        )
        assert activated is not None
        assert activated.state == "waiting"

    async def approve_generation() -> ApprovalContinuation:
        waiting = await approvals.approval_continuation_for_source(source)
        assert waiting is not None
        assert waiting.state == "waiting"
        [call] = waiting.calls
        decision = await approvals.resolve_approval_call(
            CallKey(waiting.approval_id, waiting.generation, call.tool_call_id),
            requested_status="approved",
            reason=None,
        )
        assert decision.continuation_ready
        ready = await approvals.approval_continuation(waiting.approval_id)
        assert ready is not None
        return ready

    monkeypatch.setattr("mindroom.approval.response._publish_cards", publish_cards)
    async with response_span(runner, request, placeholder_event_id="$waiting", show_tool_calls=False):
        await runner.approvals.suspend_for_approval(
            first,
            request=request,
            target=runtime.target,
            execution_identity=runtime.execution_identity,
            entity_kind="agent",
            history_scope=runner.deps.state_writer.history_scope(),
            show_tool_calls=False,
        )
        await runner.approvals._end_expired_in_place_wait()
    gen1 = await approve_generation()
    execution = _approval_execution(tmp_path / "first", runtime, monkeypatch, None)
    async with resumed_approval(bot, gen1) as claimed:
        second = await execution.continue_run(
            claimed,
            paused_answer=PausedAnswer(text=first.response_text, tool_trace=first.tool_trace),
            tool_context=runtime,
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )
        assert isinstance(second, PausedAttempt)
        assert second.run_id != first.run_id
        assert second.runtime_model_name == "alternate"
        await runner.approvals._advance_pause(claimed, second, target=runtime.target)
    fresh, recovered_default, recovered_alternate, alternate_before_pause = recall_outcomes
    assert original_output in fresh
    for blocked in (recovered_default, recovered_alternate, alternate_before_pause):
        assert "No retained tool output is available" in blocked
        assert original_output not in blocked
    folded_wake, folded_switch = summaries.inputs
    assert wake in folded_wake
    assert wake not in folded_switch
    switched, compacted = alternate.requests
    texts = [message.get_content_string() for message in switched.messages]
    assert any("MODEL SWITCH TOOL CALL COMPLETED" in text for text in texts)
    assert all(wake not in text for text in texts)
    notice_key = '<item key="cli_approval_recovery"'
    assert any(notice_key in text for text in texts)
    stand_in, session_context, recovery_note, switch_note, summary, *_ = [
        m for m in compacted.messages if m.role != "system"
    ]
    assert session_context.is_turn_context
    assert "<mindroom_session_context>" in session_context.get_content_string()
    assert notice_key in recovery_note.get_content_string()
    assert "MODEL SWITCH TOOL CALL COMPLETED" in switch_note.get_content_string()
    assert summary_follows(recovery_note)
    assert summary_follows(switch_note)
    assert "HISTORY COMPACTED" in stand_in.get_content_string()
    assert summary_follows(stand_in)
    assert is_scope_summary(summary)
    ready = await approve_generation()
    assert ready.approval_id == gen1.approval_id
    assert ready.generation == gen1.generation + 1
    assert ready.run_id == second.run_id

    # Claim the published generation from a fresh runtime; no in-memory fold marker survives.
    gen2 = await claim_continuation(principal, ready.approval_id, runtime_generation="after-restart")
    assert gen2 is not None
    restarted_runner = unwrap_extracted_collaborator(_bot(tmp_path / "restart")._response_runner)
    request = restarted_runner.approvals.approval_response_request(gen2, target=runtime.target)
    preparer = restarted_runner.deps.request_preparer
    instruction = EnrichmentItem(
        key="plugin",
        text="Answer in one sentence.",
        cache_policy="stable",
        minimal_required=True,
    )
    enrich = AsyncMock(return_value=[instruction])
    monkeypatch.setattr(type(preparer.ingress_hook_runner), "apply_system_enrichment", enrich)
    request = await preparer.with_system_enrichment(request, target_member_names=None)
    assert enrich.await_args.args[0].body == wake
    runtime = replace(
        runtime,
        orchestrator=SimpleNamespace(config=runtime.config, agent_cli_registry=TurnToolRegistry(), budgets=None),
    )
    restarted = _approval_execution(tmp_path / "second", runtime, monkeypatch, None)

    async def resume(context: ToolRuntimeContext) -> CompletedApprovalRun | PausedAttempt:
        return await restarted.continue_run(
            gen2,
            paused_answer=PausedAnswer(text=second.response_text, tool_trace=second.tool_trace),
            tool_context=context,
            quiet=False,
            progress=None,
            system_enrichment_items=request.system_enrichment_items,
        )

    if placement_change != "unchanged":
        saved = store.get_run(second.run_id)
        assert isinstance(saved, RunRecord)
        changed = runtime.config.model_copy(deep=True)
        changed.agents["helper"].thread_workers = False
        context = runtime
        if placement_change == "live-config":
            restarted = replace(restarted, config=lambda: changed)
        else:
            context = replace(runtime, config=changed)
        resume_owner = AsyncMock(wraps=resume_owner_run)
        monkeypatch.setattr(approval_execution, "resume_owner_run", resume_owner)
        requests = len(alternate.requests)
        with pytest.raises(ValueError, match=r"thread worker placement changed.*retry"):
            await resume(context)
        resume_owner.assert_not_awaited()
        assert len(alternate.requests) == requests
        assert store.get_run(second.run_id) == saved
        return
    result = await resume(runtime)
    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("Done.")
    _, _, recovered = alternate.requests
    assert instruction.text in system_text(recovered.messages)
    replay = [message for message in recovered.messages if message.role != "system"]
    assert [m.content for m in replay[:5]] == [
        m.content for m in (stand_in, session_context, recovery_note, switch_note, summary)
    ]
    assert is_scope_summary(replay[4])
    assert any(
        not m.from_history and "[SYSTEM NOTICE - HISTORY COMPACTED]" in m.get_content_string() for m in replay[5:]
    )
    assert sum(notice_key in m.get_content_string() for m in replay if not m.from_history) == 1
    assert all(wake not in message.get_content_string() for message in recovered.messages)
