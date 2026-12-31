"""A reply's run metadata reports what the subagent turns whose results it received cost, beside its own cost.

Each test runs real leader replies through the turn driver, with scripted models on priced configured models, and reads
the ``io.mindroom.ai_run`` metadata each reply publishes.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal

import pytest
import pytest_asyncio

from mindroom.ai import ai_response, stream_agent_response
from mindroom.approval import manager as approval_manager
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import subagent_sessions_dir
from mindroom.delegation.cost import (
    SubagentCost,
    receipts_metadata,
    received_delegation_ids,
    receiving_subagent_cost,
    stored_receipts,
)
from mindroom.delegation.recovery import interrupt_child, read_child_run
from mindroom.delegation.state import DelegationChild
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.hooks.decorators import hook
from mindroom.llm.messages import Message
from mindroom.llm.provider import TurnCompleted
from mindroom.providers import registry
from mindroom.providers.identity import model_identity
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt, TurnSinks, collect_streamed_response_content
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY, SUBAGENT_COST_RUN_METADATA_KEY
from mindroom.run_telemetry import TurnTelemetry
from mindroom.teams.envelope import TeamTurnSpec
from mindroom.teams.spec import TeamMode
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.access_schema_support import with_responder_access
from tests.ai_user_id_helpers import team_orchestrator
from tests.bot_helpers import with_joined_tool_room
from tests.delegation_helpers import (
    ScriptedAgents,
    _deferred_call,
    _delegate_runtime_context,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    registered_report_tool,
    respond,
    respond_team,
    resume,
    resume_team,
    stored_run,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call, usage
from tests.identity_helpers import entity_ids
from tests.providers.gemini_ollama_support import gemini_without_final_usage, priced_gemini_model
from tests.providers.golden_support import pipeline_provider
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_mocks import make_turn_context
from tests.team_turn_helpers import collect_team_reply
from tests.test_reply_endings_characterization import _ECHO_TOOL, echo_tool  # noqa: F401 - pytest fixture
from tests.tool_job_helpers import (
    DELEGATING_REQUESTER,
    JOB_TEST_TIMEOUT,
    JobApprovalCards,
    tool_job_runtime,
    wait_for_status,
)
from tests.turn_model_helpers import team_member_models

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.ai_policy import AIPurpose
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import AfterAnswerContext
    from mindroom.hooks.registry import HookRegistry
    from mindroom.llm.provider import ModelProvider
    from mindroom.tool_jobs.runtime import ToolJobRuntime

_IDENTITY = ToolExecutionIdentity("matrix", "leader", DELEGATING_REQUESTER, "!room:example.org", None, None, "parent")

# How a leader's subagent call runs: inside the call or as a background job.
type _Mode = Literal["direct", "job"]
_MODES: tuple[_Mode, ...] = ("direct", "job")

# The leader's model costs 5 and 30 USD per million input and output tokens, each subagent's 1 and 2.
_LEADER_REQUEST = usage(1_000, 10)
# Two leader requests of 1,000 input and 10 output tokens at 5 and 30 per million.
_LEADER_USD = "0.0106"
_CHILD_REQUEST = usage(2_000, 100)
# One subagent request of 2,000 input and 100 output tokens at 1 and 2 per million.
_CHILD_USD = 0.0022


def _config(*, jobs: bool, mid_tools: list[str]) -> Config:
    """The leader delegates to ``mid``, which delegates to ``leaf``; the leader's model and theirs are priced.

    ``write_report``, which ``mid`` may call when its ``mid_tools`` include ``report``, asks for approval.
    """
    config = Config(
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["mid"]),
            "mid": AgentConfig(display_name="Mid", model="cheap", tools=mid_tools, delegate_to=["leaf"]),
            "leaf": AgentConfig(display_name="Leaf", model="cheap"),
        },
        models={
            "default": ModelConfig(provider="openai", id="gpt-6-astra", pricing=ModelPricing(input=5, output=30)),
            "cheap": ModelConfig(provider="openai", id="gpt-6.1-sol", pricing=ModelPricing(input=1, output=2)),
        },
        defaults=DefaultsConfig(tools=[]),
        memory={"backend": "none"},
        tool_approval=ToolApprovalConfig(rules=[ApprovalRuleConfig(match="write_report", action="require_approval")]),
    )
    config.background_tool_jobs.enabled = jobs
    for name in ("mid", "leaf"):
        with_responder_access(config, name, users=[DELEGATING_REQUESTER])
    return config


@dataclass
class _Conversation:
    """One requester's conversation with the leader, whose replies run through the turn driver."""

    tmp_path: Path
    monkeypatch: pytest.MonkeyPatch
    mode: _Mode
    config: Config = field(init=False)
    paths: RuntimePaths = field(init=False)
    agents: ScriptedAgents = field(init=False)
    runtime: ToolJobRuntime | None = None
    turns: int = 0

    async def open(self, *, mid_tools: tuple[str, ...] = (), unpriced_leaf: bool = False, **scripts: list) -> None:
        """Script each subagent's turns by agent name."""
        self.config = _config(jobs=self.mode == "job", mid_tools=list(mid_tools))
        if unpriced_leaf:
            self.config.models["unpriced"] = ModelConfig(provider="openai", id="unpriced")
            self.config.agents["leaf"].model = "unpriced"

        self.paths = _runtime_paths(self.tmp_path)
        entity_ids(self.config, self.paths)
        if self.mode == "job":
            pin_background_tool_jobs(self.config, self.paths)
            self.runtime = await tool_job_runtime(self.paths.storage_root)
            register_background_runtime(self.paths, self.runtime)
        self.agents = ScriptedAgents(
            {name: self._model(name, turns) for name, turns in scripts.items()},
        )
        self.agents.install(self.monkeypatch)

    def _model(self, agent_name: str, turns: list) -> ScriptedModel:
        """Return a scripted model that reports itself as the configured model ``agent_name`` runs on."""
        model_name = self.config.agents[agent_name].model or "default"
        return ScriptedModel(list(turns), identity=model_identity(self.config.models[model_name]))

    async def reply(
        self,
        *steps: list,
        blocking: bool = False,
        run_metadata: dict[str, Any] | None = None,
        telemetry: TurnTelemetry | None = None,
        thread_id: str | None = None,
        hook_registry: HookRegistry | None = None,
        joined_room: bool = False,
    ) -> dict[str, Any]:
        """Run one leader reply whose model takes ``steps`` and return the run metadata it publishes.

        A ``blocking`` reply is collected as API and headless replies are, and its metadata read once it ended.
        ``run_metadata`` is what the reply's runs carry, as the replay of a turn a restart cut short hands it over.
        """
        identity = replace(_IDENTITY, thread_id=thread_id, resolved_thread_id=thread_id)
        self.turns += 1
        self.agents.models = {**self.agents.models, "leader": self._model("leader", list(steps))}
        context = replace(
            _delegate_runtime_context(
                self.config,
                self.paths,
                execution_identity=identity,
                hook_registry=hook_registry,
            ),
            membership_turn_id=f"$turn{self.turns}",
        )
        ctx = replace(
            make_turn_context(
                "leader",
                session_id=identity.session_id,
                run_id=f"reply{self.turns}",
                room_id=identity.room_id,
                thread_id=thread_id,
                requester_id=identity.requester_id,
            ),
            prompt="Delegate",
            execution_identity=identity,
            matrix_run_metadata=run_metadata,
        )
        collected: dict[str, Any] = {}
        with tool_runtime_context(with_joined_tool_room(context) if joined_room else context):
            if blocking:
                result = await asyncio.wait_for(ai_response(ctx, self.paths, self.config), JOB_TEST_TIMEOUT)
                return result.run_metadata[AI_RUN_METADATA_KEY]
            await asyncio.wait_for(
                collect_streamed_response_content(
                    stream_agent_response(
                        ctx,
                        self.paths,
                        self.config,
                        sinks=TurnSinks(
                            run_metadata_collector=collected,
                            turn_recorder=TurnRecorder(telemetry=telemetry),
                        ),
                    ),
                    presentation=CollectedStreamPresentation(show_tool_calls=False, track_hidden_tools=True),
                ),
                JOB_TEST_TIMEOUT,
            )
        return collected[AI_RUN_METADATA_KEY]

    def saved_children(self) -> list[DelegationChild]:
        """Return each subagent's saved latest turn."""
        return [
            DelegationChild.from_dict(json.loads(path.read_text())["child"])
            for path in subagent_sessions_dir(self.paths).glob("*.json")
        ]

    def saved_costs(self) -> dict[str, float | None]:
        """Return the cost each subagent's saved turn records, by agent name."""
        return {child.child_agent_name: child.cost_usd for child in self.saved_children()}

    async def close(self) -> None:
        if self.runtime is not None:
            await self.runtime.shutdown()


@pytest_asyncio.fixture
async def conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> AsyncIterator[_Conversation]:
    """Open the conversation in the mode the test names, and stop its job runtime afterwards."""
    conversation = _Conversation(tmp_path, monkeypatch, request.param)
    yield conversation
    await conversation.close()


def _delegate(call_id: str, agent_name: str, **arguments: object) -> list:
    """Return a turn that calls ``run_subagent`` for ``agent_name``."""
    return calls(
        tool_call("run_subagent", call_id, agent_name=agent_name, task="Do the work", **arguments),
        metrics=_LEADER_REQUEST,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
async def test_switched_child_checks_its_cap_with_predecessor_attempt_costs(
    conversation: _Conversation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second attempt must stop before its next request when combined tier and flat spend exceed the cap."""
    switch = tool_call("thread_model", "switch", action="switch", model_name="default", when="after-toolcall")
    await conversation.open(mid_tools=("thread_model",), mid=[calls(switch, metrics=usage(120_000, 0))])
    config = conversation.config
    config.agents["leader"].allowed_subagent_models = ["cheap", "default"]
    config.models["cheap"].pricing = ModelPricing(
        input=1,
        output=0,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=10, output=0)],
    )
    config.models["default"].pricing = ModelPricing(input=5, output=0)
    first = pipeline_provider(conversation.agents.models["mid"])
    second = ScriptedModel(
        [calls(tool_call("thread_model", "get", action="get"), metrics=usage(50_000, 0)), answer("Over cap")],
        identity=model_identity(config.models["default"]),
    )
    continued = pipeline_provider(second)
    original = registry.build_model_provider

    def build(
        config: Config,
        paths: RuntimePaths,
        model_name: str = "default",
        *,
        execution_identity: ToolExecutionIdentity | None = None,
        purpose: AIPurpose = "chat",
    ) -> ModelProvider:
        if execution_identity is not None and execution_identity.agent_name == "mid":
            return first if model_name == "cheap" else continued
        return original(config, paths, model_name, execution_identity=execution_identity, purpose=purpose)

    monkeypatch.setattr(registry, "build_model_provider", build)
    await conversation.reply(
        _delegate("delegate", "mid", max_cost_usd=1.4),
        answer("Got it", _LEADER_REQUEST),
        thread_id="$thread",
        joined_room=True,
    )

    [child] = conversation.saved_children()
    assert len(second.requests) == 1, child.result
    assert child.budget_stopped
    assert child.cost_usd == pytest.approx(1.45)


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
async def test_child_cost_cap_drops_unsent_continuation_notice(conversation: _Conversation) -> None:
    """A child that wants to continue but is already over its cap saves only the work it sent."""
    await conversation.open(mid=[answer("Mid answer", _CHILD_REQUEST)])
    seen: list[str] = []
    notice = "Check the second page."

    @hook("turn:after_answer", agents=["mid"])
    async def continue_review(ctx: AfterAnswerContext) -> None:
        seen.append(ctx.answer)
        ctx.continue_with(notice)

    plugin = publish_hook_plugin(conversation.config, conversation.paths, "child-continuation", [continue_review])
    await conversation.reply(
        _delegate("delegate", "mid", max_cost_usd=0.001),
        answer("Got it", _LEADER_REQUEST),
        thread_id="$thread",
        hook_registry=plugin.hooks,
    )

    [child] = conversation.saved_children()
    assert seen == ["Mid answer"]
    assert child.budget_stopped
    assert len(conversation.agents.models["mid"].requests) == 1
    run = await read_child_run(child, conversation.config, conversation.paths)
    assert run is not None
    assert all(notice not in m.authored_text() for m in run.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", _MODES, indirect=True)
@pytest.mark.parametrize("capped", [True, False], ids=["capped", "omitted"])
async def test_follow_up_cost_limit_counts_only_this_turn_and_its_descendants(
    conversation: _Conversation,
    capped: bool,
) -> None:
    """The follow-up gets its own limit and stops once its work and the leaf's reach it."""
    cap = 2 * _CHILD_USD
    await conversation.open(
        mid=[
            answer("Initial answer", usage(5_000, 0)),
            calls(tool_call("run_subagent", "nested", agent_name="leaf", task="Dig"), metrics=_CHILD_REQUEST),
            answer("Follow-up answer", _CHILD_REQUEST),
        ],
        leaf=[answer("Leaf answer", _CHILD_REQUEST)],
    )
    await conversation.reply(_delegate("delegate", "mid", max_cost_usd=0.005), answer("Started"))
    [first] = conversation.saved_children()
    assert first.cost_usd == pytest.approx(0.005)

    args = {"max_cost_usd": cap} if capped else {}
    await conversation.reply(
        calls(tool_call("continue_subagent", "follow", subagent_id=first.subagent_id, message="Dig deeper", **args)),
        answer("Done"),
    )

    children = {child.child_agent_name: child for child in conversation.saved_children()}
    child = children["mid"]
    assert child.previous_delegation_id == first.delegation_id
    assert child.subagents_cost_usd == pytest.approx(_CHILD_USD)
    assert child.budget_stopped is capped
    assert child.max_cost_usd == (cap if capped else None)
    assert child.cost_usd == pytest.approx(cap if capped else cap + _CHILD_USD)


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", _MODES, indirect=True)
async def test_follow_up_refuses_an_invalid_cost_limit_like_a_fresh_call(conversation: _Conversation) -> None:
    """Both tools refuse the same invalid cap before admitting a child."""
    await conversation.open(mid=[answer("Initial answer", _CHILD_REQUEST)])
    await conversation.reply(_delegate("delegate", "mid"), answer("Started"))
    [first] = conversation.saved_children()

    for call in (
        _delegate("invalid-run", "mid", max_cost_usd=-1),
        calls(
            tool_call(
                "continue_subagent",
                "invalid-follow",
                subagent_id=first.subagent_id,
                message="More",
                max_cost_usd=-1,
            ),
        ),
    ):
        await conversation.reply(call, answer("Done"))
        leader = conversation.agents.models["leader"]
        assert isinstance(leader, ScriptedModel)
        result = [msg.content for msg in leader.requests[-1].messages if msg.role == "tool"][-1]
        assert result == "max_cost_usd must be a positive amount in USD."
        assert conversation.saved_children() == [first]


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", _MODES, indirect=True)
async def test_a_reply_reports_its_subagent_s_cost_beside_its_own(conversation: _Conversation) -> None:
    """A reply that ran a subagent on a priced model reports the subagent's cost apart from its own."""
    await conversation.open(mid=[answer("Mid answer", _CHILD_REQUEST)])

    metadata = await conversation.reply(_delegate("delegate", "mid"), answer("Parent done", _LEADER_REQUEST))

    assert metadata["cost"] == {"usd": _LEADER_USD, "subagents_usd": f"{_CHILD_USD:g}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
@pytest.mark.parametrize("blocking", [False, True], ids=["streamed", "collected into its caller's holder"])
async def test_a_reply_goes_on_from_the_receipts_its_run_metadata_holds(
    conversation: _Conversation,
    blocking: bool,
) -> None:
    """A replay's run metadata holds what the attempts a restart cut short received, which its reply reports too.

    A collected reply's caller keeps the holder its metadata is read from, and that holder starts from them as well.
    """
    await conversation.open(mid=[answer("Mid answer", _CHILD_REQUEST)])

    metadata = await conversation.reply(
        _delegate("delegate", "mid"),
        answer("Parent done", _LEADER_REQUEST),
        blocking=blocking,
        run_metadata=receipts_metadata({"received-before-the-restart": 0.5}),
    )

    assert metadata["cost"] == {"usd": _LEADER_USD, "subagents_usd": f"{0.5 + _CHILD_USD:g}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
async def test_a_reply_read_after_it_ended_reports_its_subagent_s_cost(conversation: _Conversation) -> None:
    """A reply collected whole, as an API or headless reply is, reports its subagent's cost too."""
    await conversation.open(mid=[answer("Mid answer", _CHILD_REQUEST)])

    metadata = await conversation.reply(
        _delegate("delegate", "mid"),
        answer("Parent done", _LEADER_REQUEST),
        blocking=True,
    )

    assert metadata["cost"] == {"usd": _LEADER_USD, "subagents_usd": f"{_CHILD_USD:g}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", _MODES, indirect=True)
async def test_a_subagent_s_own_subagents_count_toward_its_cost(conversation: _Conversation) -> None:
    """A subagent's cost includes the cost of the subagents it ran, so the reply reports both."""
    await conversation.open(
        mid=[
            calls(tool_call("run_subagent", "nested", agent_name="leaf", task="Dig"), metrics=_CHILD_REQUEST),
            answer("Mid answer", _CHILD_REQUEST),
        ],
        leaf=[answer("Leaf answer", _CHILD_REQUEST)],
    )

    metadata = await conversation.reply(_delegate("delegate", "mid"), answer("Parent done", _LEADER_REQUEST))

    # Mid's two requests and leaf's one: leaf's cost is part of mid's, which the reply received.
    assert metadata["cost"] == {"usd": _LEADER_USD, "subagents_usd": f"{3 * _CHILD_USD:g}"}
    assert conversation.saved_costs() == pytest.approx({"mid": 3 * _CHILD_USD, "leaf": _CHILD_USD})


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", _MODES, indirect=True)
async def test_partial_child_cost_reaches_the_parent_with_its_known_subtotal(conversation: _Conversation) -> None:
    """Inline and job handoffs retain both a priced child receipt and its unpriced grandchild marker."""
    await conversation.open(
        unpriced_leaf=True,
        mid=[
            calls(tool_call("run_subagent", "nested", agent_name="leaf", task="Dig"), metrics=_CHILD_REQUEST),
            answer("Mid answer", _CHILD_REQUEST),
        ],
        leaf=[answer("Leaf answer", _CHILD_REQUEST)],
    )
    telemetry = TurnTelemetry(conversation.config, "default", None)
    await conversation.reply(_delegate("delegate", "mid"), answer("Done", _LEADER_REQUEST), telemetry=telemetry)
    [mid] = [child for child in conversation.saved_children() if child.child_agent_name == "mid"]
    assert mid.cost_unknown
    assert telemetry.run is not None
    assert telemetry.run.cost_unknown
    assert telemetry.run.subagents_cost_usd == Decimal(str(2 * _CHILD_USD))
    parent = stored_run(
        "leader",
        "reply1",
        config=conversation.config,
        runtime_paths=conversation.paths,
        identity=_IDENTITY,
    )
    assert received_delegation_ids(parent.metadata) == {mid.delegation_id}
    assert stored_receipts(parent.metadata) == {mid.delegation_id: 2 * _CHILD_USD}


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
async def test_missing_usage_on_a_childs_empty_retry_makes_its_priced_receipt_incomplete(
    conversation: _Conversation,
) -> None:
    """The first dispatch survives only in usage storage, and its missing report follows the retry's known subtotal."""
    await conversation.open()
    empty = [TurnCompleted(message=Message(role="assistant"), stop_reason="end")]
    child = conversation._model("mid", [empty, answer("Retried answer", _CHILD_REQUEST)])
    conversation.agents.models = {"mid": pipeline_provider(child)}
    telemetry = TurnTelemetry(conversation.config, "default", None)
    await conversation.reply(_delegate("delegate", "mid"), answer("Done", _LEADER_REQUEST), telemetry=telemetry)

    assert len(child.requests) == 2
    [saved] = conversation.saved_children()
    assert saved.own_cost_unknown
    assert telemetry.run is not None
    assert telemetry.run.subagents_cost_usd == Decimal(str(_CHILD_USD))
    assert telemetry.run.cost_unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
@pytest.mark.usefixtures("echo_tool")
async def test_a_child_keeps_provisional_gemini_spend_without_final_usage(conversation: _Conversation) -> None:
    """The child hands off both the settled first request and the provisional second request after a tool call."""
    await conversation.open(mid_tools=(_ECHO_TOOL,))
    model = priced_gemini_model()
    conversation.config.models["cheap"] = model
    provider = gemini_without_final_usage(model, conversation.tmp_path / "gemini", with_tool=True)
    conversation.agents.models = {"mid": provider}
    telemetry = TurnTelemetry(conversation.config, "default", None)
    await conversation.reply(_delegate("delegate", "mid"), answer("Done", _LEADER_REQUEST), telemetry=telemetry)

    [child] = conversation.saved_children()
    assert child.cost_usd == pytest.approx(0.12)
    assert child.own_cost_unknown
    assert telemetry.run is not None
    assert telemetry.run.subagents_cost_usd == pytest.approx(Decimal("0.12"))
    assert telemetry.run.cost_unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["job"], indirect=True)
async def test_a_background_subagent_counts_on_the_reply_that_waited_for_its_result(
    conversation: _Conversation,
) -> None:
    """A background subagent counts on the reply that first read its result, not on the one that started it."""
    await conversation.open(mid=[answer("Mid answer", _CHILD_REQUEST)])

    started = await conversation.reply(
        _delegate("delegate", "mid", background_after=0),
        answer("Started", _LEADER_REQUEST),
    )
    assert conversation.runtime is not None
    [started_job] = conversation.runtime.retained_jobs()
    job_id = started_job.job_id
    await asyncio.wait_for(wait_for_status(conversation.runtime, job_id, "completed"), JOB_TEST_TIMEOUT)
    waited = await conversation.reply(
        calls(tool_call("job", "wait", action="wait", job_id=job_id), metrics=_LEADER_REQUEST),
        answer("Got it", _LEADER_REQUEST),
    )
    reread = await conversation.reply(
        calls(tool_call("job", "again", action="wait", job_id=job_id), metrics=_LEADER_REQUEST),
        answer("Still got it", _LEADER_REQUEST),
    )

    assert started["cost"] == {"usd": _LEADER_USD}
    assert waited["cost"] == {"usd": _LEADER_USD, "subagents_usd": f"{_CHILD_USD:g}"}
    assert reread["cost"] == {"usd": _LEADER_USD}


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["job"], indirect=True)
async def test_collecting_a_fresh_vetoed_delegation_does_not_make_the_parent_cost_incomplete(
    conversation: _Conversation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A managed job vetoed before starting its child returns an error, but accrues no child spend."""
    await conversation.open(mid=[answer("Unexpected execution", _CHILD_REQUEST)])
    release = asyncio.Event()

    async def veto(*, before: bool, **_kwargs: object) -> str | None:
        if not before:
            return None
        await release.wait()
        return "Blocked by policy"

    monkeypatch.setattr("mindroom.delegation.hooks.dispatch_external_tool_hooks", veto)
    await conversation.reply(_delegate("delegate", "mid", background_after=0), answer("Started", _LEADER_REQUEST))
    assert conversation.runtime is not None
    [started_job] = conversation.runtime.retained_jobs()
    job_id = started_job.job_id
    release.set()
    await asyncio.wait_for(wait_for_status(conversation.runtime, job_id, "failed"), JOB_TEST_TIMEOUT)
    telemetry = TurnTelemetry(conversation.config, "default", None)
    await conversation.reply(
        calls(tool_call("job", "wait", action="wait", job_id=job_id), metrics=_LEADER_REQUEST),
        answer("Done", _LEADER_REQUEST),
        telemetry=telemetry,
    )
    job = conversation.runtime.retained_job(job_id)
    assert job is not None
    assert job.consumed
    assert telemetry.run is not None
    assert telemetry.run.cost_usd == Decimal(_LEADER_USD)
    assert telemetry.run.subagents_cost_usd is None
    assert not telemetry.run.cost_unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["job"], indirect=True)
@pytest.mark.parametrize("nested", ["before", "after", "before a new run"])
async def test_a_subagent_that_waited_for_an_approval_counts_the_subagents_it_ran_before_and_after(
    conversation: _Conversation,
    monkeypatch: pytest.MonkeyPatch,
    nested: Literal["before", "after", "before a new run"],
) -> None:
    """A background subagent that waited for an approval counts the subagent it ran ``nested`` its pause.

    After its pause the turn may go on in a new run, which a switch of its model starts, and that run's row holds
    what the turn received before the pause too.
    """
    report = calls(tool_call("write_report", "report"), metrics=_CHILD_REQUEST)
    delegate = calls(tool_call("run_subagent", "nested", agent_name="leaf", task="Dig"), metrics=_CHILD_REQUEST)
    switch = tool_call("thread_model", "switch", action="switch", model_name="cheap", when="after-toolcall")
    steps = {
        "before": (delegate, report),
        "after": (report, delegate),
        "before a new run": (delegate, report, calls(switch, metrics=_CHILD_REQUEST)),
    }[nested]
    with registered_report_tool():
        await conversation.open(
            mid_tools=("report", "thread_model"),
            mid=[*steps, answer("Mid answer", _CHILD_REQUEST)],
            leaf=[answer("Leaf answer", _CHILD_REQUEST)],
        )
        assert conversation.runtime is not None
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), conversation.runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        try:
            await conversation.reply(
                _delegate("delegate", "mid", background_after=0),
                answer("Started", _LEADER_REQUEST),
            )
            [started_job] = conversation.runtime.retained_jobs()
            job_id = started_job.job_id
            await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
            cards.decision.set_result(BackgroundApprovalDecision("approved", None))
            await asyncio.wait_for(wait_for_status(conversation.runtime, job_id, "completed"), JOB_TEST_TIMEOUT)
            waited = await conversation.reply(
                calls(tool_call("job", "wait", action="wait", job_id=job_id), metrics=_LEADER_REQUEST),
                answer("Got it", _LEADER_REQUEST),
            )
        finally:
            if not cards.decision.done():
                cards.decision.cancel()

    # Mid's requests, one for each step and one for its answer, and leaf's one.
    mid_usd = (len(steps) + 2) * _CHILD_USD
    assert conversation.saved_costs() == pytest.approx({"mid": mid_usd, "leaf": _CHILD_USD})
    assert waited["cost"] == {"usd": _LEADER_USD, "subagents_usd": f"{mid_usd:g}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
async def test_recovery_keeps_the_cost_a_settled_subagent_saved(conversation: _Conversation) -> None:
    """Recovering a child from a snapshot taken before it settled keeps the cost its saved settlement holds."""
    await conversation.open(
        mid=[
            calls(tool_call("run_subagent", "nested", agent_name="leaf", task="Dig"), metrics=_CHILD_REQUEST),
            answer("Mid answer", _CHILD_REQUEST),
        ],
        leaf=[answer("Leaf answer", _CHILD_REQUEST)],
    )
    await conversation.reply(_delegate("delegate", "mid"), answer("Parent done", _LEADER_REQUEST))
    [settled] = [child for child in conversation.saved_children() if child.child_agent_name == "mid"]
    # What a job's saved adapter holds of the child it admitted, before the child settled.
    snapshot = replace(settled, status="running", result=None, cost_usd=None, subagents_cost_usd=None)

    await interrupt_child(snapshot, config=conversation.config, runtime_paths=conversation.paths, reason="Restarted")

    assert (snapshot.cost_usd, snapshot.subagents_cost_usd) == pytest.approx((3 * _CHILD_USD, _CHILD_USD))
    assert conversation.saved_costs() == pytest.approx({"mid": 3 * _CHILD_USD, "leaf": _CHILD_USD})


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
async def test_recovery_settles_a_completed_run_with_what_its_row_received(conversation: _Conversation) -> None:
    """A crash after a child's run completed and before its handle settled leaves the handle behind the run's row.

    Recovery settles the handle from the completed run, whose row holds what the turn received, so the child's cost
    counts its own subagent though the handle never recorded it.
    """
    await conversation.open(
        mid=[
            calls(tool_call("run_subagent", "nested", agent_name="leaf", task="Dig"), metrics=_CHILD_REQUEST),
            answer("Mid answer", _CHILD_REQUEST),
        ],
        leaf=[answer("Leaf answer", _CHILD_REQUEST)],
    )
    await conversation.reply(_delegate("delegate", "mid"), answer("Parent done", _LEADER_REQUEST))
    [settled] = [child for child in conversation.saved_children() if child.child_agent_name == "mid"]
    # The handle as the crash left it: still running, with nothing received and no cost.
    stale = replace(settled, status="running", result=None, cost_usd=None, subagents_cost_usd=None)
    [path] = [
        path for path in subagent_sessions_dir(conversation.paths).glob("*.json") if settled.subagent_id in path.name
    ]
    path.write_text(json.dumps({**json.loads(path.read_text()), "child": asdict(stale)}))

    await interrupt_child(stale, config=conversation.config, runtime_paths=conversation.paths, reason="Restarted")

    assert stale.status == "completed"
    assert (stale.cost_usd, stale.subagents_cost_usd) == pytest.approx((3 * _CHILD_USD, _CHILD_USD))
    assert conversation.saved_costs() == pytest.approx({"mid": 3 * _CHILD_USD, "leaf": _CHILD_USD})


# A reply can pause on its own tool after delegation or on the delegation call itself.
type _Pause = Literal["own_tool", "delegation"]
_DEFERRED_ADD = {"calculator": {"defer": True}}


def _approval_config(pause: _Pause) -> Config:
    """Require approval for the leader's calculator or its delegation call."""
    config = _config(jobs=pause == "delegation", mid_tools=[])
    if pause == "own_tool":
        config.agents["leader"].tools = [_DEFERRED_ADD]
    rule = "run_subagent" if pause == "delegation" else "calculate"
    config.tool_approval = ToolApprovalConfig(rules=[ApprovalRuleConfig(match=rule, action="require_approval")])
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize(("pause", "leader_usd"), [("own_tool", "0.0159"), ("delegation", _LEADER_USD)])
async def test_a_reply_resumed_after_an_approval_reports_its_subagent_s_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pause: _Pause,
    leader_usd: str,
) -> None:
    """A reply that waited for an approval reports its subagent's cost, received before the pause or after it."""
    config = _approval_config(pause)
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    runtime = None
    if pause == "delegation":
        pin_background_tool_jobs(config, paths)
        runtime = await tool_job_runtime(paths.storage_root)
        register_background_runtime(paths, runtime)
    own_add = calls(_deferred_call("own-add", "calculate", action="add", a=2, b=3), metrics=_LEADER_REQUEST)
    leader = [
        _delegate("delegate", "mid"),
        *([own_add] if pause == "own_tool" else []),
        answer("Done", _LEADER_REQUEST),
    ]
    ScriptedAgents(
        {
            "leader": ScriptedModel(leader, identity=model_identity(config.models["default"])),
            "mid": ScriptedModel(
                [answer("Mid answer", _CHILD_REQUEST)],
                identity=model_identity(config.models["cheap"]),
            ),
        },
    ).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": _IDENTITY}
    try:
        paused = await respond("leader", "Delegate", **options, run_id="paused")
        assert isinstance(paused, PausedAttempt), paused
        approvals = approval_calls_for(
            paused,
            default_agent="leader",
            toolkit_names={"calculate": "calculator", "run_subagent": "delegate"},
        )
        resumed = await resume(
            approval_executor(config, paths),
            paused,
            approvals,
            agent_name="leader",
            **options,
            decisions={call.tool_call_id: True for call in approvals},
        )
    finally:
        if runtime is not None:
            await runtime.shutdown()

    assert isinstance(resumed, CompletedApprovalRun), resumed
    assert resumed.metadata_content[AI_RUN_METADATA_KEY]["cost"] == {
        "usd": leader_usd,
        "subagents_usd": f"{_CHILD_USD:g}",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["job"], indirect=True)
@pytest.mark.parametrize("revoke", [False, True])
async def test_reply_receives_both_siblings_when_one_needs_approval(
    conversation: _Conversation,
    monkeypatch: pytest.MonkeyPatch,
    revoke: bool,
) -> None:
    """A job's approval and later result do not drop or duplicate its sibling's earlier receipt."""
    with registered_report_tool():
        await conversation.open(
            mid_tools=("report",),
            mid=[calls(tool_call("write_report", "held"), metrics=_CHILD_REQUEST), answer("Mid done", _CHILD_REQUEST)],
            leaf=[answer("Leaf done", _CHILD_REQUEST)],
        )
        conversation.config.agents["leader"].delegate_to.append("leaf")
        runtime = conversation.runtime
        assert runtime is not None
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        batch = calls(
            tool_call("run_subagent", "held-job", agent_name="mid", task="Write"),
            tool_call("run_subagent", "early-job", agent_name="leaf", task="Read"),
            metrics=_LEADER_REQUEST,
        )
        async with asyncio.timeout(JOB_TEST_TIMEOUT), asyncio.TaskGroup() as tasks:
            replying = tasks.create_task(conversation.reply(batch, answer("Done", _LEADER_REQUEST)))
            await cards.posted.wait()
            [sibling] = [job for job in runtime.retained_jobs() if job.tool_name == "leaf"]
            await wait_for_status(runtime, sibling.job_id, "completed")
            if revoke:
                conversation.config.agents["leader"].delegate_to.remove("mid")
            cards.decision.set_result(BackgroundApprovalDecision("approved", None))

    mid_requests = 1 if revoke else 2
    assert conversation.saved_costs() == pytest.approx({"mid": mid_requests * _CHILD_USD, "leaf": _CHILD_USD})
    assert replying.result()["cost"] == {"usd": _LEADER_USD, "subagents_usd": f"{(mid_requests + 1) * _CHILD_USD:g}"}
    leader = conversation.agents.models["leader"]
    assert isinstance(leader, ScriptedModel)
    answers = {msg.tool_call_id: str(msg.content) for msg in leader.requests[-1].messages if msg.role == "tool"}
    assert "Leaf done" in answers["early-job"]
    assert ("Cannot delegate" if revoke else "Mid done") in answers["held-job"]


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["job"], indirect=True)
async def test_cancelled_child_job_keeps_its_own_cost(
    conversation: _Conversation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a child waiting for approval never stamps the caller's received spend on it."""
    with registered_report_tool():
        await conversation.open(
            mid_tools=("report",),
            mid=[calls(tool_call("write_report", "held"), metrics=_CHILD_REQUEST)],
        )
        runtime = conversation.runtime
        assert runtime is not None
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        await conversation.reply(_delegate("delegate", "mid", background_after=0), answer("Started", _LEADER_REQUEST))
        [job] = runtime.retained_jobs()
        await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
        [before] = conversation.saved_children()
        assert before.cost_usd == pytest.approx(_CHILD_USD)
        try:
            with receiving_subagent_cost(SubagentCost({"other": 0.5})):
                cancelled = await runtime.cancel(job.job_id, owner=_IDENTITY, depth=0, drain=True)
        finally:
            cards.decision.cancel()
    assert cancelled.status == "cancelled"
    run = await read_child_run(before, conversation.config, conversation.paths)
    assert run is not None
    assert (run.metadata or {}).get(SUBAGENT_COST_RUN_METADATA_KEY) is None
    assert conversation.saved_costs() == {"mid": pytest.approx(_CHILD_USD)}


@pytest.mark.asyncio
async def test_a_team_reply_resumed_after_its_members_approval_keeps_the_subagent_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team can resume its member's own approval without dropping a received subagent receipt."""
    config = _approval_config("own_tool")
    config.teams = {"squad": TeamConfig(display_name="Squad", role="Delegates.", agents=["leader"], mode="coordinate")}
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    priced = model_identity(config.models["default"])
    ScriptedAgents(
        {
            "leader": ScriptedModel(
                [
                    _delegate("delegate", "mid"),
                    calls(_deferred_call("own-add", "calculate", action="add", a=2, b=3)),
                    answer("Member done"),
                ],
                identity=priced,
            ),
            "mid": ScriptedModel(
                [answer("Mid answer", _CHILD_REQUEST)],
                identity=model_identity(config.models["cheap"]),
            ),
        },
        team=ScriptedModel(
            [
                calls(tool_call("delegate_task_to_member", "member", member_id="leader", task="Delegate")),
                answer("Team done", _LEADER_REQUEST),
            ],
            identity=priced,
        ),
    ).install(monkeypatch)
    identity = replace(_IDENTITY, agent_name="squad")
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    paused = await respond_team("squad", "Delegate", **options, run_id="paused")
    assert isinstance(paused, PausedAttempt), paused
    approvals = approval_calls_for(paused, default_agent="leader", toolkit_names={"calculate": "calculator"})
    resumed = await resume_team(
        "squad",
        paused,
        approvals,
        **options,
        decisions={call.tool_call_id: True for call in approvals},
    )
    assert isinstance(resumed, CompletedApprovalRun), resumed
    assert resumed.metadata_content[AI_RUN_METADATA_KEY]["cost"]["subagents_usd"] == f"{_CHILD_USD:g}"


@pytest.mark.asyncio
@pytest.mark.parametrize("job_approval", [False, True], ids=["inline", "child-job-approval"])
async def test_a_team_reply_reports_what_its_members_subagents_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    job_approval: bool,
) -> None:
    """A team reply whose member ran a subagent reports that subagent's cost beside the team's own."""
    config = _config(jobs=job_approval, mid_tools=["report"] if job_approval else [])
    config.teams = {"squad": TeamConfig(display_name="Squad", role="Delegates.", agents=["leader"], mode="coordinate")}
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    priced = model_identity(config.models["default"])
    ScriptedAgents(
        {
            "leader": ScriptedModel(
                [_delegate("delegate", "mid"), answer("Member done", _LEADER_REQUEST)],
                identity=priced,
            ),
            "mid": ScriptedModel(
                [
                    *([calls(tool_call("write_report", "held"), metrics=_CHILD_REQUEST)] if job_approval else []),
                    answer("Mid answer", _CHILD_REQUEST),
                ],
                identity=model_identity(config.models["cheap"]),
            ),
        },
        team=ScriptedModel(
            [
                calls(tool_call("delegate_task_to_member", "member", member_id="leader", task="Delegate")),
                answer("Team done"),
            ],
            identity=priced,
        ),
    ).install(monkeypatch)
    identity = replace(_IDENTITY, agent_name="squad")
    orchestrator = team_orchestrator(config, paths)
    orchestrator.running_entity_names = lambda: frozenset({"leader"})
    spec = TeamTurnSpec(
        agent_names=["leader"],
        mode=TeamMode.COORDINATE,
        orchestrator=orchestrator,
        member_model_names=team_member_models(config, paths, "squad", ["leader"], room_id=identity.room_id),
        configured_team_name="squad",
    )
    ctx = replace(
        make_turn_context(
            "squad",
            session_id=identity.session_id,
            room_id=identity.room_id,
            requester_id=identity.requester_id,
        ),
        prompt="Delegate",
        execution_identity=identity,
    )
    collected: dict[str, Any] = {}
    context = _delegate_runtime_context(config, paths, execution_identity=identity, agent_name="squad")

    async def reply() -> None:
        with tool_runtime_context(context):
            await collect_team_reply(spec, ctx, sinks=TurnSinks(run_metadata_collector=collected))

    if job_approval:
        with registered_report_tool():
            pin_background_tool_jobs(config, paths)
            runtime = await tool_job_runtime(paths.storage_root)
            register_background_runtime(paths, runtime)
            cards = JobApprovalCards(asyncio.get_running_loop().create_future(), runtime.journal)
            monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
            try:
                async with asyncio.timeout(JOB_TEST_TIMEOUT), asyncio.TaskGroup() as tasks:
                    tasks.create_task(reply())
                    await cards.posted.wait()
                    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
            finally:
                await runtime.shutdown()
    else:
        await asyncio.wait_for(reply(), JOB_TEST_TIMEOUT)

    assert collected[AI_RUN_METADATA_KEY]["cost"] == {
        "usd": _LEADER_USD,
        "subagents_usd": f"{_CHILD_USD * (2 if job_approval else 1):g}",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", ["direct"], indirect=True)
async def test_a_reply_without_subagents_reports_only_its_own_cost(conversation: _Conversation) -> None:
    """A reply that ran no subagent has no subagent cost."""
    await conversation.open()

    metadata = await conversation.reply(answer("Hello", _LEADER_REQUEST))

    assert metadata["cost"] == {"usd": "0.0053"}


def test_a_child_snapshot_keeps_its_cost_and_one_saved_without_it_reads_as_unknown() -> None:
    """A child's cost survives its saved snapshot, and a child saved before it had one reads as of unknown cost."""
    child = DelegationChild(
        delegation_id="d1",
        parent_tool_call_id="call",
        caller_agent_name="leader",
        child_agent_name="mid",
        task="Do the work",
        session_id="s1",
        run_id="r1",
        model_name="cheap",
        depth=1,
        execution_identity={},
        subagent_id="d1",
        agent_mode="standard",
        requested_model_name="cheap",
        persona=None,
        cost_usd=0.25,
        own_cost_unknown=True,
        subagents_cost_usd=0.125,
    )
    snapshot = asdict(child)

    assert DelegationChild.from_dict(snapshot) == child
    del snapshot["cost_usd"], snapshot["subagents_cost_usd"], snapshot["own_cost_unknown"]
    legacy = DelegationChild.from_dict(snapshot)
    assert not legacy.own_cost_unknown
    assert (legacy.cost_usd, legacy.subagents_cost_usd) == (None, None)


@pytest.mark.parametrize(("stored", "usd"), [(0.25, 0.25), (1, 1.0), (True, None), ("0.25", None)])
def test_a_resumed_turn_goes_on_from_the_stored_cost_of_any_number(stored: object, usd: float | None) -> None:
    """A stored cost reads back as a number however JSON spelled it; anything else reads as unknown."""
    assert SubagentCost(stored_receipts({SUBAGENT_COST_RUN_METADATA_KEY: stored})).usd == usd
