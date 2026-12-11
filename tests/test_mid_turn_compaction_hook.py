"""What the mid-turn compaction hook changes for the rest of a run on the owned loop."""

from __future__ import annotations

from dataclasses import replace
from html import unescape
from time import monotonic, time
from typing import TYPE_CHECKING

import pytest

from mindroom import run_telemetry
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks, LoopState, SendRequest
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.tools import PreparedTools
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_run_metadata import with_prior_usage
from mindroom.budgets.run_budget import RunCostBudget, WallTimeBudget, run_cost_budget_scope, wall_time_budget_scope
from mindroom.config.models import CompactionConfig, ModelConfig, ModelPricing, ModelPricingTier
from mindroom.delegation.cost import SubagentCost, receive_subagent_cost, receiving_subagent_cost
from mindroom.history import context_gauge as gauge_module
from mindroom.history import mid_turn_compaction
from mindroom.history.context_gauge import context_gauge
from mindroom.history.conversation_text import own_thread_message
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.request_size import RequestSize, RequestSizer
from mindroom.history.summary_message import is_compaction_summary
from mindroom.history.types import HistoryScope, ResolvedReplayPlan
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.errors import ContextWindowExceeded, ModelSafeguardRefusal
from mindroom.llm.messages import CONTEXT_GAUGE_KEY, Message, is_context_gauge_message
from mindroom.llm.provider import DeferredTools, ModelRequest, NativeCompactionReplay, TokenCounter, TurnCompleted
from mindroom.llm.runs import RunRecord, TeamRunRecord
from mindroom.llm.usage import MessageMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.providers import registry as provider_registry
from mindroom.providers.identity import model_identity
from mindroom.providers.openai.responses_wire import ResponsesWire, request_replay, responses_request_kwargs
from mindroom.providers.openai.settings import ResponsesSettings
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.run_storage import RunStorage
from mindroom.run_telemetry import project_run_telemetry
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import live_config_context
from tests.agent_loop.helpers import collect, context, spec, toolkit
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.history_helpers import (
    BIG_TOOL,
    TEST_AGENT_SCOPE,
    _completed_run,
    _make_config,
    _session,
    record_native_checkpoint,
)
from tests.providers.openai_family_support import responses_adapter
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.agent_loop.model_loop import BeforeRequestHook, RequestDecision
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.summarizer import Summarizer, SummaryModel
    from mindroom.history.types import HistoryPreparationInputs
    from mindroom.llm.provider import ModelProvider, StreamEvent
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_NATIVE = NativeCompactionReplay(route="test-route", threshold=2000)
_RESPONSES_WIRE = ResponsesWire(route="openai", store=True, explicit_breakpoint=False, default_instructions="")


def probe() -> str:
    """Return one tool result larger than the replay window."""
    return "r" * 40_000


@pytest.mark.asyncio
@pytest.mark.parametrize("summary_fails", [False, True])
async def test_a_text_fallback_on_a_native_route_stops_asking_the_provider_to_compact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_fails: bool,
) -> None:
    """Once the provider's compaction left a request over the window, later requests of the run run without it.

    On the Responses wire that means no ``context_management`` and the route's own storage setting again; a failed
    fallback changes nothing, so the provider keeps compacting.
    """
    config, runtime_paths = _small_window_config(tmp_path)

    install_model_providers(monkeypatch, {"summary": summary_model()})

    async def summarize(summarizer: Summarizer, *_args: object, **_kwargs: object) -> tuple[str, SummaryModel]:
        if summary_fails:
            msg = "summary model unavailable"
            raise RuntimeError(msg)
        return "SUMMARY", summarizer.model

    monkeypatch.setattr(mid_turn_compaction, "summarize_runs", summarize)
    model = ScriptedModel([calls(tool_call("probe", "call_1")), answer("done")])
    hook = _run_local_hook(config, runtime_paths, model)

    _, record = await collect(
        run_agent(
            spec(model, toolkit(probe)),
            [Message(role="user", content="Do the task")],
            ctx=context(),
            hooks=LoopHooks(before_request=(hook,)),
            request_template=ModelRequest(messages=(), native_compaction=_NATIVE),
            persist=None,
        ),
    )

    assert record.content == "done"
    first, second = model.requests
    assert first.native_compaction == _NATIVE
    first_body = _responses_body(first)
    assert first_body["context_management"] == [{"type": "compaction", "compact_threshold": 2000}]
    assert first_body["store"] is False
    second_body = _responses_body(second)
    if summary_fails:
        assert second.native_compaction == _NATIVE
        assert second_body["context_management"] == first_body["context_management"]
        assert second_body["store"] is False
        assert not any(is_compaction_summary(message) for message in second.messages)
    else:
        assert second.native_compaction is None
        assert "context_management" not in second_body
        assert second_body["store"] is True
        assert is_compaction_summary(second.messages[-1])


@pytest.mark.asyncio
async def test_a_later_loop_of_the_run_sizes_and_falls_back_by_its_own_request_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team leader's continuation reuses the turn's hook with the turn's native settings; a fold there turns them off.

    The hook reads the provider's compaction from the request it is about to send, so a fallback in an earlier loop
    of the run cannot leave the hook compacting as text while the continuation's requests still ask the provider to.
    """
    config, runtime_paths = _small_window_config(tmp_path)

    install_model_providers(monkeypatch, {"summary": summary_model("SUMMARY")})
    model = ScriptedModel(
        [calls(tool_call("probe", "call_1")), answer("paused"), calls(tool_call("probe", "call_2")), answer("done")],
    )
    hook = _run_local_hook(config, runtime_paths, model)

    for prompt in ("Do the task", "Continue the task"):
        await collect(
            run_agent(
                spec(model, toolkit(probe)),
                [Message(role="user", content=prompt)],
                ctx=context(),
                hooks=LoopHooks(before_request=(hook,)),
                request_template=ModelRequest(messages=(), native_compaction=_NATIVE),
                persist=None,
            ),
        )

    assert [request.native_compaction for request in model.requests] == [_NATIVE, None, _NATIVE, None]
    assert [is_compaction_summary(request.messages[-1]) for request in model.requests] == [False, True, False, True]


def _responses_body(request: ModelRequest) -> dict[str, object]:
    """Return the request body the Responses wire sends for ``request`` on a route that stores responses."""
    kwargs = responses_request_kwargs(
        model_id="test-model",
        request=request,
        settings=ResponsesSettings(),
        wire=_RESPONSES_WIRE,
        provider="OpenAI Responses",
    )
    return {**kwargs, **kwargs.get("extra_body", {})}


def _small_window_config(tmp_path: Path) -> tuple[Config, RuntimePaths]:
    return _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(model="summary", reserve_tokens=500),
        models={
            "default": ModelConfig(provider="openai", id="test-model", context_window=4000),
            "summary": ModelConfig(provider="openai", id="summary-model", context_window=100_000),
        },
    )


def _run_local_hook(
    config: Config,
    runtime_paths: RuntimePaths,
    model: ModelProvider,
    *,
    scope: HistoryScope = TEST_AGENT_SCOPE,
) -> BeforeRequestHook:
    return mid_turn_compaction_hook(
        config=config,
        runtime_paths=runtime_paths,
        scope=scope,
        model_name="default",
        model=model,
        history_settings=config.resolve_scope("test_agent").history_settings,
        storage=None,
        replay_plan=None,
        prompt_id=None,
        lifecycle=None,
        turn_recorder=None,
    )


def _reloaded_compaction_config(config: Config, change: str) -> Config:
    reloaded = config.model_copy(deep=True)
    if change == "remove-alias":
        del reloaded.models["local"]
        return reloaded
    if change == "retag-active":
        reloaded.models["local"].tags = ["local"]
        return reloaded
    if change in {"replace-without-window", "inherit-runtime-window"}:
        reloaded.models["local"].context_window = None
    else:
        reloaded.models["local"].context_window = (
            48_000 if change in {"local-fold", "scoped-fold", "explicit-window"} else 8_000
        )
    if change not in {"explicit-window", "inherit-runtime-window"}:
        reloaded.models["local"].id = "new-primary"
    reloaded.models["backup"].id = "new-backup"
    if change == "disable":
        reloaded.defaults.compaction = CompactionConfig(enabled=False, reserve_tokens=500)
    if change == "ad-hoc-team":
        reloaded.models["emergency"] = ModelConfig(provider="openai", id="team-backup", context_window=48_000)
        reloaded.defaults.compaction = CompactionConfig(reserve_tokens=500, fallback_model="emergency")
    if change.startswith("deny-"):
        reloaded.agents["test_agent"].allow_ai_tags = ["local"]
    return reloaded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "local-fold",
        "scoped-fold",
        "enable",
        "disable",
        "remove-alias",
        "explicit-window",
        "replace-without-window",
        "inherit-runtime-window",
        "retag-active",
        "ad-hoc-team",
        "deny-local-fold",
        "deny-scoped-fold",
    ],
)
async def test_mid_turn_fold_resolves_the_reloaded_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Reload during a tool call, before the next request needs a fold."""
    window = {
        "enable": None,
        "explicit-window": 48_000,
        "inherit-runtime-window": None,
        "retag-active": None,
    }.get(change, 8_000)
    uses_pinned_window = change in {"explicit-window", "inherit-runtime-window", "retag-active"}
    compaction = CompactionConfig(
        reserve_tokens=500,
        fallback_model="backup",
        replay_window_tokens=8_000 if change == "enable" else None,
    )
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=compaction,
        models={
            "default": ModelConfig(provider="openai", id="reply"),
            "local": ModelConfig(provider="openai", id="old-primary", context_window=window, tags=["cloud"]),
            "backup": ModelConfig(provider="openai", id="old-backup", context_window=48_000),
        },
    )
    reloaded = _reloaded_compaction_config(config, change)
    current = config

    def reload_config() -> str:
        """Publish the new config and produce a tool result large enough to fold."""
        nonlocal current
        current = reloaded
        return probe()

    refused = ModelSafeguardRefusal(provider="fake", usage=MessageMetrics())
    primary, backup = summary_model(refused), summary_model(default="BACKUP SUMMARY")
    built: list[str] = []

    def build_adapter(
        model_config: ModelConfig,
        _config: Config,
        _paths: RuntimePaths,
        *,
        execution_identity: ToolExecutionIdentity | None,
    ) -> ModelProvider:
        assert execution_identity is None
        built.append(model_config.id)
        return primary if model_config.id.endswith("primary") else backup

    monkeypatch.setattr(provider_registry, "_build_adapter", build_adapter)
    model = ScriptedModel([calls(tool_call("reload_config", "reload")), answer("done")])
    scope = replace(TEST_AGENT_SCOPE, scope_id="synthetic") if change == "explicit-window" else TEST_AGENT_SCOPE
    if change == "ad-hoc-team":
        scope = HistoryScope(kind="team", scope_id="ad-hoc")
    settings = config.resolve_scope(None if change == "ad-hoc-team" else "test_agent").history_settings
    inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=settings,
        active_model_name="local",
        active_context_window=8_000 if uses_pinned_window else None,
    )
    storage = replay = None
    if change in {"scoped-fold", "deny-scoped-fold"}:
        store = create_session_storage("test_agent", config, paths, execution_identity=None)
        storage = RunStorage(store=store, session=_session("session-1"), scope=scope)
        replay = ResolvedReplayPlan(mode="configured", estimated_tokens=0, add_history_to_context=True)
    hook = mid_turn_compaction_hook(
        config=config,
        runtime_paths=paths,
        scope=scope,
        model_name="local",
        model=model,
        history_settings=settings,
        storage=storage,
        replay_plan=replay,
        prompt_id=None,
        lifecycle=None,
        turn_recorder=None,
        inputs=inputs,
    )
    with live_config_context(lambda: current), agent_ai_policy_scope(config, "test_agent"):
        _, record = await collect(
            run_agent(
                spec(model, toolkit(reload_config)),
                [Message(role="user", content="Do the task")],
                ctx=context(),
                hooks=LoopHooks(before_request=(hook,)),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )

    summaries = [message.content for message in model.requests[1].messages if is_compaction_summary(message)]
    assert record.content == "done"
    if change in {"disable", "remove-alias", "replace-without-window"} or change.startswith("deny-"):
        assert not built
        assert not summaries
    else:
        assert built == [
            "old-primary" if uses_pinned_window else "new-primary",
            {"ad-hoc-team": "team-backup", "retag-active": "old-backup"}.get(change, "new-backup"),
        ]
        assert len(primary.requests) == 1
        assert backup.requests
        assert "BACKUP SUMMARY" in str(summaries)


@pytest.mark.asyncio
async def test_failed_automatic_compaction_retries_after_config_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed fold is not retried until the operator reloads the repaired summary route."""
    config, paths = _small_window_config(tmp_path)
    reloaded = config.model_copy(deep=True)
    reloaded.models["summary"].id = "repaired-summary"
    current = config

    def reload_config() -> str:
        """Publish a working summary route after another request on the broken config."""
        nonlocal current
        current = reloaded
        return "Reloaded."

    broken = summary_model(RuntimeError("summary model unavailable"), default=None)
    repaired = summary_model(default="REPAIRED SUMMARY")
    summaries = {config.models["summary"].id: broken, "repaired-summary": repaired}

    def build_provider(cfg: Config, _paths: RuntimePaths, name: str) -> ModelProvider:
        return summaries[cfg.models[name].id]

    monkeypatch.setattr(provider_registry, "build_model_provider", build_provider)
    model = ScriptedModel(
        [
            calls(tool_call("probe", "first")),
            calls(tool_call("probe", "second")),
            calls(tool_call("reload_config", "reload")),
            answer("Done."),
        ],
    )
    hook = _run_local_hook(config, paths, model)
    with live_config_context(lambda: current):
        _, record = await collect(
            run_agent(
                spec(model, toolkit(probe, reload_config)),
                [Message(role="user", content="Do the task")],
                ctx=context(),
                hooks=LoopHooks(before_request=(hook,)),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )

    assert record.content == "Done."
    assert len(broken.requests) == 1
    assert len(repaired.requests) == 1
    assert not any(is_compaction_summary(message) for request in model.requests[:-1] for message in request.messages)
    [summary] = [message for message in model.requests[-1].messages if is_compaction_summary(message)]
    assert "REPAIRED SUMMARY" in summary.get_content_string()


def test_mid_turn_reload_preserves_unknown_reply_window(tmp_path: Path) -> None:
    """A replacement reply route's declared window cannot shrink the pinned provider's replay budget."""
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(model="summary", replay_window_tokens=32_000, reserve_tokens=500),
        models={
            "default": ModelConfig(provider="openai", id="reply"),
            "summary": ModelConfig(provider="openai", id="summary", context_window=48_000),
        },
    )
    compaction = mid_turn_compaction._MidTurnCompaction(
        config=config,
        runtime_paths=paths,
        scope=TEST_AGENT_SCOPE,
        model=ScriptedModel([]),
        model_name="default",
        initial_inputs=resolve_history_preparation_inputs(
            config=config,
            history_settings=config.resolve_scope("test_agent").history_settings,
            active_model_name="default",
        ),
        storage=None,
        replay_plan=None,
        prompt_id=None,
        lifecycle=None,
        turn_recorder=None,
        allow_tool_output_pruning=False,
        pruned_tool_output_version=0,
    )
    reloaded = config.model_copy(deep=True)
    reloaded.models["default"] = ModelConfig(provider="openai", id="smaller-reply", context_window=8_000)
    reloaded.models["summary"].context_window = 16_000

    with live_config_context(lambda: reloaded):
        inputs, policy = compaction.resolve_live()

    assert policy is not None
    assert policy.config is reloaded
    plan = inputs.execution_plan
    assert plan.active_context_window is None
    assert plan.replay_window_tokens == 32_000
    assert plan.limit_tokens == plan.fit_limit_tokens == 31_500
    assert plan.compaction_context_window == 16_000


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint", ["active", "foreign", "stripped"])
async def test_gauge_rearms_only_when_a_responses_checkpoint_replaces_the_old_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: str,
) -> None:
    """The new notice extends canonical history, but only it reaches the model after an active checkpoint."""
    config, paths = _make_config(
        tmp_path,
        context_window=48_000,
        defaults_compaction=CompactionConfig(threshold_tokens=20_000, reserve_tokens=500),
    )
    native = replace(_NATIVE, threshold=20_000)
    settings = replace(native, route="foreign") if checkpoint == "foreign" else native
    first_turn = calls(tool_call("probe", "call-1"))
    completed = first_turn[-1]
    assert isinstance(completed, TurnCompleted)
    record_native_checkpoint(completed.message, [{"type": "compaction", "encrypted_content": "checkpoint"}], settings)
    model = ScriptedModel([first_turn, answer("done")])

    def size(_self: RequestSizer, _request: ModelRequest, **_kwargs: object) -> RequestSize:
        return RequestSize(12_000, reported=False)

    monkeypatch.setattr(RequestSizer, "size", size)
    _, record = await collect(
        run_agent(
            spec(model, toolkit(probe)),
            [Message(role="user", content="Do the task")],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),)),
            request_template=ModelRequest(
                messages=(),
                native_compaction=native,
                strip_encrypted_replay=checkpoint == "stripped",
            ),
            persist=None,
        ),
    )

    assert record.content == "done"
    first, second = model.requests
    old = first.messages[-1]
    assert is_context_gauge_message(old)
    assert second.messages[: len(first.messages)] == first.messages
    replay = request_replay(_RESPONSES_WIRE, second)
    [active] = [message for message in replay.history if is_context_gauge_message(message)]
    assert (active.id != old.id) == (checkpoint == "active")


@pytest.mark.asyncio
@pytest.mark.parametrize(("active", "notice_after"), [(True, False), (True, True), (False, False)])
async def test_omitted_gauge_suppresses_a_new_notice_only_after_the_active_native_checkpoint(
    *,
    active: bool,
    notice_after: bool,
) -> None:
    """Loaded messages only count after the checkpoint the request actually replays."""
    old = runtime_enrichment_message(key=CONTEXT_GAUGE_KEY, text="Prior gauge", event="notice")
    checkpoint = Message(role="assistant", content="Checkpoint answer")
    record_native_checkpoint(checkpoint, [{"type": "compaction", "encrypted_content": "state"}], _NATIVE)
    stored = [checkpoint, old] if notice_after else [old, checkpoint]
    session = _session("session", runs=[_completed_run("prior", messages=stored)])
    request = ModelRequest(
        messages=(replace(checkpoint, from_history=True), Message(role="user", content="Continue")),
        native_compaction=_NATIVE,
        strip_encrypted_replay=not active,
    )

    notice = await context_gauge(
        request,
        RequestSize(1200, reported=False),
        ScriptedModel([]),
        warn_trigger=2000,
        fold_trigger=4000,
        limit=4000,
        session=session,
    )
    assert (notice is not None) == (active and not notice_after)


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [True, False], ids=["anchor", "no-anchor"])
async def test_auto_disabled_meter_requires_an_anchor_and_reports_the_budget_counter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reported: bool,
) -> None:
    """Only the fourth request tries anchoring; if it can, the meter shows the tool admission counter."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(enabled=False))
    configured = config.models["default"]
    configured.pricing = ModelPricing(input=10, output=0)
    metrics = usage(1000, 1) if reported else None
    turns = [calls(tool_call("probe", f"call-{i}"), metrics=metrics) for i in range(3)]
    model = ScriptedModel([*turns, answer("done")], identity=model_identity(configured))
    sized_steps = []
    size_from_anchor = RequestSizer.size_from_anchor

    def anchor(sizer: RequestSizer, request: ModelRequest) -> RequestSize | None:
        sized_steps.append(sum(m.role == "assistant" for m in request.messages) + 1)
        return size_from_anchor(sizer, request)

    def full_size(*_args: object) -> RequestSize:
        pytest.fail("disabled compaction cannot size the whole request")

    async def seed_telemetry(state: LoopState) -> RequestDecision:
        if state.request_index == 3:
            # The three recorded entries include one uncounted refusal; four nested calls count too.
            state.record.uncounted_tool_calls = 1
            state.record.nested_tool_calls = 4
        started = state.started_monotonic
        assert started is not None
        monkeypatch.setattr(run_telemetry, "monotonic", lambda: started + 2)
        return SendRequest()

    monkeypatch.setattr(RequestSizer, "size", full_size)
    monkeypatch.setattr(RequestSizer, "size_from_anchor", anchor)
    await collect(
        run_agent(
            spec(model, toolkit(probe), max_tool_calls_per_turn=10),
            [Message(role="user", content="Do the task")],
            ctx=context(),
            hooks=LoopHooks(before_request=(seed_telemetry, _run_local_hook(config, paths, model))),
            persist=None,
            request_template=EMPTY_REQUEST,
            metadata=with_prior_usage(None, {"previous-model": RunMetrics(duration=600.0)}),
        ),
    )

    assert sized_steps == [4]
    final = model.requests[-1].messages
    assert final[: len(model.requests[-2].messages)] == model.requests[-2].messages
    assert is_context_gauge_message(final[-1]) == reported
    if not reported:
        assert final[-1].role == "tool"
        return
    text = final[-1].get_content_string()
    assert "[meter] ctx " in text
    assert " | step 4, 6/10 tools | 10m | $0.03" in text
    assert "(lim " not in text


@pytest.mark.asyncio
async def test_anchor_only_meter_sees_a_large_tool_result_cross_the_pricing_cliff(tmp_path: Path) -> None:
    """Price warnings still track fresh tool output without auto-compaction."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(enabled=False))
    configured = config.models["default"]
    configured.pricing = ModelPricing(
        input=1,
        output=1,
        tiers=[ModelPricingTier(above_input_tokens=2000, input=5, output=5)],
    )
    model = ScriptedModel(
        [
            calls(tool_call("small_probe", "small"), metrics=usage(1700, 1)),
            calls(tool_call("probe", "large"), metrics=usage(1800, 1)),
            answer("Done."),
        ],
        identity=model_identity(configured),
    )
    await collect(
        run_agent(
            spec(model, toolkit(small_probe, probe)),
            [Message(role="user", content="Try it.")],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),)),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    _, near, crossed = model.requests
    assert "near >2k (5x)" in unescape(near.messages[-1].get_content_string())
    assert "tier >2k (5x)" in unescape(crossed.messages[-1].get_content_string())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mail_length", "expected_marker"),
    [(1600, "near"), (1900, None), (2000, None), (2400, "tier")],
    ids=["both-fit", "only-meter-crosses", "exact-cliff-without-meter", "mail-crosses"],
)
async def test_pricing_meter_respects_the_optional_input_in_the_final_request(
    tmp_path: Path,
    mail_length: int,
    expected_marker: str | None,
) -> None:
    """The optional tail goes out first in priority; only the sent messages enter replay."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(threshold_tokens=30_000))
    configured = config.models["default"]
    model = ScriptedModel(
        [answer("Done.")],
        identity=model_identity(configured),
        token_counter=TokenCounter(estimate=len),
    )
    prompt = Message(role="user", content="p" * 12_000)
    mail = Message(role="user", content="m" * mail_length)
    exact_mail = replace(mail, content="m" * 2000)
    cliff = model.request_tokens(ModelRequest(messages=(prompt, exact_mail)))
    configured.pricing = ModelPricing(
        input=1,
        output=1,
        tiers=[ModelPricingTier(above_input_tokens=cliff, input=5, output=5)],
    )

    async def optional_input(_state: LoopState) -> Message:
        return mail

    _, record = await collect(
        run_agent(
            replace(spec(model), system_messages=()),
            [prompt],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),), optional_input=optional_input),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )

    (sent,) = model.requests
    assert sent.optional_tail_id == mail.id
    assert sent.messages[-1] == mail
    assert (model.request_tokens(sent) > cliff) == (mail_length > 2000)
    assert [message.id for message in record.messages[:-1]] == [message.id for message in sent.messages]
    meters = [message for message in sent.messages if is_context_gauge_message(message)]
    if expected_marker is None:
        assert meters == []
    else:
        (meter,) = meters
        assert f" | {expected_marker} >" in unescape(meter.get_content_string())


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_tokens", [13_500, 14_000], ids=["meter-fits-retry", "retry-at-cliff"])
async def test_pricing_meter_respects_the_retry_without_optional_input(tmp_path: Path, prompt_tokens: int) -> None:
    """Rejecting optional input must not make the meter alone push the retry into a higher pricing tier."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(threshold_tokens=30_000))
    configured = config.models["default"]
    cliff = 14_000
    configured.pricing = ModelPricing(
        input=1,
        output=1,
        tiers=[ModelPricingTier(above_input_tokens=cliff, input=5, output=5)],
    )
    prompt = Message(role="user", content="p" * prompt_tokens)
    mail = Message(role="user", content="m" * 2000)

    async def optional_input(_state: LoopState) -> Message:
        return mail

    async def reject_mail() -> None:
        msg = "Request too large"
        raise ContextWindowExceeded(msg, provider="scripted")

    model = ScriptedModel(
        [[Await(reject_mail)], answer("Done.")],
        identity=model_identity(configured),
        token_counter=TokenCounter(estimate=len),
    )
    _, record = await collect(
        run_agent(
            replace(spec(model), system_messages=()),
            [prompt],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),), optional_input=optional_input),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )

    attempted, retried = model.requests
    assert attempted.optional_tail_id == mail.id
    assert attempted.messages[-1] == mail
    assert model.request_tokens(attempted) > cliff
    assert retried == attempted.without_optional_tail()
    assert model.request_tokens(retried) <= cliff
    assert any(is_context_gauge_message(message) for message in retried.messages) == (prompt_tokens < cliff)
    assert [message.id for message in record.messages[:-1]] == [message.id for message in retried.messages]


@pytest.mark.asyncio
async def test_periodic_meter_clock_starts_before_a_long_metered_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A metered stream taking over two minutes makes the next eligible request due."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(enabled=False))
    start, wall_start = monotonic(), time()
    elapsed = 0
    monkeypatch.setattr(mid_turn_compaction, "monotonic", lambda: start + elapsed)
    monkeypatch.setattr(gauge_module, "time", lambda: wall_start + elapsed)
    emitted = []

    async def observe_before_send(state: LoopState) -> RequestDecision:
        emitted[:] = [message for message in state.messages if is_context_gauge_message(message)]
        return SendRequest()

    async def long_stream() -> None:
        # The clock starts at emission, and the notice is already part of the live replay during the send.
        assert emitted == [model.requests[-1].messages[-1]]
        nonlocal elapsed
        elapsed += 121

    metrics = usage(1000, 1)
    tool_turns = [calls(tool_call("small_probe", f"call-{i}"), metrics=metrics) for i in range(4)]
    model = ScriptedModel(
        [*tool_turns[:3], [Await(long_stream), *tool_turns[3]], answer("Done.")],
        identity=model_identity(config.models["default"]),
    )
    await collect(
        run_agent(
            spec(model, toolkit(small_probe)),
            [Message(role="user", content="Try it.")],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model), observe_before_send)),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert [sum(is_context_gauge_message(message) for message in request.messages) for request in model.requests] == [
        0,
        0,
        0,
        1,
        2,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("leader", [True, False], ids=["leader", "member"])
async def test_meter_spend_follows_the_run_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    leader: bool,
) -> None:
    """Leader spend includes member usage and live receipts; a member sees only its own spend."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(threshold_tokens=20_000))
    configured = config.models["default"]
    configured.pricing = ModelPricing(input=10, output=0)
    model = ScriptedModel([], identity=model_identity(configured))
    member_tokens = TokenCounts(input_tokens=9000)
    member = RunRecord(
        run_id="member",
        metrics=RunMetrics(tokens=member_tokens),
        provider_calls=[
            ProviderCall(
                provider_attempt_id="member-call",
                provider=model.identity.provider,
                model_id=model.identity.id,
                started_at=0,
                duration_ms=1,
                outcome="completed",
                tokens=member_tokens,
            ),
        ],
    )
    team = TeamRunRecord(
        run_id="team",
        team_id="team",
        model=model.identity.id,
        model_provider=model.identity.provider,
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=1000)),
        ended_member_runs=[member],
    )
    team_scope = HistoryScope(kind="team", scope_id="team")
    state = LoopState(
        messages=[Message(role="user", content="Continue")],
        offered=PreparedTools(functions={}),
        tools=(),
        run=replace(context(), history_scope=team_scope),
        record=team if leader else member,
        request_index=0,
        request_template=EMPTY_REQUEST,
    )
    monkeypatch.setattr(RequestSizer, "size", lambda *_args: RequestSize(12_000, reported=False))
    hook = _run_local_hook(config, paths, model, scope=team_scope if leader else TEST_AGENT_SCOPE)
    outer = RunCostBudget(3.5)
    outer.record_observed_total_usd(3.4)
    send = outer.for_send(0.4 if leader else 0.05, 1)
    send.record_spend("recent", 0.02, is_child=False)
    with (
        receiving_subagent_cost(SubagentCost()),
        run_cost_budget_scope(send),
        wall_time_budget_scope(WallTimeBudget(monotonic() + 3600, 7200)),
    ):
        receive_subagent_cost("known", 0.05)
        receive_subagent_cost("unpriced", None)
        await hook(state)
        text = state.messages[-1].get_content_string()
        if not leader:
            assert " | time 0s/120m 0% (120m left) | cost $0.02/$0.05 40% ($0.03 left; self $0.02," in text
            return
        terminal = project_run_telemetry(
            team,
            config,
            model_name="default",
            budget_fallback_from=None,
            include_subagents=True,
        )
    assert " | cost $3.40/$3.50 97% ($0.10 left; self $0.02," in text
    assert "unattributed $3.38)" in text
    assert terminal.cost_usd is not None
    assert f"{terminal.cost_usd:.2f}" == "0.10"
    assert terminal.cost_unknown
    assert [call.provider_attempt_id for call in terminal.provider_calls] == ["member-call"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [9000, 9499], ids=["fits", "no-headroom"])
async def test_anchor_only_meter_uses_the_reload_plan_when_the_summary_model_disappears(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
) -> None:
    """Use the live replay limit but turn-start prices when reload removes the summary model."""
    pinned_config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(model="summary", reserve_tokens=500),
        models={
            "default": ModelConfig(
                provider="openai",
                id="reply",
                context_window=48_000,
                pricing=ModelPricing(input=10, output=0),
            ),
            "summary": ModelConfig(provider="openai", id="summary", context_window=48_000),
        },
    )
    reloaded = pinned_config.model_copy(deep=True)
    del reloaded.models["summary"]
    assert reloaded.defaults.compaction is not None
    reloaded.defaults.compaction.replay_window_tokens = 10_000
    reloaded.models["default"].pricing = ModelPricing(input=20, output=0)
    current = pinned_config

    def reload_config() -> str:
        nonlocal current
        current = reloaded
        return "Reloaded."

    metrics = usage(1000, 1)
    model = ScriptedModel(
        [
            calls(tool_call("probe", "one"), metrics=metrics),
            calls(tool_call("probe", "two"), metrics=metrics),
            calls(tool_call("reload_config", "reload"), metrics=metrics),
            answer("done"),
        ],
        identity=model_identity(pinned_config.models["default"]),
    )
    size_from_anchor = RequestSizer.size_from_anchor

    def anchor(sizer: RequestSizer, request: ModelRequest) -> RequestSize:
        size = size_from_anchor(sizer, request)
        assert size is not None
        return replace(size, tokens=tokens)

    monkeypatch.setattr(RequestSizer, "size_from_anchor", anchor)
    with live_config_context(lambda: current):
        _, record = await collect(
            run_agent(
                spec(model, toolkit(probe, reload_config)),
                [Message(role="user", content="Try it.")],
                ctx=context(),
                hooks=LoopHooks(before_request=(_run_local_hook(pinned_config, paths, model),)),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )
    tail = model.requests[-1].messages[-1]
    if tokens == 9000:
        assert is_context_gauge_message(tail)
        assert "[meter] ctx 9k/9.5k 95%" in tail.get_content_string()
        terminal = project_run_telemetry(record, config=pinned_config, model_name="default", budget_fallback_from=None)
        assert terminal.cost_usd is not None
        assert f"{terminal.cost_usd:.2f}" == "0.03"
        assert f" | ${terminal.cost_usd:.2f}\n" in tail.get_content_string()
    else:
        assert tail.role == "tool"


def spaced() -> str:
    """Return a tool result whose tokens outnumber its characters / 4 about twice over."""
    return "x " * 5000


@pytest.mark.asyncio
@pytest.mark.parametrize("responses_route", [False, True])
async def test_a_responses_route_sizes_each_request_as_its_replay_sends_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    responses_route: bool,
) -> None:
    """The characters / 4 estimate fits a request the Responses route's own count does not, so only it compacts.

    The fold runs end to end on the owned path: the summary model comes from the provider registry.
    """
    config, runtime_paths = _small_window_config(tmp_path)
    summarizer = summary_model("SUMMARY")
    install_model_providers(monkeypatch, {"summary": summarizer})
    scripted = ScriptedModel([calls(tool_call("spaced", "call_1")), answer("done")])

    def scripted_stage(_inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        return scripted.stream(request)

    model = (
        WrappedProvider(inner=responses_adapter(tmp_path, "test-model"), stage=scripted_stage)
        if responses_route
        else scripted
    )

    _, record = await collect(
        run_agent(
            spec(model, toolkit(spaced)),
            [Message(role="user", content="Do the task")],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, runtime_paths, model),)),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )

    assert record.content == "done"
    second = scripted.requests[1]
    if responses_route:
        assert len(summarizer.requests) == 1
        assert is_compaction_summary(second.messages[-1])
        assert "SUMMARY" in str(second.messages[-1].content)
    else:
        assert summarizer.requests == []
        assert not any(is_compaction_summary(message) for message in second.messages)


def small_probe() -> str:
    """Return one short tool result."""
    return "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
async def test_tools_the_request_defers_stay_out_of_its_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deferred: bool,
) -> None:
    """A definition the request leaves to tool search costs nothing until a search loads it, so it never compacts."""
    config, runtime_paths = _small_window_config(tmp_path)
    install_model_providers(monkeypatch, {"summary": summary_model()})
    summaries: list[object] = []

    async def summarize(*args: object, **kwargs: object) -> tuple[str, SummaryModel]:
        summaries.append((args, kwargs))
        msg = "summary model unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(mid_turn_compaction, "summarize_runs", summarize)
    model = ScriptedModel([calls(tool_call("small_probe", "call_1")), answer("done")])

    async def offer_big_tool(state: LoopState) -> RequestDecision:
        state.tools = (*state.tools, BIG_TOOL)
        return SendRequest()

    _, record = await collect(
        run_agent(
            spec(model, toolkit(small_probe)),
            [Message(role="user", content="Do the task")],
            ctx=context(),
            hooks=LoopHooks(before_request=(offer_big_tool, _run_local_hook(config, runtime_paths, model))),
            persist=None,
            request_template=ModelRequest(
                messages=(),
                deferred_tools=DeferredTools(names=frozenset({"big_tool"}) if deferred else frozenset()),
            ),
        ),
    )

    assert record.content == "done"
    # The 80,000-character definition alone exceeds the 4,000-token window; deferred, the request fits.
    assert len(summaries) == (0 if deferred else 1)


@pytest.mark.asyncio
async def test_a_fold_without_a_bound_prompt_keeps_the_question_after_the_agents_own_thread_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approval resume binds no prompt id; its fold keeps the question, not the agent's own message before it.

    The own message is a user message in the request, so the summary reads it as the assistant's and folds it.
    """
    config, runtime_paths = _small_window_config(tmp_path)
    summarizer = summary_model("SUMMARY")
    install_model_providers(monkeypatch, {"summary": summarizer})
    model = ScriptedModel([calls(tool_call("probe", "call_1")), answer("done")])
    own = render_msg_tag(sender="@agent:localhost", body="mockup.png", event_id="$sent", sent_by_you=True)

    _, record = await collect(
        run_agent(
            spec(model, toolkit(probe)),
            [own_thread_message(own), Message(role="user", content="Did it work?")],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, runtime_paths, model),)),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )

    assert record.content == "done"
    folded = model.requests[1].messages
    assert is_compaction_summary(folded[-1])
    assert [message.content for message in folded if message.role == "user" and not is_compaction_summary(message)] == [
        "Did it work?",
    ]
    (summary_request,) = summarizer.requests
    summary_input = "\n".join(str(message.content) for message in summary_request.messages)
    assert '<message role="assistant">\nmockup.png\n</message>' in summary_input


@pytest.mark.asyncio
async def test_mid_turn_compaction_propagates_explicit_context_window_and_resolves_policy_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-resolved inputs bound mid-turn compaction without re-resolving, and unprovided inputs resolve once."""
    config, runtime_paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(model="summary", reserve_tokens=500),
        models={
            "default": ModelConfig(provider="openai", id="test-model", context_window=200_000),
            "summary": ModelConfig(provider="openai", id="summary-model", context_window=100_000),
        },
    )
    history_settings = config.resolve_scope("test_agent").history_settings
    prepared_inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=history_settings,
        active_model_name="default",
        active_context_window=4_000,
    )
    install_model_providers(monkeypatch, {"summary": summary_model("SUMMARY")})
    resolve_calls = 0
    real_resolve = resolve_history_preparation_inputs

    def counted_resolve(*args: object, **kwargs: object) -> object:
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mid_turn_compaction, "resolve_history_preparation_inputs", counted_resolve)

    async def run_with_inputs(
        inputs: HistoryPreparationInputs | None,
    ) -> tuple[ScriptedModel, str | None]:
        model = ScriptedModel([calls(tool_call("probe", "call_1")), answer("done")])
        hook = mid_turn_compaction_hook(
            config=config,
            runtime_paths=runtime_paths,
            scope=TEST_AGENT_SCOPE,
            model_name="default",
            model=model,
            history_settings=history_settings,
            storage=None,
            replay_plan=None,
            prompt_id=None,
            lifecycle=None,
            turn_recorder=None,
            inputs=inputs,
        )
        _, record = await collect(
            run_agent(
                spec(model, toolkit(probe)),
                [Message(role="user", content="Do the task")],
                ctx=context(),
                hooks=LoopHooks(before_request=(hook,)),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )
        return model, record.content

    model, content = await run_with_inputs(prepared_inputs)
    assert (content, resolve_calls) == ("done", 0)
    assert any(is_compaction_summary(message) for message in model.requests[1].messages)

    await run_with_inputs(None)
    assert resolve_calls == 1
