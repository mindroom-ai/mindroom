"""What the mid-turn compaction hook changes for the rest of a run on the owned loop."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from functools import partial
from html import unescape
from time import monotonic, time
from typing import TYPE_CHECKING, Never

import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks, LoopState, SendRequest
from mindroom.agent_loop.run import resumed_record, run_agent
from mindroom.agent_loop.tools import PreparedTools
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_run_metadata import build_ai_run_metadata_content
from mindroom.budgets.run_budget import RunCostBudget, WallTimeBudget, run_cost_budget_scope, wall_time_budget_scope
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.models import CompactionConfig, ModelConfig, ModelPricing, ModelPricingTier
from mindroom.delegation.cost import SubagentCost, receive_subagent_cost, receiving_subagent_cost
from mindroom.delegation.lifecycle import child_own_usage
from mindroom.history import context_gauge as gauge_module
from mindroom.history import mid_turn_compaction
from mindroom.history.context_gauge import ContextMeterTelemetry, context_gauge
from mindroom.history.conversation_text import own_thread_message
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.request_size import RequestSize, RequestSizer
from mindroom.history.summary_message import compaction_summary_message, is_compaction_summary
from mindroom.history.types import (
    MID_TURN_COMPACTION_QUEUED_TEXT,
    HistoryScope,
    MidTurnCompactionRequest,
    ResolvedReplayPlan,
)
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.errors import ModelSafeguardRefusal, ProviderUnavailable
from mindroom.llm.media import Image
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import CONTEXT_GAUGE_KEY, Message, is_compaction_status_message, is_context_gauge_message
from mindroom.llm.provider import DeferredTools, ModelIdentity, ModelRequest, NativeCompactionReplay, TurnCompleted
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import Decoded, MessageMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.providers import registry as provider_registry
from mindroom.providers.identity import model_identity
from mindroom.providers.openai.responses_wire import ResponsesWire, request_replay, responses_request_kwargs
from mindroom.providers.openai.settings import ResponsesSettings
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.run_storage import RunStorage
from mindroom.run_telemetry import project_run_telemetry
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import live_config_context
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.usage.turn import project_turn_usage, with_prior_usage
from mindroom.workflow_constants import WORKFLOW_RECEIPT_PREFIX
from tests.agent_loop.helpers import collect, context, spec, toolkit
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.history_helpers import (
    BIG_TOOL,
    TEST_AGENT_SCOPE,
    _completed_run,
    _make_config,
    _session,
    codex_history_model,
    record_native_checkpoint,
)
from tests.providers.openai_family_support import responses_adapter
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.agent_loop.model_loop import BeforeRequestHook, RequestDecision
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.summarizer import Summarizer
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
    config, runtime_paths = _small_window_config(tmp_path, context_window=30_000)

    install_model_providers(monkeypatch, {"summary": summary_model()})

    async def summarize(
        summarizer: Summarizer,
        *_args: object,
        validate_final_summary: Callable[[str], None],
        **_kwargs: object,
    ) -> tuple[str, str]:
        if summary_fails:
            msg = "summary model unavailable"
            raise RuntimeError(msg)
        validate_final_summary("SUMMARY")
        return "SUMMARY", summarizer.model.name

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
        assert is_compaction_summary(second.messages[-2])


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
    assert [any(is_compaction_summary(message) for message in request.messages) for request in model.requests] == [
        False,
        True,
        False,
        True,
    ]


@pytest.mark.asyncio
async def test_failed_fold_leaves_the_uncompacted_request_eligible_for_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lead may fail on the full request, but the pre-request hook must let the backup try it."""
    config, paths = _small_window_config(tmp_path)
    install_model_providers(monkeypatch, {"summary": summary_model()})
    attempts = 0

    async def fail_fold(*_args: object, **_kwargs: object) -> Never:
        nonlocal attempts
        attempts += 1
        msg = "Summary unavailable"
        raise RuntimeError(msg)

    async def reject_primary() -> None:
        msg = "Primary unavailable"
        raise ProviderUnavailable(msg, provider="Synthetic")

    primary = ScriptedModel([calls(tool_call("probe", "sample"), metrics=usage(4_100, 1)), [Await(reject_primary)]])
    backup = ScriptedModel([answer("Done on backup.")], identity=ModelIdentity(id="backup", provider="Synthetic"))
    model = WrappedProvider(
        inner=primary,
        stage=partial(
            fallback_stream,
            model_name="default",
            cooldown_key="failed-fold-primary",
            chain=(ChainModel("backup", 12_000, lambda: backup, "failed-fold-backup"),),
        ),
    )
    monkeypatch.setattr(mid_turn_compaction, "summarize_runs", fail_fold)
    _, record = await collect(
        run_agent(
            spec(model, toolkit(probe)),
            [Message(role="user", content="Check the sample.")],
            ctx=context(),
            hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),)),
            request_template=EMPTY_REQUEST,
            persist=None,
        ),
    )

    assert attempts == 1
    assert record.content == "Done on backup."
    [sent] = backup.requests
    assert sent.fallback_model == "backup"
    assert sent.messages == primary.requests[1].messages
    assert any(message.role == "tool" and message.tool_call_id == "sample" for message in sent.messages)
    assert not any(is_compaction_summary(message) for message in sent.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["evict", "unread", "strict", "fallback", "over-budget", "no-packet", "already-fits"])
async def test_handoff_eviction_only_removes_consumed_unprotected_packets_that_restore_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Drop only the packet and its media, without admitting or refusing the provider request."""
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(enabled=False, reserve_tokens=500),
        models={"default": ModelConfig(provider="openai", id="test-model", context_window=4_000)},
    )
    model = ScriptedModel([])
    if case == "strict":
        model.capabilities = replace(model.capabilities, strict_thinking_prefix=lambda _: True)
    prompt = Message(role="user", content="Inspect the sample.")
    unrelated = Message(role="user", content="An unrelated update.", ephemeral=True)
    packet = runtime_enrichment_message("untrusted_tool_results", "Sample result", event="notice")
    packet.ephemeral = True
    media = Message(role="user", ephemeral=True, meta=packet.meta, images=[Image(id="sample", content=b"image")])
    reply = Message(
        role="assistant",
        content="Seen.",
        meta=MessageMeta(fallback_model="backup" if case == "fallback" else None),
    )
    messages = [prompt, unrelated, *([] if case == "no-packet" else [packet, media])]
    if case != "unread":
        messages.append(reply)
    state = LoopState(
        messages=list(messages),
        offered=PreparedTools(functions={}),
        tools=(),
        run=context(),
        record=RunRecord(run_id="sample"),
        request_index=0,
        request_template=EMPTY_REQUEST,
    )
    sized: list[tuple[Message, ...]] = []

    def size(request: ModelRequest, *, start: int = 0) -> int:
        del start
        sized.append(request.messages)
        if case in {"evict", "already-fits"} and (packet not in request.messages or case == "already-fits"):
            return 3_500
        return 3_501

    monkeypatch.setattr(model, "request_tokens", size)
    assert await _run_local_hook(config, paths, model)(state) == SendRequest()

    without_packet = (prompt, unrelated, reply)
    assert tuple(state.messages) == (without_packet if case == "evict" else tuple(messages))
    if case in {"evict", "over-budget"}:
        assert sized == [tuple(messages), without_packet]
    else:
        assert sized == ([tuple(messages)] if case == "already-fits" else [])


@pytest.mark.asyncio
async def test_handoff_eviction_does_not_lose_the_reported_request_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing the packet invalidates the matching prefix but does not free all the reported tokens."""
    config, paths = _small_window_config(tmp_path)
    assert config.defaults.compaction is not None
    config.defaults.compaction.enabled = False
    model = ScriptedModel([], identity=ModelIdentity(id="test-model", provider="OpenAI"))
    prompt = Message(role="user", content="Inspect the sample.")
    packet = replace(
        runtime_enrichment_message("untrusted_tool_results", "Sample result", event="notice"),
        ephemeral=True,
    )
    reply = Message(role="assistant", content="Seen.", metrics=usage(4_000, 1))
    original = ModelRequest(messages=(prompt, packet, reply))
    reply.meta = replace(reply.meta, request_identity=request_prefixes(model, original)[2])
    candidate = replace(original, messages=(prompt, reply))

    def size(request: ModelRequest, *, start: int = 0) -> int:
        return 10 if start else (400 if packet in request.messages else 200)

    monkeypatch.setattr(model, "request_tokens", size)
    sizer = RequestSizer(model, "openai")
    before = sizer.size(original)
    assert before.reported
    local = sizer.size(candidate)
    assert not local.reported
    assert local.tokens < 3_500 < sizer.size_after_pruning(original, before, candidate).tokens

    state = LoopState(
        messages=list(original.messages),
        offered=PreparedTools(functions={}),
        tools=(),
        run=context(),
        record=RunRecord(run_id="sample"),
        request_index=0,
        request_template=EMPTY_REQUEST,
    )
    assert await _run_local_hook(config, paths, model)(state) == SendRequest()
    assert state.messages == list(original.messages)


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


def _small_window_config(tmp_path: Path, *, context_window: int = 4_000) -> tuple[Config, RuntimePaths]:
    return _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(
            model="summary",
            reserve_tokens=500,
            replay_window_tokens=4_000 if context_window > 4_000 else None,
        ),
        models={
            "default": ModelConfig(provider="openai", id="test-model", context_window=context_window),
            "summary": ModelConfig(provider="openai", id="summary-model", context_window=100_000),
        },
    )


def _run_local_hook(
    config: Config,
    runtime_paths: RuntimePaths,
    model: ModelProvider,
    *,
    scope: HistoryScope = TEST_AGENT_SCOPE,
    execution_identity: ToolExecutionIdentity | None = None,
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
        execution_identity=execution_identity,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [True, False], ids=["shared-queue", "persisted-resume"])
async def test_member_keeps_a_compaction_result_only_while_its_team_request_is_queued(
    tmp_path: Path,
    *,
    queued: bool,
) -> None:
    """The member only rewrites an orphaned unsent result, never a result it already sent."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(enabled=False))
    model = ScriptedModel([])
    team = HistoryScope(kind="team", scope_id="team")
    requests = {team: MidTurnCompactionRequest(tool_call_ids=("fold",))} if queued else {}
    old_result = Message(
        role="tool",
        tool_name="compact_context",
        tool_call_id="fold",
        content=MID_TURN_COMPACTION_QUEUED_TEXT,
    )
    suffix = "\n\nA background job finished."
    pending = replace(old_result, content=MID_TURN_COMPACTION_QUEUED_TEXT + suffix)
    old_execution = ToolExecution(tool_name="compact_context", tool_call_id="fold", result=old_result.content)
    execution = replace(old_execution, result=pending.content)
    state = LoopState(
        messages=[old_result, Message(role="assistant", content="Next"), pending],
        offered=PreparedTools(functions={}),
        tools=(),
        run=replace(context(), history_scope=team, compaction_requests=requests),
        record=RunRecord(run_id="member", tools=[old_execution, execution]),
        request_index=0,
        request_template=EMPTY_REQUEST,
    )

    await _run_local_hook(config, paths, model)(state)

    expected = (
        MID_TURN_COMPACTION_QUEUED_TEXT
        if queued
        else ("Mid-turn compaction skipped: the run paused before compaction could run.")
    )
    assert pending.content == execution.result == expected + suffix
    assert old_result.content == old_execution.result == MID_TURN_COMPACTION_QUEUED_TEXT
    assert (team in requests) is queued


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
        reloaded.defaults.compaction = CompactionConfig(reserve_tokens=500)
        reloaded.models["local"].fallbacks = ["emergency"]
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
        "deny-local-fold": 16_000,
        "deny-scoped-fold": 16_000,
    }.get(change, 8_000)
    uses_pinned_window = change in {"explicit-window", "inherit-runtime-window", "retag-active"}
    compaction = CompactionConfig(
        reserve_tokens=500,
        replay_window_tokens=8_000 if change == "enable" or change.startswith("deny-") else None,
    )
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=compaction,
        models={
            "default": ModelConfig(provider="openai", id="reply"),
            "local": ModelConfig(
                provider="openai",
                id="old-primary",
                context_window=window,
                tags=["cloud"],
                fallbacks=["backup"],
            ),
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
    primary = summary_model(refused, model_id="new-primary")
    backup = summary_model(default="BACKUP SUMMARY", model_id="new-backup")
    built: list[str] = []

    def build_adapter(
        model_config: ModelConfig,
        _config: Config,
        _paths: RuntimePaths,
        *,
        execution_identity: ToolExecutionIdentity | None,
        codex_requester_id: str | None,
    ) -> ModelProvider:
        assert codex_requester_id is None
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
@pytest.mark.parametrize("fallback", ["implicit", "authored", "authored-with-policy"])
async def test_mid_turn_active_fallback_resolves_the_right_route_after_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fallback: str,
) -> None:
    """Only an implicit fallback stays bound to the old endpoint after the alias changes."""
    authored = fallback != "implicit"
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(model="summary", reserve_tokens=500, replay_window_tokens=8_000),
        models={
            "default": ModelConfig(provider="openai", id="reply", context_window=48_000, tags=["old"]),
            "summary": ModelConfig(provider="anthropic", id="summary-model", context_window=48_000, tags=["local"]),
        },
    )
    reloaded = config.model_copy(deep=True)
    if authored:
        reloaded.models["summary"].fallbacks = ["default"]
    reloaded.models["default"].host = "https://replacement.example.test/v1"
    reloaded.models["default"].tags = ["local"]
    replacement_window = 8_000 if authored else 4_000
    reloaded.models["default"].context_window = replacement_window
    if fallback == "authored-with-policy":
        reloaded.ai_policy = AIPolicyConfig(default=["local"])
    current = config

    def reload_config() -> str:
        nonlocal current
        current = reloaded
        return probe()

    model = ScriptedModel(
        [
            calls(tool_call("reload_config", "reload")),
            *([] if authored else [answer("PINNED SUMMARY")]),
            answer("done"),
        ],
        identity=ModelIdentity(provider="OpenAI", id="reply"),
    )
    primary = summary_model(ModelSafeguardRefusal(provider="anthropic"), provider="Anthropic")
    replacement = summary_model(default="REPLACEMENT SUMMARY", provider="OpenAI", model_id="reply")

    def build_adapter(model: ModelConfig, *_args: object, **_kwargs: object) -> ModelProvider:
        if model.id == "summary-model":
            return primary
        assert model.host == reloaded.models["default"].host
        return replacement

    monkeypatch.setattr(provider_registry, "_build_adapter", build_adapter)
    with live_config_context(lambda: current):
        _, record = await collect(
            run_agent(
                spec(model, toolkit(reload_config)),
                [Message(role="user", content="Do the task")],
                ctx=context(),
                hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),)),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )

    assert record.content == "done"
    [first_summary_request] = primary.requests
    if authored:
        _, continued = model.requests
        assert replacement.requests
        assert model.request_tokens(first_summary_request) > replacement_window
        assert all(replacement.request_tokens(request) <= replacement_window for request in replacement.requests)
        expected_summary = "REPLACEMENT SUMMARY"
    else:
        assert not replacement.requests
        _, fallback_request, continued = model.requests
        assert [message.content for message in fallback_request.messages] == [
            message.content for message in first_summary_request.messages
        ]
        assert model.request_tokens(fallback_request) > replacement_window
        expected_summary = "PINNED SUMMARY"
    assert any(expected_summary in message.get_content_string() for message in continued.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pinned", "live", "explicit", "expected"),
    [
        ("work", "personal", False, None),
        (None, "personal", False, None),
        ("work", "work", False, "default"),
        ("work", "personal", True, "summary"),
        (None, None, False, "default"),
    ],
    ids=["changed-slot", "entered-slot", "same-slot", "explicit", "unnamed"],
)
async def test_mid_turn_reloaded_implicit_summary_cannot_change_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pinned: str | None,
    live: str | None,
    *,
    explicit: bool,
    expected: str | None,
) -> None:
    """A hot reload can replace the summary config but cannot change the retained reply's implicit slot."""
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(
            model="summary" if explicit else None,
            reserve_tokens=500,
            replay_window_tokens=8_000,
        ),
        models={"default": codex_history_model(pinned), "summary": codex_history_model("work")},
    )
    reloaded = config.model_copy(deep=True)
    reloaded.models["default"] = codex_history_model(live)
    current = config

    def reload_config() -> str:
        nonlocal current
        current = reloaded
        return probe()

    summary = summary_model(default="FOLDED TOOL RESULT", provider="OpenAI Codex", model_id="same-upstream")
    built: list[tuple[str, str | None]] = []

    def build_provider(cfg: Config, _paths: RuntimePaths, name: str, **_options: object) -> ModelProvider:
        assert cfg is reloaded
        built.append((name, cfg.models[name].codex_connection))
        return summary

    monkeypatch.setattr(provider_registry, "build_single_model_provider", build_provider)
    model = ScriptedModel(
        [calls(tool_call("reload_config", "reload")), answer("done")],
        identity=ModelIdentity(provider="OpenAI Codex", id="same-upstream"),
    )
    with live_config_context(lambda: current):
        _, record = await collect(
            run_agent(
                spec(model, toolkit(reload_config)),
                [Message(role="user", content="Do the task")],
                ctx=context(),
                hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),)),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )

    assert record.content == "done"
    assert built == ([] if expected is None else [(expected, reloaded.models[expected].codex_connection)])
    assert bool(summary.requests) == (expected is not None)
    assert any(is_compaction_summary(message) for message in model.requests[-1].messages) == (expected is not None)


@pytest.mark.asyncio
async def test_failed_automatic_compaction_retries_after_config_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed fold is not retried until the operator reloads the repaired summary route."""
    config, paths = _small_window_config(tmp_path)
    assert config.defaults.compaction is not None
    config.defaults.compaction.replay_window_tokens = 1_500
    reloaded = config.model_copy(deep=True)
    reloaded.models["summary"].id = "repaired-summary"
    current = config

    def collect_sample() -> str:
        """Exceed the replay target while leaving room in the working model's window."""
        return "sample " * 640

    def reload_config() -> str:
        """Publish a working summary route after another request on the broken config."""
        nonlocal current
        current = reloaded
        return "Reloaded."

    broken = summary_model(RuntimeError("summary model unavailable"), default=None)
    repaired = summary_model(default="REPAIRED SUMMARY")
    summaries = {config.models["summary"].id: broken, "repaired-summary": repaired}

    identity = build_requester_execution_identity(agent_name="test_agent", runtime_paths=paths, requester_id="@a:test")

    def build_provider(
        cfg: Config,
        _paths: RuntimePaths,
        name: str,
        *,
        execution_identity: ToolExecutionIdentity | None,
    ) -> ModelProvider:
        assert execution_identity is identity
        return summaries[cfg.models[name].id]

    monkeypatch.setattr(provider_registry, "build_single_model_provider", build_provider)
    model = ScriptedModel(
        [
            calls(tool_call("collect_sample", "first")),
            calls(tool_call("collect_sample", "second")),
            calls(tool_call("reload_config", "reload")),
            answer("Done."),
        ],
    )
    hook = _run_local_hook(config, paths, model, execution_identity=identity)
    with live_config_context(lambda: current):
        _, record = await collect(
            run_agent(
                spec(model, toolkit(collect_sample, reload_config)),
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
        unread_tool_output_lookup_allowed=None,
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


@pytest.mark.parametrize(("active", "notice_after"), [(True, False), (True, True), (False, False)])
def test_omitted_gauge_suppresses_a_new_notice_only_after_the_active_native_checkpoint(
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

    notice = context_gauge(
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
        monkeypatch.setattr(mid_turn_compaction, "monotonic", lambda: started + 2)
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
@pytest.mark.parametrize("reported", [True, False], ids=["anchor", "no-anchor"])
async def test_anchor_only_meter_warns_on_the_first_request_of_a_replayed_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reported: bool,
) -> None:
    """With compaction off, the next reply can warn using the previous reply's reported input size."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(enabled=False), context_window=200_000)
    configured = config.models["default"]
    configured.pricing = ModelPricing(
        input=1,
        output=1,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=5)],
    )
    model = ScriptedModel(
        [answer("First answer", metrics=usage(85_000, 1) if reported else None), answer("Follow-up answer")],
        identity=model_identity(configured),
    )

    def full_size(*_args: object) -> RequestSize:
        pytest.fail("disabled compaction cannot size the whole request")

    monkeypatch.setattr(RequestSizer, "size", full_size)

    async def reply(run_id: str, messages: list[Message]) -> RunRecord:
        _, record = await collect(
            run_agent(
                spec(model),
                messages,
                ctx=context(run_id=run_id),
                hooks=LoopHooks(before_request=(_run_local_hook(config, paths, model),)),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )
        return record

    record = await reply("first", [Message(role="user", content="First question")])
    history = [replace(message, from_history=True) for message in record.messages if message.role != "system"]
    await reply("second", [*history, Message(role="user", content="Follow-up question")])

    first, second = model.requests
    assert not any(is_context_gauge_message(message) for message in first.messages)
    assert is_context_gauge_message(second.messages[-1]) == reported
    if reported:
        assert "near >100k (5x)" in unescape(second.messages[-1].get_content_string())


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
    ("context_window", "status_text"),
    [(None, "compaction is unavailable"), (48_000, "nothing new to compact")],
    ids=["unavailable", "nothing-to-fold"],
)
async def test_anchor_only_meter_sizes_a_manual_compaction_status_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    context_window: int | None,
    status_text: str,
) -> None:
    """An appended failure or skip notice counts toward the same request's pricing cliff."""
    config, paths = _make_config(tmp_path, context_window=context_window)
    configured = config.models["default"]
    configured.pricing = ModelPricing(
        input=1,
        output=1,
        tiers=[ModelPricingTier(above_input_tokens=2000, input=5, output=5)],
    )
    model = ScriptedModel([], identity=model_identity(configured))
    requests = {TEST_AGENT_SCOPE: MidTurnCompactionRequest(results_sent=True)}
    state = LoopState(
        messages=[Message(role="user", content="Continue.")],
        offered=PreparedTools(functions={}),
        tools=(),
        run=replace(context(), compaction_requests=requests),
        record=RunRecord(run_id="test", model_calls=1),
        request_index=1,
        request_template=EMPTY_REQUEST,
    )

    def anchor(_sizer: RequestSizer, request: ModelRequest) -> RequestSize:
        tokens = 2001 if is_compaction_status_message(request.messages[-1]) else 2000
        return RequestSize(tokens, reported=True)

    monkeypatch.setattr(RequestSizer, "size_from_anchor", anchor)
    await _run_local_hook(config, paths, model)(state)

    status = state.messages[1]
    assert is_compaction_status_message(status)
    assert status_text in status.get_content_string()
    [meter] = [message for message in state.messages if is_context_gauge_message(message)]
    assert meter is state.messages[-1]
    assert "tier >2k (5x)" in unescape(meter.get_content_string())
    assert not requests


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
@pytest.mark.parametrize("interrupted", [False, True], ids=["fully-priced", "interrupted-dispatch"])
async def test_own_turn_quote_agrees_after_retry_switch_resume_and_fold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    interrupted: bool,
) -> None:
    """The live meter, Matrix, plugin hook and child quote own the same sends, not the received workflow."""
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(threshold_tokens=20_000))
    config.models["default"] = ModelConfig(
        provider="openai",
        id="current",
        context_window=25_000,
        pricing=ModelPricing(input=20, output=0),
    )
    config.models["old"] = ModelConfig(provider="openai", id="old", pricing=ModelPricing(input=10, output=0))
    model = ScriptedModel([], identity=model_identity(config.models["default"]))

    def dispatch(attempt: str, model_id: str, tokens: int, at: int) -> ProviderCall:
        return ProviderCall(
            provider_attempt_id=attempt,
            provider=model.identity.provider,
            model_id=model_id,
            started_at=at,
            duration_ms=100,
            outcome="completed",
            tokens=TokenCounts(input_tokens=tokens),
        )

    def metrics(*calls: ProviderCall, duration: float) -> RunMetrics:
        result = RunMetrics(duration=duration)
        for call in calls:
            assert call.tokens is not None
            result.add(MessageMetrics(tokens=call.tokens), model_id=call.model_id, provider=call.provider)
        return result

    # The empty reply still billed input. The switched-away attempt can have partially billed an interrupted send.
    empty = dispatch("empty", "old", 1_000, 1)
    switched = dispatch("switch", "old", 2_000, 2)
    if interrupted:
        switched = replace(switched, outcome="interrupted")
    paused_call = dispatch("paused", "current", 3_000, 3)
    resumed_call = dispatch("resumed", "current", 4_000, 4)
    receipts = SubagentCost({f"{WORKFLOW_RECEIPT_PREFIX}job": 0.25})
    paused = RunRecord(
        run_id="current-run",
        status=RunStatus.paused,
        model="current",
        model_provider=model.identity.provider,
        metrics=metrics(paused_call, duration=3.0),
        provider_calls=[paused_call],
        metadata=with_prior_usage(
            receipts.to_metadata(),
            {
                "empty-run": metrics(empty, duration=1.0),
                "switch-run": metrics(switched, duration=2.0),
            },
        ),
        # A newer checkpoint repeats the same dispatch, not a second billed request.
        prior_provider_calls=Decoded((replace(empty, cost_usd=0.01), switched, empty)),
    )
    record = resumed_record(paused)
    record.metrics = metrics(paused_call, resumed_call, duration=7.0)
    record.provider_calls.append(resumed_call)
    record.messages = [compaction_summary_message("Prior requests were folded.", run_local=True)]

    state = LoopState(
        messages=record.messages.copy(),
        offered=PreparedTools(functions={}),
        tools=(),
        run=context(),
        record=record,
        request_index=0,
        request_template=EMPTY_REQUEST,
    )
    observed: list[ContextMeterTelemetry] = []
    monkeypatch.setattr(RequestSizer, "size", lambda *_args: RequestSize(12_000, reported=False))
    monkeypatch.setattr(
        mid_turn_compaction,
        "context_gauge",
        lambda *_args, telemetry, **_kwargs: observed.append(telemetry()),
    )
    with receiving_subagent_cost(receipts):
        await _run_local_hook(config, paths, model)(state)
    [meter] = observed
    matrix = build_ai_run_metadata_content(
        config,
        record,
        model_name="default",
        session_id="s",
        status=RunStatus.completed,
    )[AI_RUN_METADATA_KEY]
    hook = project_run_telemetry(record, config, model_name="default", budget_fallback_from=None)
    child_tokens, child_cost, child_unknown = child_own_usage(record, config)

    assert meter.cost_usd == child_cost == 0.17
    assert matrix["cost"] == {"usd": "0.17", "workflows_usd": "0.25"}
    assert hook.cost_usd == Decimal(matrix["cost"]["usd"])
    assert meter.subagents_usd == 0.25
    assert hook.subagents_cost_usd == Decimal("0.25")
    assert meter.cost_partial is child_unknown is hook.cost_unknown is interrupted
    assert matrix.get("cost_unknown", False) is interrupted
    assert hook.tokens == TokenCounts(input_tokens=10_000)
    assert child_tokens == (10_000, 0)
    assert hook.duration_ms == 10_000
    assert [call.provider_attempt_id for call in hook.provider_calls] == ["empty", "switch", "paused", "resumed"]
    # Headless's per-run ledger must not charge the carried legs to this run ID a second time.
    own = project_turn_usage(record, config, scope="own_run")
    assert own.cost_usd == 0.14
    assert not own.cost_unknown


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
        assert is_compaction_summary(second.messages[-2])
        assert "SUMMARY" in str(second.messages[-2].content)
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
    config, runtime_paths = _small_window_config(tmp_path, context_window=48_000)
    install_model_providers(monkeypatch, {"summary": summary_model()})
    summaries: list[object] = []

    async def summarize(*args: object, **kwargs: object) -> tuple[str, str]:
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
    # The 80,000-character definition alone exceeds the replay window; deferred, the request fits it.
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
    assert is_compaction_summary(folded[-2])
    assert [
        message.content
        for message in folded
        if message.role == "user" and not (is_compaction_summary(message) or message.ephemeral)
    ] == [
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
