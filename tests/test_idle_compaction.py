"""Idle compaction spends only on eligible Matrix history and yields to foreground work."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock

import httpx
import nio
import pytest
from pydantic import ValidationError
from structlog.contextvars import get_contextvars, merge_contextvars
from structlog.testing import capture_logs

from mindroom.active_runs import ActiveRunPublisher
from mindroom.ai_policy import AIPolicyError, require_tags_allowed
from mindroom.ai_run_metadata import build_prepared_history_metadata_content
from mindroom.bot import AgentBot
from mindroom.bot_runtime_view import RunPhase
from mindroom.coalescing.gate import CoalescingGate
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.ai_policy import AIPolicyConfig, AIPurpose
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.database import StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.config.models import (
    CompactionConfig,
    CompactionOverrideConfig,
    IdleCompactionConfig,
    IdleCompactionOverrideConfig,
    ModelConfig,
    ModelPricing,
)
from mindroom.config.participation import ParticipationConfig
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND, ScheduledHistoryBudget
from mindroom.event_journal.approval_signals import PausedReply
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.execution_preparation import prepare_execution_context
from mindroom.history import compaction as history_compaction
from mindroom.history import idle_compaction, native_checkpoint, summary_call
from mindroom.history.idle_compaction import idle_compaction_window, resolve_idle_prompt_cache_policy
from mindroom.history.replay import estimate_prompt_visible_history_tokens, estimate_summary_text_tokens
from mindroom.history.reply_compactions import ReplyCompactionLifecycle, ReplyCompactions
from mindroom.history.session_context import (
    create_scope_session_storage,
    load_scope_session,
    scope_session_storage_identity,
)
from mindroom.history.storage import (
    append_compaction_chunk,
    latest_summary_row_id,
    persist_native_after_checkpoint,
    read_scope_state,
    remove_history_of_redacted_events,
    set_pending_idle_compaction,
)
from mindroom.history.summary_message import compaction_summary_message
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import _clear_fork_frames, remember_fork_frame, warm_frame_key
from mindroom.hooks.context import CompactionHookContext, HookBindings
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE
from mindroom.interactive_models import InteractiveSelection
from mindroom.llm.errors import QUOTA_EXHAUSTED, AuthenticationFailed, ProviderError, ProviderUnavailable
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import ELASTIC_PROMPT_CACHE, FIXED_5M_PROMPT_CACHE, PromptCachePolicy
from mindroom.llm.provider import Capabilities, ModelRequest, ModelSelected, TokenCounter, TurnCompleted
from mindroom.llm.request_context import current_llm_request_log_context
from mindroom.llm.runs import AnyRunRecord, RunRecord, RunStatus, TeamRunRecord
from mindroom.matrix.event_types import ACTIVE_RUNS_EVENT_TYPE
from mindroom.message_target import MessageTarget
from mindroom.native_compaction import (
    AFTER_CHECKPOINT_KEY,
    after_checkpoint_items,
    after_checkpoint_state,
    replay_basis,
)
from mindroom.orchestration import idle_compaction_runtime
from mindroom.orchestration.idle_compaction_runtime import IdleCompactionService
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.providers import registry as provider_registry
from mindroom.providers.identity import model_identity
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.providers.registry import build_model_provider
from mindroom.response_admission import ResponseAdmissionGate, admitted_response_decision
from mindroom.response_lifecycle import ResponseLifecycleCoordinator
from mindroom.response_sources import Owned
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    AUTOMATION_ORIGIN_RUN_METADATA_KEY,
    MATRIX_EVENT_ID_METADATA_KEY,
    PREPARED_HISTORY_MODEL_RUN_METADATA_KEY,
    SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY,
    SCHEDULED_TASK_ID_RUN_METADATA_KEY,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.session_storage.dialect import relation, table
from mindroom.session_storage.dialect import scope as store_scope
from mindroom.session_storage.types import ConversationSession
from mindroom.thread_tags import RESOLVED_THREAD_TAG, THREAD_TAGS_EVENT_TYPE
from mindroom.token_counting.counts import utf8_byte_bound
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.runtime import BackgroundOutcome
from mindroom.tool_system.runtime_context import require_tool_runtime_context
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.turn_origin import SenderKind, TurnIntent
from mindroom.turns.facts import IngressFacts
from mindroom.turns.interactive_selection import (
    InteractiveSelectionDispatch,
    InteractiveSelections,
    InteractiveSelectionsDeps,
)
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.budget_helpers import budget_monitor_with_spend
from tests.fakes import scripted_model
from tests.fakes.scripted_model import Await, ScriptedModel, usage
from tests.fakes.summary_model import summary_model, summary_steps, summary_turn
from tests.history_helpers import (
    RecordingCompactionLifecycle,
    _plugin,
    compact_runs,
    record_native_checkpoint,
    seed_summary,
    stamp_request_identity,
)
from tests.providers.anthropic_family_support import claude_message, native_settings, route_provider
from tests.providers.golden_support import Wire
from tests.providers.openai_family_support import responses_adapter
from tests.reply_turn_helpers import runner_for
from tests.response_runner_helpers import _plain_request
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.scripted_agent_helpers import raising
from tests.support.config_reload import make_config_reload_lifecycle
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers, make_turn_context, make_visible_message
from tests.support.turn_preparation import prepare_history_for_run_for_test
from tests.tool_job_helpers import start_job, tool_job_runtime, wait_for_status

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Coroutine, Iterator
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.execution_preparation import PreparedExecutionContext
    from mindroom.llm.provider import ModelProvider
    from mindroom.response_runner import ResponseRunner
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_ROOM = "!room:example.org"
_THREAD = "$thread:example.org"
_SESSION = f"{_ROOM}:{_THREAD}"
_REQUESTER = "@example:example.org"
_FIXED_REPLY_REQUESTER = "@fixed:example.org"
_TARGET = MessageTarget.resolve(_ROOM, _THREAD, None)
_T0 = 1_760_000_000
_LARGE = "Details about a fictional project. " * 290
_SIGNED_CHECKPOINT = {"type": "compaction", "content": "Fictional project recap.", "signature": "signed"}


@dataclass
class _Bot:
    config: Config
    paths: RuntimePaths
    principal: PrincipalStore
    lifecycle: ResponseLifecycleCoordinator = field(default_factory=ResponseLifecycleCoordinator)
    response_admission_gate: ResponseAdmissionGate = field(default_factory=ResponseAdmissionGate)
    redactions: dict[str, str | None] = field(default_factory=dict)
    hooks: HookBindings = field(default_factory=HookBindings)
    client: AsyncMock = field(default_factory=AsyncMock)
    running: bool = True
    accepting_work: bool = True
    first_sync_complete: bool = True
    call_manager = None
    agent_name = "agent"

    @property
    def runtime_paths(self) -> RuntimePaths:
        return self.paths

    def __post_init__(self) -> None:
        self.client.rooms = {_ROOM: object()}
        self.client.room_get_state_event.return_value = nio.RoomGetStateEventError("Missing", status_code="M_NOT_FOUND")
        self.gate = CoalescingGate(
            dispatch_turn=AsyncMock(),
            debounce_seconds=lambda: 1,
            is_shutting_down=lambda: False,
        )
        self._coalescing_gate = self.gate
        self._response_runner = SimpleNamespace(lifecycle_coordinator=self.lifecycle)
        self._runtime_view = self
        self.tool_runtime_support = self

    async def wait_for_admission_or_shutdown(self, _ready: object = None) -> bool:
        return self.accepting_work

    @property
    def phase(self) -> RunPhase:
        return RunPhase.ACCEPTING

    def admission_fence(self) -> AbstractAsyncContextManager[None]:
        return admitted_response_decision(self.response_admission_gate, self.wait_for_admission_or_shutdown)

    def journal_principal(self) -> PrincipalStore:
        return self.principal

    def begin_call_shutdown(self) -> None:
        pass

    is_conversation_busy = AgentBot.is_conversation_busy
    idle_blocker = AgentBot.idle_blocker
    try_run_locked = AgentBot.try_run_locked

    async def redacted_history_events_for_room(self, room_id: str, event_ids: tuple[str, ...]) -> dict[str, str | None]:
        assert room_id == _ROOM
        return {event: self.redactions[event] for event in event_ids if event in self.redactions}

    def build_execution_identity(self, *, target: MessageTarget, user_id: str | None) -> ToolExecutionIdentity:
        return self.build_turn_context(
            target,
            user_id=user_id,
            active_model_name="default",
            turn_id="identity",
        ).execution_identity

    def build_turn_context(
        self,
        target: MessageTarget,
        *,
        user_id: str | None,
        active_model_name: str,
        turn_id: str,
    ) -> ToolRuntimeContext:
        return make_test_tool_runtime_context(
            agent_name="agent",
            target=target,
            requester_id=user_id or "@idle-bot:example.org",
            client=self.client,
            config=self.config,
            runtime_paths=self.paths,
            active_model_name=active_model_name,
            turn_id=turn_id,
            conversation_reader=make_conversation_reader_mock(),
            relations=make_relation_lookup(),
            hooks=self.hooks,
        )


@dataclass
class _Environment:
    config: Config
    paths: RuntimePaths
    bot: _Bot
    model: ScriptedModel
    xml: ScriptedModel
    service: IdleCompactionService = field(init=False)
    now: float = _T0

    def __post_init__(self) -> None:
        self.service = IdleCompactionService(
            self.paths,
            lambda: self.config,
            lambda _: cast("AgentBot", self.bot),
            None,
            self.bot.response_admission_gate,
            clock=lambda: self.now,
        )

    @property
    def compaction(self) -> CompactionConfig:
        settings = self.config.defaults.compaction
        assert settings is not None
        return settings

    @property
    def idle(self) -> IdleCompactionConfig:
        settings = self.compaction.idle
        assert settings is not None
        return settings

    def observe_completion(self) -> asyncio.Event:
        complete = asyncio.Event()

        @hook(EVENT_COMPACTION_AFTER)
        async def after(_ctx: CompactionHookContext) -> None:
            complete.set()

        self.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("observed", [after])]))
        return complete

    def note(self, target: MessageTarget | None = None) -> None:
        self.service.note_turn_finished("agent", target or _TARGET, _REQUESTER)

    async def due(self) -> None:
        # Drain due candidates (including newly queued cold work) without waiting for real time.
        while due := [(key, c) for key, c in self.service._pending.items() if c.wake_at <= self.now]:
            for key, candidate in due:
                await self.service._process_candidate(key, candidate)

    async def run_after_quiet(self, seconds: int) -> None:
        self.note()
        self.now += seconds
        await self.due()

    def seed(
        self,
        *,
        frame: bool = True,
        wrong_frame: bool = False,
        text: str = _LARGE,
        report_usage: bool = True,
        target: MessageTarget = _TARGET,
        entity: str = "agent",
        older_runs: int = 0,
    ) -> ConversationStore:
        run = _run("warm", text, at=_T0, session=target.session_id)
        run.agent_id = entity
        run.model, run.model_provider = self.model.identity.id, self.model.identity.provider
        reply = run.messages[-1]
        if report_usage:
            reply.metrics = usage(input_tokens=2500 if text == _LARGE else 20, output_tokens=10)
        earlier = [_run(f"older-{i}", session=target.session_id, at=_T0 - 1) for i in range(older_runs)]
        request = ModelRequest(messages=(*(msg for older in earlier for msg in older.messages), run.messages[0]))
        stamp_request_identity(reply, self.model, request)
        scope = HistoryScope("agent", entity)
        store = create_scope_session_storage(
            scope=scope,
            config=self.config,
            runtime_paths=self.paths,
            execution_identity=None,
        )
        seed_session(
            store,
            ConversationSession(
                session_id=target.session_id,
                kind="agent",
                owner_id=entity,
                runs=[*earlier, run],
            ),
        )
        with store.transaction(write=True, session_id=target.session_id) as connection:
            connection.execute(
                f"UPDATE {table(connection, store.names.sessions)} SET updated_at = ? "  # noqa: S608
                f"WHERE {store_scope(connection)}session_id = ?",
                (_T0, target.session_id),
            )
        if frame:
            if wrong_frame:
                request = ModelRequest(messages=(Message(role="system", content="Foreign prefix"), *request.messages))
            remember_fork_frame(warm_frame_key(store.path, scope, target.session_id), request)
        return store


def _config(**idle: object) -> Config:
    return Config(
        agents={"agent": AgentConfig(display_name="Agent", role="Help with a fictional project")},
        defaults={
            "compaction": {"model": "summary", "reserve_tokens": 500, "idle": {"threshold_tokens": 2000, **idle}},
        },
        models={
            "default": ModelConfig(
                provider="anthropic",
                id="scripted-model",
                context_window=12_000,
                extra_kwargs={"extended_cache_time": False},
            ),
            "summary": ModelConfig(provider="synthetic", id="summary-model", context_window=32_000),
        },
    )


@pytest.fixture
def idle_compaction_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
) -> Iterator[_Environment]:
    """Use a real conversation store and activity gates, with scripted provider replies."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(_config(), paths)
    bot = _Bot(config, paths, journal_store.principal("agent@idle-compaction"))
    model = ScriptedModel(
        [summary_steps("Short summary of the fictional project.")],
        identity=model_identity(config.models["default"]),
        capabilities=Capabilities(prompt_cache=FIXED_5M_PROMPT_CACHE),
    )
    xml = summary_model(default="Idle must never use the XML model.")
    install_model_providers(monkeypatch, {"default": model, "summary": xml})
    _clear_fork_frames()
    yield _Environment(config, paths, bot, model, xml)
    _clear_fork_frames()


type _WarmIdle = tuple[_Environment, ConversationStore, ModelProvider, str | None]


@pytest.fixture
def warm_idle(
    idle_compaction_env: _Environment,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> _WarmIdle:
    """Seed a cache-warm answer on a text or native compaction route."""
    case = idle_compaction_env
    if request.param == "text":
        return case, case.seed(), case.model, None
    if request.param == "cold":
        return case, _seed_cold(case, monkeypatch), case.xml, None

    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED_CHECKPOINT], stop_reason="compaction")))
    model = route_provider("anthropic", tmp_path, wire, extra_kwargs={"extended_cache_time": False})
    case.config.models["default"].id = model.identity.id
    settings = case.compaction
    settings.model = None
    settings.threshold_tokens = 6_000
    store = case.seed(frame=False)
    session = _stored(store)
    scope = HistoryScope("agent", "agent")
    summary_message = None
    if request.param == "native-after-text":
        seed_summary(store, session, scope, "Earlier recap")
        summary_message = compaction_summary_message("Earlier recap", run_local=False)
    native = native_settings(
        model,
        threshold=settings.threshold_tokens,
        history_generation=str(summary_message.content) if summary_message is not None else "",
    )
    assert native is not None
    native = replace(native, basis=replay_basis(session.summary.text if session.summary is not None else None, []))
    (run,) = session.runs
    run.model, run.model_provider = model.identity.id, model.identity.provider
    prompt, reply = run.messages
    # The seed was answered by the scripted route; restamp it as an answer from the native route.
    reply.meta = replace(reply.meta, request_identity=None, cache_routing=None)
    reply.provider_data = {"claude_blocks": [{"type": "text", "text": reply.content}]}
    record_native_checkpoint(reply, [], native)
    messages = (summary_message, prompt) if summary_message is not None else (prompt,)
    frame = ModelRequest(messages=messages, native_compaction=native, portable_replay=True)
    stamp_request_identity(reply, model, frame)
    assert store.save_interrupted_record(session, run) == "written"
    remember_fork_frame(warm_frame_key(store.path, scope, _SESSION), frame)
    install_model_providers(monkeypatch, {"default": model, "summary": case.xml})
    return case, store, model, native.route


def _run(name: str, text: str = _LARGE, *, session: str = _SESSION, at: int = _T0 + 1) -> RunRecord:
    return RunRecord(
        run_id=name,
        agent_id="agent",
        user_id=_REQUESTER,
        session_id=session,
        created_at=at,
        status=RunStatus.completed,
        metadata={"room_id": _ROOM, "requester_id": _REQUESTER, MATRIX_EVENT_ID_METADATA_KEY: f"$event-{name}"},
        messages=[
            Message(role="user", content=text, created_at=at),
            Message(role="assistant", content="Noted", created_at=at),
        ],
    )


def _stored(store: ConversationStore, session_id: str = _SESSION) -> ConversationSession:
    session = store.load_session(session_id)
    assert session is not None
    return session


def _usage_snapshots(store: ConversationStore) -> list[dict[str, Any]]:
    usage_table = store.names.usage
    with store.transaction(write=False) as connection:
        rows = connection.execute(
            f"SELECT usage_data FROM {relation(connection, usage_table)} WHERE session_id = ?",  # noqa: S608
            (_SESSION,),
        ).fetchall()
    return [json.loads(raw) for (raw,) in rows]


async def _pending(principal: PrincipalStore, *, thread_id: str | None = _THREAD) -> None:
    await principal.admit(
        InboundEvent(
            event_id="$pending",
            room_id=_ROOM,
            thread_id=thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=_REQUESTER,
            origin_server_ts=0,
            source={},
        ),
    )


def test_idle_config_inheritance_opt_out_and_threshold_exclusivity() -> None:
    """Scope overrides replace inherited thresholds without turning foreground compaction on."""
    config = _config(threshold_percent=0.4, threshold_tokens=None)
    config.agents["disabled"] = AgentConfig(display_name="Disabled", role="Test", compaction={"idle": None})
    config.agents["tuned"] = AgentConfig(
        display_name="Tuned",
        role="Test",
        compaction={"idle": {"threshold_tokens": 10000}},
    )
    config.teams["team"] = TeamConfig(
        display_name="Team",
        role="Test",
        agents=["agent"],
        compaction={"idle": {"enabled": False}},
    )
    assert config.resolve_scope("agent").history_settings.idle_compaction_enabled
    assert config.resolve_scope("disabled").history_settings.automatic_compaction
    assert not config.resolve_scope("disabled").history_settings.idle_compaction_enabled
    assert not config.resolve_scope("team").history_settings.idle_compaction_enabled
    tuned = config.resolve_scope("tuned").history_settings
    assert tuned.idle_compaction_enabled
    assert tuned.compaction_config.idle is not None
    assert tuned.compaction_config.idle.threshold_tokens == 10000
    assert tuned.compaction_config.idle.threshold_percent is None
    assert config.defaults.compaction is not None
    config.defaults.compaction.enabled = False
    assert not config.resolve_scope("tuned").history_settings.automatic_compaction
    with pytest.raises(ValidationError, match="threshold_percent"):
        IdleCompactionConfig(threshold_tokens=10, threshold_percent=0.4)
    with pytest.raises(ValidationError, match="threshold_percent"):
        AgentConfig(
            display_name="Bad",
            role="Test",
            compaction={"idle": {"threshold_tokens": 10, "threshold_percent": 0.4}},
        )


def test_retired_sweep_fields_do_not_prevent_config_load() -> None:
    """Previously authored sweep settings are ignored without changing idle controls or permitting typos."""
    idle = IdleCompactionConfig.model_validate({"idle_seconds": 120, "sweep_interval_seconds": 60})
    assert idle.idle_seconds == 120
    assert "sweep_interval_seconds" not in idle.model_dump()
    assert "sweep_interval_seconds" not in IdleCompactionConfig.model_json_schema()["properties"]
    with pytest.raises(ValidationError, match="sweap_interval_seconds"):
        IdleCompactionConfig.model_validate({"sweap_interval_seconds": 60})


@pytest.mark.parametrize(
    ("parent", "enabled"),
    [(None, True), (CompactionConfig(enabled=False), True), (CompactionConfig(enabled=False, idle=None), False)],
)
def test_reenabled_compaction_inherits_idle_unless_explicitly_disabled(
    parent: CompactionConfig | None,
    enabled: bool,
) -> None:
    """A disabled parent is not an idle opt-out unless the idle field was explicitly cleared."""
    config = _config()
    config.defaults.compaction = parent
    config.agents["agent"].compaction = CompactionOverrideConfig(enabled=True)
    history = config.resolve_scope("agent").history_settings
    assert history.automatic_compaction
    assert history.idle_compaction_enabled is enabled


@pytest.mark.parametrize(
    ("provider", "extra", "ttl", "offset"),
    [
        ("anthropic", {"extended_cache_time": False}, 240, 204),
        ("anthropic", {"extended_cache_time": True}, 3300, 3000),
        ("ollama", {}, 240, 204),
    ],
)
def test_default_window_tracks_warm_not_cold_ttl(
    provider: str,
    extra: dict[str, object],
    ttl: float,
    offset: float,
) -> None:
    """Catch the economics regression: fire before the conservative warm cutoff, not at the cold TTL."""
    config = _config()
    config.models["default"] = ModelConfig(provider=provider, id="test-model", extra_kwargs=extra)
    policy = resolve_idle_prompt_cache_policy(config, "default")
    assert policy is not None
    run = _run("fresh", at=_T0)
    assert idle_compaction_window(_T0, [run], policy=policy, idle_seconds_override=None, now=_T0) == (
        _T0 + offset,
        _T0 + ttl,
    )
    assert idle_compaction_window(_T0, [run], policy=policy, idle_seconds_override=None, now=_T0 + ttl) is None


@pytest.mark.parametrize(
    "model",
    [
        ModelConfig(provider="openai", id="test-model"),
        ModelConfig(provider="openai", id="test-model", extra_kwargs={"prompt_cache_retention": "24h"}),
        ModelConfig(provider="codex", id="test-model", extra_kwargs={"prompt_cache_retention": "24h"}),
        ModelConfig(provider="openrouter", id="google/gemini-4-neon"),
        ModelConfig(provider="google", id="gemini-4-neon"),
        ModelConfig(provider="ollama", id="test-model", extra_kwargs={"keep_alive": -1}),
    ],
)
def test_elastic_cache_has_a_window_only_with_an_idle_override(model: ModelConfig) -> None:
    """An explicit opt-in still has to leave room for an attempt while warm."""
    policy = resolve_idle_prompt_cache_policy(Config(models={"default": model}), "default")
    run = _run("fresh", at=_T0)
    window = partial(idle_compaction_window, _T0, [run], policy=policy, now=_T0)
    assert window(idle_seconds_override=None) is None
    assert window(idle_seconds_override=60) == (_T0 + 60, _T0 + 240)
    assert window(idle_seconds_override=225) is None


def test_quiet_time_uses_turn_end_and_storage_touch_without_moving_cache_expiry() -> None:
    """Long thinking and trailing writes only delay firing; neither can extend warmth."""
    run = _run("long", at=_T0 + 190)
    reply = run.messages[-1]
    reply.metrics.duration = 190
    window = partial(idle_compaction_window, visible_runs=[run], policy=FIXED_5M_PROMPT_CACHE, now=_T0 + 190)
    assert window(_T0 + 191, idle_seconds_override=None) == (_T0 + 221, _T0 + 240)
    assert window(_T0 + 200, idle_seconds_override=None) is None
    reply.metrics.duration = 250
    assert window(_T0 + 190, idle_seconds_override=None) is None
    reply.metrics.duration = 0
    late = _run("late", at=_T0 + 990)
    late.messages[-1].from_history = True
    policy = resolve_idle_prompt_cache_policy(
        Config(
            models={
                "extended": ModelConfig(provider="anthropic", id="test", extra_kwargs={"extended_cache_time": True}),
            },
        ),
        "extended",
    )
    window = partial(idle_compaction_window, visible_runs=[run, late], policy=policy, now=_T0 + 1000)
    assert window(_T0 + 1000, idle_seconds_override=120) == (_T0 + 1120, _T0 + 3490)
    assert window(_T0 + 1000, idle_seconds_override=2480) is None


@pytest.mark.asyncio
async def test_ended_unconsumed_job_blocks_idle_compaction(idle_compaction_env: _Environment) -> None:
    """A conversation with no live work still blocks while an ended job awaits reporting."""
    case = idle_compaction_env
    runtime = await tool_job_runtime(case.paths.storage_root)
    blocked, _ = case.bot.idle_blocker(_ROOM, _THREAD)
    owner = case.bot.build_execution_identity(target=_TARGET, user_id=_REQUESTER)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved answer")

    try:
        with background_runtime_scope(case.paths, runtime):
            assert not blocked()
            await start_job(
                runtime,
                "ended",
                tool_name="example",
                depth=0,
                adapter={},
                owner=owner,
                operation=operation,
            )
            await wait_for_status(runtime, "ended", "completed")
            assert not runtime.live_jobs()
            assert blocked()
            waited = await runtime.wait("ended", owner=owner, depth=0)
            await runtime.acknowledge_wait("ended", waited.claim)
            assert not blocked()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_turn_coalesces_and_worker_sleeps_to_the_warm_deadline(idle_compaction_env: _Environment) -> None:
    """An empty worker wakes on turn completion and reschedules without polling."""
    case = idle_compaction_env
    store = case.seed()
    await case.service.sync(case.config)
    try:
        await asyncio.sleep(0)
        case.note()
        case.note()
        assert len(case.service._pending) == 1
        case.now = next(iter(case.service._pending.values())).wake_at
        async with asyncio.timeout(5):
            while case.service._sleep_until != _T0 + 204:  # noqa: ASYNC110 - Observe the scheduler waiting on its event.
                await asyncio.sleep(0.01)
            assert not case.model.requests
            case.now = _T0 + 204
            case.service._wake.set()  # Deliver the fake clock's deadline.
            while case.service._pending or case.bot.response_admission_gate.in_flight_response_count:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        (request,) = case.model.requests
        assert [message.role for message in request.messages] == ["user", "assistant", "user"]
        assert _stored(store).summary is not None
        assert not case.xml.requests
    finally:
        await case.service.stop()


def _configure_idle_budget(case: _Environment, case_kind: str) -> None:
    pricing = ModelPricing(input=1, output=1)
    case.config.models["default"].pricing = pricing
    cold_route = case_kind in {"fallback", "per-user-fallback", "no-caps"}
    if cold_route:
        case.config.models["cold"] = ModelConfig(provider="openai", id="cold", pricing=pricing)
        case.config.agents["agent"].model = "cold"
    case.config.budgets = BudgetsConfig(
        fallback_model="default" if cold_route else "summary",
        monthly_limit_usd=None if case_kind in {"per-user-fallback", "no-caps"} else 1,
    )
    spender = _REQUESTER if cold_route or case_kind == "over-cap" else _FIXED_REPLY_REQUESTER
    monitor = budget_monitor_with_spend(case.paths, {} if case_kind == "private" else {spender: 2})
    if case_kind == "per-user-fallback":
        monitor.caps.set(_REQUESTER, 1, updated_by="test", now=monitor.clock())
    case.service.budget_monitor = monitor


def _script_idle_budget_summary(case: _Environment, *, check_requester: bool) -> None:
    async def check_execution_identity() -> None:
        assert require_tool_runtime_context().execution_identity.requester_id == _REQUESTER

    reply = summary_turn("Short summary", usage=usage(input_tokens=2500, output_tokens=15, cache_read_tokens=2400))
    steps = summary_steps(reply)
    case.model.turns[:] = [[Await(check_execution_identity), *steps] if check_requester else steps]


def _configure_conversation_database(case: _Environment, conversation_database: ResolvedStoreDatabase) -> None:
    if conversation_database.backend == "postgres":
        assert conversation_database.database_url is not None
        case.paths = case.bot.paths = case.service.runtime_paths = replace(
            case.paths,
            process_env={"TEST_DATABASE_URL": conversation_database.database_url},
        )
        case.config.session_storage = StoreDatabaseConfig(
            backend="postgres",
            database_url_env="TEST_DATABASE_URL",
            postgres_schema=conversation_database.postgres_schema,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_kind",
    ["under-cap", "over-cap", "unattributed", "fallback", "per-user-fallback", "no-caps", "team", "private"],
)
async def test_idle_worker_compacts_a_frame_from_reply_preparation(
    idle_compaction_env: _Environment,
    conversation_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    case_kind: str,
) -> None:
    """A fixed reply requeues the stored answer's frame, but no store is probed when no budget can make it eligible."""
    case = idle_compaction_env
    _configure_conversation_database(case, conversation_database)
    scope = HistoryScope("agent", "agent")
    identity = None
    if case_kind == "team":
        case.config.teams["team"] = TeamConfig(display_name="Team", role="Help", model="default", agents=["agent"])
        scope = HistoryScope("team", "team")
    elif case_kind == "private":
        case.config.agents["agent"].private = AgentPrivateConfig(per="user")
        identity = case.bot.build_execution_identity(target=_TARGET, user_id=_REQUESTER)
    _configure_idle_budget(case, case_kind)
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: _T0)
    await prepare_history_for_run_for_test(
        agent_name=scope.scope_id,
        scope=scope,
        active_model_name="default",
        full_prompt=_LARGE,
        session_id=_SESSION,
        runtime_paths=case.paths,
        config=case.config,
        execution_identity=identity,
        model=case.model,
    )
    context = load_scope_session(scope, _SESSION, case.paths, case.config, identity)
    run = _run("warm", at=_T0)
    if case_kind == "unattributed":
        run.user_id = None
    run.model, run.model_provider = case.model.identity.id, case.model.identity.provider
    run.messages[-1].metrics = usage(input_tokens=2500, output_tokens=10)
    stamp_request_identity(run.messages[-1], case.model, ModelRequest(messages=tuple(run.messages[:1])))
    stored_run = TeamRunRecord.from_dict({**run.to_dict(), "team_id": scope.scope_id}) if scope.kind == "team" else run
    assert context.storage.save_run(context.first_session(), stored_run, record_usage=False) == "written"

    _script_idle_budget_summary(case, check_requester=case_kind == "under-cap")
    probe = Mock(wraps=scope_session_storage_identity)
    load = Mock(wraps=load_scope_session)
    monkeypatch.setattr(idle_compaction_runtime, "scope_session_storage_identity", probe)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", load)
    case.service.note_turn_finished(scope.scope_id, _TARGET, _REQUESTER)
    case.service.note_turn_finished(scope.scope_id, _TARGET, _FIXED_REPLY_REQUESTER)
    case.now += 204
    await case.due()

    if case_kind == "no-caps":
        assert (probe.call_count, load.call_count) == (0, 0)
    eligible = case_kind not in {"over-cap", "no-caps"}
    assert len(case.model.requests) == int(eligible)
    assert (_stored(context.storage).summary is not None) is eligible
    assert not case.xml.requests
    snapshots = _usage_snapshots(context.storage)
    if eligible:
        (snapshot,) = snapshots
        assert snapshot["user_id"] == run.user_id
        assert snapshot["model"] == case.model.identity.id
    else:
        assert not snapshots


@pytest.mark.asyncio
async def test_idle_completion_logs_usage_and_attempt_attribution(idle_compaction_env: _Environment) -> None:
    """The model call inherits the idle attempt's context; the commit log reports the actual summary usage."""
    case = idle_compaction_env
    store = case.seed()
    assert store.patch_run_metadata(
        _SESSION,
        "warm",
        {
            AI_RUN_METADATA_KEY: {
                "prepared_context": {"tokens": 2_900},
                "compaction": {"replay_plan": {"mode": "configured", "estimated_tokens": 2_500}},
            },
        },
    )
    case.note()
    case.now += 204

    scope_fields = {
        "agent_id": "agent",
        "session_id": _SESSION,
        "room_id": _ROOM,
        "thread_id": _THREAD,
        "requester_id": _REQUESTER,
    }
    correlation_id: str | None = None

    async def check_attribution() -> None:
        nonlocal correlation_id
        correlation_id = require_tool_runtime_context().turn_id
        assert correlation_id is not None
        assert correlation_id.startswith("idle-compact:")
        expected = {**scope_fields, "correlation_id": correlation_id, "kind": "idle_compaction"}
        assert current_llm_request_log_context() == expected
        assert expected.items() <= get_contextvars().items()
        case.now += 5  # Report the cache age at the start, not after model latency.

    reply = summary_turn("Short summary", usage=usage(input_tokens=2500, output_tokens=15, cache_read_tokens=2400))
    case.model.turns[:] = [[Await(check_attribution), *summary_steps(reply)]]
    with capture_logs(processors=[merge_contextvars]) as logs:
        await case.due()
    (event,) = [log for log in logs if log["event"] == "Idle compaction completed"]
    assert (event["log_level"], event["kind"]) == ("info", "idle")
    assert scope_fields.items() <= event.items()
    assert event["correlation_id"] == correlation_id
    assert event["before_tokens"] > event["after_tokens"] > 0
    assert (event["input_tokens"], event["cache_read_tokens"]) == (2500, 2400)
    assert (event["idle_elapsed_s"], event["cache_age_s"]) == (204.0, 204.0)
    assert isinstance(event["duration_ms"], int)
    assert event["duration_ms"] >= 0
    session = _stored(store)
    assert session.summary is not None
    pending = read_scope_state(session).pending_idle_compaction
    assert pending is not None
    assert pending.started_at == (_T0 + 204) * 1000
    assert pending.duration_ms == event["duration_ms"]
    assert pending.summary_row_id == latest_summary_row_id(store, session)
    assert pending.history_budget_tokens == 12_000 - 500 - (2_900 - 2_500)


async def _redact_warm_run(store: ConversationStore, session: ConversationSession) -> None:
    async def redactions(events: tuple[str, ...]) -> dict[str, str | None]:
        return dict.fromkeys(event for event in events if event == "$event-warm")

    assert await remove_history_of_redacted_events(store, session, redactions) == ["$event-warm"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warm_idle", "redact"),
    [("text", False), ("native", False), ("native", True)],
    indirect=["warm_idle"],
)
async def test_idle_compaction_marker_survives_stopping_during_after_hook(
    warm_idle: _WarmIdle,
    *,
    redact: bool,
) -> None:
    """Drain completion on shutdown, but don't persist a marker if the hook redacted its committed checkpoint."""
    case, store, _, route = warm_idle
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        assert ctx.kind == "idle"
        entered.set()
        await release.wait()
        finished.set()

    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("idle-after", [after])]))
    case.note()
    case.now += 204
    await case.service.sync(case.config)
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            committed = _stored(store)
            if route is None:
                assert committed.summary is not None
            else:
                assert after_checkpoint_items(committed.runs[-1].messages[-1], route)
            if redact:
                await _redact_warm_run(store, committed)
            stop = asyncio.create_task(case.service.stop())
            await asyncio.sleep(0)  # Let stop issue cancellation before releasing the hook.
            release.set()
            await stop
    finally:
        release.set()
        await case.service.stop()

    session = _stored(store)
    assert finished.is_set()
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()
    pending = read_scope_state(session).pending_idle_compaction
    if redact:
        assert pending is None
    else:
        assert pending is not None
        assert pending.summary_row_id == latest_summary_row_id(store, session)
        assert pending.checkpoint_route == route


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warm_idle", "replacing"),
    [("text", False), ("native", False), ("cold", False), ("cold", True)],
    indirect=["warm_idle"],
)
async def test_idle_drains_a_handed_off_write(  # noqa: PLR0915 - one harness checks all durability boundaries
    warm_idle: _WarmIdle,
    monkeypatch: pytest.MonkeyPatch,
    *,
    replacing: bool,
) -> None:
    """An admitted write drains commit, after-hook, and pending marker inside the lock, then releases cleanly."""
    case, store, _, route = warm_idle
    loop, writing, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    persist = persist_native_after_checkpoint if route is not None else append_compaction_chunk
    real_set_pending = set_pending_idle_compaction
    after_events: list[CompactionHookContext] = []
    lock_held_at_marker: list[bool] = []

    def held_write(opened: ConversationStore, **kwargs: Any) -> bool:  # noqa: ANN401
        loop.call_soon_threadsafe(writing.set)
        assert release.wait(timeout=10)
        return persist(opened, **kwargs)

    def checked_set_pending(opened: ConversationStore, **kwargs: Any) -> None:  # noqa: ANN401
        lock_held_at_marker.append(case.bot.lifecycle._conversation_for(_TARGET).lock.locked())
        real_set_pending(opened, **kwargs)

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        assert case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
        assert case.bot.lifecycle._conversation_for(_TARGET).lock.locked()
        after_events.append(ctx)

    if route is None:
        monkeypatch.setattr(history_compaction, "append_compaction_chunk", held_write)
    else:
        monkeypatch.setattr(native_checkpoint, "persist_native_after_checkpoint", held_write)
    monkeypatch.setattr(idle_compaction, "set_pending_idle_compaction", checked_set_pending)
    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("idle-after", [after])]))
    case.note()
    case.now += 204
    await case.service.sync(case.config)
    try:
        async with asyncio.timeout(5):
            await writing.wait()
            if replacing:
                with case.bot.response_admission_gate.defer_idle_work():
                    assert case.service._long_attempt is not None
                    _, attempt = case.service._long_attempt
                    case.service.preempt_for_replacement()
                    release.set()
                    with suppress(asyncio.CancelledError):
                        await attempt
                    assert not case.service._pending  # A terminal commit is not replacement work.
            else:
                stop = asyncio.create_task(case.service.stop())
                await asyncio.sleep(0)  # Cancel while the handed-off write still holds the lock.
                release.set()
                await stop
    finally:
        release.set()
        await case.service.stop()

    assert lock_held_at_marker == [True]
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()
    session = _stored(store)
    (event,) = after_events
    assert event.kind == "idle"
    pending = read_scope_state(session).pending_idle_compaction
    assert pending is not None
    if route is None:
        assert session.summary is not None
        assert event.transcript
        assert pending.summary_row_id == latest_summary_row_id(store, session)
        assert pending.checkpoint_message_id is None
    else:
        answer = session.runs[-1].messages[-1]
        assert after_checkpoint_items(answer, route) == [_SIGNED_CHECKPOINT]
        assert (pending.checkpoint_message_id, pending.checkpoint_route) == (answer.id, route)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warm_idle", "change"),
    [(kind, change) for kind in ("text", "native") for change in (None, "redacted", "replaced")]
    + [("native", "checkpoint"), ("native-after-text", None)],
    indirect=["warm_idle"],
)
async def test_pending_idle_compaction_reaches_only_a_visible_reply_with_the_same_boundary(
    warm_idle: _WarmIdle,
    change: str | None,
) -> None:
    """A fresh prep attaches the stored compaction only while its summary or checkpoint is current."""
    case, store, model, route = warm_idle
    await case.run_after_quiet(204)
    session = _stored(store)
    pending = read_scope_state(session).pending_idle_compaction
    assert pending is not None
    assert pending.summary_row_id == latest_summary_row_id(store, session)
    assert pending.checkpoint_route == route
    if route is not None:
        answer = session.runs[-1].messages[-1]
        assert pending.checkpoint_message_id == answer.id
        assert after_checkpoint_items(answer, route) == [_SIGNED_CHECKPOINT]
        assert pending.history_budget_tokens == 12_000 - 500

    prepare = partial(
        prepare_history_for_run_for_test,
        agent_name="agent",
        full_prompt="What's next?",
        session_id=_SESSION,
        runtime_paths=case.paths,
        config=case.config,
        execution_identity=None,
        model=model,
        storage=store,
    )
    await prepare()  # Quiet turns have no lifecycle.
    assert read_scope_state(_stored(store)).pending_idle_compaction == pending

    if change == "redacted":
        await _redact_warm_run(store, session)
    elif change == "replaced":
        # Change only the summary row, leaving the native anchor visible.
        text = session.summary.text if session.summary is not None else "Recap"
        seed_summary(store, session, HistoryScope("agent", "agent"), text)
    elif change == "checkpoint":
        assert route is not None
        run = _run("newer", "A new question")
        checkpoint = after_checkpoint_state(route, replay_basis(None, [*session.runs, run]), [_SIGNED_CHECKPOINT])
        run.messages[-1].provider_data = {AFTER_CHECKPOINT_KEY: checkpoint}
        assert store.save_run(session, run, record_usage=False) == "written"

    recorder, notice = ReplyCompactions(), RecordingCompactionLifecycle()
    await prepare(compaction_lifecycle=ReplyCompactionLifecycle(recorder, notice))
    assert not notice.events
    if change is None:
        assert recorder.content() == [
            {
                "id": pending.id,
                "phase": "pre_turn",
                "mode": "idle",
                "after_tool": 0,
                "status": "success",
                "started_at": pending.started_at,
                "duration_ms": pending.duration_ms,
                "summary_model": pending.summary_model,
                "before_tokens": pending.before_tokens,
                "after_tokens": pending.after_tokens,
                "runs_before": 1,
                "compacted_run_count": 1,
                "history_budget_tokens": pending.history_budget_tokens,
            },
        ]
        assert read_scope_state(_stored(store)).pending_idle_compaction == pending
        await recorder.mark_delivered(recorder.content())
    else:
        assert recorder.content() is None
    assert read_scope_state(_stored(store)).pending_idle_compaction is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "no-frame",
        "no-policy",
        "expired",
        "wrong-prefix",
        "small",
        "small-wrong-prefix",
        "expires-at-dispatch",
        "policy-reloaded",
        "opt-out",
        "override-too-late",
    ],
)
async def test_ineligible_snapshot_never_sends(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    """Both the cheap admission checks and exact fork admission fail closed."""
    case = idle_compaction_env
    store = case.seed(
        frame=reason != "no-frame",
        wrong_frame=reason.endswith("wrong-prefix"),
        text="Small" if reason.startswith("small") else _LARGE,
        report_usage=reason != "small-wrong-prefix",
    )
    if reason == "no-policy":
        case.config.models["default"] = ModelConfig(provider="synthetic", id="scripted-model", context_window=12_000)
    if reason == "override-too-late":
        case.idle.idle_seconds = 225
    load = Mock(wraps=load_scope_session)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", load)
    case.note()
    if reason == "opt-out":
        case.idle.enabled = False
    if reason in {"expires-at-dispatch", "policy-reloaded"}:
        read_tag = case.bot.client.room_get_state_event

        async def change_before_dispatch(*_args: str) -> nio.RoomGetStateEventError:
            read_tag.side_effect = None
            if reason == "expires-at-dispatch":
                case.now = _T0 + 240
            else:
                case.config = case.config.model_copy(deep=True)
                case.idle.enabled = False
            return read_tag.return_value

        read_tag.side_effect = change_before_dispatch
    case.now += 240 if reason == "expired" else 225
    with capture_logs() as logs:
        await case.due()
    skipped = [log for log in logs if log["event"] == "Idle compaction skipped"]
    if reason in {"wrong-prefix", "expires-at-dispatch"}:
        (event,) = skipped
        assert (event["log_level"], event["kind"]) == ("info", "idle")
        assert event["reason"] == ("cache_not_warm" if reason == "wrong-prefix" else "cache_cold")
        if reason == "wrong-prefix":
            assert event["request_tokens"] >= event["threshold_tokens"]
            assert event["cache_reason"] == "prefix_mismatch"
            assert (event["idle_elapsed_s"], event["cache_age_s"]) == (225.0, 225.0)
    else:
        assert not skipped
    if reason in {"no-frame", "no-policy", "opt-out"}:
        load.assert_not_called()
    assert not case.model.requests
    assert not case.xml.requests
    assert _stored(store).summary is None
    assert not case.service._pending


@pytest.mark.asyncio
async def test_idle_compaction_uses_the_live_agent_zone(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a cache-warm, otherwise eligible fork cannot send outside the agent's live zone."""
    case = idle_compaction_env
    store = case.seed()
    case.note()
    case.config.agents["agent"].allow_ai_tags = []
    denials: list[AIPolicyError] = []

    def build(*args: object, **kwargs: object) -> ModelProvider:
        try:
            return build_model_provider(*args, **kwargs)
        except AIPolicyError as error:
            denials.append(error)
            raise

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", build)
    case.now += 225
    await case.due()
    [denial] = denials
    assert denial.scope == "agents.agent"
    assert _stored(store).summary is None


@pytest.mark.asyncio
@pytest.mark.parametrize("first_read", ["resolved", "transient", "transient-expired"])
async def test_resolved_threads_and_tag_errors_fail_closed(idle_compaction_env: _Environment, first_read: str) -> None:
    """Retry a transient read only while warm; never assume a failed read means unresolved."""
    case = idle_compaction_env
    store = case.seed()
    read_tag = case.bot.client.room_get_state_event
    resolved = first_read == "resolved"
    if resolved:
        read_tag.return_value = nio.RoomGetStateEventResponse(
            {"set_by": _REQUESTER, "set_at": "2025-10-09T08:53:20Z"},
            THREAD_TAGS_EVENT_TYPE,
            json.dumps([_THREAD, RESOLVED_THREAD_TAG], separators=(",", ":")),
            _ROOM,
        )
    else:
        read_tag.side_effect = [
            nio.RoomGetStateEventError("Unavailable", status_code="M_UNKNOWN"),
            read_tag.return_value,
        ]
    await case.run_after_quiet(204)
    assert not case.model.requests
    assert _stored(store).summary is None
    read_tag.assert_awaited_once()
    if not resolved:
        (candidate,) = case.service._pending.values()
        case.now = _T0 + 240 if first_read == "transient-expired" else candidate.wake_at
        await case.due()
        assert len(case.model.requests) == (first_read == "transient")
    assert not case.xml.requests
    assert not case.service._pending


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["quota", "credentials", "oversized", "output-limit"])
async def test_fork_failure_never_tries_a_cold_model(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A runtime model chain and a separate XML summarizer still permit only the warmed route."""
    case = idle_compaction_env
    store = case.seed()
    fallback = summary_model(default="Cold fallback must not run")
    provider = WrappedProvider(
        case.model,
        partial(
            fallback_stream,
            model_name="default",
            chain=[ChainModel("fallback", 12_000, lambda: fallback, failure)],
            cooldown_key=f"idle-{failure}",
        ),
    )
    install_model_providers(monkeypatch, {"default": provider, "summary": case.xml})
    if failure in {"quota", "credentials"}:

        async def reject() -> None:
            if failure == "quota":
                msg = "Quota"
                raise ProviderError(msg, provider="OpenAI", code=QUOTA_EXHAUSTED)
            msg = "Credentials"
            raise AuthenticationFailed(msg, provider="OpenAI")

        case.model.turns[:] = [[Await(reject)]]
    else:
        answer = _LARGE * 5 if failure == "oversized" else summary_turn(None, stop_reason="output_limit")
        case.model.turns[:] = [summary_steps(answer)]
    case.note()
    case.service.note_turn_finished("agent", _TARGET, _FIXED_REPLY_REQUESTER)
    case.now += 204
    with capture_logs(processors=[merge_contextvars]) as logs:
        await case.due()
    (event,) = [log for log in logs if log["event"] in {"Idle compaction skipped", "Idle compaction failed"}]
    assert (event["log_level"], event["requester_id"]) == ("warning", _REQUESTER)
    if failure in {"oversized", "output-limit"}:
        assert (event["kind"], event["reason"]) == ("idle", "summary_budget_exceeded")
    else:
        assert event["event"] == "Idle compaction failed"
    assert len(case.model.requests) == 1
    assert not fallback.requests
    assert not case.xml.requests
    assert not case.service._pending
    assert _stored(store).summary is None


def _make_runner(
    case: _Environment,
) -> tuple[ResponseRunner, ActiveRunPublisher, list[list[str | None]], asyncio.Event]:
    client = case.bot.client
    published: list[list[str | None]] = []
    state_written = asyncio.Event()

    async def room_put_state(
        *,
        room_id: str,
        event_type: str,
        content: dict[str, Any],
        state_key: str,
    ) -> nio.RoomPutStateResponse:
        assert (room_id, event_type, state_key) == (_ROOM, ACTIVE_RUNS_EVENT_TYPE, "@mindroom_agent:example.org")
        published.append([entry["thread_id"] for entry in content["threads"]])
        state_written.set()
        return nio.RoomPutStateResponse("$state", room_id)

    client.room_typing = AsyncMock(return_value=nio.RoomTypingResponse(_ROOM))
    client.room_put_state = AsyncMock(side_effect=room_put_state)
    publisher = ActiveRunPublisher(get_client=lambda: client, user_id="@mindroom_agent:example.org")
    deps = SimpleNamespace(
        agent_name="agent",
        runtime=case.bot,
        runtime_paths=case.paths,
        knowledge_access=Mock(),
        logger=Mock(),
        tool_runtime=SimpleNamespace(hook_context=SimpleNamespace(registry=HookRegistry.empty())),
        replies=SimpleNamespace(span_scope=nullcontext),
        approval_store=SimpleNamespace(approval_continuation_for_source=AsyncMock(return_value=None)),
        retry_approval_sources=Mock(),
    )
    runner = runner_for(cast("Any", deps))
    runner.lifecycle_coordinator = case.bot.lifecycle
    runner.active_runs = publisher
    return runner, publisher, published, state_written


@pytest.mark.asyncio
@pytest.mark.parametrize("race", ["sqlite", "disabled", "journal-before-lock"])
async def test_inflight_summary_cannot_overwrite_changed_history_or_bypass_blockers(
    idle_compaction_env: _Environment,
    race: str,
) -> None:
    """SQLite CAS and live config checks reject stale commits; pre-lock pending journal work retries."""
    case = idle_compaction_env
    store = case.seed()

    async def change() -> None:
        if race == "sqlite":
            store.save_run(_stored(store), _run("out-of-band"), record_usage=False)
        elif race == "disabled":
            case.idle.enabled = False

    if race == "journal-before-lock":
        await _pending(case.bot.principal)
    else:
        case.model.turns[:] = [[Await(change), *summary_steps("Should never commit")]]
    case.note()
    case.now += 204
    with capture_logs() as logs:
        await case.due()
    assert not any(log["event"] == "Idle compaction completed" for log in logs)
    assert len(case.model.requests) == (0 if race == "journal-before-lock" else 1)
    assert not case.xml.requests
    assert bool(case.service._pending) is (race == "journal-before-lock")
    assert _stored(store).summary is None
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()


def _hold() -> tuple[Await, asyncio.Event, asyncio.Event]:
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        entered.set()
        await release.wait()

    return Await(hold), entered, release


def _pause_idle_model(case: _Environment, summary: str) -> tuple[asyncio.Event, asyncio.Event]:
    hold, in_request, release_idle = _hold()
    case.model.turns[:] = [[hold, *summary_steps(summary)]]
    case.note()
    case.now += 204
    return in_request, release_idle


@pytest.mark.asyncio
async def test_human_reply_waits_on_idle_compaction_with_waiter_owned_cue_and_idle_badge(
    idle_compaction_env: _Environment,
) -> None:
    """Idle compaction stays silent under lock; an arriving visible human reply publishes Working without typing I/O."""
    case = idle_compaction_env
    store = case.seed()
    in_request, release_idle = _pause_idle_model(case, "Compacted project summary.")
    reply_started = asyncio.Event()
    runner, publisher, published, state_written = _make_runner(case)

    visible_req = _plain_request(_TARGET, source_event_id="$user-msg")

    recorder, notice = ReplyCompactions(), RecordingCompactionLifecycle()
    cue_released_before_turn: list[bool] = []

    async def run_reply() -> Owned:
        reply_started.set()
        cue_released_before_turn.append(
            publisher.active_thread_ids_for_room(_ROOM) == frozenset() and case.bot.client.room_typing.await_count == 0,
        )
        await prepare_history_for_run_for_test(
            agent_name="agent",
            full_prompt="What's next?",
            session_id=_SESSION,
            runtime_paths=case.paths,
            config=case.config,
            execution_identity=None,
            model=case.model,
            storage=store,
            compaction_lifecycle=ReplyCompactionLifecycle(recorder, notice),
        )
        return Owned()

    idle_task = asyncio.create_task(case.due())
    try:
        async with asyncio.timeout(5):
            await in_request.wait()
            assert case.bot.lifecycle._conversation_for(_TARGET).lock.locked()
            # Idle compaction itself emits zero Matrix messages, zero Working state, and zero typing.
            assert publisher.active_thread_ids_for_room(_ROOM) == frozenset()
            assert published == []
            assert (case.bot.client.room_typing.await_count, case.bot.client.room_send.await_count) == (0, 0)

            reply_task = asyncio.create_task(
                runner._run_locked_response_lifecycle(visible_req, response_kind="ai", locked_operation=run_reply),
            )
            await state_written.wait()
            assert not reply_started.is_set()
            assert not idle_task.done()
            assert publisher.active_thread_ids_for_room(_ROOM) == frozenset({_THREAD})
            assert published == [[_THREAD]]
            assert case.bot.client.room_typing.await_count == 0

            state_written.clear()
            release_idle.set()
            await asyncio.gather(idle_task, reply_task)
            await state_written.wait()
    finally:
        release_idle.set()
        publisher.cancel()

    summary, entries = _stored(store).summary, recorder.content()
    assert reply_started.is_set()
    assert cue_released_before_turn == [True]
    assert published == [[_THREAD], []]
    assert case.bot.client.room_typing.await_count == 0
    assert summary is not None
    assert summary.text == "Compacted project summary."
    assert entries is not None
    assert [entry["mode"] for entry in entries] == ["idle"]
    assert not notice.events
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()


@pytest.mark.asyncio
async def test_non_human_turn_waiting_on_idle_compaction_does_not_publish_working(
    idle_compaction_env: _Environment,
) -> None:
    """Managed-bot and non-human turns waiting on a busy conversation lock must not publish Working."""
    case = idle_compaction_env
    case.seed()
    in_request, release_idle = _pause_idle_model(case, "Compacted summary.")
    bot_started = asyncio.Event()
    runner, publisher, published, _ = _make_runner(case)

    base_req = _plain_request(_TARGET, source_event_id="$bot-msg")
    bot_origin = replace(
        base_req.response_envelope.origin,
        requester_kind=SenderKind.MANAGED_ENTITY,
        requester_id="@mindroom_other:example.org",
    )
    bot_req = replace(base_req, response_envelope=replace(base_req.response_envelope, origin=bot_origin))
    quiet_origin = replace(base_req.response_envelope.origin, source_kind=SILENT_SCHEDULE_SOURCE_KIND)
    scheduled_origin = replace(base_req.response_envelope.origin, intent=TurnIntent.SCHEDULED_FIRE)
    assert bot_origin.active_human_requester_id is None
    assert all(
        runner._lock_wait_indicator(req) is None
        for req in (
            bot_req,
            replace(base_req, participation=ParticipationConfig()),
            replace(base_req, contact=cast("Any", (SimpleNamespace(), "a"))),
            replace(base_req, response_envelope=replace(base_req.response_envelope, origin=quiet_origin)),
            replace(base_req, response_envelope=replace(base_req.response_envelope, origin=scheduled_origin)),
        )
    )

    async def run_bot_turn() -> Owned:
        bot_started.set()
        return Owned()

    idle_task = asyncio.create_task(case.due())
    try:
        async with asyncio.timeout(5):
            await in_request.wait()
            bot_task = asyncio.create_task(
                runner._run_locked_response_lifecycle(bot_req, response_kind="ai", locked_operation=run_bot_turn),
            )
            await asyncio.sleep(0.02)
            assert not bot_started.is_set()
            assert publisher.active_thread_ids_for_room(_ROOM) == frozenset()
            assert published == []
            assert case.bot.client.room_typing.await_count == 0

            release_idle.set()
            await asyncio.gather(idle_task, bot_task)
    finally:
        release_idle.set()
        publisher.cancel()

    assert bot_started.is_set()
    assert published == []
    assert case.bot.client.room_typing.await_count == 0
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()


@pytest.mark.asyncio
async def test_waiting_behind_normal_reply_lock_does_not_activate_lock_wait_cue(
    idle_compaction_env: _Environment,
) -> None:
    """Waiting behind a normal reply lock (pins == 0) must not re-activate Working via on_lock_wait."""
    case = idle_compaction_env
    runner, publisher, published, _ = _make_runner(case)
    first_entered, release_first, second_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    first_req = _plain_request(_TARGET, source_event_id="$human-1")
    second_req = _plain_request(_TARGET, source_event_id="$human-2")

    async def hold_reply() -> Owned:
        first_entered.set()
        await release_first.wait()
        return Owned()

    async def second_reply() -> Owned:
        second_started.set()
        return Owned()

    first_task = asyncio.create_task(
        runner._run_locked_response_lifecycle(first_req, response_kind="ai", locked_operation=hold_reply),
    )
    try:
        async with asyncio.timeout(5):
            await first_entered.wait()
            assert case.bot.lifecycle._conversation_for(_TARGET).pins == 0
            second_task = asyncio.create_task(
                runner._run_locked_response_lifecycle(second_req, response_kind="ai", locked_operation=second_reply),
            )
            await asyncio.sleep(0.02)
            assert not second_started.is_set()
            assert publisher.active_thread_ids_for_room(_ROOM) == frozenset()
            assert published == []
            release_first.set()
            await asyncio.gather(first_task, second_task)
    finally:
        release_first.set()
        publisher.cancel()

    assert second_started.is_set()
    assert published == []
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()


@pytest.mark.asyncio
async def test_interactive_selection_waiting_on_idle_compaction_publishes_working(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interactive selections publish Working while waiting on conversation.lock held by idle compaction."""
    case = idle_compaction_env
    case.seed()
    in_request, release_idle = _pause_idle_model(case, "Compacted summary.")
    selection_handled = asyncio.Event()
    runner, publisher, published, state_written = _make_runner(case)

    tracked_tasks: list[asyncio.Task[None]] = []
    cue_released_on_acquire: list[bool] = []

    def track_inbox(coro: Coroutine[Any, Any, None], **_kw: object) -> None:
        tracked_tasks.append(asyncio.create_task(coro))

    runner.inbox = cast("Any", SimpleNamespace(track_inbox_response=track_inbox))
    selections = InteractiveSelections(
        InteractiveSelectionsDeps(
            logger=cast("Any", Mock()),
            runtime_paths=case.paths,
            agent_name="agent",
            resolver=cast("Any", Mock()),
            ingress=cast("Any", Mock()),
            response_runner=runner,
            delivery_gateway=cast("Any", Mock()),
            turn_store=cast(
                "Any",
                SimpleNamespace(
                    attach_response_context=lambda record, **_kw: record,
                    response_history_scope=lambda _action: SimpleNamespace(),
                ),
            ),
            visible_responses=cast("Any", Mock()),
            retry_dispatch_sources=Mock(),
            settle_dispatch_sources=AsyncMock(),
            dispatch_source_is_terminal=AsyncMock(return_value=False),
            active_runs=publisher,
            can_publish_active_run=lambda _room_id: True,
        ),
    )

    async def handle_selection(*_args: object, **_kwargs: object) -> bool:
        selection_handled.set()
        cue_released_on_acquire.append(publisher.active_thread_ids_for_room(_ROOM) == frozenset())
        return True

    monkeypatch.setattr(selections, "_handle_interactive_selection", handle_selection)
    room = nio.MatrixRoom(_ROOM, "@mindroom_agent:example.org")
    dispatch = InteractiveSelectionDispatch(
        selection=InteractiveSelection("$q1", "Choose", "1", "A", "a", _THREAD),
        response_target=_TARGET,
        answer_source_kind="message",
    )
    facts = IngressFacts(
        physical_sender="@user:example.org",
        source_kind="message",
        lane_requester_id="@user:example.org",
    )

    idle_task = asyncio.create_task(case.due())
    try:
        async with asyncio.timeout(5):
            await in_request.wait()
            await selections._start_interactive_selection(room, dispatch, facts=facts, source_event_id="$sel-1")
            await state_written.wait()
            assert not selection_handled.is_set()
            assert not idle_task.done()
            assert publisher.active_thread_ids_for_room(_ROOM) == frozenset({_THREAD})
            assert published == [[_THREAD]]
            assert case.bot.client.room_typing.await_count == 0

            state_written.clear()
            release_idle.set()
            await asyncio.gather(idle_task, *tracked_tasks)
            await state_written.wait()
    finally:
        release_idle.set()
        publisher.cancel()

    assert selection_handled.is_set()
    assert cue_released_on_acquire == [True]
    assert published == [[_THREAD], []]
    assert case.bot.client.room_typing.await_count == 0
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("warm_idle", ["text", "native", "cold"], indirect=True)
@pytest.mark.parametrize("reason", ["shutdown", "disabled"])
async def test_idle_aborts_before_write_when_stopped_or_disabled_during_before_hook(
    warm_idle: _WarmIdle,
    reason: str,
) -> None:
    """Revalidation after compaction:before aborts commit if shutdown or live idle opt-out happened during the hook."""
    case, store, _, route = warm_idle
    before_called: list[bool] = []
    after_called: list[bool] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(_ctx: CompactionHookContext) -> None:
        before_called.append(True)
        if reason == "shutdown":
            case.bot.accepting_work = False
        else:
            case.idle.enabled = False

    @hook(EVENT_COMPACTION_AFTER)
    async def after(_ctx: CompactionHookContext) -> None:
        after_called.append(True)

    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("idle-recheck", [before, after])]))
    await case.run_after_quiet(204)

    session = _stored(store)
    assert before_called == [True]
    assert after_called == []
    if route is None:
        assert session.summary is None
    else:
        assert not after_checkpoint_items(session.runs[-1].messages[-1], route)
    assert read_scope_state(session).pending_idle_compaction is None
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()


@pytest.mark.asyncio
async def test_try_run_locked_non_waiting_refusal_and_replacement_drain(idle_compaction_env: _Environment) -> None:
    """try_run_locked never waits behind busy, approval-held, draining, or closed states; replacement drains it."""
    bot = idle_compaction_env.bot
    calls = 0

    async def op() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    # 1. Busy conversation (active turn) -> refuses immediately without waiting.
    conversation = bot.lifecycle._conversation_for(_TARGET)
    conversation.begin_response_turn()
    assert await bot.try_run_locked(_TARGET, op) == (False, None)
    conversation.finish_response_turn()

    # 2. Approval hold -> refuses immediately without waiting.
    bot.lifecycle._hold_for_approval(
        PausedReply(principal_id="agent", approval_id="appr-1", room_id=_ROOM, thread_id=_THREAD),
    )
    assert await bot.try_run_locked(_TARGET, op) == (False, None)
    bot.lifecycle._release_approval_hold("appr-1")

    # 3. Not accepting work -> refuses immediately and does not leak an admission gate slot.
    bot.accepting_work = False
    assert await bot.try_run_locked(_TARGET, op) == (False, None)
    bot.accepting_work = True

    # 4. In-flight try_run_locked blocks replacement close_if_idle until it finishes; closed gate refuses immediately.
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_op() -> str:
        entered.set()
        await release.wait()
        return "done"

    task = asyncio.create_task(bot.try_run_locked(_TARGET, held_op))
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
            assert bot.response_admission_gate.in_flight_response_count == 1
            assert not bot.response_admission_gate.close_if_idle()
            # Busy same thread still refuses immediately while in-flight.
            assert await bot.try_run_locked(_TARGET, op) == (False, None)
            release.set()
            assert await task == (True, "done")
    finally:
        release.set()

    assert calls == 0
    assert not bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert bot.response_admission_gate.close_if_idle()
    # Closed admission gate refuses immediately without waiting.
    assert await bot.try_run_locked(_TARGET, op) == (False, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("warm_idle", ["text", "native"], indirect=True)
async def test_idle_timeout_cap_bounds_lock_hold_and_releases_resources(
    warm_idle: _WarmIdle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle compaction caps provider timeout at <=60s and releases conversation lock + admission gate on timeout."""
    case, store, model, route = warm_idle
    case.idle.timeout_seconds = 0.05

    async def stalled_stream(_self: object, _request: ModelRequest) -> AsyncIterator[Any]:
        await asyncio.Future()
        yield  # pragma: no cover

    monkeypatch.setattr(type(model), "stream", stalled_stream)
    case.note()
    case.now += 204
    async with asyncio.timeout(2):
        await case.due()

    session = _stored(store)
    if route is None:
        assert session.summary is None
    else:
        assert not after_checkpoint_items(session.runs[-1].messages[-1], route)
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("warm_idle", ["text", "native"], indirect=True)
async def test_stopping_idle_service_mid_request_releases_lock_and_gate(
    warm_idle: _WarmIdle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping the idle service mid-provider-request cancels cleanly and releases the lock and admission gate."""
    case, store, model, route = warm_idle
    entered = asyncio.Event()

    async def stalled_stream(_self: object, _request: ModelRequest) -> AsyncIterator[Any]:
        entered.set()
        await asyncio.Future()
        yield  # pragma: no cover

    monkeypatch.setattr(type(model), "stream", stalled_stream)
    case.note()
    case.now += 204
    await case.service.sync(case.config)
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
            assert case.bot.lifecycle._conversation_for(_TARGET).lock.locked()
            await case.service.stop()
    finally:
        await case.service.stop()

    session = _stored(store)
    if route is None:
        assert session.summary is None
    else:
        assert not after_checkpoint_items(session.runs[-1].messages[-1], route)
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert not case.bot.lifecycle._conversation_for(_TARGET).lock.locked()
    assert case.bot.response_admission_gate.close_if_idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("idle_seconds", [None, 60])
async def test_elastic_route_requires_explicit_idle_seconds(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    idle_seconds: int | None,
) -> None:
    """An elastic route skips session I/O by default and compacts at the explicit deadline when opted in."""
    case = idle_compaction_env
    model_config = ModelConfig(provider="openai", id="scripted-model", context_window=12_000)
    case.config.models["default"] = model_config
    case.model.identity = model_identity(model_config)
    case.model.capabilities = Capabilities(prompt_cache=ELASTIC_PROMPT_CACHE)
    store = case.seed()
    case.idle.idle_seconds = idle_seconds
    load = Mock(wraps=load_scope_session)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", load)
    case.note()
    if idle_seconds is not None:
        case.now += idle_seconds - 1
        await case.due()
        assert not case.model.requests
    case.now += 1
    with capture_logs() as logs:
        await case.due()
    if idle_seconds is None:
        load.assert_not_called()
    opted_in = idle_seconds is not None
    assert len(case.model.requests) == int(opted_in)
    assert any(log["event"] == "Idle compaction completed" for log in logs) is opted_in
    assert not case.xml.requests
    assert (_stored(store).summary is not None) is opted_in
    assert not case.service._pending


@pytest.mark.asyncio
async def test_idle_redaction_scrub_removes_the_warm_turn_before_spending(idle_compaction_env: _Environment) -> None:
    """A frame cannot put a redacted event back into a provider request."""
    case = idle_compaction_env
    store = case.seed()
    case.bot.redactions["$event-warm"] = None
    await case.run_after_quiet(204)
    assert not case.model.requests
    assert not case.xml.requests
    assert not _stored(store).runs


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replaced", "redacted"])
async def test_idle_does_not_dispatch_for_a_different_warm_answer(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Neither a replaced answer nor an older answer uncovered by redaction inherits the attempt."""
    case = idle_compaction_env
    store = case.seed()
    session = _stored(store)
    if change == "redacted":
        monkeypatch.setattr("mindroom.session_storage.store.time", lambda: _T0)
        newer = _run("newer", at=_T0)
        newer.model, newer.model_provider = case.model.identity.id, case.model.identity.provider
        newer.user_id = _FIXED_REPLY_REQUESTER
        assert store.save_run(session, newer, record_usage=False) == "written"
        case.bot.redactions["$event-newer"] = None
    else:
        read_tag = case.bot.client.room_get_state_event

        async def replace_answer(*_args: str) -> nio.RoomGetStateEventError:
            (run,) = session.runs
            run.messages[-1].content = "The answer was replaced."
            assert store.save_interrupted_record(session, run) == "written"
            return read_tag.return_value

        read_tag.side_effect = replace_answer
    await case.run_after_quiet(204)

    assert not case.model.requests
    assert not case.xml.requests
    assert [run.run_id for run in _stored(store).runs] == ["warm"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["whole-prefix", "omitted-prefix", "tight-sibling"])
async def test_capped_idle_uses_warm_prefix_evidence_without_delaying_cold(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
) -> None:
    """An opt-in warm fold needs a whole prefix and cannot replace it with a recap that another task cannot replay."""
    case = idle_compaction_env
    omitted = prefix == "omitted-prefix"
    tight_sibling = prefix == "tight-sibling"
    case.compaction.threshold_tokens = 5_000
    case.idle.allow_cold = True
    case.xml.turns[:] = [summary_steps("Short durable recap.")]
    store = case.seed(
        frame=not omitted,
        older_runs=4 if omitted else int(tight_sibling),
        text="Scheduled check" if omitted else _LARGE,
    )
    if omitted:
        # The latest answer saw only one short run, not the three other runs the fold would replace.
        session = _stored(store)
        previous, latest = session.runs[-2:]
        previous.messages[0].content = "Previous scheduled check"
        monkeypatch.setattr("mindroom.session_storage.store.time", lambda: _T0)
        assert store.save_interrupted_record(session, previous) == "written"
        request = ModelRequest(messages=(*previous.messages, latest.messages[0]))
        reply = latest.messages[-1]
        reply.meta = replace(reply.meta, request_identity=None, cache_routing=None)
        reply.metrics = usage(input_tokens=55, output_tokens=10)
        stamp_request_identity(reply, case.model, request)
        assert store.save_interrupted_record(session, latest) == "written"
        remember_fork_frame(warm_frame_key(store.path, HistoryScope("agent", "agent"), _SESSION), request)
    if tight_sibling:
        case.config.models["small"] = ModelConfig(provider="synthetic", id="small-model", context_window=2_100)
        case.model.turns[:] = [summary_steps("Long warm recap. " * 60)]
        assert store.patch_run_metadata(
            _SESSION,
            "older-0",
            {
                SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY: 2,
                SCHEDULED_TASK_ID_RUN_METADATA_KEY: "tight-sibling",
                PREPARED_HISTORY_MODEL_RUN_METADATA_KEY: "small",
                AI_RUN_METADATA_KEY: {
                    "prepared_context": {"tokens": 1_120},
                    "compaction": {
                        "trigger_tokens": 1_000,
                        "limit_tokens": 1_600,
                        "replay_plan": {"mode": "limited", "estimated_tokens": 20},
                    },
                },
            },
        )
    assert store.patch_run_metadata(
        _SESSION,
        "warm",
        {
            SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY: 2 if omitted else 100,
            AI_RUN_METADATA_KEY: {
                "prepared_context": {"tokens": 55 if omitted else 2_600},
                "compaction": {
                    "trigger_tokens": 5_000,
                    "limit_tokens": 11_500,
                    "replay_plan": {"mode": "limited", "estimated_tokens": 30 if omitted else 0},
                },
            },
        },
    )

    await case.run_after_quiet(59)
    assert not case.model.requests
    assert not case.xml.requests
    case.now += 1
    await case.due()

    stored = _stored(store)
    assert (stored.summary is not None) is not tight_sibling
    if tight_sibling:
        assert [run.run_id for run in stored.runs] == ["older-0", "warm"]
    assert len(case.xml.requests) == int(omitted)
    assert len(case.model.requests) == int(not omitted)
    if not omitted:
        assert case.model.requests[0].overrides.warm_cache_only
    case.now += 144  # The cache's usual warm deadline does not cause a second send.
    await case.due()
    assert len(case.model.requests) + len(case.xml.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_kind",
    ["miss", "send_time_miss", "failed", "failed_during_live_reload", "failed_during_draining_reload"],
)
async def test_short_cache_miss_keeps_cold_deadline_but_sent_request_does_not(
    idle_compaction_env: _Environment,
    case_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected warm prefix can fall back after the quiet interval, but a failed warm call cannot."""
    case = idle_compaction_env
    wrong_frame = case_kind == "miss"
    if case_kind == "send_time_miss":
        body = scripted_model.scripted_body
        monkeypatch.setattr(
            scripted_model,
            "scripted_body",
            lambda identity, request: (
                {"model": "changed-route"} if request.overrides.warm_cache_only else body(identity, request)
            ),
        )
    case.config.models["default"] = ModelConfig(
        provider="ollama",
        id="scripted-model",
        context_window=32_000,
        extra_kwargs={"keep_alive": "1m"},
    )
    case.model.identity = model_identity(case.config.models["default"])
    case.model.capabilities = Capabilities(prompt_cache=PromptCachePolicy.fixed(60))
    settings = case.compaction
    settings.threshold_tokens = 5_000
    case.idle.allow_cold = True
    case.model.turns[:] = [summary_steps(summary_turn(None, stop_reason="output_limit"))]
    case.xml.turns[:] = [summary_steps("Short durable recap.")]
    store = case.seed(wrong_frame=wrong_frame, older_runs=3, report_usage=False)
    case.note()
    case.now += 41  # Before the conservative warm cutoff for a nominal one-minute cache.
    if case_kind.startswith("failed_during_"):
        await _reload_during_failed_warm_request(case, drain=case_kind == "failed_during_draining_reload")
        assert len(case.model.requests) == 1
        assert not case.xml.requests
        assert _stored(store).summary is None
        return
    with capture_logs() as logs:
        await case.due()
    assert len(case.model.requests) == int(not wrong_frame), logs
    assert not case.xml.requests
    case.now += 19
    await case.due()
    cold_expected = case_kind in {"miss", "send_time_miss"}
    assert len(case.xml.requests) == int(cold_expected)
    assert (_stored(store).summary is not None) is cold_expected


async def _reload_during_failed_warm_request(case: _Environment, *, drain: bool) -> None:
    hold, entered, release = _hold()
    case.model.turns[0] = [hold, *case.model.turns[0]]
    await case.service.sync(case.config)
    gate = case.bot.response_admission_gate
    lifecycle = make_config_reload_lifecycle(case.paths, response_admission_gate=gate)

    def expire_and_release() -> None:
        case.now = _T0 + 60
        release.set()

    def request_is_current() -> bool:
        if drain:
            # The short warm request still owns admission on the first drain poll.
            expire_and_release()
        return True

    async def apply() -> None:
        case.config = case.config.model_copy(deep=True)
        await case.service.sync(case.config)
        assert not release.is_set() or drain, "Live reload must publish while the short warm request is held"

    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert await lifecycle._apply_after_response_drain(
                apply,
                operation_name="test reload",
                request_is_current=request_is_current,
                wait_for_idle=drain,
            )
            expire_and_release()
            while case.service._pending or gate.in_flight_response_count or case.service._long_attempt is not None:  # noqa: ASYNC110
                await asyncio.sleep(0)
    finally:
        release.set()
        await case.service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("drain", [False, True])
async def test_short_warm_rechecks_after_reload_while_locked_before_send(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    drain: bool,
) -> None:
    """A warm candidate remains eligible when reload takes place during the locked journal check."""
    case = idle_compaction_env
    store = case.seed()
    entered, release = asyncio.Event(), asyncio.Event()
    committed = case.observe_completion()
    reads = 0

    async def journal_blocked() -> bool:
        nonlocal reads
        reads += 1
        if reads == 2:
            entered.set()
            await release.wait()
        return False

    monkeypatch.setattr(case.bot, "idle_blocker", lambda *_: (lambda: False, journal_blocked))
    case.note()
    case.now += 204
    await case.service.sync(case.config)
    gate = case.bot.response_admission_gate
    lifecycle = make_config_reload_lifecycle(case.paths, response_admission_gate=gate)

    def still_current() -> bool:
        if drain:
            release.set()
        return True

    async def apply() -> None:
        case.config = case.config.model_copy(deep=True)
        await case.service.sync(case.config)

    try:
        async with asyncio.timeout(4):
            await entered.wait()
            assert await lifecycle._apply_after_response_drain(
                apply,
                operation_name="test reload",
                request_is_current=still_current,
                wait_for_idle=drain,
            )
            release.set()
            await committed.wait()
    finally:
        release.set()
        await case.service.stop()
    assert len(case.model.requests) == 1
    assert _stored(store).summary is not None


@pytest.mark.parametrize("inherited", [None, {"enabled": False}])
@pytest.mark.parametrize(
    ("override", "enabled"),
    [
        ({"allow_cold": True}, True),
        ({"timeout_seconds": 1800}, True),
        ({"allow_cold": False}, False),
        ({"allow_cold": None, "timeout_seconds": None}, False),
        ({"idle_seconds": None}, False),
        ({"idle_seconds": 60}, True),
        ({"enabled": False, "allow_cold": True}, False),
    ],
)
def test_idle_opt_in_with_inherited_opt_out(
    inherited: dict[str, bool] | None,
    override: dict[str, bool | int | None],
    enabled: bool,
) -> None:
    """Only a configured idle knob opts in, without enabling foreground compaction."""
    config = _config()
    config.defaults.compaction = CompactionConfig.model_validate({"idle": inherited})
    config.agents["agent"].compaction = CompactionOverrideConfig.model_validate({"idle": override})
    assert config.resolve_scope("agent").history_settings.idle_compaction_enabled is enabled
    config.defaults.compaction.enabled = False
    assert not config.resolve_scope("agent").history_settings.idle_compaction_enabled


def _seed_cold(
    case: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    limit: int = 2,
    allow: bool = True,
    older_runs: int = 3,
) -> ConversationStore:
    settings = case.compaction
    settings.threshold_tokens = 5_000
    case.idle.allow_cold = allow
    case.xml.turns[:] = [
        summary_steps(summary_turn("Short durable recap.", usage=usage(input_tokens=6_000, output_tokens=10))),
    ]
    case.config.models["default"] = ModelConfig(provider="synthetic", id="ordinary-model", context_window=12_000)
    case.config.models["schedule"] = ModelConfig(provider="synthetic", id="schedule-model", context_window=12_000)
    # Even with the same upstream identity, the configured summary alias has its own transport.
    summary_config = case.config.models["summary"]
    summary_config.id = case.config.models["default"].id
    summary_config.extra_kwargs = {"timeout": 120}
    case.model.identity = case.xml.identity = model_identity(case.config.models["default"])
    case.model.capabilities = Capabilities()
    assert resolve_idle_prompt_cache_policy(case.config, "default") is None
    store = case.seed(frame=False, text="Old unimportant detail")
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: _T0)
    session = _stored(store)
    for i in range(older_runs):
        store.save_run(session, _run(f"older-{i}", at=_T0 + i + 1), record_usage=False)
    latest = _run("latest", "Latest scheduled question", at=_T0 + 10)
    latest.model, latest.model_provider, latest.model_name = (
        "schedule-model",
        case.model.identity.provider,
        "schedule",
    )
    latest.messages[-1].content = "Latest scheduled answer"
    latest.messages[-1].metrics = usage(input_tokens=22, output_tokens=5)
    assert latest.metadata is not None
    latest.metadata[SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY] = limit
    latest.metadata[AI_RUN_METADATA_KEY] = {
        "prepared_context": {"tokens": 200},
        "compaction": {
            "request_tokens": 200,
            "trigger_tokens": 5_000,
            "limit_tokens": 11_500,
            "replay_plan": {"mode": "limited" if limit else "disabled", "estimated_tokens": 100},
        },
    }
    assert store.save_run(session, latest, record_usage=False) == "written"
    return store


def _stamp_prepared_tick(
    run: AnyRunRecord,
    prepared: PreparedExecutionContext,
    *,
    limit: int | None = None,
    task_id: str | None = None,
) -> None:
    history = prepared.prepared_history
    assert run.metadata is not None
    assert history.resolved_inputs is not None
    alias = history.resolved_inputs.execution_plan.active_model_name
    run.metadata.update(build_prepared_history_metadata_content(history))
    if limit is not None:
        run.metadata[SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY] = limit
    if task_id is not None:
        run.metadata[SCHEDULED_TASK_ID_RUN_METADATA_KEY] = task_id
    if run.model_name != alias:
        run.metadata[PREPARED_HISTORY_MODEL_RUN_METADATA_KEY] = alias


async def _prepare_tick(
    case: _Environment,
    model: ModelProvider,
    route: str,
    limit: int | None,
    *,
    prompt: str = "Scheduled check",
    first_use: bool = False,
    unseen: int = 0,
    session_id: str = _SESSION,
) -> PreparedExecutionContext:
    ctx = make_turn_context(
        "agent",
        reply_to_event_id="$tick",
        scheduled_history_budget=ScheduledHistoryBudget(limit, "$tick") if limit is not None else None,
    )
    if unseen:
        ctx = replace(
            ctx,
            thread_history=[
                *(make_visible_message(body="Unseen context") for _ in range(unseen)),
                make_visible_message(body=prompt, event_id="$tick"),
            ],
        )
    return await prepare_execution_context(
        ctx,
        scope_context=None
        if first_use
        else load_scope_session(HistoryScope("agent", "agent"), session_id, case.paths, case.config, None),
        model=model,
        runtime_model=resolve_turn_model(
            case.config,
            case.paths,
            ModelScope("agent", _ROOM, _THREAD, explicit=route),
            None,
        ),
        request_template=ModelRequest(messages=()),
        system_messages=(),
        history_settings=case.config.resolve_scope("agent").history_settings,
        prompt=prompt,
        transient_context_messages=(),
        response_sender_id=None,
        config=case.config,
        runtime_paths=case.paths,
        timezone="UTC",
        pruned_tool_output_version=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limit", "allow", "older_runs", "schedule_window", "compacts", "earlier_reason"),
    [
        (2, True, 3, 1_500, True, None),
        (2, True, 3, 1_500, True, "missing_session"),
        (2, True, 3, 1_500, True, "scheduled_history_disabled"),
        (2, True, 3, 12_000, True, "trigger_unreachable"),
        (0, True, 3, 12_000, False, None),
        (2, False, 3, 12_000, False, None),
        (2, True, 1, 12_000, False, None),
        (2, True, 3, 600, False, None),
        (2, True, 3, 2_100, False, None),
        (100, True, 3, 64_000, True, None),
    ],
)
async def test_cold_idle_uses_full_debt_without_widening_scheduled_replay(  # noqa: C901, PLR0915 - exercise consecutive ticks and idle together
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    limit: int,
    allow: bool,
    older_runs: int,
    schedule_window: int,
    compacts: bool,
    earlier_reason: str | None,
) -> None:
    """Cold compaction respects the raw maximum and the ordinary summary replay contract."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch, limit=limit, allow=allow, older_runs=older_runs)
    case.config.models["schedule"].context_window = schedule_window
    if limit > 2:
        case.compaction.threshold_tokens = None
        case.compaction.threshold_percent = 0.4
    schedule_model = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
    large_prompt = "Earlier large prompt. " * 1_000
    if earlier_reason is not None:
        previous_tick = await _prepare_tick(
            case,
            schedule_model,
            "schedule",
            limit,
            first_use=earlier_reason == "missing_session",
            unseen=limit if earlier_reason == "scheduled_history_disabled" else 0,
            prompt=large_prompt if earlier_reason == "trigger_unreachable" else "Scheduled check",
        )
        decision = previous_tick.prepared_history.compaction_decision
        assert decision is not None
        assert decision.reason == earlier_reason
        session = _stored(store)
        previous, latest = session.runs[-2:]
        previous.model, previous.model_provider, previous.model_name = (
            latest.model,
            latest.model_provider,
            latest.model_name,
        )
        large_task_id = "large-prompt" if earlier_reason == "trigger_unreachable" else None
        _stamp_prepared_tick(previous, previous_tick, limit=limit, task_id=large_task_id)
        assert store.save_interrupted_record(session, previous) == "written"
    if schedule_window == 600:
        case.xml.turns[:] = [summary_steps("Old detail. " * 80)]
    elif schedule_window == 2_100:
        # Simulate a different tokenizer: the ordinary route accepts this summary, but the schedule cannot.
        schedule_model.token_counter = TokenCounter(estimate=utf8_byte_bound)
        case.xml.turns[:] = [summary_steps("Old detail. " * 130)]

    async def capped_replay(*, stamp: bool = False) -> tuple[list[str | list[dict[str, Any]] | None], str | None]:
        prepared = await _prepare_tick(case, schedule_model, "schedule", limit)
        decision = prepared.prepared_history.compaction_decision
        assert decision is not None
        assert decision.mode == "none"
        if stamp:
            session = _stored(store)
            latest = session.runs[-1]
            _stamp_prepared_tick(latest, prepared)
            assert store.save_interrupted_record(session, latest) == "written"
        return [
            msg.content for msg in prepared.history
        ], prepared.summary.text if prepared.summary is not None else None

    expected = ["Latest scheduled question", "Latest scheduled answer"] if limit else []
    req = _plain_request(_TARGET, source_event_id="$tick")
    envelope = replace(
        req.response_envelope,
        origin=replace(req.response_envelope.origin, intent=TurnIntent.SCHEDULED_FIRE),
    )
    case.bot.lifecycle.on_response_finished = partial(case.service.note_turn_finished, "agent")

    async def scheduled_turn() -> Owned:
        raw, summary = await capped_replay(stamp=True)
        assert summary is None
        if limit > 2:
            assert len(raw) > 2
            assert raw[-2:] == expected
            assert any("fictional project" in str(message) for message in raw[:-2])
        else:
            assert raw == expected
        return Owned()

    await case.bot.lifecycle.run_locked_response(
        target=_TARGET,
        response_envelope=envelope,
        pipeline_timing=None,
        locked_operation=scheduled_turn,
    )
    _clear_fork_frames()
    case.now += 59
    await case.due()
    assert not case.xml.requests
    case.now += 1
    await case.due()

    saved = _stored(store)
    assert (saved.summary is not None) is compacts
    assert [run.run_id for run in saved.runs][-1:] == ["latest"]
    assert await capped_replay() == (expected, saved.summary.text if saved.summary is not None else None)
    assert not case.model.requests
    assert len(case.xml.requests) == int(compacts or schedule_window == 2_100)
    if compacts:
        assert saved.summary is not None
        assert saved.summary.text == "Short durable recap."
        assert read_scope_state(saved).pending_idle_compaction is not None
        assert "Details about a fictional project" in str(case.xml.requests[0].messages[-1].content)
        assert "Latest scheduled question" not in str(case.xml.requests[0].messages[-1].content)
    if earlier_reason == "trigger_unreachable":
        repeat = await _prepare_tick(case, schedule_model, "schedule", limit, prompt=large_prompt)
        history = repeat.prepared_history
        assert (decision := history.compaction_decision) is not None
        assert decision.mode == "none"
        assert decision.reason == "trigger_unreachable"
        assert decision.limit_tokens is not None
        assert history.prepared_context_tokens is not None
        assert history.prepared_context_tokens <= decision.limit_tokens
        assert history.replay_plan is not None
        assert not history.replay_plan.cut_to_fit
        assert [message.content for message in repeat.history] == expected
        assert repeat.summary is not None
        assert repeat.summary.text == "Short durable recap."


@pytest.mark.asyncio
@pytest.mark.parametrize("wide_tail", ["fits", "too_large", "unsafe_intermediate"])
async def test_cold_idle_prefers_the_wide_suffix_without_publishing_an_unsafe_chunk(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    wide_tail: str,
) -> None:
    """The raw maximum is optional, but every persisted chunk must fit the next tick."""
    case = idle_compaction_env
    cap = 4
    store = _seed_cold(case, monkeypatch, limit=cap, older_runs=4)
    case.config.models["schedule"].context_window = 4_000
    case.config.models["summary"].context_window = 8_000 if wide_tail == "unsafe_intermediate" else 32_000
    schedule_model = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
    session = _stored(store)
    recent, latest = session.runs[-2:]
    recent.messages[0].content = "Wide-suffix canary " + ("detail " * (900 if wide_tail != "fits" else 10))
    assert store.save_interrupted_record(session, recent) == "written"
    prepared = await _prepare_tick(case, schedule_model, "schedule", cap)
    assert [m.content for m in prepared.history] == [
        recent.messages[0].content,
        "Noted",
        "Latest scheduled question",
        "Latest scheduled answer",
    ]
    _stamp_prepared_tick(latest, prepared)
    assert store.save_interrupted_record(session, latest) == "written"

    await case.run_after_quiet(60)
    [request] = case.xml.requests
    case_body = str(request.messages[-1].content)
    assert "fictional project" in case_body
    unsafe = wide_tail == "unsafe_intermediate"
    assert ("Wide-suffix canary" in case_body) is (wide_tail == "too_large")
    assert "Latest scheduled question" not in case_body
    saved = _stored(store)
    assert (saved.summary is not None) is not unsafe
    assert (read_scope_state(saved).pending_idle_compaction is not None) is not unsafe
    tick = await _prepare_tick(case, schedule_model, "schedule", cap)
    expected = prepared.history[-2:] if wide_tail == "too_large" else prepared.history
    assert [m.content for m in tick.history] == [m.content for m in expected]
    assert (tick.summary.text if tick.summary else None) == (saved.summary.text if saved.summary else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "latest_kind",
    [
        "large_schedule",
        "large_alias",
        "ordinary",
        "after_fold",
        "wider_raw_cap",
        "fallback",
        "fallback_only",
        "legacy",
        "legacy_after_fold",
        "legacy_fits",
        "legacy_zero",
        "legacy_unmeasured",
        "legacy_unmeasured_oversized",
        "legacy_summary_only",
        "legacy_summary_only_fits",
        "legacy_summary_only_routed",
        "legacy_summary_only_below_reserve",
        "legacy_summary_only_at_reserve",
        "legacy_summary_only_above_reserve",
        "legacy_summary_only_routed_above_reserve",
        "legacy_summary_only_first_use_above_reserve",
        "legacy_summary_only_empty_above_reserve",
    ],
)
async def test_cold_idle_keeps_the_smaller_schedules_next_tick_within_budget(  # noqa: C901, PLR0915 - compare real replay across the fold
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    conversation_database: ResolvedStoreDatabase,
    latest_kind: str,
) -> None:
    """A later turn cannot erase another schedule's replay constraint, even after a fold."""
    case = idle_compaction_env
    _configure_conversation_database(case, conversation_database)
    store = _seed_cold(case, monkeypatch, older_runs=0)
    legacy = latest_kind.startswith("legacy")
    summary_only = latest_kind.startswith("legacy_summary_only")
    reserve_headroom = {
        "legacy_summary_only_below_reserve": 1,
        "legacy_summary_only_at_reserve": 0,
        "legacy_summary_only_above_reserve": -100,
        "legacy_summary_only_routed_above_reserve": -100,
        "legacy_summary_only_first_use_above_reserve": -100,
        "legacy_summary_only_empty_above_reserve": -100,
    }.get(latest_kind)
    wide_tail = "Prior detail. " * 60
    small_cap = None if summary_only else {"wider_raw_cap": 3, "legacy_zero": 0}.get(latest_kind, 2)
    small_prompt = "Review and report the latest status. " * 12 if legacy else "Scheduled check"
    session = _stored(store)
    if legacy:
        settings = case.compaction
        settings.threshold_tokens = None
        settings.threshold_percent = 0.4
    small_id = case.config.models["schedule"].id if latest_kind in ("large_alias", "after_fold") else "small-model"
    case.config.models["small"] = ModelConfig(provider="synthetic", id=small_id, context_window=2_100)
    small_model = ScriptedModel(
        [],
        identity=model_identity(case.config.models["small"]),
        token_counter=TokenCounter(estimate=utf8_byte_bound),
    )

    if summary_only:
        # Measure the actual one-message frame rather than assuming the route charges only the literal prompt.
        one_token_frame = ModelRequest(messages=(Message(role="user", content="x"),))
        frame_overhead = small_model.request_tokens(one_token_frame) - 1
        small_prompt = "x" * (1_080 if reserve_headroom is None else 1_600 - reserve_headroom - frame_overhead)
        assert (
            store.save_run(session, _run("wide-previous-tail", wide_tail, at=_T0 + 11), record_usage=False) == "written"
        )

    async def prepare_small_tick(*, observe: bool = False) -> PreparedExecutionContext:
        first_use = observe and (latest_kind.startswith("legacy_unmeasured") or "first_use" in latest_kind)
        session_id = _SESSION
        if observe and latest_kind == "legacy_summary_only_empty_above_reserve":
            session_id = f"{_SESSION}-empty"
            seed_session(store, ConversationSession(session_id=session_id, kind="agent", owner_id="agent"))
        # In these cases the same real fitter must work before and after idle without foreground rescue.
        case.compaction.enabled = not summary_only
        try:
            tick = await _prepare_tick(
                case,
                small_model,
                "small",
                small_cap,
                prompt=small_prompt,
                first_use=first_use,
                session_id=session_id,
            )
        finally:
            case.compaction.enabled = True
        if summary_only:
            history = tick.prepared_history
            replay, decision = history.replay_plan, history.compaction_decision
            assert replay is not None
            assert replay.mode == ("configured" if first_use or session_id != _SESSION else "disabled")
            assert replay.add_history_to_context
            if tick.summary is None:
                assert replay.estimated_tokens == 0
            assert decision is not None
            assert (decision.reason == "missing_session") is first_use
            assert decision.limit_tokens == (None if first_use else 1_600)
            if reserve_headroom is not None:
                assert history.prepared_context_tokens == 1_600 - reserve_headroom
            else:
                assert history.prepared_context_tokens is not None
                assert 0 < history.prepared_context_tokens < 1_600
        return tick

    small = _run("small-tick", "Small scheduled question", at=_T0 + 11)
    small.model, small.model_provider, small.model_name = (
        small_model.identity.id,
        small_model.identity.provider,
        "small",
    )
    prepared = await prepare_small_tick(observe=True)
    assert prepared.summary is None
    assert small.metadata is not None
    _stamp_prepared_tick(small, prepared, limit=None if legacy else small_cap)
    # Uncapped and older schedules both have trusted provenance without a numeric raw cap.
    if latest_kind == "legacy_after_fold" or "_routed" in latest_kind:
        small.metadata[TURN_INTENT_RUN_METADATA_KEY] = TurnIntent.ROUTER_HANDOFF.value
        small.metadata[AUTOMATION_ORIGIN_RUN_METADATA_KEY] = SILENT_SCHEDULE_SOURCE_KIND
    elif legacy:
        small.metadata[TURN_INTENT_RUN_METADATA_KEY] = TurnIntent.SCHEDULED_FIRE.value
    if latest_kind != "fallback_only":
        assert store.save_run(session, small, record_usage=False) == "written"
    previous_summary = "Earlier work was summarized." if latest_kind.endswith("after_fold") else None
    if previous_summary is not None:
        compact_runs(store, session, [run.run_id for run in session.runs], previous_summary)
        assert not _stored(store).runs

        def no_logged_runs(*_args: object) -> None:
            pytest.fail("Cold replay bounds must not load folded messages or tools")

        monkeypatch.setattr(type(store), "logged_runs", no_logged_runs)

    for i in range(3):
        assert store.save_run(session, _run(f"debt-{i}", at=_T0 + 12 + i), record_usage=False) == "written"
    took_fallback = latest_kind in {"fallback", "fallback_only"}
    if took_fallback:
        # A large earlier backlog, but a recent raw tail that both aliases accept.
        assert store.save_run(session, _run("recent", "Short tick", at=_T0 + 15), record_usage=False) == "written"
    latest = _run("last-tick", wide_tail if summary_only else "Latest short question", at=_T0 + 15)
    if latest_kind != "ordinary" and not legacy:
        schedule_model = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
        latest.model, latest.model_provider, latest.model_name = (
            schedule_model.identity.id,
            schedule_model.identity.provider,
            "schedule",
        )
        larger = await _prepare_tick(case, schedule_model, "schedule", 2)
        if took_fallback:
            await _answer_capped_tick_on_fallback(larger, latest, schedule_model, small_model)
        _stamp_prepared_tick(latest, larger, limit=2)
    assert store.save_run(session, latest, record_usage=False) == "written"
    before = await prepare_small_tick()
    decision = before.prepared_history.compaction_decision
    assert decision is not None
    assert decision.mode == "none"
    accepted = latest_kind in {
        "wider_raw_cap",
        "legacy_fits",
        "legacy_zero",
        "legacy_unmeasured",
        "legacy_summary_only_fits",
    }
    summary = {
        "legacy_fits": "Small recap. " * 50 + "Done.",  # Over the schedule's trigger, within its hard limit.
        "fallback_only": "Old detail. " * 195,  # Fits the prepared route, but exceeds the fallback's window.
        "legacy_summary_only": "Old detail. " * 50,
        "legacy_summary_only_routed": "Old detail. " * 50,
    }.get(latest_kind, "Short durable recap." if accepted or reserve_headroom is not None else "Old detail. " * 130)
    case.xml.turns[:] = [summary_steps(summary)]
    await case.run_after_quiet(60)

    if latest_kind == "fallback_only":
        # The same scheduled request must still reach the smaller fallback on the next unchanged tick.
        primary = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
        small_model.requests.clear()
        next_tick = await _prepare_tick(case, primary, "schedule", 2)
        await _answer_capped_tick_on_fallback(next_tick, _run("next-tick"), primary, small_model)
    assert len(case.xml.requests) == int(latest_kind != "fallback_only" and reserve_headroom is None)
    saved_summary = _stored(store).summary
    assert (saved_summary.text if saved_summary is not None else None) == (summary if accepted else previous_summary)
    after = await prepare_small_tick()
    decision = after.prepared_history.compaction_decision
    assert decision is not None
    assert decision.mode == "none"
    if latest_kind == "legacy_fits":
        assert decision.reason == "trigger_unreachable"
    assert (after.summary.text if after.summary is not None else None) == (
        (summary if accepted else previous_summary) if small_cap != 0 else None
    )
    assert [message.content for message in after.history] == [message.content for message in before.history]


async def _answer_capped_tick_on_fallback(
    prepared: PreparedExecutionContext,
    run: RunRecord,
    primary: ScriptedModel,
    small: ScriptedModel,
) -> None:
    error = ProviderError("Synthetic quota rejection", provider="synthetic", code=QUOTA_EXHAUSTED)
    primary.turns[:] = [[raising(error)]]
    small.turns[:] = [summary_steps("Short scheduled answer.")]
    async for event in fallback_stream(
        primary,
        ModelRequest(messages=tuple(prepared.run_input())),
        model_name=prepared.runtime_model_name,
        chain=[ChainModel("small", 2_100, lambda: small, "small-scheduled-tick")],
        cooldown_key="large-scheduled-tick",
    ):
        if isinstance(event, ModelSelected):
            run.model, run.model_provider, run.model_name = event.identity.id, event.identity.provider, event.model_name
        elif isinstance(event, TurnCompleted):
            run.messages[-1] = event.message
    assert len(primary.requests) == len(small.requests) == 1
    assert run.model_name == "small"


@pytest.mark.asyncio
async def test_cold_idle_does_not_charge_a_schedules_static_prompt_to_the_ordinary_alias(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An alias with a larger window does not set the ordinary route's headroom, even on the same provider model."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    settings = case.compaction
    settings.threshold_tokens = None
    settings.threshold_percent = 0.4
    case.config.models["schedule"] = case.config.models["default"].model_copy(update={"context_window": 64_000})
    schedule_model = ScriptedModel([], identity=case.model.identity)
    prepared = await _prepare_tick(case, schedule_model, "schedule", 2, prompt="Check the files. " * 5_000)
    session = _stored(store)
    latest = session.runs[-1]
    latest.model = case.model.identity.id
    _stamp_prepared_tick(latest, prepared)
    assert store.save_interrupted_record(session, latest) == "written"

    await case.run_after_quiet(60)

    assert len(case.xml.requests) == 1
    assert _stored(store).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("over_by", "unreachable"),
    [(0, False), (1, False), (0, True), (1, True)],
    ids=["at-trigger", "over-trigger", "static-at-trigger", "static-over-trigger"],
)
async def test_cold_idle_fits_summary_and_retained_tail_beside_ordinary_static_prompt(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    over_by: int,
    unreachable: bool,
) -> None:
    """Target the trigger when reachable, or the hard limit when the ordinary prompt alone reaches the trigger."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    case.model.token_counter = TokenCounter(estimate=utf8_byte_bound)
    prompt = "Detailed ordinary instructions. " * 60
    prepared = await _prepare_tick(case, case.model, "default", None, prompt=prompt, first_use=True)
    assert prepared.prepared_history.prepared_context_tokens is not None
    session = _stored(store)
    latest = _run("ordinary", "Short question", at=_T0 + 20)
    latest.model_name = "default"
    _stamp_prepared_tick(latest, prepared)
    assert store.save_run(session, latest, record_usage=False) == "written"
    summary = "Durable recap. " * 40 + "Done."
    settings = case.compaction
    settings.threshold_tokens = prepared.prepared_history.prepared_context_tokens - over_by
    if unreachable:
        # A short capped tick follows a one-off large ordinary prompt before idle work runs.
        schedule = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
        tick = await _prepare_tick(case, schedule, "schedule", 2)
        latest = _run("scheduled-after-ordinary", "Short scheduled question", at=_T0 + 21)
        latest.model_name = "schedule"
        _stamp_prepared_tick(latest, tick, limit=2)
        assert store.save_run(session, latest, record_usage=False) == "written"
    else:
        retained = estimate_prompt_visible_history_tokens(
            session=replace(session, runs=[latest]),
            history_settings=case.config.resolve_scope("agent").history_settings,
            model=case.model,
        )
        settings.threshold_tokens += retained + estimate_summary_text_tokens(summary, case.model)
    case.xml.turns[:] = [summary_steps(summary)]
    await case.run_after_quiet(60)
    assert len(case.xml.requests) == 1
    saved = _stored(store).summary
    accepted = unreachable or not over_by
    assert (saved.text if saved is not None else None) == (summary if accepted else None)
    if accepted:
        next_turn = await _prepare_tick(case, case.model, "default", None, prompt=prompt)
        decision = next_turn.prepared_history.compaction_decision
        assert decision is not None
        assert decision.reason == ("trigger_unreachable" if unreachable else "under_trigger")
        if not unreachable:
            assert decision.request_tokens == settings.threshold_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fitted", "intent"),
    [
        (False, TurnIntent.USER_MESSAGE),
        (True, TurnIntent.USER_MESSAGE),
        (True, TurnIntent.ROUTER_HANDOFF),
        (True, TurnIntent.TRUSTED_INTERNAL_RELAY),
    ],
    ids=["first-use", "fitted", "handoff", "internal-relay"],
)
async def test_cold_idle_keeps_ordinary_prompt_headroom_across_folds(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fitted: bool,
    intent: TurnIntent,
) -> None:
    """An ordinary measurement still bounds the next fold after capped-only ticks replace its raw run."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch, older_runs=1)
    case.model.token_counter = TokenCounter(estimate=utf8_byte_bound)
    prompt = "x" * 10_850
    case.compaction.enabled = (
        False  # Measure what the ordinary replay fitter can actually send without text compaction.
    )
    prepared = await _prepare_tick(case, case.model, "default", None, prompt=prompt, first_use=not fitted)
    case.compaction.enabled = True
    replay = prepared.prepared_history.replay_plan
    assert replay is not None
    assert (replay.mode in {"limited", "disabled"}) is fitted
    session = _stored(store)
    ordinary = session.runs[0]
    ordinary.model_name = "default"
    assert ordinary.metadata is not None
    ordinary.metadata[TURN_INTENT_RUN_METADATA_KEY] = intent.value
    _stamp_prepared_tick(ordinary, prepared)
    assert store.save_interrupted_record(session, ordinary) == "written"

    await case.run_after_quiet(60)
    first = _stored(store)
    assert first.summary is not None
    assert all(run.run_id != ordinary.run_id for run in first.runs)
    assert len(case.xml.requests) == 1

    schedule = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
    tick = await _prepare_tick(case, schedule, "schedule", 2)
    for index in range(2):
        run = _run(f"capped-after-fold-{index}", "Short check", at=_T0 + 60 + index)
        run.model_name = "schedule"
        if index == 0:
            run.messages[-1].content = _LARGE
        _stamp_prepared_tick(run, tick, limit=2)
        assert store.save_run(first, run, record_usage=False) == "written"

    case.xml.turns[:] = [summary_steps("New detail. " * 100)]
    await case.run_after_quiet(60)
    assert len(case.xml.requests) == 2
    after = _stored(store)
    assert after.summary is not None
    assert after.summary.row_id == first.summary.row_id

    case.compaction.enabled = False  # The unchanged hard limit must fit without foreground rescue.
    repeat = await _prepare_tick(case, case.model, "default", None, prompt=prompt)
    decision = repeat.prepared_history.compaction_decision
    assert decision is not None
    assert decision.limit_tokens == 11_500
    assert repeat.summary is not None
    assert repeat.summary.text == first.summary.text
    assert repeat.prepared_history.prepared_context_tokens is not None
    assert repeat.prepared_history.prepared_context_tokens <= 11_500
    assert len(case.xml.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["scheduled_history_disabled", "limited", "disabled"])
async def test_cold_idle_does_not_size_ordinary_replay_from_legacy_capped_runs(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Old capped measurements do not replace ordinary sizing or invent a raw cap for the backlog."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    session = _stored(store)
    for i, (reason, replay_mode, static) in enumerate((("fits", "configured", 100), (mode, mode, 11_300))):
        run = _run(f"older-budget-{i}", "Tiny question", at=_T0 + 11 + i)
        run.model_name = "default"
        assert run.metadata is not None
        run.metadata[AI_RUN_METADATA_KEY] = {
            "prepared_context": {"tokens": static + 20},
            "compaction": {
                "reason": reason,
                "replay_plan": {
                    "mode": "configured" if mode == reason == "scheduled_history_disabled" else replay_mode,
                    "estimated_tokens": 20,
                },
            },
        }
        assert store.save_run(session, run, record_usage=False) == "written"
    assert store.save_run(session, _run("ordinary", "Latest question", at=_T0 + 20), record_usage=False) == "written"
    await case.run_after_quiet(60)
    assert len(case.xml.requests) == 1
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_cold_idle_replaces_summary_instead_of_charging_for_both(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old summary can take a capped tick over its trigger without ruling out a shorter replacement."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    session = _stored(store)
    previous_summary = "Earlier folded detail. " * 1_000
    seed_summary(store, session, HistoryScope("agent", "agent"), previous_summary)
    schedule_model = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
    before = await _prepare_tick(case, schedule_model, "schedule", 2)
    decision = before.prepared_history.compaction_decision
    assert decision is not None
    assert decision.reason == "trigger_unreachable"
    latest = session.runs[-1]
    _stamp_prepared_tick(latest, before)
    assert store.save_interrupted_record(session, latest) == "written"

    await case.run_after_quiet(60)

    after = await _prepare_tick(case, schedule_model, "schedule", 2)
    assert after.summary is not None
    assert after.summary.text == "Short durable recap."
    assert [message.content for message in after.history] == [message.content for message in before.history]


@pytest.mark.asyncio
async def test_cold_idle_does_not_bypass_the_stored_requesters_budget(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A separately priced summary route cannot bypass the active route's budget decision."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    case.config.models["summary"].pricing = ModelPricing(input=1, output=1)
    case.config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model="default")
    await case.run_after_quiet(60)
    assert not case.xml.requests
    assert not case.model.requests
    assert _stored(store).summary is None


def test_cold_idle_settings_inherit_and_can_be_cleared() -> None:
    """Both scope types inherit idle knobs without changing the foreground deadline or enablement."""
    config = _config(allow_cold=True, timeout_seconds=1800)
    config.agents["off"] = AgentConfig(display_name="Off", role="Test", compaction={"idle": {"allow_cold": False}})
    config.teams["team"] = TeamConfig(
        display_name="Team",
        role="Test",
        agents=["agent"],
        compaction={"idle": {"allow_cold": None, "timeout_seconds": None}},
    )
    for name, allow, seconds in (("agent", True, 1800), ("off", False, 1800), ("team", False, 60)):
        history = config.resolve_scope(name).history_settings
        assert history.idle_compaction_enabled
        assert history.compaction_config.timeout_seconds == 600
        idle = history.compaction_config.idle
        assert idle is not None
        assert (idle.allow_cold, idle.timeout_seconds) == (allow, seconds)
    settings = config.defaults.compaction
    assert settings is not None
    assert settings.idle is not None
    settings.idle.enabled = False
    assert not config.resolve_scope("team").history_settings.idle_compaction_enabled
    settings.enabled = False
    assert not config.resolve_scope("agent").history_settings.idle_compaction_enabled
    for schema in (IdleCompactionConfig, IdleCompactionOverrideConfig):
        with pytest.raises(ValidationError, match="timeout_seconds"):
            schema(timeout_seconds=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("warm_idle", ["text", "native", "cold"], indirect=True)
@pytest.mark.parametrize(("idle_seconds", "foreground_seconds"), [(1800, 1800), (25, 1800), (1800, 25)])
async def test_idle_respects_request_and_foreground_timeouts(
    warm_idle: _WarmIdle,
    monkeypatch: pytest.MonkeyPatch,
    idle_seconds: float,
    foreground_seconds: float,
) -> None:
    """All three paths pass the selected deadline to the provider request owner."""
    case, store, _, route = warm_idle
    case.idle.timeout_seconds = idle_seconds
    case.compaction.timeout_seconds = foreground_seconds
    request = AsyncMock(wraps=summary_call._request_compaction_turn)
    monkeypatch.setattr(summary_call, "_request_compaction_turn", request)
    await case.run_after_quiet(204)
    assert request.await_count == 1
    assert request.await_args is not None
    assert request.await_args.kwargs["timeout_seconds"] == min(idle_seconds, foreground_seconds)
    assert read_scope_state(_stored(store)).pending_idle_compaction is not None
    assert (request.await_args.kwargs["request"].native_compaction is not None) is (route is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["reply", "reload", "stop", "manual", "after_chunk"])
async def test_long_idle_yields_without_publishing_stale_history(  # noqa: C901, PLR0915 - exercise worker and foreground together
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    """Preemption releases admission and the lock while the provider could still return a late answer."""
    case = idle_compaction_env
    warm = case.config.models["default"].model_copy()
    store = _seed_cold(case, monkeypatch)
    entered, cancelled, return_late, returned = (asyncio.Event() for _ in range(4))

    async def held_provider() -> None:
        entered.set()
        try:
            await return_late.wait()
        except asyncio.CancelledError:
            cancelled.set()
            await return_late.wait()
        returned.set()

    first_chunk = "First durable recap." if boundary == "after_chunk" else None
    case.xml.turns[:] = [[Await(held_provider), *summary_steps("Late recap must never be stored.")]]
    if first_chunk is not None:
        case.config.models["summary"].context_window = 8_000
        case.xml.turns.insert(0, summary_steps(first_chunk))
    case.note()
    case.now += 204
    await case.service.sync(case.config)
    gate = case.bot.response_admission_gate
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            if boundary == "reply":
                # A separate ordinary warm conversation can finish while cold still holds this conversation.
                case.config.models["warm"] = warm
                case.config.agents["warm"] = AgentConfig(
                    display_name="Warm",
                    role="Test",
                    model="warm",
                )
                case.model.identity = model_identity(warm)
                case.model.capabilities = Capabilities(prompt_cache=FIXED_5M_PROMPT_CACHE)
                install_model_providers(monkeypatch, {"default": case.model, "warm": case.model, "summary": case.xml})
                other = MessageTarget.resolve(_ROOM, "$other", None)
                warm_store = case.seed(target=other, entity="warm")
                ready = case.observe_completion()

                case.service.note_turn_finished("warm", other, _REQUESTER)
                case.now += 2
                await ready.wait()
                assert _stored(warm_store, other.session_id).summary is not None
                assert not cancelled.is_set()

                async def observe_warm_completion() -> Owned:
                    assert read_scope_state(_stored(warm_store, other.session_id)).pending_idle_compaction is not None
                    return Owned()

                await case.bot.lifecycle.run_locked_response(
                    target=other,
                    response_envelope=_plain_request(other).response_envelope,
                    pipeline_timing=None,
                    locked_operation=observe_warm_completion,
                )

                async def reply() -> Owned:
                    assert _stored(store).summary is None
                    return Owned()

                await case.bot.lifecycle.run_locked_response(
                    target=_TARGET,
                    response_envelope=_plain_request(_TARGET).response_envelope,
                    pipeline_timing=None,
                    locked_operation=reply,
                )
            elif boundary == "reload":
                case.service.preempt_for_replacement()
                assert not gate.close_if_idle()
                case.config = _config(enabled=False)
                await case.service.sync(case.config)
            elif boundary == "manual":

                async def manual() -> None:
                    assert _stored(store).summary is None

                await case.bot.lifecycle.run_locked(
                    _TARGET,
                    cast("BotRuntimeView", case.bot),
                    manual,
                    may_preempt_idle=lambda: True,
                )
            else:
                if first_chunk is not None:
                    committed = _stored(store).summary
                    assert committed is not None
                    assert committed.text == first_chunk
                await case.service.stop()
            await cancelled.wait()
            assert gate.close_if_idle()
            assert not returned.is_set()
            assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
            return_late.set()
            await returned.wait()
    finally:
        return_late.set()
        await case.service.stop()
    saved = _stored(store)
    assert (saved.summary.text if saved.summary is not None else None) == first_chunk
    pending = read_scope_state(saved).pending_idle_compaction
    if first_chunk is not None:
        assert pending is not None
        assert pending.summary_row_id == latest_summary_row_id(store, saved)
    else:
        assert pending is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["folded-redaction", "retry-redaction", "before-store-redaction", "raw-redaction", "competing-fold"],
)
async def test_cold_idle_reports_only_its_surviving_chunk(  # noqa: C901, PLR0915 - separate journal and CAS probes
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
    change: str,
) -> None:
    """A journal change or a losing chunk CAS must not announce a stale summary."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    case.config.models["summary"].context_window = 8_000
    first = "First durable recap."
    winner = "Competing durable recap."
    completed: list[int | None] = []
    before_transcripts: list[tuple[str, ...]] = []
    after_transcripts: list[tuple[str, ...]] = []
    deleted_canary = None
    if change == "raw-redaction":
        session = _stored(store)
        for run in session.runs[1:-1]:
            run.messages[0].content = f"Canary for {run.run_id}: {_LARGE}"
            assert store.save_interrupted_record(session, run) == "written"

    @hook(EVENT_COMPACTION_BEFORE)
    async def before_store(ctx: CompactionHookContext) -> None:
        before_transcripts.append(tuple(line.text for line in ctx.transcript))
        if change == "before-store-redaction" and _stored(store).summary is not None:
            await change_history()

    @hook(EVENT_COMPACTION_AFTER)
    async def on_complete(ctx: CompactionHookContext) -> None:
        after_transcripts.append(tuple(line.text for line in ctx.transcript))
        completed.append(latest_summary_row_id(store, _stored(store)))

    case.bot.hooks = HookBindings(
        registry=HookRegistry.from_plugins([_plugin("compaction", [before_store, on_complete])]),
    )

    async def redactions(room: str, event_ids: tuple[str, ...]) -> dict[str, None]:
        return {event: None for _, event in await journal_store.redacted_event_ids([(room, e) for e in event_ids])}

    monkeypatch.setattr(case.bot, "redacted_history_events_for_room", redactions)

    async def change_history() -> None:
        nonlocal deleted_canary
        saved = _stored(store)
        assert saved.summary is not None
        assert saved.summary.text == first
        if change == "competing-fold":
            compact_runs(store, saved, [saved.runs[0].run_id], winner)
            return
        if change == "raw-redaction":
            deleted_canary = f"Canary for {saved.runs[0].run_id}:"
            event = f"$event-{saved.runs[0].run_id}"
        else:
            event = "$event-warm"
        await case.bot.principal.admit(
            InboundEvent(
                event_id="$delete",
                room_id=_ROOM,
                thread_id=_THREAD,
                kind=EventKind.REDACTION,
                event_class=EventClass.ACTIONABLE,
                sender=_REQUESTER,
                origin_server_ts=1,
                source={},
            ),
            ProjectedEvent(
                event_id="$delete",
                room_id=_ROOM,
                thread_id=_THREAD,
                sender=_REQUESTER,
                origin_server_ts=1,
                content={},
                redacts_event_id=event,
            ),
        )

    resent = False

    async def fail_after_deletion() -> None:
        await change_history()
        msg = "Synthetic temporary provider failure"
        raise ProviderUnavailable(msg, provider="synthetic")

    async def send_stale_retry() -> None:
        nonlocal resent
        resent = True

    stale = summary_steps("Stale recap.")
    case.xml.turns[:] = [summary_steps(first), [Await(change_history), *stale]]
    if change == "before-store-redaction":
        case.xml.turns[1] = stale
    elif change == "retry-redaction":
        case.xml.turns[1:] = [[Await(fail_after_deletion)], [Await(send_stale_retry), *stale]]
    await case.run_after_quiet(60)
    assert len(case.xml.requests) >= 2
    assert not resent
    saved = _stored(store)
    row_id = latest_summary_row_id(store, saved)
    expected = {"competing-fold": winner, "raw-redaction": first}.get(change)
    assert (saved.summary.text if saved.summary else None) == expected
    pending = read_scope_state(saved).pending_idle_compaction
    assert (pending.summary_row_id if pending else None) == (row_id if change == "raw-redaction" else None)
    assert completed == ([row_id] if change == "raw-redaction" else [])

    if change == "raw-redaction":
        assert deleted_canary is not None
        assert all(deleted_canary not in text for transcript in before_transcripts for text in transcript)
        assert len(before_transcripts) == 1
        assert after_transcripts == before_transcripts
    elif change == "before-store-redaction":
        assert len(before_transcripts) == 2  # The second hook introduced the redaction before storage.


@pytest.mark.asyncio
@pytest.mark.parametrize("recovers", [False, True])
async def test_cold_idle_uses_the_latest_measured_summary_only_schedule(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    recovers: bool,
) -> None:
    """A positive cap with no fitting raw runs still measures how much summary the next tick can replay."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    case.config.models["schedule"].context_window = 2_100
    schedule = ScriptedModel(
        [],
        identity=model_identity(case.config.models["schedule"]),
        token_counter=TokenCounter(estimate=utf8_byte_bound),
    )
    prior_text, new_text = "Past recap.", "Detailed recap. " * 26
    session = _stored(store)
    compact_runs(store, session, [session.runs[0].run_id], prior_text)
    raw = "Recent detail. " * 14
    session.runs[-1].messages[0].content = raw
    assert store.save_interrupted_record(session, session.runs[-1]) == "written"
    tight = "x" * (1_600 - estimate_summary_text_tokens(prior_text, schedule) - 80)
    prompts = (tight, "Check") if recovers else ("Check", tight)
    case.compaction.enabled = False  # Exercise the real replay fitter without a foreground text fold.
    for index, prompt in enumerate(prompts):
        tick = await _prepare_tick(case, schedule, "schedule", 2, prompt=prompt)
        assert tick.summary is not None
        assert bool(tick.history) is (prompt != tight)
        replay = tick.prepared_history.replay_plan
        assert replay is not None
        if prompt == tight:
            assert replay.mode == "disabled"
            assert replay.estimated_tokens > 0
        run = _run(f"same-task-{index}", raw, at=_T0 + 11 + index)
        run.model_name = "schedule"
        _stamp_prepared_tick(run, tick, limit=2, task_id="same-task")
        assert store.save_run(session, run, record_usage=False) == "written"

    case.compaction.enabled = True
    case.xml.turns[:] = [summary_steps(new_text)]
    await case.run_after_quiet(60)
    case.compaction.enabled = False
    repeat = await _prepare_tick(case, schedule, "schedule", 2, prompt=prompts[-1])
    assert repeat.summary is not None
    assert repeat.summary.text == (new_text.strip() if recovers else prior_text)
    assert len(case.xml.requests) == int(recovers)


@pytest.mark.asyncio
@pytest.mark.parametrize("already_oversized", [False, True])
async def test_cold_idle_keeps_a_fitting_ordinary_replay_within_the_hard_limit_between_chunks(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    already_oversized: bool,
) -> None:
    """An intermediate fold must not overflow a fitting ordinary request just because the final suffix will fit."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch, older_runs=1)
    case.compaction.threshold_tokens = 4_000
    case.config.models["summary"].context_window = 6_000
    session = _stored(store)
    stem, bulk, _latest = session.runs
    stem.messages[0].content = "Old unimportant detail. " * 50
    bulk.messages[0].content = _LARGE * 2
    assert store.save_interrupted_record(session, bulk) == "written"
    before = estimate_prompt_visible_history_tokens(
        session=session,
        history_settings=case.config.resolve_scope("agent").history_settings,
        model=case.model,
    )
    static = 11_500 - before + (100 if already_oversized else -100)
    stem.model_name = "default"
    assert stem.metadata is not None
    stem.metadata[AI_RUN_METADATA_KEY] = {
        "prepared_context": {"tokens": static},
        "compaction": {"replay_plan": {"mode": "configured", "estimated_tokens": 0}},
    }
    assert store.save_interrupted_record(session, stem) == "written"
    # An already-over-limit pass can commit a useful reduction shorter than the first run's replay.
    summary = "Recap." if already_oversized else "Long intermediate recap. " * 100

    case.xml.turns[:] = [summary_steps(summary), [raising(RuntimeError("Synthetic second-chunk failure"))]]
    await case.run_after_quiet(60)
    first_request = str(case.xml.requests[0].messages[-1].content)
    assert "Old unimportant detail" in first_request
    assert "fictional project" not in first_request
    saved = _stored(store)
    assert (saved.summary.text if saved.summary else None) == (summary if already_oversized else None)
    assert (read_scope_state(saved).pending_idle_compaction is not None) is already_oversized


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["before", "after", "unrelated-tail", "last-observer"])
async def test_cold_idle_rechecks_redactions_between_observers(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    """Two real observers cannot both see a source erased while the first observer is running."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    event = EVENT_COMPACTION_BEFORE if boundary == "before" else EVENT_COMPACTION_AFTER
    delivered: list[bool] = []

    @hook(event)
    async def first(ctx: CompactionHookContext) -> None:
        delivered.append(any("Old unimportant detail" in line.text for line in ctx.transcript))
        await asyncio.sleep(0)
        if boundary != "last-observer":
            deleted = "$event-latest" if boundary == "unrelated-tail" else "$event-warm"
            case.bot.redactions[deleted] = None

    @hook(event)
    async def following(ctx: CompactionHookContext) -> None:
        delivered.append(any("Old unimportant detail" in line.text for line in ctx.transcript))

        if boundary == "last-observer":
            case.bot.redactions["$event-warm"] = None

    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("observer", [first, following])]))
    await case.run_after_quiet(60)

    survives = boundary == "unrelated-tail"
    assert delivered == ([True, True] if survives or boundary == "last-observer" else [True])
    saved = _stored(store)
    assert (saved.summary is not None) is survives
    assert (read_scope_state(saved).pending_idle_compaction is not None) is survives


@pytest.mark.asyncio
@pytest.mark.parametrize(("folded", "malformed"), [(False, False), (True, False), (True, True)])
async def test_cold_idle_keeps_both_task_budgets_on_the_same_alias(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    folded: bool,
    malformed: bool,
) -> None:
    """A later short task cannot erase a longer task's sizing on the same alias and cap."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    model = ScriptedModel([], identity=model_identity(case.config.models["schedule"]))
    session = _stored(store)
    for index, (task_id, prompt) in enumerate((("long", "Long task. " * 1_680), ("short", "Check"))):
        tick = await _prepare_tick(case, model, "schedule", 2, prompt=prompt)
        run = _run(f"task-{index}", "Short input", at=_T0 + 11 + index)
        run.model_name = "schedule"
        _stamp_prepared_tick(run, tick, limit=2, task_id=task_id)
        assert store.save_run(session, run, record_usage=False) == "written"
        if folded and index == 0:
            compact_runs(store, session, [run.run_id for run in session.runs], "Prior recap")
            for i in range(3):
                assert store.save_run(session, _run(f"debt-later-{i}", at=_T0 + 12), record_usage=False) == "written"
        if index == 0 and malformed:
            bad = _run("malformed", "Check", at=_T0 + 15)
            assert bad.metadata is not None
            bad.model_name = "schedule"
            _stamp_prepared_tick(bad, tick, limit=2, task_id=task_id)
            diagnostics = bad.metadata[AI_RUN_METADATA_KEY]
            diagnostics["prepared_context"]["tokens"] = True
            diagnostics["compaction"]["replay_plan"]["estimated_tokens"] = False
            assert store.save_run(session, bad, record_usage=False) == "written"
    case.xml.turns[:] = [summary_steps("Synthetic recap. " * 110)]
    await case.run_after_quiet(60)
    summary = _stored(store).summary
    assert (summary.text if summary else None) == ("Prior recap" if folded else None)


@pytest.mark.asyncio
async def test_cold_idle_respects_the_active_responses_checkpoint(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A large canonical transcript isn't debt when ordinary replay uses a valid native checkpoint."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch, older_runs=0)
    settings = case.compaction
    settings.model = None
    model = responses_adapter(tmp_path, store=False)
    case.config.models["default"] = ModelConfig(
        provider="openai",
        id=model.identity.id,
        api="responses",
        context_window=32_000,
    )
    install_model_providers(monkeypatch, {"default": model, "summary": case.xml})
    session = _stored(store)
    native = model.native_compaction_settings(threshold=5_000, history_generation="", allow_authored=True)
    assert native is not None
    native = replace(native, basis=replay_basis(None, session.runs))
    run = _run("checkpoint", "Long transcript. " * 3_200, at=_T0 + 11)
    run.model, run.model_provider = model.identity.id, model.identity.provider
    record_native_checkpoint(
        run.messages[-1],
        [{"type": "compaction", "id": "cmp", "encrypted_content": "short-checkpoint"}],
        native,
    )
    assert store.save_run(session, run, record_usage=False) == "written"
    assert store.save_run(session, _run("follow-up", "Short follow-up", at=_T0 + 12), record_usage=False) == "written"
    monkeypatch.setattr(idle_compaction_runtime, "load_summarizer", Mock(side_effect=AssertionError("No cold debt")))
    case.note()
    case.now += 60
    with capture_logs() as logs:
        await case.due()
    assert not any(entry["event"] == "Idle compaction failed" for entry in logs)
    assert _stored(store).summary is None


@pytest.mark.asyncio
async def test_failed_prompt_only_schedule_does_not_enqueue_cold_work(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed prompt-only turn must not enqueue work for the preceding visible reply."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    session = _stored(store)
    assert (
        store.save_run(session, _run("ordinary", "Short ordinary reply", at=_T0 + 11), record_usage=False) == "written"
    )
    runner, *_ = _make_runner(case)
    case.bot.lifecycle.on_response_finished = partial(case.service.note_turn_finished, "agent")
    request = _plain_request(_TARGET, source_event_id="$tick")
    envelope = replace(
        request.response_envelope,
        origin=replace(request.response_envelope.origin, intent=TurnIntent.SCHEDULED_FIRE),
    )
    request = replace(request, response_envelope=envelope, scheduled_history_budget=ScheduledHistoryBudget(0, "$tick"))

    async def fail() -> Owned:
        msg = "Synthetic scheduled failure"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="Synthetic scheduled failure"):
        await runner._run_locked_response_lifecycle(
            request,
            response_kind="ai",
            locked_operation=fail,
            install_mid_turn_judge=False,
        )
    case.now += 60
    await case.due()
    assert not case.xml.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["sync", "live", "drain", "superseded", "failed"])
async def test_cold_idle_keeps_active_and_queued_candidates_on_reload(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    replacement: str,
) -> None:
    """Both quiet conversations are rechecked even if a replacement does not publish or sync."""
    case = idle_compaction_env
    first = _seed_cold(case, monkeypatch)
    other = MessageTarget.resolve(_ROOM, "$other", None)
    seed_session(
        first,
        ConversationSession(
            session_id=other.session_id,
            kind="agent",
            owner_id="agent",
            runs=[_run(f"other-{i}", session=other.session_id) for i in range(3)],
        ),
    )
    entered, finished = asyncio.Event(), asyncio.Event()

    async def held() -> None:
        entered.set()
        await asyncio.Future()

    case.xml.turns[:] = [
        [Await(held), *summary_steps("Canceled recap")],
        summary_steps("First recap"),
        summary_steps("Second recap"),
    ]
    afters: list[str] = []

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        afters.append(ctx.session_id)
        if len(afters) == 2:
            finished.set()

    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("reload-after", [after])]))
    case.note()
    case.now += 204
    await case.service.sync(case.config)

    async def apply() -> None:
        assert len(case.xml.requests) == 1, "Queued idle work must not start during the drain"
        if replacement == "failed":
            msg = "Replacement failed before publication"
            raise RuntimeError(msg)
        case.config = case.config.model_copy(deep=True)
        await case.service.sync(case.config)

    try:
        async with asyncio.timeout(8):
            await entered.wait()
            case.note(other)
            case.now += 204
            if replacement == "sync":
                await apply()
            else:
                lifecycle = make_config_reload_lifecycle(
                    case.paths,
                    response_admission_gate=case.bot.response_admission_gate,
                    preempt_idle_work=case.service.preempt_for_replacement,
                )
                checks = iter((True, False))
                with (
                    pytest.raises(RuntimeError, match="Replacement failed")
                    if replacement == "failed"
                    else nullcontext()
                ):
                    applied = await lifecycle._apply_after_response_drain(
                        apply,
                        operation_name="test reload",
                        request_is_current=lambda: replacement != "superseded" or next(checks),
                        wait_for_idle=replacement != "live",
                    )
                    assert applied is (replacement != "superseded")
            await finished.wait()
    finally:
        await case.service.stop()
    assert sorted(afters) == sorted([_SESSION, other.session_id])
    assert len(case.xml.requests) == 3
    assert _stored(first).summary is not None
    assert _stored(first, other.session_id).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", [False, True])
async def test_live_reload_rechecks_cold_candidate_waiting_for_thread_tag(  # noqa: PLR0915 - span publish, sync, and dispatch
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    denied: bool,
) -> None:
    """A published config must not discard a candidate that has yet to enter admission."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()
    build = provider_registry.abuild_model_provider
    checked: list[Config] = []

    async def checked_build(
        config: Config,
        paths: RuntimePaths,
        name: str,
        *,
        purpose: AIPurpose,
        execution_identity: ToolExecutionIdentity | None,
    ) -> ModelProvider:
        checked.append(config)
        require_tags_allowed(config.ai_policy, purpose=purpose, destination=name, tags=config.models[name].tags)
        return await build(config, paths, name, purpose=purpose, execution_identity=execution_identity)

    monkeypatch.setattr(provider_registry, "abuild_model_provider", checked_build)
    read_tag = case.bot.client.room_get_state_event

    async def held_tag(*_args: object, **_kwargs: object) -> nio.RoomGetStateEventError:
        entered.set()
        await release.wait()
        return nio.RoomGetStateEventError("Missing", status_code="M_NOT_FOUND")

    read_tag.side_effect = held_tag
    request = AsyncMock(wraps=summary_call._request_compaction_turn)
    monkeypatch.setattr(summary_call, "_request_compaction_turn", request)
    gate = case.bot.response_admission_gate
    lifecycle = make_config_reload_lifecycle(case.paths, response_admission_gate=gate)
    case.note()
    case.now += 204
    await case.service.sync(case.config)

    async def apply() -> None:
        assert gate.in_flight_response_count == 0
        case.config = case.config.model_copy(deep=True)
        case.idle.timeout_seconds = 25
        if denied:
            case.config.ai_policy = AIPolicyConfig(default=[])
        # Publication precedes refreshing the bots and syncing services.
        assert case.service._long_attempt is not None
        _, attempt = case.service._long_attempt
        release.set()
        await attempt
        assert not case.xml.requests
        await case.service.sync(case.config)

    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert await lifecycle._apply_after_response_drain(
                apply,
                operation_name="test reload",
                request_is_current=lambda: True,
                wait_for_idle=False,
            )
            while case.service._pending or case.service._long_attempt is not None:  # noqa: ASYNC110
                await asyncio.sleep(0)
    finally:
        release.set()
        await case.service.stop()
    assert len(checked) == 1
    assert checked[0] is case.config
    assert len(case.xml.requests) == int(not denied)
    assert (_stored(store).summary is not None) is not denied
    if not denied:
        assert request.await_args is not None
        assert request.await_args.kwargs["timeout_seconds"] == 25


def _idle_runtime(case: _Environment) -> _MultiAgentOrchestrator:
    runtime = _MultiAgentOrchestrator(case.paths, config=case.config)
    runtime.running = True
    runtime.fleet.add("agent", cast("AgentBot", case.bot))
    case.bot.response_admission_gate = runtime.response_admission_gate
    case.service = runtime._idle_compaction
    case.service.clock = lambda: case.now
    return runtime


@pytest.mark.asyncio
@pytest.mark.parametrize("retrying_start", [False, True])
async def test_idle_remains_queued_for_replacement_bots_first_sync(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retrying_start: bool,
) -> None:
    """The next ready notification rechecks work that became due before the room was visible."""
    case = idle_compaction_env
    store = case.seed()
    runtime = _idle_runtime(case)
    complete = case.observe_completion()
    case.note()
    client = case.bot.client
    rooms = client.rooms
    client.rooms = {}
    case.bot.first_sync_complete = False
    if retrying_start:
        case.bot.running = False
        monkeypatch.setattr(case.bot, "client", None)
    case.now += 204
    await case.service.sync(case.config.model_copy(deep=True))
    try:
        async with asyncio.timeout(4):
            await asyncio.sleep(0)  # The already due work is observed while the new bot has no rooms.
            case.now += 3
            assert not case.model.requests
            if retrying_start:
                case.bot.running = True
                monkeypatch.setattr(case.bot, "client", client)
                await asyncio.sleep(0)
                assert not case.model.requests
            case.bot.client.rooms = rooms
            case.bot.first_sync_complete = True
            await runtime.handle_bot_ready(cast("AgentBot", case.bot))
            await complete.wait()
    finally:
        await case.service.stop()
    assert len(case.model.requests) == 1
    assert _stored(store).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_idle_long_work_obeys_early_shutdown_and_plugin_publication(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    shutdown: bool,
) -> None:
    """Real runtime boundaries invalidate old work even without a Config change."""
    case = idle_compaction_env
    store = _seed_cold(case, monkeypatch)
    runtime = _idle_runtime(case)
    hold, entered, release = _hold()
    committed = case.observe_completion()
    case.xml.turns[:] = [[hold, *summary_steps("Obsolete summary")], summary_steps("New summary")]
    case.note()
    case.now += 204
    try:
        async with asyncio.timeout(5):
            await case.service.sync(case.config)
            await entered.wait()
            if shutdown:
                runtime.begin_shutdown()
                await case.service.sync(case.config)  # A racing sync must not reopen admission.
                case.note()
            else:
                await runtime.reload_plugins_now(source="command")
                assert runtime.config is case.config
            release.set()
            if not shutdown:
                await committed.wait()
            else:
                assert not committed.is_set()
    finally:
        release.set()
        await case.service.stop()
        await runtime._release_plugins()
    assert len(case.xml.requests) == (1 if shutdown else 2)
    summary = _stored(store).summary
    assert (summary.text if summary is not None else None) == (None if shutdown else "New summary")
