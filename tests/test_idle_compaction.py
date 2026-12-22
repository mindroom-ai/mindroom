"""Idle compaction spends only on eligible Matrix history and yields to foreground work."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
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
from mindroom.ai import ai_response
from mindroom.ai_policy import AIPolicyError
from mindroom.bot import AgentBot
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.coalescing.gate import CoalescingGate
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.ai_policy import AIPolicyConfig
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
    ModelPricingTier,
    PromptCacheKeepWarmConfig,
)
from mindroom.config.participation import ParticipationConfig
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.approval_signals import PausedReply
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.file_locks import advisory_file_lock, touch_file_version
from mindroom.history import compaction as history_compaction
from mindroom.history import idle_compaction, idle_keep_warm, native_checkpoint
from mindroom.history import runtime as history_runtime
from mindroom.history.idle_compaction import resolve_idle_prompt_cache_policy
from mindroom.history.idle_policy import _idle_compaction_window
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.reply_compactions import ReplyCompactionLifecycle, ReplyCompactions
from mindroom.history.request_size import request_sizer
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
from mindroom.history.summarizer import load_summarizer
from mindroom.history.summary_message import compaction_summary_message
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import (
    _clear_fork_frames,
    complete_warm_answer,
    lookup_fork_frame,
    lookup_warm_lease,
    remember_answer_frame,
    remember_fork_frame,
    warm_frame_key,
)
from mindroom.history.warm_replay import pin_warm_answer_dispatch
from mindroom.hooks.context import CompactionHookContext, HookBindings
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.types import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE
from mindroom.interactive_models import InteractiveSelection
from mindroom.llm.errors import QUOTA_EXHAUSTED, AuthenticationFailed, ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    EXTENDED_PROMPT_CACHE,
    FIXED_5M_PROMPT_CACHE,
)
from mindroom.llm.provider import Capabilities, ModelRequest, NativeCompactionReplay, TurnCompleted, UsageReported
from mindroom.llm.request_context import bind_llm_request_log_context, current_llm_request_log_context
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.logging_config import bound_log_context
from mindroom.matrix.event_types import ACTIVE_RUNS_EVENT_TYPE
from mindroom.matrix.users import AgentMatrixUser
from mindroom.memory.entrypoint_snapshots import entrypoint_snapshot_path
from mindroom.message_target import MessageTarget
from mindroom.native_compaction import (
    AFTER_CHECKPOINT_KEY,
    after_checkpoint_items,
    after_checkpoint_state,
    replay_basis,
)
from mindroom.orchestration import idle_compaction_runtime
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from mindroom.orchestration.idle_compaction_runtime import IdleCompactionService
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.providers import registry as provider_registry
from mindroom.providers.identity import model_identity
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.pipeline import prompt_hold
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.providers.registry import build_model_provider
from mindroom.response_admission import ResponseAdmissionGate
from mindroom.response_lifecycle import ResponseLifecycleCoordinator
from mindroom.response_sources import Owned
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY, MATRIX_EVENT_ID_METADATA_KEY
from mindroom.session_storage.postgres_backend import PostgresSession
from mindroom.session_storage.schema import quote_identifier
from mindroom.session_storage.types import ConversationSession
from mindroom.thread_models import set_thread_model_override
from mindroom.thread_tags import RESOLVED_THREAD_TAG, THREAD_TAGS_EVENT_TYPE
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.runtime import BackgroundOutcome
from mindroom.tool_system.runtime_context import require_tool_runtime_context, tool_runtime_context
from mindroom.turn_origin import SenderKind, TurnIntent
from mindroom.turns.facts import IngressFacts
from mindroom.turns.interactive_selection import (
    InteractiveSelectionDispatch,
    InteractiveSelections,
    InteractiveSelectionsDeps,
)
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.budget_helpers import budget_monitor_with_spend
from tests.fakes.scripted_model import Await, ScriptedModel, answer, usage
from tests.fakes.summary_model import summary_model, summary_steps, summary_turn
from tests.history_helpers import (
    RecordingCompactionLifecycle,
    _plugin,
    record_native_checkpoint,
    seed_summary,
    stamp_request_identity,
)
from tests.providers.anthropic_family_support import claude_message, native_settings, route_provider, sse_reply
from tests.providers.golden_support import Wire, pipeline_provider
from tests.reply_turn_helpers import runner_for
from tests.response_runner_helpers import _plain_request
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.support.turn_preparation import prepare_history_for_run_for_test, request_frame
from tests.tool_job_helpers import start_job, tool_job_runtime, wait_for_status

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Coroutine, Iterator
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.hooks.registry import HookRegistryLifetime
    from mindroom.llm.provider import ModelProvider
    from mindroom.response_runner import ResponseRunner
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from tests.providers.golden_support import SentRequest

_ROOM = "!room:example.org"
_THREAD = "$thread:example.org"
_SESSION = f"{_ROOM}:{_THREAD}"
_REQUESTER = "@example:example.org"
_FIXED_REPLY_REQUESTER = "@fixed:example.org"
_TARGET = MessageTarget.resolve(_ROOM, _THREAD, None)
_T0 = 1_760_000_000
_CREDENTIAL_VERSION = ("default", ((), (), ()))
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

    def journal_principal(self) -> PrincipalStore:
        return self.principal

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
    monkeypatch: pytest.MonkeyPatch
    service: IdleCompactionService = field(init=False)
    now: float = _T0
    warm_owner: HookRegistryLifetime = field(default_factory=lambda: HookRegistryState(HookRegistry.empty()).lifetime())

    def __post_init__(self) -> None:
        self.service = IdleCompactionService(
            self.paths,
            lambda: self.config,
            lambda _: cast("AgentBot", self.bot),
            None,
            clock=lambda: self.now,
        )

    def note(self, target: MessageTarget | None = None) -> None:
        self.service.note_turn_finished("agent", target or _TARGET, _REQUESTER)

    async def due(self) -> None:
        # Drive one due deadline without a real-time wait; the worker loop is exercised separately.
        for key, candidate in tuple(self.service._pending.items()):
            if candidate.wake_at <= self.now:
                await self.service._process_candidate(key, candidate)

    def seed(
        self,
        *,
        frame: bool = True,
        wrong_frame: bool = False,
        text: str = _LARGE,
        report_usage: bool = True,
        cached_tokens: int = 0,
        request_model: ModelProvider | None = None,
        native_compaction: NativeCompactionReplay | None = None,
        requester_id: str | None = _REQUESTER,
        completed: bool = False,
    ) -> ConversationStore:
        run = _run("warm", text, at=_T0)
        run.user_id = requester_id
        run.model, run.model_provider = self.model.identity.id, self.model.identity.provider
        reply = run.messages[-1]
        if report_usage:
            reply.metrics = usage(
                input_tokens=0 if cached_tokens else (2500 if text == _LARGE else 20),
                output_tokens=10,
                cache_read_tokens=cached_tokens,
            )
        request = ModelRequest(messages=tuple(run.messages[:1]), native_compaction=native_compaction)
        if native_compaction is not None:
            record_native_checkpoint(reply, [], native_compaction)
        stamp_request_identity(reply, request_model or self.model, request)
        scope = HistoryScope("agent", "agent")
        store = create_scope_session_storage(
            scope=scope,
            config=self.config,
            runtime_paths=self.paths,
            execution_identity=None,
        )
        seed_session(store, ConversationSession(session_id=_SESSION, kind="agent", owner_id="agent", runs=[run]))
        with store.transaction(write=True) as connection:
            connection.execute(
                f"UPDATE {quote_identifier(store.names.sessions)} SET updated_at = ? WHERE session_id = ?",  # noqa: S608
                (_T0, _SESSION),
            )
        if frame:
            if wrong_frame:
                request = ModelRequest(messages=(Message(role="system", content="Foreign prefix"), *request.messages))
            key = warm_frame_key(store.identity_key, scope, _SESSION)
            remember_fork_frame(key, request)
            if completed:
                remember_answer_frame(key, run.run_id, request, reply, self.warm_owner, _CREDENTIAL_VERSION)
                complete_warm_answer(key, run)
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
    yield _Environment(config, paths, bot, model, xml, monkeypatch)
    _clear_fork_frames()


type _WarmIdle = tuple[_Environment, ConversationStore, ModelProvider, str | None]


@pytest.fixture
def warm_idle(
    idle_compaction_env: _Environment,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> _WarmIdle:
    """Seed a warm cache for idle compaction or keep-warm."""
    case = idle_compaction_env
    if request.param == "text":
        return case, case.seed(), case.model, None
    if request.param == "keep-warm":
        return case, _enable_keep_warm(case), case.model, None

    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED_CHECKPOINT], stop_reason="compaction")))
    model = route_provider("anthropic", tmp_path, wire, extra_kwargs={"extended_cache_time": False})
    case.config.models["default"].id = model.identity.id
    settings = case.config.defaults.compaction
    assert settings is not None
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
        session_id=session,
        user_id=_REQUESTER,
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
        if isinstance(connection, PostgresSession):
            rows = connection.execute(
                f"SELECT usage_data FROM {connection.table(usage_table)} WHERE store_id = ? AND session_id = ?",  # noqa: S608
                (connection.store_id, _SESSION),
            ).fetchall()
        else:
            rows = connection.execute(
                f"SELECT usage_data FROM {quote_identifier(usage_table)} WHERE session_id = ?",  # noqa: S608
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


@pytest.mark.parametrize(("idle_seconds", "enabled"), [(None, False), (60, True)])
def test_null_idle_override_does_not_enable_idle_compaction(idle_seconds: int | None, enabled: bool) -> None:
    """Clearing an inherited setting is not opting into idle compaction."""
    config = _config(enabled=False)
    config.agents["agent"].compaction = CompactionOverrideConfig(
        idle=IdleCompactionOverrideConfig(idle_seconds=idle_seconds),
    )
    assert config.resolve_scope("agent").history_settings.idle_compaction_enabled is enabled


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
    assert _idle_compaction_window(_T0, run.messages[-1], policy=policy, idle_seconds_override=None, now=_T0) == (
        _T0 + offset,
        _T0 + ttl,
    )
    assert (
        _idle_compaction_window(
            _T0,
            run.messages[-1],
            policy=policy,
            idle_seconds_override=None,
            now=_T0 + ttl,
        )
        is None
    )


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
    window = partial(_idle_compaction_window, _T0, run.messages[-1], policy=policy, now=_T0)
    assert window(idle_seconds_override=None) is None
    assert window(idle_seconds_override=60) == (_T0 + 60, _T0 + 240)
    assert window(idle_seconds_override=225) is None


def test_quiet_time_uses_turn_end_and_storage_touch_without_moving_cache_expiry() -> None:
    """Long thinking and trailing writes only delay firing; neither can extend warmth."""
    run = _run("long", at=_T0 + 190)
    reply = run.messages[-1]
    reply.metrics.duration = 190
    window = partial(_idle_compaction_window, answer=reply, policy=FIXED_5M_PROMPT_CACHE, now=_T0 + 190)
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
    anchor = idle_compaction.latest_idle_answer([run, late])
    assert anchor is not None
    assert anchor[2] is reply
    window = partial(_idle_compaction_window, answer=anchor[2], policy=policy, now=_T0 + 1000)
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
            while case.service._pending:  # noqa: ASYNC110 - Wait for the attempt and its cleanup.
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
    spend = {} if case_kind in {"private", "private-mismatch"} else {spender: 2}
    monitor = budget_monitor_with_spend(case.paths, spend)
    if case_kind == "per-user-fallback":
        monitor.caps.set(_REQUESTER, 1, updated_by="test", now=monitor.clock())
    case.service.budget_monitor = monitor


def _script_idle_budget_summary(case: _Environment, *, check_requester: bool) -> None:
    async def check_execution_identity() -> None:
        assert require_tool_runtime_context().execution_identity.requester_id == _REQUESTER

    reply = summary_turn("Short summary", usage=usage(input_tokens=2500, output_tokens=15, cache_read_tokens=2400))
    steps = summary_steps(reply)
    case.model.turns[:] = [[Await(check_execution_identity), *steps] if check_requester else steps]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_kind",
    [
        "under-cap",
        "over-cap",
        "unattributed",
        "fallback",
        "per-user-fallback",
        "no-caps",
        "team",
        "private",
        "private-mismatch",
    ],
)
async def test_idle_worker_compacts_a_frame_from_reply_preparation(
    idle_compaction_env: _Environment,
    conversation_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    case_kind: str,
) -> None:
    """A fixed reply requeues the stored answer's frame, but no store is probed when no budget can make it eligible."""
    case = idle_compaction_env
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
    scope = HistoryScope("agent", "agent")
    identity = None
    if case_kind == "team":
        case.config.teams["team"] = TeamConfig(display_name="Team", role="Help", model="default", agents=["agent"])
        scope = HistoryScope("team", "team")
    elif case_kind in {"private", "private-mismatch"}:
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
    elif case_kind == "private-mismatch":
        run.user_id = _FIXED_REPLY_REQUESTER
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
    eligible = case_kind not in {"over-cap", "no-caps", "private-mismatch"}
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
@pytest.mark.parametrize("warm_idle", ["native"], indirect=True)
async def test_native_idle_reports_when_stopped_during_the_checkpoint_write(
    warm_idle: _WarmIdle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An admitted write drains commit, after-hook, and pending marker inside the lock, then releases cleanly."""
    case, store, _, route = warm_idle
    loop, writing, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    persist = persist_native_after_checkpoint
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

    monkeypatch.setattr(native_checkpoint, "persist_native_after_checkpoint", held_write)
    monkeypatch.setattr(idle_compaction, "set_pending_idle_compaction", checked_set_pending)
    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("idle-after", [after])]))
    case.note()
    case.now += 204
    await case.service.sync(case.config)
    try:
        async with asyncio.timeout(5):
            await writing.wait()
            stop = asyncio.create_task(case.service.stop())
            await asyncio.sleep(0)  # Issue cancellation while the write still holds the conversation lock.
            release.set()
            await stop
    finally:
        release.set()
        await case.service.stop()

    assert lock_held_at_marker == [True]
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()
    session = _stored(store)
    answer = session.runs[-1].messages[-1]
    assert after_checkpoint_items(answer, route) == [_SIGNED_CHECKPOINT]
    (event,) = after_events
    assert event.kind == "idle"
    pending = read_scope_state(session).pending_idle_compaction
    assert pending is not None
    assert (pending.checkpoint_message_id, pending.checkpoint_route) == (answer.id, route)


@pytest.mark.asyncio
@pytest.mark.parametrize("warm_idle", ["text"], indirect=True)
async def test_text_idle_reports_when_stopped_during_the_summary_write(
    warm_idle: _WarmIdle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An admitted text idle write drains commit, after-hook, and pending marker inside the lock, then releases."""
    case, store, _, _ = warm_idle
    loop, writing, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    append = append_compaction_chunk
    real_set_pending = set_pending_idle_compaction
    after_events: list[CompactionHookContext] = []
    lock_held_at_marker: list[bool] = []

    def held_write(opened: ConversationStore, **kwargs: Any) -> bool:  # noqa: ANN401
        loop.call_soon_threadsafe(writing.set)
        assert release.wait(timeout=10)
        return append(opened, **kwargs)

    def checked_set_pending(opened: ConversationStore, **kwargs: Any) -> None:  # noqa: ANN401
        lock_held_at_marker.append(case.bot.lifecycle._conversation_for(_TARGET).lock.locked())
        real_set_pending(opened, **kwargs)

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        assert case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
        assert case.bot.lifecycle._conversation_for(_TARGET).lock.locked()
        after_events.append(ctx)

    monkeypatch.setattr(history_compaction, "append_compaction_chunk", held_write)
    monkeypatch.setattr(idle_compaction, "set_pending_idle_compaction", checked_set_pending)
    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("idle-after", [after])]))
    case.note()
    case.now += 204
    await case.service.sync(case.config)
    try:
        async with asyncio.timeout(5):
            await writing.wait()
            stop = asyncio.create_task(case.service.stop())
            await asyncio.sleep(0)  # Issue cancellation while the write still holds the conversation lock.
            release.set()
            await stop
    finally:
        release.set()
        await case.service.stop()

    assert lock_held_at_marker == [True]
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert case.bot.response_admission_gate.close_if_idle()
    session = _stored(store)
    assert session.summary is not None
    (event,) = after_events
    assert event.kind == "idle"
    assert event.transcript
    pending = read_scope_state(session).pending_idle_compaction
    assert pending is not None
    assert pending.summary_row_id == latest_summary_row_id(store, session)
    assert pending.checkpoint_message_id is None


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
    case.note()
    case.now += 204
    await case.due()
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
    cfg = case.config.defaults.compaction
    assert cfg is not None
    assert cfg.idle is not None
    if reason == "override-too-late":
        cfg.idle.idle_seconds = 225
    load = Mock(wraps=load_scope_session)
    build = AsyncMock(wraps=provider_registry.abuild_model_provider)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", load)
    monkeypatch.setattr(provider_registry, "abuild_model_provider", build)
    case.note()
    if reason == "opt-out":
        cfg.idle.enabled = False
    if reason in {"expires-at-dispatch", "policy-reloaded"}:
        read_tag = case.bot.client.room_get_state_event

        async def change_before_dispatch(*_args: str) -> nio.RoomGetStateEventError:
            if reason == "expires-at-dispatch":
                case.now = _T0 + 240
            else:
                case.config = case.config.model_copy(update={"ai_policy": AIPolicyConfig(default=["local"])})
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
    assert reason != "small" or case.bot.client.room_get_state_event.await_count == 0
    assert build.await_count == int(reason in {"wrong-prefix", "small-wrong-prefix"})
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
    case.note()
    case.now += 204
    await case.due()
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
        assert (event["event"], event["kind"]) == ("Idle compaction failed", "idle_compaction")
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
            config = case.config.defaults.compaction
            assert config is not None
            assert config.idle is not None
            config.idle.enabled = False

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


def _pause_idle_model(case: _Environment, summary: str) -> tuple[asyncio.Event, asyncio.Event]:
    in_request, release_idle = asyncio.Event(), asyncio.Event()

    async def pause() -> None:
        in_request.set()
        await release_idle.wait()

    case.model.turns[:] = [[Await(pause), *summary_steps(summary)]]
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
                    response_recovery_ready=lambda _turn: True,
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
@pytest.mark.parametrize("warm_idle", ["text", "native"], indirect=True)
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
            compaction = case.config.defaults.compaction
            assert compaction is not None
            assert compaction.idle is not None
            compaction.idle.enabled = False

    @hook(EVENT_COMPACTION_AFTER)
    async def after(_ctx: CompactionHookContext) -> None:
        after_called.append(True)

    case.bot.hooks = HookBindings(registry=HookRegistry.from_plugins([_plugin("idle-recheck", [before, after])]))
    case.note()
    case.now += 204
    await case.due()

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
@pytest.mark.parametrize("warm_idle", ["text", "native", "keep-warm"], indirect=True)
async def test_idle_timeout_cap_bounds_lock_hold_and_releases_resources(
    warm_idle: _WarmIdle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled idle summary or ping times out at the shared provider cap, not the turn's 600 seconds."""
    case, store, model, route = warm_idle
    keep_warm = case.config.defaults.compaction is None
    plan = resolve_history_preparation_inputs(
        config=case.config,
        history_settings=case.config.resolve_scope("agent").history_settings,
        active_model_name="default",
    ).execution_plan
    assert plan.compaction_timeout_seconds == 600
    assert idle_compaction.IDLE_PROVIDER_MAX_TIMEOUT_SECONDS == 60.0
    monkeypatch.setattr(idle_compaction, "IDLE_PROVIDER_MAX_TIMEOUT_SECONDS", 0.05)
    cancelled = asyncio.Event()
    conversation_lock = case.bot.lifecycle._conversation_for(_TARGET).lock

    async def stall() -> None:
        assert conversation_lock.locked()
        assert case.bot.response_admission_gate.in_flight_response_count == 1
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    if keep_warm:
        case.model.turns[:] = [[Await(stall)]]  # Stall after the ping's send gate.
    else:

        async def stalled_stream(_self: object, _request: ModelRequest) -> AsyncIterator[Any]:
            await stall()
            yield  # pragma: no cover

        monkeypatch.setattr(type(model), "stream", stalled_stream)
    case.note()
    case.now += 3180 if keep_warm else 204
    async with asyncio.timeout(5):
        await case.due()
        await cancelled.wait()  # Compaction cancels its separate provider task without waiting for its cleanup.
    if keep_warm:
        assert [sent.prewarm for sent in case.model.requests] == [True]
    session = _stored(store)
    if route is None:
        assert session.summary is None
    else:
        assert not after_checkpoint_items(session.runs[-1].messages[-1], route)
    assert not case.bot.lifecycle.is_conversation_busy(_ROOM, _THREAD)
    assert not conversation_lock.locked()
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
    settings = case.config.defaults.compaction
    assert settings is not None
    assert settings.idle is not None
    settings.idle.idle_seconds = idle_seconds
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
    case.note()
    case.now += 204
    await case.due()
    assert not case.model.requests
    assert not case.xml.requests
    assert not _stored(store).runs


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replaced", "redacted", "missing-id"])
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
            if change == "missing-id":
                run.messages[-1].id = ""
            else:
                run.messages[-1].content = "The answer was replaced."
            assert store.save_interrupted_record(session, run) == "written"
            return read_tag.return_value

        read_tag.side_effect = replace_answer
    case.note()
    case.now += 204
    await case.due()

    assert not case.model.requests
    assert not case.xml.requests
    assert [run.run_id for run in _stored(store).runs] == ["warm"]


def _enable_keep_warm(
    case: _Environment,
    *,
    compaction: bool = False,
    native_compaction: NativeCompactionReplay | None = None,
    requester_id: str | None = _REQUESTER,
) -> ConversationStore:
    case.config.defaults.prompt_cache_keep_warm = PromptCacheKeepWarmConfig(min_tokens=800, max_pings=2)
    case.config.models["default"].extra_kwargs = {"extended_cache_time": True}
    case.config.models["default"].pricing = ModelPricing(input=5, output=25, cache_write=8, cache_read=1)
    case.model.capabilities = Capabilities(
        prompt_cache=EXTENDED_PROMPT_CACHE,
        prompt_cache_prewarm=True,
        prompt_cache_credential_version=_CREDENTIAL_VERSION,
    )
    model = pipeline_provider(case.model)
    install_model_providers(case.monkeypatch, {"default": model})
    if not compaction:
        case.config.defaults.compaction = None
    return case.seed(
        cached_tokens=4100,
        completed=True,
        request_model=model,
        native_compaction=native_compaction,
        requester_id=requester_id,
    )


def _keep_warm_usage(store: ConversationStore) -> list[dict[str, Any]]:
    with store.transaction(write=False) as connection:
        rows = connection.execute(
            f"SELECT usage_data FROM {quote_identifier(store.names.usage)} WHERE run_id LIKE ?",  # noqa: S608
            ("prompt_cache_keep_warm:%",),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def _keep_warm_touch(store: ConversationStore) -> float | None:
    key = warm_frame_key(store.identity_key, HistoryScope("agent", "agent"), _SESSION)
    lease = lookup_warm_lease(key, _stored(store).runs[-1].messages[-1])
    return lease.touch[1] if lease is not None and lease.touch is not None else None


def _keep_warm_snapshot(store: ConversationStore, *, used: bool) -> Path:
    snapshot = entrypoint_snapshot_path(store.path, _SESSION)
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("kept snapshot")
    os.utime(snapshot, (_T0, _T0))
    if used:
        key = warm_frame_key(store.identity_key, HistoryScope("agent", "agent"), _SESSION)
        frame = lookup_fork_frame(key)
        assert frame is not None
        (run,) = _stored(store).runs
        lease = lookup_warm_lease(key, run.messages[-1])
        assert lease is not None
        remember_fork_frame(
            key,
            replace(frame[0], entrypoint_snapshot=(snapshot, snapshot.stat().st_ino)),
            frame[1],
            lease=lease,
        )
    return snapshot


@pytest.mark.asyncio
async def test_required_foreground_compaction_forks_after_idle_refresh(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The incoming turn must not replace the confirmed lease before its text summary forks."""
    case = idle_compaction_env
    store = _enable_keep_warm(case, compaction=True)
    compaction = case.config.defaults.compaction
    assert compaction is not None
    compaction.idle = None
    compaction.model = "default"
    compaction.threshold_tokens = 1_000
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100)), summary_steps("Short warm summary")]
    case.note()
    case.now += 53 * 60
    await case.due()
    assert _keep_warm_touch(store) == case.now
    assert len(_keep_warm_usage(store)) == 1

    case.now = _T0 + 70 * 60
    monkeypatch.setattr(
        history_runtime,
        "load_summarizer",
        lambda *args, **kwargs: replace(load_summarizer(*args, **kwargs), clock=lambda: case.now),
    )
    scope = HistoryScope("agent", "agent")
    context = load_scope_session(scope, _SESSION, case.paths, case.config, None)
    assert context is not None
    prepared = await history_runtime.prepare_scope_history(
        sizer=request_sizer(
            pipeline_provider(case.model),
            case.config,
            "default",
            frame_key=warm_frame_key(store.identity_key, scope, _SESSION),
        ),
        frame=request_frame("Continue the project."),
        resolved_inputs=resolve_history_preparation_inputs(
            config=case.config,
            history_settings=case.config.resolve_scope("agent").history_settings,
            active_model_name="default",
        ),
        runtime_paths=case.paths,
        config=case.config,
        scope_context=context,
        compaction_lifecycle=None,
        pipeline_timing=None,
        allow_native_compaction=False,
    )
    assert prepared.compaction_decision.mode == "required"
    ping, summary = case.model.requests
    assert ping.prewarm
    assert [message.role for message in summary.messages] == ["user", "assistant", "user"]
    assert "SYSTEM DIRECTIVE — CONTEXT COMPACTION" in str(summary.messages[-1].content)
    assert _stored(store).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot_used", [False, True])
async def test_keep_warm_replays_only_the_prefix_and_rearms_to_cap(
    idle_compaction_env: _Environment,
    *,
    snapshot_used: bool,
) -> None:
    """Two confirmed hits only move local warmth and record independent usage, not conversation history."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    before = _stored(store)
    snapshot = _keep_warm_snapshot(store, used=snapshot_used)
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100)) for _ in range(2)]
    case.note()
    case.now += 1
    await case.due()
    for count in (1, 2):
        candidate = next(iter(case.service._pending.values()))
        assert candidate.wake_at == _T0 + (3300 - 120) * count
        case.now = candidate.wake_at
        await case.due()
        assert _keep_warm_touch(store) == case.now
        assert snapshot.stat().st_mtime == (case.now if snapshot_used else _T0)
    assert not case.service._pending
    assert _stored(store) == before
    assert len(case.model.requests) == 2
    for request in case.model.requests:
        assert request.prewarm
        assert request.overrides.warm_cache_only
        assert not request.overrides.wait_for_connectivity
        assert [(msg.role, msg.content) for msg in request.messages] == [("user", _LARGE)]
    accounted = _keep_warm_usage(store)
    assert len(accounted) == 2
    assert all(row["user_id"] == _REQUESTER for row in accounted)
    assert all(row["requests"][0]["metrics"]["cache_read_tokens"] == 4100 for row in accounted)


@pytest.mark.asyncio
async def test_keep_warm_refresh_survives_a_contended_snapshot_lock(idle_compaction_env: _Environment) -> None:
    """A slow sidecar lock cannot block the worker or undo a confirmed provider refresh."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    snapshot = _keep_warm_snapshot(store, used=True)
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
    case.note()
    case.now += 3180
    with advisory_file_lock(snapshot.parent / ".lock"):
        attempt = asyncio.create_task(case.due())
        done, _ = await asyncio.wait({attempt}, timeout=5)
    await attempt
    assert attempt in done
    assert snapshot.stat().st_mtime == _T0
    assert _keep_warm_touch(store) == case.now
    assert len(_keep_warm_usage(store)) == 1
    assert case.service._pending  # The confirmed refresh still rearmed.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["miss", "mixed", "output", "provider-error", "unexpected-error", "redaction", "room-timeline"],
)
async def test_keep_warm_failure_never_refreshes_or_changes_history(
    idle_compaction_env: _Environment,
    outcome: str,
) -> None:
    """A paid miss, unexpected output, or partial failure is still metered; ineligible scopes never dispatch."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    before = _stored(store)
    snapshot = _keep_warm_snapshot(store, used=True)

    async def fail() -> None:
        message = "test error"
        if outcome == "unexpected-error":
            raise RuntimeError(message)
        raise AuthenticationFailed(message, provider="Anthropic")

    dispatches = outcome not in {"redaction", "room-timeline"}
    first_touch = _T0
    if dispatches:
        case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
        case.note()
        case.now += 3180
        await case.due()
        first_touch = case.now
        assert _keep_warm_touch(store) == first_touch
    case.model.turns[:] = (
        [[UsageReported(usage(0, 0, cache_read_tokens=900), final=False), Await(fail)]]
        if outcome in {"provider-error", "unexpected-error"}
        else [
            answer(
                "Unexpected" if outcome == "output" else "",
                usage(
                    0,
                    0,
                    cache_read_tokens=799 if outcome == "miss" else 4100,
                    cache_write_tokens=4100 if outcome == "mixed" else 0,
                ),
            ),
        ]
    )
    if outcome == "redaction":
        case.bot.redactions["$event-warm"] = None
    if not dispatches:
        case.note(MessageTarget.resolve(_ROOM, None, None) if outcome == "room-timeline" else None)
    case.now += 3180
    with capture_logs(processors=[merge_contextvars]) as logs:
        await case.due()
    if outcome == "unexpected-error":
        (event,) = [log for log in logs if log["log_level"] == "warning"]
        assert (event["event"], event["kind"]) == ("Prompt cache keep-warm failed", "prompt_cache_keep_warm")
    expected_sends = 2 if dispatches else 0
    assert len(case.model.requests) == expected_sends
    billed = _keep_warm_usage(store)
    assert len(billed) == expected_sends
    if outcome == "mixed":
        assert sum(row["requests"][0]["metrics"].get("cache_write_tokens", 0) for row in billed) == 4100
    assert not case.service._pending
    assert _keep_warm_touch(store) is None
    key = warm_frame_key(store.identity_key, HistoryScope("agent", "agent"), _SESSION)
    lease = lookup_warm_lease(key, before.runs[-1].messages[-1])
    assert lease is not None
    assert lease.touch is None
    if dispatches:
        assert lease.attempts == 2
        assert lease.spent > 0.0041
    assert snapshot.stat().st_mtime == first_touch
    assert _stored(store) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("compaction_dispatches", [False, True])
async def test_compaction_dispatch_stops_keep_warm_for_this_turn(
    idle_compaction_env: _Environment,
    *,
    compaction_dispatches: bool,
) -> None:
    """A compaction that sends excludes the ping, but a pre-dispatch rejection leaves it scheduled."""
    case = idle_compaction_env
    _enable_keep_warm(case, compaction=True)
    idle = case.config.defaults.compaction.idle
    idle.threshold_tokens = 2_000 if compaction_dispatches else 8_000
    case.model.turns[:] = [
        summary_steps("Short summary") if compaction_dispatches else answer("", usage(0, 0, cache_read_tokens=4100)),
    ]
    case.note()
    case.now += 3000
    await case.due()
    assert len(case.model.requests) == int(compaction_dispatches)
    if compaction_dispatches:
        assert not case.service._pending
    else:
        candidate = next(iter(case.service._pending.values()))
        assert candidate.compaction_checked
        assert candidate.wake_at == _T0 + 3180
        case.now = candidate.wake_at
        await case.due()
    (request,) = case.model.requests
    assert request.prewarm is not compaction_dispatches


@pytest.mark.asyncio
async def test_keep_warm_resolves_held_updates_before_slicing_the_answer(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The held system and its appended update must match the last reply's actual prefix."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    session = _stored(store)
    (run,) = session.runs
    case.model.capabilities = replace(case.model.capabilities, system_updates=lambda _: True)
    model = pipeline_provider(case.model)
    install_model_providers(monkeypatch, {"default": model})
    monkeypatch.setattr(prompt_hold, "time", SimpleNamespace(time=lambda: case.now))
    hold = prompt_hold.prompt_hold_path(store.path, _SESSION)
    request = ModelRequest(messages=(Message(role="system", content="Old system"), run.messages[0]), prompt_hold=hold)
    monkeypatch.setattr(case.service._loop, "start", lambda: None)

    async def reload_during_ping() -> None:
        case.config = case.config.model_copy()
        await case.service.sync(case.config)

    case.model.turns[:] = [
        answer("Noted"),
        answer("Noted"),
        [Await(reload_during_ping), *answer("", usage(0, 0, cache_read_tokens=4100))],
    ]
    _ = [event async for event in model.stream(request)]
    os.utime(hold, (_T0, _T0))
    changed = replace(request, messages=(Message(role="system", content="New system"), run.messages[0]))
    completed = [event async for event in model.stream(changed)][-1]
    assert isinstance(completed, TurnCompleted)
    stamp_request_identity(completed.message, model, changed)
    run.messages[-1].meta = completed.message.meta
    assert store.save_interrupted_record(session, run) == "written"
    key = warm_frame_key(store.identity_key, HistoryScope("agent", "agent"), _SESSION)
    remember_answer_frame(key, run.run_id, changed, run.messages[-1], case.warm_owner, _CREDENTIAL_VERSION)
    complete_warm_answer(key, run)
    sent_prefix = case.model.requests[-1].messages
    assert len(sent_prefix) == 3  # held system, ordinary user message, appended system update
    case.note()
    case.now += 3180
    await case.due()
    assert len(case.model.requests) == 3
    ping = case.model.requests[-1]
    assert ping.prewarm
    assert ping.prompt_hold is None
    assert [(item.role, item.content) for item in ping.messages] == [(item.role, item.content) for item in sent_prefix]
    assert hold.stat().st_mtime == case.now
    (billed,) = _keep_warm_usage(store)
    assert billed["provider_calls"][0]["outcome"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_hit", [False, True])
async def test_keep_warm_reload_and_fixed_reply_do_not_reset_progress(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cache_hit: bool,
) -> None:
    """Reload requeues the same answer, and a fixed response does not add a new model answer."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    snapshot = _keep_warm_snapshot(store, used=True)
    if cache_hit:
        case.config.defaults.prompt_cache_keep_warm = PromptCacheKeepWarmConfig(min_tokens=800, max_pings=1)
    monkeypatch.setattr(case.service._loop, "start", lambda: None)  # Drive the sequential worker by hand.

    async def reload_during_ping() -> None:
        case.config = case.config.model_copy()
        await case.service.sync(case.config)

    case.model.turns[:] = [
        [Await(reload_during_ping), *answer("", usage(0, 0, cache_read_tokens=4100 if cache_hit else 799))],
    ]
    case.note()
    case.now += 3180
    await case.due()
    assert case.service._pending  # The reload requeued while the old candidate was in flight.
    assert snapshot.stat().st_mtime == (case.now if cache_hit else _T0)
    assert _keep_warm_touch(store) == (case.now if cache_hit else None)
    await case.due()
    assert not case.service._pending
    case.note()  # No new stored answer.
    case.now += 3180 if cache_hit else 1
    await case.due()
    assert not case.service._pending
    assert len(case.model.requests) == len(_keep_warm_usage(store)) == 1


@pytest.mark.asyncio
async def test_keep_warm_rechecks_compaction_after_threshold_reload(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lower threshold can compact a refreshed prefix instead of spending another ping."""
    case = idle_compaction_env
    store = _enable_keep_warm(case, compaction=True)
    idle = case.config.defaults.compaction.idle
    idle.threshold_tokens = 8000
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100)), summary_steps("Short summary")]
    build = AsyncMock(wraps=provider_registry.abuild_model_provider)
    monkeypatch.setattr(provider_registry, "abuild_model_provider", build)
    case.note()
    case.now += 3000
    await case.due()
    build.assert_not_awaited()  # The later refresh can wait without building a provider.
    case.now += 180
    await case.due()
    assert next(iter(case.service._pending.values())).compaction_checked
    monkeypatch.setattr(case.service._loop, "start", lambda: None)
    idle.threshold_tokens = 2000
    case.config = case.config.model_copy()
    await case.service.sync(case.config)
    await case.due()
    candidate = next(iter(case.service._pending.values()))
    assert candidate.wake_at == _T0 + 3180 + 3000
    case.now = candidate.wake_at
    await case.due()
    assert [request.prewarm for request in case.model.requests] == [True, False]
    assert _stored(store).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("payer", [_REQUESTER, None], ids=["known-requester", "unattributed"])
async def test_fixed_reply_cannot_move_keep_warm_spend_to_its_requester(
    idle_compaction_env: _Environment,
    payer: str | None,
) -> None:
    """Bob's fixed reply can queue the ping but cannot claim its bill or appear in its request log."""
    case = idle_compaction_env
    store = _enable_keep_warm(case, requester_id=payer)
    case.config.models["default"].pricing = ModelPricing(input=5, output=25, cache_write=8, cache_read=1)
    bob = "@bob:example.org"

    async def verify_request_log() -> None:
        expected = {
            "agent_id": "agent",
            "session_id": _SESSION,
            "room_id": _ROOM,
            "thread_id": _THREAD,
            "correlation_id": require_tool_runtime_context().turn_id,
            "kind": "prompt_cache_keep_warm",
        }
        assert current_llm_request_log_context() == (expected if payer is None else {**expected, "requester_id": payer})
        context = get_contextvars()
        assert expected.items() <= context.items()
        assert context.get("requester_id") == payer

    case.model.turns[:] = [[Await(verify_request_log), *answer("", usage(0, 0, cache_read_tokens=4100))]]
    monitor = Mock(spec=BudgetMonitor)

    def verify_post_commit(*_args: object) -> None:
        (row,) = _keep_warm_usage(store)
        assert row["user_id"] == payer

    monitor.response_finished.side_effect = verify_post_commit
    case.service.budget_monitor = monitor
    case.note()
    case.service.note_turn_finished("agent", _TARGET, bob)  # No run for the fixed reply.
    case.now += 3180
    with bound_log_context(requester_id=bob), bind_llm_request_log_context(requester_id=bob):
        await case.due()
        assert current_llm_request_log_context()["requester_id"] == bob
    monitor.response_finished.assert_called_once_with(payer, 0.0041, datetime.fromtimestamp(case.now, tz=UTC))


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [0, 1], ids=["no-write-savings", "anchor-in-upper-tier"])
async def test_keep_warm_uses_shared_price_for_unpriced_alias(idle_compaction_env: _Environment, cap: int) -> None:
    """An unpriced active alias cannot bypass the cap of a priced alias on the same route."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    active = case.config.models["default"]
    active.pricing = None
    tier = ModelPricingTier(above_input_tokens=4000, input=10, output=50, cache_write=10, cache_read=3)
    pricing = (
        ModelPricing(input=5, output=25, cache_write=8, cache_read=1, tiers=[tier])
        if cap
        else ModelPricing(input=5, output=25, cache_write=1, cache_read=1)
    )
    # With the tiered tariff, the base allows two pings (configured max), but the stored 4,100-token reply allows one.
    case.config.models["priced-sibling"] = active.model_copy(update={"pricing": pricing})
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
    case.note()
    case.now += 3180
    await case.due()
    assert [sent.prewarm for sent in case.model.requests] == [True] * cap
    assert len(_keep_warm_usage(store)) == cap
    assert not case.service._pending


@pytest.mark.asyncio
async def test_unpriced_keep_warm_never_dispatches(idle_compaction_env: _Environment) -> None:
    """An unpriced route cannot spend even when its prefix would hit."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    case.config.models["default"].pricing = None
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
    monitor = Mock(spec=BudgetMonitor)
    case.service.budget_monitor = monitor
    case.note()
    case.now += 3180
    await case.due()
    assert not case.model.requests
    assert not _keep_warm_usage(store)
    monitor.response_finished.assert_not_called()


@pytest.mark.asyncio
async def test_keep_warm_uses_tiered_rates_even_if_the_ledger_write_fails(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report dispatched spend at its whole-request tier even if independent usage could not be saved."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    case.config.models["default"].pricing = ModelPricing(
        input=5,
        output=25,
        cache_write=8,
        cache_read=1,
        tiers=[ModelPricingTier(above_input_tokens=900, input=10, output=50, cache_write=10, cache_read=3)],
    )
    metrics = usage(0, 0, cache_read_tokens=4100)
    # The Anthropic adapter proves singleton request boundaries even for cache-only usage.
    case.model.turns[:] = [
        [
            UsageReported(metrics, request_tokens=(metrics.tokens,)),
            TurnCompleted(message=Message(role="assistant", metrics=metrics), stop_reason="end"),
        ],
    ]
    monitor = Mock(spec=BudgetMonitor)
    case.service.budget_monitor = monitor
    failed_write = AsyncMock(side_effect=OSError("Test ledger error"))
    monkeypatch.setattr(idle_keep_warm, "record_helper_usage", failed_write)
    case.note()
    case.now += 3180
    await case.due()
    failed_write.assert_awaited_once()
    monitor.response_finished.assert_called_once_with(_REQUESTER, 0.0123, datetime.fromtimestamp(case.now, tz=UTC))
    assert not _keep_warm_usage(store)
    assert _keep_warm_touch(store) == case.now
    assert not case.service._pending  # Tier rates allow one ping, even though base rates permit two.


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True], ids=["canonical", "native"])
async def test_keep_warm_without_a_context_or_replay_window(idle_compaction_env: _Environment, *, native: bool) -> None:
    """An exact prefix needs no sizing limit because a ping adds no prompt or output tokens."""
    case = idle_compaction_env
    case.config.models["default"].context_window = None
    saved_native = NativeCompactionReplay(route="test-native", threshold=50_000) if native else None
    store = _enable_keep_warm(case, native_compaction=saved_native)
    plan = resolve_history_preparation_inputs(
        config=case.config,
        history_settings=case.config.resolve_scope("agent").history_settings,
        active_model_name="default",
    ).execution_plan
    assert plan.compaction_context_window is None
    assert plan.replay_window_tokens is None
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
    case.note()
    case.now += 3180
    await case.due()
    (ping,) = case.model.requests
    assert ping.prewarm
    assert ping.native_compaction == saved_native
    assert _keep_warm_touch(store) == case.now


@pytest.mark.asyncio
async def test_keep_warm_presend_skip_has_no_usage(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiry between validation and SDK dispatch has no provider call, usage row, or budget notification."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    dispatched = AsyncMock()
    case.model.turns[:] = [[Await(dispatched), *answer("", usage(0, 0, cache_read_tokens=4100))]]
    monitor = Mock(spec=BudgetMonitor)
    case.service.budget_monitor = monitor
    pin = Mock(wraps=pin_warm_answer_dispatch)

    def expire_on_pin(*args: object, **kwargs: object) -> object:
        pinned = pin(*args, **kwargs)
        case.now = _T0 + 3300
        return pinned

    monkeypatch.setattr(idle_keep_warm, "pin_warm_answer_dispatch", expire_on_pin)
    case.note()
    case.now += 3180
    await case.due()
    pin.assert_called_once()
    dispatched.assert_not_awaited()
    assert not _keep_warm_usage(store)
    monitor.response_finished.assert_not_called()
    assert _keep_warm_touch(store) is None


@pytest.mark.asyncio
async def test_stop_drains_an_accepted_sidecar_touch(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown waits for an accepted touch instead of letting a queued filesystem operation outlive it."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    path = _keep_warm_snapshot(store, used=True)
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()

    def blocked_touch(path: Path, version: os.stat_result, *, now: float) -> None:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=5)
        touch_file_version(path, version, now=now)

    monkeypatch.setattr(idle_keep_warm, "touch_file_version", blocked_touch)
    case.note()
    case.now += 3180
    await case.service.sync(case.config)
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            stop = asyncio.create_task(case.service.stop())
            await asyncio.sleep(0)
            assert not stop.done()
            assert path.stat().st_mtime == _T0
            release.set()
            await stop
    finally:
        release.set()
        await case.service.stop()
    assert path.stat().st_mtime == case.now


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_warm_enabled", [False, True])
async def test_reloading_during_dispatched_compaction_cannot_ping_its_anchor(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    *,
    keep_warm_enabled: bool,
) -> None:
    """Disabling compaction after dispatch cannot make the same stored answer eligible for a cache ping."""
    case = idle_compaction_env
    store = _enable_keep_warm(case, compaction=True)
    settings = case.config.defaults.prompt_cache_keep_warm
    case.config.defaults.prompt_cache_keep_warm = settings.model_copy(update={"enabled": keep_warm_enabled})
    monkeypatch.setattr(case.service._loop, "start", lambda: None)

    async def reload_during_compaction() -> None:
        defaults = case.config.defaults.model_copy(update={"compaction": None, "prompt_cache_keep_warm": settings})
        case.config = case.config.model_copy(update={"defaults": defaults})
        await case.service.sync(case.config)

    case.model.turns[:] = [[Await(reload_during_compaction), *summary_steps("Short summary")]]
    case.note()
    case.now += 3000
    await case.due()
    assert case.service._pending  # New config requeued the answer, but the previous dispatch fences it.
    assert _stored(store).summary is None
    case.now += 180
    await case.due()
    assert not case.service._pending
    (request,) = case.model.requests
    assert not request.prewarm


@pytest.mark.asyncio
async def test_keep_warm_cannot_spend_from_a_presend_template(idle_compaction_env: _Environment) -> None:
    """An evicted completion cannot be recreated by preparing a request or noticing a fixed reply."""
    case = idle_compaction_env
    store = _enable_keep_warm(case)
    key = warm_frame_key(store.identity_key, HistoryScope("agent", "agent"), _SESSION)
    frame = lookup_fork_frame(key)
    assert frame is not None
    _clear_fork_frames()
    remember_fork_frame(key, *frame)
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
    case.note()
    case.now += 3180
    await case.due()
    assert not case.model.requests
    assert not _keep_warm_usage(store)


@pytest.mark.asyncio
async def test_keep_warm_rejects_checkpoint_answer(idle_compaction_env: _Environment) -> None:
    """A checkpoint produced by the anchor supersedes the input that produced it."""
    case = idle_compaction_env
    native = NativeCompactionReplay(route="test-native", threshold=50_000, basis="known")
    store = _enable_keep_warm(case, native_compaction=native)
    session = _stored(store)
    (run,) = session.runs
    record_native_checkpoint(run.messages[-1], [_SIGNED_CHECKPOINT], native)
    assert store.save_interrupted_record(session, run) == "written"
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100))]
    case.note()
    case.now += 3180
    await case.due()
    assert not case.model.requests


@pytest.mark.asyncio
async def test_explicit_compaction_clock_survives_a_refresh(idle_compaction_env: _Environment) -> None:
    """A refresh extends expiry but cannot postpone a configured quiet-period compaction."""
    case = idle_compaction_env
    store = _enable_keep_warm(case, compaction=True)
    case.config.defaults.compaction.idle.idle_seconds = 3600
    case.model.turns[:] = [answer("", usage(0, 0, cache_read_tokens=4100)), summary_steps("Short summary")]
    case.note()
    case.now += 3180
    await case.due()
    case.now = _T0 + 4200
    with capture_logs() as logs:
        await case.due()
    (event,) = [log for log in logs if log["event"] == "Idle compaction completed"]
    assert (event["idle_elapsed_s"], event["cache_age_s"]) == (4200.0, 1020.0)
    assert [request.prewarm for request in case.model.requests] == [True, False]
    assert _stored(store).summary is not None


def _managed_bot(orchestrator: _MultiAgentOrchestrator, case: _Environment) -> AgentBot:
    bot = AgentBot(AgentMatrixUser("agent", "@agent:example.org", "Agent", None), rooms=[], orchestrator=orchestrator)
    orchestrator.fleet.add("agent", bot)
    bot.client = case.bot.client
    return bot


@pytest.mark.asyncio
@pytest.mark.parametrize("retire_at", ["after-save", "in-flight", "orphan"])
async def test_replaced_bot_cannot_spend_or_project_warmth(idle_compaction_env: _Environment, retire_at: str) -> None:
    """Fleet replacement on the same config and empty registry fences both early and exact warmth."""
    case = idle_compaction_env
    case.config.defaults.compaction = None
    case.model.capabilities = Capabilities(
        prompt_cache=EXTENDED_PROMPT_CACHE,
        prompt_cache_prewarm=True,
        prompt_cache_credential_version=_CREDENTIAL_VERSION,
    )
    orchestrator = _MultiAgentOrchestrator(case.paths, config=case.config)
    bot = _managed_bot(orchestrator, case)
    runtime = bot.tool_runtime_support.build_turn_context(
        _TARGET,
        user_id=_REQUESTER,
        active_model_name="default",
        turn_id="test",
    )
    assert runtime is not None
    serving_registry = bot.hook_registry

    async def replace_bot() -> None:
        await orchestrator.fleet.stop(["agent"])
        replacement = _managed_bot(orchestrator, case)
        assert replacement.config is case.config
        assert replacement.hook_registry is serving_registry
        assert bot.hook_registry is not replacement.hook_registry

    steps = answer("Stored reply", usage(0, 4, cache_read_tokens=50_000))
    case.model.turns[:] = [[Await(replace_bot), *steps] if retire_at == "in-flight" else steps]
    turn = make_turn_context("agent", session_id=_SESSION, room_id=_ROOM, thread_id=_THREAD, requester_id=_REQUESTER)
    with nullcontext() if retire_at == "orphan" else tool_runtime_context(runtime):
        assert (await ai_response(replace(turn, prompt="Hello"), case.paths, case.config)).text == "Stored reply"
    scope = HistoryScope("agent", "agent")
    context = load_scope_session(scope, _SESSION, case.paths, case.config, None)
    assert context is not None
    store = context.storage
    saved = _stored(store).runs[-1].messages[-1]
    key = warm_frame_key(store.identity_key, scope, _SESSION)
    if retire_at == "after-save":
        lease = lookup_warm_lease(key, saved)
        assert lease is not None
        assert lease.is_current()
        lease.touch = (_T0, _T0 + 1)
        assert _keep_warm_touch(store) == _T0 + 1
        await replace_bot()
        assert _keep_warm_touch(store) is None
        assert not lease.is_current()
    assert lookup_warm_lease(key, saved) is None
    assert lookup_fork_frame(key) is not None  # Retirement never clears the manual compaction frame.


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_at", [None, "tuning", "tools", "in-flight", "after-save"])
async def test_live_reload_fences_only_replay_changing_warm_answers(
    idle_compaction_env: _Environment,
    reload_at: str | None,
) -> None:
    """A turn finishing after publication can grant spend only if its replay remains valid."""
    case = idle_compaction_env
    case.config.defaults.compaction = None
    case.model.capabilities = Capabilities(
        prompt_cache=EXTENDED_PROMPT_CACHE,
        prompt_cache_prewarm=True,
        prompt_cache_credential_version=_CREDENTIAL_VERSION,
    )
    orchestrator = _MultiAgentOrchestrator(case.paths, config=case.config)
    orchestrator.running = True

    async def reload() -> None:
        if reload_at in {"tuning", "tools"}:
            incoming = case.config.model_copy(deep=True)
            if reload_at == "tuning":
                incoming.defaults.prompt_cache_keep_warm = PromptCacheKeepWarmConfig(min_tokens=51_000)
            else:
                incoming.agents["agent"].tools = ["calculator"]
            orchestrator._publish_config(ConfigUpdatePlan(new_config=incoming), staged=None)
            assert orchestrator.config is incoming
        else:
            await orchestrator.reload_plugins_now(source="test")
            assert orchestrator.config is case.config

    steps = answer("Stored reply", usage(0, 4, cache_read_tokens=50_000))
    case.model.turns[:] = [[Await(reload), *steps] if reload_at in {"in-flight", "tuning", "tools"} else steps]
    turn = make_turn_context("agent", session_id=_SESSION, room_id=_ROOM, thread_id=_THREAD, requester_id=_REQUESTER)
    bot = _managed_bot(orchestrator, case)
    runtime = bot.tool_runtime_support.build_turn_context(
        _TARGET,
        user_id=_REQUESTER,
        active_model_name="default",
        turn_id="test",
    )
    assert runtime is not None
    with tool_runtime_context(runtime):
        assert (await ai_response(replace(turn, prompt="Hello"), case.paths, case.config)).text == "Stored reply"
    scope = HistoryScope("agent", "agent")
    context = load_scope_session(scope, _SESSION, case.paths, case.config, None)
    assert context is not None
    store = context.storage
    saved = _stored(store).runs[-1].messages[-1]
    key = warm_frame_key(store.identity_key, scope, _SESSION)
    if reload_at == "after-save":
        assert lookup_warm_lease(key, saved) is not None
        await reload()
    assert (lookup_warm_lease(key, saved) is not None) is (reload_at in {None, "tuning"})


@pytest.mark.parametrize("scope", ["defaults", "agents", "teams"])
@pytest.mark.parametrize("change", ["idle-only", "non-idle-null"])
def test_config_publication_preserves_only_idle_tuning(
    idle_compaction_env: _Environment,
    scope: str,
    change: str,
) -> None:
    """Only idle fields may change without revoking completed leases, including authored nulls."""
    case = idle_compaction_env
    case.config.teams["team"] = TeamConfig(display_name="Team", role="Test", agents=["agent"])
    store = _enable_keep_warm(case, compaction=True)
    key = warm_frame_key(store.identity_key, HistoryScope("agent", "agent"), _SESSION)
    saved = _stored(store).runs[-1].messages[-1]
    assert lookup_warm_lease(key, saved) is not None
    new = case.config.model_copy(deep=True)
    if scope == "defaults":
        assert new.defaults.compaction is not None
        if change == "idle-only":
            new.defaults.compaction.idle = None
        else:
            new.defaults.compaction.model = None
    else:
        entity = new.agents["agent"] if scope == "agents" else new.teams["team"]
        entity.compaction = (
            CompactionOverrideConfig(idle=IdleCompactionOverrideConfig(threshold_tokens=8000))
            if change == "idle-only"
            else CompactionOverrideConfig(idle=None, model=None)
        )
    case.service.on_config_published(case.config, new, plugins_changed=False)
    assert (lookup_warm_lease(key, saved) is not None) is (change == "idle-only")


def _change_real_turn_route(case: _Environment, change: str | None) -> None:
    if change == "tools":
        previous = case.config
        defaults = previous.defaults.model_copy(update={"tools": []})
        case.config = previous.model_copy(update={"defaults": defaults})
        case.service.on_config_published(previous, case.config, plugins_changed=False)
    elif change == "opt-out":
        case.config.defaults.prompt_cache_keep_warm = PromptCacheKeepWarmConfig(enabled=False)
    elif change == "restart":
        _clear_fork_frames()
    elif change == "alias":
        set_thread_model_override(
            case.paths,
            thread_id=_THREAD,
            model_name="other",
            entity_names=["agent"],
            config=case.config,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [None, "tools", "opt-out", "restart", "model:default", "anthropic", "ANTHROPIC_API_KEY", "alias"],
)
async def test_real_turn_keeps_its_claude_wire_prefix_for_the_next_turn(  # noqa: PLR0915 - three observed requests
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    change: str | None,
) -> None:
    """A saved ordinary answer grants spend, and a subsequent ordinary request actually extends the refreshed input."""
    case = idle_compaction_env
    monkeypatch.setattr(case.service._loop, "start", lambda: None)
    case.config.defaults.compaction = None
    entry = case.config.models["default"]
    entry.extra_kwargs = {"extended_cache_time": True}
    entry.pricing = ModelPricing(input=5, output=25, cache_write=8, cache_read=1)
    first = {"input_tokens": 10, "output_tokens": 4, "cache_creation_input_tokens": 50_000}
    read = {"input_tokens": 10, "output_tokens": 0, "cache_read_input_tokens": 50_000}
    first_blocks = [{"type": "text", "text": "First answer"}]

    def next_turn(_: object) -> httpx.Response:
        return sse_reply([{"type": "text", "text": "Next answer"}], usage={**read, "output_tokens": 4})

    credentials = get_runtime_shared_credentials_manager(case.paths)
    rotation = change if change in {"model:default", "anthropic", "ANTHROPIC_API_KEY"} else None
    service = rotation or "ANTHROPIC_API_KEY"
    if change == "alias":
        entry.api_key = "test-account-a"
    else:
        credentials.save_credentials(service, {"api_key": "test-account-a"})

    def first_turn(request: SentRequest) -> httpx.Response:
        assert request.headers["x-api-key"] == "test-account-a"
        if rotation:
            # Rotate before the answer completes; capture must use the already-built provider's snapshot.
            credentials.save_credentials(rotation, {"api_key": "test-account-b"})
        return sse_reply(first_blocks, usage=first)

    wire = Wire(
        first_turn,
        httpx.Response(200, json=claude_message([], usage=read)),
        next_turn,
    )
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    monkeypatch.setattr(provider_registry, "build_model_provider", build_model_provider)
    entry.id = "claude-sonnet-4-6"
    entry.context_window = 100_000
    if change == "alias":
        case.config.models["other"] = entry.model_copy(update={"api_key": "test-account-b"})
    turn = make_turn_context("agent", session_id=_SESSION, room_id=_ROOM, thread_id=_THREAD, requester_id=_REQUESTER)
    bot = _managed_bot(_MultiAgentOrchestrator(case.paths, config=case.config), case)
    runtime = bot.tool_runtime_support.build_turn_context(
        _TARGET,
        user_id=_REQUESTER,
        active_model_name="default",
        turn_id="test",
    )
    assert runtime is not None
    with tool_runtime_context(runtime):
        assert (await ai_response(replace(turn, prompt=_LARGE), case.paths, case.config)).text == "First answer"
    store = load_scope_session(HistoryScope("agent", "agent"), _SESSION, case.paths, case.config, None).storage
    saved = _stored(store)
    case.now = int(saved.updated_at)
    case.note()
    _change_real_turn_route(case, change)
    if change is not None:
        await case.service.sync(case.config)
    case.now += 3180
    await case.due()
    if change is not None:
        assert len(wire.requests) == 1
        assert not _keep_warm_usage(store)
        return
    assert len(wire.requests) == 2
    assert _stored(store) == saved
    with tool_runtime_context(runtime):
        assert (await ai_response(replace(turn, prompt="Keep going."), case.paths, case.config)).text == "Next answer"
    first_body, ping, follow = [wire.body(i) for i in range(3)]
    assert first_body["stream"] is True
    assert ping["stream"] is False
    assert follow["stream"] is True
    assert ping["max_tokens"] == 0
    assert {k: v for k, v in ping.items() if k not in {"stream", "max_tokens"}} == {
        k: v for k, v in first_body.items() if k not in {"stream", "max_tokens"}
    }
    assert follow["system"] == ping["system"]
    assert follow.get("tools") == ping.get("tools")
    assert follow["messages"][0]["role"] == ping["messages"][0]["role"] == "user"
    assert [block["text"] for block in follow["messages"][0]["content"]] == [
        block["text"] for block in ping["messages"][0]["content"]
    ]
    next_answer = _stored(store).runs[-1].messages[-1]
    assert next_answer.metrics.tokens.cache_read_tokens == 50_000
    key = warm_frame_key(store.identity_key, HistoryScope("agent", "agent"), _SESSION)
    assert lookup_warm_lease(key, saved.runs[-1].messages[-1]) is None
    assert lookup_warm_lease(key, next_answer) is not None
