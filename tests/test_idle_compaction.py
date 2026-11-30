"""Idle compaction spends only on eligible Matrix history and yields to foreground work."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import nio
import pytest
import pytest_asyncio
from pydantic import ValidationError

from mindroom.bot import AgentBot
from mindroom.coalescing.batch import requester_coalescing_key
from mindroom.coalescing.gate import CoalescingGate
from mindroom.coalescing.ingress_lanes import ReceiptLaneKey
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import (
    CompactionConfig,
    CompactionOverrideConfig,
    IdleCompactionConfig,
    IdleCompactionOverrideConfig,
    ModelConfig,
    ModelPricing,
)
from mindroom.constants import AI_RUN_METADATA_KEY, MATRIX_EVENT_ID_METADATA_KEY
from mindroom.event_journal import EventClass, EventKind, InboundEvent
from mindroom.history import compaction
from mindroom.history.idle_compaction import assess_conversation_quietness, resolve_idle_prompt_cache_policy
from mindroom.history.replay import scope_visible_runs
from mindroom.history.session_context import create_scope_session_storage, scope_session_database_path
from mindroom.history.storage import read_scope_state, set_force_compaction
from mindroom.history.summary_fork import remember_fork_frame, warm_frame_key
from mindroom.history.types import HistoryScope
from mindroom.hooks import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE, CompactionHookContext, HookRegistry, hook
from mindroom.llm.errors import ContextWindowExceeded, ModelSafeguardRefusal, ProviderUnavailable
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import ELASTIC_PROMPT_CACHE
from mindroom.llm.provider import Capabilities, ModelRequest, TokenCounter
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.llm.usage import MessageMetrics
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.message_target import MessageTarget
from mindroom.orchestration import idle_compaction_runtime
from mindroom.orchestration.idle_compaction_runtime import IdleCompactionService, _IdleCompactionWorker
from mindroom.providers import registry as provider_registry
from mindroom.providers.identity import model_identity
from mindroom.response_lifecycle import ResponseLifecycleCoordinator
from mindroom.room_model_policy import (
    PolicyScopeState,
    RoomModelPolicy,
    active_lock_policy,
    current_room_model_policy,
    room_model_policy_scope,
    strict_outbound_ai_scope,
)
from mindroom.session_storage.schema import quote_identifier
from mindroom.session_storage.types import ConversationSession
from mindroom.thread_models import set_thread_model_override
from mindroom.thread_tags import RESOLVED_THREAD_TAG, THREAD_TAGS_EVENT_TYPE
from mindroom.tool_jobs.runtime import BackgroundJob, background_runtime_scope
from mindroom.tool_system.runtime_context import HookBindings
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.usage.stats import collect_admin_usage
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.conftest import (
    bind_runtime_paths,
    install_model_providers,
    make_conversation_reader_mock,
    make_relation_lookup,
    seed_session,
    test_runtime_paths,
)
from tests.fakes.scripted_model import Await, ScriptedModel, tool_call, usage
from tests.fakes.summary_model import summary_model, summary_steps, summary_turn
from tests.history_helpers import _plugin, record_native_checkpoint, stamp_request_identity
from tests.journal_helpers import record_room_history_recovery
from tests.providers.openai_family_support import responses_adapter

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.history.session_runs import Cursor
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_ROOM = "!room:example.org"
_OTHER_ROOM = "!other:example.org"
_ALLOWED_MODELS_STATE = (ROOM_SETTINGS_EVENT_TYPE, "allowed_models")
_THREAD = "$thread:example.org"
_SESSION = f"{_ROOM}:{_THREAD}"
_REQUESTER = "@example:example.org"
_T0 = 1_760_000_000
_LARGE = "Details about a fictional project. " * 290


@dataclass
class _Bot:
    config: Config
    paths: RuntimePaths
    principal: PrincipalStore
    lifecycle: ResponseLifecycleCoordinator = field(default_factory=ResponseLifecycleCoordinator)
    redactions: dict[str, str | None] = field(default_factory=dict)
    client: AsyncMock = field(default_factory=AsyncMock)
    hooks: HookRegistry = field(default_factory=HookRegistry.empty)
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
        self.tool_runtime_support = self

    def journal_principal(self) -> PrincipalStore:
        return self.principal

    is_conversation_busy = AgentBot.is_conversation_busy
    idle_blocker = AgentBot.idle_blocker
    run_idle_compaction = AgentBot.run_idle_compaction

    async def redacted_history_events_for_room(self, room_id: str, event_ids: tuple[str, ...]) -> dict[str, str | None]:
        assert room_id in self.client.rooms
        return {event: self.redactions[event] for event in event_ids if event in self.redactions}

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
            hooks=HookBindings(registry=self.hooks),
        )


@dataclass
class _Environment:
    config: Config
    paths: RuntimePaths
    bot: _Bot
    worker: _IdleCompactionWorker
    summary: ScriptedModel
    now: int = _T0

    async def sweep(self) -> None:
        if await self.worker.sync_progress(self.config):
            await self.worker._run_cycle(self.config)

    def cursor(self, session_id: str = _SESSION, *, entity: str = "agent") -> Cursor | None:
        state = json.loads(self.worker._state_path().read_text())
        progress = state["entities"].get(entity)
        if progress is None:
            return None
        return next((entries[session_id] for entries in progress["scopes"].values() if session_id in entries), None)

    def seed(
        self,
        *runs: RunRecord | TeamRunRecord,
        updated: int = _T0 + 1,
        entity: str = "agent",
        identity: ToolExecutionIdentity | None = None,
    ) -> ConversationStore:
        session_id = runs[0].session_id
        assert session_id is not None
        scope = HistoryScope("team" if entity in self.config.teams else "agent", entity)
        store = create_scope_session_storage(
            scope=scope,
            config=self.config,
            runtime_paths=self.paths,
            execution_identity=identity,
        )
        seed_session(
            store,
            ConversationSession(session_id=session_id, kind=scope.kind, owner_id=entity, runs=list(runs)),
        )
        self.touch(store, session_id, updated)
        return store

    @staticmethod
    def touch(store: ConversationStore, session_id: str, updated: int) -> None:
        with store.transaction(write=True) as connection:
            connection.execute(
                f"UPDATE {quote_identifier(store.names.sessions)} SET updated_at = ? WHERE session_id = ?",  # noqa: S608
                (updated, session_id),
            )


def _config(**idle: object) -> Config:
    return Config(
        agents={"agent": AgentConfig(display_name="Agent", role="Help with a fictional project")},
        defaults={
            "compaction": {
                "model": "summary",
                "reserve_tokens": 500,
                "idle": {
                    "idle_seconds": 10,
                    "threshold_tokens": 2000,
                    "retry_cooldown_seconds": 10,
                    "stale_ttl_seconds": 60,
                    **idle,
                },
            },
        },
        models={
            "default": ModelConfig(provider="synthetic", id="scripted-model", context_window=12_000),
            "summary": ModelConfig(provider="synthetic", id="summary-model", context_window=32_000),
        },
    )


@pytest_asyncio.fixture
async def idle_compaction_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
) -> _Environment:
    """Use real stores and foreground gates but script the models and wall clock."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(_config(), paths)
    bot = _Bot(config, paths, journal_store.principal("agent@idle-compaction"))
    worker = _IdleCompactionWorker(
        paths,
        lambda: case.config,
        lambda _: cast("AgentBot", bot),
        None,
        asyncio.Event(),
        clock=lambda: case.now,
    )
    summary = summary_model(default="Short summary of the fictional project.")
    case = _Environment(config, paths, bot, worker, summary)
    install_model_providers(monkeypatch, {"default": ScriptedModel([]), "summary": summary})
    await case.sweep()
    case.now += 30
    return case


def _run(
    name: str,
    text: str = _LARGE,
    *,
    session: str = _SESSION,
    room_id: str = _ROOM,
    at: int = _T0 + 1,
) -> RunRecord:
    return RunRecord(
        run_id=name,
        agent_id="agent",
        session_id=session,
        created_at=at,
        status=RunStatus.completed,
        metadata={"room_id": room_id, "requester_id": _REQUESTER, MATRIX_EVENT_ID_METADATA_KEY: f"$event-{name}"},
        messages=[
            Message(role="user", content=text, created_at=at),
            Message(role="assistant", content="Noted", created_at=at),
        ],
    )


def _stored(store: ConversationStore, session_id: str = _SESSION) -> ConversationSession:
    session = store.load_session(session_id)
    assert session is not None
    return session


def _tag_reads(client: AsyncMock) -> list[tuple[str, ...]]:
    return [
        entry.args for entry in client.room_get_state_event.await_args_list if entry.args[1] == THREAD_TAGS_EVENT_TYPE
    ]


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
    ("provider", "extra", "cold_ttl"),
    [
        ("anthropic", {"extended_cache_time": False}, 360),
        ("anthropic", {"extended_cache_time": True}, 3900),
        ("ollama", {"keep_alive": "24h"}, 86700),
        ("synthetic", {}, 3600),
    ],
)
def test_quiet_period_follows_the_route_and_honors_the_override(
    provider: str,
    extra: dict[str, object],
    cold_ttl: int,
) -> None:
    """An override can admit a conversation before its route would go cold on its own."""
    config = _config()
    config.models["test"] = ModelConfig(provider=provider, id="test-model", extra_kwargs=extra)
    policy = resolve_idle_prompt_cache_policy(config, "test")
    if policy is not None:
        assert policy.cold_ttl_seconds == cold_ttl
    else:
        assert provider == "synthetic"
    run = _run("fresh", at=_T0 + 5)
    for updated_at in (_T0, _T0 + 10):
        last_touch = max(updated_at, _T0 + 5)
        deadline, cache = assess_conversation_quietness(
            updated_at,
            [run],
            policy=policy,
            idle_seconds_override=None,
            now=last_touch + cold_ttl - 0.01,
        )
        assert deadline == last_touch + cold_ttl
        assert not cache.is_cold
        deadline, cache = assess_conversation_quietness(
            updated_at,
            [run],
            policy=policy,
            idle_seconds_override=None,
            now=deadline,
        )
        assert cache.is_cold == (policy is not None)
        deadline, cache = assess_conversation_quietness(
            updated_at,
            [run],
            policy=policy,
            idle_seconds_override=10,
            now=last_touch + 10,
        )
        assert deadline == last_touch + 10
        assert not cache.is_cold


@pytest.mark.asyncio
@pytest.mark.parametrize("reload", [False, True])
async def test_idle_deadline_prevents_reloading_an_unchanged_warm_session(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    reload: bool,
) -> None:
    """A quiet-time deadline delays reads until it expires or the policy is reloaded."""
    case = idle_compaction_env
    assert case.config.defaults.compaction is not None
    assert case.config.defaults.compaction.idle is not None
    case.config.defaults.compaction.idle.idle_seconds = None
    case.config.models["default"] = ModelConfig(
        provider="ollama",
        id="test-model",
        context_window=12_000,
        extra_kwargs={"keep_alive": "24h"},
    )
    last_touch = _T0 + 40
    store = case.seed(_run("warm", at=last_touch))
    case.now = _T0 + 3601
    deadline = last_touch + 86700
    load = Mock(wraps=idle_compaction_runtime.load_scope_session)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", load)

    await case.sweep()
    assert (entry := case.cursor()) is not None
    assert entry["retry_at"] == deadline
    assert entry["updated_at"] == 0
    assert entry["failures"] == 0
    for now in (case.now + 300, case.now + 600, deadline - 1):
        case.now = now
        await case.sweep()
    assert load.call_count == 1
    assert not case.summary.requests
    case.bot.client.room_get_state_event.assert_awaited_once_with(_ROOM, *_ALLOWED_MODELS_STATE)

    if reload:
        case.config.defaults.compaction.idle.idle_seconds = 60
        service = IdleCompactionService(case.paths, lambda: case.config, case.worker.bot_provider, None)
        service._worker.clock = lambda: case.now
        case.worker = service._worker
        try:
            await service.sync(case.config)
        finally:
            await service.stop()
    else:
        case.now = deadline
    await case.sweep()
    assert load.call_count == 2
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_new_turn_after_thread_model_switch_replaces_the_saved_idle_deadline(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed turn under a short-cache /model override must not inherit the long route's deadline."""
    case = idle_compaction_env
    assert case.config.defaults.compaction is not None
    assert case.config.defaults.compaction.idle is not None
    case.config.defaults.compaction.idle.idle_seconds = None
    case.config.models["default"] = ModelConfig(
        provider="ollama",
        id="test-model",
        context_window=12_000,
        extra_kwargs={"keep_alive": "24h"},
    )
    short = ModelConfig(
        provider="anthropic",
        id="claude-test",
        context_window=12_000,
        extra_kwargs={"extended_cache_time": False},
    )
    case.config.models["short"] = short
    install_model_providers(monkeypatch, {"short": ScriptedModel([], identity=model_identity(short))})
    store = case.seed(_run("long-cache"))
    case.now = _T0 + 3601
    await case.sweep()
    assert (cursor := case.cursor()) is not None
    assert cursor["retry_at"] == _T0 + 1 + 86700

    # Use the same durable thread override the /model command writes, without syncing config.
    set_thread_model_override(
        case.paths,
        thread_id=_THREAD,
        model_name="short",
        entity_names=("agent",),
        config=case.config,
        consume_opening=True,
    )
    finished_at = case.now + 1
    completed = _run("short-cache", "Thanks", at=finished_at)
    identity = model_identity(short)
    completed.model, completed.model_provider = identity.id, identity.provider
    store.save_run(_stored(store), completed, record_usage=False)
    case.touch(store, _SESSION, finished_at)

    case.now = finished_at + 359
    await case.sweep()
    assert not case.summary.requests
    case.now += 1
    await case.sweep()
    assert len(case.summary.requests) == 1
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_sweep_retires_expired_cursors_with_one_write_without_losing_a_quiet_wait(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retire terminal history without paying again or dropping a newer long-cache conversation."""
    case = idle_compaction_env
    refused = f"{_ROOM}:$refused"
    small = f"{_ROOM}:$small"
    store = case.seed(_run("refused", session=refused))
    case.seed(_run("small", "Thanks", session=small))
    case.summary.turns.extend(summary_model(ModelSafeguardRefusal(provider="fake", usage=MessageMetrics())).turns)
    persist = Mock(wraps=idle_compaction_runtime.write_json_file_durable)
    monkeypatch.setattr(idle_compaction_runtime, "write_json_file_durable", persist)
    await case.sweep()
    assert case.cursor(refused) is not None
    assert case.cursor(small) is not None
    assert len(case.summary.requests) == 1
    persist.assert_called_once()

    assert case.config.defaults.compaction is not None
    assert case.config.defaults.compaction.idle is not None
    case.config.defaults.compaction.idle.idle_seconds = None
    case.config.models["default"] = ModelConfig(
        provider="ollama",
        id="test-model",
        context_window=12_000,
        extra_kwargs={"keep_alive": "24h"},
    )
    last_touch = case.now + 1
    case.seed(_run("waiting", at=last_touch), updated=last_touch)
    case.now = last_touch + 3600
    persist.reset_mock()
    await case.sweep()
    persist.assert_called_once()
    assert case.cursor(refused) is None
    assert case.cursor(small) is None
    waiting = case.cursor()
    assert waiting is not None
    assert waiting["retry_at"] == last_touch + 86700

    case.now = int(waiting["retry_at"])
    await case.sweep()
    assert len(case.summary.requests) == 2
    assert _stored(store, refused).summary is None
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_spend_guards_skip_small_low_gain_prunable_and_precompacted_history(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inexpensive or already small replay never spends on summary generation."""
    case = idle_compaction_env
    model_config = ModelConfig(provider="openai", id="gpt-4o", api="responses", context_window=12_000)
    case.config.models["default"] = model_config
    identity = model_identity(model_config)
    # This route supports native compaction, but the configured summary model disables native compaction on this scope.
    model = ScriptedModel(
        [],
        identity=identity,
        capabilities=Capabilities(prompt_cache=ELASTIC_PROMPT_CACHE),
        native_history_route=responses_adapter(case.paths.storage_root, model_id=identity.id),
    )
    install_model_providers(monkeypatch, {"default": model})
    case.now += 3600
    tiny = _run("tiny", "small", session=f"{_ROOM}:$tiny")
    small_delta = _run("static", "small", session=f"{_ROOM}:$static")
    native = _run("native", session=f"{_ROOM}:$native")
    for run, prompt_tokens in ((small_delta, 5000), (native, 1000)):
        run.model, run.model_provider = identity.id, identity.provider
        run.messages[-1].metrics = usage(input_tokens=prompt_tokens, output_tokens=10)
    prunable = _run("tool", "Look it up", session=f"{_ROOM}:$prune")
    prunable.messages[1:1] = [
        Message(role="assistant", tool_calls=[tool_call("lookup", "tool-1")], created_at=_T0 + 1),
        Message(role="tool", content=_LARGE, tool_call_id="tool-1", tool_name="lookup", created_at=_T0 + 1),
    ]
    case.seed(tiny)
    case.seed(small_delta)
    case.seed(native)
    store = case.seed(prunable, _run("next", "Small follow-up", session=f"{_ROOM}:$prune"))
    await case.sweep()
    for run in (tiny, small_delta, native, prunable):
        assert run.session_id is not None
        assert (entry := case.cursor(run.session_id)) is not None
        assert entry["updated_at"] == _T0 + 1
    assert not case.summary.requests
    assert not read_scope_state(_stored(store, f"{_ROOM}:$prune")).pruned_tool_outputs

    def must_not_load(*_args: object) -> None:
        pytest.fail("a caught-up session must not be loaded again")

    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", must_not_load)
    await case.sweep()


@pytest.mark.asyncio
async def test_resolved_thread_is_caught_up_until_a_new_turn(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip resolved history without building a provider, then compact after reopening with a new turn."""
    case = idle_compaction_env
    builds = Mock(wraps=provider_registry.build_model_provider)
    monkeypatch.setattr(provider_registry, "build_model_provider", builds)
    read_tag = case.bot.client.room_get_state_event
    missing = read_tag.return_value
    state_key = json.dumps([_THREAD, RESOLVED_THREAD_TAG], separators=(",", ":"))
    resolved = nio.RoomGetStateEventResponse(
        {"set_by": _REQUESTER, "set_at": "2025-10-09T08:53:20Z"},
        THREAD_TAGS_EVENT_TYPE,
        state_key,
        _ROOM,
    )
    read_tag.side_effect = lambda _, event_type, _key: resolved if event_type == THREAD_TAGS_EVENT_TYPE else missing
    store = case.seed(_run("original"))

    await case.sweep()
    assert (entry := case.cursor()) is not None
    assert entry["updated_at"] == _T0 + 1
    assert _stored(store).summary is None
    await case.sweep()
    assert _tag_reads(case.bot.client) == [(_ROOM, THREAD_TAGS_EVENT_TYPE, state_key)]
    builds.assert_not_called()

    read_tag.side_effect = None
    store.save_run(_stored(store), _run("reopened", at=case.now), record_usage=False)
    case.touch(store, _SESSION, case.now)
    case.now += 10
    await case.sweep()
    assert len(_tag_reads(case.bot.client)) == 2
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_resolved_tag_read_failure_backs_off_before_compaction(idle_compaction_env: _Environment) -> None:
    """A failed Matrix read is not evidence that the thread is either open or caught up."""
    case = idle_compaction_env
    read_tag = case.bot.client.room_get_state_event
    missing = read_tag.return_value
    tag_responses = iter([nio.RoomGetStateEventError("Unavailable", status_code="M_UNKNOWN"), missing])
    read_tag.side_effect = lambda _, event_type, _key: (
        next(tag_responses) if event_type == THREAD_TAGS_EVENT_TYPE else missing
    )
    store = case.seed(_run("transient"))

    await case.sweep()
    entry = case.cursor()
    assert entry is not None
    assert entry["updated_at"] == 0
    assert entry["failures"] == 1
    assert entry["retry_at"] == case.now + 10
    assert not case.summary.requests
    case.now = int(entry["retry_at"]) - 1
    await case.sweep()
    assert len(_tag_reads(case.bot.client)) == 1

    case.now += 1
    await case.sweep()
    assert len(_tag_reads(case.bot.client)) == 2
    assert _stored(store).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [_ROOM, _SESSION], ids=["room", "small-thread"])
async def test_tag_read_is_only_for_large_threads(idle_compaction_env: _Environment, session_id: str) -> None:
    """Both candidates check the room lock, but neither needs a thread tag read."""
    case = idle_compaction_env
    room_level = session_id == _ROOM
    run = _run("turn", _LARGE if room_level else "small", session=session_id)
    if not room_level:
        identity = model_identity(case.config.models["default"])
        run.model, run.model_provider = identity.id, identity.provider
        run.messages[-1].metrics = usage(input_tokens=30, output_tokens=10)
    store = case.seed(run)
    await case.sweep()
    case.bot.client.room_get_state_event.assert_awaited_once_with(_ROOM, *_ALLOWED_MODELS_STATE)
    assert (_stored(store, session_id).summary is not None) == room_level


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [False, True], ids=["redirect", "safeguard-refusal"])
async def test_idle_compaction_only_uses_each_candidates_allowed_model(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    refused: bool,
) -> None:
    """Redirect the primary, drop a forbidden fallback, and scope each request to its own Matrix room."""
    case = idle_compaction_env
    assert case.config.defaults.compaction is not None
    case.config.defaults.compaction.fallback_model = "fallback"
    for alias in ("local", "other-local", "fallback"):
        case.config.models[alias] = ModelConfig(provider="synthetic", id=f"{alias}-model", context_window=32_000)
    case.bot.client.rooms[_OTHER_ROOM] = object()
    read_state = case.bot.client.room_get_state_event
    missing = read_state.return_value

    def state(room_id: str, event_type: str, key: str) -> object:
        if (event_type, key) != _ALLOWED_MODELS_STATE:
            return missing
        model = "local" if room_id == _ROOM else "other-local"
        return nio.RoomGetStateEventResponse({"value": [model]}, event_type, key, room_id)

    async def verify_room() -> None:
        assert active_lock_policy() == RoomModelPolicy(_ROOM, ("local",))
        if refused:
            raise ModelSafeguardRefusal(provider="fake", usage=MessageMetrics())

    async def verify_other_room() -> None:
        assert active_lock_policy() == RoomModelPolicy(_OTHER_ROOM, ("other-local",))

    read_state.side_effect = state
    allowed = summary_model([Await(verify_room), *summary_steps("Allowed local summary")], model_id="local-model")
    other_steps = [Await(verify_other_room), *summary_steps("Other room summary")]
    other = summary_model(other_steps, model_id="other-local-model")
    forbidden = summary_model()
    install_model_providers(monkeypatch, {"local": allowed, "other-local": other, "fallback": forbidden})
    builds = Mock(wraps=provider_registry.build_model_provider)
    monkeypatch.setattr(provider_registry, "build_model_provider", builds)
    store = case.seed(_run("locked", session=_ROOM))
    case.seed(_run("other-locked", session=_OTHER_ROOM, room_id=_OTHER_ROOM), updated=_T0 + 2)

    with strict_outbound_ai_scope(True):
        await case.sweep()

    read_state.assert_any_await(_ROOM, *_ALLOWED_MODELS_STATE)
    read_state.assert_any_await(_OTHER_ROOM, *_ALLOWED_MODELS_STATE)
    assert {call.args[2] for call in builds.call_args_list} == {"local", "other-local"}
    assert len(allowed.requests) == 1
    assert len(other.requests) == 1
    assert not case.summary.requests
    assert not forbidden.requests
    assert (_stored(store, _ROOM).summary is None) == refused
    assert _stored(store, _OTHER_ROOM).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["malformed", "read-failed", "budget-fallback", "no-client"])
async def test_idle_compaction_skips_rooms_without_a_usable_lock(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    """Policy violations back off without using quota; a missing client still defers without a cursor."""
    case = idle_compaction_env
    compaction_config = case.config.defaults.compaction
    assert compaction_config is not None
    idle = compaction_config.idle
    assert idle is not None
    idle.max_sessions_per_cycle = 1
    store = case.seed(_run("denied"))
    second = f"{_ROOM}:$second"
    case.seed(_run("also-denied", session=second), updated=_T0 + 2)
    read_state = case.bot.client.room_get_state_event
    if state == "malformed":
        read_state.return_value = nio.RoomGetStateEventResponse({"value": "summary"}, *_ALLOWED_MODELS_STATE, _ROOM)
    elif state == "read-failed":
        read_state.return_value = nio.RoomGetStateEventError("Unavailable", status_code="M_UNKNOWN")
    elif state == "budget-fallback":
        case.config.models["summary"].pricing = ModelPricing(input=1, output=2)
        case.config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model="default")
        read_state.return_value = nio.RoomGetStateEventResponse({"value": ["summary"]}, *_ALLOWED_MODELS_STATE, _ROOM)
    else:
        monkeypatch.setattr(case.bot, "client", None)
    builds = Mock(wraps=provider_registry.build_model_provider)
    monkeypatch.setattr(provider_registry, "build_model_provider", builds)
    loads = Mock(wraps=idle_compaction_runtime.load_scope_session)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", loads)
    failed_at = case.now
    retry_at = failed_at + idle.retry_cooldown_seconds

    with strict_outbound_ai_scope(True):
        await case.sweep()
        case.now = retry_at - 1
        await case.sweep()

    if state == "no-client":
        read_state.assert_not_awaited()
        loads.assert_not_called()
        assert case.cursor() is None
        assert case.cursor(second) is None
    else:
        read_state.assert_any_await(_ROOM, *_ALLOWED_MODELS_STATE)
        assert [call.args[1] for call in loads.call_args_list] == [_SESSION, second]
        for session_id in (_SESSION, second):
            assert case.cursor(session_id) == {
                "updated_at": 0,
                "failures": 1,
                "failing_since": failed_at,
                "retry_at": retry_at,
            }
    builds.assert_not_called()
    assert not case.summary.requests
    assert _stored(store).summary is None


@pytest.mark.asyncio
async def test_a_long_latest_answer_counts_above_its_small_input(idle_compaction_env: _Environment) -> None:
    """Stored usage describes input tokens only, so the last answer must count toward the idle threshold."""
    case = idle_compaction_env
    run = _run("long-answer", "Explain the project")
    identity = model_identity(case.config.models["default"])
    run.model, run.model_provider = identity.id, identity.provider
    run.messages[-1].content = _LARGE
    run.messages[-1].metrics = usage(input_tokens=900, output_tokens=2500)
    store = case.seed(run)
    await case.sweep()
    assert _stored(store).summary is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(("budget", "expected_requests"), [("wrapper", 0), ("oversize", 1), ("output_cap", 1)])
async def test_idle_summary_budget_rejections_wait_for_new_history(
    idle_compaction_env: _Environment,
    budget: str,
    expected_requests: int,
) -> None:
    """A wrapper that cannot fit or an unfit response ends work until the history changes."""
    case = idle_compaction_env
    assert case.config.defaults.compaction is not None
    if budget == "wrapper":
        case.config.defaults.compaction.replay_window_tokens = 20
    response = summary_turn("Partial text", stop_reason="output_limit") if budget == "output_cap" else _LARGE * 5
    case.summary.turns.append(summary_steps(response))
    store = case.seed(_run("unfit"))

    await case.sweep()
    assert len(case.summary.requests) == expected_requests
    assert _stored(store).summary is None
    assert (entry := case.cursor()) is not None
    assert entry["updated_at"] == _T0 + 1
    assert entry["failures"] == 0

    case.now += 60
    await case.sweep()
    assert len(case.summary.requests) == expected_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("output_cap", [False, True])
async def test_unfit_idle_warm_fork_does_not_pay_for_xml_fallback(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    output_cap: bool,
) -> None:
    """A warm-fork response that hits a budget limit is terminal for the unchanged snapshot."""
    case = idle_compaction_env
    assert case.config.defaults.compaction is not None
    case.config.defaults.compaction.model = None
    config = ModelConfig(provider="openai", id="scripted-model", context_window=12_000)
    case.config.models["default"] = config
    response = summary_turn(None, stop_reason="output_limit") if output_cap else _LARGE * 5
    model = ScriptedModel(
        [summary_steps(response), summary_steps("This XML fallback must not be requested")],
        identity=model_identity(config),
        capabilities=Capabilities(prompt_cache=ELASTIC_PROMPT_CACHE),
    )
    install_model_providers(monkeypatch, {"default": model})

    updated_at = int(time.time())
    case.now = updated_at + 30  # Past the idle override but still in the original prompt's warm window.
    run = _run("warm", at=updated_at)
    run.model, run.model_provider = model.identity.id, model.identity.provider
    run.messages[-1].metrics = usage(input_tokens=2500, output_tokens=10)
    frame = ModelRequest(messages=run.messages[:1])
    stamp_request_identity(run.messages[-1], model, frame)
    store = case.seed(run, updated=updated_at)
    remember_fork_frame(warm_frame_key(store.path, HistoryScope("agent", "agent"), _SESSION), frame)

    await case.sweep()
    (request,) = model.requests
    assert [message.role for message in request.messages] == ["user", "assistant", "user"]
    assert _stored(store).summary is None
    assert (entry := case.cursor()) is not None
    assert entry["updated_at"] == updated_at
    assert entry["failures"] == 0

    case.now += 60
    await case.sweep()
    assert model.requests == [request]


@pytest.mark.asyncio
@pytest.mark.parametrize("replay_mode", ["disabled", "limited"])
async def test_scheduled_run_without_full_history_does_not_hide_a_large_thread(
    idle_compaction_env: _Environment,
    replay_mode: str,
) -> None:
    """A small scheduled request did not size the history the returning user will replay."""
    case = idle_compaction_env
    scheduled = _run("scheduled", "Check the schedule")
    identity = model_identity(case.config.models["default"])
    scheduled.model, scheduled.model_provider = identity.id, identity.provider
    scheduled.messages[-1].metrics = usage(input_tokens=200, output_tokens=10)
    assert scheduled.metadata is not None
    scheduled.metadata[AI_RUN_METADATA_KEY] = {
        "compaction": {"replay_plan": {"mode": replay_mode, "estimated_tokens": 0}},
    }
    store = case.seed(_run("long-thread"), scheduled)
    await case.sweep()
    assert len(case.summary.requests) == 1
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_bounded_replay_never_sends_excluded_history_for_idle_compaction(
    idle_compaction_env: _Environment,
) -> None:
    """Even a qualifying recent run must not cause a summary of runs the next reply cannot replay."""
    case = idle_compaction_env
    case.config.agents["agent"].num_history_runs = 1
    store = case.seed(*(_run(f"excluded-{i}", "Excluded content") for i in range(5)), _run("qualifying"))
    await case.sweep()
    assert not case.summary.requests
    assert _stored(store).summary is None
    assert case.cursor() is None


@pytest.mark.asyncio
async def test_latest_native_checkpoint_sizes_what_replays_not_the_request_it_replaced(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint's own high usage must not make the worker summarize a now-small native replay."""
    case = idle_compaction_env
    assert case.config.defaults.compaction is not None
    case.config.defaults.compaction.model = None
    adapter = responses_adapter(case.paths.storage_root)
    model_id = adapter.identity.id
    case.config.models["default"] = ModelConfig(provider="openai", id=model_id, api="responses", context_window=12_000)
    install_model_providers(monkeypatch, {"default": adapter})
    run = _run("checkpoint", _LARGE * 2)
    run.model, run.model_provider = model_id, adapter.identity.provider
    answer = run.messages[-1]
    answer.metrics = usage(input_tokens=9000, output_tokens=10)
    native = adapter.native_compaction_settings(threshold=9600, history_generation="", allow_authored=True)
    assert native is not None
    record_native_checkpoint(
        answer,
        [{"type": "compaction", "id": "cmp", "encrypted_content": "small-checkpoint"}],
        native,
    )
    store = case.seed(run)
    await case.sweep()
    assert (entry := case.cursor()) is not None
    assert entry["updated_at"] == _T0 + 1
    assert _stored(store).summary is None


@pytest.mark.asyncio
async def test_uncached_route_does_not_credit_pruning_that_would_not_run(idle_compaction_env: _Environment) -> None:
    """The uncached fallback timer makes a session quiet, but does not enable cold cache pruning."""
    case = idle_compaction_env
    first = _run("tool", "Look it up")
    first.messages[1:1] = [
        Message(role="assistant", tool_calls=[tool_call("lookup", "tool-1")], created_at=_T0 + 1),
        Message(role="tool", content=_LARGE, tool_call_id="tool-1", tool_name="lookup", created_at=_T0 + 1),
    ]
    store = case.seed(first, _run("next", "Small follow-up"))
    await case.sweep()
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_watermark_skips_dormant_preexisting_sessions(idle_compaction_env: _Environment) -> None:
    """Enabling idle compaction does not summarize the historical backlog."""
    case = idle_compaction_env
    old_id = f"{_ROOM}:$dormant"
    store = case.seed(_run("dormant", session=old_id, at=_T0 - 50), updated=_T0 - 50)
    case.seed(_run("fresh"))
    await case.sweep()
    assert _stored(store, old_id).summary is None
    assert _stored(store).summary is not None
    assert len(case.summary.requests) == 1


@pytest.mark.asyncio
async def test_finished_voice_session_is_not_a_matrix_thread(idle_compaction_env: _Environment) -> None:
    """A voice session remembers its Matrix room but never replays as a Matrix thread."""
    case = idle_compaction_env
    session = f"{_ROOM}:call:560a7c76-6591-4587-8e39-90fcdbfc1e3d"
    store = case.seed(_run("voice", session=session))
    await case.sweep()
    cursor = case.cursor(session)
    assert cursor is not None
    assert cursor["updated_at"] == _T0 + 1
    assert _stored(store, session).summary is None
    assert not case.summary.requests


@pytest.mark.asyncio
async def test_left_room_is_caught_up_and_not_loaded_again(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once membership is known, history in a room the bot left does not stall retirement."""
    case = idle_compaction_env
    case.bot.client.rooms.clear()
    case.seed(_run("left"))
    load = Mock(wraps=idle_compaction_runtime.load_scope_session)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", load)
    await case.sweep()
    cursor = case.cursor()
    assert cursor is not None
    assert cursor["updated_at"] == _T0 + 1
    case.now += 60
    await case.sweep()
    await case.sweep()
    assert case.cursor() is None
    load.assert_called_once()
    assert not case.summary.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("blocker", ["approval", "force"])
async def test_abandoned_blocker_does_not_pin_the_watermark(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
    blocker: str,
) -> None:
    """Expire abandoned work, not ordinary old history that is still eligible to summarize."""
    case = idle_compaction_env
    run = _run("abandoned")
    if blocker == "approval":
        run.status = RunStatus.paused
    store = case.seed(run)
    if blocker == "force":
        set_force_compaction(store, session=_stored(store), forced=True)
        case.touch(store, _SESSION, _T0 + 1)
    await case.sweep()
    assert case.cursor() is None
    assert not case.summary.requests

    eligible = f"{_ROOM}:$ordinary"
    case.seed(_run("ordinary", session=eligible), updated=_T0 + 2)
    load = Mock(wraps=idle_compaction_runtime.load_scope_session)
    monkeypatch.setattr(idle_compaction_runtime, "load_scope_session", load)
    case.now += 60
    await case.sweep()
    await case.sweep()
    assert len(case.summary.requests) == 1
    assert _stored(store, eligible).summary is not None
    assert case.cursor() is None
    assert case.cursor(eligible) is None
    assert _stored(store).summary is None
    assert load.call_count == (2 if blocker == "approval" else 1)


@pytest.mark.asyncio
async def test_busy_guards_defer_without_advancing_the_cursor(idle_compaction_env: _Environment) -> None:
    """Foreground work and deferred work hold the scope until they settle."""
    case = idle_compaction_env
    bot = case.bot
    store = case.seed(_run("first"))
    target = MessageTarget.resolve(_ROOM, _THREAD, None)
    conversation = bot.lifecycle._conversation_for(target)

    async def assert_deferred() -> None:
        await case.sweep()
        assert case.cursor() is None
        assert not case.summary.requests

    conversation.begin_response_turn()
    await assert_deferred()
    conversation.finish_response_turn()
    bot.lifecycle._approval_holds["approval"] = target.lifecycle_key
    await assert_deferred()
    bot.lifecycle._approval_holds.pop("approval")
    slot = bot.gate.enter_lane(ReceiptLaneKey(_ROOM, _REQUESTER))
    await assert_deferred()
    bot.gate.release_lane_slot(slot)
    await _pending(bot.principal)
    assert await bot.principal.has_pending_for_conversation(room_id=_ROOM, thread_id=None)
    assert not await bot.principal.has_pending_for_conversation(room_id=_ROOM, thread_id="$another-thread")
    await assert_deferred()
    await bot.principal.settle("$pending")
    set_force_compaction(store, session=_stored(store), forced=True)
    await assert_deferred()
    set_force_compaction(store, session=_stored(store), forced=False)
    paused = _run("pause", "Requires approval")
    paused.status = RunStatus.paused
    store.save_run(_stored(store), paused, record_usage=False)
    case.touch(store, _SESSION, _T0 + 1)
    await assert_deferred()
    paused.status = RunStatus.completed
    store.save_run(_stored(store), paused, record_usage=False)
    case.touch(store, _SESSION, _T0 + 1)
    identity = bot.build_turn_context(
        target,
        user_id=_REQUESTER,
        active_model_name="default",
        turn_id="foreground",
    ).execution_identity
    job = BackgroundJob("job", identity, "lookup", depth=0)
    runtime = SimpleNamespace(live_jobs=lambda: (job,), follow_up_candidate_revisions=dict)
    with background_runtime_scope(case.paths, cast("ToolJobRuntime", runtime)):
        await assert_deferred()
        runtime.live_jobs = tuple
        runtime.follow_up_candidate_revisions = lambda: {("agent", _ROOM, _THREAD, _REQUESTER, False): 1}
        await assert_deferred()
    await case.sweep()
    assert len(case.summary.requests) == 1
    assert _stored(store).summary is not None


@pytest.mark.asyncio
async def test_recovery_obligation_defers_even_after_first_sync(idle_compaction_env: _Environment) -> None:
    """A sync gap may hide redactions, so the sweeper waits for repair."""
    case = idle_compaction_env
    case.seed(_run("recovering"))
    await record_room_history_recovery(case.bot.principal, _ROOM)
    await case.sweep()
    assert case.cursor() is None
    assert not case.summary.requests


@pytest.mark.asyncio
async def test_summary_scrubs_redactions_emits_hooks_and_records_usage_without_a_matrix_notice(
    idle_compaction_env: _Environment,
) -> None:
    """Store a redaction-safe summary and attribute its spend without sending a Matrix event."""
    case = idle_compaction_env
    seen: list[CompactionHookContext] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(ctx: CompactionHookContext) -> None:
        seen.append(ctx)

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        seen.append(ctx)

    case.bot.hooks = HookRegistry.from_plugins([_plugin("idle-hooks", [before, after])])
    case.summary.turns.append(
        summary_steps(summary_turn("A concise summary.", usage=usage(input_tokens=120, output_tokens=10))),
    )
    store = case.seed(_run("keep"), _run("redacted", "REDACTED_PLACEHOLDER"))
    case.bot.redactions = {"$event-redacted": None}
    await case.sweep()
    stored = _stored(store)
    assert stored.summary is not None
    assert stored.summary.text == "A concise summary."
    assert not scope_visible_runs(stored)
    assert [(ctx.event_name, ctx.kind) for ctx in seen] == [
        (EVENT_COMPACTION_BEFORE, "idle"),
        (EVENT_COMPACTION_AFTER, "idle"),
    ]
    assert all(ctx.requester_id == _REQUESTER for ctx in seen)
    assert "REDACTED_PLACEHOLDER" not in str(case.summary.requests[0].messages)
    assert [call[0] for call in case.bot.client.mock_calls] == ["room_get_state_event", "room_get_state_event"]
    report = collect_admin_usage(config=case.config, runtime_paths=case.paths, include_requests=True)
    assert report.request_breakdown is not None
    assert [(request.kind, request.user_id, request.totals.total_tokens) for request in report.request_breakdown] == [
        ("compaction_summary", _REQUESTER, 130),
    ]
    await case.sweep()
    store.save_run(stored, _run("small", "Thanks", at=case.now), record_usage=False)
    case.touch(store, _SESSION, case.now)
    case.now += 20
    await case.sweep()
    assert len(case.summary.requests) == 1
    store.save_run(_stored(store), _run("growing", at=case.now), record_usage=False)
    case.touch(store, _SESSION, case.now)
    case.now += 20
    await case.sweep()
    assert len(case.summary.requests) == 2


@pytest.mark.asyncio
async def test_scope_budgets_rotate_shared_private_and_team_stores_without_creating_dbs(
    idle_compaction_env: _Environment,
) -> None:
    """Every configured kind of scope gets a turn under the global budget."""
    case = idle_compaction_env
    case.config = bind_runtime_paths(_config(max_sessions_per_cycle=1, max_sessions_per_scope_per_cycle=1), case.paths)
    case.config.agents["private"] = AgentConfig(
        display_name="Private",
        role="Test",
        private=AgentPrivateConfig(per="user", root="state"),
    )
    case.config.agents["unused"] = AgentConfig(display_name="Unused", role="Test")
    case.config.teams["team"] = TeamConfig(display_name="Team", role="Test", agents=["agent"])
    case.worker._passes = 0
    identity = build_requester_execution_identity(
        agent_name="private",
        runtime_paths=case.paths,
        requester_id=_REQUESTER,
    )
    agent = case.seed(_run("agent"))
    agent_other = f"{_ROOM}:$second"
    case.seed(_run("another", session=agent_other), updated=_T0 + 2)
    private_run = _run("private")
    private_run.agent_id = "private"
    private = case.seed(private_run, entity="private", identity=identity)
    leader = _run("leader")
    team = case.seed(
        TeamRunRecord(
            team_id="team",
            run_id="team",
            session_id=_SESSION,
            status=RunStatus.completed,
            messages=leader.messages,
            metadata=leader.metadata,
            created_at=leader.created_at,
        ),
        entity="team",
    )
    for index, expected in enumerate([agent, private, team], 1):
        await case.sweep()
        assert len(case.summary.requests) == index
        assert _stored(expected).summary is not None
    assert _stored(agent, agent_other).summary is None
    assert not scope_session_database_path(
        scope=HistoryScope("agent", "unused"),
        config=case.config,
        runtime_paths=case.paths,
        execution_identity=None,
    ).exists()


@pytest.mark.asyncio
async def test_a_symlinked_agent_root_does_not_stop_other_scopes(idle_compaction_env: _Environment) -> None:
    """An agent directory resolving outside the state root cannot take down the rest of the sweep."""
    case = idle_compaction_env
    store = case.seed(_run("eligible"))
    case.config.agents["linked"] = AgentConfig(display_name="Linked", role="Test")
    outside = case.paths.storage_root.parent / "linked-state"
    outside.mkdir()
    (case.paths.storage_root / "agents" / "linked").symlink_to(outside, target_is_directory=True)

    await case.sweep()
    assert _stored(store).summary is not None
    assert not list(outside.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(("disabled_agent", "budget"), [("agent", 1), ("agent", 5), ("other", 5)])
async def test_scope_opt_out_during_sweep_stops_new_spend_and_commit(
    idle_compaction_env: _Environment,
    disabled_agent: str,
    budget: int,
) -> None:
    """A live opt-out blocks commit or new spend, without making a paid attempt free."""
    case = idle_compaction_env
    assert case.config.defaults.compaction is not None
    assert case.config.defaults.compaction.idle is not None
    case.config.defaults.compaction.idle.max_sessions_per_cycle = budget
    first = case.seed(_run("first"))
    other_id = f"{_ROOM}:$other"
    case.config.agents["other"] = AgentConfig(display_name="Other", role="Test")
    other_run = _run("other", session=other_id)
    other_run.agent_id = "other"
    other = case.seed(other_run, entity="other")
    case.worker._passes = 0
    started, release = asyncio.Event(), asyncio.Event()

    async def hold_summary() -> None:
        started.set()
        await release.wait()

    case.summary.turns.append([Await(hold_summary), *summary_steps("First summary")])
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        group.create_task(case.sweep())
        await started.wait()
        agents = dict(case.config.agents)
        agents[disabled_agent] = agents[disabled_agent].model_copy(
            update={
                "compaction": CompactionOverrideConfig.model_validate({"idle": {"enabled": False}}),
            },
        )
        case.config = case.config.model_copy(update={"agents": agents})
        release.set()

    attempted_other = disabled_agent == "agent" and budget > 1
    assert len(case.summary.requests) == 1 + int(attempted_other)
    assert (_stored(first).summary is None) == (disabled_agent == "agent")
    assert (_stored(other, other_id).summary is not None) == attempted_other
    assert case.cursor(_SESSION if disabled_agent == "agent" else other_id, entity=disabled_agent) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("activity", ["turn", "ingress"])
async def test_activity_immediately_cancels_an_inflight_summary_without_persisting(
    idle_compaction_env: _Environment,
    activity: str,
) -> None:
    """Ingress and active turns never wait behind an idle model request."""
    case = idle_compaction_env
    store = case.seed(_run("live"))
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def hold_call() -> None:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    case.summary.turns.append([Await(hold_call)])
    async with asyncio.timeout(5):
        async with asyncio.TaskGroup() as group:
            group.create_task(case.sweep())
            await entered.wait()
            if activity == "turn":
                conv = case.bot.lifecycle._conversation_for(MessageTarget.resolve(_ROOM, _THREAD, None))
                assert not conv.lock.locked()
                conv.begin_response_turn()
                await cancelled.wait()
                conv.finish_response_turn()
            else:
                gate = case.bot.gate

                async def discard() -> None:
                    return None

                unrelated = gate.enter_lane(ReceiptLaneKey(_ROOM, _REQUESTER))
                gate.submit_lane_slot(
                    unrelated,
                    key=requester_coalescing_key(_ROOM, "$unrelated", _REQUESTER),
                    source_event_id=None,
                    ready_task=asyncio.create_task(discard()),
                )
                await unrelated.settled.wait()
                assert not cancelled.is_set()
                slot = gate.enter_lane(ReceiptLaneKey(_ROOM, _REQUESTER))
                gate.submit_lane_slot(
                    slot,
                    key=requester_coalescing_key(_ROOM, _THREAD, _REQUESTER),
                    source_event_id=None,
                    ready_task=asyncio.create_task(discard()),
                )
                await cancelled.wait()
                await slot.settled.wait()
    assert _stored(store).summary is None
    assert (entry := case.cursor()) is not None
    assert entry["updated_at"] == 0
    assert entry["retry_at"] == case.now + 10
    await case.sweep()
    assert len(case.summary.requests) == 1


@pytest.mark.asyncio
async def test_activity_during_commit_keeps_written_chunk_without_starting_another(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An admitted write finishes, but the next compaction chunk must not compete with the live turn."""
    case = idle_compaction_env
    case.config.models["summary"].context_window = 9000
    store = case.seed(_run("first-chunk", _LARGE * 2), _run("remaining", _LARGE * 2))
    conversation = case.bot.lifecycle._conversation_for(MessageTarget.resolve(_ROOM, _THREAD, None))
    write = compaction.run_session_storage_operation

    async def write_then_activity[Result](
        open_store: Callable[[], ConversationStore],
        operation: Callable[[ConversationStore], Result],
    ) -> Result:
        result = await write(open_store, operation)
        if result:
            conversation.begin_response_turn()
        return result

    monkeypatch.setattr(compaction, "run_session_storage_operation", write_then_activity)
    await case.sweep()
    assert len(case.summary.requests) == 1
    stored = _stored(store)
    assert stored.summary is not None
    assert [run.run_id for run in scope_visible_runs(stored)] == ["remaining"]


@pytest.mark.asyncio
@pytest.mark.parametrize("race", ["journal", "sqlite"])
async def test_commit_time_busy_and_out_of_band_tail_changes_abort(
    idle_compaction_env: _Environment,
    race: str,
) -> None:
    """Both journal and SQLite guards reject a summary that became stale in flight."""
    case = idle_compaction_env
    store = case.seed(_run("started"))

    async def become_active() -> None:
        if race == "journal":
            await _pending(case.bot.principal)
        else:
            store.save_run(_stored(store), _run("out-of-band"), record_usage=False)

    case.summary.turns.append([Await(become_active), *summary_steps("Should never commit")])
    await case.sweep()
    assert _stored(store).summary is None
    assert (entry := case.cursor()) is not None
    assert entry["updated_at"] == 0
    assert entry["retry_at"] == case.now + 10


@pytest.mark.asyncio
async def test_failure_backoff_and_safeguard_refusal_do_not_stall_other_scopes(
    idle_compaction_env: _Environment,
) -> None:
    """Transient failures back off while a refused session waits for new activity."""
    case = idle_compaction_env
    case.config.agents["other"] = AgentConfig(display_name="Other", role="Test")
    failed = case.seed(_run("transient"))
    refused_id = f"{_ROOM}:$refused"
    case.seed(_run("refused", session=refused_id), updated=_T0 + 2)
    other_run = _run("other")
    other_run.agent_id = "other"
    other_store = case.seed(other_run, entity="other")
    case.worker._passes = 0
    provider_error = ProviderUnavailable("Temporarily unavailable", provider="fake")
    case.summary.turns.extend(
        summary_model(
            provider_error,
            provider_error,
            ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()),
            "Good summary",
        ).turns,
    )
    await case.sweep()
    assert (entry := case.cursor()) is not None
    assert entry["retry_at"] == case.now + 10
    assert (refusal := case.cursor(refused_id)) is not None
    assert refusal["updated_at"] == _T0 + 2
    assert _stored(other_store).summary is not None
    await case.sweep()
    assert len(case.summary.requests) == 4
    case.now += 10
    case.summary.turns.extend(summary_model(provider_error, provider_error).turns)
    await case.sweep()
    assert _stored(failed).summary is None
    assert (entry := case.cursor()) is not None
    assert entry["retry_at"] == case.now + 20
    case.now += 60
    case.summary.turns.extend(summary_model(provider_error, provider_error).turns)
    await case.sweep()
    assert (entry := case.cursor()) is not None
    assert entry["failures"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("multi_chunk", [False, True])
async def test_idle_summary_cannot_outgrow_the_replay_it_replaces(
    idle_compaction_env: _Environment,
    multi_chunk: bool,
) -> None:
    """The next prompt must not grow, including if compaction ends after the first chunk."""
    case = idle_compaction_env
    if multi_chunk:
        case.config.models["default"].context_window = 32_000
        case.config.models["summary"].context_window = 9000
        store = case.seed(_run("first", _LARGE * 2), _run("tail", _LARGE * 2))
        output = _LARGE * 3  # Fits the whole replay's budget, but exceeds the consumed prefix.
    else:
        store = case.seed(_run("only"))
        output = _LARGE * 2  # Fits the model's budget, but exceeds the old replay.
    case.summary.turns.append(summary_steps(output))
    await case.sweep()
    assert len(case.summary.requests) == 1
    assert _stored(store).summary is None
    cursor = case.cursor()
    assert cursor is not None
    assert cursor["updated_at"] == _T0 + 1
    assert cursor["failures"] == 0


@pytest.mark.asyncio
async def test_quiet_deadline_restarts_the_failure_streak_for_a_new_turn(idle_compaction_env: _Environment) -> None:
    """Failures in an earlier snapshot do not count against an untouched new turn."""
    case = idle_compaction_env
    store = case.seed(_run("old"))
    failure = ProviderUnavailable("Retry later", provider="fake")
    case.summary.turns.extend(summary_model(failure, failure).turns)
    await case.sweep()
    cursor = case.cursor()
    assert cursor is not None
    assert cursor["failures"] == 1
    assert case.config.defaults.compaction is not None
    assert case.config.defaults.compaction.idle is not None
    case.config.defaults.compaction.idle.idle_seconds = 60
    finished_at = case.now + 1
    store.save_run(_stored(store), _run("new", at=finished_at), record_usage=False)
    case.touch(store, _SESSION, finished_at)
    case.now = int(cursor["retry_at"])
    await case.sweep()
    cursor = case.cursor()
    assert cursor is not None
    assert cursor["retry_at"] == finished_at + 60
    assert cursor["failures"] == cursor["failing_since"] == 0
    assert len(case.summary.requests) == 2


@pytest.mark.asyncio
async def test_exhausted_input_limit_does_not_retry_the_same_history(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once no smaller request can be built, an unchanged session never pays another input-limit attempt."""
    case = idle_compaction_env
    model = summary_model(
        ContextWindowExceeded("Provider rejected the smallest request", provider="fake"),
        token_counter=TokenCounter(estimate=lambda _: 100),  # Below the existing shrink floor.
    )
    install_model_providers(monkeypatch, {"summary": model})
    store = case.seed(_run("input-limit"))
    await case.sweep()
    entry = case.cursor()
    assert entry is not None
    assert entry["updated_at"] == _T0 + 1
    assert entry["failures"] == 0
    case.now += 60
    await case.sweep()
    assert case.cursor() is None
    assert len(model.requests) == 1
    assert _stored(store).summary is None


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_out", ["global", "agent"])
async def test_disable_retires_the_watermark_but_restart_preserves_it(
    idle_compaction_env: _Environment,
    opt_out: str,
) -> None:
    """Only config opt-out starts a new watch window, even if no sweep runs while disabled."""
    case = idle_compaction_env
    enabled = case.config
    if opt_out == "agent":
        enabled.agents["other"] = AgentConfig(display_name="Other", role="Test")
    before = f"{_ROOM}:$pre-restart"
    store = case.seed(_run("before-restart", session=before))
    service = IdleCompactionService(case.paths, lambda: case.config, case.worker.bot_provider, None)
    service._worker.clock = lambda: case.now
    case.worker = service._worker  # A new worker must resume the existing state file.
    await case.sweep()
    assert _stored(store, before).summary is not None

    case.config = _config(enabled=False) if opt_out == "global" else _config()
    if opt_out == "agent":
        case.config.agents["other"] = enabled.agents["other"]
        case.config.agents["agent"].compaction = CompactionOverrideConfig(
            idle=IdleCompactionOverrideConfig(enabled=False),
        )
    try:
        await service.sync(case.config)
        await service.stop()
        case.now += 7 * 86400
        dormant = f"{_ROOM}:$during-opt-out"
        case.seed(_run("dormant", session=dormant, at=case.now - 1), updated=case.now - 1)
        case.config = enabled
        await service.sync(case.config)
        await service.stop()
        case.now += 1
        case.seed(_run("fresh", at=case.now), updated=case.now)
        case.now += 30
        await case.sweep()
    finally:
        await service.stop()
    assert _stored(store, dormant).summary is None
    assert _stored(store).summary is not None
    assert len(case.summary.requests) == 2


@pytest.mark.asyncio
async def test_a_bounded_history_scope_does_not_keep_the_service_running(idle_compaction_env: _Environment) -> None:
    """Changing to bounded replay retires old progress and stops the sweeper if no other scope is eligible."""
    case = idle_compaction_env
    case.config.agents["agent"].num_history_runs = 1
    service = IdleCompactionService(case.paths, lambda: case.config, case.worker.bot_provider, None)
    try:
        await service.sync(case.config)
        assert not service._loop.running
        state = json.loads(case.worker._state_path().read_text())
        assert state["entities"]["agent"] is None
    finally:
        await service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    [{"started_at": "broken"}, {"entities": []}, {"entities": {"agent": {"scopes": []}}}],
)
async def test_invalid_progress_falls_back_to_a_fresh_watermark(
    idle_compaction_env: _Environment,
    damage: dict[str, object],
) -> None:
    """A malformed state file cannot repeatedly crash startup or revisit the dormant backlog."""
    case = idle_compaction_env
    path = case.worker._state_path()
    state = json.loads(path.read_text())
    path.write_text(json.dumps({**state, **damage}))
    service = IdleCompactionService(case.paths, lambda: case.config, case.worker.bot_provider, None)
    case.worker = service._worker
    case.worker.clock = lambda: case.now
    store = case.seed(_run("pre-recovery"))
    await case.sweep()
    assert json.loads(path.read_text())["started_at"] == case.now
    assert _stored(store).summary is None
    assert not case.summary.requests


@pytest.mark.asyncio
async def test_service_wakes_on_reload_and_stops_on_disable(
    idle_compaction_env: _Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hot reload wakes the sweeper or stops it without waiting for its interval."""
    case = idle_compaction_env
    sweeps: asyncio.Queue[int] = asyncio.Queue()

    async def record_sweep(_worker: _IdleCompactionWorker, config: Config) -> None:
        assert current_room_model_policy() is PolicyScopeState.UNSCOPED
        assert config.defaults.compaction is not None
        assert config.defaults.compaction.idle is not None
        sweeps.put_nowait(config.defaults.compaction.idle.sweep_interval_seconds)

    monkeypatch.setattr(_IdleCompactionWorker, "_run_cycle", record_sweep)
    service = IdleCompactionService(case.paths, lambda: case.config, case.worker.bot_provider, None)
    try:
        with room_model_policy_scope(RoomModelPolicy(_OTHER_ROOM, ("summary",))):
            await service.sync(case.config)
        assert await asyncio.wait_for(sweeps.get(), 2) == 300
        case.config = _config(sweep_interval_seconds=60)
        await service.sync(case.config)
        assert await asyncio.wait_for(sweeps.get(), 2) == 60
        case.config = _config(enabled=False)
        await service.sync(case.config)
        assert not service._loop.running
    finally:
        await service.stop()
