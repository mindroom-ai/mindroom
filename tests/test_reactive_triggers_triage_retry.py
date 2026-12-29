"""Exercise judgment retryability at the real reactive firing ledger."""

from __future__ import annotations

import asyncio
import json
import time
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.agent import AgentConfig
from mindroom.config.judgment import LLMJudgmentConfig, TypeSafeJudgmentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.triggers import TriggersConfig
from mindroom.judgment.execution import SHARED_CAPACITY
from mindroom.llm.errors import AuthenticationFailed, ModelSafeguardRefusal, ProviderUnavailable, RateLimited
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.reactive_triggers import service as drainer
from mindroom.reactive_triggers.dispatch import DispatchResult
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriageSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from tests.agent_activity.helpers import recording
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.providers.golden_support import Wire, streamed_reply
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.errors import ProviderError
    from mindroom.reactive_triggers.models import FiringRecord
    from mindroom.reactive_triggers.store import ReactiveTriggerStore

pytestmark = pytest.mark.asyncio

_ROOM = "!triage:localhost"
type _Pending = tuple[drainer.ReactiveTriggerService, ReactiveTriggerStore, FiringRecord]


@pytest.fixture
def pending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Pending:
    """Queue a firing for a once rule; stub access checks unless the test needs to pause one."""
    config = Config(
        agents={"research": AgentConfig(display_name="Research")},
        models={"default": ModelConfig(provider="openai", id="test-model")},
        judgments={"cheap": LLMJudgmentConfig(provider="llm", model="default", timeout_seconds=20)},
        triggers=TriggersConfig(max_fires_per_hour=1),
    )
    service = drainer.ReactiveTriggerService(
        runtime_paths=test_runtime_paths(tmp_path),
        config_provider=lambda: config,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
    )
    monkeypatch.setattr(drainer, "check_reactive_target_access", AsyncMock(return_value=None))
    monkeypatch.setattr(drainer, "check_reactive_source_access", AsyncMock(return_value=None))
    store = service.store
    assert store is not None
    now = time.time()
    rule = store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="test_triage",
            owner_user_id="@owner:localhost",
            once=True,
            source=RoomMessageSourceSpec(room_id=_ROOM),
            target=TriggerTargetSpec(room_id=_ROOM, agent="research", prompt="Follow up"),
            triage=TriageSpec(instructions="Act only on outages", judgment="cheap"),
            created_at=now,
            updated_at=now,
        ),
    )
    event = TriggerEvent(
        source_type="room_message",
        source_id=_ROOM,
        kind="m.room.message",
        event_id="$notice",
        timestamp=now,
        room_id=_ROOM,
        text="Service is down",
    )
    assert store.enqueue_firing(rule.trigger_id, event.event_id, event)
    (firing,) = store.list_due_firings()
    return service, store, firing


def _saved(store: ReactiveTriggerStore, firing: FiringRecord) -> FiringRecord:
    saved = store._get_firing(firing.id)
    assert saved is not None
    return saved


def _due_retry(store: ReactiveTriggerStore, saved: FiringRecord) -> FiringRecord:
    assert saved.next_retry_at is not None
    assert not store.list_due_firings(now=saved.next_retry_at - 0.001)
    (due,) = store.list_due_firings(now=saved.next_retry_at)
    return due


def _assert_disposition(saved: FiringRecord, failure: str | None, *, retryable: bool) -> None:
    if retryable:
        assert (saved.status, saved.attempt_count, saved.error_message) == ("pending", 1, failure)
        assert saved.next_retry_at is not None
    else:
        assert (saved.status, saved.attempt_count, saved.triage_reason) == ("triaged_no", 0, failure)
        assert saved.next_retry_at is None


async def _timeout() -> None:
    raise TimeoutError


@pytest.mark.parametrize(("decision", "status"), [(True, "delivered"), (False, "triaged_no")])
async def test_triage_recovery_clears_retry_state(
    pending: _Pending,
    monkeypatch: pytest.MonkeyPatch,
    decision: bool,
    status: str,
) -> None:
    """A genuine timeout defers until due; a recovered decision drops the old retry error."""
    service, store, firing = pending
    model = ScriptedModel([[Await(_timeout)], answer(json.dumps({"decision": decision}))])
    install_model_providers(monkeypatch, {"default": model})
    send = AsyncMock(return_value=DispatchResult("delivered", matrix_event_id="$sent"))
    monkeypatch.setattr(drainer, "dispatch_reactive_trigger", send)
    await service._drain_due_firings_once()
    deferred = _saved(store, firing)
    _assert_disposition(deferred, "timeout", retryable=True)
    send.assert_not_awaited()
    await service._process_firing(_due_retry(store, deferred))
    saved = _saved(store, firing)
    assert (saved.status, saved.error_message, saved.next_retry_at) == (status, None, None)


@pytest.mark.parametrize("opt_out", [False, True], ids=["inherited", "reload-opt-out"])
async def test_triage_logging_observes_reload_during_source_access(
    pending: _Pending,
    monkeypatch: pytest.MonkeyPatch,
    *,
    opt_out: bool,
) -> None:
    """The target's live log preference changes neither the judgment's inputs nor its disposition."""
    service, store, firing = pending
    live = service.config_provider()
    live.debug.log_llm_requests = True
    live.models["default"] = ModelConfig(provider="openai", api="chat_completions", id="test-model", api_key="sk-test")
    monkeypatch.setattr(service, "config_provider", lambda: live)
    wire = Wire(
        lambda _: streamed_reply(
            {
                "id": "chatcmpl-test",
                "model": "test-model",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"decision": true}'},
                        "finish_reason": "stop",
                    },
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 4, "total_tokens": 19},
            },
        ),
    )
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    entered, release = asyncio.Event(), asyncio.Event()

    async def check_source(**_kwargs: object) -> None:
        entered.set()
        await release.wait()

    monkeypatch.setattr(drainer, "check_reactive_source_access", check_source)
    send = AsyncMock(return_value=DispatchResult("delivered", matrix_event_id="$sent"))
    monkeypatch.setattr(drainer, "dispatch_reactive_trigger", send)
    with capture_logs() as logs:
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(service._drain_due_firings_once())
            await entered.wait()
            if opt_out:
                live = live.model_copy(deep=True)
                live.agents["research"].log_llm_requests = False
            release.set()
    send.assert_awaited_once()
    assert _saved(store, firing).status == "delivered"
    assert len(wire.requests) == 1
    assert "Service is down" in str(wire.body())
    assert any(entry["event"] == "LLM usage" and entry.get("input_tokens") == 15 for entry in logs)
    records = [
        json.loads(line)
        for path in (service.runtime_paths.storage_root / "logs" / "llm_requests").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert sorted(record.get("record", "request") for record in records) == ([] if opt_out else ["request", "response"])


def _publish_reactive_disabled(service: drainer.ReactiveTriggerService, monkeypatch: pytest.MonkeyPatch) -> None:
    config = service.config_provider()
    triggers = config.triggers.model_copy(update={"reactive_enabled": False})
    disabled = config.model_copy(update={"triggers": triggers})
    monkeypatch.setattr(service, "config_provider", lambda: disabled)


async def test_due_retry_waits_while_disabled(pending: _Pending, monkeypatch: pytest.MonkeyPatch) -> None:
    """A drainer still running before sync must not settle due work while disabled."""
    service, store, firing = pending
    model = ScriptedModel([[Await(_timeout)], answer('{"decision": true}')])
    install_model_providers(monkeypatch, {"default": model})
    send = AsyncMock(return_value=DispatchResult("delivered", matrix_event_id="$sent"))
    monkeypatch.setattr(drainer, "dispatch_reactive_trigger", send)
    await service._drain_due_firings_once()
    deferred = _saved(store, firing)
    _assert_disposition(deferred, "timeout", retryable=True)
    due = _due_retry(store, deferred)
    monkeypatch.setattr(store, "list_due_firings", partial(store.list_due_firings, now=due.next_retry_at))

    with monkeypatch.context() as disabled:
        _publish_reactive_disabled(service, disabled)
        await service._drain_due_firings_once()
    assert _saved(store, firing) == deferred
    send.assert_not_awaited()

    await service._drain_due_firings_once()
    send.assert_awaited_once()
    assert _saved(store, firing).status == "delivered"


@pytest.mark.parametrize("times_out", [False, True], ids=["yes", "last-attempt-timeout"])
async def test_disabling_during_triage_preserves_firing(
    pending: _Pending,
    monkeypatch: pytest.MonkeyPatch,
    *,
    times_out: bool,
) -> None:
    """A disabled runtime must neither consume a yes nor exhaust a retry that finishes mid-reload."""
    service, store, firing = pending
    if times_out:
        now = time.time() - 600
        for _ in range(4):
            assert store.defer_pending_firing(firing.id, "prior_timeout", now=now) == "retrying"
        firing = _saved(store, firing)
        assert firing.attempt_count == 4
    entered, release = asyncio.Event(), asyncio.Event()

    async def blocked() -> None:
        entered.set()
        await release.wait()
        if times_out:
            raise TimeoutError

    yes = answer('{"decision": true}')
    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(blocked), *yes], yes])})
    send = AsyncMock(return_value=DispatchResult("delivered", matrix_event_id="$sent"))
    monkeypatch.setattr(drainer, "dispatch_reactive_trigger", send)

    with monkeypatch.context() as disabled:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(service._drain_due_firings_once())
            await asyncio.wait_for(entered.wait(), 5)
            _publish_reactive_disabled(service, disabled)
            release.set()
    assert _saved(store, firing) == firing
    send.assert_not_awaited()

    await service._drain_due_firings_once()
    send.assert_awaited_once()
    assert _saved(store, firing).status == "delivered"


async def test_triage_exhaustion_does_not_claim(pending: _Pending, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drain each due retry and project a terminal failure without burning the once rule or quota."""
    service, store, firing = pending
    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(_timeout)]] * 5)})
    async with recording(service.runtime_paths.storage_root) as recorder:
        for attempt in range(1, 6):
            with capture_logs() as logs:
                await service._process_firing(firing)
            saved = _saved(store, firing)
            event = (
                "Reactive trigger triage exhausted" if saved.status == "failed" else "Reactive trigger triage deferred"
            )
            assert [entry["event"] for entry in logs if entry.get("firing_id") == firing.id] == [event]
            assert (saved.attempt_count, saved.error_message) == (attempt, "timeout")
            if attempt < 5:
                assert saved.status == "pending"
                firing = _due_retry(store, saved)
    assert (saved.status, saved.next_retry_at) == ("failed", None)
    rule = store.get_trigger(saved.trigger_id)
    assert rule is not None
    assert (rule.enabled, rule.fire_count, rule.last_fired_at) == (True, 0, None)
    (activity,) = await recorder.store.read("1", (), 2)
    assert (activity.detail.source_kind, activity.detail.status) == ("reactive_trigger", "failed")


@pytest.mark.parametrize(
    ("status", "failure", "retryable"),
    [(401, "http_error", False), (408, "http_error", True), (429, "rate_limited", True), (503, "http_error", True)],
)
async def test_triage_keeps_http_retryability(
    pending: _Pending,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    failure: str,
    *,
    retryable: bool,
) -> None:
    """401 and 503 share the same judgment failure string but not the same ledger disposition."""
    service, store, firing = pending
    service.config_provider().judgments["cheap"] = TypeSafeJudgmentConfig(provider="typesafe")
    monkeypatch.setattr("mindroom.judgment.evaluator.get_secret_from_env", Mock(return_value="fixture-key"))
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        AsyncMock(return_value=httpx.Response(status)),
    )
    await service._drain_due_firings_once()
    _assert_disposition(_saved(store, firing), failure, retryable=retryable)


@pytest.mark.parametrize(
    ("error_type", "failure", "retryable"),
    [
        (AuthenticationFailed, "provider_error", False),
        (ModelSafeguardRefusal, "provider_error", False),
        (ProviderUnavailable, "provider_error", True),
        (RateLimited, "rate_limited", True),
    ],
)
async def test_triage_keeps_llm_retryability(
    pending: _Pending,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[ProviderError],
    failure: str,
    *,
    retryable: bool,
) -> None:
    """Handle refusals and outages from the real LLM judgment adapter differently."""

    async def fail() -> None:
        raise error_type(message="Synthetic model failure", provider="Synthetic")

    service, store, firing = pending
    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(fail)]])})
    await service._drain_due_firings_once()
    _assert_disposition(_saved(store, firing), failure, retryable=retryable)


@pytest.mark.parametrize("failure", [None, "unknown_judgment", "policy_blocked", "invalid_response", "triage_error"])
async def test_triage_fails_closed(pending: _Pending, monkeypatch: pytest.MonkeyPatch, failure: str | None) -> None:
    """Negative decisions and invalid policy, input or evaluator state do not retry."""
    service, store, firing = pending
    config = service.config_provider()
    if failure == "unknown_judgment":
        config.judgments.clear()
    elif failure == "policy_blocked":
        config.agents["research"].allow_ai_tags = []
        config.judgments["cheap"] = TypeSafeJudgmentConfig(provider="typesafe")
    elif failure == "triage_error":
        monkeypatch.setattr(
            "mindroom.reactive_triggers.triage.create_judgment_evaluator",
            Mock(side_effect=RuntimeError),
        )
    else:
        response = "bad response" if failure else '{"decision": false}'
        install_model_providers(monkeypatch, {"default": ScriptedModel([answer(response)])})
    await service._drain_due_firings_once()
    _assert_disposition(_saved(store, firing), failure, retryable=False)


async def test_triage_defers_when_judgment_capacity_is_full(pending: _Pending) -> None:
    """A live judgment already holding the rule's slot leaves a due firing pending with backoff."""
    service, store, firing = pending
    lease = SHARED_CAPACITY._acquire_nowait(f"reactive_trigger:{firing.trigger_id}")
    assert lease is not None
    try:
        await service._drain_due_firings_once()
    finally:
        lease.release()
    _assert_disposition(_saved(store, firing), "capacity_exhausted", retryable=True)


@pytest.mark.parametrize("stop_loop", [True, False], ids=["cancel-loop", "begin-shutdown"])
async def test_triage_interruption_leaves_firing_unchanged(
    pending: _Pending,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stop_loop: bool,
) -> None:
    """Stopping cancels active triage; an outcome that arrives during shutdown is also ignored."""
    service, store, firing = pending
    entered, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def blocked() -> None:
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise TimeoutError

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(blocked)]])})
    if stop_loop:
        await service.sync(service.config_provider())
        try:
            await asyncio.wait_for(entered.wait(), 5)
        finally:
            await service.stop()
        assert cancelled.is_set()
        assert not service._loop.running
    else:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(service._drain_due_firings_once())
            await asyncio.wait_for(entered.wait(), 5)
            service.begin_shutdown()
            release.set()
    assert _saved(store, firing) == firing


@pytest.mark.parametrize(
    ("access_check", "rejection", "interruption"),
    [
        pytest.param("check_reactive_source_access", None, "shutdown", id="would-claim"),
        pytest.param("check_reactive_target_access", DispatchResult("skipped"), "shutdown", id="target-no"),
        pytest.param("check_reactive_source_access", DispatchResult("retry"), "shutdown", id="source-retry"),
        pytest.param("check_reactive_source_access", None, "shutdown-error", id="shutdown-error"),
        pytest.param("check_reactive_source_access", None, "disable", id="reload-disables"),
        pytest.param("check_reactive_target_access", DispatchResult("skipped"), "disable", id="reload-target-no"),
        pytest.param("check_reactive_source_access", None, "disable-error", id="reload-error"),
    ],
)
async def test_interruption_during_post_triage_access_check_cannot_settle(
    pending: _Pending,
    monkeypatch: pytest.MonkeyPatch,
    access_check: str,
    rejection: DispatchResult | None,
    interruption: str,
) -> None:
    """An interrupted access recheck can neither claim, skip, nor defer a firing."""
    service, store, firing = pending
    raises = interruption.endswith("-error")
    if raises:
        for _ in range(4):
            assert store.defer_pending_firing(firing.id, "prior_timeout") == "retrying"
        firing = _due_retry(store, _saved(store, firing))
        assert (firing.attempt_count, firing.error_message) == (4, "prior_timeout")
    dispatch = AsyncMock(return_value=DispatchResult("skipped", reason="reactive_triggers_disabled"))
    monkeypatch.setattr(drainer, "dispatch_reactive_trigger", dispatch)
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer('{"decision": true}')])})
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def check(**_kwargs: object) -> DispatchResult | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            return None
        entered.set()
        await release.wait()
        if raises:
            raise TimeoutError
        return rejection

    monkeypatch.setattr(drainer, access_check, check)
    with capture_logs() as logs:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(service._process_firing(firing))
            await asyncio.wait_for(entered.wait(), 5)
            if interruption.startswith("disable"):
                _publish_reactive_disabled(service, monkeypatch)
            else:
                service.begin_shutdown()
            release.set()
    failures = [entry for entry in logs if entry["event"] == "Reactive trigger firing processing failed"]
    if raises:
        (failure,) = failures
        assert (failure["firing_id"], failure["trigger_id"]) == (firing.id, firing.trigger_id)
        assert failure["exc_info"] is True
    else:
        assert not failures
    dispatch.assert_not_awaited()
    assert _saved(store, firing) == firing
    rule = store.get_trigger(firing.trigger_id)
    assert rule is not None
    assert (rule.enabled, rule.fire_count) == (True, 0)
