"""The run API uses the same bearer boundary as completions and durable resumable SSE."""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import aclosing
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest

from mindroom import detached_run
from mindroom.api.app_state import app_state
from mindroom.api.response_activity import router as activity_router
from mindroom.api.run_service import RunService
from mindroom.api.runs import _follow, router
from mindroom.approval import manager
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.messages import Message
from mindroom.llm.provider import TextDelta, TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall, RunMetrics
from mindroom.providers import registry
from mindroom.redaction import REDACTION_FAILED
from mindroom.session_storage.store import persist_to
from mindroom.session_storage.types import ConversationSession
from tests.api.conftest import publish_api_config
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.runtime_fakes import openai_compat_app
from tests.scripted_agent_helpers import registered_probe_tools
from tests.support.turn_mocks import install_model_providers
from tests.test_api_run_service import (
    IDENTITY,
    PERSON,
    api_run_runtime,
    api_run_storage,
    gated_run_config,
    run_config,
    wait_approvals,
    wait_ended,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.api_runs import ApiRun


@pytest.mark.asyncio
async def test_run_http_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise readiness, idempotency, isolation, validation, event resume and repeated cancellation."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"OPENAI_COMPAT_API_KEYS": "first,second"},
    )
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Done")])})
    async with api_run_runtime(tmp_path, paths) as (app, store, service):
        app.include_router(router)
        app_state(app).run_service = service
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            request = {"agent": "general", "input": "Do it"}
            headers = {"Authorization": "Bearer first", "Idempotency-Key": "key"}
            assert (await client.post("/v1/runs", json=request)).status_code == 401
            assert (await client.post("/v1/runs", json=request, headers=headers)).status_code == 503
            digest = hashlib.sha256(b"first").hexdigest()
            retained, _ = await store.api_runs.submit("previous", digest, None, None, "general", "An older run")
            await store.api_runs.end(retained.id, "previous", "completed", output="Already done")
            assert (await client.get(f"/v1/runs/{retained.id}", headers=headers)).json()["output"] == "Already done"
            assert (await client.get(f"/v1/runs/{retained.id}/events", headers=headers)).status_code == 200
            assert (await client.post(f"/v1/runs/{retained.id}/cancel", headers=headers)).status_code == 503
            await service.start()
            assert (await client.post("/v1/runs", json={**request, "extra": True}, headers=headers)).status_code == 400
            assert (
                await client.post("/v1/runs", json={**request, "agent": "auto"}, headers=headers)
            ).status_code == 404
            oversized = {**headers, "Idempotency-Key": "x" * 256}
            assert (await client.post("/v1/runs", json=request, headers=oversized)).status_code == 400
            accepted = await client.post("/v1/runs", json=request, headers=headers)
            assert accepted.status_code == 202
            run_id = accepted.json()["id"]
            path = f"/v1/runs/{run_id}"
            assert (await client.get(path, headers={"Authorization": "Bearer second"})).status_code == 404
            repeated = await client.post("/v1/runs", json=request, headers=headers)
            assert repeated.status_code == 200
            assert repeated.json()["id"] == run_id
            conflict = await client.post("/v1/runs", json={**request, "input": "Another prompt"}, headers=headers)
            assert conflict.status_code == 409
            conflict = await client.post("/v1/runs", json={**request, "agent": "other"}, headers=headers)
            assert conflict.status_code == 409
            events = await client.get(f"{path}/events", headers=headers)
            assert events.headers["content-type"].startswith("text/event-stream")
            assert 'id: 1\nevent: message\ndata: {"text": "Done"}' in events.text
            assert "id: 2\nevent: ended\n" in events.text
            resumed = await client.get(f"{path}/events?after=0", headers={**headers, "Last-Event-ID": "1"})
            assert resumed.text.startswith("id: 2\nevent: ended\n")
            assert (await client.get(f"{path}/events?after=-1", headers=headers)).status_code == 400
            run = (await client.get(path, headers=headers)).json()
            assert run["state"] == "completed"
            assert run == (await client.post(f"{path}/cancel", headers=headers)).json()


@pytest.mark.asyncio
async def test_followers_get_unfinished_text_then_the_numbered_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A follower joining during a message gets its full prefix; disconnecting the first leaves the task alone."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    midway, finish = asyncio.Event(), asyncio.Event()

    async def pause() -> None:
        midway.set()
        await finish.wait()

    model = ScriptedModel([[TextDelta("Hel"), Await(pause), *answer("lo")]])
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths) as (_, _, service):
        await service.start()
        row, _ = await service.submit("caller", None, None, "general", "Greet me")
        async with asyncio.timeout(8), aclosing(_follow(service, row, 0)) as first:
            assert await anext(first) == 'event: text\ndata: {"text": "Hel"}\n\n'
            await midway.wait()
            async with aclosing(_follow(service, row, 0)) as second:
                assert await anext(second) == 'event: text\ndata: {"text": "Hel"}\n\n'
                await first.aclose()
                finish.set()
                remaining = [frame async for frame in second]
            assert 'id: 1\nevent: message\ndata: {"text": "Hello"}\n\n' in remaining
            assert remaining[-1].startswith("id: 2\nevent: ended\n")


async def _seed_empty_attempt(row: ApiRun, config: Config, paths: RuntimePaths, mode: str) -> None:
    storage = api_run_storage(row, config, paths)
    metrics = RunMetrics()
    metrics.add(usage(100, 20), model_id=IDENTITY.id, provider=IDENTITY.provider)
    call = ProviderCall(
        provider_attempt_id="empty-dispatch",
        provider=IDENTITY.provider,
        model_id=IDENTITY.id,
        run_id="empty",
        started_at=1,
        duration_ms=10,
        outcome="completed",
        tokens=metrics.tokens,
        cost_usd=None if mode.endswith("tariff-added") else 0.00014,
    )
    if mode == "malformed":
        metrics.tokens = replace(metrics.tokens, input_tokens=-1)
    await persist_to(
        storage,
        ConversationSession(kind="agent", session_id=row.session_id, owner_id=row.agent),
        replays=lambda _: False,
    )(
        RunRecord(
            run_id="empty",
            parent_run_id=cast("Any", ["damaged"]) if mode == "malformed-parent" else None,
            status=RunStatus.completed,
            metrics=metrics,
            provider_calls=[call],
        ),
    )


def _resolved_run_config(config: Config, mode: str) -> Config:
    reloaded = config.model_copy(deep=True)
    reloaded.agents["general"].access = ResponderAccessConfig(
        users=["@other:example.org" if mode.startswith("access-") else PERSON],
    )
    if mode == "tariff-removed":
        reloaded.models["default"].pricing = None
    elif mode.endswith("tariff-added"):
        reloaded.models["default"].pricing = run_config().models["default"].pricing
    elif mode == "policy-refused":
        reloaded.ai_policy = AIPolicyConfig(default=[])
    elif mode == "agent-removed":
        del reloaded.agents["general"]
    return reloaded


_ACCESS_REFUSAL = "Requester is no longer authorized for the agent"
_AGENT_REFUSAL = "Agent is no longer offered on /v1"
_POLICY_REFUSAL = "models.default is blocked for chat"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("mode", "requests", "error", "cost"),
    [
        pytest.param("priced", 1, None, 0.00040, id="priced"),
        pytest.param("tariff-added", 1, None, 0.00040, id="tariff-added"),
        pytest.param("tariff-removed", 1, None, None, id="tariff-removed"),
        pytest.param("access-refused", 0, _ACCESS_REFUSAL, 0.00014, id="access-refused"),
        pytest.param("access-tariff-added", 0, _ACCESS_REFUSAL, 0.00014, id="access-tariff-added"),
        pytest.param("agent-removed", 0, _AGENT_REFUSAL, 0.00014, id="agent-removed"),
        pytest.param("policy-refused", 0, _POLICY_REFUSAL, 0.00014, id="policy-refused"),
        pytest.param("retry-refused", 1, _POLICY_REFUSAL, 0.00040, id="retry-refused"),
        pytest.param("retry-unreadable", 1, _POLICY_REFUSAL, None, id="retry-unreadable"),
        pytest.param("retry-unmetered", 1, _POLICY_REFUSAL, None, id="retry-unmetered"),
        pytest.param("malformed", 1, None, None, id="malformed"),
        pytest.param("malformed-parent", 1, None, None, id="malformed-parent"),
    ],
)
async def test_pending_room_access_retries_only_the_already_admitted_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    requests: int,
    error: str | None,
    cost: float | None,
) -> None:
    """A fresh request gets 503; a run taken over from a previous server waits for authoritative access."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": f'{{"key":"{PERSON}"}}',
        },
    )
    config = run_config()
    if mode.endswith("tariff-added"):
        config.models["default"].pricing = None
    config.agents["general"].access = ResponderAccessConfig(members_of_rooms=["lobby"])
    waiting, refresh, asked_again = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def refresh_when_needed() -> None:
        if waiting.is_set():
            asked_again.set()
            return
        waiting.set()
        await refresh.wait()

    app = openai_compat_app(paths, refresh_agent_reply_memberships_when_needed=refresh_when_needed)
    app.include_router(router)

    async def revoke_policy() -> None:
        revoked = config.model_copy(deep=True, update={"ai_policy": AIPolicyConfig(default=[])})
        publish_api_config(app, revoked)

    retry = mode.startswith("retry-")
    empty = (
        [TurnCompleted(message=Message(role="assistant"), stop_reason="end")]
        if mode == "retry-unmetered"
        else answer("", usage(200, 30))
    )
    model = ScriptedModel(
        [[Await(revoke_policy), *empty]] if retry else [answer("Allowed", usage(200, 30))],
        identity=IDENTITY,
    )
    if retry or mode == "policy-refused":
        monkeypatch.setattr(registry, "_build_adapter", lambda *_a, **_kw: model)
    else:
        install_model_providers(monkeypatch, {"default": pipeline_provider(model)})
    async with api_run_runtime(tmp_path, paths, app=app, config=config) as (_, store, service):
        app_state(app).run_service = service
        row, _ = await store.api_runs.submit("previous", PERSON, PERSON, None, "general", "Continue this")
        await _seed_empty_attempt(row, config, paths, mode)
        await service.start()
        await asyncio.wait_for(waiting.wait(), 8)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            response = await client.post(
                "/v1/runs",
                headers={"Authorization": "Bearer key"},
                json={"agent": "general", "input": "New work"},
            )
            assert response.status_code == 503
            assert asked_again.is_set()
        assert not model.requests
        read = AsyncMock(
            wraps=detached_run.with_agent_store,
            side_effect=OSError("Unreadable session") if mode == "retry-unreadable" else None,
        )
        monkeypatch.setattr(detached_run, "with_agent_store", read)
        reloaded = _resolved_run_config(config, mode)
        publish_api_config(app, reloaded)
        refresh.set()
        ended = await wait_ended(store.api_runs, row)
        assert (ended.state, ended.output, len(model.requests)) == (
            ("failed", None, requests) if error else ("completed", "Allowed", requests)
        )
        if error == _POLICY_REFUSAL:
            assert error in (ended.error or "")
        else:
            assert ended.error == error
        assert ended.cost_usd == (None if cost is None else pytest.approx(cost))
        assert read.await_count == int(retry)
        if read.await_args is not None:
            assert read.await_args.args[1] is reloaded


@pytest.mark.asyncio
async def test_follower_started_before_takeover_sees_the_run_continue_promptly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A follower may open the stored stream before a restarted server is ready to take over work."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Done")])})
    async with api_run_runtime(tmp_path, paths) as (_, store, service):
        row, _ = await store.api_runs.submit("previous", "caller", None, None, "general", "Finish the work")
        await store.api_runs.append(row.id, "previous", "message", {"text": "Working"})
        async with aclosing(_follow(service, row, 0)) as frames:
            assert (await anext(frames)).startswith("id: 1\nevent: message\n")
            await service.start()
            assert (await asyncio.wait_for(anext(frames), 5)).startswith("id: 2\nevent: restarted\n")


@pytest.mark.asyncio
async def test_cancelling_a_visible_run_leaves_no_activity_or_text_after_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAI activity is the task's lifetime and a follower holding its final snapshot sees an end, not live text."""
    waiting = asyncio.Event()

    async def hold() -> None:
        waiting.set()
        await asyncio.Event().wait()

    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    install_model_providers(monkeypatch, {"default": ScriptedModel([[TextDelta("Partial"), Await(hold)]])})
    async with api_run_runtime(tmp_path, paths) as (app, _, service):
        app.include_router(activity_router)
        await service.start()
        row, _ = await service.submit("caller", None, None, "general", "Start")
        await asyncio.wait_for(waiting.wait(), 8)
        live = service.live(row.id)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            active = (await client.get("/api/responses/activity")).json()["active_openai_requests"]
            await service.cancel(row)
            inactive = (await client.get("/api/responses/activity")).json()["active_openai_requests"]
        monkeypatch.setattr(RunService, "live", lambda _self, _id: live)
        frames = [frame async for frame in _follow(service, row, 0)]
        assert frames[-1].startswith("id: 1\nevent: ended\n")
        assert (active, inactive) == (1, 0)


@pytest.mark.asyncio
async def test_http_rejects_a_future_event_cursor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a future cursor while the run is still waiting for the model."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"OPENAI_COMPAT_API_KEYS": "test-key"},
    )
    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(asyncio.Event().wait)]])})
    async with api_run_runtime(tmp_path, paths) as (app, _, service):
        app.include_router(router)
        app_state(app).run_service = service
        await service.start()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Authorization": "Bearer test-key"},
        ) as client:
            started = await client.post("/v1/runs", json={"agent": "general", "input": "Wait"})
            assert started.status_code == 202
            async with asyncio.timeout(2):
                events = await client.get(f"/v1/runs/{started.json()['id']}/events?after=1")
            assert events.status_code == 400


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("mode", ["answer", "oversized", "redaction", "literal_key", "expiry", "cancel", "access"])
async def test_run_approval_http(  # noqa: C901, PLR0915 - one shared HTTP lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """The same caller can answer only a live reviewable request, if they still have access."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "first,second",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": f'{{"first":"{PERSON}","second":"@other:example.org"}}',
        },
    )
    config = gated_run_config()
    if mode == "redaction":
        monkeypatch.setattr(
            manager,
            "redact_sensitive_data",
            lambda *_a, **_kw: {"__redaction_failed__": REDACTION_FAILED},
        )
    config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    if mode == "literal_key":
        monkeypatch.setattr(manager, "redact_sensitive_data", lambda *_a, **_kw: {"__redaction_failed__": "literal"})
    secret = "sk-" + "Ab3Z" * 6
    active, finish = asyncio.Event(), asyncio.Event()

    async def hold_answer() -> None:
        active.set()
        await finish.wait()

    final = [Await(hold_answer), *answer("Done")] if mode == "answer" else answer("Done")
    model = ScriptedModel(
        [
            calls(tool_call("read_file", "a", path="x" * 2_000_001 if mode == "oversized" else secret)),
            final,
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (app, journal, service):
        app.include_router(router)
        app.include_router(activity_router)
        app_state(app).run_service = service
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Authorization": "Bearer first"},
        ) as client:
            with registered_probe_tools():
                await service.start()
                started = await client.post("/v1/runs", json={"agent": "general", "input": "Read the note"})
                assert started.status_code == 202
                run_id = started.json()["id"]
                path = f"/v1/runs/{run_id}"
                row = await journal.api_runs.get(run_id, PERSON)
                assert row is not None
                (call,) = await wait_approvals(journal.api_runs, row)
                approval = f"{path}/approvals/{call['approval_id']}"
                shown = await client.get(path)
                assert shown.json()["approvals"] == [call]
                assert set(call) == {"approval_id", "tool", "agent", "arguments", "expires_at"}
                assert (call["tool"], call["agent"]) == ("read_file", "general")
                assert datetime.fromisoformat(call["expires_at"]).tzinfo is not None
                shown_args = {"path": "⟦secret-1⟧"}
                if mode == "literal_key":
                    shown_args = {"__redaction_failed__": "literal"}
                assert call["arguments"] == (None if mode in {"oversized", "redaction"} else shown_args)
                assert (await client.get("/api/responses/activity")).json()["active_openai_requests"] == 0
                approve, deny = {"decision": "approved"}, {"decision": "denied", "reason": "Not today"}
                if mode in {"answer", "literal_key"}:
                    assert (
                        await client.post(approval, headers={"Authorization": "Bearer second"}, json=approve)
                    ).status_code == 404
                    assert (await client.post(f"{path}/approvals/missing", json=approve)).status_code == 404
                    assert (await client.post(approval, json={"decision": "maybe"})).status_code == 400
                    assert (await client.post(approval, json=approve)).status_code == 200
                    assert (await client.post(approval, json=approve)).status_code == 200
                    assert (await client.post(approval, json=deny)).status_code == 409
                elif mode in {"oversized", "redaction"}:
                    assert (await client.post(approval, json=approve)).status_code == 409
                    assert (await client.post(approval, json=deny)).status_code == 200
                elif mode == "access":
                    config.agents["general"].access = ResponderAccessConfig(users=["@other:example.org"])
                    assert (await client.post(approval, json=approve)).status_code == 403
                    await service.cancel(row)
                elif mode == "cancel":
                    assert (await client.post(f"{path}/cancel")).json()["state"] == "cancelled"
                    assert (await client.post(approval, json=deny)).status_code == 409
                else:
                    # Move the durable deadline behind the real clock, without waking the waiting turn first.
                    await journal.backend.write(
                        lambda tx: tx.execute(
                            "UPDATE approval_calls SET expires_at_ns=? WHERE owner_id=?",
                            (time.time_ns() - 1, row.id),
                        ),
                    )
                    assert (await client.post(approval, json=approve)).status_code == 409
                if mode == "answer":
                    try:
                        await asyncio.wait_for(active.wait(), 8)
                        assert (await client.get("/api/responses/activity")).json()["active_openai_requests"] == 1
                    finally:
                        finish.set()
                await wait_ended(journal.api_runs, row)
                assert (await client.get(path)).json()["approvals"] == []
                events = await journal.api_runs.events(run_id, 0)
                assert len([e for e in events if e.kind == "tool_started"]) == (
                    1 if mode in {"answer", "literal_key"} else 0
                )
                if mode == "expiry":
                    assert [e.data["decision"] for e in events if e.kind == "approval_decided"] == ["expired"]
                if mode == "answer":
                    full = (await client.get(f"{path}/events")).text.split("\n\n")[:-1]
                    assert [frame.split("\n")[:2] for frame in full] == [
                        [f"id: {i}", f"event: {kind}"]
                        for i, kind in enumerate(
                            (
                                "approval_requested",
                                "approval_decided",
                                "tool_started",
                                "tool_finished",
                                "message",
                                "ended",
                            ),
                            1,
                        )
                    ]
                    tail = await client.get(f"{path}/events?after=1")
                    assert tail.text.split("\n\n")[:-1] == full[1:]


@pytest.mark.asyncio
async def test_run_approval_tools_are_hidden_for_unmapped_keys_and_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unmapped run key or chat completions cannot present a gated tool to the model."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "unmapped,mapped",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": f'{{"mapped":"{PERSON}"}}',
        },
    )
    model = ScriptedModel([answer("Run done"), answer("Chat done")])
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=gated_run_config()) as (app, _, service):
        app.include_router(router)
        app_state(app).run_service = service
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            with registered_probe_tools():
                await service.start()
                started = await client.post(
                    "/v1/runs",
                    headers={"Authorization": "Bearer unmapped"},
                    json={"agent": "general", "input": "Read"},
                )
                row = await service.store.get(started.json()["id"], hashlib.sha256(b"unmapped").hexdigest())
                assert row is not None
                await wait_ended(service.store, row)
                chat = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer mapped"},
                    json={
                        "model": "general",
                        "messages": [{"role": "user", "content": "Read"}],
                    },
                )
                assert chat.status_code == 200
    assert len(model.requests) == 2
    for request in model.requests:
        tools = {tool.name for tool in request.tools}
        assert "inspect" in tools
        assert "read_file" not in tools
