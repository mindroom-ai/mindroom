"""The run API uses the same bearer boundary as completions and durable resumable SSE."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from contextlib import aclosing
from datetime import datetime
from typing import TYPE_CHECKING

import httpx
import pytest

from mindroom.api.app_state import app_state
from mindroom.api.response_activity import router as activity_router
from mindroom.api.run_service import RunService
from mindroom.api.runs import _follow, router
from mindroom.approval import manager
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.event_journal.store import EventJournalStore
from mindroom.llm.errors import QUOTA_EXHAUSTED, ProviderError, RateLimited
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelIdentity, TextDelta, ToolCallReady, TurnCompleted
from mindroom.providers import registry as provider_registry
from mindroom.providers.pipeline import retry as retry_stage
from mindroom.redaction import REDACTION_FAILED
from tests.api.conftest import publish_api_config
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.runtime_fakes import openai_compat_app
from tests.scripted_agent_helpers import raising, registered_probe_tools
from tests.support.turn_mocks import install_model_providers
from tests.test_api_run_service import PERSON, api_run_runtime, gated_run_config, run_config, wait_approvals, wait_ended

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config


@pytest.mark.asyncio
@pytest.mark.parametrize("priced", [True, False], ids=["rate-limit-retry", "unpriced-no-counters"])
async def test_run_http_settles_known_usage_without_recount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    priced: bool,
) -> None:
    """A rejected 429 adds no usage to the metered retry, and an unpriced completion has no charge."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "fixture-key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": json.dumps({"fixture-key": PERSON}),
        },
    )
    config = run_config()
    if not priced:
        config.models["default"].pricing = None
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    config.budgets = BudgetsConfig(monthly_limit_usd=0.10, fallback_model="fallback")
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    await monitor._scan(requested=True)
    app = openai_compat_app(paths, budget_monitor=monitor)

    async def rate_limit() -> None:
        msg = "Throttled before doing work"
        raise RateLimited(msg, provider="Ollama", status_code=429, explicit_rejection=True)

    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    steps = (
        [[Await(rate_limit)], answer("Done.", usage(120_000, 0)), answer("Wrong primary.", usage(0, 0))]
        if priced
        else [
            [TextDelta("Done."), TurnCompleted(message=Message(role="assistant", content="Done."), stop_reason="end")],
        ]
    )
    primary = ScriptedModel(steps, identity=ModelIdentity(id="test-model", provider="Ollama"))
    fallback = ScriptedModel(
        [answer("Fallback.", usage(0, 0))],
        identity=ModelIdentity(id="fallback", provider="Ollama"),
    )
    install_model_providers(
        monkeypatch,
        {"default": pipeline_provider(primary), "fallback": pipeline_provider(fallback)},
    )
    async with (
        api_run_runtime(tmp_path, paths, app=app, config=config) as (_, _, service),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        app.include_router(router)
        app_state(app).run_service = service
        await service.start()

        async def run() -> dict:
            headers = {"Authorization": "Bearer fixture-key"}
            response = await client.post("/v1/runs", json={"agent": "general", "input": "Work"}, headers=headers)
            assert response.status_code == 202, response.text
            run_id = response.json()["id"]
            if (live := service.live(run_id)) is not None:
                await asyncio.wait_for(live.task, 8)
            result = await client.get(f"/v1/runs/{run_id}", headers=headers)
            assert result.status_code == 200, result.text
            return result.json()

        first = await run()
        assert first["output"] == "Done.", first
        assert first["cost_usd"] == (pytest.approx(0.12) if priced else None)
        if priced:
            assert (await run())["output"] == "Fallback."
        assert len(primary.requests) == (2 if priced else 1)
        assert monitor._spend_usd(PERSON) == pytest.approx(0.12 if priced else 0.0)
        assert not monitor._wake.is_set()
        await monitor._scan(requested=True)
        assert monitor._spend_usd(PERSON) == pytest.approx(0.12 if priced else 0.0)


def _waiting_cancel_models(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    dispatched: asyncio.Event,
    *,
    mode: str,
) -> dict[str, ScriptedModel]:
    """Build tracked dispatches with optional quota failover before the saved approval pause."""
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    mixed = mode.startswith("mixed") or mode == "missing"
    missing = mode == "missing"
    if mixed:
        config.models["default"].fallbacks = ["quota-fallback"]
        config.models["quota-fallback"] = ModelConfig(
            provider="ollama",
            id="quota-fallback",
            pricing=config.models["default"].pricing if missing else None,
        )
    config.budgets = BudgetsConfig(monthly_limit_usd=0.10, fallback_model="fallback")

    async def hold() -> None:
        dispatched.set()
        await asyncio.Future()

    read = tool_call("read_file", "read", path="note")
    first = tool_call("inspect", "inspect", path="note") if mixed else read
    next_answer = answer("Under cap.", usage(0, 0))
    turns = [calls(first, metrics=usage(120_000, 0))]
    if mixed:
        quota = ProviderError("quota", provider="Ollama", status_code=429, code=QUOTA_EXHAUSTED)
        turns.append([raising(quota)])
    turns.append([Await(hold)] if mode == "running" else next_answer)
    primary = ScriptedModel(turns, identity=ModelIdentity(id="test-model", provider="Ollama"))
    models = {
        "default": primary,
        "fallback": ScriptedModel(
            [answer("Fallback.", usage(0, 0)) for _ in range(2)],
            identity=ModelIdentity(id="fallback", provider="Ollama"),
        ),
    }
    if mixed:
        paused = (
            [
                ToolCallReady(read),
                TurnCompleted(message=Message(role="assistant", tool_calls=[read]), stop_reason="tool_use"),
            ]
            if missing
            else calls(read, metrics=usage(1_000, 100))
        )
        models["quota-fallback"] = ScriptedModel(
            [paused, answer("Under cap.", usage(0, 0))],
            identity=ModelIdentity(id="quota-fallback", provider="Ollama"),
        )
    monkeypatch.setattr(
        provider_registry,
        "_build_single_provider",
        lambda _config, _paths, model, **_kwargs: pipeline_provider(models[model]),
    )
    return models


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("mode", ["waiting", "waiting-scanned", "running", "mixed", "mixed-scanned", "missing"])
async def test_run_http_cancel_settles_only_the_waiting_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A metered wait settles before the next dispatch, but a resumed call may have unrecorded usage."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "fixture-key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": json.dumps({"fixture-key": PERSON}),
        },
    )
    config = gated_run_config()
    config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    dispatched = asyncio.Event()
    models = _waiting_cancel_models(config, monkeypatch, dispatched, mode=mode)
    mixed = "quota-fallback" in models
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    await monitor._scan(requested=True)
    app = openai_compat_app(paths, budget_monitor=monitor)
    app.include_router(router)
    async with (
        api_run_runtime(tmp_path, paths, app=app, config=config) as (_, _, service),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Authorization": "Bearer fixture-key"},
        ) as client,
    ):
        app_state(app).run_service = service
        request = {"agent": "general", "input": "Read the note"}
        with registered_probe_tools():
            await service.start()
            response = await client.post("/v1/runs", json=request)
            assert response.status_code == 202, response.text
            row = await service.store.get(response.json()["id"], PERSON)
            assert row is not None
            (approval,) = await wait_approvals(service.store, row)
            path = f"/v1/runs/{row.id}"
            if mode == "running":
                (
                    await client.post(f"{path}/approvals/{approval['approval_id']}", json={"decision": "approved"})
                ).raise_for_status()
                await asyncio.wait_for(dispatched.wait(), 8)
            if mode.endswith("-scanned"):
                await monitor._scan(requested=True)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.12 if mode.endswith("-scanned") else 0.0)
            response = await client.post(f"{path}/cancel")
            assert response.status_code == 200, response.text
            cancelled = response.json()
            assert cancelled["state"] == "cancelled"
            if mode == "running":
                assert (len(models["default"].requests), monitor._spend_usd(PERSON), monitor._wake.is_set()) == (
                    2,
                    0.0,
                    True,
                )
                return
            assert cancelled["cost_usd"] == (None if mixed else pytest.approx(0.12))
            assert len(models["default"].requests) == (2 if mixed else 1)
            if mixed:
                assert len(models["quota-fallback"].requests) == 1
            assert (await client.post(f"{path}/cancel")).json() == cancelled
            for scanned in (False, True):
                if scanned:
                    monitor._wake.clear()
                    await monitor._scan(requested=True)
                next_run = await client.post("/v1/runs", json=request)
                assert next_run.status_code == 202, next_run.text
                ended = await client.get(f"/v1/runs/{next_run.json()['id']}/events")
                unknown = mode == "missing" and not scanned
                output = "Under cap." if unknown else "Fallback."
                assert f"event: message\ndata: {json.dumps({'text': output})}" in ended.text, ended.text
                assert monitor._spend_usd(PERSON) == pytest.approx(0.0 if unknown else 0.12)
                assert monitor._wake.is_set() is unknown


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


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_pending_room_access_retries_only_the_already_admitted_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh request gets 503; a run taken over from a previous server waits for authoritative access."""
    person = "@caller:example.org"
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": '{"key":"@caller:example.org"}',
        },
    )
    config = run_config()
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
    publish_api_config(app, config)
    model = ScriptedModel([answer("Allowed")])
    install_model_providers(monkeypatch, {"default": model})
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    service = RunService(app, paths, store.api_runs)
    app_state(app).run_service = service
    try:
        row, _ = await store.api_runs.submit("previous", person, person, None, "general", "Continue this")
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
        config.agents["general"].access = ResponderAccessConfig(users=[person])
        refresh.set()
        ended = await wait_ended(store.api_runs, row)
        assert ended.output == "Allowed"
    finally:
        await service.close()
        await store.close()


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
