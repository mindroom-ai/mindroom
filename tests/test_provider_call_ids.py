"""Provider attempt IDs connect content-free observations to request logs without changing billed usage."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from uuid import UUID

import pytest
from structlog.testing import capture_logs

from mindroom.llm.errors import AuthenticationFailed, InvalidRequest, ProviderUnavailable, RateLimited
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    Capabilities,
    ModelIdentity,
    ModelRequest,
    ProviderCallSink,
    RequestOverrides,
    UsageReported,
    complete,
    count_turn_usage,
)
from mindroom.llm.usage import ProviderCall, RunMetrics, TokenCounts
from mindroom.providers.pipeline import request_log as request_log_stage
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.providers.synthetic_adapter import SyntheticProvider, SyntheticSettings
from mindroom.tool_system.context_bound_streams import closing_async_stream
from tests.fakes.scripted_model import Await, ScriptedModel, answer, usage
from tests.providers.golden_support import pipeline_provider

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def _request(calls: list[ProviderCall]) -> ModelRequest:
    return ModelRequest(
        messages=[Message(role="user", content="hello")],
        provider_call_sink=ProviderCallSink(
            record=calls.append,
            run_id="run",
            parent_run_id="parent",
            workflow_run_id="workflow",
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("debug", [False, True])
async def test_attempt_id_is_shared_by_sink_usage_and_optional_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    debug: bool,
) -> None:
    """An existing on_send hook still runs, and the sink does not affect prompt or cache identity."""
    started_at = 1_790_000_000.25
    monkeypatch.setattr(request_log_stage, "time", lambda: started_at)
    times = iter([100.0, 100.125, 100.5])
    monkeypatch.setattr(request_log_stage, "monotonic", lambda: next(times))
    calls: list[ProviderCall] = []
    sent: list[Mapping[str, object]] = []

    async def observe(body: Mapping[str, object]) -> None:
        sent.append(body)

    report = usage(7, 2)
    model = ScriptedModel([answer("ok", report)], identity=ModelIdentity(id="route", provider="Scripted"))
    provider = pipeline_provider(model, log_dir=tmp_path if debug else None)
    request = replace(_request(calls), on_send=observe)
    unobserved = replace(request, provider_call_sink=None)
    assert request == unobserved
    assert repr(request) == repr(unobserved)
    assert provider.context_key(request) == provider.context_key(unobserved)

    with capture_logs() as logs:
        await complete(provider, request)

    [call] = calls
    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    assert UUID(call.provider_attempt_id).hex == call.provider_attempt_id == usage_log["provider_attempt_id"]
    assert (call.provider, call.model_name, call.model_id) == ("Scripted", "default", "route")
    assert (call.run_id, call.parent_run_id, call.workflow_run_id) == ("run", "parent", "workflow")
    assert (call.started_at, call.time_to_first_token_ms, call.duration_ms) == (started_at, 125.0, 500.0)
    assert (call.outcome, call.tokens) == ("completed", report.tokens)
    assert len(sent) == 1
    log_files = list(tmp_path.rglob("*.jsonl"))
    if debug:
        [log_file] = log_files
        request_record, response_record = (json.loads(line) for line in log_file.read_text().splitlines())
        assert request_record["request_log_id"] == response_record["request_log_id"] == call.provider_attempt_id
        assert request_record["body"] == sent[0]
    else:
        assert not log_files


@pytest.mark.asyncio
async def test_pre_dispatch_failure_has_no_id_but_post_dispatch_failure_does(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error before dispatch neither mints an ID nor writes a request record."""
    ids = iter([UUID(int=1)])
    monkeypatch.setattr(request_log_stage, "uuid4", lambda: next(ids))
    calls: list[ProviderCall] = []

    async def fail() -> None:
        msg = "bad request"
        raise InvalidRequest(msg, provider="Scripted")

    async def fail_before_dispatch(_body: Mapping[str, object]) -> None:
        await fail()

    before = pipeline_provider(ScriptedModel([[Await(fail)]]), log_dir=tmp_path)
    after = pipeline_provider(ScriptedModel([[Await(fail)]]), log_dir=tmp_path)
    request = _request(calls)
    with capture_logs() as logs:
        with pytest.raises(InvalidRequest):
            await complete(before, replace(request, on_send=fail_before_dispatch))
        assert not calls
        assert not list(tmp_path.rglob("*.jsonl"))
        with pytest.raises(InvalidRequest):
            await complete(after, request)

    [call] = calls
    assert (call.outcome, call.tokens, call.time_to_first_token_ms) == ("failed", None, None)
    assert [entry.get("provider_attempt_id") for entry in logs if entry["event"] == "LLM usage"] == [
        None,
        call.provider_attempt_id,
    ]


@pytest.mark.asyncio
async def test_retry_and_fallback_keep_three_unmerged_records_and_the_same_run_totals() -> None:
    """Latest partial usage settles only its own attempt; final usage replaces the backup's partial report."""
    calls: list[ProviderCall] = []

    async def transient() -> None:
        msg = "retry this request"
        raise RateLimited(msg, provider="Scripted", retry_after_seconds=0.001)

    async def unavailable() -> None:
        msg = "switch routes"
        raise AuthenticationFailed(msg, provider="Scripted")

    partial_1, partial_2, final = usage(3, 1), usage(5, 2), usage(13, 3)
    primary = ScriptedModel(
        [
            [UsageReported(usage(1, 0), final=False), UsageReported(partial_1, final=False), Await(transient)],
            [UsageReported(partial_2, final=False), Await(unavailable)],
        ],
        identity=ModelIdentity(id="main-route", provider="Scripted"),
    )
    backup = ScriptedModel(
        [[UsageReported(usage(11, 0), final=False), *answer("backup", final)]],
        identity=ModelIdentity(id="backup-route", provider="Scripted"),
    )
    backup_provider = pipeline_provider(backup)
    provider = WrappedProvider(
        pipeline_provider(primary),
        partial(
            fallback_stream,
            primary=ChainModel("primary", None, lambda: primary, "provider-call-ids-primary"),
            chain=[ChainModel("backup", None, lambda: backup_provider, "provider-call-ids-backup")],
        ),
    )

    turn = await complete(provider, _request(calls))
    metrics = RunMetrics()
    count_turn_usage(metrics, turn, provider.identity)

    assert len({call.provider_attempt_id for call in calls}) == 3
    assert [(call.model_id, call.outcome, call.tokens) for call in calls] == [
        ("main-route", "failed", partial_1.tokens),
        ("main-route", "failed", partial_2.tokens),
        ("backup-route", "completed", final.tokens),
    ]
    assert metrics.tokens == partial_1.tokens + partial_2.tokens + final.tokens
    assert metrics.details is not None
    assert [(entry.id, entry.tokens) for entry in metrics.details["model"]] == [
        ("main-route", partial_1.tokens + partial_2.tokens),
        ("backup-route", final.tokens),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["eof", "close", "cancel"])
async def test_interrupted_attempt_keeps_its_pre_yield_usage_snapshot(ending: str) -> None:
    """Closing or cancelling the outermost stream finalizes the underlying dispatch before returning."""
    calls: list[ProviderCall] = []
    waiting = asyncio.Event()

    async def block() -> None:
        waiting.set()
        await asyncio.Future[None]()

    report = usage(3, 1)
    original_tokens = report.tokens
    event = UsageReported(report, final=False)
    provider = pipeline_provider(ScriptedModel([[event, Await(block)] if ending == "cancel" else [event]]))
    request = replace(_request(calls), overrides=RequestOverrides(transient_retries="caller"))
    events = provider.stream(request)

    async def pull_next() -> None:
        await anext(events)

    async with closing_async_stream(events):
        assert await anext(events) == event
        report.tokens = TokenCounts(input_tokens=99)
        if ending == "eof":
            with pytest.raises(ProviderUnavailable, match="ended without completing"):
                await anext(events)
        elif ending == "cancel":
            async with asyncio.TaskGroup() as tasks:
                task = tasks.create_task(pull_next())
                await asyncio.wait_for(waiting.wait(), timeout=5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert len(calls) == 1

    [call] = calls
    assert (call.outcome, call.tokens) == ("interrupted", original_tokens)


@pytest.mark.asyncio
async def test_synthetic_turn_has_no_provider_attempt(tmp_path: Path) -> None:
    """A local synthetic model completes a turn but never dispatches a request."""
    calls: list[ProviderCall] = []
    model = SyntheticProvider(
        identity=ModelIdentity(id="synthetic", provider="Synthetic"),
        capabilities=Capabilities(),
        settings=SyntheticSettings(chars_per_second=0),
    )
    with capture_logs() as logs:
        await complete(pipeline_provider(model, log_dir=tmp_path), _request(calls))

    assert not calls
    assert not list(tmp_path.rglob("*.jsonl"))
    assert all("provider_attempt_id" not in entry for entry in logs)


def test_provider_call_codec_ignores_unknown_fields_but_not_malformed_known_values() -> None:
    """Read usable attempt detail without exposing unmodeled fields or coercing invalid data."""
    call = ProviderCall(
        provider_attempt_id="one",
        provider="Scripted",
        started_at=1.5,
        duration_ms=0.0,
        outcome="failed",
        tokens=TokenCounts(input_tokens=7),
        time_to_first_token_ms=0.0,
    )
    payload = call.to_dict() | {"body": "private", "tokens": {"input_tokens": 7, "future_counter": 1}}
    assert not {"cost_usd", "cost_unknown", "node_name"} & payload.keys()
    assert ProviderCall.from_dict(payload) == call
    assert ProviderCall.from_dict(payload | {"cost_unknown": False}) == call
    unknown = replace(call, cost_unknown=True)
    assert unknown.to_dict()["cost_unknown"] is True
    assert ProviderCall.from_dict(unknown.to_dict()) == unknown
    priced = ProviderCall.from_dict(payload | {"cost_usd": 0, "node_name": "review"})
    assert priced is not None
    assert isinstance(priced.cost_usd, float)
    assert priced.cost_usd == 0
    assert priced.to_dict()["node_name"] == "review"
    assert ProviderCall.from_dict(priced.to_dict()) == priced
    for invalid in (
        {},
        payload | {"duration_ms": True},
        payload | {"duration_ms": 10**400},
        payload | {"started_at": float("nan")},
        payload | {"outcome": "unknown"},
        payload | {"run_id": []},
        payload | {"node_name": 1},
        *(payload | {"cost_unknown": value} for value in (None, 1, "true")),
        *(payload | {"cost_usd": cost} for cost in (True, -1, float("nan"), float("inf"), 10**400, "0.1")),
        payload | {"tokens": {"input_tokens": True}},
    ):
        assert ProviderCall.from_dict(invalid) is None
