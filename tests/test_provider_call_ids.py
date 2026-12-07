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
from mindroom.providers.pipeline import request_log_retention
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.providers.synthetic_adapter import SyntheticProvider, SyntheticSettings
from mindroom.tool_system.context_bound_streams import closing_async_stream
from tests.fakes.scripted_model import Await, ScriptedModel, answer, usage
from tests.providers.family_support import FAMILIES
from tests.providers.golden_support import Wire, pipeline_provider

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


def test_request_log_payload_policy_defaults_to_enabled_and_survives_replacement() -> None:
    """The local persistence policy follows request copies, including tool-free and tail projections."""
    request = ModelRequest(messages=[Message(id="tail", role="user", content="hello")], log_payloads=False)
    assert ModelRequest(messages=[]).log_payloads is True
    assert replace(request, fallback_model="backup").log_payloads is False
    assert request.without_tools().log_payloads is False
    assert replace(request, optional_tail_id="tail").without_optional_tail().log_payloads is False


@pytest.mark.asyncio
@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("log_payloads", [None, True, False], ids=["omitted", "enabled", "disabled"])
async def test_attempt_id_is_shared_by_sink_usage_and_optional_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    debug: bool,
    log_payloads: bool | None,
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

    report = usage(40, 9)
    family = FAMILIES["openai_chat"]
    wire = Wire(lambda _request: family.reply())
    model = family.adapter(tmp_path, wire)
    provider = pipeline_provider(model, log_dir=tmp_path if debug else None)
    request = replace(_request(calls), on_send=observe)
    if log_payloads is not None:
        request = replace(request, log_payloads=log_payloads)
    unobserved = replace(request, provider_call_sink=None)
    assert request == unobserved
    assert repr(request) == repr(unobserved)
    assert provider.context_key(request) == provider.context_key(unobserved)

    with capture_logs() as logs:
        await complete(provider, request)

    [call] = calls
    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    assert UUID(call.provider_attempt_id).hex == call.provider_attempt_id == usage_log["provider_attempt_id"]
    assert (call.provider, call.model_name, call.model_id) == (model.identity.provider, "default", model.identity.id)
    assert (call.run_id, call.parent_run_id, call.workflow_run_id) == ("run", "parent", "workflow")
    assert (call.started_at, call.time_to_first_token_ms, call.duration_ms) == (started_at, 125.0, 500.0)
    assert (call.outcome, call.tokens) == ("completed", report.tokens)
    assert len(sent) == 1
    assert wire.body() == sent[0]
    assert "log_payloads" not in wire.body()
    assert wire.body()["messages"] == [{"role": "user", "content": "hello"}]
    log_files = list(tmp_path.rglob("*.jsonl"))
    if debug and log_payloads is not False:
        [log_file] = log_files
        request_record, response_record = (json.loads(line) for line in log_file.read_text().splitlines())
        assert request_record["request_log_id"] == response_record["request_log_id"] == call.provider_attempt_id
        assert request_record["body"] == sent[0]
    else:
        assert not log_files


@pytest.mark.asyncio
async def test_reused_provider_keeps_payload_policy_request_local(tmp_path: Path) -> None:
    """Toggling copies never changes the base request or another call's persisted records or wire body."""
    family = FAMILIES["openai_chat"]
    wire = Wire(lambda _request: family.reply())
    provider = pipeline_provider(family.adapter(tmp_path, wire), log_dir=tmp_path)
    calls: list[ProviderCall] = []
    request = _request(calls)
    for enabled in (False, True, False, True):
        await complete(provider, replace(request, log_payloads=enabled))
    await complete(provider, request)

    [path] = tmp_path.rglob("*.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["request_log_id"] for record in records] == [
        calls[index].provider_attempt_id for index in (1, 3, 4) for _ in range(2)
    ]
    assert [record.get("record", "request") for record in records] == ["request", "response"] * 3
    assert all(wire.body(index) == wire.body(0) for index in range(5))
    assert request.log_payloads is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    ["json_safe", "_daily_log_path", "schedule_request_log_maintenance", "acquire_active_log_path"],
)
async def test_disabled_payload_logging_skips_serialization_paths_and_retention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    """No request-log preparation is entered, even with configured logging enabled."""
    entered: list[str] = []

    def unexpected(*_args: object, **_kwargs: object) -> None:
        entered.append(boundary)
        pytest.fail(f"opted-out request entered {boundary}")

    owner = request_log_stage if boundary in {"json_safe", "_daily_log_path"} else request_log_retention
    monkeypatch.setattr(owner, boundary, unexpected)
    provider = pipeline_provider(ScriptedModel([answer("ok", usage(3, 1))]), log_dir=tmp_path)
    assert (await complete(provider, ModelRequest(messages=[], log_payloads=False))).content == "ok"
    assert not entered
    assert not list(tmp_path.rglob("*.jsonl"))


@pytest.mark.asyncio
async def test_disabled_payload_logging_finalizes_replacement_dispatches(tmp_path: Path) -> None:
    """Two sends inside one adapter stream keep callbacks and distinct attempts without any JSONL records."""
    calls: list[ProviderCall] = []
    sent: list[Mapping[str, object]] = []

    async def observe(body: Mapping[str, object]) -> None:
        sent.append(body)

    async def redispatch() -> None:
        await model.requests[-1].on_send(sent[-1])

    first, second = usage(3, 1), usage(5, 2)
    model = ScriptedModel([[UsageReported(first), Await(redispatch), *answer("ok", second)]])
    provider = pipeline_provider(model, log_dir=tmp_path)
    request = replace(_request(calls), on_send=observe, log_payloads=False)
    with capture_logs() as logs:
        assert (await complete(provider, request)).content == "ok"

    assert len(sent) == 2
    assert [(call.outcome, call.tokens) for call in calls] == [
        ("interrupted", first.tokens),
        ("completed", second.tokens),
    ]
    assert len({call.provider_attempt_id for call in calls}) == 2
    assert [entry["provider_attempt_id"] for entry in logs if entry["event"] == "LLM usage"] == [
        call.provider_attempt_id for call in calls
    ]
    assert not list(tmp_path.rglob("*.jsonl"))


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
@pytest.mark.parametrize("log_payloads", [True, False])
async def test_retry_and_fallback_keep_three_unmerged_records_and_the_same_run_totals(
    tmp_path: Path,
    log_payloads: bool,
) -> None:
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
    backup_provider = pipeline_provider(backup, log_dir=tmp_path)
    provider = WrappedProvider(
        pipeline_provider(primary, log_dir=tmp_path),
        partial(
            fallback_stream,
            model_name="primary",
            cooldown_key="provider-call-ids-primary",
            chain=[ChainModel("backup", None, lambda: backup_provider, "provider-call-ids-backup")],
        ),
    )

    turn = await complete(provider, replace(_request(calls), log_payloads=log_payloads))
    metrics = RunMetrics()
    count_turn_usage(metrics, turn, provider.identity)

    assert len({call.provider_attempt_id for call in calls}) == 3
    assert all(request.log_payloads is log_payloads for request in [*primary.requests, *backup.requests])
    paths = list(tmp_path.rglob("*.jsonl"))
    if log_payloads:
        [path] = paths
        assert len(path.read_text().splitlines()) == 6
    else:
        assert not paths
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
@pytest.mark.parametrize("log_payloads", [True, False])
async def test_interrupted_attempt_keeps_its_pre_yield_usage_snapshot(
    tmp_path: Path,
    ending: str,
    log_payloads: bool,
) -> None:
    """Closing or cancelling the outermost stream finalizes the underlying dispatch before returning."""
    calls: list[ProviderCall] = []
    waiting = asyncio.Event()

    async def block() -> None:
        waiting.set()
        await asyncio.Future[None]()

    report = usage(3, 1)
    original_tokens = report.tokens
    event = UsageReported(report, final=False)
    provider = pipeline_provider(
        ScriptedModel([[event, Await(block)] if ending == "cancel" else [event]]),
        log_dir=tmp_path,
    )
    request = replace(
        _request(calls),
        overrides=RequestOverrides(transient_retries="caller"),
        log_payloads=log_payloads,
    )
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
    paths = list(tmp_path.rglob("*.jsonl"))
    if log_payloads:
        [path] = paths
        assert len(path.read_text().splitlines()) == 2
    else:
        assert not paths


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
