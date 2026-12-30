"""The bounded judgment client validates the exact System One participation contract."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import ssl
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import certifi
import httpx
import pytest

import mindroom.judgment.client as client_module
import mindroom.judgment.execution as execution_module
from mindroom.judgment.client import (
    _MAX_RESPONSE_BYTES,
    InvalidJudgmentResponseError,
    JudgmentClient,
    JudgmentWire,
    _accept_probability,
    _parse_json,
)
from mindroom.judgment.execution import JudgmentCapacity
from mindroom.judgment.openai_decisions import OPENAI_DECISIONS
from mindroom.judgment.state import (
    MAX_BATCH_REQUEST_BYTES,
    ChoiceQuestion,
    JudgmentMessage,
    JudgmentQuestion,
    JudgmentRequest,
    build_batch_request,
    build_judgment_request,
)
from mindroom.judgment.typesafe import _ENDPOINT, _PINNED_MODEL, SYSTEM_ONE
from mindroom.model_defaults import OPENAI_DECISIONS_MODEL
from mindroom.outbound_http.pool import runtime_http_pool
from mindroom.participation.gate import PARTICIPATION_QUESTION

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.judgment.answers import JudgmentResponse
    from mindroom.judgment.client import WireAnswer


pytestmark = pytest.mark.asyncio


def _request() -> JudgmentRequest:
    return build_judgment_request(
        PARTICIPATION_QUESTION,
        (JudgmentMessage("user", "How do I install the package?"),),
        instructions="Offer technical help.",
    )


def _response_body(
    *,
    probability: object = 0.8,
    model: str = _PINNED_MODEL,
) -> bytes:
    return json.dumps(
        {
            "model": model,
            "answers": {"participation": {"type": "noul", "noul": probability}},
            "usage": {"input_tokens": 123, "output_tokens": 7},
        },
        allow_nan=True,
        separators=(",", ":"),
    ).encode()


def _decode(body: bytes) -> JudgmentResponse[bool]:
    return _accept_probability(SYSTEM_ONE.decode_probabilities(_parse_json(body), ("participation",)), 0.8)


async def test_client_posts_exact_contract_and_retains_probability() -> None:
    """Changing the endpoint, auth, request schema, or probability must fail."""
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=_response_body(probability=0.731234))

    client = JudgmentClient(
        api_key="test-secret",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(respond),
    )
    result = await client.judge(_request(), owner="turn-1", allow_network=True)

    assert result.failure is None
    assert result.decision is not None
    assert result.probability == 0.731234
    assert result.model_id == _PINNED_MODEL
    assert result.input_tokens == 123
    assert result.output_tokens == 7
    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert str(seen[0].url) == _ENDPOINT
    assert seen[0].headers["authorization"] == "Bearer test-secret"
    assert json.loads(seen[0].content)["state"] == json.loads(_request().body or b"")["state"]


async def test_default_judgments_share_connections_not_their_deadlines(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fresh evaluators share a pool even with a CA override, but keep separate HTTP timeouts."""
    monkeypatch.setenv("SSL_CERT_FILE", "/unused-judgment-ca.pem")
    seen: list[tuple[httpx.AsyncHTTPTransport, float]] = []

    async def respond(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        seen.append((transport, request.extensions["timeout"]["read"]))
        return httpx.Response(200, content=_response_body())

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    async with runtime_http_pool.connections():
        for seconds in (1.5, 2.5):
            client = JudgmentClient(api_key="test", wire=SYSTEM_ONE, timeout_seconds=seconds)
            assert (await client.judge(_request(), owner="turn", allow_network=True)).failure is None
        assert seen[0][0] is seen[1][0]
    assert [timeout for _, timeout in seen] == [1.5, 2.5]


async def test_judgments_ignore_the_matrix_ca_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Judgment connections use certifi, not the CA file or proxies configured for other services."""
    roots = ssl.create_default_context(cafile=certifi.where()).get_ca_certs(binary_form=True)
    ca_file = tmp_path / "matrix-ca.pem"
    ca_file.write_text(ssl.DER_cert_to_PEM_cert(roots[0]))
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    create_client = Mock(wraps=httpx.AsyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    async def respond(_transport: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_response_body())

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    async with runtime_http_pool.connections():
        client = JudgmentClient(api_key="synthetic", wire=SYSTEM_ONE)
        assert (await client.judge(_request(), owner="turn", allow_network=True)).failure is None

    options = create_client.call_args.kwargs
    assert options["trust_env"] is False
    assert set(options["verify"].get_ca_certs(binary_form=True)) == set(roots)


@pytest.mark.parametrize("probability", [0.0, 0.8, 1.0, True, -0.1, 1.1, "0.9", None, float("nan"), float("inf")])
async def test_participation_client_validates_noul_and_network_opt_in(probability: object) -> None:
    """A malformed Noul must not approve participation or bypass network opt-in."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=json.dumps(
                {
                    "model": _PINNED_MODEL,
                    "answers": {"participation": {"type": "noul", "noul": probability}},
                    "usage": {"input_tokens": 100, "output_tokens": 1},
                },
            ).encode(),
        )

    client = JudgmentClient(api_key="test-secret", wire=SYSTEM_ONE, transport=httpx.MockTransport(respond))
    request = build_judgment_request(
        PARTICIPATION_QUESTION,
        (JudgmentMessage("user", "Any thoughts?"),),
        instructions="",
    )
    refused = await client.judge(request, owner="agent")
    assert refused.failure == "network_disabled"
    assert not requests
    result = await client.judge(request, owner="agent", allow_network=True)
    assert len(requests) == 1
    assert json.loads(requests[0].content)["state"] == json.loads(request.body)["state"]
    assert requests[0].headers["authorization"] == "Bearer test-secret"
    if type(probability) is float and 0 <= probability <= 1:
        assert result.decision is not None
        assert result.probability == probability
        assert result.failure is None
    else:
        assert result.decision is None
        assert result.failure == "invalid_response"


async def test_client_requires_explicit_network_opt_in() -> None:
    """A caller omission must never send externally."""
    calls = 0

    def refuse(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        msg = "transport must not run"
        raise AssertionError(msg)

    client = JudgmentClient(api_key="secret", wire=SYSTEM_ONE, transport=httpx.MockTransport(refuse))
    result = await client.judge(_request(), owner="turn-1")

    assert result.failure == "network_disabled"
    assert result.decision is None
    assert calls == 0


async def test_incomplete_state_never_reaches_transport() -> None:
    """Incomplete state must fail closed even when the caller enables transport."""
    incomplete = build_judgment_request(
        PARTICIPATION_QUESTION,
        (JudgmentMessage("user", "token=sk-secret"),),
        instructions="",
    )
    client = JudgmentClient(
        api_key="secret",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(lambda _: pytest.fail("transport must not run")),
    )

    result = await client.judge(incomplete, owner="turn-1", allow_network=True)

    assert result.failure == "incomplete_state"
    assert result.decision is None


@pytest.mark.parametrize("body", [b"x" * 16_001, b"{}"])
async def test_client_rejects_requests_not_issued_by_the_bounded_builder(body: bytes) -> None:
    """Forged or mutated request bytes must not bypass the state builder at the network boundary."""
    forged = replace(_request(), body=body, state_bytes=len(body))
    client = JudgmentClient(
        api_key="secret",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(lambda _: pytest.fail("transport must not run")),
    )

    result = await client.judge(forged, owner="turn-1", allow_network=True)

    assert result.failure == "invalid_request"
    assert result.decision is None


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            b'{"model":"jev-1.13.0","model":"jev-1.13.0","answers":{},"usage":{}}',
            "duplicate",
        ),
        (_response_body(probability=True), "probability"),
        (_response_body(probability=float("nan")), "number"),
        (_response_body(probability=1.1), "range"),
        (_response_body(probability=-0.1), "range"),
        (_response_body(model="jev-9.0.0"), "model"),
        (b"not-json", "JSON"),
    ],
)
async def test_decode_response_rejects_malformed_numbers_and_model_drift(body: bytes, match: str) -> None:
    """Malformed provider output must never be normalized into an accepted decision."""
    with pytest.raises(InvalidJudgmentResponseError, match=match):
        _decode(body)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.update({"extra": None}),
        lambda payload: payload["answers"].update({"other_question": payload["answers"].pop("participation")}),
        lambda payload: payload["answers"]["participation"].update({"type": "choice"}),
        lambda payload: payload["answers"]["participation"].pop("noul"),
        lambda payload: payload["answers"]["participation"].update({"extra": None}),
        lambda payload: payload["usage"].update({"input_tokens": -1}),
        lambda payload: payload["usage"].update({"output_tokens": True}),
    ],
)
async def test_decode_response_rejects_schema_drift(mutate: Callable[[dict[str, Any]], None]) -> None:
    """Extra, missing, or mistyped contract fields must remain visible as invalid fixtures."""
    payload = json.loads(_response_body())
    mutate(payload)

    with pytest.raises(InvalidJudgmentResponseError):
        _decode(json.dumps(payload).encode())


@pytest.mark.parametrize(
    ("failure_source", "failure", "retryable"),
    [
        (401, "http_error", False),
        (408, "http_error", True),
        (409, "http_error", True),
        (429, "rate_limited", True),
        (503, "http_error", True),
        (529, "rate_limited", True),
        (httpx.ReadError, "transport_error", True),
        (httpx.ReadTimeout, "timeout", True),
    ],
)
async def test_http_failures_report_retryability_without_retrying_or_leaking_secrets(
    caplog: pytest.LogCaptureFixture,
    failure_source: int | type[httpx.RequestError],
    failure: str,
    *,
    retryable: bool,
) -> None:
    """Expose enough to decide whether to retry, but never client-side retry or leak response bodies or keys."""
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if not isinstance(failure_source, int):
            msg = "secret-response-body"
            raise failure_source(msg, request=request)
        return httpx.Response(failure_source, text="secret-response-body")

    client = JudgmentClient(
        api_key="secret-api-key",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(respond),
    )
    result = await client.judge(_request(), owner="turn-1", allow_network=True)

    assert (result.failure, result.retryable) == (failure, retryable)
    assert calls == 1
    assert "secret-api-key" not in caplog.text
    assert "secret-response-body" not in caplog.text


async def test_model_drift_has_a_distinct_closed_failure() -> None:
    """A new provider version must be visible to the caller instead of looking generically malformed."""
    client = JudgmentClient(
        api_key="secret",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, content=_response_body(model="jev-1.14.0")),
        ),
    )

    result = await client.judge(_request(), owner="turn-1", allow_network=True)

    assert (result.failure, result.retryable) == ("model_drift", False)
    assert result.decision is None


async def test_total_deadline_includes_the_response_wait() -> None:
    """A stalled transport must release its caller inside the total configured budget."""

    async def respond(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, content=_response_body())

    client = JudgmentClient(
        api_key="secret",
        wire=SYSTEM_ONE,
        timeout_seconds=0.01,
        transport=httpx.MockTransport(respond),
    )

    async with asyncio.timeout(0.5):
        result = await client.judge(_request(), owner="turn-1", allow_network=True)

    assert (result.failure, result.retryable) == ("timeout", True)


class _OneChunkStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes) -> None:
        self.body = body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body


async def test_decoded_response_body_is_bounded_while_streaming() -> None:
    """A compressed response must not expand past the 64 KiB response budget."""
    expanded = b" " * (_MAX_RESPONSE_BYTES + 1)

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-encoding": "gzip"},
            stream=_OneChunkStream(gzip.compress(expanded)),
        )

    client = JudgmentClient(
        api_key="secret",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(respond),
    )
    result = await client.judge(_request(), owner="turn-1", allow_network=True)

    assert result.failure == "response_too_large"


async def test_shared_capacity_rejects_globally_and_per_owner_without_waiting() -> None:
    """Separate clients must not create separate global or owner wait queues."""
    capacity = JudgmentCapacity(max_concurrent=2, max_per_owner=1)
    first_entered = asyncio.Event()
    globally_full = asyncio.Event()
    release = asyncio.Event()
    active = 0

    async def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal active
        active += 1
        if active == 1:
            first_entered.set()
        if active == 2:
            globally_full.set()
        await release.wait()
        return httpx.Response(200, content=_response_body())

    transport = httpx.MockTransport(respond)
    first_client = JudgmentClient(api_key="secret", wire=SYSTEM_ONE, transport=transport, capacity=capacity)
    second_client = JudgmentClient(api_key="secret", wire=SYSTEM_ONE, transport=transport, capacity=capacity)
    first = asyncio.create_task(first_client.judge(_request(), owner="owner-a", allow_network=True))
    await first_entered.wait()
    same_owner = await second_client.judge(_request(), owner="owner-a", allow_network=True)
    second = asyncio.create_task(second_client.judge(_request(), owner="owner-b", allow_network=True))
    await globally_full.wait()
    rejected_globally = await first_client.judge(_request(), owner="owner-c", allow_network=True)
    release.set()
    completed = await asyncio.gather(first, second)

    assert (same_owner.failure, same_owner.retryable) == ("capacity_exhausted", True)
    assert (rejected_globally.failure, rejected_globally.retryable) == ("capacity_exhausted", True)
    assert all(result.failure is None for result in completed)


async def test_cancellation_propagates_and_releases_capacity() -> None:
    """Cancelling one request must not fabricate a result or strand its shared slot."""
    capacity = JudgmentCapacity(max_concurrent=1, max_per_owner=1)
    entered = asyncio.Event()
    calls = 0

    async def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await asyncio.Event().wait()
        return httpx.Response(200, content=_response_body())

    client = JudgmentClient(
        api_key="secret",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(respond),
        capacity=capacity,
    )
    cancelled = asyncio.create_task(client.judge(_request(), owner="turn-1", allow_network=True))
    await entered.wait()
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    recovered = await client.judge(_request(), owner="turn-2", allow_network=True)

    assert recovered.failure is None
    assert calls == 2


@pytest.mark.parametrize(
    "body",
    [
        _response_body(probability=10**400),
        b'{"n":' + b"1" * 5_000 + b"}",
        b"[" * 20_000 + b"0" + b"]" * 20_000,
    ],
    ids=["huge_probability", "integer_digit_limit", "deep_nesting"],
)
async def test_adversarial_json_returns_invalid_response(body: bytes) -> None:
    """Parser recursion/digit limits and integer overflow remain closed failures."""
    client = JudgmentClient(
        api_key="synthetic",
        wire=SYSTEM_ONE,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body)),
    )
    result = await client.judge(_request(), owner="test", allow_network=True)
    assert result.failure == "invalid_response"
    assert result.decision is None


async def test_synchronous_decode_overrun_cannot_return_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-yielding decoder still has to satisfy the total wall-time budget."""
    clock = [0.0]
    original = client_module._accept_probability

    def slow_accept(wire_answer: WireAnswer[tuple[float | None, ...]], threshold: float) -> JudgmentResponse[bool]:
        response = original(wire_answer, threshold)
        clock[0] = 2.0
        return response

    monkeypatch.setattr(execution_module, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(client_module, "_accept_probability", slow_accept)
    client = JudgmentClient(
        api_key="synthetic",
        wire=SYSTEM_ONE,
        timeout_seconds=0.5,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=_response_body())),
    )
    result = await client.judge(_request(), owner="test", allow_network=True)
    assert (result.failure, result.retryable) == ("timeout", True)
    assert result.decision is None


_GOLDEN_QUESTION = JudgmentQuestion(
    id="golden",
    instructions="Is the request routine?",
    when_true="Routine.",
    when_false="Not routine.",
)
_GOLDEN_CHOICE = ChoiceQuestion(id="pick", instructions="Pick one.", options=(("a", "First"), ("b", "Second")))


@pytest.mark.parametrize(
    ("question", "canonical", "typesafe", "openai"),
    [
        (
            _GOLDEN_QUESTION,
            "6199ef5277830e12a8ea529be987d3e6336e7aaa405deb350882c7d48531aae6",
            "616323133ad339a88abda1f8482efa6ca3845f8da7c9d5cd05a28d01bf4eb70e",
            "7ba3c12c1e987b0f9497832750a78f75431bbf9c7b144179417c2953bb050087",
        ),
        (
            _GOLDEN_CHOICE,
            "e7e5aad083e5a660c1b828ae10f0c6c2c3c3bc21bb719415618be181a5f8a49a",
            "b81a9cb276cb0f220cc3a8d8ea29d7f4785504cb14ca2481a24cf2ca9c453daa",
            "33be626ced0a51024c43d517e8509af82df904228636952f917a46a211850535",
        ),
    ],
    ids=["predicate", "choice"],
)
async def test_single_question_request_bytes_unchanged(
    question: JudgmentQuestion | ChoiceQuestion,
    canonical: str,
    typesafe: str,
    openai: str,
) -> None:
    """Single-question users keep the exact canonical and posted bytes they had before batching."""
    request = build_judgment_request(
        question,
        (JudgmentMessage("user", 'Hi <msg from="@x:y">there</msg> é'), JudgmentMessage("assistant", "Hello.")),
        instructions="Judge it.",
        agent_ids=("@x:y",),
    )
    assert request.request_hash == canonical
    for wire, expected in ((SYSTEM_ONE, typesafe), (OPENAI_DECISIONS, openai)):
        seen: list[bytes] = []

        def respond(outbound: httpx.Request, seen: list[bytes] = seen) -> httpx.Response:
            seen.append(outbound.content)
            return httpx.Response(500)

        client = JudgmentClient(api_key="k", wire=wire, transport=httpx.MockTransport(respond))
        judge = client.judge_choice if isinstance(question, ChoiceQuestion) else client.judge
        await judge(request, owner="golden", allow_network=True)
        assert [hashlib.sha256(body).hexdigest() for body in seen] == [expected]


def _batch_request(
    count: int = 3,
    text: str = "Passage.",
    *,
    message: str = "How do I install the package?",
    guidance: str = "",
) -> JudgmentRequest:
    questions = tuple(
        JudgmentQuestion(
            id=f"c{index}",
            instructions=f"Does this passage help? {text}",
            when_true="Relevant.",
            when_false="Irrelevant.",
        )
        for index in range(count)
    )
    return build_batch_request(questions, message, instructions=guidance)


def _batch_body(wire: JudgmentWire, answers: list[tuple[str, float]]) -> bytes:
    if wire is SYSTEM_ONE:
        # The answer map is written by hand, so a name given twice stays a duplicate key instead of collapsing.
        entries = ",".join(
            f"{json.dumps(name)}:{json.dumps({'type': 'noul', 'noul': value})}" for name, value in answers
        )
        usage = json.dumps({"input_tokens": 90, "output_tokens": 0})
        return f'{{"model":{json.dumps(_PINNED_MODEL)},"answers":{{{entries}}},"usage":{usage}}}'.encode()
    return json.dumps(
        {
            "model": OPENAI_DECISIONS_MODEL,
            "answers": [{"type": "predicate", "name": name, "probability": value} for name, value in answers],
            "usage": {"input_tokens": 90, "output_tokens": 0},
        },
    ).encode()


def _batch_client(wire: JudgmentWire, body: bytes, seen: list[httpx.Request] | None = None) -> JudgmentClient:
    def respond(outbound: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(outbound)
        return httpx.Response(200, content=body)

    return JudgmentClient(api_key="k", wire=wire, transport=httpx.MockTransport(respond))


async def test_batch_decodes_in_question_order() -> None:
    """System One answers arrive as a map, so each probability is read by its question id."""
    seen: list[httpx.Request] = []
    body = _batch_body(SYSTEM_ONE, [("c2", 0.75), ("c0", 0.25), ("c1", 0.5)])
    result = await _batch_client(SYSTEM_ONE, body, seen).judge_many(
        _batch_request(),
        owner="rerank",
        allow_network=True,
    )

    assert result.failure is None
    assert result.decision == (0.25, 0.5, 0.75)
    assert (result.model_id, result.input_tokens) == (_PINNED_MODEL, 90)
    posted = json.loads(seen[0].content)
    assert list(posted["questions"]) == ["c0", "c1", "c2"]
    assert {question["type"] for question in posted["questions"].values()} == {"noul"}
    assert posted["state"] == {"conversation": [{"role": "user", "text": "How do I install the package?"}]}


@pytest.mark.parametrize("wire", [SYSTEM_ONE, OPENAI_DECISIONS], ids=["typesafe", "openai"])
@pytest.mark.parametrize(
    "names",
    [["c0", "c2"], ["c0", "c1", "c2", "c3"], ["c0", "c0", "c1", "c2"], ["c0", "c1", "other"]],
    ids=["missing", "extra", "duplicate", "unknown"],
)
async def test_batch_missing_or_extra_answer_is_invalid_response(wire: JudgmentWire, names: list[str]) -> None:
    """A batch answer set that is not exactly the requested questions never yields scores."""
    body = _batch_body(wire, [(name, 0.5) for name in names])
    assert body.count(b'"c0"') == names.count("c0")
    result = await _batch_client(wire, body).judge_many(_batch_request(), owner="rerank", allow_network=True)
    assert result.failure == "invalid_response"
    assert result.decision is None


async def test_judge_many_accepts_batch_sized_requests() -> None:
    """A batch above the single-question byte limit still reaches the provider."""
    request = _batch_request(count=10, text="The package installs with pip. " * 60)
    assert request.complete
    assert request.state_bytes > 16_000
    body = _batch_body(SYSTEM_ONE, [(f"c{index}", 0.5) for index in range(10)])
    result = await _batch_client(SYSTEM_ONE, body).judge_many(request, owner="rerank", allow_network=True)
    assert result.failure is None
    assert result.decision == (0.5,) * 10


async def test_judge_refuses_a_batch_request() -> None:
    """A single boolean judgment cannot silently read one question of a batch."""
    body = _batch_body(SYSTEM_ONE, [("c0", 0.9)])
    result = await _batch_client(SYSTEM_ONE, body).judge(_batch_request(count=1), owner="rerank", allow_network=True)
    assert result.failure == "invalid_request"


@pytest.mark.parametrize("wire", [SYSTEM_ONE, OPENAI_DECISIONS], ids=["typesafe", "openai"])
@pytest.mark.parametrize(
    "request_",
    [
        _batch_request(60, ("The garage is open late. " * 100)[:1898], message="Where do I park?"),
        _batch_request(30, "Short passage.", message="Where do I park?", guidance="Judge relevance. " * 300),
    ],
    ids=["just-under-canonical-cap", "repeated-guidance"],
)
async def test_batch_over_the_cap_after_wire_encoding_never_posts(
    wire: JudgmentWire,
    request_: JudgmentRequest,
) -> None:
    """The cap bounds the bytes a provider receives, so a canonical batch that grows past it stays local."""
    assert request_.complete
    assert request_.state_bytes <= MAX_BATCH_REQUEST_BYTES
    seen: list[httpx.Request] = []
    client = _batch_client(wire, b"{}", seen)
    assert not client.batch_fits(request_)
    result = await client.judge_many(request_, owner="rerank", allow_network=True)
    assert result.failure == "incomplete_state"
    assert seen == []


@pytest.mark.parametrize("wire", [SYSTEM_ONE, OPENAI_DECISIONS], ids=["typesafe", "openai"])
async def test_batch_fits_accepts_batches_within_the_wire_cap(wire: JudgmentWire) -> None:
    """A batch whose encoded body fits passes the check; single and incomplete requests never do."""
    client = _batch_client(wire, b"{}")
    assert client.batch_fits(_batch_request())
    assert not client.batch_fits(_request())
    assert not client.batch_fits(build_batch_request((), "Where do I park?", instructions=""))
