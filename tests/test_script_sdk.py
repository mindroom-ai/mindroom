"""Tests for the stdlib-only background-script SDK."""

from __future__ import annotations

import http.client
import io
import json
import urllib.error
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from mindroom import script_sdk
from mindroom.script_runs import transport as gateway_transport
from mindroom.script_runs.launch_contract import MAX_TOKEN_BYTES, digest_arguments
from mindroom.script_runs.transport import ScriptGatewayTransport
from mindroom.script_sdk import MindRoomToolCallError, MindRoomTools

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from urllib.request import Request


def _receipt(
    state: object,
    *,
    result: object | None = None,
    error: object | None = None,
    arguments: dict[str, object] | None = None,
    toolkit_name: str = "website",
    function_name: str = "read_url",
) -> bytes:
    receipt_arguments = {"url": "https://example.org/"} if arguments is None else arguments
    return json.dumps(
        {
            "run_id": "run-1",
            "call_id": "stable-call",
            "toolkit_name": toolkit_name,
            "function_name": function_name,
            "arguments_digest": digest_arguments(receipt_arguments),
            "state": state,
            "created_at": "2026-08-18T00:00:00Z",
            "updated_at": "2026-08-18T00:00:01Z",
            "result": result,
            "error": error,
        },
    ).encode()


def _configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    token_path = tmp_path / "capability"
    token_path.write_text("secret-token\n", encoding="utf-8")
    monkeypatch.setenv("MINDROOM_SCRIPT_GATEWAY_URL", "http://primary:8765/api/script-gateway")
    monkeypatch.setenv("MINDROOM_SCRIPT_RUN_ID", "run-1")
    monkeypatch.setenv("MINDROOM_SCRIPT_TOKEN_PATH", str(token_path))
    monkeypatch.setattr("mindroom.script_sdk.uuid.uuid4", lambda: type("ID", (), {"hex": "stable-call"})())


def test_script_sdk_rejects_nonpositive_poll_interval(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A zero interval must fail explicitly instead of flooding receipt endpoints."""
    _configure(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="poll_interval_seconds must be positive"):
        MindRoomTools(poll_interval_seconds=0)


def test_script_sdk_polls_the_same_accepted_call_id_until_completed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pending polling must retain the POST call ID instead of creating a second logical call."""
    _configure(monkeypatch, tmp_path)
    requests: list[Request] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, **_options: float) -> io.BytesIO:
        requests.append(request)
        if request.method == "POST":
            payload = json.loads(request.data or b"{}")
            assert payload["call_id"] == "stable-call"
            return io.BytesIO(_receipt("pending"))
        assert request.full_url.endswith("/runs/run-1/calls/stable-call")
        return io.BytesIO(_receipt("completed", result={"status": "ok"}))

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    result = MindRoomTools(poll_interval_seconds=0.0001).call(
        "website",
        "read_url",
        url="https://example.org/",
    )

    assert result == {"status": "ok"}
    assert [request.method for request in requests] == ["POST", "GET"]
    assert all(request.headers["Authorization"] == "Bearer secret-token" for request in requests)


def test_argument_digest_encoding_stays_stable_across_versions() -> None:
    """A script adopted across a primary upgrade digests its calls with its own, older SDK.

    Changing this value is a script SDK gateway contract change: bump ``SCRIPT_PROTOCOL_VERSION`` with it.
    """
    arguments: dict[str, object] = {"text": "héllo ✓", "nested": {"z": [1.5, None, True], "a": 10**20}, "count": -3}

    assert digest_arguments(arguments) == "dedbd5720dd68915a037c21e8e520036d4e60d7c139ccdbdf672580300819346"


def test_script_sdk_digests_the_json_wire_argument_representation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Nested integer keys must retain the gateway's post-JSON argument identity."""
    _configure(monkeypatch, tmp_path)
    posted_arguments: dict[str, object] = {}

    def open_request(_self: ScriptGatewayTransport, request: Request, **_options: float) -> io.BytesIO:
        payload = json.loads(request.data or b"{}")
        posted_arguments.update(payload["arguments"])
        return io.BytesIO(
            _receipt(
                "completed",
                result="accepted",
                arguments=payload["arguments"],
            ),
        )

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    result = MindRoomTools(poll_interval_seconds=0.0001).call(
        "website",
        "read_url",
        payload={1: "one", 10: "ten", 2: "two"},
    )

    assert result == "accepted"
    assert posted_arguments == {"payload": {"1": "one", "10": "ten", "2": "two"}}


@pytest.mark.parametrize(
    "invalid_arguments",
    [
        {"payload": {1: "integer", "2": "string"}},
        {"payload": float("nan")},
        {"payload": object()},
        {"payload": "\udcff"},
    ],
)
def test_script_sdk_rejects_invalid_arguments_before_post(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_arguments: dict[str, object],
) -> None:
    """Ambiguous or non-JSON arguments must fail locally without dispatching a call."""
    _configure(monkeypatch, tmp_path)
    requests: list[Request] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, **_options: float) -> io.BytesIO:
        requests.append(request)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    with pytest.raises(MindRoomToolCallError) as exc_info:
        MindRoomTools(poll_interval_seconds=0.0001).call("website", "read_url", **invalid_arguments)

    assert exc_info.value.kind == "invalid_arguments"
    assert exc_info.value.retryable is False
    assert exc_info.value.call_id == "stable-call"
    assert exc_info.value.state == "rejected"
    assert exc_info.value.__cause__ is None
    assert requests == []


@pytest.mark.parametrize("container_kind", ["mapping", "sequence"])
def test_script_sdk_rejects_cyclic_arguments_before_post(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    container_kind: str,
) -> None:
    """Cyclic arguments must use the stable local rejection instead of escaping as recursion errors."""
    _configure(monkeypatch, tmp_path)
    requests: list[Request] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, **_options: float) -> io.BytesIO:
        requests.append(request)
        return io.BytesIO(b"{}")

    if container_kind == "mapping":
        cyclic_mapping: dict[str, object] = {}
        cyclic_mapping["self"] = cyclic_mapping
        cyclic: object = cyclic_mapping
    else:
        cyclic_sequence: list[object] = []
        cyclic_sequence.append(cyclic_sequence)
        cyclic = cyclic_sequence

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    with pytest.raises(MindRoomToolCallError) as exc_info:
        MindRoomTools(poll_interval_seconds=0.0001).call("website", "read_url", payload=cyclic)

    assert exc_info.value.kind == "invalid_arguments"
    assert exc_info.value.retryable is False
    assert exc_info.value.call_id == "stable-call"
    assert exc_info.value.__cause__ is None
    assert requests == []


def _http_error(request: Request, status: int, reason: str, detail: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(request.full_url, status, reason, {}, io.BytesIO(detail))


@pytest.fixture
def retry_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Advance virtual time for retries without patching the process-wide time module."""
    clock = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(seconds: float) -> None:
        clock.now += seconds
        clock.sleeps.append(seconds)

    clock.monotonic, clock.sleep = lambda: clock.now, sleep
    monkeypatch.setattr(gateway_transport, "time", clock)
    monkeypatch.setattr(script_sdk, "time", clock)
    return clock


@pytest.mark.parametrize(
    ("status", "poll", "ambiguous_first", "state", "kind", "message"),
    [
        (None, False, False, "indeterminate", "transport", "TimeoutError (timed out)"),
        (503, False, False, "indeterminate", "gateway_unavailable", "status 503"),
        (429, False, False, "rejected", "rate_limited", "status 429"),
        (429, False, True, "indeterminate", "rate_limited", "status 429"),
        (429, True, False, "indeterminate", "rate_limited", "status 429"),
    ],
)
def test_retry_budget_preserves_call_identity_and_acceptance_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    retry_clock: SimpleNamespace,
    status: int | None,
    poll: bool,
    ambiguous_first: bool,
    state: str,
    kind: str,
    message: str,
) -> None:
    """A prolonged outage stops retries without redriving a new logical call or polluting stdout."""
    _configure(monkeypatch, tmp_path)
    methods: list[str] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        methods.append(request.method)
        if poll and request.method == "POST":
            return io.BytesIO(_receipt("pending"))
        if status is None or (ambiguous_first and len(methods) == 1):
            retry_clock.now += timeout_seconds
            raise urllib.error.URLError(TimeoutError("secret error text"))
        raise _http_error(request, status, "Refused", b'{"detail":"secret error text"}')

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    with pytest.raises(MindRoomToolCallError) as caught:
        MindRoomTools(poll_interval_seconds=1).call("website", "read_url", url="https://example.org/")

    assert (caught.value.state, caught.value.kind, caught.value.retryable, caught.value.call_id) == (
        state,
        kind,
        False,
        "stable-call",
    )
    assert message in str(caught.value)
    assert "secret error text" not in str(caught.value)
    assert methods == ["POST"] + ["GET" if poll else "POST"] * (len(methods) - 1)
    assert retry_clock.now == 300 + poll
    output = capsys.readouterr()
    assert output.out == ""
    assert "secret error text" not in output.err
    assert 1 < len(output.err.splitlines()) <= 5
    assert message in output.err


def test_pending_receipts_reset_the_poll_retry_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    retry_clock: SimpleNamespace,
) -> None:
    """Separate poll outages can last more than five minutes in total without ending the call."""
    _configure(monkeypatch, tmp_path)
    healthy_at = 0.0

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        nonlocal healthy_at
        if request.method == "POST" or retry_clock.now >= healthy_at:
            assert timeout_seconds == 15.0
            healthy_at = retry_clock.now + 170
            return io.BytesIO(_receipt("completed" if healthy_at > 500 else "pending", result="done"))
        raise _http_error(request, 503, "Unavailable", b"")

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    assert MindRoomTools(poll_interval_seconds=0.5).call("website", "read_url", url="https://example.org/") == "done"
    assert retry_clock.now > 300
    assert retry_clock.sleeps[:5] == [0.5, 0.5, 1, 2, 4]


def test_pending_receipts_reset_retry_budget_but_not_warning_cooldown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    retry_clock: SimpleNamespace,
) -> None:
    """Alternating 503s and pending receipts survive past the grace period without spamming stderr."""
    _configure(monkeypatch, tmp_path)
    failed_at: float | None = None
    warned_at: list[float] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        nonlocal failed_at
        assert timeout_seconds == 15.0
        if request.method == "GET":
            if failed_at is None:
                failed_at = retry_clock.now
                raise _http_error(request, 503, "Unavailable", b"")
            if lines := capsys.readouterr().err.splitlines():
                assert len(lines) == 1
                assert lines[0].startswith("Retrying script gateway:")
                warned_at.append(failed_at)
            failed_at = None
        state = "completed" if retry_clock.now >= 310 else "pending"
        return io.BytesIO(_receipt(state, result="done"))

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    assert MindRoomTools(poll_interval_seconds=5).call("website", "read_url", url="https://example.org/") == "done"
    assert retry_clock.now == 310
    assert warned_at == [5, 65, 125, 185, 245, 305]


@pytest.mark.parametrize(
    "first_failure",
    [
        pytest.param(lambda _request: urllib.error.URLError("connection reset"), id="lost-before-dispatch"),
        pytest.param(
            lambda _request: urllib.error.URLError("connection reset after acceptance"),
            id="accepted-response-lost",
        ),
        pytest.param(
            lambda request: _http_error(request, 503, "Service Unavailable", b'{"detail":"temporarily unavailable"}'),
            id="owner-runtime-restarting",
        ),
        pytest.param(
            lambda request: _http_error(request, 429, "Too Many Requests", b'{"detail":"rate limited"}'),
            id="rate-limited",
        ),
        pytest.param(
            lambda _request: http.client.IncompleteRead(b"{", 199),
            id="accepted-response-truncated",
        ),
    ],
)
def test_script_sdk_retries_same_submit_after_a_retryable_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    first_failure: Callable[[Request], Exception],
) -> None:
    """A lost POST, a lost response, a restarting owner runtime, or a 429 replays the same stable call."""
    _configure(monkeypatch, tmp_path)
    methods: list[str] = []
    payloads: list[bytes | None] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, **_options: float) -> io.BytesIO:
        methods.append(request.method)
        payloads.append(request.data)
        if len(methods) == 1:
            raise first_failure(request)
        return io.BytesIO(_receipt("completed", result="accepted earlier"))

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    result = MindRoomTools(poll_interval_seconds=0.0001).call("website", "read_url", url="https://example.org/")

    assert result == "accepted earlier"
    assert methods == ["POST", "POST"]
    assert payloads[0] == payloads[1]


@pytest.mark.parametrize(
    ("receipt_toolkit", "receipt_function", "receipt_arguments"),
    [
        ("other", "read_url", {"url": "https://example.org/"}),
        ("website", "other", {"url": "https://example.org/"}),
        ("website", "read_url", {"url": "https://old.example/"}),
    ],
)
def test_script_sdk_rejects_old_conflicting_receipt_after_ambiguous_submit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    receipt_toolkit: str,
    receipt_function: str,
    receipt_arguments: dict[str, object],
) -> None:
    """Replaying an ambiguous submit cannot consume a different call identity."""
    _configure(monkeypatch, tmp_path)
    methods: list[str] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, **_options: float) -> io.BytesIO:
        methods.append(request.method)
        if len(methods) == 1:
            raise _http_error(request, 503, "Service Unavailable", b'{"detail":"acceptance not yet determined"}')
        return io.BytesIO(
            _receipt(
                "completed",
                result="old result",
                arguments=receipt_arguments,
                toolkit_name=receipt_toolkit,
                function_name=receipt_function,
            ),
        )

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    with pytest.raises(MindRoomToolCallError) as exc_info:
        MindRoomTools(poll_interval_seconds=0.0001).call(
            "website",
            "read_url",
            url="https://example.org/",
        )

    assert exc_info.value.kind == "stable_call_conflict"
    assert exc_info.value.retryable is False
    assert methods == ["POST", "POST"]


def test_script_sdk_raises_stable_terminal_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A terminal broker failure must retain its failure kind and retryability."""
    _configure(monkeypatch, tmp_path)

    def open_request(_self: ScriptGatewayTransport, _request: Request, **_options: float) -> io.BytesIO:
        return io.BytesIO(
            _receipt(
                "failed",
                error={"kind": "capability_revoked", "message": "revoked", "retryable": False},
            ),
        )

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    with pytest.raises(MindRoomToolCallError) as exc_info:
        MindRoomTools(poll_interval_seconds=0.0001).call("website", "read_url", url="https://example.org/")

    assert exc_info.value.kind == "capability_revoked"
    assert exc_info.value.retryable is False
    assert exc_info.value.call_id == "stable-call"
    assert exc_info.value.state == "failed"


def test_script_sdk_raises_typed_approval_denial(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A denied background call is distinguishable from a successful string result."""
    _configure(monkeypatch, tmp_path)

    def open_request(_self: ScriptGatewayTransport, _request: Request, **_options: float) -> io.BytesIO:
        return io.BytesIO(
            _receipt(
                "failed",
                error={"kind": "approval_denied", "message": "Not this time.", "retryable": False},
                arguments={},
            ),
        )

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    with pytest.raises(MindRoomToolCallError) as exc_info:
        MindRoomTools(poll_interval_seconds=0.0001).call("website", "read_url")

    assert exc_info.value.kind == "approval_denied"
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_receipt("declined"), id="removed-state-declined"),
        pytest.param(_receipt("cancelled"), id="removed-state-cancelled"),
        pytest.param(_receipt([]), id="unhashable-state-list"),
        pytest.param(_receipt({}), id="unhashable-state-mapping"),
        pytest.param(b"[]", id="not-an-object"),
        pytest.param(b"not json", id="not-json"),
    ],
)
def test_script_sdk_rejects_invalid_receipts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    body: bytes,
) -> None:
    """Removed call states, malformed states, and non-receipt bodies become one stable non-retryable SDK error."""
    _configure(monkeypatch, tmp_path)

    def open_request(_self: ScriptGatewayTransport, _request: Request, **_options: float) -> io.BytesIO:
        return io.BytesIO(body)

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    with pytest.raises(MindRoomToolCallError) as exc_info:
        MindRoomTools(poll_interval_seconds=0.0001).call("website", "read_url", url="https://example.org/")

    assert exc_info.value.kind == "invalid_response"
    assert exc_info.value.retryable is False
    assert exc_info.value.call_id == "stable-call"


def test_script_sdk_refuses_an_oversized_capability_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A capability file over the token limit is refused before any gateway request."""
    _configure(monkeypatch, tmp_path)
    (tmp_path / "capability").write_text("x" * (MAX_TOKEN_BYTES + 1), encoding="utf-8")

    with pytest.raises(RuntimeError, match="capability token is invalid"):
        MindRoomTools()


@pytest.mark.parametrize(
    ("failures", "state"),
    [
        pytest.param([404], "rejected", id="refused-at-once"),
        pytest.param([429, 404], "rejected", id="refused-after-rate-limit"),
        pytest.param([503, 404], None, id="refused-after-an-attempt-that-may-have-been-accepted"),
    ],
)
def test_script_sdk_marks_a_call_the_gateway_never_accepted_as_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failures: list[int],
    state: str | None,
) -> None:
    """Only a submission refused on every attempt proves the call never ran."""
    _configure(monkeypatch, tmp_path)
    remaining = list(failures)

    def open_request(_self: ScriptGatewayTransport, request: Request, **_options: float) -> io.BytesIO:
        status = remaining.pop(0)
        raise _http_error(request, status, "Refused", b'{"detail":"refused"}')

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    with pytest.raises(MindRoomToolCallError) as exc_info:
        MindRoomTools(poll_interval_seconds=0.0001).call("website", "read_url", url="https://example.org/")

    assert (exc_info.value.kind, exc_info.value.state) == ("request_rejected", state)
    assert remaining == []
