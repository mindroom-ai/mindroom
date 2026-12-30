"""Tests for primary-to-worker background script control requests."""

from __future__ import annotations

import json
import ssl
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import Mock

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from mindroom.outbound_http.error_detail import validation_error_detail
from mindroom.outbound_http.pool import runtime_http_pool
from mindroom.script_runs.wire import (
    SCRIPT_PROTOCOL_VERSION,
    SandboxScriptCancelResponse,
    SandboxScriptRunRequest,
    SandboxScriptRunResponse,
    SandboxScriptStatusRequest,
    SandboxScriptStatusResponse,
    ScriptWorkerError,
    WorkerScriptCancel,
    WorkerScriptStatus,
)
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.workers.models import WorkerHandle, worker_api_endpoint

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

_WORKER_TOKEN = "worker-token"  # noqa: S105
_RUN_ID = f"script-{'a' * 32}"


def _handle(*, token: str | None = _WORKER_TOKEN) -> WorkerHandle:
    return WorkerHandle(
        worker_id="worker-1",
        worker_key="v1:test:shared:scripts",
        endpoint="http://worker.test/api/sandbox-runner/execute",
        auth_token=token,
        status="ready",
        backend_name="test",
        last_used_at=1.0,
        created_at=1.0,
        debug_metadata={"api_root": "http://worker.test/api/sandbox-runner"},
    )


def _client(
    handler: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]],
) -> ScriptWorkerClient:
    return ScriptWorkerClient(transport=httpx.MockTransport(handler))


async def _launch(client: ScriptWorkerClient, **overrides: Any) -> None:  # noqa: ANN401
    arguments: dict[str, Any] = {
        "run_id": _RUN_ID,
        "source_digest": "a" * 64,
        "gateway_url": "http://primary.test/api/script-gateway",
        "max_runtime_seconds": 3600,
        **overrides,
    }
    return await client.launch(_handle(), **arguments)


@pytest.mark.asyncio
async def test_script_worker_client_sends_a_narrow_derived_launch_request() -> None:
    """The worker receives only immutable launch inputs, never primary path or handle choices."""
    observed: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        observed["url"] = str(request.url)
        observed["token"] = request.headers.get("x-mindroom-sandbox-token")
        observed["payload"] = request.read().decode()
        return httpx.Response(200, json={"ok": True})

    result = await _launch(
        _client(handler),
        state_scope_worker_key="v1:test:user_agent:alice:private-agent",
        private_agent_names=("private-agent",),
        config_snapshot={"agents": {"private-agent": {"display_name": "Private"}}},
    )

    assert result is None
    assert observed["url"] == "http://worker.test/api/sandbox-runner/scripts/run"
    assert observed["token"] == _WORKER_TOKEN
    assert json.loads(str(observed["payload"])) == {
        "run_id": _RUN_ID,
        "worker_key": "v1:test:shared:scripts",
        "state_scope_worker_key": "v1:test:user_agent:alice:private-agent",
        "source_digest": "a" * 64,
        "gateway_url": "http://primary.test/api/script-gateway",
        "max_runtime_seconds": 3600,
        "private_agent_names": ["private-agent"],
        "config_snapshot": {"agents": {"private-agent": {"display_name": "Private"}}},
        "protocol_version": SCRIPT_PROTOCOL_VERSION,
    }


class _WorkerBeforeWorkflows(BaseModel):
    """The launch request a worker image from before workflows validates: protocol 2, no `entry`, unknown fields refused."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal[2]
    run_id: str
    worker_key: str
    state_scope_worker_key: str | None = None
    source_digest: str
    gateway_url: str
    max_runtime_seconds: int
    private_agent_names: list[str] | None = None
    config_snapshot: dict[str, Any] | None = None


class _WorkerBeforeInitialHandshake(_WorkerBeforeWorkflows):
    """A workflow-capable worker with no startup hint on the strict protocol-2 wire."""

    entry: Literal["script", "workflow"] = "script"


def _old_worker(request: httpx.Request) -> httpx.Response:
    """Answer a launch as that worker's route does: 422 with the validation errors, else a launch receipt."""
    try:
        _WorkerBeforeWorkflows.model_validate_json(request.read())
    except ValidationError as exc:
        return httpx.Response(422, json={"detail": exc.errors(include_url=False, include_input=False)})
    return httpx.Response(200, json={"ok": True})


@pytest.mark.asyncio
async def test_a_plain_script_still_launches_on_a_worker_from_before_workflows() -> None:
    """A primary upgrade must not strand plain scripts on workers that have not been updated yet."""
    assert SCRIPT_PROTOCOL_VERSION == 2

    assert await _launch(_client(_old_worker)) is None
    assert await _launch(_client(_old_worker), private_agent_names=("private-agent",), config_snapshot={}) is None


@pytest.mark.asyncio
async def test_workflow_entry_crosses_the_worker_wire() -> None:
    """Only a workflow attempt names its entry, as part of the trusted launch description."""
    payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.read()))
        return httpx.Response(200, json={"ok": True})

    await _launch(_client(handler), entry="workflow")
    await _launch(_client(handler))

    assert [payload.get("entry") for payload in payloads] == ["workflow", None]
    assert _WorkerBeforeInitialHandshake.model_validate(payloads[0]).entry == "workflow"
    assert SandboxScriptRunRequest.model_validate(payloads[1]).entry == "script"


@pytest.mark.asyncio
async def test_a_worker_from_before_workflows_refuses_a_workflow_launch() -> None:
    """An old worker rejects the field it does not know, never running a workflow as a script."""
    with pytest.raises(ScriptWorkerError) as refused:
        await _launch(_client(_old_worker), entry="workflow")
    assert str(refused.value) == "This worker image is too old to run workflows. Update it."

    def refuse(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": [{"loc": ["body", "gateway_url"], "msg": "Field required"}]})

    with pytest.raises(ScriptWorkerError) as plain:
        await _launch(_client(refuse))
    assert "too old to run workflows" not in str(plain.value)


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_httpx_ca")
async def test_default_worker_calls_reuse_tls_and_transport_but_not_cookies(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker response cannot add cookies to later calls, even though they share a connection pool."""
    load_context = Mock(wraps=ssl.create_default_context)
    monkeypatch.setattr(ssl, "create_default_context", load_context)
    transports: list[httpx.AsyncHTTPTransport] = []

    async def respond(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        transports.append(transport)
        assert "cookie" not in request.headers
        assert request.extensions["timeout"]["read"] == 15.0
        return httpx.Response(200, json={"ok": True, "state": "running"}, headers={"Set-Cookie": "session=old; Path=/"})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    client = ScriptWorkerClient()
    async with runtime_http_pool.connections():
        for _ in range(2):
            assert (await client.status(_handle(), run_id=_RUN_ID)).state == "running"
    assert transports[0] is transports[1]
    assert load_context.call_count == 1


@pytest.mark.asyncio
async def test_script_worker_client_returns_normalized_status_and_cancel_receipts() -> None:
    """Status and cancellation should preserve normalized worker process facts."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/status"):
            return httpx.Response(
                200,
                json={"ok": True, "state": "exited", "output": "done", "exit_code": 7},
            )
        return httpx.Response(
            200,
            json={
                "ok": True,
                "cancel_requested": False,
                "already_finished": True,
                "unknown_handle": False,
            },
        )

    client = _client(handler)
    handle = _handle()

    status = await client.status(handle, run_id=_RUN_ID)
    cancelled = await client.cancel(handle, run_id=_RUN_ID)

    assert status == WorkerScriptStatus(state="exited", output="done", exit_code=7)
    assert cancelled == WorkerScriptCancel(cancel_requested=False, already_finished=True, unknown_handle=False)
    assert [str(request.url) for request in requests] == [
        f"http://worker.test/api/sandbox-runner/scripts/{_RUN_ID}/status",
        f"http://worker.test/api/sandbox-runner/scripts/{_RUN_ID}/cancel",
    ]
    # Access logs record request URLs, so the worker key, which names the requester, travels only in the body.
    assert all(request.url.query == b"" for request in requests)
    assert all(json.loads(request.content)["worker_key"] == handle.worker_key for request in requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "payload", "field"),
    [
        ("status", {"ok": True, "state": []}, "state"),
        ("status", {"ok": True, "state": {}}, "state"),
        ("status", {"ok": True, "state": "exited", "exit_code": True}, "exit_code"),
        ("status", {"ok": True, "state": "exited", "exit_code": 1.0}, "exit_code"),
        ("status", {"ok": 1, "state": "running"}, "ok"),
        ("cancel", {"ok": True, "cancel_requested": "true"}, "cancel_requested"),
        ("cancel", {"ok": True, "cancel_requested": False, "already_finished": 1}, "already_finished"),
        ("cancel", {"ok": True, "cancel_requested": False, "unknown_handle": 1}, "unknown_handle"),
    ],
)
async def test_script_worker_client_accepts_only_exact_receipt_types(
    operation: str,
    payload: dict[str, object],
    field: str,
) -> None:
    """Exit codes, cancellation flags, and success are taken only as exact JSON integers and booleans."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    request = getattr(_client(handler), operation)
    with pytest.raises(ScriptWorkerError, match=f"Invalid script worker message: {field}"):
        await request(_handle(), run_id=_RUN_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "receipt", "expected"),
    [
        ("launch", {"ok": True, "error": None, "failure_kind": None}, None),
        (
            "status",
            {"ok": True, "state": "running", "output": "Status: RUNNING", "exit_code": None, "failure_kind": None},
            WorkerScriptStatus(state="running", output="Status: RUNNING"),
        ),
        ("status", {"ok": True, "state": "unknown"}, WorkerScriptStatus(state="unknown")),
        (
            "cancel",
            {"ok": True, "cancel_requested": True, "error": None, "failure_kind": None},
            WorkerScriptCancel(cancel_requested=True, already_finished=False, unknown_handle=False),
        ),
    ],
)
async def test_script_worker_client_reads_receipts_from_an_older_worker(
    operation: str,
    receipt: dict[str, object],
    expected: object,
) -> None:
    """A worker image from before this primary answers with `failure_kind` and leaves defaults out; both parse."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=receipt)

    client = _client(handler)
    if operation == "launch":
        result = await _launch(client)
    else:
        result = await getattr(client, operation)(_handle(), run_id=_RUN_ID)

    assert result == expected


def test_script_worker_receipts_keep_every_field_an_older_primary_reads() -> None:
    """An older primary requires these fields, and reads a missing `failure_kind` as the worker failure it was."""
    assert set(SandboxScriptRunResponse(ok=True).model_dump()) == {"ok", "error"}
    assert set(SandboxScriptStatusResponse(ok=True, state="exited", exit_code=0).model_dump()) == {
        "ok",
        "error",
        "state",
        "output",
        "exit_code",
    }
    assert set(SandboxScriptCancelResponse(ok=True, cancel_requested=True).model_dump()) == {
        "ok",
        "error",
        "cancel_requested",
        "already_finished",
        "unknown_handle",
    }


@pytest.mark.asyncio
async def test_script_worker_client_ignores_fields_a_newer_worker_adds() -> None:
    """A receipt from a newer worker still parses when it carries fields this primary does not know."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"ok": True, "state": "exited", "exit_code": 0, "failure_kind": None, "started_at": "later"},
        )

    status = await _client(handler).status(_handle(), run_id=_RUN_ID)

    assert status == WorkerScriptStatus(state="exited", exit_code=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(400, json={"detail": "invalid source"}), "invalid source"),
        (httpx.Response(503, json={"detail": "supervisor unavailable"}), "supervisor unavailable"),
        (httpx.Response(200, json={"ok": False, "error": "launch failed"}), "launch failed"),
        (httpx.Response(200, json={"ok": False}), "Worker script operation failed."),
        (httpx.Response(200, text="not json"), "Worker returned a non-JSON script response."),
    ],
)
async def test_script_worker_client_reports_each_failure_as_one_error(response: httpx.Response, message: str) -> None:
    """A refused request, an unavailable worker, and a failed operation all surface as the worker's message."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(response.status_code, request=request, content=response.content)

    with pytest.raises(ScriptWorkerError) as exc_info:
        await _launch(_client(handler))

    assert str(exc_info.value) == message


@pytest.mark.asyncio
async def test_script_worker_client_rejects_an_invalid_request_before_transport() -> None:
    """A launch the worker would refuse fails in the primary without echoing the rejected value."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        pytest.fail("an invalid request must not reach the worker")

    with pytest.raises(ScriptWorkerError) as exc_info:
        await _launch(_client(handler), private_agent_names=tuple(f"private-sentinel-{index}" for index in range(129)))

    assert str(exc_info.value).startswith("Invalid script worker message: private_agent_names:")
    assert "private-sentinel" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


@pytest.mark.asyncio
async def test_script_worker_client_never_relays_rejected_request_values() -> None:
    """A worker validation error names the rejected field but never echoes the launch body back to the model."""
    snapshot = {"agents": {"watcher": {"display_name": "snapshot-sentinel"}}}

    def handler(request: httpx.Request) -> httpx.Response:
        # FastAPI's default 422 for a field an older worker does not know repeats the field's value.
        return httpx.Response(
            422,
            request=request,
            json={
                "detail": [
                    {
                        "type": "extra_forbidden",
                        "loc": ["body", "config_snapshot"],
                        "msg": "Extra inputs are not permitted",
                        "input": snapshot,
                    },
                ],
            },
        )

    with pytest.raises(ScriptWorkerError) as exc_info:
        await _launch(_client(handler), config_snapshot=snapshot)

    assert "snapshot-sentinel" not in str(exc_info.value)
    assert "body.config_snapshot: Extra inputs are not permitted" in str(exc_info.value)


@pytest.mark.asyncio
async def test_script_worker_client_bounds_plain_text_worker_errors() -> None:
    """A non-JSON error body is shortened instead of relayed whole."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, request=request, text="upstream failure " * 1000)

    with pytest.raises(ScriptWorkerError) as exc_info:
        await _client(handler).status(_handle(), run_id=_RUN_ID)

    assert str(exc_info.value).startswith("upstream failure")
    assert len(str(exc_info.value)) < 1000


@pytest.mark.asyncio
async def test_script_worker_client_rejects_missing_worker_token_before_transport() -> None:
    """A remote worker operation without its existing handle token must fail closed."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        pytest.fail("transport must not run without worker authentication")

    with pytest.raises(ScriptWorkerError, match="authentication token"):
        await _client(handler).status(
            _handle(token=None),
            run_id=_RUN_ID,
        )


def test_worker_api_endpoint_adds_script_operations_without_changing_existing_urls() -> None:
    """New script paths must leave every existing worker operation stable."""
    handle = _handle()

    assert worker_api_endpoint(handle, "execute") == "http://worker.test/api/sandbox-runner/execute"
    assert worker_api_endpoint(handle, "leases") == "http://worker.test/api/sandbox-runner/leases"
    assert worker_api_endpoint(handle, "save-attachment") == "http://worker.test/api/sandbox-runner/save-attachment"
    assert worker_api_endpoint(handle, "script-run") == "http://worker.test/api/sandbox-runner/scripts/run"
    assert worker_api_endpoint(handle, "scripts") == "http://worker.test/api/sandbox-runner/scripts"
    assert worker_api_endpoint(handle, "execute-cancel") == "http://worker.test/api/sandbox-runner/execute/cancel"


@pytest.mark.asyncio
async def test_script_worker_client_reports_an_unreachable_worker_as_one_error() -> None:
    """A transport failure surfaces as a script worker error, not a raw HTTP exception."""

    def handler(request: httpx.Request) -> httpx.Response:
        msg = "connection refused"
        raise httpx.ConnectError(msg, request=request)

    with pytest.raises(ScriptWorkerError, match="connection refused"):
        await _client(handler).status(_handle(), run_id=_RUN_ID)


def test_validation_error_detail_names_fields_within_its_bound_and_falls_back() -> None:
    """Field names are joined and bounded; nothing usable yields the fallback."""
    assert validation_error_detail([], fallback="Model") == "Model"
    assert validation_error_detail(["junk"], fallback="Model") == "Model"
    detail = validation_error_detail([{"loc": ("x" * 400,), "msg": "bad"}], fallback="Model")
    assert len(detail) == 300
    assert detail.startswith("xxx")


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (SandboxScriptStatusRequest, {"worker_key": "worker", "handle": "shell:1"}),
        (
            SandboxScriptRunRequest,
            {
                "protocol_version": str(SCRIPT_PROTOCOL_VERSION),
                "run_id": _RUN_ID,
                "worker_key": "worker",
                "source_digest": "a" * 64,
                "gateway_url": "http://primary.test/api/script-gateway",
                "max_runtime_seconds": 60,
            },
        ),
        (
            SandboxScriptRunRequest,
            {
                "protocol_version": SCRIPT_PROTOCOL_VERSION,
                "run_id": _RUN_ID,
                "worker_key": "worker",
                "source_digest": "A" * 64,
                "gateway_url": "http://primary.test/api/script-gateway",
                "max_runtime_seconds": 60,
            },
        ),
    ],
)
def test_script_wire_rejects_coerced_values_and_unknown_request_fields(
    model: type[SandboxScriptStatusRequest | SandboxScriptRunRequest],
    payload: dict[str, object],
) -> None:
    """The protocol version is never coerced, digests are lowercase hex, and requests take no extra field."""
    with pytest.raises(ValidationError):
        model.model_validate(payload)
