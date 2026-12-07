"""Authenticated primary-to-worker transport for background script processes."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ValidationError

from mindroom.http_error_detail import error_detail_from_response, validation_error_detail
from mindroom.http_pool import LoopHttpClient, stateless_http_client
from mindroom.script_runs.wire import (
    SCRIPT_PROTOCOL_VERSION,
    SandboxScriptCancelResponse,
    SandboxScriptControlRequest,
    SandboxScriptRunRequest,
    SandboxScriptRunResponse,
    SandboxScriptStatusRequest,
    SandboxScriptStatusResponse,
    ScriptReceipt,
    ScriptWorkerError,
    WorkerScriptCancel,
    WorkerScriptStatus,
)
from mindroom.workers.models import WorkerHandle, worker_api_endpoint

_TOKEN_HEADER = "x-mindroom-sandbox-token"  # noqa: S105
_REQUEST_TIMEOUT_SECONDS = 15.0
_WORKER_TOO_OLD = "This worker image is too old to run workflows. Update it."

__all__ = ["ScriptWorkerClient", "aclose_script_worker_connections"]

_worker_http = LoopHttpClient(partial(stateless_http_client, timeout=_REQUEST_TIMEOUT_SECONDS))


async def aclose_script_worker_connections() -> None:
    """Close the runtime loop's pooled script worker connections."""
    await _worker_http.aclose()


@dataclass(slots=True)
class ScriptWorkerClient:
    """Send script process-control requests to an already-selected worker."""

    transport: httpx.AsyncBaseTransport | None = None

    async def launch(
        self,
        worker: WorkerHandle,
        *,
        run_id: str,
        source_digest: str,
        gateway_url: str,
        max_runtime_seconds: int,
        entry: Literal["script", "workflow"] = "script",
        state_scope_worker_key: str | None = None,
        private_agent_names: tuple[str, ...] | None = None,
        config_snapshot: dict[str, object] | None = None,
    ) -> None:
        """Launch the run's fixed source snapshot under its derived handle.

        ``config_snapshot`` holds the live config fields runners resolve; workers mount no config and resolve agents only from it.
        """
        request = _parsed(
            SandboxScriptRunRequest,
            {
                "protocol_version": SCRIPT_PROTOCOL_VERSION,
                "run_id": run_id,
                "worker_key": worker.worker_key,
                "state_scope_worker_key": state_scope_worker_key,
                "source_digest": source_digest,
                "gateway_url": gateway_url,
                "max_runtime_seconds": max_runtime_seconds,
                "entry": entry,
                "private_agent_names": private_agent_names,
                "config_snapshot": config_snapshot,
            },
        )
        await self._post(
            worker,
            worker_api_endpoint(worker, "script-run"),
            request,
            SandboxScriptRunResponse,
            # A worker from before workflows refuses the entry field.
            unprocessable=_WORKER_TOO_OLD if entry == "workflow" else None,
        )

    async def status(
        self,
        worker: WorkerHandle,
        *,
        run_id: str,
    ) -> WorkerScriptStatus:
        """Poll one worker-owned supervisor handle."""
        receipt = await self._post(
            worker,
            f"{worker_api_endpoint(worker, 'scripts')}/{quote(run_id, safe='')}/status",
            _parsed(SandboxScriptStatusRequest, {"worker_key": worker.worker_key}),
            SandboxScriptStatusResponse,
        )
        return WorkerScriptStatus(state=receipt.state, output=receipt.output, exit_code=receipt.exit_code)

    async def cancel(
        self,
        worker: WorkerHandle,
        *,
        run_id: str,
        force: bool = False,
    ) -> WorkerScriptCancel:
        """Request graceful or forced termination of one worker-owned handle."""
        receipt = await self._post(
            worker,
            f"{worker_api_endpoint(worker, 'scripts')}/{quote(run_id, safe='')}/cancel",
            _parsed(SandboxScriptControlRequest, {"worker_key": worker.worker_key, "force": force}),
            SandboxScriptCancelResponse,
        )
        return WorkerScriptCancel(
            cancel_requested=receipt.cancel_requested,
            already_finished=receipt.already_finished,
            unknown_handle=receipt.unknown_handle,
        )

    async def _post[ReceiptT: ScriptReceipt](
        self,
        worker: WorkerHandle,
        url: str,
        request: BaseModel,
        receipt_model: type[ReceiptT],
        *,
        unprocessable: str | None = None,
    ) -> ReceiptT:
        token = worker.auth_token
        if token is None:
            message = "Worker authentication token is unavailable."
            raise ScriptWorkerError(message)
        try:
            async with (
                nullcontext(_worker_http.get())
                if self.transport is None
                else httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_SECONDS, transport=self.transport)
            ) as client:
                # The body carries the worker key, which names the requester, because access logs record URLs.
                response = await client.post(url, headers={_TOKEN_HEADER: token}, json=request.model_dump(mode="json"))
        except httpx.HTTPError as exc:
            message = f"Worker script request failed: {exc}"
            raise ScriptWorkerError(message) from exc
        if unprocessable is not None and response.status_code == httpx.codes.UNPROCESSABLE_ENTITY:
            raise ScriptWorkerError(unprocessable)
        if response.status_code >= 400:
            detail = error_detail_from_response(
                response,
                fallback=f"Worker script request failed with status {response.status_code}.",
            )
            raise ScriptWorkerError(detail)
        try:
            decoded = response.json()
        except ValueError as exc:
            message = "Worker returned a non-JSON script response."
            raise ScriptWorkerError(message) from exc
        receipt = _parsed(receipt_model, decoded)
        if not receipt.ok:
            raise ScriptWorkerError(receipt.error or "Worker script operation failed.")
        return receipt


def _parsed[ModelT: BaseModel](model: type[ModelT], data: object) -> ModelT:
    """Validate one script message, naming each rejected field without repeating its value."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        detail = validation_error_detail(exc.errors(include_url=False, include_input=False), fallback=model.__name__)
        message = f"Invalid script worker message: {detail}"
        # The validation error itself holds the rejected values, which can include the config snapshot.
        raise ScriptWorkerError(message) from None
