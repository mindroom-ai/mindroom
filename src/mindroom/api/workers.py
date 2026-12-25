"""Worker lifecycle and observability endpoints for the primary runtime."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state
from mindroom.api.computers import active_computer_worker_keys
from mindroom.api.tailnet_ssh_gateway import active_tailnet_ssh_worker_keys
from mindroom.api.worker_responses import (
    SandboxWorkerCleanupResponse,
    SandboxWorkerListResponse,
    serialize_sandbox_worker_response,
)
from mindroom.workers.in_use import maintain_leased_workers
from mindroom.workers.runtime import lease_configured_primary_worker_manager

if TYPE_CHECKING:
    from fastapi import FastAPI

    from mindroom.workers.runtime import PrimaryWorkerManagerLease


__all__ = [
    "cleanup_idle_workers",
    "list_workers",
    "router",
    "workers_held_open",
]

router = APIRouter(prefix="/api/workers", tags=["workers"])


def _worker_manager_lease(request: Request) -> PrimaryWorkerManagerLease:
    lease = lease_configured_primary_worker_manager(config_lifecycle.api_runtime_paths(request))
    if lease is None:
        raise HTTPException(status_code=503, detail="Worker backend is not configured.")
    return lease


@router.get("", response_model=SandboxWorkerListResponse)
async def list_workers(request: Request, include_idle: bool = True) -> SandboxWorkerListResponse:
    """List known workers from the configured primary-runtime backend."""
    with _worker_manager_lease(request) as worker_manager:
        workers = [
            serialize_sandbox_worker_response(worker)
            for worker in worker_manager.list_workers(include_idle=include_idle)
        ]
    return SandboxWorkerListResponse(workers=workers)


def workers_held_open(app: FastAPI) -> frozenset[str]:
    """Return the workers a Computer viewer or an SSH connection holds open.

    Call it on the app's event loop, where the Computer sessions live.
    """
    return active_computer_worker_keys(app) | active_tailnet_ssh_worker_keys(app)


@router.post("/cleanup", response_model=SandboxWorkerCleanupResponse)
async def cleanup_idle_workers(request: Request) -> SandboxWorkerCleanupResponse:
    """Run one worker maintenance pass on the configured backend, like the background cleanup does."""
    touch_live_workers = app_state(request.app).runtime.script_worker_keepalive
    held_worker_keys = workers_held_open(request.app)

    def run_pass() -> SandboxWorkerCleanupResponse:
        with _worker_manager_lease(request) as worker_manager:
            maintenance = maintain_leased_workers(
                worker_manager,
                touch_live_workers=touch_live_workers,
                held_worker_keys=held_worker_keys,
            )
        return SandboxWorkerCleanupResponse(
            idle_timeout_seconds=worker_manager.idle_timeout_seconds,
            cleaned_workers=[serialize_sandbox_worker_response(worker) for worker in maintenance.cleaned],
        )

    return await asyncio.to_thread(run_pass)
