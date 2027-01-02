"""MindRoom Backend API.

Modular FastAPI application that includes route modules from `backend/`.
This replaces the previous monolithic implementation.
"""

from __future__ import annotations

import logging
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from backend.config import ALLOWED_ORIGINS, ENABLE_CLEANUP_SCHEDULER, ENVIRONMENT, PLATFORM_DOMAIN
from backend.deps import limiter
from backend.metrics import instrument_app
from backend.middleware.audit_logging import AuditLoggingMiddleware
from backend.routes import (
    accounts,
    admin,
    gdpr,
    google_oauth,
    health,
    instances,
    matrix_oidc,
    members,
    pricing,
    provisioner,
    sso,
    stripe_routes,
    subscriptions,
    webhooks,
)
from backend.tasks.cleanup import run_cleanup_job

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from typing import Any

    from starlette.responses import Response as StarletteResponse
    from starlette.types import ASGIApp, Message, Receive, Scope, Send


async def _run_cleanup_job() -> None:
    """Execute the nightly cleanup job with logging."""
    logger = logging.getLogger("mindroom.cleanup")
    run = await run_cleanup_job()
    if run["ok"]:
        logger.info("Cleanup job completed", extra={"result": run})
    else:
        logger.error("Cleanup job finished with errors", extra={"result": run})


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown."""
    # Start cleanup scheduler if enabled
    if ENABLE_CLEANUP_SCHEDULER:
        scheduler = AsyncIOScheduler(timezone="UTC")
        scheduler.add_job(
            _run_cleanup_job,
            trigger="cron",
            hour=3,
            minute=0,
            id="daily_cleanup",
            replace_existing=True,
            misfire_grace_time=3600,
        )
        scheduler.start()
        app.state.cleanup_scheduler = scheduler
        logging.getLogger("mindroom.cleanup").info("Cleanup scheduler started (daily at 03:00 UTC)")

    yield

    # Shut down cleanup scheduler
    scheduler_ref: AsyncIOScheduler | None = getattr(app.state, "cleanup_scheduler", None)
    if scheduler_ref:
        scheduler_ref.shutdown(wait=False)
        logging.getLogger("mindroom.cleanup").info("Cleanup scheduler stopped")
        app.state.cleanup_scheduler = None


# Request size limit middleware (1 MiB default)
MAX_REQUEST_BYTES = 1024 * 1024


class RequestSizeLimitMiddleware:
    """Return 413 once a request body exceeds MAX_REQUEST_BYTES, whether declared up front or streamed."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass through requests whose bodies stay within the limit."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        try:
            length = int(Headers(scope=scope).get("content-length", "0") or "0")
        except ValueError:
            length = 0
        if length > MAX_REQUEST_BYTES:
            await JSONResponse({"detail": "Request too large"}, status_code=413)(scope, receive, send)
            return
        received = 0

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_REQUEST_BYTES:
                    # Routes reading the body (including chunked bodies without Content-Length) answer 413.
                    raise HTTPException(status_code=413, detail="Request too large")
            return message

        await self.app(scope, bounded_receive, send)


class _PlatformAPI(FastAPI):
    def openapi(self) -> dict[str, Any]:
        """Describe the sanitized 422 body returned by `_validation_error_response`."""
        schema = super().openapi()
        validation_error = schema.get("components", {}).get("schemas", {}).get("ValidationError")
        if validation_error is not None:
            properties = validation_error["properties"]
            properties.pop("input", None)
            properties["ctx"] = {"title": "Context", "type": "object", "additionalProperties": True}
        return schema


production_docs_disabled = ENVIRONMENT == "production"
app = _PlatformAPI(
    title="MindRoom Backend",
    lifespan=lifespan,
    docs_url=None if production_docs_disabled else "/docs",
    redoc_url=None if production_docs_disabled else "/redoc",
    openapi_url=None if production_docs_disabled else "/openapi.json",
)

instrument_app(app)

# IMPORTANT: Middleware order is reversed in FastAPI!
# The last middleware added runs first.
# We want the execution order to be:
# Request -> CORS -> TrustedHost -> Security -> AuditLogging -> RequestSize -> Routes
# So we add them in reverse order:

# 1. Request size limit, with no BaseHTTPMiddleware below it, so an overflow raised from a body read answers 413
app.add_middleware(RequestSizeLimitMiddleware)

# 2. Audit logging middleware (runs after security checks)
app.add_middleware(AuditLoggingMiddleware)

# NOTE: The following middleware will be added later:
# 3. Custom @app.middleware("http") decorator for security headers
# 4. TrustedHostMiddleware for host validation
# 5. CORSMiddleware (must be last to run first)


# Basic security headers
@app.middleware("http")
async def add_security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[StarletteResponse]]
) -> StarletteResponse:
    """Inject basic security headers into every response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


# Rate limiting (applies to routes decorated with @limiter.limit)
app.state.limiter = limiter

rate_logger = logging.getLogger("mindroom.ratelimit")
_RELAY_PATH_PREFIX = f"{google_oauth.PREFIX}/"


async def _logged_rate_limit_exceeded(request: Request, exc: RateLimitExceeded) -> StarletteResponse:  # type: ignore[override]
    client = request.client.host if request.client else "unknown"
    rate_logger.warning("429 Too Many Requests: path=%s client=%s", request.url.path, client)
    response = _rate_limit_exceeded_handler(request, exc)
    if request.url.path.startswith(_RELAY_PATH_PREFIX):
        response.headers.update(google_oauth.NO_STORE)
    return response


app.add_exception_handler(RateLimitExceeded, _logged_rate_limit_exceeded)


async def _validation_error_response(_request: Request, exc: RequestValidationError) -> StarletteResponse:
    """Return FastAPI's 422 body with each error's ``input`` left out.

    The default body repeats each rejected value, which echoes request bodies back
    and cannot be rendered when the value is a non-finite number such as ``NaN``.
    """
    errors = [{key: value for key, value in error.items() if key != "input"} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


app.add_exception_handler(RequestValidationError, _validation_error_response)


def _service_allowed_hosts(*, environment: str) -> list[str]:
    """Return host aliases Prometheus (and other in-cluster services) use to scrape /metrics."""

    base_hosts = {
        "platform-backend",
        f"platform-backend.mindroom-{environment}",
        f"platform-backend.mindroom-{environment}.svc",
        f"platform-backend.mindroom-{environment}.svc.cluster.local",
    }

    hosts_with_ports = {f"{host}:8000" for host in base_hosts}

    try:
        pod_ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        pod_ip = ""

    if pod_ip:
        base_hosts.add(pod_ip)
        hosts_with_ports.add(f"{pod_ip}:8000")

    return list(base_hosts | hosts_with_ports)


def _host_name_from_header(host_header: str) -> str:
    """Return a lower-case host name without an optional Host-header port."""
    host = host_header.strip().lower()
    if host.startswith("["):
        bracket_end = host.find("]")
        if bracket_end != -1:
            return host[1:bracket_end]
    if host.count(":") == 1:
        return host.rsplit(":", maxsplit=1)[0]
    return host


# Add remaining middleware BEFORE routers (but after custom middleware functions)
# Remember: Last added = First to run

# Rate limits are enforced by the route decorators, which also work for included routers.
# Trusted host middleware - restrict allowed hosts.
# Always allow loopback hosts so direct container health probes work in every environment.
allowed_hosts = [f"*.{PLATFORM_DOMAIN}", PLATFORM_DOMAIN, "testserver", "localhost", "127.0.0.1"]

service_allowed_hosts = _service_allowed_hosts(environment=ENVIRONMENT)
metrics_allowed_hosts = frozenset(_host_name_from_header(host) for host in service_allowed_hosts)
allowed_hosts += service_allowed_hosts
app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)


@app.middleware("http")
async def restrict_public_metrics(
    request: Request, call_next: Callable[[Request], Awaitable[StarletteResponse]]
) -> StarletteResponse:
    """Keep Prometheus samples on service hosts instead of public ingress hosts."""
    if ENVIRONMENT == "production" and request.url.path == "/metrics":
        host = _host_name_from_header(request.headers.get("host", ""))
        if host not in metrics_allowed_hosts:
            return JSONResponse({"detail": "Not found"}, status_code=404)
    return await call_next(request)


# 5. Compute CORS origins: exclude localhost in production
cors_origins = [o for o in ALLOWED_ORIGINS if not (ENVIRONMENT == "production" and o.startswith("http://localhost"))]

# 6. CORS middleware (added LAST so it runs FIRST - ensures CORS headers on ALL responses)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
    expose_headers=["X-Total-Count"],
    max_age=86400,
)

# Include routers
app.include_router(health.router)
app.include_router(accounts.router)
app.include_router(subscriptions.router)
app.include_router(instances.router)
app.include_router(matrix_oidc.router)
app.include_router(google_oauth.router)
app.include_router(members.router)
app.include_router(provisioner.router)
app.include_router(admin.router)
app.include_router(pricing.router)
app.include_router(stripe_routes.router)
app.include_router(sso.router)
app.include_router(webhooks.router)
app.include_router(gdpr.router)


# Uvicorn passes the full path (including the raw Google code and state) in argument 3.
def _drop_relay_access_logs(record: logging.LogRecord) -> bool:
    args = record.args
    return not (isinstance(args, tuple) and len(args) == 5 and str(args[2]).startswith(_RELAY_PATH_PREFIX))


logging.getLogger("uvicorn.access").addFilter(_drop_relay_access_logs)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)  # noqa: S104
