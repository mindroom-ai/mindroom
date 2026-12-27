"""Authenticate API requests and manage browser sign-in and sessions."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import importlib
import json
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urlsplit

import jwt
from fastapi import APIRouter, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from jwt import PyJWKClient, PyJWTError
from pydantic import BaseModel

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state as get_app_state
from mindroom.api.auth_user import (
    STANDALONE_USER_ID,
    AuthSource,
    AuthUser,
    SignedMatrixUser,
    bind_request_auth_user,
)
from mindroom.api.connections_session_cookie import connections_session_cookie, read_connections_session
from mindroom.api.open_access import open_access_rejection
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import (
    matrix_user_id_from_email,
    try_parse_historical_matrix_user_id,
    validate_email_to_matrix_mapping,
)
from mindroom.origins import (
    connections_chat_origin,
    dashboard_origin,
    deployment_origin,
    normalized_origin,
    published_reports_require_sign_in,
)
from mindroom.requester_identity import is_platform_administrator
from mindroom.tool_system.dependencies import (
    auto_install_enabled,
    auto_install_optional_extra_for_import_retry,
    optional_dependency_environment,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from jwt import PyJWK

    from mindroom.api.connections_session_cookie import ConnectionsSession
    from mindroom.constants import EnvValueSource, RuntimePaths

__all__ = [
    "CONNECTIONS_SIGN_IN_REQUIRED",
    "CONNECTIONS_USER_HEADER",
    "ApiAuthState",
    "allow_connections_session_for_oauth_flow",
    "authenticate_user",
    "browser_origin",
    "clear_auth_session",
    "complete_platform_sso",
    "connections_session_owner_current",
    "create_auth_session",
    "dashboard_cors_origins",
    "dashboard_host_public_origin",
    "dashboard_link",
    "dashboard_requires_credential",
    "is_administrator",
    "login_redirect_for_request",
    "non_administrator_chat_redirect",
    "oauth_callback_hostname",
    "request_has_frontend_access",
    "request_path_with_query",
    "require_budget_service",
    "require_connections_user",
    "require_operator_key",
    "require_personal_user",
    "require_same_origin",
    "require_usage_service",
    "router",
    "sanitize_next_path",
    "standalone_login",
    "trusted_upstream_email_to_matrix_user_id",
    "verify_user",
]

logger = get_logger(__name__)
router = APIRouter(tags=["auth"])


def _api_key_matches(supplied: str, api_key: str) -> bool:
    """Compare UTF-8 bytes, since `compare_digest` raises on non-ASCII strings and `encode` on lone surrogates."""
    return secrets.compare_digest(supplied.encode(errors="surrogatepass"), api_key.encode(errors="surrogatepass"))


def require_operator_key(request: Request, authorization: str | None) -> None:
    """Require the runtime's configured operator bearer key, regardless of user auth mode."""
    runtime_paths = config_lifecycle.bind_current_request_snapshot(request).runtime_paths
    configured_key = runtime_paths.env_value("MINDROOM_API_KEY")
    if not configured_key:
        raise HTTPException(status_code=503, detail="This operational check requires MINDROOM_API_KEY")
    token = _extract_bearer_token(authorization)
    if token is None or not _api_key_matches(token, configured_key):
        raise HTTPException(status_code=401, detail="Missing or invalid credentials")


# Host-only by prefix, so sibling tenant subdomains can neither receive nor overwrite it.
_PLATFORM_SESSION_COOKIE_NAME = "__Host-mindroom_platform_session"
_PLATFORM_SESSION_TYPE = "mindroom_platform_session"
_PLATFORM_SESSION_MAX_AGE_SECONDS = 3600
_PLATFORM_SSO_TICKET_TYPE = "mindroom_platform_sso_ticket"
_PLATFORM_SSO_CLOCK_SKEW_SECONDS = 10
# Ticket IDs already exchanged by this runtime, mapped to their expiry.
_used_platform_sso_ticket_ids: dict[str, int] = {}
# Host-only by prefix over HTTPS, so other hosts under the domain can neither set nor override it.
_HTTPS_STANDALONE_AUTH_COOKIE_NAME = "__Host-mindroom_api_key"
# Browsers keep a `__Host-` cookie only when it is Secure, which they refuse to store over plain HTTP.
_PLAIN_HTTP_STANDALONE_AUTH_COOKIE_NAME = "mindroom_api_key"
_STANDALONE_SESSION_MAX_AGE_SECONDS = 12 * 3600
# A restart invalidates every standalone dashboard session.
_STANDALONE_SESSION_SIGNING_KEY = secrets.token_bytes(32)
# Set only by server code; ASGI scope keys cannot come from the client.
_CONNECTIONS_SESSION_FLOW_SCOPE_KEY = "mindroom.connections_session_flow"
# Each Connections page names the account it shows, so a stale tab cannot act as the browser's new account.
CONNECTIONS_USER_HEADER = "X-MindRoom-Connections-User"
CONNECTIONS_SIGN_IN_REQUIRED = "Connections sign-in required"
_TRUSTED_UPSTREAM_JWKS_CACHE_SECONDS = 60
_TRUSTED_UPSTREAM_JWKS_TIMEOUT_SECONDS = 5
_TRUSTED_UPSTREAM_JWKS_REFRESH_COOLDOWN_SECONDS = 30
_JWT_MAX_BYTES = 16 * 1024
_SUPABASE_TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
# Each Supabase token check is a blocking network call in a worker thread; cap how many run at once.
_supabase_token_checks = asyncio.Semaphore(4)
_REDIRECT_TARGET_DECODE_PASSES = 5
_AUTH_STATE_SCOPE_KEY = "mindroom.api_auth_state"
# One build at a time, so concurrent first requests share one Supabase client and JWKS cache.
_auth_state_build_lock = threading.Lock()


class _AuthSessionRequest(BaseModel):
    """Standalone dashboard login payload."""

    api_key: str


class _SupabaseUserProtocol(Protocol):
    id: str
    email: str | None


class _SupabaseUserResponseProtocol(Protocol):
    user: _SupabaseUserProtocol | None


class _SupabaseAuthProtocol(Protocol):
    def get_user(self, token: str) -> _SupabaseUserResponseProtocol | None: ...


class _SupabaseClientProtocol(Protocol):
    auth: _SupabaseAuthProtocol


class _TrustedUpstreamJwksCache:
    """Keep fresh key hits on the event loop and share a single JWKS fetch on misses."""

    def __init__(self, jwks_url: str) -> None:
        self._client = PyJWKClient(jwks_url, cache_jwk_set=False, timeout=_TRUSTED_UPSTREAM_JWKS_TIMEOUT_SECONDS)
        self._cache_seconds = _TRUSTED_UPSTREAM_JWKS_CACHE_SECONDS
        self._cooldown_seconds = _TRUSTED_UPSTREAM_JWKS_REFRESH_COOLDOWN_SECONDS
        self._keys: dict[str, PyJWK] = {}
        self._cache_expires_at = 0.0
        self._last_fetch_attempt_at: float | None = None
        self._refresh_task: asyncio.Task[PyJWTError | None] | None = None

    async def get_signing_key(self, kid: str) -> PyJWK:
        """Return a fresh signing key, refreshing at most once per cooldown."""
        now = time.monotonic()
        if now < self._cache_expires_at and (key := self._keys.get(kid)) is not None:
            return key
        last_attempt = self._last_fetch_attempt_at
        if last_attempt is not None and now - last_attempt < self._cooldown_seconds:
            msg = "No fresh signing key matched and JWKS refresh is on cooldown"
            raise jwt.PyJWKClientError(msg)

        task = self._refresh_task
        if task is None:
            task = self._refresh_task = asyncio.create_task(self._run_refresh())
        # A cancelled request must not let a later request start another worker while this one is running.
        error = await asyncio.shield(task)
        if time.monotonic() < self._cache_expires_at and (key := self._keys.get(kid)) is not None:
            return key
        if error is not None:
            raise error
        msg = "No signing key matched the JWT key ID"
        raise jwt.PyJWKClientError(msg)

    def _fetch_keys(self) -> dict[str, PyJWK]:
        payload = self._client.fetch_data()
        if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
            msg = "The JWKS endpoint did not return a valid JWK Set"
            raise jwt.PyJWKClientError(msg)
        # PyJWT may not parse encryption algorithms, but an encryption-only set still withdraws signing keys.
        signing_entries = [
            entry
            for entry in payload["keys"]
            if not (isinstance(entry, dict) and isinstance(use := entry.get("use"), str) and use != "sig")
        ]
        if not signing_entries:
            return {}

        jwk_set = jwt.PyJWKSet.from_dict({"keys": signing_entries})
        keys: dict[str, PyJWK] = {}
        for key in jwk_set.keys:
            kid = key.key_id
            if key.public_key_use in ("sig", None) and isinstance(kid, str) and kid:
                keys.setdefault(kid, key)
        return keys

    async def _run_refresh(self) -> PyJWTError | None:
        try:
            keys = await asyncio.to_thread(self._fetch_keys)
            self._keys = keys
            self._cache_expires_at = time.monotonic() + self._cache_seconds
        except PyJWTError as exc:
            return exc
        except (TypeError, ValueError):
            # PyJWT can expose parser errors directly, e.g. when a gateway serves an HTML error page.
            return jwt.PyJWKClientError("Invalid JWKS response")
        finally:
            self._last_fetch_attempt_at = time.monotonic()
            self._refresh_task = None
        return None


@dataclass(frozen=True)
class _TrustedUpstreamAuthSettings:
    """Settings for the signed assertion in which a deployment-owned gateway names the browser user."""

    enabled: bool = False
    jwt_header: str | None = None
    jwks_url: str | None = None
    audience: str | None = None
    issuer: str | None = None
    email_claim: str = "email"
    user_id_claim: str | None = None
    matrix_user_id_claim: str | None = None
    email_to_matrix_user_id_template: str | None = None
    email_domain: str | None = None


@dataclass(frozen=True)
class _ApiAuthSettings:
    """Dashboard authentication settings for one runtime."""

    supabase_url: str | None
    supabase_anon_key: str | None
    account_id: str | None
    mindroom_api_key: str | None
    mindroom_api_key_source: EnvValueSource | None = None
    public_url: str | None = None
    dashboard_origin: str | None = None
    platform_sso_url: str | None = None
    platform_sso_secret: str | None = None
    trusted_upstream: _TrustedUpstreamAuthSettings = field(default_factory=_TrustedUpstreamAuthSettings)


@dataclass(frozen=True)
class ApiAuthState:
    """Cached authentication client state for one runtime."""

    runtime_paths: RuntimePaths
    settings: _ApiAuthSettings
    supabase_auth: _SupabaseClientProtocol | None
    trusted_upstream_jwt_client: _TrustedUpstreamJwksCache | None = None


def _build_auth_settings(runtime_paths: RuntimePaths) -> _ApiAuthSettings:
    """Read dashboard auth settings from one explicit runtime context."""
    # LEGACY_COMPAT: Retired MINDROOM_BASE_URL public origin.
    # Legacy format: `MINDROOM_BASE_URL` named MindRoom's public origin for OAuth links and callbacks when
    #   `MINDROOM_PUBLIC_URL` was unset, and its host answered requests without a credential.
    # Last legacy release: v2026.11.7; replacement: v2026.11.8 reads only `MINDROOM_PUBLIC_URL`.
    # Handling: refuse to start while it is set and name `MINDROOM_PUBLIC_URL`, so a deployment that still sets it
    #   never silently moves its OAuth callbacks to localhost.
    # Coverage: tests/api/test_api.py::test_retired_base_url_fails_startup.
    if runtime_paths.env_value("MINDROOM_BASE_URL"):
        msg = (
            "MINDROOM_BASE_URL was removed; set MINDROOM_PUBLIC_URL to MindRoom's public origin "
            "and remove MINDROOM_BASE_URL"
        )
        raise ValueError(msg)
    # Refuse to start with an access value for published reports that MindRoom does not know.
    published_reports_require_sign_in(runtime_paths)
    trusted_upstream = _build_trusted_upstream_auth_settings(runtime_paths)
    dashboard = dashboard_origin(runtime_paths)
    # Only a gateway's signed identity reaches both hosts; dashboard sign-ins and Connections sessions stay on one.
    if dashboard is not None and not trusted_upstream.enabled:
        msg = "MINDROOM_DASHBOARD_URL requires trusted upstream auth (MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED)"
        raise ValueError(msg)
    public = normalized_origin(runtime_paths.env_value("MINDROOM_PUBLIC_URL"))
    if dashboard is not None and (public is None or urlsplit(public).netloc == urlsplit(dashboard).netloc):
        msg = "MINDROOM_DASHBOARD_URL must name another host or port than MINDROOM_PUBLIC_URL, which must be set"
        raise ValueError(msg)
    resolved_api_key = runtime_paths.plain_env_value_with_source(("MINDROOM_API_KEY",))
    mindroom_api_key = None if resolved_api_key is None else resolved_api_key[0]
    mindroom_api_key_source = None if resolved_api_key is None else resolved_api_key[2]
    return _ApiAuthSettings(
        supabase_url=runtime_paths.env_value("SUPABASE_URL"),
        supabase_anon_key=runtime_paths.env_value("SUPABASE_ANON_KEY"),
        account_id=runtime_paths.env_value("ACCOUNT_ID"),
        mindroom_api_key=mindroom_api_key,
        mindroom_api_key_source=mindroom_api_key_source,
        public_url=runtime_paths.env_value("MINDROOM_PUBLIC_URL"),
        dashboard_origin=dashboard,
        platform_sso_url=_env_text(runtime_paths, "MINDROOM_PLATFORM_SSO_URL"),
        platform_sso_secret=_env_text(runtime_paths, "MINDROOM_PLATFORM_SSO_SECRET"),
        trusted_upstream=trusted_upstream,
    )


def _platform_auth_credentials(settings: _ApiAuthSettings) -> tuple[str, str] | None:
    """Return the Supabase URL and anon key when platform authentication owns dashboard requests."""
    if settings.supabase_url and settings.supabase_anon_key:
        return settings.supabase_url, settings.supabase_anon_key
    return None


def dashboard_requires_credential(runtime_paths: RuntimePaths) -> bool:
    """Return whether dashboard requests need a credential instead of being authorized by reachability alone."""
    settings = _build_auth_settings(runtime_paths)
    return (
        settings.trusted_upstream.enabled
        or _platform_auth_credentials(settings) is not None
        or bool(settings.mindroom_api_key)
    )


def _env_text(runtime_paths: RuntimePaths, name: str) -> str | None:
    value = runtime_paths.env_value(name)
    return None if value is None else value.strip()


def _build_trusted_upstream_auth_settings(runtime_paths: RuntimePaths) -> _TrustedUpstreamAuthSettings:
    """Read trusted-upstream auth settings from one runtime context."""
    return _TrustedUpstreamAuthSettings(
        enabled=runtime_paths.env_flag("MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED"),
        jwt_header=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_JWT_HEADER"),
        jwks_url=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_JWKS_URL"),
        audience=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_JWT_AUDIENCE"),
        issuer=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_JWT_ISSUER"),
        email_claim=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_JWT_EMAIL_CLAIM") or "email",
        user_id_claim=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_JWT_USER_ID_CLAIM"),
        matrix_user_id_claim=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_JWT_MATRIX_USER_ID_CLAIM"),
        email_to_matrix_user_id_template=_env_text(
            runtime_paths,
            "MINDROOM_TRUSTED_UPSTREAM_EMAIL_TO_MATRIX_USER_ID_TEMPLATE",
        ),
        email_domain=_env_text(runtime_paths, "MINDROOM_TRUSTED_UPSTREAM_EMAIL_DOMAIN"),
    )


def _build_trusted_upstream_jwt_client(settings: _TrustedUpstreamAuthSettings) -> _TrustedUpstreamJwksCache | None:
    """Return a short-lived JWKS cache for trusted-upstream auth."""
    if not settings.enabled or settings.jwks_url is None:
        return None
    return _TrustedUpstreamJwksCache(settings.jwks_url)


def _app_auth_state(api_app: FastAPI, runtime_paths: RuntimePaths) -> ApiAuthState:
    """Return the app's auth state for `runtime_paths`, rebuilt when the app last built it for another runtime."""
    app_state = get_app_state(api_app)
    with _auth_state_build_lock:
        state = app_state.api_auth_state
        if state is None or state.runtime_paths != runtime_paths:
            settings = _build_auth_settings(runtime_paths)
            state = ApiAuthState(
                runtime_paths=runtime_paths,
                settings=settings,
                supabase_auth=_init_supabase_auth(runtime_paths, settings),
                trusted_upstream_jwt_client=_build_trusted_upstream_jwt_client(settings.trusted_upstream),
            )
            app_state.api_auth_state = state
        return state


def _request_auth_state(request: Request) -> ApiAuthState:
    """Return the auth state of the request's pinned runtime, resolved once so it never changes mid-request."""
    resolved = request.scope.get(_AUTH_STATE_SCOPE_KEY)
    if isinstance(resolved, ApiAuthState):
        return resolved
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    state = _app_auth_state(request.app, snapshot.runtime_paths)
    request.scope[_AUTH_STATE_SCOPE_KEY] = state
    return state


def _init_supabase_auth(
    runtime_paths: RuntimePaths,
    settings: _ApiAuthSettings,
) -> _SupabaseClientProtocol | None:
    """Initialize Supabase auth client when credentials are configured."""
    credentials = _platform_auth_credentials(settings)
    if credentials is None:
        return None

    try:
        with optional_dependency_environment():
            create_client = importlib.import_module("supabase").create_client
    except ModuleNotFoundError:
        disabled_hint = ""
        if not auto_install_enabled(runtime_paths):
            disabled_hint = " Auto-install is disabled by MINDROOM_NO_AUTO_INSTALL_TOOLS."
        if not auto_install_optional_extra_for_import_retry("supabase", runtime_paths):
            msg = (
                "SUPABASE_URL and SUPABASE_ANON_KEY are set but the 'supabase' package is not available."
                f"{disabled_hint} Install it with: pip install 'mindroom[supabase]'"
            )
            raise ImportError(msg) from None
        with optional_dependency_environment():
            create_client = importlib.import_module("supabase").create_client

    return cast("_SupabaseClientProtocol", create_client(*credentials))


def _extract_bearer_token(authorization: str | None) -> str | None:
    """Return the bearer token value from an Authorization header."""
    scheme, _, token = (authorization or "").partition(" ")
    return (token.strip() or None) if scheme.lower() == "bearer" else None


def _validated_trusted_upstream_email_to_matrix_template(settings: _TrustedUpstreamAuthSettings) -> str | None:
    """Return the configured email-to-Matrix template after validating it."""
    template = settings.email_to_matrix_user_id_template
    if template is None:
        return None
    try:
        validate_email_to_matrix_mapping(template, settings.email_domain)
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Trusted upstream email mapping requires a valid template and MINDROOM_TRUSTED_UPSTREAM_EMAIL_DOMAIN"
            ),
        ) from exc
    return template


def _trusted_upstream_required_jwt_setting(value: str | None, env_name: str) -> str:
    if value is None:
        raise HTTPException(
            status_code=500,
            detail=f"Trusted upstream auth is enabled but {env_name} is not set",
        )
    return value


async def _verified_trusted_upstream_jwt_claims(
    request: Request,
    jwt_client: _TrustedUpstreamJwksCache,
    *,
    header: str,
    audience: str,
    issuer: str,
    required_claims: tuple[str, ...],
    invalid_detail: str,
    algorithms: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Verify one configured upstream JWT and return its claims."""
    token = (request.headers.get(header) or "").strip()
    if not token:
        raise HTTPException(status_code=401, detail=f"Missing trusted upstream JWT header: {header}")
    if len(token.encode("utf-8")) > _JWT_MAX_BYTES:
        logger.warning("Trusted upstream JWT rejected", detail=invalid_detail, error="too_large")
        raise HTTPException(status_code=401, detail=invalid_detail)

    try:
        unverified_header = jwt.get_unverified_header(token)
        kid = unverified_header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise jwt.InvalidTokenError
        if algorithms is not None and unverified_header.get("alg") not in algorithms:
            raise jwt.InvalidAlgorithmError
        signing_key = await jwt_client.get_signing_key(kid)
        accepted_algorithms = algorithms
        if accepted_algorithms is None:
            algorithm = signing_key.algorithm_name
            if algorithm is None:
                raise jwt.InvalidTokenError
            accepted_algorithms = (algorithm,)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=accepted_algorithms,
            audience=audience,
            issuer=issuer,
            options={"require": list(required_claims)},
        )
    except PyJWTError as exc:
        if isinstance(exc, jwt.PyJWKClientConnectionError):
            # PyJWT refuses JWKS redirects, so a URL that redirects never yields keys.
            redirected = isinstance(exc.__cause__, HTTPError) and 300 <= exc.__cause__.code < 400
            # Name the setting, not its value: the URL may carry a credential in its query string.
            logger.warning(
                "Trusted upstream JWKS fetch failed",
                setting="MINDROOM_TRUSTED_UPSTREAM_JWKS_URL",
                reason="redirect refused; configure the direct JWKS URL" if redirected else "unreachable",
            )
        # PyJWT messages can quote unverified header text such as `kid`, so log only the class and a missing claim.
        logger.warning(
            "Trusted upstream JWT rejected",
            detail=invalid_detail,
            error=type(exc).__name__,
            claim=exc.claim if isinstance(exc, jwt.MissingRequiredClaimError) else None,
        )
        raise HTTPException(status_code=401, detail=invalid_detail) from exc
    return claims


async def _trusted_upstream_auth_user(
    request: Request,
    settings: _TrustedUpstreamAuthSettings,
    jwt_client: _TrustedUpstreamJwksCache | None,
) -> AuthUser | None:
    """Return the browser user the gateway's signed assertion names, when trusted upstream auth is on."""
    if not settings.enabled:
        return None
    header = _trusted_upstream_required_jwt_setting(settings.jwt_header, "MINDROOM_TRUSTED_UPSTREAM_JWT_HEADER")
    audience = _trusted_upstream_required_jwt_setting(settings.audience, "MINDROOM_TRUSTED_UPSTREAM_JWT_AUDIENCE")
    issuer = _trusted_upstream_required_jwt_setting(settings.issuer, "MINDROOM_TRUSTED_UPSTREAM_JWT_ISSUER")
    _trusted_upstream_required_jwt_setting(settings.jwks_url, "MINDROOM_TRUSTED_UPSTREAM_JWKS_URL")
    if jwt_client is None:
        raise HTTPException(
            status_code=500,
            detail="Trusted upstream auth is enabled but JWKS validation is not configured",
        )

    required_claims = ["exp", "iss", "aud", settings.email_claim]
    if settings.user_id_claim is not None:
        required_claims.append(settings.user_id_claim)
    if settings.matrix_user_id_claim is not None:
        required_claims.append(settings.matrix_user_id_claim)
    claims = await _verified_trusted_upstream_jwt_claims(
        request,
        jwt_client,
        header=header,
        audience=audience,
        issuer=issuer,
        required_claims=tuple(required_claims),
        invalid_detail="Invalid trusted upstream JWT",
    )

    email = _trusted_upstream_jwt_string_claim(claims, settings.email_claim)
    user_id = (
        _trusted_upstream_jwt_string_claim(claims, settings.user_id_claim)
        if settings.user_id_claim is not None
        else None
    )
    matrix_user_id_claim = (
        _trusted_upstream_jwt_string_claim(claims, settings.matrix_user_id_claim)
        if settings.matrix_user_id_claim is not None
        else None
    )
    matrix_user_id = _trusted_upstream_matrix_user_id(settings, email, matrix_user_id_claim)
    if matrix_user_id is None:
        return AuthUser(user_id=user_id or email, email=email, source=AuthSource.TRUSTED_UPSTREAM)
    return SignedMatrixUser(
        user_id=user_id or email,
        email=email,
        source=AuthSource.TRUSTED_UPSTREAM,
        matrix_user_id=matrix_user_id,
    )


def _trusted_upstream_jwt_string_claim(claims: dict[str, Any], claim_name: str) -> str:
    claim = claims.get(claim_name)
    if not isinstance(claim, str) or not claim.strip():
        raise HTTPException(status_code=401, detail="Invalid trusted upstream JWT")
    return claim.strip()


def _trusted_upstream_matrix_user_id(
    settings: _TrustedUpstreamAuthSettings,
    email: str,
    matrix_user_id_claim: str | None,
) -> str | None:
    """Return the signed Matrix claim, else the Matrix user the email template names, else None."""
    if settings.matrix_user_id_claim is not None:
        matrix_user_id = try_parse_historical_matrix_user_id(matrix_user_id_claim)
        if matrix_user_id is None:
            raise HTTPException(status_code=401, detail="Invalid trusted upstream Matrix user id")
        return matrix_user_id
    template = _validated_trusted_upstream_email_to_matrix_template(settings)
    if template is None:
        return None
    try:
        return matrix_user_id_from_email(email, template, settings.email_domain)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid trusted upstream email identity") from exc


def _supabase_auth_error_class() -> type[Exception]:
    """Return Supabase's AuthError class for narrow exception handling at the auth boundary."""
    return cast("type[Exception]", importlib.import_module("supabase_auth.errors").AuthError)


async def _validate_supabase_token(token: str, auth_state: ApiAuthState) -> _SupabaseUserProtocol | None:
    """Validate a Supabase access token and return the authenticated user."""
    if auth_state.supabase_auth is None:
        return None
    # Supabase access tokens are JWTs, so any other bearer value is rejected without a network call.
    if len(token) > _JWT_MAX_BYTES or _SUPABASE_TOKEN_SHAPE.fullmatch(token) is None:
        return None

    try:
        async with _supabase_token_checks:
            response = await asyncio.to_thread(auth_state.supabase_auth.auth.get_user, token)
    except _supabase_auth_error_class():
        return None

    if not response or not response.user:
        return None

    return response.user


def _verified_platform_sso_claims(
    request: Request,
    settings: _ApiAuthSettings,
    token: str,
    *,
    token_type: str,
    required_claims: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Verify a platform login ticket or session signed with this instance's own SSO key."""
    audience = deployment_origin(settings.public_url, str(request.base_url))
    if settings.platform_sso_secret is None or audience is None:
        raise HTTPException(status_code=401, detail="Missing or invalid credentials")
    try:
        claims = jwt.decode(
            token,
            settings.platform_sso_secret,
            algorithms=["HS256"],
            audience=audience,
            leeway=_PLATFORM_SSO_CLOCK_SKEW_SECONDS,
            options={"require": ["typ", "aud", "sub", "iat", "exp", *required_claims]},
        )
    except PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid platform login") from exc
    subject = claims["sub"]
    email = claims.get("email")
    if (
        claims["typ"] != token_type
        or not isinstance(subject, str)
        or not subject
        or (email is not None and not isinstance(email, str))
    ):
        raise HTTPException(status_code=401, detail="Invalid platform login")
    return claims


async def _platform_user_identity(
    request: Request,
    authorization: str | None,
    auth_state: ApiAuthState,
) -> tuple[str, str | None]:
    """Return the user from a Supabase bearer token or this instance's platform session cookie."""
    bearer_token = _extract_bearer_token(authorization)
    if bearer_token is not None:
        user = await _validate_supabase_token(bearer_token, auth_state)
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        return user.id, user.email

    session_token = request.cookies.get(_PLATFORM_SESSION_COOKIE_NAME)
    if not session_token:
        raise HTTPException(status_code=401, detail="Missing or invalid credentials")
    claims = _verified_platform_sso_claims(
        request,
        auth_state.settings,
        session_token,
        token_type=_PLATFORM_SESSION_TYPE,
    )
    return claims["sub"], claims.get("email")


def _consume_platform_sso_ticket(ticket_id: object, expires_at: int) -> None:
    """Accept each platform login ticket once while it can still verify."""
    now = time.time()
    for used_id, used_expires_at in list(_used_platform_sso_ticket_ids.items()):
        if used_expires_at + _PLATFORM_SSO_CLOCK_SKEW_SECONDS < now:
            del _used_platform_sso_ticket_ids[used_id]
    if not isinstance(ticket_id, str) or not ticket_id or ticket_id in _used_platform_sso_ticket_ids:
        raise HTTPException(status_code=401, detail="Invalid platform login")
    _used_platform_sso_ticket_ids[ticket_id] = expires_at


async def request_has_frontend_access(request: Request) -> bool:
    """Return whether the current request may load the dashboard UI."""
    if _is_connections_path(request.scope["path"]):
        # The portal page is a static shell that signs itself in; its APIs authenticate every request.
        return True
    try:
        auth_user = await authenticate_user(request, request.headers.get("authorization"))
    except HTTPException as exc:
        # Only a missing or invalid credential falls through to the login page.
        if exc.status_code not in {401, 403}:
            raise
        return False
    _require_connections_route_authorized(request, auth_user)
    return True


def sanitize_next_path(next_path: str | None) -> str:
    """Normalize redirect targets to an absolute in-app path."""
    if not next_path or not next_path.startswith("/") or _leaves_dashboard_origin(next_path):
        return "/"
    return next_path


def _leaves_dashboard_origin(next_path: str) -> bool:
    """Return whether a browser may resolve one target outside the dashboard origin."""
    candidate = next_path
    for _ in range(_REDIRECT_TARGET_DECODE_PASSES):
        if _is_offsite_candidate(candidate):
            return True
        decoded = unquote(candidate)
        if decoded == candidate:
            return False
        candidate = decoded
    return _is_offsite_candidate(candidate)


def _is_offsite_candidate(candidate: str) -> bool:
    """Return whether one decoded target reads as protocol-relative to a browser's URL parser."""
    # The WHATWG URL parser removes ASCII tab and newline before parsing, so "/\t/evil.com"
    # resolves to the scheme-relative "//evil.com". Reject every C0 control character instead of
    # replaying that removal, since no in-app path needs one.
    if any(character < " " for character in candidate):
        return True
    return candidate.replace("\\", "/").startswith("//")


def request_path_with_query(request: Request) -> str:
    """Return this request's path with its query string, for a redirect back to it."""
    path = request.url.path
    query = request.url.query
    return f"{path}?{query}" if query else path


_DASHBOARD_CORS_ALLOWED_ORIGINS_ENV = "MINDROOM_DASHBOARD_CORS_ALLOWED_ORIGINS"
_DASHBOARD_CORS_ALLOW_ALL_ORIGINS_ENV = "MINDROOM_DASHBOARD_CORS_ALLOW_ALL_ORIGINS"
_DEFAULT_DASHBOARD_CORS_ALLOWED_ORIGINS = (
    "http://localhost:3003",
    "http://localhost:5173",
    "http://127.0.0.1:3003",
    "http://127.0.0.1:5173",
)


def _hosted_browser_origins(runtime_paths: RuntimePaths) -> list[str]:
    """Return hosted browser origins allowed to make credentialed API calls."""
    return list(
        dict.fromkeys(
            origin
            for origin in (
                normalized_origin(runtime_paths.env_value("MINDROOM_PUBLIC_URL")),
                normalized_origin(runtime_paths.env_value("MINDROOM_PLATFORM_LOGIN_URL")),
            )
            if origin is not None
        ),
    )


def dashboard_cors_origins(runtime_paths: RuntimePaths) -> tuple[str, ...]:
    """Return the browser origins the dashboard API serves cross-origin; `("*",)` when every origin is allowed.

    `MINDROOM_DASHBOARD_CORS_ALLOW_ALL_ORIGINS` allows every origin. Otherwise
    `MINDROOM_DASHBOARD_CORS_ALLOWED_ORIGINS` lists them; unset, a hosted instance allows its own origins and any
    other instance the local development servers.
    """
    if runtime_paths.env_flag(_DASHBOARD_CORS_ALLOW_ALL_ORIGINS_ENV):
        return ("*",)
    configured_origins = runtime_paths.env_value(_DASHBOARD_CORS_ALLOWED_ORIGINS_ENV)
    if configured_origins is None:
        hosted_origins = tuple(_hosted_browser_origins(runtime_paths))
        if hosted_origins:
            return hosted_origins
        return _DEFAULT_DASHBOARD_CORS_ALLOWED_ORIGINS
    origins = tuple(origin for origin in (part.strip() for part in configured_origins.split(",")) if origin)
    return origins or _DEFAULT_DASHBOARD_CORS_ALLOWED_ORIGINS


def _platform_redirect_target(request: Request, auth_settings: _ApiAuthSettings, next_path: str | None) -> str:
    origin = normalized_origin(auth_settings.public_url)
    if origin is None:
        return str(request.url)
    path = sanitize_next_path(next_path or request_path_with_query(request))
    return f"{origin}{path}"


def login_redirect_for_request(request: Request, *, next_path: str | None = None) -> RedirectResponse | None:
    """Return the dashboard login redirect for one browser request when configured."""
    auth_settings = _request_auth_state(request).settings
    if auth_settings.trusted_upstream.enabled:
        return None
    if _platform_auth_credentials(auth_settings) is not None:
        if not (auth_settings.platform_sso_url and auth_settings.platform_sso_secret):
            return None
        redirect_to = quote(_platform_redirect_target(request, auth_settings, next_path), safe="")
        return RedirectResponse(f"{auth_settings.platform_sso_url}?redirect_to={redirect_to}")
    if auth_settings.mindroom_api_key:
        login_target = sanitize_next_path(next_path or request_path_with_query(request))
        return RedirectResponse(f"/login?{urlencode({'next': login_target})}")
    return None


def _standalone_login_key_hint(
    runtime_paths: RuntimePaths,
    api_key_source: EnvValueSource | None,
) -> str:
    """Return the login page hint paragraph for where `MINDROOM_API_KEY` is configured."""
    if api_key_source == "process_env":
        return "<p>Check <code>MINDROOM_API_KEY</code> in the environment configured for your MindRoom service.</p>"
    if api_key_source == "env_file":
        env_path = html.escape(str(runtime_paths.env_path))
        return f"<p>Find it in <code>{env_path}</code> as <code>MINDROOM_API_KEY=...</code>.</p>"
    return (
        "<p>Check <code>MINDROOM_API_KEY</code> in the environment configured for your MindRoom service "
        "or in the <code>.env</code> file beside <code>config.yaml</code>.</p>"
    )


def _render_standalone_login_page(
    next_path: str,
    runtime_paths: RuntimePaths,
    api_key_source: EnvValueSource | None = None,
) -> str:
    """Return the standalone dashboard login page."""
    next_path_js = (
        json.dumps(next_path)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    key_hint = _standalone_login_key_hint(runtime_paths, api_key_source)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MindRoom Login</title>
  <style>
    body {{
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      background: #f6f4ef;
      color: #1f2523;
      font-family: system-ui, sans-serif;
    }}
    form {{
      width: min(24rem, calc(100vw - 2rem));
      padding: 1.5rem;
      border: 1px solid #d2cbbd;
      border-radius: 1rem;
      background: #fffdf7;
      box-shadow: 0 1rem 3rem rgba(31, 37, 35, 0.08);
    }}
    h1 {{
      margin: 0 0 0.75rem;
      font-size: 1.4rem;
    }}
    p {{
      margin: 0 0 1rem;
      color: #5d655f;
    }}
    code {{
      padding: 0.1rem 0.3rem;
      border-radius: 0.35rem;
      background: #f1ece0;
      font-size: 0.92em;
    }}
    input, button {{
      box-sizing: border-box;
      width: 100%;
      border-radius: 0.75rem;
      font: inherit;
    }}
    input {{
      margin-bottom: 0.75rem;
      padding: 0.8rem 0.9rem;
      border: 1px solid #c7cfc7;
      background: white;
    }}
    button {{
      padding: 0.85rem 1rem;
      border: 0;
      background: #1f2523;
      color: white;
      cursor: pointer;
    }}
    #error {{
      min-height: 1.25rem;
      margin-top: 0.75rem;
      color: #b42318;
    }}
  </style>
</head>
<body>
  <form id="login-form">
    <h1>MindRoom Dashboard</h1>
    <p>Enter the dashboard API key to continue.</p>
    {key_hint}
    <input id="api-key" name="api-key" type="password" autocomplete="current-password" autofocus>
    <button type="submit">Continue</button>
    <div id="error" role="alert"></div>
  </form>
  <script>
    const nextPath = {next_path_js};
    const form = document.getElementById("login-form");
    const input = document.getElementById("api-key");
    const error = document.getElementById("error");

    form.addEventListener("submit", async (event) => {{
      event.preventDefault();
      error.textContent = "";
      const response = await fetch("/api/auth/session", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ api_key: input.value }}),
      }});
      if (response.ok) {{
        const target = new URL(nextPath, window.location.origin);
        window.location.assign(target.origin === window.location.origin ? target.href : "/");
        return;
      }}
      error.textContent = "Invalid API key.";
      input.select();
    }});
  </script>
</body>
</html>"""


def _is_connections_path(path: str) -> bool:
    """Recognize only the dedicated personal frontend and API path segments."""
    return any(path == prefix or path.startswith(f"{prefix}/") for prefix in ("/connections", "/api/connections"))


def _is_oauth_popup_path(path: str, actions: frozenset[str]) -> bool:
    """Recognize exactly `/api/oauth/{provider}/{action}` for one of `actions`."""
    parts = path.split("/")
    return len(parts) == 5 and parts[1:3] == ["api", "oauth"] and bool(parts[3]) and parts[4] in actions


def allow_connections_session_for_oauth_flow(request: Request) -> None:
    """Let this OAuth route authenticate with the Connections session.

    Callers grant it on a callback whose flow a session started, and on a connect or reset link whose token names
    the one requester the session must then be.
    """
    request.scope[_CONNECTIONS_SESSION_FLOW_SCOPE_KEY] = True


def _connections_session_path_honored(request: Request) -> bool:
    """Honor sessions on portal paths, OAuth success pages, and published reports; on other OAuth routes only when granted."""
    path = request.scope["path"]
    if _is_oauth_popup_path(path, frozenset({"authorize", "callback", "reset"})):
        return request.scope.get(_CONNECTIONS_SESSION_FLOW_SCOPE_KEY) is True
    # Only GET: the dashboard shell answers HEAD on every path.
    published_report = request.method == "GET" and path.startswith("/reports/public/pub_")
    return _is_connections_path(path) or _is_oauth_popup_path(path, frozenset({"success"})) or published_report


def _read_request_connections_session(request: Request) -> ConnectionsSession | None:
    """Return the valid Connections session this request's cookie carries, on any path; callers decide where it counts."""
    return _connections_cookie(request, _request_auth_state(request).settings.public_url)


def _connections_cookie(request: Request, public_url: str | None) -> ConnectionsSession | None:
    cookie = connections_session_cookie(deployment_origin(public_url, str(request.base_url)))
    token = request.cookies.get(cookie)
    return read_connections_session(token, now=time.time()) if token else None


def connections_session_owner_current(request: Request, user_id: str, paths: RuntimePaths) -> bool:
    """Confirm the cookie used for a long-running Connections operation is still live."""
    session = _connections_cookie(request, paths.env_value("MINDROOM_PUBLIC_URL"))
    return session is not None and session.matrix_user_id == user_id


def non_administrator_chat_redirect(request: Request) -> RedirectResponse | None:
    """Send someone signed in to Connections who is no administrator back to the MindRoom Chat that signed them in.

    The dashboard is for administrators, so its login is a dead end for them, as when they trim `/connections` off the
    portal's address. An administrator whose sign-in the dashboard does not accept keeps the login, and so does the
    owner, who may hold the API key without being listed in `administrators`.
    """
    session = _read_request_connections_session(request)
    if session is None:
        return None
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    paths = snapshot.runtime_paths
    server_origin = deployment_origin(paths.env_value("MINDROOM_PUBLIC_URL"), str(request.base_url))
    chat_origin = connections_chat_origin(paths, server_origin, signed_in_from=session.chat_origin)
    owner = paths.env_value("MINDROOM_OWNER_USER_ID")
    if chat_origin is None or session.matrix_user_id == owner or is_administrator(session.matrix_user_id, snapshot):
        return None
    return RedirectResponse(f"{chat_origin}/")


def _connections_session_auth_user(request: Request) -> SignedMatrixUser | None:
    """Return the Connections session identity.

    It is honored on portal paths, on OAuth routes whose handler granted it (`allow_connections_session_for_oauth_flow`),
    and on dashboard routes for an administrator whose sign-in the homeserver bound to this deployment, outside hosted
    platform mode and never on OAuth callbacks without that grant.
    """
    auth_state = _request_auth_state(request)
    session = _read_request_connections_session(request)
    if session is None:
        return None
    if not _connections_session_path_honored(request) and not (
        session.dashboard
        and not _is_oauth_popup_path(request.scope["path"], frozenset({"callback"}))
        and auth_state.supabase_auth is None
        and is_administrator(session.matrix_user_id, config_lifecycle.bind_current_request_snapshot(request))
    ):
        return None
    matrix_user_id = session.matrix_user_id
    return SignedMatrixUser(
        user_id=matrix_user_id,
        email=None,
        source=AuthSource.MATRIX_OPENID,
        matrix_user_id=matrix_user_id,
    )


def is_administrator(matrix_user_id: str | None, snapshot: config_lifecycle.ApiSnapshot) -> bool:
    """Return whether a signed Matrix user is a platform administrator in the snapshot's config."""
    return (
        matrix_user_id is not None
        and snapshot.runtime_config is not None
        and is_platform_administrator(matrix_user_id, snapshot.runtime_config, snapshot.runtime_paths)
    )


def _require_connections_route_authorized(request: Request, auth_user: AuthUser) -> None:
    """Keep trusted personal users outside administrator routes while `MINDROOM_CONNECTIONS_AGENT` is set."""
    if not _request_auth_state(request).settings.trusted_upstream.enabled:
        return
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    if not _env_text(snapshot.runtime_paths, "MINDROOM_CONNECTIONS_AGENT"):
        return
    path = request.scope["path"]
    if _is_oauth_popup_path(path, frozenset({"callback", "success", "reset"})):
        # These handlers independently validate their state or reset capability.
        return
    if is_administrator(auth_user.matrix_user_id, snapshot):
        return
    if _is_browser_page_request(request):
        # A user who opens a dashboard page lands on their own page, which says why, instead of a JSON refusal.
        raise HTTPException(
            status_code=303,
            detail="Administrator access required",
            headers={"Location": "/connections?notice=admin-only"},
        )
    raise HTTPException(status_code=403, detail="Administrator access required")


def _is_browser_page_request(request: Request) -> bool:
    """Recognize a browser loading a page: a GET that accepts HTML, outside the API."""
    path = request.scope["path"]
    return (
        request.method == "GET"
        and "text/html" in request.headers.get("accept", "").lower()
        and path != "/api"
        and not path.startswith("/api/")
    )


async def require_connections_user(request: Request) -> SignedMatrixUser:
    """Authenticate a Connections user through a portal session or a signed upstream Matrix identity."""
    auth_user = _connections_session_auth_user(request)
    if auth_user is not None:
        bind_request_auth_user(request, auth_user)
    else:
        if not _request_auth_state(request).settings.trusted_upstream.enabled:
            # Without a signed upstream identity, only a portal session can authenticate, so ask the page to sign in.
            raise HTTPException(status_code=401, detail=CONNECTIONS_SIGN_IN_REQUIRED)
        auth_user = await _require_signed_matrix_user(request, label="Connections")
    page_user = request.headers.get(CONNECTIONS_USER_HEADER)
    if page_user is not None and page_user != auth_user.matrix_user_id:
        # Sessions and upstream identities are browser-wide, so a page showing another account must reload.
        raise HTTPException(status_code=401, detail="This page shows another account. Reload this page.")
    return auth_user


def trusted_upstream_email_to_matrix_user_id(request: Request) -> Callable[[str], str | None] | None:
    """Return how the email-to-Matrix template turns an email into its Matrix user, or None when the email does not decide it."""
    settings = _request_auth_state(request).settings.trusted_upstream
    # In `_trusted_upstream_matrix_user_id`, a signed Matrix claim wins over the email template, which then names no one.
    if settings.enabled and settings.matrix_user_id_claim is not None:
        return None
    template = _validated_trusted_upstream_email_to_matrix_template(settings)
    if template is None:
        return None

    def matrix_user_id(email: str) -> str | None:
        try:
            return matrix_user_id_from_email(email, template, settings.email_domain)
        except ValueError:
            return None

    return matrix_user_id


async def require_personal_user(request: Request) -> SignedMatrixUser:
    """Authenticate personal read APIs without granting administrator access."""
    return await _require_signed_matrix_user(request, label="Personal APIs")


async def require_usage_service(request: Request) -> None:
    """Authenticate the dedicated usage-export service without creating a user identity."""
    await _require_service_jwt(
        request,
        audience_env="MINDROOM_USAGE_SERVICE_JWT_AUDIENCE",
        client_id_env="MINDROOM_USAGE_SERVICE_CLIENT_ID",
        unconfigured_detail="Usage export service authentication is not configured",
        invalid_detail="Invalid usage service JWT",
    )


async def require_budget_service(request: Request) -> None:
    """Authenticate the dedicated budget service without creating a user identity."""
    await _require_service_jwt(
        request,
        audience_env="MINDROOM_BUDGET_SERVICE_JWT_AUDIENCE",
        client_id_env="MINDROOM_BUDGET_SERVICE_CLIENT_ID",
        unconfigured_detail="Budget service authentication is not configured",
        invalid_detail="Invalid budget service JWT",
    )


async def _require_service_jwt(
    request: Request,
    *,
    audience_env: str,
    client_id_env: str,
    unconfigured_detail: str,
    invalid_detail: str,
) -> None:
    """Require a trusted-upstream service assertion for one dedicated audience and client ID."""
    auth_state = _request_auth_state(request)
    settings = auth_state.settings.trusted_upstream
    audience = _env_text(auth_state.runtime_paths, audience_env)
    client_id = _env_text(auth_state.runtime_paths, client_id_env)
    if (
        not settings.enabled
        or settings.jwt_header is None
        or settings.jwks_url is None
        or settings.audience is None
        or settings.issuer is None
        or audience is None
        or client_id is None
        or auth_state.trusted_upstream_jwt_client is None
    ):
        raise HTTPException(status_code=503, detail=unconfigured_detail)

    claims = await _verified_trusted_upstream_jwt_claims(
        request,
        auth_state.trusted_upstream_jwt_client,
        header=settings.jwt_header,
        audience=audience,
        issuer=settings.issuer,
        algorithms=("RS256",),
        required_claims=("exp", "iat", "iss", "aud", "type", "common_name"),
        invalid_detail=invalid_detail,
    )

    # Cloudflare sends `sub: ""` for service tokens but has also sent none at all; a person's `sub` is never empty.
    if claims.get("type") != "app":
        failed_check = "type"
    elif claims.get("sub", "") != "":
        failed_check = "sub"
    elif not isinstance(claims.get("common_name"), str) or claims["common_name"] != client_id:
        failed_check = "common_name"
    else:
        return
    logger.warning("Service JWT rejected", detail=invalid_detail, failed_check=failed_check)
    raise HTTPException(status_code=401, detail=invalid_detail)


async def _require_signed_matrix_user(request: Request, *, label: str) -> SignedMatrixUser:
    auth_state = _request_auth_state(request)
    settings = auth_state.settings.trusted_upstream
    if not settings.enabled:
        raise HTTPException(status_code=403, detail=f"{label} require trusted signed authentication")
    auth_user = await _trusted_upstream_auth_user(request, settings, auth_state.trusted_upstream_jwt_client)
    if not isinstance(auth_user, SignedMatrixUser):
        raise HTTPException(status_code=403, detail=f"{label} require a verified Matrix identity")
    return bind_request_auth_user(request, auth_user)


def _reached_dashboard_host(request: Request, settings: _ApiAuthSettings) -> bool:
    """Return whether this request reached the dashboard's own host, which startup keeps apart from the public one."""
    # Behind a TLS-terminating proxy the request's scheme may differ from the browser's, but its Host header,
    # port included, does not.
    dashboard = settings.dashboard_origin
    return dashboard is not None and request.url.netloc.lower() == urlsplit(dashboard).netloc


def browser_origin(request: Request) -> str | None:
    """Return the origin the browser opened MindRoom at: the dashboard's own host, else the deployment origin."""
    settings = _request_auth_state(request).settings
    if _reached_dashboard_host(request, settings):
        return settings.dashboard_origin
    return deployment_origin(settings.public_url, str(request.base_url))


def dashboard_host_public_origin(request: Request) -> str | None:
    """Return the public origin when this request reached the dashboard's own host from `MINDROOM_DASHBOARD_URL`."""
    settings = _request_auth_state(request).settings
    return normalized_origin(settings.public_url) if _reached_dashboard_host(request, settings) else None


def dashboard_link(request: Request) -> str:
    """Return where administrators open the dashboard: `MINDROOM_DASHBOARD_URL` when set, else this origin's `/`."""
    return f"{_request_auth_state(request).settings.dashboard_origin or ''}/"


def oauth_callback_hostname(request: Request) -> str | None:
    """Return the host an OAuth flow started here returns to: the public one when started on the dashboard's host."""
    public = dashboard_host_public_origin(request)
    return urlsplit(public).hostname if public is not None else request.url.hostname


def require_same_origin(
    request: Request,
    expected_origin: str,
    *,
    detail: str = "Browser changes require a same-origin request",
    headers: dict[str, str] | None = None,
) -> None:
    """Reject browser mutations from another origin, including contradictory fetch metadata."""
    if request.headers.get("origin") != expected_origin or request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, detail, headers=headers)


def _require_browser_mutation_origin(request: Request, validated_authorization: str | None = None) -> None:
    if (
        request.method in {"GET", "HEAD", "OPTIONS", "TRACE"}
        or _extract_bearer_token(validated_authorization) is not None
    ):
        return
    origin = browser_origin(request)
    if origin is None:
        raise HTTPException(403, "Browser changes require a valid public origin")
    require_same_origin(request, origin)


async def authenticate_user(request: Request, authorization: str | None = Header(None)) -> AuthUser:
    """Authenticate the request, enforcing account ownership and browser mutation origin."""
    auth_state = _request_auth_state(request)
    session_user = _connections_session_auth_user(request)
    if session_user is not None:
        _require_browser_mutation_origin(request)
        return bind_request_auth_user(request, session_user)

    trusted_auth_user = await _trusted_upstream_auth_user(
        request,
        auth_state.settings.trusted_upstream,
        auth_state.trusted_upstream_jwt_client,
    )
    if trusted_auth_user is not None:
        _require_browser_mutation_origin(request)
        return bind_request_auth_user(request, trusted_auth_user)

    if auth_state.supabase_auth is None:
        mindroom_api_key = auth_state.settings.mindroom_api_key
        if mindroom_api_key:
            bearer = _extract_bearer_token(authorization)
            if bearer is not None:
                if not _api_key_matches(bearer, mindroom_api_key):
                    raise HTTPException(status_code=401, detail="Invalid API key")
            else:
                cookie = request.cookies.get(_standalone_auth_cookie(request), "")
                if not _standalone_session_matches(cookie, mindroom_api_key):
                    raise HTTPException(status_code=401, detail="Missing or invalid credentials")
            _require_browser_mutation_origin(request, authorization)
        else:
            # Without a credential, only where the request comes from authorizes it.
            rejection = open_access_rejection(request.headers, request.method, auth_state.runtime_paths)
            if rejection is not None:
                raise HTTPException(rejection.status_code, rejection.detail)
        return bind_request_auth_user(
            request,
            AuthUser(user_id=STANDALONE_USER_ID, email=None, source=AuthSource.STANDALONE),
        )

    user_id, email = await _platform_user_identity(request, authorization, auth_state)
    if auth_state.settings.account_id and user_id != auth_state.settings.account_id:
        raise HTTPException(status_code=403, detail="Forbidden")

    _require_browser_mutation_origin(request, authorization)
    return bind_request_auth_user(request, AuthUser(user_id=user_id, email=email, source=AuthSource.PLATFORM))


async def verify_user(request: Request, authorization: str | None = Header(None)) -> AuthUser:
    """Authenticate a dashboard request and enforce its route access policy."""
    auth_user = await authenticate_user(request, authorization)
    _require_connections_route_authorized(request, auth_user)
    return auth_user


def _standalone_auth_cookie(request: Request) -> str:
    """Name the dashboard sign-in cookie for the origin the browser opened."""
    origin = browser_origin(request)
    plain_http = origin is not None and origin.startswith("http://")
    return _PLAIN_HTTP_STANDALONE_AUTH_COOKIE_NAME if plain_http else _HTTPS_STANDALONE_AUTH_COOKIE_NAME


def _standalone_session_signature(expires_at: str, api_key: str) -> str:
    key_digest = hashlib.sha256(api_key.encode(errors="surrogatepass")).digest()
    return hmac.digest(_STANDALONE_SESSION_SIGNING_KEY, key_digest + expires_at.encode(), "sha256").hex()


def _standalone_session_matches(token: str, api_key: str) -> bool:
    expires_at, _, signature = token.partition(".")
    if not signature or not _api_key_matches(signature, _standalone_session_signature(expires_at, api_key)):
        return False
    return time.time() < int(expires_at)


@router.post("/api/auth/session", include_in_schema=False)
async def create_auth_session(request: Request, payload: _AuthSessionRequest, response: Response) -> dict[str, bool]:
    """Set a same-origin cookie for standalone dashboard auth."""
    auth_state = _request_auth_state(request)
    mindroom_api_key = auth_state.settings.mindroom_api_key
    if auth_state.supabase_auth is not None or not mindroom_api_key:
        raise HTTPException(status_code=404, detail="Dashboard auth is not enabled")

    if not _api_key_matches(payload.api_key, mindroom_api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")

    cookie = _standalone_auth_cookie(request)
    expires_at = str(int(time.time()) + _STANDALONE_SESSION_MAX_AGE_SECONDS)
    response.set_cookie(
        key=cookie,
        value=f"{expires_at}.{_standalone_session_signature(expires_at, mindroom_api_key)}",
        max_age=_STANDALONE_SESSION_MAX_AGE_SECONDS,
        path="/",
        secure=cookie == _HTTPS_STANDALONE_AUTH_COOKIE_NAME,
        httponly=True,
        samesite="lax",
    )
    return {"success": True}


@router.delete("/api/auth/session", include_in_schema=False)
async def clear_auth_session(response: Response) -> dict[str, bool]:
    """Clear the standalone dashboard auth cookie under both of its names."""
    response.delete_cookie(key=_HTTPS_STANDALONE_AUTH_COOKIE_NAME, path="/", secure=True)
    response.delete_cookie(key=_PLAIN_HTTP_STANDALONE_AUTH_COOKIE_NAME, path="/")
    return {"success": True}


@router.get("/api/auth/platform-sso", include_in_schema=False)
async def complete_platform_sso(request: Request, ticket: str, next: str = "/") -> RedirectResponse:  # noqa: A002
    """Exchange a single-use platform login ticket for a host-only dashboard session."""
    auth_state = _request_auth_state(request)
    settings = auth_state.settings
    if auth_state.supabase_auth is None or settings.trusted_upstream.enabled or settings.platform_sso_secret is None:
        raise HTTPException(status_code=404, detail="Platform login is not enabled")

    claims = _verified_platform_sso_claims(
        request,
        settings,
        ticket,
        token_type=_PLATFORM_SSO_TICKET_TYPE,
        required_claims=("jti",),
    )
    _consume_platform_sso_ticket(claims["jti"], int(claims["exp"]))
    if settings.account_id and claims["sub"] != settings.account_id:
        raise HTTPException(status_code=403, detail="Forbidden")

    now = int(time.time())
    session_token = jwt.encode(
        {
            "typ": _PLATFORM_SESSION_TYPE,
            "aud": claims["aud"],
            "sub": claims["sub"],
            "email": claims.get("email"),
            "iat": now,
            "exp": now + _PLATFORM_SESSION_MAX_AGE_SECONDS,
        },
        settings.platform_sso_secret,
        algorithm="HS256",
    )
    response = RedirectResponse(sanitize_next_path(next))
    response.set_cookie(
        key=_PLATFORM_SESSION_COOKIE_NAME,
        value=session_token,
        max_age=_PLATFORM_SESSION_MAX_AGE_SECONDS,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )
    return response


@router.get("/login", include_in_schema=False)
async def standalone_login(request: Request, next: str = "/") -> Response:  # noqa: A002
    """Render the standalone dashboard login form when API-key auth is enabled."""
    auth_state = _request_auth_state(request)
    if auth_state.supabase_auth is not None or not auth_state.settings.mindroom_api_key:
        raise HTTPException(status_code=404, detail="Not found")

    next_path = sanitize_next_path(next)
    if await request_has_frontend_access(request):
        return RedirectResponse(next_path)

    return HTMLResponse(
        _render_standalone_login_page(
            next_path,
            auth_state.runtime_paths,
            api_key_source=auth_state.settings.mindroom_api_key_source,
        ),
    )
