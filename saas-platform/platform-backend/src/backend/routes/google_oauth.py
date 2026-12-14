"""Relay Google OAuth grants without distributing the platform's Google client secret."""

import hmac
import json
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode

import httpx
import jwt
from cryptography.fernet import InvalidToken
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from limits import parse
from limits.storage import MemoryStorage
from limits.strategies import FixedWindowRateLimiter

from backend.config import (
    GOOGLE_OAUTH_ALLOWED_PROVIDERS,
    GOOGLE_OAUTH_CLIENT_ID,
    GOOGLE_OAUTH_CLIENT_SECRET,
    INSTANCE_BASE_DOMAIN,
    PLATFORM_DOMAIN,
    supabase,
)
from backend.deps import limiter
from backend.routes import sso
from backend.services import instances_data, provisioner_service

__all__ = ["NO_STORE", "PREFIX", "router"]

PREFIX = "/oauth/google"
NO_STORE = {"Cache-Control": "no-store"}
router = APIRouter(prefix=PREFIX, include_in_schema=False)
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_SCOPE_PREFIX = "https://www.googleapis.com/auth/"
# Keep these service scopes in sync with the built-in providers in mindroom/oauth/google.py.
_PROVIDER_SCOPES = {
    "google_calendar": (
        "calendar.events",
        "calendar.calendarlist.readonly",
        "calendar.freebusy",
        "calendar.settings.readonly",
    ),
    "google_cloud": ("cloud-platform.read-only",),
    "google_docs": ("documents",),
    "google_drive": ("drive",),
    "google_gmail": ("gmail.modify", "gmail.settings.basic"),
    "google_sheets": ("spreadsheets",),
    "google_tasks": ("tasks",),
}
_IDENTITY_SCOPES = {"openid", "email", "profile", f"{_SCOPE_PREFIX}userinfo.email", f"{_SCOPE_PREFIX}userinfo.profile"}
_TENANT_LIMITER = FixedWindowRateLimiter(MemoryStorage())
_TENANT_LIMIT = parse("120/minute")
_GRANT_PREFIXES = {"code": "mr1c.", "refresh": "mr1r."}


class _TokenError(HTTPException):
    def __init__(self, status: int, error: str, description: str) -> None:
        super().__init__(status, {"error": error, "error_description": description}, headers=NO_STORE)


def _limit_instance(iid: str, endpoint: str) -> None:
    if not _TENANT_LIMITER.hit(_TENANT_LIMIT, endpoint, iid):
        raise HTTPException(429, "Google OAuth relay rate limit exceeded", headers=NO_STORE)


def _allowed_providers() -> tuple[str, ...]:
    providers = tuple(pid for pid in GOOGLE_OAUTH_ALLOWED_PROVIDERS if pid in _PROVIDER_SCOPES)
    if not (GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET and providers):
        raise HTTPException(503, "Google OAuth relay is not configured", headers=NO_STORE)
    return providers


def _url(endpoint: str) -> str:
    return f"https://api.{PLATFORM_DOMAIN}{PREFIX}/{endpoint}"


def _authenticate(secret: str) -> str:
    parts = secret.split(".")
    if len(parts) == 3 and parts[0] == "mr1" and sso._INSTANCE_ID_LABEL.fullmatch(parts[1]) and parts[2].isascii():
        iid, relay_key = parts[1:]
        if hmac.compare_digest(relay_key, provisioner_service.instance_google_oauth_relay_secret(iid)):
            return iid
    raise HTTPException(401, "Invalid relay credentials", headers=NO_STORE)


@router.get("/client", response_model=None)
@limiter.limit("1200/minute")
async def client_metadata(request: Request) -> JSONResponse:
    """Return the public client settings for an authenticated instance."""
    providers = _allowed_providers()
    auth = request.headers.getlist("authorization")
    bearer, _, secret = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
    iid = _authenticate(secret if bearer.lower() == "bearer" else "")
    _limit_instance(iid, "client")
    return JSONResponse(
        {
            "client_id": GOOGLE_OAUTH_CLIENT_ID,
            "redirect_uri": _url("callback"),
            "token_url": _url("token"),
            "allowed_providers": providers,
        },
        headers=NO_STORE,
    )


def _verified_state(token: str, providers: tuple[str, ...]) -> dict[str, Any]:
    try:
        kid = jwt.get_unverified_header(token).get("kid")
        if not isinstance(kid, str) or not sso._INSTANCE_ID_LABEL.fullmatch(kid):
            raise jwt.InvalidTokenError
        claims = jwt.decode(
            token,
            provisioner_service.instance_google_oauth_relay_secret(kid),
            algorithms=["HS256"],
            audience="platform_google_oauth_callback",
            options={"strict_aud": True, "verify_iat": False, "verify_exp": False, "verify_nbf": False},
        )
        now = int(time.time())
        iat, exp = claims.get("iat"), claims.get("exp")
        if (
            claims.get("typ") == "platform_google_oauth_state"
            and claims.get("iid") == kid
            and claims.get("pid") in providers
            and isinstance(claims.get("st"), str)
            and claims["st"]
            and type(iat) is int
            and type(exp) is int
            and iat <= now + 30
            and now < exp <= iat + 900
        ):
            return claims
    except jwt.InvalidTokenError:
        pass
    raise HTTPException(400, "Invalid relay state", headers=NO_STORE)


def _seal(kind: str, iid: str, **claims: object) -> str:
    payload = json.dumps({"iid": iid, "cid": GOOGLE_OAUTH_CLIENT_ID, "typ": kind, **claims}).encode()
    return _GRANT_PREFIXES[kind] + provisioner_service.google_oauth_relay_fernet().encrypt(payload).decode()


def _unseal(handle: str, kind: str, iid: str) -> dict[str, Any]:
    prefix = _GRANT_PREFIXES[kind]
    if handle.startswith(prefix) and handle.isascii():
        try:
            claims = json.loads(provisioner_service.google_oauth_relay_fernet().decrypt(handle[len(prefix) :]))
        except InvalidToken:
            claims = {}
        if claims.get("iid") == iid and claims.get("cid") == GOOGLE_OAUTH_CLIENT_ID and claims.get("typ") == kind:
            return claims
    raise _TokenError(400, "invalid_grant", "Invalid relay grant")


@router.get("/callback", response_model=None)
@limiter.limit("120/minute")
async def callback(request: Request) -> RedirectResponse:
    """Redirect Google's browser response to the instance named in authenticated state."""
    providers = _allowed_providers()
    params = request.query_params
    if any(len(params.getlist(key)) > 1 for key in ("state", "code", "error")):
        raise HTTPException(400, "Ambiguous OAuth callback", headers=NO_STORE)
    claims = _verified_state(params.get("state", ""), providers)
    iid, pid = claims["iid"], claims["pid"]
    result = {"state": claims["st"]}
    if error := params.get("error"):
        result["error"] = error
    elif code := params.get("code"):
        result["code"] = _seal("code", iid, code=code, exp=int(time.time()) + 300)
    else:
        raise HTTPException(400, "Missing authorization result", headers=NO_STORE)
    base_domain = INSTANCE_BASE_DOMAIN or PLATFORM_DOMAIN
    target = f"https://{iid}.{base_domain}/api/oauth/{pid}/callback?{urlencode(result)}"
    return RedirectResponse(target, status_code=302, headers={**NO_STORE, "Referrer-Policy": "no-referrer"})


async def _token_form(request: Request) -> dict[str, str]:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if (
        content_type != "application/x-www-form-urlencoded"
        or request.query_params
        or "authorization" in request.headers
    ):
        raise HTTPException(400, "Expected form data with client_secret_post", headers=NO_STORE)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 32_768:
            raise HTTPException(413, "OAuth token form is too large", headers=NO_STORE)
        body.extend(chunk)
    try:
        pairs = parse_qsl(body.decode(), keep_blank_values=True, errors="strict", max_num_fields=32)
    except ValueError:
        raise HTTPException(400, "Invalid OAuth token form", headers=NO_STORE) from None
    form = dict(pairs)
    if len(form) != len(pairs) or {"client_assertion", "client_assertion_type"} & form.keys():
        raise HTTPException(400, "Ambiguous OAuth token form", headers=NO_STORE)
    return form


def _check_scopes(scopes: list[str], allowed: set[str], *, refreshing: bool) -> None:
    if scopes and set(scopes) <= allowed:
        return
    description = "Google OAuth scopes are missing or not allowed"
    if refreshing:
        raise _TokenError(400, "invalid_grant", description)
    raise _TokenError(403, "invalid_scope", description)


def _google_grant(form: dict[str, str], iid: str, allowed: set[str]) -> tuple[dict[str, str], list[str]]:
    grant = form.get("grant_type")
    if grant == "authorization_code":
        claims = _unseal(form.get("code", ""), "code", iid)
        if claims["exp"] <= time.time():
            raise _TokenError(400, "invalid_grant", "Expired relay code")
        data = {"code": claims["code"], "redirect_uri": _url("callback")}
        if verifier := form.get("code_verifier"):
            data["code_verifier"] = verifier
        return data, []
    if grant == "refresh_token":
        claims = _unseal(form.get("refresh_token", ""), "refresh", iid)
        scopes = claims["scopes"]
        _check_scopes(scopes, allowed, refreshing=True)
        return {"refresh_token": claims["rt"]}, scopes
    raise _TokenError(400, "unsupported_grant_type", "Unsupported OAuth grant type")


async def _require_active_instance(iid: str) -> None:
    unavailable = "Instance status check unavailable"
    if supabase is None:
        raise _TokenError(503, "temporarily_unavailable", unavailable)
    try:
        instance = await run_in_threadpool(instances_data.get_instance, supabase, iid, "status")
    except Exception:  # A DB/transport failure cannot authorize this grant, but it must not revoke it either.
        raise _TokenError(503, "temporarily_unavailable", unavailable) from None
    if instance is not None:
        status = instance.get("status")
        if status in ("running", "restarting"):
            return
        # An instance can become reachable before provisioning records it as running. Don't revoke existing grants.
        if not status or status == "provisioning":
            raise _TokenError(503, "temporarily_unavailable", unavailable)
    raise _TokenError(400, "invalid_grant", "Instance no longer available")


async def _google_token(data: dict[str, str]) -> tuple[int, dict[str, Any]]:
    unavailable = "Google token endpoint unavailable"
    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.post(_GOOGLE_TOKEN_URL, data=data)
        status = response.status_code
        if status >= 500:
            raise _TokenError(503 if status == 503 else 502, "temporarily_unavailable", unavailable)
        payload = response.json()
    except (ValueError, httpx.HTTPError):
        raise _TokenError(502, "temporarily_unavailable", unavailable) from None
    if not isinstance(payload, dict) or not (status == 200 or 400 <= status < 500):
        raise _TokenError(502, "temporarily_unavailable", "Invalid Google token response")
    return status, payload


@router.post("/token", response_model=None)
@limiter.limit("3000/minute")
async def token(request: Request) -> JSONResponse:
    """Redeem a tenant-bound grant with Google and return OAuth2 errors to token clients."""
    try:
        return await _redeem_grant(request)
    except _TokenError as exc:
        return JSONResponse(exc.detail, status_code=exc.status_code, headers=NO_STORE)
    except HTTPException as exc:
        status = 503 if exc.status_code >= 500 else exc.status_code
        error = {401: "invalid_client", 429: "temporarily_unavailable", 503: "temporarily_unavailable"}
        description = "Google OAuth relay unavailable" if status == 503 else exc.detail
        return JSONResponse(
            {"error": error.get(status, "invalid_request"), "error_description": description},
            status_code=status,
            headers=NO_STORE,
        )


async def _redeem_grant(request: Request) -> JSONResponse:
    providers = _allowed_providers()
    form = await _token_form(request)
    if form.get("client_id") != GOOGLE_OAUTH_CLIENT_ID:
        raise HTTPException(401, "Invalid relay credentials", headers=NO_STORE)
    iid = _authenticate(form.get("client_secret", ""))
    _limit_instance(iid, "token")
    await _require_active_instance(iid)
    allowed = _IDENTITY_SCOPES | {f"{_SCOPE_PREFIX}{scope}" for pid in providers for scope in _PROVIDER_SCOPES[pid]}
    data, stored_scopes = _google_grant(form, iid, allowed)
    status, payload = await _google_token(
        {
            **data,
            "grant_type": form["grant_type"],
            "client_id": GOOGLE_OAUTH_CLIENT_ID,
            "client_secret": GOOGLE_OAUTH_CLIENT_SECRET,
        }
    )
    if status != 200:
        return JSONResponse(
            {
                key: value
                for key in ("error", "error_description")
                if isinstance(value := payload.get(key), str)
                and not any(secret in value for secret in (GOOGLE_OAUTH_CLIENT_SECRET, *data.values()))
            },
            status_code=status,
            headers=NO_STORE,
        )
    access_token = payload.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        raise _TokenError(502, "temporarily_unavailable", "Invalid Google token response")
    # Google may omit scope on refresh. In that case only the checked, sealed original grant applies.
    scope = payload.get("scope", " ".join(stored_scopes))
    granted = scope.split() if isinstance(scope, str) else []
    _check_scopes(granted, allowed, refreshing=form["grant_type"] == "refresh_token")
    payload["scope"] = " ".join(granted)
    if isinstance(refresh := payload.pop("refresh_token", None), str) and refresh:
        payload["refresh_token"] = _seal("refresh", iid, rt=refresh, scopes=granted)
    fields = "access_token expires_in scope token_type refresh_token id_token refresh_token_expires_in".split()
    return JSONResponse({key: payload[key] for key in fields if key in payload}, headers=NO_STORE)
