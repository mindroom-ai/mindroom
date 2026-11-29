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
    "google_gmail": ("gmail.modify",),
    "google_sheets": ("spreadsheets",),
    "google_tasks": ("tasks",),
}
_IDENTITY_SCOPES = {"openid", "email", "profile", f"{_SCOPE_PREFIX}userinfo.email", f"{_SCOPE_PREFIX}userinfo.profile"}
_TENANT_LIMITER = FixedWindowRateLimiter(MemoryStorage())
_TENANT_LIMIT = parse("120/minute")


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
@limiter.limit("120/minute")
async def client_metadata(request: Request) -> JSONResponse:
    """Return the public client settings for an authenticated instance."""
    providers = _allowed_providers()
    auth = request.headers.getlist("authorization")
    bearer, _, secret = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
    _authenticate(secret if bearer.lower() == "bearer" else "")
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
            and iat <= now < exp <= iat + 900
        ):
            return claims
    except jwt.InvalidTokenError:
        pass
    raise HTTPException(400, "Invalid relay state", headers=NO_STORE)


def _seal(prefix: str, iid: str, **claims: object) -> str:
    payload = json.dumps({"iid": iid, "cid": GOOGLE_OAUTH_CLIENT_ID, **claims}).encode()
    return prefix + provisioner_service.google_oauth_relay_fernet().encrypt(payload).decode()


def _unseal(handle: str, prefix: str, iid: str, kind: str) -> dict[str, Any]:
    if handle.startswith(prefix) and handle.isascii():
        try:
            claims = json.loads(provisioner_service.google_oauth_relay_fernet().decrypt(handle[len(prefix) :]))
        except InvalidToken:
            claims = {}
        if claims.get("iid") == iid and claims.get("cid") == GOOGLE_OAUTH_CLIENT_ID and claims.get("typ") == kind:
            return claims
    raise HTTPException(400, "Invalid relay grant", headers=NO_STORE)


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
        result["code"] = _seal("mr1c.", iid, typ="code", code=code, exp=int(time.time()) + 300)
    else:
        raise HTTPException(400, "Missing authorization result", headers=NO_STORE)
    target = f"https://{iid}.{INSTANCE_BASE_DOMAIN}/api/oauth/{pid}/callback?{urlencode(result)}"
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


def _checked_scopes(scopes: list[str], allowed: set[str]) -> list[str]:
    if not scopes or not set(scopes) <= allowed:
        raise HTTPException(403, "Google OAuth scopes are missing or not allowed", headers=NO_STORE)
    return scopes


def _google_grant(form: dict[str, str], iid: str, allowed: set[str]) -> tuple[dict[str, str], list[str]]:
    grant = form.get("grant_type")
    if grant == "authorization_code":
        claims = _unseal(form.get("code", ""), "mr1c.", iid, "code")
        if claims["exp"] <= time.time():
            raise HTTPException(400, "Expired relay code", headers=NO_STORE)
        data = {"code": claims["code"], "redirect_uri": _url("callback")}
        if verifier := form.get("code_verifier"):
            data["code_verifier"] = verifier
        return data, []
    if grant == "refresh_token":
        claims = _unseal(form.get("refresh_token", ""), "mr1r.", iid, "refresh")
        return {"refresh_token": claims["rt"]}, _checked_scopes(claims["scopes"], allowed)
    raise HTTPException(400, "Unsupported OAuth grant type", headers=NO_STORE)


async def _google_token(data: dict[str, str]) -> tuple[int, dict[str, Any]]:
    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.post(_GOOGLE_TOKEN_URL, data=data)
        payload = response.json()
    except (ValueError, httpx.HTTPError):
        raise HTTPException(502, "Google token endpoint unavailable", headers=NO_STORE) from None
    status = response.status_code
    if not isinstance(payload, dict) or not (status == 200 or 400 <= status <= 599):
        raise HTTPException(502, "Invalid Google token response", headers=NO_STORE)
    return status, payload


@router.post("/token", response_model=None)
@limiter.limit("600/minute")
async def token(request: Request) -> JSONResponse:
    """Redeem a tenant-bound grant with Google and return tenant-bound refresh handles."""
    providers = _allowed_providers()
    form = await _token_form(request)
    if form.get("client_id") != GOOGLE_OAUTH_CLIENT_ID:
        raise HTTPException(401, "Invalid relay credentials", headers=NO_STORE)
    iid = _authenticate(form.get("client_secret", ""))
    if not _TENANT_LIMITER.hit(_TENANT_LIMIT, iid):
        raise HTTPException(429, "Google OAuth relay rate limit exceeded", headers=NO_STORE)
    if supabase is not None:
        instance = await run_in_threadpool(instances_data.get_instance, supabase, iid, "status")
        if not instance or instance.get("status") == "deprovisioned":
            raise HTTPException(403, "Instance unavailable", headers=NO_STORE)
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
    # Google may omit scope on refresh. In that case only the checked, sealed original grant applies.
    scope = payload.get("scope", " ".join(stored_scopes))
    granted = _checked_scopes(scope.split() if isinstance(scope, str) else [], allowed)
    payload["scope"] = " ".join(granted)
    if isinstance(refresh := payload.pop("refresh_token", None), str) and refresh:
        payload["refresh_token"] = _seal("mr1r.", iid, typ="refresh", rt=refresh, scopes=granted)
    fields = "access_token expires_in scope token_type refresh_token id_token refresh_token_expires_in".split()
    return JSONResponse({key: payload[key] for key in fields if key in payload}, headers=NO_STORE)
