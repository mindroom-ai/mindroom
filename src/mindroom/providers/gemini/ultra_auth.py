"""Owner-scoped Google AI Ultra login, dormant until MindRoom has an approved registration."""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

import httpx
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from jwt.algorithms import ECAlgorithm
from pydantic import BaseModel, Field, FiniteFloat, StrictStr, ValidationError

from mindroom.constants import runtime_matrix_homeserver
from mindroom.credentials.manager import CredentialsUnreadableError, encrypted_primary_requester_store
from mindroom.credentials.policy import GOOGLE_AI_ULTRA_OAUTH_SERVICE
from mindroom.file_locks import advisory_file_lock
from mindroom.llm.errors import AuthenticationFailed, ProviderUnavailable
from mindroom.origins import is_loopback_host, normalized_origin
from mindroom.providers.gemini.ultra_registration import ULTRA_AUTH_MODE, require_partner
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.tool_system.worker_routing import runtime_tenant_id

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.providers.gemini.ultra_registration import PartnerClient
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_SCOPE = "https://www.googleapis.com/auth/generative-language.peruserquota"
_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105 - public endpoint
_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"


def _local_owner(config: Config, paths: RuntimePaths) -> str:
    """Require one canonical human administrator on a non-hosted primary runtime."""
    loopback = normalized_origin(runtime_matrix_homeserver(paths))
    sandbox = SANDBOX_RUNTIME_ENV_BY_KEY
    if (
        loopback is None
        or not is_loopback_host(httpx.URL(loopback).host)
        or runtime_tenant_id(paths) is not None
        or paths.env_value("KUBERNETES_SERVICE_HOST") is not None
        or paths.env_flag(sandbox["runner_mode"])
        or any(paths.env_value(sandbox[key]) is not None for key in ("dedicated_worker_key", "dedicated_worker_root"))
        or config.personal_rooms is not None
        or len(config.administrators) != 1
    ):
        msg = "Google AI Ultra requires a local primary runtime with personal rooms off and one human administrator."
        raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE)
    (owner,) = config.administrators
    if canonical_human_requester_id(owner, config, paths) != owner:
        msg = "Google AI Ultra requires a canonical human administrator."
        raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE)
    return owner


def request_owner(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity | None) -> str:
    """Authorize only the actual local owner's Matrix or headless turn, not an anonymous build or API client."""
    owner = _local_owner(config, paths)
    if (
        identity is None
        or identity.requester_id != owner
        or identity.tenant_id is not None
        or identity.channel not in {"matrix", "headless"}
    ):
        msg = "Only the local human administrator may use the Google AI Ultra login."
        raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE)
    return owner


def _s256(value: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(value.encode()).digest()).decode().rstrip("=")


def _proof(key: ec.EllipticCurvePrivateKey, url: str, *, code: str = "", access: str = "") -> str:
    claims = {
        "htm": "POST",
        "htu": url,
        "iat": int(time.time()),
        "jti": _s256(code) if code else secrets.token_urlsafe(),
    }
    if access:
        claims["ath"] = _s256(access)
    jwk = ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
    return jwt.encode(claims, key, algorithm="ES256", headers={"typ": "dpop+jwt", "jwk": jwk})


class _Grant(BaseModel):
    owner: StrictStr
    generation: StrictStr
    device_key: StrictStr = Field(repr=False)
    access_token: StrictStr = Field(repr=False)
    refresh_token: StrictStr = Field(repr=False)
    access_until: FiniteFloat
    refresh_until: FiniteFloat | None = None

    def key(self) -> ec.EllipticCurvePrivateKey:
        key = serialization.load_pem_private_key(self.device_key.encode(), password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
            msg = "Invalid saved device key"
            raise TypeError(msg)
        return key


@dataclass(frozen=True, slots=True)
class _InferenceAuthorization:
    """Request headers paired with the exact grant snapshot that produced them."""

    headers: dict[str, str] = field(repr=False)
    grant: _Grant = field(repr=False)


def _sign_in_required(*, provider_code: str | None = None) -> AuthenticationFailed:
    return AuthenticationFailed(
        "Reconnect with `mindroom google-ai-ultra login`.",
        provider=ULTRA_AUTH_MODE,
        provider_code=provider_code,
    )


def _token_request(client: PartnerClient, key: ec.EllipticCurvePrivateKey, form: dict[str, str]) -> dict[str, Any]:
    try:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=15) as http:
            reply = http.post(
                _TOKEN_URL,
                data={"client_id": client.client_id, **form},
                headers={
                    "DPoP": _proof(key, _TOKEN_URL, code=form.get("code", "")),
                },
            )
        payload = reply.json()
    except (httpx.HTTPError, ValueError, TypeError):
        payload = None
    else:
        if isinstance(payload, dict):
            if reply.is_success:
                return payload
            error = payload.get("error")
            if error in ("invalid_grant", "invalid_scope", "access_denied"):
                raise _sign_in_required(provider_code=error)
    msg = "Google AI Ultra sign-in could not be completed."
    raise ProviderUnavailable(msg, provider=ULTRA_AUTH_MODE)


def _token_fields(payload: dict[str, Any], old: _Grant | None = None) -> dict[str, Any]:
    now = time.time()
    scope = payload.get("scope", _SCOPE if old else None)
    access = payload.get("access_token")
    refresh = payload.get("refresh_token", old.refresh_token if old else None)
    expires, refresh_expires = payload.get("expires_in"), payload.get("refresh_token_expires_in")
    if (
        not isinstance(scope, str)
        or _SCOPE not in scope.split()
        or str(payload.get("token_type", "")).casefold() != "dpop"
        or not isinstance(access, str)
        or not access
        or not access.isascii()
        or not access.isprintable()
        or not isinstance(refresh, str)
        or not refresh
        or type(expires) is not int
        or not 0 < expires <= 2**31
        or (refresh_expires is not None and (type(refresh_expires) is not int or not 0 < refresh_expires <= 2**31))
    ):
        raise _sign_in_required()
    return {
        "access_token": access,
        "refresh_token": refresh,
        "access_until": now + expires,
        "refresh_until": now + refresh_expires if refresh_expires is not None else (old.refresh_until if old else None),
    }


@dataclass(frozen=True, slots=True)
class OwnerLogin:
    """One encrypted, primary-only grant and its device key, with one cross-process writer."""

    owner: str
    client: PartnerClient
    store: CredentialsManager = field(repr=False)

    @classmethod
    def open(cls, config: Config, paths: RuntimePaths) -> OwnerLogin:
        """Open the local owner's encrypted store only after the approval and local-runtime checks."""
        client = require_partner()
        owner = _local_owner(config, paths)
        try:
            store = encrypted_primary_requester_store(paths, owner)
        except (OSError, ValueError):
            msg = "Google AI Ultra requires accessible encrypted credentials storage."
            raise AuthenticationFailed(msg, provider=ULTRA_AUTH_MODE) from None
        return cls(owner, client, store)

    @property
    def lock(self) -> Path:
        """Path that serializes replacing, refreshing and removing the grant."""
        return self.store.get_credentials_path(GOOGLE_AI_ULTRA_OAUTH_SERVICE).with_suffix(".lock")

    def _read(self) -> _Grant | None:
        try:
            raw = self.store.read_saved_credentials(GOOGLE_AI_ULTRA_OAUTH_SERVICE)
            if raw is None:
                return None
            grant = _Grant.model_validate(raw)
            if grant.owner == self.owner and grant.generation:
                return grant
        except (CredentialsUnreadableError, ValidationError):
            pass
        raise _sign_in_required()

    def generation(self) -> str | None:
        """Read the unexpired login's generation without exposing its tokens to the caller."""
        grant = self._read()
        if grant is None or (grant.refresh_until is not None and grant.refresh_until <= time.time()):
            return None
        return grant.generation

    def status(self) -> str:
        """Report local status without making or exposing a token request."""
        grant = self._read()
        if grant is None:
            return "Not signed in."
        if grant.refresh_until is not None and grant.refresh_until <= time.time():
            return "Sign-in expired; reconnect locally."
        return "Signed in locally."

    def login(self, authorize: Callable[[Callable[[str, str], str]], tuple[str, str]]) -> None:
        """Run an injected loopback authorization receiver, then exchange and atomically publish its grant."""
        verifier = secrets.token_urlsafe(48)

        def url(redirect: str, state: str) -> str:
            return f"{_AUTHORIZE_URL}?" + urlencode(
                {
                    "client_id": self.client.client_id,
                    "redirect_uri": redirect,
                    "state": state,
                    "response_type": "code",
                    "scope": _SCOPE,
                    "access_type": "offline",
                    "prompt": "consent",
                    "code_challenge": _s256(verifier),
                    "code_challenge_method": "S256",
                },
            )

        code, redirect = authorize(url)
        key = ec.generate_private_key(ec.SECP256R1())
        with advisory_file_lock(self.lock):
            form = {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect,
                "code_verifier": verifier,
            }
            fields = _token_fields(_token_request(self.client, key, form))
            secret = key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ).decode()
            grant = _Grant(owner=self.owner, generation=secrets.token_urlsafe(), device_key=secret, **fields)
            self.store.save_credentials(GOOGLE_AI_ULTRA_OAUTH_SERVICE, grant.model_dump(), replace_unreadable=True)

    def logout(self) -> None:
        """Forget the owner grant and its device key, without contacting Google."""
        with advisory_file_lock(self.lock):
            self.store.delete_credentials(GOOGLE_AI_ULTRA_OAUTH_SERVICE)

    def validate_inference(self, generation: str) -> None:
        """Verify and, if due, refresh the pinned grant before reporting a send attempt."""
        self._active_grant(generation)

    def inference_authorization(self, generation: str, endpoint: str) -> _InferenceAuthorization:
        """Build proof for the pinned login after any awaited send observer."""
        grant, key = self._active_grant(generation)
        return _InferenceAuthorization(
            headers={
                "Authorization": f"DPoP {grant.access_token}",
                "DPoP": _proof(key, endpoint, access=grant.access_token),
            },
            grant=grant,
        )

    def invalidate_if_current(self, rejected: _InferenceAuthorization) -> None:
        """Do not delete a login replaced or refreshed while its previous request was in flight."""
        with advisory_file_lock(self.lock):
            if self._read() == rejected.grant:
                self.store.delete_credentials(GOOGLE_AI_ULTRA_OAUTH_SERVICE)

    def _active_grant(self, generation: str) -> tuple[_Grant, ec.EllipticCurvePrivateKey]:
        with advisory_file_lock(self.lock):
            grant = self._read()
            now = time.time()
            if (
                grant is None
                or grant.generation != generation
                or (grant.refresh_until is not None and grant.refresh_until <= now)
            ):
                raise _sign_in_required()
            try:
                key = grant.key()
            except (ValueError, TypeError):
                raise _sign_in_required() from None
            if grant.access_until <= now + 30:
                form = {"grant_type": "refresh_token", "refresh_token": grant.refresh_token}
                try:
                    payload = _token_request(self.client, key, form)
                except AuthenticationFailed as exc:
                    if exc.provider_code == "invalid_grant":
                        self.store.delete_credentials(GOOGLE_AI_ULTRA_OAUTH_SERVICE)
                    raise
                grant = grant.model_copy(update=_token_fields(payload, grant))
                self.store.save_credentials(GOOGLE_AI_ULTRA_OAUTH_SERVICE, grant.model_dump())
            return grant, key


__all__ = ["OwnerLogin", "request_owner"]
