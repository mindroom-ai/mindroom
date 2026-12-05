"""Borrow the Codex CLI's ChatGPT OAuth login for the Codex route, refreshing its access token when about to expire."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cryptography.exceptions import InvalidTag

from mindroom.file_locks import advisory_file_lock
from mindroom.llm.errors import PROVIDER_LOGIN_REQUIRED, AuthenticationFailed, ProviderUnavailable
from mindroom.providers.errors import CliLoginError
from mindroom.providers.names import provider_route
from mindroom.providers.openai.cli_login import (
    borrow_under_lock,
    post_token_refresh,
    write_private_bytes,
    write_private_json,
)

if TYPE_CHECKING:
    import httpx

    from mindroom.config.models import ModelConfig
    from mindroom.credentials.manager import CredentialsManager

__all__ = [
    "CODEX_BASE_URL",
    "CodexAuthError",
    "CodexLoginStatus",
    "borrow_codex_key",
    "borrow_user_codex_key",
    "codex_account_id",
    "codex_installation_metadata",
    "codex_login_owner",
    "codex_login_status",
    "codex_session_headers",
    "delete_codex_auth",
    "is_user_scoped_codex_model",
    "login_required_error",
    "read_codex_auth",
    "user_codex_home",
    "user_codex_scope_key",
    "without_codex_auth_headers",
    "write_codex_auth",
]

CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
_CODEX_REFRESH_URL = "https://auth.openai.com/oauth/token"
_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
_CODEX_REFRESH_SKEW_SECONDS = 30
_CODEX_INSTALLATION_ID_HEADER = "x-codex-installation-id"
_CODEX_WINDOW_ID_HEADER = "x-codex-window-id"
_CODEX_USER_CREDENTIAL_SERVICE = "codex_model_account"
_CODEX_AUTH_HEADERS = frozenset({"authorization", "chatgpt-account-id"})
_REJECTED_REFRESH_CODES = frozenset(
    {
        "invalid_grant",
        "invalid_refresh_token",
        "refresh_token_expired",
        "refresh_token_reused",
        "refresh_token_invalidated",
        "token_revoked",
    },
)


class CodexAuthError(CliLoginError):
    """Raised when the local Codex CLI OAuth state cannot provide a usable token."""


class _CodexRefreshRejectedError(CodexAuthError):
    """The token endpoint definitively rejected the saved refresh grant."""


def user_codex_scope_key(user_id: str) -> str:
    """Fingerprint the canonical Matrix owner without revealing their ID in paths or keys."""
    return hashlib.sha256(user_id.strip().encode()).hexdigest()[:32]


def user_codex_home(storage_root: Path, user_id: str) -> Path:
    """Locate the user's Codex login in primary-only storage."""
    return (
        storage_root / "primary_runtime_scoped_credentials" / "model_accounts" / "codex" / user_codex_scope_key(user_id)
    )


def is_user_scoped_codex_model(model_config: ModelConfig) -> bool:
    """Return whether a model borrows the requester's Codex login."""
    return (
        provider_route(model_config.provider) == "codex"
        and (model_config.extra_kwargs or {}).get("auth_scope") == "user"
    )


def login_required_error() -> AuthenticationFailed:
    """Return a sanitized error that directs this user to Connections."""
    return AuthenticationFailed(
        "Codex sign-in required",
        provider="codex",
        status_code=401,
        code=PROVIDER_LOGIN_REQUIRED,
    )


def without_codex_auth_headers[V](headers: Mapping[str, V] | None) -> dict[str, V]:
    """Keep only headers that cannot override the personal Codex login."""
    return (
        {name: value for name, value in headers.items() if name.casefold() not in _CODEX_AUTH_HEADERS}
        if isinstance(headers, Mapping)
        else {}
    )


def _mkdir_private(path: Path) -> None:
    if not path.parent.exists():
        _mkdir_private(path.parent)
    path.mkdir(mode=0o700, exist_ok=True)


def _write_auth(
    auth_path: Path,
    auth: Mapping[str, Any],
    credentials_manager: CredentialsManager | None,
) -> None:
    payload = dict(auth)
    if credentials_manager is None:
        write_private_json(auth_path, payload)
    else:
        write_private_bytes(auth_path, credentials_manager.encode_credentials(_CODEX_USER_CREDENTIAL_SERVICE, payload))


def write_codex_auth(
    codex_home: Path,
    auth_payload: Mapping[str, Any],
    *,
    credentials_manager: CredentialsManager | None = None,
) -> None:
    """Validate and atomically replace the user's OAuth login under the refresh lock."""
    _validated_tokens(auth_payload)
    _mkdir_private(codex_home)
    with advisory_file_lock(codex_home / "auth.json.lock"):
        _write_auth(codex_home / "auth.json", auth_payload, credentials_manager)


def delete_codex_auth(
    codex_home: Path,
    *,
    rejected_access_token: str | None = None,
    credentials_manager: CredentialsManager | None = None,
) -> bool:
    """Delete the user's login without racing a refresh or replacing the lock's inode."""
    auth_path = codex_home / "auth.json"
    if not codex_home.is_dir():
        return False
    with advisory_file_lock(codex_home / "auth.json.lock"):
        if not auth_path.exists():
            return False
        if rejected_access_token is not None:
            tokens = _chatgpt_tokens(codex_home=codex_home, credentials_manager=credentials_manager)
            if tokens is None or tokens["access_token"] != rejected_access_token:
                return False  # A concurrent reconnect or refresh already replaced the rejected token.
        auth_path.unlink()
    return True


@dataclass(frozen=True, slots=True)
class CodexLoginStatus:
    """Read-only status of the local Codex CLI ChatGPT login."""

    signed_in: bool
    plan_type: str | None = None
    has_credentials: bool = False


def codex_login_status(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None = None,
) -> CodexLoginStatus:
    """Report whether the login is usable or refreshable, and whether ``auth.json`` is still stored."""
    tokens = _chatgpt_tokens(codex_home=codex_home, credentials_manager=credentials_manager)
    if tokens is not None:
        refresh_token = tokens.get("refresh_token")
        has_refresh = isinstance(refresh_token, str) and bool(refresh_token.strip())
        if _usable_access_token(tokens) is not None or has_refresh:
            return CodexLoginStatus(signed_in=True, plan_type=_codex_plan_type(tokens), has_credentials=True)
    auth_path = _codex_home_path(codex_home=codex_home) / "auth.json"
    return CodexLoginStatus(signed_in=False, has_credentials=auth_path.exists())


def codex_account_id(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None = None,
) -> str | None:
    """Read the cache-routing account in the local ChatGPT login without locking or refreshing its credentials."""
    tokens = _chatgpt_tokens(codex_home=codex_home, credentials_manager=credentials_manager)
    return _account_id(tokens) if tokens is not None else None


def codex_login_owner(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None = None,
    account_id: str | None = None,
    access_token: str | None = None,
) -> str:
    """Fingerprint a personal login, preferring the account ID of the client that will send the request."""
    if not account_id and codex_home:
        tokens = _chatgpt_tokens(codex_home=codex_home, credentials_manager=credentials_manager) or {}
        if access_token is not None and tokens.get("access_token") != access_token:
            # A reconnect replaced the login we borrowed. Do not use its subject for the old client.
            msg = "Codex sign-in changed while preparing the request. Try again."
            raise ProviderUnavailable(msg, provider="codex")
        account_id = _account_id(tokens)
        if not account_id and isinstance(id_token := tokens.get("id_token"), str):
            sub = (_jwt_payload(id_token) or {}).get("sub")
            if isinstance(sub, str):
                account_id = sub
    home = Path(codex_home).resolve() if codex_home else ""
    return hashlib.sha256(f"{home}:{account_id or ''}".encode()).hexdigest()[:16]


def _chatgpt_tokens(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None,
) -> dict[str, Any] | None:
    """Read the optional ChatGPT login shared by the static routing and login status probes."""
    auth_path = _codex_home_path(codex_home=codex_home) / "auth.json"
    try:
        return read_codex_auth(auth_path, credentials_manager=credentials_manager)[1]
    except CodexAuthError:
        return None


def borrow_codex_key(*, codex_home: str | Path | None) -> tuple[str, str | None]:
    """Return a valid shared Codex CLI access token and optional account id."""
    return _borrow_codex_key(codex_home)


def borrow_user_codex_key(
    codex_home: str,
    *,
    rejected_access_token: str | None = None,
    credentials_manager: CredentialsManager | None = None,
) -> tuple[str, str | None]:
    """Borrow a personal login, refreshing even an unexpired access token if Codex rejected it."""
    try:
        return _borrow_codex_key(
            codex_home,
            user_scoped=True,
            rejected_access_token=rejected_access_token,
            credentials_manager=credentials_manager,
        )
    except (CodexAuthError, OSError):
        raise login_required_error() from None


def _borrow_codex_key(
    codex_home: str | Path | None,
    *,
    user_scoped: bool = False,
    rejected_access_token: str | None = None,
    credentials_manager: CredentialsManager | None = None,
) -> tuple[str, str | None]:
    auth_path = _codex_home_path(codex_home=codex_home) / "auth.json"
    if not auth_path.exists():
        msg = f"Codex auth file not found at {auth_path}. Run `codex login` first."
        raise CodexAuthError(msg)

    def usable() -> tuple[str, str | None] | None:
        token = _usable_access_token(read_codex_auth(auth_path, credentials_manager=credentials_manager)[1])
        return token if token is not None and token[0] != rejected_access_token else None

    return borrow_under_lock(
        auth_path,
        usable=usable,
        refresh=lambda: _refresh_codex_auth(auth_path, user_scoped, rejected_access_token, credentials_manager),
    )


def _refresh_codex_auth(
    auth_path: Path,
    user_scoped: bool,
    rejected_access_token: str | None,
    credentials_manager: CredentialsManager | None = None,
) -> tuple[str, str | None]:
    auth, tokens = read_codex_auth(auth_path, credentials_manager=credentials_manager)
    refresh_token = tokens.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token.strip():
        # Local expiry alone isn't a rejection. Delete only the exact login Codex actually refused.
        if rejected_access_token == tokens["access_token"]:
            auth_path.unlink()
        msg = "No Codex refresh token found. Run `codex login` to re-authenticate."
        raise CodexAuthError(msg)

    try:
        refreshed = _refresh_codex_tokens(refresh_token)
    except CodexAuthError as error:
        if not user_scoped:
            raise
        # The refresh lock still owns this exact login. An outage must never delete it.
        if isinstance(error, _CodexRefreshRejectedError):
            auth_path.unlink()
            raise login_required_error() from None
        raise _user_refresh_unavailable() from None
    if not isinstance(refreshed.get("access_token"), str) or not refreshed["access_token"].strip():
        if user_scoped:
            raise _user_refresh_unavailable()
        msg = "Codex token refresh response did not include an access token."
        raise CodexAuthError(msg)

    _update_tokens(tokens, refreshed)
    auth["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    _write_auth(auth_path, auth, credentials_manager)
    return str(tokens["access_token"]), _account_id(tokens)


def _user_refresh_unavailable() -> ProviderUnavailable:
    return ProviderUnavailable("Codex sign-in could not be refreshed. Try again later.", provider="codex")


def _codex_home_path(*, codex_home: str | Path | None) -> Path:
    return Path(codex_home if codex_home is not None else "~/.codex").expanduser()


def read_codex_auth(
    auth_path: Path,
    *,
    credentials_manager: CredentialsManager | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a ChatGPT login and its tokens without refreshing or exposing its contents in errors."""
    try:
        if credentials_manager is None:
            with auth_path.open(encoding="utf-8") as auth_file:
                auth = json.load(auth_file)
        else:
            auth = credentials_manager.decode_credentials(_CODEX_USER_CREDENTIAL_SERVICE, auth_path.read_bytes())
    except (OSError, TypeError, ValueError, RecursionError, InvalidTag):
        msg = "Cannot read Codex auth.json. Run `codex login` again."
        raise CodexAuthError(msg) from None
    return auth, _validated_tokens(auth)


def _validated_tokens(auth: object) -> dict[str, Any]:
    if not isinstance(auth, Mapping) or auth.get("auth_mode") != "chatgpt":
        msg = "Codex auth.json must use ChatGPT OAuth auth_mode. Run `codex login` first."
        raise CodexAuthError(msg)
    tokens = auth.get("tokens")
    if not isinstance(tokens, dict) or not isinstance(access := tokens.get("access_token"), str) or not access.strip():
        msg = "No ChatGPT access token found in Codex auth.json. Run `codex login` first."
        raise CodexAuthError(msg)
    return tokens


def _usable_access_token(tokens: dict[str, Any]) -> tuple[str, str | None] | None:
    access_token = str(tokens["access_token"])
    expires_at = _jwt_exp(access_token)
    if expires_at is None or time.time() >= expires_at - _CODEX_REFRESH_SKEW_SECONDS:
        return None
    return access_token, _account_id(tokens)


def _account_id(tokens: dict[str, Any]) -> str | None:
    return str(tokens["account_id"]) if tokens.get("account_id") else None


def _jwt_payload(token: str) -> dict[str, Any] | None:
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        decoded = base64.urlsafe_b64decode(payload)
        parsed = json.loads(decoded)
    except (IndexError, ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _jwt_exp(token: str) -> int | None:
    payload = _jwt_payload(token)
    if payload is None:
        return None
    exp = payload.get("exp")
    return int(exp) if isinstance(exp, int) and not isinstance(exp, bool) else None


def _codex_plan_type(tokens: dict[str, Any]) -> str | None:
    id_token = tokens.get("id_token")
    if not isinstance(id_token, str) or not id_token:
        return None
    payload = _jwt_payload(id_token)
    if payload is None:
        return None
    auth_claim = payload.get("https://api.openai.com/auth")
    if not isinstance(auth_claim, dict):
        return None
    plan = auth_claim.get("chatgpt_plan_type")
    return plan.strip() if isinstance(plan, str) and plan.strip() else None


def _refresh_codex_tokens(refresh_token: str) -> dict[str, Any]:
    return post_token_refresh(
        _CODEX_REFRESH_URL,
        service="Codex",
        error=CodexAuthError,
        refused=_refused_refresh,
        json_body={"client_id": _CODEX_CLIENT_ID, "grant_type": "refresh_token", "refresh_token": refresh_token},
    )


def _refused_refresh(response: httpx.Response) -> CodexAuthError:
    status = response.status_code
    if status in {400, 401} and (code := _rejected_refresh_code(response.text)) is not None:
        message = f"Codex refresh token is no longer valid ({code}). Run `codex login` again."
        return _CodexRefreshRejectedError(message, status_code=status)
    error = _CodexRefreshRejectedError if status == 401 else CodexAuthError
    return error(f"Codex token refresh failed (HTTP {status}): {response.text}", status_code=status)


def _rejected_refresh_code(error_body: str) -> str | None:
    """Recognize a rejected grant in either a flat OAuth or a nested Codex error."""
    try:
        body = json.loads(error_body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if isinstance(error, dict):
        error = error.get("code")
    for value in (error, body.get("error_code"), body.get("code")):
        if isinstance(value, str) and (code := value.casefold()) in _REJECTED_REFRESH_CODES:
            return code
    return None


def _update_tokens(tokens: dict[str, Any], refreshed: dict[str, Any]) -> None:
    for key in ("access_token", "id_token", "refresh_token", "account_id"):
        if refreshed.get(key):
            tokens[key] = refreshed[key]


def codex_session_headers(session_id: str) -> dict[str, str]:
    """Return the headers that route one conversation's requests to the same Codex backend session."""
    return {
        "session_id": session_id,
        "x-client-request-id": session_id,
        _CODEX_WINDOW_ID_HEADER: f"{session_id}:0",
    }


def codex_installation_metadata(*, codex_home: str | Path | None) -> dict[str, str]:
    """Return the ``client_metadata`` naming this Codex installation, or nothing when the CLI never wrote one."""
    installation_path = _codex_home_path(codex_home=codex_home) / "installation_id"
    if not installation_path.is_file():
        return {}
    installation_id = installation_path.read_text(encoding="utf-8").strip()
    return {_CODEX_INSTALLATION_ID_HEADER: installation_id} if installation_id else {}
