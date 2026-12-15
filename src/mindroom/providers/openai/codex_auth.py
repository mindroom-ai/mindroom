"""Exchange, store, and refresh MindRoom-managed or CLI-provided ChatGPT OAuth logins for Codex."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from cryptography.exceptions import InvalidTag

from mindroom.credentials.environment import get_secret_from_env
from mindroom.file_locks import advisory_file_lock
from mindroom.llm.errors import PROVIDER_LOGIN_REQUIRED, AuthenticationFailed, ProviderUnavailable
from mindroom.providers.errors import CliLoginError
from mindroom.providers.names import provider_route
from mindroom.providers.openai.cli_login import post_token_refresh, write_private_bytes, write_private_json

if TYPE_CHECKING:
    from collections.abc import Callable

    import httpx

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager

__all__ = [
    "CODEX_AUTH_ISSUER",
    "CODEX_BASE_URL",
    "CODEX_CLIENT_ID",
    "SHARED_CODEX_COOLDOWN_SCOPE",
    "USER_CODEX_CONNECTIONS_DIR",
    "BorrowedCodexLogin",
    "CodexAuthError",
    "CodexLoginStatus",
    "ResolvedCodexHome",
    "borrow_codex_key",
    "borrow_managed_codex_login",
    "codex_account_id",
    "codex_installation_metadata",
    "codex_login_owner",
    "codex_login_status",
    "codex_oauth_json",
    "codex_oauth_string",
    "codex_session_headers",
    "delete_codex_auth",
    "exchange_codex_code",
    "is_shared_codex_model",
    "is_user_scoped_codex_model",
    "login_required_error",
    "reject_shared_codex_login",
    "resolve_shared_codex_home",
    "shared_codex_home",
    "shared_login_required_error",
    "user_codex_cooldown_scope",
    "user_codex_home",
    "user_codex_usage_scope",
    "uses_dashboard_shared_codex",
    "uses_official_codex_endpoint",
    "without_codex_auth_headers",
    "write_codex_auth",
]

CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
CODEX_AUTH_ISSUER = "https://auth.openai.com"
_CODEX_REFRESH_URL = f"{CODEX_AUTH_ISSUER}/oauth/token"
CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
SHARED_CODEX_COOLDOWN_SCOPE = ":codex:shared"
_CODEX_REFRESH_SKEW_SECONDS = 30
_CODEX_INSTALLATION_ID_HEADER = "x-codex-installation-id"
_CODEX_WINDOW_ID_HEADER = "x-codex-window-id"
_MANAGED_CODEX_DIR = Path("primary_runtime_scoped_credentials/model_accounts/codex")
_AUTH_LOCK_NAME = "auth.json.lock"
_CODEX_CREDENTIAL_SERVICE = "codex_model_account"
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
    """Raised when a Codex OAuth login cannot provide usable credentials."""


class _CodexRefreshRejectedError(CodexAuthError):
    """The token endpoint definitively rejected the saved refresh grant."""


def _user_codex_scope_key(user_id: str) -> str:
    return hashlib.sha256(user_id.strip().encode()).hexdigest()[:32]


def user_codex_usage_scope(user_id: str, connection: str | None) -> str:
    """Build an opaque attempt-ledger key for a canonical human and their Codex slot."""
    return _user_codex_scope_key(f"codex-usage\0{user_id}\0{connection or ''}")


def user_codex_cooldown_scope(user_id: str | None, connection: str | None = None) -> str:
    """Return the provider cooldown suffix for a personal or anonymous requester."""
    user = _user_codex_scope_key(user_id) if user_id is not None else "anonymous"
    return f":user:{user}" if connection is None else f":user:{user}:connection:{connection}"


USER_CODEX_CONNECTIONS_DIR = "connections"


def user_codex_home(storage_root: Path, user_id: str, connection: str | None = None) -> Path:
    """Locate the user's Codex login in primary-only storage."""
    home = storage_root / _MANAGED_CODEX_DIR / _user_codex_scope_key(user_id)
    return home if connection is None else home / USER_CODEX_CONNECTIONS_DIR / connection


def shared_codex_home(storage_root: Path) -> Path:
    """Locate the dashboard's shared Codex login in primary-only storage."""
    return storage_root / _MANAGED_CODEX_DIR / "shared"


@dataclass(frozen=True, slots=True)
class ResolvedCodexHome:
    """The active home and whether MindRoom manages its credentials."""

    codex_home: str | None
    source: Literal["explicit", "dashboard", "host"]

    @property
    def managed(self) -> bool:
        """Return whether the dashboard manages this login."""
        return self.source == "dashboard"

    @property
    def invalid_override(self) -> bool:
        """Return whether an explicit override is present but not a usable path string."""
        return self.source == "explicit" and self.codex_home is None


def _auth_file_present(auth_path: Path) -> bool:
    try:
        auth_path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        # Inaccessible credentials still shadow lower-priority logins.
        pass
    return True


def _has_explicit_codex_home(value: object) -> bool:
    return bool(value.strip()) if isinstance(value, str) else value is not None


def resolve_shared_codex_home(
    runtime_paths: RuntimePaths,
    configured_codex_home: object = None,
    *,
    allow_dashboard: bool = True,
) -> ResolvedCodexHome:
    """Select shared credentials by presence, never by whether their contents can be read."""
    if _has_explicit_codex_home(configured_codex_home):
        configured = configured_codex_home.strip() if isinstance(configured_codex_home, str) else None
        return ResolvedCodexHome(configured, "explicit")
    if allow_dashboard:
        home = shared_codex_home(runtime_paths.storage_root)
        if _auth_file_present(home / "auth.json"):
            return ResolvedCodexHome(str(home), "dashboard")
    host = (get_secret_from_env("CODEX_HOME", runtime_paths) or "").strip() or None
    return ResolvedCodexHome(host, "host")


def uses_official_codex_endpoint(extra: Mapping[str, object]) -> bool:
    """Check the effective endpoint before letting MindRoom-managed OAuth credentials reach it."""
    params = extra.get("client_params")
    endpoint = (params.get("base_url") if isinstance(params, Mapping) else None) or extra.get("base_url")
    return not endpoint or (isinstance(endpoint, str) and endpoint.rstrip("/") == CODEX_BASE_URL)


def is_shared_codex_model(model: ModelConfig) -> bool:
    """Return whether the model uses shared, rather than requester-owned, credentials."""
    return provider_route(model.provider) == "codex" and not is_user_scoped_codex_model(model)


def uses_dashboard_shared_codex(model: ModelConfig) -> bool:
    """Return whether a model can use shared credentials managed by the dashboard."""
    extra = model.extra_kwargs or {}
    return (
        is_shared_codex_model(model)
        and not _has_explicit_codex_home(extra.get("codex_home"))
        and uses_official_codex_endpoint(extra)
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


def shared_login_required_error() -> AuthenticationFailed:
    """Direct administrators to the shared connection without prompting users for a personal login."""
    return AuthenticationFailed(
        "An administrator must reconnect shared Codex in the MindRoom dashboard.",
        provider="codex",
        status_code=401,
    )


def without_codex_auth_headers[V](headers: Mapping[str, V] | None) -> dict[str, V]:
    """Keep only headers that cannot override a managed Codex login."""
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
    auth: dict[str, Any],
    credentials_manager: CredentialsManager | None,
) -> None:
    if credentials_manager is None:
        write_private_json(auth_path, auth)
    else:
        write_private_bytes(auth_path, credentials_manager.encode_credentials(_CODEX_CREDENTIAL_SERVICE, auth))


def codex_oauth_json(response: httpx.Response) -> dict[str, object]:
    """Require a successful HTTP response with a JSON object from the Codex OAuth endpoints."""
    if not response.is_success or not isinstance(body := response.json(), dict):
        msg = "Invalid Codex OAuth response."
        raise CodexAuthError(msg)
    return body


def codex_oauth_string(value: object) -> str:
    """Validate a required OAuth field without disclosing its contents."""
    if not isinstance(value, str) or not value.strip():
        msg = "Missing Codex OAuth response field."
        raise CodexAuthError(msg)
    return value


async def exchange_codex_code(client: httpx.AsyncClient, code: str, verifier: str) -> dict[str, object]:
    """Exchange a single-use device authorization code for a new Codex auth payload, without retrying."""
    response = await client.post(
        _CODEX_REFRESH_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": f"{CODEX_AUTH_ISSUER}/deviceauth/callback",
            "client_id": CODEX_CLIENT_ID,
            "code_verifier": verifier,
        },
    )
    body = codex_oauth_json(response)
    tokens = {key: codex_oauth_string(body.get(key)) for key in ("access_token", "refresh_token", "id_token")}
    if _jwt_payload(tokens["id_token"]) is None:
        msg = "Invalid Codex OAuth ID token."
        raise CodexAuthError(msg)
    if (account_id := _id_token_claim(tokens, "chatgpt_account_id")) is not None:
        tokens["account_id"] = account_id
    return {
        "auth_mode": "chatgpt",
        "tokens": tokens,
        "last_refresh": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }


def write_codex_auth(
    codex_home: Path,
    auth_payload: Mapping[str, Any],
    *,
    credentials_manager: CredentialsManager | None = None,
    before_write: Callable[[], bool] | None = None,
) -> bool:
    """Atomically replace the login unless the guard refuses publication under the refresh lock."""
    _validated_tokens(auth_payload)
    payload = dict(auth_payload)
    payload["mindroom_login_id"] = secrets.token_hex(16)
    _mkdir_private(codex_home)
    with advisory_file_lock(codex_home / _AUTH_LOCK_NAME):
        if before_write is not None and not before_write():
            return False
        _write_auth(codex_home / "auth.json", payload, credentials_manager)
    return True


def delete_codex_auth(
    codex_home: Path,
    *,
    rejected_access_token: str | None = None,
    credentials_manager: CredentialsManager | None = None,
) -> bool:
    """Forget a managed login without racing a refresh or replacing the lock's inode."""
    auth_path = codex_home / "auth.json"
    try:
        codex_home.stat()
        with advisory_file_lock(codex_home / _AUTH_LOCK_NAME):
            auth_path.lstat()
            if rejected_access_token is not None:
                _, tokens = _chatgpt_auth(codex_home=codex_home, credentials_manager=credentials_manager)
                if tokens is None or tokens["access_token"] != rejected_access_token:
                    return False  # A concurrent reconnect or refresh already replaced the rejected token.
            auth_path.unlink()
    except FileNotFoundError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class CodexLoginStatus:
    """Read-only status of a managed or host Codex login."""

    signed_in: bool
    plan_type: str | None = None
    has_credentials: bool = False


def codex_login_status(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None = None,
) -> CodexLoginStatus:
    """Report whether the login is usable or refreshable, and whether ``auth.json`` is still stored."""
    _, tokens = _chatgpt_auth(codex_home=codex_home, credentials_manager=credentials_manager)
    if tokens is not None:
        refresh_token = tokens.get("refresh_token")
        has_refresh = isinstance(refresh_token, str) and bool(refresh_token.strip())
        if _usable_access_token(tokens) is not None or has_refresh:
            plan_type = _id_token_claim(tokens, "chatgpt_plan_type")
            return CodexLoginStatus(signed_in=True, plan_type=plan_type, has_credentials=True)
    try:
        auth_path = _codex_home_path(codex_home=codex_home) / "auth.json"
    except CodexAuthError:
        return CodexLoginStatus(signed_in=False)
    return CodexLoginStatus(signed_in=False, has_credentials=_auth_file_present(auth_path))


def codex_account_id(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None = None,
) -> str | None:
    """Read the cache-routing account in the local ChatGPT login without locking or refreshing its credentials."""
    _, tokens = _chatgpt_auth(codex_home=codex_home, credentials_manager=credentials_manager)
    return _account_id(tokens) if tokens is not None else None


def codex_login_owner(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None = None,
) -> str:
    """Fingerprint the stored managed login without refreshing it or falling back to host auth."""
    if not codex_home:
        return _login_owner_tag(codex_home, None, None)
    auth, tokens = _chatgpt_auth(codex_home=codex_home, credentials_manager=credentials_manager)
    return _login_owner_tag(codex_home, auth, tokens)


def _login_owner_tag(
    codex_home: str | Path | None,
    auth: Mapping[str, Any] | None,
    tokens: Mapping[str, Any] | None,
) -> str:
    # The account ID names a workspace, not a user. The local login ID changes on reconnect, not token rotation.
    home = Path(codex_home).resolve() if codex_home else ""
    auth, tokens = auth or {}, tokens or {}
    login_id = auth.get("mindroom_login_id")
    upstream_owner = tokens.get("login_owner_id") or auth.get("login_owner_id")
    id_token = tokens.get("id_token")
    sub = (_jwt_payload(id_token) or {}).get("sub") if isinstance(id_token, str) else None
    identity = [
        str(home),
        login_id if isinstance(login_id, str) else "",
        upstream_owner if isinstance(upstream_owner, str) else "",
        _account_id(tokens) or "",
        sub if isinstance(sub, str) else "",
    ]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]


def _chatgpt_auth(
    *,
    codex_home: str | Path | None,
    credentials_manager: CredentialsManager | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Read the optional ChatGPT login shared by the static routing and login status probes."""
    try:
        auth_path = _codex_home_path(codex_home=codex_home) / "auth.json"
        return _read_codex_auth(auth_path, credentials_manager=credentials_manager)
    except CodexAuthError:
        return None, None


@dataclass(frozen=True, slots=True)
class BorrowedCodexLogin:
    """Credentials and, for a managed login, the replay owner from the same snapshot."""

    access_token: str = field(repr=False)
    account_id: str | None
    owner: str


def borrow_codex_key(*, codex_home: str | Path | None) -> tuple[str, str | None]:
    """Return a valid shared Codex CLI access token and optional account id."""
    login = _borrow_codex_key(codex_home)
    return login.access_token, login.account_id


def borrow_managed_codex_login(
    codex_home: str,
    *,
    credentials_manager: CredentialsManager | None,
    user_scoped: bool = False,
    rejected_access_token: str | None = None,
) -> BorrowedCodexLogin:
    """Borrow a dashboard or personal login, keeping storage and upstream errors private."""
    try:
        return _borrow_codex_key(
            codex_home,
            user_scoped=user_scoped,
            rejected_access_token=rejected_access_token,
            credentials_manager=credentials_manager,
        )
    except (CodexAuthError, OSError, ValueError):
        raise (login_required_error() if user_scoped else shared_login_required_error()) from None


def _borrow_codex_key(
    codex_home: str | Path | None,
    *,
    user_scoped: bool = False,
    rejected_access_token: str | None = None,
    credentials_manager: CredentialsManager | None = None,
) -> BorrowedCodexLogin:
    auth_path = _codex_home_path(codex_home=codex_home) / "auth.json"
    if not auth_path.exists():
        msg = f"Codex auth file not found at {auth_path}. Run `codex login` first."
        raise CodexAuthError(msg)

    locked = user_scoped or credentials_manager is not None
    if not locked:
        # Keep the shared CLI's unlocked fast path, which also works with a read-only login directory.
        _, tokens = _read_codex_auth(auth_path)
        if (access_token := _usable_access_token(tokens)) is not None:
            return BorrowedCodexLogin(access_token, _account_id(tokens), "")

    with advisory_file_lock(auth_path.with_name(_AUTH_LOCK_NAME)):
        auth, tokens = _read_codex_auth(auth_path, credentials_manager=credentials_manager)
        access_token = _usable_access_token(tokens)
        if access_token is None or access_token == rejected_access_token:
            _refresh_codex_auth(
                auth_path,
                auth,
                tokens,
                user_scoped=user_scoped,
                rejected_access_token=rejected_access_token,
                credentials_manager=credentials_manager,
            )
            access_token = str(tokens["access_token"])
        owner = _login_owner_tag(codex_home, auth, tokens) if locked else ""
        return BorrowedCodexLogin(access_token, _account_id(tokens), owner)


def _refresh_codex_auth(
    auth_path: Path,
    auth: dict[str, Any],
    tokens: dict[str, Any],
    *,
    user_scoped: bool,
    rejected_access_token: str | None,
    credentials_manager: CredentialsManager | None,
) -> None:
    locked = user_scoped or credentials_manager is not None
    refresh_token = tokens.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token.strip():
        # Local expiry alone isn't a rejection. Forget only the exact login Codex actually refused.
        if rejected_access_token == tokens["access_token"]:
            _mark_rejected(auth_path, auth, credentials_manager, user_scoped=user_scoped)
        msg = "No Codex refresh token found. Run `codex login` to re-authenticate."
        raise CodexAuthError(msg)

    try:
        refreshed = _refresh_codex_tokens(refresh_token)
    except CodexAuthError as error:
        if not locked:
            raise
        # The refresh lock still owns this exact login. An outage must never delete it.
        if isinstance(error, _CodexRefreshRejectedError):
            _mark_rejected(auth_path, auth, credentials_manager, user_scoped=user_scoped)
            raise
        raise _refresh_unavailable() from None
    if not isinstance(refreshed.get("access_token"), str) or not refreshed["access_token"].strip():
        if locked:
            raise _refresh_unavailable()
        msg = "Codex token refresh response did not include an access token."
        raise CodexAuthError(msg)

    _update_tokens(tokens, refreshed)
    auth["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    _write_auth(auth_path, auth, credentials_manager)


def _mark_rejected(
    path: Path,
    auth: dict[str, Any],
    manager: CredentialsManager | None,
    *,
    user_scoped: bool,
) -> None:
    if user_scoped:
        path.unlink()
    elif manager is not None:
        # Keep the file shadowing the host login, but stop borrowing an account we know is revoked.
        _write_auth(path, auth | {"mindroom_login_rejected": True}, manager)


def reject_shared_codex_login(
    codex_home: str,
    token: str,
    owner: str | None,
    credentials_manager: CredentialsManager,
) -> None:
    """Mark a definitively rejected dashboard login without overwriting a concurrent reconnect."""
    path = Path(codex_home) / "auth.json"
    try:
        with advisory_file_lock(path.with_name(_AUTH_LOCK_NAME)):
            auth, tokens = _read_codex_auth(path, credentials_manager=credentials_manager)
            if tokens["access_token"] == token and _login_owner_tag(codex_home, auth, tokens) == owner:
                _mark_rejected(path, auth, credentials_manager, user_scoped=False)
    except (CodexAuthError, OSError, ValueError):
        pass  # A removed or unreadable login is already unavailable. Never leak a storage error.


def _refresh_unavailable() -> ProviderUnavailable:
    return ProviderUnavailable("Codex sign-in could not be refreshed. Try again later.", provider="codex")


def _codex_home_path(*, codex_home: str | Path | None) -> Path:
    try:
        return Path(codex_home if codex_home is not None else "~/.codex").expanduser()
    except RuntimeError:
        msg = "Cannot expand Codex home path."
        raise CodexAuthError(msg) from None


def _read_codex_auth(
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
            auth = credentials_manager.decode_credentials(_CODEX_CREDENTIAL_SERVICE, auth_path.read_bytes())
    except (OSError, TypeError, ValueError, RecursionError, InvalidTag):
        msg = "Cannot read Codex auth.json. Run `codex login` again."
        raise CodexAuthError(msg) from None
    # Even without encryption, a dashboard login cannot be borrowed as CLI auth by a proxy route.
    if credentials_manager is None and isinstance(auth, Mapping) and auth.get("mindroom_shared_login") is True:
        msg = "This Codex login is managed by the MindRoom dashboard."
        raise CodexAuthError(msg)
    return auth, _validated_tokens(auth)


def _validated_tokens(auth: object) -> dict[str, Any]:
    if not isinstance(auth, Mapping) or auth.get("auth_mode") != "chatgpt":
        msg = "Codex auth.json must use ChatGPT OAuth auth_mode. Run `codex login` first."
        raise CodexAuthError(msg)
    if auth.get("mindroom_login_rejected") is True:
        msg = "The saved Codex login was rejected."
        raise CodexAuthError(msg)
    tokens = auth.get("tokens")
    if not isinstance(tokens, dict) or not isinstance(access := tokens.get("access_token"), str) or not access.strip():
        msg = "No ChatGPT access token found in Codex auth.json. Run `codex login` first."
        raise CodexAuthError(msg)
    return tokens


def _usable_access_token(tokens: dict[str, Any]) -> str | None:
    access_token = str(tokens["access_token"])
    expires_at = _jwt_exp(access_token)
    if expires_at is None or time.time() >= expires_at - _CODEX_REFRESH_SKEW_SECONDS:
        return None
    return access_token


def _account_id(tokens: Mapping[str, Any]) -> str | None:
    return str(tokens["account_id"]) if tokens.get("account_id") else _id_token_claim(tokens, "chatgpt_account_id")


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


def _id_token_claim(tokens: Mapping[str, Any], name: str) -> str | None:
    id_token = tokens.get("id_token")
    if not isinstance(id_token, str) or not id_token:
        return None
    auth_claim = (_jwt_payload(id_token) or {}).get("https://api.openai.com/auth")
    claim = auth_claim.get(name) if isinstance(auth_claim, dict) else None
    return claim.strip() if isinstance(claim, str) and claim.strip() else None


def _refresh_codex_tokens(refresh_token: str) -> dict[str, Any]:
    return post_token_refresh(
        _CODEX_REFRESH_URL,
        service="Codex",
        error=CodexAuthError,
        refused=_refused_refresh,
        json_body={"client_id": CODEX_CLIENT_ID, "grant_type": "refresh_token", "refresh_token": refresh_token},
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
    """Return the optional ``client_metadata`` naming this Codex installation if it can be read."""
    try:
        installation_path = _codex_home_path(codex_home=codex_home) / "installation_id"
        if not installation_path.is_file():
            return {}
        installation_id = installation_path.read_text(encoding="utf-8").strip()
    except (CodexAuthError, OSError, UnicodeDecodeError):
        return {}
    return {_CODEX_INSTALLATION_ID_HEADER: installation_id} if installation_id else {}
