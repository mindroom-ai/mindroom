"""Matrix user account management for agents."""

import asyncio
import contextlib
import hashlib
import hmac
import secrets
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from functools import cached_property, partial
from uuid import UUID

import httpx
import nio
from aiohttp import ClientError, ClientResponse
from nio.durable import DurableSyncConfig

from mindroom.constants import RuntimePaths, runtime_matrix_homeserver, runtime_matrix_ssl_verify
from mindroom.logging_config import get_logger
from mindroom.matrix import appservice, provisioning, provisioning_env
from mindroom.matrix._owned_session import (
    IngestionConsumerStore,
    MatrixCredentials,
    OwnedMatrixSession,
    login_password_credentials,
    open_owned_matrix_session,
    restore_credentials,
)
from mindroom.matrix.client_session import (
    PermanentMatrixStartupError,
    create_matrix_http_client,
    matrix_client,
    matrix_startup_error,
    olm_store_exists,
)
from mindroom.matrix.cross_signing import ensure_agent_cross_signing
from mindroom.matrix.identity import MatrixID, managed_account_key, parse_current_matrix_user_id
from mindroom.matrix.state import MatrixAccount, matrix_state_for_runtime, update_matrix_state
from mindroom.matrix_identifiers import agent_username_localpart, extract_server_name_from_homeserver

__all__ = [
    "INTERNAL_USER_ACCOUNT_KEY",
    "INTERNAL_USER_AGENT_NAME",
    "AgentMatrixUser",
    "ManagedAccountProvisioningRequest",
    "create_agent_http_client",
    "create_agent_user",
    "load_agent_user",
    "login_agent_http_client",
    "login_agent_owned_session",
    "preflight_managed_account_provisioning",
    "throwaway_agent_session",
]

logger = get_logger(__name__)

_ONE_TIME_SESSION_LOGOUT_TIMEOUT_SECONDS = 10
_INVALID_REGISTRATION_TOKEN_MESSAGE = (
    "Matrix registration failed: MATRIX_REGISTRATION_TOKEN is invalid. "  # noqa: S105
    "Generate/issue a valid token for bot provisioning and try again."
)


INTERNAL_USER_AGENT_NAME = "user"
INTERNAL_USER_ACCOUNT_KEY = managed_account_key(INTERNAL_USER_AGENT_NAME)


@dataclass
class AgentMatrixUser:
    """Represents a Matrix user account for an agent."""

    agent_name: str
    user_id: str
    display_name: str
    password: str | None
    device_id: str | None = None
    access_token: str | None = None

    @cached_property
    def matrix_id(self) -> MatrixID:
        """MatrixID object from user_id."""
        return MatrixID.parse(self.user_id)


@dataclass(frozen=True)
class ManagedAccountProvisioningRequest:
    """One managed Matrix account that may be created during account preparation."""

    entity_name: str
    username: str | None = None


def _account_label(entity_name: str) -> str:
    if entity_name == INTERNAL_USER_AGENT_NAME:
        return "internal user"
    return f"entity {entity_name!r}"


def preflight_managed_account_provisioning(
    requests: list[ManagedAccountProvisioningRequest],
    runtime_paths: RuntimePaths,
) -> None:
    """Reject localpart collisions before creating any missing managed account."""
    state = matrix_state_for_runtime(runtime_paths)
    unique_requests = {managed_account_key(request.entity_name): request for request in requests}
    existing_owners_by_username = {
        account.username: _account_label(account_key.removeprefix("agent_"))
        for account_key, account in state.accounts.items()
    }
    pending_owners_by_username: dict[str, str] = {}

    for account_key, request in unique_requests.items():
        existing_account = state.get_account(account_key)
        if existing_account is not None:
            _validate_existing_account_request(
                agent_name=request.entity_name,
                requested_username=request.username,
                existing_account=existing_account,
            )
            continue

        username = request.username or agent_username_localpart(request.entity_name, runtime_paths=runtime_paths)
        label = _account_label(request.entity_name)
        existing_owner = existing_owners_by_username.get(username)
        if existing_owner is not None:
            msg = (
                "Matrix account localpart collision before provisioning: "
                f"{label} would create {username!r}, already used by {existing_owner}."
            )
            raise matrix_startup_error(msg, permanent=True)

        pending_owner = pending_owners_by_username.get(username)
        if pending_owner is not None:
            msg = (
                "Matrix account localpart collision before provisioning: "
                f"{label} and {pending_owner} would both create {username!r}."
            )
            raise matrix_startup_error(msg, permanent=True)
        pending_owners_by_username[username] = label


def _get_agent_credentials(agent_name: str, runtime_paths: RuntimePaths) -> MatrixAccount | None:
    """Return one agent's persisted account from matrix_state.yaml, shared and read-only."""
    return matrix_state_for_runtime(runtime_paths).get_account(managed_account_key(agent_name))


def load_agent_user(agent_name: str, runtime_paths: RuntimePaths) -> AgentMatrixUser | None:
    """Load one already-provisioned managed account without creating it."""
    account = _get_agent_credentials(agent_name, runtime_paths)
    if account is None:
        return None
    domain = account.domain or extract_server_name_from_homeserver(
        runtime_matrix_homeserver(runtime_paths),
        runtime_paths=runtime_paths,
    )
    return AgentMatrixUser(
        agent_name=agent_name,
        user_id=MatrixID.from_username(account.username, domain).full_id,
        display_name=agent_name,
        password=account.password,
        device_id=account.device_id,
        access_token=account.access_token,
    )


def create_agent_http_client(agent_name: str, runtime_paths: RuntimePaths) -> nio.AsyncClient:
    """Use saved account credentials for HTTP without owning crypto or renewing login."""
    agent_user = load_agent_user(agent_name, runtime_paths)
    if agent_user is None or not agent_user.access_token:
        msg = f"An authenticated Matrix account for {agent_name!r} is required; start MindRoom first"
        raise ValueError(msg)
    client = create_matrix_http_client(
        runtime_matrix_homeserver(runtime_paths),
        runtime_paths,
        agent_user.user_id,
    )
    client.access_token = agent_user.access_token
    client.device_id = agent_user.device_id or ""
    return client


def _save_agent_credentials(
    agent_name: str,
    username: str,
    password: str | None,
    runtime_paths: RuntimePaths,
    *,
    domain: str,
    requested_username: str | None = None,
    device_id: str | None = None,
    access_token: str | None = None,
) -> None:
    """Save credentials for a specific agent to matrix_state.yaml.

    Args:
        agent_name: The agent name
        username: The Matrix username
        password: The Matrix password
        runtime_paths: Explicit runtime context for matrix state persistence
        domain: The Matrix domain to persist with the account
        requested_username: Optional Matrix username originally requested at account creation
        device_id: Optional Matrix device ID to persist with the account
        access_token: Optional Matrix access token to persist with the account

    """
    agent_key = managed_account_key(agent_name)
    update_matrix_state(
        runtime_paths,
        lambda state: state.add_account(
            agent_key,
            username,
            password,
            requested_username=requested_username,
            domain=domain,
            device_id=device_id,
            access_token=access_token,
        ),
    )
    logger.info("agent_credentials_saved", agent=agent_name)


def _validated_expected_agent_user_id(agent_user: AgentMatrixUser) -> str:
    return _validated_returned_user_id(agent_user.user_id, source="Managed Matrix account")


def _persist_authenticated_agent_session(
    agent_user: AgentMatrixUser,
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
) -> None:
    """Persist one agent session so restarts can reuse the same Matrix device."""
    matrix_id = MatrixID.parse(client.user_id)
    _save_agent_credentials(
        agent_user.agent_name,
        matrix_id.username,
        agent_user.password,
        runtime_paths,
        domain=matrix_id.domain,
        device_id=client.device_id,
        access_token=client.access_token,
    )
    logger.info(
        "agent_session_persisted",
        agent=agent_user.agent_name,
        device_id=client.device_id,
        has_access_token=bool(client.access_token),
    )
    agent_user.device_id = client.device_id
    agent_user.access_token = client.access_token


async def _homeserver_requires_registration_token(
    homeserver: str,
    runtime_paths: RuntimePaths,
) -> bool:
    """Check whether the homeserver advertises registration-token flow."""
    url = f"{homeserver.rstrip('/')}/_matrix/client/v3/register"
    try:
        async with httpx.AsyncClient(
            timeout=5,
            verify=runtime_matrix_ssl_verify(runtime_paths=runtime_paths),
        ) as client:
            response = await client.post(url, json={})
            data = response.json()
    except (httpx.HTTPError, ValueError):
        return False

    flows = data.get("flows")
    if not isinstance(flows, list):
        return False
    for flow in flows:
        if not isinstance(flow, dict):
            continue
        stages = flow.get("stages")
        if isinstance(stages, list) and "m.login.registration_token" in stages:
            return True
    return False


async def _registration_failure_message(
    response: nio.ErrorResponse,
    homeserver: str,
    registration_token: str | None,
    runtime_paths: RuntimePaths,
) -> str | None:
    if (
        response.status_code == "M_FORBIDDEN"
        and registration_token
        and "Invalid registration token" in (response.message or "")
    ):
        return _INVALID_REGISTRATION_TOKEN_MESSAGE

    if (
        response.message == "unknown error"
        and not registration_token
        and await _homeserver_requires_registration_token(homeserver, runtime_paths)
    ):
        return (
            "Matrix homeserver requires registration tokens for account creation. "
            "Set MATRIX_REGISTRATION_TOKEN and retry."
        )

    return None


async def _register_user_with_token(
    *,
    homeserver: str,
    user_id: str,
    username: str,
    password: str,
    display_name: str,
    registration_token: str,
    runtime_paths: RuntimePaths,
) -> str:
    """Register a user with token auth, supporting both direct and UIAA flows."""
    provisioning_env.ensure_registration_token_destination(runtime_paths, homeserver)
    homeserver = homeserver.strip()
    register_url = f"{homeserver.rstrip('/')}/_matrix/client/v3/register"
    request_payload = {
        "username": username,
        "password": password,
        "device_name": "mindroom_agent",
        "auth": {
            "type": "m.login.registration_token",
            "token": registration_token,
        },
    }

    try:
        async with httpx.AsyncClient(
            timeout=10,
            verify=runtime_matrix_ssl_verify(runtime_paths=runtime_paths),
        ) as client:
            response = await client.post(register_url, json=request_payload)
    except httpx.HTTPError as exc:
        msg = f"Could not reach Matrix homeserver ({homeserver}) during registration: {exc}"
        raise matrix_startup_error(msg) from exc

    detail, errcode = _registration_http_error_details(response)
    if response.is_success:
        user_id = _direct_registration_success_user_id(response)
        logger.info("matrix_user_registered_with_token", user_id=user_id)
    elif errcode == "M_USER_IN_USE":
        logger.info("matrix_user_already_exists", user_id=user_id)
    else:
        permanent_error = _direct_token_registration_error(username=username, errcode=errcode, detail=detail)
        if permanent_error is not None:
            raise permanent_error
        logger.info(
            "Direct token registration failed; falling back to matrix-nio interactive registration",
            user_id=user_id,
            status_code=response.status_code,
            errcode=errcode,
            detail=detail,
        )
        return await _register_user_with_token_via_nio(
            homeserver=homeserver,
            user_id=user_id,
            username=username,
            password=password,
            display_name=display_name,
            registration_token=registration_token,
            runtime_paths=runtime_paths,
        )

    return await _login_existing_user_or_raise_collision(
        homeserver=homeserver,
        user_id=user_id,
        password=password,
        display_name=display_name,
        runtime_paths=runtime_paths,
    )


def _synapse_shared_secret_registration_mac(
    *,
    shared_secret: str,
    nonce: str,
    username: str,
    password: str,
) -> str:
    mac = hmac.new(key=shared_secret.encode("utf-8"), digestmod=hashlib.sha1)
    for index, value in enumerate((nonce, username, password, "notadmin")):
        if index:
            mac.update(b"\x00")
        mac.update(value.encode("utf-8"))
    return mac.hexdigest()


def _synapse_shared_secret_nonce(response: httpx.Response) -> str:
    if not response.is_success:
        detail, _ = _registration_http_error_details(response)
        msg = f"Synapse shared-secret registration nonce request failed: HTTP {response.status_code}: {detail}"
        raise matrix_startup_error(msg, permanent=response.status_code in {400, 401, 403, 404})
    try:
        body = response.json()
    except ValueError as exc:
        msg = "Synapse shared-secret registration nonce response missing valid JSON."
        raise matrix_startup_error(msg, permanent=True) from exc
    if not isinstance(body, dict):
        msg = "Synapse shared-secret registration nonce response payload must be an object."
        raise matrix_startup_error(msg, permanent=True)
    nonce = body.get("nonce")
    if not isinstance(nonce, str) or not nonce.strip():
        msg = "Synapse shared-secret registration nonce response missing nonce."
        raise matrix_startup_error(msg, permanent=True)
    return nonce.strip()


async def _register_user_with_synapse_shared_secret(
    *,
    homeserver: str,
    user_id: str,
    username: str,
    password: str,
    display_name: str,
    shared_secret: str,
    runtime_paths: RuntimePaths,
) -> str:
    """Register a user with Synapse's shared-secret admin registration API."""
    register_url = f"{homeserver.rstrip('/')}/_synapse/admin/v1/register"
    try:
        async with httpx.AsyncClient(
            timeout=10,
            verify=runtime_matrix_ssl_verify(runtime_paths=runtime_paths),
        ) as client:
            nonce = _synapse_shared_secret_nonce(await client.get(register_url))
            response = await client.post(
                register_url,
                json={
                    "nonce": nonce,
                    "username": username,
                    "password": password,
                    "admin": False,
                    "mac": _synapse_shared_secret_registration_mac(
                        shared_secret=shared_secret,
                        nonce=nonce,
                        username=username,
                        password=password,
                    ),
                    "displayname": display_name,
                    "inhibit_login": True,
                },
            )
    except httpx.HTTPError as exc:
        msg = f"Could not reach Synapse shared-secret registration endpoint ({homeserver}): {exc}"
        raise matrix_startup_error(msg) from exc

    detail, errcode = _registration_http_error_details(response)
    if response.is_success:
        actual_user_id = _direct_registration_success_user_id(response)
        logger.info("matrix_user_registered_with_synapse_shared_secret", user_id=actual_user_id)
    elif errcode == "M_USER_IN_USE":
        actual_user_id = user_id
        logger.info("matrix_user_already_exists", user_id=user_id)
    else:
        msg = f"Synapse shared-secret registration failed for user {username}: {detail}"
        raise matrix_startup_error(msg, permanent=response.status_code in {400, 401, 403, 404})

    return await _login_existing_user_or_raise_collision(
        homeserver=homeserver,
        user_id=actual_user_id,
        password=password,
        display_name=display_name,
        runtime_paths=runtime_paths,
    )


def _validated_returned_user_id(raw_user_id: object, *, source: str) -> str:
    if not isinstance(raw_user_id, str) or not raw_user_id.strip():
        msg = f"{source} response missing user_id"
        raise matrix_startup_error(msg, permanent=True)
    try:
        return parse_current_matrix_user_id(raw_user_id.strip())
    except ValueError as exc:
        msg = f"{source} response returned invalid user_id {raw_user_id!r}"
        raise matrix_startup_error(msg, permanent=True) from exc


def _validated_login_user_id(login_response: nio.LoginResponse, *, expected_user_id: str) -> str:
    actual_user_id = _validated_returned_user_id(login_response.user_id, source="Matrix login")
    expected = _validated_returned_user_id(expected_user_id, source="Matrix login request")
    if actual_user_id != expected:
        msg = f"Matrix login returned {actual_user_id} while provisioning expected {expected}"
        raise matrix_startup_error(msg, permanent=True)
    return actual_user_id


def _direct_registration_success_user_id(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError as exc:
        msg = "Matrix registration response missing valid JSON."
        raise matrix_startup_error(msg, permanent=True) from exc
    if not isinstance(body, dict):
        msg = "Matrix registration response payload must be an object."
        raise matrix_startup_error(msg, permanent=True)
    return _validated_returned_user_id(body.get("user_id"), source="Matrix registration")


def _registration_http_error_details(response: httpx.Response) -> tuple[str, str | None]:
    """Extract a human-readable error detail and errcode from an HTTP response."""
    detail = response.text.strip() or "unknown error"
    errcode = None
    try:
        body = response.json()
    except ValueError:
        return detail, errcode

    if not isinstance(body, dict):
        return detail, errcode
    raw_errcode = body.get("errcode")
    if isinstance(raw_errcode, str) and raw_errcode:
        errcode = raw_errcode
    raw_error = body.get("error")
    if raw_error is not None:
        detail = str(raw_error)
    return detail, errcode


def _direct_token_registration_error(
    *,
    username: str,
    errcode: str | None,
    detail: str,
) -> ValueError | None:
    """Return a permanent startup error for terminal direct token registration failures."""
    if errcode == "M_FORBIDDEN" and "Invalid registration token" in detail:
        return matrix_startup_error(_INVALID_REGISTRATION_TOKEN_MESSAGE, permanent=True)
    if errcode == "M_INVALID_USERNAME":
        msg = f"Failed to register user {username}: {errcode}"
        return matrix_startup_error(msg, permanent=True)
    return None


def _validate_existing_account_request(
    *,
    agent_name: str,
    requested_username: str | None,
    existing_account: MatrixAccount,
) -> None:
    """Refuse a configured username that differs from the one the stored account was created with.

    An account without a recorded request counts its stored username as the request: one added by hand to adopt an
    existing Matrix account, as docs/matrix.md describes, or one saved before v2026.5.161 recorded requests.
    """
    if requested_username is None:
        return
    stored_request = existing_account.requested_username or existing_account.username
    if stored_request == requested_username:
        return
    if agent_name == INTERNAL_USER_AGENT_NAME:
        setting, account = "mindroom_user.username", "internal Matrix account"
    else:
        setting, account = f"agents.{agent_name}.matrix_username", "agent's Matrix account"
    msg = (
        f"{setting} cannot be changed after the {account} has been created. "
        f"Configured username {requested_username!r} does not match the original requested username "
        f"{stored_request!r}."
    )
    raise matrix_startup_error(msg, permanent=True)


async def _register_user_with_token_via_nio(
    *,
    homeserver: str,
    user_id: str,
    username: str,
    password: str,
    display_name: str,
    registration_token: str,
    runtime_paths: RuntimePaths,
) -> str:
    """Fallback to matrix-nio's interactive registration for spec-strict homeservers."""
    async with matrix_client(homeserver, runtime_paths, user_id, same_origin_redirects_only=True) as client:
        response = await client.register_with_token(
            username=username,
            password=password,
            registration_token=registration_token,
            device_name="mindroom_agent",
        )
        return await _handle_register_response(
            response=response,
            client=client,
            homeserver=homeserver,
            user_id=user_id,
            username=username,
            password=password,
            display_name=display_name,
            registration_token=registration_token,
            runtime_paths=runtime_paths,
        )


def _account_collision_error(user_id: str, login_response: object) -> ValueError:
    msg = (
        f"Matrix account collision for {user_id}: the user already exists but login with the configured password failed "
        f"({login_response}). Choose an unused name: another matrix_username or mindroom_user.username, or for "
        "generated names a new namespace (`mindroom connect` again on a paired install, otherwise a unique "
        "MINDROOM_NAMESPACE). To use the existing account instead, add its credentials to matrix_state.yaml "
        "(https://docs.mindroom.chat/matrix/#use-an-existing-matrix-account)."
    )
    return matrix_startup_error(msg, permanent=True)


async def _sync_display_name(client: nio.AsyncClient, user_id: str, display_name: str) -> None:
    """Update the profile without letting a refused redirect undo successful account setup."""
    try:
        response = await client.set_displayname(display_name)
    except PermanentMatrixStartupError as exc:
        error = str(exc)
    else:
        if not isinstance(response, nio.ErrorResponse):
            return
        error = str(response)
    logger.warning("matrix_user_display_name_sync_failed", user_id=user_id, error=error)


async def _login_and_sync_display_name(
    *,
    client: nio.AsyncClient,
    password: str,
    display_name: str,
) -> nio.LoginResponse | nio.LoginError:
    """Login with known password and keep display name synchronized."""
    login_response = await client.login(password)
    if isinstance(login_response, nio.LoginResponse):
        await _sync_display_name(client, client.user_id, display_name)
    return login_response


async def _login_existing_user_or_raise_collision(
    *,
    homeserver: str,
    user_id: str,
    password: str,
    display_name: str,
    runtime_paths: RuntimePaths,
) -> str:
    """Login an existing user with a fresh client, sync display name, and fail permanently on collisions."""
    async with matrix_client(homeserver, user_id=user_id, runtime_paths=runtime_paths) as client:
        login_response = await _login_and_sync_display_name(
            client=client,
            password=password,
            display_name=display_name,
        )
    if not isinstance(login_response, nio.LoginResponse):
        raise _account_collision_error(user_id, login_response)
    return _validated_login_user_id(login_response, expected_user_id=user_id)


async def _login_existing_user_with_client_or_raise_collision(
    *,
    client: nio.AsyncClient,
    user_id: str,
    password: str,
    display_name: str,
) -> str:
    """Login an existing user with a provided client, sync display name, and fail on collisions."""
    login_response = await _login_and_sync_display_name(
        client=client,
        password=password,
        display_name=display_name,
    )
    if not isinstance(login_response, nio.LoginResponse):
        raise _account_collision_error(user_id, login_response)
    return _validated_login_user_id(login_response, expected_user_id=user_id)


async def _handle_register_response(
    *,
    response: nio.RegisterResponse | nio.ErrorResponse,
    client: nio.AsyncClient,
    homeserver: str,
    user_id: str,
    username: str,
    password: str,
    display_name: str,
    registration_token: str | None,
    runtime_paths: RuntimePaths,
) -> str:
    """Handle a matrix-nio register response and finalize account setup."""
    if isinstance(response, nio.RegisterResponse):
        actual_user_id = _validated_returned_user_id(response.user_id, source="Matrix registration")
        logger.info("matrix_user_registered", user_id=actual_user_id)
        client.user_id = actual_user_id
        client.access_token = response.access_token
        client.device_id = response.device_id

        await _sync_display_name(client, actual_user_id, display_name)
        return actual_user_id
    if isinstance(response, nio.ErrorResponse) and response.status_code == "M_USER_IN_USE":
        logger.info("matrix_user_already_exists", user_id=user_id)
        return await _login_existing_user_with_client_or_raise_collision(
            client=client,
            user_id=user_id,
            password=password,
            display_name=display_name,
        )

    if not isinstance(response, nio.ErrorResponse):
        msg = f"Failed to register user {username}: {response}"
        raise matrix_startup_error(msg)
    failure_message = await _registration_failure_message(
        response,
        homeserver,
        registration_token,
        runtime_paths,
    )
    if failure_message:
        raise matrix_startup_error(failure_message, permanent=True)
    msg = f"Failed to register user {username}: {response}"
    raise matrix_startup_error(msg, response=response)


async def _register_user(
    homeserver: str,
    username: str,
    password: str,
    display_name: str,
    runtime_paths: RuntimePaths,
) -> str:
    """Register a new Matrix user account.

    Args:
        homeserver: The Matrix homeserver URL
        username: The username for the Matrix account (without domain)
        password: The password for the account
        display_name: The display name for the user
        runtime_paths: Explicit runtime context for env and SSL resolution

    Returns:
        The full Matrix user ID (e.g., @user:localhost)

    Raises:
        ValueError: If registration fails

    """
    server_name = extract_server_name_from_homeserver(homeserver, runtime_paths=runtime_paths)
    user_id = MatrixID.from_username(username, server_name).full_id
    registration_token = provisioning_env.registration_token_from_env(runtime_paths=runtime_paths)
    registration_shared_secret = provisioning_env.registration_shared_secret_from_env(runtime_paths=runtime_paths)

    provisioning_result = await _register_user_via_provisioning_if_configured(
        homeserver=homeserver,
        username=username,
        password=password,
        display_name=display_name,
        registration_token=registration_token,
        runtime_paths=runtime_paths,
    )
    if provisioning_result is not None:
        return provisioning_result
    if registration_shared_secret:
        return await _register_user_with_synapse_shared_secret(
            homeserver=homeserver,
            user_id=user_id,
            username=username,
            password=password,
            display_name=display_name,
            shared_secret=registration_shared_secret,
            runtime_paths=runtime_paths,
        )
    if registration_token:
        return await _register_user_with_token(
            homeserver=homeserver,
            user_id=user_id,
            username=username,
            password=password,
            display_name=display_name,
            registration_token=registration_token,
            runtime_paths=runtime_paths,
        )
    return await _register_user_without_token(
        homeserver=homeserver,
        user_id=user_id,
        username=username,
        password=password,
        display_name=display_name,
        runtime_paths=runtime_paths,
    )


async def _register_user_via_provisioning_if_configured(
    *,
    homeserver: str,
    username: str,
    password: str,
    display_name: str,
    registration_token: str | None,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Register through the provisioning service when local client creds are configured."""
    provisioning_url = provisioning_env.provisioning_url_from_env(runtime_paths=runtime_paths)
    creds = provisioning.required_local_provisioning_client_credentials_for_registration(
        provisioning_url=provisioning_url,
        registration_token=registration_token,
        runtime_paths=runtime_paths,
    )
    if not (creds and provisioning_url):
        return None

    client_id, client_secret = creds
    provisioning_result = await provisioning.register_user_via_provisioning_service(
        provisioning_url=provisioning_url,
        client_id=client_id,
        client_secret=client_secret,
        homeserver=homeserver,
        username=username,
        display_name=display_name,
    )
    provisioning_user_id = _validated_returned_user_id(
        provisioning_result.user_id,
        source="Provisioning service",
    )
    if provisioning_result.status == "created":
        assert provisioning_result.password is not None
        await _replace_one_time_password(
            homeserver=homeserver,
            user_id=provisioning_user_id,
            one_time_password=provisioning_result.password,
            password=password,
            runtime_paths=runtime_paths,
        )
        logger.info("matrix_user_registered_via_provisioning", user_id=provisioning_user_id)
        return provisioning_user_id

    logger.info("matrix_user_already_exists_via_provisioning", user_id=provisioning_user_id)
    return await _login_existing_user_or_raise_collision(
        homeserver=homeserver,
        user_id=provisioning_user_id,
        password=password,
        display_name=display_name,
        runtime_paths=runtime_paths,
    )


def _one_time_password_error(user_id: str, detail: str) -> ValueError:
    msg = (
        f"Matrix account {user_id} was created, but replacing its one-time password failed{detail}. "
        "Nobody knows this account's password now, so it cannot be used again. "
        "Run `mindroom connect --force` to pair again, which gives new agent accounts a new namespace, then restart."
    )
    return matrix_startup_error(msg, permanent=True)


async def _replace_one_time_password(
    *,
    homeserver: str,
    user_id: str,
    one_time_password: str,
    password: str,
    runtime_paths: RuntimePaths,
) -> None:
    """Change a provisioned account's one-time password to this install's own password."""
    client = create_matrix_http_client(homeserver, runtime_paths, user_id)
    try:
        try:
            response = await client.login(one_time_password)
            if isinstance(response, nio.LoginResponse):
                auth = {
                    "type": "m.login.password",
                    "identifier": {"type": "m.id.user", "user": user_id},
                    "password": one_time_password,
                }
                response = await client.change_password(auth, password)
        except (ClientError, TimeoutError) as exc:
            raise _one_time_password_error(user_id, f": {exc!r}") from exc
        # nio parses a non-JSON error body as {}, which passes the empty ChangePasswordResponse schema.
        transport = response.transport_response
        status = transport.status if isinstance(transport, ClientResponse) else None
        if not (isinstance(response, nio.ChangePasswordResponse) and status is not None and 200 <= status < 300):
            detail = f": {response}" if isinstance(response, nio.ErrorResponse) else ""
            raise _one_time_password_error(user_id, f" (HTTP {status}){detail}")
        # Best effort: the password is already replaced, so a failed logout only leaves an unused session behind.
        with contextlib.suppress(ClientError, TimeoutError):
            async with asyncio.timeout(_ONE_TIME_SESSION_LOGOUT_TIMEOUT_SECONDS):
                await client.logout()
    finally:
        await client.close()


async def _register_user_without_token(
    *,
    homeserver: str,
    user_id: str,
    username: str,
    password: str,
    display_name: str,
    runtime_paths: RuntimePaths,
) -> str:
    """Register directly against the Matrix homeserver without token auth."""
    async with matrix_client(homeserver, user_id=user_id, runtime_paths=runtime_paths) as client:
        response = await client.register(
            username=username,
            password=password,
            device_name="mindroom_agent",
        )
        return await _handle_register_response(
            response=response,
            client=client,
            homeserver=homeserver,
            user_id=user_id,
            username=username,
            password=password,
            display_name=display_name,
            registration_token=None,
            runtime_paths=runtime_paths,
        )


async def create_agent_user(
    homeserver: str,
    agent_name: str,
    agent_display_name: str,
    runtime_paths: RuntimePaths,
    username: str | None = None,
) -> AgentMatrixUser:
    """Create or retrieve a Matrix user account for an agent.

    Args:
        homeserver: The Matrix homeserver URL
        agent_name: The internal agent name (e.g., 'calculator')
        agent_display_name: The display name for the agent (e.g., 'CalculatorAgent')
        username: Optional Matrix username localpart to request when creating a missing account
        runtime_paths: Explicit runtime context for env and SSL resolution

    Returns:
        AgentMatrixUser object with account details

    """
    auth = appservice.resolve_managed_account_auth(runtime_paths)

    # Check if credentials already exist in matrix_state.yaml
    existing_account = _get_agent_credentials(agent_name, runtime_paths)
    if existing_account is not None:
        _validate_existing_account_request(
            agent_name=agent_name,
            requested_username=username,
            existing_account=existing_account,
        )
        if auth.mode == "password" and existing_account.password is None:
            msg = f"Stored Matrix credentials for {agent_name} are incomplete"
            raise matrix_startup_error(msg, permanent=True)
        logger.info("agent_credentials_loaded", agent=agent_name)
        domain = existing_account.domain or extract_server_name_from_homeserver(homeserver, runtime_paths=runtime_paths)
        return AgentMatrixUser(
            agent_name=agent_name,
            user_id=MatrixID.from_username(existing_account.username, domain).full_id,
            display_name=agent_display_name,
            password=existing_account.password if auth.mode == "password" else None,
            device_id=existing_account.device_id,
            access_token=existing_account.access_token,
        )

    # Generate new credentials
    requested_username = username or agent_username_localpart(agent_name, runtime_paths=runtime_paths)
    password = secrets.token_urlsafe(24) if auth.mode == "password" else None
    logger.info("agent_credentials_generated", agent=agent_name)
    if auth.mode == "appservice":
        assert auth.appservice_token is not None
        server_name = extract_server_name_from_homeserver(homeserver, runtime_paths=runtime_paths)
        user_id = await appservice.register_appservice_user(
            homeserver,
            username=requested_username,
            expected_user_id=MatrixID.from_username(requested_username, server_name).full_id,
            token=auth.appservice_token,
            runtime_paths=runtime_paths,
        )
    else:
        assert password is not None
        user_id = await _register_user(
            homeserver=homeserver,
            username=requested_username,
            password=password,
            display_name=agent_display_name,
            runtime_paths=runtime_paths,
        )
    actual_matrix_id = MatrixID.parse(user_id)
    # Save credentials only after registration/verification succeeds.
    _save_agent_credentials(
        agent_name,
        actual_matrix_id.username,
        password,
        runtime_paths,
        domain=actual_matrix_id.domain,
        requested_username=requested_username,
    )
    logger.info("agent_credentials_saved_after_registration", agent=agent_name)
    return AgentMatrixUser(
        agent_name=agent_name,
        user_id=user_id,
        display_name=agent_display_name,
        password=password,
    )


async def _owned_agent_credentials(
    homeserver: str,
    agent_user: AgentMatrixUser,
    expected_user_id: str,
    auth: appservice.ManagedAccountAuth,
    runtime_paths: RuntimePaths,
) -> tuple[MatrixCredentials, str]:
    """Resolve exact credentials without opening an ordinary MatrixStore."""
    if agent_user.device_id is not None:
        if not olm_store_exists(expected_user_id, agent_user.device_id, runtime_paths):
            msg = "The Matrix device store is missing; restore its backup before restarting. Automatic device replacement is unsupported"
            raise matrix_startup_error(msg, permanent=True)
        if not agent_user.access_token:
            msg = "Stored Matrix device credentials are incomplete; restore them before restarting"
            raise matrix_startup_error(msg, permanent=True)
        restored = await restore_credentials(
            homeserver,
            expected_user_id,
            agent_user.device_id,
            agent_user.access_token,
            runtime_paths,
        )
        if restored is not None:
            return restored, "Matrix session restore"
    return await _configured_auth_credentials(homeserver, agent_user, expected_user_id, auth, runtime_paths)


async def _configured_auth_credentials(
    homeserver: str,
    agent_user: AgentMatrixUser,
    expected_user_id: str,
    auth: appservice.ManagedAccountAuth,
    runtime_paths: RuntimePaths,
) -> tuple[MatrixCredentials, str]:
    """Log in through the configured account auth, keeping any saved device."""
    if auth.mode == "appservice":
        assert auth.appservice_token is not None
        credentials = await appservice.login_appservice_credentials(
            homeserver,
            user_id=expected_user_id,
            token=auth.appservice_token,
            runtime_paths=runtime_paths,
            device_id=agent_user.device_id,
        )
        return MatrixCredentials(*credentials), "Matrix application-service login"
    if agent_user.password is None:
        msg = f"Stored Matrix password for {agent_user.agent_name} is missing"
        raise matrix_startup_error(msg, permanent=True)
    return (
        await login_password_credentials(
            homeserver,
            expected_user_id,
            agent_user.password,
            runtime_paths,
            device_id=agent_user.device_id,
        ),
        "Matrix password login",
    )


async def _sync_profile_display_name(client: nio.AsyncClient, agent_user: AgentMatrixUser) -> None:
    """Set the Matrix profile name when it differs from the configured one, such as after a config change."""
    profile = await client.get_displayname(agent_user.user_id)
    if isinstance(profile, nio.ProfileGetDisplayNameResponse) and profile.displayname == agent_user.display_name:
        return
    display_response = await client.set_displayname(agent_user.display_name)
    if isinstance(display_response, nio.ErrorResponse):
        logger.warning(
            "matrix_user_display_name_sync_failed",
            user_id=agent_user.user_id,
            error=str(display_response),
        )


async def _close_failed_owned_agent_login(opened: OwnedMatrixSession) -> None:
    """Release session ownership before HTTP despite either cleanup error."""
    try:
        await opened.session.close()
    except BaseException:
        logger.exception("owned_matrix_session_cleanup_failed")
    try:
        await opened.client.close()
    except BaseException:
        logger.exception("owned_matrix_http_cleanup_failed")


async def login_agent_owned_session(
    homeserver: str,
    agent_user: AgentMatrixUser,
    runtime_paths: RuntimePaths,
    *,
    consumer_store: IngestionConsumerStore,
    new_consumer_generation: UUID,
    config: DurableSyncConfig,
) -> OwnedMatrixSession:
    """Authenticate and open one agent's exclusive durable Matrix session."""
    auth = appservice.resolve_managed_account_auth(runtime_paths)
    expected_user_id = _validated_expected_agent_user_id(agent_user)
    credentials, source = await _owned_agent_credentials(
        homeserver,
        agent_user,
        expected_user_id,
        auth,
        runtime_paths,
    )
    if credentials.user_id != expected_user_id or (
        agent_user.device_id is not None and credentials.device_id != agent_user.device_id
    ):
        msg = f"{source} changed the managed account or device; restore the original device before restarting"
        raise matrix_startup_error(msg, permanent=True)
    opened = await open_owned_matrix_session(
        homeserver,
        credentials,
        runtime_paths,
        consumer_store=consumer_store,
        new_consumer_generation=new_consumer_generation,
        config=config,
        persist_credentials=partial(_persist_authenticated_agent_session, agent_user, runtime_paths=runtime_paths),
    )
    try:
        await _sync_profile_display_name(opened.client, agent_user)
        signed = await ensure_agent_cross_signing(opened.client, agent_user)
        opened.client.cross_signed_device_id = opened.client.device_id if signed else None
    except BaseException:
        await _close_failed_owned_agent_login(opened)
        raise
    return opened


@contextlib.asynccontextmanager
async def throwaway_agent_session(
    homeserver: str,
    agent_user: AgentMatrixUser,
    runtime_paths: RuntimePaths,
) -> AsyncIterator[nio.AsyncClient]:
    """Sign in on a new device that is signed out afterwards and never saved, before the account's bot first starts.

    The bot refuses a saved device without its encryption store, so this session leaves the saved account untouched.
    """
    auth = appservice.resolve_managed_account_auth(runtime_paths)
    fresh_device = replace(agent_user, device_id=None, access_token=None)
    expected_user_id = _validated_expected_agent_user_id(agent_user)
    credentials, _ = await _configured_auth_credentials(homeserver, fresh_device, expected_user_id, auth, runtime_paths)
    client = create_matrix_http_client(homeserver, runtime_paths, credentials.user_id)
    client.device_id = credentials.device_id
    client.access_token = credentials.access_token
    try:
        yield client
    finally:
        try:
            response = await client.logout()
            if isinstance(response, nio.LogoutError):
                logger.warning(
                    "throwaway_session_logout_failed",
                    user_id=credentials.user_id,
                    device_id=credentials.device_id,
                    error=str(response),
                )
        except Exception:
            # The work is done either way; the device only lingers on the homeserver.
            logger.warning(
                "throwaway_session_logout_failed",
                user_id=credentials.user_id,
                device_id=credentials.device_id,
                exc_info=True,
            )
        finally:
            await client.close()


async def login_agent_http_client(
    homeserver: str,
    agent_user: AgentMatrixUser,
    runtime_paths: RuntimePaths,
) -> nio.AsyncClient:
    """Authenticate an HTTP-only client for an account whose device holds no encryption state, and sync its profile name.

    No device keys are at stake, so a saved session the server no longer accepts
    falls back to the configured auth on the same device.
    """
    auth = appservice.resolve_managed_account_auth(runtime_paths)
    expected_user_id = _validated_expected_agent_user_id(agent_user)
    credentials = None
    if agent_user.device_id is not None and agent_user.access_token:
        try:
            credentials = await restore_credentials(
                homeserver,
                expected_user_id,
                agent_user.device_id,
                agent_user.access_token,
                runtime_paths,
            )
        except ValueError:
            logger.warning(
                "matrix_login_restore_failed_falling_back_to_configured_auth",
                agent=agent_user.agent_name,
                user_id=expected_user_id,
                device_id=agent_user.device_id,
            )
    if credentials is None:
        credentials, _ = await _configured_auth_credentials(
            homeserver,
            agent_user,
            expected_user_id,
            auth,
            runtime_paths,
        )
    client = create_matrix_http_client(homeserver, runtime_paths, credentials.user_id)
    client.device_id = credentials.device_id
    client.access_token = credentials.access_token
    _persist_authenticated_agent_session(agent_user, client, runtime_paths)
    try:
        await _sync_profile_display_name(client, agent_user)
    except BaseException:
        await client.close()
        raise
    return client
