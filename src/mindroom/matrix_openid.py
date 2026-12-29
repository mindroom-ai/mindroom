"""Matrix OpenID verification and token-binding detection at the configured homeserver."""

import json
from contextlib import nullcontext
from typing import Literal

import aiohttp
from pydantic import BaseModel, ConfigDict, Field

from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.constants import RuntimePaths, runtime_matrix_homeserver
from mindroom.logging_config import get_logger
from mindroom.matrix.server_features import homeserver_unstable_features
from mindroom.matrix_identifiers import is_concrete_matrix_user_id, storable_matrix_id
from mindroom.origins import deployment_origin, local_api_origin, normalized_origin
from mindroom.requester_identity import runtime_matrix_domain

__all__ = [
    "MatrixOpenIDError",
    "MatrixOpenIDToken",
    "homeserver_binds_openid_audience",
    "homeserver_openid_binding",
    "is_eligible_local_matrix_user",
    "openid_audience",
    "verify_bound_matrix_openid",
    "verify_matrix_openid",
    "verify_unbound_matrix_openid",
]

# MindRoom's Tuwunel fork binds tokens to this audience (`io.mindroom.openid_audience`); other homeservers ignore it.
_AUDIENCE_PARAM = "io.mindroom.audience"
# The fork lists this in `/_matrix/client/versions` `unstable_features` while it binds tokens.
_BINDING_FEATURE = "io.mindroom.openid_audience"
_BINDING_CHECK_FAILED = "Could not check whether the homeserver binds OpenID tokens"

logger = get_logger(__name__)


class MatrixOpenIDToken(BaseModel):
    """SDK-issued short-lived OpenID payload, never a verifier URL."""

    model_config = ConfigDict(extra="forbid")
    access_token: str = Field(min_length=1, max_length=4096, repr=False)
    token_type: Literal["Bearer"]
    matrix_server_name: str = Field(min_length=1, max_length=255)
    expires_in: int = Field(gt=0)


class MatrixOpenIDError(Exception):
    """Matrix OpenID verification error with HTTP status and detail."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


def openid_audience(paths: RuntimePaths) -> str | None:
    """Return the audience MindRoom asks the homeserver to enforce, never taken from a request.

    It is the normalized origin of `MINDROOM_PUBLIC_URL`, or MindRoom's own local origin when that is unset, which is
    the address MindRoom Chat opens for a backend on the same machine.
    """
    return deployment_origin(paths.env_value("MINDROOM_PUBLIC_URL"), local_api_origin(paths))


def _audience_hint(paths: RuntimePaths, audience: str | None, request_origin: str | None) -> str:
    """Name `MINDROOM_PUBLIC_URL` when it is unset and the request reached MindRoom at another origin than the audience.

    Chat binds a token to the origin it opens, so a binding homeserver refuses it for the default audience.
    """
    origin = normalized_origin(request_origin)
    if (
        audience is None
        or origin is None
        or origin == audience
        or (paths.env_value("MINDROOM_PUBLIC_URL") or "").strip()
    ):
        return ""
    return (
        f" MindRoom checked the token for {audience}; if MindRoom is opened at {origin}, set MINDROOM_PUBLIC_URL to it."
    )


async def verify_matrix_openid(
    token: MatrixOpenIDToken,
    paths: RuntimePaths,
    *,
    request_origin: str | None = None,
    client: aiohttp.ClientSession | None = None,
) -> str:
    """Verify only at the configured homeserver with no redirects or URL logging.

    The origin of `MINDROOM_PUBLIC_URL`, or `http://localhost:<MINDROOM_PORT>` when it is unset, goes along as the
    audience, so a homeserver that binds tokens accepts only a token Chat requested for this deployment. The audience
    never comes from the request, whose `Host` header a replaying backend controls; `request_origin` only adds the fix
    to a failure's message.
    """
    if token.matrix_server_name != runtime_matrix_domain(paths):
        raise MatrixOpenIDError(401, "OpenID server does not match the configured Matrix server.")
    return await _verify_openid_subject(
        token.access_token,
        paths,
        audience=openid_audience(paths),
        request_origin=request_origin,
        client=client,
    )


async def verify_bound_matrix_openid(
    token: MatrixOpenIDToken,
    paths: RuntimePaths,
    *,
    binding_required_detail: str,
    request_origin: str | None = None,
) -> str:
    """Require a token verified for this deployment by a homeserver that enforces audience binding.

    Verify on both sides of the capability check: it only shows binding was on at the time of the probe,
    so a single switch during verification cannot make both checks accept an unbound token.
    """
    # Reuse the transport without carrying response cookies between the checks.
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10),
        cookie_jar=aiohttp.DummyCookieJar(),
    ) as client:
        user_id = await verify_matrix_openid(token, paths, request_origin=request_origin, client=client)
        binding = await homeserver_openid_binding(paths, client=client)
        if binding is None:
            raise MatrixOpenIDError(503, _BINDING_CHECK_FAILED + ".")
        if not binding:
            raise MatrixOpenIDError(403, binding_required_detail)
        if await verify_matrix_openid(token, paths, request_origin=request_origin, client=client) != user_id:
            raise MatrixOpenIDError(401, "Matrix OpenID verification failed.")
    return user_id


async def verify_unbound_matrix_openid(access_token: str, paths: RuntimePaths) -> str:
    """Verify a standard Matrix OpenID token without a deployment audience or client session exchange."""
    return await _verify_openid_subject(access_token, paths, audience=None)


async def _verify_openid_subject(
    access_token: str,
    paths: RuntimePaths,
    *,
    audience: str | None,
    request_origin: str | None = None,
    client: aiohttp.ClientSession | None = None,
) -> str:
    url = runtime_matrix_homeserver(paths).rstrip("/") + "/_matrix/federation/v1/openid/userinfo"
    params = {"access_token": access_token}
    if audience is not None:
        params[_AUDIENCE_PARAM] = audience
    try:
        session = (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) if client is None else nullcontext(client)
        )
        async with session as http, http.get(url, params=params, allow_redirects=False) as response:
            if response.status >= 500 or response.status == 429:
                raise MatrixOpenIDError(503, "Matrix OpenID verifier is unavailable.")
            if response.status != 200:
                hint = _audience_hint(paths, audience, request_origin)
                raise MatrixOpenIDError(401, "Matrix OpenID verification failed." + hint)
            # StreamReader.read(n) may return a partial response; read to EOF with a hard cap.
            body = await collect_bounded_bytes(response.content.iter_chunked(4096), max_bytes=16384)
            payload = json.loads(body)
    except ByteLimitExceededError:
        raise MatrixOpenIDError(401, "Invalid Matrix OpenID response.") from None
    except (aiohttp.ClientError, TimeoutError):
        # Do not chain upstream exceptions: their URLs contain the OpenID token.
        raise MatrixOpenIDError(503, "Matrix OpenID verifier is unavailable.") from None
    except (ValueError, UnicodeError):
        raise MatrixOpenIDError(401, "Invalid Matrix OpenID response.") from None
    subject = payload.get("sub") if isinstance(payload, dict) else None
    if not isinstance(subject, str) or not is_eligible_local_matrix_user(subject, paths):
        raise MatrixOpenIDError(401, "Invalid Matrix OpenID subject.")
    return subject


def is_eligible_local_matrix_user(user_id: str, paths: RuntimePaths) -> bool:
    """Use the same concrete, local-domain Matrix subject policy for OpenID and authenticated Olm."""
    return (
        storable_matrix_id(user_id) == user_id
        and is_concrete_matrix_user_id(user_id)
        and user_id.partition(":")[2] == runtime_matrix_domain(paths)
    )


async def homeserver_openid_binding(paths: RuntimePaths, *, client: aiohttp.ClientSession | None = None) -> bool | None:
    """Return whether the configured homeserver binds OpenID tokens to the audience they were requested for.

    While it does, a token that `verify_matrix_openid` accepts was requested for this deployment's origin. A `/versions`
    answer that is not a small, direct JSON object gives None, as the check failed; one that does not list the feature
    as `true` gives False, and so does having no audience to send, as with `MINDROOM_PORT=tcp://<ip>:8765` from
    Kubernetes service links: without an audience, a binding homeserver still accepts unbound tokens, which clients
    other than current MindRoom Chat request, so a verification then proves nothing about this deployment.
    """
    if openid_audience(paths) is None:
        return False
    features = await homeserver_unstable_features(
        runtime_matrix_homeserver(paths),
        failure_message=_BINDING_CHECK_FAILED,
        client=client,
    )
    return None if features is None else features.get(_BINDING_FEATURE) is True


async def homeserver_binds_openid_audience(paths: RuntimePaths) -> bool:
    """Return whether the homeserver binds OpenID tokens, counting a failed check as no binding."""
    return await homeserver_openid_binding(paths) is True
