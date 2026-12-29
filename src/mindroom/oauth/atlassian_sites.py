"""Discover and verify Atlassian site access using the OAuth gateway."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, cast

import httpx

from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.oauth.atlassian import (
    ATLASSIAN_PRODUCTS,
    atlassian_function_names,
    atlassian_product_scopes,
    normalize_cloud_id,
    normalize_site_url,
)
from mindroom.oauth.providers import OAuthAccessVerificationContext, OAuthAccessVerificationResult

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from mindroom.oauth.atlassian import AtlassianProduct

__all__ = [
    "MAX_JSON_RESPONSE_BYTES",
    "MAX_UNAUTHORIZED_BODY_BYTES",
    "AtlassianAccessRejectedError",
    "AtlassianError",
    "AtlassianSite",
    "AtlassianSitePin",
    "accessible_sites",
    "bearer_headers",
    "bounded_body",
    "decode_json_response",
    "make_atlassian_access_verifier",
    "new_http_client",
    "select_site",
    "send_json",
    "status_error",
    "transport_error",
    "unauthorized_error",
]

_ACCESSIBLE_RESOURCES_URL = "https://api.atlassian.com/oauth/token/accessible-resources"
_ACCESS_CHECK_DEADLINE_SECONDS = 8.0
_REQUEST_TIMEOUT_SECONDS = 20.0
# Generous bounds for one API call as a whole: memory for its body, and time including a trickling body.
MAX_JSON_RESPONSE_BYTES = 32 * 1024 * 1024
_REQUEST_DEADLINE_SECONDS = 60.0
_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
# Atlassian answers a token that lacks an endpoint's scope with 401 "Unauthorized; scope does not match".
_SCOPE_MISMATCH_PATTERN = re.compile(r"\bscope does not match\b", re.IGNORECASE)
# A gateway 401 body only needs to be long enough to tell a missing scope from a rejected token.
MAX_UNAUTHORIZED_BODY_BYTES = 64 * 1024
_MAX_ERROR_MESSAGES = 5
_MAX_ERROR_MESSAGE_CHARS = 300
_STATUS_ERROR_CODES = {
    400: "invalid_request",
    403: "permission_denied",
    404: "not_found",
    409: "conflict",
    413: "request_too_large",
    429: "rate_limited",
}


class AtlassianError(Exception):
    """A failure described only by a code, a fixed message, and non-sensitive details."""

    def __init__(self, *, code: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


class AtlassianAccessRejectedError(AtlassianError):
    """The gateway rejected the OAuth access token, so the requester must reconnect."""


@dataclass(frozen=True, slots=True)
class AtlassianSite:
    """One Atlassian Cloud site the OAuth grant can reach."""

    cloud_id: str
    url: str | None
    name: str | None
    scopes: frozenset[str]

    def summary(self) -> dict[str, str | None]:
        """Return the non-secret identity used in site-selection errors."""
        return {"cloud_id": self.cloud_id, "name": self.name, "url": self.url}


@dataclass(frozen=True, slots=True)
class AtlassianSitePin:
    """Configured site restriction; a site must match every value that is set."""

    site_url: str | None = None
    cloud_id: str | None = None

    @classmethod
    def from_settings(cls, site_url: object, cloud_id: object) -> AtlassianSitePin:
        """Normalize configured strings, treating blank fields as unset."""
        if (site_url is not None and not isinstance(site_url, str)) or (
            cloud_id is not None and not isinstance(cloud_id, str)
        ):
            msg = "Atlassian site settings must be strings"
            raise TypeError(msg)
        return cls(
            site_url=normalize_site_url(site_url) if site_url and site_url.strip() else None,
            cloud_id=normalize_cloud_id(cloud_id) if cloud_id and cloud_id.strip() else None,
        )


def new_http_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    """Build one short-lived client; redirects are never followed implicitly."""
    return httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_SECONDS, follow_redirects=False, transport=transport)


def bearer_headers(access_token: str) -> dict[str, str]:
    """Build headers for a request to the Atlassian gateway."""
    return {"Accept": "application/json", "Authorization": f"Bearer {access_token}"}


def transport_error(exc: httpx.HTTPError) -> AtlassianError:
    """Describe a transport failure without the request URL."""
    # httpx messages can include the request URL, so report only the failure type.
    return AtlassianError(code="request_failed", message=f"The Atlassian request failed ({type(exc).__name__}).")


def _scrubbed(text: str) -> str:
    """Drop control characters and URLs from one provider error message."""
    printable = "".join(char if char.isprintable() else " " for char in text)
    return _URL_PATTERN.sub("<url>", printable).strip()[:_MAX_ERROR_MESSAGE_CHARS]


def _error_messages(content: bytes | None) -> list[str]:
    """Return Jira or Confluence error messages from a failed response body, without the raw body."""
    try:
        payload = json.loads(content) if content else None
    except ValueError:
        return []
    if not isinstance(payload, dict):
        return []
    candidates: list[object] = []
    error_messages = payload.get("errorMessages")
    if isinstance(error_messages, list):
        candidates.extend(error_messages)
    errors = payload.get("errors")
    if isinstance(errors, dict):
        candidates.extend(f"{field}: {message}" for field, message in errors.items() if isinstance(message, str))
    elif isinstance(errors, list):
        candidates.extend(item.get("detail") or item.get("title") for item in errors if isinstance(item, dict))
    candidates.append(payload.get("message"))
    messages = [_scrubbed(item) for item in candidates if isinstance(item, str) and item.strip()]
    return [message for message in messages if message][:_MAX_ERROR_MESSAGES]


def unauthorized_error(content: bytes | None) -> AtlassianError:
    """Tell a scope the grant lacks, which reconnecting cannot add, from a token Atlassian rejected."""
    messages = _error_messages(content)
    if any(_SCOPE_MISMATCH_PATTERN.search(message) for message in messages):
        return AtlassianError(
            code="scope_mismatch",
            message="Atlassian refused this request because the connection lacks a scope this endpoint requires. "
            "Reconnecting does not add scopes, so an administrator must check the scopes the Atlassian app "
            "grants and the scopes this tool requests.",
            status_code=401,
            messages=messages,
        )
    return AtlassianAccessRejectedError(
        code="access_rejected",
        message="Atlassian rejected the connected account's authorization.",
        status_code=401,
    )


def status_error(status_code: int, content: bytes | None) -> AtlassianError:
    """Classify an unsuccessful gateway response."""
    if status_code == 401:
        return unauthorized_error(content)
    return AtlassianError(
        code=_STATUS_ERROR_CODES.get(status_code, "atlassian_error"),
        message="Atlassian rejected the request.",
        status_code=status_code,
        messages=_error_messages(content),
    )


async def bounded_body(response: httpx.Response, max_bytes: int) -> bytes | None:
    """Read a response body, or return None as soon as it is known to pass max_bytes."""
    declared = response.headers.get("content-length", "").strip()
    if declared.isdecimal() and int(declared) > max_bytes:
        return None
    try:
        return await collect_bounded_bytes(response.aiter_bytes(), max_bytes=max_bytes)
    except ByteLimitExceededError:
        return None


async def send_json(
    method: str,
    url: str,
    access_token: str,
    *,
    params: Mapping[str, str | int] | None = None,
    json_body: object = None,
    timeout_seconds: float | None = None,
) -> object:
    """Send one bearer request and decode its JSON, bounding both the body size and the whole exchange."""
    timeout_seconds = _REQUEST_DEADLINE_SECONDS if timeout_seconds is None else timeout_seconds
    try:
        async with (
            asyncio.timeout(timeout_seconds),
            new_http_client() as client,
            client.stream(
                method,
                url,
                headers=bearer_headers(access_token),
                params=dict(params) if params else None,
                json=json_body,
            ) as response,
        ):
            status_code = response.status_code
            content = await bounded_body(response, MAX_JSON_RESPONSE_BYTES)
    except TimeoutError:
        raise AtlassianError(
            code="request_timeout",
            message=f"The Atlassian request did not finish within {timeout_seconds:g} seconds.",
        ) from None
    except httpx.HTTPError as exc:
        raise transport_error(exc) from None
    if not httpx.codes.is_success(status_code):
        raise status_error(status_code, content)
    return decode_json_response(content)


def decode_json_response(content: bytes | None) -> object:
    """Decode a bounded JSON body, or report an oversized or non-JSON response."""
    if content is None:
        raise AtlassianError(
            code="response_too_large",
            message=f"Atlassian returned more than {MAX_JSON_RESPONSE_BYTES} bytes. "
            "Narrow the request, for example with fewer fields or a smaller limit.",
            max_bytes=MAX_JSON_RESPONSE_BYTES,
        )
    if not content:
        return None
    try:
        return json.loads(content)
    except ValueError:
        raise AtlassianError(
            code="invalid_response",
            message="Atlassian returned a response that is not JSON.",
        ) from None


def _site_from_resource(resource: object) -> AtlassianSite | None:
    """Parse one accessible resource, skipping entries whose cloud ID could alter a gateway path."""
    if not isinstance(resource, dict):
        return None
    resource = cast("dict[str, object]", resource)
    raw_cloud_id = resource.get("id")
    if not isinstance(raw_cloud_id, str):
        return None
    try:
        cloud_id = normalize_cloud_id(raw_cloud_id)
    except ValueError:
        return None
    raw_url = resource.get("url")
    try:
        url = normalize_site_url(raw_url) if isinstance(raw_url, str) else None
    except ValueError:
        url = None
    name = resource.get("name")
    scopes = resource.get("scopes")
    return AtlassianSite(
        cloud_id=cloud_id,
        url=url,
        name=name if isinstance(name, str) else None,
        scopes=frozenset(scope for scope in scopes if isinstance(scope, str))
        if isinstance(scopes, list)
        else frozenset(),
    )


async def accessible_sites(
    access_token: str,
    *,
    timeout_seconds: float = _REQUEST_DEADLINE_SECONDS,
) -> list[AtlassianSite]:
    """Return the Atlassian Cloud sites the access token was granted for."""
    resources = await send_json("GET", _ACCESSIBLE_RESOURCES_URL, access_token, timeout_seconds=timeout_seconds)
    if not isinstance(resources, list):
        raise AtlassianError(code="invalid_response", message="Atlassian did not return a list of sites.")
    sites_by_cloud_id: dict[str, AtlassianSite] = {}
    for resource in resources:
        site = _site_from_resource(resource)
        if site is None:
            continue
        # One site can be listed once per product; merge its entries so it counts once.
        known = sites_by_cloud_id.get(site.cloud_id)
        sites_by_cloud_id[site.cloud_id] = site if known is None else replace(known, scopes=known.scopes | site.scopes)
    return list(sites_by_cloud_id.values())


def select_site(
    sites: list[AtlassianSite],
    *,
    product: AtlassianProduct,
    pin: AtlassianSitePin,
) -> AtlassianSite:
    """Pick the pinned site for one product, never falling back to a different site."""
    product_scopes = atlassian_product_scopes(product)
    candidates = [site for site in sites if site.scopes.intersection(product_scopes)]
    matches = [
        site
        for site in candidates
        if (pin.cloud_id is None or site.cloud_id == pin.cloud_id)
        and (pin.site_url is None or site.url == pin.site_url)
    ]
    if len(matches) == 1:
        return matches[0]
    available = [site.summary() for site in candidates]
    if pin.cloud_id is None and pin.site_url is None:
        if candidates:
            raise AtlassianError(
                code="site_selection_required",
                message=f"The connected account can reach several {product} sites; "
                "configure site_url or cloud_id for this tool.",
                product=product,
                available_sites=available,
            )
        raise AtlassianError(
            code="site_not_found",
            message=f"The connected account cannot reach any {product} site. "
            "Reconnect with an account that has access.",
            product=product,
        )
    message = f"The configured {product} site is not available to the connected account. "
    if pin.site_url is not None:
        # Accessible resources name each site by its atlassian.net URL, even when it is served under a custom domain.
        message += (
            "The configured site_url must be the site's https://<name>.atlassian.net URL as Atlassian reports it, "
            "not a custom domain. "
        )
        if pin.cloud_id is not None:
            message += "With cloud_id also set, both must name the same site. "
    raise AtlassianError(
        code="site_not_found",
        message=f"{message}Reconnect with an account that can access the site, or correct the site setting.",
        product=product,
        configured_site_url=pin.site_url,
        configured_cloud_id=pin.cloud_id,
        available_sites=available,
    )


async def _verify_atlassian_site_access(
    context: OAuthAccessVerificationContext,
    *,
    products: Sequence[AtlassianProduct],
    pin: AtlassianSitePin | None,
    function_prefix: str,
) -> OAuthAccessVerificationResult:
    """Check site access; only toolkit flows require the selected destination and offered products."""
    settings = {} if context.egress_flow else context.tool_settings or {}
    offered = settings.get("offered_functions")
    products = tuple(
        product
        for product in products
        if not isinstance(offered, frozenset)
        or not offered.isdisjoint(atlassian_function_names((product,), prefix=function_prefix))
    )
    try:
        pin = (
            AtlassianSitePin()
            if context.egress_flow
            else pin or AtlassianSitePin.from_settings(settings.get("site_url"), settings.get("cloud_id"))
        )
    except (TypeError, ValueError):
        return OAuthAccessVerificationResult("destination_mismatch", "The Atlassian site settings are invalid.")
    try:
        sites = await accessible_sites(context.access_token, timeout_seconds=_ACCESS_CHECK_DEADLINE_SECONDS)
    except AtlassianAccessRejectedError:
        return OAuthAccessVerificationResult(
            "reauth_required",
            "Atlassian rejected this account's authorization. Reconnect to restore access.",
        )
    except AtlassianError as exc:
        return _site_lookup_issue(exc)
    unpinned = pin.site_url is None and pin.cloud_id is None
    saw_ok = False
    saw_ambiguous = False
    for product in products:
        try:
            select_site(sites, product=product, pin=pin)
        except AtlassianError as exc:
            saw_ambiguous = saw_ambiguous or exc.code == "site_selection_required"
        else:
            saw_ok = True
    if saw_ambiguous and not (context.is_callback or context.egress_flow):
        return OAuthAccessVerificationResult(
            "destination_mismatch",
            "This account can access several Atlassian sites. Configure a site URL or cloud ID.",
        )
    if saw_ok or saw_ambiguous:
        return OAuthAccessVerificationResult("ok")
    return OAuthAccessVerificationResult(
        "destination_mismatch",
        "This account cannot access any Atlassian site for the enabled products."
        if unpinned
        else "This account cannot access an enabled product at the configured Atlassian destination.",
    )


def _site_lookup_issue(error: AtlassianError) -> OAuthAccessVerificationResult:
    if error.code in ("permission_denied", "scope_mismatch"):
        return OAuthAccessVerificationResult(
            "destination_mismatch",
            "The Atlassian grant is missing permissions for the configured destination.",
        )
    return OAuthAccessVerificationResult(
        "temporarily_unavailable",
        "MindRoom could not check Atlassian access. Try again shortly.",
    )


def make_atlassian_access_verifier(
    *,
    products: Sequence[AtlassianProduct] = ATLASSIAN_PRODUCTS,
    pin: AtlassianSitePin | None = None,
    function_prefix: str = "",
) -> Callable[[OAuthAccessVerificationContext], Awaitable[OAuthAccessVerificationResult]]:
    """Bind Atlassian access checks to a configured plugin destination or the built-in tool's settings."""
    return partial(_verify_atlassian_site_access, products=tuple(products), pin=pin, function_prefix=function_prefix)
