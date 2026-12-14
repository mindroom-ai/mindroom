"""Tenant-side protocol for the SaaS Google OAuth relay."""

from __future__ import annotations

import base64
import hmac
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Any

import httpx

from mindroom.logging_config import get_logger
from mindroom.oauth.providers import (
    OAuthClientConfig,
    OAuthClientConfigResolution,
    OAuthProviderError,
    OAuthRuntimeEndpoints,
    is_oauth_loopback_hostname,
)
from mindroom.tool_system.worker_routing import runtime_tenant_id

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = ["GOOGLE_SHARED_OAUTH_CLIENT_SERVICE", "PLATFORM_RELAY_MARKER", "PlatformGoogleOAuthRelay"]

logger = get_logger(__name__)

GOOGLE_SHARED_OAUTH_CLIENT_SERVICE = "google_oauth_client"
PLATFORM_RELAY_MARKER = "_oauth_platform_relay"
_RELAY_URL_ENV = "MINDROOM_PLATFORM_GOOGLE_OAUTH_URL"
_METADATA_BACKOFF_SECONDS = 60
_metadata_retry_after: dict[tuple[str, str], float] = {}


def _client_metadata(payload: object) -> dict[str, Any] | None:
    """Select only the fields the tenant may cache, regardless of what the relay sent."""
    if not isinstance(payload, Mapping):
        return None
    client_id, providers = payload.get("client_id"), payload.get("allowed_providers")
    if not isinstance(client_id, str) or not client_id.strip():
        return None
    if not isinstance(providers, list) or not all(isinstance(pid, str) for pid in providers):
        return None
    return {"client_id": client_id.strip(), "allowed_providers": providers}


@dataclass(frozen=True, slots=True)
class PlatformGoogleOAuthRelay:
    """Trusted runtime settings; the derived key is kept only in memory."""

    url: str
    iid: str
    key: str | None = field(repr=False)

    @staticmethod
    def configured(runtime_paths: RuntimePaths) -> bool:
        """Return whether this runtime opts into the relay, even if its configuration is incomplete."""
        return runtime_paths.env_value(_RELAY_URL_ENV) is not None

    @classmethod
    def from_runtime(cls, runtime_paths: RuntimePaths) -> PlatformGoogleOAuthRelay | None:
        """Load valid relay settings without consulting cached endpoints or secrets."""
        base = (runtime_paths.env_value(_RELAY_URL_ENV) or "").strip().rstrip("/")
        try:
            url = httpx.URL(base)
        except httpx.InvalidURL:
            return None
        if (
            not url.host
            or url.userinfo
            or "?" in base
            or "#" in base
            or "\\" in base
            or not (url.scheme == "https" or (url.scheme == "http" and is_oauth_loopback_hostname(url.host)))
        ):
            return None
        iid = runtime_tenant_id(runtime_paths) or ""
        secret = runtime_paths.env_value("MINDROOM_PLATFORM_SSO_SECRET")
        if not secret or not re.fullmatch(r"[1-9][0-9]*", iid):
            return cls(base, iid, None)
        digest = hmac.digest(secret.encode(), b"mindroom.platform_google_oauth_relay.v1", "sha256")
        return cls(base, iid, base64.urlsafe_b64encode(digest).decode("ascii").rstrip("="))

    @classmethod
    def for_bootstrap(cls, runtime_paths: RuntimePaths) -> PlatformGoogleOAuthRelay | None:
        """A configured but invalid relay is an error, not a request to use direct Google endpoints."""
        if not cls.configured(runtime_paths):
            return None
        relay = cls.from_runtime(runtime_paths)
        if relay is None:
            msg = "Google OAuth relay configuration has an invalid URL."
            raise OAuthProviderError(msg)
        return relay

    @property
    def _client_secret(self) -> str | None:
        return f"mr1.{self.iid}.{self.key}" if self.key is not None else None

    @property
    def _token_url(self) -> str:
        return f"{self.url}/token"

    def _cache_binding(self) -> dict[str, object]:
        return {
            PLATFORM_RELAY_MARKER: True,
            "_oauth_platform_relay_url": self.url,
            "_oauth_platform_relay_iid": self.iid,
        }

    def _cached_metadata(self, credentials: Mapping[str, object]) -> dict[str, Any] | None:
        if all(credentials.get(key) == value for key, value in self._cache_binding().items()):
            return _client_metadata(credentials)
        return None

    def matches_cache(self, credentials: Mapping[str, object]) -> bool:
        """Check that the cache contains usable metadata for this relay and tenant, irrespective of its age."""
        return self.key is not None and self._cached_metadata(credentials) is not None

    def client_resolution(
        self,
        service: str,
        provider_id: str,
        credentials: Mapping[str, object],
    ) -> OAuthClientConfigResolution | None:
        """Resolve an allowlisted provider using the configured endpoints and a tenant credential."""
        secret = self._client_secret
        metadata = self._cached_metadata(credentials)
        if secret is None or metadata is None or provider_id not in metadata["allowed_providers"]:
            return None
        return OAuthClientConfigResolution(
            config=OAuthClientConfig(metadata["client_id"], secret, f"{self.url}/callback"),
            service=service,
            custom=False,
            platform_relayed=True,
            bound_token_url=self._token_url,
        )

    def endpoints(self, provider_id: str, authorization_url: str) -> OAuthRuntimeEndpoints:
        """Wrap browser state and pin token requests to the relay, not to Google directly."""
        prepare_state = None
        if self.key is not None:
            # The slim plugin API imports the Google provider definitions, not the hosted JWT stack.
            from mindroom.oauth.google_platform_relay_state import sign_google_relay_state  # noqa: PLC0415

            prepare_state = partial(sign_google_relay_state, self.iid, self.key, provider_id)
        return OAuthRuntimeEndpoints(
            authorization_url=authorization_url,
            token_url=self._token_url,
            token_endpoint_auth_method="client_secret_post",  # noqa: S106
            prepare_authorization_state=prepare_state,
            extra_auth_params_overrides={"include_granted_scopes": None},
        )

    async def fetch_client_metadata(self) -> dict[str, Any] | None:
        """Fetch cache-safe metadata, or leave the cache alone if bootstrap is temporarily unavailable."""
        secret = self._client_secret
        if secret is None:
            logger.warning("google_oauth_relay_credentials_unavailable")
            return None
        cache_key = (self.url, self.iid)
        if monotonic() < _metadata_retry_after.get(cache_key, 0):
            return None
        try:
            async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
                response = await client.get(
                    f"{self.url}/client",
                    headers={"Authorization": f"Bearer {secret}"},
                )
            response.raise_for_status()
            metadata = _client_metadata(response.json())
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, httpx.RequestError) or (
                isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {429, 503}
            ):
                _metadata_retry_after[cache_key] = monotonic() + _METADATA_BACKOFF_SECONDS
                logger.warning("google_oauth_relay_metadata_unavailable", error_type=type(exc).__name__)
                return None
            msg = "Could not fetch the Google OAuth client configuration from the platform relay."
            raise OAuthProviderError(msg) from exc
        if metadata is None:
            msg = "The platform relay returned invalid Google OAuth client metadata."
            raise OAuthProviderError(msg)
        _metadata_retry_after.pop(cache_key, None)
        return {**metadata, **self._cache_binding()}
