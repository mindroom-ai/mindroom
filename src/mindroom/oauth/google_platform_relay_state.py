"""Sign browser state for the hosted Google OAuth callback."""

import time

from jwt import encode as jwt_encode

__all__ = ["sign_google_relay_state"]


def sign_google_relay_state(iid: str, key: str, provider_id: str, state: str) -> str:
    """Bind MindRoom's opaque OAuth state to the tenant and provider for the platform callback."""
    now = int(time.time())
    return jwt_encode(
        {
            "typ": "platform_google_oauth_state",
            "aud": "platform_google_oauth_callback",
            "iid": iid,
            "pid": provider_id,
            "iat": now,
            "exp": now + 900,
            "st": state,
        },
        key,
        algorithm="HS256",
        headers={"kid": iid},
    )
