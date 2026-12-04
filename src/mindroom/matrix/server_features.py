"""The unstable features a homeserver lists in ``/_matrix/client/versions``."""

import json

import aiohttp

from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.logging_config import get_logger

__all__ = ["homeserver_unstable_features"]

logger = get_logger(__name__)


async def homeserver_unstable_features(homeserver_url: str, *, failure_message: str) -> dict[str, object] | None:
    """Return the homeserver's ``unstable_features``, empty when it lists none, or None when the check failed.

    Anything other than a small, direct JSON object is a failure, with ``failure_message`` logged as a warning that says
    why.
    """
    url = homeserver_url.rstrip("/") + "/_matrix/client/versions"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:  # noqa: SIM117 - own the client until response cleanup completes
            async with client.get(url, allow_redirects=False) as response:
                if response.status != 200:
                    logger.warning(failure_message, status=response.status)
                    return None
                body = await collect_bounded_bytes(response.content.iter_chunked(4096), max_bytes=16384)
        payload = json.loads(body)
    except (aiohttp.ClientError, TimeoutError, ByteLimitExceededError, ValueError, UnicodeError) as exc:
        logger.warning(failure_message, error=type(exc).__name__)
        return None
    if not isinstance(payload, dict):
        logger.warning(failure_message, error=f"JSON {type(payload).__name__}, not an object")
        return None
    features = payload.get("unstable_features")
    return features if isinstance(features, dict) else {}
