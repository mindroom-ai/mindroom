"""The unstable features a homeserver lists in ``/_matrix/client/versions``."""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from time import monotonic
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import aiohttp

from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    import ssl as ssl_module
    from collections.abc import Mapping

__all__ = [
    "STRICT_FILTERED_STATE_FEATURE",
    "clear_strict_filtered_state_cache",
    "homeserver_supports_strict_filtered_state",
    "homeserver_unstable_features",
]

logger = get_logger(__name__)

STRICT_FILTERED_STATE_FEATURE = "io.mindroom.strict_filtered_state.v1"
_DEFINITIVE_TTL_SECONDS = 600.0
_TRANSIENT_FAILURE_TTL_SECONDS = 30.0
_MAX_CACHE_ENTRIES = 64
_strict_state_cache: OrderedDict[str, tuple[float, bool]] = OrderedDict()
_strict_state_probes: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Task[bool]]] = WeakKeyDictionary()


async def homeserver_unstable_features(
    homeserver_url: str,
    *,
    failure_message: str,
    ssl: ssl_module.SSLContext | bool | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, object] | None:
    """Return the homeserver's ``unstable_features``, empty when it lists none, or None when the check failed.

    Anything other than a small, direct JSON object is a failure, with ``failure_message`` logged as a warning that says
    why.
    """
    url = homeserver_url.rstrip("/") + "/_matrix/client/versions"
    request_ssl = True if ssl is None else ssl
    request_headers = (
        None if headers is None else {name: headers[name] for name in headers if name.lower() != "authorization"}
    )
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:  # noqa: SIM117 - own the client until response cleanup completes
            async with client.get(url, allow_redirects=False, ssl=request_ssl, headers=request_headers) as response:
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


async def homeserver_supports_strict_filtered_state(
    homeserver_url: str,
    *,
    ssl: ssl_module.SSLContext | bool | None = None,
    headers: Mapping[str, str] | None = None,
) -> bool:
    """Cache capability only; concurrent probes on the same loop share one request."""
    url = homeserver_url.rstrip("/")
    if (cached := _strict_state_cache.get(url)) is not None and monotonic() < cached[0]:
        _strict_state_cache.move_to_end(url)
        return cached[1]

    probes = _strict_state_probes.setdefault(asyncio.get_running_loop(), {})
    if (probe := probes.get(url)) is None:

        async def discover() -> bool:
            features = await homeserver_unstable_features(
                url,
                failure_message="Strict filtered room state discovery failed",
                ssl=ssl,
                headers=headers,
            )
            supported = features is not None and features.get(STRICT_FILTERED_STATE_FEATURE) is True
            ttl = _TRANSIENT_FAILURE_TTL_SECONDS if features is None else _DEFINITIVE_TTL_SECONDS
            _strict_state_cache[url] = (monotonic() + ttl, supported)
            _strict_state_cache.move_to_end(url)
            if len(_strict_state_cache) > _MAX_CACHE_ENTRIES:
                _strict_state_cache.popitem(last=False)
            return supported

        probe = probes[url] = asyncio.create_task(discover())
        probe.add_done_callback(lambda _: probes.pop(url, None))
    return await asyncio.shield(probe)


def clear_strict_filtered_state_cache() -> None:
    """Forget capability answers and cancel any unfinished discovery probes."""
    _strict_state_cache.clear()
    for probes in _strict_state_probes.values():
        for probe in probes.values():
            if not probe.done():
                probe.cancel()
    _strict_state_probes.clear()
