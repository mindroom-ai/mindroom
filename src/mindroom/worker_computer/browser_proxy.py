"""Compatibility re-exports for ``mindroom.browser.destination_proxy``."""

from mindroom.browser.destination_proxy import (
    PROXIED_WEBRTC_ONLY_ARG,
    RELAY_ONLY_PROXY_BYPASS,
    BrowserDestinationProxy,
    BrowserEgress,
    UpstreamTunnelRefusedError,
    _UpstreamProxy,
    browser_egress,
    is_loopback,
    open_upstream_tunnel,
    proxy_env_setting,
)

__all__ = [
    "PROXIED_WEBRTC_ONLY_ARG",
    "RELAY_ONLY_PROXY_BYPASS",
    "BrowserDestinationProxy",
    "BrowserEgress",
    "UpstreamTunnelRefusedError",
    "_UpstreamProxy",
    "browser_egress",
    "is_loopback",
    "open_upstream_tunnel",
    "proxy_env_setting",
]
