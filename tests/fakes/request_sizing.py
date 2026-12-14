"""Request sizing for fake providers: a route that sends messages by role, counted with the fake's ``token_counter``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.llm.request_identity import plain_context_key, v2_digest
from mindroom.token_counting.requests import plain_request_parts, route_request_tokens

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.llm.provider import ModelIdentity, ModelRequest, TokenCounter


class PlainRequestSizing:
    """Size and identify requests for a fake that defines ``identity`` and ``token_counter``."""

    identity: ModelIdentity
    token_counter: TokenCounter
    if TYPE_CHECKING:

        @property
        def model_params(self) -> Mapping[str, Any]:
            """Return the fake provider settings that identify its route."""
            ...

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate ``request`` from message ``start`` on, as a route that sends messages by role renders it."""
        return route_request_tokens(self.token_counter, request, start, plain_request_parts)

    @property
    def cache_route_key(self) -> str:
        """Identify the fake's route and authored settings."""
        identity = self.identity
        return v2_digest([identity.id, identity.provider, identity.endpoint, dict(self.model_params)])

    def context_key(self, request: ModelRequest) -> str:
        """Identify the request settings beyond its messages."""
        flags = (request.tool_choice, request.overrides.prompt_cache, request.overrides.omit_thinking_setting)
        return plain_context_key(self.cache_route_key, request, flags=flags)


__all__ = ["PlainRequestSizing"]
