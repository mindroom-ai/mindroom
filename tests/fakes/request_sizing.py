"""Request sizing for fake providers: a route that sends messages by role, counted with the fake's ``token_counter``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.llm.request_identity import v2_digest, wire_context_key
from mindroom.token_counting.requests import plain_request_parts, route_request_tokens

if TYPE_CHECKING:
    from mindroom.llm.provider import ModelIdentity, ModelRequest, TokenCounter


class PlainRequestSizing:
    """Size and identify requests for a fake that defines ``identity`` and ``token_counter``."""

    identity: ModelIdentity
    token_counter: TokenCounter

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate ``request`` from message ``start`` on, as a route that sends messages by role renders it."""
        return route_request_tokens(self.token_counter, request, start, plain_request_parts)

    @property
    def cache_route_key(self) -> str:
        """Identify the fake's route and authored settings."""
        identity = self.identity
        return v2_digest([identity.id, identity.provider, identity.endpoint, getattr(self, "model_params", None) or {}])

    def context_key(self, request: ModelRequest) -> str:
        """Identify the request settings beyond its messages."""
        tools = [
            (tool.name, tool.description, dict(tool.parameters), tool.strict)
            for tool in request.tools
            if tool.name not in request.deferred_tools.names
        ]
        return wire_context_key(
            cache_route_key=self.cache_route_key,
            body={
                "tools": tools,
                "output_schema": request.output_schema.model_json_schema() if request.output_schema else None,
            },
            request=request,
            flags=(request.tool_choice, request.overrides.prompt_cache, request.overrides.omit_thinking_setting),
        )


__all__ = ["PlainRequestSizing"]
