"""Size one model request: from the latest answer whose request it extends, else by the route's estimate.

Every request a reply sends is sized here: the first one before the reply, each one of a tool loop, a resume's, and
a team member's. An answer records the identity of the request it answered (``llm.request_identity``), so a request
whose content before an answer is that answer's request extends it; the provider's reported size of that request,
plus what the route renders for the answer and everything after it, is the request's size. Without such an answer
the route estimates the whole request (``ModelProvider.request_tokens``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.history.native import with_native_history
from mindroom.history.request_messages import request_layout
from mindroom.history.warm_frames import warm_activity_window
from mindroom.llm.prompt_cache import (
    PromptCacheState,
    PromptCacheStatus,
    assess_request_prompt_cache,
    carried_answered_audio,
)
from mindroom.llm.request_identity import is_v2_stamp, request_prefixes
from mindroom.model_usage import message_context_tokens
from mindroom.native_compaction import native_replay

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.history.request_messages import TurnMessages
    from mindroom.history.types import NativeHistory, ScopeSummary
    from mindroom.history.warm_frames import WarmFrameKey
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.model_usage import ContextTokens

__all__ = ["RequestFrame", "RequestSize", "RequestSizer", "replay_boundary", "request_sizer"]


@dataclass(frozen=True, slots=True)
class RequestFrame:
    """What a reply's requests hold around the scope's history: their settings and tools, system messages, and turn."""

    template: ModelRequest
    system_messages: Sequence[Message]
    turn: TurnMessages

    def request(
        self,
        *,
        summary: ScopeSummary | None = None,
        history: Sequence[Message] = (),
        native: NativeHistory | None = None,
    ) -> ModelRequest:
        """Return the request that replays ``history`` after ``summary``, with ``native``'s provider-history settings.

        Without either, it is the request without its history, which sizes what every request holds besides it.
        """
        messages = (*self.system_messages, *request_layout(summary=summary, history=history, turn=self.turn))
        return replace(with_native_history(self.template, native), messages=messages)


@dataclass(frozen=True, slots=True)
class RequestSize:
    """Size and cache assessment for one request.

    ``reported`` means the count uses provider usage, even if adjusted by estimated pruning savings. Only a
    directly matching usage report sets ``anchor_index``.
    """

    tokens: int
    reported: bool
    anchor_index: int | None = field(default=None, compare=False)
    cache: PromptCacheState = field(
        default=PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason="no_history"),
        compare=False,
    )
    anchor_context: ContextTokens | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class RequestSizer:
    """Size the requests sent to ``model``; ``configured_provider`` is its config's provider, which reads its usage."""

    model: ModelProvider
    configured_provider: str | None
    frame_key: WarmFrameKey | None = None

    def size(self, request: ModelRequest, *, now: float | None = None) -> RequestSize:
        """Size ``request`` and assess its cache against the same replayed prefixes."""
        sized = self._size(request, now=now, estimate=True)
        assert sized is not None
        return sized

    def size_from_anchor(self, request: ModelRequest, *, now: float | None = None) -> RequestSize | None:
        """Size only from provider usage plus a delta, without estimating the whole request on a miss."""
        return self._size(request, now=now, estimate=False)

    def _size(self, request: ModelRequest, *, now: float | None, estimate: bool) -> RequestSize | None:
        prefixes = request_prefixes(self.model, request)
        boundary = replay_boundary(self.model, request)
        anchor = self._anchor(request, prefixes, boundary)
        if anchor is None and not estimate:
            return None
        cache = assess_request_prompt_cache(
            self.model,
            request,
            now=time.time() if now is None else now,
            prefixes=prefixes,
            boundary=boundary,
            activity=partial(
                warm_activity_window,
                self.frame_key,
                credential_version=self.model.capabilities.prompt_cache_credential_version,
            ),
        )
        if anchor is None:
            index, context = None, None
            tokens = self.model.request_tokens(request)
        else:
            index, context = anchor
            tokens = context.tokens + self.model.request_tokens(request, start=index)
        return RequestSize(tokens, reported=anchor is not None, anchor_index=index, anchor_context=context, cache=cache)

    def size_after_pruning(self, original: ModelRequest, before: RequestSize, pruned: ModelRequest) -> RequestSize:
        """Size a pruned request without crediting a lost or older usage anchor as savings."""
        after = self.size(pruned)
        if before.reported and (not after.reported or after.anchor_index != before.anchor_index):
            estimated_saved = max(0, self.model.request_tokens(original) - self.model.request_tokens(pruned))
            effective = max(after.tokens, before.tokens - estimated_saved)
            if effective > after.tokens:
                return replace(after, tokens=effective, reported=True, anchor_index=None, anchor_context=None)
        return after

    def _anchor(
        self,
        request: ModelRequest,
        prefixes: Sequence[str | None],
        boundary: int,
    ) -> tuple[int, ContextTokens] | None:
        """Return the index and reported size of the latest answer whose request ``request`` extends.

        The replay's boundary bounds the search (``native_replay``): the latest native checkpoint for the request's
        route replaced the transcript before it, which every earlier answer's size, and the checkpoint's own, still
        describe; an answer before a later encrypted-replay reset sized a request that still sent the checkpoint; and
        an answer whose request sent inline audio that later requests omit does not anchor them.
        """
        identity = self.model.identity
        sends_audio = "audio" not in self.model.capabilities.omitted_media
        for index in range(len(request.messages) - 1, boundary, -1):
            message = request.messages[index]
            recorded = message.meta.request_identity
            if (
                message.role != "assistant"
                or recorded is None
                or recorded != prefixes[index]
                or (sends_audio and carried_answered_audio(request.messages, index))
            ):
                continue
            routing = message.meta.cache_routing
            if is_v2_stamp(routing) and routing != self.model.cache_route_key:
                continue
            context = message_context_tokens(
                message,
                provider=identity.provider,
                configured_provider=self.configured_provider,
                model_id=identity.id,
            )
            if context is not None:
                return index, context
        return None


def replay_boundary(model: ModelProvider, request: ModelRequest) -> int:
    """Exclude the checkpoint (or encrypted reset) and every answer it supersedes."""
    route = request.native_compaction.route if request.native_compaction is not None else None
    return native_replay(
        request.messages,
        route,
        reset_scope=model.capabilities.replay_reset_scope,
        stripped=request.strip_encrypted_replay,
    ).boundary


def request_sizer(
    model: ModelProvider,
    config: Config,
    model_name: str,
    *,
    frame_key: WarmFrameKey | None = None,
) -> RequestSizer:
    """Return the sizer of requests to ``model``, configured as ``model_name``."""
    configured = config.models.get(model_name)
    return RequestSizer(
        model=model,
        configured_provider=configured.provider if configured is not None else None,
        frame_key=frame_key,
    )
