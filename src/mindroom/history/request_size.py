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
from typing import TYPE_CHECKING

from mindroom.history.native import with_native_history
from mindroom.history.request_messages import request_layout
from mindroom.llm.prompt_cache import (
    PromptCacheState,
    PromptCacheStatus,
    assess_request_prompt_cache,
    carried_answered_audio,
)
from mindroom.llm.request_identity import request_prefixes
from mindroom.model_usage import message_context_tokens
from mindroom.native_compaction import native_replay

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.history.request_messages import TurnMessages
    from mindroom.history.types import NativeHistory, ScopeSummary
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest

__all__ = ["RequestFrame", "RequestSize", "RequestSizer", "request_sizer"]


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
    directly matching usage report sets ``anchor_index`` and its timestamp (when known) as ``answered_at``.
    """

    tokens: int
    reported: bool
    anchor_index: int | None = field(default=None, compare=False)
    answered_at: float | None = field(default=None, compare=False)
    cache: PromptCacheState = field(
        default=PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason="no_history"),
        compare=False,
    )


@dataclass(frozen=True, slots=True)
class RequestSizer:
    """Size the requests sent to ``model``; ``configured_provider`` is its config's provider, which reads its usage."""

    model: ModelProvider
    configured_provider: str | None

    def size(self, request: ModelRequest, *, now: float | None = None) -> RequestSize:
        """Size ``request`` and assess its cache against the same replayed prefixes."""
        current_time = time.time() if now is None else now
        prefixes = request_prefixes(self.model, request)
        route = request.native_compaction.route if request.native_compaction is not None else None
        scope = self.model.capabilities.replay_reset_scope
        replay = native_replay(request.messages, route, reset_scope=scope, stripped=request.strip_encrypted_replay)
        anchor = self._anchor(request, prefixes, replay.boundary)
        cache = assess_request_prompt_cache(
            self.model,
            request,
            now=current_time,
            prefixes=prefixes,
            boundary=replay.boundary,
        )
        if anchor is None:
            return RequestSize(self.model.request_tokens(request), reported=False, cache=cache)
        index, reported = anchor
        created_at = request.messages[index].created_at
        return RequestSize(
            reported + self.model.request_tokens(request, start=index),
            reported=True,
            anchor_index=index,
            answered_at=float(created_at) if created_at is not None else None,
            cache=cache,
        )

    def size_after_pruning(self, original: ModelRequest, before: RequestSize, pruned: ModelRequest) -> RequestSize:
        """Size a pruned request without crediting a lost or older usage anchor as savings."""
        after = self.size(pruned)
        if before.reported and (not after.reported or after.anchor_index != before.anchor_index):
            estimated_saved = max(0, self.model.request_tokens(original) - self.model.request_tokens(pruned))
            effective = max(after.tokens, before.tokens - estimated_saved)
            if effective > after.tokens:
                return replace(after, tokens=effective, reported=True, anchor_index=None, answered_at=None)
        return after

    def _anchor(self, request: ModelRequest, prefixes: Sequence[str | None], boundary: int) -> tuple[int, int] | None:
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
            context = message_context_tokens(
                message,
                provider=identity.provider,
                configured_provider=self.configured_provider,
                model_id=identity.id,
            )
            if context is not None:
                return index, context.tokens
        return None


def request_sizer(model: ModelProvider, config: Config, model_name: str) -> RequestSizer:
    """Return the sizer of requests to ``model``, configured as ``model_name``."""
    configured = config.models.get(model_name)
    return RequestSizer(model=model, configured_provider=configured.provider if configured is not None else None)
