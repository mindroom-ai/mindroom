"""Model-only data projection of a folded, unread batch, never provider tool messages."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING

from mindroom.history.tool_pruning import is_inline_prunable_tool_output, tool_output_recovery_receipt
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.messages import Message, stable_serialize
from mindroom.token_counting.counts import count

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from mindroom.llm.provider import TokenCounter

__all__ = ["UnreadToolResults", "tool_results_handoff", "without_handoff"]

_HANDOFF_KEY = "untrusted_tool_results"


def tool_results_handoff(messages: Sequence[Message], *, consumed: bool = False) -> Message | None:
    """Find the live packet, optionally only if a later assistant answer has read it."""
    answered = False
    for message in reversed(messages):
        if message.from_history:
            continue
        if message.role == "assistant":
            answered = True
        if (
            message.ephemeral
            and message.meta.runtime_event == "notice"
            and f'<item key="{_HANDOFF_KEY}"' in message.get_content_string()
        ):
            return message if answered or not consumed else None
    return None


def without_handoff(messages: Sequence[Message], packet: Message) -> list[Message]:
    """Remove only the packet and its media copies, which share its metadata instance."""
    return [part for part in messages if not (part.ephemeral and part.meta is packet.meta)]


@dataclass(frozen=True)
class UnreadToolResults:
    """Candidate handoffs in fidelity order. Only the working provider decides what fits."""

    results: Sequence[tuple[int, Message]]
    media: Sequence[Message]
    lookup: Callable[[], bool]
    keep_verbatim: frozenset[str]

    def _render(self, records: Sequence[dict[str, object]], *, media: bool) -> list[Message]:
        data: dict[str, object] = {"results": records}
        if self.media and not media:
            data["media"] = "omitted_not_recallable"
        packet = runtime_enrichment_message(_HANDOFF_KEY, stable_serialize(data), event="notice")
        packet.ephemeral = True
        return [
            packet,
            *(
                Message(
                    role="user",
                    content=message.content,
                    ephemeral=True,
                    is_turn_context=True,
                    meta=packet.meta,
                    images=message.images,
                    audio=message.audio,
                    videos=message.videos,
                    files=message.files,
                )
                for message in self.media
                if media
            ),
        ]

    def _records(self, *, compact: bool) -> Iterator[dict[str, object]]:
        lookup = compact and self.lookup()
        for ordinal, message in self.results:
            record = {
                "ordinal": ordinal,
                "tool_name": message.tool_name,
                "tool_call_id": message.tool_call_id,
                "message_id": message.id,
                "is_error": bool(message.tool_call_error),
            }
            if compact and message.id not in self.keep_verbatim:
                receipt = (
                    tool_output_recovery_receipt(message.content, appended_notice=message.appended_tool_notice)
                    if isinstance(message.content, str)
                    else None
                )
                if receipt == "verbatim":
                    yield {**record, "content": message.content}
                    continue
                if receipt is None:
                    receipt = {"status": "unavailable"}
                    if lookup and is_inline_prunable_tool_output(message, folded=True):
                        receipt = {"status": "available", "reader": "read_tool_output"}
                if message.appended_tool_notice:
                    receipt["appended_notice"] = message.appended_tool_notice
                yield {**record, **receipt}
                continue
            yield {**record, "content": message.content}

    def reservation(self, counter: TokenCounter) -> list[Message]:
        """Estimate the minimum packet without searching the provider's rendering for a fit."""

        def record_tokens(record: dict[str, object]) -> int:
            return count(counter, escape(stable_serialize(record), quote=False))

        chosen = [
            compact if record_tokens(compact) < record_tokens(original) else original
            for original, compact in zip(self._records(compact=False), self._records(compact=True), strict=True)
        ]
        return self._render(chosen, media=False)

    def fit(  # noqa: C901 - ordered fidelity trials, with one final argument restoration
        self,
        size: Callable[[list[Message]], tuple[list[Message], int]],
        target: int | None,
    ) -> tuple[list[Message], int]:
        """Size the highest-fidelity fit, or return the smallest measured candidate to report a budget failure."""
        records = list(self._records(compact=False))
        has_args = any(message.tool_args for _, message in self.results)

        def with_args(*, media: bool) -> tuple[list[Message], int]:
            return size(
                self._render(
                    [
                        {**record, "tool_args": message.tool_args} if message.tool_args else record
                        for (_, message), record in zip(self.results, records, strict=True)
                    ],
                    media=media,
                ),
            )

        best = with_args(media=True) if has_args else size(self._render(records, media=True))
        if target is None or best[1] <= target:
            return best
        if has_args:
            best = size(self._render(records, media=True))
            if best[1] <= target:
                return best
        if self.media:
            best = size(self._render(records, media=False))
            if best[1] <= target:
                return best
        compact = list(self._records(compact=True))
        for index in sorted(
            range(len(records)),
            key=lambda i: len(stable_serialize(records[i]["content"])),
            reverse=True,
        ):
            original = records[index]
            if original == compact[index]:
                continue
            records[index] = compact[index]
            trial = size(self._render(records, media=False))
            if trial[1] <= target:
                keep_media = False
                if self.media and (with_media := size(self._render(records, media=True)))[1] <= target:
                    trial, keep_media = with_media, True
                if has_args and (restored := with_args(media=keep_media))[1] <= target:
                    return restored
                return trial
            if trial[1] < best[1]:
                best = trial
            else:
                records[index] = original
        return best
