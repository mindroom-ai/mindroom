"""Bind recall of current, pruned and compacted inline tool output to one running turn."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import TYPE_CHECKING, Literal

from mindroom.history.tool_pruning import (
    SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS,
    is_inline_prunable_tool_output,
    is_live_inline_tool_output,
)
from mindroom.session_storage.types import ConversationSession

if TYPE_CHECKING:
    import re
    from collections.abc import Callable, Iterable, Iterator

    from mindroom.history.types import HistoryScope, ResolvedReplayPlan
    from mindroom.llm.messages import Message
    from mindroom.run_storage import RunStorage
    from mindroom.session_storage.store import ConversationStore


type ToolOutputMatch = tuple[Message, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class PrunedToolOutputLookupResult:
    """The outcome of a lookup, with the original result text and metadata on success."""

    status: Literal["ok", "not_found", "ambiguous"]
    content: str = ""
    tool_name: str | None = None
    tool_call_error: bool = False


@dataclass(slots=True)
class ToolOutputReader:
    """Read one scope's disk history and this attempt's delivered results and folds."""

    stored: tuple[ConversationStore, str, HistoryScope] | None
    include_folded: bool
    _run_local: list[Message] = field(default_factory=list, repr=False, compare=False)
    _live: tuple[Message, ...] = field(default=(), init=False, repr=False, compare=False)
    _direct_output_ids: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    def remember_direct_output(self, message: Message) -> None:
        """Record provenance without keeping the payload; a rewrite can retain its message ID."""
        self._direct_output_ids[message.id] = id(message.content)

    @contextmanager
    def expose_live(self, messages: Iterable[Message]) -> Iterator[None]:
        """Expose the accepted request's direct results only while dispatching its batch."""
        if self._direct_output_ids:
            self._live = tuple(
                message if text is message.content else replace(message, content=text)
                for message in messages
                if not (message.ephemeral or message.from_history)
                and (text := message.tool_text_for_recall) is not None
                and self._direct_output_ids.get(message.id) == id(text)
            )
        try:
            yield
        finally:
            self._live = ()

    def disable_disk_fold_recall(self) -> None:
        """Fence disk folds at an approval boundary without discarding this run's own folds."""
        self.include_folded = False

    def clear_run_local(self) -> None:
        """Drop the private buffer when the attempt ends, even if its CLI catalog stays alive."""
        self._live = ()
        self._run_local.clear()
        self._direct_output_ids.clear()

    def remember_folded(self, messages: Iterable[Message]) -> None:
        """Keep just the original inline tool text from a committed fold of this run."""
        self._run_local.extend(message for message in messages if is_inline_prunable_tool_output(message, folded=True))

    async def __call__(self, tool_call_id: str, message_id: str | None) -> PrunedToolOutputLookupResult:
        """Resolve an exact reference, rejecting ambiguous call IDs."""
        messages = await asyncio.to_thread(self._matches, tool_call_id, message_id, lambda _: True, 2)
        if not messages:
            return PrunedToolOutputLookupResult("not_found")
        if len(messages) > 1:
            return PrunedToolOutputLookupResult("ambiguous")
        message = messages[0]
        return PrunedToolOutputLookupResult(
            "ok",
            message.get_content_string(),
            message.tool_name,
            bool(message.tool_call_error),
        )

    async def search(
        self,
        pattern: re.Pattern[str],
        offset: int,
        message_id: str | None,
        limit: int,
    ) -> list[ToolOutputMatch]:
        """Return at most ``limit`` newest matching outputs with their first match spans, scanned off-loop."""
        spans: dict[str, tuple[int, int]] = {}

        def matches(message: Message) -> bool:
            match = pattern.search(message.get_content_string(), offset)
            if match is None:
                return False
            spans[message.id] = match.span()
            return True

        messages = await asyncio.to_thread(self._matches, None, message_id, matches, limit)
        return [(message, spans[message.id]) for message in messages]

    def _matches(
        self,
        tool_call_id: str | None,
        message_id: str | None,
        matches: Callable[[Message], bool],
        limit: int,
    ) -> list[Message]:
        seen: set[str] = set()

        def accepts(message: Message, folded: bool, *, live: bool = False) -> bool:
            if message.id in seen:
                return False
            eligible = (
                is_live_inline_tool_output(message) if live else is_inline_prunable_tool_output(message, folded=folded)
            )
            if not eligible or not matches(message):
                return False
            seen.add(message.id)
            return True

        found = list(
            islice(
                (
                    message
                    for live, source in ((True, self._live), (False, self._run_local))
                    for message in reversed(source)
                    if (tool_call_id is None or message.tool_call_id == tool_call_id)
                    and (message_id is None or message.id == message_id)
                    and accepts(message, folded=True, live=live)
                ),
                limit,
            ),
        )
        if self.stored is not None and len(found) < limit:
            store, session_id, scope = self.stored
            found.extend(
                store.recall_tool_outputs(
                    session_id,
                    scope,
                    tool_call_id,
                    message_id=message_id,
                    supported_versions=SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS,
                    include_folded=self.include_folded,
                    accepts=accepts,
                    limit=limit - len(found),
                ),
            )
        return found


def bind_tool_output_reader(
    storage: RunStorage | None,
    *,
    include_folded: bool = False,
    replay_plan: ResolvedReplayPlan | None = None,
) -> ToolOutputReader:
    """Bind disk recall unless the replay plan forbids it; approval resumes opt out of disk folds."""
    if (
        (replay_plan is not None and not replay_plan.add_history_to_context)
        or storage is None
        or storage.store is None
        or storage.scope is None
        or not isinstance(storage.session, ConversationSession)
    ):
        return ToolOutputReader(None, include_folded=False)
    return ToolOutputReader((storage.store, storage.session.session_id, storage.scope), include_folded)


__all__ = ["PrunedToolOutputLookupResult", "ToolOutputMatch", "ToolOutputReader", "bind_tool_output_reader"]
