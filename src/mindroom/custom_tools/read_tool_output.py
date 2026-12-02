"""Read bounded excerpts of a conversation's pruned and compacted tool results."""

from __future__ import annotations

import re
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.invocation import current_tool_call

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.history.tool_output_lookup import PrunedToolOutputLookupResult
    from mindroom.llm.messages import Message
    from mindroom.tool_system.tool_function import ToolFunction

READ_TOOL_OUTPUT_NAME = "read_tool_output"
_MAX_BYTES = 14_000
_MAX_LIMIT = 16_000
_SEARCH_CONTEXT = 200
_SEARCH_RESULTS = 32
_SEARCH_TRUNCATED = "\n[Truncated; narrow query for more specific matches.]"
_NOT_FOUND = "No retained tool output is available for this tool_call_id in the visible history of this conversation."
_AMBIGUOUS = (
    "Multiple retained tool outputs share this tool_call_id; pass message_id from the placeholder or search result."
)


def _utf8_prefix(text: str, budget: int) -> str:
    # Replace lone surrogates one-for-one so returned character offsets stay valid.
    return text[:budget].encode("utf-8", errors="replace")[:budget].decode("utf-8", errors="ignore")


def _metadata(text: str) -> str:
    kept = _utf8_prefix(text, 512)
    return kept if len(kept) == len(text) else f"{kept}…"


def _echo(value: str, fallback: str) -> str:
    # Each of at most three echoed arguments gets at most a quarter of the reply budget.
    budget = _MAX_BYTES // 4
    if len(value) <= budget and len((literal := repr(value)).encode("utf-8")) <= budget:
        return literal
    return fallback


def _continuation(tool_call_id: str, message_id: str | None, query: str | None, offset: int) -> str:
    args = [f"tool_call_id={_echo(tool_call_id, '<same tool_call_id>')}", f"offset={offset}"]
    if query is not None:
        args.append(f"query={_echo(query, '<same query>')}")
    if message_id is not None:
        args.append(f"message_id={_echo(message_id, '<same message_id>')}")
    return f"\n[Truncated; call {READ_TOOL_OUTPUT_NAME}({', '.join(args)}) to continue.]"


def _slice(
    result: PrunedToolOutputLookupResult,
    tool_call_id: str,
    offset: int,
    limit: int,
    continue_at: Callable[[int], str],
) -> str:
    total = len(result.content)
    if offset >= total and (offset or total):
        return f"Offset {offset} is past the end of this tool output ({total} chars)."
    name = _metadata(result.tool_name or "unknown")
    heading = f"[tool_output tool_call_id={_metadata(tool_call_id)} tool={name} chars={offset}-"
    tail = f"/{total}{'; error' if result.tool_call_error else ''}]"
    end = min(offset + limit, total)
    header = f"{heading}{end}{tail}"
    budget = _MAX_BYTES - len(header.encode("utf-8")) - 1  # newline between header and body
    body = _utf8_prefix(result.content[offset:end], budget)
    if offset + len(body) == total:
        return f"{header}\n{body}" if body else header
    body = _utf8_prefix(body, budget - len(continue_at(end).encode("utf-8")))
    end = offset + len(body)
    return f"{heading}{end}{tail}\n{body}{continue_at(end)}"


def _search(content: str, offset: int, limit: int, query: str, continue_at: Callable[[int], str]) -> str:
    total = len(content)
    matches = re.compile(re.escape(query), re.IGNORECASE).finditer(content, min(offset, total))
    if (match := next(matches, None)) is None:
        return f"No matches for {_echo(query, '<query too long to echo>')} at or after offset {offset} (total {total} chars)."

    bytes_left = _MAX_BYTES - len(continue_at(total).encode("utf-8"))
    pieces: list[str] = []
    while match is not None and limit:
        start = max(0, match.start() - _SEARCH_CONTEXT)
        # Labels use the byte budget, not the snippet budget. Reserve enough even if left context is dropped.
        budget = bytes_left - len(f"[offset {match.start()}-{total}]\n")
        if budget <= 0:
            break
        snippet = _utf8_prefix(content[start : start + limit], budget)
        if start + len(snippet) < match.end():
            start = match.start()
            snippet = _utf8_prefix(content[start : start + limit], budget)
        if not snippet:
            break
        stop = start + len(snippet)
        end = min(stop, match.end() + _SEARCH_CONTEXT)
        match = next(matches, None)
        while match is not None and match.end() <= stop and match.start() - _SEARCH_CONTEXT <= end:
            end = min(stop, match.end() + _SEARCH_CONTEXT)
            match = next(matches, None)
        piece = f"[offset {start}-{end}]\n{snippet[: end - start]}"
        pieces.append(piece)
        limit -= end - start
        bytes_left -= len(piece.encode("utf-8")) + 2  # separator before any next piece
    return "\n\n".join(pieces) + (continue_at(match.start()) if match is not None else "")


def _search_outputs(
    messages: Sequence[Message],
    pattern: re.Pattern[str],
    offset: int,
    limit: int,
) -> str:
    if not messages:
        return "No matches in retained tool output."
    pieces: list[str] = []
    bytes_left = _MAX_BYTES - len(_SEARCH_TRUNCATED)
    for message in messages[:_SEARCH_RESULTS]:
        text = message.get_content_string()
        match = pattern.search(text, offset)
        assert match is not None
        ids = (
            f"tool_call_id={_metadata(message.tool_call_id or '')} message_id={_metadata(message.id)} "
            f"tool={_metadata(message.tool_name or 'unknown')}"
        )
        start = max(offset, match.start() - _SEARCH_CONTEXT)
        desired_end = min(len(text), match.end() + _SEARCH_CONTEXT)
        # Reserve for the longest possible offset label and the separator before the next hit.
        budget = bytes_left - len(f"[tool_output {ids} chars={match.start()}-{desired_end}]\n\n\n".encode())
        snippet = _utf8_prefix(text[start : min(desired_end, start + limit)], budget) if budget > 0 else ""
        if start + len(snippet) <= match.start():
            start = match.start()
            snippet = _utf8_prefix(text[start : min(desired_end, start + limit)], budget) if budget > 0 else ""
        if not snippet:
            break
        piece = f"[tool_output {ids} chars={start}-{start + len(snippet)}]\n{snippet}"
        pieces.append(piece)
        if len(snippet) < desired_end - start:
            return "\n\n".join(pieces) + _SEARCH_TRUNCATED
        limit -= len(snippet)
        bytes_left -= len(piece.encode()) + 2
    return "\n\n".join(pieces) + (_SEARCH_TRUNCATED if len(pieces) < len(messages) else "")


class ReadToolOutputTools(Toolkit):
    """Internal toolkit for exact tool output recall."""

    offer_output_path = False
    offer_background_after = False

    def __init__(self) -> None:
        super().__init__(name=READ_TOOL_OUTPUT_NAME, tools=[self.read_tool_output], instructions=None)

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Keep the derived schema but validate raw arguments without coercion."""
        return replace(function, entrypoint=self.read_tool_output)

    @tool(read_only=True)
    async def read_tool_output(
        self,
        tool_call_id: str | None = None,
        offset: int = 0,
        limit: int = 8000,
        query: str | None = None,
        message_id: str | None = None,
    ) -> str:
        """Read pruned or compacted tool output. Omit tool_call_id to search across outputs by query.

        Args:
            tool_call_id: Tool call ID from a placeholder, summary, or search result.
            offset: Start at this zero-based character offset (per output if tool_call_id is omitted).
            limit: Maximum output text characters, excluding labels (default 8000, max 16000).
            query: Optional case-insensitive literal text to find and show with context.
            message_id: Message ID from the placeholder or search result, if the call ID is ambiguous.

        """
        for label, value in (("tool_call_id", tool_call_id), ("message_id", message_id), ("query", query)):
            if value is not None and (not isinstance(value, str) or not value):
                msg = f"{label} must be a nonempty string."
                raise ValueError(msg)
        if tool_call_id is None and query is None:
            msg = "Provide tool_call_id or query."
            raise ValueError(msg)
        if type(offset) is not int or offset < 0:
            msg = "offset must be an integer greater than or equal to 0."
            raise ValueError(msg)
        if type(limit) is not int or limit < 1:
            msg = "limit must be an integer greater than or equal to 1."
            raise ValueError(msg)
        limit = min(limit, _MAX_LIMIT)

        call = current_tool_call()
        if call is None or (reader := call.context.tool_output_reader) is None:
            return _NOT_FOUND
        if tool_call_id is None:
            assert query is not None
            pattern = re.compile(re.escape(query), re.IGNORECASE)
            matches = await reader.search(pattern, offset, message_id, _SEARCH_RESULTS + 1)
            return _search_outputs(matches, pattern, offset, limit)
        result = await reader(tool_call_id, message_id)
        if result.status != "ok":
            return _AMBIGUOUS if result.status == "ambiguous" else _NOT_FOUND
        continue_at = partial(_continuation, tool_call_id, message_id, query)
        if query is not None:
            return _search(result.content, offset, limit, query, continue_at)
        return _slice(result, tool_call_id, offset, limit, continue_at)
