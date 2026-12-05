"""Matrix mention utilities."""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.entity_resolution import current_entity_id, entity_identity_registry
from mindroom.matrix.identity import MatrixID, parse_current_matrix_user_id
from mindroom.matrix.message_builder import build_message_content, markdown_fenced_code_ranges, markdown_to_html
from mindroom.matrix.room_membership import joined_mention_entity_names
from mindroom.matrix_identifiers import unnamespaced_agent_name_from_username_localpart
from mindroom.tool_system.events import build_tool_trace_content, ensure_visible_tool_marker_spacing

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.entity_resolution import EntityIdentityRegistry
    from mindroom.tool_system.events import ToolTraceEntry

__all__ = [
    "format_entity_mention",
    "format_message_with_mentions",
    "format_user_mention",
    "parse_mentions_in_text",
    "resolve_entity_name_for_mention_localpart",
    "resolve_mentioned_user_ids_from_text",
    "room_message_formatter",
    "visible_markdown",
]

_ENTITY_MENTION_PATTERN = re.compile(r"(?<![\w])@(?P<localpart>\w+)(?::[^\s]+)?", flags=re.IGNORECASE)
_FULL_MATRIX_ID_CANDIDATE_PATTERN = re.compile(r"(?<![-A-Za-z0-9._=/+])@\S+")
_BACKTICK_RUN_PATTERN = re.compile(r"`+")
# Code spans never cross a blank line, which ends the paragraph.
_BLANK_LINE_PATTERN = re.compile(r"(?:\r\n|\n|\r(?!\n))[ \t]*(?:\r\n|\n|\r)")
# Matrix user IDs are at most 255 bytes, so no longer prefix of a token can be one.
_MAX_MATRIX_USER_ID_LENGTH = 255
# The longest token prefix shaped like a current-grammar user ID, so each token is validated once.
_MATRIX_USER_ID_PREFIX_PATTERN = re.compile(
    r"@[a-z0-9._=/+-]+:(?:\[[0-9A-Fa-f:.]{2,45}\]|[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63})*)(?::[0-9]{1,5})?",
)
# A Matrix event holds at most 64 KiB, so only a resolved long-text sidecar body is longer.
_MAX_INBOUND_MENTION_SCAN_CHARS = 64 * 1024


@dataclass(frozen=True)
class _MentionToken:
    start: int
    end: int
    localpart: str
    has_server_name: bool = False
    explicit_user_id: str | None = None
    unwrap_backticks: bool = False


@dataclass(frozen=True)
class _MentionResolution:
    plain_text: str
    markdown_text: str
    user_id: str


@dataclass(frozen=True)
class _MentionReplacement(_MentionResolution):
    start: int
    end: int
    unwrap_backticks: bool = False


def parse_mentions_in_text(
    text: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    allow_generated_agent_localparts: bool = True,
    allowed_entity_names: Collection[str] | None = None,
) -> tuple[str, list[str], str]:
    """Parse text for agent/team mentions and return processed text with user IDs.

    Args:
        text: Text that may contain @entity_name mentions
        config: Application configuration
        runtime_paths: Explicit runtime context for namespace-aware mention resolution
        allow_generated_agent_localparts: Whether generated localparts like @mindroom_agent are aliases
        allowed_entity_names: Configured aliases eligible for expansion, or None for all

    Returns:
        Tuple of (plain_text, list_of_mentioned_user_ids, markdown_text_with_links)

    """
    tokens = _scan_mention_tokens(text)
    if not tokens:
        return text, [], text

    registry = entity_identity_registry(config, runtime_paths)
    replacements = _resolve_mention_tokens(
        tokens,
        registry=registry,
        config=config,
        allow_generated_agent_localparts=allow_generated_agent_localparts,
        allowed_entity_names=allowed_entity_names,
    )

    return (
        _apply_replacements(text, replacements, use_markdown=False),
        _mentioned_user_ids_from_replacements(replacements),
        _apply_replacements(text, replacements, use_markdown=True),
    )


def resolve_mentioned_user_ids_from_text(
    text: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[str]:
    """Resolve visible text mention tokens to Matrix user IDs, scanning at most one Matrix event's worth of text."""
    tokens = _scan_mention_tokens(_inbound_mention_scan_text(text))
    if not tokens:
        return []

    registry = entity_identity_registry(config, runtime_paths)
    replacements = _resolve_mention_tokens(
        tokens,
        registry=registry,
        config=config,
        allow_generated_agent_localparts=False,
        allowed_entity_names=None,
    )
    return _mentioned_user_ids_from_replacements(replacements)


def _inbound_mention_scan_text(text: str) -> str:
    """Return at most one Matrix event's worth of text, without a token the limit would cut."""
    if len(text) <= _MAX_INBOUND_MENTION_SCAN_CHARS:
        return text
    scan_text = text[:_MAX_INBOUND_MENTION_SCAN_CHARS]
    if scan_text[-1].isspace() or text[_MAX_INBOUND_MENTION_SCAN_CHARS].isspace():
        return scan_text
    # Drop the cut token so a longer mention never resolves as its prefix.
    cut_token = scan_text.rsplit(maxsplit=1)[-1]
    return scan_text[: len(scan_text) - len(cut_token)]


def format_entity_mention(
    entity_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[str, list[str], str]:
    """Return one configured entity mention without resolving unrelated entities."""
    resolution = _entity_mention_resolution_from_user_id(
        entity_name,
        current_entity_id(entity_name, runtime_paths).full_id,
        config=config,
    )
    return resolution.plain_text, [resolution.user_id], resolution.markdown_text


def format_user_mention(user_id: str) -> tuple[str, list[str], str]:
    """Return one literal Matrix user mention without scanning unrelated text."""
    resolution = _literal_user_resolution(user_id)
    return resolution.plain_text, [resolution.user_id], resolution.markdown_text


def _mentioned_user_ids_from_replacements(replacements: list[_MentionReplacement]) -> list[str]:
    """Return replacement user IDs without duplicates while preserving mention order."""
    return list(dict.fromkeys(replacement.user_id for replacement in replacements))


def _scan_mention_tokens(text: str) -> list[_MentionToken]:
    """Return ordered mention tokens from one message body."""
    if "@" not in text:
        return []

    code_ranges = _markdown_code_ranges(text)
    tokens = _visible_mention_tokens(_scan_explicit_matrix_id_tokens(text), code_ranges)
    aliases = _scan_entity_alias_tokens(text, occupied_ranges=[(token.start, token.end) for token in tokens])
    tokens.extend(_visible_mention_tokens(aliases, code_ranges))
    return sorted(tokens, key=lambda token: token.start)


def _visible_mention_tokens(tokens: list[_MentionToken], code_ranges: list[tuple[int, int]]) -> list[_MentionToken]:
    """Keep mentions outside code or occupying a whole single-backtick span."""
    visible = []
    for token in tokens:
        index = bisect_left(code_ranges, (token.end,)) - 1
        if index < 0 or token.start >= code_ranges[index][1]:
            visible.append(token)
        elif code_ranges[index] == (token.start - 1, token.end + 1):
            visible.append(replace(token, unwrap_backticks=True))
    return visible


def _markdown_code_ranges(text: str) -> list[tuple[int, int]]:
    """Return sorted source ranges of fenced code blocks and inline code spans."""
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for fence_start, fence_end in markdown_fenced_code_ranges(text):
        ranges.extend(_inline_code_ranges(text, cursor, fence_start))
        ranges.append((fence_start, fence_end))
        cursor = fence_end
    ranges.extend(_inline_code_ranges(text, cursor, len(text)))
    return ranges


def _inline_code_ranges(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Return CommonMark code span ranges in ``text[start:end]``, never pairing backticks across blank lines."""
    if text.find("`", start, end) == -1:
        return []

    ranges: list[tuple[int, int]] = []
    blank_lines = list(_BLANK_LINE_PATTERN.finditer(text, start, end))
    paragraph_starts = [start, *(blank.end() for blank in blank_lines)]
    paragraph_ends = [*(blank.start() for blank in blank_lines), end]
    for paragraph_start, paragraph_end in zip(paragraph_starts, paragraph_ends, strict=True):
        runs = [run.span() for run in _BACKTICK_RUN_PATTERN.finditer(text, paragraph_start, paragraph_end)]
        # Backslashes are literal inside code, so closers use the full run length.
        run_indexes_by_length: dict[int, list[int]] = {}
        for index, (run_start, run_end) in enumerate(runs):
            run_indexes_by_length.setdefault(run_end - run_start, []).append(index)
        next_by_length = dict.fromkeys(run_indexes_by_length, 0)
        index = 0
        while index < len(runs):
            run_start, run_end = runs[index]
            backslash_start = run_start
            while backslash_start > paragraph_start and text[backslash_start - 1] == "\\":
                backslash_start -= 1
            backslashes = run_start - backslash_start
            # An escaped backtick is literal, so the opener starts one backtick later.
            opener_start = run_start + backslashes % 2
            if opener_start == run_end:
                index += 1
                continue
            closer_index = _next_run_index(run_indexes_by_length, next_by_length, run_end - opener_start, index)
            if closer_index is None:
                index += 1
                continue
            ranges.append((opener_start, runs[closer_index][1]))
            index = closer_index + 1
    return ranges


def _next_run_index(
    run_indexes_by_length: dict[int, list[int]],
    next_by_length: dict[int, int],
    length: int,
    after: int,
) -> int | None:
    """Return the first backtick run after ``after`` with exactly ``length`` backticks; pointers only move forward."""
    indexes = run_indexes_by_length.get(length)
    if indexes is None:
        return None
    position = next_by_length[length]
    while position < len(indexes) and indexes[position] <= after:
        position += 1
    next_by_length[length] = position
    return indexes[position] if position < len(indexes) else None


def _scan_explicit_matrix_id_tokens(text: str) -> list[_MentionToken]:
    """Return explicit full-MXID tokens from text."""
    tokens: list[_MentionToken] = []
    for match in _FULL_MATRIX_ID_CANDIDATE_PATTERN.finditer(text):
        user_id = _extract_longest_valid_matrix_user_id(match.group(0))
        if user_id is None:
            continue
        matrix_id = MatrixID.parse(user_id)
        tokens.append(
            _MentionToken(
                start=match.start(),
                end=match.start() + len(user_id),
                localpart=matrix_id.username,
                has_server_name=True,
                explicit_user_id=matrix_id.full_id,
            ),
        )
    return tokens


def _scan_entity_alias_tokens(
    text: str,
    *,
    occupied_ranges: list[tuple[int, int]],
) -> list[_MentionToken]:
    """Return non-overlapping alias-style mention tokens from text."""
    tokens: list[_MentionToken] = []
    for match in _ENTITY_MENTION_PATTERN.finditer(text):
        if _range_overlaps_existing(match.start(), match.end(), occupied_ranges):
            continue
        tokens.append(
            _MentionToken(
                start=match.start(),
                end=match.end(),
                localpart=_mention_localpart(match.group(0)),
                has_server_name=":" in match.group(0),
            ),
        )
    return tokens


def _mention_localpart(mention_text: str) -> str:
    """Return the localpart-like segment from one raw mention token."""
    return mention_text[1:].split(":", 1)[0]


def _resolve_mention_tokens(
    tokens: list[_MentionToken],
    *,
    registry: EntityIdentityRegistry,
    config: Config,
    allow_generated_agent_localparts: bool,
    allowed_entity_names: Collection[str] | None,
) -> list[_MentionReplacement]:
    """Resolve scanned tokens into render-ready replacements."""
    replacements: list[_MentionReplacement] = []
    for token in tokens:
        resolution = _resolve_mention_token(
            token,
            registry=registry,
            config=config,
            allow_generated_agent_localparts=allow_generated_agent_localparts,
            allowed_entity_names=allowed_entity_names,
        )
        if resolution is None:
            continue
        replacements.append(
            _MentionReplacement(
                start=token.start,
                end=token.end,
                plain_text=resolution.plain_text,
                markdown_text=resolution.markdown_text,
                user_id=resolution.user_id,
                unwrap_backticks=token.unwrap_backticks,
            ),
        )
    return replacements


def _resolve_mention_token(
    token: _MentionToken,
    *,
    registry: EntityIdentityRegistry,
    config: Config,
    allow_generated_agent_localparts: bool,
    allowed_entity_names: Collection[str] | None,
) -> _MentionResolution | None:
    """Resolve one scanned mention token into an entity or literal-user target."""
    user_id = token.explicit_user_id
    if user_id is not None:
        entity_name = registry.current_entity_name_for_user_id(user_id, include_router=False)
    elif token.has_server_name:
        return None
    else:
        entity_name = _find_matching_entity_name_for_localpart(
            token.localpart,
            config,
            allow_generated_agent_localparts=allow_generated_agent_localparts,
        )
    if entity_name is not None and (allowed_entity_names is None or entity_name in allowed_entity_names):
        return _entity_mention_resolution_from_user_id(
            entity_name,
            registry.current_id(entity_name).full_id,
            config=config,
        )
    return _literal_user_resolution(user_id) if user_id is not None else None


def _entity_mention_resolution_from_user_id(
    entity_name: str,
    resolved_user_id: str,
    *,
    config: Config,
) -> _MentionResolution:
    """Return rendering data for one resolved entity user ID."""
    return _MentionResolution(
        plain_text=resolved_user_id,
        markdown_text=f"[@{config.entity_display_name(entity_name)}](https://matrix.to/#/{resolved_user_id})",
        user_id=resolved_user_id,
    )


def _literal_user_resolution(user_id: str) -> _MentionResolution:
    """Return rendering data for one literal Matrix user mention."""
    return _MentionResolution(
        plain_text=user_id,
        markdown_text=f"[{user_id}](https://matrix.to/#/{user_id})",
        user_id=user_id,
    )


def _extract_longest_valid_matrix_user_id(token: str) -> str | None:
    """Return the longest token prefix shaped like a current-grammar Matrix user ID, when that prefix validates."""
    match = _MATRIX_USER_ID_PREFIX_PATTERN.match(token[:_MAX_MATRIX_USER_ID_LENGTH])
    if match is None or not _is_valid_explicit_matrix_user_id(match.group(0)):
        return None
    return match.group(0)


def _is_valid_explicit_matrix_user_id(candidate: str) -> bool:
    """Return whether one candidate string is a valid explicit Matrix user ID."""
    try:
        parse_current_matrix_user_id(candidate)
    except ValueError:
        return False
    return True


def _find_matching_entity_name_for_localpart(
    localpart: str,
    config: Config,
    *,
    allow_generated_agent_localparts: bool,
) -> str | None:
    """Return the configured agent or team name matched by one localpart string, if any."""
    entities = [*config.agents, *config.teams]

    if entity_name := _find_matching_entity_name(localpart, entities):
        return entity_name

    if not allow_generated_agent_localparts:
        return None

    generated_name = unnamespaced_agent_name_from_username_localpart(localpart)
    if generated_name is None or generated_name.lower().startswith("user_"):
        return None
    return _find_matching_entity_name(generated_name, entities)


def _find_matching_entity_name(
    localpart: str,
    entities: list[str],
) -> str | None:
    """Return the configured entity name matched by one localpart candidate."""
    lower_localpart = localpart.lower()
    for entity_name in entities:
        if entity_name.lower() == lower_localpart:
            return entity_name
    return None


def resolve_entity_name_for_mention_localpart(
    localpart: str,
    config: Config,
    *,
    allow_generated_agent_localparts: bool = True,
) -> str | None:
    """Return the configured agent or team name matched by one Matrix mention localpart."""
    return _find_matching_entity_name_for_localpart(
        localpart,
        config,
        allow_generated_agent_localparts=allow_generated_agent_localparts,
    )


def _range_overlaps_existing(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    """Return whether a text span overlaps sorted, disjoint existing spans."""
    index = bisect_left(ranges, (end,)) - 1
    return index >= 0 and start < ranges[index][1]


def _apply_replacements(
    text: str,
    replacements: list[_MentionReplacement],
    *,
    use_markdown: bool,
) -> str:
    """Apply collected mention replacements to text."""
    if not replacements:
        return text

    parts: list[str] = []
    last_end = 0
    for replacement in replacements:
        start = replacement.start
        end = replacement.end
        if replacement.unwrap_backticks:
            start -= 1
            end += 1
        parts.append(text[last_end:start])
        parts.append(replacement.markdown_text if use_markdown else replacement.plain_text)
        last_end = end
    parts.append(text[last_end:])
    return "".join(parts)


def visible_markdown(
    config: Config,
    runtime_paths: RuntimePaths,
    text: str,
    *,
    allowed_entity_names: Collection[str] | None = None,
) -> str:
    """Return the Markdown a message's ``formatted_body`` is rendered from: tool markers spaced, mentions as links."""
    text = ensure_visible_tool_marker_spacing(text)
    return parse_mentions_in_text(text, config, runtime_paths, allowed_entity_names=allowed_entity_names)[2]


def format_message_with_mentions(
    config: Config,
    runtime_paths: RuntimePaths,
    text: str,
    thread_event_id: str | None = None,
    reply_to_event_id: str | None = None,
    latest_thread_event_id: str | None = None,
    tool_trace: list[ToolTraceEntry] | None = None,
    extra_content: dict[str, Any] | None = None,
    *,
    markdown_renderer: Callable[[str], str] | None = None,
    allowed_entity_names: Collection[str] | None = None,
) -> dict[str, Any]:
    """Parse text for mentions and create properly formatted Matrix message.

    This is the universal function that should be used everywhere.

    Args:
        config: Application configuration
        runtime_paths: Explicit runtime context for mention parsing and HTML rendering
        text: Message text that may contain @entity_name mentions
        thread_event_id: Optional thread root event ID
        reply_to_event_id: Optional event ID to reply to (for genuine replies)
        latest_thread_event_id: Optional latest event ID in thread (for fallback compatibility)
        tool_trace: Optional structured tool trace metadata
        extra_content: Optional custom metadata fields merged into content
        markdown_renderer: Optional response-scoped renderer for repeated Markdown input
        allowed_entity_names: Configured aliases eligible for expansion, or None for all

    Returns:
        Properly formatted content dict for room_send

    """
    text = ensure_visible_tool_marker_spacing(text)
    plain, ids, markdown = parse_mentions_in_text(
        text,
        config,
        runtime_paths,
        allowed_entity_names=allowed_entity_names,
    )

    # Convert markdown (with links) to HTML
    # The markdown converter will properly handle the [@DisplayName](url) format
    render_markdown = markdown_to_html if markdown_renderer is None else markdown_renderer
    formatted_html = render_markdown(markdown)
    tool_trace_content = build_tool_trace_content(tool_trace)
    merged_extra_content: dict[str, Any] = {}
    if tool_trace_content:
        merged_extra_content.update(tool_trace_content)
    if extra_content:
        merged_extra_content.update(extra_content)
    inherited_mentions = merged_extra_content.pop("m.mentions", None)
    inherited_user_ids = inherited_mentions.get("user_ids", []) if isinstance(inherited_mentions, dict) else []
    merged_mentioned_user_ids = list(ids)
    for user_id in inherited_user_ids:
        if isinstance(user_id, str) and user_id not in merged_mentioned_user_ids:
            merged_mentioned_user_ids.append(user_id)

    return build_message_content(
        body=plain,
        formatted_body=formatted_html,
        mentioned_user_ids=merged_mentioned_user_ids,
        thread_event_id=thread_event_id,
        reply_to_event_id=reply_to_event_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content=merged_extra_content or None,
    )


def room_message_formatter(
    client: nio.AsyncClient | None,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> partial[dict[str, Any]]:
    """Bind mention formatting to the target room's joined entities."""
    names = joined_mention_entity_names(client, room_id, config, runtime_paths)
    return partial(format_message_with_mentions, config, runtime_paths, allowed_entity_names=names)
