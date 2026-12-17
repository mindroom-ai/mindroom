"""Interactive Q&A system using Matrix reactions as clickable buttons."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import nio

from mindroom.interactive_models import (
    InteractivePrompt,
    InteractiveSelection,
    interactive_prompt_content,
    reaction_key_appearance,
    valid_option_order,
    valid_recommended_key,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import send_room_event_result
from mindroom.matrix.message_builder import build_reaction_content
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "InteractiveMetadata",
    "add_reaction_buttons",
    "build_prompt_content",
    "build_selection_prompt",
    "hide_unfinished_interactive",
    "parse_and_format_interactive",
]

logger = get_logger(__name__)

_MAX_PROMPT_METADATA_BYTES = 8_000


def _prompt_metadata_size(question_text: str, option_map: dict[str, str], option_labels: dict[str, str]) -> int:
    """Count the existing ASCII-escaped prompt fields against the delivery budget."""
    return len(
        json.dumps(
            {"option_labels": option_labels, "options": option_map, "question_text": question_text},
            ensure_ascii=True,
            separators=(",", ":"),
        ),
    )


def _hint_size(key: str, value: object) -> int:
    """Count the bytes added by one optional field, including its separator."""
    return len(f',"{key}":{json.dumps(value, ensure_ascii=True, separators=(",", ":"))}')


@dataclass(frozen=True, slots=True)
class InteractiveMetadata:
    """Registration metadata extracted from one interactive response."""

    question_text: str
    option_map: dict[str, str]
    option_labels: dict[str, str]
    options_list: tuple[dict[str, str], ...]
    recommended_key: str | None = None

    @classmethod
    def _from_parts(
        cls,
        option_map: dict[str, str] | None,
        options_list: Sequence[dict[str, str]] | None,
        *,
        question_text: str = "",
        option_labels: dict[str, str] | None = None,
        recommended_key: str | None = None,
    ) -> InteractiveMetadata | None:
        """Return copied metadata when both interactive registration parts exist."""
        if not option_map or not options_list:
            return None
        labels = option_labels or {}
        size = _prompt_metadata_size(question_text, option_map, labels)
        if size > _MAX_PROMPT_METADATA_BYTES:
            logger.warning(
                "Interactive prompt metadata exceeds the Matrix event budget",
                metadata_size_bytes=size,
                max_size_bytes=_MAX_PROMPT_METADATA_BYTES,
            )
            return None
        if (
            recommended_key is not None
            and _hint_size("recommended_key", recommended_key) > _MAX_PROMPT_METADATA_BYTES - size
        ):
            recommended_key = None
        return cls(
            question_text=question_text,
            option_map=dict(option_map),
            option_labels=dict(labels),
            options_list=tuple(dict(item) for item in options_list),
            recommended_key=recommended_key,
        )

    def to_prompt(self, *, creator_agent: str, source_event_id: str) -> InteractivePrompt:
        """Build the prompt revision used for Matrix delivery and registration."""
        return InteractivePrompt(
            creator_agent=creator_agent,
            question_text=self.question_text,
            options=self.option_map,
            option_labels=self.option_labels,
            source_event_id=source_event_id,
            recommended_key=self.recommended_key,
        )

    def options_as_list(self) -> list[dict[str, str]]:
        """Return a mutable copy for Matrix reaction-button registration."""
        return [dict(item) for item in self.options_list]

    def to_metadata(self) -> dict[str, object]:
        """Return the JSON-safe registration facts a durable delivery must retain."""
        stored: dict[str, object] = {
            "question_text": self.question_text,
            "option_map": dict(self.option_map),
            "option_labels": dict(self.option_labels),
            "options_list": self.options_as_list(),
        }
        if self.recommended_key is not None:
            stored["recommended_key"] = self.recommended_key
        return stored

    @classmethod
    def from_metadata(cls, value: object) -> InteractiveMetadata | None:
        """Restore registration facts from a frozen final-delivery payload."""
        if not isinstance(value, dict):
            return None
        stored = cast("dict[str, object]", value)
        question_text = stored.get("question_text")
        option_map = stored.get("option_map")
        option_labels = stored.get("option_labels")
        options_list = stored.get("options_list")
        if (
            not isinstance(question_text, str)
            or not isinstance(option_map, dict)
            or not isinstance(option_labels, dict)
            or not isinstance(options_list, list)
        ):
            return None
        if not all(isinstance(key, str) and isinstance(item, str) for key, item in option_map.items()):
            return None
        if not all(isinstance(key, str) and isinstance(item, str) for key, item in option_labels.items()):
            return None
        if not all(
            isinstance(item, dict)
            and all(isinstance(key, str) and isinstance(field, str) for key, field in item.items())
            for item in options_list
        ):
            return None
        options = cast("dict[str, str]", option_map)
        return cls(
            question_text=question_text,
            option_map=dict(options),
            option_labels=dict(cast("dict[str, str]", option_labels)),
            options_list=tuple(dict(cast("dict[str, str]", item)) for item in options_list),
            recommended_key=valid_recommended_key(stored.get("recommended_key"), options),
        )


def build_prompt_content(
    metadata: InteractiveMetadata,
    *,
    creator_agent: str,
    source_event_id: str,
) -> dict[str, object]:
    """Encode parsed interactive metadata into one Matrix prompt revision."""
    # Freeze the order on the wire only. Recovery reads the acknowledged payload,
    # not a new hint derived from the reaction-registration snapshot.
    order = valid_option_order(
        [option.get("emoji", "") for option in metadata.options_list],
        metadata.option_map,
        metadata.option_labels,
    )
    if order is not None:
        size = _prompt_metadata_size(metadata.question_text, metadata.option_map, metadata.option_labels)
        if metadata.recommended_key is not None:
            size += _hint_size("recommended_key", metadata.recommended_key)
        if size + _hint_size("option_order", order) > _MAX_PROMPT_METADATA_BYTES:
            order = None
    return interactive_prompt_content(
        metadata.to_prompt(creator_agent=creator_agent, source_event_id=source_event_id),
        option_order=order,
    )


@dataclass(frozen=True, slots=True)
class _InteractiveResponse:
    """Result of parsing and formatting an interactive response."""

    formatted_text: str
    interactive_metadata: InteractiveMetadata | None = None


# Constants
# Match interactive code blocks
_INTERACTIVE_MARKERS = frozenset({"interactive", "interactive json"})
_INTERACTIVE_OPENER_PATTERN = re.compile(
    r"```[ \t]*(?:"
    r"interactive(?:[ \t]+json)?[ \t]*\r?\n"
    r"|"
    r"\r?\n[ \t]*interactive(?:[ \t]+json)?[ \t]*\r?\n"
    r")",
    re.IGNORECASE,
)
_INTERACTIVE_PATTERN = re.compile(
    rf"{_INTERACTIVE_OPENER_PATTERN.pattern}(.*?)\r?\n[ \t]*```[ \t]*(?=\r?\n|$)",
    re.DOTALL | re.IGNORECASE,
)
_INLINE_INTERACTIVE_JSON_FENCE_PATTERN = r"```[ \t]*interactive(?:[ \t]+json)?[ \t]+(?:\{|\[)[^\r\n`]*```"
_LEADING_BLANK_LINES_PATTERN = re.compile(r"^(?:[ \t]*\r?\n)+")
_MAX_OPTIONS = 5
_KEYCAP_EMOJIS = tuple(f"{digit}\ufe0f\u20e3" for digit in "12345")
_SPARE_EMOJIS = ("🔹", "🔸", "🟢", "🟣", "🟠", "🟤", "⚪", "⚫", "🔺")
_DEFAULT_QUESTION = "Please choose an option:"
_INSTRUCTION_TEXT = "React with an emoji or type the number to respond."


def _preview_text(text: str) -> str:
    """Return a compact preview for warning logs."""
    max_length = 160
    compact = " ".join(text.split())
    if len(compact) <= max_length:
        return compact
    return f"{compact[: max_length - 3].rstrip()}..."


def _normalize_interactive_marker(text: str) -> str:
    """Normalize an interactive fence marker for exact comparisons."""
    return " ".join(text.strip().lower().split())


def _is_interactive_marker(text: str) -> bool:
    """Return whether the text is an allowed interactive marker."""
    return _normalize_interactive_marker(text) in _INTERACTIVE_MARKERS


def _is_inline_interactive_json(text: str) -> bool:
    """Return whether the text looks like an interactive marker with inline JSON."""
    normalized = _normalize_interactive_marker(text)
    for marker in ("interactive json", "interactive"):
        if not normalized.startswith(f"{marker} "):
            continue
        remainder = normalized[len(marker) :].lstrip()
        if remainder.startswith(("{", "[")):
            return True
    return False


def _should_warn_unparsed_interactive(response_text: str) -> bool:
    """Return whether the text looks like a malformed interactive fence."""
    lines = response_text.splitlines()
    for index, line in enumerate(lines):
        stripped_line = line.lstrip()
        fence_index = stripped_line.find("```")
        if fence_index == -1:
            continue

        fence_marker = stripped_line[fence_index + 3 :].strip()
        if _is_interactive_marker(fence_marker) or _is_inline_interactive_json(fence_marker):
            return True
        if fence_marker:
            continue

        if index + 1 >= len(lines):
            continue
        next_line = lines[index + 1].strip()
        if _is_inline_interactive_json(next_line):
            return True
        if not _is_interactive_marker(next_line):
            continue
        if index + 2 >= len(lines):
            continue
        payload_line = lines[index + 2].lstrip()
        if payload_line.startswith(("{", "[")):
            return True
    return False


def build_selection_prompt(selection: InteractiveSelection) -> str:
    """Build the model prompt for one interactive option selection."""
    payload = {
        "question_event_id": selection.question_event_id,
        "thread_id": selection.thread_id,
        "question_text": selection.question_text,
        "selected_option": {
            "key": selection.selection_key,
            "label": selection.selected_label,
            "value": selection.selected_value,
        },
    }
    return (
        "The user selected an option for an earlier interactive question. "
        "Use the question_event_id and question_text below to bind the selection to the correct question.\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)}"
    )


def _coerce_interactive_option(option_data: dict[object, object]) -> dict[str, str]:
    """Return one normalized interactive option."""
    label = str(option_data.get("label") or "Option")
    value = str(option_data.get("value") or label.lower())
    return {
        "emoji": str(option_data.get("emoji") or "").strip() or "❓",
        "label": label,
        "value": value,
    }


def _coerce_interactive_payload(raw_json: str) -> tuple[str, list[dict[str, str]], str | None] | None:
    """Parse the question, capped options and optional recommendation."""
    try:
        interactive_data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.warning(
            "Interactive JSON parse failed",
            error=str(exc),
            preview=_preview_text(raw_json),
        )
        return None

    if not isinstance(interactive_data, dict):
        logger.warning(
            "Interactive JSON payload must be an object",
            payload_type=type(interactive_data).__name__,
            preview=_preview_text(raw_json),
        )
        return None

    question = str(interactive_data.get("question") or _DEFAULT_QUESTION)
    raw_options = interactive_data.get("options")
    if not isinstance(raw_options, list):
        logger.warning(
            "Interactive JSON options must be a list",
            options_type=type(raw_options).__name__,
            preview=_preview_text(raw_json),
        )
        return None

    options: list[dict[str, str]] = []
    hints: list[str | None] = []
    for raw_option in raw_options:
        if not isinstance(raw_option, dict):
            continue
        option_data = cast("dict[object, object]", raw_option)
        options.append(_coerce_interactive_option(option_data))
        if option_data.get("recommended") is True:
            emoji = option_data.get("emoji")
            hints.append(emoji.strip() if isinstance(emoji, str) else None)
        if len(options) == _MAX_OPTIONS:
            break
    if not options:
        return None
    # Validate before collisions are repaired; a substitute reaction must not inherit advice.
    recommended_key = valid_recommended_key(hints[0], (opt["emoji"] for opt in options)) if len(hints) == 1 else None
    return question, _with_distinct_emojis(options), recommended_key


def _with_distinct_emojis(options: list[dict[str, str]]) -> list[dict[str, str]]:
    """Give each option its own emoji, since the emoji is the option's reaction key.

    A repeat gets the keycap of its own number, or a spare emoji when that keycap is taken, so a keycap never
    names another option's number. Emojis that differ only by a variation selector look the same, and bare digits
    collide with the numbered replies, so both count as taken.
    """
    look = reaction_key_appearance

    def is_number(emoji: str) -> bool:
        appearance = look(emoji)
        return appearance.isascii() and appearance.isdigit()

    used = {look(opt["emoji"]) for opt in options if not is_number(opt["emoji"])}
    seen: set[str] = set()
    for position, opt in enumerate(options):
        if look(opt["emoji"]) in seen or is_number(opt["emoji"]):
            candidates = (_KEYCAP_EMOJIS[position], *_SPARE_EMOJIS)
            opt["emoji"] = next(key for key in candidates if look(key) not in used)
            used.add(look(opt["emoji"]))
        seen.add(look(opt["emoji"]))
    return options


def _render_question_text(question: str, options: list[dict[str, str]], *, include_instruction: bool) -> str:
    """Render one interactive question as display text."""
    option_lines = [f"{i}. {opt['emoji']} {opt['label']}" for i, opt in enumerate(options, 1)]
    parts = [question, "", *option_lines]
    if include_instruction:
        parts.extend(["", _INSTRUCTION_TEXT])
    return "\n".join(parts)


def _strip_trailing_whitespace(parts: list[str]) -> None:
    """Drop trailing spaces, tabs, and line breaks from accumulated output parts."""
    while parts:
        stripped = parts[-1].rstrip(" \t\r\n")
        if stripped:
            parts[-1] = stripped
            return
        parts.pop()


def _splice_rendered_blocks(
    response_text: str,
    rendered: Sequence[tuple[re.Match[str], str]],
) -> str:
    """Splice rendered interactive blocks into response text separated by blank lines."""
    parts: list[str] = []
    last_end = 0
    after_block = False

    def append_prose(segment: str) -> None:
        nonlocal after_block
        if after_block:
            if segment.strip():
                parts.extend(("\n\n", _LEADING_BLANK_LINES_PATTERN.sub("", segment, count=1)))
                after_block = False
        elif segment:
            parts.append(segment)

    for match, replacement in rendered:
        append_prose(response_text[last_end : match.start()])
        if replacement:
            if not after_block:
                _strip_trailing_whitespace(parts)
            if parts:
                parts.append("\n\n")
            parts.append(replacement)
            after_block = True
        last_end = match.end()

    append_prose(response_text[last_end:])
    return "".join(parts).strip()


def _remove_inline_unparsed_interactive_fences(text: str, *, warn_unparsed: bool) -> str:
    """Remove inline interactive JSON fences that the block parser cannot render."""
    cleaned_text, count = re.subn(
        _INLINE_INTERACTIVE_JSON_FENCE_PATTERN,
        "",
        text,
        flags=re.IGNORECASE,
    )
    if count == 0:
        return text

    if warn_unparsed:
        logger.warning(
            "Interactive block not parsed",
            preview=_preview_text(text),
        )
    return cleaned_text.strip()


def _first_valid_interactive_payload(
    matches: list[re.Match[str]],
) -> tuple[int, str, list[dict[str, str]], str | None] | None:
    """Select the earliest matched block with usable question options."""
    for index, match in enumerate(matches):
        payload = _coerce_interactive_payload(match.group(1))
        if payload is not None:
            return index, *payload
    return None


def _interactive_block_matches(text: str) -> list[re.Match[str]]:
    """Return every interactive block in order, in time linear in the text length.

    A block ends at the first closing fence after its opener, so once one opener has no closing fence,
    no later opener has one either; stopping there keeps each unclosed opener from rescanning the text.
    """
    matches: list[re.Match[str]] = []
    position = 0
    while (opener := _INTERACTIVE_OPENER_PATTERN.search(text, position)) is not None:
        match = _INTERACTIVE_PATTERN.match(text, opener.start())
        if match is None:
            break
        matches.append(match)
        position = match.end()
    return matches


def hide_unfinished_interactive(formatted_text: str) -> str:
    """Cut an interactive block that is still streaming, so its partial JSON stays out of the message.

    Complete blocks are already rendered as questions. When the text ends inside a fenced block marked exactly
    ``interactive`` or ``interactive json``, the text is cut where that block opens; the text before it stays and
    the question appears once the block closes. Closed blocks, even ones the parser could not use, and every
    other code block are left as written.
    """
    lines = formatted_text.split("\n")
    open_fence: tuple[int, int, str] | None = None  # line, backtick count, and marker of the block the text ends in
    for index, line in enumerate(lines):
        # One fence line: its backticks and info string. Info strings cannot contain backticks.
        fence = line.lstrip(" \t")
        ticks = len(fence) - len(fence.lstrip("`"))
        info = fence[ticks:].removesuffix("\r").strip(" \t")
        if ticks < 3 or "`" in info:
            continue
        if open_fence is None:
            open_fence = (index, ticks, info)
        elif not info and ticks >= open_fence[1]:
            open_fence = None
    if open_fence is None:
        return formatted_text
    index, _, marker = open_fence
    if not marker and index + 1 < len(lines):
        marker = lines[index + 1]  # a bare fence may carry its marker on the next line
    if not _is_interactive_marker(marker):
        return formatted_text
    return "\n".join(lines[:index]).rstrip()


def parse_and_format_interactive(
    response_text: str,
    extract_mapping: bool = False,
    *,
    warn_unparsed: bool = True,
) -> _InteractiveResponse:
    """Parse and format interactive content from response text.

    Each interactive block is replaced in place with its formatted question so
    surrounding prose keeps referring to the right spot. Only the first valid
    block carries registration metadata (reaction buttons); any additional
    blocks render as plain question text.

    Args:
        response_text: The response text containing interactive JSON
        extract_mapping: Whether to extract option mapping and return options list
        warn_unparsed: Whether to log interactive-looking blocks the parser could not use.
            Pass False for text that is still streaming, where a block that has not closed yet is not malformed.

    Returns:
        The formatted response and any prompt metadata extracted from it.

    """
    matches = _interactive_block_matches(response_text)

    if not matches:
        if warn_unparsed and _should_warn_unparsed_interactive(response_text):
            logger.warning(
                "Interactive block not parsed",
                preview=_preview_text(response_text),
            )
        return _InteractiveResponse(response_text)

    first_payload = _first_valid_interactive_payload(matches)
    if first_payload is None:
        return _InteractiveResponse(response_text)
    first_index, question, options, recommended_key = first_payload

    interactive_metadata = None
    if extract_mapping:
        option_map: dict[str, str] = {}
        option_labels: dict[str, str] = {}
        for i, opt in enumerate(options, 1):
            emoji_char, alias = opt["emoji"], str(i)
            option_map[emoji_char] = option_map[alias] = opt["value"]
            option_labels[emoji_char] = option_labels[alias] = opt["label"]
        interactive_metadata = InteractiveMetadata._from_parts(
            option_map,
            options,
            question_text=question,
            option_labels=option_labels,
            recommended_key=recommended_key,
        )
    rendered = [(match, "") for match in matches[:first_index]]
    rendered.append(
        (
            matches[first_index],
            _render_question_text(
                question,
                options,
                include_instruction=not extract_mapping or interactive_metadata is not None,
            ),
        ),
    )
    for extra_match in matches[first_index + 1 :]:
        extra_payload = _coerce_interactive_payload(extra_match.group(1))
        if extra_payload is None:
            rendered.append((extra_match, ""))
            continue
        extra_question, extra_options, _ = extra_payload
        rendered.append((extra_match, _render_question_text(extra_question, extra_options, include_instruction=False)))
    if len(matches) > 1:
        logger.warning(
            "Multiple interactive blocks in one response; only the first gets reaction buttons",
            block_count=len(matches),
        )

    spliced_text = _splice_rendered_blocks(response_text, rendered)
    final_text = _remove_inline_unparsed_interactive_fences(spliced_text, warn_unparsed=warn_unparsed)

    return _InteractiveResponse(final_text, interactive_metadata)


async def add_reaction_buttons(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    options: list[dict[str, str]],
) -> None:
    """Add reaction buttons to a message.

    Args:
        client: The Matrix client
        room_id: The room ID
        event_id: The event ID of the message to add reactions to
        options: List of option dictionaries with 'emoji' keys

    """
    for opt in options:
        emoji_char = opt.get("emoji", "❓")
        reaction_response = await send_room_event_result(
            client,
            room_id,
            "m.reaction",
            build_reaction_content(event_id, emoji_char),
            provenance=UNRESTRICTED_OUTPUT,
            operation="add_interactive_reaction",
        )
        if not isinstance(reaction_response, nio.RoomSendResponse):
            logger.warning("Failed to add reaction", emoji=emoji_char, error=str(reaction_response))
