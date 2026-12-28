"""Matrix message content builder with proper threading support."""

import re
from collections.abc import Callable, Mapping
from html import escape, unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from markdown_it.rules_block import StateBlock, heading, html_block, reference
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token
from mdit_py_plugins.dollarmath import dollarmath_plugin
from mdit_py_plugins.footnote import footnote_plugin
from mdit_py_plugins.footnote.index import footnote_def
from pygments import highlight
from pygments.formatters.html import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

from mindroom.matrix.event_info import UNQUOTED_REPLY_RELATION_KEY
from mindroom.matrix.inline_dollar_math import match_inline_dollar
from mindroom.matrix.ui_destination_links import is_mindroom_ui_href
from mindroom.matrix_content_keys import (
    EDIT_REPLACEMENT_ONLY_CONTENT_KEYS,
    SILENT_SCHEDULE_CLEARTEXT_KEY,
    SILENT_SCHEDULE_EVENT_TYPE,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    SUPPRESS_PUSH_KEY,
)
from mindroom.matrix_identifiers import valid_matrix_mxc_uri

__all__ = [
    "DRAFT_ONLY_WAKE_INSTRUCTION",
    "build_matrix_edit_content",
    "build_message_content",
    "build_reaction_content",
    "build_thread_relation",
    "markdown_fenced_code_ranges",
    "markdown_to_html",
    "opens_with_markdown_block",
    "silent_wake_extra_content",
    "wake_event_type",
]

DRAFT_ONLY_WAKE_INSTRUCTION = (
    "Draft-only wake: summarize the update and draft next steps for human confirmation. Do not take external action."
)

# Standard Matrix-safe HTML tags.
_GENERAL_FORMATTED_BODY_TAGS = frozenset(
    {
        "a",
        "b",
        "blockquote",
        "br",
        "caption",
        "code",
        "del",
        "details",
        "div",
        "em",
        "font",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "i",
        "img",
        "li",
        "ol",
        "p",
        "pre",
        "s",
        "section",
        "span",
        "strike",
        "strong",
        "sub",
        "summary",
        "sup",
        "table",
        "tbody",
        "td",
        "th",
        "thead",
        "tr",
        "u",
        "ul",
    },
)

_ALLOWED_FORMATTED_BODY_TAGS = _GENERAL_FORMATTED_BODY_TAGS
_BLOCK_FORMATTED_BODY_TAGS = frozenset(
    {
        "blockquote",
        "caption",
        "details",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "li",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "th",
        "thead",
        "tr",
        "ul",
    },
)
assert _BLOCK_FORMATTED_BODY_TAGS <= _ALLOWED_FORMATTED_BODY_TAGS
_ALLOWED_FORMATTED_BODY_ATTRIBUTES = {
    "a": frozenset({"class", "href", "id", "title"}),
    "code": frozenset({"class"}),
    "details": frozenset({"open"}),
    "font": frozenset({"color", "data-mx-bg-color", "data-mx-color"}),
    "hr": frozenset({"class"}),
    "img": frozenset({"alt", "height", "src", "title", "width"}),
    "li": frozenset({"class", "id"}),
    "ol": frozenset({"class", "start"}),
    "pre": frozenset({"class"}),
    "section": frozenset({"class"}),
    "span": frozenset({"data-mx-bg-color", "data-mx-color", "data-mx-maths", "data-mx-spoiler", "style"}),
    "sup": frozenset({"class"}),
}
_FOOTNOTE_ID_PATTERN = re.compile(r"fn(?:ref)?[0-9]+(?::[0-9]+)?")
_FOOTNOTE_TAG_CLASSES = {
    "a": "footnote-backref",
    "hr": "footnotes-sep",
    "li": "footnote-item",
    "ol": "footnotes-list",
    "section": "footnotes",
    "sup": "footnote-ref",
}
_VOID_FORMATTED_BODY_TAGS = frozenset({"br", "hr", "img"})
_URL_ATTRIBUTES = frozenset({"href", "src"})
_ALLOWED_URL_SCHEMES = frozenset({"", "http", "https", "mailto", "matrix", "mxc"})
# Links also keep the app links MindRoom Chat allows by default
# (`messageRendering.additionalAllowedUriSchemes`): Obsidian notes and Spark email backlinks.
_ALLOWED_HREF_SCHEMES = _ALLOWED_URL_SCHEMES | {"obsidian", "readdlespark"}
_ALLOWED_STYLE_PROPERTIES = frozenset(
    {
        "background",
        "background-color",
        "border",
        "border-bottom",
        "border-left",
        "border-right",
        "border-top",
        "color",
        "font-style",
        "font-weight",
        "text-decoration",
    },
)
_SAFE_STYLE_VALUE_PATTERN = re.compile(r"[#(),.%\s0-9A-Za-z-]+")
_HTML_FRAGMENT_OPENER_PATTERN = re.compile(r"<(?:!--|\?|![A-Za-z]|/?[A-Za-z])")
_HTML_LINE_PATTERN = re.compile(r"[^\r\n]+")
_RAW_HTML_TAG_LINE_START_PATTERN = re.compile(
    r"^([ ]{0,3})(</?([A-Za-z][A-Za-z0-9-]*)(?:\s[^<>]*)?/?>)",
)
_SUPPORTED_BLOCK_LINE_START_PATTERN = re.compile(
    rf"^[ ]{{0,3}}</?(?:{'|'.join(sorted(_BLOCK_FORMATTED_BODY_TAGS))})\b",
    re.IGNORECASE,
)
_SUPPORTED_BLOCK_END_TAG_PATTERN = re.compile(
    rf"</(?:{'|'.join(sorted(_BLOCK_FORMATTED_BODY_TAGS))})>\s*$",
    re.IGNORECASE,
)
_HR_BLOCK_TAG_PATTERN = re.compile(r"^[ ]{0,3}<hr\b[^<>]*/?>\s*$", re.IGNORECASE)
_FENCE_OPEN_PATTERN = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")


def _count_repeated_characters(text: str, start_index: int, character: str) -> int:
    end_index = start_index
    while end_index < len(text) and text[end_index] == character:
        end_index += 1
    return end_index - start_index


def _is_fence_closing_line(line: str, fence_character: str, opening_length: int) -> bool:
    stripped_line = line.lstrip(" ")
    if len(line) - len(stripped_line) > 3 or not stripped_line.startswith(fence_character):
        return False
    closing_length = _count_repeated_characters(stripped_line, 0, fence_character)
    if closing_length < opening_length:
        return False
    return stripped_line[closing_length:].strip() == ""


def _needs_block_html_boundary_after_line(line: str) -> bool:
    stripped_line = line.rstrip()
    if not stripped_line:
        return False
    if _HR_BLOCK_TAG_PATTERN.match(stripped_line):
        return True
    return (
        _SUPPORTED_BLOCK_LINE_START_PATTERN.match(stripped_line) is not None
        and _SUPPORTED_BLOCK_END_TAG_PATTERN.search(stripped_line) is not None
    )


def markdown_fenced_code_ranges(text: str) -> list[tuple[int, int]]:
    """Return source ranges occupied by Markdown fenced code blocks."""
    ranges: list[tuple[int, int]] = []
    fence_start: int | None = None
    fence_character: str | None = None
    opening_length = 0
    offset = 0
    for line in text.splitlines(keepends=True):
        if fence_character is None:
            fence_match = _FENCE_OPEN_PATTERN.match(line)
            if fence_match is not None and (fence_match.group(1)[0] == "~" or "`" not in line[fence_match.end() :]):
                fence_start = offset
                fence_character = fence_match.group(1)[0]
                opening_length = len(fence_match.group(1))
        elif _is_fence_closing_line(line, fence_character, opening_length):
            if fence_start is None:
                msg = "Fenced code range is missing its opening offset"
                raise RuntimeError(msg)
            ranges.append((fence_start, offset + len(line)))
            fence_start = None
            fence_character = None
            opening_length = 0
        offset += len(line)

    if fence_start is not None:
        ranges.append((fence_start, len(text)))
    return ranges


def _transform_markdown_outside_fenced_code(text: str, transform: Callable[[str], str]) -> str:
    """Apply a transform only to Markdown outside fenced code blocks."""
    transformed_parts: list[str] = []
    cursor = 0
    for fence_start, fence_end in markdown_fenced_code_ranges(text):
        prose = text[cursor:fence_start]
        if prose and _needs_block_html_boundary_after_line(prose.splitlines(keepends=True)[-1]):
            prose = f"{prose}\n" if prose.endswith("\n") else f"{prose}\n\n"
        transformed_parts.append(transform(prose))
        transformed_parts.append(text[fence_start:fence_end])
        cursor = fence_end
    transformed_parts.append(transform(text[cursor:]))
    return "".join(transformed_parts)


def _escape_html_block_openers_in_text(text: str) -> str:
    """Escape comment/declaration/PI openers that CommonMark treats as raw HTML blocks."""
    escaped_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        stripped_line = line.lstrip(" ")
        if len(line) - len(stripped_line) <= 3:
            if stripped_line.startswith(("<!--", "<!", "<?")):
                escaped_lines.append(line[: len(line) - len(stripped_line)] + escape(stripped_line))
                continue
            raw_tag_match = _RAW_HTML_TAG_LINE_START_PATTERN.match(line)
            if raw_tag_match is not None and raw_tag_match.group(3).lower() not in _ALLOWED_FORMATTED_BODY_TAGS:
                escaped_lines.append(raw_tag_match.group(1) + escape(line[len(raw_tag_match.group(1)) :]))
                continue
        escaped_lines.append(line)
    return "".join(escaped_lines)


def _escape_html_block_openers(text: str) -> str:
    return _transform_markdown_outside_fenced_code(text, _escape_html_block_openers_in_text)


def _sanitize_url_attribute(value: str, allowed_schemes: frozenset[str]) -> str | None:
    # TODO(ISSUE-084): split URL policy by tag and restrict img[src] to mxc:// only after the
    # formatted_body callers are audited for compatibility with existing content.
    candidate = unescape(value).strip()
    if not candidate:
        return None
    normalized = "".join(char for char in candidate if not char.isspace())
    if normalized.startswith(("#", "/", "//")):
        return candidate
    try:
        scheme = urlsplit(normalized).scheme.lower()
    except ValueError:
        return None
    if scheme in allowed_schemes:
        return candidate
    if not scheme and ":" not in normalized:
        return candidate
    return None


def _sanitize_style_attribute(value: str) -> str | None:
    sanitized_declarations: list[str] = []
    for declaration in value.split(";"):
        stripped_declaration = declaration.strip()
        if not stripped_declaration or ":" not in stripped_declaration:
            continue
        name, raw_style_value = stripped_declaration.split(":", 1)
        style_name = name.strip().lower()
        style_value = " ".join(raw_style_value.strip().split())
        if style_name not in _ALLOWED_STYLE_PROPERTIES or not style_value:
            continue
        lowered_style_value = style_value.lower()
        if "expression" in lowered_style_value or "url(" in lowered_style_value:
            continue
        if not _SAFE_STYLE_VALUE_PATTERN.fullmatch(style_value):
            continue
        sanitized_declarations.append(f"{style_name}: {style_value}")
    return "; ".join(sanitized_declarations) or None


def _normalize_input_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_supported_block_html_boundaries_in_text(text: str) -> str:
    """Insert the blank lines CommonMark needs after supported block HTML."""
    lines = text.splitlines(keepends=True)
    normalized_parts: list[str] = []
    for index, line in enumerate(lines):
        normalized_parts.append(line)
        if index == len(lines) - 1:
            continue
        stripped_line = line.rstrip()
        if not stripped_line:
            continue
        next_line = lines[index + 1]
        if not next_line.strip():
            continue
        # Only <hr> needs this special-case void-tag boundary fix because it is the
        # only allowed void tag that starts a CommonMark block HTML construct.
        if _needs_block_html_boundary_after_line(line):
            normalized_parts.append("\n")
    return "".join(normalized_parts)


def _normalize_supported_block_html_boundaries(text: str) -> str:
    return _transform_markdown_outside_fenced_code(text, _normalize_supported_block_html_boundaries_in_text)


def _escape_unterminated_html_fragment(line_match: re.Match[str]) -> str:
    """Escape a line from its first tag opener that no later ``>`` closes."""
    line = line_match.group(0)
    # Openers before the line's last ``>`` are closed by it, so search only after it.
    opener = _HTML_FRAGMENT_OPENER_PATTERN.search(line, line.rfind(">") + 1)
    if opener is None:
        return line
    return line[: opener.start()] + escape(line[opener.start() :])


def _escape_unterminated_html_fragments(html_text: str) -> str:
    """Escape malformed tag-like fragments so HTMLParser preserves them as text."""
    return _HTML_LINE_PATTERN.sub(_escape_unterminated_html_fragment, html_text)


# HTML rendered from Markdown never keeps an <img> no client can load; explicit or relayed formatted_body is not checked.
def _image_not_sent_note(attrs: list[tuple[str, str | None]]) -> str | None:
    """Return the text replacing an ``<img>`` whose first ``src`` no client can load, or None to keep it."""
    src = unescape(next((value or "" for name, value in attrs if name == "src"), "")).strip()  # the src as emitted
    web_src = f"https:{src}" if src.startswith("//") else src  # a scheme-relative src loads like https
    try:
        parts = urlsplit(web_src)
        web = parts.scheme.lower() in {"http", "https"} and bool(parts.hostname) and parts.port != -1  # port may raise
    except ValueError:
        web = False
    authority = re.split(r"[/?#]", web_src.partition("://")[2])[0]  # raw, since urlsplit drops tabs and newlines
    if (web and not any(char.isspace() for char in authority)) or valid_matrix_mxc_uri(src):
        return None
    alt = next((value for name, value in attrs if name == "alt" and value), "image")
    return escape(f"⚠️ Image not sent: {alt} (no uploaded file)")


def _sanitize_attribute_value(tag_name: str, attr_name: str, attr_value: str) -> str | None:
    if attr_name in _URL_ATTRIBUTES:
        if tag_name == "a" and attr_name == "href" and is_mindroom_ui_href(attr_value):
            return attr_value
        allowed_schemes = _ALLOWED_HREF_SCHEMES if attr_name == "href" else _ALLOWED_URL_SCHEMES
        return _sanitize_url_attribute(attr_value, allowed_schemes)
    if attr_name == "style":
        return _sanitize_style_attribute(attr_value)
    if attr_name == "id":
        return attr_value if _FOOTNOTE_ID_PATTERN.fullmatch(attr_value) else None
    if attr_name == "class" and (allowed_class := _FOOTNOTE_TAG_CLASSES.get(tag_name)) is not None:
        return attr_value if attr_value == allowed_class else None
    return attr_value


def _format_sanitized_attributes(tag_name: str, attrs: list[tuple[str, str | None]]) -> str:
    allowed_attributes = _ALLOWED_FORMATTED_BODY_ATTRIBUTES.get(tag_name, frozenset())
    sanitized_attributes: list[str] = []
    seen: set[str] = set()  # an img keeps only its first src, the one checked
    for attr_name, attr_value in attrs:
        normalized_attr_name = attr_name.lower()
        if normalized_attr_name not in allowed_attributes or normalized_attr_name in seen:
            continue
        if tag_name == "img" and normalized_attr_name == "src":
            seen.add("src")
        if normalized_attr_name == "open":
            sanitized_attributes.append(" open")
            continue
        if attr_value is None:
            if normalized_attr_name == "data-mx-spoiler":
                sanitized_attributes.append(" data-mx-spoiler")
            continue
        sanitized_value = _sanitize_attribute_value(tag_name, normalized_attr_name, attr_value)
        if sanitized_value is None:
            continue
        sanitized_attributes.append(f' {normalized_attr_name}="{escape(sanitized_value, quote=True)}"')
    return "".join(sanitized_attributes)


class _FormattedBodyHtmlSanitizer(HTMLParser):
    """Strip unsafe attributes and escape unsupported tags in rendered HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []

    def get_html(self) -> str:
        return "".join(self._parts)

    def set_cdata_mode(self, elem: str, *, escapable: bool = False) -> None:
        """Parse on after a raw ``<title>``, ``<script>`` and the like, which it escapes as any disallowed tag.

        ``HTMLParser`` would read all text after one as raw text, escaping the rest of the message.
        """
        del elem, escapable

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized_tag = tag.lower()
        starttag_text = self.get_starttag_text() or ""
        if normalized_tag not in _ALLOWED_FORMATTED_BODY_TAGS:
            self._parts.append(escape(starttag_text))
            return
        if normalized_tag == "img" and (note := _image_not_sent_note(attrs)) is not None:
            self._parts.append(note)
            return
        self._parts.append(f"<{normalized_tag}{_format_sanitized_attributes(normalized_tag, attrs)}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized_tag = tag.lower()
        starttag_text = self.get_starttag_text() or ""
        if normalized_tag not in _ALLOWED_FORMATTED_BODY_TAGS:
            self._parts.append(escape(starttag_text))
            return
        if normalized_tag in _VOID_FORMATTED_BODY_TAGS:
            self.handle_starttag(tag, attrs)
            return
        self._parts.append(
            f"<{normalized_tag}{_format_sanitized_attributes(normalized_tag, attrs)}></{normalized_tag}>",
        )

    def handle_endtag(self, tag: str) -> None:
        normalized_tag = tag.lower()
        if normalized_tag not in _ALLOWED_FORMATTED_BODY_TAGS:
            self._parts.append(escape(f"</{normalized_tag}>"))
            return
        self._parts.append(f"</{normalized_tag}>")

    def handle_data(self, data: str) -> None:
        self._parts.append(escape(data))

    def handle_entityref(self, name: str) -> None:
        self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._parts.append(f"&#{name};")

    def handle_comment(self, data: str) -> None:
        self._parts.append(escape(f"<!--{data}-->"))

    def handle_decl(self, decl: str) -> None:
        self._parts.append(escape(f"<!{decl}>"))

    def handle_pi(self, data: str) -> None:
        self._parts.append(escape(f"<?{data}>"))

    def unknown_decl(self, data: str) -> None:
        # HTMLParser strips the trailing "]]>" from CDATA payloads passed here.
        self._parts.append(escape(f"<![{data}]]>"))


def _sanitize_formatted_body_html(html_text: str) -> str:
    sanitizer = _FormattedBodyHtmlSanitizer()
    sanitizer.feed(_escape_unterminated_html_fragments(html_text))
    sanitizer.close()
    return sanitizer.get_html()


_HIGHLIGHT_FORMATTER = HtmlFormatter(noclasses=True, nowrap=True)


def _highlight(code: str, lang: str, _attrs: str) -> str:
    """Pygments syntax-highlight callback for markdown-it-py."""
    if not lang:
        return ""
    try:
        lexer = get_lexer_by_name(lang)
    except ClassNotFound:
        return ""
    return highlight(code, lexer, _HIGHLIGHT_FORMATTER)


def _parse_math_inline(state: StateInline, silent: bool) -> bool:
    match = match_inline_dollar(state.src, state.pos, state.posMax)
    if match is None:
        return False
    end, content = match
    if not silent:
        token = state.push("math_inline", "math", 0)
        token.content = content
        token.markup = "$"
    state.pos = end
    return True


def _render_preserved_math_inline(
    _self: object,
    tokens: list[Token],
    idx: int,
    _options: object,
    _env: object,
) -> str:
    return escape(f"${tokens[idx].content}$")


def _render_preserved_math_block(
    _self: object,
    tokens: list[Token],
    idx: int,
    _options: object,
    _env: object,
) -> str:
    content = f"$$\n{tokens[idx].content.strip()}\n$$"
    return f"<div>{escape(content)}</div>\n"


def _decline_line_at_end_of_input(rule: Callable[[StateBlock, int, int, bool], bool]) -> Callable[..., bool]:
    """Return the block rule declining a line that starts at the end of the input instead of indexing past it."""

    def guarded_rule(state: StateBlock, start_line: int, end_line: int, silent: bool) -> bool:
        if state.bMarks[start_line] + state.tShift[start_line] >= len(state.src):
            return False
        return rule(state, start_line, end_line, silent)

    return guarded_rule


def _track_duplicate_footnote_definitions(
    rule: Callable[[StateBlock, int, int, bool], bool],
) -> Callable[[StateBlock, int, int, bool], bool]:
    """Flag duplicate footnote definitions in ``state.env`` using markdown-it's own ``footnote_def`` parse."""

    def guarded_rule(state: StateBlock, start_line: int, end_line: int, silent: bool) -> bool:
        if silent:
            return rule(state, start_line, end_line, silent)
        existing_refs = set(state.env.get("footnotes", {}).get("refs", ()))
        token_index = len(state.tokens)
        matched = rule(state, start_line, end_line, silent)
        if matched and token_index < len(state.tokens):
            label = state.tokens[token_index].meta.get("label")
            if isinstance(label, str) and f":{label}" in existing_refs:
                state.env["_has_duplicate_footnote_defs"] = True
        return matched

    return guarded_rule


def _decline_footnote_definition_as_reference(
    state: StateBlock,
    start_line: int,
    end_line: int,
    silent: bool,
) -> bool:
    """Keep footnote definitions visible instead of letting CommonMark consume ``[^1]: Source`` as a link reference."""
    pos = state.bMarks[start_line] + state.tShift[start_line]
    if pos >= len(state.src) or state.src.startswith("[^", pos):
        return False
    return reference(state, start_line, end_line, silent)


def _build_markdown_renderer(*, enable_footnotes: bool = True) -> MarkdownIt:
    renderer = MarkdownIt("commonmark", {"breaks": True, "highlight": _highlight})
    renderer.enable("table")
    renderer.enable("strikethrough")
    # markdown-it-py <=4.2.0 raises IndexError when a quoted table ends on a bare ">" with no newline after it,
    # as a streamed reply often does: the table runs these rules on that empty last line and they index past the input.
    # Upstream issue: https://github.com/executablebooks/markdown-it-py/issues/415
    # Upstream PR (merged, unreleased): https://github.com/executablebooks/markdown-it-py/pull/416
    # Remove when the pinned markdown-it-py release includes that PR.
    # Replacing a rule resets the chains it may end, so they are passed again as markdown-it-py registers them.
    for name, rule in (("html_block", html_block), ("heading", heading)):
        renderer.block.ruler.at(
            name,
            _decline_line_at_end_of_input(rule),
            {"alt": ["paragraph", "reference", "blockquote"]},
        )
    renderer.use(
        dollarmath_plugin,
        allow_labels=False,
        allow_space=False,
        allow_digits=False,
    )
    renderer.inline.ruler.at("math_inline", _parse_math_inline)
    renderer.add_render_rule("math_inline", _render_preserved_math_inline)
    renderer.add_render_rule("math_block", _render_preserved_math_block)
    if enable_footnotes:
        renderer.use(
            footnote_plugin,
            inline=False,
            move_to_end=True,
            always_match_refs=False,
        )
        renderer.block.ruler.at(
            "footnote_def",
            _track_duplicate_footnote_definitions(footnote_def),
            {"alt": ["paragraph", "reference"]},
        )
    else:
        renderer.block.ruler.at("reference", _decline_footnote_definition_as_reference)
    return renderer


_MARKDOWN_RENDERER = _build_markdown_renderer()
_MARKDOWN_RENDERER_WITHOUT_FOOTNOTES = _build_markdown_renderer(enable_footnotes=False)


def markdown_to_html(text: str, *, enable_footnotes: bool = True) -> str:
    """Convert markdown text to HTML for Matrix formatted messages.

    Uses markdown-it-py with ``breaks=True`` (replaces ``nl2br`` — newlines
    become ``<br>`` inside paragraphs) and GFM table + strikethrough rules.
    Unlike the old ``markdown`` library, tables parse correctly even without a
    blank line before them.
    """
    normalized_input = _normalize_input_line_endings(text)
    escaped_text = _escape_html_block_openers(normalized_input)
    normalized_text = _normalize_supported_block_html_boundaries(escaped_text)
    if enable_footnotes:
        env: dict[str, Any] = {}
        html_text: str = _MARKDOWN_RENDERER.render(normalized_text, env)
        if env.get("_has_duplicate_footnote_defs"):
            html_text = _MARKDOWN_RENDERER_WITHOUT_FOOTNOTES.render(normalized_text)
    else:
        html_text = _MARKDOWN_RENDERER_WITHOUT_FOOTNOTES.render(normalized_text)
    return _sanitize_formatted_body_html(html_text)


def opens_with_markdown_block(text: str) -> bool:
    """Return whether markdown text opens with a block that only renders at the start of a line.

    Tables, headings, lists, quotes, code fences, rules, and footnote definitions qualify; a paragraph does not.
    Only the first two lines are parsed, which keeps per-chunk streaming renders cheap and still decides a table or one-line setext heading.
    """
    env: dict[str, Any] = {}
    tokens = _MARKDOWN_RENDERER.parse("\n".join(text.lstrip().split("\n", 2)[:2]), env)
    if not tokens:
        return bool(env.get("footnotes", {}).get("refs"))
    if tokens[0].type != "paragraph_open":
        return True
    return bool(tokens[0].map and tokens[0].map[0] > 0)


def build_thread_relation(
    thread_event_id: str,
    reply_to_event_id: str | None = None,
    latest_thread_event_id: str | None = None,
) -> dict[str, Any]:
    """Build the m.relates_to structure for thread messages per MSC3440.

    Args:
        thread_event_id: The thread root event ID
        reply_to_event_id: Optional event ID for genuine replies within thread
        latest_thread_event_id: Latest event in thread (required for fallback if no reply_to)

    Returns:
        The m.relates_to structure for the message content

    """
    if reply_to_event_id:
        # Genuine reply to a specific message in the thread
        return {
            "rel_type": "m.thread",
            "event_id": thread_event_id,
            "is_falling_back": False,
            "m.in_reply_to": {"event_id": reply_to_event_id},
        }
    # Fallback: continuing thread without specific reply
    # Per MSC3440, should point to latest message in thread for backwards compatibility
    assert latest_thread_event_id is not None, "latest_thread_event_id is required for thread fallback"
    return {
        "rel_type": "m.thread",
        "event_id": thread_event_id,
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": latest_thread_event_id},
    }


def build_matrix_edit_content(event_id: str, new_content: Mapping[str, Any]) -> dict[str, Any]:
    """Wrap replacement content in one Matrix ``m.replace`` edit envelope."""
    replacement_content = dict(new_content)
    replacement_content.pop("m.relates_to", None)
    outer_content = {k: v for k, v in replacement_content.items() if k not in EDIT_REPLACEMENT_ONLY_CONTENT_KEYS}
    return {
        **outer_content,
        "m.new_content": replacement_content,
        "m.relates_to": {"rel_type": "m.replace", "event_id": event_id},
    }


def build_reaction_content(event_id: str, key: str) -> dict[str, Any]:
    """Build a Matrix ``m.reaction`` annotation content payload."""
    return {
        "m.relates_to": {
            "rel_type": "m.annotation",
            "event_id": event_id,
            "key": key,
        },
    }


def wake_event_type(*, silent: bool) -> str:
    """Return the Matrix event type used for a scheduled or trigger wake."""
    return SILENT_SCHEDULE_EVENT_TYPE if silent else "m.room.message"


def silent_wake_extra_content(task_id: str, description: str, thread_event_id: str | None) -> dict[str, Any]:
    """Build hidden wake metadata, referencing a thread without counting as one of its replies."""
    content: dict[str, Any] = {
        SUPPRESS_PUSH_KEY: True,
        SILENT_SCHEDULE_CLEARTEXT_KEY: True,
        SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": task_id, "description": description[:200]},
    }
    if thread_event_id is not None:
        content["m.relates_to"] = {"rel_type": "m.reference", "event_id": thread_event_id}
    return content


def build_message_content(
    body: str,
    formatted_body: str | None = None,
    mentioned_user_ids: list[str] | None = None,
    thread_event_id: str | None = None,
    reply_to_event_id: str | None = None,
    latest_thread_event_id: str | None = None,
    extra_content: dict[str, Any] | None = None,
    *,
    plain_text: bool = False,
) -> dict[str, Any]:
    """Build a complete Matrix message content dictionary.

    This handles all the Matrix protocol requirements for messages including:
    - Basic message structure
    - HTML formatting
    - User mentions
    - Thread relations (MSC3440 compliant)
    - Reply relations

    Args:
        body: The plain text message body
        formatted_body: Optional HTML formatted body (if not provided, converts from markdown)
        mentioned_user_ids: Optional list of Matrix user IDs to mention
        thread_event_id: Optional thread root event ID
        reply_to_event_id: Optional event ID to reply to
        latest_thread_event_id: Optional latest event in thread (for MSC3440 fallback)
        extra_content: Optional extra content fields to merge into the message
        plain_text: Omit the formatted HTML body

    Returns:
        Complete content dictionary ready for room_send

    """
    content: dict[str, Any] = {"msgtype": "m.text", "body": body}
    if not plain_text:
        content.update(format="org.matrix.custom.html", formatted_body=formatted_body or markdown_to_html(body))

    # Add mentions if any
    if mentioned_user_ids:
        content["m.mentions"] = {"user_ids": mentioned_user_ids}

    # Add thread/reply relationship if specified
    if thread_event_id:
        content["m.relates_to"] = build_thread_relation(
            thread_event_id=thread_event_id,
            reply_to_event_id=reply_to_event_id,
            latest_thread_event_id=latest_thread_event_id,
        )
    elif reply_to_event_id:
        content["m.relates_to"] = {UNQUOTED_REPLY_RELATION_KEY: {"event_id": reply_to_event_id}}

    if extra_content:
        content.update(extra_content)

    return content
