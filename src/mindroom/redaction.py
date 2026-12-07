"""Centralized credential redaction for logs and audit records."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import BaseModel

from mindroom.constants import REDACTION_LOOKAHEAD_CHARS, REDACTION_MAX_TEXT_INPUT_CHARS

if TYPE_CHECKING:
    from urllib.parse import ParseResult

REDACTED = "***redacted***"
REDACTION_FAILED = "[redaction failed]"
__all__ = [
    "MAX_CANONICAL_JSON_INTEGER",
    "REDACTED",
    "REDACTION_FAILED",
    "REPORT_VIEW_LINK_SEGMENT",
    "URL_PATTERN",
    "nests_beyond_redaction_depth",
    "redact_config_text",
    "redact_document_text",
    "redact_issued_tokens",
    "redact_log_event",
    "redact_private_keys",
    "redact_sensitive_data",
    "redact_sensitive_text",
    "redact_url_credentials",
    "truncate_review_text",
]
_TRUNCATED = "... [truncated]"
_MAX_LOG_COLLECTION_ITEMS = 100
_MAX_DEPTH = 32
REPORT_VIEW_LINK_SEGMENT = re.compile(r"~(\d{1,12})\.([0-9a-f]{64})")
# Any scheme, not just the web ones. Userinfo credentials are a property of the
# URI grammar rather than of HTTP, and the schemes that carry the most damaging
# ones here are database URLs: `postgresql://user:password@host/db` reaches logs
# and audit records through exactly the same paths an API URL does.
# Start once per scheme-character run, avoiding quadratic suffix rescans.
# Preserve leading non-letters while still redacting embedded URLs such as
# ``123https://user:password@host`` that the unanchored scan recognized.
URL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9+.-])(?P<prefix>[0-9+.-]*+)"
    r"(?P<url>[A-Za-z][A-Za-z0-9+.-]*+://[^\s'\"<>]+)",
)
_BEARER_TOKEN_PATTERN = re.compile(
    r"(?P<prefix>(?:authorization(?:\s+header)?(?:\s*:)?\s+)?bearer(?:\s+token)?\s+)"
    r"(?P<token>[A-Za-z0-9._~+/=-]+)",
    re.IGNORECASE,
)
_API_KEY_MESSAGE_PATTERN = re.compile(
    r"(?P<prefix>(?:(?:incorrect|invalid)\s+api\s+key(?:\s+provided)?|api\s+key(?:\s+provided)?)"
    r"(?::\s*|\s+))(?P<token>[A-Za-z0-9._~+/=-]+)",
    re.IGNORECASE,
)
_ASSIGNMENT_PREFIX_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?P<open>[\"']?)(?P<key>[A-Za-z0-9_.-]++)(?P<close>[\"']?)[^\S\r\n]*+(?P<sep>:|=(?!=))[^\S\r\n]*+",
    re.IGNORECASE,
)
_NEXT_ASSIGNMENT_PATTERN = re.compile(
    r"(?<!\s)[^\S\r\n]++(?:and[^\S\r\n]++)?"
    r"[\"']?[A-Za-z0-9_.-]++[\"']?[^\S\r\n]*+(?::|=(?!=))",
    re.IGNORECASE,
)
_ASSIGNMENT_VALUE_TERMINATOR_PATTERN = re.compile(r"[\r\n,&)\]}\"']")
_YAML_LINE_BREAKS = "\r\n\x85\u2028\u2029"
# YAML's literal/folded indicators can include indentation, chomping, and a trailing comment.
_YAML_BLOCK_SCALAR_INDICATOR = re.compile(
    rf"[|>](?:[1-9][+-]?|[+-][1-9]?)?[ \t]*+(?=#|[{_YAML_LINE_BREAKS}]|\Z)",
)
# These patterns are matched at the known value position, never searched for within a value.
_YAML_QUOTED_SCALAR = re.compile(
    rf"(?:'[^'{_YAML_LINE_BREAKS}]*+'|\"(?:[^\"\\{_YAML_LINE_BREAKS}]|\\[^{_YAML_LINE_BREAKS}])*+\")"
    rf"(?=[ \t]*+(?:[{_YAML_LINE_BREAKS},\]}}]|\Z|(?<=[ \t])#))",
)
_YAML_ANCHOR = re.compile(r"&[A-Za-z0-9_.-]++")
# In particular, '&' in a shorthand tag is part of the token, not a shell/query separator.
_YAML_TAG = re.compile(r"!(?:[A-Za-z0-9_.-]*+!)?(?:[A-Za-z0-9_./:+?=$@~&;()*-]|%[0-9A-Fa-f]{2})++")
_YAML_PROPERTY_GAP = re.compile(r"[ \t]*+")
_YAML_TAG_LINE_END = re.compile(rf"(?:[ \t]++#[^{_YAML_LINE_BREAKS}]*+)?[ \t]*+[{_YAML_LINE_BREAKS}]")
# Search forward for content lines, retaining the indentation and skipping blank lines and comments.
_YAML_CONTENT_LINE = re.compile(rf"(?<=[{_YAML_LINE_BREAKS}])[ \t]*+[^ \t#{_YAML_LINE_BREAKS}]")
_FENCE = r"`{3,}+|~{3,}+"
_YAML_BLOCK_BOUNDARY = re.compile(
    rf"(?P<indent>[ \t]*+)(?:(?P<marker>---|\.\.\.)(?=[ \t{_YAML_LINE_BREAKS}]|\Z)"
    rf"|(?P<fence>{_FENCE})[ \t]*+(?=[{_YAML_LINE_BREAKS}]|\Z)"
    rf"|(?:[A-Za-z0-9_.-]++|'[^'{_YAML_LINE_BREAKS}]*+'|\"[^\"\\{_YAML_LINE_BREAKS}]*+\")"
    rf":(?=[ \t{_YAML_LINE_BREAKS}]|\Z))",
)
# Only track enough preceding context to reject a presumed block boundary inside a flow collection.
_YAML_CONTEXT_TOKEN = re.compile(
    rf"(?:\A|(?<=[{_YAML_LINE_BREAKS}]))(?P<fence>{_FENCE})"
    rf"|(?<![^ \t{_YAML_LINE_BREAKS}])#|\\[\\\"]|''|[\[\]{{}}'\"]",
)
_YAML_LINE_TAIL = re.compile(rf"[^{_YAML_LINE_BREAKS}]*+")
# A quoted value runs to its closing quote on its line; a backslash escapes the next character, a line break included.
_QUOTED_VALUE_PATTERNS = {
    quote: re.compile(rf"{quote}(?P<body>(?:[^{quote}\\\r\n]|\\(?:\r\n|[\s\S]))*+)(?P<close>{quote})?")
    for quote in ("'", '"')
}
# One command and its arguments run to a line break or a shell operator outside quotes; a backslash continues them.
_COMMAND_PATTERN = re.compile(
    r"(?:'[^'\r\n]*+'?|\"(?:[^\"\\\r\n]|\\(?:\r\n|[\s\S]))*+\"?|[^\\\r\n;&|(`'\"]|\\(?:\r\n|[\s\S]))++",
)
# Programs that take a password as an option: curl takes `user:password` after `-u` or `--user`, and mysql and its
# tools take one attached to `-p`, as in `-p'password'` or `-ppassword`. Other programs use those options for other
# things, such as `docker run --user 1000:0` or `mkdir -pv`.
_PASSWORD_PROGRAM_PATTERN = re.compile(r"(?<!\S)(?:\S*/)?(?:(?P<curl>curl)|(?:mysql|mariadb)[a-z-]*+)(?!\S)")
# A shell word: unquoted characters, each one a backslash escapes on its line, and quoted parts, as in `-p'a'"b"`.
_SHELL_WORD = r"(?:[^\s\"'\\;|&<>]|\\[^\r\n]|'[^']*+'?|\"(?:[^\"\\]|\\[\s\S])*+\"?)++"
_SHELL_WORD_PATTERN = re.compile(_SHELL_WORD)
_LEADING_WHITESPACE_PATTERN = re.compile(r"\s*+")
# The space between two arguments of a command, which a backslash line break may continue, and the arguments up to a
# shell operator or the end of the line.
_ARGUMENT_GAP = r"(?:[^\S\r\n]|\\\r?\n)"
_ARGUMENT_GAP_PATTERN = re.compile(rf"{_ARGUMENT_GAP}*+")
_ARGUMENTS_PATTERN = re.compile(rf"{_SHELL_WORD}(?:{_ARGUMENT_GAP}++{_SHELL_WORD})*+")
# curl's `user:password` is one shell word, whose part after the first colon is the password.
_CURL_USER_OPTION_PATTERN = re.compile(rf"(?<!\S)(?:-u|--user(?=[=\s]))(?:=|{_ARGUMENT_GAP}*+)(?P<word>{_SHELL_WORD})")
_MYSQL_PASSWORD_OPTION_PATTERN = re.compile(rf"(?<!\S)-p(?P<token>{_SHELL_WORD})")
# Words that run the word after them as a program, as in `sudo mysql`.
_COMMAND_PREFIX_WORDS = frozenset(
    {"command", "do", "elif", "else", "env", "exec", "if", "nohup", "sudo", "then", "time", "until", "while", "xargs"},
)
# A PEM private key from its BEGIN line through the matching END line, or to the end of the text without one, so a key
# cut off by a length bound or a mismatched END line never leaves its body behind. Certificates are public and stay.
_PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN (?P<label>[A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?)-----.*?(?:(?P<end>-----END (?P=label)-----)|\Z)",
    re.DOTALL | re.IGNORECASE,
)
# An egress broker token: `mrb1.`, a base64url claims payload (the smallest the broker mints is over 200 characters),
# and a 43-character HMAC-SHA256, so dotted names such as `mrb1.example.com` stay visible.
_BROKER_TOKEN_PATTERN = r"mrb1\.[A-Za-z0-9_-]{100,}+\.[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])"  # noqa: S105
_CLI_TOKEN_PATTERN = r"(?:mrcli_[A-Za-z0-9_-]{32,}+|mrwin_[A-Za-z0-9_-]{24,}+)"  # noqa: S105
_ISSUED_TOKEN_RE = re.compile(rf"{_CLI_TOKEN_PATTERN}|{_BROKER_TOKEN_PATTERN}")
_TOKEN_LIKE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?P<token>("
    r"(?:sk|pk)-[A-Za-z0-9._-]+"
    r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9._-]+"
    r"|xox[baprs]-[A-Za-z0-9-]+"
    r"|gh(?:p|o|u|s|r)_[A-Za-z0-9_]+"
    r"|github_pat_[A-Za-z0-9_]+"
    r"|AIza[0-9A-Za-z_-]+"
    r"))(?![A-Za-z0-9])",
)
_TOKEN_LIKE_MARKERS = (
    "sk-",
    "pk-",
    "sk_live_",
    "sk_test_",
    "pk_live_",
    "pk_test_",
    "rk_live_",
    "rk_test_",
    "xoxb-",
    "xoxa-",
    "xoxp-",
    "xoxr-",
    "xoxs-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "AIza",
)
# Reviewer-facing copies hide only credentials in known token formats with realistic lengths, so hosts,
# paths, and short names such as `sk-deploy.sh` stay visible; a token may end a sentence but not a file
# name or host. Every hidden span is letters, digits, and `._-`; possessive quantifiers and the lookbehind
# keep matching linear on long runs of token characters.
_REVIEW_TOKEN_PATTERN = re.compile(
    r"(?P<token>(?<![A-Za-z0-9_-])(?:"
    r"(?:sk|pk)-[A-Za-z0-9_-]{16,}+"
    r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}+"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}+"
    r"|gh[pousr]_[A-Za-z0-9]{30,}+"
    r"|github_pat_[A-Za-z0-9_]{30,}+"
    r"|AIza[0-9A-Za-z_-]{30,}+"
    r"|eyJ[A-Za-z0-9_-]{8,}+\.eyJ[A-Za-z0-9_-]{8,}+\.[A-Za-z0-9_-]*+"
    rf"|{_BROKER_TOKEN_PATTERN}"
    rf")(?![A-Za-z0-9_-]|\.[A-Za-z0-9_-])|{_CLI_TOKEN_PATTERN})",
)
# Only the `sk-` and `pk-` prefixes also start ordinary kebab-case names such as pod, image, or branch
# names; a generated key has a long run mixing character classes, so those names stay visible.
_KEBAB_PREFIXES = ("sk-", "pk-")
_RANDOM_RUN_PATTERN = re.compile(r"[A-Za-z0-9]{12,}")
# Config prose says "ask for the API key before calling", "bearer JWT", or "keep the API key server-side";
# the word a log pattern takes for a token there is letters, possibly hyphen-joined and ending a sentence.
_ORDINARY_WORD_PATTERN = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*\.?")
# Docs and tool results say "an API key or a connected account" and "a bearer token with each request". Outside
# config, only a lowercase or capitalized word after the bare phrase stays: a mixed-case run of letters can be a
# generated token, and a colon, an Authorization header, or "invalid"/"provided" labels the next word a credential.
_PROSE_WORD_PATTERN = re.compile(r"[A-Z]?[a-z]+(?:-[a-z]+)*\.?")
_BARE_CREDENTIAL_PHRASE_PATTERN = re.compile(r"(?:api\s+key|bearer(?:\s+token)?)\s+", re.IGNORECASE)
# GitHub Actions grants a job's OIDC token with `id-token: write`, so one of these words names a permission, alone
# or before a YAML comment or the end of a Markdown code span.
_ID_TOKEN_PERMISSION_PATTERN = re.compile(r"(?:none|read|write)(?=\s*(?:#|`|$))", re.IGNORECASE)
# Unpaired surrogates survive JSON parsing but cannot be encoded as UTF-8 or displayed.
_LONE_SURROGATE_PATTERN = re.compile("[\ud800-\udfff]")
_GRAPH_SHARE_ID_PATTERN = re.compile(r"/shares/[^/]+")
_PLACEHOLDER_OPEN = "\u27e6"
_PLACEHOLDER_CLOSE = "\u27e7"
# Matrix canonical JSON, required for unencrypted room events, rejects floats and integers outside this range.
MAX_CANONICAL_JSON_INTEGER = 2**53 - 1
_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "api_key",
        "api_token",
        "authentication_info",
        "authorization",
        "auth_token",
        "bearer_token",
        "client_secret",
        "cookie",
        "id_token",
        "mindroom_agent_cli_token",
        "mindroom_agent_cli_window",
        "password",
        "refresh_token",
        "secret",
        "security_token",
        "session_token",
        "set_cookie",
        "token",
        "www_authenticate",
        "x_token",
    },
)
_OAUTH_QUERY_KEYS: frozenset[str] = frozenset({"code", "state"})
_URL_QUERY_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "aws_access_key_id",
        "awsaccesskeyid",
        "google_access_id",
        "googleaccessid",
        "sig",
        "signature",
        "tempauth",
        "x_amz_credential",
        "x_amz_security_token",
        "x_amz_signature",
        "x_goog_credential",
        "x_goog_signature",
    },
)
_QUERY_CONTAINER_KEYS: frozenset[str] = frozenset({"query", "query_params", "query_string", "callback_query"})
_SECRET_KEYS_SORTED = tuple(sorted(_SECRET_KEYS, key=len, reverse=True))
_SECRET_KEY_VARIANTS: tuple[tuple[str, str, tuple[str, ...]], ...] = tuple(
    (key, key.replace("_", ""), tuple(key.split("_"))) for key in _SECRET_KEYS_SORTED
)
_SECRET_CONTAINER_KEYS: frozenset[str] = frozenset(
    {
        "access_tokens",
        "api_keys",
        "api_tokens",
        "auth_tokens",
        "client_secrets",
        "credentials",
        "id_tokens",
        "oauth_tokens",
        "passwords",
        "refresh_tokens",
        "secrets",
        "session_tokens",
        "tokens",
    },
)
_CONTEXT_SECRET_LABEL_KEYS: frozenset[str] = frozenset(
    {
        "header",
        "key",
        "name",
    },
)
_CONTEXT_SECRET_VALUE_KEYS: frozenset[str] = frozenset(
    {
        "default",
        "raw_value",
        "secret_value",
        "value",
    },
)
_WHITESPACE_PATTERN = re.compile(r"\s")
_LAST_WORD_PATTERN = re.compile(r"(?<!\S)\S*+\Z")

type _RedactedValue = None | bool | int | float | str | list["_RedactedValue"] | dict[str, "_RedactedValue"]


def _safe_str(value: object) -> str:
    try:
        return str(value)
    except BaseException:
        return f"<unrepresentable: {type(value).__name__}>"


def _safe_repr(value: object) -> str:
    try:
        return repr(value)
    except BaseException:
        return f"<unrepresentable: {type(value).__name__}>"


_ACRONYM_BOUNDARY_PATTERN = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_CAMEL_BOUNDARY_PATTERN = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALPHANUMERIC_RUN_PATTERN = re.compile(r"[^a-z0-9]+")

# Structured logs repeat a small set of keys at very high frequency, so classifying
# each distinct key once and reusing the result removes the dominant per-event cost.
# The cache is bounded on both axes: entry count, and the key length allowed in.
# Oversized keys bypass it entirely rather than evicting real keys or pinning
# arbitrarily large strings in memory.
_KEY_CLASSIFICATION_CACHE_SIZE = 4096
_MAX_CACHED_KEY_LENGTH = 256


@dataclass(frozen=True, slots=True)
class _KeyClassification:
    """Every redaction decision that depends only on one key's normalized spelling."""

    normalized: str
    is_secret: bool
    is_secret_container: bool
    is_secret_container_suffix: bool
    is_query_container: bool
    is_redacted_query: bool
    is_context_secret_label: bool
    is_context_secret_value: bool


def _normalize_key_text(key: str) -> str:
    """Return the canonical snake_case spelling of one key."""
    collapsed = _ACRONYM_BOUNDARY_PATTERN.sub("_", key.strip())
    collapsed = _CAMEL_BOUNDARY_PATTERN.sub(r"\1_\2", collapsed)
    return _NON_ALPHANUMERIC_RUN_PATTERN.sub("_", collapsed.lower()).strip("_")


def _normalized_key_is_secret(normalized: str) -> bool:
    parts = tuple(part for part in normalized.split("_") if part)
    compact = normalized.replace("_", "")
    for key, compact_key, key_parts in _SECRET_KEY_VARIANTS:
        if key == "token":
            if normalized == key or compact == compact_key:
                return True
            continue
        if (
            normalized == key
            or normalized.endswith(f"_{key}")
            or compact == compact_key
            or compact.endswith(compact_key)
        ):
            return True
        for start in range(len(parts) - len(key_parts) + 1):
            if parts[start : start + len(key_parts)] == key_parts:
                return True
    return False


def _classify_key_text(key: str) -> _KeyClassification:
    """Resolve every key-derived redaction predicate in one pass."""
    normalized = _normalize_key_text(key)
    is_secret = _normalized_key_is_secret(normalized)
    is_container_suffix = normalized not in _SECRET_CONTAINER_KEYS and any(
        container_key != "tokens" and normalized.endswith(f"_{container_key}")
        for container_key in _SECRET_CONTAINER_KEYS
    )
    return _KeyClassification(
        normalized=normalized,
        is_secret=is_secret,
        is_secret_container=normalized in _SECRET_CONTAINER_KEYS or is_container_suffix,
        is_secret_container_suffix=is_container_suffix,
        is_query_container=normalized in _QUERY_CONTAINER_KEYS,
        is_redacted_query=is_secret or normalized in _OAUTH_QUERY_KEYS or normalized in _URL_QUERY_SECRET_KEYS,
        is_context_secret_label=normalized in _CONTEXT_SECRET_LABEL_KEYS,
        is_context_secret_value=normalized in _CONTEXT_SECRET_VALUE_KEYS,
    )


_classify_key_text_cached = lru_cache(maxsize=_KEY_CLASSIFICATION_CACHE_SIZE)(_classify_key_text)


def _classify_key(value: object) -> _KeyClassification:
    key = _safe_str(value)
    if len(key) > _MAX_CACHED_KEY_LENGTH:
        return _classify_key_text(key)
    return _classify_key_text_cached(key)


def _is_sensitive_key(value: object) -> bool:
    classification = _classify_key(value)
    return classification.is_secret or classification.is_secret_container


def _is_query_container(value: str | None) -> bool:
    return value is not None and _classify_key(value).is_query_container


def _is_redacted_query_key(value: object) -> bool:
    return _classify_key(value).is_redacted_query


def _is_context_secret_label_key(value: object) -> bool:
    return _classify_key(value).is_context_secret_label


def _mapping_has_secret_context_label(value: Mapping[object, object]) -> bool:
    for key, item in value.items():
        if not _is_context_secret_label_key(key):
            continue
        if isinstance(item, str) and _is_sensitive_key(item):
            return True
    return False


def _should_force_redact_container_value(value: object) -> bool:
    return value is not None and not isinstance(value, bool | int | float)


def _should_redact_value_for_key(key: object, value: object) -> bool:
    classification = _classify_key(key)
    if classification.is_secret:
        return True
    if classification.is_secret_container_suffix:
        return _should_force_redact_container_value(value)
    return classification.is_secret_container


def _redact_matched_token(match: re.Match[str], group_name: str = "token") -> str:
    group_start, group_end = match.span(group_name)
    full_match = match.group(0)
    prefix_end = group_start - match.start()
    suffix_start = group_end - match.start()
    return full_match[:prefix_end] + REDACTED + full_match[suffix_start:]


def _forward_match_start(pattern: re.Pattern[str], value: str) -> Callable[[int], int]:
    """Return a lookup of the first match start at or after each position of a forward-only scan.

    A match found earlier is still the first one for any later position up to it, so the lookup
    searches again only once the scan passes it and reads each stretch of text once in total.
    """
    match_start = -1

    def lookup(position: int) -> int:
        nonlocal match_start
        if match_start < position:
            match = pattern.search(value, position)
            match_start = len(value) if match is None else match.start()
        return match_start

    return lookup


def _block_key_indent(value: str, key_start: int) -> int | None:
    """Return the indentation of a key preceded only by whitespace on its line, or None."""
    start = key_start
    while start and value[start - 1] in " \t":
        start -= 1
    if start and value[start - 1] not in _YAML_LINE_BREAKS:
        return None
    return key_start - start


class _YamlTagContext:
    """Track just enough document context to identify definite ends for standalone tags."""

    def __init__(self, value: str) -> None:
        self.value = value
        self.next_content = _forward_match_start(_YAML_CONTENT_LINE, value)
        self.cursor = 0
        self.flow: list[str] = []
        self.fence = ""
        self.quote = ""

    def _fence_token(self, marks: str, end: int) -> None:
        end = cast("re.Match[str]", _YAML_LINE_TAIL.match(self.value, self.cursor, end)).end()
        if self.fence and marks.startswith(self.fence) and _YAML_PROPERTY_GAP.fullmatch(self.value, self.cursor, end):
            self.fence = self.quote = ""
            self.flow.clear()
            self.cursor = end
        elif not (self.fence or self.flow or self.quote) and (
            marks[0] == "~" or self.value.find("`", self.cursor, end) < 0
        ):
            self.fence = marks
            self.cursor = end

    def _advance(self, end: int) -> None:
        """Scan preceding text once, never search backward for a flow or fence opener."""
        while token := _YAML_CONTEXT_TOKEN.search(self.value, self.cursor, end):
            self.cursor = token.end()
            mark = token[0]
            if marks := token["fence"]:
                self._fence_token(marks, end)
            elif self.quote:
                if mark == self.quote:
                    self.quote = ""
            elif mark == "#":
                self.cursor = cast("re.Match[str]", _YAML_LINE_TAIL.match(self.value, self.cursor, end)).end()
            elif mark in ("'", '"') and self._can_open_quote(token.start()):
                self.quote = mark
            elif mark in {"{", "["}:
                self.flow.append("}" if mark == "{" else "]")
            elif self.flow and mark == self.flow[-1]:
                self.flow.pop()
        self.cursor = end

    def _can_open_quote(self, position: int) -> bool:
        return position == 0 or self.value[position - 1] in " \t:[{,?" + _YAML_LINE_BREAKS

    def ends_tag(self, position: int, key_start: int, *, inline: bool) -> bool:
        """Accept a matched flow closer or a definite block/document boundary on the next content line."""
        if inline:
            self._advance(key_start)
            return bool(self.flow and not self.quote and self.value[position] == self.flow[-1])
        line = self.next_content(position)
        if line == len(self.value):
            return True
        match = _YAML_BLOCK_BOUNDARY.match(self.value, line)
        if match is None:
            return False
        indent = len(match["indent"])
        if match["marker"]:
            return indent == 0
        self._advance(key_start)
        key_indent = _block_key_indent(self.value, key_start)
        # A fence-looking line cannot end a YAML continuation, even inside a tracked Markdown fence.
        if self.flow or self.quote or key_indent is None or indent > key_indent:
            return False
        return (
            not (marks := match["fence"])
            or not self.fence
            or (indent <= 3 and match["indent"] == " " * indent and marks.startswith(self.fence))
        )


def _yaml_decorated_span(
    value: str,
    start: int,
    key_start: int,
    *,
    quoted_key: bool,
    context: _YamlTagContext,
) -> tuple[int, int | None, int]:
    """Mask a decorated scalar with a known end, or withhold it through EOF rather than guessing."""
    unknown = (start, None, len(value))
    marker = value[start]
    if marker not in "&!":
        return unknown
    property_pattern, other_pattern = (_YAML_TAG, _YAML_ANCHOR) if marker == "!" else (_YAML_ANCHOR, _YAML_TAG)
    prop = property_pattern.match(value, start)
    if prop is None:
        return unknown
    end = prop.end()
    scalar = cast("re.Match[str]", _YAML_PROPERTY_GAP.match(value, end)).end()
    other = other_pattern.match(value, scalar) if scalar > end else None
    if scalar > end:
        if other is not None:
            scalar = cast("re.Match[str]", _YAML_PROPERTY_GAP.match(value, other.end())).end()
            if scalar == other.end():
                return unknown
        if quoted := _YAML_QUOTED_SCALAR.match(value, scalar):
            end = quoted.end()
            return start, end, end
    if (
        marker == "!"
        and other is None
        and (
            end == len(value)
            or (
                quoted_key
                and scalar < len(value)
                and value[scalar] in "]}"
                and context.ends_tag(scalar, key_start, inline=True)
            )
            or (
                (line_end := _YAML_TAG_LINE_END.match(value, end))
                and context.ends_tag(line_end.end(), key_start, inline=False)
            )
        )
    ):
        return start, end, end
    return unknown


def _rest_of_text_span(value: str, start: int) -> tuple[int, None, int] | None:
    """Return the text from ``start`` on, without its leading whitespace, as a value whose end cannot be known."""
    start = cast("re.Match[str]", _LEADING_WHITESPACE_PATTERN.match(value, start)).end()
    return (start, None, len(value)) if start < len(value) else None


def _quoted_value_span(value: str, quote_start: int) -> tuple[int, int | None, int] | None:
    quoted = cast("re.Match[str]", _QUOTED_VALUE_PATTERNS[value[quote_start]].match(value, quote_start))
    body_start, body_end = quoted.span("body")
    if quoted.group("close"):
        return body_start, body_end, body_end + 1
    return _rest_of_text_span(value, body_start)


def _assignment_value_span(
    value: str,
    value_start: int,
    *,
    key_quote: str,
    unquoted_value_end: Callable[[int], int],
) -> tuple[int, int | None, int] | None:
    """Return the start and end of one assigned value and where the scan resumes, or None when nothing is assigned.

    An unknown end is represented by None and requires hiding the rest of the text.

    ``key_quote`` is the quote that opened a string holding the key, as in ``grep "password=" .``, so the same quote
    right after the key closes that string. What follows may still be the value, so it is hidden up to a shell
    operator: the shell word attached to the quote, as in ``"password="hunter2``, or after spaces the rest of the
    command, as in ``echo "password:" correct horse``.
    """
    if value_start < len(value) and value[value_start] == key_quote:
        gap_end = cast("re.Match[str]", _ARGUMENT_GAP_PATTERN.match(value, value_start + 1)).end()
        if gap_end >= len(value) or value[gap_end] in ";|&<>":
            return None
        rest = (_ARGUMENTS_PATTERN if gap_end > value_start + 1 else _SHELL_WORD_PATTERN).match(value, gap_end)
        if rest is not None:
            return gap_end, rest.end(), rest.end()
        value_start = gap_end
    if value_start >= len(value):
        return None
    # A key that ends its line can have its value on any later line, as in YAML or in a message that follows.
    if value[value_start] in "\r\n":
        return _rest_of_text_span(value, value_start)
    if value[value_start] in {"'", '"'}:
        return _quoted_value_span(value, value_start)
    # Whitespace before where the value ends, as before `&& run`, is not part of it.
    value_end = value_start + len(value[value_start : unquoted_value_end(value_start)].rstrip(" \t"))
    return (value_start, value_end, value_end) if value_end > value_start else None


def _replace_spans_with_redaction(value: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return value
    parts: list[str] = []
    copied_until = 0
    for value_start, value_end in spans:
        parts.extend((value[copied_until:value_start], REDACTED))
        copied_until = value_end
    parts.append(value[copied_until:])
    return "".join(parts)


def _redact_secret_assignments(value: str, *, document: bool) -> tuple[str, bool]:
    """Redact shallow key assignments and report an ambiguous mask through EOF."""
    spans: list[tuple[int, int]] = []
    incomplete = False
    literal_terminator = _forward_match_start(_ASSIGNMENT_VALUE_TERMINATOR_PATTERN, value)
    next_assignment = _forward_match_start(_NEXT_ASSIGNMENT_PATTERN, value)
    yaml_context = _YamlTagContext(value) if document else None

    def unquoted_value_end(value_start: int) -> int:
        return min(literal_terminator(value_start), next_assignment(value_start))

    search_start = 0
    while prefix_match := _ASSIGNMENT_PREFIX_PATTERN.search(value, search_start):
        search_start = prefix_match.end()
        classification = _classify_key(prefix_match.group("key"))
        if not classification.is_secret:
            continue
        key_quote, key_close = prefix_match.group("open", "close")
        if (
            yaml_context is not None
            and prefix_match.group("sep") == ":"
            and search_start < len(value)
            and (value[search_start - 1] in " \t" or key_close)
            and (value[search_start] in "&!#" or _YAML_BLOCK_SCALAR_INDICATOR.match(value, search_start))
        ):
            value_start, end, search_start = _yaml_decorated_span(
                value,
                search_start,
                prefix_match.start(),
                quoted_key=bool(key_quote) and key_quote == key_close,
                context=yaml_context,
            )
            value_end = len(value) if end is None else end
        else:
            value_span = _assignment_value_span(
                value,
                search_start,
                key_quote="" if key_close else key_quote,
                unquoted_value_end=unquoted_value_end,
            )
            if value_span is None:
                continue
            value_start, end, search_start = value_span
            value_end = len(value) if end is None else end
            if (
                classification.normalized == "authorization"
                and value_end - value_start <= len(f"bearer {REDACTED}")
                and value[value_start:value_end].lower() in {"basic", "bearer", f"bearer {REDACTED}"}
            ) or (
                classification.normalized == "id_token"
                and _ID_TOKEN_PERMISSION_PATTERN.match(value, value_start, value_end)
            ):
                # A value that is not a credential may still hold later assignments, as the rest of a text does.
                search_start = value_start
                continue
        spans.append((value_start, value_end))
        incomplete |= end is None

    return _replace_spans_with_redaction(value, spans), incomplete


def _redacted_capability_path(host: str, path: str) -> str | None:
    """Return the path of a capability URL with its credential removed, or None for any other URL.

    A personal OneDrive download carries its credential in the path, and a Microsoft Graph share ID is the
    base64 of a sharing link; both grant access on their own.
    """
    if host.endswith(".1drv.com") and path not in {"", "/"}:
        return f"/{REDACTED}"
    if host == "graph.microsoft.com" and "/shares/" in path:
        return _GRAPH_SHARE_ID_PATTERN.sub(f"/shares/{REDACTED}", path)
    return None


# What a URL that ``urlparse`` rejects is replaced with.
_UNPARSEABLE_URL = "***"


def _parsed_url(value: str) -> ParseResult | None:
    """Return ``value`` parsed as a URL, or None when ``urlparse`` rejects it.

    Unparseable is not the same as credential-free, because what defeats the parse can be the userinfo separator
    itself, such as a fullwidth at sign (U+FF20), which NFKC-normalises to ``@``. So ``redact_url_credentials``, which
    receives one URL, replaces any rejected URL wholesale (``_UNPARSEABLE_URL``), and the text redactor does so for a
    rejected URL that could hide userinfo (``_may_hide_userinfo``).
    """
    try:
        return urlparse(value)
    except ValueError:
        return None


def _may_hide_userinfo(url: str) -> bool:
    """Return whether the authority of a URL the parser rejected holds an at sign once NFKC-normalised.

    A URL in running text reaches the next ASCII space, so after a host without a path it runs on into the sentence,
    whose fullwidth punctuation, such as a fullwidth question mark or colon, makes the parser reject it; such a URL
    holds no userinfo unless an at sign comes before the first ASCII ``/``, ``?``, or ``#``.
    """
    authority = re.split(r"[/?#]", url.partition("://")[2], maxsplit=1)[0]
    return "@" in unicodedata.normalize("NFKC", authority)


def _masked_userinfo(netloc: str) -> str:
    return f"***@{netloc.rsplit('@', 1)[1]}" if "@" in netloc else netloc


def _redact_url(value: str) -> str:
    parsed = _parsed_url(value)
    if parsed is None:
        return _UNPARSEABLE_URL if _may_hide_userinfo(value) else value
    if not parsed.scheme:
        return value

    netloc = _masked_userinfo(parsed.netloc)
    path = parsed.path
    query = parsed.query
    changed = netloc != parsed.netloc
    capability_path = _redacted_capability_path((parsed.hostname or "").lower(), path)
    if capability_path is not None:
        path = capability_path
        changed = True

    if query:
        query_items: list[tuple[str, str]] = []
        query_changed = False
        for key, item in parse_qsl(query, keep_blank_values=True):
            if _is_redacted_query_key(key):
                query_items.append((key, REDACTED))
                query_changed = True
            else:
                query_items.append((key, item))
        if query_changed:
            query = urlencode(query_items, doseq=True, safe="*")
            changed = True

    if not changed:
        return value
    return urlunparse(parsed._replace(netloc=netloc, path=path, query=query))


def redact_url_credentials(value: str) -> str:
    """Return a URL as scheme, masked userinfo, host and port, and path, without path parameters, query, or fragment.

    Any of those can carry a credential, such as a signed URL's signature, while what is kept still names the server.
    Never raises: a URL that cannot be parsed is replaced wholesale (``_parsed_url``). A value without a scheme or host
    is returned as it is.
    """
    parsed = _parsed_url(value)
    if parsed is None:
        return _UNPARSEABLE_URL
    if not parsed.scheme or not parsed.netloc:
        return value
    path = parsed.path.split(";", 1)[0]
    return urlunparse(
        parsed._replace(netloc=_masked_userinfo(parsed.netloc), path=path, params="", query="", fragment=""),
    )


def _redact_query_fragment(value: str, *, max_length: int | None) -> str:
    query_items: list[tuple[str, str]] = []
    changed = False
    for key, item in parse_qsl(value, keep_blank_values=True):
        if _is_redacted_query_key(key):
            query_items.append((key, REDACTED))
            changed = True
        else:
            query_items.append((key, item))
    if not changed:
        return redact_sensitive_text(value, max_length=max_length)
    return _truncate_text(urlencode(query_items, doseq=True, safe="*"), max_length)


def _truncate_text(value: str, max_length: int | None, *, cut: bool = False) -> str:
    """Return ``value`` within ``max_length``, marked as truncated when it is longer or was already ``cut``."""
    if max_length is None or (len(value) <= max_length and not cut):
        return value
    # A bound shorter than the marker keeps only the start of the marker.
    return (value[: max(max_length - len(_TRUNCATED), 0)] + _TRUNCATED)[:max_length]


def _bounded_redaction_input(value: str, *, max_length: int | None) -> str:
    """Return the start of ``value`` that redaction reads before cutting its result to ``max_length``.

    It reads ``max_length`` and a lookahead, then on to the end of the word there, so it never splits a secret, such as
    a URL's password from the ``@`` after it, which a shorter redaction before it could pull into view. A word that
    runs past the input limit is left out.
    """
    if max_length is None:
        return value
    scan_length = min(max_length + REDACTION_LOOKAHEAD_CHARS, REDACTION_MAX_TEXT_INPUT_CHARS + 1)
    if len(value) <= scan_length:
        return value
    word_end = _WHITESPACE_PATTERN.search(value, scan_length - 1, REDACTION_MAX_TEXT_INPUT_CHARS)
    if word_end is not None:
        return value[: word_end.start()]
    if len(value) <= REDACTION_MAX_TEXT_INPUT_CHARS:
        return value
    return value[: cast("re.Match[str]", _LAST_WORD_PATTERN.search(value, 0, scan_length)).start()]


def _redact_url_match(match: re.Match[str]) -> str:
    r"""Redact one matched URL, leaving trailing backslashes untouched.

    In logged shell commands and JSON-encoded strings, a backslash right after
    the URL is escaping the next character (for example ``\\"``), not URL
    content. Absorbing it into the query re-encodes it to ``%5C`` and strips
    the escape, which corrupts the surrounding encoding.
    """
    matched_url = match.group("url")
    url = matched_url.rstrip("\\")
    trailing_backslashes = matched_url[len(url) :]
    return match.group("prefix") + _redact_url(url) + trailing_backslashes


def _redact_prose_token(match: re.Match[str]) -> str:
    """Keep an ordinary word or kebab-case name that authored prose holds where a log would hold a token."""
    token = match.group("token")
    ordinary = _ORDINARY_WORD_PATTERN.fullmatch(token) and not token.lower().startswith(_KEBAB_PREFIXES)
    if ordinary or not _looks_generated(token):
        return match.group(0)
    return _redact_matched_token(match)


def _redact_phrase_token(match: re.Match[str]) -> str:
    """Keep a prose word after a bare "API key" or "bearer"; a labeled value is hidden whatever it looks like."""
    if _BARE_CREDENTIAL_PHRASE_PATTERN.fullmatch(match.group("prefix")) and _PROSE_WORD_PATTERN.fullmatch(
        match.group("token"),
    ):
        return match.group(0)
    return _redact_matched_token(match)


def redact_private_keys(value: str) -> str:
    """Replace each PEM private key, which spans several lines, with the redaction placeholder."""
    return _PRIVATE_KEY_PATTERN.sub(REDACTED, value)


def _redact_password_options(command_match: re.Match[str]) -> str:
    """Redact the password options of one command that runs curl or mysql, first or right after a word such as ``sudo``."""
    command = command_match.group(0)
    program = _PASSWORD_PROGRAM_PATTERN.search(command)
    if program is None:
        return command
    words_before = [word for word in command[: program.start()].split() if word != "\\"]
    if words_before and words_before[-1] not in _COMMAND_PREFIX_WORDS:
        return command
    arguments = command[program.end() :]
    if program.group("curl"):
        arguments = _CURL_USER_OPTION_PATTERN.sub(_redact_curl_password, arguments)
    else:
        arguments = _MYSQL_PASSWORD_OPTION_PATTERN.sub(_redact_matched_token, arguments)
    return command[: program.end()] + arguments


def _redact_curl_password(match: re.Match[str]) -> str:
    user, colon, password = match.group("word").partition(":")
    if not colon or not (user or password):
        return match.group(0)
    prefix = match.group(0)[: match.start("word") - match.start()]
    # A quote opened before the colon is closed again, so redacting the result again reads the same word.
    open_quote = next((quote for quote in "\"'" if user.count(quote) % 2), "")
    closing = open_quote if open_quote and open_quote in password else ""
    # With nothing after the colon but that quote, as in `curl -u API_KEY:`, the user name is the credential.
    if password == closing:
        return prefix + user[: len(user) - len(user.lstrip("\"'"))] + REDACTED + colon + closing
    return prefix + user + colon + REDACTED + closing


def _redact_text(value: str, *, prose: bool, document: bool = False) -> tuple[str, bool]:
    incomplete = False
    has_assignment = "=" in value or ":" in value
    has_url = "://" in value
    lowered_value = value.lower()
    has_bearer = "bearer" in lowered_value
    has_api_key_message = "api key" in lowered_value
    has_token = any(marker in value for marker in _TOKEN_LIKE_MARKERS)
    has_password_option = any(program in value for program in ("curl", "mysql", "mariadb"))
    # Keys go first, so the patterns below never see a key's body.
    redacted = value
    if "private key" in lowered_value:

        def mask_key(match: re.Match[str]) -> str:
            nonlocal incomplete
            incomplete |= match.group("end") is None
            return REDACTED

        redacted = _PRIVATE_KEY_PATTERN.sub(mask_key, redacted)
    redacted = URL_PATTERN.sub(_redact_url_match, redacted) if has_url else redacted
    redact_token = _redact_prose_token if prose else _redact_matched_token
    redact_phrase_token = _redact_prose_token if prose else _redact_phrase_token
    if has_bearer:
        redacted = _BEARER_TOKEN_PATTERN.sub(redact_phrase_token, redacted)
    if has_api_key_message:
        redacted = _API_KEY_MESSAGE_PATTERN.sub(redact_phrase_token, redacted)
    redacted = redact_issued_tokens(redacted)
    if has_token:
        redacted = _TOKEN_LIKE_PATTERN.sub(redact_token, redacted)
    if has_assignment:
        redacted, assignments_incomplete = _redact_secret_assignments(redacted, document=document)
        incomplete |= assignments_incomplete
    if has_password_option:
        redacted = _COMMAND_PATTERN.sub(_redact_password_options, redacted)
    return redacted, incomplete


def _redact_sensitive_text(value: str, *, max_length: int | None, prose: bool = False) -> str:
    bounded_value = _bounded_redaction_input(value, max_length=max_length)
    redacted, _ = _redact_text(bounded_value, prose=prose)
    return _truncate_text(redacted, max_length, cut=len(bounded_value) < len(value))


# Each model call in a turn resends the whole conversation, and the LLM request log redacts every request, so the same
# long texts reach redaction again and again, nearly all of them unchanged. The SHA-256 digests of the latest long texts
# redaction left unchanged are kept, never the texts, so an identical text is not scanned again; a text redaction
# changes is scanned every time. Short texts are cheap to scan and would crowd the long ones out. The digests take
# about 3.5 MiB when the cache is full.
_UNCHANGED_TEXT_MIN_LENGTH = 256
_UNCHANGED_TEXT_CACHE_SIZE = 16384
_unchanged_texts: OrderedDict[tuple[bytes, int | None, bool], None] = OrderedDict()
_unchanged_texts_lock = threading.Lock()


def _redact_remembering_unchanged(value: str, *, max_length: int | None, prose: bool) -> str:
    # Only an exact str that redaction can return whole is remembered: a str subclass can redefine comparison and
    # encoding, and a text over its length bound comes back cut, after a scan that reads only the start of it.
    if (
        len(value) < _UNCHANGED_TEXT_MIN_LENGTH
        or type(value) is not str
        or (max_length is not None and len(value) > max_length)
    ):
        return _redact_sensitive_text(value, max_length=max_length, prose=prose)
    key = (hashlib.sha256(value.encode("utf-8", "surrogatepass")).digest(), max_length, prose)
    with _unchanged_texts_lock:
        if key in _unchanged_texts:
            _unchanged_texts.move_to_end(key)
            return value
    redacted = _redact_sensitive_text(value, max_length=max_length, prose=prose)
    if redacted == value:
        with _unchanged_texts_lock:
            _unchanged_texts[key] = None
            if len(_unchanged_texts) > _UNCHANGED_TEXT_CACHE_SIZE:
                _unchanged_texts.popitem(last=False)
    return redacted


def _redact_sensitive_text_fail_closed(value: str, *, max_length: int | None, prose: bool = False) -> str:
    try:
        return _redact_remembering_unchanged(value, max_length=max_length, prose=prose)
    except Exception:
        return _truncate_text(REDACTION_FAILED, max_length)


def redact_issued_tokens(text: str) -> str:
    """Mask CLI and broker capabilities even when the call that received them is no longer in scope."""
    if "mrcli_" not in text and "mrwin_" not in text and "mrb1." not in text:
        return text
    return _ISSUED_TOKEN_RE.sub(REDACTED, text)


def redact_sensitive_text(value: str, *, max_length: int | None = None) -> str:
    """Redact common credential patterns without letting redaction break its caller."""
    read_length = len(value) if max_length is None else min(len(value), max_length + REDACTION_LOOKAHEAD_CHARS)
    if read_length > REDACTION_MAX_TEXT_INPUT_CHARS:
        return _truncate_text(REDACTION_FAILED, max_length)
    return _redact_sensitive_text_fail_closed(value, max_length=max_length)


def redact_document_text(value: str, *, max_input_chars: int = 1_000_000) -> tuple[str, bool]:
    """Redact bounded document text, flagging refusal, error, or an ambiguous mask through EOF."""
    if max_input_chars < 0 or len(value) > max_input_chars:
        return REDACTION_FAILED, True
    try:
        return _redact_text(value, prose=False, document=True)
    except Exception:
        return REDACTION_FAILED, True


def redact_config_text(value: str) -> str:
    """Redact credential patterns in authored config text, showing the prose words log patterns would mask.

    An ordinary word after "API key" or "bearer" and a kebab-case name such as ``sk-learn`` stay
    visible; URL credentials, secret assignments, and generated tokens are masked as in logs.
    """
    if len(value) > REDACTION_MAX_TEXT_INPUT_CHARS:
        return REDACTION_FAILED
    return _redact_sensitive_text_fail_closed(value, max_length=None, prose=True)


def _character_classes(run: str) -> int:
    return len({"digit" if character.isdigit() else "upper" if character.isupper() else "lower" for character in run})


def _looks_generated(token: str) -> bool:
    if not token.startswith(_KEBAB_PREFIXES):
        return True
    return any(_character_classes(run) >= 2 for run in _RANDOM_RUN_PATTERN.findall(token))


def truncate_review_text(value: str, max_length: int | None) -> str:
    """Shorten reviewer-facing text without cutting a placeholder in half."""
    if max_length is None or len(value) <= max_length:
        return value
    head = value[: max_length - len(_TRUNCATED)]
    opening = head.rfind(_PLACEHOLDER_OPEN)
    if opening > head.rfind(_PLACEHOLDER_CLOSE) and head[opening + 1 : opening + 2] != "=":
        head = head[:opening]
    return _truncate_text(head, max_length, cut=True)


def _redact_review_tokens(value: str, *, max_length: int | None, placeholders: dict[str, str]) -> str:
    """Replace each distinct credential in a known token format with its own numbered placeholder.

    Equal tokens share a placeholder and different tokens get different ones, so the copy is
    the original text with tokens renamed and loses only the characters of each hidden token.
    A literal placeholder opening in the text is shown as ``\u27e6=``, so it cannot pass for a
    placeholder, and a token that contains ``--``, which starts a comment in SQL, says so.
    Tokens are replaced before shortening, so a shortened copy never numbers a cut-off token.
    """

    def placeholder(match: re.Match[str]) -> str:
        token = match.group("token")
        if not _looks_generated(token):
            return token
        if token not in placeholders:
            comment = " --" if "--" in token else ""
            placeholders[token] = f"{_PLACEHOLDER_OPEN}secret-{len(placeholders) + 1}{comment}{_PLACEHOLDER_CLOSE}"
        return placeholders[token]

    text = _LONE_SURROGATE_PATTERN.sub("\ufffd", value).replace(_PLACEHOLDER_OPEN, f"{_PLACEHOLDER_OPEN}=")
    return truncate_review_text(_REVIEW_TOKEN_PATTERN.sub(placeholder, text), max_length)


def _nests_beyond_depth(value: object, depth: int) -> bool:
    if depth >= _MAX_DEPTH:
        return True
    if isinstance(value, Mapping):
        return any(_nests_beyond_depth(item, depth + 1) for item in value.values())
    if isinstance(value, list | tuple | set | frozenset):
        return any(_nests_beyond_depth(item, depth + 1) for item in value)
    return False


def nests_beyond_redaction_depth(value: object) -> bool:
    """Return whether redaction would cut part of ``value`` off for nesting too deeply."""
    return _nests_beyond_depth(value, 0)


def _normalized_structured_value(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python", exclude_none=True)
    if not isinstance(value, type) and is_dataclass(value):
        # Let redaction own recursion and limits without deep-copying live transports.
        return {field.name: getattr(value, field.name) for field in fields(value)}
    return value


def _is_structured_mapping_key(value: object) -> bool:
    if type(value) is str:
        return False
    return isinstance(value, BaseModel | Mapping | list | tuple | set | frozenset) or (
        not isinstance(value, type) and is_dataclass(value)
    )


def _review_mapping_key(
    key_text: str,
    index: int,
    *,
    unchanged_key_texts: frozenset[str],
    taken: Mapping[str, object],
    placeholders: dict[str, str],
) -> str:
    """Return a reviewer-facing key that gets the same treatment as text and never takes another key's text.

    A key that review changed and that now collides is suffixed by its position, which stays linear
    however many keys collide, and a key review left alone always keeps its own text.
    """
    review_key = _redact_review_tokens(key_text, max_length=None, placeholders=placeholders)
    if review_key == key_text or (review_key not in unchanged_key_texts and review_key not in taken):
        return review_key
    review_key = f"{review_key}\ufffd{index}"
    while review_key in unchanged_key_texts or review_key in taken:
        review_key += "\ufffd"
    return review_key


def _redact_mapping(
    value: Mapping[object, object],
    *,
    parent_key: str | None,
    depth: int,
    max_string_length: int | None,
    max_collection_items: int | None,
    max_depth: int | None,
    force_redact: bool,
    token_placeholders: dict[str, str] | None,
    ancestor_ids: frozenset[int],
) -> dict[str, _RedactedValue]:
    redacted: dict[str, _RedactedValue] = {}
    mapping_is_truncated = max_collection_items is not None and len(value) > max_collection_items
    has_secret_context_label = mapping_is_truncated or _mapping_has_secret_context_label(value)
    parent_is_query_container = _is_query_container(parent_key)
    items = list(value.items()) if max_collection_items is None else list(islice(value.items(), max_collection_items))
    key_texts = [_safe_str(key) for key, _ in items]
    reserved_keys: set[str] | None = None
    # Only keys that review leaves unchanged keep their text; those are the texts a changed key must avoid.
    unchanged_key_texts = (
        frozenset(text for text in key_texts if _redact_review_tokens(text, max_length=None, placeholders={}) == text)
        if token_placeholders is not None
        else frozenset()
    )
    for index, (key, item) in enumerate(items):
        key_text = key_texts[index]
        classification = _classify_key(key)
        redact_key = (
            _should_redact_value_for_key(key, item)
            or (parent_is_query_container and classification.is_redacted_query)
            or (has_secret_context_label and classification.is_context_secret_value)
        )
        # Structured keys may hide secrets behind custom displays; keep them opaque.
        if _is_structured_mapping_key(key):
            if reserved_keys is None:
                reserved_keys = {
                    key_texts[item_index]
                    for item_index, (item_key, _) in enumerate(items)
                    if not _is_structured_mapping_key(item_key)
                }
            label_index = index
            redacted_key = f"<redacted structured key {label_index}>"
            while redacted_key in reserved_keys or redacted_key in redacted:
                label_index += 1
                redacted_key = f"<redacted structured key {label_index}>"
        elif token_placeholders is not None:
            redacted_key = _review_mapping_key(
                key_text,
                index,
                unchanged_key_texts=unchanged_key_texts,
                taken=redacted,
                placeholders=token_placeholders,
            )
        else:
            redacted_key = key_text
        redacted[redacted_key] = _redact_sensitive_data(
            item,
            max_string_length=max_string_length,
            max_collection_items=max_collection_items,
            max_depth=max_depth,
            _parent_key=key_text,
            _depth=depth + 1,
            _force_redact=force_redact or redact_key,
            _ancestor_ids=ancestor_ids,
            token_placeholders=token_placeholders,
        )
    if mapping_is_truncated:
        redacted["__truncated__"] = f"{len(value) - len(items)} more items"
    return redacted


def _redact_sequence(
    value: Collection[object],
    *,
    parent_key: str | None,
    depth: int,
    max_string_length: int | None,
    max_collection_items: int | None,
    max_depth: int | None,
    force_redact: bool,
    token_placeholders: dict[str, str] | None,
    ancestor_ids: frozenset[int],
) -> list[_RedactedValue]:
    items = list(value) if max_collection_items is None else list(islice(value, max_collection_items))
    redacted_items = [
        _redact_sensitive_data(
            item,
            max_string_length=max_string_length,
            max_collection_items=max_collection_items,
            max_depth=max_depth,
            _parent_key=parent_key,
            _depth=depth + 1,
            _force_redact=force_redact,
            _ancestor_ids=ancestor_ids,
            token_placeholders=token_placeholders,
        )
        for item in items
    ]
    if max_collection_items is not None and len(value) > max_collection_items:
        redacted_items.append(_TRUNCATED)
    return redacted_items


def _review_scalar_value(value: object, *, max_length: int | None, placeholders: dict[str, str]) -> _RedactedValue:
    """Return a reviewer-facing copy of one scalar that Matrix can deliver unchanged."""
    if isinstance(value, bytes):
        return "<bytes>"
    if isinstance(value, str | Path):
        return _redact_review_tokens(str(value), max_length=max_length, placeholders=placeholders)
    if isinstance(value, float):
        # Matrix events cannot carry floats, so a reviewer-facing copy shows every float as text.
        return str(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return str(value) if abs(value) > MAX_CANONICAL_JSON_INTEGER else value
    return _redact_review_tokens(_safe_repr(value), max_length=max_length, placeholders=placeholders)


def _redact_scalar_value(
    value: object,
    *,
    parent_key: str | None,
    max_string_length: int | None,
    force_redact: bool,
    token_placeholders: dict[str, str] | None,
) -> _RedactedValue:
    if force_redact or (parent_key is not None and _should_redact_value_for_key(parent_key, value)):
        return REDACTED
    if token_placeholders is not None:
        return _review_scalar_value(value, max_length=max_string_length, placeholders=token_placeholders)
    if isinstance(value, bytes):
        redacted: _RedactedValue = "<bytes>"
    elif isinstance(value, Path):
        redacted = str(value)
    elif isinstance(value, str):
        if _is_query_container(parent_key):
            redacted = _redact_query_fragment(value, max_length=max_string_length)
        else:
            redacted = _redact_sensitive_text_fail_closed(value, max_length=max_string_length)
    elif isinstance(value, float):
        redacted = value if math.isfinite(value) else None
    elif value is None or isinstance(value, bool | int):
        redacted = value
    else:
        redacted = _redact_sensitive_text_fail_closed(_safe_repr(value), max_length=max_string_length)
    return redacted


def _redact_sensitive_data(
    value: object,
    *,
    max_string_length: int | None = None,
    max_collection_items: int | None = None,
    max_depth: int | None = None,
    token_placeholders: dict[str, str] | None = None,
    _parent_key: str | None = None,
    _depth: int = 0,
    _force_redact: bool = False,
    _ancestor_ids: frozenset[int] = frozenset(),
) -> _RedactedValue:
    if max_depth is not None and _depth >= max_depth:
        return _TRUNCATED
    value_type = type(value)
    # Built-in scalars cannot recurse; subclasses may still have structured fields.
    if (
        value_type is str
        or value_type is int
        or value_type is float
        or value_type is bool
        or value_type is bytes
        or value is None
    ):
        return _redact_scalar_value(
            value,
            parent_key=_parent_key,
            max_string_length=max_string_length,
            force_redact=_force_redact,
            token_placeholders=token_placeholders,
        )
    value_id = id(value)
    if value_id in _ancestor_ids:
        return _TRUNCATED
    value = _normalized_structured_value(value)

    if isinstance(value, Mapping):
        redacted: _RedactedValue = _redact_mapping(
            cast("Mapping[object, object]", value),
            parent_key=_parent_key,
            depth=_depth,
            max_string_length=max_string_length,
            max_collection_items=max_collection_items,
            max_depth=max_depth,
            force_redact=_force_redact,
            ancestor_ids=_ancestor_ids | {value_id},
            token_placeholders=token_placeholders,
        )
    elif isinstance(value, list | tuple | set | frozenset):
        redacted = _redact_sequence(
            value,
            parent_key=_parent_key,
            depth=_depth,
            max_string_length=max_string_length,
            max_collection_items=max_collection_items,
            max_depth=max_depth,
            force_redact=_force_redact,
            ancestor_ids=_ancestor_ids | {value_id},
            token_placeholders=token_placeholders,
        )
    else:
        redacted = _redact_scalar_value(
            value,
            parent_key=_parent_key,
            max_string_length=max_string_length,
            force_redact=_force_redact,
            token_placeholders=token_placeholders,
        )
    return redacted


def redact_sensitive_data(
    value: object,
    *,
    max_string_length: int | None = None,
    max_collection_items: int | None = None,
    max_depth: int | None = None,
    token_placeholders: dict[str, str] | None = None,
) -> _RedactedValue:
    """Redact structured data without letting redaction break its caller.

    With ``token_placeholders``, every field whose name marks it as secret is still hidden
    whole, but inside text only credentials in known token formats are hidden, each distinct
    token as a numbered placeholder recorded in the mapping. Reviewer-facing copies such as
    tool approval cards use it, because hiding more of free text can hide what would run.
    """
    collection_limit = None if max_collection_items is None else max(max_collection_items, 0)
    depth_limit = _MAX_DEPTH if max_depth is None else min(max(max_depth, 0), _MAX_DEPTH)
    try:
        return _redact_sensitive_data(
            value,
            max_string_length=max_string_length,
            max_collection_items=collection_limit,
            max_depth=depth_limit,
            token_placeholders=token_placeholders,
        )
    except Exception:
        if isinstance(value, Mapping):
            return {"__redaction_failed__": REDACTION_FAILED}
        return REDACTION_FAILED


def redact_log_event(_logger: object, _method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Structlog processor that redacts one structured event dictionary."""
    try:
        redacted = _redact_sensitive_data(
            event_dict,
            max_string_length=REDACTION_MAX_TEXT_INPUT_CHARS,
            max_collection_items=_MAX_LOG_COLLECTION_ITEMS,
            max_depth=_MAX_DEPTH,
        )
    except Exception:
        return {"event": REDACTION_FAILED}
    if not isinstance(redacted, dict):
        return {"event": REDACTION_FAILED}
    return cast("dict[str, Any]", redacted)
