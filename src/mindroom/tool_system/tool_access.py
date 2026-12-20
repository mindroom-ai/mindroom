"""Transport-neutral tool identity, discovery, schema, and validation helpers."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from pydantic import ValidationError as PydanticValidationError
from referencing import Registry

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence
    from collections.abc import Set as AbstractSet

    from mindroom.llm.provider import ToolSpec
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "InvalidToolArgumentsError",
    "ToolKey",
    "UnknownToolError",
    "bm25_corpus_stats",
    "bm25_query_groups",
    "bm25_term_score",
    "exact_function_key",
    "search_tool_metadata",
    "tokenize_search_text",
    "tool_definition",
    "validate_tool_arguments",
]

logger = get_logger(__name__)

_VALIDATION_MESSAGE_LIMIT = 256
_VALIDATION_MESSAGE_PREFIX = "Invalid tool arguments: "
_PROPERTY_PREVIEW_LIMIT = 48


class InvalidToolArgumentsError(ValueError):
    """An argument validation failure with a bounded, caller-safe message."""

    def __init__(
        self,
        detail: str = "",
        *,
        constraint: tuple[str, tuple[str | int, ...]] | None = None,
    ) -> None:
        self.constraint = constraint
        message = f"{_VALIDATION_MESSAGE_PREFIX}{detail}" if detail else "Invalid tool arguments"
        if len(message) > _VALIDATION_MESSAGE_LIMIT:
            message = f"{message[: _VALIDATION_MESSAGE_LIMIT - 3]}..."
        super().__init__(message)

    @classmethod
    def from_unexpected_keyword(
        cls,
        parameters: Mapping[str, Any],
        arguments: Mapping[str, object],
        error: BaseException,
    ) -> InvalidToolArgumentsError | None:
        """Format a top-level keyword the runtime rejected, using only offered properties for hints."""
        if not isinstance(error, PydanticValidationError):
            return None
        for item in error.errors(include_url=False, include_context=False, include_input=False):
            loc = item.get("loc", ())
            if (
                item.get("type") == "unexpected_keyword_argument"
                and len(loc) == 1
                and isinstance(key := loc[0], str)
                and key in arguments
            ):
                if not isinstance(properties := parameters.get("properties"), Mapping):
                    return cls(f"Unexpected property {_property_label(key)} at $")
                if key not in properties:
                    return cls(_unexpected_property_detail({"properties": properties}, {key: None}, "$"))
        return None


class UnknownToolError(ValueError):
    """A requested toolkit or function could not be resolved in the offered catalog."""


@dataclass(frozen=True, slots=True)
class ToolKey:
    """Canonical identity for one function in one toolkit namespace."""

    toolkit: str
    function: str


def exact_function_key(name: str, keys: Iterable[ToolKey | None]) -> ToolKey | None:
    """Match one exposed name only when no other candidate could own it (None denotes an opaque candidate)."""
    matches = {key for key in keys if key is None or key.function == name}
    return next(iter(matches)) if len(matches) == 1 else None


def tool_definition(tool: ToolSpec) -> dict[str, object]:
    """Return the name, description, and input schema the model is shown for one tool definition."""
    return {"name": tool.name, "description": tool.description or "", "parameters": dict(tool.parameters)}


def _with_nullable_optional_properties(
    schema: Mapping[str, Any],
    arguments: object,
    nullable_optional_parameters: Collection[str],
) -> dict[str, Any]:
    """Allow explicit JSON ``null`` for optional schema properties whose derived type omitted ``null``."""
    resolved = dict(schema)
    if not nullable_optional_parameters or not isinstance(arguments, Mapping):
        return resolved
    properties = resolved.get("properties")
    if not isinstance(properties, Mapping):
        return resolved
    raw_required = resolved.get("required")
    required = {item for item in raw_required if isinstance(item, str)} if isinstance(raw_required, list) else set()
    to_widen = [
        name
        for name in nullable_optional_parameters
        if name in properties and name not in required and name in arguments and arguments[name] is None
    ]
    if not to_widen:
        return resolved
    widened_properties = dict(properties)
    for name in to_widen:
        prop = widened_properties[name]
        if isinstance(prop, Mapping) and prop:
            widened_properties[name] = {"anyOf": [dict(prop), {"type": "null"}]}
    resolved["properties"] = widened_properties
    return resolved


def _property_label(name: str) -> str:
    preview = name if len(name) <= _PROPERTY_PREVIEW_LIMIT else f"{name[: _PROPERTY_PREVIEW_LIMIT - 3]}..."
    return json.dumps(preview)


def _argument_path(error: ValidationError) -> str:
    path = "$"
    for key in error.absolute_path:
        if isinstance(key, int):
            segment = f"[{key}]"
        elif isinstance(key, str):
            segment = (
                f".{key}"
                if len(key) <= _PROPERTY_PREVIEW_LIMIT and key.isascii() and key.isidentifier()
                else (f"[{_property_label(key)}]")
            )
        else:
            segment = "[?]"
        if len(path) + len(segment) > 100:
            return f"{path}..."
        path += segment
    return path


def _unexpected_property_detail(schema: Mapping[str, Any], arguments: Mapping[str, object], path: str) -> str:
    properties = schema.get("properties", {})
    patterns = "|".join(schema.get("patternProperties", {}))
    for key in arguments:
        if not isinstance(key, str) or key in properties or (patterns and re.search(patterns, key)):
            continue
        detail = f"Unexpected property {_property_label(key)} at {path}"
        if len(key) <= _PROPERTY_PREVIEW_LIMIT:
            candidates = [name for name in properties if isinstance(name, str) and len(name) <= _PROPERTY_PREVIEW_LIMIT]
            if matches := get_close_matches(key, candidates, n=1):
                detail += f"; did you mean {_property_label(matches[0])}?"
        return detail
    return f"{path}: additional properties are not allowed"


def _enum_validation_detail(path: str, values: object) -> str:
    fallback = f"{path}: expected an allowed enum value"
    if not isinstance(values, list | tuple) or not values:
        return fallback
    for value in values:
        if (
            (value is not None and not isinstance(value, str | int | float | bool))
            or (isinstance(value, str) and len(value) > _PROPERTY_PREVIEW_LIMIT)
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            return fallback

    detail = f"{path}: expected one of "
    limit = _VALIDATION_MESSAGE_LIMIT - len(_VALIDATION_MESSAGE_PREFIX)
    suffix = ", ..."
    preview = fallback
    for index, value in enumerate(values):
        try:
            token = json.dumps(value)
        except ValueError:  # An integer can exceed Python's string conversion limit.
            return preview
        entry = f", {token}" if index else token
        if len(detail) + len(entry) > limit:
            return preview
        detail += entry
        if len(detail) + len(suffix) <= limit:
            preview = detail + suffix
    return detail


def _validation_detail(error: ValidationError) -> str:
    # ValidationError.message and str(error) can contain instance values and whole subschemas.
    path = _argument_path(error)
    if error.validator == "required":
        missing = next((name for name in error.validator_value if name not in error.instance), None)
        if isinstance(missing, str):
            return f"Missing required property {_property_label(missing)} at {path}"
    if (
        error.validator == "additionalProperties"
        and error.validator_value is False
        and isinstance(error.schema, Mapping)
    ):
        return _unexpected_property_detail(error.schema, error.instance, path)
    if error.validator == "type":
        expected = error.validator_value
        if isinstance(expected, str):
            return f"{path}: expected {expected}"
        if isinstance(expected, list) and expected:
            return f"{path}: expected {' or '.join(expected)}"
    if error.validator == "enum":
        return _enum_validation_detail(path, error.validator_value)
    return f"{path}: value does not match the schema"


def validate_tool_arguments(
    schema: Mapping[str, Any] | ToolFunction,
    arguments: dict[str, object],
    *,
    nullable_optional_parameters: Collection[str] = (),
) -> None:
    """Validate arguments locally without resolving remote schema references.

    When given a ``ToolFunction`` or ``nullable_optional_parameters``, explicit JSON ``null`` is admitted for optional
    properties whose derived schema omitted ``null`` because their Python default is ``None``.
    """
    if isinstance(schema, Mapping):
        raw_schema = schema
        nullable = nullable_optional_parameters
    else:
        raw_schema = schema.parameters
        nullable = (*schema.nullable_optional_parameters, *nullable_optional_parameters)
    validation_schema = _with_nullable_optional_properties(raw_schema, arguments, nullable)
    try:
        Draft202012Validator(validation_schema, registry=Registry()).validate(arguments)
    except ValidationError as exc:
        raise InvalidToolArgumentsError(
            _validation_detail(exc),
            constraint=(str(exc.validator), tuple(exc.absolute_path)),
        ) from None
    except Exception as exc:  # Malformed schemas and blocked references must remain opaque to callers.
        logger.warning("tool_argument_schema_error", error_type=type(exc).__name__)
        raise InvalidToolArgumentsError from exc


_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_UPPER_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    },
)
_BM25_K1 = 1.2
_BM25_B = 0.75


def _words(text: str, unicode_words: bool) -> list[str]:
    return re.findall(r"[^\W_]+", text, 0 if unicode_words else re.ASCII)


def _chunk_parts(chunk: str) -> tuple[str, list[str]]:
    split = _CAMEL_UPPER_RE.sub(r"\1 \2", _CAMEL_BOUNDARY_RE.sub(r"\1 \2", chunk))
    return chunk.lower(), split.lower().split()


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return f"{word[:-3]}y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "zes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize_search_text(text: str, *, unicode_words: bool = False) -> list[str]:
    """Split identifiers and prose into stemmed search terms, retaining whole camelCase words."""
    tokens: list[str] = []
    for whole, parts in map(_chunk_parts, _words(text, unicode_words)):
        tokens.extend(_stem(part) for part in parts if part not in _STOP_WORDS)
        if len(parts) > 1 and whole not in _STOP_WORDS:
            tokens.append(_stem(whole))
    return tokens


def _chunk_query_groups(
    chunk: tuple[str, list[str]],
    aliases: Callable[[str, str], set[str]],
    *,
    drop_stop_words: bool,
) -> list[frozenset[str]]:
    word, parts = chunk
    selected = [part for part in parts if part not in _STOP_WORDS] if drop_stop_words else parts
    whole = _stem(word)
    whole_terms = {whole, *aliases(word, whole)} if len(parts) > 1 else set()
    if not selected:
        return [frozenset(whole_terms)] if whole_terms and word not in _STOP_WORDS else []
    groups: list[frozenset[str]] = []
    for part in selected:
        stemmed = _stem(part)
        groups.append(frozenset({stemmed, *whole_terms, *aliases(part, stemmed)}))
    return groups


def _no_aliases(*_terms: str) -> set[str]:
    return set()


def bm25_query_groups(
    query: str,
    *,
    aliases: Callable[[str, str], set[str]] = _no_aliases,
    unicode_words: bool = False,
) -> list[frozenset[str]]:
    """Build groups of alternative terms per query word, optionally expanding toolkit aliases."""
    chunks = list(map(_chunk_parts, _words(query, unicode_words)))
    raw_groups = [group for chunk in chunks for group in _chunk_query_groups(chunk, aliases, drop_stop_words=True)]
    if not raw_groups:
        raw_groups = [group for chunk in chunks for group in _chunk_query_groups(chunk, aliases, drop_stop_words=False)]
    return list(dict.fromkeys(raw_groups))


def bm25_corpus_stats(
    documents: Iterable[tuple[AbstractSet[str], int]],
    query_groups: Sequence[frozenset[str]],
) -> tuple[dict[str, float], float]:
    """Return query terms' inverse document frequencies and the average document length."""
    doc_count = total_length = 0
    doc_freq: Counter[str] = Counter()
    for terms, length in documents:
        doc_count += 1
        total_length += length
        doc_freq.update(terms)
    query_terms = {term for group in query_groups for term in group}
    idfs = {term: math.log(1.0 + (doc_count - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5)) for term in query_terms}
    return idfs, total_length / doc_count if total_length else 1.0


def bm25_term_score(
    term_frequency: int,
    document_length: int,
    average_length: float,
    idf: float,
    *,
    field_weight: float = 0.0,
) -> float:
    """Score a term with BM25 length normalization and optional exact field membership weight."""
    if term_frequency:
        denom = term_frequency + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (document_length / average_length))
        field_weight += (term_frequency * (_BM25_K1 + 1.0)) / denom
    return idf * field_weight


def _metadata_exact_match(item: Mapping[str, object], queries: Collection[str]) -> int:
    toolkit = item.get("toolkit")
    toolkit = toolkit.lower() if isinstance(toolkit, str) else ""
    function = item.get("function", item.get("name"))
    function = function.lower() if isinstance(function, str) else ""
    if toolkit and function and f"{toolkit}.{function}" in queries:
        return 2
    return int(toolkit in queries or function in queries)


def _metadata_search_document(item: Mapping[str, object]) -> tuple[str, Counter[str]]:
    text = " ".join(value for key, value in item.items() if key != "next" and isinstance(value, str))
    counts = Counter(tokenize_search_text(text, unicode_words=True))
    return text.lower(), counts


def search_tool_metadata[T: Mapping[str, object]](
    items: Sequence[T],
    query: str,
    limit: int,
    *,
    canonicalize: Callable[[str], str] | None = None,
) -> list[T]:
    """Prefer exact identities, then token matches by word coverage, optionally expanding toolkit aliases."""
    raw_query = query.strip().lower()
    if not raw_query:
        return list(items[:limit])
    exact_queries = (raw_query,) if canonicalize is None else (raw_query, canonicalize(raw_query))

    def alias_terms(*candidates: str) -> set[str]:
        terms: set[str] = set()
        if canonicalize is not None:
            for candidate in candidates:
                if (canonical := canonicalize(candidate)) != candidate:
                    terms.update(tokenize_search_text(canonical, unicode_words=True))
        return terms

    query_groups = bm25_query_groups(query, aliases=alias_terms, unicode_words=True)
    tokens_by_word: dict[str, set[str]] = {}
    for word in _words(query, unicode_words=True):
        lower = word.lower()
        tokens = tokens_by_word.setdefault(lower, set())
        tokens.update(tokenize_search_text(word, unicode_words=True), alias_terms(lower))
    content_words = tokens_by_word.keys() - _STOP_WORDS or tokens_by_word.keys()
    documents = [_metadata_search_document(item) for item in items]
    idfs, average_length = bm25_corpus_stats(((counts.keys(), counts.total()) for _, counts in documents), query_groups)

    matches: list[tuple[int, float, int, T]] = []
    for item, (searchable, counts) in zip(items, documents, strict=True):
        length = counts.total()
        exact = _metadata_exact_match(item, exact_queries)
        score = sum(
            max(bm25_term_score(counts[term], length, average_length, idfs[term]) for term in group)
            for group in query_groups
        )
        # Count each word once, even if it matches both a token and a substring.
        covered = sum(
            word in searchable or any(term in counts for term in tokens_by_word[word]) for word in content_words
        )
        if exact or score or covered:
            matches.append((exact, score, covered, item))
    matches.sort(key=lambda match: (match[0], bool(match[1]), match[2], match[1]), reverse=True)
    return [item for _, _, _, item in matches[:limit]]
