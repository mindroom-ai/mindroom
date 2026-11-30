"""Transport-neutral tool identity, discovery, schema, and validation helpers."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any, Never

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from referencing import Registry
from referencing.exceptions import NoSuchResource

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence
    from collections.abc import Set as AbstractSet

    from mindroom.llm.provider import ToolSpec
    from mindroom.tool_system.tool_function import ToolFunction


_VALIDATION_MESSAGE_LIMIT = 256
_PROPERTY_PREVIEW_LIMIT = 48


class InvalidToolArgumentsError(ValueError):
    """An argument validation failure with a bounded, caller-safe message."""

    def __init__(self, detail: str = "") -> None:
        message = f"Invalid tool arguments: {detail}" if detail else "Invalid tool arguments"
        if len(message) > _VALIDATION_MESSAGE_LIMIT:
            message = f"{message[: _VALIDATION_MESSAGE_LIMIT - 3]}..."
        super().__init__(message)


class UnknownToolError(ValueError):
    """A toolkit or function the catalog lacks; the message names what it does contain."""


@dataclass(frozen=True, slots=True)
class ToolKey:
    """Canonical identity for one function in one toolkit namespace."""

    toolkit: str
    function: str


def tool_definition(tool: ToolSpec) -> dict[str, object]:
    """Return the name, description, and input schema the model is shown for one tool definition."""
    return {"name": tool.name, "description": tool.description or "", "parameters": dict(tool.parameters)}


def _no_remote_schema(uri: str) -> Never:
    raise NoSuchResource(ref=uri)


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
        return f"{path}: expected an allowed enum value"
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
        nullable = (
            (*schema.nullable_optional_parameters, *nullable_optional_parameters)
            if nullable_optional_parameters
            else schema.nullable_optional_parameters
        )
    validation_schema = _with_nullable_optional_properties(raw_schema, arguments, nullable)
    try:
        Draft202012Validator(validation_schema, registry=Registry(retrieve=_no_remote_schema)).validate(arguments)
    except ValidationError as exc:
        raise InvalidToolArgumentsError(_validation_detail(exc)) from None
    except Exception:  # Malformed schemas and blocked references must remain opaque.
        raise InvalidToolArgumentsError from None


_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_UNICODE_WORD_RE = re.compile(r"[^\W_]+")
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


def _camel_parts(chunk: str) -> list[str]:
    split = _CAMEL_UPPER_RE.sub(r"\1 \2", _CAMEL_BOUNDARY_RE.sub(r"\1 \2", chunk))
    return split.lower().split()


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
    word_pattern = _UNICODE_WORD_RE if unicode_words else _ASCII_WORD_RE
    for chunk in word_pattern.findall(text):
        parts = _camel_parts(chunk)
        tokens.extend(_stem(part) for part in parts if part not in _STOP_WORDS)
        if len(parts) > 1 and (whole := chunk.lower()) not in _STOP_WORDS:
            tokens.append(_stem(whole))
    return tokens


def _chunk_query_groups(
    chunk: str,
    aliases: Callable[[str, str], set[str]] | None,
    *,
    drop_stop_words: bool,
) -> list[frozenset[str]]:
    parts = _camel_parts(chunk)
    selected = [part for part in parts if part not in _STOP_WORDS] if drop_stop_words else parts
    whole_raw = chunk.lower()
    whole = _stem(whole_raw)
    whole_terms = {whole} if len(parts) > 1 else set()
    if whole_terms and aliases is not None:
        whole_terms.update(aliases(whole_raw, whole))
    if not selected:
        if len(parts) > 1 and whole_raw not in _STOP_WORDS:
            return [frozenset(whole_terms)]
        return []
    groups: list[frozenset[str]] = []
    for part in selected:
        stemmed = _stem(part)
        terms = {stemmed, *whole_terms}
        if aliases is not None:
            terms.update(aliases(part, stemmed))
        groups.append(frozenset(terms))
    return groups


def bm25_query_groups(
    query: str,
    *,
    aliases: Callable[[str, str], set[str]] | None = None,
    unicode_words: bool = False,
) -> list[frozenset[str]]:
    """Build groups of alternative terms per query word, optionally expanding toolkit aliases."""
    word_pattern = _UNICODE_WORD_RE if unicode_words else _ASCII_WORD_RE
    chunks = word_pattern.findall(query)
    if not chunks:
        return []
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
    return idfs, (total_length / doc_count if doc_count else 0.0) or 1.0


def bm25_term_score(
    term_frequency: int,
    document_length: int,
    average_length: float,
    idf: float,
    *,
    field_weight: float = 0.0,
) -> float:
    """Score a term with BM25 length normalization and optional exact field membership weight."""
    tf = term_frequency
    if tf:
        denom = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (document_length / average_length))
        field_weight += (tf * (_BM25_K1 + 1.0)) / denom
    return idf * field_weight


def _metadata_exact_match(item: Mapping[str, object], query: str) -> int:
    toolkit = item.get("toolkit")
    toolkit = toolkit.lower() if isinstance(toolkit, str) else ""
    function = item.get("function", item.get("name"))
    function = function.lower() if isinstance(function, str) else ""
    if toolkit and function and query == f"{toolkit}.{function}":
        return 2
    return int(query in (toolkit, function))


def _metadata_search_document(item: Mapping[str, object]) -> tuple[tuple[str, ...], Counter[str], int]:
    fields = tuple(value for key, value in item.items() if key != "next" and isinstance(value, str))
    counts = Counter(term for value in fields for term in tokenize_search_text(value, unicode_words=True))
    return fields, counts, counts.total()


def search_tool_metadata[T: Mapping[str, object]](
    items: Sequence[T],
    query: str,
    limit: int,
) -> list[T]:
    """Prefer exact identities, then token matches, ordered by word coverage within each tier."""
    raw_query = query.strip().lower()
    if not raw_query:
        return list(items[:limit])
    query_groups = bm25_query_groups(query, unicode_words=True)
    tokens_by_word: dict[str, set[str]] = {}
    for word in _UNICODE_WORD_RE.findall(query):
        tokens_by_word.setdefault(word.lower(), set()).update(tokenize_search_text(word, unicode_words=True))
    content_words = tokens_by_word.keys() - _STOP_WORDS or tokens_by_word.keys()
    documents = [_metadata_search_document(item) for item in items]
    idfs, average_length = bm25_corpus_stats(((counts.keys(), length) for _, counts, length in documents), query_groups)

    matches: list[tuple[int, float, int, T]] = []
    for item, (fields, counts, length) in zip(items, documents, strict=True):
        exact = _metadata_exact_match(item, raw_query)
        score = sum(
            max(bm25_term_score(counts[term], length, average_length, idfs[term]) for term in group)
            for group in query_groups
        )
        # Count each word once, even if it matches both a token and a substring.
        searchable = " ".join(fields).lower()
        covered = sum(
            word in searchable or any(term in counts for term in tokens_by_word[word]) for word in content_words
        )
        if exact or score or covered:
            matches.append((exact, score, covered, item))
    matches.sort(key=lambda match: (match[0], bool(match[1]), match[2], match[1]), reverse=True)
    return [item for _, _, _, item in matches[:limit]]
