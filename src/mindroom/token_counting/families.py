"""The local counter of each model: its own tokenizer where one runs locally, otherwise a scaled o200k_base estimate.

Each encoding loads in a background thread on first use, because tiktoken downloads its vocabulary then, without a
timeout, and no reply may wait for that. Until it has loaded, or when it cannot load, estimates are None and counts
use a stand-in (``token_counting.counts``).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache, partial

import tiktoken
import tiktoken.model

from mindroom.llm.provider import ModelIdentity, TokenCounter
from mindroom.logging_config import get_logger
from mindroom.token_counting.counts import utf8_byte_bound

__all__ = [
    "counter_for_model",
    "family_token_upper_bound",
    "finish_loading",
    "load_o200k",
    "o200k_counter",
    "openai_model_counter",
    "start_loading_o200k",
]

logger = get_logger(__name__)

_O200K = "o200k_base"
# o200k_harmony adds only special tokens, which plain text never encodes, so o200k_base counts its text exactly.
_O200K_ENCODINGS = frozenset({"o200k_base", "o200k_harmony"})
# How many tokens a family counts per o200k_base token, at most, over the samples in docs/architecture/token-counting.md.
_CLAUDE_MARGIN = 1.8
_GEMINI_MARGIN = 1.35
_OPENAI_MARGIN = 1.0
_OTHER_MARGIN = 1.25
_MAX_FAMILY_MARGIN = max(_CLAUDE_MARGIN, _GEMINI_MARGIN, _OPENAI_MARGIN, _OTHER_MARGIN)
_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-", "codex-")
# What Gemini charges for a PDF page, on any route that serves it: at most 1,120 tokens for the page's image, by its
# media resolution, plus the page's native text, under 900 on a typical page of prose.
_GEMINI_PDF_PAGE_TOKENS = 2_000
# tiktoken's cost grows with the square of a run without whitespace, so text is encoded in pieces of at most this many
# characters, each cut after a newline or before a word where one is near; a hard cut can add a token.
_PIECE_CHARS = 8_192
# How many pieces counts remember: every request a reply sizes repeats its system prompt and tools, and each reply
# repeats the conversation before it, so the pieces they start with recur.
_REMEMBERED_PIECES = 512
# A failed load starts again only after this pause: a download has no timeout, and counts would otherwise retry it.
_RETRY_SECONDS = 300.0


@dataclass
class _Encoder:
    """One tiktoken encoder once loaded, and whether its background load started."""

    value: tiktoken.Encoding | None = None
    started: bool = False
    # When a failed background load may start again.
    retry_at: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


# The encoders by tiktoken encoding name: o200k_base for every estimate, and the own encoding of an OpenAI model.
_encoders: dict[str, _Encoder] = {}


def _encoder(name: str) -> _Encoder:
    return _encoders.get(name) or _encoders.setdefault(name, _Encoder())


def _load(name: str) -> tiktoken.Encoding:
    """Return the encoder ``name``, loading it first; this blocks, and the first load may download its vocabulary."""
    encoder = _encoder(name)
    if encoder.value is None:
        with encoder.lock:
            if encoder.value is None:
                encoder.value = tiktoken.get_encoding(name)
    return encoder.value


def load_o200k() -> tiktoken.Encoding:
    """Return the o200k_base encoder, loading it first; this blocks, and the first load may download its vocabulary."""
    return _load(_O200K)


def finish_loading() -> None:
    """Block until every encoder whose background load started has loaded; a failed load raises its error."""
    for name, encoder in list(_encoders.items()):
        if encoder.started:
            _load(name)


def start_loading_o200k() -> None:
    """Start loading o200k_base in the background, so the first reply after a start counts with it."""
    _loaded(_O200K)


def _load_in_background(name: str) -> None:
    try:
        _load(name)
    except Exception:
        encoder = _encoder(name)
        encoder.retry_at = time.monotonic() + _RETRY_SECONDS
        encoder.started = False
        logger.warning(
            f"{name} did not load; token estimates use a quarter token per character, and compaction input and a "
            "compaction summary before it is stored their bytes, until a retry in five minutes loads it",
            exc_info=True,
        )


def _loaded(name: str) -> tiktoken.Encoding | None:
    """Return the encoder once loaded; the first call starts its load in a background thread and returns None.

    After a failed load, a call starts another once the pause has passed.
    """
    encoder = _encoder(name)
    if encoder.value is None and not encoder.started and time.monotonic() >= encoder.retry_at:
        encoder.started = True
        threading.Thread(target=_load_in_background, args=(name,), name=f"{name}-loader", daemon=True).start()
    return encoder.value


def _piece_end(text: str, start: int, end: int) -> int:
    """Return where a piece starting at ``start`` ends, at most at ``end``: just before a word, after a newline or a space.

    tiktoken's encodings start a new token there, so pieces cut there count as one encode does; a stretch without
    such a place is cut at ``end``, which can add a token.
    """
    newline = text.rfind("\n", start, end - 1)
    while newline >= start and text[newline + 1].isspace():
        newline = text.rfind("\n", start, newline)
    if newline >= start:
        return newline + 1
    space = text.rfind(" ", start + 1, end - 1)
    while space > start and text[space + 1].isspace():
        space = text.rfind(" ", start + 1, space)
    return space if space > start else end


@lru_cache(maxsize=_REMEMBERED_PIECES)
def _piece_length(encoder: tiktoken.Encoding, piece: str) -> int:
    return len(encoder.encode(piece, disallowed_special=()))


def _encoded_length(encoder: tiktoken.Encoding, text: str) -> int:
    total = 0
    start = 0
    while start < len(text):
        end = start + _PIECE_CHARS
        if end < len(text):
            end = _piece_end(text, start, end)
        total += _piece_length(encoder, text[start:end])
        start = end
    return total


def _encoding_tokens(name: str, text: str) -> int | None:
    encoder = _loaded(name)
    return None if encoder is None else _encoded_length(encoder, text)


def _scaled_o200k_tokens(margin: float, text: str) -> int | None:
    tokens = _encoding_tokens(_O200K, text)
    return None if tokens is None else math.ceil(tokens * margin)


def family_token_upper_bound(text: str) -> int:
    """Bound the local family estimates even if the shared encoder has yet to load."""
    bytes_bound = utf8_byte_bound(text)
    tokens = _encoding_tokens(_O200K, text)
    return max(bytes_bound, math.ceil(_MAX_FAMILY_MARGIN * (bytes_bound if tokens is None else tokens)))


def _own_encoding(name: str) -> str | None:
    """Return the encoding tiktoken maps an OpenAI model id to, or None for an id it does not know.

    A fine-tuned id (``ft:<base>:<org>::<id>``) maps by its base model, since tiktoken maps every ``ft:gpt-4`` prefix,
    fine-tunes of gpt-4.1 included, to cl100k_base.
    """
    if name.startswith("ft:"):
        name = name.removeprefix("ft:").split(":", 1)[0]
    try:
        encoding = tiktoken.model.encoding_name_for_model(name)
    except KeyError:
        return None
    return _O200K if encoding in _O200K_ENCODINGS else encoding


def _margin(name: str) -> float:
    if "claude" in name:
        return _CLAUDE_MARGIN
    if "gemini" in name:
        return _GEMINI_MARGIN
    if name.startswith(_OPENAI_PREFIXES):
        return _OPENAI_MARGIN
    return _OTHER_MARGIN


def counter_for_model(
    identity: ModelIdentity,
    *,
    local_encoder: bool = False,
    family: str | None = None,
) -> TokenCounter:
    """Return the counter of the model ``identity`` names.

    ``local_encoder`` says the route serves OpenAI's own models, so the tokenizer tiktoken maps the model id to is the
    model's own; any other route may serve another model under an OpenAI name, so the name only picks its estimate.
    ``family`` names the model family a route serves only, such as ``"claude"``, whose model ids need not name it.
    """
    name = identity.id.lower().rsplit("/", 1)[-1]
    if local_encoder and (encoding := _own_encoding(name)) is not None:
        return TokenCounter(estimate=partial(_encoding_tokens, encoding))
    served = family or name
    return TokenCounter(
        estimate=partial(_scaled_o200k_tokens, _margin(served)),
        pdf_page_tokens=_GEMINI_PDF_PAGE_TOKENS if "gemini" in served else None,
        image_patch_size=28 if "claude" in served else None,
    )


def o200k_counter() -> TokenCounter:
    """Return a counter of plain o200k_base tokens, for a budget set in them rather than in a model's own tokens."""
    return TokenCounter(estimate=partial(_encoding_tokens, _O200K))


def openai_model_counter(model_id: str) -> TokenCounter:
    """Return the counter of a model OpenAI serves itself, such as a realtime voice model."""
    return counter_for_model(ModelIdentity(id=model_id, provider="openai"), local_encoder=True)
