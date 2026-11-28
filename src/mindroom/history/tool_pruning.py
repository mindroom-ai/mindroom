"""Versioned, lossless-to-storage projections of old tool results for model replay."""

from __future__ import annotations

import json
import re
from ast import literal_eval
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger
from mindroom.shell.spill_receipt import SHELL_RESULT_HEADER, extract_shell_spill_receipt

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCacheState
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord

__all__ = [
    "PRUNED_TOOL_OUTPUT_VERSION",
    "TOOL_OUTPUT_PRUNE_MIN_BYTES",
    "apply_pruned_tool_outputs",
    "can_prune_tool_outputs",
    "is_prunable_tool_output",
    "live_tool_output_ids",
    "log_tool_output_pruning",
    "render_pruned_tool_output",
    "select_cold_turn_prune_ids",
    "select_mid_turn_tier1_prune_ids",
    "select_pre_reply_tier1_prune_ids",
    "tier1_min_headroom",
    "tier1_pruning_avoids_compaction",
]

logger = get_logger(__name__)

PRUNED_TOOL_OUTPUT_VERSION = 1
TOOL_OUTPUT_PRUNE_MIN_BYTES = 2_048
_SAVED_OUTPUT_KEY = "mindroom_tool_output"
_PROTECTED_TOOL_NAMES = frozenset({"tool_search"})
_PLACEHOLDER = "[Earlier tool output omitted from replay ("
_RENDERED = re.compile(rf"{SHELL_RESULT_HEADER}{re.escape(_PLACEHOLDER)}")
_AUTO_BACKGROUND = re.compile(
    rf"{SHELL_RESULT_HEADER}Still running after [0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?s; "
    r"moved to the background \(PID [0-9]+\)\.\nLog: ",
)


def log_tool_output_pruning(
    event: str,
    scope_key: str,
    pruned_count: int,
    before_tokens: int,
    after_tokens: int,
    cache: PromptCacheState,
) -> None:
    """Report effective pruning, without logging any tool output."""
    logger.info(
        event,
        scope=scope_key,
        pruned_count=pruned_count,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        cache_status=cache.status,
        cache_reason=cache.reason,
    )


def _byte_size(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


def _looks_like_saved_output(text: str) -> bool:
    # A truncated receipt may still have its path even if its status did not survive.
    return _SAVED_OUTPUT_KEY in text and (
        "saved_to_file" in text
        or (text.lstrip().removeprefix("[").lstrip().startswith("{") and ('"path"' in text or "'path'" in text))
    )


def is_prunable_tool_output(message: Message) -> bool:
    """Keep small results, media, tool discovery schemas, and live or unreadable receipts verbatim."""
    return (
        message.role == "tool"
        and bool(message.id and message.tool_call_id)
        and isinstance(message.content, str)
        and message.tool_name not in _PROTECTED_TOOL_NAMES
        and not (message.images or message.audio or message.videos or message.files)
        and _byte_size(message.content) >= TOOL_OUTPUT_PRUNE_MIN_BYTES
        and _RENDERED.match(message.content) is None
        and _AUTO_BACKGROUND.match(message.content) is None
        and (
            not _looks_like_saved_output(message.content)
            or extract_shell_spill_receipt(message.content) is not None
            or _saved_output(message.content) is not None
        )
    )


def _saved_output(text: str) -> tuple[str, int] | None:
    text = text.lstrip()
    if not text.startswith("{"):
        return None
    try:
        receipt = json.loads(text)
    except RecursionError:
        return None
    except ValueError:
        try:
            receipt = literal_eval(text) if _looks_like_saved_output(text) else None
        except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
            return None
    if not isinstance(receipt, dict):
        return None
    outcome = receipt.get("outcome")
    if _SAVED_OUTPUT_KEY not in receipt and isinstance(outcome, dict):
        receipt = outcome
    envelope = receipt.get(_SAVED_OUTPUT_KEY)
    if isinstance(envelope, dict) and envelope.get("status") == "saved_to_file":
        path, size = envelope.get("path"), envelope.get("bytes")
        if isinstance(path, str) and path.strip() and type(size) is int and size >= 0:
            return path, size
    return None


def render_pruned_tool_output(
    message: Message,
    *,
    version: int = PRUNED_TOOL_OUTPUT_VERSION,
) -> str:
    """Render a stable replacement, retaining receipts needed to recover already saved output."""
    if version != 1:
        msg = f"Unsupported tool output pruning version: {version}"
        raise ValueError(msg)
    assert isinstance(message.content, str)
    text = message.content
    if saved := _saved_output(text):
        path, size = saved
        return f"{_PLACEHOLDER}saved to {path}, {size:,} bytes); inspect in parts with read_file if needed.]"
    size = _byte_size(text)
    if spill := extract_shell_spill_receipt(text):
        return (
            f"{spill.header}{_PLACEHOLDER}{size:,} bytes). {spill.saved_clause}"
            " — inspect in parts with read_file if needed.]"
        )
    if _AUTO_BACKGROUND.match(text) is not None or _looks_like_saved_output(text):
        return text
    error = "; error" if message.tool_call_error else ""
    return f"{_PLACEHOLDER}{size:,} bytes{error}).]"


def apply_pruned_tool_outputs(messages: Sequence[Message], pruned_versions: Mapping[str, int]) -> list[Message]:
    """Replace only marked results; leave stored messages and tool-call pairing untouched."""
    if not pruned_versions:
        return list(messages)
    return [
        replace(message, content=render_pruned_tool_output(message, version=version), compressed_content=None)
        if (version := pruned_versions.get(message.id)) == 1 and is_prunable_tool_output(message)
        else message
        for message in messages
    ]


def _prune_ids(messages: Iterable[Message], already_pruned: Mapping[str, int]) -> tuple[str, ...]:
    return tuple(msg.id for msg in messages if msg.id not in already_pruned and is_prunable_tool_output(msg))


def select_cold_turn_prune_ids(
    visible_runs: Sequence[AnyRunRecord],
    *,
    already_pruned: Mapping[str, int],
) -> tuple[str, ...]:
    """Select older results, leaving the last visible run untouched."""
    return _prune_ids((msg for run in visible_runs[:-1] for msg in run.messages), already_pruned)


def _before_recent_results(messages: Sequence[Message], protect: int) -> Sequence[Message]:
    if protect <= 0:
        return messages
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "tool":
            protect -= 1
            if protect == 0:
                return messages[:index]
    return ()


def select_pre_reply_tier1_prune_ids(
    visible_runs: Sequence[AnyRunRecord],
    *,
    already_pruned: Mapping[str, int],
    protect_recent_tool_outputs: int = 2,
) -> tuple[str, ...]:
    """Select old results and the latest run's results before its protected tail."""
    if not visible_runs:
        return ()
    older = _prune_ids((msg for run in visible_runs[:-1] for msg in run.messages), already_pruned)
    recent = _before_recent_results(visible_runs[-1].messages, protect_recent_tool_outputs)
    return (*older, *_prune_ids(recent, already_pruned))


def select_mid_turn_tier1_prune_ids(
    messages: Sequence[Message],
    *,
    already_pruned: Mapping[str, int],
    protect_recent_tool_outputs: int = 2,
) -> tuple[str, ...]:
    """Keep the entire live turn, plus the newest tool results across the conversation."""
    newest_answer = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "assistant"), 0)
    older = _before_recent_results(messages, protect_recent_tool_outputs)[:newest_answer]
    return _prune_ids((message for message in older if message.from_history), already_pruned)


def live_tool_output_ids(visible_runs: Sequence[AnyRunRecord]) -> set[str]:
    """Return the ids that can still replay as tool results in the visible conversation."""
    return {message.id for run in visible_runs for message in run.messages if message.role == "tool"}


def tier1_pruning_avoids_compaction(
    *,
    before_tokens: int,
    effective_after_tokens: int,
    target_tokens: int,
    limit_tokens: int | None,
    allows_prefix_mutation: bool,
) -> bool:
    """Require a fit, with extra savings and room when the prefix may still be useful."""
    if effective_after_tokens > target_tokens or (limit_tokens is not None and effective_after_tokens > limit_tokens):
        return False
    headroom = tier1_min_headroom(target_tokens)
    return allows_prefix_mutation or (
        effective_after_tokens <= target_tokens - headroom and before_tokens - effective_after_tokens >= headroom
    )


def tier1_min_headroom(target_tokens: int) -> int:
    """Require ten percent of the target as relief, bounded to 1,000 to 8,000 tokens."""
    return min(8_000, max(1_000, target_tokens // 10))


def can_prune_tool_outputs(
    model: ModelProvider,
    request: ModelRequest,
    runs: Sequence[AnyRunRecord],
    *,
    allowed: bool,
) -> bool:
    """Require permission to prune and preserve exact replay for paused runs and strict thinking prefixes."""
    if not allowed or any(run.status == RunStatus.paused for run in runs):
        return False
    strict = model.capabilities.strict_thinking_prefix
    return strict is None or not strict(request)
