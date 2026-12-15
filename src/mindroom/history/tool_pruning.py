"""Versioned, lossless-to-storage projections of old tool results for model replay."""

from __future__ import annotations

import json
import re
from ast import literal_eval
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCacheState
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord

__all__ = [
    "PRUNED_TOOL_OUTPUT_VERSION",
    "SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS",
    "apply_pruned_tool_outputs",
    "can_prune_tool_outputs",
    "is_inline_prunable_tool_output",
    "is_prunable_tool_output",
    "live_tool_output_ids",
    "log_tool_output_pruning",
    "select_cold_turn_prune_ids",
    "select_mid_turn_tier1_prune_ids",
    "select_pre_reply_tier1_prune_ids",
    "tier1_min_headroom",
    "tier1_pruning_avoids_compaction",
    "tool_output_recovery_receipt",
]

logger = get_logger(__name__)

PRUNED_TOOL_OUTPUT_VERSION = 2
SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS = frozenset({1, 2})
_TOOL_OUTPUT_PRUNE_MIN_BYTES = 2_048
_SAVED_OUTPUT_KEY = "mindroom_tool_output"
_PROTECTED_TOOL_NAMES = frozenset({"tool_search", "read_tool_output"})
_PLACEHOLDER = "[Earlier tool output omitted from replay ("
_WORKER_HEADER = r"\[worker: [^\n]*\]\n"
_SHELL_RESULT_HEADER = rf"(?:{_WORKER_HEADER})?(?:(?:Exit code -?[0-9]+|Stopped after [0-9.e+-]+s\.)\n)?"
_SHELL_RECEIPT_WRAPPER = re.compile(
    r"(?:Exit code (?P<code>-?[1-9][0-9]{0,9})|"
    r"Stopped after [0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?s\.(?: No output file was saved\.)?)\nOutput:\n",
)


def _shell_omission_notice(stream: str) -> re.Pattern[str]:
    """Match the leading line emitted by ShellOutputBuffer.render_parts, not arbitrary output."""
    noun = stream or "output"
    line_kind = f"{stream} lines" if stream else "lines"
    tail = rf"Showing the last [0-9]+ of [0-9]+ {line_kind}"
    return re.compile(
        rf"\A\[(?:{tail}\. Pass a larger tail, or narrow the command\."
        rf"|(?:{noun.capitalize()}|{tail}; {noun}) truncated to the last "
        r"(?:[0-9]+ bytes(?: and [0-9]+ lines)?|[0-9]+ lines)\. Redirect command output to a file for complete results\.)\]\n",
    )


_STDOUT_OMISSION = _shell_omission_notice("")
_STDERR_OMISSION = _shell_omission_notice("stderr")

# LEGACY_COMPAT: Plain-text shell spill receipts (introduced in v2026.11.716).
# Legacy format: a generated spill name in the leading shell receipt line, after optional worker/status headers.
# Last legacy release: v2026.11.734; unified spills use the canonical saved_to_file envelope instead.
# Handling: retain the original status and saved path in v1/v2 pruning, without reading the file.
# Coverage: tests/test_tool_pruning.py::test_shell_parser_and_projection_preserve_status_and_the_spill_reference
_LEGACY_SPILL = re.compile(
    rf"(?P<header>{_SHELL_RESULT_HEADER})"
    r"\[(?:Inline preview clipped\. )?(?P<saved_clause>(?:Full output|First [0-9]+ (?:MiB|bytes)) saved to "
    r"(?:[^\n]*/)?mindroom_tool_outputs/shell-spill-[0-9a-f]{32}\.txt)"
    r"(?: \(inspect in parts with read_file offset/limit or grep/sed\)\.)?\](?=\n|\Z)",
)
_RENDERED = re.compile(rf"(?:Timed out\.\n)?{_SHELL_RESULT_HEADER}{re.escape(_PLACEHOLDER)}")
_AUTO_BACKGROUND = re.compile(
    rf"{_SHELL_RESULT_HEADER}Still running after [0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?s; "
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


def _prunable_text(message: Message, *, min_bytes: int = _TOOL_OUTPUT_PRUNE_MIN_BYTES) -> str | None:
    text = message.content
    if (
        message.role == "tool"
        and message.id
        and message.tool_call_id
        and isinstance(text, str)
        and message.tool_name not in _PROTECTED_TOOL_NAMES
        and not (message.images or message.audio or message.videos or message.files)
        and (not min_bytes or _byte_size(text) >= min_bytes)
        and _RENDERED.match(text) is None
    ):
        return text
    return None


def is_prunable_tool_output(message: Message) -> bool:
    """Keep small results, media, tool discovery schemas, and live or unreadable receipts verbatim."""
    text = _prunable_text(message)
    # Selection need not parse ordinary JSON; rendering and lookup still classify escaped receipts.
    return (
        text is not None
        and _AUTO_BACKGROUND.match(text) is None
        and (not _looks_like_saved_output(text) or _tool_output_source(text) != "verbatim")
    )


def is_inline_prunable_tool_output(message: Message, *, folded: bool = False) -> bool:
    """Return whether this is recallable inline text; folded results need not meet the pruning size floor."""
    text = _prunable_text(message, min_bytes=0 if folded else _TOOL_OUTPUT_PRUNE_MIN_BYTES)
    return text is not None and _tool_output_source(text) == "inline"


def _output_dict(text: str, *, allow_literal: bool) -> dict[str, object] | None:
    text = text.lstrip()
    if not text.startswith("{"):
        return None
    try:
        receipt = json.loads(text)
    except RecursionError:
        return None
    except ValueError:
        try:
            receipt = literal_eval(text) if allow_literal else None
        except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
            return None
    return receipt if isinstance(receipt, dict) else None


def _output_envelope(
    text: str,
    *,
    allow_literal: bool,
    serialized_outcome: bool = False,
    cli_line: bool = False,
) -> dict[str, object] | None:
    receipt = _output_dict(text, allow_literal=allow_literal)
    if receipt is None:
        return None
    if cli_line and (receipt.get("status") != "completed" or _SAVED_OUTPUT_KEY in receipt):
        return None
    if _SAVED_OUTPUT_KEY not in receipt:
        outcome = receipt.get("outcome")
        if serialized_outcome and isinstance(outcome, str):
            outcome = _output_dict(outcome, allow_literal=True)
        if isinstance(outcome, dict):
            receipt = outcome
    envelope = receipt.get(_SAVED_OUTPUT_KEY)
    return envelope if isinstance(envelope, dict) else None


def _saved_output_fields(envelope: dict[str, object] | None) -> tuple[str, int, dict[str, object]] | None:
    if envelope is not None and envelope.get("status") == "saved_to_file":
        path, size = envelope.get("path"), envelope.get("bytes")
        if isinstance(path, str) and path.strip() and type(size) is int and size >= 0:
            return path, size, envelope
    return None


def _tool_output_source(
    text: str,
) -> tuple[str, int, dict[str, object]] | re.Match[str] | Literal["inline", "verbatim"]:
    if saved := _saved_output_fields(_output_envelope(text, allow_literal=_looks_like_saved_output(text))):
        return saved
    if spill := _LEGACY_SPILL.match(text):
        return spill
    return "verbatim" if _AUTO_BACKGROUND.match(text) is not None or _looks_like_saved_output(text) else "inline"


def _cli_capture_batch(stdout: str) -> dict[str, object] | Literal["verbatim"] | None:
    if _SAVED_OUTPUT_KEY not in stdout:
        return None
    # CLI prints one JSON object per LF; a preview may contain Unicode line separators.
    lines = [line for line in stdout.split("\n") if line.strip()]
    if sum(line.lstrip().startswith("{") and (_SAVED_OUTPUT_KEY in line or '"outcome":' in line) for line in lines) < 2:
        return None
    receipts = []
    for line in lines:
        envelope = _output_envelope(line, allow_literal=False, serialized_outcome=True, cli_line=True)
        if envelope is None or (receipt := _capture_receipt(envelope, {})) is None:
            return "verbatim"  # Never publish only part of a possible batch.
        receipts.append(receipt)
    return {"status": "multiple_captures", "receipts": receipts}


def _receipt_stdout(body: str) -> dict[str, object] | Literal["verbatim"] | None:
    stdout, _, _ = body.partition("\nStderr:\n")
    envelope = _output_envelope(stdout, allow_literal=True, serialized_outcome=True)
    if envelope is None:
        if batch := _cli_capture_batch(stdout):
            return batch
        head, separator, _ = stdout.lstrip().partition("\n\n")
        if separator:
            envelope = _output_envelope(head, allow_literal=True, serialized_outcome=True)
    if envelope is None:
        return None
    notes = {key: envelope[key] for key in ("notices", "handoff", "subagent_receipt") if key in envelope}
    return _capture_receipt(envelope, notes)


def tool_output_recovery_receipt(
    text: str,
    *,
    appended_notice: str | None = None,
) -> dict[str, object] | Literal["verbatim"] | None:
    """Project recoverable captures, or keep an ambiguous batch verbatim."""
    if spill := _LEGACY_SPILL.match(text):
        return {"status": "saved_to_file", "receipt": f"{spill['header']}{spill['saved_clause']}"}
    if background := _AUTO_BACKGROUND.match(text):
        path, _, _ = text[background.end() :].partition("\n")
        log = path.removesuffix(" (receives ongoing stdout+stderr and ends with the exit status).")
        if log and log != path:
            return {"status": "running_in_background", "receipt": f"{background[0]}{log}"}
    notice = ""
    if appended_notice and text.endswith(suffix := f"\n\n{appended_notice}"):
        text = text.removesuffix(suffix)
        notice = appended_notice
    text = re.sub(rf"\A{_WORKER_HEADER}", "", text, count=1)
    shell = _SHELL_RECEIPT_WRAPPER.match(text)
    body = _STDOUT_OMISSION.sub("", text[shell.end() :] if shell is not None else text, count=1)
    if shell is None:
        # Successful completions place the stderr notice before stdout, after any stdout notice.
        body = _STDERR_OMISSION.sub("", body, count=1)
    receipt = _receipt_stdout(body)
    if not isinstance(receipt, dict):
        return receipt
    if notice:
        receipt["appended_notice"] = notice
    if shell is not None:
        if (code := shell["code"]) is not None:
            receipt["shell_exit_code"] = int(code)
        else:
            receipt["shell_timed_out"] = True
    return receipt


def _capture_receipt(envelope: dict[str, object], notes: dict[str, object]) -> dict[str, object] | None:
    if _saved_output_fields(envelope) is not None:
        keys = ("status", "path", "bytes", "exit_code", "timed_out", "truncated_at_bytes")
        return {**{key: envelope[key] for key in keys if key in envelope}, **notes}
    if envelope.get("status") == "error" and isinstance(envelope.get("error"), str):
        return {"status": "original_not_captured", **notes}
    return None


def _render_saved_output(path: str, size: int, envelope: dict[str, object]) -> str:
    status = ""
    saved = f"saved to {path}, {size:,} bytes"
    if envelope.get("auto_saved") is True:
        code, cap = envelope.get("exit_code"), envelope.get("truncated_at_bytes")
        if envelope.get("timed_out") is True:
            status = "Timed out.\n"
        if type(code) is int and code:
            status += f"Exit code {code}\n"
        if type(cap) is int and cap > 0:
            saved = f"first {size:,} bytes saved to {path} (capture limit {cap:,} bytes)"
    return f"{status}{_PLACEHOLDER}{saved}); inspect in parts with read_file if needed.]"


def _render_pruned_tool_output(
    message: Message,
    *,
    version: int = PRUNED_TOOL_OUTPUT_VERSION,
) -> str:
    """Render a stable replacement, retaining receipts needed to recover already saved output."""
    if version not in SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS:
        msg = f"Unsupported tool output pruning version: {version}"
        raise ValueError(msg)
    assert isinstance(message.content, str)
    text = message.content
    source = _tool_output_source(text)
    if isinstance(source, tuple):
        return _render_saved_output(*source)
    if isinstance(source, re.Match):
        return (
            f"{source['header']}{_PLACEHOLDER}{_byte_size(text):,} bytes). {source['saved_clause']}"
            " — inspect in parts with read_file if needed.]"
        )
    if source == "verbatim":
        return text
    error = "; error" if message.tool_call_error else ""
    prefix = f"{_PLACEHOLDER}{_byte_size(text):,} bytes{error})"
    # LEGACY_COMPAT: Inline pruning marks without a lookup hint.
    # Legacy format: session metadata marks a result with renderer version 1.
    # Last legacy release: v2026.11.723 as of this change; version 2 adds the read_tool_output hint.
    # Handling: keep version 1's projection byte identical so replay can retain its warm prefix.
    # Coverage: tests/test_tool_pruning.py::test_rendering_is_utf8_bounded_versioned_and_idempotent
    if version == 1:
        return f"{prefix}.]"
    return (
        f"{prefix}; call read_tool_output(tool_call_id={json.dumps(message.tool_call_id)}, "
        f"message_id={json.dumps(message.id)}) if needed.]"
    )


def apply_pruned_tool_outputs(messages: Sequence[Message], pruned_versions: Mapping[str, int]) -> list[Message]:
    """Replace only marked results; leave stored messages and tool-call pairing untouched."""
    if not pruned_versions:
        return list(messages)
    return [
        replace(message, content=_render_pruned_tool_output(message, version=version), compressed_content=None)
        if (version := pruned_versions.get(message.id)) is not None
        and version in SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS
        and is_prunable_tool_output(message)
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
