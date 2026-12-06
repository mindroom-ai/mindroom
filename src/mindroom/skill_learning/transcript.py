"""Bounded, redacted evidence and cheap learning signals from stored conversations."""

from __future__ import annotations

import json
import re
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.agent_loop.run import own_model_messages
from mindroom.automations.steps import is_automation_hook_source
from mindroom.constants import (
    HOOK_SOURCE_RUN_METADATA_KEY,
    REDACTION_MAX_TEXT_INPUT_CHARS,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.history.conversation_text import one_line, run_requester, utterances
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.history.run_checkpoint import is_recovered_run
from mindroom.history.run_visibility import replays_in_scope, run_in_scope
from mindroom.history.types import owner_scope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root
from mindroom.redaction import redact_sensitive_text
from mindroom.turn_origin import TurnIntent

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.history.conversation_text import Utterance
    from mindroom.llm.messages import Message
    from mindroom.session_storage.types import ConversationSession

__all__ = [
    "P3Evidence",
    "build_session_digest",
    "build_standing_context_index",
    "is_human_run",
    "p3_signals",
    "run_called_skill_manage",
    "turn_p3_evidence",
    "unreviewed_runs",
]

_CUE = re.compile(
    r"\b(?:always|never|from now on|don['\u2019]t|stop using|instead|actually|standing rule|remember|prefer)\b|\brule\s*:",
    re.IGNORECASE,
)
_AUTOMATED = re.compile(
    r"^(?:[\s⏰🤖⚡*_>\-])*\[?(?:automated (?:task|trigger|workflow)|(?:scheduled|cron|external) "
    r"(?:task|trigger|job|workflow))\b|_Note: Automated task - follow-up expected when complete\._",
    re.IGNORECASE,
)
_RETRY = re.compile(r"\b(?:retry|try again|continue|resume|re-run|rerun)\b", re.IGNORECASE)
_RULE = re.compile(r"^(?:#+\s|[-*+]\s|\d+[.)]\s)|\b(?:must|only|require|avoid)\b", re.IGNORECASE)
_SKILL_READ_TOOLS = frozenset({"skill", "read_skill", "load_skill"})


def unreviewed_runs(
    session: ConversationSession,
    *,
    after_run_id: str | None = None,
    include_interrupted: bool = False,
) -> list[RunRecord]:
    """Return scoped runs after a watermark, or the whole replay when the watermark is missing.

    Include hidden interrupted runs only for retry detection; their messages are not model evidence.
    """
    scope = owner_scope(session)
    runs: list[RunRecord] = []
    for run in session.runs:
        if run.run_id == after_run_id:
            runs.clear()
        elif isinstance(run, RunRecord) and (
            replays_in_scope(run, scope)
            or (include_interrupted and run.parent_run_id is None and run_in_scope(run, scope) and _interrupted(run))
        ):
            runs.append(run)
    return runs


def _called_skill_manage(message: Message) -> bool:
    return any((call.get("function") or {}).get("name") == "skill_manage" for call in message.tool_calls or ())


def run_called_skill_manage(run: RunRecord | None) -> bool:
    """Return whether the turn called skill_manage directly or via tool search."""
    return run is not None and (
        any(tool.tool_name == "skill_manage" for tool in run.tools or ())
        or any(_called_skill_manage(message) for message in own_model_messages(run))
    )


def _human_messages(
    parts: Sequence[Utterance],
    is_human_sender: Callable[[str], bool] | None,
) -> list[str]:
    return [
        part.unredacted
        for part in parts
        if part.kind == "said"
        and (part.sender is None or is_human_sender is None or is_human_sender(part.sender))
        and not _AUTOMATED.search(part.unredacted)
    ]


def _human_turn(
    run: RunRecord,
    is_human_sender: Callable[[str], bool] | None,
) -> tuple[list[Utterance], list[str]] | None:
    metadata = run.metadata or {}
    intent = metadata.get(TURN_INTENT_RUN_METADATA_KEY)
    if is_automation_hook_source(metadata.get(HOOK_SOURCE_RUN_METADATA_KEY)) or intent not in (
        None,
        TurnIntent.USER_MESSAGE,
        TurnIntent.ROUTER_HANDOFF,
    ):
        return None
    if is_human_sender is not None and (requester := run_requester(run)) is not None and not is_human_sender(requester):
        return None
    parts = utterances(run, agent_work=True)
    humans = _human_messages(parts, is_human_sender)
    if not humans and any(part.kind == "said" for part in parts):
        return None
    return parts, humans


def is_human_run(run: RunRecord, is_human_sender: Callable[[str], bool] | None = None) -> bool:
    """Return whether this stored turn can contribute evidence to skill learning."""
    return _human_turn(run, is_human_sender) is not None


def _tool_results(parts: Sequence[Utterance]) -> list[Message]:
    return [part.message for part in parts if part.kind == "tool_result" and not part.message.from_history]


def _recovery_pairs(tools: Sequence[Message]) -> list[tuple[Message, Message | None]]:
    """Prefer a later success of the same tool, otherwise pair with a possible workaround."""
    pairs: list[tuple[Message, Message | None]] = []
    success: Message | None = None
    same_tool: dict[str | None, Message] = {}
    for tool in reversed(tools):
        if tool.tool_call_error:
            pairs.append((tool, same_tool.get(tool.tool_name, success)))
        else:
            success = same_tool[tool.tool_name] = tool
    return pairs[::-1]


def _loaded_skill(tool: Message) -> str | None:
    if tool.tool_call_error or tool.tool_name not in _SKILL_READ_TOOLS or not isinstance(tool.content, str):
        return None
    with suppress(ValueError):
        payload = json.loads(tool.content)
        if isinstance(payload, dict) and "error" not in payload and isinstance(name := payload.get("skill_name"), str):
            return name
    return None


def _interrupted(run: RunRecord) -> bool:
    return (
        run.status in {RunStatus.cancelled, RunStatus.error} or is_interrupted_replay_run(run) or is_recovered_run(run)
    )


@dataclass
class P3Evidence:
    """Bounded observations since the last review; a retry cue still needs a preceding interrupted run."""

    error_count: int = 0
    recovery: bool = False
    repeated_error: bool = False
    correction: bool = False
    skill_error: bool = False
    retry_candidate: bool = False

    def merge(self, other: P3Evidence) -> None:
        """Accumulate evidence across turns without retaining tool names, arguments, or messages."""
        self.error_count = min(2, self.error_count + other.error_count)
        self.recovery |= other.recovery
        self.repeated_error |= other.repeated_error
        self.correction |= other.correction
        self.skill_error |= other.skill_error
        self.retry_candidate |= other.retry_candidate

    def signals(self, *, retried: bool = False) -> tuple[str, ...]:
        """Return the qualifying signals, excluding an unconfirmed retry cue."""
        return tuple(
            name
            for name, present in (
                ("real_friction", retried or self.repeated_error or (self.error_count >= 2 and self.recovery)),
                ("human_correction", self.correction),
                ("loaded_skill_with_error", self.skill_error),
            )
            if present
        )


def _turn_evidence(parts: Sequence[Utterance], humans: Sequence[str]) -> P3Evidence:
    tools = _tool_results(parts)
    pairs = _recovery_pairs(tools)
    loaded = skill_error = False
    for tool in tools:
        skill_error |= loaded and bool(tool.tool_call_error)
        loaded |= _loaded_skill(tool) is not None
    return P3Evidence(
        error_count=min(2, len(pairs)),
        recovery=any(recovery is not None for _, recovery in pairs),
        repeated_error=any(count >= 2 for count in Counter(tool.tool_name for tool, _ in pairs).values()),
        correction=any(_CUE.search(text) for text in humans),
        skill_error=skill_error,
        retry_candidate=any(_RETRY.search(text) for text in humans),
    )


def turn_p3_evidence(
    run: RunRecord,
    *,
    previous: RunRecord | None = None,
    is_human_sender: Callable[[str], bool] | None = None,
) -> P3Evidence:
    """Evaluate a completed run and check its predecessor for a possible retry."""
    if (turn := _human_turn(run, is_human_sender)) is None:
        return P3Evidence()
    parts, humans = turn
    evidence = _turn_evidence(parts, humans)
    if not evidence.retry_candidate:
        evidence.retry_candidate = _retried(previous, run, humans, is_human_sender)
    return evidence


def _repeated_tool(failed: RunRecord, following: RunRecord) -> bool:
    return any(
        (first.tool_name, first.tool_args) == (second.tool_name, second.tool_args)
        for first in failed.tools or ()
        for second in following.tools or ()
    )


def _retried(
    previous: RunRecord | None,
    run: RunRecord,
    humans: Sequence[str],
    is_human_sender: Callable[[str], bool] | None,
) -> bool:
    if previous is None or not _interrupted(previous) or (turn := _human_turn(previous, is_human_sender)) is None:
        return False
    _, earlier = turn
    return bool(set(earlier).intersection(humans)) or _repeated_tool(previous, run)


def p3_signals(
    runs: Sequence[RunRecord],
    *,
    is_human_sender: Callable[[str], bool] | None = None,
) -> tuple[str, ...]:
    """Find real friction, human correction, and an error after a successful skill load without a model call."""
    evidence = P3Evidence()
    interrupted: RunRecord | None = None
    retried = False
    for run in runs:
        if (human_turn := _human_turn(run, is_human_sender)) is None:
            continue
        parts, humans = human_turn
        turn = _turn_evidence(parts, humans)
        if interrupted is not None and not retried:
            retried = turn.retry_candidate or _retried(interrupted, run, humans, is_human_sender)
        evidence.merge(turn)
        interrupted = run if _interrupted(run) else None
    return evidence.signals(retried=retried)


def _preview(text: str, limit: int) -> str:
    # The shared redactor uses a bounded lookahead past the output cap so clipping cannot sever a credential.
    return one_line(redact_sensitive_text(text, max_length=limit))


def _describe_tool(tool: Message) -> str:
    args = tool.tool_args
    call = f"{tool.tool_name or 'tool'}({args})" if args else tool.tool_name or "tool"
    return f"{_preview(call, 125)}: {_preview(tool.get_content_string(), 235)}"


def build_session_digest(
    runs: Sequence[RunRecord],
    *,
    summary: str | None = None,
    max_chars: int = 12_000,
    is_human_sender: Callable[[str], bool] | None = None,
) -> str:
    """Render evidence, reserving space for corrections, tool failures and possible recovery, and outcomes."""
    humans: list[tuple[bool, str]] = []
    failures: list[str] = []
    outcomes: list[str] = []
    loaded: set[str] = set()
    index = 0
    for run in runs:
        if (turn := _human_turn(run, is_human_sender)) is None:
            continue
        parts, messages = turn
        index += 1
        humans.extend((bool(_CUE.search(text)), f"- Turn {index}: {_preview(text, 850)}") for text in messages)
        tools = _tool_results(parts)
        loaded.update(name for tool in tools if (name := _loaded_skill(tool)))
        for failed, recovery in _recovery_pairs(tools):
            line = f"- Turn {index} failed: {_describe_tool(failed)}"
            if recovery is not None:
                line += f" → possible recovery: {_describe_tool(recovery)}"
            failures.append(line)
        final = next(
            (
                part.unredacted
                for part in reversed(parts)
                if part.kind == "reply" and not part.message.tool_calls and not part.message.from_history
            ),
            "",
        )
        if final or _interrupted(run):
            status = "interrupted" if _interrupted(run) else run.status.value.lower()
            outcomes.append(f"- Turn {index} ({status}): {_preview(final, 410) or '(no final reply)'}")

    header = f"Session: {index} turns. Loaded skills: {_preview(', '.join(sorted(loaded)), 650) or '(none)'}"
    if summary:
        header += f"\nEarlier compaction summary: {_preview(summary, max(0, min(1_200, max_chars // 10)))}"
    humans.reverse()  # Prefer recent messages within each priority.
    sections = (
        ("Human messages", "\n".join(line for _, line in sorted(humans, key=lambda entry: not entry[0]))),
        ("Failed tools and possible recovery", "\n".join(reversed(failures))),
        ("Final assistant outcomes", "\n".join(reversed(outcomes))),
    )
    sections = tuple((f"\n\n{title}:\n", text) for title, text in sections if text)
    budget = max(0, max_chars - len(header) - sum(len(title) for title, _ in sections))
    shares = [min(len(text), budget // len(sections)) for _, text in sections]
    spare = budget - sum(shares)
    for (title, text), share in zip(sections, shares, strict=True):
        extra = min(spare, len(text) - share)
        header += title + text[: share + extra]
        spare -= extra
    return header[: max(0, max_chars)]


def build_standing_context_index(
    config: Config,
    workspace_root: Path,
    agent_name: str,
    *,
    max_chars: int = 24_000,
) -> str:
    """Extract redacted headings and standing rules from no-follow workspace context files and MEMORY.md."""
    agent = config.get_agent(agent_name)
    configured = agent.context_files if agent.private is None else agent.private.context_files or ()
    paths = dict.fromkeys(Path(path) for path in (*configured, "MEMORY.md"))
    sections = []
    with suppress(FileNotFoundError), open_directory_within_root(workspace_root) as workspace_fd:
        for path in paths:
            try:
                data = read_regular_file_within_root(workspace_fd, path, max_bytes=REDACTION_MAX_TEXT_INPUT_CHARS)
                text = redact_sensitive_text(data.decode("utf-8"))
            except (OSError, ValueError):
                continue
            rules: dict[str, None] = {}
            in_fence = False
            for raw in text.splitlines():
                line = raw.strip()
                if line.startswith(("```", "~~~")):
                    in_fence = not in_fence
                elif not in_fence and (_RULE.search(line) or _CUE.search(line)):
                    rules.setdefault(line[:360], None)
            if rules:
                sections.append(f"{_preview(path.as_posix(), 200)}:\n" + "\n".join(rules))
    return "\n\n".join(section[: max_chars // len(sections)] for section in sections)[: max(0, max_chars)]
