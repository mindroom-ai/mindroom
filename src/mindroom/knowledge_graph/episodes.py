"""Turn stored runs into graph episodes.

Episodes come only from what was said and what tools returned, never from text the model writes for the graph.
Each episode has one kind, because Graphiti records provenance per episode: ``conversation`` holds what people and the
agent said, each line labeled with its speaker's one name, and ``tool_results`` holds what the tools the model chose
returned. Each episode carries the agents and people it knows, whose names the extraction instructions list.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Literal

from mindroom.automations.steps import AUTOMATION_HOOK_PREFIX, is_automation_hook_source
from mindroom.config.knowledge_graph import KNOWLEDGE_GRAPH_SOURCE_ID
from mindroom.delegation.state import DELEGATION_FUNCTIONS
from mindroom.history.conversation_text import is_draft_run, one_line, run_requester, utterances
from mindroom.history.interrupted_replay import stored_prompt_index
from mindroom.history.session_runs import DELEGATION_SESSION_PREFIX
from mindroom.knowledge.search import FILE_MEMORY_SOURCE_ID, KNOWLEDGE_SEARCH_TOOL_NAME
from mindroom.knowledge_graph.store import EpisodeInput, EpisodeKind
from mindroom.matrix.visible_body import strip_matrix_rich_reply_fallback
from mindroom.redaction import redact_sensitive_data, redact_sensitive_text
from mindroom.run_metadata_keys import (
    GRAPH_RECALL_RUN_METADATA_KEY,
    GRAPH_UNPROVEN_PROMPT_RUN_METADATA_KEY,
    HOOK_SOURCE_RUN_METADATA_KEY,
    INTERACTIVE_SELECTION_RUN_METADATA_KEY,
)
from mindroom.user_turn_time import strip_user_turn_time_prefix

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from mindroom.config.knowledge_graph import KnowledgeGraphIngestConfig
    from mindroom.knowledge_graph.names import EntityNames, KnownEntity
    from mindroom.llm.runs import AnyRunRecord, ToolExecution
    from mindroom.session_storage.store import LoggedRun

__all__ = [
    "RUN_DONE",
    "RenderedEpisode",
    "classify_thread",
    "is_evidence",
    "newest_display_names",
    "render_episodes",
    "tool_arguments",
]

type _ThreadKind = Literal["conversation", "exploration", "delegation", "automation"]
type _Progress = tuple[int, int]

# The progress of a run that is fully covered, larger than any count of lines a split covers.
RUN_DONE = 1 << 30

# LEGACY_COMPAT: Historical knowledge_graph function names retained so pre-upgrade journal runs and
# shell invocations never pass is_evidence() as circular graph evidence.
_RETIRED_GRAPH_FUNCTIONS = (
    "search_graph",
    "graph_entity",
    "delete_graph_fact",
    "delete_graph_entity",
    "merge_graph_entities",
    "update_graph_entity_summary",
    "knowledge_graph_read",
    "knowledge_graph_write",
)
# The knowledge_graph tool's functions; their results came from the graph, so they are never evidence for it.
_GRAPH_FUNCTIONS = ("knowledge_graph", *_RETIRED_GRAPH_FUNCTIONS)
_CALL_TOOL_GRAPH_RE = re.compile(r"""\b(?:call_tool|tool)\s*\(\s*(?:name\s*=\s*)?['"]knowledge_graph['"]""")
_CLI_GRAPH_CALL_RE = re.compile(
    r"\bmindroom-agent\b[^\n;&|]*\btools\s+call\s+"
    r"(?:-\S+(?:\s+\S+)?\s+)*"
    r"['\"]?knowledge_graph(?:\.knowledge_graph|\s+knowledge_graph)?(?=['\"\s]|$)",
)
# Agno's reasoning functions return the model's own thoughts, and subagents, workflow participants, and Claude Code answer
# in another model's prose; a subagent's own tool results come in through its own session. A background job's collected
# result no longer says which tool produced it, so it could be either.
_PROSE_FUNCTIONS = (
    "think",
    "analyze",
    *DELEGATION_FUNCTIONS,
    "run_workflow",
    "get_workflow_run",
    "claude_send",
    "job",
)
_MAX_LISTED_CALLS = 20


@dataclass(frozen=True)
class RenderedEpisode:
    """One episode, how far into its conversation it reaches, and whose turns it holds."""

    episode: EpisodeInput
    # `(seq, lines)`: its newest run's place in the log and how many source items it covers, or RUN_DONE once all.
    progress: _Progress
    requester_id: str | None


def _iter_arg_strings(value: object) -> Iterator[str]:
    """Yield every raw string value nested inside a tool call's arguments."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_arg_strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _iter_arg_strings(item)


def _references_graph_lookup(text: str) -> bool:
    return (
        any(name in text for name in (*_RETIRED_GRAPH_FUNCTIONS, KNOWLEDGE_SEARCH_TOOL_NAME))
        or "knowledge_graph.knowledge_graph" in text
        or _CLI_GRAPH_CALL_RE.search(text) is not None
        or _CALL_TOOL_GRAPH_RE.search(text) is not None
    )


def is_evidence(execution: ToolExecution) -> bool:
    """Return whether a tool call observed something, rather than returning the graph or a model's prose."""
    if execution.tool_name in (*_GRAPH_FUNCTIONS, *_PROSE_FUNCTIONS):
        return False
    if execution.tool_name == "call_tool" and (execution.tool_args or {}).get("name") in (
        *_GRAPH_FUNCTIONS,
        KNOWLEDGE_SEARCH_TOOL_NAME,
    ):
        return False
    if execution.tool_name == "claude_agent_write" and (execution.tool_args or {}).get("action") == "send":
        return False
    if execution.tool_name == KNOWLEDGE_SEARCH_TOOL_NAME:
        return bool(_observed(execution))
    # A shell, script, workflow, or `mindroom-agent` call can look the graph up too, directly or through the
    # knowledge search, and returns its facts as output; inspect every raw argument string (unclipped, unescaped),
    # matching bare `knowledge_graph` only on wrapper invocations so unrelated paths/URLs remain evidence.
    return not any(_references_graph_lookup(text) for text in _iter_arg_strings(execution.tool_args or {}))


def _observed(execution: ToolExecution, *, independent_only: bool = False) -> str:
    """Return a call's result, excluding graph hits and, for strict evidence, file-memory hits from knowledge search."""
    result = execution.result or ""
    if execution.tool_name != KNOWLEDGE_SEARCH_TOOL_NAME:
        return result
    try:
        hits = json.loads(result)
    except json.JSONDecodeError:
        # The search's no-result and failure texts hold no documents.
        return ""
    if not isinstance(hits, list):
        return ""
    excluded = (KNOWLEDGE_GRAPH_SOURCE_ID, FILE_MEMORY_SOURCE_ID) if independent_only else (KNOWLEDGE_GRAPH_SOURCE_ID,)
    documents = [hit for hit in hits if hit["meta_data"].get("source") not in excluded]
    return json.dumps(documents, indent=2, ensure_ascii=False) if documents else ""


def classify_thread(turns: Sequence[LoggedRun], automation_thread_ids: set[str]) -> _ThreadKind:
    """Return what a thread is, from its session, its root run's trusted hook source, or the threads automations recorded."""
    if not turns:
        return "conversation"
    # The first turn created; a root that waited for an approval keeps its creation time but not its place in the log.
    root = min((turn.run for turn in turns), key=lambda run: (run.created_at, run.run_id))
    if (root.session_id or "").startswith(DELEGATION_SESSION_PREFIX):
        return "delegation"
    metadata = root.metadata or {}
    hook_source = metadata.get(HOOK_SOURCE_RUN_METADATA_KEY)
    if hook_source == f"{AUTOMATION_HOOK_PREFIX}exploration":
        return "exploration"
    if isinstance(hook_source, str) and is_automation_hook_source(hook_source):
        return "automation"
    # LEGACY_COMPAT: Automation runs stored without their hook source.
    # Legacy format: Run metadata had no `hook_source` key, so a stored automation run looks like a conversation.
    # Last legacy release: v2026.10.316; replacement: v2026.10.317 stores the trusted hook source on every run.
    # Handling: A thread whose root was recorded in `tracking/automations/threads.json` counts as an automation thread.
    # Coverage: tests/test_knowledge_graph_episodes.py::test_classify_thread_uses_the_root_hook_source_then_automation_threads.
    if metadata.get("thread_id") in automation_thread_ids:
        return "automation"
    return "conversation"


def render_episodes(
    turns: Sequence[LoggedRun],
    *,
    thread_kind: _ThreadKind,
    episode_kind: EpisodeKind,
    agent_name: str,
    settings: KnowledgeGraphIngestConfig,
    names: EntityNames,
    display_names: Mapping[str, str],
    first_run_offset: int = 0,
) -> list[RenderedEpisode]:
    """Render one kind of episode from turns in log order, at most ``max_episode_chars`` each, split at run boundaries.

    ``names`` names each agent and person, so each speaks under one name and agents never as people, and
    ``display_names`` holds each person's newest display name outside draft turns, so a turn stored without one,
    such as a stopped turn, names them as earlier turns did. ``first_run_offset`` skips its committed source prefix.
    """
    # Exploration and delegated prompts come from an agent, and their answers restate the tool results.
    if thread_kind == "automation" or (episode_kind == "conversation" and thread_kind in ("exploration", "delegation")):
        return []
    rendered: list[RenderedEpisode] = []
    lines: list[str] = []
    calls: list[str] = []
    speakers: list[KnownEntity] = []
    newest: AnyRunRecord | None = None
    progress: _Progress | None = None

    def flush() -> None:
        if lines and newest is not None and progress is not None:
            known = names.known_entities(agent_name, speakers)
            episode = _episode(episode_kind, lines, newest, settings, calls, known)
            rendered.append(RenderedEpisode(episode, progress, run_requester(newest)))
        lines.clear()
        calls.clear()
        speakers.clear()

    speaker = partial(names.speaker, display_names=display_names, own_agent=agent_name)
    cap = settings.max_episode_chars
    for index, (seq, run) in enumerate(turns):
        items = _episode_items(
            run,
            episode_kind,
            settings,
            speaker,
            names.is_human_sender,
            start=first_run_offset if index == 0 else 0,
        )
        if not items:
            continue
        # Runs stay whole where they fit and share an episode only with the same day and requester, so relative dates
        # resolve against the right day and each episode's cost belongs to one person.
        if (
            lines
            and newest is not None
            and (
                _size(lines) + _size([line for _, line, _, _ in items]) > cap
                or _day(run) != _day(newest)
                or run_requester(run) != run_requester(newest)
            )
        ):
            flush()
        for covered, line, call, said_by in items:
            # The next line's source position is how many items this piece covers, even across omitted lines.
            if lines and _size(lines) + len(line) + 1 > cap:
                progress = (seq, covered)
                flush()
            lines.append(line)
            if call is not None:
                calls.append(call)
            speakers.append(said_by)
            newest = run
        progress = (seq, RUN_DONE)
    flush()
    return rendered


def newest_display_names(turns: Sequence[LoggedRun]) -> dict[str, str]:
    """Return the newest display name each sender's messages outside draft turns carry, in log order."""
    return {
        said.sender: said.display_name
        for turn in turns
        if not is_draft_run(turn.run)
        for said in utterances(turn.run)
        if said.sender is not None and said.display_name is not None
    }


def _day(run: AnyRunRecord) -> str:
    return datetime.fromtimestamp(run.created_at, UTC).date().isoformat()


def _without_reply_fallback(text: str) -> str:
    body = strip_user_turn_time_prefix(text)
    reply = strip_matrix_rich_reply_fallback(body) if body.startswith(("> <@", "> * <@")) else body
    return text.removesuffix(body) + reply if reply.strip() else ""


def _episode_items(
    run: AnyRunRecord,
    episode_kind: EpisodeKind,
    settings: KnowledgeGraphIngestConfig,
    speaker: Callable[[str | None], KnownEntity],
    is_human_sender: Callable[[str | None], bool],
    *,
    start: int,
) -> list[tuple[int, str, str | None, KnownEntity]]:
    """Return pending evidence with its position in the run, line, call description, and speaker."""
    if is_draft_run(run):
        return []  # Drafts are not evidence for background extraction.
    metadata = run.metadata or {}
    recalled = metadata.get(GRAPH_RECALL_RUN_METADATA_KEY) is True
    if episode_kind == "conversation":
        unproven_prompt = None
        if recalled and (
            metadata.get(INTERACTIVE_SELECTION_RUN_METADATA_KEY) is True
            or metadata.get(GRAPH_UNPROVEN_PROMPT_RUN_METADATA_KEY) is True
        ):
            index = stored_prompt_index(run.messages)
            if index < len(run.messages):
                unproven_prompt = run.messages[index]
        # Matrix copies are context even without the original or with recall off. After recall, keep human speakers and
        # drop generated Matrix reply prefixes, not arbitrary Markdown or the meaning of pasted text.
        spoken = [
            (index, speaker(said.sender), said.unredacted)
            for index, said in enumerate(utterances(run))
            if index >= start
            and said.message is not unproven_prompt
            and not said.message.meta.own_thread_message
            and said.message.meta.agent_relay != "own"
            and (not recalled or (said.message.meta.agent_relay is None and is_human_sender(said.sender)))
        ]
        # A speaker's name holds no colon, since Graphiti reads a speaker up to the first colon.
        return [
            (index, f"{by.name}: {one_line(_clean(text, settings.max_episode_chars))}", None, by)
            for index, by, raw in spoken
            if (text := _without_reply_fallback(raw) if recalled else raw)
        ]
    executions = (execution for execution in run.tools or [] if is_evidence(execution))
    items = []
    # Apply the recall filter after numbering: omitted results still occupy their original cursor slots.
    for index, execution in enumerate(executions):
        if index < start or (recalled and execution.tool_name != KNOWLEDGE_SEARCH_TOOL_NAME):
            continue
        result = _observed(execution, independent_only=recalled)
        if recalled and not result:
            continue
        call = execution.tool_name if recalled else f"{execution.tool_name} {_digest(execution)}"
        line = _tool_line(execution, result, settings, include_arguments=not recalled)
        items.append((index, line, call, speaker(None)))
    return items


def _episode(
    kind: EpisodeKind,
    lines: list[str],
    last_run: AnyRunRecord,
    settings: KnowledgeGraphIngestConfig,
    calls: Sequence[str],
    known_entities: tuple[KnownEntity, ...],
) -> EpisodeInput:
    metadata = last_run.metadata or {}
    description = f"{kind}: room {metadata.get('room_id')} thread {metadata.get('thread_id')}"
    if calls:
        listed = ", ".join(calls[:_MAX_LISTED_CALLS])
        more = f" and {len(calls) - _MAX_LISTED_CALLS} more" if len(calls) > _MAX_LISTED_CALLS else ""
        description = f"{description}; calls: {listed}{more}"
    return EpisodeInput(
        kind=kind,
        name=f"{kind} {last_run.session_id} {last_run.run_id}",
        body="\n".join(lines)[: settings.max_episode_chars],
        source_description=description,
        reference_time=datetime.fromtimestamp(last_run.created_at, UTC),
        known_entities=known_entities,
    )


def _tool_line(
    execution: ToolExecution,
    result: str,
    settings: KnowledgeGraphIngestConfig,
    *,
    include_arguments: bool,
) -> str:
    outcome = "error" if execution.is_error else "result"
    output = _clean(result, settings.max_tool_result_chars)
    # Clipped to half a result, so arguments and result together stay within an episode.
    arguments = tool_arguments(execution)[: settings.max_tool_result_chars // 2] if include_arguments else ""
    return f"call {execution.tool_name}({arguments}) {outcome}: {output}"


def tool_arguments(execution: ToolExecution) -> str:
    """Return a tool call's arguments as canonical JSON with credential-like values redacted."""
    redacted = redact_sensitive_data(execution.tool_args or {}, max_string_length=500)
    return json.dumps(redacted, sort_keys=True, default=str)


def _digest(execution: ToolExecution) -> str:
    return hashlib.sha256(tool_arguments(execution).encode()).hexdigest()[:12]


def _clean(text: str, limit: int) -> str:
    # Redaction scans a little past the limit, so a credential cut at the edge is still caught, and keeps its input
    # under the redaction size limit.
    return redact_sensitive_text(text.strip(), max_length=limit)


def _size(lines: Sequence[str]) -> int:
    return sum(len(line) + 1 for line in lines)
