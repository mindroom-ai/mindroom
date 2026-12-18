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
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Literal

from mindroom.automations.steps import AUTOMATION_HOOK_PREFIX, is_automation_hook_source
from mindroom.config.knowledge_graph import KNOWLEDGE_GRAPH_SOURCE_ID
from mindroom.delegation.state import DELEGATION_FUNCTIONS
from mindroom.history.conversation_text import is_draft_run, one_line, run_requester, utterances
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.history.run_checkpoint import is_recovered_run
from mindroom.history.session_runs import DELEGATION_SESSION_PREFIX
from mindroom.knowledge.search import KNOWLEDGE_SEARCH_TOOL_NAME
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import EpisodeInput, EpisodeKind
from mindroom.llm.runs import RunRecord
from mindroom.matrix.visible_body import strip_matrix_rich_reply_fallback
from mindroom.memory.prompting import redact_memory_text, strip_user_turn_time_prefix
from mindroom.redaction import redact_sensitive_data, redact_sensitive_text
from mindroom.run_metadata_keys import GRAPH_MEMORY_INPUT_KEY, HOOK_SOURCE_RUN_METADATA_KEY
from mindroom.session_storage.codec import source_event_ids

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from mindroom.config.knowledge_graph import KnowledgeGraphIngestConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.names import EntityNames, KnownEntity
    from mindroom.llm.runs import AnyRunRecord, ToolExecution
    from mindroom.session_storage.store import LoggedRun
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "RUN_DONE",
    "RenderedEpisode",
    "classify_thread",
    "human_input_record",
    "is_evidence",
    "newest_display_names",
    "render_episodes",
    "render_human_episodes",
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
# Skip only direct memory instructions; the extractor handles ambiguous prose.
_MEMORY_COMMAND = re.compile(
    r"(?:@\S+\s+)?(?:(?:can|could|would|will) you\s+)?(?:please[, ]+)?"
    r"(?:remember\b|(?:don['\u2019]t\s+)?forget\b|(?:save|store)\s*:|"
    r"(?:save|store|add|update|correct|delete|remove)\s+"
    r"(?:(?:(?:a|the|this|that|my|your)\s+)?memor(?:y|ies)\b|"
    r"(?:(?:this|that)\s+)?(?:in|to)\s+(?:(?:my|your)\s+)?memory\b))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RenderedEpisode:
    """One episode, how far into its conversation it reaches, and whose turns it holds."""

    episode: EpisodeInput
    # `(seq, lines)`: its newest run's place in the log and how many of its lines it covers, or RUN_DONE once all.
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


def _observed(execution: ToolExecution) -> str:
    """Return a call's result, keeping only the documents a knowledge search returns beside the agent's graph facts."""
    result = execution.result or ""
    if execution.tool_name != KNOWLEDGE_SEARCH_TOOL_NAME:
        return result
    try:
        hits = json.loads(result)
    except json.JSONDecodeError:
        # The search's no-result and failure texts hold no documents.
        return ""
    documents = (
        [hit for hit in hits if hit["meta_data"].get("source") != KNOWLEDGE_GRAPH_SOURCE_ID]
        if isinstance(hits, list)
        else []
    )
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
) -> list[RenderedEpisode]:
    """Render one kind of episode from turns in log order, at most ``max_episode_chars`` each, split at run boundaries.

    ``names`` names each agent and person, so each speaks under one name and agents never as people, and
    ``display_names`` holds each person's newest display name outside draft turns, so a turn stored without one,
    such as a stopped turn, names them as earlier turns did.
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
    for seq, run in turns:
        items = _episode_items(run, episode_kind, settings, speaker)
        if not items:
            continue
        # Runs stay whole where they fit and share an episode only with the same day and requester, so relative dates
        # resolve against the right day and each episode's cost belongs to one person.
        if (
            lines
            and newest is not None
            and (
                _size(lines) + _size([line for line, _, _ in items]) > cap
                or _day(run) != _day(newest)
                or run_requester(run) != run_requester(newest)
            )
        ):
            flush()
        for covered, (line, call, said_by) in enumerate(items):
            # Only a run larger than the cap is split; each piece records how many of the run's lines it reaches, so
            # pieces cut at another size after a settings change resume where the old ones stopped.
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


def human_input_record(
    sources: Sequence[tuple[str, str]],
    *,
    previously_claimed: AbstractSet[str],
    source_count: int,
    agent: str,
    requester: str,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> dict[str, object]:
    """Bind already authenticated originals to this graph and keep only bounded, redacted input."""
    cap = config.knowledge_graph.ingest.max_episode_chars
    return {
        "graph": graph_scope(agent, config, runtime_paths, identity).graph_name,
        "sender": requester,
        "source_count": source_count,
        "admitted": [event_id for event_id, _ in sources if event_id not in previously_claimed],
        "sources": [
            [event_id, redact_memory_text(strip_matrix_rich_reply_fallback(strip_user_turn_time_prefix(text)))[:cap]]
            for event_id, text in sources
        ],
    }


def _graph_admission(run: RunRecord, graph_name: str, requester: str | None) -> dict[str, object] | None:
    proof = (run.metadata or {}).get(GRAPH_MEMORY_INPUT_KEY)
    if isinstance(proof, dict) and proof.get("graph") == graph_name and proof.get("sender") == requester:
        return proof
    return None


def _graph_source_policies(
    attempts: Sequence[LoggedRun],
    graph_name: str,
) -> tuple[set[tuple[str, str]], set[str]]:
    """Collect affirmative admissions and singleton mutation vetoes from this session only."""
    admitted: set[tuple[str, str]] = set()
    excluded: set[str] = set()
    for _, run in attempts:
        if not isinstance(run, RunRecord):
            continue
        requester = run_requester(run)
        proof = _graph_admission(run, graph_name, requester)
        if proof is None or requester is None:
            continue
        actual = source_event_ids(run.metadata)
        first = proof.get("admitted")
        if isinstance(first, list):
            admitted.update(
                (event_id, requester) for event_id in first if isinstance(event_id, str) and event_id in actual
            )
        if proof.get("source_count") != 1:
            continue  # A batch cannot attribute a mutation to any one sibling.
        if not any(
            call.tool_name == "memory" and (call.tool_args or {}).get("action") in ("add", "update", "delete")
            for call in run.tools or ()
        ):
            continue
        sources = proof.get("sources")
        if isinstance(sources, list) and len(sources) == 1:
            source = sources[0]
            if isinstance(source, list) and len(source) == 2 and isinstance(source[0], str) and source[0] in actual:
                excluded.add(source[0])
    return admitted, excluded


def render_human_episodes(
    completed: Sequence[LoggedRun],
    attempts: Sequence[LoggedRun],
    *,
    after: _Progress,
    graph_name: str,
    agent_name: str,
    settings: KnowledgeGraphIngestConfig,
    names: EntityNames,
    display_names: Mapping[str, str],
    bot_ids: AbstractSet[str],
) -> list[RenderedEpisode]:
    """Project eligible input from the redaction-checked turns, with vetoes from the same snapshot's whole log.

    The first eligible occurrence owns the event's position, even if the cursor is already past it.
    Unfinished attempts can prove the original admission or a veto, never supply episode text.
    """
    episodes: list[RenderedEpisode] = []
    admitted, seen = _graph_source_policies(attempts, graph_name)
    for seq, run in completed:
        if not isinstance(run, RunRecord) or is_recovered_run(run) or is_interrupted_replay_run(run):
            continue
        requester = run_requester(run)
        if requester is None or requester in bot_ids or is_draft_run(run):
            continue
        proof = _graph_admission(run, graph_name, requester)
        # A Steer can leave a completed run for tool replay without a terminal model answer.
        if proof is None or run.terminal_answer() is None:
            continue
        sources = proof.get("sources")
        if not isinstance(sources, list):
            continue
        answered = source_event_ids(run.metadata)
        by = names.speaker(requester, display_names=display_names, own_agent=agent_name)
        known = names.known_entities(agent_name, [by])
        # Keep the original indices even when a source is skipped, so retries resume at the same place.
        for index, source in enumerate(sources, 1):
            if not isinstance(source, list) or len(source) != 2 or not all(isinstance(item, str) for item in source):
                continue
            event_id, text = source
            if (
                event_id in seen
                or event_id not in answered
                or (event_id, requester) not in admitted
                or not event_id.startswith("$")
            ):
                continue
            seen.add(event_id)
            progress = (seq, index)
            if progress <= after or not text.strip() or _MEMORY_COMMAND.match(text.lstrip()):
                continue
            episode = _episode(
                "memory_human",
                [f"{by.name}: {one_line(_clean(text, settings.max_episode_chars))}"],
                run,
                settings,
                (),
                known,
            )
            # A source is one stable episode, independent of batches, run IDs and ingestion settings.
            episodes.append(
                RenderedEpisode(
                    replace(episode, name=f"memory_human {event_id}"),
                    progress,
                    requester,
                ),
            )
    return episodes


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


def _episode_items(
    run: AnyRunRecord,
    episode_kind: EpisodeKind,
    settings: KnowledgeGraphIngestConfig,
    speaker: Callable[[str | None], KnownEntity],
) -> list[tuple[str, str | None, KnownEntity]]:
    """Return a run's lines of one kind with who said each or called its tool, and the call each tool result lists."""
    if is_draft_run(run):
        return []  # Drafts are not evidence for background extraction.
    if episode_kind == "conversation":
        spoken = [(speaker(said.sender), said.unredacted) for said in utterances(run)]
        # A speaker's name holds no colon, since Graphiti reads a speaker up to the first colon.
        return [(f"{by.name}: {one_line(_clean(text, settings.max_episode_chars))}", None, by) for by, text in spoken]
    executions = [execution for execution in run.tools or [] if is_evidence(execution)]
    return [
        (_tool_line(execution, settings), f"{execution.tool_name} {_digest(execution)}", speaker(None))
        for execution in executions
    ]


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


def _tool_line(execution: ToolExecution, settings: KnowledgeGraphIngestConfig) -> str:
    outcome = "error" if execution.is_error else "result"
    output = _clean(_observed(execution), settings.max_tool_result_chars)
    # Clipped to half a result, so arguments and result together stay within an episode.
    arguments = tool_arguments(execution)[: settings.max_tool_result_chars // 2]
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
