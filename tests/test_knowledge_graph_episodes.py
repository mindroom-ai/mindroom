"""Stored runs become graph episodes: speakers labeled, tool results kept as observations, secrets and noise removed."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from itertools import accumulate
from typing import TYPE_CHECKING, Literal

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.knowledge_graph import KNOWLEDGE_GRAPH_SOURCE_ID, KnowledgeGraphIngestConfig
from mindroom.config.main import Config
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.delegation.state import DELEGATION_FUNCTIONS
from mindroom.history.conversation_text import own_thread_message
from mindroom.knowledge.file_memory_knowledge import resolve_agent_file_memory_knowledge
from mindroom.knowledge.read_protocol import SOURCE_PATH_KEY, SearchHit
from mindroom.knowledge.refresh_worker import _refresh_knowledge_binding
from mindroom.knowledge.search import FILE_MEMORY_SOURCE_ID, AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.knowledge.utils import _resolve_agent_knowledge_access, resolve_agent_knowledge_access_async
from mindroom.knowledge_graph.episodes import (
    RUN_DONE,
    RenderedEpisode,
    classify_thread,
    is_evidence,
    newest_display_names,
    render_episodes,
)
from mindroom.knowledge_graph.names import entity_names
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.run_metadata_keys import (
    HOOK_SOURCE_RUN_METADATA_KEY,
    INTERACTIVE_SELECTION_RUN_METADATA_KEY,
    RECALL_SOURCES_RUN_METADATA_KEY,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.session_storage.store import LoggedRun
from mindroom.tool_system.registry import builtin_tool_registry
from tests.knowledge_test_support import patch_vector_store  # noqa: F401
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.knowledge_graph.store import EpisodeKind

ROOM = "!room:example.test"
THREAD = "$thread"
SETTINGS = KnowledgeGraphIngestConfig()
# Matrix IDs of configured agents, as the entity registry resolves them.
AGENTS = {"@mindroom_research:example.test": "research", "@mindroom_mind:example.test": "mind"}
NAMES = entity_names(
    Config(agents={"mind": AgentConfig(display_name="Mind"), "research": AgentConfig(display_name="Research Bot")}),
    AGENTS,
)
type _ThreadKind = Literal["conversation", "exploration", "delegation", "automation"]


def _run(
    run_id: str,
    *,
    created_at: int = 1_760_000_000,
    prompt: str | None = None,
    answer: str = "Atlas ships Friday.",
    tools: list[ToolExecution] | None = None,
    hook_source: str | None = None,
) -> RunRecord:
    metadata: dict[str, object] = {"room_id": ROOM, "thread_id": THREAD, "requester_id": "@alice:example.test"}
    if hook_source is not None:
        metadata[HOOK_SOURCE_RUN_METADATA_KEY] = hook_source
    user_text = (
        prompt if prompt is not None else render_msg_tag(sender="@alice:example.test", body="When does Atlas ship?")
    )
    return RunRecord(
        run_id=run_id,
        session_id=f"{ROOM}:{THREAD}",
        agent_id="mind",
        created_at=created_at,
        metadata=metadata,
        messages=[Message(role="user", content=user_text), Message(role="assistant", content=answer)],
        tools=tools or [],
    )


def _logged(runs: list[RunRecord]) -> list[LoggedRun]:
    """Place the runs in a conversation's log in the order given."""
    return [LoggedRun(seq, run) for seq, run in enumerate(runs, 1)]


def _episodes(
    runs: list[RunRecord],
    thread_kind: _ThreadKind,
    settings: KnowledgeGraphIngestConfig = SETTINGS,
) -> list[RenderedEpisode]:
    """Render both episode kinds, conversation first, as ingestion does."""
    return [
        rendered
        for episode_kind in ("conversation", "tool_results")
        for rendered in _render(runs, episode_kind, settings, thread_kind)
    ]


def _render(
    runs: list[RunRecord],
    episode_kind: EpisodeKind,
    settings: KnowledgeGraphIngestConfig = SETTINGS,
    thread_kind: _ThreadKind = "conversation",
    *,
    first_run_offset: int = 0,
) -> list[RenderedEpisode]:
    return render_episodes(
        _logged(runs),
        thread_kind=thread_kind,
        episode_kind=episode_kind,
        agent_name="mind",
        settings=settings,
        names=NAMES,
        display_names=newest_display_names(_logged(runs)),
        first_run_offset=first_run_offset,
    )


def _tool(name: str, result: str, /, **args: object) -> ToolExecution:
    return ToolExecution(tool_call_id=f"call-{name}", tool_name=name, tool_args=args, result=result)


def test_conversation_run_renders_speakers_and_a_separate_tool_episode() -> None:
    """People and the agent are labeled, and tool results become their own observation episode."""
    run = _run("r1", tools=[_tool("get_issue", "Issue 42: Atlas launch, owner @bob", repo="acme/atlas", number=42)])

    rendered = _episodes([run], "conversation")

    conversation, tool_results = (item.episode for item in rendered)
    assert conversation.kind == "conversation"
    assert conversation.body.splitlines() == [
        "alice: When does Atlas ship?",
        "Mind: Atlas ships Friday.",
    ]
    assert conversation.source_description == f"conversation: room {ROOM} thread {THREAD}"
    assert tool_results.kind == "tool_results"
    assert 'get_issue({"number": 42, "repo": "acme/atlas"})' in tool_results.body
    assert "Issue 42: Atlas launch, owner @bob" in tool_results.body
    assert tool_results.source_description.startswith(f"tool_results: room {ROOM} thread {THREAD}; calls: get_issue ")
    assert conversation.reference_time == datetime.fromtimestamp(1_760_000_000, UTC)
    assert [item.progress for item in rendered] == [(1, RUN_DONE)] * 2


def test_ordinary_replies_are_evidence_only_in_their_original_turn() -> None:
    """A stored reply is evidence; Matrix context copies add none, even without a visible original run."""
    original = _run("original")
    follow_up = _run("follow-up", prompt="The launch team is ready.", answer="I'll notify them.")
    follow_up.messages[:0] = [
        own_thread_message(render_msg_tag(sender="@mindroom_mind:example.test", body=body, sent_by_you=True))
        for body in ("Atlas ships Friday.", "A post without a stored turn.")
    ]

    [conversation] = _render([original, follow_up], "conversation")

    assert conversation.episode.body.splitlines() == [
        "alice: When does Atlas ship?",
        "Mind: Atlas ships Friday.",
        "alice: The launch team is ready.",
        "Mind: I'll notify them.",
    ]


def test_recalled_turn_keeps_only_human_conversation_and_no_generic_tool_results() -> None:
    """A recalled turn's model prose, other agents' posts, and even plain calculator results are not evidence."""
    run = _run(
        "recalled",
        prompt="<messages>"
        + render_msg_tag(sender="@alice:example.test", body="The crew arrived.")
        + render_msg_tag(sender="@mindroom_research:example.test", body="Other model's prose.")
        + "</messages>",
        tools=[_tool("calculate", '{"result": 5}', a=2, b=3)],
    )
    run.messages.insert(
        0,
        own_thread_message(render_msg_tag(sender="@mindroom_mind:example.test", body="Own copy.", sent_by_you=True)),
    )
    run.metadata = {**(run.metadata or {}), RECALL_SOURCES_RUN_METADATA_KEY: ["knowledge_graph"]}

    [conversation] = _render([run], "conversation")
    assert conversation.episode.body == "alice: The crew arrived."
    assert _render([run], "tool_results") == []


@pytest.mark.parametrize("recalled", [False, True])
def test_configured_bot_is_not_a_human_speaker_in_recalled_evidence(recalled: bool) -> None:
    """Use the configured account ID, not a person link or its shared display name."""
    bot = "@external-bot:example.test"
    config = Config.model_validate(
        {
            "agents": {"mind": {"display_name": "Mind"}},
            "bot_accounts": [bot],
            "knowledge_graph": {"aliases": {"Operator": [bot]}},
        },
    )
    run = _run("mixed", answer="")
    run.messages = [
        Message(role="user", content=render_msg_tag(sender=bot, body="The bot found a lens.")),
        Message(role="user", content=render_msg_tag(sender="@alice:example.test", body="I brought a mirror.")),
    ]
    run.metadata = {**(run.metadata or {}), RECALL_SOURCES_RUN_METADATA_KEY: ["knowledge_graph"] if recalled else []}
    [episode] = render_episodes(
        _logged([run]),
        thread_kind="conversation",
        episode_kind="conversation",
        agent_name="mind",
        settings=SETTINGS,
        names=entity_names(config, {}),
        display_names={bot: "Operator", "@alice:example.test": "Operator"},
    )
    assert ("The bot found a lens." in episode.episode.body) is not recalled
    assert "I brought a mirror." in episode.episode.body


def test_recalled_selection_keeps_other_human_context() -> None:
    """Only the selected prompt is excluded; other speakers in the same stored run supply evidence."""
    run = _run("selection", prompt="The user selected: Review")
    context = render_msg_tag(sender="@bob:example.test", body="Door is open.")
    run.messages.insert(0, Message(role="user", content=context))
    run.metadata = {
        **(run.metadata or {}),
        RECALL_SOURCES_RUN_METADATA_KEY: ["knowledge_graph"],
        INTERACTIVE_SELECTION_RUN_METADATA_KEY: True,
    }

    [conversation] = _render([run], "conversation")
    assert conversation.episode.body == "bob: Door is open."


def test_no_tools_draft_runs_are_not_graph_evidence() -> None:
    """A draft supplies no utterances, display names, or tool evidence to its thread's episodes."""
    human = _run(
        "human",
        prompt=render_msg_tag(sender="@alice:example.test", display_name="Alice", body="When does Atlas ship?"),
        tools=[_tool("get_issue", "Atlas launch is Friday.")],
    )
    draft = _run(
        "draft",
        created_at=1_760_000_060,
        prompt=render_msg_tag(sender="@alice:example.test", display_name="Draft name", body="Draft request."),
        answer="Unconfirmed draft text.",
        tools=[_tool("read_page", "Draft observation.")],
    )
    draft.metadata = {**(draft.metadata or {}), TURN_RESTRICTIONS_KEY: {"denied": [], "no_tools": True}}
    runs = [human, draft]

    conversation, tool_results = _episodes(runs, classify_thread(_logged(runs), set()))

    assert conversation.episode.body.splitlines() == ["Alice: When does Atlas ship?", "Mind: Atlas ships Friday."]
    assert [entity.name for entity in conversation.episode.known_entities] == ["Mind", "Alice"]
    assert tool_results.episode.body == "call get_issue({}) result: Atlas launch is Friday."
    assert conversation.progress == tool_results.progress == (1, RUN_DONE)


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        # A coalesced prompt names each sender, with no colon inside the name, since Graphiti ends a speaker at one.
        pytest.param(
            [("@alice:x", "Bob owns Atlas."), ("@bob:x", "No, Carol does now.")],
            ["alice: Bob owns Atlas.", "bob: No, Carol does now."],
            id="people",
        ),
        # Another agent's reply, or a hook post from this agent's account, is not something a person said.
        pytest.param(
            [
                ("@mindroom_research:example.test", "I checked: Bob owns Atlas now."),
                ("@mindroom_mind:example.test", "[posted automatically by hook]"),
            ],
            ["Research Bot: I checked: Bob owns Atlas now.", "Mind: [posted automatically by hook]"],
            id="agents",
        ),
    ],
)
def test_each_sender_in_a_prompt_is_labeled(messages: list[tuple[str, str]], expected: list[str]) -> None:
    """Each message of a prompt is labeled with who sent it."""
    prompt = (
        "<messages>" + "".join(render_msg_tag(sender=sender, body=body) for sender, body in messages) + "</messages>"
    )

    conversation = _episodes([_run("r1", prompt=prompt)], "conversation")[0].episode

    assert conversation.body.splitlines()[:2] == expected


def test_a_person_speaks_under_the_newest_display_name_they_used() -> None:
    """One label per person: their newest display name, without symbols, else their username; agents by display name."""
    earlier = _run("r1", prompt=render_msg_tag(sender="@alice:example.test", display_name="Ally", body="Hi."))
    later = _run(
        "r2",
        created_at=1_760_000_060,
        prompt="<messages>"
        + render_msg_tag(sender="@alice:example.test", display_name="Alice: Example \U0001f495", body="Ship date?")
        + render_msg_tag(sender="@bob:example.test", display_name="\U0001f525\U0001f525", body="Friday.")
        + "</messages>",
    )

    conversation = _episodes([earlier, later], "conversation")[0].episode

    assert conversation.body.splitlines() == [
        "Alice Example: Hi.",
        "Mind: Atlas ships Friday.",
        "Alice Example: Ship date?",
        "bob: Friday.",
        "Mind: Atlas ships Friday.",
    ]
    assert [(entity.name, entity.kind) for entity in conversation.known_entities] == [
        ("Mind", "agent"),
        ("Alice Example", "person"),
        ("bob", "person"),
    ]


def test_an_alias_entry_names_the_person_behind_a_matrix_id() -> None:
    """An entry listing a person's Matrix ID labels their lines with its name, whatever display name they use."""
    config = Config(
        agents={"mind": AgentConfig(display_name="Mind"), "research": AgentConfig(display_name="Research Bot")},
        knowledge_graph={"aliases": {"Alice Vale": ["@alice:example.test", "Al"]}},
    )
    run = _run("r1", prompt=render_msg_tag(sender="@alice:example.test", display_name="Ally", body="Ship date?"))

    [rendered] = render_episodes(
        _logged([run]),
        thread_kind="conversation",
        episode_kind="conversation",
        agent_name="mind",
        settings=SETTINGS,
        names=entity_names(config, AGENTS),
        display_names=newest_display_names(_logged([run])),
    )

    assert rendered.episode.body.splitlines() == ["Alice Vale: Ship date?", "Mind: Atlas ships Friday."]
    assert [entity.name for entity in rendered.episode.known_entities] == ["Mind", "Alice Vale"]


def test_an_interrupted_turn_adds_what_was_said_but_not_its_rendered_answer() -> None:
    """A stopped turn's answer is a summary that can quote tool previews, which must not read as the agent's words.

    The agent's earlier reply that the turn's thread context carried is its words, as after a completed turn.
    """
    run = _run("r1", answer='The `search_graph` tool finished with output preview "- Alice owns Project Atlas"')
    run.messages.insert(0, Message(role="assistant", content="\n\nAtlas moved to Monday."))
    assert run.metadata is not None
    run.metadata["mindroom_replay_state"] = "interrupted"

    conversation = _episodes([run], "conversation")[0].episode

    assert conversation.body.splitlines() == ["Mind: Atlas moved to Monday.", "alice: When does Atlas ship?"]


def test_prompts_mindroom_wrote_are_nobodys_words() -> None:
    """A job follow-up's prompt and an automation's turn inside a conversation never read as a person's words."""
    follow_up = _run(
        "r1",
        prompt=render_msg_tag(sender="@alice:example.test", body="[RUNTIME UPDATE, NOT A USER MESSAGE] Collect jobs."),
        answer="The deploy finished.",
    )
    assert follow_up.metadata is not None
    follow_up.metadata[TURN_INTENT_RUN_METADATA_KEY] = "job_follow_up"
    automation = _run(
        "r2",
        created_at=1_760_000_060,
        hook_source="automation/todo_poke",
        answer="Poked.",
        tools=[_tool("list_todos", "3 open todos for Atlas")],
    )

    conversation, tool_results = _episodes(
        [_run("r0", created_at=1_759_999_000), follow_up, automation],
        "conversation",
    )

    assert conversation.episode.body.splitlines() == [
        "alice: When does Atlas ship?",
        "Mind: Atlas ships Friday.",
        "Mind: The deploy finished.",
    ]
    # The automation's tool results are still observations.
    assert "3 open todos for Atlas" in tool_results.episode.body


def test_exploration_thread_renders_only_tool_results() -> None:
    """The agent's own synthesis in an exploration thread is never evidence."""
    run = _run("r1", answer="I think Bob owns everything.", tools=[_tool("list_repos", "acme/atlas, acme/beacon")])

    rendered = _episodes([run], "exploration")

    assert [item.episode.kind for item in rendered] == ["tool_results"]
    assert "Bob owns everything" not in rendered[0].episode.body


def test_work_delegated_by_another_agent_renders_only_tool_results() -> None:
    """A delegated task's prompt was written by the calling agent, so it is never recorded as something a person said."""
    run = _run("r1", prompt="Find who owns Atlas.", tools=[_tool("list_repos", "acme/atlas")])
    run.session_id = "delegate:general:mind:0123abcd"

    thread_kind = classify_thread(_logged([run]), set())
    rendered = _episodes([run], thread_kind)

    assert [item.episode.kind for item in rendered] == ["tool_results"]
    assert "Find who owns Atlas" not in rendered[0].episode.body


def test_automation_thread_renders_nothing() -> None:
    """Maintenance threads such as dreaming are not about the world."""
    assert _episodes([_run("r1")], "automation") == []


@pytest.mark.parametrize(
    "tools",
    [
        # Graph lookups and edits (both consolidated and pre-upgrade retired names) are never evidence.
        pytest.param(
            [_tool("knowledge_graph", "Alice leads Atlas", action="search", query="Atlas")],
            id="graph-read",
        ),
        pytest.param(
            [
                _tool(
                    "knowledge_graph",
                    "Deleted the fact 'Alice leads Atlas'.",
                    action="delete_fact",
                    fact_id="f1",
                ),
            ],
            id="graph-write",
        ),
        pytest.param(
            [_tool("knowledge_graph_read", "Alice leads Atlas", action="search", query="Atlas")],
            id="retired-graph-read-v2",
        ),
        pytest.param(
            [
                _tool(
                    "knowledge_graph_write",
                    "Deleted the fact 'Alice leads Atlas'.",
                    action="delete_fact",
                    fact_id="f1",
                ),
            ],
            id="retired-graph-write-v2",
        ),
        pytest.param([_tool("search_graph", "Alice leads Atlas", query="Atlas")], id="retired-graph-read"),
        pytest.param(
            [_tool("delete_graph_fact", "Deleted the fact 'Alice leads Atlas'.", fact_id="f1")],
            id="retired-graph-write",
        ),
        # A shell or minimal-mode lookup returns the graph's facts as its output; the whole command is searched.
        pytest.param(
            [
                _tool(
                    "bash",
                    "Alice leads Atlas",
                    command="cd /work && "
                    + "echo setup; " * 60
                    + "mindroom-agent tools call knowledge_graph.knowledge_graph --json '{}'",
                ),
            ],
            id="shell-lookup",
        ),
        pytest.param(
            [
                _tool(
                    "bash",
                    "Alice leads Atlas",
                    command="cd /work && "
                    + "echo setup; " * 60
                    + "mindroom-agent tools call knowledge_graph search_graph --json '{}'",
                ),
            ],
            id="retired-shell-lookup",
        ),
        # A graph edit through a shell echoes the facts and names it changed.
        pytest.param(
            [
                _tool(
                    "bash",
                    "Deleted the fact 'Alice leads Atlas'.",
                    command="mindroom-agent tools call knowledge_graph.knowledge_graph_write --json '{}'",
                ),
            ],
            id="shell-edit",
        ),
        pytest.param(
            [
                _tool(
                    "bash",
                    "Deleted the fact 'Alice leads Atlas'.",
                    command="mindroom-agent tools call knowledge_graph delete_graph_fact --json '{}'",
                ),
            ],
            id="retired-shell-edit",
        ),
        # A graph-enabled agent's knowledge search returns graph facts beside its documents, directly or through a shell.
        pytest.param(
            [_tool("search_knowledge_base", '[{"meta_data": {"source": "knowledge_graph"}}]', query="Atlas owner")],
            id="knowledge-search-of-only-graph-facts",
        ),
        pytest.param([_tool("search_knowledge_base", "No documents found", query="Atlas owner")], id="no-documents"),
        pytest.param(
            [
                _tool(
                    "bash",
                    "- Alice leads Project Atlas",
                    command="mindroom-agent tools call search_knowledge_base --json '{}'",
                ),
            ],
            id="shell-knowledge-search",
        ),
        # `think` and `analyze` return the model's own thoughts, not anything a tool observed.
        pytest.param([_tool("think", "Maybe Bob owns Atlas", thought="Maybe Bob owns Atlas")], id="reasoning"),
        # A subagent's answer is another model's prose; its own tool results come in through its own session.
        pytest.param(
            [_tool(name, "Bob owns Atlas, I think.", task="Who owns Atlas?") for name in DELEGATION_FUNCTIONS],
            id="subagent",
        ),
        # A job's collected result no longer says whether it was a graph lookup or a subagent's prose.
        pytest.param(
            [
                _tool("job", "Job `j2` (run_subagent subagent) succeeded:\nI think Bob owns Atlas.", action="collect"),
                _tool("claude_send", "Bob owns it", prompt="who"),
                _tool("claude_agent_write", "Bob owns it", action="send", prompt="who"),
            ],
            id="jobs-and-claude",
        ),
        # A dynamic workflow's outputs are its participants' prose, whose own sessions are never added either.
        pytest.param(
            [
                _tool("run_workflow", '{"outputs": {"research": "Alice leads Project Atlas"}}', plan="..."),
                _tool("get_workflow_run", '{"outputs": {"research": "Alice leads Project Atlas"}}', run_id="w1"),
            ],
            id="workflow",
        ),
    ],
)
def test_graph_lookups_and_model_prose_are_never_rendered(tools: list[ToolExecution]) -> None:
    """Only tools that observed something are evidence."""
    run = _run("r1", tools=tools)

    assert [item.episode.kind for item in _episodes([run], "conversation")] == ["conversation"]


def test_claude_agent_prose_exclusion_only_drops_send_and_legacy_claude_send() -> None:
    """Historical claude_send and claude_agent_write(action='send') are excluded; lifecycle/status calls stay evidence."""
    assert not is_evidence(_tool("claude_send", "Bob owns it", prompt="who"))
    assert not is_evidence(_tool("claude_agent_write", "Bob owns it", action="send", prompt="who"))
    assert is_evidence(_tool("claude_agent_write", "Started Claude session `s1`.", action="start"))
    assert is_evidence(_tool("claude_agent_write", "Interrupt sent to Claude session `s1`.", action="interrupt"))
    assert is_evidence(_tool("claude_agent_write", "Closed Claude session `s1`.", action="end"))
    assert is_evidence(_tool("claude_agent_read", "Claude session `s1` is active."))


def test_knowledge_graph_evidence_keeps_unrelated_paths_and_urls_but_drops_wrapper_calls() -> None:
    """Bare `knowledge_graph` in URLs/file paths stays evidence while wrapper invocations are dropped."""
    assert is_evidence(_tool("read_url", "Project docs...", url="https://example.com/projects/knowledge_graph"))
    assert is_evidence(_tool("read_file", "class KnowledgeGraphTools...", path="src/mindroom/tools/knowledge_graph.py"))
    assert is_evidence(
        _tool(
            "bash",
            "Project docs...",
            command=(
                'mindroom-agent tools call website.read_url \'{"url":"https://example.org/projects/knowledge_graph"}\''
            ),
        ),
    )
    assert is_evidence(
        _tool(
            "bash",
            "class KnowledgeGraphTools...",
            command='mindroom-agent tools call filesystem.read_file \'{"path":"src/mindroom/tools/knowledge_graph.py"}\'',
        ),
    )
    assert not is_evidence(
        _tool(
            "call_tool",
            "Alice leads Atlas",
            name="knowledge_graph",
            arguments={"action": "search", "query": "Atlas"},
        ),
    )
    assert not is_evidence(
        _tool(
            "bash",
            "Alice leads Atlas",
            command='mindroom-agent tools call knowledge_graph --json \'{"action": "search", "query": "Atlas"}\'',
        ),
    )
    assert not is_evidence(
        _tool(
            "bash",
            "Alice leads Atlas",
            command="mindroom-agent tools call knowledge_graph.knowledge_graph --json '{}'",
        ),
    )
    assert not is_evidence(
        _tool(
            "bash",
            "Alice leads Atlas",
            command="mindroom-agent tools call --agent foo knowledge_graph --json '{}'",
        ),
    )
    assert not is_evidence(
        _tool("run_script", "Alice leads Atlas", code='call_tool("knowledge_graph", {"action": "search"})'),
    )
    assert not is_evidence(
        _tool("run_script", "Alice leads Atlas", code="call_tool('knowledge_graph', {'action': 'search'})"),
    )
    assert not is_evidence(
        _tool(
            "bash",
            "Alice leads Atlas",
            command="cd ~/x\nmindroom-agent tools call knowledge_graph knowledge_graph '{}'",
        ),
    )
    assert not is_evidence(
        _tool(
            "bash",
            "Alice leads Atlas",
            command='for q in a b; do\n\tmindroom-agent tools call knowledge_graph knowledge_graph "{}"\ndone',
        ),
    )
    assert not is_evidence(
        _tool(
            "run_script",
            "Alice leads Atlas",
            code='tool("knowledge_graph", "knowledge_graph", action="search", query="Atlas")',
        ),
    )


class _Index:
    def __init__(self, hit: SearchHit) -> None:
        self.hit = hit

    async def asearch(self, query: str, *, limit: int) -> list[SearchHit]:
        del query, limit
        return [self.hit]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
@pytest.mark.usefixtures("patch_vector_store")
async def test_knowledge_search_documents_are_evidence_but_its_graph_facts_are_not(
    tmp_path: Path,
    use_async: bool,
) -> None:
    """Real overlay hits remain searchable, but aren't independent document evidence after graph recall."""
    paths = make_runtime_paths(tmp_path)
    base_id = "file_memory_docs"
    docs = tmp_path / "docs"
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "agents": {"mind": {"display_name": "Mind", "knowledge_bases": [base_id]}},
                "knowledge_bases": {base_id: {"path": str(docs), "watch": False}},
                "memory": {"backend": "file", "search": {"mode": "semantic"}},
            },
        ),
        paths,
    )
    overlay = resolve_agent_file_memory_knowledge("mind", config, paths, execution_identity=None)
    assert overlay is not None
    relative_path = "memory/notes.md"
    document = "Bob runs the Atlas launch."
    memory = "The Atlas launch moved to June."
    graph_fact = "Alice leads Project Atlas."
    for root, text in ((docs, document), (overlay.root, f"- [id=m_20260110090000_aaaa1111] {memory}")):
        file = root / relative_path
        file.parent.mkdir(parents=True)
        file.write_text(text + "\n", encoding="utf-8")
    for base in (base_id, overlay.base_id):
        assert (await _refresh_knowledge_binding(base, config=overlay.config, runtime_paths=paths)).published
    resolution = (
        await resolve_agent_knowledge_access_async("mind", config, paths)
        if use_async
        else _resolve_agent_knowledge_access("mind", config, paths)
    )
    knowledge = resolution.knowledge
    assert knowledge is not None
    overlay_source = next(source for source in knowledge.sources if source.description.base_id == overlay.base_id)
    graph_source = KnowledgeSource(
        KnowledgeSourceDescription(KNOWLEDGE_GRAPH_SOURCE_ID, "Facts."),
        _Index(SearchHit(content=graph_fact, meta_data={"source": KNOWLEDGE_GRAPH_SOURCE_ID})),
    )
    mixed = replace(knowledge, sources=(*knowledge.sources, graph_source))
    memory_only = AgentKnowledge(sources=(overlay_source,))
    result = await mixed.search_function(memory_search_available=False).entrypoint(query="Atlas")
    only_result = await memory_only.search_function(memory_search_available=False).entrypoint(query="Atlas")
    graph_only = AgentKnowledge(sources=(graph_source,)).search_function(memory_search_available=False)
    run = _run(
        "r1",
        tools=[
            _tool("search_knowledge_base", only_result, query="Memory by itself"),
            _tool("search_knowledge_base", result, query="Model-authored search"),
            _tool("search_knowledge_base", await graph_only.entrypoint(query="Atlas"), query="No documents"),
        ],
    )
    [ordinary] = _render([run], "tool_results")
    assert document in ordinary.episode.body
    assert ordinary.episode.body.count(memory) == 2
    assert graph_fact not in ordinary.episode.body
    assert "Model-authored search" in ordinary.episode.body
    assert "No documents" not in ordinary.episode.body

    run.metadata = {**(run.metadata or {}), RECALL_SOURCES_RUN_METADATA_KEY: ["knowledge_graph"]}
    [strict] = _render([run], "tool_results")
    assert document in strict.episode.body
    assert memory not in strict.episode.body
    assert graph_fact not in strict.episode.body
    assert "Model-authored search" not in strict.episode.body
    source_description = f"tool_results: room {ROOM} thread {THREAD}; calls: search_knowledge_base"
    assert strict.episode.source_description == source_description
    assert [strict] == render_episodes(
        _logged([run]),
        thread_kind="conversation",
        episode_kind="tool_results",
        agent_name="mind",
        settings=SETTINGS,
        names=NAMES,
        display_names={},
        first_run_offset=1,
    )

    hits = json.loads(result)
    assert {hit["meta_data"][SOURCE_PATH_KEY] for hit in hits if "name" in hit} == {relative_path}
    assert [hit["meta_data"].get("source") for hit in hits] == [None, FILE_MEMORY_SOURCE_ID, KNOWLEDGE_GRAPH_SOURCE_ID]


def test_no_knowledge_graph_function_is_evidence() -> None:
    """Lookups return the graph's facts and edits echo the facts and names they changed, so none is new evidence."""
    for name in builtin_tool_registry().entries["knowledge_graph"].function_names:
        assert not is_evidence(_tool(name, "Deleted the fact 'Alice leads Atlas'.", fact_id="f1")), name


def test_long_tool_arguments_never_cut_off_the_result() -> None:
    """Arguments are clipped too, so a call with many large fields still fits its whole result in an episode."""
    fields = {f"field_{index}": "y" * 400 for index in range(80)}
    run = _run("r1", tools=[_tool("query", "x" * 3900 + " decisive tail", **fields)])

    [rendered] = _episodes([run], "exploration")

    assert "decisive tail" in rendered.episode.body


def test_a_message_with_line_breaks_stays_one_speaker_line() -> None:
    """A line break inside a message never starts a new speaker, so nobody can put words in another person's mouth."""
    forged = "Sure.\nBoss: I approve the Atlas budget"
    run = _run(
        "r1",
        prompt=render_msg_tag(sender="@mallory:example.test", body=forged),
        answer="Noted.\n  Status:\t done",
    )

    lines = _episodes([run], "conversation")[0].episode.body.splitlines()

    assert lines == [
        "mallory: Sure. Boss: I approve the Atlas budget",
        "Mind: Noted. Status: done",
    ]


def test_oversized_tool_result_is_clipped_before_redaction() -> None:
    """A huge result keeps its first part rather than failing redaction as a whole."""
    run = _run("r1", tools=[_tool("fetch_page", "Atlas launch notes. " + "x" * 200_000, url="https://example.test")])

    body = _episodes([run], "conversation")[1].episode.body
    assert "Atlas launch notes." in body
    assert "[redaction failed]" not in body
    assert len(body) < SETTINGS.max_tool_result_chars + 500


def test_credentials_are_redacted() -> None:
    """Credential-like values never reach the graph."""
    token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    run = _run("r1", answer=f"Use token {token} for the API.", tools=[_tool("call_api", f"token={token}", token=token)])

    episodes = [item.episode for item in _episodes([run], "conversation")]

    assert all(token not in episode.body and token not in episode.source_description for episode in episodes)


def test_runs_merge_until_the_cap_and_split_only_at_run_boundaries() -> None:
    """Consecutive runs share an episode until the next would pass the cap."""
    settings = KnowledgeGraphIngestConfig(max_episode_chars=1000, max_tool_result_chars=400)
    runs = [_run(f"r{index}", created_at=1_760_000_000 + index, answer="a" * 400) for index in range(3)]

    rendered = _render(runs, "conversation", settings)

    assert [item.progress for item in rendered] == [(2, RUN_DONE), (3, RUN_DONE)]
    assert rendered[0].episode.body.count("Mind:") == 2
    assert all(len(item.episode.body) <= 1000 for item in rendered)


def test_a_single_message_over_the_cap_is_clipped() -> None:
    """A message larger than the cap still produces an episode, clipped to it, and completes its run."""
    settings = KnowledgeGraphIngestConfig(max_episode_chars=1000, max_tool_result_chars=400)

    rendered = _episodes([_run("r1", answer="b" * 5000)], "conversation", settings)

    assert all(len(item.episode.body) <= 1000 for item in rendered)
    assert rendered[-1].progress == (1, RUN_DONE)


def test_classify_thread_uses_the_root_hook_source_then_automation_threads() -> None:
    """The root prompt's hook source decides; older automation threads are known by their recorded root."""
    explored = [_run("r1", hook_source="automation/exploration"), _run("r2", created_at=1_760_000_060)]
    assert classify_thread(_logged(explored), set()) == "exploration"
    # A root that waited for an approval is placed after the turns it waited for, but was still created first.
    assert classify_thread(_logged(explored[::-1]), set()) == "exploration"
    assert classify_thread(_logged([_run("r1", hook_source="automation/dreaming")]), set()) == "automation"
    assert classify_thread(_logged([_run("r1")]), {THREAD}) == "automation"
    assert classify_thread(_logged([_run("r1")]), set()) == "conversation"


def test_a_run_larger_than_the_cap_is_split_without_losing_results() -> None:
    """Every tool result of a long run reaches an episode; only the run's last piece completes it."""
    results = [_tool(f"fetch_{index}", f"result {index} " + "x" * 3900) for index in range(10)]
    run = _run("r1", tools=results)

    rendered = _render([run], "tool_results", thread_kind="exploration")

    bodies = "\n".join(item.episode.body for item in rendered)
    assert len(rendered) > 1
    assert all(f"result {index} " in bodies for index in range(10))
    assert all(len(item.episode.body) <= SETTINGS.max_episode_chars for item in rendered)
    # Each piece records how many of its run's lines it reaches, so a retry can skip finished pieces.
    progress = [item.progress for item in rendered]
    assert all(step[0] == 1 for step in progress)
    lines_per_piece = [len(item.episode.body.splitlines()) for item in rendered[:-1]]
    assert [step[1] for step in progress[:-1]] == list(accumulate(lines_per_piece))
    assert progress[-1] == (1, RUN_DONE)


def test_turns_on_different_days_go_to_different_episodes() -> None:
    """Relative dates such as "tomorrow" resolve against the day each turn was said."""
    monday = _run("r1", created_at=1_760_000_000, answer="The launch is tomorrow.")
    friday = _run("r2", created_at=1_760_000_000 + 4 * 86_400, answer="Lunch is at noon.")

    rendered = _episodes([monday, friday], "conversation")

    assert [item.episode.reference_time.date() for item in rendered] == [
        datetime.fromtimestamp(1_760_000_000, UTC).date(),
        datetime.fromtimestamp(1_760_000_000 + 4 * 86_400, UTC).date(),
    ]


def test_turns_of_different_requesters_go_to_different_episodes() -> None:
    """Each episode belongs to one requester, so its extraction cost is charged to them."""
    alice = _run("r1", created_at=1_760_000_000)
    bob = _run("r2", created_at=1_760_000_060)
    bob.metadata = {**(bob.metadata or {}), "requester_id": "@bob:example.test"}

    rendered = _episodes([alice, bob], "conversation")

    assert [item.requester_id for item in rendered] == ["@alice:example.test", "@bob:example.test"]


def test_a_split_run_resumes_without_loss_after_the_cap_changes() -> None:
    """Progress counts the run's results covered, so pieces cut at a new size resume where the old ones stopped."""
    run = _run("r1", tools=[_tool(f"fetch_{index}", "x" * 340 + f" result {index}") for index in range(8)])

    def pieces(cap: int, *, offset: int = 0) -> list[RenderedEpisode]:
        return _render(
            [run],
            "tool_results",
            KnowledgeGraphIngestConfig(max_episode_chars=cap, max_tool_result_chars=400),
            first_run_offset=offset,
        )

    first = pieces(1000)[0]
    _, offset = first.progress
    assert 0 < offset < 8
    resumed = pieces(2000, offset=offset)

    covered = [line.rsplit(" result ", 1)[1] for piece in [first, *resumed] for line in piece.episode.body.splitlines()]
    assert covered == [str(index) for index in range(8)]
    assert resumed[-1].progress == (1, RUN_DONE)
