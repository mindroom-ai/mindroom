"""Stored turns are read one way: which turns and messages count, who said each, and prompts MindRoom wrote left out."""

from __future__ import annotations

import pytest

from mindroom.agent_loop.tools import media_follow_up
from mindroom.history.conversation_text import own_thread_message, thread_context_note, utterances
from mindroom.history.summary_message import compaction_summary_message, mark_summary_follows
from mindroom.hooks.enrichment import render_enrichment_block
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.media import Image
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.prompt_rendering.message_tags import render_msg_tag
from mindroom.run_metadata_keys import HOOK_SOURCE_RUN_METADATA_KEY, TURN_INTENT_RUN_METADATA_KEY


def _run(*messages: Message, status: RunStatus = RunStatus.completed, **metadata: object) -> RunRecord:
    return RunRecord(
        run_id="r1",
        session_id="s1",
        agent_id="mind",
        user_id="@alice:x",
        status=status,
        metadata=dict(metadata),
        messages=list(messages),
    )


def _turn(**metadata: object) -> RunRecord:
    """One finished turn: Alice asks, the agent calls a tool and answers."""
    return _run(
        Message(role="user", content=render_msg_tag(sender="@alice:x", body="When does Atlas ship?")),
        Message(role="assistant", content="", tool_calls=[{"function": {"name": "get_issue", "arguments": "{}"}}]),
        Message(role="tool", content="Issue 42: Friday", tool_name="get_issue"),
        Message(role="assistant", content="Atlas ships Friday."),
        **metadata,
    )


def _kinds(run: RunRecord, *, agent_work: bool = False) -> list[tuple[str, str | None, str]]:
    return [(item.kind, item.sender, item.unredacted) for item in utterances(run, agent_work=agent_work)]


def test_a_prompt_is_split_by_who_sent_each_message() -> None:
    """Each tagged message is its sender's, an untagged prompt is the requester's, and a reply is the agent's.

    Empty messages and non-text content are not conversation.
    """
    prompt = (
        "<messages>"
        + render_msg_tag(sender="@bob:x", body="Bob owns Atlas.")
        + render_msg_tag(sender="@mindroom_research:x", body="Checked: Carol does.")
        + render_msg_tag(sender="@carol:x", body="  ")
        + "</messages>"
    )
    run = _run(
        Message(role="user", content=prompt),
        Message(role="assistant", content=[{"type": "text", "text": "Thinking."}]),
        Message(role="assistant", content="Noted."),
        requester_id="@bob:x",
    )
    assert _kinds(run) == [
        ("said", "@bob:x", "Bob owns Atlas."),
        ("said", "@mindroom_research:x", "Checked: Carol does."),
        ("reply", None, "Noted."),
    ]
    # Without a recorded requester, the run's user is the one who asked.
    assert _kinds(_run(Message(role="user", content="<conversation>plain</conversation>"))) == [
        ("said", "@alice:x", "plain"),
    ]


def _child() -> RunRecord:
    run = _turn()
    run.parent_run_id = "parent"
    return run


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(_run(Message(role="system", content="You are mind.")), id="system"),
        pytest.param(_child(), id="child"),
        pytest.param(_run(Message(role="user", content="hi"), status=RunStatus.paused), id="paused"),
        pytest.param(_run(Message(role="user", content="hi"), status=RunStatus.cancelled), id="cancelled"),
        pytest.param(_run(Message(role="user", content="hi"), status=RunStatus.error), id="errored"),
    ],
)
def test_what_the_agent_history_does_not_show_is_not_conversation(run: RunRecord) -> None:
    """System messages and runs left out of the agent's history are never read."""
    assert _kinds(run, agent_work=True) == []


@pytest.mark.parametrize(
    ("metadata", "conversation", "agent_work"),
    [
        pytest.param({}, ["said", "reply"], ["said", "reply", "tool_result", "reply"], id="person"),
        # A follow-up's prompt is MindRoom's instruction to collect job results; its reply reports them.
        pytest.param(
            {TURN_INTENT_RUN_METADATA_KEY: "job_follow_up"},
            ["reply"],
            ["runtime", "reply", "tool_result", "reply"],
            id="job-follow-up",
        ),
        # An automation's turn is maintenance, not conversation, but a reviewer still sees how the agent worked.
        pytest.param(
            {HOOK_SOURCE_RUN_METADATA_KEY: "automation/dreaming"},
            [],
            ["runtime", "reply", "tool_result", "reply"],
            id="automation",
        ),
        # A stopped turn's answer is a rendered summary that can quote tool previews, not the agent's words.
        pytest.param(
            {"mindroom_replay_state": "interrupted"},
            ["said"],
            ["said", "reply", "tool_result", "reply"],
            id="stopped",
        ),
    ],
)
def test_runtime_prompts_and_stopped_summaries_are_nobodys_words(
    metadata: dict[str, object],
    conversation: list[str],
    agent_work: list[str],
) -> None:
    """Conversation readers get only what people and the agent said; a review also gets the agent's work."""
    run = _turn(**metadata)
    assert [kind for kind, _, _ in _kinds(run)] == conversation
    assert [kind for kind, _, _ in _kinds(run, agent_work=True)] == agent_work


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param(
            Message(
                role="user",
                content="[SYSTEM NOTICE] A newer message arrived; pause here.",
                meta=MessageMeta(queued_message_notice=True),
            ),
            id="queued-message-notice",
        ),
        pytest.param(
            Message(role="user", content="Collect the finished job.", meta=MessageMeta(runtime_event="wake")),
            id="wake",
        ),
        pytest.param(
            Message(role="user", content="Change course.", meta=MessageMeta(parent_steering=True)),
            id="steering",
        ),
        # A turn without stored history keeps its own compaction summary among its messages.
        pytest.param(compaction_summary_message("Deployment started.", run_local=True), id="run-local-summary"),
        # A tool result's media reach the model on a user message the loop adds after the tool batch.
        pytest.param(
            Message.from_dict(
                media_follow_up([Message(role="tool", content="Rendered.", images=[Image(content=b"png")])]).to_dict(),
            ),
            id="tool-media-follow-up",
        ),
        # A turn's thread context can open with a note, such as that earlier messages were omitted.
        pytest.param(
            Message.from_dict(thread_context_note("[2 earlier message(s) in this thread were omitted.]").to_dict()),
            id="thread-context-note",
        ),
    ],
)
def test_user_messages_mindroom_stores_in_a_turn_are_nobodys_words(stored: Message) -> None:
    """A user message MindRoom stores in a turn is not the requester's.

    Such are a pause notice, a run's own compaction summary, the follow-up that carries a tool result's media, and a
    note on the turn's thread context.
    """
    run = _run(
        Message(role="user", content="Deploy it."),
        Message(role="assistant", content="Deploying."),
        stored,
        Message(role="assistant", content="Paused."),
    )

    assert _kinds(run) == [
        ("said", "@alice:x", "Deploy it."),
        ("reply", None, "Deploying."),
        ("reply", None, "Paused."),
    ]
    assert [kind for kind, _, _ in _kinds(run, agent_work=True)] == ["said", "reply", "runtime", "reply"]


@pytest.mark.parametrize(
    "metadata",
    [{}, {TURN_INTENT_RUN_METADATA_KEY: "job_follow_up"}],
    ids=["message", "follow-up"],
)
def test_the_agents_own_thread_message_is_its_reply(metadata: dict[str, object]) -> None:
    """A turn's input holds the agent's earlier thread messages as tagged user messages; they stay the agent's words."""
    own = own_thread_message(
        render_msg_tag(sender="@mindroom_mind:x", body="Here is the mockup.", event_id="$sent", sent_by_you=True),
    )
    run = _run(
        Message.from_dict(own.to_dict()),
        Message(role="user", content=render_msg_tag(sender="@alice:x", body="Did it work?")),
        Message(role="assistant", content="Yes."),
        **metadata,
    )

    asked = [] if metadata else [("said", "@alice:x", "Did it work?")]
    assert _kinds(run) == [("reply", None, "Here is the mockup."), *asked, ("reply", None, "Yes.")]
    assert [kind for kind, _, _ in _kinds(run, agent_work=True)] == [
        "reply",
        "runtime" if metadata else "said",
        "reply",
    ]


@pytest.mark.parametrize("agent_work", [False, True], ids=["conversation", "agent-work"])
def test_a_turns_stored_context_is_neither_said_nor_agent_work(agent_work: bool) -> None:
    """Memory results, live enrichment, and the approval receipt a run stores never reach a transcript or memory."""
    run = _run(
        Message(role="user", content="Deploy it."),
        Message(role="user", content="<mindroom_transient_context>Alice lives in Delft.", is_turn_context=True),
        Message(role="assistant", content="Deployed."),
    )

    assert _kinds(run, agent_work=agent_work) == [("said", "@alice:x", "Deploy it."), ("reply", None, "Deployed.")]


def test_a_prompt_a_mid_turn_compaction_marked_stays_the_requesters() -> None:
    """A mid-turn compaction marks the prompt its summary follows; only MindRoom's own marks make a message MindRoom's."""
    prompt = Message(role="user", content="Deploy it.")
    mark_summary_follows(prompt)
    run = _run(Message.from_dict(prompt.to_dict()), Message(role="assistant", content="Deployed."))

    assert _kinds(run) == [("said", "@alice:x", "Deploy it."), ("reply", None, "Deployed.")]


def test_utterances_leave_out_hook_context() -> None:
    """Context a hook attached to a message is MindRoom's, not the sender's words."""
    block = render_enrichment_block([EnrichmentItem(key="location", text="latitude: 47.6")])
    run = _run(
        Message(
            role="user",
            content=render_msg_tag(sender="@alice:example.test", body=f"When does Atlas ship?\n\n{block}"),
        ),
    )

    said = [u for u in utterances(run) if u.kind == "said"]

    assert [u.unredacted for u in said] == ["When does Atlas ship?"]


def test_a_message_holding_only_hook_context_is_not_an_utterance() -> None:
    """A message with nothing the person typed adds no empty line to the conversation."""
    block = render_enrichment_block([EnrichmentItem(key="location", text="latitude: 47.6")])
    run = _run(Message(role="user", content=render_msg_tag(sender="@alice:example.test", body=block)))

    assert [u for u in utterances(run) if u.kind == "said"] == []


def test_a_message_without_hook_context_keeps_its_whitespace() -> None:
    """Pasted code keeps its leading indentation and trailing newline."""
    body = "    return 1\n"
    run = _run(Message(role="user", content=render_msg_tag(sender="@alice:example.test", body=body)))

    assert [u.unredacted for u in utterances(run) if u.kind == "said"] == [body]


def test_a_said_message_keeps_its_senders_display_name() -> None:
    """The display name a message carried stays with it; a message without one, or a reply, has none."""
    prompt = (
        "<messages>"
        + render_msg_tag(sender="@alice:example.test", display_name="Alice Example", body="When does Atlas ship?")
        + render_msg_tag(sender="@bob:example.test", body="Friday.")
        + "</messages>"
    )
    run = _run(Message(role="user", content=prompt), Message(role="assistant", content="Noted."))

    assert [(u.kind, u.sender, u.display_name) for u in utterances(run)] == [
        ("said", "@alice:example.test", "Alice Example"),
        ("said", "@bob:example.test", None),
        ("reply", None, None),
    ]
