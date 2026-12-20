"""Tests for lossless Matrix Markdown segmentation."""

import random

import pytest

from mindroom.matrix.large_messages import calculate_event_size
from mindroom.matrix.message_builder import build_matrix_edit_content, build_message_content, markdown_to_html
from mindroom.matrix.provenance import with_event_nonce
from mindroom.matrix.segmented_messages import (
    _SEGMENT_TARGET_EDIT_BYTES,
    _SEGMENT_TARGET_ENCRYPTED_EDIT_BYTES,
    _SEGMENT_TARGET_PLAINTEXT_BYTES,
    SEGMENT_COUNT_KEY,
    _chunk_mentions,
    _render_segment_html,
    _unclosed_fence_start,
    segment_matrix_content,
)
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    DURABLE_DELIVERY_ID_KEY,
    EVENT_NONCE_KEY,
    REASONING_CONTENT_KEY,
)


def _body() -> str:
    """Return a body large enough to exercise paragraph segmentation."""
    return "\n\n".join(
        f"## Section {index}\n\n**value {index}** with [source](https://example.com)." for index in range(900)
    )


def test_encrypted_segments_keep_the_primary_nonce_and_freeze_distinct_continuations() -> None:
    """Segment fitting accounts for the nonce; every physical event has its own outer nonce."""
    edit = build_matrix_edit_content("$original", build_message_content(_body()))
    stamped = with_event_nonce(edit, room_encrypted=True)
    split = segment_matrix_content(stamped, room_encrypted=True)
    assert split is not None
    assert split.continuations
    assert split.first[EVENT_NONCE_KEY] == stamped[EVENT_NONCE_KEY]
    assert EVENT_NONCE_KEY not in split.first["m.new_content"]
    nonces = {event[EVENT_NONCE_KEY] for event in (split.first, *split.continuations)}
    assert len(nonces) == 1 + len(split.continuations)


def test_plaintext_segments_preserve_markdown_body() -> None:
    """A regular oversized response is split into rich-text events losslessly."""
    body = _body()
    content = build_message_content(
        body,
        extra_content={
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
        },
    )

    segmented = segment_matrix_content(
        content,
        room_encrypted=False,
        continuation_thread_id="$thread",
        continuation_reply_to_event_id="$cause",
    )

    assert segmented is not None
    parts = [segmented.first, *segmented.continuations]
    assert len(parts) >= 2
    assert "".join(part["body"] for part in parts) == body
    assert segmented.first["m.relates_to"] == content["m.relates_to"]
    assert all(part["format"] == "org.matrix.custom.html" for part in parts)
    assert all(part["formatted_body"] for part in parts)
    assert all(calculate_event_size(part) <= _SEGMENT_TARGET_PLAINTEXT_BYTES for part in parts)


def test_continuations_use_thread_fallback_relation() -> None:
    """Continuations never repeat a genuine reply to the turn's source event.

    Replay recovery counts every non-fallback reply to a source as a visible
    response of the turn; one segmented answer must produce exactly one.
    """
    body = _body()
    genuine_reply = {
        "rel_type": "m.thread",
        "event_id": "$thread",
        "is_falling_back": False,
        "m.in_reply_to": {"event_id": "$cause"},
    }
    content = build_message_content(body, extra_content={"m.relates_to": genuine_reply})

    segmented = segment_matrix_content(
        content,
        room_encrypted=False,
        continuation_thread_id="$thread",
        continuation_reply_to_event_id="$cause",
    )

    assert segmented is not None
    assert segmented.first["m.relates_to"] == genuine_reply
    assert segmented.continuations
    for continuation in segmented.continuations:
        assert continuation["m.relates_to"] == {
            "rel_type": "m.thread",
            "event_id": "$thread",
            "is_falling_back": True,
            "m.in_reply_to": {"event_id": "$cause"},
        }


def test_thread_continuations_without_reply_target_fall_back_to_the_thread_root() -> None:
    """A thread continuation with no known reply target points its fallback at the thread root."""
    body = _body()
    content = build_message_content(body)

    segmented = segment_matrix_content(content, room_encrypted=False, continuation_thread_id="$thread")

    assert segmented is not None
    assert "m.relates_to" not in segmented.first
    assert segmented.continuations
    for continuation in segmented.continuations:
        assert continuation["m.relates_to"] == {
            "rel_type": "m.thread",
            "event_id": "$thread",
            "is_falling_back": True,
            "m.in_reply_to": {"event_id": "$thread"},
        }


def test_room_mode_continuations_carry_no_reply_relation() -> None:
    """Outside threads a continuation is a bare message, not a second reply."""
    body = _body()
    content = build_message_content(body, extra_content={"m.relates_to": {"m.in_reply_to": {"event_id": "$cause"}}})

    segmented = segment_matrix_content(content, room_encrypted=False)

    assert segmented is not None
    assert segmented.continuations
    assert all("m.relates_to" not in part for part in segmented.continuations)
    assert "".join(part["body"] for part in [segmented.first, *segmented.continuations]) == body


def test_edit_segments_use_replace_then_thread_replies() -> None:
    """An oversized edit keeps the first replacement and threads continuations."""
    body = _body()
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content=build_message_content(body),
    )

    segmented = segment_matrix_content(
        content,
        room_encrypted=False,
        continuation_thread_id="$thread",
        continuation_reply_to_event_id="$placeholder",
    )

    assert segmented is not None
    parts = [segmented.first["m.new_content"], *segmented.continuations]
    assert "".join(part["body"] for part in parts) == body
    assert segmented.first["m.relates_to"]["rel_type"] == "m.replace"
    assert all(part["m.relates_to"]["rel_type"] == "m.thread" for part in segmented.continuations)
    assert calculate_event_size(segmented.first) <= _SEGMENT_TARGET_EDIT_BYTES
    assert all(calculate_event_size(part) <= _SEGMENT_TARGET_PLAINTEXT_BYTES for part in segmented.continuations)


def test_large_tool_trace_does_not_disable_visible_markdown() -> None:
    """Internal tool metadata must not force a small completed answer into a sidecar."""
    body = "\n\n".join(f"### Finding {index}\n\n**value**" for index in range(90))
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content=build_message_content(
            body,
            extra_content={
                "io.mindroom.tool_trace": {
                    "version": 2,
                    "events": [
                        {
                            "type": "tool_call_completed",
                            "tool_name": "synthetic_tool",
                            "result_preview": "x" * 500,
                        }
                        for _ in range(100)
                    ],
                },
            },
        ),
    )

    segmented = segment_matrix_content(content, room_encrypted=False)

    assert segmented is not None
    first = segmented.first["m.new_content"]
    parts = [first, *segmented.continuations]
    assert "".join(part["body"] for part in parts) == body
    assert "io.mindroom.tool_trace" not in first
    assert first["format"] == "org.matrix.custom.html"
    assert first["formatted_body"]


def test_split_reply_keeps_no_reasoning() -> None:
    """Reasoning would repeat on every segment and shrink each one's budget, so a split reply carries none."""
    body = _body()
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content=build_message_content(
            body,
            extra_content={"io.mindroom.reasoning": {"text": "r" * 20_000, "duration_ms": 4200}},
        ),
    )

    segmented = segment_matrix_content(content, room_encrypted=True, continuation_thread_id="$thread")

    assert segmented is not None
    parts = [segmented.first, segmented.first["m.new_content"], *segmented.continuations]
    assert all("io.mindroom.reasoning" not in part for part in parts)
    assert "".join(part["body"] for part in [segmented.first["m.new_content"], *segmented.continuations]) == body


def test_split_reply_keeps_compactions_on_first_segment_only() -> None:
    """The compaction markers belong to the reply once, so only its first segment carries them."""
    body = _body()
    entries = [{"id": "c1", "phase": "pre_turn", "mode": "auto", "after_tool": 0, "status": "success"}]
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content=build_message_content(body, extra_content={COMPACTIONS_CONTENT_KEY: entries}),
    )

    segmented = segment_matrix_content(content, room_encrypted=True, continuation_thread_id="$thread")

    assert segmented is not None
    assert segmented.continuations
    assert segmented.first["m.new_content"][COMPACTIONS_CONTENT_KEY] == entries
    assert all(COMPACTIONS_CONTENT_KEY not in part for part in segmented.continuations)


def _fence_balance(text: str) -> int:
    """Return the net number of unclosed fence openers in one chunk."""
    return sum(1 for line in text.splitlines() if line.lstrip().startswith(("```", "~~~"))) % 2


def test_fenced_code_block_is_not_split_mid_block() -> None:
    """Every segment must be self-contained Markdown, fences included."""
    prefix = "\n\n".join(f"## Lead {index}\n\nword " * 40 for index in range(30))
    fence = "```python\n" + "".join(f"value_{index} = {index}\n" for index in range(150)) + "```"
    suffix = "\n\n".join(f"## Tail {index}\n\nword " * 40 for index in range(30))
    body = f"{prefix}\n\n{fence}\n\n{suffix}"
    content = build_message_content(body)

    segmented = segment_matrix_content(content, room_encrypted=True)

    assert segmented is not None
    parts = [segmented.first, *segmented.continuations]
    assert len(parts) >= 2
    assert "".join(part["body"] for part in parts) == body
    assert all(_fence_balance(part["body"]) == 0 for part in parts)
    assert sum(fence in part["body"] for part in parts) == 1


def test_fence_spanning_the_whole_budget_falls_back_to_sidecar() -> None:
    """A code block no cut can keep whole stays on the sidecar path."""
    body = "```\n" + "x" * (_SEGMENT_TARGET_PLAINTEXT_BYTES * 2) + "\n```"
    content = build_message_content(body)

    assert segment_matrix_content(content, room_encrypted=False) is None


def test_block_quoted_fence_is_not_split_mid_block() -> None:
    """A fence inside a block quote is still a fence the splitter respects."""
    prefix = "\n\n".join(f"## Lead {index}\n\nword " * 40 for index in range(30))
    fence = "> ```python\n" + "".join(f"> value_{index} = {index}\n" for index in range(150)) + "> ```"
    suffix = "\n\n".join(f"## Tail {index}\n\nword " * 40 for index in range(30))
    body = f"{prefix}\n\n{fence}\n\n{suffix}"
    content = build_message_content(body)

    segmented = segment_matrix_content(content, room_encrypted=True)

    assert segmented is not None
    parts = [segmented.first, *segmented.continuations]
    assert len(parts) >= 2
    assert "".join(part["body"] for part in parts) == body
    assert sum(fence in part["body"] for part in parts) == 1


def test_mention_pills_survive_segmentation() -> None:
    """Re-rendering a chunk must not drop the link its plain body cannot carry."""
    lead = "\n\n".join(f"## Section {index}\n\n**value {index}**" for index in range(600))
    body = f"{lead}\n\nThanks @alice:localhost for the review."
    content = {
        "msgtype": "m.text",
        "body": body,
        "format": "org.matrix.custom.html",
        "formatted_body": (
            markdown_to_html(lead)
            + '<p>Thanks <a href="https://matrix.to/#/@alice:localhost">@Alice</a> for the review.</p>'
        ),
        "m.mentions": {"user_ids": ["@alice:localhost"]},
    }

    segmented = segment_matrix_content(content, room_encrypted=False)

    assert segmented is not None
    parts = [segmented.first, *segmented.continuations]
    assert "".join(part["body"] for part in parts) == body
    mentioned = [part for part in parts if "@alice:localhost" in part["body"]]
    assert len(mentioned) == 1
    assert '<a href="https://matrix.to/#/@alice:localhost">@Alice</a>' in mentioned[0]["formatted_body"]
    # m.mentions belongs to the event whose body carries the mention.
    assert mentioned[0]["m.mentions"] == {"user_ids": ["@alice:localhost"]}
    assert all("m.mentions" not in part for part in parts if part is not mentioned[0])


@pytest.mark.parametrize("edit", [False, True])
def test_a_split_reply_tells_receivers_how_many_segments_it_has(*, edit: bool) -> None:
    """The first segment's visible content carries the segment count, and continuations keep the delivery identity."""
    message = {**build_message_content(_body()), DURABLE_DELIVERY_ID_KEY: {"delivery_id": "turn-1"}}
    content = build_matrix_edit_content(event_id="$placeholder", new_content=message) if edit else message

    segmented = segment_matrix_content(content, room_encrypted=False, continuation_thread_id="$thread")

    assert segmented is not None
    assert segmented.continuations
    first = segmented.first["m.new_content"] if edit else segmented.first
    assert first[SEGMENT_COUNT_KEY] == 1 + len(segmented.continuations)
    assert all(SEGMENT_COUNT_KEY not in part for part in segmented.continuations)
    assert all(part[DURABLE_DELIVERY_ID_KEY] == first[DURABLE_DELIVERY_ID_KEY] for part in segmented.continuations)


# Replies whose first segment's tool trace fills it to within the count's bytes, as a plain message and as an edit.
@pytest.mark.parametrize(("seed", "edit"), [(1383, False), (1146, True)])
def test_a_first_segment_filled_to_its_budget_is_still_sent_as_segments(seed: int, *, edit: bool) -> None:
    """A first segment with no room left for the segment count goes without it instead of falling back to the sidecar."""
    rng = random.Random(seed)  # noqa: S311 - a fixed test fixture, not a secret
    paragraphs = [f"Paragraph {index} " + "x" * rng.randint(20, 400) for index in range(rng.randint(150, 400))]
    calls = rng.randint(1, 12)
    body = "\n\n".join([*(f"🔧 `tool{index}` [{index + 1}]" for index in range(calls)), *paragraphs])
    events = [
        {
            "type": "tool_call_completed",
            "tool_name": f"tool{index}",
            "args_preview": "a" * rng.randint(0, 3000),
            "result_preview": "r" * rng.randint(0, 6000),
        }
        for index in range(calls)
    ]
    message = build_message_content(body, extra_content={"io.mindroom.tool_trace": {"version": 2, "events": events}})
    content = build_matrix_edit_content(event_id="$placeholder", new_content=message) if edit else message

    segmented = segment_matrix_content(content, room_encrypted=False)

    assert segmented is not None
    assert segmented.continuations
    first = segmented.first["m.new_content"] if edit else segmented.first
    assert SEGMENT_COUNT_KEY not in first
    budget = _SEGMENT_TARGET_EDIT_BYTES if edit else _SEGMENT_TARGET_PLAINTEXT_BYTES
    assert calculate_event_size(segmented.first) <= budget


def test_a_fenced_block_that_fills_the_first_segment_still_splits() -> None:
    """A code block sized right up to the first segment's budget splits as before; the count never moves the cut."""
    code = ("data = 1234567890\n" * 1400)[:19218]
    message = {
        **build_message_content(f"```\n{code}\n```\n\n{'z' * 52000}"),
        DURABLE_DELIVERY_ID_KEY: {"principal": "@research:localhost", "delivery_id": "turn-1", "stage": "final"},
    }

    segmented = segment_matrix_content(message, room_encrypted=False)

    assert segmented is not None
    assert segmented.continuations
    assert segmented.first["body"].rstrip().endswith("```")


def test_a_reply_that_stays_one_segment_has_no_segment_count() -> None:
    """Dropping internal metadata can leave one segment, which has nothing to wait for."""
    message = build_message_content("Short answer.", extra_content={REASONING_CONTENT_KEY: "x" * 60_000})
    content = build_matrix_edit_content(event_id="$placeholder", new_content=message)

    segmented = segment_matrix_content(content, room_encrypted=False)

    assert segmented is not None
    assert segmented.continuations == ()
    assert SEGMENT_COUNT_KEY not in segmented.first["m.new_content"]


def test_prefix_overlapping_mentions_do_not_nest_pills() -> None:
    """A user ID that prefixes another must not match inside an inserted pill."""
    body = "Thanks @alice:localhost and @alice:localhost2."
    content = {
        "msgtype": "m.text",
        "body": body,
        "format": "org.matrix.custom.html",
        "formatted_body": (
            '<p>Thanks <a href="https://matrix.to/#/@alice:localhost">@Alice</a> and '
            '<a href="https://matrix.to/#/@alice:localhost2">@Alice Two</a>.</p>'
        ),
        "m.mentions": {"user_ids": ["@alice:localhost", "@alice:localhost2"]},
    }

    rendered = _render_segment_html(content, body)

    assert '<a href="https://matrix.to/#/@alice:localhost">@Alice</a>' in rendered
    assert '<a href="https://matrix.to/#/@alice:localhost2">@Alice Two</a>' in rendered
    assert rendered.count("<a ") == 2
    # The shorter ID must not be attributed to a chunk that names only the longer one.
    assert _chunk_mentions(content, "ping @alice:localhost2 again") == {"user_ids": ["@alice:localhost2"]}
    assert _chunk_mentions(content, body) == {"user_ids": ["@alice:localhost", "@alice:localhost2"]}


def test_pill_restoration_leaves_literal_code_text_alone() -> None:
    """A user ID inside a code span is content, not a mention."""
    body = "Thanks @alice:localhost; the literal `@alice:localhost` stays code."
    content = {
        "msgtype": "m.text",
        "body": body,
        "format": "org.matrix.custom.html",
        "formatted_body": '<p>Thanks <a href="https://matrix.to/#/@alice:localhost">@Alice</a>.</p>',
        "m.mentions": {"user_ids": ["@alice:localhost"]},
    }

    rendered = _render_segment_html(content, body)

    assert '<a href="https://matrix.to/#/@alice:localhost">@Alice</a>' in rendered
    assert "<code>@alice:localhost</code>" in rendered
    assert rendered.count("<a ") == 1


def test_room_mention_travels_with_its_segment() -> None:
    """The room flag follows the chunk whose body carries ``@room``."""
    lead = "\n\n".join(f"## Section {index}\n\n**value {index}**" for index in range(600))
    body = f"{lead}\n\n@room please review."
    content = build_message_content(body, extra_content={"m.mentions": {"room": True}})

    segmented = segment_matrix_content(content, room_encrypted=False)

    assert segmented is not None
    parts = [segmented.first, *segmented.continuations]
    mentioned = [part for part in parts if "@room" in part["body"]]
    assert len(mentioned) == 1
    assert mentioned[0]["m.mentions"] == {"room": True}
    assert all("m.mentions" not in part for part in parts if part is not mentioned[0])


def test_edit_keeps_the_outer_mention_delta() -> None:
    """An edit's outer m.mentions is the revision delta and stays verbatim."""
    body = _body() + "\n\nThanks @alice:localhost."
    mentions = {"user_ids": ["@alice:localhost"]}
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content=build_message_content(body, extra_content={"m.mentions": mentions}),
    )

    segmented = segment_matrix_content(content, room_encrypted=False, continuation_thread_id="$thread")

    assert segmented is not None
    assert segmented.first["m.mentions"] == mentions
    # The mention landed in a continuation, so the first chunk's resolved set is empty...
    assert "m.mentions" not in segmented.first["m.new_content"]
    mentioned = [part for part in segmented.continuations if "@alice:localhost" in part["body"]]
    assert len(mentioned) == 1
    assert mentioned[0]["m.mentions"] == mentions


def test_unclosed_fence_requires_same_marker_and_length() -> None:
    """Only a same-character fence of at least the opening length closes."""
    opened = "```python\ncode\n"
    assert _unclosed_fence_start(opened + "~~~\nmore\n", 0, len(opened) + 8) == 0
    assert _unclosed_fence_start("````\ncode\n```\nstill open\n", 0, 24) == 0
    closed = opened + "```   \n"
    assert _unclosed_fence_start(closed, 0, len(closed)) is None
    longer_closes = opened + "````\n"
    assert _unclosed_fence_start(longer_closes, 0, len(longer_closes)) is None


def test_unclosed_fence_inside_a_block_quote() -> None:
    """A fence quoted with `>` opens and closes only at the same quote depth."""
    quoted_open = "> ```python\n> code\n"
    assert _unclosed_fence_start(quoted_open, 0, len(quoted_open)) == 0
    wrong_depth_closes = quoted_open + "```\n"
    assert _unclosed_fence_start(wrong_depth_closes, 0, len(wrong_depth_closes)) == 0
    quoted_closes = quoted_open + "> ```\n"
    assert _unclosed_fence_start(quoted_closes, 0, len(quoted_closes)) is None
    # CommonMark allows up to three spaces of indentation after the quote marker.
    indented_open = ">   ```python\n>   code\n"
    assert _unclosed_fence_start(indented_open, 0, len(indented_open)) == 0
    indented_closes = indented_open + ">   ```\n"
    assert _unclosed_fence_start(indented_closes, 0, len(indented_closes)) is None


def _marker_numbers(body: str) -> list[int]:
    return [int(line.split("[")[1].split("]")[0]) for line in body.splitlines() if line.startswith("🔧 `")]


def test_segments_carry_their_own_renumbered_tool_trace() -> None:
    """Each split segment shows its own tool calls: markers count from 1 and point into its own trace."""
    paragraphs = _body().split("\n\n")
    third = len(paragraphs) // 3
    body = "\n\n".join(
        [
            *paragraphs[:third],
            "🔧 `alpha` [1]",
            "🔧 `beta` [2]",
            *paragraphs[third : 2 * third],
            "🔧 `gamma` [3]",
            *paragraphs[2 * third :],
        ],
    )
    events = [
        {"type": "tool_call_completed", "tool_name": name, "result_preview": f"{name} done"}
        for name in ("alpha", "beta", "gamma")
    ]
    content = build_message_content(body, extra_content={"io.mindroom.tool_trace": {"version": 2, "events": events}})

    segmented = segment_matrix_content(content, room_encrypted=False, continuation_thread_id="$thread")

    assert segmented is not None
    parts = [segmented.first, *segmented.continuations]
    names: list[str] = []
    for part in parts:
        numbers = _marker_numbers(part["body"])
        trace = part.get("io.mindroom.tool_trace")
        if not numbers:
            assert trace is None
            continue
        assert numbers == list(range(1, len(numbers) + 1))
        assert [event["tool_name"] for event in trace["events"]] == [
            line.split("`")[1] for line in part["body"].splitlines() if line.startswith("🔧 `")
        ]
        names.extend(event["tool_name"] for event in trace["events"])
    assert names == ["alpha", "beta", "gamma"]
    assert sum(1 for part in parts if _marker_numbers(part["body"])) >= 2
    assert all(calculate_event_size(part) <= _SEGMENT_TARGET_PLAINTEXT_BYTES for part in parts)


def test_segmentation_does_not_trust_deferred_preview_text_as_a_target() -> None:
    """Serialized input does not prove that a deferred wrapper was already projected with a full call."""
    body = "🔧 `shared_directories_read` [1]\n\n🔧 `call_tool` [2]\n\n" + _body()
    completed = {"type": "tool_call_completed", "result_preview": "Fixture response", "is_error": True}
    events = [
        dict(completed, tool_name="shared_directories_read"),
        dict(completed, tool_name="call_tool", args_preview="name=shared_directories_read"),
    ]
    content = build_message_content(body, extra_content={"io.mindroom.tool_trace": {"version": 2, "events": events}})

    segmented = segment_matrix_content(content, room_encrypted=False)

    assert segmented is not None
    assert segmented.continuations
    ordinary, wrapper = segmented.first["io.mindroom.tool_trace"]["events"]
    assert ordinary == events[0]
    assert wrapper == {"type": "tool_call_completed", "tool_name": "call_tool", "is_error": True}


def test_tool_trace_never_splits_a_short_answer() -> None:
    """A short answer with many tool calls stays one event; its trace sheds previews until it fits."""
    names = [f"tool_{index}" for index in range(40)]
    body = "Done.\n\n" + "\n\n".join(f"🔧 `{name}` [{index}]" for index, name in enumerate(names, start=1))
    events = [
        {"type": "tool_call_completed", "tool_name": name, "args_preview": "a" * 150, "result_preview": "r" * 500}
        for name in names
    ]
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content=build_message_content(
            body,
            extra_content={
                "io.mindroom.tool_trace": {"version": 2, "events": events},
            },
        ),
    )

    segmented = segment_matrix_content(content, room_encrypted=True)

    assert segmented is not None
    assert segmented.continuations == ()
    replacement = segmented.first["m.new_content"]
    assert "io.mindroom.tool_trace" not in segmented.first
    assert [event["tool_name"] for event in replacement["io.mindroom.tool_trace"]["events"]] == names
    assert _marker_numbers(replacement["body"]) == list(range(1, 41))
    assert calculate_event_size(segmented.first) <= _SEGMENT_TARGET_ENCRYPTED_EDIT_BYTES


def test_segment_without_room_for_its_trace_drops_its_markers() -> None:
    """Markers whose trace cannot fit are removed, since readers only strip markers a trace proves."""
    names = [f"tool_{index}" for index in range(80)]
    body = "Done.\n\n" + "\n\n".join(f"🔧 `{name}` [{index}]" for index, name in enumerate(names, start=1))
    events = [
        {"type": "tool_call_completed", "tool_name": name, "args_preview": "a" * 150, "result_preview": "r" * 500}
        for name in names
    ]
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content={"msgtype": "m.text", "body": body, "io.mindroom.tool_trace": {"version": 2, "events": events}},
    )

    segmented = segment_matrix_content(content, room_encrypted=True)

    assert segmented is not None
    replacement = segmented.first["m.new_content"]
    assert "io.mindroom.tool_trace" not in replacement
    assert "🔧" not in replacement["body"]
    assert replacement["body"].startswith("Done.")


@pytest.mark.parametrize("edit", [False, True])
def test_split_reply_preserves_footnote_definitions_in_later_segments(*, edit: bool) -> None:
    """Splitting a reply across events must not hide ``[^1]: Source`` in a later segment's ``formatted_body``."""
    filler = "\n\n".join(
        f"## Section {index}\n\nParagraph {index} with detailed prose to exceed one Matrix event budget."
        for index in range(350)
    )
    body = f"Key claim[^1] and reference[^2].\n\n{filler}\n\n[^1]: Source\n\n[^2]: https://example.com"
    message = build_message_content(body)
    content = build_matrix_edit_content(event_id="$placeholder", new_content=message) if edit else message

    segmented = segment_matrix_content(content, room_encrypted=False, continuation_thread_id="$thread")

    assert segmented is not None
    assert segmented.continuations
    first_visible = segmented.first["m.new_content"] if edit else segmented.first
    parts = [first_visible, *segmented.continuations]
    assert "".join(part["body"] for part in parts) == body
    assert "[^1]" in first_visible["body"]
    assert "[^1]: Source" not in first_visible["body"]
    assert "[^1]" in first_visible["formatted_body"]
    assert 'class="footnote-ref"' not in first_visible["formatted_body"]

    last_formatted = parts[-1]["formatted_body"]
    assert "[^1]: Source" in last_formatted
    assert "[^2]: https://example.com" in last_formatted


def test_unsplit_short_reply_with_large_tool_trace_keeps_rendered_footnotes() -> None:
    """A reply that stays in a single segment after trimming tool previews still renders HTML footnotes."""
    names = [f"tool_{index}" for index in range(40)]
    body = (
        "Answer[^1].\n\n"
        + "\n\n".join(f"🔧 `{name}` [{index}]" for index, name in enumerate(names, start=1))
        + "\n\n[^1]: Handbook"
    )
    events = [
        {"type": "tool_call_completed", "tool_name": name, "args_preview": "a" * 150, "result_preview": "r" * 500}
        for name in names
    ]
    content = build_matrix_edit_content(
        event_id="$placeholder",
        new_content=build_message_content(
            body,
            extra_content={"io.mindroom.tool_trace": {"version": 2, "events": events}},
        ),
    )

    segmented = segment_matrix_content(content, room_encrypted=True)

    assert segmented is not None
    assert segmented.continuations == ()
    formatted = segmented.first["m.new_content"]["formatted_body"]
    assert '<sup class="footnote-ref"><a href="#fn1" id="fnref1">[1]</a></sup>' in formatted
    assert (
        '<li id="fn1" class="footnote-item"><p>Handbook <a href="#fnref1" class="footnote-backref">↩︎</a></p>'
        in formatted
    )
