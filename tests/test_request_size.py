"""One rule sizes every request a reply sends: from the latest answer whose request it extends, else by estimate.

``RequestSizer`` is the owning seam; the answers carry the identity of the request they answered, as the model loop
records it (``llm.request_identity``).
"""
# ruff: noqa: D103

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest

from mindroom.config.main import Config
from mindroom.history.request_size import RequestSize, request_sizer
from mindroom.history.summary_fork import SummaryFork, compaction_fork_request, prepare_fork_request
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import lookup_fork_frame, remember_fork_frame, warm_frame_key
from mindroom.llm.media import Audio, File, Image
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    Capabilities,
    DeferredTools,
    ModelIdentity,
    ModelRequest,
    NativeCompactionReplay,
    ToolSpec,
)
from mindroom.llm.request_identity import RequestDigestMemo, request_prefixes, v2_digest
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.model_usage import ContextTokens
from mindroom.providers.pipeline.media import media_fallback_projection, media_fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.session_storage.agent_storage import create_session_storage
from tests.fakes.scripted_model import ScriptedModel
from tests.history_helpers import _completed_run, _make_config, _session, stamp_request_identity
from tests.providers.golden_support import golden_paths, load_golden
from tests.providers.openai_family_support import golden_provider
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.sessions import seed_session
from tests.support.turn_preparation import prepare_history_for_run_for_test

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import ModelProvider

_REPORTED = 1_000


def _config(tmp_path: Path) -> Config:
    authored = {"models": {"default": {"provider": "openai", "id": "scripted-model"}}, "router": {"model": "default"}}
    return bind_runtime_paths(Config.model_validate(authored), test_runtime_paths(tmp_path))


def _answered(model: ModelProvider, request: ModelRequest, content: str, *, reported: int = _REPORTED) -> Message:
    """Return the answer ``model`` gave ``request``, stamped as the loop stamps it."""
    answer = Message(
        role="assistant",
        content=content,
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=reported, output_tokens=5)),
        meta=MessageMeta(model=ModelProvenance(model.identity.id, model.identity.provider)),
    )
    stamp_request_identity(answer, model, request)
    assert answer.meta.request_identity is not None
    return answer


def _sized(tmp_path: Path, model: ModelProvider, request: ModelRequest) -> RequestSize:
    return request_sizer(model, _config(tmp_path), "default").size(request)


def _first(*messages: Message) -> ModelRequest:
    return ModelRequest(messages=(Message(role="system", content="You help."), *messages))


def test_anchor_only_sizing_never_tokenizes_a_full_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedModel([])
    first = _first(Message(role="user", content="Hi"))
    answer = _answered(model, first, "Hello")
    later = replace(first, messages=(*first.messages, answer, Message(role="user", content="More please")))
    sizer = request_sizer(model, _config(tmp_path), "default")
    index = len(first.messages)
    expected = RequestSize(_REPORTED + model.request_tokens(later, start=index), reported=True)
    request_tokens = Mock(wraps=model.request_tokens)
    monkeypatch.setattr(model, "request_tokens", request_tokens)
    assert sizer.size_from_anchor(first) is None
    request_tokens.assert_not_called()

    anchored = sizer.size_from_anchor(later)
    assert anchored is not None
    assert anchored == expected
    assert anchored.anchor_index == index
    assert anchored.anchor_context == ContextTokens(_REPORTED)
    request_tokens.assert_called_once_with(later, start=index)
    sized = sizer.size(later)
    assert sized == anchored
    assert sized.anchor_context == anchored.anchor_context
    assert sized.cache == anchored.cache
    assert request_tokens.call_args_list == [call(later, start=index)] * 2


def test_sizing_reads_live_messages_without_storing_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedModel([])
    sizer = request_sizer(model, _config(tmp_path), "default")
    block = {"type": "text", "text": "Hi"}
    first = _first(Message(role="user", content=[block]))
    answer = _answered(model, first, "Hello")
    replayed = Message.from_dict(answer.to_dict())
    later = _first(first.messages[1], replayed, Message(role="user", content="More"))
    serialize_usage = Mock(return_value={})
    monkeypatch.setattr(MessageMetrics, "to_dict", serialize_usage)

    sized = sizer.size(later, now=answer.created_at)
    assert sized.anchor_context == ContextTokens(_REPORTED)
    assert sized.cache.is_warm
    serialize_usage.assert_not_called()

    block["text"] = "Changed"
    assert sizer.size_from_anchor(later) is None
    changed = sizer.size(later, now=answer.created_at)
    assert not changed.reported
    assert changed.cache.reason == "prefix_mismatch"


def test_reported_usage_from_a_different_dispatch_route_is_not_an_anchor(tmp_path: Path) -> None:
    model = ScriptedModel([])
    first = _first(Message(role="user", content="Hi"))
    answer = _answered(model, first, "Hello")
    later = replace(first, messages=(*first.messages, answer, Message(role="user", content="More")))
    assert _sized(tmp_path, model, later).reported

    answer.meta = replace(answer.meta, cache_routing=v2_digest("dispatched to another tenant"))

    size = _sized(tmp_path, model, later)
    assert not size.reported
    assert size.anchor_index is None
    assert size.tokens == model.request_tokens(later)


def test_a_history_copy_of_an_answer_anchors_the_next_reply(tmp_path: Path) -> None:
    model = ScriptedModel([])
    first = _first(Message(role="user", content="Hi"))
    answer = _answered(model, first, "Hello")
    history = [replace(message, from_history=True) for message in (*first.messages[1:], answer)]
    reply = _first(*history, Message(role="user", content="Next question"))

    assert _sized(tmp_path, model, reply).reported


@pytest.mark.parametrize(
    "change",
    ["system prompt", "tools", "earlier message", "another model", "another endpoint"],
)
def test_a_changed_request_before_the_answer_is_sized_by_estimate(tmp_path: Path, change: str) -> None:
    model = ScriptedModel([])
    first = _first(Message(role="user", content="Hi"))
    answer = _answered(model, first, "Hello")
    messages = [*first.messages, answer, Message(role="user", content="More")]
    request = replace(first, messages=tuple(messages))
    if change == "system prompt":
        request = replace(request, messages=(Message(role="system", content="You help briefly."), *messages[1:]))
    elif change == "tools":
        request = replace(request, tools=(ToolSpec(name="probe", description=None, parameters={}, strict=None),))
    elif change == "earlier message":
        request = replace(request, messages=(messages[0], Message(role="user", content="Hey"), *messages[2:]))
    elif change == "another model":
        model = ScriptedModel([], identity=ModelIdentity(id="other-model", provider="Synthetic"))
    else:
        # The same model id served elsewhere may be another model, or the same one behind other request rewrites.
        model = ScriptedModel([], identity=replace(model.identity, endpoint="http://elsewhere/v1"))

    assert _sized(tmp_path, model, request) == RequestSize(model.request_tokens(request), reported=False)


def test_a_changed_definition_of_a_deferred_tool_ends_anchoring(tmp_path: Path) -> None:
    """A deferred tool renders nothing until a search loads it, so its own definition identifies the request."""
    model = ScriptedModel([])

    def lookup(description: str) -> ToolSpec:
        return ToolSpec(name="lookup_order", description=description, parameters={"type": "object"}, strict=None)

    first = replace(
        _first(Message(role="user", content="Where is my order?")),
        tools=(lookup("Look up an order."),),
        deferred_tools=DeferredTools(names=frozenset({"lookup_order"})),
    )
    answer = _answered(model, first, "Found it")
    later = replace(first, messages=(*first.messages, answer, Message(role="user", content="Thanks")))
    assert _sized(tmp_path, model, later).reported

    updated = replace(later, tools=(lookup("Look up an order by its id or the buyer's email."),))

    assert not _sized(tmp_path, model, updated).reported


def test_a_queued_notice_the_reply_moved_keeps_the_answer_anchoring(tmp_path: Path) -> None:
    model = ScriptedModel([])
    notice = Message(
        role="user",
        content="A newer message waits.",
        meta=MessageMeta(queued_message_notice=True),
    )
    first = _first(Message(role="user", content="Hi"), notice)
    answer = _answered(model, first, "Hello")
    later = _first(Message(role="user", content="Hi"), answer, notice)

    assert _sized(tmp_path, model, later).reported


def test_a_rewritten_attachment_ends_anchoring(tmp_path: Path) -> None:
    """A loop's sizer reads a local file again on every request, since a tool can rewrite it between two."""
    model = ScriptedModel([])
    sizer = request_sizer(model, _config(tmp_path), "default")
    path = tmp_path / "notes.txt"
    path.write_text("short")
    prompt = Message(role="user", content="Read this", files=[File(filepath=str(path))])
    first = _first(prompt)
    answer = _answered(model, first, "Read")
    later = replace(
        first,
        messages=(*first.messages, answer, Message(role="user", content="And now?")),
        _request_digest_memo=RequestDigestMemo(),
    )
    assert sizer.size(later).reported

    path.write_text("a much longer file than before")

    assert not sizer.size(later).reported


def test_reused_digests_follow_same_object_edits_and_do_not_enter_forks(tmp_path: Path) -> None:
    model = ScriptedModel([])
    tool_metadata: dict[str, dict[str, str | bool | int]] = {"arguments": {"priority": "normal"}}
    prompt = Message(role="user", content="Original", provider_data=tool_metadata)
    first = _first(prompt)
    answer = _answered(model, first, "Answer")
    notice = Message(role="user", content="Queued", meta=MessageMeta(queued_message_notice=True))
    sizer = request_sizer(model, _config(tmp_path), "default")
    request = replace(first, messages=(*first.messages, notice, answer), _request_digest_memo=RequestDigestMemo())
    assert (before := sizer.size_from_anchor(request)) is not None
    assert before.anchor_index == 3

    moved = replace(request, messages=(*first.messages, answer, notice))
    assert (after := sizer.size_from_anchor(moved)) is not None
    assert after.anchor_index == 2
    assert request_prefixes(model, moved, count_queued_notices=True) == request_prefixes(
        model,
        replace(moved, _request_digest_memo=None),
        count_queued_notices=True,
    )
    tool_metadata["arguments"]["priority"] = True
    assert sizer.size_from_anchor(moved) is None
    tool_metadata["arguments"]["priority"] = 1
    assert sizer.size_from_anchor(moved) is None
    tool_metadata["arguments"]["priority"] = "normal"
    assert sizer.size_from_anchor(moved) is not None
    prompt.content = "Edited"
    assert sizer.size_from_anchor(moved) is None

    key = warm_frame_key(tmp_path, HistoryScope(kind="agent", scope_id="sizer"), "session")
    assert deepcopy(moved)._request_digest_memo is moved._request_digest_memo
    remember_fork_frame(key, moved)
    assert (frame := lookup_fork_frame(key)) is not None
    assert frame[0].messages == ()
    assert frame[0]._request_digest_memo is None
    assert compaction_fork_request(moved, warm_only=True)._request_digest_memo is None


def test_a_rewritten_inline_attachment_ends_anchoring(tmp_path: Path) -> None:
    model = ScriptedModel([])
    image = Image(content=b"first chart", mime_type="image/png")
    prompt = Message(role="user", content="Read this", images=[image])
    first = _first(prompt)
    answer = _answered(model, first, "Read")
    later = replace(first, messages=(*first.messages, answer, Message(role="user", content="And now?")))
    assert _sized(tmp_path, model, later).reported

    prompt.images = [replace(image, content=b"second chart")]

    assert not _sized(tmp_path, model, later).reported


@pytest.mark.parametrize("media", ["url", "gone file"])
def test_media_of_unknown_content_leaves_every_later_request_without_identity(tmp_path: Path, media: str) -> None:
    """Media at a URL, or a local file that is gone, can change between requests unseen, so no answer after it anchors."""
    model = ScriptedModel([])
    if media == "url":
        looked = Message(role="user", content="Look", images=[Image(url="https://example.org/a.png")])
    else:
        looked = Message(role="user", content="Look", files=[File(filepath=str(tmp_path / "removed.txt"))])
    later = _first(
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello"),
        looked,
        Message(role="assistant", content="Seen"),
        Message(role="user", content="More"),
    )

    prefixes = request_prefixes(model, later)

    assert all(prefixes[: later.messages.index(looked) + 1])
    assert prefixes[later.messages.index(looked) + 1 :] == [None, None, None]
    assert not _sized(tmp_path, model, later).reported


@pytest.mark.parametrize("stored", ["id", "created_at", "metrics"])
def test_what_storing_an_earlier_answer_adds_keeps_a_later_answer_anchoring(tmp_path: Path, stored: str) -> None:
    """Storing a message gives it an id, a time, and timings no route sends, so the requests holding it keep their identity."""
    model = ScriptedModel([])
    first = _first(Message(role="user", content="Hi"))
    earlier = _answered(model, first, "Hello")
    second = replace(first, messages=(*first.messages, earlier, Message(role="user", content="More")))
    answer = _answered(model, second, "Sure", reported=_REPORTED + 50)
    later = replace(second, messages=(*second.messages, answer, Message(role="user", content="Thanks")))
    expected = _sized(tmp_path, model, later)

    if stored == "metrics":
        earlier.metrics = MessageMetrics(tokens=earlier.metrics.tokens, duration=2.5, time_to_first_token=0.3)
    else:
        setattr(earlier, stored, {"id": "stored-message-7", "created_at": 1_700_000_000}[stored])

    assert expected == RequestSize(_REPORTED + 50 + model.request_tokens(later, start=4), reported=True)
    assert _sized(tmp_path, model, later) == expected


def test_an_answer_without_a_reported_size_leaves_an_earlier_answer_anchoring(tmp_path: Path) -> None:
    model = ScriptedModel([])
    first = _first(Message(role="user", content="Hi"))
    earlier = _answered(model, first, "Hello")
    second = replace(first, messages=(*first.messages, earlier, Message(role="user", content="More")))
    unreported = _answered(model, second, "Sure")
    # A server that reports no usage.
    unreported.metrics = MessageMetrics()
    later = replace(second, messages=(*second.messages, unreported, Message(role="user", content="Thanks")))

    size = _sized(tmp_path, model, later)

    assert size == RequestSize(_REPORTED + model.request_tokens(later, start=len(first.messages)), reported=True)


@pytest.mark.parametrize("answered_on", [None, "spare"])
@pytest.mark.parametrize("restart", [False, True])
def test_usage_and_warmth_require_the_answering_alias(
    tmp_path: Path,
    answered_on: str | None,
    *,
    restart: bool,
) -> None:
    model = ScriptedModel([])
    first = replace(_first(Message(role="user", content="Hi")), fallback_model=answered_on)
    answer = _answered(model, first, "Hello")
    answer.meta = replace(answer.meta, fallback_model=answered_on)
    answer.created_at = time.time()
    if restart:
        answer = Message.from_dict(answer.to_dict())
    later = replace(first, messages=(*first.messages, answer))
    assert _sized(tmp_path, model, later).cache.is_warm
    for alias in {None, "spare", "another"} - {answered_on}:
        sized = _sized(tmp_path, model, replace(later, fallback_model=alias))
        assert (sized.anchor_index, sized.cache.reason) == (None, "route_mismatch")
        assert request_prefixes(model, replace(first, fallback_model=alias)) != request_prefixes(model, first)


def test_a_native_checkpoint_bounds_the_answers_that_anchor(tmp_path: Path) -> None:
    model = ScriptedModel([])
    native = NativeCompactionReplay(route="route-1", threshold=1_000)
    first = replace(_first(Message(role="user", content="Hi")), native_compaction=native)
    answer = _answered(model, first, "Hello")
    checkpoint = {"route": "route-1", "items": [{"type": "compaction", "content": "Earlier turns."}]}
    answer.meta = replace(answer.meta, native_compaction=checkpoint)
    later = replace(first, messages=(*first.messages, answer, Message(role="user", content="More")))

    assert not _sized(tmp_path, model, later).reported


@pytest.mark.asyncio
async def test_the_latest_answer_s_replayed_reasoning_counts_before_the_next_reply(tmp_path: Path) -> None:
    """On the Kimi route the next reply's first request sends the latest answer's ``reasoning_content`` back.

    Its size is the answer's reported request plus that answer as the route sends it, reasoning included.
    """
    config, runtime_paths = _make_config(tmp_path)
    kimi = _kimi_route(tmp_path)
    question = Message(role="user", content="What should I pack for Paris tomorrow?")
    answered = ModelRequest(messages=(question,))
    answer = Message(
        role="assistant",
        content="Pack a light rain jacket.",
        reasoning_content=_REASONING,
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=_REPORTED, output_tokens=40)),
        meta=MessageMeta(model=ModelProvenance(kimi.identity.id, kimi.identity.provider)),
    )
    stamp_request_identity(answer, kimi, answered)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = seed_session(storage, _session("session-1", runs=[_completed_run("run-1", messages=[question, answer])]))

    prepared = await prepare_history_for_run_for_test(
        agent_name="test_agent",
        full_prompt="And for the evening?",
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=None,
        model=kimi,
        storage=storage,
        session=session,
    )

    reasoning = kimi.request_tokens(ModelRequest(messages=(Message(role="user", content=_REASONING),)))
    assert prepared.compaction_decision.request_tokens is not None
    assert prepared.compaction_decision.request_tokens >= _REPORTED + reasoning


def test_answered_audio_does_not_anchor_follow_up_sizing_on_audio_capable_routes(tmp_path: Path) -> None:
    """Request 2 skips an audio-inclusive anchor (falling back to an earlier one or estimate); request 3 anchors on 2."""
    inner = ScriptedModel([])
    model = WrappedProvider(
        inner,
        partial(media_fallback_stream, fallback_prompt="Fallback"),
        media_fallback_projection("Fallback"),
    )
    voice = Message(role="user", content="Voice transcript", audio=[Audio(id="att_v1", content=b"RIFF", format="wav")])
    req_1 = replace(_first(voice), _request_digest_memo=RequestDigestMemo())
    asst_1 = _answered(model, req_1, "Calling tool", reported=5_022)
    tool_1 = Message(role="tool", tool_call_id="call_1", content="ok")
    req_2 = replace(req_1, messages=(*req_1.messages, asst_1, tool_1))

    # The transcript identity still matches, but the model no longer gets the audio it originally answered.
    sizer = request_sizer(model, _config(tmp_path), "default")
    now = float(asst_1.created_at)
    size = sizer.size(req_2, now=now)
    assert size == RequestSize(model.request_tokens(req_2), reported=False)
    assert size.tokens < 5_000
    assert not size.cache.is_warm
    assert size.cache.reason == "prefix_unverified"
    fork = SummaryFork(sizer=sizer, request=req_2, context_window=48_000, reserve_tokens=500, mid_turn=False)
    assert prepare_fork_request(fork, summary_prompt="Summarize", summary_model_identity=model.identity, now=now) == (
        None,
        "prefix_unverified",
    )

    # Request 3 anchors on asst_2 (which answered the audio-omitted request 2).
    asst_2 = _answered(model, req_2, "Calling tool 2", reported=61)
    req_3 = replace(
        req_2,
        messages=(*req_2.messages, asst_2, Message(role="tool", tool_call_id="call_2", content="ok")),
    )
    assert _sized(tmp_path, model, req_3) == RequestSize(61 + model.request_tokens(req_3, start=4), reported=True)

    # With an earlier text turn, request 2 falls back to that turn's anchor instead of asst_1.
    req_0 = _first(Message(role="user", content="Earlier"))
    asst_0 = _answered(model, req_0, "Earlier reply", reported=800)
    with_prior_1 = replace(req_0, messages=(*req_0.messages, asst_0, voice))
    prior_asst_1 = _answered(model, with_prior_1, "Calling tool", reported=5_900)
    with_prior_2 = replace(with_prior_1, messages=(*with_prior_1.messages, prior_asst_1, tool_1))
    assert _sized(tmp_path, model, with_prior_2) == RequestSize(
        800 + model.request_tokens(with_prior_2, start=2),
        reported=True,
    )

    # An audio-omitting route never sent the audio, so asst_1 still anchors request 2.
    omitting_inner = ScriptedModel([], capabilities=Capabilities(omitted_media=frozenset({"audio"})))
    omitting = WrappedProvider(
        omitting_inner,
        partial(media_fallback_stream, fallback_prompt="Fallback"),
        media_fallback_projection("Fallback"),
    )
    omitting_asst = _answered(omitting, req_1, "Calling tool", reported=90)
    omitting_req_2 = replace(req_1, messages=(*req_1.messages, omitting_asst, tool_1))
    assert _sized(tmp_path, omitting, omitting_req_2) == RequestSize(
        90 + omitting.request_tokens(omitting_req_2, start=2),
        reported=True,
    )


def _kimi_route(tmp_path: Path) -> ModelProvider:
    """Return the Kimi Chat adapter one of its goldens configures, without network access."""
    golden = load_golden(golden_paths(("kimi",))[0])
    root = tmp_path / "kimi"
    root.mkdir()
    return golden_provider(golden, root).adapter


_REASONING = "The forecast says rain in the evening, so a light jacket and closed shoes are the right call. " * 12
