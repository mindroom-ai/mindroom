"""The request bodies of the OpenAI Responses and Codex routes: replay of stored turns, cache prefixes, Codex fields."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import sys
from dataclasses import replace
from io import BytesIO
from typing import TYPE_CHECKING, Any, Literal

import httpx
import pytest
from openai.types.responses import Response, ResponseUsage
from openai.types.responses.response_input_item_param import ResponseInputItemParam
from PIL import Image as PILImage
from pydantic import BaseModel, ConfigDict, TypeAdapter

from mindroom.agent_loop.model_loop import LoopHooks, ModelCallBudget, SendRequest
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.agent_loop.spec import AgentSpec
from mindroom.ai_runtime import (
    queued_message_signal_context,
    queued_notice_after_tool_batch,
    queued_notice_on_resume_entry,
)
from mindroom.approval.receipt import _build_approval_receipt, approval_receipt_hook
from mindroom.approval.receipt_readers import approval_receipt_context
from mindroom.attachments.media import attachment_records_to_media
from mindroom.attachments.storage import AttachmentRecord
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, approval_arguments_digest
from mindroom.history.request_messages import TurnMessages, build_request, build_resume_request, scope_history_messages
from mindroom.history.request_size import RequestSizer
from mindroom.history.summary_call import CompactionForkToolCallError, request_compaction_summary
from mindroom.history.summary_fork import SummaryFork, compaction_fork_request, prepare_fork_request
from mindroom.history.types import HistoryScope
from mindroom.history.unread_tool_results import sized_unread_results, unread_tool_result_hooks
from mindroom.llm.errors import ProviderError, fails_over
from mindroom.llm.image_encoding import MAX_IMAGE_SOURCE_BYTES
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, Audio, File, Image, Video
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import DeferredTools, ModelRequest, RequestOverrides, TurnCompleted, UsageReported
from mindroom.llm.request_identity import message_digest, request_prefixes
from mindroom.llm.runs import RunRecord, VideoBudget
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.loop_hooks import _prune_in_turn_tool_images_hook
from mindroom.media_inputs import MediaInputs
from mindroom.mid_turn import QueuedMessage
from mindroom.model_defaults import CODEX_BASE_URL, OPENAI_BASE_URL_DEFAULT
from mindroom.providers.openai.build import accepted_extra_kwargs, build_provider
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.openai.chat_wire import ChatStream, chat_request_kwargs, sdk_call_kwargs
from mindroom.providers.openai.media import chat_file_part, responses_file_part
from mindroom.providers.openai.response_replay import RESPONSE_OUTPUT_KEY
from mindroom.providers.openai.responses import ResponsesAdapter
from mindroom.providers.openai.responses_replay_plan import _responses_replay, conversation_digest
from mindroom.providers.openai.responses_wire import (
    ResponsesStream,
    _responses_input,
    responses_request_kwargs,
)
from mindroom.providers.openai.schema import strict_response_schema
from mindroom.providers.openai.settings import ChatSettings
from mindroom.providers.openai.tool_search import openai_native_tool_search_supported
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.tool_function import ToolValue
from tests.agent_loop.helpers import collect, context, gated, toolkit
from tests.providers.golden_support import pipeline_provider, responses_events, streamed_reply
from tests.providers.openai_family_support import openai_family_adapter, provider_runtime, responses_adapter
from tests.support.video import clip_bytes

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.llm.provider import NativeCompactionReplay
    from mindroom.llm.usage import MessageMetrics
    from mindroom.providers.openai import client_video
    from mindroom.providers.openai.responses_wire import ResponsesTurnParts

_CHECKPOINT = {"type": "compaction", "id": "cmp_latest", "encrypted_content": "opaque-checkpoint"}
_ANSWER = {
    "type": "message",
    "id": "msg_answer",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "Ready", "annotations": []}],
}
_REASONING = {"type": "reasoning", "id": "rs_first", "summary": [], "encrypted_content": "opaque-reasoning"}
# Reasoning as a stored response returns it when its request asks for no encrypted content.
_STORED_REASONING = {"type": "reasoning", "id": "rs_first", "summary": []}
_CALL = {
    "type": "function_call",
    "id": "fc_lookup",
    "call_id": "call_lookup",
    "name": "lookup",
    "arguments": "{}",
    "status": "completed",
}
# Hosted search items as the provider writes them: a server-executed search has no ``call_id``.
_SEARCH_CALL = {
    "id": "tsc_1",
    "type": "tool_search_call",
    "arguments": {"queries": ["weather"]},
    "execution": "server",
    "status": "completed",
}
_SEARCH_OUTPUT = {
    "id": "tso_1",
    "type": "tool_search_output",
    "execution": "server",
    "status": "completed",
    "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
}


def _response(output: list[dict[str, Any]], *, status: str = "completed") -> Response:
    return Response.model_validate(
        {
            "id": "resp_done",
            "object": "response",
            "created_at": 1,
            "model": "gpt-6-astra",
            "status": status,
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 6000,
                "output_tokens": 10,
                "total_tokens": 6010,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            "error": None,
            "incomplete_details": None,
        },
    )


def _streamed(
    response: Response,
    *,
    store: bool | None,
    portable_replay: bool = False,
    native_compaction: NativeCompactionReplay | None = None,
) -> ResponsesTurnParts:
    """Return the finished turn of ``response`` streamed as the API streams it (``responses_events``)."""
    stream = ResponsesStream(
        provider="OpenAI Responses",
        store=store,
        portable_replay=portable_replay,
        native_compaction=native_compaction,
        conversation_digest=conversation_digest([]),
    )
    for event in responses_events(response.model_dump(mode="json", exclude_none=True)):
        stream.add(event)
    assert stream.ended
    return stream.finish()


def _parsed(adapter: ResponsesAdapter, output: list[dict[str, Any]], **message: Any) -> Message:  # noqa: ANN401
    """Return the stored assistant message of one response, parsed as the route parses it without native replay."""
    parts = _streamed(
        _response(output),
        store=adapter.wire.store,
        native_compaction=adapter.native_compaction_settings(
            threshold=1024,
            history_generation="",
            allow_authored=False,
        ),
    )
    fields = {
        "content": parts.content,
        "tool_calls": parts.tool_calls or None,
        "provider_data": parts.provider_data,
        "meta": parts.meta,
    }
    return Message(role="assistant", **{**fields, **message})


def _input(messages: list[Message], *, store: bool | None = False, portable: bool = False, **kwargs: Any) -> list[Any]:  # noqa: ANN401
    return _responses_input(
        _responses_replay(
            messages,
            store=store,
            portable_replay=portable,
            native_compaction=kwargs.get("native_compaction"),
        ),
        cache_system_prompt=kwargs.get("cache_system_prompt", False),
        explicit_breakpoint=kwargs.get("explicit_breakpoint", False),
        provider="OpenAI Responses",
    )


def _call(name: str, call_id: str | None = None) -> dict[str, Any]:
    return {
        "id": f"fc_{name}",
        "call_id": call_id or f"call_{name}",
        "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"service": name})},
    }


# --- Ordered output replay ------------------------------------------------------------------------------------


def test_reasoning_and_hosted_search_replay_ahead_of_their_calls(tmp_path: Path) -> None:
    """Explicit replay sends every reasoning item and search before the call it produced, then the results."""
    adapter = responses_adapter(tmp_path, store=False)
    second_reasoning = {**_REASONING, "id": "rs_second"}
    second_call = {**_CALL, "id": "fc_second", "call_id": "call_second"}
    output: list[dict[str, Any]] = [_REASONING, _SEARCH_CALL, _CALL, second_reasoning, second_call]
    assistant = _parsed(adapter, output)
    messages = [
        Message(role="user", content="Look up the status."),
        assistant,
        Message(role="tool", tool_call_id="fc_lookup", content="Found it"),
        Message(role="tool", tool_call_id="fc_second", content="Found it"),
    ]

    replay = _input(messages)

    assert replay[1:6] == output
    assert replay[6:] == [
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Found it"},
        {"type": "function_call_output", "call_id": "call_second", "output": "Found it"},
    ]


@pytest.mark.parametrize("retain_call", [False, True])
def test_ordered_replay_never_resurrects_a_filtered_call(tmp_path: Path, *, retain_call: bool) -> None:
    """Calls the history policy removed from canonical history stay out of the ordered replay."""
    adapter = responses_adapter(tmp_path, store=False)
    removed = {**_CALL, "id": "fc_removed", "call_id": "call_removed"}
    parsed = _parsed(adapter, [_REASONING, removed, _CALL])
    assert parsed.tool_calls is not None
    messages = [
        Message(role="user", content="Original request."),
        Message(
            role="assistant",
            tool_calls=parsed.tool_calls[1:] if retain_call else None,
            provider_data=parsed.provider_data,
        ),
    ]
    if retain_call:
        messages.append(Message(role="tool", tool_call_id="fc_lookup", content="Found it"))

    replay = _input(messages)

    expected = (
        [_REASONING, _CALL, {"type": "function_call_output", "call_id": "call_lookup", "output": "Found it"}]
        if retain_call
        else [_REASONING]
    )
    assert replay[1:] == expected


def test_a_reasoning_tail_after_a_checkpoint_replays_once(tmp_path: Path) -> None:
    """A later ordinary response keeps its reasoning without repeating the checkpoint's tail."""
    adapter = responses_adapter(tmp_path, store=False)
    native = adapter.native_compaction_settings(threshold=1024, history_generation="", allow_authored=False)
    checkpoint = _parsed(adapter, [_CHECKPOINT, _ANSWER])
    ordinary = _parsed(adapter, [_REASONING, _ANSWER])
    messages = [
        Message(role="user", content="Original request."),
        checkpoint,
        Message(role="user", content="Continue."),
        ordinary,
    ]

    assert _input(messages, native_compaction=native) == [
        _CHECKPOINT,
        _ANSWER,
        {"role": "user", "content": "Continue."},
        _REASONING,
        _ANSWER,
    ]


def test_ordered_output_never_restores_rewritten_text(tmp_path: Path) -> None:
    """A request-local edit of the canonical text wins over the captured provider output."""
    adapter = responses_adapter(tmp_path, store=False)
    parsed = _parsed(adapter, [_REASONING, _ANSWER], content="Rewritten answer.")

    replay = _input([parsed])

    assert replay[0] == {"role": "assistant", "content": "Rewritten answer."}
    assert "Ready" not in json.dumps(replay)


def test_a_rewritten_tool_turn_replays_its_calls_from_canonical_history(tmp_path: Path) -> None:
    """A rewritten answer keeps its calls without reusing the provider span it no longer matches."""
    adapter = responses_adapter(tmp_path, store=False)
    parsed = _parsed(adapter, [_REASONING, _ANSWER, _CALL], content="Rewritten answer.")
    messages = [parsed, Message(role="tool", tool_call_id="fc_lookup", content="Found it")]
    original = [message.to_dict() for message in messages]

    assert _input(messages) == [
        {"role": "assistant", "content": "Rewritten answer."},
        {"type": "function_call", "call_id": "call_lookup", "name": "lookup", "arguments": "{}", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Found it"},
    ]
    assert [message.to_dict() for message in messages] == original


def test_stored_output_missing_one_of_the_turn_s_calls_is_not_reused(tmp_path: Path) -> None:
    """Captured output that cannot account for every call cannot order them; the calls replay from canonical history."""
    adapter = responses_adapter(tmp_path, store=False)
    parsed = _parsed(adapter, [_REASONING, _CALL])
    assert parsed.tool_calls is not None
    messages = [
        Message(role="user", content="Check both services."),
        replace(parsed, tool_calls=[*parsed.tool_calls, _call("second")]),
        Message(role="tool", tool_call_id="fc_lookup", content="Found it"),
        Message(role="tool", tool_call_id="fc_second", content="Second ready"),
    ]

    replay = _input(messages)

    assert replay[1:] == [
        {"type": "function_call", "call_id": "call_lookup", "name": "lookup", "arguments": "{}", "status": "completed"},
        {
            "type": "function_call",
            "call_id": "call_second",
            "name": "lookup",
            "arguments": json.dumps({"service": "second"}),
            "status": "completed",
        },
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Found it"},
        {"type": "function_call_output", "call_id": "call_second", "output": "Second ready"},
    ]


@pytest.mark.parametrize(
    ("store", "portable"),
    [(True, False), (True, True), (False, False)],
    ids=["stored", "portable", "unstored"],
)
@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_every_response_records_its_ordered_output(*, store: bool, portable: bool, status: str) -> None:
    """Every response that ends records its output in order, hosted searches included, whatever its route stores.

    A cut-off response records it without its reasoning, which may lack the item that must follow it.
    """
    output: list[dict[str, Any]] = [_REASONING, _SEARCH_CALL, _SEARCH_OUTPUT, _ANSWER, _CALL]

    parts = _streamed(_response(output, status=status), store=store, portable_replay=portable)

    assert parts.provider_data[RESPONSE_OUTPUT_KEY] == (output if status == "completed" else output[1:])
    assert "tool_search_items" not in parts.provider_data


@pytest.mark.parametrize(
    ("output", "as_recorded"),
    [
        ([_REASONING, _ANSWER], True),
        ([_STORED_REASONING, _ANSWER], False),
        ([_REASONING, {**_STORED_REASONING, "id": "rs_second"}, _ANSWER], False),
        ([_ANSWER], False),
    ],
    ids=["encrypted-reasoning", "stored-reasoning", "partly-encrypted-reasoning", "no-reasoning"],
)
@pytest.mark.parametrize("store", [True, False])
def test_a_reply_replays_as_recorded_only_with_its_encrypted_reasoning(
    output: list[dict[str, Any]],
    *,
    as_recorded: bool,
    store: bool,
) -> None:
    """Recorded output goes as recorded only while all its reasoning can go with it; otherwise the turn is rebuilt.

    A rebuild sends the same text without reasoning, which output without encrypted reasoning cannot resend.
    """
    reply = Message(
        role="assistant",
        content="Ready",
        provider_data={"response_id": "resp_1", RESPONSE_OUTPUT_KEY: output},
    )

    replay = _input([reply, Message(role="user", content="Thanks.")], store=store)

    assert replay[:-1] == (output if as_recorded else [{"role": "assistant", "content": "Ready"}])


def test_a_cut_off_reply_replays_rebuilt_after_the_searches_it_ran() -> None:
    """A response the output limit cut off replays its text and calls without reasoning, after its searches."""
    parts = _streamed(_response([_REASONING, _SEARCH_CALL, _SEARCH_OUTPUT, _CALL], status="incomplete"), store=False)
    reply = Message(role="assistant", tool_calls=parts.tool_calls, provider_data=parts.provider_data)

    replay = _input([reply, Message(role="tool", tool_call_id="fc_lookup", content="Not run")])

    assert replay == [
        _without_item_id(_SEARCH_CALL),
        _without_item_id(_SEARCH_OUTPUT),
        {"type": "function_call", "call_id": "call_lookup", "name": "lookup", "arguments": "{}", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Not run"},
    ]


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_a_call_into_a_searched_namespace_replays_with_its_namespace(status: str) -> None:
    """A call to a tool a hosted search loaded under a namespace names that namespace again whenever it replays.

    The provider resolves the call's name only within its namespace and rejects the call without it. A completed
    response replays as recorded and a cut-off one is rebuilt; both go through the stored message.
    """
    search_output = {
        **_SEARCH_OUTPUT,
        "tools": [
            {
                "type": "namespace",
                "name": "crm",
                "description": "Customer records.",
                "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
            },
        ],
    }
    output: list[dict[str, Any]] = [_REASONING, _SEARCH_CALL, search_output, {**_CALL, "namespace": "crm"}]
    parts = _streamed(_response(output, status=status), store=False)
    reply = Message(role="assistant", tool_calls=parts.tool_calls, provider_data=parts.provider_data)

    replay = _input(
        [
            Message.from_dict(json.loads(json.dumps(reply.to_dict()))),
            Message(role="tool", tool_call_id="fc_lookup", content="Found"),
        ],
    )

    assert [item.get("namespace") for item in replay if item.get("type") == "function_call"] == ["crm"]


@pytest.mark.parametrize("reasoning", [None, _REASONING, {"type": "reasoning", "id": "rs_last", "summary": []}])
@pytest.mark.parametrize("retained", ["none", "second", "both"])
@pytest.mark.parametrize("portable", [False, True])
def test_legacy_responses_replay_rebuilds_calls_without_reasoning(
    reasoning: dict[str, Any] | None,
    retained: str,
    *,
    portable: bool,
) -> None:
    """A legacy reasoning tail cannot authorize replaying any original provider item id."""
    data: dict[str, Any] = {"response_id": "resp_legacy"}
    if reasoning is not None:
        data["reasoning_output"] = reasoning
    names = {"none": [], "second": ["second"], "both": ["first", "second"]}[retained]
    messages = [
        Message(role="user", content="Check both services."),
        Message(
            role="assistant",
            content="Current answer.",
            tool_calls=[_call(name) for name in names] or None,
            provider_data=data,
        ),
        *[Message(role="tool", tool_call_id=f"fc_{name}", content=f"{name.title()} ready") for name in names],
        Message(role="user", content="Continue."),
    ]
    original = [message.to_dict() for message in messages]

    replay = _input(messages, store=portable, portable=portable)

    assert replay[:2] == [
        {"role": "user", "content": "Check both services."},
        {"role": "assistant", "content": "Current answer."},
    ]
    assert replay[2:-1] == [
        *[
            {
                "type": "function_call",
                "call_id": f"call_{name}",
                "name": "lookup",
                "arguments": json.dumps({"service": name}),
                "status": "completed",
            }
            for name in names
        ],
        *[
            {"type": "function_call_output", "call_id": f"call_{name}", "output": f"{name.title()} ready"}
            for name in names
        ],
    ]
    assert replay[-1] == {"role": "user", "content": "Continue."}
    assert [message.to_dict() for message in messages] == original


@pytest.mark.parametrize("retain_call", [False, True])
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (["first", "second"], [{"type": "input_text", "text": "first"}, {"type": "input_text", "text": "second"}]),
        ([{"type": "text", "text": "answer"}], [{"type": "input_text", "text": "answer"}]),
        ([{"type": "output_text", "text": "answer", "annotations": []}], [{"type": "input_text", "text": "answer"}]),
        (
            [
                {"type": "input_text", "text": "answer"},
                {"type": "input_image", "file_id": "file_image", "detail": "auto"},
            ],
            [
                {"type": "input_text", "text": "answer"},
                {"type": "input_image", "file_id": "file_image", "detail": "auto"},
            ],
        ),
    ],
)
def test_reconstructed_assistant_content_is_valid_responses_input(
    content: list[Any],
    expected: list[dict[str, Any]],
    *,
    retain_call: bool,
) -> None:
    """Every canonical content shape becomes valid input without losing media or text."""
    messages = [
        Message(
            role="assistant",
            content=content,
            tool_calls=[_call("lookup", "call_lookup")] if retain_call else None,
            provider_data={"reasoning_output": _REASONING},
        ),
    ]
    if retain_call:
        messages.append(Message(role="tool", tool_call_id="fc_lookup", content="Found it"))
    original = [message.to_dict() for message in messages]

    replay = _input(messages)

    assert TypeAdapter(list[ResponseInputItemParam]).validate_python(replay)[0] == {
        "role": "assistant",
        "content": expected,
    }
    assert replay[0] == {"role": "assistant", "content": expected}
    assert len(replay) == (3 if retain_call else 1)
    assert [message.to_dict() for message in messages] == original


# --- Hosted tool-search items ---------------------------------------------------------------------------------


def _without_item_id(item: dict[str, Any]) -> dict[str, Any]:
    """Return a search item as a replay without its reasoning sends it: the provider rejects its ID alone."""
    return {key: value for key, value in item.items() if key != "id"}


def test_search_items_replay_ahead_of_the_discovered_function_call() -> None:
    """Recorded search items go back immediately ahead of the message's replayed function calls.

    The output recorded no reasoning, so the items and the call go without their item IDs.
    """
    function = {"name": "get_weather", "arguments": "{}"}
    call = {"id": "fc_1", "call_id": "call_1", "type": "function", "function": function}
    recorded_call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", **function}
    assistant = Message(
        role="assistant",
        content="",
        tool_calls=[call],
        provider_data={RESPONSE_OUTPUT_KEY: [dict(_SEARCH_CALL), dict(_SEARCH_OUTPUT), recorded_call]},
    )
    messages = [
        Message(role="user", content="weather?"),
        assistant,
        Message(role="tool", content="sunny", tool_call_id="fc_1"),
    ]

    assert _input(messages) == [
        {"role": "user", "content": "weather?"},
        _without_item_id(_SEARCH_CALL),
        _without_item_id(_SEARCH_OUTPUT),
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
    ]


def test_search_items_replay_with_their_own_turn_not_an_identical_earlier_one() -> None:
    """An earlier assistant turn with the same text cannot claim a later turn's search items."""
    answer = {**_ANSWER, "content": [{"type": "output_text", "text": "same text", "annotations": []}]}
    later = Message(
        role="assistant",
        content="same text",
        provider_data={RESPONSE_OUTPUT_KEY: [dict(_SEARCH_CALL), answer]},
    )
    messages = [
        Message(role="user", content="q1"),
        Message(role="assistant", content="same text"),
        Message(role="user", content="q2"),
        later,
    ]

    assert _input(messages) == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "same text"},
        {"role": "user", "content": "q2"},
        _without_item_id(_SEARCH_CALL),
        {"role": "assistant", "content": "same text"},
    ]


def test_a_reply_without_text_or_calls_replays_as_an_empty_answer() -> None:
    """An assistant message with neither text nor calls still replays as the turn it was, with empty text."""
    assert _input([Message(role="user", content="Hi."), Message(role="assistant")]) == [
        {"role": "user", "content": "Hi."},
        {"role": "assistant", "content": ""},
    ]


def test_claude_blocks_are_not_replayed_to_responses() -> None:
    """A Claude turn's stored blocks, server-tool blocks included, stay out when a thread switches to Responses."""
    assistant = Message(
        role="assistant",
        content="Claude searched here.",
        provider_data={
            "claude_blocks": [
                {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "here"}},
                {"type": "text", "text": "Claude searched here."},
            ],
        },
    )

    assert _input([assistant]) == [{"role": "assistant", "content": "Claude searched here."}]


# --- Replies an older release stored --------------------------------------------------------------------------

# A tool turn after a hosted tool search as v2026.10.651 stored it (``Message.to_dict``), keyed by how its response
# ended: on a stored route, on an unstored route without and with reasoning, and cut off by the output limit.
_V2026_10_651_SEARCH_ITEMS: list[dict[str, Any]] = [
    {
        "id": "tsc_1",
        "arguments": {"queries": ["weather"]},
        "execution": "server",
        "status": "completed",
        "type": "tool_search_call",
    },
    {
        "id": "tso_1",
        "execution": "server",
        "status": "completed",
        "tools": [{"name": "get_weather", "parameters": {"type": "object"}, "type": "function"}],
        "type": "tool_search_output",
    },
]
_V2026_10_651_PROVIDER_DATA: dict[str, dict[str, Any]] = {
    "stored": {
        "tool_search_items": _V2026_10_651_SEARCH_ITEMS,
        "response_id": "resp_1",
        "mindroom_response_stored": True,
        "mindroom_conversation_sha256": "d31229fc7f47dc5edce3e26cc3c5f1863d6a9936eeac56eb8d04fcbf185d9152",
        "mindroom_portable_replay": False,
        "mindroom_native_compaction": None,
    },
    "unstored-without-reasoning": {
        "tool_search_items": _V2026_10_651_SEARCH_ITEMS,
        "response_id": "resp_1",
        "mindroom_response_stored": False,
        "mindroom_portable_replay": False,
        "mindroom_native_compaction": None,
    },
    "unstored-with-reasoning": {
        "tool_search_items": _V2026_10_651_SEARCH_ITEMS,
        "response_id": "resp_1",
        "mindroom_response_stored": False,
        "mindroom_portable_replay": False,
        "mindroom_native_compaction": None,
        "mindroom_response_output": [
            {
                "id": "rs_1",
                "summary": [{"text": "Need the tool.", "type": "summary_text"}],
                "type": "reasoning",
                "encrypted_content": "opaque-reasoning",
            },
            *_V2026_10_651_SEARCH_ITEMS,
            {
                "id": "msg_1",
                "content": [{"annotations": [], "text": "Checking the forecast.", "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            },
            {
                "arguments": '{"city": "Paris"}',
                "call_id": "call_1",
                "name": "get_weather",
                "type": "function_call",
                "id": "fc_1",
                "status": "completed",
            },
        ],
    },
    "cut-off": {
        "tool_search_items": _V2026_10_651_SEARCH_ITEMS,
        "response_id": "resp_1",
        "mindroom_response_stored": False,
    },
}


@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize("row", list(_V2026_10_651_PROVIDER_DATA))
def test_a_reply_v2026_10_651_stored_replays_as_that_release_sent_it(row: str, *, store: bool) -> None:
    """Each tool turn v2026.10.651 stored replays as that release sent it, its search items included.

    The expected inputs are the ones v2026.10.651 built for this history.
    """
    reply = Message.from_dict(
        {
            "role": "assistant",
            "content": "Checking the forecast.",
            "tool_calls": [
                {
                    "id": "fc_1",
                    "call_id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                },
            ],
            "provider_data": json.loads(json.dumps(_V2026_10_651_PROVIDER_DATA[row])),
        },
    )
    history = [
        Message(role="system", content="Changed prompt."),
        Message(role="user", content="Weather in Paris?"),
        reply,
        Message(role="tool", tool_call_id="fc_1", content="light rain"),
        Message(role="user", content="And tomorrow?"),
    ]
    call = {"call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}', "status": "completed"}
    recorded = _V2026_10_651_PROVIDER_DATA[row].get("mindroom_response_output")
    turn = (
        [*recorded[:-1], {"type": "function_call", "id": "fc_1", **call}]
        if recorded is not None
        else [
            *(_without_item_id(item) for item in _V2026_10_651_SEARCH_ITEMS),
            {"role": "assistant", "content": "Checking the forecast."},
            {"type": "function_call", **call},
        ]
    )

    assert _input(history, store=store) == [
        {"role": "developer", "content": "Changed prompt."},
        {"role": "user", "content": "Weather in Paris?"},
        *turn,
        {"type": "function_call_output", "call_id": "call_1", "output": "light rain"},
        {"role": "user", "content": "And tomorrow?"},
    ]


# --- Storage, continuation, and recorded policy ---------------------------------------------------------------


def _request(adapter: ResponsesAdapter, messages: list[Message], **request: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return one request's body fields, SDK keywords and ``extra_body`` merged as the SDK sends them."""
    kwargs = responses_request_kwargs(
        model_id=adapter.identity.id,
        request=ModelRequest(messages=messages, **request),
        settings=adapter.settings,
        wire=adapter.wire,
        provider=adapter.identity.provider,
        codex_home=adapter.settings.codex_home,
    )
    return {**kwargs.pop("extra_body", {}), **kwargs}


def _stored_response(response_id: str, before: list[Message] | None = None) -> dict[str, Any]:
    """Return the provider data of a stored response whose request sent the conversation ``before``."""
    return {"response_id": response_id, "mindroom_conversation_sha256": conversation_digest(before or [])}


def test_the_conversation_digest_is_the_one_stored_responses_recorded() -> None:
    """The digest of a conversation stays the value releases before it stored, so their responses still continue."""
    messages = [
        Message(role="system", content="Pack light."),
        Message(
            role="user",
            content="What should I pack? Café ☕",
            images=[Image(id="img_1", url="https://example.test/a.png")],
            audio=[Audio(id="audio_1", content=b"RIFF", format="wav")],
            files=[File(id="file_1", content=b"notes", mime_type="text/plain", filename="notes.txt")],
        ),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                },
            ],
        ),
        Message(role="tool", content="Sunny, 21°C", tool_call_id="call_1"),
    ]

    assert conversation_digest(messages) == "3fc622e2bd6b317a54a71aff6aec2957d51ba38cf22bf2fd1fb3126cc5cc388c"
    assert conversation_digest([]) == "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"


def test_a_stored_tool_turn_continues_whatever_the_model_name(tmp_path: Path) -> None:
    """Continuation does not depend on the model name, so aliases and non-reasoning models continue too."""
    adapter = responses_adapter(tmp_path, model_id="custom-alias", store=True)
    assistant = Message(
        role="assistant",
        tool_calls=[_call("status", "call_1")],
        provider_data=_stored_response("resp_1"),
    )
    messages = [assistant, Message(role="tool", content="ready", tool_call_id="fc_status")]

    request = _request(adapter, messages)

    assert (request["store"], request["previous_response_id"]) == (True, "resp_1")
    assert request["input"] == [{"type": "function_call_output", "call_id": "call_1", "output": "ready"}]


# --- Replay after a provider switch ---------------------------------------------------------------------------


def _claude_tool_turn() -> list[Message]:
    """Return a Claude tool turn as a thread stores it: text beside a ``toolu_`` call, its result, then the answer."""
    claude = MessageMeta(model=ModelProvenance("claude-sonnet-5-6", "Anthropic"))
    call = {
        "id": "toolu_01Weather",
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
    }
    return [
        Message(role="user", content="What should I pack for Paris?"),
        Message(role="assistant", content="Let me check the forecast first.", tool_calls=[call], meta=claude),
        Message(role="tool", tool_call_id="toolu_01Weather", content="light rain"),
        Message(role="assistant", content="Pack a rain jacket.", meta=claude),
        Message(role="user", content="And for the evening?"),
    ]


# The Claude turn as a Responses request sends it: the text ahead of the call, the call under the request's own id.
_CLAUDE_TOOL_TURN_INPUT = [
    {"role": "user", "content": "What should I pack for Paris?"},
    {"role": "assistant", "content": "Let me check the forecast first."},
    {
        "type": "function_call",
        "call_id": "call_00000000",
        "name": "get_weather",
        "arguments": json.dumps({"city": "Paris"}),
        "status": "completed",
    },
    {"type": "function_call_output", "call_id": "call_00000000", "output": "light rain"},
    {"role": "assistant", "content": "Pack a rain jacket."},
    {"role": "user", "content": "And for the evening?"},
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_config",
    [
        {"provider": "codex", "id": "gpt-6.1-sol", "extra_kwargs": {"codex_home": "<codex_home>"}},
        {"provider": "openai", "id": "gpt-6-astra", "api": "responses", "api_key": "test-key"},
    ],
    ids=["codex", "stored-openai"],
)
async def test_a_claude_tool_turn_keeps_its_text_after_the_thread_switches_to_responses(
    tmp_path: Path,
    model_config: dict[str, Any],
) -> None:
    """The text a Claude turn wrote beside its tool call reaches the Codex or OpenAI request that replays the turn."""
    sent: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return streamed_reply(_response([_ANSWER]).model_dump(mode="json"))

    adapter = openai_family_adapter(model_config, tmp_path, respond)
    assert isinstance(adapter, ResponsesAdapter)

    await _reply(adapter, _claude_tool_turn())

    assert sent[0]["input"] == _CLAUDE_TOOL_TURN_INPUT


def test_a_claude_tool_turn_after_a_continued_response_sends_its_calls(tmp_path: Path) -> None:
    """A request continuing a stored response sends the Claude tool turn after it whole, each call beside its result."""
    adapter = responses_adapter(tmp_path, store=True)
    before = [Message(role="user", content="Hello.")]
    stored = Message(role="assistant", content="Hi.", provider_data=_stored_response("resp_1", before))

    request = _request(adapter, [*before, stored, *_claude_tool_turn()])

    assert request["previous_response_id"] == "resp_1"
    assert request["input"] == _CLAUDE_TOOL_TURN_INPUT


def _stored_reply_route(
    root: Path,
    *first_outputs: list[dict[str, Any]],
) -> tuple[ResponsesAdapter, list[dict[str, Any]]]:
    """Return a stored-response route answering with ``first_outputs`` in turn, then text replies, and its bodies."""
    sent: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        index = len(sent) - 1
        output = first_outputs[index] if index < len(first_outputs) else [{**_ANSWER, "id": f"msg_{len(sent)}"}]
        reply = _response(output).model_dump(mode="json")
        return streamed_reply({**reply, "id": f"resp_{len(sent)}"})

    config = {"provider": "openai", "id": "gpt-6-astra", "api": "responses", "api_key": "test-key"}
    adapter = openai_family_adapter(config, root, respond)
    assert isinstance(adapter, ResponsesAdapter)
    return adapter, sent


async def _reply(adapter: ResponsesAdapter, messages: list[Message]) -> Message:
    """Send one request and return the assistant message the route stores for it."""
    events = [event async for event in adapter.stream(ModelRequest(messages=messages))]
    return next(event.message for event in events if isinstance(event, TurnCompleted))


@pytest.fixture
def portable_video_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the wire and approval assertions on any host; retain the sandboxed decode on Linux."""
    if sys.platform == "linux":
        return
    with BytesIO() as buffer:
        PILImage.new("RGB", (16, 16), "red").save(buffer, format="JPEG")
        jpeg = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()

    async def decode(_source: bytes, read: client_video.VideoRead | None, *, limit: int) -> client_video.VideoResult:
        assert limit > len(jpeg)
        if read is None:
            return {"duration_seconds": 2.0, "width": 64, "height": 32, "source_fps": 4.0, "has_audio": False}
        return {"frames": [{"timestamp_seconds": read.start_seconds, "image_url": jpeg}]}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", decode)


@pytest.mark.usefixtures("portable_video_decode")
@pytest.mark.asyncio
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("encrypted", [False, True])
async def test_native_video_continues_through_an_ordinary_tool_and_keeps_usage(
    tmp_path: Path,
    *,
    store: bool,
    encrypted: bool,
) -> None:
    """Native metadata and an ordinary tool share one accounted loop in both replay modes."""
    sent: list[dict[str, Any]] = []
    called = []
    metadata = {"type": "video_metadata_call", "id": "vmc_1", "call_id": "call_meta", "execution": "client"}

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        match len(sent):
            case 1:
                reference = next(
                    part
                    for item in body["input"]
                    if isinstance(item.get("content"), list)
                    for part in item["content"]
                    if part.get("type") == "input_video_reference"
                )
                metadata["video_id"] = reference["video_id"]
                output = [
                    *([_REASONING] if encrypted and "reasoning.encrypted_content" in body["include"] else []),
                    metadata,
                ]
            case 2:
                output = [_CALL]
            case _:
                output = [_ANSWER]
        reply = _response([]).model_dump(mode="json")
        return streamed_reply({**reply, "output": output, "id": f"resp_{len(sent)}"})

    def lookup() -> str:
        """Find a test value."""
        called.append(True)
        return "synthetic value"

    adapter = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-test-model",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {"store": store, "extra_body": {"include": ["message.output_text.logprobs"]}},
        },
        tmp_path,
        respond,
    )
    spec = AgentSpec(id="code", name="Code", model=adapter, system_messages=(), toolkits=(toolkit(lookup),))
    clip = tmp_path / "original.mp4"
    clip.write_bytes(clip_bytes())
    _, record = await collect(
        run_agent(
            spec,
            [Message(role="user", content="Inspect", videos=[Video(filepath=str(clip))])],
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
        ),
    )

    assert called == [True]
    assert record.content == "Ready"
    assert record.model_calls == 3
    assert all(body["tools"].count({"type": "video_read", "execution": "client"}) == 1 for body in sent)
    assert all(body["include"] == ["message.output_text.logprobs", "reasoning.encrypted_content"] for body in sent)
    result = next(item for item in sent[1]["input"] if item.get("type") == "video_metadata_call_output")
    assert result["call_id"] == metadata["call_id"]
    assert result["output"]["duration_seconds"] > 0
    if store:
        assert [body.get("previous_response_id") for body in sent] == [None, "resp_1", "resp_2"]
        assert sent[1]["input"] == [result]
        assert not any(item.get("type") == "video_metadata_call_output" for item in sent[2]["input"])
    else:
        assert [item.get("type") for item in sent[2]["input"]][-4:] == [
            "video_metadata_call",
            "video_metadata_call_output",
            "function_call",
            "function_call_output",
        ]
        assert sent[2]["input"].count(result) == 1
        if encrypted:
            assert sent[2]["input"][1] == _REASONING
    assert "video_metadata_call" not in json.dumps([message.to_dict() for message in record.messages])


@pytest.mark.asyncio
@pytest.mark.parametrize("eligible", [False, True])
async def test_native_video_admission_reports_individual_omissions_and_keeps_siblings(
    tmp_path: Path,
    *,
    eligible: bool,
) -> None:
    """A URL returned by a tool and an oversized file are not inspected or mistaken for the retained clip."""
    sent: list[dict[str, Any]] = []

    def media() -> ToolValue:
        """Return a video bundle and a screenshot."""
        return ToolValue(
            content="The bundle is ready",
            videos=(
                Video(id="att_too_large", filepath=str(big)),
                Video(url="https://example.invalid/clip.mp4"),
                *((Video(content=b"small clip"),) if eligible else ()),
            ),
            images=(Image(url="https://example.invalid/screenshot.png"),),
        )

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        output = [{**_CALL, "name": "media"}] if len(sent) == 1 else [_ANSWER]
        return streamed_reply({**_response([]).model_dump(mode="json"), "output": output})

    big = tmp_path / "large.mp4"
    with big.open("wb") as file:
        file.truncate(MAX_IMAGE_SOURCE_BYTES + 1)
    adapter = openai_family_adapter(
        {"provider": "openai", "id": "video-admission-model", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    model = pipeline_provider(adapter)
    _, record = await collect(
        run_agent(
            AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(media),)),
            [Message(role="user", content="Inspect the bundle")],
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
        ),
    )

    assert len(sent) == record.model_calls == 2
    body = sent[-1]
    assert len([part for part in body["input"][-1]["content"] if part["type"] == "input_video_reference"]) == eligible
    assert any(tool["type"] == "video_read" for tool in body["tools"]) == eligible
    wire = json.dumps(body)
    assert "[Inline media unavailable for this model]" in wire
    assert "Not sent: video (att_too_large), video." in wire
    assert "https://example.invalid/screenshot.png" in wire
    assert "https://example.invalid/clip.mp4" not in wire


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize(("pressure", "portable"), [(False, False), (False, True), (True, True)])
async def test_pending_native_video_result_survives_an_over_budget_screenshot_batch(  # noqa: C901
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: bool,
    pressure: bool,
    portable: bool,
) -> None:
    """Retain delivered video context through ordinary batches, but retire it at the hard media bound."""
    sent: list[dict[str, Any]] = []

    async def metadata(*_args: object, **_kwargs: object) -> dict[str, float]:
        return {"duration_seconds": 1.0}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", metadata)

    def screenshots(count: int) -> ToolValue:
        """Take one or more screenshots."""
        return ToolValue(
            content="Captured",
            images=tuple(Image(url=f"https://example.invalid/shot-{count}-{index}.png") for index in range(count)),
        )

    def capture(index: int, count: int, *, portable: bool = False) -> dict[str, Any]:
        return {
            **_CALL,
            "id": f"fc_shots{index}",
            "call_id": f"call_shots{index}",
            "name": "call_tool" if portable else "screenshots",
            "arguments": (
                json.dumps({"name": "screenshots", "arguments": {"count": count}}, separators=(",", ":"))
                if portable
                else json.dumps({"count": count})
            ),
        }

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        match len(sent):
            case 1:
                output = [capture(1, 1)]
            case 2:
                [reference] = [
                    part
                    for item in sent[0 if store else 1]["input"]
                    if isinstance(item.get("content"), list)
                    for part in item["content"]
                    if part["type"] == "input_video_reference"
                ]
                output = [
                    _REASONING,
                    {
                        "type": "video_metadata_call",
                        "execution": "client",
                        "id": "vmc_1",
                        "call_id": "call_meta",
                        "video_id": reference["video_id"],
                    },
                    capture(2, 30, portable=portable),
                ]
            case 3:
                assert any(item.get("type") == "video_metadata_call_output" for item in body["input"])
                assert body.get("previous_response_id") == ("resp_2" if store else None)
                if not store:
                    assert "shot-1-0.png" in json.dumps(body)
                    assert capture(2, 30, portable=portable) in body["input"]
                output = [capture(3, 2)]
            case 4:
                assert body.get("previous_response_id") == ("resp_3" if store else None)
                if store:
                    assert [item.get("call_id") for item in body["input"] if item.get("call_id")] == ["call_shots3"]
                else:
                    assert "shot-1-0.png" in json.dumps(body)
                    assert "video_metadata_call_output" in json.dumps(body)
                    assert "video_metadata_call" in {item.get("type") for item in body["input"]}
                output = [capture(4, 31)] if pressure else [_ANSWER]
            case 5:
                assert "previous_response_id" not in body
                assert "shot-1-0.png" not in json.dumps(body)
                assert "video_metadata_call" not in json.dumps(body)
                output = [capture(5, 1)]
            case _:
                assert "video_metadata_call" not in json.dumps(body)
                assert body.get("previous_response_id") not in {"resp_2", "resp_3", "resp_4"}
                output = [_ANSWER]
        return streamed_reply({**_response([]).model_dump(mode="json"), "output": output, "id": f"resp_{len(sent)}"})

    adapter = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-screenshots-model",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {
                "store": store,
                "base_url": "https://api.openai.com:443/v1" if portable else OPENAI_BASE_URL_DEFAULT,
            },
        },
        tmp_path,
        respond,
    )
    assert adapter.capabilities.native_client_video
    if portable:
        assert not adapter.capabilities.native_tool_search
    model = pipeline_provider(adapter)
    _, record = await collect(
        run_agent(
            AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(screenshots),)),
            [Message(role="user", content="Inspect", videos=[Video(content=b"clip")])],
            ctx=context(),
            persist=None,
            request_template=ModelRequest(
                messages=(),
                deferred_tools=DeferredTools(names=frozenset({"screenshots"}), portable=True)
                if portable
                else DeferredTools(),
            ),
            hooks=LoopHooks(
                before_request=(_prune_in_turn_tool_images_hook(model),),
                rewrite_tool_calls=resolve_call_tool_calls if portable else None,
            ),
        ),
    )
    assert record.content == "Ready"
    assert len(sent) == record.model_calls == (6 if pressure else 4)


class _VideoQueue:
    """A synthetic queue with no mid-turn judge."""

    pending = True

    def has_interrupting_messages(self) -> bool:
        return self.pending

    def interrupting_snapshot(self) -> tuple[QueuedMessage, ...]:
        return (QueuedMessage("$pending", None),) if self.pending else ()

    def queued_snapshot(self) -> tuple[QueuedMessage, ...]:
        return ()

    def requester_steer_snapshot(self) -> tuple[QueuedMessage, ...]:
        return ()

    async def wait_for_requester_steer(self) -> None:
        await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize(
    "drift",
    ["clear", "move", "resume", "edit-prompt", "edit-image", "drop-other-ephemeral", "unusable-reasoning"],
)
async def test_mixed_native_video_replays_after_runtime_queue_notice_drifts(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: bool,
    drift: str,
) -> None:
    """The real queue hooks may move or drop a notice without dropping paid results."""
    sent: list[dict[str, Any]] = []
    calls: list[str] = []
    notice = "A newer request is waiting."
    queue = _VideoQueue()
    prompt = Message(
        role="user",
        content="Inspect",
        videos=[Video(content=b"clip")],
        images=[Image(id="same-id", content=b"old", mime_type="image/jpeg")] if drift == "edit-image" else None,
    )
    standing = Message(
        role="user",
        content="<untrusted_tool_results>not a packet</untrusted_tool_results>",
        ephemeral=True,
    )
    read_call = {**_CALL, "id": "fc_note", "call_id": "call_note", "name": "read_note"}

    def read_note() -> str:
        """Read a synthetic note."""
        calls.append("note")
        return "first ordinary result"

    def lookup() -> str:
        """Check a synthetic value."""
        calls.append("lookup")
        queue.pending = drift == "move"
        return "mixed result"

    async def metadata(*_args: object, **_kwargs: object) -> dict[str, float]:
        return {"duration_seconds": 1.0}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", metadata)

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if len(sent) == 2:
            ref = next(
                part["video_id"] for part in sent[0]["input"][0]["content"] if part["type"] == "input_video_reference"
            )
            video = {
                "type": "video_metadata_call",
                "id": "vmc_queue",
                "call_id": "call_video",
                "execution": "client",
                "video_id": ref,
            }
            output = [_STORED_REASONING if drift == "unusable-reasoning" else _REASONING, video, _CALL]
        else:
            output = [read_call] if len(sent) == 1 else [_ANSWER]
        return streamed_reply({**_response([]).model_dump(mode="json"), "output": output, "id": f"resp_{len(sent)}"})

    model = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-queue",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {"store": store},
        },
        tmp_path,
        respond,
    )
    spec = AgentSpec(
        id="code",
        name="Code",
        model=model,
        system_messages=(),
        toolkits=(toolkit(read_note), gated(lookup) if drift == "resume" else toolkit(lookup)),
    )
    template = ModelRequest(messages=())

    async def edit_prefix(messages: list[Message], _results: Sequence[Message]) -> None:
        if calls != ["note", "lookup"]:
            return
        if drift == "edit-prompt":
            prompt.content = "Edited prompt"
        elif drift == "edit-image":
            assert prompt.images
            prompt.images = [replace(prompt.images[0], content=b"new")]
        elif drift == "drop-other-ephemeral":
            messages.remove(standing)

    hooks = LoopHooks(
        after_tool_batch=(queued_notice_after_tool_batch(notice), edit_prefix),
        on_resume_entry=(queued_notice_on_resume_entry(notice),),
    )
    with queued_message_signal_context(queue):
        _, record = await collect(
            run_agent(
                spec,
                [prompt, *([standing] if drift == "drop-other-ephemeral" else [])],
                ctx=context(),
                persist=None,
                request_template=template,
                hooks=hooks,
            ),
        )
    if drift == "resume":
        assert len(sent) == 2
        stored = _stored(tmp_path, record)
        assert notice in json.dumps(stored.to_dict())
        resumed = build_resume_request(paused=stored.messages, summary=None, history=[])
        assert all(message.content != notice for message in resumed)
        approval = ApprovalCall(
            tool_call_id="fc_lookup",
            tool_name="lookup",
            invoking_agent="code",
            expires_at_ns=1,
            decision=ApprovalDecision.APPROVED,
            human_approval_required=True,
            toolkit_name="gated",
            arguments_digest=approval_arguments_digest({}),
        )
        _, record = await collect(
            resume_agent(
                spec,
                stored,
                resumed,
                approved=[approval],
                denied={},
                context=lambda run_id: context(run_id=run_id),
                hooks=hooks,
                persist=None,
                request_template=template,
            ),
        )
    assert calls == ["note", "lookup"]
    assert record.content == "Ready"
    assert len(sent) == 3
    assert notice in json.dumps(sent[1]["input"])
    assert "previous_response_id" not in sent[2]
    items = sent[2]["input"]
    result_ids = [item["call_id"] for item in items if (item.get("type") or "").endswith("_output")]
    if drift not in {"clear", "move", "resume"}:
        assert result_ids == ["call_note", "call_lookup"]
        assert all(item.get("type") not in {"video_metadata_call", "reasoning"} for item in items)
        return
    assert result_ids == ["call_note", "call_video", "call_lookup"]
    assert items.index(_REASONING) < next(
        i for i, item in enumerate(items) if item.get("type") == "video_metadata_call"
    )
    assert json.dumps(items).count(notice) == (1 if drift == "move" else 0)
    if drift == "move":
        assert notice in json.dumps(items[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["calls", "bytes"])
@pytest.mark.parametrize("run_owned", [False, True], ids=["standalone", "run-owned"])
async def test_retired_native_video_replay_does_not_refund_paid_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
    *,
    run_owned: bool,
) -> None:
    """Canonical replay after a changed prefix cannot renew the turn's decoder budget."""
    sent: list[dict[str, Any]] = []
    allowances: list[int] = []
    metadata = {"duration_seconds": 1.0}
    cap = 4 * 1024 * 1024
    initial_calls = 8 if limit == "calls" else 1

    async def read(*_args: object, limit: int) -> dict[str, float]:
        allowances.append(limit)
        return metadata

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", read)

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        ref = body["input"][0]["content"][1]["video_id"]
        base = 0 if len(sent) == 1 else initial_calls + len(sent) - 2
        output = [
            {
                "type": "video_metadata_call",
                "execution": "client",
                "id": f"vmc_{i}",
                "call_id": f"call_budget_{i}",
                "video_id": ref,
            }
            for i in range(base, initial_calls if not base else base + 1)
        ]
        return streamed_reply({**_response([]).model_dump(mode="json"), "output": output})

    model = openai_family_adapter(
        {"provider": "openai", "id": "video-paid-work", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    prompt = Message(role="user", content="Inspect", videos=[Video(content=b"clip")])
    budget = VideoBudget() if run_owned else None
    request = ModelRequest(messages=(prompt,), video_budget=budget)
    [answer] = [event.message async for event in model.stream(request) if isinstance(event, TurnCompleted)]
    trimmed = replace(request, messages=(replace(prompt, content="Trimmed"), answer))
    model.request_tokens(trimmed)
    size = len(json.dumps(metadata, separators=(",", ":")))
    if budget is not None:
        assert budget == VideoBudget(calls=initial_calls, result_bytes=initial_calls * size)
    fallback = model.stream(trimmed)
    if limit == "calls":
        [grace] = [event.message async for event in fallback if isinstance(event, TurnCompleted)]
        again = replace(trimmed, messages=(*trimmed.messages, grace), portable_replay=True)
        wire = model._request_kwargs(again, model._possible_replay(again, encrypted_owner=None))
        [diagnostic] = [item for item in wire["input"] if item.get("type") == "video_metadata_call_output"]
        assert "call limit" in diagnostic["output"]
        with pytest.raises(ProviderError, match="client video call limit") as caught:
            _ = [event async for event in pipeline_provider(model).stream(again)]
        assert caught.value.code == "client_video_protocol_error"
        assert not fails_over(caught.value)
        assert len(allowances) == initial_calls
    else:
        _ = [event async for event in fallback]
        assert allowances == [cap, cap - size]
    assert len(sent) == (3 if limit == "calls" else 2)
    assert "previous_response_id" not in sent[1]
    assert "call_budget_0" not in json.dumps(sent[1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("split", "count", "visible_text"),
    [(True, 10, False), (True, 10, True), (False, 9, False), (False, 10, True)],
)
async def test_mixed_native_video_budget_serves_remaining_reads_in_the_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    split: bool,
    count: int,
    *,
    visible_text: bool,
) -> None:
    """Five metadata calls and five reads keep paid results, siblings, and the ordinary answer."""
    sent: list[dict[str, Any]] = []
    decoded: list[bytes] = []
    tools: list[str] = []

    async def decode(source: bytes, read: client_video.VideoRead | None, *, limit: int) -> client_video.VideoResult:
        decoded.append(source)
        assert limit > 256
        if read is None:
            return {"duration_seconds": 1.0, "width": 64, "height": 32, "source_fps": 4.0, "has_audio": True}
        return {"audio": {"start_seconds": read.start_seconds, "audio_url": "data:audio/wav;base64,UklGRg=="}}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", decode)

    def lookup() -> str:
        """Read a sibling tool result."""
        tools.append("lookup")
        return "ordinary test result"

    last_call_phase = 2 if split else 1

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        phase = len(sent)
        if phase > last_call_phase:
            output = [_ANSWER]
        else:
            refs = [part["video_id"] for part in body["input"][0]["content"] if part["type"] == "input_video_reference"]
            assert len(refs) == 5
            read = phase == last_call_phase
            kinds = (read,) if split else (False, True)
            output = [
                {
                    "type": "video_read_call" if sample else "video_metadata_call",
                    "execution": "client",
                    "id": f"video_{int(sample)}_{index}",
                    "call_id": f"call_{int(sample)}_{index}",
                    "video_id": ref,
                    **(
                        {"status": "completed", "start_seconds": 0.0, "end_seconds": 1.0, "modalities": ["audio"]}
                        if sample
                        else {}
                    ),
                }
                for sample in kinds
                for index, ref in enumerate(refs[: count - 5] if sample else refs)
            ]
            if read:
                output = ([{**_ANSWER, "id": "msg_first"}] if visible_text else []) + output + [_CALL]
        return streamed_reply({**_response([]).model_dump(mode="json"), "output": output, "id": f"resp_{phase}"})

    adapter = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-mixed-limit",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {"store": False},
        },
        tmp_path,
        respond,
    )
    spec = AgentSpec(
        id="code",
        name="Code",
        model=pipeline_provider(adapter),
        system_messages=(),
        toolkits=(toolkit(lookup),),
    )
    clips = [f"clip-{i}".encode() for i in range(5)]
    screenshot = "data:image/png;base64,AA=="
    # A sibling image must not disappear through a mistaken media-rejection retry.
    prompt = Message(
        role="user",
        content="Inspect",
        videos=[Video(content=clip) for clip in clips],
        images=[Image(content=b"\x00", mime_type="image/png")],
    )
    _, record = await collect(
        run_agent(spec, [prompt], ctx=context(), persist=None, request_template=ModelRequest(messages=())),
    )

    assert record.content == ("Ready\n\nReady" if visible_text else "Ready")
    assert tools == ["lookup"]
    assert decoded == clips + clips[:3]
    assert len(sent) == last_call_phase + 1
    items = sent[-1]["input"]
    assert any(part.get("image_url") == screenshot for part in items[0]["content"])
    assert "not inspected" not in json.dumps(items)
    assert len([item for item in items if item.get("type") == "video_metadata_call_output"]) == 5
    reads = [item for item in items if item.get("type") == "video_read_call_output"]
    assert [item["call_id"] for item in reads] == [f"call_1_{i}" for i in range(count - 5)]
    assert all(isinstance(item["output"], dict) for item in reads[:3])
    assert all("call limit" in item["output"] for item in reads[3:])
    assert [item["output"] for item in items if item.get("type") == "function_call_output"] == ["ordinary test result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("limited", [False, True])
async def test_malformed_ordinary_arguments_do_not_retain_a_paid_native_exchange(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    limited: bool,
) -> None:
    """Sanitized calls cannot replay the original arguments or keep the now-unusable samples pending."""
    charged = []
    sent: list[dict[str, Any]] = []
    malformed = '{"broken":'

    async def metadata(_source: bytes, *_args: object, **_kwargs: object) -> dict[str, float]:
        charged.append(True)
        return {"duration_seconds": 1.0}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", metadata)

    def lookup() -> str:
        """A malformed call cannot invoke this tool."""
        pytest.fail("Malformed arguments must not execute")

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        if len(sent) > 1:
            return streamed_reply({**_response([]).model_dump(mode="json"), "output": [_ANSWER]})
        ref = body["input"][0]["content"][1]["video_id"]
        native = {
            "type": "video_metadata_call",
            "id": "vmc_bad",
            "call_id": "call_bad",
            "execution": "client",
            "video_id": ref,
        }
        reply = _response([], status="incomplete" if limited else "completed").model_dump(mode="json")
        if limited:
            reply["incomplete_details"] = {"reason": "max_output_tokens"}
        return streamed_reply({**reply, "output": [native, {**_CALL, "arguments": malformed}]})

    async def before_request(state: LoopState) -> SendRequest:
        if sent:
            assert all(message.provider_exchange is None for message in state.messages)
        return SendRequest()

    model = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-malformed-args",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {"store": False},
        },
        tmp_path,
        respond,
    )
    _, record = await collect(
        run_agent(
            AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(lookup),)),
            [Message(role="user", content="Inspect", videos=[Video(content=b"clip")])],
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
            hooks=LoopHooks(before_request=(before_request,)),
        ),
    )
    assert len(sent) == 2
    assert "vmc_bad" not in json.dumps(sent[-1]["input"])
    assert not any(item.get("arguments") == malformed for item in sent[-1]["input"])
    assert record.video_budget.calls == len(charged) == int(not limited)


@pytest.mark.asyncio
async def test_warm_summary_native_video_tools_do_not_read_or_charge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prefix and native tool declaration stay on the wire, but a summary never runs the tool."""
    reads: list[bytes] = []
    sent: list[bytes] = []

    async def decode(source: bytes, *_args: object, **_kwargs: object) -> dict[str, float]:
        reads.append(source)
        return {"duration_seconds": 1.0}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", decode)

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        body = json.loads(request.content)
        assert {"type": "video_read", "execution": "client"} in body["tools"]
        ref = body["input"][0]["content"][1]["video_id"]
        call = {
            "type": "video_metadata_call",
            "id": "vmc_summary",
            "call_id": "call_summary",
            "execution": "client",
            "video_id": ref,
        }
        output = [_ANSWER] if len(sent) == 1 else [call]
        return streamed_reply({**_response([]).model_dump(mode="json"), "output": output})

    model = openai_family_adapter(
        {"provider": "openai", "id": "video-summary", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    base = ModelRequest(messages=[Message(role="user", content="Inspect", videos=[Video(content=b"clip")])])
    assert any(isinstance(event, TurnCompleted) for event in [event async for event in model.stream(base)])
    fork = compaction_fork_request(base, warm_only=False)
    with pytest.raises(CompactionForkToolCallError):
        await request_compaction_summary(
            model=model,
            request=fork,
            timeout_seconds=3,
            on_usage=None,
            reject_tool_calls=True,
        )
    assert reads == []
    assert len(sent) == 2
    assert sent[0] == sent[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [False, True])
async def test_native_video_anchor_delta_prices_post_anchor_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: bool,
) -> None:
    """A source before the anchor can still contribute samples and reasoning after it."""

    async def sample(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {
            "frames": [{"image_url": "data:image/jpeg;base64,AA==", "timestamp_seconds": 0.0, "detail": "low"}],
            "audio": {"audio_url": "data:audio/wav;base64," + "A" * 32_000},
        }

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", sample)

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        ref = body["input"][0]["content"][1]["video_id"]
        video = {
            "type": "video_read_call",
            "id": "vrc_delta",
            "call_id": "call_video",
            "status": "completed",
            "video_id": ref,
            "start_seconds": 0.0,
            "end_seconds": 0.5,
            "modalities": ["frames", "audio"],
        }
        reply = _response([]).model_dump(mode="json")
        reply["usage"]["output_tokens_details"]["reasoning_tokens"] = 1300
        return streamed_reply({**reply, "output": [_REASONING, video]})

    model = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-delta",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {"store": store},
        },
        tmp_path,
        respond,
    )
    prompt = Message(role="user", content="Inspect", videos=[Video(content=b"clip")])
    prefix = ModelRequest(messages=(prompt,))
    [answer] = [event.message async for event in model.stream(prefix) if isinstance(event, TurnCompleted)]
    request = replace(prefix, messages=(prompt, answer))
    # The whole render's extra cost, apart from its prompt and tool declarations, belongs to the delta.
    delta = model.request_tokens(request, start=1)
    extra = model.request_tokens(request) - model.request_tokens(prefix)
    assert delta >= 1300 + 10 + 256
    assert abs(delta - extra) < 30
    assert delta < 2400  # Not the sample's base64 transport, or the source allowance again.


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("scenario", ["active", "new_video", "evicted", "invalid"])
async def test_native_video_warm_fork_and_sizing_follow_the_sent_prefix(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: bool,
    scenario: str,
) -> None:
    """Use real loop stamps, media projection, replay, sizing and summary gating, not authored cache stamps."""
    sent: list[dict[str, Any]] = []
    accepted: list[ModelRequest] = []
    clip = Message(role="user", content="Inspect", videos=[Video(content=b"clip")], audio=[Audio(content=b"audio")])

    async def metadata(*_args: object, **_kwargs: object) -> dict[str, float]:
        return {"duration_seconds": 1.0}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", metadata)

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        ordinal = len(sent)
        output = [_CALL] if ordinal == 1 else [_ANSWER]
        if ordinal in {2, 3}:
            ref = next(
                part["video_id"]
                for item in sent[1]["input"]
                for part in item.get("content", ())
                if isinstance(part, dict) and part.get("type") == "input_video_reference"
            )
            output = [
                {
                    "type": "video_metadata_call",
                    "id": f"vmc_{ordinal}",
                    "call_id": f"call_video_{ordinal}",
                    "execution": "client",
                    "video_id": ref,
                },
            ]
        if ordinal == 2 or (not store and ordinal in {3, 4, 5}):
            assert "data:audio/wav;base64,YXVkaW8=" in json.dumps(body["input"])
        return streamed_reply({**_response([]).model_dump(mode="json"), "output": output, "id": f"resp_{ordinal}"})

    async def lookup() -> str:
        return "Original result"

    async def offer_clip(messages: list[Message], _results: Sequence[Message]) -> None:
        messages.append(clip)

    async def capture(state: LoopState, request: ModelRequest, _answer: Message) -> None:
        accepted.append(replace(request, messages=tuple(state.messages)))

    model = pipeline_provider(
        openai_family_adapter(
            {
                "provider": "openai",
                "id": "gpt-5.4",
                "api": "responses",
                "api_key": "test-key",
                "extra_kwargs": {"store": store},
            },
            tmp_path,
            respond,
        ),
    )
    await collect(
        run_agent(
            AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(lookup),)),
            [Message(role="user", content="Lookup and inspect")],
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
            hooks=LoopHooks(after_tool_batch=(offer_clip,), after_turn=(capture,)),
        ),
    )
    before_video, first_video_answer, second_video_answer, _ = accepted
    sizer = RequestSizer(model, "openai")
    if scenario == "active":
        # The sibling audio sent on this request wasn't replaced when the first exchange was appended.
        request = first_video_answer
    elif scenario == "new_video":
        assert sizer.size(before_video).cache.is_warm
        request = replace(before_video, messages=(*before_video.messages, clip))
    else:
        request = second_video_answer
        messages = list(request.messages)
        owner = next(i for i, message in enumerate(messages) if message.provider_exchange is not None)
        messages[owner] = replace(messages[owner], provider_exchange=None)
        if scenario == "evicted":
            prior = message_digest(messages[-1])
            messages[-1] = replace(messages[-1], provider_exchange=None)
            assert message_digest(messages[-1]) != prior
        request = replace(request, messages=messages)

    fork, reason = prepare_fork_request(
        SummaryFork(sizer, request, 200_000, 4096, True),
        summary_prompt="Summarize",
        summary_model_identity=model.identity,
    )
    sized = sizer.size_from_anchor(request)
    if scenario == "active":
        assert reason is None
        assert fork is not None
        assert sized is not None
        assert sized.anchor_index == len(request.messages) - 1
        assert (
            await request_compaction_summary(
                model=model,
                request=fork,
                timeout_seconds=3,
                on_usage=None,
                reject_tool_calls=True,
            )
            == "Ready"
        )
        assert (sent[-1].get("previous_response_id") == "resp_2") is store
        assert sum(item.get("type") == "video_metadata_call_output" for item in sent[-1]["input"]) == 1
    else:
        assert fork is None
        assert reason is not None
        assert sized is None or sized.anchor_index != len(request.messages) - (2 if scenario == "new_video" else 1)
        if scenario == "invalid":
            assert request_prefixes(model, request) == [None] * (len(request.messages) + 1)


@pytest.mark.asyncio
async def test_native_only_continuation_retires_the_one_shot_packet_and_obeys_the_model_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay a paid result without repeating the packet or starting a third inference."""
    sent: list[dict[str, Any]] = []
    reads: list[bytes] = []
    video_id = ""

    async def metadata(source: bytes, *_args: object, **_kwargs: object) -> dict[str, float]:
        reads.append(source)
        return {"duration_seconds": 1.0}

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", metadata)

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal video_id
        sent.append(body := json.loads(request.content))
        if len(sent) == 1:
            video_id = body["input"][0]["content"][1]["video_id"]
        index = len(sent)
        call = {
            "type": "video_metadata_call",
            "execution": "client",
            "id": f"vmc_{index}",
            "call_id": f"call_meta_{index}",
            "video_id": video_id,
        }
        reply = _response([]).model_dump(mode="json")
        return streamed_reply({**reply, "output": [call], "id": f"resp_{index}"})

    model = openai_family_adapter(
        {"provider": "openai", "id": "video-budget-model", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    offer, optional_input, consume = unread_tool_result_hooks()
    earlier = Message(
        role="assistant",
        tool_calls=[{"id": "call_note", "function": {"name": "read_note", "arguments": "{}"}}],
        meta=MessageMeta(model=ModelProvenance(model.identity.id, model.identity.provider)),
    )
    folded = [earlier, Message(role="tool", tool_name="read_note", tool_call_id="call_note", content="First sample")]
    packet = sized_unread_results(model, ModelRequest(messages=()), folded, folded, 10_000)
    assert packet is not None
    offer(packet)
    budget = ModelCallBudget(limit=2)
    _, record = await collect(
        run_agent(
            AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=()),
            [Message(role="user", content="Inspect", videos=[Video(content=b"synthetic video")])],
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
            hooks=LoopHooks(model_call_budget=budget, optional_input=optional_input, after_turn=(consume,)),
        ),
    )

    assert budget.started == record.model_calls == len(sent) == 2
    assert record.loop_stop_reason == "max_model_calls"
    assert reads == [b"synthetic video", b"synthetic video"]
    assert "First sample" in json.dumps(sent[0]["input"])
    assert "First sample" not in json.dumps(sent[1]["input"])
    assert "previous_response_id" not in sent[1]
    assert [item["call_id"] for item in sent[1]["input"] if item.get("type") == "video_metadata_call_output"] == [
        "call_meta_1",
    ]
    assert "First sample" not in json.dumps([message.to_dict() for message in record.messages])


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["unknown", "duplicate", "file_id", "server", "incomplete", "excess"])
async def test_native_video_calls_fail_closed_without_reading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: str,
) -> None:
    """A late or untrusted native call cannot read anything, even when it follows a valid one."""
    sent: list[bytes] = []

    async def unexpected_read(*_args: object, **_kwargs: object) -> None:
        pytest.fail("This response must not read the source")

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", unexpected_read)

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        body = json.loads(request.content)
        ref = body["input"][0]["content"][1]["video_id"]
        call = {
            "type": "video_metadata_call",
            "execution": "client",
            "id": "vmc_one",
            "call_id": "call_video",
            "video_id": ref,
        }
        cases = {
            "unknown": [{**call, "video_id": str(tmp_path / "not-offered.mp4")}],
            "duplicate": [call, {**call, "id": "vmc_two"}],
            "file_id": [call, {**call, "file_id": "file_bad", "id": "vmc_two", "call_id": "call_two"}],
            "server": [{**call, "execution": "server"}],
            "incomplete": [call],
            "excess": [{**call, "id": f"vmc_{i}", "call_id": f"call_{i}"} for i in range(17)],
        }
        reply = _response([], status="incomplete" if invalid == "incomplete" else "completed").model_dump(mode="json")
        return streamed_reply({**reply, "output": cases[invalid]})

    model = openai_family_adapter(
        {"provider": "openai", "id": "untrusted-video-model", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    assert isinstance(model, ResponsesAdapter)
    budget = VideoBudget()
    request = ModelRequest(
        messages=[Message(role="user", content="Inspect", videos=[Video(content=b"original")])],
        video_budget=budget,
    )
    if invalid in {"unknown", "incomplete"}:
        events = [event async for event in model.stream(request)]
        assert any(isinstance(event, UsageReported) for event in events)
        turn = next(event for event in events if isinstance(event, TurnCompleted))
        assert turn.provider_continue == (invalid == "unknown")
        assert "video_metadata_call" not in json.dumps(turn.message.to_dict())
        if invalid == "unknown":
            replay_request = replace(request, messages=[*request.messages, turn.message], portable_replay=True)
            replay = model._possible_replay(replay_request, encrypted_owner=None)
            assert "not available" in json.dumps(model._request_kwargs(replay_request, replay))
    else:
        with pytest.raises(ProviderError, match=r"invalid client video call|client video call limit") as caught:
            _ = [event async for event in pipeline_provider(model).stream(request)]
        assert caught.value.code == "client_video_protocol_error"
        assert not fails_over(caught.value)
    assert len(sent) == 1
    assert budget == VideoBudget(calls=int(invalid == "unknown"))


@pytest.mark.asyncio
async def test_cancelling_during_native_read_settles_usage_without_continuing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel after one result, without refunding work or dispatching another inference."""
    reading = asyncio.Event()
    cancelled = asyncio.Event()
    persisted: list[RunRecord] = []
    sends: list[bool] = []
    limits: list[int] = []
    metadata = {"duration_seconds": 1.0}

    async def read(*_args: object, limit: int) -> dict[str, float]:
        limits.append(limit)
        if len(limits) == 1:
            return metadata
        reading.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async def persist(record: RunRecord) -> None:
        persisted.append(record)

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", read)

    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(True)
        body = json.loads(request.content)
        call = {
            "type": "video_metadata_call",
            "execution": "client",
            "id": "vmc_test",
            "call_id": "call_cancel",
            "video_id": body["input"][0]["content"][1]["video_id"],
        }
        reply = _response([]).model_dump(mode="json")
        return streamed_reply({**reply, "output": [call, {**call, "id": "vmc_cancel", "call_id": "call_second"}]})

    model = openai_family_adapter(
        {"provider": "openai", "id": "video-cancel-model", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    task = asyncio.create_task(
        collect(
            run_agent(
                AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=()),
                [Message(role="user", content="Inspect", videos=[Video(content=b"synthetic video")])],
                ctx=context(),
                persist=persist,
                request_template=ModelRequest(messages=()),
            ),
        ),
    )
    try:
        await asyncio.wait_for(reading.wait(), timeout=3)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancelled.is_set()
    assert sends == [True]
    [record] = persisted
    assert record.model_calls == 1
    assert record.metrics is not None
    assert record.metrics.tokens.total_tokens == 6010
    assert record.video_budget == VideoBudget(calls=2, result_bytes=len(json.dumps(metadata, separators=(",", ":"))))
    assert all(not message.tool_calls for message in record.messages)
    assert "video_metadata_call" not in json.dumps([message.to_dict() for message in record.messages])


@pytest.mark.asyncio
async def test_provider_error_cannot_echo_sample_bytes_into_failed_run_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider's structured error class survives, but media and the SDK exception do not."""
    sample_url = "data:image/jpeg;base64,c3ludGhldGljLXNhbXBsZQ=="
    persisted: list[RunRecord] = []

    async def sample(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"frames": [{"timestamp_seconds": 0.0, "image_url": sample_url}]}

    async def persist(record: RunRecord) -> None:
        persisted.append(record)

    monkeypatch.setattr("mindroom.providers.openai.video_protocol.read_video", sample)

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("previous_response_id"):
            assert sample_url in request.content.decode()
            return httpx.Response(
                400,
                json={"error": {"message": f"Unexpected value: {sample_url}", "code": "invalid_value"}},
            )
        video_id = body["input"][0]["content"][1]["video_id"]
        call = {
            "type": "video_read_call",
            "id": "vrc_test",
            "call_id": "call_sample",
            "status": "completed",
            "video_id": video_id,
            "start_seconds": 0,
            "end_seconds": 1,
            "modalities": ["frames"],
            "frames": {"fps": 1},
        }
        reply = _response([]).model_dump(mode="json")
        return streamed_reply({**reply, "output": [call]})

    model = openai_family_adapter(
        {"provider": "openai", "id": "video-echo-model", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    with pytest.raises(ProviderError) as caught:
        await collect(
            run_agent(
                AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=()),
                [Message(role="user", content="Inspect", videos=[Video(content=b"synthetic video")])],
                ctx=context(),
                persist=persist,
                request_template=ModelRequest(messages=()),
            ),
        )

    assert caught.value.status_code == 400
    assert sample_url not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    [record] = persisted
    assert record.error
    assert sample_url not in record.error


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["source", "history", "image-bytes", "process"])
async def test_inaccessible_client_video_replay_drops_calls_and_reasoning_together(tmp_path: Path, loss: str) -> None:
    """Do not reuse a stored response or separate a signed item from a missing client exchange."""
    sent: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        if len(sent) == 1:
            ref = next(
                part["video_id"] for part in body["input"][-1]["content"] if part["type"] == "input_video_reference"
            )
            output = [
                _REASONING,
                {
                    "type": "video_metadata_call",
                    "execution": "client",
                    "id": "vmc_one",
                    "call_id": "call_meta",
                    "video_id": ref,
                },
            ]
        else:
            output = [_ANSWER]
        reply = _response([]).model_dump(mode="json")
        return streamed_reply({**reply, "output": output, "id": f"resp_{len(sent)}"})

    adapter = openai_family_adapter(
        {"provider": "openai", "id": "video-loss-model", "api": "responses", "api_key": "test-key"},
        tmp_path,
        respond,
    )
    assert isinstance(adapter, ResponsesAdapter)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"synthetic corrupt video")  # The diagnostic is still a completed native result.
    image = Image(content=b"original screenshot", mime_type="image/png")
    user = Message(role="user", content="Inspect", images=[image], videos=[Video(filepath=str(clip))])
    assistant = await _reply(adapter, [user])
    match loss:
        case "source":
            clip.unlink()
        case "history":
            user = replace(user, content="Rewritten prefix")
        case "image-bytes":
            user = replace(user, images=[replace(image, content=b"different screenshot under the same id")])
        case "process":
            assistant = Message.from_dict(assistant.to_dict())
    await _reply(adapter, [user, assistant, Message(role="user", content="What could you see?")])
    assert "previous_response_id" not in sent[1]
    assert "video_metadata_call" not in json.dumps(sent[1])
    assert "opaque-reasoning" not in json.dumps(sent[1])
    assert ("input_video_reference" in json.dumps(sent[1])) == (loss != "source")


@pytest.mark.parametrize(
    "setting",
    ["input", "tools", "tool_choice", "previous_response_id", "tool_free", "url", "invalid_include"],
)
def test_native_video_request_respects_ownership_and_never_admits_a_url(tmp_path: Path, setting: str) -> None:
    """Overridden tool or replay policy and external sources never confer client-video authority."""
    authored = {
        "input": {"input": "authored input"},
        "tools": {"tools": []},
        "tool_choice": {"tool_choice": "required"},
        "previous_response_id": {"previous_response_id": "resp_external"},
        "invalid_include": {"include": "message.output_text.logprobs"},
    }
    adapter = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-override-model",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {"extra_body": authored.get(setting, {})},
        },
        tmp_path,
        lambda _request: pytest.fail("Rendering must not dispatch"),
    )
    assert isinstance(adapter, ResponsesAdapter)
    video = Video(url="https://example.invalid/clip.mp4") if setting == "url" else Video(content=b"clip")
    body = _request(
        adapter,
        [Message(role="user", content="Inspect", videos=[video])],
        **({"tool_choice": "none"} if setting == "tool_free" else {}),
    )
    assert "input_video_reference" not in json.dumps(body)
    assert "video_read" not in json.dumps(body)
    if setting == "invalid_include":
        assert "video" in adapter.capabilities.omitted_media


@pytest.mark.parametrize("conflict", ["bytes", "message"])
def test_native_video_references_fail_closed_on_conflicting_identities(tmp_path: Path, conflict: str) -> None:
    """Repeated opens are allowed only for identical sources in one unambiguous message."""
    adapter = openai_family_adapter(
        {"provider": "openai", "id": "video-conflict-model", "api": "responses", "api_key": "test-key"},
        tmp_path,
        lambda _request: pytest.fail("Rendering must not dispatch"),
    )
    assert isinstance(adapter, ResponsesAdapter)
    first = Video(id="att_same", content=b"first")
    sibling = Video(id="att_other", content=b"sibling")
    message = Message(role="user", content="Inspect", videos=[first, sibling])
    messages = (
        [replace(message, videos=[first, sibling, replace(first, content=b"conflict")])]
        if conflict == "bytes"
        else [message, replace(message, content="Other message with a duplicate id", videos=[first])]
    )
    rendered = json.dumps(_request(adapter, messages))
    assert rendered.count("input_video_reference") == 1
    assert "Not sent: video (att_same)" in rendered
    assert "Not sent: video (att_other)" not in rendered


def _dated_prompt(day: str) -> list[Message]:
    return [
        Message(role="system", content="You are Parity."),
        Message(role="system", content=f"Today is {day}."),
    ]


@pytest.mark.asyncio
async def test_a_reply_with_an_unchanged_prompt_continues_the_stored_chain(tmp_path: Path) -> None:
    """A stored chain holds the prompt it started with, so the same prompt sends only what follows the stored reply."""
    adapter, sent = _stored_reply_route(tmp_path)
    question = Message(role="user", content="Plan my day.")
    reply = await _reply(adapter, [*_dated_prompt("Monday"), question])

    await _reply(adapter, [*_dated_prompt("Monday"), question, reply, Message(role="user", content="And tomorrow?")])

    assert (sent[1]["previous_response_id"], sent[1]["input"]) == (
        "resp_1",
        [{"role": "user", "content": "And tomorrow?"}],
    )


def _next_day(history: list[Message]) -> list[Message]:
    return [*_dated_prompt("Tuesday"), *history[2:]]


@pytest.mark.asyncio
async def test_a_reply_after_the_system_prompt_changes_sends_the_new_prompt(tmp_path: Path) -> None:
    """A stored chain holds the prompt it started with, so a changed prompt replays the history instead of chaining."""
    adapter, sent = _stored_reply_route(tmp_path)
    question = Message(role="user", content="Plan my day.")
    reply = await _reply(adapter, [*_dated_prompt("Monday"), question])
    follow_up = Message(role="user", content="And tomorrow?")

    await _reply(adapter, _next_day([*_dated_prompt("Monday"), question, reply, follow_up]))

    assert "previous_response_id" not in sent[1]
    assert [item["role"] for item in sent[1]["input"]] == ["developer", "developer", "user", "assistant", "user"]
    assert "Today is Tuesday." in sent[1]["input"][1]["content"]


@pytest.mark.asyncio
async def test_an_approval_resume_on_a_stored_chain_continues_it_with_the_result_and_the_receipt(
    tmp_path: Path,
) -> None:
    """The receipt follows the decided call's result and leaves the prompt as the chain stored it, so the chain goes on.

    The resumed request sends only what follows the stored reply: the result, then the receipt.
    """
    adapter, sent = _stored_reply_route(tmp_path, [_STORED_REASONING, _CALL])
    prompt = _dated_prompt("Monday")
    question = Message(role="user", content="Look it up.")
    call = await _reply(adapter, [*prompt, question])
    result = Message(role="tool", tool_call_id="fc_lookup", content="Found it")
    receipt = Message(role="user", content="trusted approval receipt", is_turn_context=True)

    await _reply(adapter, [*prompt, question, call, result, receipt])

    assert (sent[1]["store"], sent[1]["previous_response_id"]) == (True, "resp_1")
    assert sent[1]["input"] == [
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Found it"},
        {"role": "user", "content": "trusted approval receipt"},
    ]


def _lookup(order: str) -> dict[str, Any]:
    return {
        "id": f"fc_{order}",
        "call_id": f"call_{order}",
        "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"order": order})},
    }


def _decided(call_id: str, decision: ApprovalDecision) -> ApprovalCall:
    return ApprovalCall(
        tool_call_id=call_id,
        tool_name="lookup",
        invoking_agent="code",
        expires_at_ns=1,
        decision=decision,
        human_approval_required=True,
    )


@pytest.mark.asyncio
async def test_an_approval_resume_on_a_stored_chain_names_each_receipt_call_as_its_request_sends_it(
    tmp_path: Path,
) -> None:
    """The receipt names each call by the ``call_id`` the replayed call and its result keep, not its item id.

    Two calls of one tool are told apart only by their ids, and the replay drops each call's ``fc_`` item id. The
    stored reply's prompt has changed since, so the request replays the calls instead of continuing the chain.
    """
    adapter, sent = _stored_reply_route(tmp_path)
    prompt = Message(role="system", content="You are Code.")
    calls = Message(
        role="assistant",
        tool_calls=[_lookup("first"), _lookup("second")],
        provider_data=_stored_response("resp_1", [Message(role="system", content="You were Code.")]),
    )
    history = [
        Message(role="user", content="Look up both orders."),
        calls,
        Message(role="tool", tool_call_id="fc_first", content="Found the first"),
        Message(role="tool", tool_call_id="fc_second", content="Declined"),
    ]
    decided = (_decided("fc_first", ApprovalDecision.APPROVED), _decided("fc_second", ApprovalDecision.DENIED))
    spec = AgentSpec(id="code", name="Code", model=adapter, system_messages=(prompt,), toolkits=())

    with approval_receipt_context(decided, run_id="run-1"):
        await collect(
            run_agent(
                spec,
                history,
                ctx=context(run_id="run-1"),
                persist=None,
                request_template=ModelRequest(messages=()),
                hooks=LoopHooks(before_request=(approval_receipt_hook,)),
            ),
        )

    [request] = sent
    assert "previous_response_id" not in request
    assert request["input"][-1]["role"] == "user"
    receipt_ids = re.findall(r"tool call id `([^`]+)`", request["input"][-1]["content"])
    assert receipt_ids == ["call_first", "call_second"]
    for item_type in ("function_call", "function_call_output"):
        assert [item["call_id"] for item in request["input"] if item.get("type") == item_type] == receipt_ids
    assert "fc_" not in json.dumps(request["input"])


def _stored(tmp_path: Path, run: RunRecord) -> RunRecord:
    """Save ``run`` to a conversation store and return it as the store loads it."""
    store = create_agent_state_storage("code", tmp_path / "state")
    store.save_run(ConversationSession(session_id="session-1", kind="agent", owner_id="code"), run, record_usage=False)
    stored = store.get_run(run.run_id)
    assert isinstance(stored, RunRecord)
    return stored


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("approve", [False, True])
@pytest.mark.parametrize(
    "variant",
    ["native-search", "portable", "portable-reasoning", "edited-arguments", "edited-namespace"],
)
@pytest.mark.usefixtures("portable_video_decode")
async def test_native_view_file_read_survives_a_mixed_approval_round_trip(  # noqa: C901, PLR0915
    tmp_path: Path,
    *,
    store: bool,
    approve: bool,
    variant: str,
) -> None:
    """Keep the original, send only the chosen sample, and settle the ordinary call through approval."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(original := clip_bytes())
    sent: list[dict[str, Any]] = []
    reads: list[dict[str, Any]] = []
    portable = variant != "native-search"
    reasoning = variant != "portable"
    intact = not variant.startswith("edited-")
    lookup_call = (
        {**_CALL, "name": "call_tool", "arguments": '{"name":"lookup","arguments":{"key":"a"}}'} if portable else _CALL
    )

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(body := json.loads(request.content))
        match len(sent):
            case 1:
                output = [
                    {
                        **_CALL,
                        "id": "fc_view",
                        "call_id": "call_view",
                        "name": "view_file",
                        "arguments": json.dumps({"path": clip.name}),
                    },
                ]
            case 2:
                [reference] = [
                    part
                    for message in body["input"]
                    if message.get("role") == "user"
                    for part in (message["content"] if isinstance(message["content"], list) else [])
                    if part.get("type") == "input_video_reference"
                ]
                reads.append(
                    {
                        "type": "video_read_call",
                        "id": "vrc_1",
                        "call_id": "call_read",
                        "status": "completed",
                        "video_id": reference["video_id"],
                        "start_seconds": 0.0,
                        "end_seconds": 0.5,
                        "modalities": ["frames"],
                        "frames": {"fps": 2, "size": {"width": 32, "height": 32}},
                        "compression": 0.05,
                    },
                )
                output = [
                    *([_REASONING] if reasoning else []),
                    lookup_call,
                    reads[0],
                    {**_CALL, "id": "fc_read_note", "call_id": "call_read_note", "name": "read_note"},
                ]
            case _:
                output = [_ANSWER]
        reply = _response([]).model_dump(mode="json")
        return streamed_reply({**reply, "output": output, "id": f"resp_{len(sent)}"})

    called = []
    unguarded = []

    def read_note() -> str:
        """Read an ordinary test note."""
        unguarded.append(True)
        return "synthetic note"

    def lookup(key: str = "a") -> str:
        """Find a test value."""
        called.append(key)
        return "synthetic value"

    adapter = openai_family_adapter(
        {
            "provider": "openai",
            "id": "video-approval-model",
            "api": "responses",
            "api_key": "test-key",
            "extra_kwargs": {"store": store, **({"base_url": "https://api.openai.com:443/v1"} if portable else {})},
        },
        tmp_path,
        respond,
    )
    log_dir = tmp_path / "logs"
    model = pipeline_provider(adapter, log_dir=log_dir)
    viewer = AttachmentTools(tool_output_workspace_root=tmp_path)
    spec = AgentSpec(
        id="code",
        name="Code",
        model=model,
        system_messages=(),
        toolkits=(toolkit(viewer.view_file, read_note), gated(lookup)),
    )
    template = ModelRequest(
        messages=(),
        deferred_tools=DeferredTools(names=frozenset({"lookup"}), portable=True) if portable else DeferredTools(),
    )
    hooks = LoopHooks(rewrite_tool_calls=resolve_call_tool_calls if portable else None)
    _, paused = await collect(
        run_agent(
            spec,
            [Message(role="user", content="Open the video and check the test value.")],
            ctx=context(),
            persist=None,
            request_template=template,
            hooks=hooks,
        ),
    )
    assert len(sent) == 2
    assert called == []
    assert unguarded == [True]
    assert clip.read_bytes() == original
    stored = _stored(tmp_path, paused)
    assert all(message.provider_exchange is None for message in stored.messages)
    assert "video_read_call" not in json.dumps([message.to_dict() for message in stored.messages])
    if not intact:
        batch = next(
            message
            for message in stored.messages
            if any(call.get("id") == "fc_lookup" for call in message.tool_calls or ())
        )
        assert batch.tool_calls is not None
        if variant == "edited-arguments":
            batch.tool_calls[0]["function"]["arguments"] = '{"key":"b"}'
        else:
            # Portable projection strips this. The binding still has to reject it before projecting.
            batch.tool_calls[0]["namespace"] = "untrusted_change"
    approval = ApprovalCall(
        tool_call_id="fc_lookup",
        tool_name="lookup",
        invoking_agent="code",
        expires_at_ns=1,
        decision=ApprovalDecision.APPROVED if approve else ApprovalDecision.DENIED,
        human_approval_required=True,
        toolkit_name="gated",
        arguments_digest=approval_arguments_digest({"key": "a"} if portable else {}),
    )
    _, finished = await collect(
        resume_agent(
            spec,
            stored,
            build_resume_request(paused=stored.messages, summary=None, history=[]),
            approved=[approval] if approve else [],
            denied={} if approve else {"fc_lookup": "Denied for test"},
            context=lambda run_id: context(run_id=run_id),
            hooks=hooks,
            persist=None,
            request_template=template,
        ),
    )

    # Approval dispatch uses its own frozen arguments, never the replayed assistant message.
    assert called == (["a"] if approve else [])
    assert unguarded == [True]
    assert finished.content == "Ready"
    assert finished.model_calls == 3
    items = sent[2]["input"]
    if not intact:
        assert sent[2].get("previous_response_id") != "resp_2"
        assert "video_read_call" not in json.dumps(items)
        assert _REASONING not in items
        if variant == "edited-arguments":
            assert any(item.get("type") == "function_call" and '"b"' in item["arguments"] for item in items)
        return
    assert sent[2].get("previous_response_id") == ("resp_2" if store else None)
    [sample] = [item for item in items if item.get("type") == "video_read_call_output"]
    assert sample["call_id"] == "call_read"
    assert sample["status"] == "completed"
    assert sample["output"]["frames"][0]["timestamp_seconds"] == 0.0
    data_url = sample["output"]["frames"][0]["image_url"]
    assert data_url.startswith("data:image/jpeg;base64,")
    if not store:
        assert {**reads[0], "execution": "client"} in items
        assert (_REASONING in items) == reasoning
        assert lookup_call in items
    assert [
        item["call_id"] for item in items if item.get("type") in {"video_read_call_output", "function_call_output"}
    ][-3:] == ["call_lookup", "call_read", "call_read_note"]
    [log] = list(log_dir.glob("*.jsonl"))
    assert data_url not in log.read_text()
    assert data_url not in json.dumps([message.to_dict() for message in finished.messages])


@pytest.mark.asyncio
async def test_a_turn_after_an_approved_run_finished_continues_the_chain_it_left(
    tmp_path: Path,
) -> None:
    """A stored chain continues while it holds the conversation the request replays before it.

    The resumed run sends its paused request again, memory results included, so it continues the chain with the
    result and the receipt. The finished run stores both where they were sent, so the next turn's replay matches what
    the chain holds and continues it with only the new prompt.
    """
    adapter, sent = _stored_reply_route(tmp_path, [_CALL])

    def lookup() -> str:
        """Look the order up."""
        return "Found it"

    spec = AgentSpec(
        id="code",
        name="Code",
        model=adapter,
        system_messages=(Message(role="system", content="You are Code."),),
        toolkits=(gated(lookup),),
    )
    memory = Message(role="user", content="<memory>Alice prefers short answers.</memory>", is_turn_context=True)
    first_turn = TurnMessages(prompt=Message(role="user", content="Look it up."), transient=(memory,))
    _, paused = await collect(
        run_agent(
            spec,
            build_request(summary=None, history=[], turn=first_turn, media=MediaInputs()),
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
        ),
    )
    stored = _stored(tmp_path, paused)
    approval = ApprovalCall(
        tool_call_id="fc_lookup",
        tool_name="lookup",
        invoking_agent="code",
        expires_at_ns=1,
        decision=ApprovalDecision.APPROVED,
        human_approval_required=True,
        toolkit_name="gated",
        arguments_digest=approval_arguments_digest({}),
    )
    with approval_receipt_context((approval,), run_id=stored.run_id):
        _, finished = await collect(
            resume_agent(
                spec,
                stored,
                build_resume_request(paused=stored.messages, summary=None, history=[]),
                approved=[approval],
                denied={},
                context=lambda run_id: context(run_id=run_id),
                hooks=LoopHooks(before_request=(approval_receipt_hook,)),
                persist=None,
                request_template=ModelRequest(messages=()),
            ),
        )
    history = scope_history_messages(
        [_stored(tmp_path, finished)],
        scope=HistoryScope(kind="agent", scope_id="code"),
        num_history_runs=None,
        num_history_messages=None,
        max_tool_calls_from_history=None,
    )
    next_turn = TurnMessages(prompt=Message(role="user", content="And the next one?"))
    await collect(
        run_agent(
            spec,
            build_request(summary=None, history=history, turn=next_turn, media=MediaInputs()),
            ctx=context(run_id="run-2"),
            persist=None,
            request_template=ModelRequest(messages=()),
        ),
    )

    _, resumed, later = sent
    assert resumed["previous_response_id"] == "resp_1"
    assert resumed["input"] == [
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Found it"},
        # The receipt names the call by the ``call_id`` its result references.
        {"role": "user", "content": _build_approval_receipt((replace(approval, tool_call_id="call_lookup"),))},
    ]
    assert later["previous_response_id"] == "resp_2"
    assert later["input"] == [{"role": "user", "content": "And the next one?"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("image", "continues"),
    [
        (Image(id="att_car", url="https://example.org/car.png"), False),
        (Image(id=f"{VIEWED_IMAGE_ID_PREFIX}car", content=b"car pixels", mime_type="image/png"), True),
    ],
    ids=["attachment", "viewed-image"],
)
async def test_a_follow_up_to_a_photo_continues_the_chain_only_while_history_replays_the_photo(
    tmp_path: Path,
    image: Image,
    *,
    continues: bool,
) -> None:
    """A stored chain holds the photo its turn sent, so a follow-up continues it only while history replays the photo.

    History replays an earlier turn's attachment as its text alone, so the follow-up sends its history explicitly and
    the photo leaves the conversation; a viewed image that history keeps replays as it was sent, so the chain goes on.
    """
    adapter, sent = _stored_reply_route(tmp_path)
    spec = AgentSpec(
        id="code",
        name="Code",
        model=adapter,
        system_messages=(Message(role="system", content="You are Code."),),
        toolkits=(),
    )
    photo_turn = TurnMessages(prompt=Message(role="user", content="What is this?"))
    _, answered = await collect(
        run_agent(
            spec,
            build_request(summary=None, history=[], turn=photo_turn, media=MediaInputs(images=[image])),
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
        ),
    )
    history = scope_history_messages(
        [_stored(tmp_path, answered)],
        scope=HistoryScope(kind="agent", scope_id="code"),
        num_history_runs=None,
        num_history_messages=None,
        max_tool_calls_from_history=None,
    )
    follow_up = TurnMessages(prompt=Message(role="user", content="What color is the car?"))
    await collect(
        run_agent(
            spec,
            build_request(summary=None, history=history, turn=follow_up, media=MediaInputs()),
            ctx=context(run_id="run-2"),
            persist=None,
            request_template=ModelRequest(messages=()),
        ),
    )

    photo, later = sent
    assert "input_image" in json.dumps(photo["input"])
    if continues:
        assert (later["previous_response_id"], later["input"]) == (
            "resp_1",
            [{"role": "user", "content": "What color is the car?"}],
        )
    else:
        assert "previous_response_id" not in later
        assert [item["role"] for item in later["input"]] == ["developer", "user", "assistant", "user"]
        assert "input_image" not in json.dumps(later["input"])


@pytest.mark.asyncio
async def test_a_replay_after_the_prompt_changes_sends_hosted_search_items_without_their_item_ids(
    tmp_path: Path,
) -> None:
    """A stored reply's reasoning has no encrypted content, so its replayed search items and call drop the IDs it owns.

    The provider rejects a search item's ID sent without the reasoning item that preceded it, stored or not.
    """
    output: list[dict[str, Any]] = [
        _STORED_REASONING,
        _SEARCH_CALL,
        _SEARCH_OUTPUT,
        {**_STORED_REASONING, "id": "rs_second"},
        _CALL,
    ]
    adapter, sent = _stored_reply_route(tmp_path, output)
    question = Message(role="user", content="Look it up.")
    call = await _reply(adapter, [*_dated_prompt("Monday"), question])
    result = Message(role="tool", tool_call_id="fc_lookup", content="Found it")

    await _reply(adapter, _next_day([*_dated_prompt("Monday"), question, call, result]))

    assert sent[1]["store"] is True
    assert "previous_response_id" not in sent[1]
    assert sent[1]["input"][2:] == [
        {"role": "user", "content": "Look it up."},
        _without_item_id(_SEARCH_CALL),
        _without_item_id(_SEARCH_OUTPUT),
        {"type": "function_call", "call_id": "call_lookup", "name": "lookup", "arguments": "{}", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Found it"},
    ]


def _legacy_system_text_digest(messages: list[Message]) -> str:
    """Return the system-text digest a stored reply recorded before replies recorded their conversation's."""
    system_text = [message.content for message in messages if message.role == "system"]
    return hashlib.sha256(json.dumps(system_text, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("system_digest", [False, True], ids=["no-digest", "system-text-digest"])
async def test_a_reply_stored_without_a_conversation_digest_replays_once(
    tmp_path: Path,
    *,
    system_digest: bool,
) -> None:
    """A reply an older release stored replays its history once, then the route continues the reply it stores.

    Releases before the conversation digest recorded no digest, or only the digest of their request's system text,
    which matched here.
    """
    adapter, sent = _stored_reply_route(tmp_path)
    before = [*_dated_prompt("Monday"), Message(role="user", content="What should I pack?")]
    legacy = {"mindroom_system_sha256": _legacy_system_text_digest(before)} if system_digest else {}
    older = Message(
        role="assistant",
        content="Pack a jacket.",
        provider_data={"response_id": "resp_older", "mindroom_response_stored": True, **legacy},
    )
    history = [*before, older]
    follow_up = Message(role="user", content="And shoes?")

    reply = await _reply(adapter, [*history, follow_up])
    await _reply(adapter, [*history, follow_up, reply, Message(role="user", content="Thanks.")])

    assert "previous_response_id" not in sent[0]
    assert [item["role"] for item in sent[0]["input"]] == ["developer", "developer", "user", "assistant", "user"]
    assert (sent[1]["previous_response_id"], sent[1]["input"]) == ("resp_1", [{"role": "user", "content": "Thanks."}])


@pytest.mark.parametrize(
    "storage",
    [
        {"store": False},
        {"request_params": {"store": False}},
        {"request_params": {"store": True, "extra_body": {"store": False}}},
    ],
)
def test_disabled_storage_replays_explicitly_with_encrypted_reasoning(tmp_path: Path, storage: dict[str, Any]) -> None:
    """A stateless request never continues a stored response and asks for the reasoning it must replay."""
    adapter = responses_adapter(tmp_path, model_id="reasoning-alias", reasoning_effort="high", **storage)
    messages = [
        Message(role="assistant", content="Earlier reply", provider_data=_stored_response("resp_1")),
        Message(role="user", content="Follow up"),
    ]

    request = _request(adapter, messages)

    assert request["store"] is False
    assert "previous_response_id" not in request
    assert "reasoning.encrypted_content" in request["include"]
    assert request["input"] == [
        {"role": "assistant", "content": "Earlier reply"},
        {"role": "user", "content": "Follow up"},
    ]


@pytest.mark.parametrize(
    "authored",
    [
        {"request_params": {"previous_response_id": "resp_stale"}},
        {"extra_body": {"previous_response_id": "resp_stale", "custom_option": True}},
        {"request_params": {"extra_body": {"previous_response_id": "resp_stale", "custom_option": True}}},
    ],
)
def test_portable_replay_drops_an_authored_continuation(tmp_path: Path, authored: dict[str, Any]) -> None:
    """An authored override cannot reintroduce the context history fitting left out."""
    adapter = responses_adapter(tmp_path, **authored)

    request = _request(adapter, [Message(role="user", content="Continue")], portable_replay=True)

    assert "previous_response_id" not in request
    assert "previous_response_id" not in json.dumps(request)


def test_clearing_the_response_id_only_invalidates_a_chained_prefix(tmp_path: Path) -> None:
    """A null continuation leaves a full replay intact, but detaches a suffix from its provider-side prefix."""
    adapter = responses_adapter(tmp_path, request_params={"previous_response_id": None})
    before = [Message(role="user", content="First question.")]
    answer = Message(role="assistant", content="First answer.", provider_data=_stored_response("resp_1", before))
    messages = [*before, answer, Message(role="user", content="Follow up.")]
    body = _request(adapter, messages)
    assert body["previous_response_id"] is None
    assert body["input"] == [{"role": "user", "content": "Follow up."}]
    assert adapter.context_key(ModelRequest(messages=before)) is not None
    assert adapter.context_key(ModelRequest(messages=messages)) is None


@pytest.mark.parametrize("key", ["context_management", "store", "previous_response_id", "background"])
def test_an_authored_replay_policy_turns_native_compaction_off(tmp_path: Path, key: str) -> None:
    """A raw SDK override must not contradict automatic compaction's replay policy."""
    adapter = responses_adapter(tmp_path, request_params={"extra_body": {key: None}})

    assert adapter.native_compaction_settings(threshold=1024, history_generation="", allow_authored=False) is None


def test_responses_context_identifies_the_replay_route_not_the_trigger_threshold(tmp_path: Path) -> None:
    """The replay route, breakpoint, and encrypted replay change the prefix; the future trigger does not."""
    adapter = responses_adapter(tmp_path, model_id="gpt-6.2-sol")
    native = adapter.native_compaction_settings(threshold=1024, history_generation="one", allow_authored=False)
    assert native is not None
    request = ModelRequest(messages=_messages("Monday"), native_compaction=native)
    key = adapter.context_key(request)
    assert key == adapter.context_key(replace(request, native_compaction=replace(native, threshold=2048)))
    assert key == adapter.context_key(replace(request, portable_replay=True, compact_on_demand=True))
    assert key != adapter.context_key(replace(request, native_compaction=replace(native, route="other")))
    assert key != adapter.context_key(replace(request, overrides=RequestOverrides(prompt_cache=False)))
    assert key != adapter.context_key(replace(request, strip_encrypted_replay=True))


@pytest.mark.parametrize(
    ("authored", "on_demand"),
    [
        ({"request_params": {"input": []}}, False),
        ({"extra_body": {"input": []}}, False),
        ({"request_params": {"extra_body": {"input": []}}}, False),
        ({"extra_body": {"input": []}, "request_params": {"extra_body": {}}}, True),
        ({"base_url": CODEX_BASE_URL + "/"}, False),
    ],
    ids=["raw-input", "extra-input", "raw-extra-input", "shadowed-input", "codex-endpoint"],
)
def test_responses_on_demand_requires_ownership_of_the_input_and_endpoint(
    tmp_path: Path,
    authored: dict[str, Any],
    *,
    on_demand: bool,
) -> None:
    """Only the effective SDK body matters; the Codex endpoint cannot run the on-demand trigger."""
    model = responses_adapter(tmp_path, **authored)
    assert model.capabilities.native_compaction
    assert model.capabilities.native_compaction_on_demand is on_demand


@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_only_a_completed_response_records_its_replay_policy(*, portable: bool, status: str) -> None:
    """An approval rebuild trusts the replay policy only from a response that completed."""
    parts = _streamed(_response([_ANSWER], status=status), store=True, portable_replay=portable)

    if status == "completed":
        assert parts.meta.portable_replay is portable
    else:
        assert parts.meta.portable_replay is None


# --- The stable prompt prefix ---------------------------------------------------------------------------------


def _messages(day: str) -> list[Message]:
    return [
        Message(role="system", content="Shared agent instructions."),
        Message(role="system", content=f"Current day: {day}."),
        Message(role="user", content="Write an introduction."),
    ]


@pytest.mark.parametrize("explicit", [False, True])
def test_the_stable_prompt_is_independent_of_the_turn_context(*, explicit: bool) -> None:
    """A changed date leaves the first developer message, the cacheable prefix, byte-identical."""
    original = _messages("Monday")
    snapshot = [message.to_dict() for message in original]

    first = _input(original, cache_system_prompt=True, explicit_breakpoint=explicit)
    second = _input(_messages("Tuesday"), cache_system_prompt=True, explicit_breakpoint=explicit)

    assert first[0] == second[0]
    assert first[0]["role"] == first[1]["role"] == "developer"
    assert first[0]["content"] == (
        [{"type": "input_text", "text": "Shared agent instructions.", "prompt_cache_breakpoint": {"mode": "explicit"}}]
        if explicit
        else "Shared agent instructions."
    )
    assert first[1]["content"] == original[1].content
    assert first[2] == {"role": "user", "content": "Write an introduction."}
    assert [message.to_dict() for message in original] == snapshot


@pytest.mark.parametrize(
    ("model_id", "base_url", "supported"),
    [
        ("gpt-6-astra", None, True),
        ("gpt-5.6", None, True),
        ("gpt-5.6-2026-07-01", None, True),
        ("gpt-5.5", None, False),
        ("gpt-5", None, False),
        ("o3", None, False),
        ("gpt-6-astra", "https://proxy.example.test/v1", False),
    ],
)
def test_explicit_breakpoints_need_a_supported_model_on_the_public_api(
    tmp_path: Path,
    model_id: str,
    base_url: str | None,
    *,
    supported: bool,
) -> None:
    """Legacy models and OpenAI-compatible proxies never receive the explicit-cache field."""
    extra_kwargs = {"base_url": base_url} if base_url else {}

    assert responses_adapter(tmp_path, model_id=model_id, **extra_kwargs).wire.explicit_breakpoint is supported


def test_responses_request_override_disables_the_explicit_breakpoint(tmp_path: Path) -> None:
    """A cache-disabled request must not add a marker to the prompt it sends."""
    adapter = responses_adapter(tmp_path, model_id="gpt-6.2-sol", prompt_cache_retention="24h")
    request = _request(adapter, _messages("Monday"))
    overridden = _request(adapter, _messages("Monday"), overrides=RequestOverrides(prompt_cache=False))
    assert request["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert overridden["input"][0]["content"] == "Shared agent instructions."
    assert request["prompt_cache_retention"] == "24h"


def test_codex_sends_the_stable_prompt_without_an_explicit_breakpoint(tmp_path: Path) -> None:
    """The Codex endpoint caches the prefix implicitly."""
    adapter = _codex(tmp_path)

    first = _request(adapter, _messages("Monday"))["input"][0]

    assert first == {"role": "developer", "content": "Shared agent instructions."}


@pytest.mark.parametrize(
    ("extra_kwargs", "reasoning"),
    [
        pytest.param({}, {"summary": "auto"}, id="default"),
        pytest.param(
            {"reasoning_effort": "high", "reasoning_summary": "detailed"},
            {"effort": "high", "summary": "detailed"},
            id="configured-summary",
        ),
        pytest.param({"reasoning": {"summary": "concise"}}, {"summary": "concise"}, id="configured-reasoning"),
    ],
)
def test_codex_asks_for_a_reasoning_summary_unless_the_model_sets_one(
    tmp_path: Path,
    extra_kwargs: dict[str, Any],
    reasoning: dict[str, str],
) -> None:
    """Like the Codex CLI, a Codex request asks for the reasoning summary that a reply shows while the model thinks."""
    assert _request(_codex(tmp_path, **extra_kwargs), _messages("Monday"))["reasoning"] == reasoning


def test_the_openai_route_asks_for_no_reasoning_summary_by_default(tmp_path: Path) -> None:
    """Some API organizations may not request reasoning summaries, so the OpenAI route sends one only when configured."""
    assert "summary" not in _request(responses_adapter(tmp_path), _messages("Monday")).get("reasoning", {})


def test_a_disabled_cache_sends_each_system_message_without_a_breakpoint() -> None:
    """``cache_system_prompt: false`` sends each system message as its own developer message, as authored."""
    messages = _messages("Monday")

    assert _input(messages, cache_system_prompt=False, explicit_breakpoint=True) == [
        {"role": "developer", "content": messages[0].content},
        {"role": "developer", "content": messages[1].content},
        {"role": "user", "content": messages[2].content},
    ]


def test_a_system_message_with_custom_content_goes_as_authored() -> None:
    """Only a text system message takes the breakpoint; custom content blocks are sent as they are."""
    custom = [{"type": "input_text", "text": "Custom content."}]
    messages = [Message(role="system", content=custom), Message(role="user", content="User text.")]

    assert _input(messages, cache_system_prompt=True, explicit_breakpoint=True) == [
        {"role": "developer", "content": custom},
        {"role": "user", "content": "User text."},
    ]


def test_a_stored_continuation_does_not_resend_the_instructions() -> None:
    """Chaining to a stored response sends only what follows it."""
    prompt = _messages("Monday")
    messages = [
        *prompt,
        Message(role="assistant", content="Introduction.", provider_data=_stored_response("resp_previous", prompt)),
        Message(role="user", content="Continue."),
    ]

    assert _input(messages, store=True, cache_system_prompt=True) == [{"role": "user", "content": "Continue."}]


def test_rebuilding_a_request_leaves_a_message_s_content_list_unchanged() -> None:
    """A message whose content is a list keeps it as stored, so every rebuild sends its file part once."""
    message = Message(
        role="user",
        content=[{"type": "input_text", "text": "Read the attachment."}],
        files=[File(content=b"%PDF", filename="report.pdf")],
    )

    first = _input([message])

    assert _input([message]) == first
    assert [part["type"] for part in first[0]["content"]] == ["input_text", "input_file"]
    assert message.content == [{"type": "input_text", "text": "Read the attachment."}]


# --- Files ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "declared_mime", "expected_mime"),
    [
        ("notes.txt", "application/octet-stream", "text/plain"),
        ("data.csv", "application/octet-stream", "text/csv"),
        ("report.pdf", "application/octet-stream", "application/pdf"),
        ("notes.md", "text/markdown; charset=utf-8", "text/markdown"),
        ("script.sh", "text/x-sh", "text/x-sh"),
        ("script.sh", None, "text/x-sh"),
        ("report.pdf", None, "application/pdf"),
        ("report.docx", None, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("REPORT.DOCX", None, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("report.pptx", None, "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("report.xlsx", None, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("notes.txt", "application/pdf", "application/pdf"),
        ("unknown.bin", None, "application/octet-stream"),
        ("archive.zip", "application/zip", "application/zip"),
        ("notes.txt.gz", None, "application/octet-stream"),
    ],
)
def test_an_attachment_s_type_comes_from_its_original_filename(
    tmp_path: Path,
    filename: str,
    declared_mime: str | None,
    expected_mime: str,
) -> None:
    """The opaque storage name never hides a file's original type from Responses."""
    stored_path = tmp_path / "stored.bin"
    payload = b"synthetic attachment"
    stored_path.write_bytes(payload)
    record = AttachmentRecord(
        attachment_id="att_document",
        local_path=stored_path,
        kind="file",
        filename=filename,
        mime_type=declared_mime,
    )
    _, _, files, _ = attachment_records_to_media([record])

    replay = _input([Message(role="user", content="Read the attachment.", files=files)])

    assert replay[0]["content"] == [
        {"type": "input_text", "text": "Read the attachment."},
        {
            "type": "input_file",
            "filename": filename,
            "file_data": f"data:{expected_mime};base64,{base64.b64encode(payload).decode()}",
        },
    ]


@pytest.mark.parametrize(
    ("file", "expected_mime"),
    [
        (File(content=b"a,b", filename="report.csv.gz"), "application/octet-stream"),
        (File(content=b"notes", filename="notes.txt", mime_type="application/octet-stream"), "text/plain"),
        (File(content=b"%PDF", filename="report.pdf"), "application/pdf"),
    ],
)
def test_chat_and_responses_type_a_file_by_one_rule(file: File, expected_mime: str) -> None:
    """Both wires name a file by its original filename and type it by the same rule; a compressed name has no type."""
    chat = chat_file_part(file, provider="OpenAI Chat")
    responses = responses_file_part(file, provider="OpenAI Responses")

    assert chat is not None
    assert responses is not None
    assert chat["file"]["filename"] == responses["filename"] == file.filename
    assert chat["file"]["file_data"].startswith(f"data:{expected_mime};base64,")
    assert responses["file_data"] == chat["file"]["file_data"]


@pytest.mark.parametrize(
    ("file", "sent"),
    [
        (
            File(content="1;Müller GmbH;3 €\n".encode("cp1252"), mime_type="text/csv", filename="rows.csv"),
            "data:text/csv;base64," + base64.b64encode("1;Müller GmbH;3 €\n".encode()).decode(),
        ),
        (
            File(content="1;Müller GmbH\n".encode("latin-1"), mime_type="text/csv; charset=iso-8859-1"),
            "data:text/csv;base64," + base64.b64encode("1;Müller GmbH\n".encode()).decode(),
        ),
        (
            File(content=b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n", mime_type="application/pdf", filename="a.pdf"),
            "data:application/pdf;base64," + base64.b64encode(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n").decode(),
        ),
    ],
    ids=["windows-1252-csv", "latin-1-charset-csv", "pdf"],
)
def test_chat_and_responses_send_a_text_file_as_its_text_in_utf8(file: File, sent: str) -> None:
    """A Windows-1252 CSV goes as the UTF-8 of the text it holds, the text Claude and request sizing read.

    Its type goes without the charset its bytes no longer have, and any other file goes as its own bytes.
    """
    chat = chat_file_part(file, provider="OpenAI Chat")
    responses = responses_file_part(file, provider="OpenAI Responses")

    assert chat is not None
    assert responses is not None
    assert chat["file"]["file_data"] == responses["file_data"] == sent


def test_a_file_without_any_name_takes_each_wire_s_generic_name() -> None:
    """Chat names such a file part ``file`` and Responses ``document``; a rejection's file names read the same rule."""
    chat = chat_file_part(File(content=b"%PDF"), provider="OpenAI Chat")
    responses = responses_file_part(File(content=b"%PDF"), provider="OpenAI Responses")

    assert chat is not None
    assert responses is not None
    assert (chat["file"]["filename"], responses["filename"]) == ("file", "document")


def test_an_attachment_without_a_filename_is_named_by_its_stored_file(tmp_path: Path) -> None:
    """An attachment recorded without a filename or type still reaches Responses, named and typed by its file."""
    stored_path = tmp_path / "att_document.bin"
    stored_path.write_bytes(b"synthetic attachment")
    _, _, files, _ = attachment_records_to_media(
        [AttachmentRecord(attachment_id="att_document", local_path=stored_path, kind="file")],
    )

    replay = _input([Message(role="user", content="Read the attachment.", files=files)])

    assert replay[0]["content"][1] == {
        "type": "input_file",
        "filename": "att_document.bin",
        "file_data": f"data:application/octet-stream;base64,{base64.b64encode(b'synthetic attachment').decode()}",
    }


def test_remote_file_references_stay_references() -> None:
    """Filename inference never turns a remote file into a local data block."""
    file = File(url="https://example.com/report.pdf", filename="notes.txt")

    replay = _input([Message(role="user", content="Read the attachment.", files=[file])])

    assert replay[0]["content"][1] == {"type": "input_file", "file_url": "https://example.com/report.pdf"}


# --- Structured output ----------------------------------------------------------------------------------------


class _Tally(BaseModel):
    model_config = ConfigDict(extra="forbid")

    counts: dict[str, int]
    note: str | None = None


def test_the_strict_schema_keeps_closed_objects_and_open_maps() -> None:
    """A model that already forbids extra keys stays closed, and a ``dict`` field stays an open, optional map."""
    assert strict_response_schema(_Tally) == {
        "additionalProperties": False,
        "properties": {
            "counts": {"additionalProperties": {"type": "integer"}, "title": "Counts", "type": "object"},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Note"},
        },
        "required": ["note"],
        "title": "_Tally",
        "type": "object",
    }


# --- Usage ----------------------------------------------------------------------------------------------------


def _chat_usage(adapter: ChatAdapter, usage: dict[str, Any]) -> MessageMetrics | None:
    """Return the usage a Chat stream reports in its usage chunk, where Groq streams it in its own extension."""
    report = {"x_groq": {"usage": usage}} if adapter.wire.route == "groq" else {"usage": usage}
    chunk = {"id": "chatcmpl_test", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": []}
    stream = ChatStream(adapter.wire)
    stream.add({**chunk, **report})
    stream.finish()
    return stream.parts.usage


@pytest.mark.parametrize("include_cache_write", [True, False], ids=["current", "older"])
@pytest.mark.parametrize("route", ["responses", "chat"])
def test_usage_keeps_every_input_counter_the_sdk_reports(
    tmp_path: Path,
    route: str,
    *,
    include_cache_write: bool,
) -> None:
    """Cached, cache-write, reasoning, and audio counters all reach the stored usage, which billing reads."""
    input_details: dict[str, int] = {"cached_tokens": 12_000}
    if include_cache_write:
        input_details["cache_write_tokens"] = 3_000
    if route == "chat":
        input_details["audio_tokens"] = 11
        adapter = build_provider(
            ModelConfig(provider="openai", id="gpt-6-astra", api="chat_completions", api_key="test-key"),
            provider_runtime(resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})),
        )
        assert isinstance(adapter, ChatAdapter)
        usage = _chat_usage(
            adapter,
            {
                "prompt_tokens": 15_000,
                "completion_tokens": 50,
                "total_tokens": 15_050,
                "prompt_tokens_details": input_details,
                "completion_tokens_details": {"audio_tokens": 13, "reasoning_tokens": 7},
            },
        )
    else:
        response = _response([]).model_copy(
            update={
                "usage": ResponseUsage.model_validate(
                    {
                        "input_tokens": 15_000,
                        "output_tokens": 50,
                        "total_tokens": 15_050,
                        "input_tokens_details": {"cache_write_tokens": 0, **input_details},
                        "output_tokens_details": {"reasoning_tokens": 7},
                    },
                ),
            },
        )
        usage = _streamed(response, store=None).usage

    assert usage is not None
    assert (usage.tokens.input_tokens, usage.tokens.output_tokens, usage.tokens.total_tokens) == (15_000, 50, 15_050)
    assert usage.tokens.cache_read_tokens == 12_000
    assert usage.tokens.cache_write_tokens == (3_000 if include_cache_write else 0)
    assert usage.tokens.reasoning_tokens == 7
    audio = (11, 13, 24) if route == "chat" else (0, 0, 0)
    assert (usage.tokens.audio_input_tokens, usage.tokens.audio_output_tokens, usage.tokens.audio_total_tokens) == audio


@pytest.mark.parametrize("route", ["groq", "cerebras"])
def test_groq_and_cerebras_usage_keeps_cached_input_and_reasoning(tmp_path: Path, route: str) -> None:
    """Cached input and reasoning stay inside the prompt and completion totals these routes report."""
    adapter = build_provider(
        ModelConfig(provider=route, id="gpt-oss-120b", api_key="test-key"),
        provider_runtime(resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})),
    )
    assert isinstance(adapter, ChatAdapter)

    usage = _chat_usage(
        adapter,
        {
            "prompt_tokens": 5000,
            "completion_tokens": 300,
            "total_tokens": 5300,
            "prompt_tokens_details": {"cached_tokens": 4608},
            "completion_tokens_details": {"reasoning_tokens": 120},
        },
    )

    assert usage is not None
    assert (usage.tokens.input_tokens, usage.tokens.output_tokens, usage.tokens.total_tokens) == (5000, 300, 5300)
    assert (usage.tokens.cache_read_tokens, usage.tokens.reasoning_tokens) == (4608, 120)


@pytest.mark.parametrize("provider", ["openai", "groq", "cerebras"])
def test_a_chat_reply_keeps_the_token_total_its_route_reports(tmp_path: Path, provider: str) -> None:
    """The stored total is the one the route reports, not input plus output."""
    adapter = build_provider(
        ModelConfig(provider=provider, id="m", api="chat_completions" if provider == "openai" else None, api_key="k"),
        provider_runtime(resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})),
    )
    assert isinstance(adapter, ChatAdapter)

    usage = _chat_usage(adapter, {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 57})

    assert usage is not None
    assert (usage.tokens.input_tokens, usage.tokens.output_tokens, usage.tokens.total_tokens) == (40, 10, 57)


# A value for every Chat request setting that travels in the request body.
_CHAT_BODY_VALUES: dict[str, Any] = {
    "store": True,
    "reasoning_effort": "low",
    "verbosity": "low",
    "frequency_penalty": 0.5,
    "logit_bias": {"50256": -100},
    "logprobs": True,
    "top_logprobs": 2,
    "max_tokens": 10,
    "max_completion_tokens": 11,
    "presence_penalty": 0.25,
    "seed": 7,
    "stop": ["END"],
    "temperature": 0.3,
    "user": "user-1",
    "top_p": 0.9,
    "metadata": {"team": "a"},
    "service_tier": "auto",
    "repetition_penalty": 1.1,
    "top_k": 5,
    "prompt_cache_retention": "24h",
    "prompt_cache_options": {"ttl": "30m"},
}
# Request settings that are SDK options, a body to merge, or the request's own output format, not body fields.
_CHAT_NON_BODY_FIELDS = frozenset({"extra_headers", "extra_query", "extra_body", "response_format"})


@pytest.mark.parametrize("provider", ["openai", "groq", "cerebras"])
def test_every_request_setting_a_chat_route_accepts_reaches_its_body(provider: str, tmp_path: Path) -> None:
    """A request setting a route accepts is sent in the body, so no accepted setting is dropped."""
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    config = ModelConfig(
        provider=provider,
        id="m",
        api="chat_completions" if provider == "openai" else None,
        api_key="test-key",
    )
    accepted = accepted_extra_kwargs(config, runtime_paths)
    authored = {name: value for name, value in _CHAT_BODY_VALUES.items() if name in accepted}
    assert set(_CHAT_BODY_VALUES) == set(ChatSettings().request_fields()) - _CHAT_NON_BODY_FIELDS
    adapter = build_provider(config.model_copy(update={"extra_kwargs": authored}), provider_runtime(runtime_paths))
    assert isinstance(adapter, ChatAdapter)

    kwargs = chat_request_kwargs(
        model_id="m",
        messages=[Message(role="user", content="Hi")],
        tools=(),
        tool_choice=None,
        output_schema=None,
        structured_output=adapter.capabilities.structured_output,
        settings=adapter.settings,
        wire=adapter.wire,
        provider=adapter.identity.provider,
    )

    body = {**kwargs.pop("extra_body", {}), **kwargs}
    assert {name: body.get(name) for name in authored} == authored


@pytest.mark.parametrize("provider", ["openai", "groq", "cerebras"])
def test_a_chat_request_without_tools_sends_no_tool_list(provider: str, tmp_path: Path) -> None:
    """Every Chat route leaves ``tools`` out of a request that offers none, rather than sending an empty list."""
    adapter = build_provider(
        ModelConfig(provider=provider, id="m", api="chat_completions" if provider == "openai" else None, api_key="k"),
        provider_runtime(resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})),
    )
    assert isinstance(adapter, ChatAdapter)

    kwargs = chat_request_kwargs(
        model_id="m",
        messages=[Message(role="user", content="Hi")],
        tools=(),
        tool_choice=None,
        output_schema=None,
        structured_output=adapter.capabilities.structured_output,
        settings=adapter.settings,
        wire=adapter.wire,
        provider=adapter.identity.provider,
    )

    assert "tools" not in {**kwargs.get("extra_body", {}), **kwargs}


# --- Codex ----------------------------------------------------------------------------------------------------


def _codex(tmp_path: Path, model_id: str = "gpt-5.6", **extra_kwargs: Any) -> ResponsesAdapter:  # noqa: ANN401
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data", process_env={})
    adapter = build_provider(
        ModelConfig(
            provider="codex",
            id=model_id,
            extra_kwargs={"codex_home": str(tmp_path / ".codex"), **extra_kwargs},
        ),
        provider_runtime(paths, codex_default_instructions="Default Codex instructions."),
    )
    assert isinstance(adapter, ResponsesAdapter)
    return adapter


def test_codex_requests_carry_instructions_and_drop_the_fields_codex_rejects(tmp_path: Path) -> None:
    """Codex requires top-level instructions and rejects the output limit and temperature, raw request params too."""
    adapter = _codex(tmp_path, request_params={"max_output_tokens": 40, "temperature": 0})

    request = _request(adapter, [Message(role="user", content="Hi")])

    assert request["instructions"] == "Default Codex instructions."
    assert "max_output_tokens" not in request
    assert "temperature" not in request
    assert adapter.identity.id == "gpt-5.6-sol"


def test_a_codex_request_drops_a_temperature_override_as_it_drops_the_configured_one(tmp_path: Path) -> None:
    """A request's temperature override, such as a thread summary's, reaches Codex no more than a configured one."""
    # A model that takes sampling controls, so the override is applied before Codex drops it.
    adapter = _codex(tmp_path, model_id="o4-mini")
    assert not adapter.capabilities.provider_default_sampling

    kwargs = adapter._request_kwargs(
        ModelRequest(messages=[Message(role="user", content="Hi")], overrides=RequestOverrides(temperature=0.2)),
    )

    assert "temperature" not in {**kwargs.pop("extra_body", {}), **kwargs}


def test_codex_requests_carry_the_cache_key_and_the_installation_metadata(tmp_path: Path) -> None:
    """A configured cache key is sent, and the CLI's installation id joins any authored client metadata."""
    codex_home = tmp_path / ".codex"
    codex_home.mkdir()
    (codex_home / "installation_id").write_text("install-123\n", encoding="utf-8")
    plain = _codex(tmp_path, prompt_cache_key="mindroom-code-agent")
    authored_metadata = {"x-codex-installation-id": "custom-install", "x-test": "1"}
    authored = _codex(
        tmp_path,
        prompt_cache_key="mindroom-code-agent",
        extra_body={"debug": True, "client_metadata": dict(authored_metadata)},
    )

    plain_request = _request(plain, [Message(role="user", content="Hi")])
    authored_request = _request(authored, [Message(role="user", content="Hi")])

    assert plain_request["prompt_cache_key"] == "mindroom-code-agent"
    assert plain_request["client_metadata"] == {"x-codex-installation-id": "install-123"}
    assert "extra_headers" not in plain_request
    assert authored_request["debug"] is True
    assert authored_request["client_metadata"] == authored_metadata


def test_codex_session_headers_keep_authored_headers(tmp_path: Path) -> None:
    """The conversation's session headers are added without overriding headers the config set."""
    adapter = _codex(
        tmp_path,
        prompt_cache_key="mindroom-code-agent",
        session_id="conversation-a",
        extra_headers={"X-Test": "1", "x-codex-window-id": "custom-window"},
    )

    assert _request(adapter, [Message(role="user", content="Hi")])["extra_headers"] == {
        "X-Test": "1",
        "session_id": "conversation-a",
        "x-client-request-id": "conversation-a",
        "x-codex-window-id": "custom-window",
    }


@pytest.mark.parametrize(
    ("route", "model_id", "base_url", "expected"),
    [
        ("codex", "gpt-5.6", CODEX_BASE_URL, True),
        ("codex", "gpt-5.6-codex", CODEX_BASE_URL, True),
        ("codex", "gpt-5.4-mini", CODEX_BASE_URL, True),
        # Unreleased GPT versions default to the native path, including major-only spellings.
        ("codex", "gpt-6.0", CODEX_BASE_URL, True),
        ("codex", "gpt-6", CODEX_BASE_URL, True),
        ("codex", "gpt-6-astra", "http://localhost:9292/v1", True),
        ("openai", "gpt-5.4", OPENAI_BASE_URL_DEFAULT, True),
        ("openai", "gpt-5.3", OPENAI_BASE_URL_DEFAULT, False),
        ("openai", "gpt-4o", OPENAI_BASE_URL_DEFAULT, False),
        ("openai", "gpt-6-astra", "http://localhost:9292/v1", False),
        ("openai", "gpt-6-astra", "https://api.openai.com/v1/", True),
    ],
)
def test_native_tool_search_gating(
    route: Literal["openai", "codex"],
    model_id: str,
    base_url: str,
    *,
    expected: bool,
) -> None:
    """The OpenAI API and Codex qualify from GPT-5.4 on; compatible OpenAI endpoints do not opt into Responses search."""
    assert openai_native_tool_search_supported(route, model_id, base_url=base_url) is expected


def test_invalid_extra_body_cannot_silently_drop_routing_options() -> None:
    """Reject a list instead of sending an unpinned request to a gateway."""
    with pytest.raises(TypeError, match="not a mapping"):
        sdk_call_kwargs({"extra_body": [{"provider": {"only": ["upstream"]}}]}, "chat")


@pytest.mark.asyncio
async def test_disabled_storage_skips_computing_conversation_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stateless Responses streams never record a digest, so they skip hashing the conversation."""
    monkeypatch.setattr(
        "mindroom.providers.openai.responses.conversation_digest",
        lambda _messages: pytest.fail("unstored Responses streams must not compute conversation_digest"),
    )

    def respond(_request: httpx.Request) -> httpx.Response:
        reply = _response([{**_ANSWER, "id": "msg_1"}]).model_dump(mode="json")
        return streamed_reply({**reply, "id": "resp_1"})

    config = {
        "provider": "openai",
        "id": "gpt-6-astra",
        "api": "responses",
        "api_key": "test-key",
        "extra_kwargs": {"store": False},
    }
    adapter = openai_family_adapter(config, tmp_path, respond)
    assert isinstance(adapter, ResponsesAdapter)

    turn = await _reply(adapter, [Message(role="user", content="Hello")])

    assert turn.provider_data is not None
    assert turn.provider_data["mindroom_response_stored"] is False
    assert "mindroom_conversation_sha256" not in turn.provider_data
