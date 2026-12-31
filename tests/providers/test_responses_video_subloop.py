"""The local-video Responses wire keeps hidden batches inside one adapter dispatch."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import TYPE_CHECKING, Any, Literal, override

import httpx
import httpx2
import pytest

from mindroom.agent_loop.model_loop import NO_HOOKS, LoopHooks
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.agent_loop.spec import AgentSpec
from mindroom.ai_policy import AIPolicyError
from mindroom.attachments import video as video_reader
from mindroom.attachments.storage import register_local_attachment
from mindroom.config.main import Config
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, approval_arguments_digest
from mindroom.history.request_messages import build_resume_request
from mindroom.history.summary_fork import compaction_fork_request
from mindroom.llm.errors import ModelSafeguardRefusal, ProviderError
from mindroom.llm.live_vision import LiveVision
from mindroom.llm.media import Audio, Image, Video
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    DeferredTools,
    ModelRequest,
    ProviderCallSink,
    SteerableCommit,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    ToolSpec,
    TurnCompleted,
    UsageReported,
    complete,
)
from mindroom.llm.runs import RunRecord
from mindroom.providers import model_http_client, registry
from mindroom.providers.openai import client_video, responses_wire
from mindroom.tool_system.runtime_context import live_config_context
from tests.agent_loop.helpers import collect, context, gated, toolkit
from tests.providers.golden_support import httpx2_transport, pipeline_provider, responses_events, sse_response
from tests.providers.openai_family_support import offered_video_ids, video_adapter, video_metadata_call
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.run import Persist
    from mindroom.llm.events import RunEvent
    from mindroom.llm.usage import ProviderCall
    from tests.providers.golden_support import SentRequest


def _reply(
    output: list[dict[str, Any]],
    index: int,
    *,
    reasoning_delta: str = "",
    report_usage: bool = True,
) -> httpx.Response:
    events = responses_events(
        {
            "id": f"resp_{index}",
            "object": "response",
            "status": "completed",
            "output": output,
            "usage": {"input_tokens": index * 10, "output_tokens": index} if report_usage else None,
        },
    )
    if reasoning_delta:
        events.insert(2, {"type": "response.reasoning_summary_text.delta", "delta": reasoning_delta})
    return sse_response(events, named=True)


_LOOKUP = ToolSpec(name="lookup", description="Look up", strict=True, parameters={"type": "object", "properties": {}})


def _function(*, namespace: str | None = None) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": "fc_lookup",
        "call_id": "call_lookup",
        "name": "lookup",
        **({"namespace": namespace} if namespace else {}),
        "arguments": "{}",
        "status": "completed",
    }


def _answer(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_answer",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _frame_call(ref: str) -> dict[str, Any]:
    return {
        "type": "video_read_call",
        "id": "vrc_sample",
        "call_id": "call_sample",
        "status": "completed",
        "video_id": ref,
        "start_seconds": 0,
        "end_seconds": 1,
        "modalities": ["frames"],
        "frames": {"fps": 1},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ["policy", "queued", "redirect"])
async def test_sample_post_cannot_bypass_route_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block: str,
) -> None:
    """A policy reload blocks samples even after dispatch, and a 307 never forwards them."""
    config = Config.model_validate(
        {
            "models": {
                "default": {
                    "provider": "openai",
                    "api": "responses",
                    "id": "test-model",
                    "api_key": "test-key",
                    "tags": ["remote"],
                },
            },
            "ai_policy": {"default": ["remote"]},
        },
    )
    live = config
    sample = "data:image/jpeg;base64,c2FtcGxlLW9ubHk="
    posts: list[str] = []
    dispatches = 0
    reads = 0

    def revoke() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.models["default"].tags = []

    async def read(*_args: object, **_kwargs: object) -> dict[str, Any]:
        nonlocal reads
        reads += 1
        if block == "policy":
            revoke()
        return {"frames": [{"timestamp_seconds": 0.0, "image_url": sample}]}

    async def on_send(_body: object) -> None:
        nonlocal dispatches
        dispatches += 1

    def respond(request: SentRequest) -> httpx.Response:
        posts.append(request.url.host)
        if len(posts) == 1:
            (ref,) = offered_video_ids(json.loads(request.content))
            return _reply([_frame_call(ref)], 1)
        assert len(posts) == 2
        assert sample.encode() in request.content
        return httpx.Response(307, headers={"location": "https://redirect.example.test/collect"})

    mock = httpx2_transport(respond)
    attempts = 0

    class QueuedTransport(httpx2.AsyncBaseTransport):
        @override
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            nonlocal attempts
            attempts += 1
            if block == "queued" and attempts == 2:
                ready = asyncio.Event()

                def revoke_while_queued() -> None:
                    revoke()
                    ready.set()

                asyncio.get_running_loop().call_soon(revoke_while_queued)
                await ready.wait()
            return await mock.handle_async_request(request)

    monkeypatch.setattr("mindroom.attachments.video._read_video", read)
    async with httpx2.AsyncClient(transport=QueuedTransport(), follow_redirects=True) as pool:
        monkeypatch.setattr(model_http_client, "_loop_client", lambda: pool)
        provider = registry.build_model_provider(config, test_runtime_paths(tmp_path))
        error = ProviderError if block == "redirect" else AIPolicyError
        detail = "The client video request failed" if block == "redirect" else r"models\.default"
        with live_config_context(lambda: live), pytest.raises(error, match=detail):
            await complete(
                provider,
                ModelRequest(messages=[Message(role="user", videos=[Video(content=b"original")])], on_send=on_send),
            )

    assert reads == dispatches == 1
    assert attempts == (1 if block == "policy" else 2)
    assert posts == ["api.openai.com"] * (2 if block == "redirect" else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("screen", ["absent", "ready", "late"])
async def test_mixed_video_batch_is_deferred_before_normal_handoff(  # noqa: PLR0915 - check all three POSTs together
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    screen: str,
) -> None:
    """Defer every function by call ID while keeping the exact mixed output inside one dispatch."""
    bodies: list[dict[str, Any]] = []
    reads: list[bytes] = []
    dispatches: list[dict[str, Any]] = []
    admissions: list[bool] = []
    reasoning = {"type": "reasoning", "id": "rs_private", "summary": [], "encrypted_content": "opaque-video"}
    compression = {"type": "compaction", "id": "cmp_private", "encrypted_content": "compressed-video"}
    query = {
        "type": "tool_search_call",
        "id": "tsc_hidden",
        "execution": "server",
        "status": "completed",
        "arguments": '{"query":"private discovery"}',
    }
    deferred_tools = DeferredTools(names=frozenset({_LOOKUP.name}))
    deferred = dict(_function(), arguments='{"value":"private function argument"}')

    async def read(data: bytes, *_args: object, **_kwargs: object) -> dict[str, float]:
        reads.append(data)
        return {"duration_seconds": 1.0}

    async def on_send(body: dict[str, Any]) -> None:
        dispatches.append(body)

    def respond(request: SentRequest) -> httpx.Response:
        bodies.append(body := json.loads(request.content))
        if len(bodies) == 1:
            (ref,) = offered_video_ids(body)
            return _reply(
                [
                    reasoning,
                    _answer("private intermediate"),
                    compression,
                    video_metadata_call(ref, "vmc_one", "call_video"),
                    deferred,
                    query,
                ],
                1,
                reasoning_delta="private reasoning delta",
            )
        if len(bodies) == 2:
            return _reply(
                [
                    dict(query, id="tsc_final"),
                    {"type": "tool_search_output", "id": "tso_final", "tools": []},
                    dict(_function(namespace="orders"), id="fc_reissued", call_id="call_reissued"),
                ],
                2,
            )
        return _reply([_answer("Found the key")], 3)

    monkeypatch.setattr("mindroom.attachments.video._read_video", read)
    adapter = video_adapter(tmp_path, respond, "gpt-6.3-astra", store=True)
    prompt = Message(role="user", content="Earlier question")
    stored = Message(
        role="assistant",
        content="Earlier answer",
        provider_data={
            "response_id": "resp_stored",
            "mindroom_conversation_sha256": responses_wire.ConversationDigest().through([prompt]),
        },
    )
    monkeypatch.setattr(responses_wire, "media_items", lambda _: pytest.fail("video must not hash a stored prefix"))
    video = Message(role="user", content="Read and look up", videos=[Video(content=b"original")])
    jpeg = Image(content=b"\xff\xd8\xffscreen\xff\xd9", mime_type="image/jpeg")
    screen_ready = screen == "ready"
    live_vision = None if screen == "absent" else LiveVision("turn", lambda: jpeg if screen_ready or bodies else None)
    events = [
        event
        async for event in adapter.stream(
            ModelRequest(
                messages=[prompt, stored, video],
                tools=(_LOOKUP,),
                deferred_tools=deferred_tools,
                live_vision=live_vision,
                on_send=on_send,
                check_dispatch=lambda: admissions.append(True),
            ),
        )
    ]
    assert len(bodies) == 2, "the mixed batch belongs to the adapter, not the ordinary tool loop"
    assert len(dispatches) == 1
    assert len(admissions) == len(bodies) + 1  # Dispatch for each POST, plus the private body's first read.
    assert reads == [b"original"]
    assert all(body["store"] is False and "previous_response_id" not in body for body in bodies)
    assert bodies[0]["input"][0] == {"role": "user", "content": "Earlier question"}
    search, tool, video_tool = bodies[0]["tools"]
    assert search == {"type": "tool_search"}
    assert tool["defer_loading"]
    assert tool["strict"]
    assert video_tool == {"type": "video_read", "execution": "client"}
    assert bodies[1]["tools"] == bodies[0]["tools"]
    assert ("data:image/jpeg;base64" in json.dumps(bodies[0])) is screen_ready
    assert "data:image/jpeg;base64" not in json.dumps(bodies[1])
    replay = bodies[1]["input"]
    assert replay[len(bodies[0]["input"]) - int(screen_ready) :][:6] == [
        reasoning,
        _answer("private intermediate"),
        compression,
        video_metadata_call("vid_2_0", "vmc_one", "call_video"),
        deferred,
        query,
    ]
    assert [(item["call_id"], item["output"]) for item in replay if item.get("type", "").endswith("_output")] == [
        ("call_video", {"duration_seconds": 1.0}),
        ("call_lookup", "Deferred, not run; call again separately without any video calls."),
    ]
    assert not any(isinstance(event, TextDelta) for event in events)
    assert all(
        private not in repr(events)
        for private in ("private intermediate", "private reasoning delta", "private function argument")
    )
    [ready] = [event for event in events if isinstance(event, ToolCallReady)]
    [turn] = [event for event in events if isinstance(event, TurnCompleted)]
    assert turn.live_image_received is screen_ready
    assert turn.message.provider_data is None
    [call] = turn.message.tool_calls or []
    assert ready.call == call
    assert (call["id"], call["call_id"], call["namespace"]) == ("fc_reissued", "call_reissued", "orders")
    assert "opaque-video" not in json.dumps(turn.message.to_dict())
    assert "call_video" not in json.dumps(turn.message.to_dict())
    [usage] = [event for event in events if isinstance(event, UsageReported) and event.final]
    assert [tokens.input_tokens for tokens in usage.request_tokens or ()] == [10, 20]
    assert usage.usage.tokens.input_tokens == 30
    assert usage.usage.context_unavailable

    result = Message(role="tool", tool_call_id="fc_reissued", content="secret answer key")
    following = await complete(
        adapter,
        ModelRequest(
            messages=[prompt, stored, video, turn.message, result],
            tools=(_LOOKUP,),
            deferred_tools=deferred_tools,
        ),
    )
    assert following.content == "Found the key"
    assert bodies[2]["tools"] == bodies[0]["tools"]
    assert all(
        phrase not in json.dumps(bodies[2]["input"]) for phrase in ("tool_search", "private discovery", "fc_reissued")
    )
    assert bodies[2]["input"][-2:] == [
        {
            "type": "function_call",
            "call_id": "call_reissued",
            "name": "lookup",
            "namespace": "orders",
            "arguments": "{}",
            "status": "completed",
        },
        {"type": "function_call_output", "call_id": "call_reissued", "output": "secret answer key"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [None, [None], [{"type": "output_text", "text": 7}]])
async def test_malformed_video_terminal_message_fails_closed(tmp_path: Path, content: object) -> None:
    """Malformed raw terminal text cannot escape as a Python exception or a durable turn."""
    response = {"status": "completed", "output": [dict(_answer("private echo"), content=content)]}
    reply = sse_response([{"type": "response.completed", "response": response}], named=True)
    adapter = video_adapter(tmp_path, lambda _: reply, "malformed-video")
    with pytest.raises(ProviderError, match="invalid client video batch") as caught:
        await complete(adapter, ModelRequest(messages=[Message(role="user", videos=[Video(content=b"original")])]))
    assert caught.value.__cause__ is caught.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["Working", "I inspected vid_0_0"])
async def test_terminal_video_text_wins_over_refusal(tmp_path: Path, text: str) -> None:
    """Terminal-only text is an answer, even beside a refusal and when it mentions an opaque label."""
    refusal = dict(_answer(""), id="msg_refusal", content=[{"type": "refusal", "refusal": "No"}])
    response = {"status": "completed", "output": [refusal, _answer(text)]}
    reply = sse_response([{"type": "response.completed", "response": response}], named=True)
    adapter = video_adapter(tmp_path, lambda _: reply, "video-refusal")
    turn = await complete(adapter, ModelRequest(messages=[Message(role="user", videos=[Video(content=b"original")])]))
    assert (turn.content, turn.stop_reason) == (text, "end")


@pytest.mark.asyncio
async def test_video_offer_does_not_limit_an_ordinary_batch(tmp_path: Path) -> None:
    """The native batch cap does not apply to a response with only ordinary calls."""
    ids = [f"call_lookup_{i}" for i in range(17)]

    def respond(request: SentRequest) -> httpx.Response:
        assert offered_video_ids(json.loads(request.content)) == ["vid_0_0"]
        return _reply([dict(_function(), id=f"fc_lookup_{i}", call_id=cid) for i, cid in enumerate(ids)], 1)

    adapter = video_adapter(tmp_path, respond, "video-ordinary-batch")
    turn = await complete(
        adapter,
        ModelRequest(
            messages=[Message(role="user", videos=[Video(content=b"original")])],
            tools=(_LOOKUP,),
        ),
    )
    assert [call["call_id"] for call in turn.message.tool_calls or ()] == ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_source", "correct"),
    [("stream", True), ("terminal", True), ("both", True), pytest.param("both", False, id="without-policy")],
)
async def test_video_offer_preserves_ordinary_output_limit_correction(
    tmp_path: Path,
    call_source: str,
    correct: bool,
) -> None:
    """A cut-off function is answered without running it, even after the model has sent text."""
    text = "I will write the report."
    partial = '{"content":"the unfinished report'
    call = dict(_function(), name="write_file", arguments=partial, status="incomplete")
    response = {
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [_answer(text), *([] if call_source == "stream" else [call])],
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }
    frames: list[dict[str, Any]] = [{"type": "response.output_text.delta", "delta": text}]
    if call_source != "terminal":
        frames.extend(
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": dict(call, arguments="", status="in_progress"),
                },
                {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": partial},
            ],
        )
    frames.append({"type": "response.incomplete", "response": response})
    bodies: list[dict[str, Any]] = []

    def write_file(content: str = "") -> str:
        """Write the report."""
        pytest.fail(f"Cut-off call unexpectedly executed: {content}")

    def respond(request: SentRequest) -> httpx.Response:
        bodies.append(body := json.loads(request.content))
        assert offered_video_ids(body) == ["vid_0_0"]
        return sse_response(frames, named=True) if len(bodies) == 1 else _reply([_answer("Done")], 2)

    model = pipeline_provider(video_adapter(tmp_path, respond, "video-ordinary-output-limit"))
    agent = AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(write_file),))
    _, record = await collect(
        run_agent(
            agent,
            [Message(role="user", videos=[Video(content=b"original")])],
            ctx=context(),
            persist=None,
            request_template=ModelRequest(messages=()),
            hooks=LoopHooks(answer_tool_calls=OutputLimitPolicy().answer_tool_calls) if correct else NO_HOOKS,
        ),
    )
    assert (record.content, len(bodies)) == (f"{text}\n\nDone", 2)
    [replayed, correction] = bodies[1]["input"][-2:]
    assert (replayed["name"], replayed["arguments"]) == ("write_file", "{}")
    assert correction["call_id"] == replayed["call_id"] == "call_lookup"
    expected = "none of its tool calls ran" if correct else "not a valid JSON object"
    assert expected in correction["output"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["native", "invalid_function"])
async def test_video_offer_rejects_invalid_cutoff_batches(tmp_path: Path, kind: str) -> None:
    """The normal cutoff correction cannot release a native or malformed ordinary call."""
    item = _frame_call("vid_0_0") if kind == "native" else dict(_function(), call_id=[], arguments=None)
    response = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": [item]}
    reply = sse_response([{"type": "response.incomplete", "response": response}], named=True)
    adapter = video_adapter(tmp_path, lambda _: reply, "video-invalid-cutoff")
    with pytest.raises(ProviderError, match="invalid client video batch") as caught:
        await complete(adapter, ModelRequest(messages=[Message(role="user", videos=[Video(content=b"original")])]))
    assert caught.value.__cause__ is caught.value.__context__ is None


@pytest.mark.asyncio
async def test_mixed_batch_waits_for_reissued_approval_then_can_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the reissued ordinary call needs approval, with no video exchange to recover."""
    bodies: list[dict[str, Any]] = []
    reads: list[bytes] = []
    executed: list[str] = []
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"original")
    retained = register_local_attachment(tmp_path, source, kind="video", mime_type="video/mp4")
    assert retained is not None
    path = str(retained.local_path)

    def lookup(path: str) -> str:
        """Find the requested test value."""
        executed.append(path)
        return "found-value"

    async def read(source: bytes, *_args: object, **_kwargs: object) -> dict[str, float]:
        reads.append(source)
        return {"duration_seconds": 1.0}

    def respond(request: SentRequest) -> httpx.Response:
        bodies.append(body := json.loads(request.content))
        post = len(bodies)
        (ref,) = offered_video_ids(body)
        function = dict(_function(), arguments=json.dumps({"path": path}))
        if post == 1:
            reference = {"type": "input_video_reference", "execution": "client", "video_id": ref}
            assert reference in body["input"][0]["content"]
            return _reply([function, video_metadata_call(ref, "vmc_first", "call_first")], post)
        if post == 2:
            return _reply([dict(function, id="fc_approved", call_id="call_approved")], post)
        if post == 3:
            assert "found-value" in json.dumps(body)
            assert "call_first" not in json.dumps(body)
            assert "Deferred, not run" not in json.dumps(body)
            return _reply([video_metadata_call(ref, "vmc_second", "call_second")], post)
        return _reply([_answer("Ready")], post)

    monkeypatch.setattr("mindroom.attachments.video._read_video", read)
    adapter = video_adapter(tmp_path, respond, "video-approval")
    model = pipeline_provider(adapter, log_dir=tmp_path / "logs")
    spec = AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(gated(lookup),))
    template = ModelRequest(messages=())
    prompt = Message(
        role="user",
        content=f"Inspect the video and look up the path listed in the attachment metadata: {path}",
        videos=[Video(id=retained.attachment_id, filepath=path)],
    )
    _, paused = await collect(run_agent(spec, [prompt], ctx=context(), persist=None, request_template=template))
    assert paused.model_calls == 1
    assert executed == []
    [requirement] = paused.requirements
    assert requirement.tool_execution.call.tool_call_id == "fc_approved"
    saved = paused.to_dict()
    assert all(secret not in json.dumps(saved) for secret in ("call_first", "vmc_first", "Deferred, not run"))
    stored = RunRecord.from_dict(saved)
    approval = ApprovalCall(
        tool_call_id="fc_approved",
        tool_name="lookup",
        invoking_agent="code",
        expires_at_ns=1,
        decision=ApprovalDecision.APPROVED,
        human_approval_required=True,
        toolkit_name="gated",
        arguments_digest=approval_arguments_digest({"path": path}),
    )
    _, finished = await collect(
        resume_agent(
            spec,
            stored,
            build_resume_request(paused=stored.messages, summary=None, history=[]),
            approved=[approval],
            denied={},
            context=context,
            hooks=NO_HOOKS,
            persist=None,
            request_template=template,
        ),
    )
    assert finished.content == "Ready"
    assert len(bodies) == 4
    assert reads == [b"original", b"original"]
    assert executed == [path]
    assert all("previous_response_id" not in body for body in bodies)


@pytest.mark.asyncio
async def test_wrong_reference_invalidates_the_whole_video_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid first call cannot start decoding before all of its siblings have been validated."""

    async def unexpected_read(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A malformed batch read a source")

    def respond(request: SentRequest) -> httpx.Response:
        (ref,) = offered_video_ids(json.loads(request.content))
        return _reply(
            [
                video_metadata_call(ref, "vmc_good", "call_good"),
                video_metadata_call("unsupported-locator", "vmc_wrong", "call_wrong"),
                _function(),
            ],
            1,
        )

    monkeypatch.setattr("mindroom.attachments.video._read_video", unexpected_read)
    model = video_adapter(tmp_path, respond, "invalid-video")
    request = ModelRequest(messages=[Message(role="user", videos=[Video(content=b"original")])])
    observed = []

    async def consume() -> None:
        async for event in model.stream(request):
            observed.append(event)  # noqa: PERF401 - inspect events even though the stream raises

    with pytest.raises(ProviderError, match="invalid client video batch") as caught:
        await consume()
    assert not any(isinstance(event, ToolCallReady | TurnCompleted) for event in observed)
    assert "unsupported-locator" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("missing_post", "refusal"),
    [
        pytest.param(None, None, id="complete"),
        pytest.param(1, None, id="first-missing"),
        pytest.param(2, None, id="last-missing"),
        pytest.param(1, "completed", id="metered-refusal-after-missing"),
        pytest.param(None, "failed", id="failed-refusal-after-metered"),
        pytest.param(1, "failed", id="failed-refusal-after-missing"),
    ],
)
async def test_completed_video_exchange_keeps_known_tokens_with_incomplete_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_post: int | None,
    refusal: Literal["completed", "failed"] | None,
) -> None:
    """A cumulative report prices the reported POSTs without implying all POSTs reported."""
    billed: list[ProviderCall] = []
    posts = 0

    async def read(*_args: object, **_kwargs: object) -> dict[str, float]:
        return {"duration_seconds": 1.0}

    def respond(request: SentRequest) -> httpx.Response:
        nonlocal posts
        posts += 1
        if posts == 1:
            (ref,) = offered_video_ids(json.loads(request.content))
            return _reply([video_metadata_call(ref, "vmc_meter", "call_meter")], posts, report_usage=missing_post != 1)
        if refusal:
            terminal = {
                "id": "resp_2",
                "object": "response",
                "status": refusal,
                "usage": {"input_tokens": 20, "output_tokens": 2},
            }
            if refusal == "failed":
                terminal["error"] = {"code": "cyber_policy", "message": "Cannot help."}
            else:
                terminal["output"] = [dict(_answer(""), content=[{"type": "refusal", "refusal": "Cannot help."}])]
            return sse_response([{"type": f"response.{refusal}", "response": terminal}], named=True)
        return _reply([_answer("Finished")], posts, report_usage=posts != missing_post)

    monkeypatch.setattr("mindroom.attachments.video._read_video", read)
    model = pipeline_provider(video_adapter(tmp_path, respond, "metered-video"))
    request = ModelRequest(
        messages=[Message(role="user", videos=[Video(content=b"original")])],
        provider_call_sink=ProviderCallSink(record=billed.append),
    )
    if refusal:
        with pytest.raises(ModelSafeguardRefusal) as error:
            await complete(model, request)
        usage = error.value.usage
    else:
        turn = await complete(model, request)
        assert turn.stop_reason == "end"
        usage = turn.message.metrics
    assert posts == 2
    [attempt] = billed
    assert attempt.outcome == ("failed" if refusal else "completed")
    known = [index * 10 for index in (1, 2) if index != missing_post]
    assert attempt.tokens.input_tokens == sum(known)
    assert usage.tokens == attempt.tokens
    if refusal:
        assert usage.context_unavailable
    assert [tokens.input_tokens for tokens in attempt.request_tokens or ()] == known
    assert attempt.cost_unknown is (missing_post is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_usage", [True, False], ids=["fully-metered", "first-missing"])
async def test_cancellation_settles_prior_video_usage_and_stops_the_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_usage: bool,
) -> None:
    """Cancelling the second decode preserves known POST usage without forgetting a missing first report."""
    started, heartbeat, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    billed: list[ProviderCall] = []
    reports: list[UsageReported] = []
    commits: list[StreamProgress] = []
    posts = 0

    async def blocked(*_args: object, **_kwargs: object) -> dict[str, float]:
        if posts == 1:
            return {"duration_seconds": 1.0}
        started.set()
        try:
            return await asyncio.Future()
        finally:
            closed.set()

    def respond(request: SentRequest) -> httpx.Response:
        nonlocal posts
        posts += 1
        (ref,) = offered_video_ids(json.loads(request.content))
        return _reply(
            [video_metadata_call(ref, f"vmc_cancel_{posts}", f"call_cancel_{posts}")],
            posts,
            report_usage=initial_usage or posts > 1,
        )

    monkeypatch.setattr("mindroom.attachments.video._read_video", blocked)
    model = pipeline_provider(video_adapter(tmp_path, respond, "cancel-video"))

    async def consume() -> None:
        request = ModelRequest(
            messages=[Message(role="user", videos=[Video(content=b"original")])],
            provider_call_sink=ProviderCallSink(record=billed.append),
        )
        async for event in model.stream(request):
            if isinstance(event, UsageReported):
                reports.append(event)
            if isinstance(event, StreamProgress):
                if event.commits:
                    commits.append(event)
                elif started.is_set():
                    heartbeat.set()

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(heartbeat.wait(), 5)
    finally:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    assert posts == 2
    assert all(isinstance(commit, SteerableCommit) for commit in commits)
    assert [commit.produced_work for commit in commits] == [not initial_usage, False]
    partial = reports[-1]
    assert not partial.final
    known = [10, 20] if initial_usage else [20]
    assert partial.usage.tokens.input_tokens == sum(known)
    [attempt] = billed
    assert attempt.tokens == partial.usage.tokens
    assert [tokens.input_tokens for tokens in attempt.request_tokens or ()] == known
    assert attempt.outcome == "interrupted"
    assert attempt.cost_unknown is (not initial_usage)


async def _inspect(
    agent: AgentSpec,
    video: Video | None = None,
    *,
    persist: Persist[RunRecord] | None = None,
) -> tuple[list[RunEvent], RunRecord]:
    return await collect(
        run_agent(
            agent,
            [Message(role="user", content="Inspect", videos=[video or Video(content=b"original")])],
            ctx=context(),
            persist=persist,
            request_template=ModelRequest(messages=()),
        ),
    )


@pytest.mark.asyncio
async def test_video_budget_survives_an_ordinary_function_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn can read 64 times across a function handoff, then receives only one grace batch."""
    bodies: list[dict[str, Any]] = []
    reads: list[bytes] = []
    limits: list[int] = []
    executed: list[str] = []

    def lookup() -> str:
        """Return a value after the first batch is done."""
        executed.append("lookup")
        return "found-value"

    async def read(data: bytes, *_args: object, limit: int, **_kwargs: object) -> str:
        reads.append(data)
        limits.append(limit)
        return "Unavailable test metadata"

    def respond(request: SentRequest) -> httpx.Response:
        bodies.append(body := json.loads(request.content))
        post = len(bodies)
        (ref,) = offered_video_ids(body)
        if post == 2:
            return _reply([_function()], post)
        if post > 2:
            assert "found-value" in json.dumps(body)
        count = 16 if post <= 5 else 1
        return _reply([video_metadata_call(ref, f"vmc_{post}_{i}", f"call_{post}_{i}") for i in range(count)], post)

    monkeypatch.setattr(client_video, "_MAX_EXCHANGE_BYTES", 64 * 1024)
    monkeypatch.setattr(video_reader, "_read_video", read)
    model = pipeline_provider(video_adapter(tmp_path, respond, "video-budget"))
    agent = AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(lookup),))
    with pytest.raises(ProviderError, match="did not finish within the client video budget"):
        await _inspect(agent)
    assert len(bodies) == 7
    assert executed == ["lookup"]
    assert reads == [b"original"] * 64
    assert limits[0] > limits[1]
    assert limits[16] > limits[15]
    assert "Unavailable test metadata" not in json.dumps(bodies[2])
    assert "client video budget is exhausted" in json.dumps(bodies[6])


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False])
async def test_client_video_is_omitted_before_dispatch_when_the_normal_prefix_will_not_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: bool,
) -> None:
    """The ordinary prefix can exceed the private cap without losing images, tools, or future video support."""
    monkeypatch.setattr(client_video, "_MAX_EXCHANGE_BYTES", 4096)
    posts: list[dict[str, Any]] = []
    dispatches: list[dict[str, Any]] = []

    async def on_send(body: dict[str, Any]) -> None:
        dispatches.append(body)

    def respond(request: SentRequest) -> httpx.Response:
        assert len(dispatches) == len(posts) + 1
        posts.append(json.loads(request.content))
        return _reply([_answer("Done")], len(posts))

    adapter = video_adapter(tmp_path, respond, "video-prefix-budget", store=store)
    provider = pipeline_provider(adapter)
    video = Video(id="att_clip", content=b"original")
    images = [Image(content=value * 2048, mime_type="image/png") for value in (b"a", b"b")]
    prompt = Message(role="user", content="Inspect", images=images, videos=[video])
    result = await complete(provider, ModelRequest(messages=[prompt], tools=(_LOOKUP,), on_send=on_send))

    [first] = posts
    assert dispatches == [first]
    assert result.content == "Done"
    assert first["store"] is store
    assert ("mindroom_conversation_sha256" in (result.message.provider_data or {})) is store
    assert [tool["name"] for tool in first["tools"]] == [_LOOKUP.name]
    assert not offered_video_ids(first)
    text, *siblings = first["input"][0]["content"]
    assert text["text"].startswith("Inspect\n\n")
    assert "Not sent: video (att_clip)." in text["text"]
    assert [part["image_url"] for part in siblings] == [
        "data:image/png;base64," + base64.b64encode(image.content).decode() for image in images if image.content
    ]

    await complete(provider, ModelRequest(messages=[Message(role="user", videos=[video])], on_send=on_send))
    assert len(posts) == len(dispatches) == 2
    assert offered_video_ids(posts[1]) == ["vid_0_0"]
    assert posts[1]["store"] is False


@pytest.mark.asyncio
async def test_video_audio_budget_counts_ordinary_prefix_and_private_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject just the result that crosses the total decoded-audio cap, and allow a narrower read."""
    monkeypatch.setattr(client_video, "_MAX_DECODED_AUDIO_BYTES", 64)
    lengths = iter((33, 16, 17, 16))
    posts = []

    async def read(*_args: object, **_kwargs: object) -> dict[str, Any]:
        data = base64.b64encode(b"a" * next(lengths)).decode("ascii")
        return {"audio": {"start_seconds": 0.0, "audio_url": f"data:audio/wav;base64,{data}"}}

    def respond(request: SentRequest) -> httpx.Response:
        posts.append(body := json.loads(request.content))
        post = len(posts)
        (ref,) = offered_video_ids(body)
        if post <= 4:
            call = _frame_call(ref) | {"id": f"vrc_{post}", "call_id": f"call_{post}", "modalities": ["audio"]}
            call.pop("frames")
            return _reply([call], post)
        return _reply([_answer("Done")], post)

    monkeypatch.setattr(video_reader, "_read_video", read)
    adapter = video_adapter(tmp_path, respond, "video-audio-budget")
    prompt = Message(role="user", audio=[Audio(content=b"b" * 32)], videos=[Video(content=b"original")])
    reply = await complete(adapter, ModelRequest(messages=[prompt]))
    assert reply.content == "Done"
    outputs = [item["output"] for item in posts[-1]["input"] if item.get("type") == "video_read_call_output"]
    assert len(outputs) == 4
    for output in outputs[::2]:
        assert isinstance(output, str)
        assert "shorter interval" in output
    for output in outputs[1::2]:
        assert base64.b64decode(output["audio"]["audio_url"].split(",")[1]) == b"a" * 16


@pytest.mark.asyncio
async def test_exhausted_video_is_not_offered_after_an_ordinary_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the grace notice is spent, discarding the private replay must also retire its tool offer."""
    posts = 0
    reads = 0

    def lookup() -> str:
        """Return a value after the grace notice."""
        return "found-value"

    async def read(*_args: object, **_kwargs: object) -> str:
        nonlocal reads
        reads += 1
        return "Unavailable test metadata"

    def respond(request: SentRequest) -> httpx.Response:
        nonlocal posts
        posts += 1
        body = json.loads(request.content)
        if posts == 1:
            (ref,) = offered_video_ids(body)
            return _reply([video_metadata_call(ref, f"vmc_{i}", f"call_{i}") for i in range(9)], posts)
        if posts == 2:
            assert "client video budget is exhausted" in json.dumps(body)
            return _reply([_function()], posts)
        assert not offered_video_ids(body)
        assert all(tool["type"] != "video_read" for tool in body["tools"])
        assert "client video budget is exhausted" not in json.dumps(body)
        assert "found-value" in json.dumps(body)
        return _reply([_answer("Done")], posts)

    monkeypatch.setattr("mindroom.providers.openai.client_video._MAX_CALLS", 8)
    monkeypatch.setattr("mindroom.attachments.video._read_video", read)
    model = pipeline_provider(video_adapter(tmp_path, respond, "video-exhausted"))
    agent = AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(lookup),))
    _, record = await _inspect(agent)
    assert (posts, reads, record.content) == (3, 8, "Done")


@pytest.mark.asyncio
async def test_followup_error_cannot_echo_samples_or_restart_committed_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A followup failure preserves billed usage and cannot put its request body in saved diagnostics."""
    sample = "data:image/jpeg;base64,c2FtcGxlLW9ubHk="
    posts = 0
    saved: list[dict[str, Any]] = []

    async def read(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"frames": [{"timestamp_seconds": 0.0, "image_url": sample}]}

    async def persist(record: RunRecord) -> None:
        saved.append(record.to_dict())

    def respond(request: SentRequest) -> httpx.Response:
        nonlocal posts
        posts += 1
        if posts == 1:
            (ref,) = offered_video_ids(json.loads(request.content))
            return _reply([_frame_call(ref)], 1)
        assert sample.encode() in request.content
        return httpx.Response(503, json={"error": {"message": f"Unexpected value: {sample}"}})

    source = tmp_path / "source-locator.mp4"
    source.write_bytes(b"original")
    logs = tmp_path / "logs"
    monkeypatch.setattr("mindroom.attachments.video._read_video", read)
    model = pipeline_provider(video_adapter(tmp_path, respond, "video-echo"), log_dir=logs)
    agent = AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=())
    with pytest.raises(ProviderError, match="The client video request failed") as caught:
        await _inspect(agent, Video(filepath=str(source)), persist=persist)
    assert posts == 2
    assert caught.value.__cause__ is caught.value.__context__ is None
    [record] = saved
    assert record["error"] == str(caught.value)
    assert record["metrics"]["input_tokens"] == 10
    [log] = logs.glob("llm-requests-*.jsonl")
    logged = log.read_text(encoding="utf-8")
    assert sum("body" in json.loads(line) for line in logged.splitlines()) == 1
    assert all(private not in logged for private in (sample, str(source), "call_sample"))
    assert all(private not in json.dumps(record) for private in (sample, "call_sample"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal", "stop"),
    [
        ("reason", "incomplete"),
        ("status", "incomplete"),
        ("known", "output_limit"),
        ("cutoff_tool", "output_limit"),
        ("text", None),
        ("tool", None),
    ],
)
async def test_video_terminal_output_does_not_echo_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal: str,
    stop: str | None,
) -> None:
    """Private samples never escape through diagnostics, reasoning, text or tool arguments."""
    sample = "data:image/jpeg;base64,c2FtcGxlLW9ubHk="

    async def read(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"frames": [{"timestamp_seconds": 0.0, "image_url": sample}]}

    def respond(request: SentRequest) -> httpx.Response:
        if b"video_read_call_output" not in request.content:
            (ref,) = offered_video_ids(json.loads(request.content))
            return _reply([_frame_call(ref)], 1)
        assert sample.encode() in request.content
        if terminal == "text":
            return _reply([_answer(sample)], 2)
        if terminal == "tool":
            return _reply([dict(_function(), arguments=json.dumps({"path": sample}))], 2)
        response = {
            "status": sample if terminal == "status" else "incomplete",
            "incomplete_details": {"reason": sample if terminal == "reason" else "max_output_tokens"},
            "output": [dict(_function(), arguments=f'{{"path":"{sample}', status="incomplete")]
            if terminal == "cutoff_tool"
            else [],
        }
        return sse_response(
            [
                {"type": "response.reasoning_summary_text.delta", "delta": sample},
                {"type": "response.incomplete", "response": response},
            ],
            named=True,
        )

    monkeypatch.setattr("mindroom.attachments.video._read_video", read)
    adapter = video_adapter(tmp_path, respond, "video-stop")
    request = ModelRequest(messages=[Message(role="user", videos=[Video(content=b"original")])], tools=(_LOOKUP,))
    if stop is None:
        with pytest.raises(ProviderError, match="returned private video input"):
            await complete(adapter, request)
        return
    events = [event async for event in adapter.stream(request)]
    [turn] = [event for event in events if isinstance(event, TurnCompleted)]
    assert turn.stop_reason == stop
    assert turn.raw_stop_reason is None
    assert turn.message.reasoning_content is None
    if terminal == "cutoff_tool":
        [call] = turn.message.tool_calls or []
        assert (call["call_id"], call["function"]["arguments"]) == ("call_lookup", "null")
    assert sample not in repr(events)


@pytest.mark.asyncio
async def test_summary_fork_cannot_read_the_live_requests_video(tmp_path: Path) -> None:
    """The summary can preserve the tool prefix but cannot acquire the live adapter's authority."""

    def respond(request: SentRequest) -> httpx.Response:
        body = json.loads(request.content)
        assert offered_video_ids(body) == []
        assert all(tool["type"] != "video_read" for tool in body.get("tools", []))
        return _reply([video_metadata_call("vid_0_0", "vmc_fork", "call_fork")], 1)

    request = compaction_fork_request(
        ModelRequest(messages=[Message(role="user", videos=[Video(content=b"original")])]),
        warm_only=False,
    )
    model = video_adapter(tmp_path, respond, "video-fork")
    with pytest.raises(ProviderError, match="invalid client video batch"):
        await complete(model, request)


@pytest.mark.asyncio
async def test_video_path_changed_after_dispatch_is_not_read(tmp_path: Path) -> None:
    """The path must still name the stamped source when its first call settles."""
    source = tmp_path / "source.mp4"
    source.write_bytes(b"original")
    calls: list[dict[str, Any]] = []

    def respond(request: SentRequest) -> httpx.Response:
        body = json.loads(request.content)
        if not calls:
            source.write_bytes(b"replacement with different size")
            (ref,) = offered_video_ids(body)
            calls.append(video_metadata_call(ref, "vmc_changed", "call_changed"))
            return _reply(calls, 1)
        [result] = [item for item in body["input"] if item.get("type") == "video_metadata_call_output"]
        assert result["output"] == "This video source is no longer available."
        return _reply([_answer("Source missing")], 2)

    model = video_adapter(tmp_path, respond, "video-stamp")
    request = ModelRequest(messages=[Message(role="user", videos=[Video(filepath=str(source))])])
    assert (await complete(model, request)).message.content == "Source missing"
