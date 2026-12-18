"""Judgment backends decide participation at the real gate, falling back to the reply model's own check."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.ai_policy import agent_ai_policy_scope, require_tags_allowed
from mindroom.attachments.storage import (
    AttachmentRecord,
    format_attachment_annotation,
    format_attachments_prompt,
    format_omitted_inline_files_note,
)
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.participation import ParticipationConfig
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.history.conversation_text import own_thread_message
from mindroom.history.interrupted_replay import render_stopped_attempt
from mindroom.history.summary_message import compaction_summary_message
from mindroom.hooks.enrichment import render_enrichment_block, render_transient_context
from mindroom.hooks.types import EnrichmentItem
from mindroom.judgment.observation import bind_judgment_observer
from mindroom.judgment.state import JudgmentMessage
from mindroom.judgment.typesafe import _PINNED_MODEL
from mindroom.llm.media import File, Image
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import MEDIA_FOLLOW_UP_TEXT, Message
from mindroom.model_defaults import OPENAI_DECISIONS_MODEL
from mindroom.participation import ParticipationDecision, ParticipationGate
from mindroom.participation_hook import participation_hook
from mindroom.participation_judgment import create_participation_decider
from mindroom.providers import registry as provider_registry
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_runner import _participation_for_request
from mindroom.response_sources import ResponseSources
from mindroom.tool_system.events import ToolTraceEntry
from tests.agent_loop.helpers import collect, context, spec
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.judgment_helpers import install_judgment_post
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_inputs import request_envelope
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.judgment.client import JudgmentClient
    from mindroom.judgment.observation import JudgmentSummary
    from mindroom.llm.runs import RunRecord
    from tests.fakes.scripted_model import ScriptStep

_RESPOND = '{"action":"respond","reason":"Useful help."}'


async def _fail_judge() -> None:
    msg = "Provider failed"
    raise RuntimeError(msg)


async def _cancel_judge() -> None:
    raise asyncio.CancelledError


def _response(probability: object = 0.9, *, model: str = _PINNED_MODEL) -> bytes:
    return json.dumps(
        {
            "model": model,
            "answers": {"participation": {"type": "noul", "noul": probability}},
            "usage": {"input_tokens": 100, "output_tokens": 1},
        },
    ).encode()


def _gate(
    tmp_path: Path,
    *,
    threshold: float | None = None,
    key: str = "test-secret",
    timeout: float = 1.5,
    backend: str = "typesafe",
) -> ParticipationGate:
    paths = replace(test_runtime_paths(tmp_path), process_env={"TYPESAFE_API_KEY": key})
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper"}},
            "models": {"cheap": {"provider": "openai", "id": "cheap"}},
            "judgments": {}
            if backend == "missing"
            else {
                "default": {"provider": "llm", "model": "cheap", "timeout_seconds": timeout}
                if backend == "llm"
                else {"provider": "typesafe", "timeout_seconds": timeout},
            },
        },
    )
    persist_entity_accounts(config, paths)
    participation = ParticipationConfig.model_validate(
        {
            "instructions": "Offer technical help.",
            **({"threshold": threshold} if threshold is not None else {}),
            **({"judgment": "disabled"} if backend == "disabled" else {}),
        },
    )
    return ParticipationGate(
        instructions=participation.instructions,
        decider=create_participation_decider(
            participation,
            config,
            paths,
            agent_name="helper",
        ),
    )


async def _reply(
    model: ScriptedModel,
    gate: ParticipationGate,
    messages: Sequence[Message],
    *,
    run_id: str = "run-1",
) -> RunRecord:
    """Run one reply under the gate and return its record."""
    _, record = await collect(
        run_agent(
            spec(model),
            list(messages),
            ctx=context(run_id=run_id),
            hooks=LoopHooks(before_request=(participation_hook(gate, model),)),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    return record


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("score", "threshold", "approved"),
    [(0.5, None, True), (0.49, None, False), (0.8, 0.8, True), (0.79, 0.8, False)],
)
async def test_typesafe_controls_real_gate_without_model_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score: float,
    threshold: float | None,
    approved: bool,
) -> None:
    """Threshold mistakes or a redundant in-model check change the delivered answer."""
    posted: list[dict[str, Any]] = []

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        assert _self._api_key == "test-secret"
        posted.append(json.loads(body))
        return _response(score)

    install_judgment_post(monkeypatch, post)
    model = ScriptedModel([answer("Useful answer"), answer("Useful answer")])
    gate = _gate(tmp_path, key=" \ttest-secret\n", threshold=threshold)
    messages = [
        Message(role="system", content="Private workspace instructions"),
        Message(
            role="user",
            content=render_transient_context(["Private memory and hook context"]),
            is_turn_context=True,
        ),
        Message(role="user", content="Can anyone explain this?"),
    ]

    observed: list[JudgmentSummary] = []
    with bind_judgment_observer(observed.append):
        for run_id in ("run-1", "run-2"):
            record = await asyncio.create_task(_reply(model, gate, messages, run_id=run_id))
            assert (record.content or "") == ("Useful answer" if approved else "")

    [summary] = observed
    assert (summary.question_id, summary.decision) == ("participation", approved)
    assert summary.threshold == (threshold if threshold is not None else 0.5)
    assert gate.approved is approved
    assert len(posted) == 1
    assert posted[0]["questions"]["participation"]["type"] == "noul"
    assert "Offer technical help." in json.dumps(posted[0])
    assert "Private workspace" not in json.dumps(posted[0])
    assert "Private memory" not in json.dumps(posted[0])
    assert len(model.requests) == (2 if approved else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "missing_key",
        "timeout",
        "transport",
        "invalid",
        "drift",
        "redacted",
        "oversized",
        "unicode",
    ],
)
async def test_typesafe_failure_uses_existing_model_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Provider failures and incomplete text must retain the current participation path."""
    posts: list[bytes] = []

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        posts.append(body)
        if failure == "timeout":
            await asyncio.Event().wait()
        if failure == "transport":
            message = "unavailable"
            raise httpx.ConnectError(message)
        if failure == "invalid":
            return _response(True)
        if failure == "drift":
            return _response(model="unexpected-version")
        return _response(0.0)

    install_judgment_post(monkeypatch, post)
    gate = _gate(tmp_path, key="" if failure == "missing_key" else "test-secret", timeout=0.01)
    content = {
        "redacted": "api_key=secret-value",
        "oversized": "x" * 20_000,
        "unicode": "\ud800",
    }.get(failure, "Any ideas?")
    messages = [Message(role="user", content=content)]
    model = ScriptedModel([answer(_RESPOND), answer("Useful answer")])

    record = await _reply(model, gate, messages)

    assert record.content == "Useful answer"
    assert gate.approved
    assert len(model.requests) == 2
    assert len(posts) == (1 if failure in {"timeout", "transport", "invalid", "drift"} else 0)


@pytest.mark.asyncio
async def test_typesafe_cancellation_does_not_fall_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled turn must not start another provider call or acquire approval."""

    async def post(_self: JudgmentClient, _body: bytes) -> bytes:
        raise asyncio.CancelledError

    install_judgment_post(monkeypatch, post)
    gate = _gate(tmp_path)
    model = ScriptedModel([answer("Should never be called")])
    with pytest.raises(asyncio.CancelledError):
        await _reply(model, gate, [Message(role="user", content="Any ideas?")])
    assert gate.decision is None
    assert model.requests == []


@pytest.mark.asyncio
async def test_typesafe_drops_prompt_metadata_and_preserves_speaker_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sending raw Matrix metadata would expose stable IDs and display names unnecessarily."""
    posted: list[dict[str, Any]] = []

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        posted.append(json.loads(body))
        return _response(0.0)

    install_judgment_post(monkeypatch, post)
    gate = _gate(tmp_path)
    model = ScriptedModel([answer("Should not run")])
    messages = [
        Message(
            role="user",
            content='<msg event_id="$a" from="@alice:example.org" display_name="Alice"><![CDATA[Question?]]></msg>',
        ),
        Message(role="user", content='<msg event_id="$b" from="@bob:example.org"><![CDATA[Answer.]]></msg>'),
        Message(role="user", content='<msg event_id="$c" from="@alice:example.org"><![CDATA[Thanks.]]></msg>'),
    ]

    await _reply(model, gate, messages)

    wire = json.dumps(posted[0])
    assert not any(value in wire for value in ("@alice", "@bob", "Alice", "$a", "$b", "$c"))
    texts = [message["text"] for message in posted[0]["state"]["conversation"]]
    assert texts == [
        '<msg from="speaker_1"><![CDATA[Question?]]></msg>',
        '<msg from="speaker_2"><![CDATA[Answer.]]></msg>',
        '<msg from="speaker_1"><![CDATA[Thanks.]]></msg>',
    ]
    assert model.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("score", "requests"), [(0.95, 1), (0.05, 0), (None, 1)])
async def test_typesafe_decides_before_any_provider_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score: float | None,
    requests: int,
) -> None:
    """An approved reply reaches the provider with its tools selectable, and a refused one never does.

    An abstention falls back to the model's own decision, which an ordinary answer fails.
    """

    async def post(_self: JudgmentClient, _body: bytes) -> bytes:
        return _response(score)

    install_judgment_post(monkeypatch, post)
    gate = _gate(tmp_path)
    model = ScriptedModel([answer("Useful answer")])

    record = await _reply(model, gate, [Message(role="user", content="Any ideas?")])

    assert (record.content or "") == ("Useful answer" if score == 0.95 else "")
    assert gate.approved is (score == 0.95)
    assert len(model.requests) == requests
    if score == 0.95:
        assert model.requests[0].tool_choice is None


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [False, True])
async def test_dedicated_llm_uses_same_gate_without_calling_reply_model_for_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved: bool,
) -> None:
    """Changing the judge backend must preserve visible behavior and isolate the reply model."""
    judge = ScriptedModel([answer(json.dumps({"decision": approved}))])
    selected: list[str] = []

    def load(_config: Config, _paths: object, model_name: str, **_kwargs: object) -> ScriptedModel:
        selected.append(model_name)
        return judge

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", load)
    reply = ScriptedModel([answer("Useful answer")])
    gate = _gate(tmp_path, backend="llm", key="")
    messages = [Message(role="system", content="Private system prompt"), Message(role="user", content="Any ideas?")]

    with capture_logs() as logs:
        record = await _reply(reply, gate, messages)

    [evaluated] = [entry for entry in logs if entry["event"] == "Judgment evaluated"]
    assert evaluated["threshold"] is None
    assert (record.content or "") == ("Useful answer" if approved else "")
    assert gate.approved is approved
    assert selected == ["cheap"]
    assert len(judge.requests) == 1
    assert len(reply.requests) == int(approved)
    request = judge.requests[0]
    assert not request.tools
    assert request.tool_choice == "none"
    assert "Private system prompt" not in str(request.messages)
    assert "Offer technical help." in str(request.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["model-id", "remove-backend", "remove-agent", "disable", "narrow-caps", "initially-unconfigured"],
)
async def test_configured_participation_judge_uses_live_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A gate with a config provider resolves its judge at decision time, even if initially unconfigured."""
    paths = test_runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper", "participation": {}}},
            "models": {"cheap": {"provider": "synthetic", "id": "old-judge", "tags": ["cloud"]}},
            "judgments": {"default": {"provider": "llm", "model": "cheap"}},
        },
    )
    persist_entity_accounts(config, paths)
    reloaded = config.model_copy(deep=True)
    reloaded.models["cheap"].id = "new-judge"
    reloaded.agents["helper"].display_name = "Reloaded Helper"
    if change == "remove-backend":
        reloaded.judgments.clear()
    elif change == "remove-agent":
        del reloaded.agents["helper"]
    elif change == "disable":
        reloaded.agents["helper"].participation = ParticipationConfig(enabled=False)
    elif change == "narrow-caps":
        reloaded.agents["helper"].allow_ai_tags = ["local"]
    elif change == "initially-unconfigured":
        config.judgments.clear()
    current = config
    judge = ScriptedModel([answer('{"decision": true}')])
    build = Mock(return_value=judge)
    monkeypatch.setattr(provider_registry, "_build_adapter", build)
    with agent_ai_policy_scope(config, "helper"):
        decide = create_participation_decider(
            ParticipationConfig(),
            config,
            paths,
            agent_name="helper",
            config_provider=lambda: current,
        )
    current = reloaded

    assert decide is not None
    outcome = await decide((JudgmentMessage("user", "Any ideas?"),))
    if change in {"model-id", "initially-unconfigured", "remove-agent"}:
        assert isinstance(outcome, ParticipationDecision)
        assert outcome.action == "respond"
        [adapter_call] = build.call_args_list
        assert adapter_call.args[0].id == "new-judge"
        assert len(judge.requests) == 1
        display_name = "Helper" if change == "remove-agent" else "Reloaded Helper"
        assert f"The assistant is {display_name}." in str(judge.requests[0].messages)
    else:
        expected = {
            "disable": ParticipationDecision(action="error", reason="participation_disabled"),
            "narrow-caps": "policy_blocked",
            "remove-backend": "no_judgment_backend",
        }
        assert outcome == expected[change]
        build.assert_not_called()
        assert not judge.requests


@pytest.mark.asyncio
async def test_participation_judge_uses_live_alias_threshold_and_instructions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The effective participation settings are resolved again, including inherited defaults."""
    paths = replace(test_runtime_paths(tmp_path), process_env={"TYPESAFE_API_KEY": "test-secret"})
    initial = ParticipationConfig(judgment="disabled", threshold=0.5, instructions="Old guidance.")
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper"}},
            "defaults": {"participation": initial},
            "judgments": {"strict": {"provider": "typesafe"}},
        },
    )
    persist_entity_accounts(config, paths)
    current = config
    decider = create_participation_decider(initial, config, paths, agent_name="helper", config_provider=lambda: current)
    assert decider is not None

    async def post(_client: JudgmentClient, body: bytes) -> bytes:
        assert b"Live guidance." in body
        assert b"Old guidance." not in body
        return _response(0.75)

    install_judgment_post(monkeypatch, post)
    current = config.model_copy(deep=True)
    current.defaults.participation = ParticipationConfig(
        judgment="strict",
        threshold=0.8,
        instructions="Live guidance.",
    )
    outcome = await decider((JudgmentMessage("user", "Any ideas?"),))
    assert outcome == ParticipationDecision(action="stay_silent", reason="judgment_backend=typesafe;decision=False")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turn",
    [
        answer('{"decision": null}'),
        answer('{"decision": "yes"}'),
        calls(tool_call("unsafe", "call"), content='{"decision": true}'),
        [Await(_fail_judge)],
    ],
)
async def test_dedicated_llm_abstention_uses_existing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turn: list[ScriptStep],
) -> None:
    """Both explicit abstention and judge failures preserve the existing fallback policy."""
    judge = ScriptedModel([turn])
    install_model_providers(monkeypatch, {"cheap": judge})
    reply = ScriptedModel([answer(_RESPOND), answer("Useful answer")])
    gate = _gate(tmp_path, backend="llm")

    record = await _reply(reply, gate, [Message(role="user", content="Any ideas?")])

    assert record.content == "Useful answer"
    assert gate.approved
    assert len(judge.requests) == 1
    assert len(reply.requests) == 2


@pytest.mark.asyncio
async def test_dedicated_llm_cancellation_does_not_start_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation has the same unsettled outcome for either backend."""
    judge = ScriptedModel([[Await(_cancel_judge)]])
    install_model_providers(monkeypatch, {"cheap": judge})
    reply = ScriptedModel([answer("Must not run")])
    gate = _gate(tmp_path, backend="llm")
    with pytest.raises(asyncio.CancelledError):
        await _reply(reply, gate, [Message(role="user", content="Any ideas?")])
    assert gate.decision is None
    assert reply.requests == []


_AGENTS = {"helper": {"display_name": "Helper"}, "scout": {"display_name": "Scout"}}


def _decisions_body(probability: float) -> bytes:
    return json.dumps(
        {
            "model": OPENAI_DECISIONS_MODEL,
            "answers": [{"type": "predicate", "name": "participation", "probability": probability}],
            "usage": {"input_tokens": 100, "output_tokens": 1},
        },
    ).encode()


def _decisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
    *,
    ai_policy: AIPolicyConfig | None = None,
) -> tuple[ParticipationGate, dict[str, str], list[dict[str, Any]]]:
    """Return a gate judged by OpenAI Decisions, the agents' Matrix IDs, and the request bodies it posts."""
    paths = test_runtime_paths(tmp_path)
    get_runtime_shared_credentials_manager(paths).save_credentials("openai", {"api_key": "test-openai-key"})
    config = Config.model_validate(
        {
            "agents": _AGENTS,
            "models": {"default": {"provider": "openai", "id": "reply"}},
            "judgments": {"decisions": {"provider": "openai_decisions", "tags": ["judge"]}},
            "ai_policy": ai_policy,
        },
    )
    ids = {name: matrix_id.full_id for name, matrix_id in entity_ids(config, paths).items()}
    posted: list[dict[str, Any]] = []

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        posted.append(json.loads(body))
        return _decisions_body(probability)

    install_judgment_post(monkeypatch, post)
    participation = ParticipationConfig.model_validate(
        {"instructions": "Offer technical help.", "judgment": "decisions"},
    )
    decider = create_participation_decider(participation, config, paths, agent_name="helper")
    return ParticipationGate(instructions=participation.instructions, decider=decider), ids, posted


def _msg(sender: str, body: str, *, event_id: str = "$e") -> str:
    return f'<msg event_id="{event_id}" from="{sender}" display_name="Private Name"><![CDATA[{body}]]></msg>'


def _record(attachment_id: str, kind: str, filename: str) -> AttachmentRecord:
    return AttachmentRecord(
        attachment_id,
        Path(f"/private/{filename}"),
        kind,  # type: ignore[arg-type]
        filename=filename,
        sender="@alice:example.org",
        source_event_id="$file",
    )


def _busy_thread(ids: dict[str, str]) -> list[Message]:
    """A shared thread where the agent used tools, another agent spoke, and people sent files."""
    image = format_attachment_annotation([_record("att_image", "image", "salary-review.png")])
    current = format_attachments_prompt([_record("att_file", "file", "divorce-contract.pdf")])
    return [
        Message(role="user", content=_msg("@alice:example.org", "Can someone check the nightly build?")),
        Message(
            role="assistant",
            content="Checking.",
            tool_calls=[tool_call("shell", "call-1", command="cat /etc/SECRET_ARGUMENT")],
        ),
        Message(role="tool", content="SECRET_TOOL_RESULT", tool_call_id="call-1", tool_name="shell"),
        Message(role="assistant", content="The build passes. Send a screenshot if it fails again."),
        Message(role="user", content=_msg(ids["scout"], "I saw the same failure yesterday.")),
        Message(role="user", content=_msg("@bob:example.org", f"Here is mine.\n{image}")),
        Message(
            role="assistant",
            content="",
            tool_calls=[tool_call("web_search", "call-2", query="SECRET_QUERY")],
            images=[Image(content=b"SECRET_IMAGE_BYTES")],
        ),
        Message(role="tool", content="SECRET_SEARCH_RESULT", tool_call_id="call-2", tool_name="web_search"),
        Message(
            role="user",
            content=f"Current message:\n{_msg('@alice:example.org', f'Thanks, Bob, that is the one.\n\n{current}')}",
            files=[File(content=b"SECRET_FILE_CONTENT", filename="divorce-contract.pdf")],
        ),
    ]


@pytest.mark.asyncio
async def test_decisions_judge_reads_tool_calls_and_files_as_placeholders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A busy thread reaches the decisions judge with tool names and file kinds, never arguments, results or files."""
    gate, ids, posted = _decisions(tmp_path, monkeypatch, 0.05)
    model = ScriptedModel([answer("Must not run")])

    with capture_logs() as logs:
        record = await _reply(model, gate, _busy_thread(ids))

    assert (record.content or "") == ""
    assert gate.is_declined
    assert model.requests == []
    assert len(posted) == 1
    wire = json.dumps(posted[0])
    for private in (
        "SECRET",
        "salary-review",
        "divorce-contract",
        "att_image",
        "att_file",
        "/private",
        "@alice",
        "@bob",
        ids["scout"],
        "Private Name",
        "$e",
    ):
        assert private not in wire
    assert [message["content"] for message in posted[0]["input"]] == [
        'user: <msg from="speaker_1"><![CDATA[Can someone check the nightly build?]]></msg>',
        "assistant: Checking.\n[used tools: shell]\nThe build passes. Send a screenshot if it fails again.",
        'user: <msg from="agent_1"><![CDATA[I saw the same failure yesterday.]]></msg>',
        'user: <msg from="speaker_2"><![CDATA[Here is mine.\n[sent an image]]]></msg>',
        "assistant: [sent an image]\n[used tools: web_search]",
        'user: Current message:\n<msg from="speaker_1"><![CDATA[Thanks, Bob, that is the one.\n\n[sent a file]]]></msg>',
    ]
    assert "Helper" in posted[0]["questions"][0]["instructions"]
    assert [entry["judge"] for entry in logs if entry["event"] == "Participation judged"] == ["decisions"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "body", "placeholder"),
    [
        ("user", "{name}", "[sent a file]"),
        ("user", "[2026-11-12 05:54 UTC] {name}", "[sent a file]"),
        ("user", "Here it is.\n{name}", "[sent a file]"),
        ("assistant", "\n\n{name}", "[sent a file]"),
        ("assistant", "\n\n[audio message: {name}]", "[sent audio]"),
    ],
)
@pytest.mark.parametrize("name", ['tax "return" 2026.pdf', "tax return [2026]", "tax &amp; return & review.txt"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["legacy", "wrapped"])
async def test_an_uncaptioned_file_reaches_the_judge_without_its_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    body: str,
    placeholder: str,
    name: str,
    wrapped: bool,
) -> None:
    """Context stored without a media msgtype gives an uncaptioned file its name as body, which must not reach the judge."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    kind = "audio" if "audio" in placeholder else "file"
    annotation = format_attachment_annotation([_record("att_file", kind, name)])
    assert annotation is not None
    if wrapped:
        annotation = render_enrichment_block([EnrichmentItem(key="attachments", text=annotation, persist=False)])
    text = f"{body.format(name=name)}\n{annotation}"
    messages = [
        Message(role="user", content=_msg("@alice:example.org", "Who has the latest copy?")),
        Message(role=role, content=_msg("@bob:example.org", text) if role == "user" else text),
        Message(role="user", content=_msg("@alice:example.org", "Thanks!")),
    ]
    model = ScriptedModel([answer("Useful answer")])

    await _reply(model, gate, messages)

    wire = json.dumps(posted[0])
    assert "tax" not in wire
    assert "return" not in wire
    if role == "user":
        expected = f"Here it is.\n{placeholder}" if "Here it is." in body else placeholder
        assert posted[0]["input"][1]["content"] == f'user: <msg from="speaker_2"><![CDATA[{expected}]]></msg>'
    else:
        assert posted[0]["input"][1]["content"] == f"assistant: \n\n{placeholder}"


@pytest.mark.parametrize("wrapped", [False, True], ids=["legacy", "wrapped"])
@pytest.mark.asyncio
async def test_a_caption_that_names_its_file_reaches_the_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrapped: bool,
) -> None:
    """A caption is what its sender wrote, even when it names the file, and it says who is addressed."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    annotation = format_attachment_annotation([_record("att_file", "file", "sales & returns.pdf")])
    assert annotation is not None
    if wrapped:
        annotation = render_enrichment_block([EnrichmentItem(key="attachments", text=annotation, persist=False)])
    messages = [
        Message(
            role="user",
            content=_msg("@bob:example.org", f"Alice, please review sales & returns.pdf\n{annotation}"),
        ),
        Message(role="user", content=_msg("@alice:example.org", "Can you take a look now?")),
    ]
    model = ScriptedModel([answer("Useful answer")])

    await _reply(model, gate, messages)

    assert posted[0]["input"][0]["content"] == (
        'user: <msg from="speaker_1"><![CDATA[Alice, please review sales & returns.pdf\n[sent a file]]]></msg>'
    )


@pytest.mark.asyncio
async def test_a_media_message_reaches_the_judge_as_its_kind_whatever_its_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A media event with no attachment record keeps its file name as body; the judge reads only its kind."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    messages = [
        Message(
            role="user",
            content=_msg("@bob:example.org", "tax-return-2026.pdf"),
            meta=MessageMeta(media_msgtype="m.file"),
        ),
        Message(
            role="assistant",
            content="\n\n[audio message: voice-note.ogg]",
            meta=MessageMeta(media_msgtype="m.audio"),
        ),
        Message(role="user", content=_msg("@alice:example.org", "Got it, thanks.")),
    ]
    model = ScriptedModel([answer("Useful answer")])

    await _reply(model, gate, messages)

    assert [message["content"] for message in posted[0]["input"]] == [
        'user: <msg from="speaker_1"><![CDATA[[sent a file]]]></msg>',
        "assistant: [sent audio]",
        'user: <msg from="speaker_2"><![CDATA[Got it, thanks.]]></msg>',
    ]


@pytest.mark.asyncio
async def test_the_agents_own_thread_messages_reach_the_judge_as_the_assistant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reply model reads the agent's earlier thread messages as tagged messages; the judge hears the assistant."""
    gate, ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    messages = [
        Message(role="user", content=_msg("@alice:example.org", "Can you render the mockup?")),
        own_thread_message(_msg(ids["helper"], "Here is the mockup.", event_id="$sent-1")),
        own_thread_message(_msg(ids["helper"], "mockup.png", event_id="$sent-2"), media_msgtype="m.image"),
        Message(role="user", content=_msg("@alice:example.org", "Thanks, that is the one.")),
    ]
    model = ScriptedModel([answer("Useful answer")])

    await _reply(model, gate, messages)

    assert [message["content"] for message in posted[0]["input"]] == [
        'user: <msg from="speaker_1"><![CDATA[Can you render the mockup?]]></msg>',
        "assistant: Here is the mockup.\n[sent an image]",
        'user: <msg from="speaker_1"><![CDATA[Thanks, that is the one.]]></msg>',
    ]


@pytest.mark.asyncio
async def test_a_long_tool_loop_does_not_push_people_out_of_the_judge_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One reply's tool calls reach the judge as one agent message, so the request it answers stays in view."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    loop: list[Message] = []
    for index in range(7):
        loop.append(Message(role="assistant", content="", tool_calls=[tool_call("shell", f"call-{index}")]))
        loop.append(Message(role="tool", content="SECRET_RESULT", tool_call_id=f"call-{index}", tool_name="shell"))
    loop.append(Message(role="user", content=MEDIA_FOLLOW_UP_TEXT, images=[Image(content=b"SECRET_IMAGE")]))
    messages = [
        Message(role="user", content=_msg("@alice:example.org", "Helper, audit prod and staging.")),
        *loop,
        Message(role="assistant", content="Prod is fine."),
        Message(role="user", content=_msg("@bob:example.org", "What about the other one?")),
    ]
    model = ScriptedModel([answer("Useful answer")])

    await _reply(model, gate, messages)

    assert [message["content"] for message in posted[0]["input"]] == [
        'user: <msg from="speaker_1"><![CDATA[Helper, audit prod and staging.]]></msg>',
        "assistant: " + "\n".join(["[used tools: shell]"] * 7) + "\nProd is fine.",
        'user: <msg from="speaker_2"><![CDATA[What about the other one?]]></msg>',
    ]


@pytest.mark.asyncio
async def test_interrupted_tool_context_and_summaries_reach_the_judge_without_tool_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted reply quotes its tool calls and a summary retells them; the judge reads only the tool names."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    tool = ToolTraceEntry(
        "tool_call_completed",
        "read_file",
        args_preview='{"path": "SECRET_PATH"}',
        result_preview="SECRET_RESULT",
    )
    stopped = render_stopped_attempt(partial_text="Reading it now.", completed_tools=[tool], interrupted_tools=[])
    messages = [
        compaction_summary_message("Earlier the agent read SECRET_SUMMARY.", run_local=False),
        Message(role="assistant", content=stopped),
        Message(role="user", content=_msg("@alice:example.org", "Did that finish?")),
    ]
    model = ScriptedModel([answer("Useful answer")])

    record = await _reply(model, gate, messages)

    assert record.content == "Useful answer"
    assert "SECRET" not in json.dumps(posted[0])
    assert [message["content"] for message in posted[0]["input"]] == [
        "assistant: Reading it now.\n\n(turn stopped before completion; 1 tool call(s) had finished)\n\n[used tools: read_file]",
        'user: <msg from="speaker_1"><![CDATA[Did that finish?]]></msg>',
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("history", ["summary_only", "older_reply", "runtime_followups"])
async def test_compaction_without_a_new_assistant_reply_falls_back_to_the_reply_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    history: str,
) -> None:
    """Without a reply after the summary, the external judge cannot see what the assistant already said."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.05)
    summary = compaction_summary_message("The assistant found the handbook.", run_local=False)
    messages = [summary]
    if history == "older_reply":
        messages.insert(0, Message(role="assistant", content="I can look for it."))
    if history == "runtime_followups":
        messages.extend(
            [
                Message(role="user", content="Check the job status.", meta=MessageMeta(runtime_event="wake")),
                Message(role="user", content=MEDIA_FOLLOW_UP_TEXT, images=[Image(content=b"mockup")]),
            ],
        )
    else:
        messages.append(Message(role="user", content=_msg("@alice:example.org", "Where did you find it?")))
    model = ScriptedModel([answer(_RESPOND), answer("On the wiki.")])

    with capture_logs() as logs:
        record = await _reply(model, gate, messages)

    assert posted == []
    assert record.content == "On the wiki."
    assert len(model.requests) == 2
    assert model.requests[0].tool_choice == "none"
    assert any(message.content == summary.content for message in model.requests[0].messages)
    judged = [entry for entry in logs if entry["event"] == "Participation judged"]
    assert [(entry["judge"], entry["fallback"]) for entry in judged] == [("reply_model", "compacted_history")]


@pytest.mark.asyncio
@pytest.mark.parametrize("instructions", ["Use the current edition.", "", None], ids=["updated", "cleared", "disabled"])
async def test_compacted_participation_uses_reloaded_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instructions: str | None,
) -> None:
    """An admitted gate picks up edited guidance or an opt-out before making any judgment request."""
    old_guidance = "Use the printed edition."
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper", "participation": {"instructions": old_guidance}}},
            "models": {"cheap": {"provider": "openai", "id": "cheap"}},
            "judgments": {"default": {"provider": "llm", "model": "cheap"}},
        },
    )
    paths = test_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    envelope = request_envelope(agent_name="helper", thread_id="$thread", prompt="Where is the handbook?")
    request = ResponseRequest(
        thread_history=(),
        prompt=envelope.body,
        response_envelope=envelope,
        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
        participation=config.agents["helper"].participation,
    )
    current = config
    gate = _participation_for_request(request, config, paths, config_provider=lambda: current)
    assert gate is not None
    assert gate.decider is not None
    current = config.model_copy(deep=True)
    current.agents["helper"].participation = ParticipationConfig(
        enabled=instructions is not None,
        instructions=instructions or "",
    )
    judge = ScriptedModel([answer('{"decision": true}')])
    install_model_providers(monkeypatch, {"cheap": judge})
    model = ScriptedModel([answer(_RESPOND), answer("On the wiki.")])
    messages = [
        compaction_summary_message("The assistant checked the handbook.", run_local=False),
        Message(role="user", content=_msg("@alice:example.org", envelope.body)),
    ]

    record = await _reply(model, gate, messages)

    assert judge.requests == []
    if instructions is None:
        assert not record.content
        assert gate.decision == ParticipationDecision(action="error", reason="participation_disabled")
        assert model.requests == []
    else:
        assert record.content == "On the wiki."
        decision_request, _reply_request = model.requests
        assert decision_request.tool_choice == "none"
        prompt = str(decision_request.messages[-1].content)
        assert old_guidance not in prompt
        if instructions:
            assert f"Agent participation guidance:\n{instructions}" in prompt
        else:
            assert "Agent participation guidance:" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed_judgment_tags", "reply_failure"),
    [(["reply", "judge"], "decision_failed"), (["judge"], "policy_blocked"), ([], "policy_blocked")],
    ids=["provider-rejected", "reply-model-denied", "both-denied"],
)
async def test_compaction_can_retry_a_failed_check_with_the_external_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed_judgment_tags: list[str],
    reply_failure: str,
) -> None:
    """The external judge enforces its own judgment allowlist after either kind of reply-model failure."""
    policy = AIPolicyConfig(default=["reply"], purposes={"judgment": allowed_judgment_tags})
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9, ai_policy=policy)

    async def reject_check() -> None:
        require_tags_allowed(policy, purpose="judgment", destination="models.default", tags={"reply"})
        msg = "This provider does not support tool_choice=none."
        raise ValueError(msg)

    summary = "The assistant found a copy of the handbook."
    messages = [
        Message(role="assistant", content="I'll look for a copy."),
        compaction_summary_message(summary, run_local=False),
        Message(role="user", content=_msg("@alice:example.org", "Where did you find it?")),
    ]
    model = ScriptedModel([[Await(reject_check)], answer("On the wiki.")])

    with capture_logs() as logs:
        record = await _reply(model, gate, messages)

    assert model.requests[0].tool_choice == "none"
    judged = [(entry["judge"], entry["fallback"]) for entry in logs if entry["event"] == "Participation judged"]
    if "judge" not in allowed_judgment_tags:
        assert not record.content
        assert gate.decision == ParticipationDecision(action="error", reason="policy_blocked")
        assert len(model.requests) == 1
        assert posted == []
        assert judged == [("reply_model", "compacted_history")]
        assert [entry["failure"] for entry in logs if entry["event"] == "Judgment evaluated"] == ["policy_blocked"]
    else:
        assert record.content == "On the wiki."
        assert gate.decision == ParticipationDecision(
            action="respond",
            reason="judgment_backend=openai_decisions;decision=True",
        )
        assert len(model.requests) == 2
        [wire] = posted
        assert summary not in json.dumps(wire)
        assert [message["content"] for message in wire["input"]] == [
            'user: <msg from="speaker_1"><![CDATA[Where did you find it?]]></msg>',
        ]
        assert judged == [("reply_model", "compacted_history"), ("decisions", reply_failure)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "fallback"),
    [
        (None, "compacted_history"),
        ([{"type": "text", "text": "Can you find it?"}], "unreadable_content"),
        ("Please check [Inline file attachment omitted] handbook.pdf", "unreadable_reference"),
    ],
)
async def test_compaction_does_not_retry_with_empty_or_unreadable_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str | list[dict[str, str]] | None,
    fallback: str,
) -> None:
    """Without readable conversation after compaction, a failed reply-model check is final."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    messages = [
        Message(role="assistant", content="I'll look for the handbook."),
        compaction_summary_message("The assistant started looking.", run_local=False),
    ]
    if content is not None:
        messages.append(Message(role="user", content=content))

    with capture_logs() as logs:
        record = await _reply(ScriptedModel([[Await(_fail_judge)]]), gate, messages)

    assert not record.content
    assert gate.decision == ParticipationDecision(action="error", reason="decision_failed")
    assert posted == []
    judged = [(entry["judge"], entry["fallback"]) for entry in logs if entry["event"] == "Participation judged"]
    assert judged == [("reply_model", fallback)]


@pytest.mark.asyncio
@pytest.mark.parametrize("tagged", [False, True], ids=["assistant", "own-thread-reply"])
async def test_external_judgment_resumes_once_the_assistant_replies_after_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tagged: bool,
) -> None:
    """Both normal and tagged assistant replies restore external judgment without leaking the summary."""
    gate, ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    body = "The handbook is on the wiki."
    messages = [
        compaction_summary_message("Earlier the assistant looked for the handbook.", run_local=False),
        own_thread_message(_msg(ids["helper"], body)) if tagged else Message(role="assistant", content=body),
        Message(role="user", content=_msg("@bob:example.org", "Which section covers travel?")),
    ]
    model = ScriptedModel([answer("See the travel section.")])

    record = await _reply(model, gate, messages)

    assert record.content == "See the travel section."
    assert len(model.requests) == len(posted) == 1
    assert "Earlier the assistant looked for the handbook." not in json.dumps(posted[0])
    assert [message["content"] for message in posted[0]["input"]] == [
        f"assistant: {body}",
        'user: <msg from="speaker_1"><![CDATA[Which section covers travel?]]></msg>',
    ]


@pytest.mark.asyncio
async def test_people_talking_after_a_tool_reply_reach_the_judge_as_people(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The judge sees who speaks, that the agent used tools, and the newest message in full, so it can stay silent."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.1)
    newest = "Lunch at noon? " + "We can talk about the trip. " * 100
    messages = [
        Message(role="user", content=_msg("@alice:example.org", "Helper, what's the weather in Paris?")),
        Message(role="assistant", content="", tool_calls=[tool_call("weather", "call-1", city="Paris")]),
        Message(role="tool", content="18C", tool_call_id="call-1", tool_name="weather"),
        Message(role="assistant", content="It is 18C and sunny in Paris. " * 200),
        Message(role="user", content=_msg("@bob:example.org", "Nice, see you there.")),
        Message(role="user", content=f"Current message:\n{_msg('@alice:example.org', newest)}"),
    ]
    model = ScriptedModel([answer("Must not run")])

    await _reply(model, gate, messages)

    assert gate.is_declined
    assert model.requests == []
    contents = [message["content"] for message in posted[0]["input"]]
    assert contents[0] == 'user: <msg from="speaker_1"><![CDATA[Helper, what\'s the weather in Paris?]]></msg>'
    # The agent's own long reply is shortened to its start and end, and the newest message arrives whole.
    assert contents[1].startswith("assistant: [used tools: weather]\nIt is 18C")
    assert "characters omitted" in contents[1]
    assert contents[2:] == [
        'user: <msg from="speaker_2"><![CDATA[Nice, see you there.]]></msg>',
        f'user: Current message:\n<msg from="speaker_1"><![CDATA[{newest}]]></msg>',
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["text", "tool_name", "sender"])
async def test_credential_like_content_falls_back_to_the_reply_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    """Anything credential-like, including a placeholder's tool name or a sender, keeps the reply model's judgment."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    secret = "sk-proj-" + "a1B2c3D4e5" * 4
    sender = f"@{secret}:example.org" if where == "sender" else "@alice:example.org"
    messages = [
        Message(
            role="assistant",
            content="Done.",
            tool_calls=[tool_call(secret if where == "tool_name" else "shell", "call-1")],
        ),
        Message(role="user", content=_msg(sender, f"Try {secret}" if where == "text" else "Any ideas?")),
    ]
    model = ScriptedModel([answer(_RESPOND), answer("Useful answer")])

    with capture_logs() as logs:
        record = await _reply(model, gate, messages)

    assert record.content == "Useful answer"
    assert posted == []
    assert len(model.requests) == 2
    judged = [entry for entry in logs if entry["event"] == "Participation judged"]
    assert [(entry["judge"], entry["fallback"]) for entry in judged] == [("reply_model", "essential_input_redacted")]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["missing", "disabled"])
async def test_without_a_judgment_backend_the_reply_model_judges(tmp_path: Path, backend: str) -> None:
    """No backend keeps the reply model's decision and logs it."""
    gate = _gate(tmp_path, backend=backend)
    assert gate.decider is None
    model = ScriptedModel([answer(_RESPOND), answer("Useful answer")])

    with capture_logs() as logs:
        record = await _reply(model, gate, [Message(role="user", content="Any ideas?")])

    assert record.content == "Useful answer"
    judged = [entry for entry in logs if entry["event"] == "Participation judged"]
    assert [(entry["judge"], entry["fallback"]) for entry in judged] == [("reply_model", "no_judgment_backend")]


@pytest.mark.asyncio
async def test_omitted_inline_file_notes_reach_the_judge_without_names_or_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitted inline-file notes scrub filenames and attachment IDs on both replayed and current turns."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    replayed_listing = format_attachments_prompt([_record("att_file1", "file", "export.json")])
    replayed_note = format_omitted_inline_files_note(
        [File(id="att_file1", content=b"x" * 2_000_000, filename="export.json")],
    )
    current_note_with_id = format_omitted_inline_files_note(
        [File(id="att_file2", content=b"y" * 2_000_000, filename="quarterly-report.pdf")],
    )
    current_note_without_id = format_omitted_inline_files_note(
        [File(content=b"z" * 2_000_000, filename="notes.csv")],
    )
    messages = [
        Message(
            role="user",
            content=(
                f"Current message:\n{_msg('@alice:example.org', f'Check this first.\n\n{replayed_listing}')}"
                f"\n\n{replayed_note}"
            ),
        ),
        Message(role="assistant", content="Tell me which section you need."),
        Message(
            role="user",
            content=f"{_msg('@bob:example.org', 'Also sent another copy.')}\n\n{current_note_with_id}",
        ),
        Message(role="assistant", content="Got it."),
        Message(
            role="user",
            content=f"Current message:\n{_msg('@alice:example.org', 'And here are the notes.')}\n\n{current_note_without_id}",
            files=[File(content=b"short summary", filename="summary.txt")],
        ),
    ]
    model = ScriptedModel([answer("Useful answer")])

    record = await _reply(model, gate, messages)

    assert record.content == "Useful answer"
    assert len(posted) == 1
    wire = json.dumps(posted[0])
    for private in (
        "export.json",
        "quarterly-report.pdf",
        "notes.csv",
        "summary.txt",
        "att_file1",
        "att_file2",
        "Inline file attachment omitted",
        "Omitted files",
        'attachment(action="get"',
    ):
        assert private not in wire
    assert [message["content"] for message in posted[0]["input"]] == [
        'user: Current message:\n<msg from="speaker_1"><![CDATA[Check this first.\n\n[sent a file]]]></msg>',
        "assistant: Tell me which section you need.",
        'user: <msg from="speaker_2"><![CDATA[Also sent another copy.]]></msg>\n\n[sent a file]',
        "assistant: Got it.",
        'user: Current message:\n<msg from="speaker_1"><![CDATA[And here are the notes.]]></msg>\n\n[sent a file]',
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed_note",
    [
        "[Inline file attachment omitted]\nOmitted files: audit.csv (att_leak, 2.0 MiB).",
        "Please check [Inline file attachment omitted] audit.csv",
        "[Inline file attachment omitted]\nOmitted files: audit.csv.\nUnexpected guidance line.",
    ],
)
async def test_malformed_omitted_inline_file_heading_falls_back_to_reply_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    malformed_note: str,
) -> None:
    """Any leftover or malformed inline-file omission heading fails closed to the reply model."""
    gate, _ids, posted = _decisions(tmp_path, monkeypatch, 0.9)
    messages = [
        Message(role="user", content=f"{_msg('@alice:example.org', 'Can you look?')}\n\n{malformed_note}"),
    ]
    model = ScriptedModel([answer(_RESPOND), answer("Useful answer")])

    with capture_logs() as logs:
        record = await _reply(model, gate, messages)

    assert record.content == "Useful answer"
    assert posted == []
    assert len(model.requests) == 2
    judged = [entry for entry in logs if entry["event"] == "Participation judged"]
    assert [(entry["judge"], entry["fallback"]) for entry in judged] == [("reply_model", "unreadable_reference")]
