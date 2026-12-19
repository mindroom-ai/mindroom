"""Router judgments preserve candidate scope and the legacy fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom import routing, routing_judgment
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.judgment_resolution import router_judgment
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ReasoningConfig, RouterConfig
from mindroom.constants import ROUTER_AGENT_NAME, SOURCE_KIND_KEY, TEAM_MEMBERS_CONTENT_KEY
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.judgment.observation import bind_judgment_observer
from mindroom.judgment.typesafe import _PINNED_MODEL
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix_content_keys import THREAD_SUMMARY_CONTENT_KEY
from mindroom.providers import registry
from mindroom.routing_judgment import ResponderSelection, judge_thread_responder
from mindroom.thread_models import set_thread_model_override
from mindroom.thread_utils import get_last_thread_responder
from mindroom.tool_system.events import ToolTraceEntry, build_tool_trace_content
from tests.ai_policy_helpers import forbid_outbound_network as forbid_outbound_network  # noqa: PLC0414 - pytest fixture
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.judgment_helpers import install_judgment_post
from tests.room_settings_helpers import set_room_model_override
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.turn_mocks import install_model_providers, make_visible_message

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.judgment.client import JudgmentClient
    from mindroom.llm.provider import ModelRequest, StreamEvent


def _config(judgment: dict | None = None, *, threshold: float = 0.8) -> Config:
    return Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test"}},
            "agents": {
                "code": {"display_name": "code", "role": "Write Python code"},
                "research": {"display_name": "research", "role": "Research sources"},
                "hidden": {"display_name": "hidden", "role": "Private unrelated agent"},
            },
            "teams": {"crew": {"display_name": "crew", "agents": ["code", "research"], "role": "Combined work"}},
            "judgments": {"default": judgment or {"provider": "typesafe"}},
            "router": {"threshold": threshold},
        },
    )


@dataclass
class _FallbackRouter(ScriptedModel):
    """The LLM router's model: it suggests ``research`` for every request and keeps each prompt."""

    prompts: list[str] = field(default_factory=list)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Record the prompt, then answer with the fallback suggestion."""
        self.prompts.append(request.messages[-1].get_content_string())
        for step in answer(json.dumps({"entity_name": "research", "reasoning": "fallback"})):
            assert not isinstance(step, Await)
            yield step


def _providers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve the LLM router from a fallback model and return the prompts it receives."""
    router = _FallbackRouter(turns=[])
    install_model_providers(monkeypatch, {"default": router})
    return router.prompts


def _paths(tmp_path: Path) -> RuntimePaths:
    return replace(test_runtime_paths(tmp_path), process_env={"TYPESAFE_API_KEY": "synthetic"})


def _choice_provider(
    monkeypatch: pytest.MonkeyPatch,
    choice: str | None,
    *,
    confidence: float = 1.0,
    question_id: str = "responder_selection",
) -> list[dict]:
    posted = []

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        payload = json.loads(body)
        posted.append(payload)
        return json.dumps(
            {
                "model": _PINNED_MODEL,
                "answers": {
                    question_id: {
                        "type": "choice",
                        "choice": choice,
                        "confidence": confidence,
                        "probabilities": {
                            key: int(key == choice) for key in payload["questions"][question_id]["criteria"]
                        },
                    },
                },
                "usage": {"input_tokens": 42, "output_tokens": 1},
            },
        ).encode()

    install_judgment_post(monkeypatch, post)
    return posted


@pytest.mark.asyncio
@pytest.mark.parametrize(("threshold", "expected"), [(0.7, "code"), (0.71, "research")])
async def test_router_responder_uses_the_site_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    threshold: float,
    expected: str,
) -> None:
    """The registered backend's choice is accepted at the router threshold, or falls back to ordinary routing."""
    legacy = _providers(monkeypatch)
    posted = _choice_provider(monkeypatch, "candidate_0", confidence=0.7)

    result = await routing.suggest_responder(
        "Help",
        ["code", "research"],
        _config(threshold=threshold),
        _paths(tmp_path),
    )

    assert result == ResponderSelection(expected)
    assert len(posted) == 1
    assert bool(legacy) is (expected == "research")


@pytest.mark.asyncio
@pytest.mark.parametrize(("threshold", "expected"), [(0.7, "code"), (0.71, "research")])
async def test_thread_responder_uses_the_site_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    threshold: float,
    expected: str,
) -> None:
    """A low-confidence judgment in a thread keeps its last responder."""
    posted = _choice_provider(monkeypatch, "candidate_0", confidence=0.7, question_id="thread_responder")

    paths = _paths(tmp_path)
    config = bind_runtime_paths(_config(threshold=threshold), paths)
    selection = await judge_thread_responder("Help", ["code", "research"], "research", config, paths, ())

    assert selection == ResponderSelection(expected)
    assert len(posted) == 1


@pytest.mark.asyncio
async def test_router_selects_with_openai_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAI Decisions answers the same responder choice with the shared OpenAI key."""
    legacy = _providers(monkeypatch)
    paths = test_runtime_paths(tmp_path)
    get_runtime_shared_credentials_manager(paths).save_credentials("openai", {"api_key": "synthetic"})
    posted = []

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        question = json.loads(body)["questions"][0]
        posted.append(question)
        values = [choice["value"] for choice in question["choices"]]
        answer = {
            "type": "choice",
            "name": question["name"],
            "choice": "candidate_2",
            "confidence": 1,
            "probabilities": [{"value": value, "probability": int(value == "candidate_2")} for value in values],
        }
        return json.dumps(
            {"answers": [answer], "model": "gpt-6-luna", "usage": {"input_tokens": 42, "output_tokens": 0}},
        ).encode()

    install_judgment_post(monkeypatch, post)
    result = await routing.suggest_responder(
        "Fix my Python code",
        ["code", "research", "crew"],
        _config({"provider": "openai_decisions"}),
        paths,
    )

    assert result is not None
    assert result.entity_name == "crew"
    assert not legacy
    assert [question["name"] for question in posted] == ["responder_selection"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "expected", "fallback"),
    [
        ("candidate_0", "code", False),
        ("candidate_2", "crew", False),
        ("no_fit", None, False),
        ("multiple", "research", True),
        (None, "research", True),
        ("hidden", "research", True),
    ],
)
async def test_router_maps_choice_and_only_falls_back_when_needed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: str | None,
    expected: str | None,
    fallback: bool,
) -> None:
    """Router maps choice and only falls back when needed."""
    legacy = _providers(monkeypatch)
    posted = _choice_provider(monkeypatch, decision)
    result = await routing.suggest_responder(
        "Fix my Python code",
        ["code", "research", "crew"],
        _config(),
        _paths(tmp_path),
    )
    assert result is not None
    assert result.entity_name == expected
    assert bool(legacy) is fallback
    assert len(posted) == 1
    payload = posted[0]
    assert set(payload["questions"]["responder_selection"]["criteria"]) == {
        "candidate_0",
        "candidate_1",
        "candidate_2",
        "no_fit",
        "multiple",
    }
    assert "Private unrelated agent" not in json.dumps(payload)


@pytest.mark.asyncio
async def test_router_judge_sees_complete_recent_text_and_aliased_speakers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Router judge sees complete recent text and aliased speakers."""
    _providers(monkeypatch)
    posted = _choice_provider(monkeypatch, "candidate_0")
    history = [
        ResolvedVisibleMessage.synthetic(sender="@person:example.org", body=body, event_id=f"$msg{i}")
        for i, body in enumerate(["oldest", "context " * 30, "second", "third"])
    ]
    result = await routing.suggest_responder(
        "Current question",
        ["code", "research"],
        _config(),
        _paths(tmp_path),
        history,
    )
    assert result is not None
    assert result.entity_name == "code"
    payload = posted[0]
    state = json.dumps(payload["state"])
    assert "oldest" not in state
    assert "context " * 30 in state
    assert "Current question" in state
    assert "@person:example.org" not in state
    assert "speaker_1" in state


@pytest.mark.asyncio
async def test_router_judge_clips_long_recent_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A long recent reply, such as one with many tool calls, is clipped like other judges' context."""
    _providers(monkeypatch)
    posted = _choice_provider(monkeypatch, "candidate_0")
    history = [ResolvedVisibleMessage.synthetic(sender="@person:example.org", body="word " * 4000, event_id="$long")]
    result = await routing.suggest_responder(
        "Current question",
        ["code", "research"],
        _config(),
        _paths(tmp_path),
        history,
    )
    assert result is not None
    assert result.entity_name == "code"
    assert "characters omitted" in json.dumps(posted[0]["state"])


@pytest.mark.asyncio
async def test_router_judge_sees_tool_calls_as_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An earlier agent reply reaches the router judge with its tool calls, not display markers."""
    _providers(monkeypatch)
    posted = _choice_provider(monkeypatch, "candidate_0")
    trace = [
        ToolTraceEntry(type="tool_call_completed", tool_name="shell", args_preview="cmd=ls", result_preview="a.py"),
    ]
    history = [
        ResolvedVisibleMessage.synthetic(
            sender="@mindroom_code:localhost",
            body="Listing.\n\n🔧 `shell` [1]",
            event_id="$reply",
            content={"msgtype": "m.text", **(build_tool_trace_content(trace) or {})},
        ),
    ]
    await routing.suggest_responder("Current question", ["code", "research"], _config(), _paths(tmp_path), history)
    state = json.dumps(posted[0]["state"])
    assert "🔧" not in state
    assert '<tool name=\\"shell\\"' in state


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["token=sk-secret", "x" * 16000], ids=["secret", "oversized"])
async def test_unsafe_judgment_context_uses_existing_router_without_judge_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    """Unsafe judgment context uses existing router without judge call."""
    legacy = _providers(monkeypatch)
    posted = _choice_provider(monkeypatch, "candidate_0")
    with capture_logs() as logs:
        result = await routing.suggest_responder(message, ["code", "research"], _config(), _paths(tmp_path))
    failures = [entry for entry in logs if entry.get("failure") == "incomplete_state"]
    assert len(failures) == 1
    assert failures[0]["incomplete_reason"] == (
        "essential_input_redacted" if message.startswith("token=") else "essential_input_too_large"
    )
    assert message not in json.dumps(failures)
    assert result is not None
    assert result.entity_name == "research"
    assert len(legacy) == 1
    assert posted == []


@pytest.mark.asyncio
async def test_disabled_judgment_keeps_existing_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Disabled judgment keeps existing router."""
    legacy = _providers(monkeypatch)
    posted = _choice_provider(monkeypatch, "candidate_0")
    config = _config()
    config.router.judgment = "disabled"
    result = await routing.suggest_responder("Help", ["code", "research"], config, _paths(tmp_path))
    assert result is not None
    assert result.entity_name == "research"
    assert len(legacy) == 1
    assert posted == []


def test_router_validates_llm_judgment_model() -> None:
    """Router choice judgment accepts a configured model alias and points out missing aliases."""
    assert router_judgment(_config({"provider": "llm", "model": "default"})) == LLMJudgmentConfig(
        provider="llm",
        model="default",
    )
    with pytest.raises(ValidationError, match="missing"):
        _config({"provider": "llm", "model": "missing"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["select", "missing_key", "timeout", "drift", "low_confidence", "tie", "malformed"],
)
async def test_typesafe_routing_uses_shared_client_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Provider selection, credentials, thresholds and decoder failures reach the correct routing path."""
    legacy = _providers(monkeypatch)
    posted = []

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        posted.append(json.loads(body))
        if scenario == "timeout":
            error = "unavailable"
            raise httpx.ReadTimeout(error)
        return (
            json.dumps(
                {
                    "model": "wrong" if scenario == "drift" else _PINNED_MODEL,
                    "answers": {
                        "responder_selection": {
                            "type": "choice",
                            "choice": "candidate_0",
                            "confidence": 0.1 if scenario == "low_confidence" else 0.95,
                            "probabilities": {"candidate_0": 0.5, "candidate_1": 0.5, "no_fit": 0, "multiple": 0}
                            if scenario == "tie"
                            else {"candidate_0": 0.9, "candidate_1": 0.1, "no_fit": 0, "multiple": 0},
                        },
                    },
                    "usage": {"input_tokens": 42, "output_tokens": 1},
                },
            ).encode()
            if scenario != "malformed"
            else b"bad json"
        )

    install_judgment_post(monkeypatch, post)
    paths = replace(
        _paths(tmp_path),
        process_env={"TYPESAFE_API_KEY": "" if scenario == "missing_key" else "synthetic"},
    )
    config = _config(threshold=0.0 if scenario == "tie" else 0.8)
    result = await routing.suggest_responder("Help with Python", ["code", "research"], config, paths)
    assert result is not None
    assert result.entity_name == ("code" if scenario == "select" else "research")
    assert bool(legacy) is (scenario != "select")
    assert len(posted) == (0 if scenario == "missing_key" else 1)
    if posted:
        assert posted[0]["questions"]["responder_selection"]["type"] == "choice"


@pytest.mark.asyncio
async def test_default_and_jev_fallback_use_same_llm_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Opting into JEV retains the configured LLM prompt and model on fallback."""
    prompts = _providers(monkeypatch)
    aliases = []

    router = _FallbackRouter(turns=[], prompts=prompts)

    def load(_config: Config, _paths: RuntimePaths, alias: str, **_kwargs: object) -> _FallbackRouter:
        aliases.append(alias)
        return router

    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", load)
    config = _config()
    config.models["cheap_router"] = config.models["default"]
    config.router.model = "cheap_router"
    paths = replace(test_runtime_paths(tmp_path), process_env={"TYPESAFE_API_KEY": ""})
    fallback = await routing.suggest_responder("Help", ["code", "research"], config, paths)
    config.router.judgment = "disabled"
    ordinary = await routing.suggest_responder("Help", ["code", "research"], config, paths)
    assert fallback == ordinary == routing_judgment.ResponderSelection("research")
    assert len(prompts) == 2
    assert prompts[0] == prompts[1]
    assert aliases == ["cheap_router", "cheap_router"]


@pytest.mark.asyncio
async def test_llm_router_context_drops_tool_markers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The LLM router reads an agent reply's text without its display markers."""
    prompts = _providers(monkeypatch)
    config = _config()
    config.router.judgment = "disabled"
    trace = [ToolTraceEntry(type="tool_call_completed", tool_name="shell", args_preview="cmd=ls")]
    history = [
        ResolvedVisibleMessage.synthetic(
            sender="@mindroom_code:localhost",
            body="Listing.\n\n🔧 `shell` [1]",
            event_id="$reply",
            content={"msgtype": "m.text", **(build_tool_trace_content(trace) or {})},
        ),
    ]
    await routing.suggest_responder("Help", ["code", "research"], config, _paths(tmp_path), history)
    assert "Listing." in prompts[0]
    assert "🔧" not in prompts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidates", "prior", "output", "selection"),
    [
        (["code", "research"], "research", '{"choice":"team"}', ResponderSelection(team_members=("code", "research"))),
        (["code", "research"], "code", '{"choice":null}', ResponderSelection("code")),
        (
            ["code", "research"],
            ("code", "research"),
            '{"choice":"team"}',
            ResponderSelection(team_members=("code", "research")),
        ),
        (
            ["hidden", "code", "research"],
            ("code", "research"),
            "not JSON",
            ResponderSelection(team_members=("code", "research")),
        ),
        (
            ["hidden", "code", "research"],
            ("code", "research"),
            '{"choice":null}',
            ResponderSelection(team_members=("code", "research")),
        ),
        (["code", "hidden"], "code", '{"choice":"candidate_1"}', ResponderSelection("hidden")),
        (["code", "research"], None, "not JSON", ResponderSelection("research")),
        (["code", "crew"], "crew", '{"choice":"team"}', ResponderSelection("crew")),
    ],
    ids=[
        "team",
        "abstain",
        "same-two-member-team",
        "keep-team-on-error",
        "keep-team-on-abstention",
        "private-solo",
        "last-candidate",
        "not-teamable",
    ],
)
async def test_thread_choice_uses_variant_e_and_preserves_prior_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidates: list[str],
    prior: str | tuple[str, ...] | None,
    output: str,
    selection: ResponderSelection,
) -> None:
    """By default the router model judges only eligible participants, with clearly labeled evidence."""
    paths = test_runtime_paths(tmp_path)
    config = _config()
    if "hidden" in candidates:
        config.agents["hidden"].private = AgentPrivateConfig(per="user")
    config.models["steering"] = config.models["default"]
    config.judgments.clear()
    config.router = RouterConfig(model="steering")
    bind_runtime_paths(config, paths)
    model = ScriptedModel([answer(output)])
    install_model_providers(monkeypatch, {"steering": model})
    ids = entity_identity_registry(config, paths).current_ids
    history = [
        *(make_visible_message(body=f"Earlier question {i}") for i in range(6)),
        make_visible_message(body="Compare both sketches.", content={THREAD_SUMMARY_CONTENT_KEY: True}),
        make_visible_message(sender=ids["hidden"].full_id, body="Consider a third sketch."),
        make_visible_message(
            sender=ids["crew"].full_id,
            body="We reviewed the problem.",
            content={TEAM_MEMBERS_CONTENT_KEY: ["code", "research"]},
        ),
        make_visible_message(body="What about cost?", content={SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND}),
        make_visible_message(sender=ids["code"].full_id, body="I favor the first sketch."),
        make_visible_message(
            sender=ids["research"].full_id,
            body="We compared both sketches.",
            content={TEAM_MEMBERS_CONTENT_KEY: ["code", "research"]},
        ),
        make_visible_message(
            sender=ids["hidden"].full_id,
            body="Unrelated status",
            content={THREAD_SUMMARY_CONTENT_KEY: {}},
        ),
    ]
    if isinstance(prior, tuple):
        assert get_last_thread_responder(history, config, paths, eligible_agent_names=candidates) == prior
    assert (
        await judge_thread_responder("What do you both think?", candidates, prior, config, paths, history) == selection
    )
    [sent] = model.requests
    payload = json.loads(sent.messages[-1].get_content_string())
    criteria = payload["question"]["criteria"]
    assert set(criteria) == {f"candidate_{i}" for i in range(len(candidates))} | (
        {"team"} if "research" in candidates else set()
    )
    for i, candidate in enumerate(candidates):
        assert criteria[f"candidate_{i}"].startswith(f"Only agent {candidate} replies. ")
    label = "none" if prior is None else "team" if isinstance(prior, tuple) else f"agent {prior}"
    assert payload["guidance"].startswith(f"The most recent reply came from: {label}. ")
    assert "keep the most recent responder" in payload["guidance"]
    assert "continues a multi-agent comparison" in payload["guidance"]
    assert payload["state"]["conversation"] == [
        {"role": "user", "text": "[user] Compare both sketches."},
        {"role": "assistant", "text": "[hidden] Consider a third sketch."},
        {"role": "assistant", "text": "[crew] We reviewed the problem."},
        {"role": "user", "text": "[user] What about cost?"},
        {"role": "assistant", "text": "[code] I favor the first sketch."},
        {"role": "assistant", "text": "[team] We compared both sketches."},
        {"role": "user", "text": "[user] What do you both think?"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choice", "members"),
    [("last_team", ("code", "research")), ("team", ("hidden", "code", "research"))],
)
async def test_thread_judge_can_choose_the_last_team_separately_from_all_participants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    choice: str,
    members: tuple[str, ...],
) -> None:
    """A joint reply by two agents need not bring in the third agent who replied earlier."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(_config(), paths)
    config.router.judgment = "disabled"
    candidates = ["hidden", "code", "research"]
    ids = entity_identity_registry(config, paths).current_ids
    history = [
        make_visible_message(sender=ids["hidden"].full_id, body="I have a third idea."),
        make_visible_message(
            sender=ids["code"].full_id,
            body="We agree on the first idea.",
            content={TEAM_MEMBERS_CONTENT_KEY: ["code", "research"]},
        ),
    ]
    prior = get_last_thread_responder(history, config, paths, eligible_agent_names=candidates)
    assert prior == ("code", "research")
    model = ScriptedModel([answer(json.dumps({"choice": choice}))])
    install_model_providers(monkeypatch, {"default": model})

    selection = await judge_thread_responder("What about cost?", candidates, prior, config, paths, history)

    [sent] = model.requests
    payload = json.loads(sent.messages[-1].get_content_string())
    assert set(payload["question"]["criteria"]) == {"candidate_0", "candidate_1", "candidate_2", "last_team", "team"}
    assert "code, research" in payload["question"]["criteria"]["last_team"]
    assert payload["guidance"].startswith("The most recent reply came from: team (code, research). ")
    assert selection == ResponderSelection(team_members=members)


@pytest.mark.asyncio
async def test_thread_judge_keeps_private_delegators_only_as_solo_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared agents that delegate to private agents can reply alone but not on inferred teams."""
    paths = test_runtime_paths(tmp_path)
    config = _config()
    config.router.judgment = "disabled"
    config.agents["hidden"].private = AgentPrivateConfig(per="user")
    config.agents["delegate"] = AgentConfig(display_name="delegate", delegate_to=["hidden"])
    config = bind_runtime_paths(config, paths)
    candidates = ["code", "research", "delegate"]
    ids = entity_identity_registry(config, paths).current_ids
    history = [
        make_visible_message(sender=ids["delegate"].full_id, body="I have a third idea."),
        make_visible_message(
            sender=ids["code"].full_id,
            body="We compared ideas earlier.",
            content={TEAM_MEMBERS_CONTENT_KEY: candidates},
        ),
    ]
    prior = get_last_thread_responder(history, config, paths, eligible_agent_names=candidates)
    model = ScriptedModel([answer('{"choice":"team"}')])
    install_model_providers(monkeypatch, {"default": model})

    selection = await judge_thread_responder("What do you all recommend?", candidates, prior, config, paths, history)

    assert selection == ResponderSelection(team_members=("code", "research"))
    assert prior == ("code", "research")
    [sent] = model.requests
    criteria = json.loads(sent.messages[-1].get_content_string())["question"]["criteria"]
    assert criteria["candidate_2"].startswith("Only agent delegate replies. ")


@pytest.mark.asyncio
@pytest.mark.parametrize("expected_model", ["room", "thread", "explicit"])
async def test_implicit_thread_judge_uses_effective_router_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expected_model: str,
) -> None:
    """Room and thread overrides affect the implicit judge, never an explicitly configured one."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(_config(), paths)
    config.models.update(dict.fromkeys(("thread", "explicit"), config.models["default"]))
    config.models["room"] = ModelConfig(provider="codex", id="shared")
    if expected_model == "explicit":
        config.models["thread"] = ModelConfig(provider="codex", id="personal", extra_kwargs={"auth_scope": "user"})
    config.judgments["explicit"] = LLMJudgmentConfig(provider="llm", model="explicit")
    config.router.judgment = "explicit" if expected_model == "explicit" else "disabled"
    room_id, thread_id = "!room:localhost", "$thread:localhost"
    set_room_model_override(paths, room_id=room_id, model_name="room")
    if expected_model != "room":
        set_thread_model_override(
            paths,
            thread_id=thread_id,
            entity_names=(ROUTER_AGENT_NAME,),
            model_name="thread",
            config=config,
        )
    model = ScriptedModel([answer('{"choice":"candidate_0"}')])
    install_model_providers(monkeypatch, {expected_model: model, "default": ScriptedModel([answer('{"choice":null}')])})

    selection = await judge_thread_responder(
        "Can you write the code?",
        ["code", "research"],
        "research",
        config,
        paths,
        (),
        room_id=room_id,
        thread_id=thread_id,
    )

    assert selection == ResponderSelection("code")
    assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("thread", [False, True], ids=["room", "thread"])
@pytest.mark.parametrize("scenario", ["no_fallback", "configured_fallback", "primary_denied", "router_denied"])
async def test_requesterless_routing_with_personal_codex_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forbid_outbound_network: list[str],
    thread: bool,
    scenario: str,
) -> None:
    """Personal overrides use the configured router only without a fallback and with both destinations allowed."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(_config(), paths)
    config.router = RouterConfig(model="operator", judgment="disabled")
    config.models["operator"] = ModelConfig(provider="openai", id="operator", tags=["router"])
    config.models["backup"] = ModelConfig(provider="openai", id="backup", tags=["router"])
    config.models["personal"] = ModelConfig(
        provider="codex",
        id="personal",
        extra_kwargs={"auth_scope": "user", "connection": "work"},
        reasoning=ReasoningConfig(levels=["low", "xhigh"], default="low"),
        fallbacks=["backup"] if scenario == "configured_fallback" else [],
        tags=["primary"],
    )
    tags = {"primary_denied": ["router"], "router_denied": ["primary"]}.get(scenario, ["router", "primary"])
    config.ai_policy = AIPolicyConfig(default=[], purposes={"judgment" if thread else "routing": tags})
    room, tid, ref = "!room:localhost", "$thread:localhost", "personal@xhigh"
    if thread:
        set_thread_model_override(
            paths,
            thread_id=tid,
            model_name=ref,
            entity_names=(ROUTER_AGENT_NAME,),
            config=config,
        )
    else:
        set_room_model_override(paths, room_id=room, model_name=ref)
    output = '{"choice":"candidate_1"}' if thread else '{"entity_name":"research","reasoning":"Find sources"}'
    scripted, real_build = ScriptedModel([answer(output)]), registry._build_adapter
    build = Mock(
        side_effect=lambda model, *a, **kw: real_build(model, *a, **kw) if model.provider == "codex" else scripted,
    )
    monkeypatch.setattr(registry, "_build_adapter", build)

    prompt, candidates = "Find sources", ["code", "research"]
    observed = []
    with bind_judgment_observer(observed.append):
        if thread:
            result = await judge_thread_responder(
                prompt,
                candidates,
                "code",
                config,
                paths,
                (),
                room_id=room,
                thread_id=tid,
            )
        else:
            result = await routing.suggest_responder(prompt, candidates, config, paths, room_id=room)

    expected_models = {"no_fallback": ["operator"], "configured_fallback": ["personal", "backup"]}.get(scenario, [])
    fallback = ResponderSelection("code") if thread else None
    assert result == (ResponderSelection("research") if expected_models else fallback)
    assert [call.args[0].id for call in build.call_args_list] == expected_models
    assert all(
        call.kwargs["execution_identity"] is call.kwargs["codex_requester_id"] is None for call in build.call_args_list
    )
    assert not forbid_outbound_network
    if thread and not expected_models:
        [summary] = observed
        assert summary.question_id == "thread_responder"
        assert summary.model_name == (ref if scenario == "primary_denied" else "operator")
        assert summary.outcome == "failed"
        assert summary.failure == "policy_blocked"
        assert summary.provider_calls == ()
