"""Tests for managed Matrix room topics from config descriptions or AI generation."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.llm.errors import ProviderError
from mindroom.matrix.room_reconciliation import RoomStateSnapshot
from mindroom.matrix.state import MatrixState
from mindroom.topic_generator import ensure_room_has_topic, generate_room_topic_ai
from tests.access_schema_support import membership_config
from tests.conftest import bind_runtime_paths, install_model_providers, runtime_paths_for, test_runtime_paths
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.matrix_state_helpers import save_matrix_state

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.parametrize("use_snapshot", [False, True])
@pytest.mark.parametrize("final_state", ["human_topic", "empty", "missing", "forbidden"])
async def test_topic_generation_rechecks_remote_state_before_writing(
    tmp_path: Path,
    use_snapshot: bool,
    final_state: str,
) -> None:
    """A human topic added during generation wins; an unreadable final state forbids writes."""
    config = membership_config(tmp_path, agent_rooms=["lobby"])
    client = AsyncMock(spec=nio.AsyncClient)
    room_id = "!lobby:example.com"
    client.user_id = "@bot:example.com"
    client.rooms = {} if use_snapshot else {room_id: object()}
    snapshot = RoomStateSnapshot(room_id, {("m.room.member", client.user_id): {"membership": "join"}}, frozenset())
    current: nio.RoomGetStateEventResponse | nio.RoomGetStateEventError = nio.RoomGetStateEventResponse(
        {},
        "m.room.topic",
        "",
        room_id,
    )

    async def read(_room: str, event_type: str, _state_key: str = "") -> object:
        if event_type != "m.room.topic":
            return nio.RoomGetStateEventError("State event absent", "M_NOT_FOUND", room_id=room_id)
        return current

    async def generate(*_args: object, room_id: str) -> str:
        nonlocal current
        assert room_id == "!lobby:example.com"
        if final_state in {"human_topic", "empty"}:
            current = nio.RoomGetStateEventResponse(
                {"topic": "Human topic" if final_state == "human_topic" else ""},
                "m.room.topic",
                "",
                room_id,
            )
        else:
            current = nio.RoomGetStateEventError(
                "unavailable",
                "M_NOT_FOUND" if final_state == "missing" else "M_FORBIDDEN",
                room_id,
            )
        return "AI topic"

    client.room_get_state_event.side_effect = read
    client.room_put_state.return_value = nio.RoomPutStateResponse("$topic", room_id)
    with patch("mindroom.topic_generator.generate_room_topic_ai", side_effect=generate):
        result = await ensure_room_has_topic(
            client,
            room_id,
            "lobby",
            "Lobby",
            config,
            runtime_paths_for(config),
            snapshot=snapshot if use_snapshot else None,
        )
    assert result is (final_state != "forbidden")
    if final_state in {"human_topic", "forbidden"}:
        client.room_put_state.assert_not_awaited()
    else:
        client.room_put_state.assert_awaited_once_with(
            room_id=room_id,
            event_type="m.room.topic",
            content={"topic": "AI topic"},
        )


@pytest.mark.asyncio
async def test_unjoined_client_cannot_read_model_lock_for_topic_generation(tmp_path: Path) -> None:
    """Historical state from a departed bot cannot establish unlocked room policy."""
    config = membership_config(tmp_path, agent_rooms=["lobby"])
    client = AsyncMock(spec=nio.AsyncClient)
    client.rooms = {}
    room_id = "!lobby:example.com"
    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse({}, "m.room.topic", "", room_id)

    with patch("mindroom.topic_generator.generate_room_topic_ai", new_callable=AsyncMock) as generate:
        assert not await ensure_room_has_topic(client, room_id, "lobby", "Lobby", config, runtime_paths_for(config))

    client.room_get_state_event.assert_awaited_once_with(room_id, "m.room.topic", "")
    generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_room_topic_includes_team_only_room_entities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Team-configured rooms should describe the team in the topic prompt."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"research": AgentConfig(display_name="Research Agent")},
            teams={
                "ops": TeamConfig(
                    display_name="Ops Team",
                    role="Operations team",
                    agents=["research"],
                    rooms=["ops"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    model = ScriptedModel([answer("Ops topic")])

    install_model_providers(monkeypatch, {"default": model})
    topic = await generate_room_topic_ai("ops", "Ops", config, runtime_paths_for(config))

    assert topic == "Ops topic"
    [request] = model.requests
    captured_prompt = request.messages[-1].get_content_string()
    assert "- Configured agents and teams: Ops Team" in captured_prompt
    assert "No specific agents or teams configured yet" not in captured_prompt


@pytest.mark.asyncio
async def test_a_failed_model_run_never_becomes_the_topic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider failure, such as a bad API key, raises instead of answering, so the room gets no topic."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(models={"default": ModelConfig(provider="openai", id="test-model")}),
        runtime_paths,
    )

    async def fail() -> None:
        message = "Error code: 401 - {'type': 'error', 'error': {'type': 'authentication_error', 'message': 'invalid x-api-key'}}"
        raise ProviderError(message, provider="Synthetic")

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(fail)]])})
    assert await generate_room_topic_ai("lobby", "Lobby", config, runtime_paths_for(config)) is None


@pytest.mark.asyncio
async def test_generate_room_topic_resolves_configured_entities_for_persisted_room_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persisted room IDs should not hide room-key configured entities from topic prompts."""
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState()
    state.add_room("ops", room_id="!ops:localhost", alias="#ops:localhost", name="Ops")
    save_matrix_state(state, runtime_paths)
    config = bind_runtime_paths(
        Config(
            agents={"research": AgentConfig(display_name="Research Agent", rooms=["ops"])},
            teams={
                "ops_team": TeamConfig(
                    display_name="Ops Team",
                    role="Operations team",
                    agents=["research"],
                    rooms=["ops"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    model = ScriptedModel([answer("Ops topic")])

    install_model_providers(monkeypatch, {"default": model})
    topic = await generate_room_topic_ai("ops", "Ops", config, runtime_paths_for(config))

    assert topic == "Ops topic"
    [request] = model.requests
    captured_prompt = request.messages[-1].get_content_string()
    assert "- Configured agents and teams: Research Agent, Ops Team" in captured_prompt


@pytest.mark.asyncio
async def test_missing_topic_is_filled_from_configured_description_without_ai(tmp_path: Path) -> None:
    """An existing room without a topic gets its configured description and no model call."""
    config = membership_config(tmp_path, agent_rooms=["lobby"], rooms={"lobby": {"description": "Team lobby"}})
    client = AsyncMock(spec=nio.AsyncClient)
    room_id = "!lobby:example.com"
    client.room_get_state_event.return_value = nio.RoomGetStateEventError("missing", "M_NOT_FOUND", room_id)
    client.room_put_state.return_value = nio.RoomPutStateResponse("$topic", room_id)

    with patch("mindroom.topic_generator.generate_room_topic_ai", new_callable=AsyncMock) as generate:
        assert await ensure_room_has_topic(client, room_id, "lobby", "Lobby", config, runtime_paths_for(config))

    generate.assert_not_awaited()
    client.room_put_state.assert_awaited_once_with(
        room_id=room_id,
        event_type="m.room.topic",
        content={"topic": "Team lobby"},
    )
