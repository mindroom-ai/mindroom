"""Composed graph-memory selectors, effective overrides, and writer projection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.config.main import Config
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.config.resolution import memory_backend, team_memory_backend
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.worker_projection import worker_config_data
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import COMPOSED_TEST_MODELS, composed_graph_config

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("selector", "writer"),
    [
        ("knowledge_graph", "none"),
        ("file+knowledge_graph", "file"),
        ("mem0+knowledge_graph", "mem0"),
    ],
)
def test_composed_selector_round_trips_and_only_writer_reaches_worker_and_team(selector: str, writer: str) -> None:
    """Raw config retains opt-in; CRUD, team memory and worker config retain only the writer."""
    config = composed_graph_config(selector)
    assert Config.model_validate(config.authored_model_dump()).memory.backend == selector
    assert memory_backend(config, "mind") == team_memory_backend(config, ["mind"]) == writer
    assert memory_backend(config, None) == writer
    assert worker_config_data(config.runtime_model_dump())["memory"] == {"backend": writer}


@pytest.mark.parametrize(
    "selector",
    [[], ["file", "knowledge_graph"], "file+file", "file+mem0", "none+knowledge_graph", "plugin:notes+knowledge_graph"],
)
def test_invalid_combinations_are_not_selectors(selector: object) -> None:
    """Only the three canonical graph selectors are valid; there can never be an ambiguous writer."""
    with pytest.raises(ValidationError, match="backend"):
        composed_graph_config(selector)


def test_explicit_graph_opt_out_is_not_reenabled_by_memory_choice() -> None:
    """An override that needs a graph must not silently undo an authored false."""
    with pytest.raises(ValidationError, match="needs knowledge_graph: true"):
        composed_graph_config(
            "file+knowledge_graph",
            agents={"mind": {"display_name": "Mind", "knowledge_graph": False}},
        )


def test_unexpanded_personal_overrides_cannot_disable_a_required_graph() -> None:
    """Validate effective personal overrides before a requester provisions a generated agent."""
    with pytest.raises(ValidationError, match=r"personal_agents\.pet.*needs knowledge_graph: true"):
        composed_graph_config(
            "file",
            personal_agents={
                "pet": {
                    "agent": {"display_name": "Pet", "knowledge_graph": True},
                    "users": {
                        "@alice:example.test": {"memory_backend": "file+knowledge_graph", "knowledge_graph": False},
                    },
                },
            },
        )


@pytest.mark.parametrize("team", [False, True])
def test_vertex_rejects_file_and_graph_only_writers_even_without_a_configured_team(team: bool) -> None:
    """Any roster mixing file with a writerless graph would fall back to incompatible Mem0."""
    data = {
        "memory": {"backend": "file+knowledge_graph", "embedder": {"provider": "vertex_ai"}},
        "knowledge_graph": {"model": "default"},
        "models": COMPOSED_TEST_MODELS,
        "defaults": {"knowledge_graph": True},
        "agents": {
            "mind": {"display_name": "Mind"},
            "reader": {
                "display_name": "Reader",
                "memory_backend": "knowledge_graph",
            },
        },
        "teams": {"pair": {"display_name": "Pair", "role": "Research", "agents": ["mind", "reader"]}} if team else {},
    }
    with pytest.raises(ValidationError, match="does not serve the mem0 memory backend"):
        Config.model_validate(data)


@pytest.mark.parametrize("selector", ["knowledge_graph", "file+knowledge_graph"])
def test_vertex_accepts_a_single_projected_graph_writer(selector: str) -> None:
    """Opting in to a graph is compatible with Vertex when no writer combination can select Mem0."""
    config = composed_graph_config(selector, memory={"backend": selector, "embedder": {"provider": "vertex_ai"}})
    assert config.memory.embedder.provider == "vertex_ai"


def test_personal_selection_expands_and_keeps_the_authored_override(tmp_path: Path) -> None:
    """A user's composition replaces the template's writer; only that writer is projected."""
    user = "@alice:example.test"
    paths = make_runtime_paths(tmp_path)
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="pet",
                user_id=user,
                username="alice",
                agent_name="pet_alice",
                matrix_username=None,
                user_display_name="Alice",
                source_room_id="!welcome:example.test",
            ),
        ],
    )
    config = validate_config_with_runtime(
        {
            "models": COMPOSED_TEST_MODELS,
            "memory": {"backend": "mem0"},
            "knowledge_graph": {"model": "default"},
            "personal_agents": {
                "pet": {
                    "agent": {"display_name": "Pet", "knowledge_graph": True},
                    "users": {user: {"memory_backend": "file+knowledge_graph"}},
                },
            },
        },
        paths,
        roster=roster,
    )
    assert config.agents["pet_alice"].memory_backend == "file+knowledge_graph"
    assert (
        config.authored_model_dump()["personal_agents"]["pet"]["users"][user]["memory_backend"]
        == "file+knowledge_graph"
    )
    assert worker_config_data(config.runtime_model_dump())["agents"]["pet_alice"]["memory_backend"] == "file"
