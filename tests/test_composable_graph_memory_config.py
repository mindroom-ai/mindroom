"""Independent writers, explicit recall lists, and effective overrides."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.config.main import Config
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.config.resolution import memory_backend, memory_recall, team_memory_backend
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.worker_projection import worker_config_data
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import COMPOSED_TEST_MODELS, composed_graph_config

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "selector",
    [[], ["file", "knowledge_graph"], "knowledge_graph", "file+knowledge_graph", "mem0+knowledge_graph"],
)
def test_backend_only_accepts_writers(selector: object) -> None:
    """Reject both composite names and lists in a writer field."""
    with pytest.raises(ValidationError, match="backend"):
        composed_graph_config("none", memory={"backend": selector})


def test_explicit_graph_opt_out_is_not_reenabled_by_memory_choice() -> None:
    """An override that needs a graph must not silently undo an authored false."""
    with pytest.raises(ValidationError, match="needs knowledge_graph: true"):
        composed_graph_config(
            "file",
            agents={"mind": {"display_name": "Mind", "knowledge_graph": False}},
        )


def test_unexpanded_personal_overrides_cannot_disable_a_required_graph() -> None:
    """Validate effective personal overrides before a requester provisions a generated agent."""
    with pytest.raises(ValidationError, match=r"personal_agents\.pet.*needs knowledge_graph: true"):
        composed_graph_config(
            "file",
            graph=False,
            personal_agents={
                "pet": {
                    "agent": {"display_name": "Pet", "knowledge_graph": True},
                    "users": {
                        "@alice:example.test": {"memory_recall": ["file", "knowledge_graph"], "knowledge_graph": False},
                    },
                },
            },
        )


@pytest.mark.parametrize("team", [False, True])
def test_vertex_rejects_file_and_graph_only_writers_even_without_a_configured_team(team: bool) -> None:
    """Any roster mixing file with a writerless graph would fall back to incompatible Mem0."""
    data = {
        "memory": {"backend": "file", "recall": ["file", "knowledge_graph"], "embedder": {"provider": "vertex_ai"}},
        "knowledge_graph": {"model": "default"},
        "models": COMPOSED_TEST_MODELS,
        "defaults": {"knowledge_graph": True},
        "agents": {
            "mind": {"display_name": "Mind"},
            "reader": {
                "display_name": "Reader",
                "memory_backend": "none",
                "memory_recall": ["knowledge_graph"],
            },
        },
        "teams": {"pair": {"display_name": "Pair", "role": "Research", "agents": ["mind", "reader"]}} if team else {},
    }
    with pytest.raises(ValidationError, match="does not serve the mem0 memory backend"):
        Config.model_validate(data)


@pytest.mark.parametrize("writer", ["none", "file"])
def test_vertex_accepts_a_single_graph_reader_configuration(writer: str) -> None:
    """A graph reader does not imply any additional writer."""
    recall = ([writer] if writer != "none" else []) + ["knowledge_graph"]
    config = composed_graph_config(
        writer,
        memory={"backend": writer, "recall": recall, "embedder": {"provider": "vertex_ai"}},
    )
    assert config.memory.embedder.provider == "vertex_ai"


@pytest.mark.parametrize("user_recall", [None, ["file", "knowledge_graph"]])
def test_personal_writer_override_resets_template_readers_unless_explicit(
    tmp_path: Path,
    user_recall: list[str] | None,
) -> None:
    """A user's writer replaces the template's and projects without the recall list."""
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
                    "agent": {
                        "display_name": "Pet",
                        "knowledge_graph": True,
                        "memory_recall": ["mem0", "knowledge_graph"],
                    },
                    "users": {
                        user: {"memory_backend": "file", **({"memory_recall": user_recall} if user_recall else {})},
                    },
                },
            },
        },
        paths,
        roster=roster,
    )
    assert config.agents["pet_alice"].memory_backend == "file"
    assert memory_recall(config, "pet_alice") == tuple(user_recall or ())
    assert config.authored_model_dump()["personal_agents"]["pet"]["users"][user].get("memory_recall") == user_recall
    projected = worker_config_data(config.runtime_model_dump())["agents"]["pet_alice"]
    assert projected["memory_backend"] == "file"
    assert "memory_recall" not in projected


@pytest.mark.parametrize("writer", ["file", "mem0", "none"])
def test_explicit_readers_round_trip_independently_of_writer(writer: str) -> None:
    """Preserve ordered readers without projecting them to workers."""
    recall = ([writer] if writer != "none" else []) + ["knowledge_graph"]
    config = composed_graph_config(writer, memory={"backend": writer, "recall": recall})
    authored = config.authored_model_dump()
    assert authored["memory"] == {"backend": writer, "recall": recall}
    assert worker_config_data(config.runtime_model_dump())["memory"] == {"backend": writer}
    assert memory_backend(config, "mind") == team_memory_backend(config, ["mind"]) == writer
    assert memory_recall(config, "mind") == tuple(recall)
    assert memory_recall(config, "unknown") == ()
    assert Config.model_validate(authored).authored_model_dump() == authored


@pytest.mark.parametrize("recall", [["knowledge_graph"], ["file", "file"], ["file", "mem0"], ["file", "typo"]])
def test_explicit_readers_cannot_bypass_or_repeat_the_writer(recall: list[str]) -> None:
    """Reject duplicates, unknown readers, unrelated writers and omissions."""
    with pytest.raises(ValidationError, match="recall"):
        composed_graph_config("file", memory={"backend": "file", "recall": recall})


@pytest.mark.parametrize("writer", ["file", "none"], ids=["same-writer-override", "explicit-empty-readers"])
def test_graph_readers_can_be_reset_without_changing_the_writer(writer: str) -> None:
    """A writer override or an empty reader list takes precedence over global recall."""
    override = {"memory_backend": "file"} if writer == "file" else {"memory_recall": []}
    config = composed_graph_config(
        writer,
        agents={"mind": {"display_name": "Mind", "knowledge_graph": False, **override}},
    )
    assert "knowledge_graph" in config.authored_model_dump()["memory"]["recall"]
    assert memory_recall(config, "mind") == ()


def test_plugin_cannot_be_composed_with_other_readers() -> None:
    """An existing plugin writer retains its independent recall path."""
    with pytest.raises(ValidationError, match="recall is not supported with a plugin memory backend"):
        composed_graph_config("none", memory={"backend": "plugin:notes", "recall": ["knowledge_graph"]})
