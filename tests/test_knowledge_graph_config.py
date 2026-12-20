"""Knowledge graph configuration: the global section, the per-agent switch, and their validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.config.resolution import edits_knowledge_graph
from mindroom.config.worker_projection import worker_config_data

_MODELS = {
    "default": ModelConfig(provider="openai", id="gpt-6-astra"),
    "luna": ModelConfig(provider="openai", id="gpt-6-luna"),
}


def _config(**overrides: object) -> Config:
    data: dict[str, object] = {
        "agents": {"mind": AgentConfig(display_name="Mind", knowledge_graph=True)},
        "models": _MODELS,
        "knowledge_graph": {"model": "luna"},
    }
    data.update(overrides)
    return Config(**data)


def test_agent_inherits_knowledge_graph_from_defaults() -> None:
    """An agent without its own setting follows defaults; its own setting wins."""
    config = Config(
        agents={
            "mind": AgentConfig(display_name="Mind"),
            "scratch": AgentConfig(display_name="Scratch", knowledge_graph=False),
        },
        defaults=DefaultsConfig(knowledge_graph=True),
        models=_MODELS,
        knowledge_graph={"model": "luna"},
    )
    assert config.resolve_agent("mind").knowledge_graph
    assert not config.resolve_agent("scratch").knowledge_graph
    assert config.graph_store_agents() == ["mind"]


def test_knowledge_graph_is_off_by_default() -> None:
    """Without any setting no agent builds a graph, and no model is required."""
    config = Config(agents={"mind": AgentConfig(display_name="Mind")}, models=_MODELS)
    assert not config.resolve_agent("mind").knowledge_graph
    assert config.graph_store_agents() == []


def test_graph_edits_are_on_by_default_and_follow_defaults() -> None:
    """An agent with a graph edits it unless it or defaults turn edits off; an agent without a graph never does."""
    config = Config(
        agents={
            "mind": AgentConfig(display_name="Mind", knowledge_graph=True),
            "careful": AgentConfig(display_name="Careful", knowledge_graph=True, knowledge_graph_edits=False),
            "plain": AgentConfig(display_name="Plain"),
        },
        models=_MODELS,
        knowledge_graph={"model": "luna"},
    )
    assert edits_knowledge_graph(config, "mind")
    assert not edits_knowledge_graph(config, "careful")
    assert not edits_knowledge_graph(config, "plain")
    assert not edits_knowledge_graph(_config(defaults=DefaultsConfig(knowledge_graph_edits=False)), "mind")


def test_graph_edits_need_a_graph() -> None:
    """An agent that allows graph edits without a graph is a config error rather than a silent no-op."""
    with pytest.raises(ValidationError, match="knowledge_graph_edits needs knowledge_graph"):
        Config(
            agents={"mind": AgentConfig(display_name="Mind", knowledge_graph_edits=True)},
            models=_MODELS,
        )


def test_enabled_graph_requires_a_model() -> None:
    """An enabled graph needs knowledge_graph.model."""
    with pytest.raises(ValidationError, match=r"knowledge_graph\.model"):
        _config(knowledge_graph={})


def test_enabled_graph_requires_a_known_model() -> None:
    """knowledge_graph.model must name a configured model."""
    with pytest.raises(ValidationError, match="Unknown knowledge_graph model"):
        _config(knowledge_graph={"model": "nope"})


def test_unknown_knowledge_graph_field_rejected() -> None:
    """Typos in the section fail config load."""
    with pytest.raises(ValidationError, match="extra"):
        _config(knowledge_graph={"model": "luna", "modle": "luna"})


def test_ingest_settings_have_documented_defaults() -> None:
    """Ingestion defaults match the documented values."""
    ingest = _config().knowledge_graph.ingest
    assert ingest.interval_seconds == 600
    assert ingest.idle_seconds == 120
    assert ingest.max_sessions_per_cycle == 10
    assert ingest.max_episode_chars == 24000
    assert ingest.max_tool_result_chars == 4000
    assert ingest.backfill_days == 7


def test_max_episode_chars_stays_below_the_redaction_limit() -> None:
    """Episodes are redacted whole, so their cap stays under the redaction input limit."""
    with pytest.raises(ValidationError, match="max_episode_chars"):
        _config(knowledge_graph={"model": "luna", "ingest": {"max_episode_chars": 70000}})


def test_one_tool_result_fits_in_an_episode() -> None:
    """A tool result is never cut further by the episode limit, so the episode must hold one twice over."""
    with pytest.raises(ValidationError, match="max_tool_result_chars"):
        _config(knowledge_graph={"model": "luna", "ingest": {"max_episode_chars": 2000, "max_tool_result_chars": 1500}})


def test_aliases_map_one_name_to_the_other_names_it_goes_by() -> None:
    """An entry can link a Matrix ID or an agent key and list plain names; it needs no enabled graph."""
    aliases = {"Robin Vale": ["@robin:example.test", "Robin", "robin@example.test"], "Mind": ["mind"], "Atlas": []}

    assert _config(knowledge_graph={"model": "luna", "aliases": aliases}).knowledge_graph.aliases == aliases
    assert Config(knowledge_graph={"aliases": aliases}).knowledge_graph.aliases == aliases


@pytest.mark.parametrize(
    ("aliases", "error"),
    [
        pytest.param(
            {"Robin Vale": ["@robin:example.test"], "Robin": ["@robin:example.test"]},
            "@robin",
            id="identity",
        ),
        pytest.param({"Robin Vale": ["Robin"], "Robin Ash": ["robin"]}, "'robin'", id="alias-in-any-case"),
        pytest.param({"Robin Vale": ["Robin Ash"], "Robin Ash": []}, "'robin ash'", id="alias-is-another-name"),
        pytest.param({"Robin  Vale": []}, "single spaces", id="double-space"),
        pytest.param({"Robin Vale": [" Robin"]}, "single spaces", id="padded-alias"),
        pytest.param({"Robin Vale": [""]}, "non-empty", id="empty-alias"),
        pytest.param({"Robin: Vale": []}, "colon", id="colon-in-name"),
    ],
)
def test_aliases_give_each_name_one_entry(aliases: dict[str, list[str]], error: str) -> None:
    """No identity or alias belongs to two entries or is another entry's name, and names are written on one line."""
    with pytest.raises(ValidationError, match=error):
        Config(knowledge_graph={"aliases": aliases})


@pytest.mark.parametrize(
    ("defaults", "memory", "agent"),
    [
        ({}, {"backend": "graph"}, {"knowledge_graph": True}),
        ({"knowledge_graph": True}, {}, {"memory_backend": "graph"}),
        ({"knowledge_graph": True}, {"backend": "graph"}, {}),
    ],
)
def test_double_ingestion_is_rejected_after_inheritance(defaults: dict, memory: dict, agent: dict) -> None:
    """Either setting may be inherited, and the error names the agent and the opt-out."""
    with pytest.raises(ValidationError, match=r"Agent 'mind'.*ingest.*knowledge_graph: false"):
        _config(defaults=defaults, memory=memory, agents={"mind": {"display_name": "Mind", **agent}})


def test_graph_and_legacy_agents_coexist_without_sharing_enablement() -> None:
    """A legacy agent opts out of the inherited selector; a Graph agent opts out of the legacy flag."""
    config = _config(
        memory={"backend": "graph"},
        defaults={"knowledge_graph": True},
        agents={
            "mind": {"display_name": "Mind", "knowledge_graph": False},
            "legacy": {"display_name": "Legacy", "memory_backend": "file"},
            "off": {"display_name": "Off", "knowledge_graph": False, "memory_backend": "none"},
        },
    )
    assert config.graph_store_agents() == ["mind", "legacy"]
    assert config.resolve_agent("mind").memory_backend == "graph"
    assert not config.resolve_agent("mind").knowledge_graph
    assert not edits_knowledge_graph(config, "mind")
    assert config.resolve_agent("legacy").knowledge_graph


@pytest.mark.parametrize(
    ("template", "users", "match"),
    [
        ({"memory_backend": "graph", "knowledge_graph": True}, {}, r"personal_agents\.p\.agent"),
        ({"memory_backend": "graph"}, {"@sam:matrix.test": {"knowledge_graph": "true"}}, r"@sam:matrix\.test"),
        ({"knowledge_graph": True}, {"@sam:matrix.test": {"memory_backend": "graph"}}, r"@sam:matrix\.test"),
    ],
)
def test_template_conflicts_are_checked_without_a_roster(template: dict, users: dict, match: str) -> None:
    """Raw user overrides inherit the template field they do not replace, including YAML booleans."""
    with pytest.raises(ValidationError, match=match + r".*ingest"):
        _config(personal_agents={"p": {"agent": {"display_name": "P", **template}, "users": users}})


def test_unmaterialized_legacy_template_does_not_require_model() -> None:
    """A legacy-only template still validates its model when it materializes, not before."""
    config = Config.model_validate(
        {"personal_agents": {"p": {"agent": {"display_name": "P", "knowledge_graph": True}}}},
    )
    assert not config.graph_store_agents()


@pytest.mark.parametrize("other", ["graph", "file"])
def test_graph_team_never_falls_back_to_mem0(other: str) -> None:
    """Graph does not have a team scope, regardless of what other team members select."""
    with pytest.raises(ValidationError, match=r"Team 'pair'.*memory_backend: graph"):
        _config(
            agents={
                "mind": {"display_name": "Mind", "memory_backend": "graph"},
                "other": {"display_name": "Other", "memory_backend": other},
            },
            teams={"pair": {"display_name": "Pair", "role": "Work together", "agents": ["mind", "other"]}},
        )


def test_empty_global_graph_validates_its_model_and_workers_do_not_inherit_it() -> None:
    """The primary validates the destination, while the projected config neither names nor needs it."""
    with pytest.raises(ValidationError, match=r"knowledge_graph.model is required"):
        Config(memory={"backend": "graph"})
    config = _config(
        memory={"backend": "graph"},
        agents={
            "mind": {"display_name": "Mind"},
            "explicit": {"display_name": "Explicit", "memory_backend": "graph"},
            "file": {"display_name": "File", "memory_backend": "file"},
        },
    )
    worker = Config.model_validate(worker_config_data(config.model_dump(exclude_unset=True)))
    assert [worker.resolve_agent(name).memory_backend for name in worker.agents] == ["none", "none", "file"]
    assert worker.knowledge_graph.model is None
    assert not worker.graph_store_agents()
