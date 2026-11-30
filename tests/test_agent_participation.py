"""Agent participation configuration contracts."""

import pytest
from pydantic import ValidationError

from mindroom.config.judgment_resolution import participation, participation_judgment
from mindroom.config.main import Config
from mindroom.config.participation import ParticipationConfig


@pytest.mark.parametrize("settings", [None, {}])
def test_agent_participation_opt_in(settings: dict[str, object] | None) -> None:
    """Participation belongs to one agent and is disabled when omitted or null."""
    config = Config.model_validate(
        {
            "agents": {
                "helper": {"display_name": "Helper", "participation": settings},
                "ordinary": {"display_name": "Ordinary"},
            },
        },
    )
    participation = config.agents["helper"].participation
    assert config.agents["ordinary"].participation is None
    if settings is None:
        assert participation is None
    else:
        assert participation is not None
        assert participation.debounce_seconds == 3.0


@pytest.mark.parametrize("settings", [None, {}, {"decline_reaction": "👍", "debounce_seconds": 0}])
def test_participation_survives_authored_config_round_trip(settings: dict[str, object] | None) -> None:
    """Saving config preserves enabled defaults, explicit disables, and custom settings."""
    config = Config.model_validate({"agents": {"helper": {"display_name": "Helper", "participation": settings}}})
    authored = config.authored_model_dump()
    assert authored["agents"]["helper"]["participation"] == settings
    assert Config.model_validate(authored).agents["helper"].participation == config.agents["helper"].participation


def test_retired_room_participation_is_rejected() -> None:
    """The removed room format must not be silently ignored."""
    with pytest.raises(ValidationError, match="room_participation"):
        Config.model_validate({"room_participation": {"lobby": {}}})


@pytest.mark.parametrize("pause", [-1, 31, float("inf"), float("nan")])
def test_agent_participation_rejects_invalid_pause(pause: float) -> None:
    """Agent pauses must stay finite and within the supported window."""
    with pytest.raises(ValidationError):
        Config.model_validate(
            {
                "agents": {"helper": {"display_name": "Helper", "participation": {"debounce_seconds": pause}}},
            },
        )


def test_agent_participation_rejects_unknown_settings() -> None:
    """A misspelled pause must fail config loading instead of silently using the default."""
    with pytest.raises(ValidationError, match="debounce_second"):
        Config.model_validate(
            {
                "agents": {"helper": {"display_name": "Helper", "participation": {"debounce_second": 10}}},
            },
        )


def test_default_judgment_applies_only_to_active_participation() -> None:
    """The registry's default does not activate participation on its own."""
    config = Config.model_validate(
        {
            "judgments": {"default": {"provider": "typesafe"}},
            "agents": {
                "ordinary": {"display_name": "Ordinary"},
                "adaptive": {"display_name": "Adaptive", "participation": {"threshold": 0.9}},
            },
        },
    )
    assert participation(config, "ordinary") is None
    preferred = participation(config, "adaptive")
    assert preferred is not None
    assert preferred.threshold == 0.9
    assert participation_judgment(config, preferred) is config.judgments["default"]


@pytest.mark.parametrize("reaction", [None, "👍", "👀", "👍🏽"])
def test_decline_reaction_is_optional(reaction: str | None) -> None:
    """Agents can retain silence or select a reaction, including composite emoji."""
    assert ParticipationConfig().decline_reaction is None
    assert ParticipationConfig.model_validate({"decline_reaction": reaction}).decline_reaction == reaction


@pytest.mark.parametrize("reaction", ["", "   ", "\n", "x" * 65, 123])
def test_decline_reaction_rejects_invalid_keys(reaction: object) -> None:
    """Reaction keys must be nonblank, bounded strings."""
    with pytest.raises(ValidationError):
        ParticipationConfig.model_validate({"decline_reaction": reaction})


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_participation_rejects_invalid_thresholds(threshold: float) -> None:
    """Probability cutoffs must be finite and within the probability range."""
    with pytest.raises(ValidationError, match="threshold"):
        ParticipationConfig(threshold=threshold)


@pytest.mark.parametrize("judgment", ["", " \t", {"provider": "typesafe"}])
def test_participation_requires_an_alias_not_a_backend_object(judgment: object) -> None:
    """Inline backend objects and blank references are not supported aliases."""
    with pytest.raises(ValidationError, match="judgment"):
        ParticipationConfig.model_validate({"judgment": judgment})
