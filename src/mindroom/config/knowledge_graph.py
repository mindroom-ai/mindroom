"""Knowledge graph settings: extraction model and instructions, conversation ingestion, known names, and generation."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mindroom.config.schema_hints import dashboard_hint

__all__ = [
    "KNOWLEDGE_GRAPH_EDIT_ACTIONS",
    "KNOWLEDGE_GRAPH_READ_ACTIONS",
    "KNOWLEDGE_GRAPH_SOURCE_ID",
    "KnowledgeGraphConfig",
    "KnowledgeGraphIngestConfig",
]

# The knowledge_graph tool's read and edit actions; edit actions require knowledge_graph_edits.
KNOWLEDGE_GRAPH_READ_ACTIONS = ("search", "entity")
KNOWLEDGE_GRAPH_EDIT_ACTIONS = ("update_summary", "merge", "delete_fact", "delete_entity")
# The source that labels a graph-enabled agent's graph facts among its knowledge-search results.
KNOWLEDGE_GRAPH_SOURCE_ID = "knowledge_graph"


class KnowledgeGraphIngestConfig(BaseModel):
    """How the background worker turns finished conversation turns into graph episodes."""

    model_config = ConfigDict(extra="forbid")

    interval_seconds: int = Field(
        default=600,
        ge=30,
        description="How often to check a graph whose last ingestion pass ingested nothing; one that did is followed at once",
    )
    # At least a second, so a conversation updated after a pass always carries a later update time than it had then.
    idle_seconds: int = Field(
        default=120,
        ge=1,
        description="Seconds a conversation must be idle before its new turns are ingested",
    )
    max_sessions_per_cycle: int = Field(default=10, ge=1, description="Conversations each graph ingests per pass")
    max_episode_chars: int = Field(
        default=24000,
        ge=1000,
        le=60000,
        description="Largest episode sent for extraction, in characters; a longer turn is split into several episodes",
    )
    max_tool_result_chars: int = Field(
        default=4000,
        ge=100,
        description="Characters kept from each tool result",
    )
    backfill_days: int = Field(
        default=7,
        ge=0,
        description="A new graph starts from conversations active within this many days",
    )

    @model_validator(mode="after")
    def fit_tool_results_in_episodes(self) -> Self:
        """Keep room for a whole tool result in an episode, so the episode limit never cuts one further."""
        if self.max_tool_result_chars * 2 > self.max_episode_chars:
            msg = "max_tool_result_chars must be at most half of max_episode_chars"
            raise ValueError(msg)
        return self


class KnowledgeGraphConfig(BaseModel):
    """The Graphiti knowledge graph that graph-enabled agents build from their conversations and exploration."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(
        default=None,
        description="Model alias that extracts entities and facts; required when any agent enables the graph",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    extraction_instructions: str = Field(
        default="",
        description=(
            "Instructions added to the built-in ones when extracting entities and facts, such as which topics, systems, "
            "or kinds of facts matter most"
        ),
        json_schema_extra=dashboard_hint(multiline=True),
    )
    ingest: KnowledgeGraphIngestConfig = Field(
        default_factory=KnowledgeGraphIngestConfig,
        description="Conversation ingestion settings",
    )
    generation: int = Field(
        default=0,
        ge=0,
        description=(
            "Raise to start every graph over from the conversations within backfill_days; new replies and calls read "
            "the new graphs"
        ),
    )
    aliases: dict[str, list[str]] = Field(
        default_factory=dict,
        description="One name per person, agent, or thing, mapped to its other names, Matrix IDs, and agent keys",
    )

    @field_validator("aliases")
    @classmethod
    def give_each_name_one_entry(cls, aliases: dict[str, list[str]]) -> dict[str, list[str]]:
        """Keep each name and alias on one line and each alias, in any letter case, with one entry."""
        taken = {name.casefold() for name in aliases}
        for name, others in aliases.items():
            for word in (name, *others):
                if not word or word != " ".join(word.split()):
                    msg = f"knowledge_graph.aliases {word!r} must be non-empty, with single spaces"
                    raise ValueError(msg)
            # A name labels a speaker in conversation episodes, and Graphiti reads a speaker up to the first colon.
            if ":" in name:
                msg = f"knowledge_graph.aliases name {name!r} must not contain a colon"
                raise ValueError(msg)
            for alias in {alias.casefold() for alias in others} - {name.casefold()}:
                if alias in taken:
                    msg = f"knowledge_graph.aliases {alias!r} is another entry's name or alias"
                    raise ValueError(msg)
                taken.add(alias)
        return aliases
