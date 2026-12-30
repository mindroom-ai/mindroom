"""What Graphiti is told when it extracts an episode: the entity types and the extraction instructions.

Graphiti reads each type model's docstring as the type's description, and with its generic ``Entity`` type excluded it
asks the extractor to give every node one of these types or to leave it out. That steers the model; it is not a filter.
An edge endpoint the model names without listing it as a node still becomes an untyped ``Entity`` node, because Graphiti
never checks the exclusion for it, and MindRoom does not clean such untyped entities up yet. This module imports only
pydantic, so it loads without the optional Graphiti dependency.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.knowledge_graph.names import KnownEntity

__all__ = [
    "ENTITY_TYPES",
    "EXCLUDED_ENTITY_TYPES",
    "Account",
    "Agent",
    "Document",
    "Event",
    "Location",
    "Organization",
    "Person",
    "Product",
    "Project",
    "extraction_instructions",
]


class Person(BaseModel):
    """A human being. A handle, Matrix ID, or email address names whoever it belongs to, a person or an agent, and is never an entity of its own."""


class Agent(BaseModel):
    """An AI assistant or bot that takes part in conversations, named by its name, never by its Matrix ID."""


class Organization(BaseModel):
    """A company, institution, or other group of people, never a single person or a web address."""


class Location(BaseModel):
    """A physical place, such as a city, a country, or a building, never a file path, URL, or chat room."""


class Event(BaseModel):
    """Something that happens at a time, such as a meeting, a trip, or an incident, never a commit, release tag, or branch."""


class Project(BaseModel):
    """A piece of work with a goal that people or agents carry out together, never a repository path or URL."""


class Product(BaseModel):
    """Software, a service, a device, or a vehicle, never a file, URL, command, or configuration key."""


class Document(BaseModel):
    """A named report, article, contract, issue, or pull request, never a file path or source file."""


class Account(BaseModel):
    """A financial or online account, never a handle, Matrix ID, or email address, which names whoever it belongs to."""


ENTITY_TYPES: dict[str, type[BaseModel]] = {
    "Person": Person,
    "Agent": Agent,
    "Organization": Organization,
    "Location": Location,
    "Event": Event,
    "Project": Project,
    "Product": Product,
    "Document": Document,
    "Account": Account,
}

# Graphiti's generic type; excluding it removes it from the types the extractor is asked to choose from. Graphiti does
# not check it for an edge endpoint the model names without listing it as a node, so such a node stays untyped.
EXCLUDED_ENTITY_TYPES = ["Entity"]

# Appended to Graphiti's node and edge extraction prompts, before any instructions the operator configures and the
# names of the episode's known entities.
_BUILT_IN_INSTRUCTIONS = """\
Name each person, agent, organization, and project by its full name when the text gives one, and use that same name every time.
Never create entities for file paths, source files, URLs, environment variables, configuration keys, commit hashes, branch names, command lines, or log files; mention them inside the facts that use them.
Date each fact by when it happened or held, as the text states or implies, never by when it was discussed. When a document states dates, use them.
{authorship}
Never create facts about an assistant's own lookups and housekeeping, such as searches, reads, notes it saved, and tool calls, about its access, accounts, tools, configuration, or instructions, about progress or counts in its own tasks, or about what a search or listing returned; extract the knowledge they contain instead. Something the assistant did that changed things for others, such as sending a message or filing an issue, is a fact."""

_LABELED_AUTHORS = (
    "Lines from a speaker listed below as an agent are written by an AI assistant. "
    "Record the facts it reports about their subjects, never as something the assistant said, found, or reported."
)
_UNATTRIBUTED_TEXT = "Do not guess who wrote this text or resolve first-person references to an unnamed person."


def extraction_instructions(configured: str, known: Sequence[KnownEntity], *, unattributed: bool = False) -> str:
    """Return the built-in instructions, the operator's own when set, and the one name to use for each known entity.

    The rules come before the episode's names, with authorship guidance determined by the text's source.
    """
    lines = [_BUILT_IN_INSTRUCTIONS.format(authorship=_UNATTRIBUTED_TEXT if unattributed else _LABELED_AUTHORS)]
    if extra := configured.strip():
        lines.append(extra)
    lines.append("When the text mentions one of these, use exactly this name:")
    for entity in known:
        details: list[str] = [entity.kind] if entity.kind else []
        if entity.aliases:
            details.append(f"also called {', '.join(entity.aliases)}")
        lines.append(f"- {entity.name} ({'; '.join(details)})" if details else f"- {entity.name}")
    return "\n".join(lines)
