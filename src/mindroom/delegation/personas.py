"""Agent-authored subagent personas and the workspace profile files that store them.

A persona replaces only a child's presentation, its system prompt, visible
tools, skills, and searched knowledge bases; the child keeps the caller's own
principal, so it never reaches more than the caller can.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.config.tool_aliases import canonical_tool_names
from mindroom.delegation.state import SubagentPersona
from mindroom.knowledge.search import KNOWLEDGE_SEARCH_TOOL_NAME
from mindroom.knowledge.utils import semantic_agent_knowledge_base_ids
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.declarations import ToolAuthoredOverrideValidator
from mindroom.tool_system.runtime_context import live_plugins
from mindroom.tool_system.skills import (
    SKILL_FUNCTION_NAMES,
    SkillMarkdownError,
    build_skills_toolkit,
    parse_skill_markdown,
    workspace_entry_names,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

    from mindroom.agent_modes import AgentMode
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild, PersonaSourceKind
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "caller_knowledge_names",
    "caller_skill_names",
    "caller_toolkit_names",
    "declared_function_names",
    "follow_up_refusal",
    "list_profiles",
    "missing_persona_tool",
    "persona_allows",
    "persona_tool_policy",
    "render_profile_listing",
    "require_built_persona_tools",
    "resolve_persona_request",
]

_MAX_PERSONA_PROMPT_BYTES = 64 << 10
_PROFILE_DIRNAME = "subagents"
_PROFILE_SUFFIX = ".md"
_MAX_PROFILE_FILE_BYTES = 64 << 10
_MAX_PROFILES = 256
_MAX_LISTED_PROFILE_BYTES = 1 << 20
_MAX_DESCRIPTION_CHARS = 1024
_MAX_LISTING_CHARS = 2000
_PROFILE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_PROFILE_KEYS = frozenset({"description", "tools", "skills", "knowledge", "model", "mode"})
_MODES: tuple[AgentMode, ...] = ("standard", "minimal")
# Generated functions an authored persona keeps beside an explicit tool list; each loads only when kept.
_GENERATED_PERSONA_FUNCTIONS = SKILL_FUNCTION_NAMES | {KNOWLEDGE_SEARCH_TOOL_NAME}
_NAME_RULE = "profile names use lowercase letters, digits, '-', and '_', at most 64 characters"


class _PersonaError(ValueError):
    """A persona or profile that cannot be used; the message is user-facing."""


@dataclass(frozen=True)
class _PersonaProfile:
    """One valid ``subagents/<name>.md`` file."""

    name: str
    description: str
    persona: SubagentPersona
    model: str | None
    mode: AgentMode | None


@dataclass(frozen=True)
class _InvalidPersonaProfile:
    """One profile file the agent must fix before it can run."""

    name: str
    reason: str


def _system_prompt(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = "Cannot delegate: system_prompt must be a non-empty string."
        raise _PersonaError(msg)
    if len(value.encode()) > _MAX_PERSONA_PROMPT_BYTES:
        msg = "Cannot delegate: system_prompt exceeds 64 KiB."
        raise _PersonaError(msg)
    return value


def _name_entries(value: object, argument: str, noun: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not all(isinstance(entry, str) and entry.strip() for entry in value):
        msg = f"Cannot delegate: {argument} must be a list of {noun} names."
        raise _PersonaError(msg)
    return tuple(dict.fromkeys(cast("str", entry).strip() for entry in value))


def _inline_persona(
    system_prompt: object,
    tools: object,
    skills: object,
    knowledge: object,
    *,
    source_kind: PersonaSourceKind = "inline",
    source_name: str = "",
) -> SubagentPersona:
    """Validate an authored prompt and optional tool, skill, and knowledge base lists into a persona."""
    return SubagentPersona(
        source_kind=source_kind,
        source_name=source_name,
        system_prompt=_system_prompt(system_prompt),
        tools=_name_entries(tools, "tools", "tool"),
        skills=_name_entries(skills, "skills", "skill"),
        knowledge=_name_entries(knowledge, "knowledge", "knowledge base"),
    )


def _parse_profile(name: str, content: str) -> _PersonaProfile:
    """Parse one profile file; ``_PersonaError`` carries the reason it is invalid."""
    try:
        frontmatter, body = parse_skill_markdown(content)
    except SkillMarkdownError as exc:
        msg = "it must start with a YAML mapping between --- lines"
        raise _PersonaError(msg) from exc
    unknown = sorted(map(str, set(frontmatter) - _PROFILE_KEYS))
    if unknown:
        msg = f"unsupported frontmatter keys: {', '.join(unknown)}"
        raise _PersonaError(msg)
    description = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip():
        msg = "description is required"
        raise _PersonaError(msg)
    if len(description) > _MAX_DESCRIPTION_CHARS:
        msg = f"description exceeds {_MAX_DESCRIPTION_CHARS} characters"
        raise _PersonaError(msg)
    model = frontmatter.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        msg = "model must be a model name"
        raise _PersonaError(msg)
    mode = frontmatter.get("mode")
    if mode is not None and mode not in _MODES:
        msg = "mode must be standard or minimal"
        raise _PersonaError(msg)
    if not body:
        msg = "the body after the frontmatter is the system prompt and must not be empty"
        raise _PersonaError(msg)
    try:
        persona = _inline_persona(
            body,
            frontmatter.get("tools"),
            frontmatter.get("skills"),
            frontmatter.get("knowledge"),
            source_kind="profile",
            source_name=name,
        )
    except _PersonaError as exc:
        msg = str(exc).removeprefix("Cannot delegate: ").removesuffix(".")
        raise _PersonaError(msg) from exc
    return _PersonaProfile(
        name=name,
        description=description.strip(),
        persona=persona,
        model=model.strip() if isinstance(model, str) else None,
        mode=cast("AgentMode | None", mode),
    )


def _read_profile(  # noqa: PLR0911 - each refusal is its own reason
    directory_fd: int,
    name: str,
) -> tuple[_PersonaProfile | _InvalidPersonaProfile | None, int]:
    """Read one profile below its pinned directory with the bytes read; None when the file is absent."""
    if not _PROFILE_NAME.fullmatch(name):
        # A planted filename can hold control characters or undecodable bytes that every model request would carry.
        return _InvalidPersonaProfile(name=name.encode("unicode_escape").decode(), reason=_NAME_RULE), 0
    try:
        data = read_regular_file_within_root(
            directory_fd,
            f"{name}{_PROFILE_SUFFIX}",
            max_bytes=_MAX_PROFILE_FILE_BYTES,
        )
    except FileNotFoundError:
        return None, 0
    except ValueError:
        return _InvalidPersonaProfile(name=name, reason="the file exceeds 64 KiB or is not a regular file"), 0
    except OSError:
        return _InvalidPersonaProfile(name=name, reason="the file cannot be read as a regular file"), 0
    try:
        return _parse_profile(name, data.decode()), len(data)
    except UnicodeDecodeError:
        return _InvalidPersonaProfile(name=name, reason="the file is not UTF-8 text"), len(data)
    except _PersonaError as exc:
        return _InvalidPersonaProfile(name=name, reason=str(exc)), len(data)


def list_profiles(workspace_root: Path) -> list[_PersonaProfile | _InvalidPersonaProfile]:
    """Read up to 256 profiles and 1 MiB from ``subagents/``, sorted by name, never following links.

    Profiles past either limit are left out of the listing but still load by name.
    """
    entries: list[_PersonaProfile | _InvalidPersonaProfile] = []
    remaining = _MAX_LISTED_PROFILE_BYTES
    try:
        with open_directory_within_root(workspace_root, _PROFILE_DIRNAME) as directory_fd:
            names = [
                entry.removesuffix(_PROFILE_SUFFIX)
                for entry in workspace_entry_names(directory_fd, directories=False).names
                if entry.endswith(_PROFILE_SUFFIX)
            ]
            for name in names[:_MAX_PROFILES]:
                entry, size = _read_profile(directory_fd, name)
                remaining -= size
                if remaining < 0:
                    break
                if entry is not None:
                    entries.append(entry)
    except OSError:
        return []
    return entries


def _load_profile(workspace_root: Path, name: str) -> _PersonaProfile:
    """Read one named profile, raising ``_PersonaError`` with the user-facing reason."""
    if not _PROFILE_NAME.fullmatch(name):
        msg = f"Cannot delegate: {_NAME_RULE}."
        raise _PersonaError(msg)
    not_found = f"Cannot delegate: subagent profile '{name}' was not found in {_PROFILE_DIRNAME}/."
    try:
        with open_directory_within_root(workspace_root, _PROFILE_DIRNAME) as directory_fd:
            entry, _size = _read_profile(directory_fd, name)
    except OSError:
        entry = None
    if entry is None:
        raise _PersonaError(not_found)
    if isinstance(entry, _InvalidPersonaProfile):
        msg = f"Cannot delegate: subagent profile '{name}' is invalid: {entry.reason}."
        raise _PersonaError(msg)
    return entry


def render_profile_listing(entries: Sequence[_PersonaProfile | _InvalidPersonaProfile]) -> str:
    """Render profiles for the `run_subagent` profile parameter, bounded to 2,000 characters."""
    # Each entry stays on one line, so a description or parse error cannot add entries of its own.
    lines = [
        " ".join(
            f"- {entry.name}: {entry.description}".split()
            if isinstance(entry, _PersonaProfile)
            else f"- {entry.name} (invalid: {entry.reason})".split(),
        )
        for entry in entries
    ]
    listing = "\n".join(lines)
    if len(listing) <= _MAX_LISTING_CHARS:
        return listing
    return f"Too many subagent profiles to list are saved in {_PROFILE_DIRNAME}/; list that directory to see them."


def caller_toolkit_names(
    agent_name: str,
    config: Config,
    tools: ToolRegistry,
    *,
    delegation_depth: int,
) -> dict[str, tuple[str, ...] | None]:
    """Return every toolkit this agent may use, deferred toolkits included, with the functions each declares.

    Matrix room tools are listed too; a child naming one outside a Matrix room refuses to start.
    The deferred-tool manager is not, since an explicit tool list loads every toolkit it names.
    """
    if agent_name not in config.agents:
        # A reload can remove the caller mid-response; its copies then have no tools to inherit.
        return {}
    agent_tools = resolve_agent_tools(config, agent_name, tools)
    names = agent_tools.toolkit_names(agent_tools.candidates(depth=delegation_depth))
    return {
        name: tuple(toolkit.functions)
        if (toolkit := agent_tools.local_toolkits.get(name)) is not None
        else declared_function_names(name, tools)
        for name in names
    }


def caller_skill_names(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    workspace_root: Path,
) -> list[str]:
    """Return every skill this agent may use: its configured skills and the skills in its workspace."""
    if agent_name not in config.agents:
        return []
    toolkit = build_skills_toolkit(
        agent_name,
        config,
        workspace_root=workspace_root,
        plugin_skill_roots=live_plugins(config, runtime_paths).skill_roots,
    )
    return [] if toolkit is None else [skill.name for skill in toolkit.skills]


def caller_knowledge_names(agent_name: str, config: Config) -> list[str]:
    """Return the knowledge bases this agent can search."""
    if agent_name not in config.agents:
        return []
    return list(semantic_agent_knowledge_base_ids(agent_name, config))


def declared_function_names(toolkit: str, tools: ToolRegistry) -> tuple[str, ...] | None:
    """Return the functions a toolkit of ``tools`` declares up front, or None when they are known only once it is built.

    An MCP toolkit discovers its functions from its server, so its metadata may list only bridge functions.
    """
    metadata = tools.get(toolkit)
    if (
        metadata is None
        or not metadata.function_names
        or metadata.authored_override_validator == ToolAuthoredOverrideValidator.MCP
    ):
        return None
    return metadata.function_names


def persona_allows(entries: tuple[str, ...], toolkit: str, function: str) -> bool:
    """Return whether persona entries keep one function of one concrete toolkit."""
    return toolkit in entries or f"{toolkit}.{function}" in entries


def missing_persona_tool(
    tools: tuple[str, ...] | None,
    available_toolkits: Mapping[str, tuple[str, ...] | None],
    cap: tuple[str, ...] | None = None,
) -> str | None:
    """Return the first entry naming neither a caller toolkit nor a function it declares, or outside ``cap``.

    ``available_toolkits`` maps each caller toolkit to the functions it declares, None when known only once built.
    """
    for entry in tools or ():
        toolkit, separator, function = entry.partition(".")
        declared = available_toolkits.get(toolkit)
        known = toolkit in available_toolkits and (
            not separator or (bool(function) and (declared is None or function in declared))
        )
        if not known or (cap is not None and entry not in cap and toolkit not in cap):
            return entry
    return None


def _validate_persona_tools(
    tools: tuple[str, ...] | None,
    available_toolkits: Mapping[str, tuple[str, ...] | None],
    cap: tuple[str, ...] | None,
) -> None:
    """Require every entry to name one of the caller's toolkits, or a known function of one, within ``cap``."""
    entry = missing_persona_tool(tools, available_toolkits, cap)
    if entry is not None:
        # A cap entry the caller has since lost is no longer theirs to offer.
        yours = (
            [kept for kept in cap if kept.partition(".")[0] in available_toolkits]
            if cap is not None
            else sorted(available_toolkits)
        )
        msg = f"Cannot delegate: unknown tool '{entry}'. Your tools: {', '.join(yours) or 'none'}."
        raise _PersonaError(msg)


def require_built_persona_tools(
    tools: tuple[str, ...],
    built: Mapping[str, Collection[str]],
    left_out: Mapping[str, Collection[str]],
) -> None:
    """Refuse to start an authored child without every tool it names, whatever removed it.

    ``built`` maps each toolkit the child built to its functions after the caller's filters, and ``left_out`` the
    functions the build left out of them because another toolkit offers their name.
    """
    for entry in tools:
        toolkit, separator, function = entry.partition(".")
        if toolkit not in built or (
            separator and (function not in built[toolkit] or function in left_out.get(toolkit, ()))
        ):
            msg = f"Cannot delegate: tool '{entry}' is not available to you."
            raise _PersonaError(msg)


def follow_up_refusal(
    persona: SubagentPersona | None,
    agent_name: str,
    config: Config,
    tools: ToolRegistry,
    *,
    delegation_depth: int,
) -> str | None:
    """Refuse a follow-up of a workflow participant, or once the caller lost a tool its subagent names."""
    if persona is not None and persona.source_kind == "workflow":
        # A participant's tools are usable only under its workflow's pre-approval.
        return "Subagent belongs to a Dynamic Workflow run and cannot be continued outside it; start a new subagent."
    if persona is None or persona.tools is None:
        return None
    available = caller_toolkit_names(agent_name, config, tools, delegation_depth=delegation_depth)
    missing = missing_persona_tool(persona.tools, available)
    return (
        None if missing is None else f"Subagent tool '{missing}' is no longer available to you; start a new subagent."
    )


def _self_only_refusal(agent_name: str) -> str:
    """Explain that a caller may author only its own subagents."""
    return (
        f"Cannot author a subagent for '{agent_name}': "
        "system_prompt, tools, skills, knowledge, and profile apply only to yourself."
    )


@dataclass(frozen=True)
class _PersonaRequest:
    """The persona, model, and mode one ``run_subagent`` call asks for."""

    persona: SubagentPersona | None
    model: str | None
    agent_mode: AgentMode


def resolve_persona_request(  # noqa: C901, PLR0911, PLR0912
    *,
    caller_name: str,
    agent_name: str,
    system_prompt: object,
    tools: object,
    skills: object,
    knowledge: object,
    profile: object,
    model: str | None,
    minimal: bool | None,
    workspace_root: Callable[[], Path],
    available_toolkits: Callable[[], Mapping[str, tuple[str, ...] | None]],
    available_skills: Callable[[], Sequence[str]],
    available_knowledge: Callable[[], Sequence[str]],
    cap: SubagentPersona | None,
    source: DelegationChild | None = None,
) -> _PersonaRequest | str:
    """Resolve ``run_subagent`` authoring arguments, returning a user-facing refusal when they are invalid.

    ``cap`` is the persona of the authored subagent making this call, if any: copies it authors stay
    within its tools, skills, and knowledge bases, and while it lists any, it cannot start an unauthored copy.
    ``workspace_root`` returns the caller's workspace, which is resolved only to read a profile.
    """
    mode: AgentMode = "minimal" if minimal else "standard"
    if minimal is None and source is not None:
        mode = source.agent_mode
    # Some models fill every optional argument; empty values author nothing.
    system_prompt = system_prompt or None
    profile = profile or None
    if system_prompt is None:
        tools, skills, knowledge = tools or None, skills or None, knowledge or None
    inherited = None
    if all(arg is None for arg in (system_prompt, tools, skills, knowledge, profile)) and source is not None:
        inherited = source.persona or (cap if agent_name == caller_name else None)
    if all(arg is None for arg in (system_prompt, tools, skills, knowledge, profile, inherited)):
        restricted = cap is not None and (cap.tools is not None or cap.skills is not None or cap.knowledge is not None)
        if restricted and agent_name == caller_name:
            return (
                f"Cannot start a configured copy of '{agent_name}' from an authored subagent; "
                "pass system_prompt or profile so the copy stays within your tools, skills, and knowledge."
            )
        return _PersonaRequest(persona=None, model=model, agent_mode=mode)
    if agent_name != caller_name:
        return _self_only_refusal(agent_name)
    inline = (system_prompt, tools, skills, knowledge)
    if profile is not None and any(value is not None for value in inline):
        return "Cannot delegate: pass either profile or system_prompt, tools, skills, and knowledge, not both."
    try:
        if inherited is not None:
            persona = inherited
        elif profile is None:
            persona = _inline_persona(system_prompt, tools, skills, knowledge)
            if persona.tools is not None:
                # Only tools this call names may say file or coding; a saved profile or snapshot is read as written.
                persona = replace(persona, tools=canonical_tool_names(persona.tools))
        elif not isinstance(profile, str):
            return "Cannot delegate: profile must be a profile name."
        else:
            loaded = _load_profile(workspace_root(), profile)
            persona = loaded.persona
            model = loaded.model if model is None else model
            if loaded.mode is not None and (minimal is None or (source is None and not minimal)):
                mode = loaded.mode
        persona = _capped_persona(persona, available_toolkits(), available_skills, available_knowledge, cap)
        _require_minimal_shell(persona, mode)
    except _PersonaError as exc:
        return str(exc)
    return _PersonaRequest(persona=persona, model=model, agent_mode=mode)


def _require_minimal_shell(persona: SubagentPersona, mode: AgentMode) -> None:
    """Refuse a minimal persona whose tool list drops shell, which minimal mode runs through."""
    tools = persona.tools
    if mode != "minimal" or tools is None:
        return
    if persona_allows(tools, "shell", SHELL_FUNCTION):
        return
    msg = (
        "Cannot delegate: a minimal subagent runs its tools through shell, so its tools must include shell or "
        f"shell.{SHELL_FUNCTION}; use standard mode for a subagent without shell."
    )
    raise _PersonaError(msg)


def _capped_persona(
    persona: SubagentPersona,
    available_toolkits: Mapping[str, tuple[str, ...] | None],
    available_skills: Callable[[], Sequence[str]],
    available_knowledge: Callable[[], Sequence[str]],
    cap: SubagentPersona | None,
) -> SubagentPersona:
    """Validate a persona's tools, skills, and knowledge against the caller and ``cap``, whose tools a persona without its own inherits.

    ``available_toolkits`` lists the caller's toolkits at the copy's depth, so a copy at the maximum
    depth inherits the cap's tools without ``delegate``; any other inherited tool the caller lost still refuses.
    """
    # Skills and knowledge resolve first, while persona.tools still says whether the author named tools.
    persona = _capped_persona_skills(persona, available_skills, cap.kept_skills if cap is not None else None)
    persona = replace(
        persona,
        knowledge=_capped_names(
            persona.kept_knowledge,
            cap.kept_knowledge if cap is not None else None,
            available_knowledge,
            ("knowledge base", "knowledge bases"),
        ),
    )
    cap_tools = cap.tools if cap is not None else None
    if persona.tools is None and cap_tools is not None:
        keep_delegate = "delegate" in available_toolkits
        tools = tuple(entry for entry in cap_tools if keep_delegate or entry.partition(".")[0] != "delegate")
        persona = replace(persona, tools=tools)
    _validate_persona_tools(persona.tools, available_toolkits, cap_tools)
    return persona


def _capped_persona_skills(
    persona: SubagentPersona,
    available_skills: Callable[[], Sequence[str]],
    skill_cap: tuple[str, ...] | None,
) -> SubagentPersona:
    """Freeze a persona's kept skills, requiring them to be caller skills within ``skill_cap``."""
    return replace(
        persona,
        skills=_capped_names(persona.kept_skills, skill_cap, available_skills, ("skill", "skills")),
    )


def _capped_names(
    kept: tuple[str, ...] | None,
    cap: tuple[str, ...] | None,
    available_names: Callable[[], Sequence[str]],
    nouns: tuple[str, str],
) -> tuple[str, ...] | None:
    """Freeze a persona's kept names, requiring them to be the caller's within ``cap``.

    A persona that keeps all of the caller's names inherits instead the ``cap`` names its caller still
    has, as a follow-up loads them. The caller's names are read only when the persona names or inherits some.
    """
    if kept is None and cap is not None:
        available = set(available_names()) if cap else set()
        return tuple(name for name in cap if name in available)
    if kept:
        available = set(available_names())
        for name in kept:
            if name not in available or (cap is not None and name not in cap):
                yours = [entry for entry in cap if entry in available] if cap is not None else sorted(available)
                msg = f"Cannot delegate: unknown {nouns[0]} '{name}'. Your {nouns[1]}: {', '.join(yours) or 'none'}."
                raise _PersonaError(msg)
    return kept


def persona_tool_policy(
    persona_tools: tuple[str, ...] | None,
    available_toolkits: Callable[[], Collection[str]],
    tool_function_filter: Callable[[ToolFunction], bool] | None,
) -> tuple[Callable[[ToolFunction], bool] | None, frozenset[str]]:
    """Narrow an agent's own tools to an authored persona's explicit list, returning the filter and toolkits to omit.

    The principal is unchanged. Toolkits the list never names are not built, nor is the deferred-tool manager, since
    a persona loads every toolkit it names. Other generated functions stay hidden, except those that load the
    persona's skills and search its knowledge, which exist only when it keeps them; toolkit functions
    are narrowed by concrete toolkit name while the toolkits are built.
    """
    if persona_tools is None:
        return tool_function_filter, frozenset()
    named = {entry.partition(".")[0] for entry in persona_tools}
    unused = {toolkit for toolkit in available_toolkits() if toolkit not in named}

    def visible(function: ToolFunction) -> bool:
        return (function.toolkit is not None or function.name in _GENERATED_PERSONA_FUNCTIONS) and (
            tool_function_filter is None or tool_function_filter(function)
        )

    return visible, frozenset({*unused, "dynamic_tools"})
