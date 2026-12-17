"""Judgment over the router's already eligible responders."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Literal

from mindroom.agent_descriptions import describe_agent
from mindroom.ai_policy import AIPolicyError
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.judgment_resolution import router_judgment, router_override_replacement
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import entity_identity_registry
from mindroom.judgment.conversation import message_judgment_text
from mindroom.judgment.evaluator import create_choice_evaluator
from mindroom.judgment.state import ChoiceQuestion, JudgmentMessage, fit_judgment_request
from mindroom.providers.registry import model_policy_prerequisite, require_model_allowed
from mindroom.thread_utils import thread_participation_messages
from mindroom.tool_system.plugins import config_plugins
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

__all__ = ["ResponderSelection", "judge_responder", "judge_thread_responder", "resolve_router_model"]


@dataclass(frozen=True, slots=True)
class ResponderSelection:
    """An accepted selection, including an explicit no-fit outcome."""

    entity_name: str | None = None
    team_members: tuple[str, ...] = ()


@contextmanager
def resolve_router_model(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room_id: str | None,
    thread_id: str | None,
    purpose: Literal["routing", "judgment"],
) -> Iterator[str]:
    """Bind the requesterless model for ordinary routing or implicit thread judgment."""
    scope = ModelScope(entity=ROUTER_AGENT_NAME, room_id=room_id, thread_id=thread_id)
    turn = resolve_turn_model(config, runtime_paths, scope, None)
    if turn.source != "agent" and (replacement := router_override_replacement(config, turn.model_name)) is not None:
        try:
            require_model_allowed(config, turn.model_name, purpose=purpose)
        except AIPolicyError:
            # Retain the refused alias for judgment observers. The provider owns enforcement.
            pass
        else:
            # Substitution changes the route, never the primary's authorization, even across retries or reloads.
            with model_policy_prerequisite(turn.model_name):
                yield replacement
            return
    yield turn.model_name


async def judge_responder(
    message: str,
    candidates: list[str],
    config: Config,
    runtime_paths: RuntimePaths,
    thread_context: Sequence[ResolvedVisibleMessage] | None,
) -> ResponderSelection | None:
    """Return None to use ordinary routing, or an accepted candidate/no-fit choice."""
    settings = router_judgment(config)
    if settings is None or not 2 <= len(candidates) <= 253:
        return None
    choices = {f"candidate_{index}": name for index, name in enumerate(candidates)}
    tools = config_plugins(config, runtime_paths).tools
    question = ChoiceQuestion(
        id="responder_selection",
        instructions=(
            "Which eligible agent or team is best suited to handle the current request? "
            "Use recent conversation only to interpret the current request. "
            "Prefer one responder capable of handling the whole request, including its delegation capabilities."
        ),
        options=(
            *((key, describe_agent(name, config, tools)) for key, name in choices.items()),
            ("no_fit", "None of the eligible responders can usefully handle this request."),
            ("multiple", "The request needs multiple independent responders; no single candidate can handle it."),
        ),
    )
    aliases: dict[str, str] = {}
    history: list[JudgmentMessage] = []
    for item in (thread_context or ())[-3:]:
        text = message_judgment_text(item)
        if text is None:
            continue
        sender = aliases.setdefault(item.sender, f"speaker_{len(aliases) + 1}")
        history.append(JudgmentMessage("user", f"Recent conversation ({sender}):\n{text}"))
    request = fit_judgment_request(
        question,
        tuple(history),
        JudgmentMessage("user", f"Current request:\n{message}"),
        instructions="Select only a supplied option.",
        max_context_messages=3,
    )
    if request is None:
        return None
    evaluate = create_choice_evaluator(
        settings,
        config,
        runtime_paths,
        owner=f"{runtime_paths.storage_root}:router",
        question_id=question.id,
        threshold=config.router.threshold,
    )
    if evaluate is None:
        return None
    result = await evaluate(request)
    if result.failure is not None or result.decision is None or result.decision.option == "multiple":
        return None
    if result.decision.option == "no_fit":
        return ResponderSelection(None)
    name = choices.get(result.decision.option)
    return ResponderSelection(name) if name is not None else None


async def judge_thread_responder(
    message: str,
    candidates: Sequence[str],
    last_responder: str | tuple[str, ...] | None,
    config: Config,
    runtime_paths: RuntimePaths,
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    room_id: str | None = None,
    thread_id: str | None = None,
) -> ResponderSelection:
    """Choose a solo or joint reply in a multi-agent thread; history precedes the current request."""
    unsupported_agents = config.get_unsupported_team_agents(list(candidates), allow_direct_private_agents=False)
    team_members = tuple(name for name in candidates if name not in unsupported_agents)
    team = ResponderSelection(team_members=team_members) if len(team_members) >= 2 else None
    last_team = (
        last_responder
        if len(team_members) > 2 and isinstance(last_responder, tuple) and set(last_responder) < set(team_members)
        else None
    )
    fallback = (
        ResponderSelection(team_members=last_responder)
        if isinstance(last_responder, tuple)
        else ResponderSelection(
            last_responder if last_responder in candidates else (candidates[-1] if candidates else None),
        )
    )
    if not 2 <= len(candidates) <= 255 - (team is not None) - (last_team is not None):
        return fallback
    choices = {f"candidate_{index}": name for index, name in enumerate(candidates)}
    tools = config_plugins(config, runtime_paths).tools
    options = [
        (key, f"Only agent {name} replies. {describe_agent(name, config, tools)}") for key, name in choices.items()
    ]
    team_choices: dict[str, ResponderSelection] = {}
    if team is not None:
        team_choices["team"] = team
        options.append(
            (
                "team",
                "Both/all participating agents reply together as a team. Choose when the user asks what multiple agents "
                "think or recommend ('what do you both think/recommend'), assigns tasks to multiple agents in one message, "
                "or asks a follow-up to a joint comparison that needs multiple domains.",
            ),
        )
    last_label = (
        "team" if isinstance(last_responder, tuple) else (f"agent {last_responder}" if last_responder else "none")
    )
    if last_team is not None:
        last_members = ", ".join(last_team)
        options.append(("last_team", f"Continue with agents {last_members} replying together as the same team."))
        team_choices["last_team"] = ResponderSelection(team_members=last_team)
        last_label = f"team ({last_members})"
    question = ChoiceQuestion(
        id="thread_responder",
        instructions=(
            "Decide who should answer the user's latest message in this multi-agent thread: "
            "one specific participating agent, or the participating agents together as a team."
        ),
        options=tuple(options),
    )
    guidance = (
        f"The most recent reply came from: {last_label}. "
        "If the user addresses a specific agent by name, pick that agent. "
        "If the user asks for one agent's domain or action alone, pick only that agent. "
        "If the user sends a brief direct follow-up ('yes', 'do it', 'why?', 'does that include X?'), keep the most recent responder. "
        "Pick team when the user asks for both/all agents' views or recommendations, asks multiple agents to work together, "
        "or continues a multi-agent comparison."
    )
    registry = entity_identity_registry(config, runtime_paths)
    recent = islice(thread_participation_messages(reversed(thread_history), config, registry, room_id=room_id), 6)
    history: list[JudgmentMessage] = []
    for item, name, members in reversed(tuple(recent)):
        text = message_judgment_text(item)
        if text is None or name == ROUTER_AGENT_NAME:
            continue
        if name is None:
            history.append(JudgmentMessage("user", f"[user] {text}"))
        else:
            label = "team" if members is not None else name
            history.append(JudgmentMessage("assistant", f"[{label}] {text}"))
    request = fit_judgment_request(
        question,
        history,
        JudgmentMessage("user", f"[user] {message}"),
        instructions=guidance,
        max_context_messages=6,
    )
    if request is None:
        return fallback
    with ExitStack() as stack:
        settings = router_judgment(config) or LLMJudgmentConfig(
            provider="llm",
            model=stack.enter_context(
                resolve_router_model(config, runtime_paths, room_id=room_id, thread_id=thread_id, purpose="judgment"),
            ),
            timeout_seconds=5.0,
        )
        evaluate = create_choice_evaluator(
            settings,
            config,
            runtime_paths,
            owner=f"{runtime_paths.storage_root}:router",
            question_id=question.id,
            threshold=config.router.threshold,
        )
        if evaluate is None:
            return fallback
        result = await evaluate(request)
    if result.failure is not None or result.decision is None:
        return fallback
    option = result.decision.option
    name = choices.get(option)
    return ResponderSelection(name) if name is not None else team_choices.get(option, fallback)
