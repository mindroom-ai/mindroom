"""The model one turn runs: an explicit choice, a saved thread or room choice, or the authored model, then the budget."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from mindroom.budgets.monitor import budget_model
from mindroom.config.model_policy import check_model_allowed
from mindroom.config.resolution import entity_model_name
from mindroom.entity_resolution import resolve_room_scoped_value
from mindroom.room_settings import resolve_room_model_override
from mindroom.thread_models import resolve_thread_model_override

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import ModelSelectionSource

__all__ = [
    "ModelScope",
    "TeamTurnModelSelection",
    "TurnBudget",
    "TurnModel",
    "resolve_inherited_model",
    "resolve_team_turn_models",
    "resolve_turn_model",
]

_AD_HOC_MODEL_NAME = "default"

# What chose a model an entity inherits in a room without a thread choice.
type _InheritedModelSource = Literal["room", "room_config", "agent"]


@dataclass(frozen=True)
class ModelScope:
    """Whose turn it is and where, plus any model chosen for it before resolution.

    ``entity`` names the agent, configured team, or router that owns the turn's model; a team an agent hosts names
    that agent. None is an ad hoc history scope with no owning entity, which runs the default model.
    ``explicit`` is a model already chosen for this turn: a scheduled model, a continuation's model, or a switch.
    ``explicit_context_window`` keeps the caller's planned history window if the budget doesn't swap the model.
    """

    entity: str | None
    room_id: str | None = None
    thread_id: str | None = None
    explicit: str | None = None
    explicit_context_window: int | None = None
    planned: str | None = None


@dataclass(frozen=True)
class TurnBudget:
    """The requester whose monthly budget a turn spends; without a monitor, configured caps apply against zero spend."""

    monitor: BudgetMonitor | None
    requester_id: str | None
    log_fallback: bool = True


@dataclass(frozen=True)
class TurnModel:
    """The model a turn runs and the one it asked for before the budget, with that model's context window."""

    model_name: str
    requested_model_name: str
    context_window: int | None
    # An explicit choice, a thread override, or the room's `model` setting chose the requested model.
    overridden: bool
    source: ModelSelectionSource = field(default="agent", compare=False)

    @property
    def budget_fallback_from(self) -> str | None:
        """Return the requested model only when the budget replaced it."""
        return self.requested_model_name if self.requested_model_name != self.model_name else None


@dataclass(frozen=True)
class TeamTurnModelSelection:
    """Model aliases frozen together for one team turn."""

    team_model_name: str
    member_model_names: dict[str, str]
    budget_fallback_from: str | None = field(default=None, compare=False)


def _thread_model(config: Config, runtime_paths: RuntimePaths, scope: ModelScope) -> str | None:
    if scope.entity is None or scope.thread_id is None:
        return None
    return resolve_thread_model_override(runtime_paths, scope.thread_id, config=config).active.get(scope.entity)


def _requested_choice(
    config: Config,
    runtime_paths: RuntimePaths,
    scope: ModelScope,
) -> tuple[str, ModelSelectionSource]:
    if scope.explicit is not None:
        return scope.explicit, "explicit"
    if scope.entity is None:
        return _AD_HOC_MODEL_NAME, "agent"
    # The authored model also checks that the entity exists, so an unknown name never runs any model.
    authored = entity_model_name(config, scope.entity)
    thread_model = _thread_model(config, runtime_paths, scope)
    if thread_model is not None:
        return thread_model, "thread"
    if scope.room_id is not None:
        room_override = resolve_room_model_override(
            runtime_paths,
            scope.room_id,
            configured_models=config.models,
        ).active
        if room_override is not None:
            return room_override, "room"
    if scope.planned is not None:
        return scope.planned, "planned"
    room_model = resolve_room_scoped_value(config.room_models, scope.room_id, runtime_paths) if scope.room_id else None
    return (room_model, "room_config") if room_model else (authored, "agent")


def _requested_model(config: Config, runtime_paths: RuntimePaths, scope: ModelScope) -> tuple[str, bool]:
    requested, source = _requested_choice(config, runtime_paths, scope)
    return requested, source in ("explicit", "thread", "room")


def resolve_inherited_model(
    config: Config,
    runtime_paths: RuntimePaths,
    entity: str,
    room_id: str,
) -> tuple[str, _InheritedModelSource]:
    """Return the model ``entity`` runs in a room without a thread choice, and what chose it, from one read.

    The source is the room's `model` setting, its authored `room_models` entry, or the entity's own model.
    """
    model_name, source = _requested_choice(config, runtime_paths, ModelScope(entity=entity, room_id=room_id))
    # A scope without a thread or an explicit choice never names either.
    assert source not in ("explicit", "thread", "planned")
    return model_name, source


def _budgeted(config: Config, runtime_paths: RuntimePaths, model_name: str, budget: TurnBudget | None) -> str:
    if budget is None:
        return model_name
    return budget_model(
        config,
        runtime_paths,
        budget.monitor,
        budget.requester_id,
        model_name,
        log_fallback=budget.log_fallback,
    )


def resolve_turn_model(
    config: Config,
    runtime_paths: RuntimePaths,
    scope: ModelScope,
    budget: TurnBudget | None,
) -> TurnModel:
    """Return the model one entity's turn runs.

    Precedence: an explicit choice, the thread's saved choice for the entity, the room's `model` setting, a per-turn
    plan, the authored `room_models` entry, then the agent's authored model; the budget may then swap in its fallback.
    ``budget`` None skips the budget, for a turn that runs a model already budgeted or no requester's turn.

    A model the entity's ``allowed_models`` fence refuses raises ``ModelPolicyError`` rather than running or being
    silently replaced, so a saved override stays visible until its requester clears it.
    """
    requested, source = _requested_choice(config, runtime_paths, scope)
    if scope.entity is not None:
        _require_allowed(config, scope.entity, requested, source=source)
    model_name = _budgeted(config, runtime_paths, requested, budget)
    if scope.entity is not None and budget is not None and model_name != requested:
        _require_allowed(config, scope.entity, model_name, source="budget")
    context_window = (
        scope.explicit_context_window
        if scope.explicit_context_window is not None and model_name == requested
        else config.get_model_context_window(model_name)
    )
    return TurnModel(
        model_name=model_name,
        requested_model_name=requested,
        context_window=context_window,
        overridden=source in ("explicit", "thread", "room"),
        source=source,
    )


def _require_allowed(config: Config, entity: str, reference: str, *, source: str) -> None:
    """Refuse a model this entity's fence does not allow, naming what chose it."""
    if denial := check_model_allowed(config, entity, reference, site=f"turn model ({source})"):
        raise denial


def resolve_team_turn_models(
    config: Config,
    runtime_paths: RuntimePaths,
    scope: ModelScope,
    member_names: Sequence[str],
    budget: TurnBudget | None,
) -> TeamTurnModelSelection:
    """Freeze the models of one team turn: its owner's and each member's, each under the requester's budget.

    An explicit choice, or a configured team's own thread choice, governs every member, because a configured team's
    access reaches its members. Otherwise the team resolves its own model and each member resolves its own.
    """
    explicit = scope.explicit
    if explicit is None and scope.entity in config.teams:
        explicit = _thread_model(config, runtime_paths, scope)
    if explicit is not None:
        team_requested = explicit
        member_requested = dict.fromkeys(member_names, explicit)
    else:
        team_requested, team_source = _requested_choice(config, runtime_paths, scope)
        member_requested = {
            member: _requested_model(
                config,
                runtime_paths,
                ModelScope(entity=member, room_id=scope.room_id, thread_id=scope.thread_id),
            )[0]
            for member in member_names
        }
    # Check every requested model against its owner's fence before budgeting, so a disallowed choice refuses the
    # turn instead of being silently swapped for an allowed budget fallback.
    if scope.entity is not None:
        _require_allowed(config, scope.entity, team_requested, source="explicit" if explicit is not None else team_source)
    for member, requested in member_requested.items():
        _require_allowed(config, member, requested, source="explicit" if explicit is not None else "member")
    budgeted = {
        name: _budgeted(config, runtime_paths, name, budget) for name in {team_requested, *member_requested.values()}
    }
    if budget is not None:
        # A budget swap is a choice this turn runs, so it answers to the same fence as every other source.
        if scope.entity is not None and budgeted[team_requested] != team_requested:
            _require_allowed(config, scope.entity, budgeted[team_requested], source="budget")
        for member, chosen in member_requested.items():
            if budgeted[chosen] != chosen:
                _require_allowed(config, member, budgeted[chosen], source="budget")
    team_model_name = budgeted[team_requested]
    return TeamTurnModelSelection(
        team_model_name=team_model_name,
        member_model_names={member: budgeted[name] for member, name in member_requested.items()},
        budget_fallback_from=team_requested if team_model_name != team_requested else None,
    )
