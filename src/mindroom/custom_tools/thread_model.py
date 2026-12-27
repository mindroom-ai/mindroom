"""Per-thread model switching tools for AI agents."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.authorization import addressable_responder_names
from mindroom.config.model_policy import check_model_allowed, selectable_models
from mindroom.config.models import split_model_reference, unsupported_level_message
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.delegation.lifecycle import running_child_run
from mindroom.thread_models import (
    THREAD_MODEL_STORAGE_ERROR,
    clear_thread_model_override,
    resolve_thread_model_override,
    set_thread_model_override,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tools.native_helpers import validate_action_params
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["ThreadModelTools"]

_Action = Literal["list", "get", "switch", "reset"]
_SwitchWhen = Literal["after-toolcall", "next-turn"]
_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "list": frozenset(),
    "get": frozenset(),
    "switch": frozenset({"model_name", "when"}),
    "reset": frozenset(),
}


class ThreadModelTools(Toolkit):
    """Tools for switching the model used by the requester's agents and teams in the current Matrix thread."""

    offer_background_after = False
    offer_output_path = False

    def __init__(self) -> None:
        super().__init__(
            name="thread_model",
            tools=[self.thread_model],
        )

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Mark `thread_model` non-strict and stop-capable so optional switch args stay optional."""
        if function.name == "thread_model":
            return replace(function, may_stop_run=True, strict=False)
        return function

    @staticmethod
    def _payload(status: str, **kwargs: object) -> str:
        return custom_tool_payload("thread_model", status, **kwargs)

    @classmethod
    def _thread_context(cls) -> tuple[ToolRuntimeContext, str] | str:
        if isinstance(context := tool_context_or_error(cls._payload, "Thread model"), str):
            return context
        if context.resolved_thread_id is None:
            return cls._payload("error", message="Thread model switching requires an active thread context.")
        return context, context.resolved_thread_id

    @staticmethod
    def _addressable_entities(context: ToolRuntimeContext) -> tuple[str, ...]:
        return addressable_responder_names(
            context.requester_id,
            context.room_id,
            context.config,
            context.runtime_paths,
            context.require_agent_reply_memberships(),
        )

    @classmethod
    def _available_models(cls, context: ToolRuntimeContext) -> list[str]:
        """Return live models every addressed entity and any delegated caller grant allow."""
        available = context.current_config.models.keys() & selectable_models(
            context.current_config,
            cls._addressable_entities(context),
        )
        if (allowed := cls._child_allowed_models(context)) is not None:
            available &= allowed
        return sorted(available)

    @staticmethod
    def _child_allowed_models(context: ToolRuntimeContext, *, immediate: bool = False) -> frozenset[str] | None:
        if (observation := running_child_run()) is None:
            return None
        caller_name = observation.child.caller_agent_name
        snapshot = context.config.agents.get(caller_name)
        caller = context.current_config.agents.get(caller_name) or snapshot
        allowed = caller.allowed_subagent_models if caller is not None else None
        # Only a pinned fork must exclude newly granted destinations for the current reply.
        if (
            immediate
            and observation.child.workflow_fork_policy is not None
            and snapshot is not None
            and (original := snapshot.allowed_subagent_models) is not None
        ):
            return frozenset(original) if allowed is None else frozenset(original).intersection(allowed)
        return None if allowed is None else frozenset(allowed)

    async def thread_model(  # noqa: PLR0911
        self,
        action: _Action,
        model_name: str | None = None,
        when: _SwitchWhen | None = None,
    ) -> str | ToolOutcome:
        """List models or inspect, switch, or reset this thread's model override.

        - `list`: list models the addressed entities may run, with providers and reasoning levels (works outside a thread).
        - `get`: inspect this thread's active/stale model override and the models its addressed entities may run.
        - `switch`: set thread model to `model_name` (`name` or `name@level`) until reset; `when` is `next-turn` (default) or `after-toolcall` to continue this reply now.
        - `reset`: clear override, restoring room selection.
        """
        if (
            error := validate_action_params(
                "thread_model",
                action,
                _ALLOWED_PARAMS,
                {"model_name": model_name, "when": when},
            )
        ) is not None:
            return self._payload("error", **({"action": action} if action in _ALLOWED_PARAMS else {}), message=error)
        if action == "list":
            return await self._list_models()
        if action == "get":
            return await self._get_thread_model()
        if action == "reset":
            return await self._reset_thread_model()
        if not isinstance(model_name, str) or not model_name.strip():
            return self._payload("error", action="switch", message="model_name is required for action='switch'.")
        resolved_when: _SwitchWhen = "next-turn" if when is None else when
        if resolved_when not in ("after-toolcall", "next-turn"):
            return self._payload(
                "error",
                action="switch",
                message=f"Unsupported when value {resolved_when!r}. Expected 'after-toolcall' or 'next-turn'.",
            )
        return await self._switch_thread_model(model_name.strip(), when=resolved_when)

    async def _list_models(self) -> str:
        if isinstance(context := tool_context_or_error(self._payload, "Thread model"), str):
            return context
        available = self._available_models(context)
        models = []
        for name in available:
            model = context.current_config.models[name]
            models.append(
                {
                    "name": name,
                    "provider": model.provider,
                    "model_id": model.id,
                    **({"reasoning": model.reasoning.model_dump()} if model.reasoning else {}),
                },
            )
        return self._payload("ok", action="list", models=models)

    async def _get_thread_model(self) -> str:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        override = resolve_thread_model_override(context.runtime_paths, thread_id, config=context.config)
        stale_fields: dict[str, object] = {}
        if override.stale:
            stale_fields["stale_overrides"] = override.stale
            stale_fields["note"] = (
                "Stale overrides name models that are no longer configured, so room-level model selection applies "
                "to those entities."
            )
        return self._payload(
            "ok",
            action="get",
            thread_id=thread_id,
            overrides=override.active,
            available_models=self._available_models(context),
            **stale_fields,
        )

    async def _switch_thread_model(
        self,
        model_name: str,
        *,
        when: _SwitchWhen = "next-turn",
    ) -> str | ToolOutcome:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        fixed_model = when == "after-toolcall" and context._resumed_team_reply and running_child_run() is None
        if fixed_model:
            when = "next-turn"
        # The turn runs on its own config while live reloads move on: a model removed since must not be saved for
        # later turns, and this turn cannot continue on one added since.
        current = context.current_config
        entity_names = self._addressable_entities(context)
        # One override covers every entity the requester may address, so it must suit all of them. The fence is read
        # from the live config, so a reload that tightened a fence since the turn started cannot save an override the
        # new fence would refuse for later turns.
        switchable = current.models.keys() & selectable_models(current, entity_names)
        allowed = self._child_allowed_models(context, immediate=when == "after-toolcall")
        if allowed is not None:
            switchable &= allowed
        available = sorted(switchable)
        refusal = _fence_refusal(current, model_name, entity_names) or _switch_refusal(
            model_name,
            current.models,
            current.models,
            allowed,
            available,
        )
        if refusal is not None:
            return self._payload(
                "error",
                action="switch",
                message=refusal,
                available_models=available,
            )
        try:
            set_thread_model_override(
                context.runtime_paths,
                thread_id=thread_id,
                model_name=model_name,
                entity_names=entity_names,
                config=context.config,
            )
        except OSError:
            return self._payload("error", action="switch", message=THREAD_MODEL_STORAGE_ERROR)
        # A switch reads the config it takes effect in: the turn's own for the current response, the current one for
        # later turns.
        config = context.config if when == "after-toolcall" else current
        budgeted_model_name = resolve_turn_model(
            config,
            context.runtime_paths,
            ModelScope(entity=context.agent_name, explicit=model_name),
            # Only a switch for the current response chooses a reply model now.
            TurnBudget(
                monitor=context.budget_monitor,
                requester_id=context.requester_id,
                log_fallback=when == "after-toolcall",
            ),
        ).model_name
        if when == "after-toolcall":
            fields: dict[str, object] = {
                "note": "The current response will continue with the new model after this tool call.",
            }
            if budgeted_model_name != model_name:
                fields = {
                    "requested_model": model_name,
                    "note": (
                        f"The requester's monthly budget is used up, so the current response continues with "
                        f"`{budgeted_model_name}`; `{model_name}` stays selected for this thread."
                    ),
                }
            model = context.config.models[budgeted_model_name]
            # Only this switch stops the run: the turn continues the response on the model it names.
            return ToolOutcome(
                content=self._payload(
                    "ok",
                    action="switch",
                    thread_id=thread_id,
                    model=budgeted_model_name,
                    provider=model.provider,
                    model_id=model.id,
                    when=when,
                    **fields,
                ),
                stop_after_call=True,
            )
        if budgeted_model_name != model_name:
            note = (
                "The new model applies from the next message in this thread, but the requester's monthly budget "
                f"is used up, so replies use `{budgeted_model_name}` until it resets."
            )
        else:
            note = "The new model applies from the next message in this thread."
        if fixed_model:
            note = f"This reply can't change models now. {note}"
        model = config.models[model_name]
        return self._payload(
            "ok",
            action="switch",
            thread_id=thread_id,
            model=model_name,
            provider=model.provider,
            model_id=model.id,
            when=when,
            note=note,
        )

    async def _reset_thread_model(self) -> str:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        entity_names = self._addressable_entities(context)
        try:
            cleared = clear_thread_model_override(
                context.runtime_paths,
                thread_id,
                entity_names=entity_names,
                config=context.config,
            )
        except OSError:
            return self._payload("error", action="reset", message=THREAD_MODEL_STORAGE_ERROR)
        return self._payload(
            "ok",
            action="reset",
            thread_id=thread_id,
            cleared=cleared,
        )


def _fence_refusal(config: Config, model_name: str, entity_names: tuple[str, ...]) -> str | None:
    """Return why no addressable entity may run ``model_name``, naming the ones whose fence refuses it."""
    refused = [
        entity
        for entity in entity_names
        if check_model_allowed(config, entity, model_name, site="thread model switch") is not None
    ]
    if not refused:
        return None
    allowed = ", ".join(sorted(selectable_models(config, entity_names))) or "none"
    return f"`{model_name}` is not allowed for {', '.join(refused)}; the models you may set here are: {allowed}."


def _switch_refusal(
    model_name: str,
    original: Mapping[str, ModelConfig],
    current: Mapping[str, ModelConfig],
    allowed: frozenset[str] | None,
    available: list[str],
) -> str | None:
    if allowed is None:
        message = f"Unknown model '{model_name}'."
    else:
        choices = ", ".join(available)
        message = (
            f"Model is not allowed. Allowed models: {choices}."
            if choices
            else "Model is not allowed. No allowed models are available for this turn."
        )
        if split_model_reference(model_name)[0] not in allowed:
            return message
    if model_name in original and model_name in current:
        return None
    reason = unsupported_level_message(current, model_name)
    return f"{reason}." if reason else message
