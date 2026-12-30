"""The status an agent sets for the person it is talking to."""

from __future__ import annotations

from datetime import timedelta
from typing import Literal

from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.entity_resolution import entity_identity_registry
from mindroom.personal_status.store import DEFAULT_LENGTH, new_status, save_status
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.native_helpers import validate_action_params
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY

__all__ = ["PersonalStatusTools"]


def _payload(status: str, **fields: object) -> str:
    return custom_tool_payload("personal_status", status, **fields)


class PersonalStatusTools(Toolkit):
    """Set or clear the short status that the requester's agents read."""

    offer_output_path = False

    def __init__(self) -> None:
        super().__init__(name="personal_status", tools=[self.personal_status])

    @tool(required_capability=AUTOMATION_WRITE_CAPABILITY)
    async def personal_status(  # noqa: PLR0911 - one answer per outcome
        self,
        action: Literal["set", "clear"],
        *,
        text: str | None = None,
        minutes: int | None = None,
    ) -> str:
        """Set or clear the requester's status, which all their agents see until it ends.

        Use it when the person clearly says what they are up to or how they are for a while, such as "on my way", "tired" or "focus mode", or that this is over. Never guess a mood from tone. A status the person set themselves cannot be changed.

        - `set`: `text` is a few words on one line; `minutes` is how long it lasts, 120 when left out, at most 10080.
        - `clear`: end a status an agent set.
        """
        if error := validate_action_params(
            "personal_status",
            action,
            {"set": "text minutes", "clear": ""},
            {"text": text, "minutes": minutes},
            required_by_action={"set": "text"},
        ):
            return _payload("error", message=error)
        if isinstance(context := tool_context_or_error(_payload, "Personal status"), str):
            return context
        config, paths = context.current_config, context.runtime_paths
        owner = canonical_human_requester_id(context.requester_id, config, paths)
        if owner is None:
            return _payload("error", message="Only a person has a status.")
        try:
            status = None
            if text is not None:
                length = DEFAULT_LENGTH if minutes is None else timedelta(minutes=minutes)
                agent_id = entity_identity_registry(config, paths).current_id(context.agent_name).full_id
                status = new_status(
                    text,
                    length,
                    set_by_agent=agent_id,
                    room_id=context.room_id,
                    event_id=context.reply_to_event_id,
                )
            saved = save_status(paths, owner, status, by_agent=True)
        except (ValueError, OverflowError) as exc:
            return _payload("error", message=str(exc))
        except OSError:
            return _payload("error", message="The status could not be saved.")
        if not saved:
            return _payload("error", message="The person set their own status. Only they can change it, with /now.")
        return _payload("ok", expires_at=status.expires_at.isoformat() if status is not None else None)
