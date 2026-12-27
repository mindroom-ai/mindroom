"""Whose Matrix account an agent may use: its human requester's, outside a contact room.

The person is read from the running call alone, never from an argument, so nothing the model writes can name someone
else. What started the turn does not count: a refused turn could schedule a task or start a background job whose turn
passes any check on its origin, so only who the call runs for and its room decide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.contacts.store import is_contact_room
from mindroom.contacts.turns import contact_room
from mindroom.entity_resolution import MissingManagedEntityAccountError, current_entity_id
from mindroom.matrix_identifiers import split_matrix_user_id
from mindroom.requester_identity import canonical_human_requester_id, runtime_matrix_domain
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import current_execution_identity

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["MatrixUserActor", "MatrixUserRefused", "matrix_user_actor"]


@dataclass(frozen=True, slots=True)
class MatrixUserActor:
    """The agent making the call, and the requester whose account it acts as."""

    agent_name: str
    # The agent's recorded Matrix ID.
    agent_user_id: str
    person_user_id: str


class MatrixUserRefused(Exception):  # noqa: N818 - it names a refusal, not a fault.
    """Why the running call may not act as its requester; the message is what the model reads."""


def matrix_user_actor(config: Config, runtime_paths: RuntimePaths) -> MatrixUserActor:
    """Return the running call's canonical human requester.

    For a generated personal agent that requester must be the owner.
    Only an MCP gateway call or a chat turn outside a contact conversation qualifies.
    """
    identity = current_execution_identity()
    context = get_tool_runtime_context()
    # A matrix identity bound without its turn's context has no room to check.
    if (
        identity is None
        or identity.channel not in {"matrix", "mcp"}
        or (identity.channel == "matrix" and context is None)
    ):
        msg = "matrix_user works only in a chat turn or through the MCP gateway."
        raise MatrixUserRefused(msg)
    instance = config.personal_agent_instance(identity.agent_name)
    requester_id = canonical_human_requester_id(identity.requester_id, config, runtime_paths)
    if instance is not None and requester_id != instance.user_id:
        msg = "Only the agent's owner may use matrix_user."
        raise MatrixUserRefused(msg)
    if requester_id is None:
        msg = "Only a human requester may use matrix_user."
        raise MatrixUserRefused(msg)
    if split_matrix_user_id(requester_id)[1] != runtime_matrix_domain(runtime_paths):
        msg = "matrix_user requires an account on the configured homeserver."
        raise MatrixUserRefused(msg)
    if context is not None and (
        is_contact_room(runtime_paths, context.room_id, include_unaccepted_inbound=False)
        or contact_room(config, runtime_paths, context.room_id, identity.agent_name) is not None
    ):
        msg = "matrix_user is not available in a contact conversation."
        raise MatrixUserRefused(msg)
    try:
        agent_id = current_entity_id(identity.agent_name, runtime_paths)
    except MissingManagedEntityAccountError:
        msg = "matrix_user is not available: this agent has no Matrix account yet."
        raise MatrixUserRefused(msg) from None
    return MatrixUserActor(
        agent_name=identity.agent_name,
        agent_user_id=agent_id.full_id,
        person_user_id=requester_id,
    )
