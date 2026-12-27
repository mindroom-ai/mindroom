"""The `matrix_user` toolkit: an agent uses Matrix as the human who asked."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.custom_tools.matrix_user_authority import MatrixUserActor, MatrixUserRefused, matrix_user_actor
from mindroom.custom_tools.matrix_user_reads import (
    REQUEST_FAILURES,
    MatrixEncryptedError,
    download_file,
    read_messages,
    read_people,
    read_room,
    read_rooms,
    request_failure,
    room_named,
    room_needed,
    search_messages,
)
from mindroom.custom_tools.matrix_user_writes import MatrixUserWrite, write_as_person
from mindroom.matrix.account_login import MATRIX_LOGINS, MatrixLoginReconnectError, MatrixLoginTemporaryError
from mindroom.matrix.owner_devices import get_owner_devices
from mindroom.matrix.user_masquerade import create_user_masquerade_client, user_appservice_token
from mindroom.origins import configured_public_url
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import append_tool_runtime_attachment_id, require_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.owner_devices import OwnerDevices
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

    type _Run = Callable[[nio.AsyncClient, MatrixUserActor], Awaitable[dict[str, object]]]

__all__ = ["MatrixUserTools"]

_NOT_SET_UP = "Connect your Matrix account in Connections to use matrix_user."
_NO_ENCRYPTED_LOGIN = "A personal Matrix login cannot access encrypted rooms."
_NOT_THIS_AGENT = "matrix_user acts only for the agent it was built for."
_READ_ACTIONS = frozenset({"rooms", "messages", "search", "room", "people", "download"})
_ROOM_ACTIONS = frozenset({"room", "messages", "download"})
_PEOPLE_QUERY_NEEDED = "people needs query: a name, or a full Matrix ID such as @alice:example.com."
_SEARCH_QUERY_NEEDED = "search needs query: the words to look for."
_EVENT_NEEDED = "download needs event_id: the ID of the message with the file."
_TURN_NEEDED = "download needs a chat turn: the file is handed to the conversation it was asked in."
# A write takes the conversation's files and its rate-limit context from the turn it runs in, any turn that runs for
# the requester, so a call without one, such as the MCP gateway's, writes nothing; the audit line takes nothing from it.
_WRITE_TURN_NEEDED = (
    "matrix_user_write needs a conversation with the agent, so it does not work through the MCP gateway."
)


def _non_blank(value: str | None) -> str | None:
    """Return ``value``, or None for a blank one, which a model may send for an argument it leaves out."""
    return value if value is not None and value.strip() else None


def _read_problem(  # noqa: PLR0911 - one guard per action group
    action: str,
    *,
    room_id: str | None,
    event_id: str | None,
    query: str | None,
) -> str | None:
    """Return which argument the read ``action`` is missing, without asking the homeserver anything."""
    if action not in _READ_ACTIONS:
        return f"Unsupported action {action!r}. Expected one of: {', '.join(sorted(_READ_ACTIONS))}."
    if action in _ROOM_ACTIONS:
        if room_id is None:
            return room_needed(action)
        if action == "download":
            # A call without a turn, such as the MCP gateway's, has no conversation whose tools could take the file.
            if get_tool_runtime_context() is None:
                return _TURN_NEEDED
            if event_id is None:
                return _EVENT_NEEDED
        return None
    if action == "rooms" or query is not None:
        return None
    # Without query: people, or the only action left, search.
    return _PEOPLE_QUERY_NEEDED if action == "people" else _SEARCH_QUERY_NEEDED


class MatrixUserTools(Toolkit):
    """Matrix as the requester: their rooms, messages, files, and people."""

    def __init__(
        self,
        *,
        runtime_paths: RuntimePaths,
        # Decides a call without a chat turn, such as the MCP gateway's; every build passes it.
        runtime_config: Config,
        agent_name: str | None,
    ) -> None:
        # The primary's own paths: the token's variables are in no worker's or tool request's view of the environment.
        self._runtime_paths = runtime_paths
        self._runtime_config = runtime_config
        self._agent_name = agent_name
        super().__init__(name="matrix_user", tools=[self.matrix_user_read, self.matrix_user_write])

    @staticmethod
    def _payload(status: str, **fields: object) -> str:
        """Return the result as ``custom_tool_payload`` shapes it, with its text as written, not as costly escapes."""
        return json.dumps({"status": status, "tool": "matrix_user", **fields}, sort_keys=True, ensure_ascii=False)

    def _actor(self) -> MatrixUserActor:
        """Return whom this call acts as, raising ``MatrixUserRefused`` when it may act as nobody."""
        context = get_tool_runtime_context()
        config = context.current_config if context is not None else self._runtime_config
        actor = matrix_user_actor(config, self._runtime_paths)
        # An agent's build, a team member's, and the MCP gateway's each build the toolkit for the agent its calls run as.
        if actor.agent_name != self._agent_name:
            raise MatrixUserRefused(_NOT_THIS_AGENT)
        return actor

    def _encrypted_rooms_hint(self, devices: OwnerDevices | None, agent: str) -> str:
        """Say what the owner does next to let the agent into encrypted rooms, by its device's current state."""
        context = get_tool_runtime_context()
        config = context.current_config if context is not None else self._runtime_config
        if config.personal_agent_instance(agent) is None:
            return "Encrypted rooms require a generated personal agent with Encrypted rooms turned on."
        status = devices.status(agent) if devices is not None else None
        reason = status.reason if status is not None else "The Matrix device service is not running."
        if status is None or not status.allowed:
            return f"{reason} An administrator has to set this up first."
        if status.state == "on" and get_tool_runtime_context() is None:
            return "Encrypted rooms work only in a chat with the agent, not through the MCP gateway."
        public_url = configured_public_url(self._runtime_paths)
        where = (
            f"{public_url}/connections/#agent-{agent} in MindRoom Chat"
            if public_url
            else "Connections → Agents & tools → your row in MindRoom Chat"
        )
        if status.state == "error":
            return f"{reason} Your owner opens {where} and clicks Check again."
        if status.state == "on":
            return (
                f"On a device that can read the message, your owner opens {where}, clicks Verify if it is shown, "
                "and then Add older messages."
            )
        return f"Encrypted rooms are off. To turn them on, your owner opens {where} and clicks Turn on next to Encrypted rooms."

    async def _as_requester(self, action: str, run: _Run) -> str:
        """Run with an owner device, saved login, or appservice, in that order.

        A refusal, a missing token, and a failed request become ordinary tool errors.
        """
        try:
            actor = self._actor()
        except MatrixUserRefused as refused:
            return self._payload("error", action=action, message=str(refused))
        devices = get_owner_devices(self._runtime_paths)
        encrypted_hint = self._encrypted_rooms_hint(devices, actor.agent_name)

        async def with_hint(client: nio.AsyncClient, actor: MatrixUserActor) -> dict[str, object]:
            fields = await run(client, actor)
            if fields.pop("unreadable_messages", False):
                fields["encrypted_rooms"] = encrypted_hint
            return fields

        try:
            # The gateway can still use the HTTP-only reads, but has no conversation to lend a device to.
            context = get_tool_runtime_context()
            if (
                devices is not None
                and context is not None
                and context.current_config.personal_agent_instance(actor.agent_name)
            ):
                async with devices.client(actor.agent_name, actor.person_user_id) as client:
                    if client is not None:
                        return self._payload("ok", action=action, **await with_hint(client, actor))
            async with MATRIX_LOGINS.client(self._runtime_paths, actor.person_user_id, actor.agent_user_id) as client:
                if client is not None:
                    encrypted_hint = _NO_ENCRYPTED_LOGIN
                    return self._payload("ok", action=action, **await with_hint(client, actor))
            return await self._masquerade(action, with_hint, actor)
        except (MatrixLoginReconnectError, MatrixLoginTemporaryError) as failed:
            return self._payload("error", action=action, message=str(failed))
        except REQUEST_FAILURES as failed:
            fields: dict[str, object] = {"message": request_failure(failed)}
            if isinstance(failed, MatrixEncryptedError):
                fields["encrypted_rooms"] = encrypted_hint
            return self._payload("error", action=action, **fields)

    async def _masquerade(self, action: str, run: _Run, actor: MatrixUserActor) -> str:
        """Use the appservice when there is no active owner device or saved requester login."""
        try:
            token = user_appservice_token(self._runtime_paths)
        except ValueError as misconfigured:
            # It names the variables and the token file, never the token.
            return self._payload("error", action=action, message=f"matrix_user is not set up: {misconfigured}.")
        if token is None:
            return self._payload("error", action=action, message=_NOT_SET_UP)
        client = create_user_masquerade_client(
            self._runtime_paths,
            token=token,
            person_user_id=actor.person_user_id,
            agent_user_id=actor.agent_user_id,
        )
        try:
            fields = await run(client, actor)
        finally:
            await client.close()
        return self._payload("ok", action=action, **fields)

    async def _download(
        self,
        client: nio.AsyncClient,
        turn: ToolRuntimeContext,
        room_id: str,
        event_id: str,
    ) -> dict[str, object]:
        """Fetch a message's file as an attachment of the turn's conversation, which its tools are then offered."""
        fields = await download_file(
            client,
            room_id,
            event_id,
            storage_path=self._runtime_paths.storage_root,
            for_room_id=turn.room_id,
            for_thread_id=turn.resolved_thread_id,
        )
        append_tool_runtime_attachment_id(str(fields["attachment_id"]))
        return fields

    async def _read(
        self,
        client: nio.AsyncClient,
        action: str,
        *,
        room_id: str | None,
        event_id: str | None,
        thread_id: str | None,
        query: str | None,
        page_token: str | None,
        limit: int | None,
    ) -> dict[str, object]:
        """Make the read ``action`` asks for, in the room ``room_id`` names, which ``client`` looks up first.

        The arguments have no ``_read_problem``.
        """
        if action == "people":
            return await read_people(client, str(query), limit=limit)
        if room_id is not None:
            room_id = await room_named(client, room_id, self._runtime_paths)
        if action == "rooms":
            return await read_rooms(client, query=query, limit=limit, room_id=room_id, page_token=page_token)
        if action == "room":
            return await read_room(client, str(room_id), limit=limit)
        if action == "messages":
            return await read_messages(
                client,
                str(room_id),
                event_id=event_id,
                thread_id=thread_id,
                page_token=page_token,
                limit=limit,
            )
        if action == "download":
            return await self._download(client, require_tool_runtime_context(), str(room_id), str(event_id))
        # The only action left: search.
        return await search_messages(client, str(query), room_id=room_id, page_token=page_token, limit=limit)

    async def _write(
        self,
        client: nio.AsyncClient,
        actor: MatrixUserActor,
        turn: ToolRuntimeContext,
        write: MatrixUserWrite,
    ) -> dict[str, object]:
        """Make ``write`` in the room its ``room_id`` names, which ``client`` looks up first."""
        if write.room_id is not None:
            room_id = await room_named(client, write.room_id, self._runtime_paths, join=write.action == "join")
            write = replace(write, room_id=room_id)
        return await write_as_person(client, actor, turn, write)

    async def matrix_user_read(
        self,
        action: Literal["rooms", "messages", "search", "room", "people", "download"],
        room_id: str | None = None,
        event_id: str | None = None,
        thread_id: str | None = None,
        query: str | None = None,
        page_token: str | None = None,
        limit: int | None = None,
    ) -> str:
        """Read the requester's Matrix rooms and DMs, including rooms the agent is not in.

        Actions (room_id: ID, #alias, or configured room name):
        - rooms: Their rooms, invitations and spaces with direct parents, unread first (limit: default 20).
          query matches room or space names. With room_id: that space's rooms, even unjoined; page_token continues, and
          query matches names on that page.
        - messages: room_id's newest messages (limit: default 30); page_token continues into older ones.
          With thread_id: that thread's root and newest replies. With event_id: that message and those around it.
        - search: Messages containing query, in all their rooms or in room_id; page_token continues.
        - room: room_id's name, topic, encryption, whether it is a DM, and up to limit members.
        - people: query is a full Matrix ID for that profile, or a name to search the user directory.
        - download: The file of message event_id in room_id, as an attachment ID for your other tools.
        """
        room_id, event_id, query = _non_blank(room_id), _non_blank(event_id), _non_blank(query)
        if (problem := _read_problem(action, room_id=room_id, event_id=event_id, query=query)) is not None:
            return self._payload("error", action=action, message=problem)
        return await self._as_requester(
            action,
            lambda client, _actor: self._read(
                client,
                action,
                room_id=room_id,
                event_id=event_id,
                thread_id=_non_blank(thread_id),
                query=query,
                page_token=_non_blank(page_token),
                limit=limit,
            ),
        )

    async def matrix_user_write(
        self,
        action: Literal["send", "react", "edit", "redact", "join", "leave", "invite", "create_room", "mark_read"],
        room_id: str | None = None,
        user_id: str | None = None,
        message: str | None = None,
        event_id: str | None = None,
        thread_id: str | None = None,
        emoji: str | None = None,
        attachment: str | None = None,
        name: str | None = None,
    ) -> str:
        """Act in Matrix as the requester, only when they ask for exactly that.

        Agents never act on what you send this way: to talk to one, write as yourself.

        Actions (room_id: ID, #alias, or configured room name):
        - send: message or attachment (one ID), not both, to room_id, or to user_id in their existing DM.
          thread_id sends into that thread; event_id replies to that message.
        - react: emoji on event_id in room_id.
        - edit: Replace the requester's message event_id in room_id with message.
        - redact: Remove the requester's message or reaction event_id in room_id; message is the reason.
        - join, leave: room_id. invite: user_id into room_id (no keys to share encrypted history).
        - create_room: A private room called name; invite people with invite.
        - mark_read: Mark room_id read for the requester, up to event_id or its newest message.
        """
        # Like any argument an action does not take, create_room's room_id and an attachment other than send's are left
        # out, so they name no room or file, for the rate limit or the audit line.
        write = MatrixUserWrite(
            action,
            room_id=None if action == "create_room" else _non_blank(room_id),
            user_id=_non_blank(user_id),
            message=_non_blank(message),
            event_id=_non_blank(event_id),
            thread_id=_non_blank(thread_id),
            emoji=_non_blank(emoji),
            attachment=_non_blank(attachment) if action == "send" else None,
            name=_non_blank(name),
        )
        turn = get_tool_runtime_context()
        if turn is None:
            return self._payload("error", action=action, message=_WRITE_TURN_NEEDED)
        if (problem := write.problem()) is not None:
            return self._payload("error", action=action, message=problem)
        return await self._as_requester(action, lambda client, actor: self._write(client, actor, turn, write))
