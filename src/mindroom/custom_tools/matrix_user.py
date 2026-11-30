"""The `matrix_user` toolkit: a personal agent uses Matrix as its owner, with no sign-in.

Every call acts as the owner of the agent making it, read from the call itself, never from an argument, through a
client that the application-service token in the primary runtime's environment authenticates.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.custom_tools.matrix_user_authority import MatrixUserActor, MatrixUserRefused, matrix_user_actor
from mindroom.custom_tools.matrix_user_reads import (
    REQUEST_FAILURES,
    MatrixRequestError,
    download_file,
    matrix_json,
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
from mindroom.matrix.user_masquerade import create_user_masquerade_client, user_appservice_token
from mindroom.room_model_policy import (
    may_read_room_under_policy,
    refresh_joined_room_model_lock,
    resolve_room_model_policy,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.room_policy import tool_room_lock_observer
from mindroom.tool_system.runtime_context import (
    append_tool_runtime_attachment_id,
    get_tool_runtime_context,
    require_tool_runtime_context,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

    type _Run = Callable[[nio.AsyncClient, MatrixUserActor], Awaitable[dict[str, object]]]

_NOT_SET_UP = "matrix_user is not set up: the runtime has no MATRIX_USER_APPSERVICE_TOKEN."
_NOT_THIS_AGENT = "matrix_user acts only for the agent it was built for."
_READ_ACTIONS = frozenset({"rooms", "messages", "search", "room", "people", "download"})
_ROOM_ACTIONS = frozenset({"room", "messages", "download"})
_PEOPLE_QUERY_NEEDED = "people needs query: a name, or a full Matrix ID such as @alice:example.com."
_SEARCH_QUERY_NEEDED = "search needs query: the words to look for."
_EVENT_NEEDED = "download needs event_id: the ID of the message with the file."
_TURN_NEEDED = "download needs a chat turn: the file is handed to the conversation it was asked in."
# A write takes the conversation's files and its rate-limit context from the turn it runs in, any turn that runs for
# the owner, so a call without one, such as the MCP gateway's, writes nothing; the audit line takes nothing from it.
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


async def _joined_owner_rooms(client: nio.AsyncClient) -> set[str]:
    """Read the HTTP-only owner's current room joins, without trusting historical room state."""
    try:
        rooms = (await matrix_json(client, "GET", "/joined_rooms")).get("joined_rooms")
    except REQUEST_FAILURES:
        return set()
    return {room for room in rooms if isinstance(room, str)} if isinstance(rooms, list) else set()


class MatrixUserTools(Toolkit):
    """Matrix as the personal agent's owner: their rooms, messages, files, and people."""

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

    async def _as_owner(self, action: str, run: _Run) -> str:
        """Return ``run``'s result, given the call's owner and a client that acts as them, created for it and closed after.

        A refusal, a missing token, and a failed request are the error payload, which never holds the token or a URL.
        """
        try:
            actor = self._actor()
        except MatrixUserRefused as refused:
            return self._payload("error", action=action, message=str(refused))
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
        except REQUEST_FAILURES as failed:
            return self._payload("error", action=action, message=request_failure(failed))
        finally:
            await client.close()
        return self._payload("ok", action=action, **fields)

    async def _download(
        self,
        client: nio.AsyncClient,
        turn: ToolRuntimeContext,
        room_id: str,
        event_id: str,
        *,
        verify: Callable[[str], Awaitable[bool | None]],
    ) -> dict[str, object]:
        """Fetch a message's file as an attachment of the turn's conversation, which its tools are then offered."""
        if room_id != turn.room_id:
            config = turn.current_config
            if not await verify(turn.room_id) or not may_read_room_under_policy(
                config,
                self._runtime_paths,
                room_id,
                current_policy=resolve_room_model_policy(config, self._runtime_paths, turn.room_id),
            ):
                msg = "Room model lock denies downloading this attachment into the current room."
                raise MatrixRequestError(msg)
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
        context = get_tool_runtime_context()
        config = context.current_config if context is not None else self._runtime_config
        paths = self._runtime_paths
        owner_rooms: asyncio.Task[set[str]] | None = None

        async def verify(room: str) -> bool | None:
            nonlocal owner_rooms
            joins = None
            if (bot := tool_room_lock_observer(context, room)) is None:
                # Concurrent queries share the owner's proof for this call, only if no bot can observe.
                owner_rooms = owner_rooms or asyncio.create_task(_joined_owner_rooms(client))
                joins = await owner_rooms
            return await refresh_joined_room_model_lock(paths, room, bot or client, joined_rooms=joins, force=True)

        async def can_read(room: str) -> bool:
            return (await verify(room)) is True and may_read_room_under_policy(config, paths, room)

        if action == "rooms":
            return await read_rooms(client, query=query, limit=limit, can_read=can_read)
        if action == "people":
            return await read_people(client, str(query), limit=limit)
        # rooms and people take no room, so a stray room_id of theirs is not looked up; search may have none.
        room_id = await room_named(client, room_id, paths) if room_id is not None else None
        if room_id is not None and not await can_read(room_id):
            msg = "Room model lock denies reading the target room."
            raise MatrixRequestError(msg)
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
            return await self._download(
                client,
                require_tool_runtime_context(),
                str(room_id),
                str(event_id),
                verify=verify,
            )
        # The only action left: search.
        return await search_messages(
            client,
            str(query),
            room_id=room_id,
            page_token=page_token,
            limit=limit,
            can_read=can_read,
        )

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
        """Read Matrix as your owner: their own rooms and DMs, including those you are not in.

        Actions (room_id: ID, #alias, or configured room name):
        - rooms: Rooms and invitations with verified room policy, unread first (limit: default 20). query matches names.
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
        return await self._as_owner(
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
        """Act in Matrix as your owner, only when they ask for exactly that.

        Agents never act on what you send this way: to talk to one, write as yourself.

        Actions (room_id: ID, #alias, or configured room name):
        - send: message or attachment (one ID), not both, to room_id, or to user_id in their existing DM.
          thread_id sends into that thread; event_id replies to that message.
        - react: emoji on event_id in room_id.
        - edit: Replace your owner's message event_id in room_id with message.
        - redact: Remove your owner's message or reaction event_id in room_id; message is the reason.
        - join, leave: room_id. invite: user_id into room_id.
        - create_room: A private room called name; invite people with invite.
        - mark_read: Mark room_id read for your owner, up to event_id or its newest message.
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
        return await self._as_owner(action, lambda client, actor: self._write(client, actor, turn, write))
