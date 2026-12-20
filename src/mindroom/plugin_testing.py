"""Load a plugin in its own tests and drive its routes, tools and hooks as a running MindRoom does.

An installed MindRoom ships none of its own test helpers, so a plugin's test suite uses this module instead. It patches
nothing: client sessions, room membership and the agents' access decide as they do live, from the config a test gives.
MindRoom itself never imports this module.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, Self, cast
from uuid import uuid4

import nio
from anyio.from_thread import start_blocking_portal
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import SESSION_PROTOCOL, client_session_store
from mindroom.api.config_lifecycle import ApiSnapshot, ApiState
from mindroom.api.connection_agents import AgentToolContext
from mindroom.api.plugin_routes import mount_plugin_routes
from mindroom.authorization import is_sender_allowed_for_agent_reply_in_room, sender_has_explicit_reply_access
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.constants import resolve_runtime_paths
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.entity_resolution import persist_offline_entity_accounts, prepared_entity_names_by_user_id
from mindroom.hooks.authored_types import AuthoredTurn, IsolatedCompletionError
from mindroom.hooks.context import (
    AfterResponseContext,
    AuthoredTurnContext,
    BeforeResponseContext,
    CancelledResponseContext,
    CancelledResponseInfo,
    FinalResponseDraft,
    FinalResponseTransformContext,
    HookBindings,
    MessageEnrichContext,
    MessageEnvelope,
    MessageReceivedContext,
    ResponseDraft,
    ResponseResult,
    SystemEnrichContext,
)
from mindroom.hooks.execution import (
    emit,
    emit_authored_turn,
    emit_collect,
    emit_final_response_transform,
    emit_transform,
)
from mindroom.hooks.registry import HookRegistryState
from mindroom.hooks.state import (
    build_hook_room_state_events_querier,
    build_hook_room_state_querier,
    build_hook_room_state_snapshot_querier,
)
from mindroom.hooks.types import (
    BUILTIN_EVENT_NAMES,
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_MESSAGE_CANCELLED,
    EVENT_MESSAGE_ENRICH,
    EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
    EVENT_MESSAGE_RECEIVED,
    EVENT_SYSTEM_ENRICH,
    EVENT_TURN_AUTHORED,
    validate_event_name,
)
from mindroom.matrix.rooms import is_dm_room
from mindroom.matrix.state import update_matrix_state
from mindroom.mcp_gateway.toolkits import run_toolkit_operation
from mindroom.mcp_gateway.tools import may_need_approval
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.message_target import MessageTarget
from mindroom.orchestration.plugin_http_runtime import bind_room_members
from mindroom.requester_identity import (
    canonical_human_requester_id,
    is_human_requester_id,
    resolve_human_requester_alias,
)
from mindroom.room_steward import membership_observers
from mindroom.runtime_env_policy import COMPUTER_ALLOWED_ORIGINS_ENV
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.invocation import CallResult, ToolCallContext, run_tool_call
from mindroom.tool_system.plugins import (
    ConfigPlugins,
    config_plugins,
    dispose_plugins,
    prepare_plugins,
    publish_plugins,
)
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    custom_event_scope,
    emit_custom_event,
    tool_runtime_context,
)
from mindroom.tool_system.tool_calls import aclose_tool_call_logs
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.turn_origin import classify_turn_origin

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence

    from anyio.from_thread import BlockingPortal
    from starlette.testclient import WebSocketTestSession

    from mindroom.api.app_state import EmbeddedRuntime
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import HookContext
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.relation_lookup import RelationLookup
    from mindroom.providers.isolated import IsolatedModelRoute
    from mindroom.tool_system.authoring import Toolkit

__all__ = ["LoadedPlugin", "Room", "SentMessage", "TurnRefused", "load_plugin"]

# The origin a plugin's websocket clients connect from; `load_plugin` allows it.
_CLIENT_ORIGIN = "http://localhost"
_STATE_SENDER = "@plugin-testing-state:localhost"

# Each message event a turn emits: its context, and for a response event the context field and type that hold the envelope.
_TURN_EVENTS: dict[str, tuple[Callable[..., HookContext], tuple[str, Callable[..., object]] | None]] = {
    EVENT_MESSAGE_RECEIVED: (MessageReceivedContext, None),
    EVENT_MESSAGE_ENRICH: (MessageEnrichContext, None),
    EVENT_SYSTEM_ENRICH: (SystemEnrichContext, None),
    EVENT_MESSAGE_BEFORE_RESPONSE: (BeforeResponseContext, ("draft", ResponseDraft)),
    EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM: (FinalResponseTransformContext, ("draft", FinalResponseDraft)),
    EVENT_MESSAGE_AFTER_RESPONSE: (AfterResponseContext, ("result", ResponseResult)),
    EVENT_MESSAGE_CANCELLED: (CancelledResponseContext, ("info", CancelledResponseInfo)),
}


class TurnRefused(Exception):  # noqa: N818 - plugin tests read it as what happened, as `pytest.raises(TurnRefused)`.
    """The agent would not answer this sender in this room, so nothing ran."""


@dataclass(frozen=True)
class SentMessage:
    """A message a hook or a route of the plugin sent to a room."""

    text: str
    thread_id: str | None
    source: str
    """The plugin and the event or ``http`` that sent it, as ``<plugin>:<event>``."""
    content: Mapping[str, Any]
    """The keys the message adds to its Matrix content."""
    mentions: Sequence[str] | None


@dataclass(frozen=True)
class Room:
    """A room as the plugin's tests set it up, which MindRoom reads, and what was sent to it."""

    room_id: str
    members: Mapping[str, str | None]
    """Each joined user's display name, None for one without; add the room again to change who is joined."""
    power_levels: dict[str, Any] | None = None
    """The content of the room's ``m.room.power_levels``; None for a room without one."""
    direct: bool = False
    """Whether its members joined it as a direct message; the room has no name, so one of at most two members counts too."""
    history_visibility: str = "shared"
    key: str | None = None
    """The room key an agent's ``rooms`` or an ``access`` rule names this room by."""
    sent: list[SentMessage] = field(default_factory=list)


def _state_events(room: Room, reader_id: str | None = None) -> list[dict[str, Any]]:
    """Return the room's state as a homeserver lists it, each member joined since the epoch."""
    events: list[tuple[str, str, Mapping[str, Any]]] = [
        ("m.room.history_visibility", "", {"history_visibility": room.history_visibility}),
    ]
    if room.power_levels is not None:
        events.append(("m.room.power_levels", "", room.power_levels))
    members = room.members
    if reader_id is not None and reader_id not in members:
        # The kit's transport-only reader is joined for its state reads, not part of the fixture roster.
        members = {**members, reader_id: None}
    events.extend(
        ("m.room.member", user, {"membership": "join", "displayname": name, "is_direct": room.direct})
        for user, name in members.items()
    )
    return [
        {
            "type": "m.room.create",
            "state_key": "",
            "sender": _STATE_SENDER,
            "event_id": "$plugin-testing-create",
            "content": {"creator": _STATE_SENDER, "room_version": "10"},
            "origin_server_ts": 0,
        },
        *(
            {
                "type": kind,
                "state_key": key,
                "sender": key if kind == "m.room.member" else _STATE_SENDER,
                "content": content,
                "origin_server_ts": 0,
            }
            for kind, key, content in events
        ),
    ]


class _StandIn:
    """Answers only the attributes it was given; any other is an operation the kit does not offer, named as such."""

    def __init__(self, name: str, **attributes: object) -> None:
        self.__dict__.update(attributes, _stand_in=name)

    def __getattr__(self, attribute: str) -> NoReturn:
        msg = f"mindroom.plugin_testing's {self._stand_in} does not offer {attribute}"
        raise AttributeError(msg)


class _PluginClient(TestClient):
    """A test client that, given a session token, presents it, and whose websockets connect from an allowed origin."""

    def __init__(self, app: FastAPI, token: str | None, portal: BlockingPortal) -> None:
        super().__init__(app, headers={"Authorization": f"Bearer {token}"} if token is not None else None)
        # One event loop serves every client of a load, as one server does, so sessions and streams can share it.
        self.portal = portal
        self._offers = [SESSION_PROTOCOL, f"{SESSION_PROTOCOL}.{token}"] if token is not None else []

    def __enter__(self) -> Self:
        """Keep serving on the load's event loop, which Starlette's own would replace; the app has no lifespan."""
        return self

    def __exit__(self, *args: object) -> None:
        """Leave the load's event loop to the block, which stops it."""

    def websocket_connect(
        self,
        url: str,
        subprotocols: Sequence[str] | None = None,
        **kwargs: Any,  # noqa: ANN401 - passed on to Starlette's own
    ) -> WebSocketTestSession:
        """Connect from the allowed origin, offering the client session's subprotocols before ``subprotocols``."""
        headers = {"origin": _CLIENT_ORIGIN, **kwargs.pop("headers", {})}
        return super().websocket_connect(url, [*self._offers, *(subprotocols or ())], headers=headers, **kwargs)


class LoadedPlugin:
    """The plugin `load_plugin` loaded: its config, its rooms, and the routes, tools and hooks it serves there."""

    def __init__(self, config: Config, runtime_paths: RuntimePaths, portal: BlockingPortal) -> None:
        self.config = config
        self.runtime_paths = runtime_paths
        self._portal = portal
        self._rooms: dict[str, Room] = {}
        self._entity_names = prepared_entity_names_by_user_id(config, runtime_paths)
        self._event_ids = count(1)
        self._tokens: dict[str, list[str]] = {}
        self._memberships = AgentReplyMembershipIndex()
        # Agents keep whether a room is direct for minutes, by their user ID and the room's.
        self._direct_user = f"@plugin-testing-{uuid4().hex}:localhost"
        # The running bots: a transport-only reader in every room, and each agent, team or owner account in the rooms
        # that list it. Hooks query the fixture state without the transport account.
        self._bots: dict[str, AgentBot] = {}
        self._client = self._bot_client("", f"@plugin-testing-reader-{uuid4().hex}:localhost")
        self._hook_client = cast(
            "nio.AsyncClient",
            _StandIn(
                "Matrix client",
                room_get_state=self._room_get_state,
                room_get_state_event=self._room_get_state_event,
            ),
        )
        self._app = FastAPI()
        state = ensure_app_state(self._app)
        state.api_state = ApiState(threading.Lock(), ApiSnapshot(1, runtime_paths, runtime_config=config))
        state.embedded = cast(
            "EmbeddedRuntime",
            _StandIn(
                "MindRoom runtime",
                agent_bot=self._bots.get,
                agent_reply_memberships=self._memberships,
                refresh_agent_reply_memberships_when_needed=self._refresh_memberships_when_needed,
            ),
        )
        bind_room_members(self._app, self._bots)
        state.room_direct = self._room_direct
        mount_plugin_routes(self._app)

    def add_room(
        self,
        room_id: str,
        members: Mapping[str, str | None],
        *,
        power_levels: Mapping[str, Any] | None = None,
        direct: bool = False,
        history_visibility: str = "shared",
        key: str | None = None,
    ) -> Room:
        """Add a room MindRoom reads, with ``members`` joined by display name, and return it.

        ``key`` names the room as an agent's ``rooms`` or an ``access`` rule does. Adding a room again replaces it, as
        a membership change would. A room never added is one no MindRoom bot is in. An agent, a team, or the owner
        account is a member, and its bot in the room, only when ``members`` lists its Matrix ID.
        """
        levels = dict(power_levels) if power_levels is not None else None
        room = Room(room_id, MappingProxyType(dict(members)), levels, direct, history_visibility, key)
        self._rooms[room_id] = room
        for user_id, name in {self._client.user_id: "", **self._entity_names}.items():
            if name == "" or user_id in members:
                self._bot_client(name, user_id).rooms[room_id] = nio.MatrixRoom(room_id, user_id)
            elif name in self._bots:
                self._bot_client(name, user_id).rooms.pop(room_id, None)
        if key is not None:
            update_matrix_state(self.runtime_paths, lambda state: state.add_room(key, room_id, "", key))
        # The next decision reads every room again, as membership events make the bots do live.
        self._memberships.invalidate(self.config, reason="plugin_testing_room_added")
        return room

    def _make_client(self, user_id: str, rooms: dict[str, nio.MatrixRoom]) -> nio.AsyncClient:
        """Return a stand-in Matrix client that reads only the rooms in ``rooms``."""

        async def joined_rooms() -> nio.JoinedRoomsResponse:
            return nio.JoinedRoomsResponse(list(rooms))

        async def joined_members(room_id: str) -> nio.JoinedMembersResponse | nio.JoinedMembersError:
            if room_id not in rooms:
                return nio.JoinedMembersError("Not in this room", "M_FORBIDDEN")
            return await self._joined_members(room_id)

        async def room_get_state(room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
            if room_id not in rooms:
                return nio.RoomGetStateError("Not in this room", "M_FORBIDDEN")
            return await self._room_get_state(room_id, reader_id=user_id)

        async def room_get_state_event(
            room_id: str,
            event_type: str,
            state_key: str = "",
        ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
            if room_id not in rooms:
                return nio.RoomGetStateEventError("Not in this room", "M_FORBIDDEN")
            return await self._room_get_state_event(room_id, event_type, state_key)

        async def room_resolve_alias(room_alias: str) -> nio.RoomResolveAliasError:
            del room_alias
            return nio.RoomResolveAliasError("Room alias not found", "M_NOT_FOUND")

        return cast(
            "nio.AsyncClient",
            _StandIn(
                "Matrix client",
                user_id=user_id,
                rooms=rooms,
                joined_rooms=joined_rooms,
                joined_members=joined_members,
                room_get_state=room_get_state,
                room_get_state_event=room_get_state_event,
                room_resolve_alias=room_resolve_alias,
            ),
        )

    def _bot_client(self, name: str, user_id: str) -> nio.AsyncClient:
        """Return the client of the stand-in for the running bot of that entity name, which reads the rooms it is in."""
        if name not in self._bots:
            client = self._make_client(user_id, {})
            bot = _StandIn(
                "bot",
                running=True,
                observes_room_members=True,
                client=client,
                config=self.config,
                runtime_paths=self.runtime_paths,
                hook_context=_StandIn("bot hooks", send_message=self._send),
                new_work_admission_fence=nullcontext,
            )
            self._bots[name] = cast("AgentBot", bot)
        return cast("nio.AsyncClient", self._bots[name].client)

    def _turn_client(self, agent: str) -> nio.AsyncClient:
        """Return the invoking agent's Matrix client view, whose ``rooms`` are only the rooms it joined."""
        if agent in self._bots:
            return cast("nio.AsyncClient", self._bots[agent].client)
        user_id = next(
            (uid for uid, name in self._entity_names.items() if name == agent),
            self._client.user_id,
        )
        return self._make_client(user_id, {})

    def client(self, user_id: str | None = None) -> TestClient:
        """Return a test client of the plugin's routes, signed in as ``user_id`` with a client session when given."""
        token = None
        if user_id is not None:
            token = self._portal.call(client_session_store(self._app).create, user_id).token
            self._tokens.setdefault(user_id, []).append(token)
        return _PluginClient(self._app, token, self._portal)

    def sign_out(self, user_id: str) -> None:
        """End every client session of ``user_id``, as signing out does."""
        store = client_session_store(self._app)
        for token in self._tokens.pop(user_id, []):
            if store.lookup(token) is not None:
                self._portal.call(store.revoke, token)

    async def _run_on_portal[T](self, fn: Callable[[], Awaitable[T]]) -> T:
        # A BaseException such as pytest.skip would stop AnyIO's portal before provider teardown.
        async def run() -> tuple[T, None] | tuple[None, BaseException]:
            try:
                result = await fn()
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                return None, exc
            return result, None

        result, error = await asyncio.wrap_future(self._portal.start_task_soon(run))
        if error is not None:
            raise error
        return cast("T", result)

    async def call_tool(
        self,
        tool: str,
        function: str,
        arguments: Mapping[str, Any],
        *,
        agent: str,
        sender: str,
        room: str,
    ) -> CallResult:
        """Call ``function`` of the agent's ``tool`` for ``sender`` in ``room`` and return what the call came to.

        It raises ``TurnRefused`` when the agent would not answer the sender there, ``LookupError`` when the agent has
        no such tool or function, and ``PermissionError`` for a function that may need approval. The call runs through
        the plugins' ``tool:*`` hooks and inside the conversation ``current_plugin_context`` reads.
        """
        tool = canonical_tool_name(tool)

        async def run() -> CallResult:
            context = await self._turn_context(agent, sender, room, f"$message{next(self._event_ids)}")
            return await self._call_tool(context, tool, function, arguments)

        return await self._run_on_portal(run)

    async def _call_tool(
        self,
        context: ToolRuntimeContext,
        tool: str,
        function: str,
        arguments: Mapping[str, Any],
    ) -> CallResult:
        agent = context.agent_name
        agent_tools = resolve_agent_tools(self.config, agent, context.plugins.tools)
        entry = next((entry for entry in agent_tools.candidates() if entry.name == tool), None)
        if entry is None:
            msg = f"Agent {agent!r} has no tool {tool!r}"
            raise LookupError(msg)
        gateway = AgentToolContext(
            agent,
            context.requester_id,
            self.config,
            self.runtime_paths,
            context.execution_identity,
            context.resolve_worker_target(),
        )

        async def call(toolkit: Toolkit) -> CallResult:
            target = toolkit_function(toolkit, function)
            if target is None:
                msg = f"Tool {tool!r} has no function {function!r}"
                raise LookupError(msg)
            if may_need_approval(gateway, tool, target):
                msg = f"{tool}.{function} may need approval, which mindroom.plugin_testing cannot give"
                raise PermissionError(msg)
            policy = build_tool_hook_middleware(context.hooks, self.config, self.runtime_paths)
            call_context = ToolCallContext(
                run_id=f"plugin-testing:{uuid4().hex}",
                session_id=context.session_id,
                user_id=context.requester_id,
            )
            return await run_tool_call(
                replace(target, registered_toolkit=tool),
                arguments,
                call_context,
                middleware=(policy,),
            )

        with tool_runtime_context(context):
            return await run_toolkit_operation(gateway, entry, None, call)

    async def fire(self, event: str, *, agent: str, sender: str, room: str, body: str = "", **fields: Any) -> object:  # noqa: ANN401
        """Run the plugins' hooks for ``event`` on ``sender``'s message ``body`` to ``agent`` in ``room``.

        ``fields`` are the event's own; for ``message:before_response``, ``message:final_response_transform``,
        ``message:after_response`` and ``message:cancelled`` they are those of its draft, result or info, and for a
        custom event its ``payload`` and ``source_plugin``. It raises ``TurnRefused`` when the agent would not answer
        the sender there, and returns what the event's hooks returned to MindRoom: the enrichment items, the
        transformed draft, the context the hooks changed, or None for a custom event.
        ``turn:authored`` returns the first public reply or None; ``fields`` may supply a synthetic server timestamp,
        ``mention_user_ids``, ``model_route``, and an async ``complete(route, prompt, instructions)`` fake,
        never a real provider.
        An after-response fixture can pass the captured ``authored_turn`` from its authored hook.
        """
        event = validate_event_name(event)
        if event in BUILTIN_EVENT_NAMES and event not in _TURN_EVENTS and event != EVENT_TURN_AUTHORED:
            msg = f"mindroom.plugin_testing fires message, turn:authored, system:enrich and custom events, not {event}"
            raise ValueError(msg)

        async def run() -> object:
            event_id = f"$message{next(self._event_ids)}"
            context = await self._turn_context(agent, sender, room, event_id)
            if event not in BUILTIN_EVENT_NAMES:
                # A custom event runs in the conversation of the tool call that emits it.
                with tool_runtime_context(context), custom_event_scope():
                    return await emit_custom_event(fields["source_plugin"], event, fields["payload"])
            return await self._fire_turn(context, event, event_id, sender, body, fields)

        return await self._run_on_portal(run)

    async def _fire_authored(
        self,
        context: ToolRuntimeContext,
        base: dict[str, Any],
        event_id: str,
        sender: str,
        body: str,
        fields: dict[str, Any],
    ) -> object:
        if canonical_human_requester_id(sender, self.config, self.runtime_paths) is None:
            msg = "An authored turn needs a human sender."
            raise TurnRefused(msg)
        agent = self.config.agents.get(context.agent_name)
        if agent is None or not sender_has_explicit_reply_access(
            sender,
            context.agent_name,
            self.config,
            self.runtime_paths,
        ):
            return None

        async def current() -> bool:
            return True

        async def unavailable(*_args: object) -> str:
            msg = "Provide an explicit completion fake when firing turn:authored."
            raise IsolatedCompletionError(msg)

        completion = fields.get("complete", unavailable)

        async def complete(
            route: IsolatedModelRoute,
            prompt: str,
            instructions: Sequence[str],
            authorize: Callable[[], Awaitable[Callable[[], bool] | None]],
        ) -> str:
            def require(*predicates: Callable[[], bool] | None) -> None:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise asyncio.CancelledError
                allowed = all(predicate is not None and predicate() is True for predicate in predicates)
                if task is not None and task.cancelling():
                    raise asyncio.CancelledError
                if not allowed:
                    msg = "Isolated completion refused or unavailable."
                    raise IsolatedCompletionError(msg)

            initial = await authorize()
            require(initial)
            require(initial, await authorize())
            return await completion(route, prompt, instructions)

        turn = AuthoredTurn(
            turn_id=event_id,
            author_id=sender,
            source_event_id=event_id,
            revision=(0, event_id),
            text=body,
            server_timestamp_ms=fields.get("server_timestamp_ms", 1),
            agent_name=context.agent_name,
            agent_user_id=context.client.user_id,
            model_name=agent.model,
            room_id=context.target.room_id,
            thread_id=context.target.resolved_thread_id,
            mention_user_ids=fields.get("mention_user_ids"),
            _check=current,
            _authority=lambda: True,
            _route=lambda: fields.get("model_route"),
            _complete=complete,
        )
        _, reply = await emit_authored_turn(
            context.hooks.registry,
            AuthoredTurnContext(**base, turn=turn, turn_id=turn.turn_id, _requester_id=context.requester_id),
        )
        return reply

    async def _fire_turn(
        self,
        context: ToolRuntimeContext,
        event: str,
        event_id: str,
        sender: str,
        body: str,
        fields: dict[str, Any],
    ) -> object:
        base = context.hooks.context_kwargs(
            event,
            config=self.config,
            runtime_paths=self.runtime_paths,
            correlation_id=event_id,
        )
        if event == EVENT_TURN_AUTHORED:
            return await self._fire_authored(context, base, event_id, sender, body, fields)
        origin = classify_turn_origin(
            transport_sender_id=sender,
            requester_id=context.requester_id,
            sender_entity_name=None,
            requester_entity_name=None,
            source_kind=MESSAGE_SOURCE_KIND,
            original_sender=None,
            trusted_user_relay=False,
        )
        envelope = MessageEnvelope(
            event_id,
            context.target,
            body,
            (),
            (),
            context.agent_name,
            origin=origin,
        )
        authored = fields.pop("authored_turn", None) if event == EVENT_MESSAGE_AFTER_RESPONSE else None
        if isinstance(authored, AuthoredTurn):
            base.update(authored_turn=authored, turn_id=authored.turn_id)
        context_type, holder = _TURN_EVENTS[event]
        if holder is None:
            hook_context = context_type(**base, envelope=envelope, **fields)
        else:
            hook_context = context_type(**base, **{holder[0]: holder[1](envelope=envelope, **fields)})
        registry = context.hooks.registry
        if isinstance(hook_context, MessageEnrichContext | SystemEnrichContext):
            return await emit_collect(registry, event, hook_context)
        if isinstance(hook_context, BeforeResponseContext):
            return await emit_transform(registry, event, hook_context)
        if isinstance(hook_context, FinalResponseTransformContext):
            return await emit_final_response_transform(registry, event, hook_context)
        await emit(registry, event, hook_context)
        return hook_context

    async def _turn_context(self, agent: str, sender: str, room_id: str, event_id: str) -> ToolRuntimeContext:
        """Return the conversation of ``sender`` with ``agent`` in ``room_id``, once the agent would answer them there.

        A turn decides as live ones do, from the membership the rooms show now, and the sender must be joined. Its
        requester is the person the sender is, through any bridge alias of theirs.
        """
        if not is_human_requester_id(sender, self.config, self.runtime_paths):
            msg = f"mindroom.plugin_testing sends messages from people, not from {sender}"
            raise ValueError(msg)
        await self._memberships.refresh(self.config, self.runtime_paths, partial(membership_observers, self._bots))
        room = self._rooms.get(room_id)
        if (
            room is None
            or sender not in room.members
            or not is_sender_allowed_for_agent_reply_in_room(
                sender,
                agent,
                self.config,
                room_id,
                self.runtime_paths,
                self._memberships,
            )
        ):
            msg = f"{agent} does not answer {sender} in {room_id}"
            raise TurnRefused(msg)
        plugins = config_plugins(self.config, self.runtime_paths)
        room_mode = self.config.get_entity_thread_mode(agent, self.runtime_paths, room_id=room_id) == "room"
        return ToolRuntimeContext(
            agent_name=agent,
            # The sender's message ``event_id`` starts the turn and, in the agent's thread mode, roots its thread.
            target=MessageTarget.resolve(room_id, None, event_id, event_id, room_mode=room_mode),
            correlation_id=event_id,
            requester_id=resolve_human_requester_alias(sender, self.config, self.runtime_paths),
            client=self._turn_client(agent),
            config=self.config,
            runtime_paths=self.runtime_paths,
            plugins=plugins,
            conversation_reader=cast("ConversationReader", _StandIn("conversation reader")),
            relations=cast("RelationLookup", _StandIn("relation lookup")),
            agent_reply_memberships=self._memberships,
            storage_path=self.runtime_paths.storage_root,
            hooks=HookBindings(
                registry=plugins.hooks,
                registry_state=HookRegistryState(plugins.hooks),
                message_sender=self._send,
                room_state_querier=build_hook_room_state_querier(self._hook_client),
                room_state_events_querier=build_hook_room_state_events_querier(self._hook_client),
                room_state_snapshot_querier=build_hook_room_state_snapshot_querier(self._hook_client),
            ),
        )

    async def _send(
        self,
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, Any] | None,
        *,
        trigger_dispatch: bool = False,  # noqa: ARG002 - nothing dispatches in a test
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,  # noqa: ARG002 - nothing dispatches in a test
    ) -> str | None:
        room = self._rooms.get(room_id)
        if room is None:
            return None
        room.sent.append(SentMessage(body, thread_id, source_hook, dict(extra_content or {}), mentions))
        return f"$sent{next(self._event_ids)}"

    async def _refresh_memberships_when_needed(self) -> None:
        """Refresh the membership index from the rooms when it needs it, as the runtime does for an access check."""
        if self._memberships.needs_refresh(self.config):
            await self._memberships.refresh(self.config, self.runtime_paths, partial(membership_observers, self._bots))

    async def _joined_members(self, room_id: str) -> nio.JoinedMembersResponse | nio.JoinedMembersError:
        room = self._rooms.get(room_id)
        if room is None:
            return nio.JoinedMembersError("Not in this room", "M_FORBIDDEN")
        return nio.JoinedMembersResponse(
            [nio.RoomMember(user, name or "", "") for user, name in room.members.items()],
            room_id,
        )

    async def _room_get_state(
        self,
        room_id: str,
        *,
        reader_id: str | None = None,
    ) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        room = self._rooms.get(room_id)
        if room is None:
            return nio.RoomGetStateError("Not in this room", "M_FORBIDDEN")
        return nio.RoomGetStateResponse(_state_events(room, reader_id), room_id)

    async def _room_get_state_event(
        self,
        room_id: str,
        event_type: str,
        state_key: str = "",
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        room = self._rooms.get(room_id)
        for event in _state_events(room) if room is not None else []:
            if (event["type"], event["state_key"]) == (event_type, state_key):
                return nio.RoomGetStateEventResponse(event["content"], event_type, state_key, room_id)
        return nio.RoomGetStateEventError("Not found", "M_NOT_FOUND")

    async def _room_direct(self, room_id: str) -> bool:
        """Answer as running agents do, through a client of this load's own, whose answers no other load shares."""
        room = nio.MatrixRoom(room_id, self._direct_user)
        for user, name in self._rooms[room_id].members.items():
            room.add_member(user, name, None)
        client = _StandIn(
            "Matrix client",
            user_id=self._direct_user,
            rooms={room_id: room},
            list_direct_rooms=self._no_direct_rooms,
            room_get_state=self._room_get_state,
        )
        # A failed `m.direct` read is the only unknown answer, and this client's never fails.
        return await is_dm_room(cast("nio.AsyncClient", client), room_id) is True

    async def _no_direct_rooms(self) -> nio.DirectRoomsErrorResponse:
        return nio.DirectRoomsErrorResponse("No m.direct account data", "M_NOT_FOUND")


@contextmanager
def load_plugin(
    path: str | Path,
    tmp_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> Iterator[LoadedPlugin]:
    """Load the plugin at ``path`` with ``settings`` under ``config``, as MindRoom starts it, for the block.

    ``config`` is what a ``config.yaml`` holds, such as ``agents``, ``access`` and ``administrators``, without
    ``plugins``; a config without ``models`` gets a ``default`` model, which nothing calls. Its data lives under
    ``tmp_dir``, and the environment is left alone. A config that does not validate, or a plugin that fails to load,
    even only its routes, origin, or lifecycle module, raises, naming why. When the block ends, the plugins published
    before it are published again.
    """
    root = Path(tmp_dir)
    runtime_paths = resolve_runtime_paths(
        config_path=root / "config.yaml",
        storage_path=root / "mindroom_data",
        process_env={COMPUTER_ALLOWED_ORIGINS_ENV: json.dumps([_CLIENT_ORIGIN])},
    )
    entry = {"path": str(Path(path).resolve()), "settings": dict(settings or {})}
    data = {"models": {"default": {"provider": "openai", "id": "unused"}}, **(config or {}), "plugins": [entry]}
    validated = validate_config_with_runtime(data, runtime_paths)
    persist_offline_entity_accounts(validated, runtime_paths)
    published = config_plugins(validated, runtime_paths).generation
    generation = prepare_plugins(validated, runtime_paths)
    # MindRoom serves a plugin whose routes, origin, or lifecycle module fails without them; a test fails on it instead.
    partly = (
        error
        for plugin in generation.plugins.values()
        for error in (plugin.routes_error, plugin.origin_error, plugin.lifespan_error)
    )
    if errors := [*(plugin.error for plugin in generation.skipped), *filter(None, partly)]:
        dispose_plugins(generation)
        raise errors[0]
    with ExitStack() as stack:
        try:
            portal = stack.enter_context(start_blocking_portal())
            # LIFO: retire memory and restore the prior publication before draining, while the portal is alive.
            stack.callback(portal.call, aclose_tool_call_logs, runtime_paths.storage_root)
            plugins = ConfigPlugins.of(generation, validated, runtime_paths)
            serving = portal.call(bind_memory, validated, plugins)
            try:
                publish_plugins(serving.generation)
            except BaseException:
                portal.call(retire_memory, serving.generation)
                raise
        except BaseException:
            dispose_plugins(generation)
            raise
        stack.callback(publish_plugins, published)
        stack.callback(portal.call, retire_memory, serving.generation)
        yield LoadedPlugin(validated, runtime_paths, portal)
