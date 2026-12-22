"""A person's short status: who may change it, when it ends, and which turns read it."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, MagicMock, Mock

import nio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import State

from mindroom.api import main
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.commands.handler import handle_command
from mindroom.commands.parsing import CommandType, command_parser
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths, tracking_dir
from mindroom.custom_tools.personal_status import PersonalStatusTools
from mindroom.dispatch_source import HOOK_SOURCE_KIND, SCHEDULED_SOURCE_KIND
from mindroom.message_target import MessageTarget
from mindroom.personal_status import store
from mindroom.personal_status.store import new_status, read_status, save_status
from mindroom.response_sources import Owned
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from tests.agent_tool_helpers import toolkit_offers
from tests.api.conftest import publish_api_config
from tests.authorization_helpers import make_test_command_handler_context, make_test_tool_runtime_context
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.response_runner_helpers import _noop_typing, _plain_request, _target
from tests.runtime_fixture_helpers import runtime_paths_for, test_runtime_paths
from tests.support.matrix_http import matrix_http_client, matrix_identity
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import patch_response_runner_module
from tests.test_reply_records_turns import _answer, _model_stream, _regeneration, _reply, _streaming_bot
from tests.test_system_enrich import _message_turn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import EnrichmentItem
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_origin import TurnOrigin

ALICE = "@alice:localhost"
BOB = "@bob:localhost"
ALIAS = "@alice-bridge:localhost"
BOT = "@mindroom_other:localhost"
USER = "@user:localhost"
ROOM = "!room:localhost"
HOUR = timedelta(hours=1)


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """Return a runtime of this test's own."""
    return test_runtime_paths(tmp_path)


@pytest.fixture
def later(monkeypatch: pytest.MonkeyPatch) -> Callable[[timedelta], None]:
    """Return a function that moves the store's clock ahead."""

    def move(delta: timedelta) -> None:
        now = datetime.now(UTC) + delta
        monkeypatch.setattr(store, "datetime", Mock(wraps=datetime, now=lambda _tz: now))

    return move


def _set(paths: RuntimePaths, user: str, text: str, *, agent: str | None = None, length: timedelta = HOUR) -> bool:
    return save_status(paths, user, new_status(text, length, set_by_agent=agent), by_agent=agent is not None)


def test_a_status_is_set_replaced_cleared_and_kept_per_person(paths: RuntimePaths) -> None:
    """One record per person, in a file only the runtime's user can read."""
    assert read_status(paths, ALICE) is None
    assert _set(paths, ALICE, "  Focus mode ")
    assert _set(paths, BOB, "Tired")
    assert _set(paths, ALICE, "On my way")

    status = read_status(paths, ALICE)
    assert status is not None
    assert (status.text, status.set_by_agent) == ("On my way", None)
    assert timedelta(minutes=59) < status.expires_at - datetime.now(UTC) <= HOUR
    assert (tracking_dir(paths) / "personal_status.json").stat().st_mode & 0o777 == 0o600

    assert save_status(paths, ALICE, None, by_agent=False)
    assert save_status(paths, ALICE, None, by_agent=False)
    assert read_status(paths, ALICE) is None
    assert read_status(paths, BOB) is not None


def test_a_status_ends_by_itself(paths: RuntimePaths, later: Callable[[timedelta], None]) -> None:
    """An ended status is gone for readers, no longer blocks an agent, and leaves the file at the next write."""
    _set(paths, ALICE, "Focus mode")
    _set(paths, BOB, "Tired", length=2 * HOUR)
    later(HOUR)
    assert read_status(paths, ALICE) is None
    assert read_status(paths, BOB) is not None

    assert save_status(paths, BOB, None, by_agent=False)
    assert json.loads((tracking_dir(paths) / "personal_status.json").read_text()) == {}
    assert _set(paths, ALICE, "Lunch", agent=BOT)


@pytest.mark.parametrize("text", ["", "   ", "x" * 201, "two\nlines", "two\u2028lines"])
def test_the_text_is_one_short_line(text: str) -> None:
    """A status is 1 to 200 characters on one line."""
    with pytest.raises(ValueError, match="1 to 200 characters"):
        new_status(text, HOUR)


def test_the_length_is_one_minute_to_seven_days() -> None:
    """Both limits themselves are allowed."""
    assert new_status("x" * 200, timedelta(minutes=1)).text == "x" * 200
    assert new_status("Away", timedelta(days=7))
    for length in (timedelta(seconds=59), timedelta(0), -HOUR, timedelta(days=7, seconds=1)):
        with pytest.raises(ValueError, match="1 minute to 7 days"):
            new_status("Away", length)


def test_an_agent_changes_only_what_an_agent_set(paths: RuntimePaths) -> None:
    """The person's own status survives an agent's set and clear; an agent's can be replaced by anyone."""
    assert _set(paths, ALICE, "Lunch", agent=BOT)
    assert _set(paths, ALICE, "Walking", agent="@mindroom_second:localhost")
    assert _set(paths, ALICE, "Focus mode")

    assert not _set(paths, ALICE, "Lunch", agent=BOT)
    assert not save_status(paths, ALICE, None, by_agent=True)
    status = read_status(paths, ALICE)
    assert status is not None
    assert (status.text, status.set_by_agent) == ("Focus mode", None)


def test_an_unreadable_file_reads_as_no_status_and_is_not_overwritten(paths: RuntimePaths) -> None:
    """A write never replaces records it could not read."""
    path = tracking_dir(paths) / "personal_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not json")
    assert read_status(paths, ALICE) is None
    with pytest.raises(OSError, match="Could not read"):
        _set(paths, ALICE, "Focus mode")
    path.write_text('{"@alice:localhost": {"text": "Focus mode", "expires_at": "2999-01-01T00:00:00"}}')
    assert read_status(paths, ALICE) is None


# The turns that read it


def _status_lines(items: tuple[EnrichmentItem, ...]) -> list[str]:
    return [item.text for item in items if item.key == "personal_status"]


async def _agent_lines(bot: AgentBot, request: ResponseRequest) -> list[str]:
    model = AsyncMock(return_value="An answer.")
    assert await _answer(bot, request, model) == Owned()
    return _status_lines(model.await_args.args[0].transient_enrichment_items)


def _turn_from(origin: TurnOrigin) -> ResponseRequest:
    request = _message_turn()
    preparation = request.payload_preparation
    assert preparation is not None
    envelope = replace(request.response_envelope, origin=origin)
    return replace(
        request,
        response_envelope=envelope,
        payload_preparation=replace(preparation, dispatch=replace(preparation.dispatch, envelope=envelope)),
    )


@pytest.mark.asyncio
async def test_an_agent_reads_the_status_of_the_person_it_answers(tmp_path: Path) -> None:
    """The line names the text, the end in the agent's time zone, and that nothing is asked; history never keeps it."""
    bot = await _streaming_bot(tmp_path)
    bot.config.agents[bot.agent_name].timezone = "Asia/Tokyo"
    paths = runtime_paths_for(bot.config)
    save_status(paths, USER, new_status("Focus mode", HOUR, room_id=ROOM, event_id="$said"), by_agent=False)
    status = read_status(paths, USER)
    assert status is not None

    model = AsyncMock(return_value="An answer.")
    assert await _answer(bot, _message_turn(), model) == Owned()

    [item] = [i for i in model.await_args.args[0].transient_enrichment_items if i.key == "personal_status"]
    end, start = (f"{t + timedelta(hours=9):%Y-%m-%d %H:%M} JST" for t in (status.expires_at, status.set_at))
    assert item.text == (
        f'Status of {USER}, who wrote this message, until {end}: "Focus mode". '
        f"Set at {start} by themselves from https://matrix.to/#/{ROOM}/$said. This is background, not a request."
    )
    assert (item.persist, item.minimal_required) == (False, True)


@pytest.mark.asyncio
async def test_a_team_reads_the_status_of_the_person_it_answers(tmp_path: Path) -> None:
    """A team turn gets the same line."""
    bot = await _streaming_bot(tmp_path)
    _set(runtime_paths_for(bot.config), USER, "Focus mode")
    model = AsyncMock(return_value="Team answer.")
    with patch_response_runner_module(
        team_response_stream=_model_stream(model),
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        await unwrap_extracted_collaborator(bot._response_runner).generate_team_response_helper(
            _plain_request(_target()),
            member_names=[bot.agent_name],
            team_mode="coordinate",
        )
    [line] = _status_lines(model.await_args.args[1].transient_enrichment_items)
    assert '"Focus mode"' in line


@pytest.mark.asyncio
async def test_an_edited_message_is_answered_with_the_status(tmp_path: Path) -> None:
    """The answer an edit regenerates reads the status there is then."""
    bot = await _streaming_bot(tmp_path)
    assert await _agent_lines(bot, _plain_request(_target())) == []
    _set(runtime_paths_for(bot.config), USER, "Focus mode")
    assert len(await _agent_lines(bot, _regeneration(answer_event_id=(await _reply(bot)).event_id))) == 1


@pytest.mark.asyncio
async def test_an_ended_status_is_not_read(tmp_path: Path, later: Callable[[timedelta], None]) -> None:
    """The line stops when the status ends."""
    bot = await _streaming_bot(tmp_path)
    _set(runtime_paths_for(bot.config), USER, "Focus mode")
    later(HOUR)
    assert await _agent_lines(bot, _message_turn()) == []


_RELAYED = message_origin(
    sender_id=BOT,
    sender_entity_name="other",
    requester_id=USER,
    original_sender=USER,
    trusted_user_relay=True,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "lines"),
    [
        pytest.param(message_origin(sender_id=USER), 1, id="the-person"),
        pytest.param(message_origin(sender_id=BOB), 0, id="another-person"),
        pytest.param(replace(_RELAYED, intent=TurnIntent.ROUTER_HANDOFF), 1, id="the-person-routed"),
        pytest.param(_RELAYED, 0, id="an-agent-writing-for-the-person"),
        pytest.param(message_origin(sender_id=USER, source_kind=SCHEDULED_SOURCE_KIND), 0, id="scheduled"),
        pytest.param(message_origin(sender_id=USER, source_kind=HOOK_SOURCE_KIND), 0, id="hook"),
        pytest.param(
            message_origin(sender_id=BOT, sender_entity_name="other", requester_id=USER),
            0,
            id="another-agent",
        ),
        pytest.param(
            replace(message_origin(sender_id=BOB, requester_id=USER), acts_for_requester=True),
            0,
            id="contact-counterparty",
        ),
        pytest.param(
            replace(message_origin(sender_id=USER), automation_origin=SCHEDULED_SOURCE_KIND),
            0,
            id="relayed-automation",
        ),
    ],
)
async def test_only_a_turn_the_person_started_reads_it(tmp_path: Path, origin: TurnOrigin, lines: int) -> None:
    """Nothing that merely runs for the person, and nobody else, gets the line."""
    bot = await _streaming_bot(tmp_path)
    _set(runtime_paths_for(bot.config), USER, "Focus mode")
    assert len(await _agent_lines(bot, _turn_from(origin))) == lines


# The tool


@pytest.fixture
def tool_context(paths: RuntimePaths) -> ToolRuntimeContext:
    """Return a turn of the helper that a bridged person started."""
    config = Config(
        agents={"helper": AgentConfig(display_name="Helper")},
        authorization={"aliases": {ALICE: [ALIAS]}},
    )
    persist_entity_accounts(config, paths)
    return make_test_tool_runtime_context(
        agent_name="helper",
        target=MessageTarget.resolve(room_id=ROOM, thread_id="$thread", reply_to_event_id="$event"),
        requester_id=ALIAS,
        client=Mock(spec=nio.AsyncClient, user_id="@transport:localhost", rooms={}),
        config=config,
        runtime_paths=paths,
        conversation_reader=AsyncMock(),
        relations=Mock(),
    )


async def _call(context: ToolRuntimeContext, action: str, **kwargs: object) -> dict[str, Any]:
    with tool_runtime_context(context):
        return json.loads(await PersonalStatusTools().personal_status(action, **kwargs))


@pytest.mark.asyncio
async def test_the_tool_sets_and_clears_for_the_requester(tool_context: ToolRuntimeContext) -> None:
    """The status belongs to the person asking, names the agent, and lasts two hours unless told otherwise."""
    paths = tool_context.runtime_paths
    answer = await _call(tool_context, "set", text="On my way")
    status = read_status(paths, ALICE)
    assert status is not None
    assert answer["status"] == "ok"
    assert answer["expires_at"] == status.expires_at.isoformat()
    assert status.set_by_agent == entity_ids(tool_context.config, paths)["helper"].full_id
    assert status.source_url == f"https://matrix.to/#/{tool_context.room_id}/{tool_context.reply_to_event_id}"
    assert timedelta(minutes=119) < status.expires_at - datetime.now(UTC) <= 2 * HOUR

    await _call(tool_context, "set", text="Lunch", minutes=30)
    status = read_status(paths, ALICE)
    assert status is not None
    assert status.expires_at - datetime.now(UTC) <= timedelta(minutes=30)
    assert (await _call(tool_context, "clear"))["status"] == "ok"
    assert read_status(paths, ALICE) is None


@pytest.mark.asyncio
async def test_the_tool_leaves_the_persons_own_status(tool_context: ToolRuntimeContext) -> None:
    """The answer says why, and names the command the person can use."""
    _set(tool_context.runtime_paths, ALICE, "Focus mode")
    for action, params in (("set", {"text": "Lunch"}), ("clear", {})):
        answer = await _call(tool_context, action, **params)
        assert answer["status"] == "error"
        assert "/now" in answer["message"]
    status = read_status(tool_context.runtime_paths, ALICE)
    assert status is not None
    assert status.text == "Focus mode"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "params"),
    [("set", {}), ("set", {"text": "a\nb"}), ("set", {"text": "Away", "minutes": 10**12}), ("clear", {"text": "x"})],
)
async def test_the_tool_refuses_bad_input(
    tool_context: ToolRuntimeContext,
    action: str,
    params: dict[str, object],
) -> None:
    """Bad input is an error answer and changes nothing."""
    assert (await _call(tool_context, action, **params))["status"] == "error"
    assert read_status(tool_context.runtime_paths, ALICE) is None


@pytest.mark.asyncio
async def test_the_tool_needs_a_person_and_an_unrestricted_turn(tool_context: ToolRuntimeContext) -> None:
    """An agent has no status of its own, and a turn that text from outside started cannot leave one behind."""
    config, paths = tool_context.config, tool_context.runtime_paths
    helper = entity_ids(config, paths)["helper"].full_id
    assert "person" in (await _call(replace(tool_context, requester_id=helper), "set", text="Busy"))["message"]

    restricted = replace(tool_context, turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})))
    with tool_runtime_context(restricted):
        result = await run_tool_call(
            toolkit_offers(PersonalStatusTools(), "personal_status"),
            {"action": "set", "text": "Busy"},
            ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None),
            middleware=(build_tool_hook_middleware(restricted.hooks, config, paths),),
        )
    assert result.status == "denied"
    assert read_status(paths, ALICE) is None


# The command


async def _now(paths: RuntimePaths, text: str, *, sender: str = ALICE, **flags: bool) -> str:
    command = command_parser.parse(text)
    assert command is not None
    assert command.type is CommandType.NOW
    send = AsyncMock(return_value="$reply")
    await handle_command(
        context=make_test_command_handler_context(
            client=AsyncMock(),
            config=Config(authorization={"aliases": {ALICE: [ALIAS]}}, timezone="Asia/Tokyo"),
            runtime_paths=paths,
            logger=MagicMock(),
            stable_target=MessageTarget.resolve(ROOM, "$thread", "$command"),
            record_handled_turn=AsyncMock(),
            record_command_result=AsyncMock(),
            send_response=send,
            agent_reply_memberships=MagicMock(),
        ),
        room=nio.MatrixRoom(ROOM, "@bot:localhost"),
        event=Mock(sender=sender, event_id="$command", source={}),
        command=command,
        requester_user_id=sender,
        **flags,
    )
    return send.await_args.args[0]


@pytest.mark.asyncio
async def test_now_shows_sets_and_clears(paths: RuntimePaths) -> None:
    """`/now` is the person's own hand: it also replaces what an agent set."""
    assert "no status" in await _now(paths, "/now")
    _set(paths, ALICE, "Lunch", agent=BOT)
    shown = await _now(paths, "/now")
    assert f"Lunch** until {_tokyo(paths)}. {BOT} set it at {_tokyo(paths, 'set_at')}." in shown

    answer = await _now(paths, "!now on my way 45m", sender=ALIAS)
    status = read_status(paths, ALICE)
    assert status is not None
    assert (status.text, status.set_by_agent) == ("on my way", None)
    assert answer == f"Your status is **on my way** until {_tokyo(paths)}."
    source = f"https://matrix.to/#/{ROOM}/$command"
    assert status.source_url == source
    assert f"You set it at {_tokyo(paths, 'set_at')} from [this message]({source})." in await _now(paths, "/now")

    assert "cleared" in await _now(paths, "/now Clear")
    assert read_status(paths, ALICE) is None


def _tokyo(paths: RuntimePaths, moment: Literal["expires_at", "set_at"] = "expires_at") -> str:
    status = read_status(paths, ALICE)
    assert status is not None
    time = status.set_at if moment == "set_at" else status.expires_at
    return f"{time + timedelta(hours=9):%Y-%m-%d %H:%M} JST"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "text", "length"),
    [
        ("on my way", "on my way", 2 * HOUR),
        ("on my way 45m", "on my way", timedelta(minutes=45)),
        ("focus mode 2H", "focus mode", 2 * HOUR),
        ("in Berlin   2d", "in Berlin", timedelta(days=2)),
        ("gym 1h30m", "gym", timedelta(minutes=90)),
        ("travelling 1d", "travelling", timedelta(days=1)),
        ("in room 12", "in room 12", 2 * HOUR),
        ("reading 5m papers", "reading 5m papers", 2 * HOUR),
        ("clear desk 1h", "clear desk", HOUR),
    ],
)
async def test_now_reads_a_trailing_length(paths: RuntimePaths, args: str, text: str, length: timedelta) -> None:
    """Only a last word such as 45m, 2h, 1h30m or 1d is a length."""
    await _now(paths, f"/now {args}")
    status = read_status(paths, ALICE)
    assert status is not None
    assert status.text == text
    assert length - timedelta(minutes=1) < status.expires_at - datetime.now(UTC) <= length


@pytest.mark.asyncio
@pytest.mark.parametrize("args", ["45m", "away 8d", "away 0m", "x" * 201, "away 99999d"])
async def test_now_explains_bad_input(paths: RuntimePaths, args: str) -> None:
    """A status it cannot save changes nothing and shows the usage."""
    answer = await _now(paths, f"/now {args}")
    assert answer.startswith("❌")
    assert "/now on my way 45m" in answer
    assert read_status(paths, ALICE) is None


@pytest.mark.asyncio
async def test_nobody_else_sets_it_with_now(paths: RuntimePaths) -> None:
    """Neither an agent writing for the person nor a contact's other side runs the command as them."""
    for flags in ({"acts_for_requester": True}, {"acts_for_requester": True, "contact_owner_substituted": True}):
        assert (await _now(paths, "/now busy", **flags)).startswith("❌")
    assert read_status(paths, ALICE) is None


# The API

_PATH = "/api/personal-status"
_ORIGIN = "https://chat.example"


@pytest.fixture(params=["https", "olm"])
def client_for(
    request: pytest.FixtureRequest,
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[str], TestClient]]:
    """Sign in over both carriers the chat app uses."""
    paths = resolve_runtime_paths(
        config_path=paths.config_path,
        storage_path=paths.storage_root,
        process_env={**paths.process_env, "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_ORIGIN}"]'},
    )
    state = ensure_app_state(FastAPI())
    for api in (main.app, main.client_api_app):
        monkeypatch.setattr(api, "state", State({"mindroom_app_state": state}))
    main.initialize_api_app(main.app, paths)
    publish_api_config(main.app, Config(bot_accounts=[BOT], authorization={"aliases": {ALICE: [ALIAS]}}))
    clients: list[TestClient] = []

    def client(user: str) -> TestClient:
        if request.param == "olm":
            result = matrix_http_client(main.client_api_app, matrix_identity(user))
        else:
            token = client_session_store(main.app).create(user).token
            headers = {"Authorization": f"Bearer {token}", "Origin": _ORIGIN}
            result = TestClient(main.app, base_url="https://mindroom.test", headers=headers)
        clients.append(result)
        return result

    yield client
    for item in clients:
        item.close()


def _in(delta: timedelta) -> str:
    return (datetime.now(UTC) + delta).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_the_api_reads_saves_and_clears_the_callers_own(
    client_for: Callable[[str], TestClient],
    paths: RuntimePaths,
) -> None:
    """Each person sees their own status, and saving an agent's makes it the person's."""
    alice, bob = client_for(ALICE), client_for(BOB)
    assert alice.get(_PATH).json() == {"status": None}
    _set(paths, ALICE, "Lunch", agent=BOT)
    shown = alice.get(_PATH).json()["status"]
    assert (shown["text"], shown["set_by_agent"], shown["source_url"]) == ("Lunch", BOT, None)

    until = _in(HOUR)
    saved = client_for(ALIAS).put(_PATH, json={"text": "Lunch", "expires_at": until})
    assert (saved.status_code, saved.json()) == (
        200,
        {
            "status": {
                "text": "Lunch",
                "expires_at": until,
                "set_at": saved.json()["status"]["set_at"],
                "set_by_agent": None,
                "source_url": None,
            },
        },
    )
    assert datetime.now(UTC) - datetime.fromisoformat(saved.json()["status"]["set_at"]) < timedelta(minutes=1)
    assert saved.headers["cache-control"] == "no-store"
    assert alice.get(_PATH).json() == saved.json()
    assert bob.get(_PATH).json() == {"status": None}

    assert bob.delete(_PATH).status_code == 204
    assert alice.get(_PATH).json() == saved.json()
    assert [alice.delete(_PATH).status_code for _ in range(2)] == [204, 204]
    assert alice.get(_PATH).json() == {"status": None}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": "Away"},
        {"text": "", "expires_at": _in(HOUR)},
        {"text": "a\nb", "expires_at": _in(HOUR)},
        {"text": "x" * 201, "expires_at": _in(HOUR)},
        {"text": "Away", "expires_at": "2030-01-01T00:00:00"},
        {"text": "Away", "expires_at": "9999-12-31T23:59:59-12:00"},
        {"text": "Away", "expires_at": _in(-HOUR)},
        {"text": "Away", "expires_at": _in(timedelta(days=8))},
        {"text": "Away", "expires_at": _in(HOUR), "set_by_agent": BOT},
    ],
)
def test_the_api_refuses_bad_input(client_for: Callable[[str], TestClient], body: dict[str, str]) -> None:
    """Every invalid body answers 422 and saves nothing."""
    alice = client_for(ALICE)
    assert alice.put(_PATH, json=body).status_code == 422
    assert alice.get(_PATH).json() == {"status": None}


def test_the_api_needs_a_signed_in_person(client_for: Callable[[str], TestClient]) -> None:
    """A bot account has no status, and no session answers 401."""
    assert client_for(BOT).get(_PATH).status_code == 403
    assert TestClient(main.app, base_url="https://mindroom.test").get(_PATH).status_code == 401
