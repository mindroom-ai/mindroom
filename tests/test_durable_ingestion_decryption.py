"""Late Nio decryption refines application work without blocking later input."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import nio
import pytest
from aioresponses import CallbackResult
from nio.crypto import InboundGroupSession, OlmAccount, OlmDevice, OutboundGroupSession, encrypt_attachment
from nio.crypto.cross_signing import CrossSigningIdentity
from nio.durable import DurableSyncConfig, RecordKind, SlidingSyncConfig, SyncBatch, SyncRecord, open_durable_sync
from nio.durable.model import CryptoEvidence

from mindroom.event_journal.models import EventKind, IngestionBatchIntegrityError
from mindroom.matrix import conversation_hydration
from mindroom.matrix.conversation_hydration import ConversationHydrator
from mindroom.matrix.conversation_reads import ConversationReader, projected_visible_messages
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch
from mindroom.matrix.event_types import WORKFLOW_CONTROL_EVENT_TYPE
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix_content_keys import SILENT_SCHEDULE_EVENT_TYPE
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.journal_membership_helpers import admit_room_membership
from tests.test_durable_ingestion_admission import Session, principal_for

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from aioresponses import aioresponses
    from yarl import URL

    from mindroom.event_journal.store import EventJournalStore

ACCOUNT = "@bot:example.org"
SENDER = "@alice:example.org"
ROOM = "!room:example.org"


@pytest.mark.asyncio
@pytest.mark.parametrize("provenance", list(nio.TimelineEventProvenance))
async def test_real_nio_late_decryption_preserves_work_and_history_silence(
    journal_store: EventJournalStore,
    tmp_path: Path,
    provenance: nio.TimelineEventProvenance,
) -> None:
    """An unresolved encrypted event must not poison the stream when its key arrives."""
    principal = journal_store.principal(ACCOUNT)
    consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
    client = nio.AsyncClient("https://example.org", ACCOUNT, device_id="DEVICE")
    client.restore_login(ACCOUNT, "DEVICE", "token")
    session = open_durable_sync(
        client,
        consumer_id=consumer.generation,
        store_path=tmp_path / "crypto",
        config=DurableSyncConfig(sliding=SlidingSyncConfig()),
    )
    await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=session.stream_id)
    frames: asyncio.Queue[bytes] = asyncio.Queue()

    async def request(_method: str, path: str, *_args: object, **_kwargs: object) -> bytes:
        if "/messages?" in path:
            query = parse_qs(urlparse(path).query)
            return json.dumps({"start": query["from"][0], "end": query.get("to", [None])[0], "chunk": []}).encode()
        return await frames.get()

    session._transport.request = request
    skip_crypto_maintenance(session)
    runner = asyncio.create_task(session.run())

    async def send_frame(position: str, room: dict[str, object]) -> None:
        await frames.put(json.dumps({"pos": position, "rooms": {ROOM: room}}).encode())
        async with asyncio.timeout(5):
            while True:
                batch = await session.next_batch()
                if batch is None:
                    await session.wait_for_work()
                    continue
                await _consume_one_ingestion_batch(session, principal, account_id=ACCOUNT)
                if batch.completes_sync:
                    return

    try:
        await send_frame(
            "baseline",
            {
                "initial": True,
                "membership": "join",
                "prev_batch": "old",
                "timeline": [],
                "required_state": [
                    {
                        "type": "m.room.member",
                        "event_id": "$join",
                        "sender": ACCOUNT,
                        "state_key": ACCOUNT,
                        "origin_server_ts": 1,
                        "content": {"membership": "join"},
                    },
                ],
            },
        )
        encrypted, inbound = _encrypted_thread_message()
        await send_frame("ciphertext", {"num_live": 1, "timeline": [encrypted]})
        with session._outbound.transaction():
            assert client.olm is not None
            assert client.olm.merge_inbound_group_session(inbound) is not None
        await send_frame(
            "decrypted",
            {
                "expanded_timeline": provenance is nio.TimelineEventProvenance.HISTORY,
                "limited": provenance is nio.TimelineEventProvenance.RECOVERED,
                "prev_batch": "new",
                "num_live": int(provenance is nio.TimelineEventProvenance.LIVE),
                "timeline": [encrypted],
            },
        )
        clear = await principal.load_event("$late-key")
        assert clear is not None
        assert clear.kind is EventKind.MESSAGE
        assert clear.thread_id == "$thread"
        assert await principal.is_pending("$late-key") is (provenance is not nio.TimelineEventProvenance.HISTORY)
        await principal.settle("$late-key")
        await send_frame("duplicate", {"num_live": 1, "timeline": [encrypted]})
        assert not await principal.is_pending("$late-key")
        await send_frame(
            "next",
            {
                "num_live": 1,
                "timeline": [
                    {
                        "type": "m.room.message",
                        "event_id": "$next",
                        "sender": SENDER,
                        "origin_server_ts": 11,
                        "content": {"msgtype": "m.text", "body": "next request"},
                    },
                ],
            },
        )
        assert await principal.is_pending("$next")
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)
        await session.close()
        await client.close()


def _encrypted_thread_message() -> tuple[dict[str, object], InboundGroupSession]:
    """Encrypt one threaded message and return its matching inbound key."""
    peer = OlmAccount()
    outbound = OutboundGroupSession()
    inbound = InboundGroupSession(
        outbound.session_key,
        peer.identity_keys["ed25519"],
        peer.identity_keys["curve25519"],
        ROOM,
    )
    outbound.mark_as_shared()
    ciphertext = outbound.encrypt(
        json.dumps(
            {
                "room_id": ROOM,
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.text",
                    "body": "late key",
                    "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
                },
            },
        ),
    )
    encrypted = {
        "type": "m.room.encrypted",
        "event_id": "$late-key",
        "sender": SENDER,
        "origin_server_ts": 10,
        "content": {
            "algorithm": "m.megolm.v1.aes-sha2",
            "sender_key": peer.identity_keys["curve25519"],
            "device_id": "ALICE",
            "session_id": outbound.id,
            "ciphertext": ciphertext,
        },
    }
    return encrypted, inbound


def _ciphertext(provenance: nio.TimelineEventProvenance) -> SyncRecord:
    return SyncRecord(
        RecordKind.TIMELINE,
        ROOM,
        {
            "type": "m.room.encrypted",
            "event_id": "$cipher",
            "sender": SENDER,
            "origin_server_ts": 10,
            "content": {
                "algorithm": "m.megolm.v1.aes-sha2",
                "sender_key": "sender-key",
                "device_id": "ALICE",
                "session_id": "session",
                "ciphertext": "AgAAAA",
            },
        },
        provenance=provenance,
        membership_epoch=0,
    )


def _decrypted(record: SyncRecord) -> SyncRecord:
    return replace(
        record,
        clear={
            "type": "m.room.message",
            "event_id": "$cipher",
            "sender": SENDER,
            "origin_server_ts": 10,
            "content": {
                "msgtype": "m.text",
                "body": "old request",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
            },
        },
        crypto=CryptoEvidence(False, "sender-key", "session"),
    )


@pytest.mark.parametrize(
    "plaintext",
    [
        {"type": "m.room.redaction", "redacts": "$victim", "content": {}},
        {"type": "m.room.member", "state_key": "@bob:example.org", "content": {"membership": "leave"}},
    ],
    ids=["redaction", "membership"],
)
def test_decrypted_redaction_or_state_is_not_admitted(plaintext: dict[str, object]) -> None:
    """Redactions and state are never encrypted, so Megolm plaintext cannot claim one the homeserver never checked."""
    source = {**plaintext, "event_id": "$forged", "sender": SENDER, "origin_server_ts": 10}
    decrypted = {"decrypted": True, "verified": False, "sender_key": "sender-key", "session_id": "session"}

    def views(security_metadata: dict[str, object] | None) -> object:
        return ingestion_timeline_views(
            room_id=ROOM,
            source=source,
            provenance=nio.TimelineEventProvenance.LIVE,
            security_metadata=security_metadata,
        )

    assert views(None) is not None
    assert views(decrypted) is None


@pytest.mark.asyncio
async def test_historical_ciphertext_cannot_become_a_new_request(journal_store: EventJournalStore) -> None:
    """Historical silence outlives Nio's bounded duplicate-observation window."""
    stream = uuid4()
    principal = await principal_for(journal_store, stream)
    history = _ciphertext(nio.TimelineEventProvenance.HISTORY)
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 1, (history,))), principal, account_id=ACCOUNT)
    clear = _decrypted(replace(history, provenance=nio.TimelineEventProvenance.LIVE))
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 2, (clear,))), principal, account_id=ACCOUNT)
    assert not await principal.is_pending("$cipher")
    page = await principal.read_conversation(room_id=ROOM, thread_id="$thread", limit=10)
    assert [event.content["body"] for event in page.messages] == ["old request"]
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 3, (clear,))), principal, account_id=ACCOUNT)
    assert not await principal.is_pending("$cipher")


@pytest.mark.asyncio
async def test_historical_ciphertext_stays_silent_after_restart(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """The old-event identity survives process loss without retaining ciphertext."""
    stream = uuid4()
    store = journal_database()
    principal = await principal_for(store, stream)
    history = _ciphertext(nio.TimelineEventProvenance.HISTORY)
    batch = SyncBatch(stream, 1, (history,))
    await _consume_one_ingestion_batch(Session(batch), principal, account_id=ACCOUNT)
    await store.close()
    principal = await principal_for(journal_database(), stream)
    await _consume_one_ingestion_batch(Session(batch), principal, account_id=ACCOUNT)
    retained = await principal.load_event("$cipher")
    assert retained is not None
    assert retained.kind is EventKind.OPAQUE_HISTORY
    assert retained.source == {}
    clear = _decrypted(replace(history, provenance=nio.TimelineEventProvenance.RECOVERED))
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 2, (clear,))), principal, account_id=ACCOUNT)
    assert not await principal.is_pending("$cipher")
    page = await principal.read_conversation(room_id=ROOM, thread_id="$thread", limit=10)
    assert [event.content["body"] for event in page.messages] == ["old request"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "value"), [("sender", "@mallory:example.org"), ("origin_server_ts", 99)])
@pytest.mark.parametrize("opaque_first", [False, True])
async def test_opaque_duplicate_requires_the_same_envelope(
    journal_store: EventJournalStore,
    field: str,
    value: object,
    opaque_first: bool,
) -> None:
    """Accepting newly readable content must not weaken immutable sender identity."""
    stream = uuid4()
    principal = await principal_for(journal_store, stream)
    opaque = _ciphertext(nio.TimelineEventProvenance.HISTORY)
    clear = _decrypted(replace(opaque, provenance=nio.TimelineEventProvenance.LIVE))
    first, second = (opaque, clear) if opaque_first else (clear, opaque)
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 1, (first,))), principal, account_id=ACCOUNT)
    second = replace(
        second,
        source={**second.source, field: value},
        clear=None if second.clear is None else {**second.clear, field: value},
    )
    session = Session(SyncBatch(stream, 2, (second,)))
    with pytest.raises(IngestionBatchIntegrityError):
        await _consume_one_ingestion_batch(session, principal, account_id=ACCOUNT)
    assert session.acked == []
    assert await principal.is_pending("$cipher") is not opaque_first


@pytest.mark.asyncio
async def test_opaque_reobservation_cannot_downgrade_decrypted_work(journal_store: EventJournalStore) -> None:
    """A changed crypto trust decision must not poison or settle an admitted request."""
    stream = uuid4()
    principal = await principal_for(journal_store, stream)
    clear = _decrypted(_ciphertext(nio.TimelineEventProvenance.LIVE))
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 1, (clear,))), principal, account_id=ACCOUNT)
    opaque = replace(clear, clear=None, crypto=None, provenance=nio.TimelineEventProvenance.HISTORY)
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 2, (opaque,))), principal, account_id=ACCOUNT)
    retained = await principal.load_event("$cipher")
    assert retained is not None
    assert retained.kind is EventKind.MESSAGE
    assert retained.thread_id == "$thread"
    assert await principal.is_pending("$cipher")


@pytest.mark.asyncio
async def test_late_historical_decryption_respects_departure_and_rejoin(journal_store: EventJournalStore) -> None:
    """A late key cannot repopulate departed context or revive work after rejoin."""
    stream = uuid4()
    principal = await principal_for(journal_store, stream)
    await admit_room_membership(principal, ROOM, "join")
    history = _ciphertext(nio.TimelineEventProvenance.HISTORY)
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 2, (history,))), principal, account_id=ACCOUNT)
    await admit_room_membership(principal, ROOM, "leave")
    clear = _decrypted(replace(history, membership_epoch=1, provenance=nio.TimelineEventProvenance.LIVE))
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 4, (clear,))), principal, account_id=ACCOUNT)
    page = await principal.read_conversation(room_id=ROOM, thread_id="$thread", limit=10)
    assert not page.messages
    await admit_room_membership(principal, ROOM, "join")
    await _consume_one_ingestion_batch(Session(SyncBatch(stream, 6, (clear,))), principal, account_id=ACCOUNT)
    assert not await principal.is_pending("$cipher")
    page = await principal.read_conversation(room_id=ROOM, thread_id="$thread", limit=10)
    assert [event.content["body"] for event in page.messages] == ["old request"]


def _history_payload(sender: nio.Client) -> tuple[list[dict[str, object]], dict[str, object]]:
    assert sender.olm is not None
    keys = sender.olm.account.identity_keys
    outbound = OutboundGroupSession()
    inbound = InboundGroupSession(outbound.session_key, keys["ed25519"], keys["curve25519"], ROOM)
    outbound.mark_as_shared()
    thread = {"rel_type": "m.thread", "event_id": "$thread"}

    def text(body: str) -> dict[str, object]:
        return {"msgtype": "m.text", "body": body}

    message = "m.room.message"
    sources = [
        ("text", message, text("hello") | {"m.mentions": {"user_ids": [ACCOUNT]}}),
        ("command", message, text("!encrypt confirm")),
        ("approval", message, text("approve") | {"m.relates_to": thread | {"m.in_reply_to": {"event_id": "$card"}}}),
        ("reaction", "m.reaction", {"m.relates_to": {"rel_type": "m.annotation", "event_id": "$card", "key": "✅"}}),
        (
            "edit",
            message,
            text("* edited")
            | {
                "m.new_content": text("edited"),
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$text"},
            },
        ),
        ("schedule", SILENT_SCHEDULE_EVENT_TYPE, {"message": "run the task"}),
        ("workflow", WORKFLOW_CONTROL_EVENT_TYPE, {"action": "pause"}),
        ("live", message, text("new request")),
    ]

    def encrypt(event_type: str, content: dict[str, object]) -> str:
        clear = {"room_id": ROOM, "type": event_type, "content": {"m.relates_to": thread, **content}}
        return outbound.encrypt(json.dumps(clear))

    wire = [
        {
            "room_id": ROOM,
            "type": "m.room.encrypted",
            "event_id": f"${name}",
            "sender": SENDER,
            "origin_server_ts": 101 if name == "live" else index,
            "content": {
                "algorithm": "m.megolm.v1.aes-sha2",
                "sender_key": keys["curve25519"],
                "device_id": "ALICE",
                "session_id": outbound.id,
                "ciphertext": encrypt(event_type, content),
            },
        }
        for index, (name, event_type, content) in enumerate(sources, 1)
    ]
    bundle = {
        "room_keys": [
            {
                "algorithm": "m.megolm.v1.aes-sha2",
                "room_id": ROOM,
                "sender_key": keys["curve25519"],
                "session_id": inbound.id,
                "session_key": inbound.export_session(0),
                "sender_claimed_keys": {"ed25519": keys["ed25519"]},
            },
        ],
        "withheld": [],
    }
    return wire, bundle


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["warm", "walking", "waiting", "timeout", "closing", "first-sync", "live"])
async def test_invited_history_follows_timeline_provenance(  # noqa: C901, PLR0912, PLR0915 - one shared wire flow
    journal_store: EventJournalStore,
    tmp_path: Path,
    aioresponse: aioresponses,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """A real Olm key bundle enables old thread reads without admitting old requests."""
    principal = journal_store.principal(ACCOUNT)
    consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
    client = nio.AsyncClient("https://example.org", ACCOUNT, device_id="BOT")
    client.restore_login(ACCOUNT, "BOT", "test-token")
    session = open_durable_sync(client, consumer_id=consumer.generation, store_path=tmp_path / "crypto")
    await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=session.stream_id)
    runtime = SimpleNamespace(client=client, config=None)
    reader = ConversationReader(
        principal,
        ConversationHydrator(principal, runtime, ACCOUNT, history_session=lambda: session),
    )
    sender = nio.Client(SENDER, "ALICE", store_path=str(tmp_path))
    sender.restore_login(SENDER, "ALICE", "test-token")
    assert sender.olm is not None
    assert sender.store is not None
    assert client.olm is not None
    with closing(sender.store.database):
        wire, bundle = _history_payload(sender)
        ciphertext, file = encrypt_attachment(json.dumps(bundle).encode())
        identity = CrossSigningIdentity.generate(SENDER)
        device = sender.olm.share_keys()["device_keys"]
        party = identity.signed_device_payload(device)
        party["signatures"][SENDER].update(device["signatures"][SENDER])
        recipient = OlmDevice(ACCOUNT, "BOT", client.olm.account.identity_keys)
        with session._outbound.transaction():
            client.olm.account.generate_one_time_keys(1)
            client.olm.account.shared = True
            client.olm.save_account()
        one_time_key = next(iter(client.olm.account.one_time_keys["curve25519"].values()))
        olm = sender.olm.create_session(one_time_key, recipient.curve25519)
        encrypted_bundle = {
            "sender": SENDER,
            "type": "m.room.encrypted",
            "content": sender.olm._olm_encrypt(
                olm,
                recipient,
                "m.room_key_bundle",
                {"room_id": ROOM, "file": {**file, "url": "mxc://example.org/bundle"}},
                sender_device_keys=party,
            ),
        }

    frames: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    downloading, release_download = asyncio.Event(), asyncio.Event()
    stale_walk, release_walk = asyncio.Event(), asyncio.Event()
    root_reads = 0
    root = {
        "room_id": ROOM,
        "type": "m.room.message",
        "event_id": "$thread",
        "sender": SENDER,
        "origin_server_ts": 0,
        "content": {"msgtype": "m.text", "body": "root"},
    }
    member = {"type": "m.room.member", "state_key": ACCOUNT, "sender": SENDER, "content": {"membership": "invite"}}

    async def get(url: URL, **_kwargs: object) -> CallbackResult:
        nonlocal root_reads
        if url.path.endswith("/sync"):
            return CallbackResult(payload=await frames.get())
        if "/download/" in url.path:
            downloading.set()
            await release_download.wait()
            return CallbackResult(body=ciphertext, content_type="application/octet-stream")
        if "/relations/" in url.path:
            if url.path.endswith("/m.replace"):
                if scenario == "walking" and not stale_walk.is_set():
                    stale_walk.set()
                    await release_walk.wait()
                return CallbackResult(payload={"chunk": []})
            return CallbackResult(payload={"chunk": wire[:-1], "recursion_depth": 1})
        assert url.path.endswith("/event/$thread")
        root_reads += 1
        return CallbackResult(payload=root)

    def post(url: URL, **_kwargs: object) -> CallbackResult:
        if url.path.endswith("/keys/query"):
            return CallbackResult(
                payload={
                    "device_keys": {SENDER: {"ALICE": party}},
                    "failures": {},
                    "master_keys": {SENDER: identity.master_key_payload()},
                    "self_signing_keys": {SENDER: identity.self_signing_key_payload()},
                },
            )
        assert "/join/" in url.path
        return CallbackResult(payload={"room_id": ROOM})

    aioresponse.get(re.compile(r"https://example.org/.*"), callback=get, repeat=True)
    aioresponse.post(re.compile(r"https://example.org/.*"), callback=post, repeat=True)
    skip_crypto_maintenance(session)
    observed: list[SyncRecord] = []
    notified: list[SyncRecord] = []

    async def consume(*, expect_work: bool = False) -> SyncBatch:
        while (batch := await session.next_batch()) is None:
            await session.wait_for_work()
        facts = await _consume_one_ingestion_batch(
            session,
            principal,
            account_id=ACCOUNT,
            sender_is_managed=lambda user: user == SENDER,
            on_timeline_record=notified.append,
        )
        assert facts is not None
        assert facts.semantic_event_new is (
            expect_work and any(item.source.get("event_id") == "$live" for item in batch.records)
        )
        observed.extend(batch.records)
        return batch

    async def frame(position: str, *, expect_work: bool = False, **body: object) -> None:
        await frames.put({"next_batch": position, **body})
        while not (await consume(expect_work=expect_work)).completes_sync:
            pass

    async def read() -> list[str]:
        return [
            event.body
            for event in projected_visible_messages(
                await reader.read_strict(room_id=ROOM, thread_id="$thread", limit=20),
            )
        ]

    runner = asyncio.create_task(session.run())
    read_task = None
    try:
        async with asyncio.timeout(10):
            await frame(
                "invite",
                rooms={"invite": {ROOM: {"invite_state": {"events": [member]}}}},
            )
            assert await session.change_membership(
                operation_id=uuid4(),
                room_id=ROOM,
                previous_membership="leave",
                previous_epoch=0,
                current_membership="join",
            )
            await consume()  # Local join is durable before the bundle arrives.
            if scenario == "warm":
                # A bounded read can cache an incomplete walk before a bundle arrives.
                assert await read() == ["root"]
            if scenario == "walking":
                read_task = asyncio.create_task(read())
                await stale_walk.wait()
            await frame("bundle", to_device={"events": [encrypted_bundle]})
            await downloading.wait()
            if scenario == "timeout":
                monkeypatch.setattr(conversation_hydration, "_ROOM_HISTORY_WAIT_SECONDS", 0)
                assert await read() == ["root"]
                return
            if scenario == "closing":
                replacement = nio.AsyncClient("https://example.org", ACCOUNT, device_id="BOT")
                try:
                    replacement.restore_login(ACCOUNT, "BOT", "test-token")
                    runtime.client = replacement
                    read_task = asyncio.create_task(read())
                    await session.close()
                    assert await read_task == ["root"]
                finally:
                    await replacement.close()
                return
            if scenario == "waiting":
                read_task = asyncio.create_task(read())
            release_download.set()
            if scenario == "waiting":
                # Published keys aren't enough: the read must wait for the marker invalidation to commit.
                while await session.next_batch() is None:
                    await session.wait_for_work()
                assert root_reads == 0
            assert [item.kind for item in (await consume()).records] == [RecordKind.ROOM_HISTORY]
            release_walk.set()
            old_replies = ["edited", "!encrypt confirm", "approve"]
            if scenario in {"warm", "walking", "waiting"}:
                messages = await read() if read_task is None else await read_task
                assert messages == ["root", *old_replies]
                assert root_reads == (2 if scenario in {"warm", "walking"} else 1)

            joined = {**member, "event_id": "$join", "origin_server_ts": 100, "content": {"membership": "join"}}
            initial = {"state": {"events": [joined]}, "timeline": {"events": wire[:-1], "prev_batch": "before"}}
            await frame("joined", rooms={"join": {ROOM: initial}})
            historical = [item for item in observed if item.crypto and item.crypto.key_shared_by == SENDER]
            assert [item.source["event_id"] for item in historical] == [item["event_id"] for item in wire[:-1]]
            assert all(item.provenance is nio.TimelineEventProvenance.HISTORY for item in historical)
            assert not notified
            assert not await principal.pending()
            if scenario == "first-sync":
                page = await reader.read(room_id=ROOM, thread_id="$thread", limit=20)
                assert [event.body for event in projected_visible_messages(page)] == old_replies
                assert root_reads == 0

            observed.clear()
            await frame("repeat", rooms={"join": {ROOM: {"timeline": {"events": wire[:-1]}}}})
            assert {
                item.source["event_id"] for item in observed if item.provenance is nio.TimelineEventProvenance.LIVE
            } == {item["event_id"] for item in wire[:-1]}
            assert not await principal.pending()
            if scenario == "live":
                await frame("live", expect_work=True, rooms={"join": {ROOM: {"timeline": {"events": wire[-1:]}}}})
                live = notified[-1]
                assert live.provenance is nio.TimelineEventProvenance.LIVE
                assert live.crypto is not None
                assert live.crypto.key_shared_by == SENDER
                assert [item.event_id for item in await principal.pending()] == ["$live"]
    finally:
        runner.cancel()
        if read_task is not None:
            read_task.cancel()
            await asyncio.gather(read_task, return_exceptions=True)
        await reader.hydrator.cancel_pending()
        await asyncio.gather(runner, return_exceptions=True)
        await session.close()
        await client.close()
