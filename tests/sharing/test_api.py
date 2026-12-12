"""Exercise the sharing router through both client transports, not dependency overrides."""

from __future__ import annotations

from dataclasses import replace
from threading import Lock
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from mindroom.api import main
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_api import create_client_api_app, install_client_api_routes
from mindroom.api.client_sessions import client_session_store
from mindroom.api.config_lifecycle import ApiSnapshot, ApiState
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.reload_status import ConfigReloadStatus
from mindroom.response_admission import ResponseAdmissionGate
from mindroom.sharing import matrix_access as delivery
from mindroom.sharing.models import DAY, DEDUP_SECONDS, LEASE_SECONDS, ShareStatus
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.sharing.conftest import ALIAS, BOT, DRAFT, OTHER, OTHER_TARGET, OWNER, SOURCE, TARGET
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any, Literal

    import nio
    from httpx import Response

    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from tests.sharing.conftest import Clock, Matrix

_ITEMS = "/api/sharing/items"
_RULES = "/api/sharing/rules"
_DRAFT = DRAFT.model_dump(mode="json")
_RULE = {"name": "Review notes", "source_kind": "note", "target_room_id": TARGET}
_AUTO_RULE = _RULE | {"delivery_mode": "auto_share", "source_match": {"source_room_id": SOURCE}}
_CONFIRMED_AUTO_RULE = _AUTO_RULE | {"confirm_auto_share": True}
_FINGERPRINT = "a" * 64
_RELOAD_UNAVAILABLE = {
    "code": "delivery_unavailable",
    "message": "Configuration reload is in progress; retry once applied.",
}


def _check(response: Response, status: int) -> Response:
    assert response.status_code == status, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response


@pytest.fixture
def app(matrix: Matrix) -> FastAPI:
    """Install the same routes as the production HTTPS app, with a bound test runtime."""
    app = FastAPI()
    install_client_api_routes(app, include_websockets=True)
    state = ensure_app_state(app)
    state.api_state = ApiState(Lock(), ApiSnapshot(1, matrix.paths, runtime_config=matrix.config))

    async def read_state(room_id: str) -> RoomStateSnapshot:
        snapshot = await matrix.state(room_id)
        if snapshot is None:
            raise HTTPException(503, "Matrix state unavailable")
        return snapshot

    async def read_members(room_id: str) -> dict[str, str | None]:
        members = await matrix.members(room_id)
        if members is None:
            raise HTTPException(503, "Matrix members unavailable")
        return members

    state.room_state = read_state
    state.room_members = read_members
    state.room_bots = matrix.bots
    return app


@pytest.fixture(params=["https", "olm"])
def client(request: pytest.FixtureRequest, app: FastAPI) -> Iterator[TestClient]:
    """Use actual client sessions for direct HTTP, or an authenticated Matrix carrier scope."""
    if request.param == "https":
        session = client_session_store(app).create(ALIAS)
        client = TestClient(app, base_url="https://testserver", headers={"Authorization": f"Bearer {session.token}"})
    else:
        client = matrix_http_client(create_client_api_app(app), matrix_identity(ALIAS))
    with client:
        yield client


def test_sharing_preflight_uses_client_origins(matrix: Matrix, monkeypatch: pytest.MonkeyPatch) -> None:
    """Production CORS allows configured clients only on the exact sharing prefix."""
    origin = "https://chat.example.org"
    paths = replace(
        matrix.paths,
        process_env={
            **matrix.paths.process_env,
            "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{origin}"]',
            "MINDROOM_DASHBOARD_CORS_ALLOWED_ORIGINS": "https://dashboard.example.org",
        },
    )
    monkeypatch.setattr(
        ensure_app_state(main.app),
        "api_state",
        ApiState(Lock(), ApiSnapshot(1, paths, runtime_config=matrix.config)),
    )
    http = TestClient(main.app)
    headers = {
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization, content-type",
    }
    allowed = http.options(_ITEMS, headers=headers)
    assert allowed.status_code == 200
    assert allowed.headers["Access-Control-Allow-Origin"] == origin
    assert "Access-Control-Allow-Credentials" not in allowed.headers

    disallowed = http.options(_ITEMS, headers=headers | {"Origin": "https://unlisted.example.org"})
    sibling = http.options("/api/sharingX/items", headers=headers)
    for blocked in (disallowed, sibling):
        assert blocked.status_code == 400
        assert "Access-Control-Allow-Origin" not in blocked.headers


def test_all_eleven_routes_and_stable_pagination(client: TestClient) -> None:
    """Both transports can use the full queue and rules lifecycle with identical responses."""
    first = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    second = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    assert first["owner_user_id"] == OWNER
    assert first["status"] == "pending"
    assert "intent" not in first
    assert "delivery_frozen_payload_json" not in first
    page = _check(client.get(_ITEMS, params={"limit": 1}), 200).json()
    assert len(page["items"]) == 1
    next_page = _check(client.get(_ITEMS, params={"cursor": page["next_cursor"], "limit": 1}), 200).json()
    assert {first["item_id"], second["item_id"]} == {page["items"][0]["item_id"], next_page["items"][0]["item_id"]}
    assert next_page["next_cursor"] is None
    item_url = f"{_ITEMS}/{first['item_id']}"
    assert _check(client.get(item_url), 200).json() == first
    assert _check(client.patch(item_url, json={"title": "Changed title"}), 200).json()["title"] == "Changed title"
    share_url = f"{item_url}/share"
    sent = _check(client.post(share_url, json={"target_room_id": TARGET}), 200).json()
    assert sent["shared_event_id"]
    assert _check(client.post(share_url, json={"target_room_id": TARGET}), 200).json() == sent
    _check(client.post(share_url, json={"target_room_id": OTHER_TARGET}), 409)
    _check(client.patch(item_url, json={"title": "Cannot edit now"}), 409)
    second_url = f"{_ITEMS}/{second['item_id']}"
    assert _check(client.post(f"{second_url}/dismiss"), 200).json()["status"] == "dismissed"
    assert not _check(client.delete(second_url), 204).content
    _check(client.get(second_url), 404)

    rule = _check(client.post(_RULES, json=_RULE), 201).json()
    assert rule["delivery_mode"] == "queue_for_review"
    assert rule["consent_granted_at"] is None
    rule_url = f"{_RULES}/{rule['rule_id']}"
    second_rule = _check(client.post(_RULES, json=_RULE | {"name": "Review more notes"}), 201).json()
    rule_page = _check(client.get(_RULES, params={"limit": 1}), 200).json()
    assert rule_page["next_cursor"] == rule_page["rules"][0]["rule_id"]
    next_rules = _check(client.get(_RULES, params={"limit": 1, "cursor": rule_page["next_cursor"]}), 200).json()
    assert next_rules["next_cursor"] is None
    assert {first["rule_id"] for first in rule_page["rules"] + next_rules["rules"]} == {
        rule["rule_id"],
        second_rule["rule_id"],
    }
    assert _check(client.patch(rule_url, json={"enabled": False}), 200).json()["enabled"] is False
    _check(client.delete(rule_url), 204)
    _check(client.delete(f"{_RULES}/{second_rule['rule_id']}"), 204)
    assert _check(client.get(_RULES), 200).json()["rules"] == []


def test_foreign_records_and_authentication(app: FastAPI, client: TestClient) -> None:
    """Foreign UUIDs behave like absent IDs across all item/rule operations."""
    item = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    rule = _check(client.post(_RULES, json=_RULE), 201).json()
    foreign = matrix_http_client(create_client_api_app(app), matrix_identity(OTHER))
    assert _check(foreign.get(_ITEMS), 200).json()["items"] == []
    assert _check(foreign.get(_RULES), 200).json()["rules"] == []
    item_url, rule_url = f"{_ITEMS}/{item['item_id']}", f"{_RULES}/{rule['rule_id']}"
    for method, url, kwargs in (
        ("GET", item_url, {}),
        ("PATCH", item_url, {"json": {"title": "Steal"}}),
        ("DELETE", item_url, {}),
        ("POST", f"{item_url}/share", {"json": {"target_room_id": TARGET}}),
        ("POST", f"{item_url}/dismiss", {}),
        ("PATCH", rule_url, {"json": {"enabled": False}}),
        ("DELETE", rule_url, {}),
    ):
        _check(foreign.request(method, url, **kwargs), 404)
    _check(client.get(f"{_ITEMS}/missing"), 404)
    _check(TestClient(app).get(_ITEMS), 401)
    _check(matrix_http_client(create_client_api_app(app), {"user_id": OWNER}).get(_ITEMS), 401)
    _check(matrix_http_client(create_client_api_app(app), matrix_identity(BOT)).get(_ITEMS), 403)


def test_share_checks_draft_revision_but_not_receipt_revision(client: TestClient, matrix: Matrix) -> None:
    """An edit needs fresh review, while a retry of a completed share returns the same receipt."""
    draft = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    url = f"{_ITEMS}/{draft['item_id']}"
    share = {"target_room_id": TARGET, "expected_revision": draft["revision"]}
    assert share["expected_revision"] >= 1
    edited = _check(client.patch(url, json={"content_markdown": "Revised notes"}), 200).json()
    stale = _check(client.post(f"{url}/share", json=share), 409).json()
    assert stale["detail"] == {
        "code": "conflict",
        "message": "This draft changed after it was opened; reload and review it before sharing.",
    }
    assert not matrix.attempts
    fresh = share | {"expected_revision": edited["revision"]}
    receipt = _check(client.post(f"{url}/share", json=fresh), 200).json()
    assert receipt["shared_event_id"]
    assert _check(client.post(f"{url}/share", json=share), 200).json() == receipt
    assert len(matrix.attempts) == 1


def test_item_reads_hide_retention_expired_drafts_and_dismissals(client: TestClient, clock: Clock) -> None:
    """Both read routes enforce retention even when nobody writes to the queue."""
    draft = _check(client.post(_ITEMS, json=_DRAFT | {"expires_in_days": 1}), 201).json()
    discard = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    _check(client.post(f"{_ITEMS}/{discard['item_id']}/dismiss"), 200)
    clock.now = draft["expires_at"] + DAY
    _check(client.get(f"{_ITEMS}/{draft['item_id']}"), 404)
    assert [item["item_id"] for item in _check(client.get(_ITEMS), 200).json()["items"]] == [discard["item_id"]]
    clock.now = discard["updated_at"] + 30 * DAY
    _check(client.get(f"{_ITEMS}/{discard['item_id']}"), 404)
    assert _check(client.get(_ITEMS), 200).json() == {"items": [], "next_cursor": None}


def test_strict_body_validation(client: TestClient) -> None:
    """Consent, encryption and rule controls cannot be smuggled as strings or extra fields."""
    item = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    for name in ("confirm_encryption_downgrade", "confirm_possible_duplicate"):
        _check(client.post(f"{_ITEMS}/{item['item_id']}/share", json={"target_room_id": TARGET, name: "true"}), 422)
    for revision in (True, "1", 0):
        target = {"target_room_id": TARGET, "expected_revision": revision}
        _check(client.post(f"{_ITEMS}/{item['item_id']}/share", json=target), 422)
    for key, value in (
        ("enabled", 1),
        ("allow_encryption_downgrade", "true"),
        ("confirm_auto_share", "true"),
        ("consent_granted_at", 1),
        ("source_match", {"regex": ".*"}),
    ):
        _check(client.post(_RULES, json=_RULE | {key: value}), 422)
    _check(client.post(_ITEMS, json=_DRAFT | {"source_room_id": SOURCE, "source_encrypted": False}), 422)
    _check(client.post(_ITEMS, json=_DRAFT | {"content_markdown": "é" * 17000}), 422)
    _check(client.get(_ITEMS, params={"limit": 101}), 422)
    _check(client.get(_RULES, params={"cursor": "invalid"}), 422)


@pytest.mark.parametrize("membership_available", [True, False])
def test_source_encryption_requires_live_membership(
    client: TestClient,
    matrix: Matrix,
    membership_available: bool,
) -> None:
    """A joined bot must not disclose plaintext posture to a requester who cannot prove membership."""
    matrix.roster = {OTHER: None, BOT: None} if membership_available else None
    item = _check(client.post(_ITEMS, json=_DRAFT | {"source_room_id": SOURCE}), 201).json()
    assert item["source_encrypted"] is True
    matrix.client.room_get_state_event.assert_not_awaited()


def test_downgrade_pending_then_pinned_retry_and_dismiss(
    app: FastAPI,
    client: TestClient,
    matrix: Matrix,
    clock: Clock,
) -> None:
    """Structured 409s, retryable 503s, and the lease-expired dismiss escape hatch."""
    item = _check(client.post(_ITEMS, json=_DRAFT | {"source_encrypted": True}), 201).json()
    url = f"{_ITEMS}/{item['item_id']}"
    target = {"target_room_id": TARGET}
    error = _check(client.post(f"{url}/share", json=target), 409).json()
    assert error["detail"]["code"] == "encryption_downgrade_required"
    assert _check(client.get(url), 200).json()["status"] == "pending"
    matrix.lost_response = True
    target["confirm_encryption_downgrade"] = True
    _check(client.post(f"{url}/share", json=target), 503)
    _check(client.post(f"{url}/share", json=target), 409)
    _check(client.patch(url, json={"title": "No"}), 409)
    _check(client.post(f"{url}/dismiss"), 409)
    clock.now += LEASE_SECONDS
    ensure_app_state(app).room_bots = {}
    _check(client.post(f"{url}/share", json=target), 503)
    assert _check(client.get(url), 200).json()["status"] == "sending"
    assert _check(client.post(f"{url}/dismiss"), 200).json()["status"] == "dismissed"


def test_auto_rule_requires_live_target_and_confirmation(client: TestClient, matrix: Matrix) -> None:
    """API-only consent is tied to live target authorization, including on rule mutations."""
    _check(client.post(_RULES, json=_AUTO_RULE), 403)
    matrix.roster = {OTHER: None}
    _check(client.post(_RULES, json=_CONFIRMED_AUTO_RULE), 403)
    matrix.roster = {ALIAS: None}
    rule = _check(client.post(_RULES, json=_CONFIRMED_AUTO_RULE), 201).json()
    assert rule["consent_granted_at"] is not None
    url = f"{_RULES}/{rule['rule_id']}"
    edited = _check(client.patch(url, json={"target_room_id": OTHER_TARGET}), 200).json()
    assert edited["consent_granted_at"] is None
    assert edited["allow_encryption_downgrade"] is False
    matrix.powers = {"events": {"m.room.message": 50}}
    _check(client.patch(url, json={"confirm_auto_share": True}), 403)


def test_delete_expired_delivery_without_first_retrying_share(client: TestClient, matrix: Matrix, clock: Clock) -> None:
    """Reads and DELETE agree when the retry window expires, without a share attempt materializing failure."""
    item = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    url = f"{_ITEMS}/{item['item_id']}"
    matrix.lost_response = True
    _check(client.post(f"{url}/share", json={"target_room_id": TARGET}), 503)
    clock.now += LEASE_SECONDS
    _check(client.delete(url), 409)
    clock.now += DEDUP_SECONDS - LEASE_SECONDS
    assert _check(client.get(url), 200).json()["status"] == "failed"
    assert _check(client.get(_ITEMS), 200).json()["items"][0]["status"] == "failed"
    _check(client.delete(url), 204)
    _check(client.get(url), 404)
    assert len(matrix.attempts) == 1


@pytest.mark.parametrize("operation", ["share", "create_rule", "update_rule"])
def test_rechecks_alias_scope_after_waiting_for_poster(
    app: FastAPI,
    client: TestClient,
    matrix: Matrix,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """A reload on the same surviving poster invalidates stale owner and alias-set authority."""
    state = ensure_app_state(app).api_state
    assert state is not None
    original_auth = AuthorizationConfig(aliases={OWNER: [ALIAS, OTHER]})
    original_config = matrix.config.model_copy(update={"authorization": original_auth})
    state.snapshot = replace(state.snapshot, runtime_config=original_config)
    item = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    rule = _check(client.post(_RULES, json=_RULE), 201).json() if operation == "update_rule" else None
    prepare = AsyncMock(side_effect=AssertionError("Stale requester scope must not prepare a share"))
    monkeypatch.setattr(delivery, "prepare_message_content", prepare)

    def reload() -> None:
        # The send loses its canonical owner. For consent, the owner is unchanged but loses another alias.
        aliases = {} if operation == "share" else {OWNER: [ALIAS]}
        updated = original_config.model_copy(update={"authorization": AuthorizationConfig(aliases=aliases)})
        with state.config_lock:
            state.snapshot = replace(state.snapshot, generation=2, runtime_config=updated)

    matrix.at_admission = reload
    if operation == "share":
        attempted = client.post(f"{_ITEMS}/{item['item_id']}/share", json={"target_room_id": TARGET})
    elif rule is not None:
        attempted = client.patch(f"{_RULES}/{rule['rule_id']}", json=_CONFIRMED_AUTO_RULE)
    else:
        attempted = client.post(_RULES, json=_CONFIRMED_AUTO_RULE)
    assert "aliases changed" in _check(attempted, 403).json()["detail"]["message"]
    prepare.assert_not_awaited()
    assert not matrix.attempts
    assert matrix.sharing().store.get_item(item["item_id"]).intent is None
    rules = _check(client.get(_RULES), 200).json()["rules"]
    assert rules == ([rule] if rule is not None else [])


def test_no_runtime_returns_503(app: FastAPI, client: TestClient) -> None:
    """A valid client session does not itself bind the runtime."""
    ensure_app_state(app).api_state = None
    _check(client.get(_ITEMS), 503)


@pytest.mark.parametrize(
    ("status", "closed", "expected"),
    [
        ("pending", False, 503),
        ("failed", False, 503),
        ("unavailable", False, 503),
        ("applied", True, 503),
        ("applied", False, 201),
        ("restart_required", False, 201),
    ],
)
def test_sharing_requires_completed_reload_and_open_gate(
    app: FastAPI,
    client: TestClient,
    matrix: Matrix,
    status: Literal["pending", "failed", "unavailable", "applied", "restart_required"],
    closed: bool,
    expected: int,
) -> None:
    """Matching fingerprints alone are insufficient unless application and response admission allow work."""
    state = ensure_app_state(app).api_state
    assert state is not None
    state.snapshot = replace(state.snapshot, source_fingerprint=_FINGERPRINT)
    gate = ResponseAdmissionGate()
    if closed:
        gate.close()
    bind_test_embedded_runtime(
        app,
        config_reload_status=lambda: ConfigReloadStatus(status=status, fingerprint=_FINGERPRINT),
        response_admission_gate=gate,
    )

    draft = _check(client.post(_ITEMS, json=_DRAFT), expected).json()
    if expected == 503:
        assert draft["detail"] == _RELOAD_UNAVAILABLE
        assert matrix.sharing().store.list_items(None, 1) == ([], None)
    else:
        assert draft["owner_user_id"] == OWNER
        shared = client.post(f"{_ITEMS}/{draft['item_id']}/share", json={"target_room_id": TARGET})
        assert _check(shared, 200).json()["status"] == "shared"


@pytest.mark.parametrize("boundary", ["before_claim", "put_admission"])
def test_published_alias_removal_blocks_sharing_until_applied(
    app: FastAPI,
    client: TestClient,
    matrix: Matrix,
    boundary: str,
) -> None:
    """Publishing new aliases before the runtime applies them blocks staging, claims and PUTs."""
    state = ensure_app_state(app).api_state
    assert state is not None
    state.snapshot = replace(state.snapshot, source_fingerprint=_FINGERPRINT)
    bind_test_embedded_runtime(
        app,
        config_reload_status=lambda: ConfigReloadStatus(status="applied", fingerprint=_FINGERPRINT),
        response_admission_gate=ResponseAdmissionGate(),
    )
    item_id = _check(client.post(_ITEMS, json=_DRAFT), 201).json()["item_id"]
    store = matrix.sharing().store
    original = store.get_item(item_id)

    def publish_alias_removal() -> None:
        updated = matrix.config.model_copy(update={"authorization": AuthorizationConfig()})
        with state.config_lock:
            state.snapshot = replace(state.snapshot, generation=2, runtime_config=updated, source_fingerprint="b" * 64)

    lookup = matrix.client.room_get_state_event.side_effect

    async def publish_during_final_lookup(
        room_id: str,
        event_type: str,
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        result = await lookup(room_id, event_type)
        if store.get_item(item_id).status == ShareStatus.SENDING:
            publish_alias_removal()
        return result

    if boundary == "before_claim":
        matrix.at_admission = publish_alias_removal
    else:
        matrix.client.room_get_state_event.side_effect = publish_during_final_lookup

    refused = client.post(f"{_ITEMS}/{item_id}/share", json={"target_room_id": TARGET})
    assert _check(refused, 503).json()["detail"] == _RELOAD_UNAVAILABLE
    assert not matrix.attempts
    current = store.get_item(item_id)
    if boundary == "before_claim":
        assert current == original
        matrix.client.room_send.assert_not_awaited()
    else:
        assert current.status == ShareStatus.PENDING
        assert current.intent is None
        matrix.client.room_send.assert_awaited_once()

    refused = client.post(_ITEMS, json=_DRAFT)
    assert _check(refused, 503).json()["detail"] == _RELOAD_UNAVAILABLE
    assert _check(client.get(_ITEMS), 503).json()["detail"] == _RELOAD_UNAVAILABLE
    assert store.list_items(None, 10) == ([current], None)
    assert matrix.sharing(ALIAS).owner == OWNER  # The runtime still uses the old owner scope.


def test_revoked_session_during_source_lookup_cannot_stage(app: FastAPI, matrix: Matrix) -> None:
    """Stage must recheck the bearer after waiting on live source encryption."""
    sessions = client_session_store(app)
    session = sessions.create(OWNER)
    direct = TestClient(app, headers={"Authorization": f"Bearer {session.token}"})
    lookup = matrix.client.room_get_state_event.side_effect

    async def revoke_during_lookup(
        room_id: str,
        event_type: str,
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        outcome = await lookup(room_id, event_type)
        assert room_id == SOURCE
        sessions.revoke(session.token)
        return outcome

    matrix.client.room_get_state_event.side_effect = revoke_during_lookup
    refused = _check(direct.post(_ITEMS, json=_DRAFT | {"source_room_id": SOURCE}), 401)
    assert refused.headers["WWW-Authenticate"] == "Bearer"
    assert matrix.sharing().store.list_items(None, 1) == ([], None)


@pytest.mark.parametrize("operation", ["share", "create_rule"])
def test_rechecks_live_session_after_target_authorization(app: FastAPI, matrix: Matrix, operation: str) -> None:
    """Revocation during initial Matrix checks cannot send a notice or save consent."""
    sessions = client_session_store(app)
    session = sessions.create(OWNER)
    direct = TestClient(app, headers={"Authorization": f"Bearer {session.token}"})
    item = _check(direct.post(_ITEMS, json=_DRAFT), 201).json()
    url = f"{_ITEMS}/{item['item_id']}"

    async def revoke(_room_id: str) -> dict[str, str | None]:
        sessions.revoke(session.token)
        return {OWNER: None}

    ensure_app_state(app).room_members = revoke
    if operation == "share":
        response = direct.post(f"{url}/share", json={"target_room_id": TARGET})
    else:
        response = direct.post(_RULES, json=_CONFIRMED_AUTO_RULE)
    _check(response, 401)
    assert not matrix.attempts
    store = matrix.sharing().store
    assert store.get_item(item["item_id"]).intent is None
    rules, _ = store.list_rules(None, 1)
    assert not rules


@pytest.mark.parametrize("revoke_in", [TARGET, SOURCE])
def test_revoked_session_cannot_renew_expired_lease(app: FastAPI, matrix: Matrix, clock: Clock, revoke_in: str) -> None:
    """Revocation either during target authorization or during source checks prevents lease renewal."""
    sessions = client_session_store(app)
    session = sessions.create(OWNER)
    direct = TestClient(app, headers={"Authorization": f"Bearer {session.token}"})
    item_id = _check(direct.post(_ITEMS, json=_DRAFT | {"source_room_id": SOURCE}), 201).json()["item_id"]
    url = f"{_ITEMS}/{item_id}/share"
    target = {"target_room_id": TARGET}
    matrix.lost_response = True
    _check(direct.post(url, json=target), 503)
    store = matrix.sharing().store
    before = store.get_item(item_id)
    assert before.status == ShareStatus.SENDING
    assert before.intent is not None
    clock.now += LEASE_SECONDS

    async def revoke(room_id: str) -> dict[str, str | None]:
        assert not (revoke_in == TARGET and room_id == SOURCE), "Must recheck the session before source lookup"
        if room_id == revoke_in:
            sessions.revoke(session.token)
        return {OWNER: None, BOT: None}

    ensure_app_state(app).room_members = revoke
    _check(direct.post(url, json=target), 401)
    assert store.get_item(item_id) == before  # In particular, claimed_at and the revision did not change.
    assert len(matrix.attempts) == 1


def test_revoked_session_cannot_admit_put_after_final_encryption_lookup(app: FastAPI, matrix: Matrix) -> None:
    """The HTTPS session must remain live at transport admission, even after pinning."""
    sessions = client_session_store(app)
    session = sessions.create(OWNER)
    direct = TestClient(app, base_url="https://testserver", headers={"Authorization": f"Bearer {session.token}"})
    item_id = _check(direct.post(_ITEMS, json=_DRAFT), 201).json()["item_id"]
    store = matrix.sharing().store
    lookup = matrix.client.room_get_state_event.side_effect

    async def revoke_during_final_lookup(
        room_id: str,
        event_type: str,
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        outcome = await lookup(room_id, event_type)
        if store.get_item(item_id).status == ShareStatus.SENDING:
            sessions.revoke(session.token)
        return outcome

    matrix.client.room_get_state_event.side_effect = revoke_during_final_lookup
    refused = _check(direct.post(f"{_ITEMS}/{item_id}/share", json={"target_room_id": TARGET}), 401)
    assert refused.headers["WWW-Authenticate"] == "Bearer"
    matrix.client.room_send.assert_awaited_once()
    assert not matrix.attempts
    restored = store.get_item(item_id)
    assert restored.status == ShareStatus.PENDING
    assert restored.intent is None


def test_refused_transport_retry_retains_transaction(client: TestClient, matrix: Matrix, clock: Clock) -> None:
    """A 403 from a retried PUT cannot rule out delivery by the first PUT."""
    draft = _check(client.post(_ITEMS, json=_DRAFT), 201).json()
    item_id = draft["item_id"]
    url = f"{_ITEMS}/{item_id}"
    target = {"target_room_id": TARGET, "expected_revision": draft["revision"]}
    send = matrix.client.room_send.side_effect
    matrix.lost_response = True

    async def retry_after_timeout(**kwargs: Any) -> nio.RoomSendResponse | nio.RoomSendError:  # noqa: ANN401
        try:
            return await send(**kwargs)
        except TimeoutError:
            matrix.refused_status = 403
            try:
                return await send(**kwargs)
            finally:
                matrix.refused_status = None

    matrix.client.room_send.side_effect = retry_after_timeout
    refusal = _check(client.post(f"{url}/share", json=target), 503).json()["detail"]
    assert "unconfirmed" in refusal["message"]
    assert _check(client.get(url), 200).json()["status"] == "sending"
    pinned = matrix.sharing().store.get_item(item_id).intent
    assert pinned is not None
    assert [attempt["tx_id"] for attempt in matrix.attempts] == [pinned.delivery_txn_id] * 2

    clock.now += LEASE_SECONDS
    shared = _check(client.post(f"{url}/share", json=target), 200).json()
    assert shared["shared_event_id"] == matrix.events[(BOT, matrix.client.device_id, pinned.delivery_txn_id)]
    assert [attempt["tx_id"] for attempt in matrix.attempts] == [pinned.delivery_txn_id] * 3
    assert len(matrix.events) == 1
