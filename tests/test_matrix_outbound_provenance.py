"""Exercise outbound provenance before and after Matrix payload sizing."""

from types import MappingProxyType
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.constants import ACTING_REQUESTER_KEY, STREAM_STATUS_KEY, STREAM_STATUS_STREAMING, TURN_RESTRICTIONS_KEY
from mindroom.matrix.large_messages import prepare_large_message
from mindroom.matrix.provenance import TurnOutput, stamped
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT, TurnSource
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, UNRESTRICTED, GitHubPRScope, TurnRestrictions
from tests.conftest import make_matrix_client_mock

_POLICY = TurnRestrictions(
    frozenset({AUTOMATION_WRITE_CAPABILITY}),
    GitHubPRScope("pr-source", "@asker:example.org", "agent", "!room:example.org", "$thread", "a" * 64),
)


def test_only_a_turn_source_can_preserve_the_pr_exception() -> None:
    """A source can carry a bound PR exception that derived output must drop."""
    assert TurnOutput(_POLICY).restrictions == _POLICY.derived()
    assert TurnSource(_POLICY).restrictions is _POLICY
    assert stamped({}, TurnSource(_POLICY))[TURN_RESTRICTIONS_KEY] == _POLICY.to_dict()
    reaction = stamped({}, TurnSource(_POLICY), event_type="m.reaction")
    assert reaction[TURN_RESTRICTIONS_KEY] == _POLICY.derived().to_dict()
    assert SYSTEM_OUTPUT.restrictions == UNRESTRICTED


@pytest.mark.parametrize(
    "provenance",
    [TurnOutput(_POLICY, "@asker:example.org"), TurnOutput(UNRESTRICTED), SYSTEM_OUTPUT],
)
def test_stamp_replaces_spoofed_metadata_without_mutating_input(provenance: TurnOutput | TurnSource) -> None:
    """Both edit layers trust only explicit provenance, not raw input."""
    spoof = {TURN_RESTRICTIONS_KEY: {"denied": []}, ACTING_REQUESTER_KEY: "@spoof:example.org"}
    replacement = MappingProxyType({"body": "edit", **spoof})
    content = {**spoof, "m.new_content": replacement, "m.relates_to": {"rel_type": "m.replace", "event_id": "$root"}}

    result = stamped(content, provenance)

    assert content["m.new_content"] is replacement
    for key, value in spoof.items():
        assert content[key] == replacement[key] == value
    expected = {}
    if provenance.restrictions.is_restricted:
        expected = {TURN_RESTRICTIONS_KEY: _POLICY.derived().to_dict(), ACTING_REQUESTER_KEY: "@asker:example.org"}
    assert result == {
        **expected,
        "m.relates_to": content["m.relates_to"],
        "m.new_content": {"body": "edit", **expected},
    }


@pytest.mark.parametrize("event_type", ["m.reaction", "org.example.custom"])
def test_non_message_events_carry_denials_but_not_requester_identity(event_type: str) -> None:
    """Even unencrypted reactions carry derived denials, not requester identity or a PR exception."""
    relation = {"rel_type": "m.annotation", "event_id": "$root", "key": "👍"}
    spoof = {TURN_RESTRICTIONS_KEY: _POLICY.to_dict(), ACTING_REQUESTER_KEY: "@spoof:example.org"}
    replacement = {"body": "nested", **spoof}
    inbound = {"m.relates_to": relation, "m.new_content": replacement, **spoof}
    result = stamped(inbound, TurnOutput(_POLICY, "@asker:example.org"), event_type=event_type)
    expected = {TURN_RESTRICTIONS_KEY: {"denied": [AUTOMATION_WRITE_CAPABILITY]}}
    assert result == {"m.relates_to": relation, "m.new_content": {"body": "nested", **expected}, **expected}
    assert inbound["m.new_content"] is replacement
    assert replacement[TURN_RESTRICTIONS_KEY] == _POLICY.to_dict()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["message", "edit", "streaming-edit", "fallback-edit"])
async def test_large_message_previews_keep_provenance(mode: str) -> None:
    """Every sizing path retains authoritative provenance on the wire."""
    client = make_matrix_client_mock()
    client.upload = AsyncMock(return_value=(nio.UploadResponse("mxc://example.org/sidecar"), None))
    if mode == "fallback-edit":
        client.upload.side_effect = RuntimeError("upload failed")
    text = "long text " * 7000
    content = {"body": text, "msgtype": "m.text"}
    if mode == "streaming-edit":
        content[STREAM_STATUS_KEY] = STREAM_STATUS_STREAMING
    if mode != "message":
        content = {
            **content,
            "body": f"* {text}",
            "m.new_content": content,
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$root"},
        }
    provenance = TurnOutput(_POLICY, "@asker:example.org")
    result = await prepare_large_message(
        client,
        "!room:example.org",
        stamped(content, provenance),
        room_encrypted=False,
    )

    assert result["body"] != content["body"]
    for layer in [result] if mode == "message" else [result, result["m.new_content"]]:
        assert layer[TURN_RESTRICTIONS_KEY] == _POLICY.derived().to_dict()
        assert layer[ACTING_REQUESTER_KEY] == provenance.acting_requester
