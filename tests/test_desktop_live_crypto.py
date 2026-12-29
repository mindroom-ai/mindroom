"""Exercise the two live endpoints without a call, credentials, or desktop access."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import pytest

from mindroom.desktop.live_crypto import LiveHandshake

if TYPE_CHECKING:
    from mindroom.desktop.live_crypto import LiveCipher


def _pair(*, share: str = "one") -> tuple[LiveCipher, LiveCipher]:
    helper, agent = LiveHandshake(), LiveHandshake()
    return (
        helper.finish(agent.public_key, {"call": {"device": "A", "share": "one"}}, helper=True),
        agent.finish(helper.public_key, {"call": {"share": share, "device": "A"}}, helper=False),
    )


def test_bidirectional_ordered_commands() -> None:
    """Object order does not matter; each direction has its own private, ordered stream."""
    helper, agent = _pair()
    message: dict[str, object] = {"label": "private label ☂", "points": [{"x": 1, "y": 0.25}]}
    first, second = agent.seal(message), agent.seal(message)
    reply = helper.seal(message)
    assert len({first, second, reply}) == 3
    assert b"private label" not in base64.b64decode(first, validate=True)
    assert helper.open(first) == agent.open(reply) == helper.open(second) == message
    with pytest.raises(ValueError, match="live"):
        helper.open(second)


def test_reject_reflection_gap_and_wrong_transcript() -> None:
    """Neither a relay nor another share or fresh handshake can substitute a packet."""
    helper, agent = _pair()
    packet = agent.seal({"action": "cancel"})
    other, _ = _pair()
    mismatched, sender = _pair(share="two")
    for receiver, invalid in (
        (agent, packet),
        (other, packet),
        (mismatched, sender.seal({"action": "cancel"})),
        (helper, agent.seal({"action": "click"})),
    ):
        with pytest.raises(ValueError, match="live"):
            receiver.open(invalid)


def test_reject_tampering() -> None:
    """Authentication covers the entire packet; failure retires both directions."""
    helper, agent = _pair()
    original = agent.seal({"action": "cancel"})
    data = base64.b64decode(original)
    changed = base64.b64encode(data[:-1] + bytes([data[-1] ^ 1])).decode()
    with pytest.raises(ValueError, match="live"):
        helper.open(changed)
    with pytest.raises(ValueError, match="live"):
        helper.open(original)
    with pytest.raises(ValueError, match="live"):
        helper.seal({"ok": True})


def test_handshake_is_ephemeral_and_one_shot() -> None:
    """Reject malformed, low-order and reflected keys; never reset a stream's counters."""
    handshake, peer = LiveHandshake(), LiveHandshake()
    binding: dict[str, object] = {"share": "one"}
    assert len(base64.b64decode(handshake.public_key, validate=True)) == 32
    low_order = base64.b64encode(bytes(32)).decode()
    noncanonical = base64.b64encode(b"\xff" * 32).decode()
    for invalid in ("!", "YWJj", low_order, noncanonical, peer.public_key + "\n"):
        with pytest.raises(ValueError, match="live"):
            LiveHandshake().finish(invalid, binding, helper=True)
    with pytest.raises(ValueError, match="live"):
        peer.finish(peer.public_key, binding, helper=True)
    handshake.finish(peer.public_key, binding, helper=True)
    with pytest.raises(ValueError, match="live"):
        handshake.finish(peer.public_key, binding, helper=True)


def test_command_limit_and_close() -> None:
    """12,000 base64 characters fit 9,000 bytes including the 16-byte authentication tag."""
    helper, agent = _pair()
    body = "x" * (9000 - 16 - len('{"text":""}'))
    packet = agent.seal({"text": body})
    assert len(packet) == 12000
    assert helper.open(packet) == {"text": body}
    with pytest.raises(ValueError, match="live"):
        agent.seal({"text": body + "x"})
    with pytest.raises(ValueError, match="live"):
        helper.open("A" * 12004)
    helper, agent = _pair()
    helper.close()
    helper.close()
    with pytest.raises(ValueError, match="live"):
        helper.open(agent.seal({"action": "cancel"}))
    with pytest.raises(ValueError, match="live"):
        helper.seal({"ok": True})


@pytest.mark.parametrize("invalid", [float("nan"), {1: "coerced key"}, b"not JSON", "\ud800"])
def test_reject_invalid_json(invalid: object) -> None:
    """Do not coerce ambiguous transcript fields or serialize unsupported commands."""
    helper, _ = _pair()
    with pytest.raises(ValueError, match="live"):
        helper.seal({"bad": invalid})
    with pytest.raises(ValueError, match="live"):
        LiveHandshake().finish(LiveHandshake().public_key, {"bad": invalid}, helper=True)
