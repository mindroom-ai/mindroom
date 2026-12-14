"""HTTP-over-Matrix v1 protocol conformance with the frozen cross-repo fixtures."""
# ruff: noqa: D103

from __future__ import annotations

import base64
import json

import pytest

from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.http_protocol import (
    HTTP_REQUEST_TYPE,
    MAX_ENVELOPE_JSON_BYTES,
    MAX_INLINE_BODY_BYTES,
    HttpHelloRequest,
    HttpHelloResponse,
    HttpMatrixRequest,
    HttpMatrixResponse,
    HttpProtocolError,
    encoded_json_size,
    filter_request_headers,
    filter_response_headers,
    validate_http_path,
)
from mindroom.matrix.olm_to_device import send_encrypted_to_device
from tests.matrix.http_wire_fixtures import (
    GET_REQUEST,
    GET_RESPONSE,
    HELLO_AGENT,
    HELLO_RESPONSE,
    HELLO_ROOM,
    MXC_BODY,
    NO_CONTENT,
    POST_REQUEST,
    REDIRECT,
)
from tests.test_olm_to_device import RECIPIENT, olm_transport


@pytest.mark.parametrize("raw", [HELLO_ROOM, HELLO_AGENT], ids=["P2", "P3"])
def test_hello_wire(raw: dict[str, object]) -> None:
    assert HttpHelloRequest.from_content(raw).to_content() == raw
    assert HttpHelloResponse.from_content(HELLO_RESPONSE).to_content() == HELLO_RESPONSE


def test_p4_percent_encoded_path_and_inline_response() -> None:
    request = HttpMatrixRequest.from_content(GET_REQUEST)
    decoded, raw = validate_http_path(request.path)
    assert decoded == "/api/rooms/!room1:example.org/agents/@mindroom_code:example.org/profile"
    assert raw == GET_REQUEST["path"].encode()
    assert request.query == "include=tools"
    response = HttpMatrixResponse.from_content(GET_RESPONSE)
    assert response.body_b64 is not None
    assert base64.b64decode(response.body_b64) == b'{"name":"code"}'
    assert response.to_content() == GET_RESPONSE


def test_p5_write_freshness_and_composer_timeout() -> None:
    request = HttpMatrixRequest.from_content(POST_REQUEST)
    request.check_freshness(HELLO_RESPONSE["epoch"], HELLO_RESPONSE["server_time_ms"])
    assert request.timeout_seconds == 70
    assert json.loads(request.inline_body()) == {"mode": "fix", "target_text": "hello"}


@pytest.mark.parametrize("raw", [NO_CONTENT, REDIRECT])
def test_p7_null_body_and_relative_redirect(raw: dict[str, object]) -> None:
    response = HttpMatrixResponse.from_content(raw)
    assert response.to_content() == raw
    assert response.status is not None
    assert response.headers is not None
    assert filter_response_headers(response.status, response.headers) == response.headers


@pytest.mark.asyncio
async def test_p8_prekey_olm_wire_size_at_the_exact_inline_boundary() -> None:
    request = {**POST_REQUEST, "body_b64": base64.b64encode(bytes(MAX_INLINE_BODY_BYTES)).decode()}
    request["headers"] = {"accept": "a" * 4083}
    request["query"] = "q" * (MAX_ENVELOPE_JSON_BYTES - encoded_json_size(request))
    assert encoded_json_size(request) == MAX_ENVELOPE_JSON_BYTES
    assert len(HttpMatrixRequest.from_content(request).inline_body()) == MAX_INLINE_BODY_BYTES
    async with olm_transport() as (client, peer, sent, _):
        assert peer.olm is not None
        pin = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        await send_encrypted_to_device(client, pin, event_type=HTTP_REQUEST_TYPE, content=request)
        event = sent[-1]["body"]["messages"][RECIPIENT]["DESKTOP"]
        assert next(iter(event["ciphertext"].values()))["type"] == 0
        assert encoded_json_size(sent[-1]["body"]) < 60_000


def test_p8_raw_body_fits_but_request_envelope_needs_a_sidecar() -> None:
    request = {
        **POST_REQUEST,
        "body_b64": base64.b64encode(bytes(MAX_INLINE_BODY_BYTES)).decode(),
        "path": "/api/" + "p" * 2043,
        "query": "q" * 4096,
        "headers": {"accept": "a" * 4096, "content-type": "b" * 4078},
    }
    assert encoded_json_size(request) > MAX_ENVELOPE_JSON_BYTES
    with pytest.raises(HttpProtocolError) as rejected:
        HttpMatrixRequest.from_content(request)
    assert rejected.value.code == "body_too_large"
    request.pop("body_b64")
    assert HttpMatrixRequest.from_content({**request, "body_mxc": MXC_BODY}).body_mxc is not None


@pytest.mark.parametrize("version", [2, True, "1"])
def test_n1_reject_versions_without_integer_coercion(version: object) -> None:
    with pytest.raises(HttpProtocolError) as rejected:
        HttpMatrixRequest.from_content({**GET_REQUEST, "v": version})
    assert rejected.value.code == "unsupported_version"


@pytest.mark.parametrize("change", [{"extra": 1}, {"scope": "instance"}])
def test_n2_hello_is_closed(change: dict[str, object]) -> None:
    with pytest.raises(HttpProtocolError) as rejected:
        HttpHelloRequest.from_content({**HELLO_ROOM, **change})
    assert rejected.value.code == "invalid_request"


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "https://evil.example/api/plugins",
        "/api/rooms/../config/raw",
        "/api/rooms/%2e%2e/config/raw",
        "/api/rooms/a%2fb/triggers",
        "/api/rooms/a\\b/triggers",
        "/api/rooms/%ZZ/triggers",
        "/api/rooms/%2",
        "/api/rooms/a\r\nb",
        "/api/%7f",
        "/api/a%5Cb",
    ],
)
def test_n3_n4_invalid_paths(path: str) -> None:
    with pytest.raises(HttpProtocolError) as rejected:
        HttpMatrixRequest.from_content({**GET_REQUEST, "path": path})
    assert rejected.value.code == "invalid_request"


def test_n4_n5_control_values_and_untrusted_headers() -> None:
    with pytest.raises(HttpProtocolError):
        HttpMatrixRequest.from_content({**GET_REQUEST, "headers": {"accept": "foo\r\nbar"}})
    untrusted = dict.fromkeys(("authorization", "cookie", "host", "origin", "x-forwarded-for", "idempotency-key"), "x")
    assert filter_request_headers({**untrusted, "accept": "application/json"}) == {"accept": "application/json"}


@pytest.mark.parametrize(
    ("method", "change"),
    [
        ("POST", {"body_b64": "YWJ"}),
        ("POST", {"body_b64": "ab-c"}),
        ("POST", {"body_b64": "YWJj\n"}),
        ("GET", {"body_b64": "YQ=="}),
        ("HEAD", {"body_b64": "YQ=="}),
        ("POST", {"body_b64": "YQ==", "body_mxc": MXC_BODY}),
    ],
)
def test_n6_invalid_body(method: str, change: dict[str, object]) -> None:
    with pytest.raises(HttpProtocolError) as rejected:
        HttpMatrixRequest.from_content({**POST_REQUEST, "method": method, **change})
    assert rejected.value.code == "invalid_request"


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize("field", ["epoch", "expires_at_ms"])
def test_n7_every_mutation_requires_epoch_and_expiry(method: str, field: str) -> None:
    request = {**POST_REQUEST, "method": method}
    request.pop(field)
    with pytest.raises(HttpProtocolError) as rejected:
        HttpMatrixRequest.from_content(request)
    assert rejected.value.code == "invalid_request"


@pytest.mark.parametrize(
    "changes",
    [
        {"v": "v1"},
        {"url": "https://example.org/file"},
        {"url": "mxc://example.org/id?foo=1"},
        {"mimetype": "audio/wav"},
        {"size": 0},
        {"size": 8388609},
        {"size": True},
    ],
)
def test_n9_attachment_metadata_is_validated_before_io(changes: dict[str, object]) -> None:
    request = {**POST_REQUEST, "body_mxc": {**MXC_BODY, **changes}}
    request.pop("body_b64")
    with pytest.raises(HttpProtocolError):
        HttpMatrixRequest.from_content(request)


@pytest.mark.parametrize(
    "fields",
    [
        {"status": 200, "headers": {}, "error": {"code": "timeout", "message": "Timed out", "retryable": False}},
        {},
        {"status": 100, "headers": {}},
        {"status": 204, "headers": {}, "body_b64": "YQ=="},
    ],
)
def test_n10_invalid_response(fields: dict[str, object]) -> None:
    with pytest.raises(HttpProtocolError):
        HttpMatrixResponse.from_content({"v": 1, "request_id": "reply", "epoch": HELLO_RESPONSE["epoch"], **fields})


@pytest.mark.parametrize(
    ("status", "location"),
    [
        (302, "//evil.example/x"),
        (302, "/\\evil.example"),
        (302, "https://evil.example/"),
        (200, "/api/plugins"),
    ],
)
def test_n11_location_cannot_redirect_to_another_origin_or_escape_3xx(status: int, location: str) -> None:
    assert filter_response_headers(status, {"location": location, "set-cookie": "private=1"}) == {
        "cache-control": "no-store",
    }
