"""Validate and serialize the HTTP-over-Matrix v1 wire envelopes."""
# These exceptions take closed protocol codes, not interpolated messages.
# ruff: noqa: EM101

from __future__ import annotations

import base64
import json
import re
import time
from functools import cache
from typing import TYPE_CHECKING, Annotated, Literal, Self
from urllib.parse import unquote

from pydantic import ConfigDict, Field, TypeAdapter, field_validator, model_validator
from pydantic.dataclasses import dataclass

from mindroom.matrix.encrypted_file import ENCRYPTED_FILE_KEY_ALGORITHM, ENCRYPTED_FILE_KEY_TYPE, ENCRYPTED_FILE_VERSION

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.constants import RuntimePaths

__all__ = [
    "DEFAULT_TIMEOUT_MS",
    "ERROR_CODES",
    "EXPIRY_GRACE_MS",
    "HELLO_TIMEOUT_MS",
    "HTTP_CANCEL_TYPE",
    "HTTP_HELLO_REQUEST_TYPE",
    "HTTP_HELLO_RESPONSE_TYPE",
    "HTTP_INGRESS_TYPES",
    "HTTP_PROTOCOL_VERSION",
    "HTTP_REQUEST_TYPE",
    "HTTP_RESPONSE_TYPE",
    "MAX_ENVELOPE_JSON_BYTES",
    "MAX_EXPIRES_AHEAD_MS",
    "MAX_HEADERS_TOTAL_BYTES",
    "MAX_HEADER_COUNT",
    "MAX_HEADER_VALUE_BYTES",
    "MAX_INLINE_BODY_BYTES",
    "MAX_MXC_BODY_BYTES",
    "MAX_PATH_BYTES",
    "MAX_QUERY_BYTES",
    "MAX_TIMEOUT_MS",
    "MEDIA_MIMETYPE",
    "MIN_TIMEOUT_MS",
    "MXC_IO_MAX_TIMEOUT_MS",
    "NULL_BODY_STATUSES",
    "REQUEST_HEADER_ALLOWLIST",
    "RESPONSE_HEADER_ALLOWLIST",
    "EncryptedHttpBody",
    "HttpCapabilities",
    "HttpHelloRequest",
    "HttpHelloResponse",
    "HttpMatrixError",
    "HttpMatrixRequest",
    "HttpMatrixResponse",
    "HttpProtocolError",
    "encoded_json_size",
    "filter_request_headers",
    "filter_response_headers",
    "matrix_http_enabled",
    "now_ms",
    "request_id_from_content",
    "validate_http_path",
]

HTTP_PROTOCOL_VERSION = 1
_MATRIX_HTTP_ENABLED_ENV = "MINDROOM_MATRIX_HTTP_ENABLED"
HTTP_HELLO_REQUEST_TYPE = "io.mindroom.http.hello.request"
HTTP_HELLO_RESPONSE_TYPE = "io.mindroom.http.hello.response"
HTTP_REQUEST_TYPE = "io.mindroom.http.request"
HTTP_RESPONSE_TYPE = "io.mindroom.http.response"
HTTP_CANCEL_TYPE = "io.mindroom.http.cancel"
HTTP_INGRESS_TYPES = frozenset({HTTP_HELLO_REQUEST_TYPE, HTTP_REQUEST_TYPE, HTTP_CANCEL_TYPE})
MAX_INLINE_BODY_BYTES = 24_576
MAX_ENVELOPE_JSON_BYTES = 40_960
MAX_MXC_BODY_BYTES = 8 * 1024 * 1024
MAX_PATH_BYTES, MAX_QUERY_BYTES = 2048, 4096
MAX_HEADER_COUNT, MAX_HEADER_VALUE_BYTES, MAX_HEADERS_TOTAL_BYTES = 32, 4096, 8192
DEFAULT_TIMEOUT_MS, MIN_TIMEOUT_MS, MAX_TIMEOUT_MS = 30_000, 1000, 75_000
HELLO_TIMEOUT_MS, EXPIRY_GRACE_MS, MAX_EXPIRES_AHEAD_MS, MXC_IO_MAX_TIMEOUT_MS = 6000, 5000, 85_000, 30_000
NULL_BODY_STATUSES = frozenset({204, 205, 304})
MEDIA_MIMETYPE = "application/octet-stream"
REQUEST_HEADER_ALLOWLIST = frozenset(
    {
        "accept",
        "accept-language",
        "content-type",
        "if-match",
        "if-none-match",
        "if-modified-since",
        "if-unmodified-since",
        "range",
        "x-request-id",
    },
)
RESPONSE_HEADER_ALLOWLIST = frozenset(
    {
        "content-type",
        "content-disposition",
        "cache-control",
        "etag",
        "last-modified",
        "retry-after",
        "x-mindroom-config-generation",
        "x-request-id",
        "location",
    },
)
# The boolean on the wire describes the failure, not permission to retransmit a mutation.
_ERROR_DETAILS = {
    "unsupported_version": (False, "Unsupported Matrix HTTP version."),
    "invalid_request": (False, "Invalid Matrix HTTP envelope."),
    "epoch_mismatch": (True, "Server restarted; refresh hello before retrying."),
    "request_expired": (False, "Request expired before dispatch."),
    "unavailable": (True, "Matrix HTTP is shutting down."),
    "rate_limited": (True, "Matrix HTTP request rate exceeded."),
    "overloaded": (True, "Matrix HTTP capacity exceeded."),
    "timeout": (False, "Matrix HTTP request timed out."),
    "body_too_large": (False, "Matrix HTTP body exceeds its byte limit."),
    "mxc_download_failed": (True, "Matrix HTTP sidecar download failed."),
    "mxc_decrypt_failed": (False, "Matrix HTTP sidecar failed verification."),
    "mxc_upload_failed": (True, "Matrix HTTP sidecar upload failed."),
    "internal_error": (True, "Matrix HTTP dispatch failed."),
}
ERROR_CODES = frozenset(_ERROR_DETAILS)
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_BAD_ESCAPE = re.compile(r"%(?![0-9a-f]{2})|%(?:2f|5c|[01][0-9a-f]|7f)", re.IGNORECASE)
_MXC = re.compile(r"mxc://([^/\s?#@\\]+)/([^/\s?#\\]+)")
type _Epoch = Annotated[str, Field(min_length=1, max_length=64)]


class HttpProtocolError(Exception):
    """A safe-to-report transport failure, without untrusted content in its message."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(_ERROR_DETAILS[code][1])


def now_ms() -> int:
    """Read the wall clock used for wire freshness."""
    return int(time.time() * 1000)


def request_id_from_content(raw: object) -> str | None:
    """Extract only a safe correlation ID, even when the rest of the message is malformed."""
    request_id = raw.get("request_id") if isinstance(raw, dict) else None
    return request_id if isinstance(request_id, str) and _REQUEST_ID.fullmatch(request_id) else None


def encoded_json_size(content: Mapping[str, object], *, ensure_ascii: bool = False) -> int:
    """Measure the actual compact UTF-8 content, not the raw body or its character count."""
    return len(json.dumps(dict(content), ensure_ascii=ensure_ascii, separators=(",", ":"), allow_nan=False).encode())


def validate_http_path(path: str) -> tuple[str, bytes]:
    """Validate before decoding exactly once for ASGI routing."""
    raw = path.encode()
    if (
        not path.startswith("/api/")
        or len(raw) > MAX_PATH_BYTES
        or _CONTROL.search(path)
        or any(c in path for c in "?#\\")
        or _BAD_ESCAPE.search(path)
    ):
        raise HttpProtocolError("invalid_request")
    decoded = unquote(path)
    if {".", ".."}.intersection(decoded.split("/")):
        raise HttpProtocolError("invalid_request")
    return decoded, raw


def filter_request_headers(headers: dict[str, str]) -> dict[str, str]:
    """Bound header input before dropping headers outside the request allowlist."""
    widths = [(len(key.encode()), len(value.encode())) for key, value in headers.items()]
    if (
        len(headers) > MAX_HEADER_COUNT
        or sum(k + v for k, v in widths) > MAX_HEADERS_TOTAL_BYTES
        or any(v > MAX_HEADER_VALUE_BYTES for _, v in widths)
        or any(_CONTROL.search(key) or _CONTROL.search(value) for key, value in headers.items())
    ):
        raise HttpProtocolError("invalid_request")
    return {key: value for key, value in headers.items() if key in REQUEST_HEADER_ALLOWLIST}


def filter_response_headers(status: int, headers: Mapping[str, str]) -> dict[str, str]:
    """Filter sensitive, hop-by-hop, and unsafe redirect headers and force no-store."""
    clean = {
        key.lower(): value
        for key, value in headers.items()
        if key.lower() in RESPONSE_HEADER_ALLOWLIST and not _CONTROL.search(value)
    }
    location = clean.get("location", "")
    if not (300 <= status <= 399 and location.startswith("/") and not location.startswith(("//", "/\\"))):
        clean.pop("location", None)
    return {**clean, "cache-control": "no-store"}


def _decode_inline(value: str) -> bytes:
    body = base64.b64decode(value, validate=True)
    if base64.b64encode(body).decode("ascii") != value:
        raise HttpProtocolError("invalid_request")
    if len(body) > MAX_INLINE_BODY_BYTES:
        raise HttpProtocolError("body_too_large")
    return body


@cache
def _adapter[T](model: type[T]) -> TypeAdapter[T]:
    return TypeAdapter(model)


@dataclass(
    config=ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True),
    frozen=True,
    slots=True,
    kw_only=True,
)
class _WireModel:
    @model_validator(mode="before")
    @classmethod
    def _omit_optional_fields(cls, raw: object) -> object:
        if isinstance(raw, dict) and any(value is None for value in raw.values()):
            raise HttpProtocolError("invalid_request")
        return raw

    def to_content(self) -> dict[str, object]:
        """Serialize without absent fields."""
        return _adapter(type(self)).dump_python(self, mode="json", exclude_none=True)

    @classmethod
    def from_content(cls, raw: object) -> Self:
        """Parse one strict wire object without exposing the input in errors."""
        try:
            encoded = json.dumps(raw, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
            if len(encoded) > MAX_ENVELOPE_JSON_BYTES:
                raise HttpProtocolError("body_too_large")
            return _adapter(cls).validate_json(encoded)
        except (TypeError, ValueError, RecursionError):
            raise HttpProtocolError("invalid_request") from None


@dataclass(frozen=True, slots=True, kw_only=True)
class _Envelope(_WireModel):
    v: int = HTTP_PROTOCOL_VERSION
    request_id: str = Field(pattern=r"\A[A-Za-z0-9._-]{1,128}\z")

    @model_validator(mode="before")
    @classmethod
    def _require_version(cls, raw: object) -> object:
        if not isinstance(raw, dict):
            return raw  # Internal dataclass construction uses ArgsKwargs and can use the default.
        if "v" not in raw:
            raise HttpProtocolError("invalid_request")
        if type(raw["v"]) is not int or raw["v"] != HTTP_PROTOCOL_VERSION:
            raise HttpProtocolError("unsupported_version")
        return raw


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpHelloRequest(_Envelope):
    """Discover the room steward or an eligible fallback, or probe one addressed agent."""

    scope: Literal["room", "agent"]
    room_id: str = Field(pattern=r"\A!", max_length=1024)


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpCapabilities(_WireModel):
    """The HTTP and media limits of the authenticated peer."""

    http: bool
    mxc: bool
    max_inline_bytes: int = Field(ge=1, le=MAX_INLINE_BODY_BYTES)
    max_envelope_json_bytes: int = Field(ge=4096, le=MAX_ENVELOPE_JSON_BYTES)
    max_mxc_bytes: int = Field(ge=0, le=MAX_MXC_BODY_BYTES)
    max_timeout_ms: int = Field(ge=MIN_TIMEOUT_MS, le=MAX_TIMEOUT_MS)

    @model_validator(mode="after")
    def _validate_capabilities(self) -> Self:
        if not self.http or self.mxc != (self.max_mxc_bytes > 0):
            raise HttpProtocolError("invalid_request")
        return self


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpHelloResponse(_Envelope):
    """Advertise the epoch, server time and limits used to prepare subsequent requests."""

    epoch: _Epoch
    server_time_ms: int
    capabilities: HttpCapabilities


def _attachment_bytes(value: str, *, size: int, urlsafe: bool = False) -> bytes:
    # Canonical unpadded RFC 4648, including the key's URL-safe alphabet and zero trailing bits.
    decoded = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_" if urlsafe else None, validate=True)
    encoder = base64.urlsafe_b64encode if urlsafe else base64.b64encode
    if len(decoded) != size or encoder(decoded).decode("ascii").rstrip("=") != value:
        raise HttpProtocolError("invalid_request")
    return decoded


@dataclass(frozen=True, slots=True, kw_only=True)
class _AttachmentKey(_WireModel):
    kty: str
    alg: str
    ext: bool
    key_ops: list[str]
    k: str = Field(max_length=128, repr=False)

    @model_validator(mode="after")
    def _validate_key(self) -> Self:
        if (
            self.kty != ENCRYPTED_FILE_KEY_TYPE
            or self.alg != ENCRYPTED_FILE_KEY_ALGORITHM
            or not {"encrypt", "decrypt"}.issubset(self.key_ops)
            or not self.ext
        ):
            raise HttpProtocolError("invalid_request")
        _attachment_bytes(self.k, size=32, urlsafe=True)
        return self


@dataclass(frozen=True, slots=True, kw_only=True)
class _AttachmentHashes(_WireModel):
    sha256: str = Field(max_length=128)

    @field_validator("sha256")
    @classmethod
    def _validate_digest(cls, value: str) -> str:
        _attachment_bytes(value, size=32)
        return value


@dataclass(frozen=True, slots=True, kw_only=True)
class EncryptedHttpBody(_WireModel):
    """Strict Matrix v2 encrypted file carrying an opaque HTTP body."""

    v: str
    url: str = Field(max_length=1024)
    key: _AttachmentKey
    iv: str = Field(max_length=64)
    hashes: _AttachmentHashes
    mimetype: Literal["application/octet-stream"]
    size: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_attachment(self) -> Self:
        match = _MXC.fullmatch(self.url)
        if (
            self.v != ENCRYPTED_FILE_VERSION
            or not match
            or _CONTROL.search(self.url)
            or {".", ".."}.intersection(match.groups())
            or any(_attachment_bytes(self.iv, size=16)[8:])
        ):
            raise HttpProtocolError("invalid_request")
        if self.size > MAX_MXC_BODY_BYTES:
            raise HttpProtocolError("body_too_large")
        return self


@dataclass(frozen=True, slots=True, kw_only=True)
class _BodyEnvelope(_Envelope):
    body_b64: str | None = Field(default=None, repr=False)
    body_mxc: EncryptedHttpBody | None = None

    @model_validator(mode="after")
    def _only_one_body(self) -> Self:
        if self.body_b64 is not None and self.body_mxc is not None:
            raise HttpProtocolError("invalid_request")
        if self.body_b64 is not None:
            _decode_inline(self.body_b64)
        return self


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpMatrixRequest(_BodyEnvelope):
    """A sanitized HTTP request plus the epoch and wall-clock expiry of a mutation."""

    method: Literal["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"]
    path: str
    query: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    epoch: _Epoch | None = None
    expires_at_ms: int | None = None
    timeout_ms: int = DEFAULT_TIMEOUT_MS

    @model_validator(mode="after")
    def _validate_request(self) -> Self:
        validate_http_path(self.path)
        filter_request_headers(self.headers)
        if (
            self.query.startswith("?")
            or "#" in self.query
            or _CONTROL.search(self.query)
            or len(self.query.encode()) > MAX_QUERY_BYTES
        ):
            raise HttpProtocolError("invalid_request")
        if self.method in {"GET", "HEAD"}:
            if self.body_b64 is not None or self.body_mxc is not None:
                raise HttpProtocolError("invalid_request")
        elif self.epoch is None or self.expires_at_ms is None:
            raise HttpProtocolError("invalid_request")
        return self

    @property
    def timeout_seconds(self) -> float:
        """Clamp the optional timeout to the supported interval."""
        return min(MAX_TIMEOUT_MS, max(MIN_TIMEOUT_MS, self.timeout_ms)) / 1000

    def inline_body(self) -> bytes:
        """Decode an already validated inline body."""
        return base64.b64decode(self.body_b64) if self.body_b64 is not None else b""

    def check_freshness(self, epoch: str, wall_ms: int) -> None:
        """Reject stale requests before sidecar I/O and again before dispatch."""
        if self.epoch is not None and self.epoch != epoch:
            raise HttpProtocolError("epoch_mismatch")
        if self.expires_at_ms is not None:
            if self.expires_at_ms > wall_ms + MAX_EXPIRES_AHEAD_MS:
                raise HttpProtocolError("invalid_request")
            if wall_ms > self.expires_at_ms + EXPIRY_GRACE_MS:
                raise HttpProtocolError("request_expired")


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpMatrixError(_WireModel):
    """Closed transport error independent of HTTP route status."""

    code: str
    message: str
    retryable: bool
    retry_after_ms: int | None = Field(default=None, ge=1, le=300_000)

    @model_validator(mode="after")
    def _validate_error(self) -> Self:
        if self.code not in ERROR_CODES or self.retryable != _ERROR_DETAILS[self.code][0]:
            raise HttpProtocolError("invalid_request")
        return self

    @classmethod
    def for_code(cls, code: str, *, retry_after_ms: int | None = None) -> Self:
        """Build a safe error from the closed set, without including exception or request data."""
        retryable, message = _ERROR_DETAILS[code]
        return cls(code=code, message=message, retryable=retryable, retry_after_ms=retry_after_ms)


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpMatrixResponse(_BodyEnvelope):
    """A final HTTP response or a transport error, but never both."""

    epoch: _Epoch
    status: int | None = Field(default=None, ge=200, le=599)
    headers: dict[str, str] | None = None
    error: HttpMatrixError | None = None

    @model_validator(mode="after")
    def _validate_response(self) -> Self:
        has_body = self.body_b64 is not None or self.body_mxc is not None
        if self.status is None:
            if self.error is None or has_body or self.headers is not None:
                raise HttpProtocolError("invalid_request")
        elif self.error is not None or self.headers is None or (has_body and self.status in NULL_BODY_STATUSES):
            raise HttpProtocolError("invalid_request")
        return self


def matrix_http_enabled(runtime_paths: RuntimePaths) -> bool:
    """Return whether this runtime advertises and answers the client API over Matrix."""
    return runtime_paths.env_flag(_MATRIX_HTTP_ENABLED_ENV, default=True)
