"""CLI helpers for signed external triggers."""

from __future__ import annotations

import base64
import binascii
import errno
import json
import os
import secrets
import stat
import time
from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit, urlunsplit

import typer

from mindroom.cli.config import console, print_literal
from mindroom.constants import DEFAULT_MINDROOM_URL

if TYPE_CHECKING:
    import httpx
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

__all__ = ["keygen", "send", "trigger_app"]

_DEFAULT_KEY_ID = "default"
_DEFAULT_TIMEOUT = 10.0
_ED25519_PRIVATE_KEY_BYTES = 32
_DATA_JSON_OBJECT_ERROR = "--data-json must decode to a JSON object"
_PRIVATE_KEY_PATH_ERROR = "private key path must be a regular file"
_PRIVATE_KEY_ERROR = "raw 32-byte Ed25519 private key required"
_URL_ABSOLUTE_ERROR = "--url must be an absolute URL"
_URL_QUERY_FRAGMENT_ERROR = "--url must not include query or fragment"

trigger_app = typer.Typer(help="Send signed external triggers.")


@trigger_app.command("keygen")
def keygen(
    private_key_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--private-key-file",
        help="Path where the base64 raw Ed25519 private key should be written.",
    ),
) -> None:
    """Generate an Ed25519 trigger signing key."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: PLC0415
    from cryptography.hazmat.primitives.serialization import (  # noqa: PLC0415
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
    )

    from mindroom.external_triggers.store import public_key_fingerprint  # noqa: PLC0415

    private_key = Ed25519PrivateKey.generate()
    private_key_bytes = private_key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    public_key_bytes = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    private_key_b64 = base64.b64encode(private_key_bytes).decode("ascii")
    public_key_b64 = base64.b64encode(public_key_bytes).decode("ascii")

    if private_key_file is not None:
        _write_private_key_file(private_key_file, private_key_b64)
        console.out(f"private_key_file={private_key_file}")

    console.out(f"private_key={private_key_b64}")
    console.out(f"public_key={public_key_b64}")
    console.out(f"public_key_fingerprint={public_key_fingerprint(public_key_b64)}")


def _write_private_key_file(private_key_file: Path, private_key_b64: str) -> None:
    try:
        mode = private_key_file.lstat().st_mode
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(mode):
            raise typer.BadParameter(_PRIVATE_KEY_PATH_ERROR)
        private_key_file.chmod(0o600)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
    try:
        file_descriptor = os.open(private_key_file, flags, 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise typer.BadParameter(_PRIVATE_KEY_PATH_ERROR) from exc
        raise
    with os.fdopen(file_descriptor, "w", encoding="utf-8") as key_file:
        key_file.write(private_key_b64)


@trigger_app.command("send")
def send(
    trigger_id: str = typer.Argument(..., help="Configured external trigger id."),
    key_file: Path = typer.Option(  # noqa: B008
        ...,
        "--key-file",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Base64 raw Ed25519 private key file.",
    ),
    kind: str = typer.Option(..., "--kind", help="Trigger payload kind.", rich_help_panel="Payload"),
    message: str | None = typer.Option(None, "--message", help="Trigger payload message.", rich_help_panel="Payload"),
    event_id: str | None = typer.Option(
        None,
        "--event-id",
        help="Optional idempotency event id.",
        rich_help_panel="Payload",
    ),
    title: str | None = typer.Option(None, "--title", help="Optional trigger title.", rich_help_panel="Payload"),
    thread_key: str | None = typer.Option(
        None,
        "--thread-key",
        help="Optional key; deliveries sharing it land in one Matrix thread on new_thread triggers.",
        rich_help_panel="Payload",
    ),
    data_json: str | None = typer.Option(
        None,
        "--data-json",
        help="Optional JSON object for trigger data.",
        rich_help_panel="Payload",
    ),
    timeout: float = typer.Option(
        _DEFAULT_TIMEOUT,
        "--timeout",
        help="HTTP request timeout in seconds.",
        rich_help_panel="Connection",
    ),
    verify_tls: bool = typer.Option(
        True,
        "--verify-tls/--no-verify-tls",
        help="Verify TLS certificates.",
        rich_help_panel="Connection",
    ),
    url: str = typer.Option(
        DEFAULT_MINDROOM_URL,
        "--url",
        envvar="MINDROOM_URL",
        help="MindRoom base URL.",
        rich_help_panel="Connection",
    ),
    key_id: str = typer.Option(_DEFAULT_KEY_ID, "--key-id", help="Trigger signing key id."),
) -> None:
    """Send a signed external trigger request."""
    import httpx  # noqa: PLC0415

    from mindroom.external_triggers.auth import sign_trigger_request  # noqa: PLC0415
    from mindroom.external_triggers.models import HEARTBEAT_TRIGGER_KIND  # noqa: PLC0415

    message = (message or "").strip()
    if not message and kind.strip() != HEARTBEAT_TRIGGER_KIND:
        msg = "--message is required for kinds other than trigger.heartbeat."
        raise typer.BadParameter(msg, param_hint="--message")
    request_url, path = _trigger_request_url_and_path(url, trigger_id)
    body = _trigger_body_bytes(
        kind=kind,
        message=message,
        event_id=event_id or secrets.token_hex(16),
        title=title,
        thread_key=thread_key,
        data=_decode_data_json(data_json),
    )
    timestamp = str(int(time.time()))
    nonce = secrets.token_hex(16)
    headers = sign_trigger_request(
        method="POST",
        path=path,
        body=body,
        key_id=key_id,
        timestamp=timestamp,
        nonce=nonce,
        private_key=_load_private_key(key_file),
    )
    headers["content-type"] = "application/json"

    try:
        response = httpx.post(
            request_url,
            content=body,
            headers=headers,
            timeout=timeout,
            verify=verify_tls,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        print_literal("[red]Error:[/red] external trigger request failed: ", _status_error_detail(exc.response))
        raise typer.Exit(1) from exc
    except httpx.HTTPError as exc:
        print_literal("[red]Error:[/red] external trigger request failed: ", exc)
        raise typer.Exit(1) from exc
    console.print_json(data=response.json())


def _trigger_request_url_and_path(base_url: str, trigger_id: str) -> tuple[str, str]:
    """Return the request URL and exact path covered by the trigger signature."""
    parts = urlsplit(base_url)
    if not parts.scheme or not parts.netloc:
        raise typer.BadParameter(_URL_ABSOLUTE_ERROR)
    if parts.query or parts.fragment:
        raise typer.BadParameter(_URL_QUERY_FRAGMENT_ERROR)

    base_path = parts.path.rstrip("/")
    path = f"{base_path}/api/triggers/{trigger_id}" if base_path else f"/api/triggers/{trigger_id}"
    return urlunsplit((parts.scheme, parts.netloc, path, "", "")), path


def _status_error_detail(response: httpx.Response) -> str:
    detail: object
    try:
        data = response.json()
    except ValueError:
        detail = response.text
    else:
        detail = data.get("detail", data) if isinstance(data, dict) else data
    return f"HTTP {response.status_code}: {detail}"


def _trigger_body_bytes(
    *,
    kind: str,
    message: str,
    event_id: str,
    title: str | None,
    data: dict[str, object],
    thread_key: str | None = None,
) -> bytes:
    payload: dict[str, object | None] = {
        "kind": kind,
        "message": message,
        "event_id": event_id,
        "title": title,
        "thread_key": thread_key,
        "data": data,
    }
    return json.dumps(
        {key: value for key, value in payload.items() if value is not None},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _decode_data_json(data_json: str | None) -> dict[str, object]:
    if data_json is None:
        return {}
    try:
        data = json.loads(data_json)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(_DATA_JSON_OBJECT_ERROR) from exc
    if not isinstance(data, dict):
        raise typer.BadParameter(_DATA_JSON_OBJECT_ERROR)
    return cast("dict[str, object]", data)


def _load_private_key(key_file: Path) -> Ed25519PrivateKey:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: PLC0415

    try:
        key_bytes = base64.b64decode(key_file.read_text(encoding="utf-8").strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise typer.BadParameter(_PRIVATE_KEY_ERROR) from exc
    if len(key_bytes) != _ED25519_PRIVATE_KEY_BYTES:
        raise typer.BadParameter(_PRIVATE_KEY_ERROR)
    try:
        return Ed25519PrivateKey.from_private_bytes(key_bytes)
    except ValueError as exc:
        raise typer.BadParameter(_PRIVATE_KEY_ERROR) from exc
