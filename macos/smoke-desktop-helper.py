"""Check a frozen helper's startup, status response, browser extension bundle, Native Messaging shim, and EOF shutdown."""

# ruff: noqa: INP001

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

EXPECTED_PROTOCOL_VERSION = 2
EXPECTED_EXTENSION_ID = "jihdpbhkelcipolllkdcioljjlipmjfo"
EXPECTED_CHROME_WEB_STORE_EXTENSION_ID = "fhemaejefdfpeohidegklmbpbnbbinij"


def _compute_extension_id(public_key_b64: str) -> str:
    spki_der = base64.b64decode(public_key_b64.strip(), validate=True)
    digest = hashlib.sha256(spki_der).digest()[:16]
    return "".join(chr(ord("a") + (byte >> 4)) + chr(ord("a") + (byte & 0x0F)) for byte in digest)


def _run_status(executable: Path, state: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one stdio status request against the packaged helper and return all parsed messages and the reply."""
    request_id = str(uuid4())
    request = {"v": EXPECTED_PROTOCOL_VERSION, "request_id": request_id, "action": "status", "parameters": {}}
    result = subprocess.run(
        [
            str(executable),
            "--config",
            str(state / "config.yaml"),
            "--storage-path",
            str(state / "storage"),
        ],
        input=json.dumps(request) + "\n",
        env={**os.environ, "HOME": str(state)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode:
        message = f"Helper exited with {result.returncode}:\n{result.stderr}"
        raise SystemExit(message)
    messages = [json.loads(line) for line in result.stdout.splitlines()]
    assert messages, result.stdout
    assert messages[0]["type"] == "hello", result.stdout
    assert messages[0]["protocol_version"] == EXPECTED_PROTOCOL_VERSION, messages[0]
    response = next(message for message in messages if message.get("request_id") == request_id)
    return messages, response


def _check_bundled_extension(helper_app: Path) -> None:
    """Verify the bundled MV3 extension exists in the app bundle and matches EXPECTED_EXTENSION_ID."""
    candidates = [
        helper_app / "Contents/Resources/browser-extension/manifest.json",
        helper_app / "Contents/Frameworks/browser-extension/manifest.json",
    ]
    manifest_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    assert manifest_path is not None, f"Missing bundled browser-extension/manifest.json in {helper_app}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = manifest.get("key")
    assert isinstance(key, str), manifest
    assert key, manifest
    assert _compute_extension_id(key) == EXPECTED_EXTENSION_ID, manifest


def _check_native_messaging_cli(executable: Path) -> None:
    """Verify Native Messaging origin enforcement and immediate EOF clean exit."""
    for extension_id in (EXPECTED_CHROME_WEB_STORE_EXTENSION_ID, EXPECTED_EXTENSION_ID):
        argv = [str(executable), f"chrome-extension://{extension_id}/"]
        ok = subprocess.run(argv, input=b"", capture_output=True, timeout=30, check=False)
        assert ok.returncode == 0, f"Expected clean EOF exit 0 for {extension_id}, got {ok.returncode}: {ok.stderr!r}"

    bad = subprocess.run(
        [str(executable), "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"],
        input=b"",
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert bad.returncode != 0, "Expected non-zero exit for unrecognized extension origin"


def main() -> None:
    """Run the packaged executable with unpaired, extension, and CDP-configured local states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper_app", type=Path)
    args = parser.parse_args()
    executable = args.helper_app / "Contents/MacOS/MindRoom Desktop Helper"

    _check_bundled_extension(args.helper_app)
    _check_native_messaging_cli(executable)

    with tempfile.TemporaryDirectory(prefix="mindroom-helper-smoke-") as directory:
        state = Path(directory)
        _, response = _run_status(executable, state)
        assert response["ok"] is True, response
        status = response["result"]["status"]
        assert status["accounts"] == {}, response
        assert status["device"]["helper"]["state"] == "running", response
        for permission in ("accessibility", "screen_recording"):
            assert status["device"]["permissions"][permission]["state"] in {"granted", "missing"}, response

    with tempfile.TemporaryDirectory(prefix="mindroom-helper-smoke-cdp-") as directory:
        cdp_state = Path(directory)
        account_key = hashlib.sha256(b'["https://example.org","@desktop:example.org"]').hexdigest()
        bridge_dir = cdp_state / "storage" / "accounts" / account_key / "desktop_bridge"
        bridge_dir.mkdir(parents=True, mode=0o700)
        native_config = bridge_dir / "native_config.json"
        native_config.write_text(
            json.dumps(
                {
                    "v": 2,
                    "revision": 1,
                    "enabled": False,
                    "controllers": [],
                    "allowed_app_ids": [],
                    "capture": {"max_screenshot_width": 1568, "jpeg_quality": 80},
                    "browser": {
                        "enabled": True,
                        "executable_path": None,
                        "timeout_seconds": 90,
                        "mode": "cdp",
                        "cdp_url": "http://127.0.0.1:9222",
                    },
                },
            ),
            encoding="utf-8",
        )
        native_config.chmod(0o600)
        _, cdp_response = _run_status(executable, cdp_state)
        assert cdp_response["ok"] is True, cdp_response
        cdp_status = cdp_response["result"]["status"]["accounts"][account_key]
        assert cdp_status["config"]["state"] == "ready", cdp_response
        assert cdp_status["browser"]["configured"] is True, cdp_response
        assert cdp_status["browser"]["mode"] == "cdp", cdp_response
        assert cdp_status["browser"]["stable_targeting"] is True, cdp_response
        assert cdp_status["browser"]["runtime"] == "available", cdp_response

    print("Verified helper startup, extension bundle, Native Messaging shim, status, and clean EOF shutdown.")


if __name__ == "__main__":
    main()
