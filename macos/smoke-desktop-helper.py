"""Check a frozen helper's startup, status response, Playwright runtime, and EOF shutdown."""

# ruff: noqa: INP001

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4


def _run_status(executable: Path, state: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one stdio status request against the packaged helper and return all parsed messages and the reply."""
    request_id = str(uuid4())
    request = {"v": 1, "request_id": request_id, "action": "status", "parameters": {}}
    result = subprocess.run(
        [
            str(executable),
            "--config",
            str(state / "config.yaml"),
            "--storage-path",
            str(state / "storage"),
        ],
        input=json.dumps(request) + "\n",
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
    assert messages[0]["protocol_version"] == 1, messages[0]
    response = next(message for message in messages if message.get("request_id") == request_id)
    return messages, response


def main() -> None:
    """Run the packaged executable with unpaired and CDP-configured local states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper_app", type=Path)
    args = parser.parse_args()
    executable = args.helper_app / "Contents/MacOS/MindRoom Desktop Helper"

    with tempfile.TemporaryDirectory(prefix="mindroom-helper-smoke-") as directory:
        state = Path(directory)
        _, response = _run_status(executable, state)
        assert response["ok"] is True, response
        assert response["result"]["status"]["config"]["state"] == "missing", response
        assert response["result"]["status"]["bridge"]["state"] == "stopped", response
        for permission in ("accessibility", "screen_recording"):
            assert response["result"]["status"]["permissions"][permission]["state"] in {"granted", "missing"}, response

    with tempfile.TemporaryDirectory(prefix="mindroom-helper-smoke-cdp-") as directory:
        cdp_state = Path(directory)
        bridge_dir = cdp_state / "storage" / "desktop_bridge"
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
                        "user_data_dir": None,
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
        cdp_status = cdp_response["result"]["status"]
        assert cdp_status["config"]["state"] == "ready", cdp_response
        assert cdp_status["browser"]["configured"] is True, cdp_response
        assert cdp_status["browser"]["mode"] == "cdp", cdp_response
        assert cdp_status["browser"]["stable_targeting"] is True, cdp_response
        assert cdp_status["browser"]["runtime"] == "available", cdp_response

    print("Verified helper startup, status, CDP Playwright runtime, and clean EOF shutdown.")


if __name__ == "__main__":
    main()
