"""Browser extension registration inspection never opts a device in."""

from __future__ import annotations

import json
from pathlib import Path

from mindroom.desktop.browser_extension_install import inspect_browser_extension, install_browser_extension


def test_inspection_detects_system_and_user_macos_apps_before_first_launch(tmp_path: Path) -> None:
    """Fresh application bundles are detected without seeding profile or host directories."""
    home = tmp_path / "home"
    applications = tmp_path / "Applications"
    (applications / "Google Chrome.app").mkdir(parents=True)
    (home / "Applications" / "Microsoft Edge.app").mkdir(parents=True)
    (home / "Applications" / "Brave Browser.app").mkdir()
    before = sorted(home.rglob("*"))

    status = inspect_browser_extension(home=home, platform="darwin", applications_dir=applications)

    assert status["installed_version"] is None
    assert status["id_matches"] is False
    assert status["extension_error"] is not None
    assert status["extension_error"]["code"] == "extension_missing"
    assert [(b["browser_name"], b["state"]) for b in status["browsers"]] == [
        ("Chrome", "missing"),
        ("Edge", "missing"),
        ("Brave (Chrome)", "missing"),
    ]
    assert status["browsers"][0]["manifest_path"] == status["browsers"][2]["manifest_path"]
    assert sorted(home.rglob("*")) == before


def test_install_reports_partial_failure_and_read_only_inspection_checks_registration(tmp_path: Path) -> None:
    """A failed registration does not prevent other browsers from installing or being inspected."""
    chrome = tmp_path / ".config" / "google-chrome" / "NativeMessagingHosts"
    chrome.parent.mkdir(parents=True)
    chrome.touch()  # Prevent only Chrome's manifest from being written.
    (tmp_path / ".config" / "chromium").mkdir()

    installed = install_browser_extension(home=tmp_path, platform="linux")
    manifest = installed.extension_dir / "manifest.json"
    assert installed.inspection["id_matches"] is True
    assert installed.inspection["installed_version"] == installed.inspection["bundled_version"]
    chrome_status, chromium_status = installed.inspection["browsers"]
    assert chrome_status["state"] == "write_failed"
    assert chrome_status["error"] is not None
    assert chrome_status["error"]["code"] == "manifest_write_failed"
    assert chromium_status["state"] == "ready"
    assert [m.browser_name for m in installed.manifests] == ["Chromium"]

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps(payload | {"version": "0.0.1"}), encoding="utf-8")
    inspected = inspect_browser_extension(home=tmp_path, platform="linux")
    assert inspected["update_available"] is True
    assert inspected["installed_version"] == "0.0.1"

    manifest.write_text(json.dumps(payload | {"key": "b3RoZXI="}), encoding="utf-8")
    registration = Path(chromium_status["manifest_path"])
    wrong_origins = json.loads(registration.read_text(encoding="utf-8")) | {"allowed_origins": []}
    registration.write_text(json.dumps(wrong_origins), encoding="utf-8")
    inspected = inspect_browser_extension(home=tmp_path, platform="linux")
    assert inspected["id_matches"] is False
    assert inspected["extension_error"] is not None
    assert inspected["extension_error"]["code"] == "extension_id_mismatch"
    assert inspected["browsers"][1]["error"] == {
        "code": "invalid_registration",
        "message": "Unexpected name, type or origins.",
    }
    assert json.loads(registration.read_text(encoding="utf-8")) == wrong_origins
    assert chrome.is_file()
