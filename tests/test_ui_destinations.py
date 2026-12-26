"""Contract for the packaged Chat navigation declarations and discovery links."""

from __future__ import annotations

import json
from importlib.resources import files

import pytest

from mindroom.custom_tools.ui_destinations import (
    load_ui_destination_catalog,
    parse_ui_destination_catalog,
    search_ui_destinations,
    validate_ui_destination,
)
from mindroom.matrix.ui_destination_links import is_mindroom_ui_href


def test_published_targets_and_aliases_round_trip() -> None:
    """Every exported built-in has a valid shareable link and resolves using its own schema."""
    for entry in load_ui_destination_catalog().destinations:
        assert is_mindroom_ui_href(entry.url)
        if entry.auto_openable:
            valid = validate_ui_destination(entry.target_destination, entry.fixed_params)
            assert valid.destination == entry.target_destination
            assert valid.params == entry.fixed_params
            for alias in entry.aliases:
                assert validate_ui_destination(alias).destination == entry.target_destination


@pytest.mark.parametrize("defect", ["version", "duplicate", "url", "required", "regex"])
def test_bad_publication_is_rejected(defect: str) -> None:
    """Reject a broken exporter snapshot instead of silently shipping incorrect links."""
    data = json.loads(files("mindroom.custom_tools").joinpath("ui_destinations_catalog_v1.json").read_text())
    entry = data["destinations"][0]
    if defect == "version":
        data["schema_version"] = 2
    elif defect == "duplicate":
        data["destinations"].append(entry)
    elif defect == "url":
        entry["url"] = "https://example.org/"
    elif defect == "required":
        del entry["scope"]
    else:
        pattern = data["patterns"][0]["segments"]
        pattern[next(iter(pattern))] = "["
    with pytest.raises(ValueError, match=r"schema_version|Duplicate|Invalid|scope"):
        parse_ui_destination_catalog(json.dumps(data))


@pytest.mark.parametrize(
    ("query", "kind", "expected"),
    [
        ("notificationSound", "setting", "settings/notifications?setting=notificationSound"),
        ("messageSpacing", "setting", "settings/appearance?setting=messageSpacing"),
        ("room panel members", "room_panel", "room/panel/members?room=%21room%3Aexample.org&thread=%24root"),
    ],
)
def test_discovery_returns_a_ready_to_use_link(query: str, kind: str, expected: str) -> None:
    """The catalog returns the exact tile or panel and binds the current room/thread for room links."""
    results = search_ui_destinations(query, kind=kind, limit=1, room_id="!room:example.org", thread_id="$root")
    (result,) = results["results"]
    assert result["url"] == f"mindroom://ui/{expected}"
    assert result["markdown"] == f"[{result['title']}]({result['url']})"
    assert result["destination"] == expected.split("?", maxsplit=1)[0]
    assert result["params"]
    assert is_mindroom_ui_href(result["url"])
    assert results["patterns"] == []


def test_plugin_discovery_never_claims_a_plugin_is_enabled() -> None:
    """Discovery publishes a template, not the local plugin inventory or a speculative link."""
    results = search_ui_destinations("plugin", kind="plugin_page")
    assert results["results"] == []
    (pattern,) = results["patterns"]
    assert pattern["url_template"] == "mindroom://ui/page/plugin/{pluginId}"
    assert pattern["availability"]["requires"] == ("plugin_enabled",)
    assert pattern["optional_tail_segments"]["max"] == 3
    assert "markdown" not in pattern


@pytest.mark.parametrize(
    ("path", "params", "canonical"),
    [
        ("settings/general", {}, "settings/appearance"),
        ("settings", {"setting": "notificationSound"}, "settings/notifications"),
        ("connections/agents", {"server": "https://example.org:8448", "agent": "researcher"}, "connections/agents"),
        (
            "room/panel/plugin/acme/inspector",
            {"room": "#demo:example.org", "thread": "$root"},
            "room/panel/plugin/acme/inspector",
        ),
        ("page/plugin/acme", {}, "page/plugin/acme"),
        ("page/plugin/acme/stats/daily/trends", {}, "page/plugin/acme/stats/daily/trends"),
    ],
)
def test_validate_canonicalizes_only_known_targets(path: str, params: dict[str, str], canonical: str) -> None:
    """IDs, aliases, settings focus, and enabled-plugin patterns use the same validator."""
    validated = validate_ui_destination(path, params)
    assert validated.destination == canonical
    assert validated.params == params


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("page/unknown", {}),
        ("settings/appearance", {"setting": "notificationSound"}),
        ("settings/notifications", {"unknown": "true"}),
        ("room/panel/members", {"room": "https://example.org"}),
        ("room/panel/plugin/acme/../inspector", {}),
        ("page/plugin/acme/stats/daily/trends/history", {}),
        ("page/plugin/acme", {"subpath": "stats"}),
        *(
            ("connections/models", {"server": server})
            for server in (
                "ftp://example.org",
                "https://u@example.org",
                "https://example.org/path",
                "https://example.org?",
                "https://example.org:70000",
                "https://example.org:notaport",
            )
        ),
    ],
)
def test_invalid_targets_are_not_requests(path: str, params: dict[str, str]) -> None:
    """Never turn a different action or unrelated URL into a navigation notice."""
    with pytest.raises(ValueError, match=r"Unknown destination|Use a destination ID|Invalid destination parameters"):
        validate_ui_destination(path, params)


@pytest.mark.parametrize(
    "url",
    [
        "mindroom://auth/login?loginToken=example",
        "mindroom://person@ui/settings",
        "mindroom://ui:80/settings",
        "mindroom://ui/../settings",
        "mindroom://ui/settings%2Fappearance",
        "mindroom://ui/page/search?term=%00",
        "mindroom://ui/page/search?term=%FF",
        "mindroom://ui/page/search?term=bad%",
        "mindroom://ui/page/search?term=one&%74erm=two",
        "mindroom://ui/page/search?term=%5c",
        "mindroom://ui/page/search?term=one#two",
        "mindroom://ui/page/search?term=" + "a" * 256,
    ],
)
def test_unsafe_or_ambiguous_hrefs_are_not_destinations(url: str) -> None:
    """Syntax-only acceptance cannot activate a non-navigation MindRoom URL."""
    assert not is_mindroom_ui_href(url)
