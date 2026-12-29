"""Contract for the packaged Chat navigation declarations and discovery links."""

from __future__ import annotations

import json
from importlib.resources import files

import pytest

from mindroom.custom_tools import ui_destinations
from mindroom.custom_tools.ui_destinations import (
    _load_catalog,
    _parse_catalog,
    search_ui_destinations,
    validate_ui_destination,
)
from mindroom.matrix.ui_destination_links import is_mindroom_ui_href


def test_published_targets_and_aliases_round_trip() -> None:
    """Every exported built-in has a valid shareable link and resolves using its own schema."""
    for entry in _load_catalog().destinations:
        assert is_mindroom_ui_href(entry.url)
        if entry.auto_openable:
            valid = validate_ui_destination(entry.target_destination, entry.fixed_params)
            expected = "settings/appearance" if entry.target_destination == "settings" else entry.target_destination
            assert valid.destination == expected
            assert valid.params == entry.fixed_params
            for alias in entry.aliases:
                assert validate_ui_destination(alias).destination == expected


@pytest.mark.parametrize(
    "defect",
    ["version", "duplicate", "guide-duplicate", "url", "required", "regex", "enum_by", "platforms"],
)
def test_bad_publication_is_rejected(defect: str) -> None:
    """Reject a broken exporter snapshot instead of silently shipping incorrect links."""
    data = json.loads(files("mindroom.custom_tools").joinpath("ui_destinations_catalog_v1.json").read_text())
    entry = data["destinations"][0]
    if defect == "version":
        data["schema_version"] = 2
    elif defect == "duplicate":
        data["destinations"].append(entry)
    elif defect == "guide-duplicate":
        guide = {"id": "example", "question": "What is this?", "answer": "An example.", "keywords": [], "links": []}
        data["guides"] = [guide, guide]
    elif defect == "url":
        entry["url"] = "https://example.org/"
    elif defect == "required":
        del entry["scope"]
    elif defect == "platforms":
        entry["availability"]["platforms"] = ["unknown"]
    elif defect == "enum_by":
        tour = next(item for item in data["destinations"] if item["id"] == "dialog/tour")
        step = next(spec for spec in tour["params"] if spec["name"] == "step")
        step["enum_by"]["values"]["quick"].append("madeUpStep")
    else:
        pattern = data["patterns"][0]["segments"]
        pattern[next(iter(pattern))] = "["
    with pytest.raises(ValueError, match=r"schema_version|Duplicate|Invalid|scope|platforms"):
        _parse_catalog(json.dumps(data))


@pytest.mark.parametrize(
    ("groups", "group"),
    [
        ([{"id": "how", "title": "How-to", "summary": ""}] * 2, "how"),
        ([{"id": "how", "title": "How-to", "summary": ""}, {"id": "two", "title": "How-to", "summary": ""}], "how"),
        ([{"id": "", "title": "How-to", "summary": ""}], "how"),
        ([{"id": "how", "title": " ", "summary": ""}], "how"),
        ([{"id": "how", "title": "How-to", "summary": ""}], "unknown"),
        ([], "unknown"),
        ([], ""),
        ([], None),
    ],
)
def test_bad_guide_groups_are_rejected(groups: list[dict[str, str]], group: str | None) -> None:
    """Group declarations are unambiguous and every explicit group reference resolves."""
    data = {"schema_version": 1, "scheme": "mindroom://ui/", "destinations": [], "patterns": [], "guide_groups": groups}
    data["guides"] = [
        {
            "id": "example",
            "question": "What is this?",
            "answer": "A guide.",
            "keywords": [],
            "links": [],
            "group": group,
        },
    ]
    with pytest.raises(ValueError, match=r"[Gg]roup"):
        _parse_catalog(json.dumps(data))


@pytest.mark.parametrize(
    ("query", "kind", "expected"),
    [
        ("notificationSound", "setting", "settings/notifications?setting=notificationSound"),
        ("messageSpacing", "setting", "settings/appearance?setting=messageSpacing"),
        ("How do I change the message spacing in my app?", "setting", "settings/appearance?setting=messageSpacing"),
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


@pytest.fixture
def guide_catalog(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Use independent sample guides so the backend tests do not depend on editorial choices in Chat."""
    guides = [
        {
            "id": "cost",
            "question": "Where can I see the cost of a reply?",
            "answer": "Choose Reply stats.",
            "keywords": [],
            "links": [],
        },
        {
            "id": "find-members",
            "question": "Where are the people in a room?",
            "answer": "Choose Members in the room header.",
            "keywords": ["participants"],
            "links": [{"title": "Open [Members]", "destination": "room/panel/members", "params": {}}],
        },
        {
            "id": "pin-thread",
            "question": "How do I pin a thread?",
            "answer": "Open Thread options and choose Pin thread.",
            "keywords": [],
            "links": [],
        },
        {
            "id": "resolve-thread",
            "question": "How do I resolve a thread?",
            "answer": "Open Thread options and choose Resolve.",
            "keywords": ["done"],
            "links": [],
        },
        {
            "id": "snooze-thread",
            "question": "How do I snooze a thread?",
            "answer": "Open Thread options and choose Snooze.",
            "keywords": ["hide", "later", "tomorrow"],
            "links": [
                {"title": "Show how", "destination": "dialog/tour", "params": {"level": "full", "step": "snooze"}},
            ],
        },
    ]
    data = json.loads(files("mindroom.custom_tools").joinpath("ui_destinations_catalog_v1.json").read_text())
    guides[0]["group"] = "usage"
    guides[1]["group"] = guides[2]["group"] = "conversation"
    data["guide_groups"] = [
        {"id": "conversation", "title": "Conversations", "summary": "Find or organize a room or thread."},
        {"id": "usage", "title": "Usage", "summary": ""},
    ]
    data["guides"] = guides
    catalog = _parse_catalog(json.dumps(data))
    monkeypatch.setattr(ui_destinations, "_load_catalog", lambda: catalog)
    return {guide["id"]: guide["question"] for guide in guides}


@pytest.mark.parametrize(
    ("query", "guide_id"),
    [
        ("What happens to my snoozed threads?", "snooze-thread"),
        ("Where in the app can I see about resolving my threads?", "resolve-thread"),
        ("How can I hide this thread until later?", "snooze-thread"),
        ("How much do my replies cost?", "cost"),
        ("stats", "cost"),
        ("wallpaper", None),
    ],
)
def test_discovery_answers_ordinary_questions(guide_catalog: dict[str, str], query: str, guide_id: str | None) -> None:
    """Match word forms, keywords, and words found only in an answer."""
    found = search_ui_destinations(query)
    if guide_id is None:
        assert found["guides"] == []
        assert "topics" in found
    else:
        assert found["guides"][0]["question"] == guide_catalog[guide_id]


@pytest.mark.parametrize(
    ("query", "guide_id"),
    [
        ("How to stop a reply?", "stop-or-steer-reply"),
        ("bring back a finished thread", "reopen-thread"),
        ("record voice", "voice-message"),
        ("mute room", "room-notifications"),
        ("How do I rename a room?", "rename-room"),
        ("How do I rename a thread?", "thread-titles"),
        ("How do I stop the agent replying automatically in this room?", "answer-when-mentioned"),
        ("call an agent", "voice-call"),
        ("How do I turn off encryption?", "room-encryption"),
        ("How do I turn on encryption?", "room-encryption"),
        ("How do I make text bold?", "shortcuts-composer"),
        ("How do I reset zoom?", "shortcuts-general"),
        ("How do I call someone?", "voice-call"),
        ("How do I send a voice message on my phone?", "voice-message"),
        ("How do I hide a thread from the list for a day?", "snooze-thread"),
        ("How do I start a new conversation in a room?", "start-thread"),
        ("How do I jump to a room by name?", "command-palette"),
        ("How do I change the model for my next reply in this thread?", "thread-model"),
        ("How can I make a vote in this room?", "create-poll"),
        ("How do I see who has read my message?", "message-read-receipts"),
        ("How do I see who reacted with an emoji?", "message-reactions"),
        ("Can I add a room I already have to a space?", "space-contents"),
        ("How do I answer one specific message instead of the whole thread?", "reply-to-message"),
        ("How do I look at two threads next to each other?", "thread-beside"),
        ("How do I unpin a thread?", "pin-and-tag-thread"),
        ("How do I join a call?", "voice-call"),
        ("How do I create a DM?", "direct-message"),
        ("How do I create a chat with someone?", "direct-message"),
        ("How do I add an image to a room?", "attach-files"),
        ("How do I add a room in Home?", "create-room-or-space"),
        ("How do I send feedback about an answer?", "report-a-bug"),
        ("How do I copy a room link to invite people?", "share-link"),
        ("How do I leave a space?", "leave-room"),
        ("How do I pin a space to the sidebar?", "sidebar-buttons"),
        ("Can I reply to this message with my voice?", "voice-message"),
        ("How do I cancel a message reply in progress?", "stop-or-steer-reply"),
        ("How do I mark a thread as resolved?", "resolve-thread"),
        ("How do I ignore someone?", "block-or-remove-person"),
        ("How do I log in with another account?", "switch-accounts"),
        ("Can I show that I'm away?", "personal-status"),
        ("How do I sort my rooms alphabetically?", "sort-room-list"),
        ("How do I change my password?", "change-password"),
        ("How do I look for a message in a room?", "message-search"),
        ("How do I hide a private room?", "archive-room"),
        ("How do I restore a hidden room?", "archive-room"),
        ("How do I start a space?", "create-room-or-space"),
        ("How do I move a room into a space?", "space-contents"),
        ("How do I reply to an older message?", "reply-to-message"),
        ("How do I link my OpenAI account?", "connect-model-account"),
        ("How do I connect GitHub?", "connect-service"),
        ("replace my api key", "add-api-key"),
        ("connect Claude Code", "connect-external-app"),
    ],
)
def test_published_guides_answer_common_questions(query: str, guide_id: str) -> None:
    """Suggestions include a relevant published guide without hiding the other topics."""
    (expected,) = [guide.question for guide in _load_catalog().guides if guide.id == guide_id]
    result = search_ui_destinations(query)
    assert expected in [guide["question"] for guide in result["guides"]]
    assert "topics" in result


@pytest.mark.parametrize(
    ("query", "title"),
    [
        ("How do I turn on dark mode?", "Theme"),
        ("change the font size", "Page Zoom"),
        ("tokens", "Show usage details"),
        ("How to stop a reply?", None),
    ],
)
def test_published_destinations_match_every_meaningful_word(query: str, title: str | None) -> None:
    """Filler words do not hide a setting, and one shared word does not offer an unrelated one."""
    titles = [result["title"] for result in search_ui_destinations(query)["results"]]
    assert title in titles if title is not None else titles == []


def test_filler_only_query_lists_topics_but_not_destinations() -> None:
    """Only an empty query browses the default destinations."""
    found = search_ui_destinations("please")
    assert found["guides"] == found["results"] == found["patterns"] == []
    assert found["topics"]
    assert search_ui_destinations()["results"]


def test_discovery_topics_can_be_reused_verbatim() -> None:
    """The entire index supplies verbatim queries, even when there is only one result slot."""
    catalog = _load_catalog()
    found = search_ui_destinations(limit=1)
    assert found["guides"] == []
    topics = found["topics"]
    assert {question for group in topics["guides"] for question in group["questions"]} == {
        guide.question for guide in catalog.guides
    }
    destinations = topics["destinations"]
    titles = set()
    for group in destinations.values():
        titles.update(group)
        if isinstance(group, dict):
            titles.update(title for settings in group.values() for title in settings)
    assert titles == {entry.title for entry in catalog.destinations}
    for title in titles:
        assert title in {hit["title"] for hit in search_ui_destinations(title, limit=25)["results"]}
    for group in ("Settings", "Room settings"):
        assert "Developer Tools" in destinations[group]
    for group in ("Room panels", "Room settings"):
        assert "Members" in destinations[group]
    assert "Message Spacing" in destinations["Settings"]["Appearance"]
    for guide in catalog.guides:
        result = search_ui_destinations(guide.question)
        assert [match["question"] for match in result["guides"]] == [guide.question]
        assert "topics" not in result
    # A guide's ID is ordinary keywords, not its question.
    assert search_ui_destinations("snooze thread")["topics"]


def test_discovery_exposes_the_published_guide_groups_in_order() -> None:
    """The packaged Chat export surfaces its editorial labels and summaries without an ungrouped bucket."""
    catalog = json.loads(files("mindroom.custom_tools").joinpath("ui_destinations_catalog_v1.json").read_text())
    groups = catalog["guide_groups"]
    assert groups
    found = search_ui_destinations("please")["topics"]["guides"]
    assert [(group["group"], group.get("summary", "")) for group in found] == [
        (group["title"], group["summary"]) for group in groups
    ]


def test_discovery_groups_guides_in_catalog_order(guide_catalog: dict[str, str]) -> None:
    """A failed search offers group summaries and questions, including guides without a group."""
    found = search_ui_destinations("organize wallpaper", kind="room_panel", limit=1)
    assert found["results"] == found["guides"] == []
    assert found["topics"]["guides"] == [
        {
            "group": "Conversations",
            "summary": "Find or organize a room or thread.",
            "questions": [guide_catalog["find-members"], guide_catalog["pin-thread"]],
        },
        {"group": "Usage", "questions": [guide_catalog["cost"]]},
        {"group": "Guides", "questions": [guide_catalog["resolve-thread"], guide_catalog["snooze-thread"]]},
    ]


def test_discovery_guides_have_copyable_links_and_their_own_limit(guide_catalog: dict[str, str]) -> None:
    """Guide links and destination links bind to the same conversation; only destinations heed limit and kind."""
    result = search_ui_destinations("room people", limit=1, room_id="!room:example.org", thread_id="$root")
    assert result["guides"] == [
        {
            "question": guide_catalog["find-members"],
            "answer": "Choose Members in the room header.",
            "links": [
                r"[Open \[Members\]](mindroom://ui/room/panel/members?room=%21room%3Aexample.org&thread=%24root)",
            ],
        },
    ]
    unbound = search_ui_destinations("room people", limit=1)
    assert unbound["guides"][0]["links"] == [r"[Open \[Members\]](mindroom://ui/room/panel/members)"]
    assert [guide["question"] for guide in search_ui_destinations("thread", limit=1)["guides"]] == [
        guide_catalog[guide_id] for guide_id in ("pin-thread", "resolve-thread", "snooze-thread")
    ]
    unfiltered, filtered = (search_ui_destinations("thread", kind=kind) for kind in (None, "room_setting"))
    assert {entry["kind"] for entry in filtered["results"]} <= {"room_setting"}
    assert (filtered["guides"], filtered["topics"]) == (unfiltered["guides"], unfiltered["topics"])


def test_guide_ranking_halves_answer_words_breaks_ties_and_stops_at_five(monkeypatch: pytest.MonkeyPatch) -> None:
    """A word found only in the answer counts half, a shorter question wins a tie, and the sixth match is dropped."""
    questions = {
        "both": ("Where is the red kite?", ""),
        "short": ("Red?", ""),
        "long": ("Red bicycle bell shop?", ""),
        "answer-two": ("Oak?", "A red kite."),
        "answer-one": ("Elm?", "A kite."),
        "answer-one-long": ("Elm maple birch?", "A kite."),
    }
    data = json.loads(files("mindroom.custom_tools").joinpath("ui_destinations_catalog_v1.json").read_text())
    data.pop("guide_groups", None)
    data["guides"] = [
        {"id": guide_id, "question": question, "answer": answer or "Nothing.", "keywords": [], "links": []}
        for guide_id, (question, answer) in reversed(questions.items())
    ]
    catalog = _parse_catalog(json.dumps(data))
    monkeypatch.setattr(ui_destinations, "_load_catalog", lambda: catalog)
    found = search_ui_destinations("red kite")
    assert [guide["question"] for guide in found["guides"]] == [
        questions[guide_id][0] for guide_id in ("both", "short", "answer-two", "long", "answer-one")
    ]
    assert found["topics"]["guides"] == [
        {"group": "Guides", "questions": [question for question, _ in reversed(questions.values())]},
    ]


@pytest.mark.parametrize(
    ("destination", "params"),
    [
        ("dialog/snooze", {}),
        ("settings/general", {}),
        ("dialog/tour", {"level": "quick", "step": "snooze"}),
        ("room/panel/members", {"room": "!room:example.org"}),
    ],
)
def test_bad_guide_link_is_rejected(destination: str, params: dict[str, str]) -> None:
    """Guides link to declared base destinations with valid, unbound parameters."""
    data = json.loads(files("mindroom.custom_tools").joinpath("ui_destinations_catalog_v1.json").read_text())
    data["guides"] = [
        {
            "id": "bad-guide",
            "question": "How do I open this?",
            "answer": "Choose the button.",
            "keywords": [],
            "links": [{"title": "Open", "destination": destination, "params": params}],
        },
    ]
    with pytest.raises(ValueError, match="Invalid guide link"):
        _parse_catalog(json.dumps(data))


def test_fixed_setting_discovery_only_offers_its_value() -> None:
    """The fixed tile preserves optional room context without offering sibling settings."""
    (result,) = search_ui_destinations("model", kind="room_setting", limit=1)["results"]
    assert result["fixed_params"] == {"setting": "model"}
    assert {spec["name"] for spec in result["params"]} == {"setting", "room", "thread"}
    setting = next(spec for spec in result["params"] if spec["name"] == "setting")
    assert setting["enum"] == ("model",)


def test_exact_alias_outranks_substring_matches() -> None:
    """A legacy destination ID still finds the canonical page before broader matches."""
    (result,) = search_ui_destinations("settings/general", limit=1)["results"]
    assert result["destination"] == "settings/appearance"
    assert result["url"] == "mindroom://ui/settings/appearance"


def test_settings_root_keeps_its_passive_discovery_link() -> None:
    """Only an active request replaces the Settings root with a definite section."""
    (result,) = search_ui_destinations("settings", kind="settings_root")["results"]
    assert result["destination"] == "settings"
    assert result["url"] == "mindroom://ui/settings"
    assert not {"fixed_params", "auto_openable", "availability"} & result.keys()


def test_discovery_omits_only_unused_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unfamiliar kind remains discoverable, and a required parameter keeps its constraint."""
    data = json.loads(files("mindroom.custom_tools").joinpath("ui_destinations_catalog_v1.json").read_text())
    entry = next(entry for entry in data["destinations"] if entry["id"] == "dialog/create-room")
    entry.update(kind="future_kind", description="")
    data["guides"] = []
    catalog = _parse_catalog(json.dumps(data))
    monkeypatch.setattr(ui_destinations, "_load_catalog", lambda: catalog)
    found = search_ui_destinations("dialog/create-room", kind="future_kind")
    (result,) = found["results"]
    assert not {"description", "params", "fixed_params", "availability", "auto_openable"} & result.keys()
    assert found["topics"]["destinations"]["Other destinations"] == ["Create Room"]

    entry["params"] = [{"name": "name", "required": True, "description": "", "pattern": ".+"}]
    catalog = _parse_catalog(json.dumps(data))
    (result,) = search_ui_destinations("dialog/create-room", kind="future_kind")["results"]
    assert result["params"] == [{"name": "name", "required": True, "pattern": ".+"}]


def test_discovery_preserves_platform_restrictions() -> None:
    """Discovery reports platform requirements without claiming the client meets them."""
    (result,) = search_ui_destinations("settings/thisMac", kind="settings_page", limit=1)["results"]
    assert result["destination"] == "settings/thisMac"
    assert result["availability"] == {"platforms": ("desktop",), "requires": ("desktop_features",)}
    (watch,) = search_ui_destinations("settings/apple-watch", kind="settings_page", limit=1)["results"]
    assert watch["availability"] == {"platforms": ("ios",)}
    (canvas,) = search_ui_destinations("room/panel/canvas", limit=1)["results"]
    assert canvas["auto_openable"] is False
    assert canvas["availability"] == {"requires": ("canvases_enabled", "conversation_canvas")}


def test_plugin_discovery_never_claims_a_plugin_is_enabled() -> None:
    """Discovery publishes a template, not the local plugin inventory or a speculative link."""
    results = search_ui_destinations("plugin", kind="plugin_page")
    assert results["results"] == []
    (pattern,) = results["patterns"]
    assert pattern["url_template"] == "mindroom://ui/page/plugin/{pluginId}"
    assert pattern["availability"]["requires"] == ("plugin_enabled",)
    assert pattern["optional_tail_segments"]["max"] == 3
    assert "markdown" not in pattern


def test_discovery_exposes_the_tour_length_restriction() -> None:
    """A search result describes the same combinations that open_ui can accept."""
    (result,) = search_ui_destinations("dialog/tour", kind="dialog", limit=1)["results"]
    step = next(spec for spec in result["params"] if spec["name"] == "step")
    assert "snooze" in step["enum"]
    assert step["enum_by"]["param"] == "level"
    assert "filters" in step["enum_by"]["values"]["quick"]
    assert "snooze" not in step["enum_by"]["values"]["quick"]


def test_legacy_wire_does_not_claim_newer_settings() -> None:
    """Older Chat understands the established section spelling, not all current pages."""
    wire = validate_ui_destination("settings/privacy").wire
    assert wire is not None
    assert wire.legacy_value == "devices"
    assert validate_ui_destination("settings/archived-rooms").wire is None
    assert validate_ui_destination("settings/privacy", {"setting": "exportKeys"}).wire is None


@pytest.mark.parametrize(
    ("path", "params", "canonical"),
    [
        ("settings", {}, "settings/appearance"),
        ("settings/general", {}, "settings/appearance"),
        ("settings", {"setting": "notificationSound"}, "settings/notifications"),
        ("connections/agents", {"server": "https://example.org:8448", "agent": "researcher"}, "connections/agents"),
        (
            "room/panel/plugin/acme/inspector",
            {"room": "#demo:example.org", "thread": "$root"},
            "room/panel/plugin/acme/inspector",
        ),
        ("dialog/tour", {"level": "quick", "step": "filters"}, "dialog/tour"),
        ("dialog/tour", {"level": "full", "step": "snooze"}, "dialog/tour"),
        ("dialog/tour", {"step": "snooze"}, "dialog/tour"),
        ("dialog/tour", {"level": "quick"}, "dialog/tour"),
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
    "server",
    [
        "https://example.test:8443",
        "http://localhost:8400/",
        "http://127.0.0.1:9000",
        "http://[::1]:9000",
        "https://[2001:db8:0:0:0:0:0:1]/",
        "https://[::ffff:192.0.2.1]:443",
        "https://bücher.test",
        "https://xn--bcher-kva.test",
    ],
)
def test_connections_preserves_supported_origins(server: str) -> None:
    """Accept the same conventional origins as Chat without rewriting the destination parameters."""
    assert validate_ui_destination("connections/models", {"server": server}).params == {"server": server}


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("page/unknown", {}),
        ("dialog/tour", {"level": "quick", "step": "snooze"}),
        ("settings", {"unknown": "true"}),
        ("settings", {"setting": "noSuchSetting"}),
        ("settings", {"setting": "messageSpacing", "unknown": "true"}),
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
                "https://999.999.999.999",
                "https://server.123",
                "https://[2001::db8::1]",
                "https://[:::1]",
                "https://[192.0.2.1]",
                "https://example.test:65536",
                "https://xn--a.test",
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
