"""Names sent as call vocabulary, not arbitrary text or room metadata."""

from mindroom.call_transcripts.hints import participant_prompt


def test_name_hints_are_cleaned_before_case_insensitive_deduplication() -> None:
    """Normalize Unicode and strip control characters, delimiters and Matrix references without leaking fallback IDs."""
    names = {
        "z-recorder": "  \uff33tra\u200dße\r\n \uff3bLead\uff3d;| @local:[2001:db8::4]:8448 ",
        "a-duplicate": "STRASSE lead",
        "b-bob": "<B\x00ob>、 @\u200buser:matrix.test #alias:matrix.test $event !room mxc://example/id",
        "c-no-name": "https://matrix.to/#/@bad:example.org",
        "d-carol": "Cafe\u2063\u0301, O\u2019Neil",
        "e-missing": None,
        "f-legacy-id": "@historical name:example.org",
    }
    assert participant_prompt("z-recorder", frozenset(names), names.get) == "Straße Lead, Bob, Café O\u2019Neil"
    assert participant_prompt("c-no-name", frozenset({"c-no-name", "e-missing"}), names.get) is None


def test_name_count_and_character_budgets_do_not_split_names() -> None:
    """Recorder first, deterministic participant ordering, and no partial names in either limit."""
    names = {str(i): f"Name {i}" for i in range(10)}
    assert participant_prompt("9", frozenset(names), names.get) == "Name 9, " + ", ".join(f"Name {i}" for i in range(7))

    long_names = {str(i): f"{i} " + "x" * 46 for i in range(8)}
    long_names["-1"] = "y" * 49  # Oversized individual name: never include a fragment of it.
    expected = ", ".join(long_names[str(i)] for i in (7, 0, 1, 2, 3, 4, 5))
    assert len(expected) == 348
    assert participant_prompt("7", frozenset(long_names), long_names.get) == expected
