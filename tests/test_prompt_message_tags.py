"""Tests for model-facing Matrix ``<msg>`` tag rendering and reading them back."""

from mindroom.prompt_message_tags import blank_msg_tags, parse_msg_tags, render_msg_tag


def test_render_msg_tag_adds_display_name_next_to_canonical_matrix_id() -> None:
    """The display name is extra metadata; ``from`` stays the stable Matrix ID."""
    assert render_msg_tag(
        sender="@alice:example.org",
        body="Hello",
        event_id="$event",
        ts="2026-09-03 14:00 EDT",
        display_name='Banana "Man" & Co',
    ) == (
        '<msg event_id="$event" from="@alice:example.org" '
        "display_name='Banana \"Man\" &amp; Co' "
        'ts="2026-09-03 14:00 EDT"><![CDATA[Hello]]></msg>'
    )


def test_render_msg_tag_omits_display_name_when_unknown() -> None:
    """Senders without a cached display name render with the Matrix ID only."""
    assert render_msg_tag(sender="@alice:example.org", body="Hello") == (
        '<msg from="@alice:example.org"><![CDATA[Hello]]></msg>'
    )


def test_parse_msg_tags_reads_back_each_sender_and_body() -> None:
    """Rendered tags read back as written, a tag without a sender is the default sender's, and plain text is one body."""
    tagged = (
        "Header\n<messages>"
        + render_msg_tag(sender="@o&brien:x", body="Use a[b[0]]> c", event_id="$1", display_name="O'Brien")
        + "<msg><![CDATA[No sender]]></msg></messages>"
    )
    assert parse_msg_tags(tagged, default_sender="@alice:x") == [
        ("@o&brien:x", "O'Brien", "Use a[b[0]]> c"),
        ("@alice:x", None, "No sender"),
    ]
    assert parse_msg_tags("<conversation>plain</conversation>", default_sender="@alice:x") == [
        ("@alice:x", None, "plain"),
    ]


def test_parse_msg_tags_reads_back_the_display_name_as_written() -> None:
    """Emoji, quotes, and ampersands in a display name come back unchanged; untagged text carries none."""
    for display_name in ("Alice Example \U0001f495", 'Banana "Man" & Co'):
        rendered = render_msg_tag(sender="@alice:x", display_name=display_name, body="hi")
        assert parse_msg_tags(rendered, default_sender="@r:x") == [("@alice:x", display_name, "hi")]
    assert parse_msg_tags("hi", default_sender="@r:x") == [("@r:x", None, "hi")]


def test_blank_msg_tags_preserves_attributes_other_tags_and_wrappers() -> None:
    """An escaped ID matches and markup in a CDATA body is just text."""
    event_id = "$<&>\"'"
    deleted = render_msg_tag(sender="@ash:x", event_id=event_id, body='Old ]]> <msg event_id="$kept">')
    kept = render_msg_tag(sender="@ash:x", event_id="$kept", body=f"A quoted tag: {deleted}")
    note = render_msg_tag(sender="@ash:x", event_id=event_id, body="[message deleted]")
    content = f"Header\n<messages>{kept}\n{deleted}\n{note}</messages>"
    expected = f"Header\n<messages>{kept}\n{note}\n{note}</messages>"
    assert blank_msg_tags(content, {event_id}) == (expected, {event_id: True})
    assert blank_msg_tags(expected, {event_id}) == (expected, {event_id: False})
    assert blank_msg_tags(content, {"$absent"}) == (content, {})
