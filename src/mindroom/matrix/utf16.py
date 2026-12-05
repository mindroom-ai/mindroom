"""UTF-16 code unit counts for Matrix message offsets."""

__all__ = ["utf16_length"]


def utf16_length(text: str) -> int:
    """Return the length of ``text`` in UTF-16 code units, as clients count it."""
    return len(text.encode("utf-16-le")) // 2
