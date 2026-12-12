"""Room-file limits, virtual paths, domain errors and wire values."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "DEFAULT_PAGE_LIMIT",
    "MAX_ENTRIES_PER_ROOM",
    "MAX_FILE_BYTES",
    "MAX_INLINE_BYTES",
    "MAX_MIME_TYPE_BYTES",
    "MAX_NAME_BYTES",
    "MAX_PAGE_LIMIT",
    "MAX_PATH_BYTES",
    "MAX_ROOM_BYTES",
    "MAX_TREE_DEPTH",
    "MAX_VERSIONS_PER_FILE",
    "MODERATOR_POWER_LEVEL",
    "TRASH_RETENTION_DAYS",
    "EntryInfo",
    "EntryNotFoundError",
    "FileTooLargeError",
    "InvalidContentError",
    "InvalidMimeTypeError",
    "InvalidMoveError",
    "InvalidPathError",
    "NameConflictError",
    "NotAFileError",
    "QuotaExceededError",
    "RoomAccess",
    "RoomAccessForbiddenError",
    "RoomAccessUnavailableError",
    "RoomEncryptedError",
    "RoomFilesError",
    "RoomQuotaInfo",
    "StaleEtagError",
    "TrashedEntryInfo",
    "VersionInfo",
    "normalize_name",
    "split_virtual_path",
    "utf8_text",
]

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_INLINE_BYTES = 5 * 1024 * 1024
MAX_ROOM_BYTES = 1024 * 1024 * 1024
MAX_ENTRIES_PER_ROOM = 10_000
MAX_VERSIONS_PER_FILE = 500
MAX_TREE_DEPTH = 32
MAX_NAME_BYTES = 255
MAX_MIME_TYPE_BYTES = 255
MAX_PATH_BYTES = 1024
TRASH_RETENTION_DAYS = 30
DEFAULT_PAGE_LIMIT = 50
MAX_PAGE_LIMIT = 100
MODERATOR_POWER_LEVEL = 50


class RoomFilesError(Exception):
    """A failure that can be reported to a room-file caller."""

    def __init__(self, code: str, status_code: int, message: str, *, extra: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.message = message
        self.extra = extra or {}


class InvalidPathError(RoomFilesError):
    """Invalid virtual path or name."""

    def __init__(self, code: str = "invalid_path", message: str = "Invalid virtual room-file path.") -> None:
        super().__init__(code, 400, message)


class InvalidContentError(RoomFilesError):
    """Content could not be decoded as requested."""

    def __init__(self) -> None:
        super().__init__("invalid_encoding", 400, "Content is not valid in the requested encoding.")


class InvalidMimeTypeError(RoomFilesError):
    """Revision media type is malformed or too large."""

    def __init__(self) -> None:
        super().__init__(
            "invalid_mime_type",
            400,
            f"The media type must be valid and at most {MAX_MIME_TYPE_BYTES} bytes.",
        )


class RoomEncryptedError(RoomFilesError):
    """Room files cannot be served in an encrypted room."""

    def __init__(self) -> None:
        super().__init__("encrypted_room", 403, "Room files are disabled in encrypted rooms.", extra={"enabled": False})


class RoomAccessForbiddenError(RoomFilesError):
    """The actor is not joined or does not have permission."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, 403, message)


class EntryNotFoundError(RoomFilesError):
    """The requested live entry, trash root, or version does not exist."""

    def __init__(self, code: str = "entry_not_found") -> None:
        super().__init__(code, 404, "The requested room-file entry or version was not found.")


class StaleEtagError(RoomFilesError):
    """The supplied revision does not match the entry."""

    def __init__(self, etag: str, version: int | None) -> None:
        super().__init__(
            "stale_etag",
            409,
            "The entry changed; reload it before trying again.",
            extra={"current_etag": etag, "current_version": version},
        )


class NameConflictError(RoomFilesError):
    """A live sibling already has this name."""

    def __init__(self, suggested_name: str | None = None) -> None:
        super().__init__(
            "name_conflict",
            409,
            "An entry with this name already exists.",
            extra={} if suggested_name is None else {"suggested_name": suggested_name},
        )


class NotAFileError(RoomFilesError):
    """The target exists but is a folder and cannot hold file versions."""

    def __init__(self) -> None:
        super().__init__("not_a_file", 409, "The target is a folder, not a file.")


class InvalidMoveError(RoomFilesError):
    """A move or restore destination is unusable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, 409, message)


class FileTooLargeError(RoomFilesError):
    """Content exceeds the raw or inline size limit."""

    def __init__(self, *, inline: bool = False) -> None:
        super().__init__(
            "inline_content_too_large" if inline else "file_too_large",
            413,
            "Inline content exceeds the room-file size limit."
            if inline
            else "Content exceeds the room-file size limit.",
        )


class QuotaExceededError(RoomFilesError):
    """A retained byte, entry or version quota would be exceeded."""

    def __init__(self, code: str) -> None:
        super().__init__(code, 507, "The room-file storage limit has been reached.")


class RoomAccessUnavailableError(RoomFilesError):
    """An authoritative room or storage read failed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, 503, message)


@dataclass(frozen=True, slots=True)
class VersionInfo:
    """One immutable content revision."""

    version_number: int
    sha256: str
    size_bytes: int
    mime_type: str
    actor_id: str
    created_at: str
    restored_from_version: int | None  # noqa: F841, RUF100 - exposed by wire serialization


@dataclass(frozen=True, slots=True)
class EntryInfo:
    """Metadata for a live file or folder."""

    entry_id: str
    parent_id: str | None
    kind: Literal["file", "folder"]
    name: str
    path: str
    etag: str
    created_by: str
    created_at: str
    updated_at: str
    updated_by: str
    current_version: VersionInfo | None


@dataclass(frozen=True, slots=True)
class TrashedEntryInfo:
    """A detached trash root and the contents it retains."""

    entry_id: str
    kind: Literal["file", "folder"]
    name: str
    original_path: str
    original_parent_id: str | None  # noqa: F841, RUF100 - exposed by wire serialization
    etag: str
    created_by: str
    created_at: str
    updated_at: str
    trashed_at: str  # noqa: F841, RUF100 - exposed by wire serialization
    trashed_by: str  # noqa: F841, RUF100 - exposed by wire serialization
    expires_at: str
    current_version: VersionInfo | None
    item_count: int
    total_bytes: int
    can_purge: bool


@dataclass(frozen=True, slots=True)
class RoomQuotaInfo:
    """Logical usage, including all retained versions and trash."""

    used_bytes: int
    max_room_bytes: int  # noqa: F841, RUF100 - exposed by wire serialization
    max_file_bytes: int  # noqa: F841, RUF100 - exposed by wire serialization
    max_inline_bytes: int
    entry_count: int
    max_entries: int


@dataclass(frozen=True, slots=True)
class RoomAccess:
    """A verified actor's authority in one plaintext room."""

    room_id: str
    actor_id: str
    may_write: bool
    is_moderator: bool


def normalize_name(name: str) -> tuple[str, str]:
    """Return the NFC display name and its case-insensitive sibling key."""
    name = unicodedata.normalize("NFC", name)
    if (
        name in {"", ".", ".."}
        or "/" in name
        or "\\" in name
        or any(unicodedata.category(char) in {"Cc", "Cs"} for char in name)
        or len(name.encode()) > MAX_NAME_BYTES
    ):
        msg = "invalid_name"
        raise InvalidPathError(msg, "Invalid room-file name.")
    return name, name.casefold()


def split_virtual_path(path: str) -> tuple[str, ...]:
    """Parse a room-relative path without interpreting it as a host path."""
    if not path:
        return ()
    try:
        parts = tuple(normalize_name(name)[0] for name in path.split("/", MAX_TREE_DEPTH))
    except InvalidPathError:
        raise InvalidPathError from None
    if len(parts) > MAX_TREE_DEPTH or len("/".join(parts).encode()) > MAX_PATH_BYTES:
        raise InvalidPathError
    return parts


def utf8_text(payload: bytes) -> str | None:
    """Recognize UTF-8 text using the same convention as workspace files."""
    if b"\0" not in payload:
        try:
            return payload.decode()
        except UnicodeDecodeError:
            pass
    return None
