"""Matrix avatar management helpers."""

import mimetypes
from collections.abc import Callable
from pathlib import Path

import nio

from mindroom.logging_config import get_logger
from mindroom.matrix.media import upload_content_uri, upload_media_bytes

__all__ = [
    "room_has_avatar",
    "set_room_avatar_from_file",
    "set_user_avatar_from_file",
    "set_user_avatar_from_png",
    "user_has_avatar",
]

logger = get_logger(__name__)


def _guess_avatar_content_type(avatar_path: Path) -> str:
    """Infer the upload MIME type for an avatar file."""
    guessed_type, _ = mimetypes.guess_type(avatar_path.name)
    if guessed_type and guessed_type.startswith("image/"):
        return guessed_type

    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
        ".ico": "image/x-icon",
    }.get(avatar_path.suffix.lower(), "application/octet-stream")


async def _upload_avatar_file(
    client: nio.AsyncClient,
    avatar_path: Path,
) -> str | None:
    """Upload an avatar file to the Matrix server.

    Args:
        client: Authenticated Matrix client
        avatar_path: Path to the avatar image file

    Returns:
        The content URI if successful, None otherwise

    """
    if not avatar_path.exists():
        logger.warning("avatar_file_missing", path=str(avatar_path))
        return None

    with avatar_path.open("rb") as f:
        avatar_data = f.read()

    return await _upload_avatar_bytes(
        client,
        avatar_data,
        content_type=_guess_avatar_content_type(avatar_path),
        filename=avatar_path.name,
    )


async def _upload_avatar_bytes(
    client: nio.AsyncClient,
    avatar_data: bytes,
    *,
    content_type: str,
    filename: str,
) -> str | None:
    """Upload avatar bytes to the Matrix server and return their content URI, or None after logging the failure."""
    upload_result = await upload_media_bytes(
        client,
        avatar_data,
        content_type=content_type,
        filename=filename,
    )

    # nio returns tuple (response, error)
    if isinstance(upload_result, tuple):
        upload_response, error = upload_result
        if error:
            logger.error("avatar_upload_failed", filename=filename, error=str(error))
            return None
    else:
        upload_response = upload_result

    if not isinstance(upload_response, nio.UploadResponse):
        logger.error("avatar_upload_failed", filename=filename, error=str(upload_response))
        return None

    mxc_uri = upload_content_uri(upload_response)
    if mxc_uri is None:
        logger.error("avatar_upload_missing_content_uri", filename=filename)
        return None

    return mxc_uri


async def set_user_avatar_from_file(
    client: nio.AsyncClient,
    avatar_path: Path,
) -> bool:
    """Set a user's avatar from a local file.

    Args:
        client: Authenticated Matrix client
        avatar_path: Path to the avatar image file

    Returns:
        True if successful, False otherwise

    """
    return await _set_user_avatar_url(client, await _upload_avatar_file(client, avatar_path))


async def set_user_avatar_from_png(client: nio.AsyncClient, png: bytes) -> bool:
    """Set a user's avatar from PNG bytes, returning whether Matrix accepted it."""
    return await _set_user_avatar_url(
        client,
        await _upload_avatar_bytes(client, png, content_type="image/png", filename="avatar.png"),
    )


async def _set_user_avatar_url(client: nio.AsyncClient, avatar_url: str | None) -> bool:
    """Point the client's own profile at an uploaded avatar; a failed upload arrives as None."""
    if not avatar_url:
        return False

    response = await client.set_avatar(avatar_url)

    if isinstance(response, nio.ProfileSetAvatarResponse):
        logger.info("user_avatar_set", user_id=client.user_id)
        return True

    logger.error("user_avatar_set_failed", user_id=client.user_id, error=str(response))
    return False


async def user_has_avatar(client: nio.AsyncClient) -> bool:
    """Return whether the client's own Matrix profile already has an avatar URL."""
    response = await client.get_profile(client.user_id)
    if isinstance(response, nio.ProfileGetResponse) and response.avatar_url:
        logger.debug("user_avatar_already_set", user_id=client.user_id)
        return True
    return False


async def set_room_avatar_from_file(
    client: nio.AsyncClient,
    room_id: str,
    avatar_path: Path,
    *,
    write_allowed: Callable[[], bool] | None = None,
) -> bool:
    """Set or replace the avatar for a Matrix room from a file.

    Args:
        client: Authenticated Matrix client
        room_id: The room ID to set the avatar for
        avatar_path: Path to the avatar image file
        write_allowed: Live authorization check before updating room state

    Returns:
        True if avatar was successfully set, False otherwise

    """
    avatar_url = await _upload_avatar_file(client, avatar_path)
    if not avatar_url:
        return False
    if write_allowed is not None and not write_allowed():
        return False

    # Set room avatar using room state
    response = await client.room_put_state(
        room_id=room_id,
        event_type="m.room.avatar",
        content={"url": avatar_url},
    )

    if isinstance(response, nio.RoomPutStateResponse):
        logger.info("room_avatar_set", room_id=room_id)
        return True

    logger.error("room_avatar_set_failed", room_id=room_id, error=str(response))
    return False


async def room_has_avatar(client: nio.AsyncClient, room_id: str) -> bool:
    """Return whether the Matrix room already has an avatar URL configured."""
    response = await client.room_get_state_event(room_id, "m.room.avatar")
    if isinstance(response, nio.RoomGetStateEventResponse) and response.content and response.content.get("url"):
        logger.debug("room_avatar_already_set", room_id=room_id)
        return True
    return False
