"""Telegram tool configuration and native toolkit."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

import httpx

from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.native_helpers import restrict_actions
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["telegram_tools"]

_TELEGRAM_HOST = "api.telegram.org"
_TELEGRAM_TIMEOUT = 30.0
_INVALID_RESPONSE = "Invalid Telegram API response."
_TelegramReadAction = Literal["get_chat", "get_file"]
_TelegramSendAction = Literal["message", "photo", "document", "video", "audio", "animation", "sticker"]
_TelegramManageAction = Literal["edit", "delete", "react", "pin"]


_SEND_FIELDS = {
    "message": "message",
    "photo": "media_base64 caption",
    "document": "media_base64 filename caption",
    "video": "media_base64 caption",
    "audio": "media_base64 caption title",
    "animation": "media_base64 caption",
    "sticker": "media_base64",
}


class _TelegramUrlLogFilter(logging.Filter):
    """Hide bot tokens in API and file download URLs logged by httpx."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                arg.copy_with(raw_path=re.sub(rb"^(/(?:file/)?bot)[^/?]+", rb"\1[REDACTED]", arg.raw_path))
                if isinstance(arg, httpx.URL) and arg.host == _TELEGRAM_HOST
                else arg
                for arg in record.args
            )
        return True


logging.getLogger("httpx").addFilter(_TelegramUrlLogFilter())


def _save_download(output_directory: Path, remote_path: str, content: bytes) -> Path:
    """Save under the operator's directory, without trusting the remote name or replacing files."""
    output_directory.mkdir(parents=True, exist_ok=True)
    suffix = PurePosixPath(remote_path).suffix
    suffix = suffix if suffix.removeprefix(".").isascii() and suffix.removeprefix(".").isalnum() else ""
    with NamedTemporaryFile(dir=output_directory, prefix="telegram-", suffix=suffix, delete=False) as handle:
        path = Path(handle.name)
        try:
            handle.write(content)
        except OSError:
            path.unlink(missing_ok=True)
            raise
    return path


def _decode_media(media_base64: str | None, *, action: str) -> bytes | str:
    """Decode base64 media bytes or return an error message."""
    if not media_base64 or not media_base64.strip():
        return f"`media_base64` is required for action '{action}'."
    try:
        return base64.b64decode(media_base64, validate=True)
    except (binascii.Error, ValueError):
        return "Invalid base64 media content."


def _is_message_result(result: object) -> bool:
    """Check for the required fields of a Telegram Message."""
    if not isinstance(result, dict):
        return False
    chat = result.get("chat")
    return (
        type(result.get("message_id")) is int
        and type(result.get("date")) is int
        and isinstance(chat, dict)
        and type(chat.get("id")) is int
        and isinstance(chat.get("type"), str)
    )


class _MissingChatIDError(ValueError):
    """A chat operation is missing the configured destination."""


class _TelegramApiError(ValueError):
    """An error reported by the Telegram Bot API."""

    def __init__(self, error_code: int, description: str) -> None:
        super().__init__(description)
        self.error_code = error_code
        self.description = description


class _TelegramTools(Toolkit):
    """Send messages/media, manage messages, and read chat or file details via a Telegram bot."""

    def __init__(
        self,
        chat_id: str | None = None,
        token: str | None = None,
        output_directory: str | None = None,
        save_downloads: bool = False,
        enable_send_message: bool = True,
        enable_send_photo: bool = False,
        enable_send_document: bool = False,
        enable_send_video: bool = False,
        enable_send_audio: bool = False,
        enable_send_animation: bool = False,
        enable_send_sticker: bool = False,
        enable_edit_message: bool = False,
        enable_delete_message: bool = False,
        enable_react_with_emoji: bool = False,
        enable_pin_message: bool = False,
        enable_get_chat: bool = False,
        enable_get_file: bool = False,
        all: bool = False,  # noqa: A002
    ) -> None:
        if not token:
            msg = "TELEGRAM_TOKEN not set. Please set the TELEGRAM_TOKEN environment variable."
            raise ValueError(msg)
        bot_id, _, secret = token.partition(":")
        if (
            not (bot_id.isascii() and bot_id.isdigit())
            or not secret
            or ":" in secret
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 or ch in "/\\?#@%" for ch in token)
        ):
            msg = "Invalid Telegram bot token."
            raise ValueError(msg)

        self.token = token
        self.chat_id = chat_id or None

        clean_dir = output_directory.strip() if isinstance(output_directory, str) and output_directory.strip() else None
        self.save_downloads = bool(save_downloads or clean_dir is not None)
        self.output_directory: Path | None = (
            (Path(clean_dir).resolve() if clean_dir is not None else Path.cwd().resolve())
            if self.save_downloads
            else None
        )

        read_actions: dict[_TelegramReadAction, bool] = {
            "get_chat": enable_get_chat,
            "get_file": enable_get_file,
        }
        send_actions: dict[_TelegramSendAction, bool] = {
            "message": enable_send_message,
            "photo": enable_send_photo,
            "document": enable_send_document,
            "video": enable_send_video,
            "audio": enable_send_audio,
            "animation": enable_send_animation,
            "sticker": enable_send_sticker,
        }
        manage_actions: dict[_TelegramManageAction, bool] = {
            "edit": enable_edit_message,
            "delete": enable_delete_message,
            "react": enable_react_with_emoji,
            "pin": enable_pin_message,
        }
        self._read_actions = tuple(action for action, enabled in read_actions.items() if all or enabled)
        self._send_actions = tuple(action for action, enabled in send_actions.items() if all or enabled)
        self._manage_actions = tuple(action for action, enabled in manage_actions.items() if all or enabled)

        super().__init__(name="telegram")
        if not self._read_actions:
            self.functions.pop("telegram_read", None)
        if not self._send_actions:
            self.functions.pop("telegram_send", None)
        if not self._manage_actions:
            self.functions.pop("telegram_manage", None)

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Restrict action enums on offered Telegram functions to enabled actions."""
        if function.name == "telegram_read":
            return restrict_actions(
                function,
                self._read_actions,
                action_fields={"get_file": "file_id"},
            )
        if function.name == "telegram_send":
            return restrict_actions(function, self._send_actions, action_fields=_SEND_FIELDS)
        if function.name == "telegram_manage":
            return restrict_actions(
                function,
                self._manage_actions,
                action_fields={"edit": "text", "react": "emoji", "pin": "disable_notification"},
                common_fields=("message_id",),
            )
        return function

    @property
    def _chat_id(self) -> str:
        if not self.chat_id:
            msg = "chat_id is required. Set it in the constructor or set the TELEGRAM_CHAT_ID environment variable."
            raise _MissingChatIDError(msg)
        return self.chat_id

    def _error_json(self, message: str) -> str:
        return json.dumps({"status": "error", "message": message.replace(self.token, "[REDACTED]")})

    def _exception_json(self, exc: Exception) -> str:
        if isinstance(exc, _TelegramApiError):
            return self._error_json(f"Telegram API error ({exc.error_code}): {exc.description}")
        return self._error_json(f"Telegram request failed: {type(exc).__name__}")

    def _request(
        self,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        *,
        files: dict[str, tuple[str, bytes]] | None = None,
        result_type: type | tuple[type, ...] = dict,
        download: bool = False,
    ) -> Any:  # noqa: ANN401
        prefix = "/file" if download else ""
        response = httpx.request(
            "GET" if download else "POST",
            f"https://{_TELEGRAM_HOST}{prefix}/bot{self.token}/{endpoint}",
            json=payload if files is None else None,
            data=payload if files is not None else None,
            files=files,
            timeout=_TELEGRAM_TIMEOUT,
            follow_redirects=False,
        )
        if download and response.status_code == httpx.codes.OK:
            return response.content
        try:
            body = response.json()
        except ValueError:
            response.raise_for_status()
            raise
        if isinstance(body, dict) and body.get("ok") is False:
            code, description = body.get("error_code"), body.get("description")
            if isinstance(code, int) and isinstance(description, str):
                raise _TelegramApiError(code, description)
        response.raise_for_status()
        if (
            not download
            and isinstance(body, dict)
            and body.get("ok") is True
            and isinstance(result := body.get("result"), result_type)
        ):
            return result
        raise ValueError(_INVALID_RESPONSE)

    def _get_file(self, file_id: str) -> str:
        file_info = self._request("getFile", {"file_id": file_id})
        remote_path = file_info.get("file_path")
        if not isinstance(remote_path, str) or not remote_path:
            return self._error_json("File path not available")
        returned_file_id = file_info.get("file_id")
        if not isinstance(returned_file_id, str) or not returned_file_id.strip():
            return self._error_json(_INVALID_RESPONSE)
        # Escape dot segments too, so URL normalization cannot remove the bot prefix.
        quoted_path = "/".join(
            part.replace(".", "%2E") if part in {".", ".."} else quote(part, safe="") for part in remote_path.split("/")
        )
        file_content = self._request(quoted_path, download=True)
        result: dict[str, Any] = {
            "status": "success",
            "file_id": returned_file_id,
            "file_size": file_info.get("file_size"),
        }
        if self.save_downloads and self.output_directory is not None:
            local_path = _save_download(self.output_directory, remote_path, file_content)
            result["saved_filename"] = local_path.name
            result["local_path"] = str(local_path)
        else:
            result["content_base64"] = base64.b64encode(file_content).decode("utf-8")
        return json.dumps(result)

    @tool
    def telegram_read(
        self,
        action: _TelegramReadAction,
        file_id: str | None = None,
    ) -> str:
        """Read Telegram chat metadata or fetch a file (base64 or operator-configured download).

        - `get_chat`: chat info
        - `get_file`: `file_id`
        """
        if action not in self._read_actions:
            return self._error_json(f"Action '{action}' is disabled.")
        try:
            if action == "get_chat":
                chat = self._request("getChat", {"chat_id": self._chat_id})
                return json.dumps(
                    {
                        "status": "success",
                        "id": chat["id"],
                        "type": chat["type"],
                        **{
                            key: chat.get(key)
                            for key in ("title", "username", "first_name", "last_name", "description")
                        },
                    },
                )
            if not file_id or not file_id.strip():
                return self._error_json("`file_id` is required for action 'get_file'.")
            return self._get_file(file_id.strip())
        except _MissingChatIDError:
            raise
        except Exception as exc:
            return self._exception_json(exc)

    @tool
    def telegram_send(
        self,
        action: _TelegramSendAction,
        message: str | None = None,
        media_base64: str | None = None,
        filename: str | None = None,
        caption: str | None = None,
        title: str | None = None,
    ) -> str:
        """Send to the configured Telegram chat.

        - `message`: `message`
        - `photo`: base64 `media_base64` (`caption`)
        - `video`: base64 `media_base64` (`caption`)
        - `animation`: base64 `media_base64` (`caption`)
        - `document`: base64 `media_base64`, `filename` (`caption`)
        - `audio`: base64 `media_base64` (`caption`, `title`)
        - `sticker`: base64 `media_base64`
        """
        if action not in self._send_actions:
            return self._error_json(f"Action '{action}' is disabled.")
        try:
            if action == "message":
                if message is None:
                    return self._error_json("`message` is required for action 'message'.")
                result = self._request("sendMessage", {"chat_id": self._chat_id, "text": message})
            else:
                media = _decode_media(media_base64, action=action)
                if isinstance(media, str):
                    return self._error_json(media)
                safe_name = (
                    PurePosixPath((filename or "").replace("\\", "/")).name.strip() if action == "document" else action
                )
                if not safe_name:
                    return self._error_json("`filename` is required for action 'document'.")
                data = {"chat_id": self._chat_id}
                if action != "sticker" and caption is not None:
                    data["caption"] = caption
                if action == "audio" and title is not None:
                    data["title"] = title
                result = self._request(f"send{action.title()}", data, files={action: (safe_name, media)})
            return (
                json.dumps({"status": "success", "message_id": result["message_id"]})
                if _is_message_result(result)
                else self._error_json(_INVALID_RESPONSE)
            )
        except _MissingChatIDError:
            raise
        except Exception as exc:
            return self._exception_json(exc)

    @tool
    def telegram_manage(
        self,
        action: _TelegramManageAction,
        message_id: int,
        text: str | None = None,
        emoji: str | None = None,
        disable_notification: bool = False,
    ) -> str:
        """Manage a message (`message_id`) in the configured Telegram chat.

        - `edit`: `text`
        - `delete`: delete message
        - `react`: `emoji`
        - `pin`: pin (`disable_notification`)
        """
        if action not in self._manage_actions:
            return self._error_json(f"Action '{action}' is disabled.")
        try:
            if action == "edit" and text is None:
                return self._error_json("`text` is required for action 'edit'.")
            if action == "react" and (not emoji or not emoji.strip()):
                return self._error_json("`emoji` is required for action 'react'.")
            payload: dict[str, Any] = {"chat_id": self._chat_id, "message_id": message_id}
            result: dict[str, Any] = {"status": "success"}
            if action == "edit":
                edited = self._request("editMessageText", payload | {"text": text}, result_type=(dict, bool))
                acknowledged = edited is True or _is_message_result(edited)
                result["message_id"] = message_id
            elif action == "delete":
                acknowledged = self._request("deleteMessage", payload, result_type=bool)
                result["deleted"] = True
            elif action == "react":
                payload["reaction"] = [{"type": "emoji", "emoji": emoji}]
                acknowledged = self._request("setMessageReaction", payload, result_type=bool)
                result.update(message_id=message_id, emoji=emoji)
            else:
                payload["disable_notification"] = disable_notification
                acknowledged = self._request("pinChatMessage", payload, result_type=bool)
                result.update(pinned=True, message_id=message_id)
            return json.dumps(result) if acknowledged is True else self._error_json(_INVALID_RESPONSE)
        except _MissingChatIDError:
            raise
        except Exception as exc:
            return self._exception_json(exc)


@register_tool_with_metadata(
    name="telegram",
    file_access=ToolFileAccess.NONE,
    display_name="Telegram",
    description="Send messages and media, manage messages, and read chat details via a Telegram bot",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="SiTelegram",
    icon_color="text-blue-500",  # Telegram blue
    config_fields=[
        ConfigField(
            name="chat_id",
            env=("TELEGRAM_CHAT_ID",),
            label="Chat ID",
            type="text",
            required=True,
        ),
        ConfigField(
            name="token",
            env=("TELEGRAM_TOKEN",),
            label="Token",
            type="password",
            required=False,
            default=None,
        ),
        ConfigField(
            name="output_directory",
            label="Output Directory",
            type="text",
            required=False,
            default=None,
            description="Directory where downloaded Telegram files are saved when save_downloads is enabled",
        ),
        bool_config_field("save_downloads", "Save Downloads", default=False),
        bool_config_field("enable_send_message", "Enable Send Message"),
        bool_config_field("enable_send_photo", "Enable Send Photo", default=False),
        bool_config_field("enable_send_document", "Enable Send Document", default=False),
        bool_config_field("enable_send_video", "Enable Send Video", default=False),
        bool_config_field("enable_send_audio", "Enable Send Audio", default=False),
        bool_config_field("enable_send_animation", "Enable Send Animation", default=False),
        bool_config_field("enable_send_sticker", "Enable Send Sticker", default=False),
        bool_config_field("enable_edit_message", "Enable Edit Message", default=False),
        bool_config_field("enable_delete_message", "Enable Delete Message", default=False),
        bool_config_field("enable_react_with_emoji", "Enable React With Emoji", default=False),
        bool_config_field("enable_pin_message", "Enable Pin Message", default=False),
        bool_config_field("enable_get_chat", "Enable Get Chat", default=False),
        bool_config_field("enable_get_file", "Enable Get File", default=False),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=[],  # httpx already included in main dependencies
    docs_url="https://docs.mindroom.chat/tools/messaging-and-social/#telegram",
    function_names=("telegram_manage", "telegram_read", "telegram_send"),
    action_scoped_grants=("telegram_manage", "telegram_read", "telegram_send"),
)
def telegram_tools() -> type[_TelegramTools]:
    """Return Telegram tools for sending messages."""
    return _TelegramTools
