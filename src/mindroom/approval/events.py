"""What an approval card's prepared payload lets a reviewer see."""

from __future__ import annotations

import json
from base64 import b64decode
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from mindroom.constants import RETAINED_MEDIA_MAX_BYTES
from mindroom.matrix.large_messages import sidecar_upload_is_usable
from mindroom.matrix.media import decrypt_media_bytes, download_mxc_bytes

if TYPE_CHECKING:
    from collections.abc import Mapping

    import nio

__all__ = ["ApprovalArgumentsSidecar", "approval_argument_evidence", "card_approvable"]


@dataclass(frozen=True, slots=True)
class ApprovalArgumentsSidecar:
    """The complete arguments were delivered as a Matrix media object."""

    url: str
    info: dict[str, Any] = field(repr=False)
    encrypted: bool

    async def read(self, client: nio.AsyncClient) -> dict[str, Any] | None:
        """Read the validated sidecar without propagating transport or decode details."""
        size = self.info["size"]
        try:
            # Cap the download before buffering it, not after nio has read the whole response.
            body = await download_mxc_bytes(client, self.url, max_bytes=size)
            if body is None or len(body) != size:
                return None
            if self.encrypted:
                body = decrypt_media_bytes(
                    body,
                    key=self.info["key"]["k"],
                    sha256=self.info["hashes"]["sha256"],
                    iv=self.info["iv"],
                )
            elif not _plaintext_hash_matches(body, self.info):
                return None
            arguments = json.loads(body)
        except Exception:
            # The caller reports a generic failure after checking it may still see the card.
            return None
        return arguments if isinstance(arguments, dict) else None


def _plaintext_hash_matches(body: bytes, info: dict[str, Any]) -> bool:
    """Legacy sidecars did not require a hash; verify one whenever recorded."""
    hashes = info.get("hashes", {})
    if not isinstance(hashes, dict):
        return False
    for field_info in (hashes, info):
        if "sha256" in field_info:
            recorded = field_info["sha256"]
            digest = sha256(body)
            if (
                recorded != digest.hexdigest()
                and b64decode(
                    recorded + "=" * (-len(recorded) % 4),
                    altchars=b"-_",
                    validate=True,
                )
                != digest.digest()
            ):
                return False
    return True


def card_approvable(content: Mapping[str, Any]) -> bool:
    """Return whether an approval of a prepared card can be honored: a reviewer can see every argument.

    The journal stores this when the card is reserved, so a click never reads the card's payload to decide.
    """
    return approval_argument_evidence(content) is not None


def approval_argument_evidence(content: Mapping[str, Any]) -> dict[str, Any] | ApprovalArgumentsSidecar | None:
    """Find complete argument evidence in the prepared card; inline evidence is borrowed, not copied."""
    if content.get("approvable", True) is not True:
        return None
    arguments = content.get("arguments")
    if not content.get("arguments_truncated") and isinstance(arguments, dict):
        return arguments
    full_arguments = content.get("full_arguments")
    if isinstance(full_arguments, dict) and full_arguments:
        return full_arguments
    encrypted_file = content.get("full_arguments_file")
    if isinstance(encrypted_file, dict):
        sidecar = _sidecar(encrypted_file.get("url"), encrypted_file, encrypted=True)
        if sidecar is not None:
            return sidecar
    # LEGACY_COMPAT: Approval cards whose oversized arguments sit in a plaintext sidecar.
    # Legacy format: `full_arguments_url` plus `full_arguments_info`, written for cards in unencrypted rooms.
    # Last legacy release: v2026.10.727; replacement: the next release always writes an encrypted `full_arguments_file`.
    # Handling: such a card remains readable and approvable when its plaintext sidecar is usable.
    # Coverage: tests/test_tool_approval.py::test_card_approvable_reads_sidecar_full_arguments_availability.
    return _sidecar(content.get("full_arguments_url"), content.get("full_arguments_info"), encrypted=False)


def _sidecar(url: object, info: object, *, encrypted: bool) -> ApprovalArgumentsSidecar | None:
    if (
        isinstance(url, str)
        and url.startswith("mxc://")
        and isinstance(info, dict)
        and sidecar_upload_is_usable(url, info, room_encrypted=encrypted)
        and 0 < info["size"] <= RETAINED_MEDIA_MAX_BYTES
    ):
        return ApprovalArgumentsSidecar(url, info, encrypted)
    return None
