"""Matrix-attached local desktop worker."""

__all__ = ["DESKTOP_PAIRING_GUIDANCE", "DESKTOP_REQUESTER_PAIRING_GUIDANCE", "DESKTOP_REQUESTER_REPAIR_GUIDANCE"]

DESKTOP_PAIRING_GUIDANCE = (
    "To pair, click Give Mac Access (screen-share icon) in the room header of MindRoom Chat for macOS, "
    "or send a bare `/desktop` there. Otherwise, send `/desktop setup` in a private room with only you and this agent."
)
DESKTOP_REQUESTER_PAIRING_GUIDANCE = f"Ask the requester to pair. {DESKTOP_PAIRING_GUIDANCE}"
DESKTOP_REQUESTER_REPAIR_GUIDANCE = (
    "Ask an administrator to repair the stored Desktop roster before pairing or using it."
)
