"""Stable Matrix account identifiers shared with the desktop app."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from typing import TypeGuard
from urllib.parse import quote, unquote, urlsplit

import idna

__all__ = ["desktop_account_key", "is_desktop_account_key", "normalize_homeserver_url"]

_ACCOUNT_KEY = re.compile(r"[0-9a-f]{64}")
_DEFAULT_PORTS = {"http": 80, "https": 443}
# Match the WHATWG path encode set; existing percent escapes keep their exact spelling.
_PATH_SAFE = "!$%&'()*+,-./:;=@[]_|~"
_FORBIDDEN_HOST_CHARS = "#%/:<>?@[\\]^|\x7f"


def _ipv4_number(part: str) -> int | None:
    if re.fullmatch(r"0x[0-9a-f]*", part):
        return int(part[2:] or "0", 16)
    if re.fullmatch(r"0[0-7]+", part):
        return int(part, 8)
    if re.fullmatch(r"0|[1-9][0-9]*", part):
        return int(part)
    return None


def _normalize_domain(hostname: str) -> str:
    # WHATWG uses non-transitional UTS #46 (e.g. ß is not mapped to ss).
    domain = idna.uts46_remap(unquote(hostname, errors="strict"), std3_rules=False)
    if not domain or any(ord(char) <= 0x20 or char in _FORBIDDEN_HOST_CHARS for char in domain):
        msg = "Invalid desktop homeserver hostname."
        raise ValueError(msg)
    parts = domain.removesuffix(".").split(".")
    last = parts[-1]
    if not re.fullmatch(r"[0-9]+", last) and _ipv4_number(last) is None:
        # UTS #46, unlike strict IDNA2008, allows labels such as emoji on the web.
        return ".".join(
            label if label.isascii() else "xn--" + label.encode("punycode").decode("ascii")
            for label in domain.split(".")
        )
    # HTTP(S) also accepts short, octal, and hexadecimal IPv4 spellings.
    numbers = [_ipv4_number(part) for part in parts]
    if len(numbers) <= 4 and all(number is not None for number in numbers):
        address = [number for number in numbers if number is not None]
        if all(number <= 255 for number in address[:-1]) and address[-1] < 256 ** (5 - len(address)):
            combined = sum(number << (8 * (3 - index)) for index, number in enumerate(address[:-1]))
            return str(ipaddress.IPv4Address(combined + address[-1]))
    msg = "Invalid desktop homeserver IPv4 address."
    raise ValueError(msg)


def _normalize_path(path: str) -> str:
    segments: list[str] = []
    for segment in path.split("/")[1:]:
        # Only dot segments are decoded. Escaped slashes, other escapes, and path case are significant.
        dot = segment.lower().replace("%2e", ".")
        if dot == "..":
            if segments:
                segments.pop()
        elif dot != ".":
            segments.append(segment)
    return quote(("/" + "/".join(segments)).rstrip("/"), safe=_PATH_SAFE)


def normalize_homeserver_url(homeserver: str) -> str:
    """Normalize an absolute HTTP(S) URL like Chat's WHATWG origin and path."""
    try:
        # HTTP(S) treats backslashes as path separators. Query and fragment are discarded below.
        parsed = urlsplit(homeserver.strip().replace("\\", "/"))
        port = parsed.port
    except ValueError as exc:
        msg = "Invalid desktop homeserver URL."
        raise ValueError(msg) from exc
    scheme, hostname = parsed.scheme.lower(), parsed.hostname
    if scheme not in _DEFAULT_PORTS or not hostname or parsed.username is not None or parsed.password is not None:
        msg = "Desktop homeserver must be an HTTP(S) URL without credentials."
        raise ValueError(msg)
    if parsed.netloc.startswith("["):
        suffix = parsed.netloc.partition("]")[2]
        if "%" in hostname or (suffix and not suffix.startswith(":")):
            msg = "Invalid desktop homeserver IPv6 address."
            raise ValueError(msg)
        netloc = f"[{ipaddress.IPv6Address(hostname).compressed}]"
    else:
        netloc = _normalize_domain(hostname)
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{netloc}:{port}"
    return f"{scheme}://{netloc}{_normalize_path(parsed.path)}"


def desktop_account_key(homeserver: str, user_id: str) -> str:
    """Hash the canonical UTF-8 JSON account identity used on the native wire."""
    normalized = normalize_homeserver_url(homeserver)
    if not user_id or user_id != user_id.strip():
        msg = "Desktop user_id must be non-empty and have no surrounding whitespace."
        raise ValueError(msg)
    payload = json.dumps([normalized, user_id], ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def is_desktop_account_key(value: object) -> TypeGuard[str]:
    """Check the exact lowercase hex syntax before using keys as slot names."""
    return isinstance(value, str) and _ACCOUNT_KEY.fullmatch(value) is not None
