"""Check the repository's locked dependencies against the SPDX license policy."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import tempfile
import time
import tomllib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCKFILES = (
    "uv.lock",
    "saas-platform/platform-backend/uv.lock",
    "frontend/bun.lock",
    "saas-platform/platform-frontend/bun.lock",
)
CACHE_SCHEMA = 3  # Older entries were not identity-checked.
type RegistryMetadata = dict[str, object]
type Cache = dict[str, RegistryMetadata]
METADATA_FIELDS = {"pypi": ("license_expression", "license", "classifiers"), "npm": ("license", "licenses")}

# Exceptions are tied to reviewed declarations, not release numbers.
ALLOWLIST: dict[tuple[str, str], str] = {
    ("pypi", "docutils"): "(BSD) AND (GPL) AND (Public-Domain)",  # GPL covers the rst.el editor mode.
    # The bootloader exception permits distribution of frozen applications under their own licenses.
    ("pypi", "pyinstaller"): "GPL-2.0-or-later WITH Bootloader-exception",
    # The runtime hooks shipped in executables are Apache-2.0; GPL covers the build-time collection.
    ("pypi", "pyinstaller-hooks-contrib"): "(Apache-2.0) AND (GPL-2.0)",
    # SciPy is BSD; its bundled GCC runtime libraries carry the GCC runtime exception.
    ("pypi", "scipy"): "(BSD) AND (BSD-3-Clause) AND (BSD-3-Clause-Open-MPI) AND "
    "(GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later)",
}

VERSION = r"(?:(?:,? (?:version |v)?)(?P<version>\d+(?:\.\d+)*))?"
LATER = r"(?: \(or later\)| or (?:any )?later(?: version)?\b)"
LEGACY_NAMES = {
    "Apache-2.0": r"apache(?: (?:software )?license,?)?(?: version)? ?2(?:\.0)?(?: license)?|apache (?:software )?license",
    "BSD-2-Clause": r"2-clause bsd(?: license)?|bsd 2-clause(?: license)?",
    "BSD-3-Clause": r"3-clause bsd(?: license)?|bsd 3-clause(?: license)?",
    "BSD": r"bsd license",
    "MIT": r"(?:the )?mit license(?: \(mit\))?",
    "ISC": r"(?:isc|internet systems consortium) license(?: \(iscl\))?",
    "MPL-2.0": r"mozilla public license 2\.0(?: \(mpl 2\.0\))?",
    "PSF-2.0": r"psfl?|python software foundation license",
    "Unlicense": r"the unlicense(?: \(unlicense\))?",
    "HPND": r"historical permission notice and disclaimer(?: \(hpnd\))?",
    "BaKoMa-Fonts-Licence": r"bakoma fonts licen[cs]e",
    "Public-Domain": r"public domain",
    "Commons-Clause": r"commons clause",
    "OSL": rf"open software license{VERSION}",
    "CPAL": rf"common public attribution license{VERSION}",
    "RSAL": rf"redis source available license{VERSION}",
    "Elastic": rf"elastic license{VERSION}",
    "FSL": rf"functional source license{VERSION}",
    "PolyForm": rf"polyform (?:non[ -]?commercial|small[ -]business|strict|shield){VERSION}",
    "LicenseRef-Proprietary": r"other/proprietary license",
    "LicenseRef-NVIDIA-Proprietary": r"nvidia proprietary software",
    "LGPL": rf"(?:gnu )?(?:library or lesser |lesser |library )general public license{VERSION}(?: \(lgplv?(?P<short>[\d.]*)\))?",
    "AGPL": rf"(?:gnu )?affero(?: general public license)?{VERSION}(?: \(agplv?(?P<short>[\d.]*)\))?",
    "GPL": rf"(?:gnu )?general public license{VERSION}(?: \(gplv?(?P<short>[\d.]*)\))?",
    "SSPL": rf"server[- ]side public license{VERSION}(?: \(sspl\))?",
    "BUSL": rf"business source license{VERSION}(?: \((?:bu|b)sl[\d. -]*\))?",
    "BSL-1.0": r"boost software license(?: ?-? ?version 1\.0| 1\.0)?",
    "BSL": rf"bsl{VERSION}",
}
ALIASES = tuple(
    (re.compile(rf"(?<![\w.:/-])(?:{pattern})(?![\w:/-])", re.IGNORECASE | re.ASCII), name)
    for name, pattern in LEGACY_NAMES.items()
)
BOOTLOADER = re.compile(
    r"GPLv2-or-later with a special exception which allows to use PyInstaller to build and distribute "
    r"non-free programs \(including commercial ones\)",
    re.IGNORECASE,
)
DISALLOWED, UNVERIFIED, ALLOWED = -1, 0, 1
PLACEHOLDERS = {"UNKNOWN", "NONE", "N/A", "NULL", "OTHER", "UNSPECIFIED", "SEE-LICENSE", "CUSTOM", "UNLICENSED"}
UNVERIFIED_NAMES = {"COMMERCIAL", "PROPRIETARY", "CLOSED", "PRIVATE"}
# An unknown addendum can add restrictions even to a permissive base.
ALLOWED_EXCEPTIONS = frozenset(
    """
    LLVM-exception Swift-exception Autoconf-exception-2.0 Autoconf-exception-3.0 Bison-exception-2.2
    Font-exception-2.0 Libtool-exception OpenSSL-exception Universal-FOSS-exception-1.0 Classpath-exception-2.0
    GCC-exception-2.0 GCC-exception-3.1 Bootloader-exception 389-exception Asterisk-exception FLTK-exception
    Freertos-exception-2.0 GNAT-exception Qt-GPL-exception-1.0 Qt-LGPL-exception-1.1 Qwt-exception-1.0
    SHL-2.0 SHL-2.1 WxWindows-exception-3.1 eCos-exception-2.0 mif-exception u-boot-exception-2.0
    Fawkes-Runtime-exception
""".upper().split(),
)
PRECEDENCE = {"OR": 1, "AND": 2}
OPERATOR = r"(?:AND|OR|WITH)\b"
HEADER_PREFIX = r"(?:license|spdx-license-identifier):[ \t]*"
HEADER = re.compile(rf"(?im)^[ \t]*{HEADER_PREFIX}([^\n]*(?:\n[ \t]*{OPERATOR}[^\n]*)*)")
BSD_TEXT = re.compile(
    r"(?im)^\s*(?:copyright [^\n]+(?:\s+all rights reserved\.)?\s+redistribution and use in source and binary forms|"
    r"BSD license \(see license\.[a-z]+ for details\), copyright)",
)
MIT_TEXT = re.compile(r"(?is)^(?:MIT\s+)?(?:copyright .{1,400}?\s+)?permission is hereby granted, free of charge")
TOKENS = re.compile(r"[()]|[^\s()]+")
IDENTIFIER = re.compile(r"(?ai)(?:DocumentRef-[a-z0-9.-]+:LicenseRef-[a-z0-9.-]+|[a-z0-9][a-z0-9.-]*)\+?")
DENIED = re.compile(
    r"(?:A?GPL|SSPL|OSL|CPAL|BUSL|BSL|Commons-Clause|Elastic|PolyForm|FSL|RSAL)(?:[-.].*|V.*)?",
    re.IGNORECASE,
)
NPM_NAME = re.compile(r"(?:@[a-z0-9_~][a-z0-9_~.-]*/)?[a-z0-9_~][a-z0-9_~.-]*", re.IGNORECASE | re.ASCII)
NPM_VERSION = re.compile(r"\d+\.\d+\.\d+(?:-[a-z0-9.-]+)?(?:\+[a-z0-9.-]+)?", re.IGNORECASE | re.ASCII)
PYPI_REGISTRY = re.compile(r"https://pypi\.org(?::443)?(?:/simple)?/?", re.IGNORECASE | re.ASCII)
PYPI_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
PYPI_VERSION = re.compile(r"v?\d[a-z0-9.!+_-]*", re.IGNORECASE | re.ASCII)
# Protect whole JSON strings before matching comments; then remove trailing commas the same way.
JSON_STRING = r'"(?:[^"\\]|\\.)*"'
JSONC_COMMENTS = re.compile(rf"{JSON_STRING}|//[^\r\n]*|/\*[\s\S]*?\*/")
JSONC_COMMAS = re.compile(rf"{JSON_STRING}|,(?=\s*[}}\]])")


class Package(NamedTuple):
    """A normalized registry release or an unsupported source."""

    ecosystem: str
    name: str
    version: str
    source_issue: str = ""

    @property
    def key(self) -> str:
        """Return the cache and diagnostic identifier."""
        return f"{self.ecosystem}:{self.name}@{self.version or '(unresolved)'}"


type References = dict[Package, set[Path]]


def _local_path(value: str, lockfile: Path) -> bool:
    base = lockfile.parent.resolve()
    # An explicitly supplied external lockfile has no repository context here.
    root = REPO_ROOT if base.is_relative_to(REPO_ROOT) else base
    return (base / value).resolve().is_relative_to(root)


def _normalize_pypi_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _uv_packages(text: str, path: Path) -> Iterator[Package]:
    for entry in tomllib.loads(text)["package"]:
        source = entry["source"]
        kind = next(iter(source), "unknown")
        if len(source) == 1 and kind in {"editable", "directory", "virtual"} and _local_path(source[kind], path):
            continue
        name = _normalize_pypi_name(entry["name"])
        version = entry.get("version", "")
        if not PYPI_NAME.fullmatch(name):
            msg = "invalid PyPI package name"
            raise ValueError(msg)
        if not PYPI_VERSION.fullmatch(version):
            version = ""
        if len(source) != 1 or not PYPI_REGISTRY.fullmatch(source.get("registry", "")):
            issue = f"unsupported uv source ({kind})"
        else:
            issue = "" if version else "missing or invalid PyPI version"
        yield Package("pypi", name, version, issue)


def _bun_packages(text: str, path: Path) -> Iterator[Package]:
    stripped = JSONC_COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else " ", text)
    data = json.loads(JSONC_COMMAS.sub(lambda m: m[0] if m[0].startswith('"') else "", stripped))
    for alias, entry in data["packages"].items():
        if not isinstance(entry, list):
            msg = "expected a Bun package array"
            raise TypeError(msg)
        resolved = entry[0]
        name, sep, version = resolved.rpartition("@")
        if resolved.startswith("workspace:") or (sep and version.startswith("workspace:")):
            workspace = (resolved if resolved.startswith("workspace:") else version).removeprefix("workspace:")
            if ":" not in workspace and _local_path(workspace, path):
                continue
        if not NPM_NAME.fullmatch(name):
            name, version = alias, ""
        issue = ""
        if not NPM_VERSION.fullmatch(version):
            version, issue = "", "unsupported Bun source"
        elif len(entry) > 1 and entry[1]:
            issue = "unsupported Bun tarball override"
        yield Package("npm", name.lower(), version, issue)


def _read_lockfile(path: Path) -> Iterator[Package]:
    reader = {"uv.lock": _uv_packages, "bun.lock": _bun_packages}.get(path.name)
    if reader is None:
        msg = "expected a uv.lock or bun.lock"
        raise ValueError(msg)
    return reader(path.read_text(encoding="utf-8"), path)


def _legacy_id(name: str, match: re.Match[str]) -> str:
    version = match.groupdict().get("version") or match.groupdict().get("short")
    if not version:
        return name
    return f"{name}-{version if '.' in version else version + '.0'}"


def _normalize(text: str) -> str:
    text = " ".join(text.split())
    if BOOTLOADER.fullmatch(text):
        return "GPL-2.0-or-later WITH Bootloader-exception"
    for pattern, name in ALIASES:
        text = pattern.sub(lambda match, name=name: _legacy_id(name, match), text)
    # Legacy “GPLv2 or later” is one declaration, not a choice of GPL or an ID named “later”.
    return re.sub(rf"\b((?:a?gpl|lgpl)(?:v|-)?[\d.]*){LATER}", r"\1-or-later", text, flags=re.IGNORECASE)


def _family(token: str) -> str:
    return re.split(r"-(?=\d)|V(?=\d)", token.upper().removesuffix("+"), maxsplit=1)[0]


def _classify(token: str) -> int:
    identifier = token.removesuffix("+").rsplit(":", 1)[-1]
    name = identifier.removeprefix("LICENSEREF-")
    # BSL-1.0 is the permissive Boost Software License, not the Business Source License.
    if identifier in PLACEHOLDERS or (name != "BSL-1.0" and DENIED.fullmatch(name)):
        return DISALLOWED
    if identifier in UNVERIFIED_NAMES or identifier.startswith(("LICENSEREF-", "DOCUMENTREF-")):
        return UNVERIFIED
    return ALLOWED


def _identifier(token: str) -> bool:
    return token in PLACEHOLDERS or (
        token.removesuffix("+") not in {"AND", "OR", "WITH"} and IDENTIFIER.fullmatch(token) is not None
    )


def _parse(tokens: deque[str], families: set[str] | None, minimum: int = 1) -> int:
    base = tokens.popleft()
    if base == "(":
        result = _parse(tokens, families)
        if tokens.popleft() != ")":
            raise ValueError
    elif _identifier(base):
        if families is not None:
            families.add(_family(base))
        result = _classify(base)
        if tokens and tokens[0] == "WITH":
            tokens.popleft()
            exception = tokens.popleft()
            if exception.endswith("+") or not _identifier(exception):
                raise ValueError
            if exception not in ALLOWED_EXCEPTIONS:
                result = DISALLOWED
    else:
        raise ValueError
    # Consume both operands. Only a confirmed allowed OR branch can rescue a denied one.
    while tokens and (precedence := PRECEDENCE.get(tokens[0], 0)) >= minimum:
        operator = tokens.popleft()
        right = _parse(tokens, families, precedence + 1)
        result = ALLOWED if operator == "OR" and ALLOWED in (result, right) else min(result, right)
    return result


def _evaluate(text: str, families: set[str] | None = None) -> bool | None:
    if text.isascii():
        tokens = deque(TOKENS.findall(text.upper()))
        with suppress(ValueError, IndexError, RecursionError):
            result = _parse(tokens, families)
            if not tokens:
                return result >= UNVERIFIED
    return None  # Malformed, not merely prohibited.


def license_allowed(expression: str) -> bool:
    """Parse the whole expression before accepting any permitted branch."""
    return _evaluate(_normalize(expression)) is True


def _combined(terms: list[str]) -> str:
    unique = list(dict.fromkeys(terms))
    if len(unique) <= 1:
        return next(iter(unique), "")
    # Don't let surrounding parentheses accidentally repair an invalid declaration.
    if invalid := next((term for term in unique if _evaluate(term) is None), None):
        return invalid
    return " AND ".join(f"({term})" for term in unique)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _legacy_declarations(text: str) -> list[str]:
    if not text or text.lower() in {"unknown", "dual license", "n/a"}:
        return []
    # Try the whole declaration first, including expressions wrapped across lines.
    declaration = _normalize(re.sub(rf"(?i)^{HEADER_PREFIX}", "", text))
    if _evaluate(declaration) is not None:
        return [declaration]

    first, _, body = text.partition("\n")
    heading = _normalize(first)
    headers = [_normalize(match[1]) for match in HEADER.finditer(text) if match[1].strip()]
    if re.match(rf"(?i)(?:\(|\S+ {OPERATOR})", heading) or re.match(rf"(?i)\s*(?:\(|{OPERATOR})", body):
        return [declaration]  # Don't discard part of an apparent expression.
    # Read recognizable titles and boilerplate, not incidental GPL mentions in their prose.
    first_token = heading.partition(" ")[0].rstrip(",").upper()
    named_heading = IDENTIFIER.fullmatch(heading) and heading != first.strip()
    if (first_token and _classify(first_token) == DISALLOWED) or (body and named_heading):
        declaration = heading
    elif BSD_TEXT.search(text):
        declaration = "BSD"
    elif MIT_TEXT.match(text) or MIT_TEXT.match(heading):
        declaration = "MIT"
    elif headers and (HEADER.match(text) or len(first.split()) >= 3):
        return headers  # A prose preamble before a bundle's component license headers.
    return [declaration, *headers]


def _pypi_license(info: RegistryMetadata) -> str:
    if expression := _text(info.get("license_expression")):
        return expression
    legacy = _text(info.get("license"))
    terms = _legacy_declarations(legacy)
    families: set[str] = set()
    for term in terms:
        _evaluate(term, families)
    if isinstance(classifiers := info.get("classifiers"), list):
        for classifier in classifiers:
            if isinstance(classifier, str) and classifier.startswith("License :: "):
                term = _normalize(classifier.rsplit(" :: ", 1)[-1])
                if term and term not in {"OSI Approved", "DFSG approved"} and _family(term) not in families:
                    terms.append(term)
    # A legacy missing-field marker can defer to actual classifiers, but can't grant permission itself.
    return _combined(terms) or (legacy if legacy.upper() in PLACEHOLDERS else "")


def _npm_license(info: RegistryMetadata) -> str:
    license_value = info.get("license")
    if direct := _text(license_value.get("type") if isinstance(license_value, dict) else license_value):
        return _normalize(direct)
    # npm's deprecated licenses array does not specify alternatives; conservatively combine with AND.
    if not isinstance(licenses := info.get("licenses"), list):
        return ""
    terms = [_text(item.get("type")) for item in licenses if isinstance(item, dict)]
    return _combined([_normalize(term) for term in terms if term])


def _retry_delay(header: str) -> float:
    if header.isdecimal():
        return float(header)
    try:
        return max(0.0, (parsedate_to_datetime(header) - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 0.0


def _registry_metadata(data: object, package: Package) -> RegistryMetadata:
    pypi = package.ecosystem == "pypi"
    if not isinstance(data, dict) or "error" in data:
        msg = "unexpected registry metadata response"
        raise ValueError(msg)
    info = data.get("info") if pypi else data
    if not isinstance(info, dict) or "error" in info:
        msg = "unexpected registry metadata response"
        raise ValueError(msg)

    name, version = info.get("name"), info.get("version")
    normalize_name = _normalize_pypi_name if pypi else str.lower
    if (
        not isinstance(name, str)
        or normalize_name(name) != package.name
        or not isinstance(version, str)
        or (version.strip() if pypi else version) != package.version
    ):
        msg = f"registry response identity does not match {package.key} (name={name!r}, version={version!r})"
        raise ValueError(msg)
    return {field: info[field] for field in METADATA_FIELDS[package.ecosystem] if field in info}


def fetch_metadata(package: Package) -> RegistryMetadata:
    """Fetch only the raw license fields for a pinned registry release."""
    name, version = quote(package.name, safe="@"), quote(package.version, safe="")
    pypi = package.ecosystem == "pypi"
    url = f"https://pypi.org/pypi/{name}/{version}/json" if pypi else f"https://registry.npmjs.org/{name}/{version}"
    request = Request(  # noqa: S310 -- URL is built from fixed HTTPS registry origins.
        url,
        headers={"User-Agent": "mindroom-dependency-license-check/1.0", "Accept": "application/json"},
    )
    for attempt in range(4):
        delay = 0.5 * 2**attempt
        try:
            with urlopen(request, timeout=15) as response:  # noqa: S310
                data = json.load(response)
            return _registry_metadata(data, package)
        except HTTPError as exc:
            delay = max(delay, _retry_delay(exc.headers.get("Retry-After", "")))
            if attempt == 3 or (exc.code != 429 and not 500 <= exc.code < 600) or delay > 60:
                raise
        except (OSError, http.client.HTTPException, ValueError):
            if attempt == 3:
                raise
        time.sleep(delay)
    msg = "registry retry limit reached"
    raise RuntimeError(msg)


def _read_cache(path: Path) -> Cache:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == CACHE_SCHEMA and isinstance(data.get("entries"), dict):
            return {key: value for key, value in data["entries"].items() if isinstance(value, dict)}
    except (OSError, ValueError):
        pass  # An unavailable or obsolete cache is a miss, not permission to skip a lookup.
    return {}


def _write_cache(path: Path, entries: Cache) -> None:
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            json.dump({"schema": CACHE_SCHEMA, "entries": entries}, tmp, sort_keys=True)
        temporary.replace(path)
    except OSError as exc:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
        print(f"Warning: could not write metadata cache: {exc}", file=sys.stderr)


def _collect(paths: list[Path]) -> tuple[References, list[str]]:
    references: References = {}
    errors = []
    for path in paths:
        try:
            for package in _read_lockfile(path):
                references.setdefault(package, set()).add(path)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            errors.append(f"{path}: invalid lockfile: {exc}")
    return references, errors


def _resolve(references: References, cache: Cache) -> tuple[Cache, dict[Package, str], int]:
    releases = [package for package in references if not package.source_issue]
    entries = {package.key: cache[package.key] for package in releases if package.key in cache}
    errors = {}
    with ThreadPoolExecutor(max_workers=20) as executor:
        pending = {
            package: executor.submit(fetch_metadata, package) for package in releases if package.key not in entries
        }
        for package, future in pending.items():
            try:
                entries[package.key] = future.result()
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
                errors[package] = f"registry lookup failed: {exc}"
    return entries, errors, len(pending)


def _check_policy(
    references: References,
    entries: Cache,
    lookup_errors: dict[Package, str],
) -> tuple[list[str], list[Package], int]:
    errors, exceptions, undeclared = [], [], 0
    for package, paths in sorted(references.items()):
        issue = package.source_issue or lookup_errors.get(package)
        expression = ""
        if not issue:
            extract = _pypi_license if package.ecosystem == "pypi" else _npm_license
            expression = _normalize(extract(entries[package.key]))
            if not expression:
                undeclared += 1
                continue
            allowed = _evaluate(expression)
            if allowed:
                continue
            reviewed = ALLOWLIST.get((package.ecosystem, package.name), "")
            if allowed is False and TOKENS.findall(reviewed.upper()) == TOKENS.findall(expression.upper()):
                exceptions.append(package)
                continue
            issue = "license not permitted by policy"
        errors.append(f"{package.key} [{', '.join(map(str, sorted(paths)))}]: {issue}; license: {expression[:300]!r}")
    return errors, exceptions, undeclared


def main(argv: list[str] | None = None) -> int:
    """Check the default lockfiles, or explicitly supplied files, and report all violations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lockfiles", nargs="*", type=Path, help="lockfiles to check instead of the repository defaults")
    parser.add_argument("--cache-file", type=Path, help="use and update this JSON metadata cache")
    args = parser.parse_args(argv)
    paths = args.lockfiles or [REPO_ROOT / path for path in LOCKFILES]
    references, errors = _collect(paths)
    entries, lookup_errors, misses = _resolve(references, _read_cache(args.cache_file) if args.cache_file else {})
    errors_found, exceptions, undeclared = _check_policy(references, entries, lookup_errors)
    errors.extend(errors_found)
    if args.cache_file:
        _write_cache(args.cache_file, entries)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    pypi_count = sum(package.ecosystem == "pypi" for package in references)
    print(
        f"OK: {len(paths)} lockfiles, {pypi_count} unique PyPI and {len(references) - pypi_count} unique npm releases; "
        f"cache {len(entries) - misses} hits / {misses} misses; {len(exceptions)} allowlisted, {undeclared} undeclared.",
    )
    if exceptions:
        print(f"Allowlist: {', '.join(package.key for package in exceptions)}")
    if not args.lockfiles and (unused := ALLOWLIST.keys() - {(p.ecosystem, p.name) for p in exceptions}):
        print(
            f"Unused license exceptions: {', '.join(f'{eco}:{name}' for eco, name in sorted(unused))}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
