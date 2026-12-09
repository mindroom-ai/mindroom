"""Check the repository's locked dependencies against the SPDX license policy."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import time
import tomllib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from itertools import pairwise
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
type References = dict[Package, set[Path]]
METADATA_FIELDS = {"pypi": ("license_expression", "license", "classifiers"), "npm": ("license", "licenses")}

# Exceptions are tied to reviewed declarations, not release numbers.
ALLOWLIST: dict[tuple[str, str], str] = {
    ("pypi", "docutils"): "(BSD) AND (GPL) AND (Public-Domain)",  # GPL covers the rst.el editor mode.
    # The bootloader exception permits distribution of frozen applications under their own licenses.
    ("pypi", "pyinstaller"): "GPLv2-or-later with a special exception which allows to use PyInstaller "
    "to build and distribute non-free programs (including commercial ones)",
    # The runtime hooks shipped in executables are Apache-2.0; GPL covers the build-time collection.
    ("pypi", "pyinstaller-hooks-contrib"): "(Apache-2.0) AND (GPL-2.0)",
    # SciPy is BSD; its bundled GCC runtime libraries carry the GCC runtime exception.
    ("pypi", "scipy"): "(BSD) AND (BSD-3-Clause) AND (BSD-3-Clause-Open-MPI) AND "
    "(GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later)",
}

VERSION = r"(?:(?:,? (?:version |v)?)(?P<version>\d+(?:\.\d+)*))?"
LATER = r"(?: \(or later\)| or (?:any )?later(?: version)?\b)"
COPYLEFT_VERSION = rf"{VERSION}(?P<later>{LATER})?"
SPACED_VERSION = (
    r"(?ai)(?<![\w.:/-])(LGPL|A?GPL|MPL|EPL|BSD|BSL|BUSL|SSPL) v?(?P<version>\d+(?:\.\d+)*)(?P<plus>\+)?(?![\w./+-])"
)
LEGACY_NAMES = {
    "Apache-2.0": r"apache(?: (?:software )?license,?)?(?: version)? ?2(?:\.0)?(?: license)?|apache (?:software )?license",
    "BSD-2-Clause": r"2-clause bsd(?: license)?|bsd 2-clause(?: license)?",
    "BSD-3-Clause": r"3-clause bsd(?: license)?|bsd 3-clause(?: license)?",
    "BSD": r"bsd license",
    "MIT": r"(?:the )?mit license(?: \(mit\))?",
    "ISC": r"(?:isc|internet systems consortium) license(?: \(iscl\))?",
    "MPL": rf"mozilla public license{VERSION}(?: \(mpl(?: [\d.]+)?\))?",
    "Zlib": r"zlib/libpng license",
    "Artistic": r"artistic license",
    "ZPL": r"zope public license",
    "W3C": r"w3c license",
    "PostgreSQL": r"postgresql license",
    "CC0-1.0": r"cc0 1\.0 universal \(cc0 1\.0\) public domain dedication",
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
    "LGPL": rf"(?:gnu )?(?:library or lesser |lesser |library )general public license{COPYLEFT_VERSION}(?: \(lgplv?(?P<short>[\d.]*)(?P<plus>\+)?\))?",
    "AGPL": rf"(?:gnu )?affero(?: general public license)?{COPYLEFT_VERSION}(?: \(agplv?(?P<short>[\d.]*)(?P<plus>\+)?\))?",
    "GPL": rf"(?:gnu )?general public license{COPYLEFT_VERSION}(?: \(gplv?(?P<short>[\d.]*)(?P<plus>\+)?\))?",
    "SSPL": rf"server[- ]side public license{VERSION}(?: \(sspl\))?",
    "BUSL": rf"business source license{VERSION}(?: \((?:bu|b)sl[\d. -]*\))?",
    "BSL-1.0": r"boost software license(?: ?-? ?version 1\.0| 1\.0)?",
}
ALIASES = tuple(
    (re.compile(rf"(?<![\w.:/-])(?:{pattern})(?![\w:/-])", re.IGNORECASE | re.ASCII), name)
    for name, pattern in LEGACY_NAMES.items()
)
# Neutral terms pass alone, but cannot rescue a disallowed OR branch.
DISALLOWED, NEUTRAL, ALLOWED = -1, 0, 1
PLACEHOLDERS = {"UNKNOWN", "NONE", "N/A", "NULL", "OTHER", "UNSPECIFIED", "SEE-LICENSE", "CUSTOM", "UNLICENSED"}
NEUTRAL_NAMES = {"COMMERCIAL", "PROPRIETARY", "CLOSED", "PRIVATE"}
# An unknown addendum can add restrictions even to a permissive base.
ALLOWED_EXCEPTIONS = frozenset(
    """
    LLVM-exception Swift-exception Font-exception-2.0 Libtool-exception OpenSSL-exception
    Universal-FOSS-exception-1.0 Classpath-exception-2.0 GCC-exception-2.0 GCC-exception-3.1
    LGPL-3.0-linking-exception OCaml-LGPL-linking-exception OpenJDK-assembly-exception-1.0 FLTK-exception
    Qt-LGPL-exception-1.1 Qwt-exception-1.0 SHL-2.0 SHL-2.1 WxWindows-exception-3.1 mif-exception Fawkes-Runtime-exception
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
IDENTIFIER = re.compile(
    r"(?ai)(?!(?:AND|OR|WITH)\+?$)(?:N/A|(?:DocumentRef-[a-z0-9.-]+:LicenseRef-[a-z0-9.-]+|[a-z0-9][a-z0-9.-]*)\+?)",
)
DENIED = re.compile(
    r"(?i)(?:A?GPL|SSPL|OSL|CPAL|BUSL|BSL|Commons-Clause|Elastic|PolyForm|FSL|RSAL|Prosperity)(?:[-.\dV].*)?"
    r"|CECILL(?:[-.]?\d.*)?|CC-BY-NC(?:[-.].*)?",
)
NPM_NAME = re.compile(r"(?:@[a-z0-9_~][a-z0-9_~.-]*/)?[a-z0-9_~][a-z0-9_~.-]*", re.IGNORECASE | re.ASCII)
NPM_VERSION = re.compile(r"\d+\.\d+\.\d+(?:-[a-z0-9.-]+)?(?:\+[a-z0-9.-]+)?", re.IGNORECASE | re.ASCII)
PYPI_REGISTRY = re.compile(r"https://pypi\.org(?::443)?(?:/simple)?/?", re.IGNORECASE | re.ASCII)
PYPI_ARTIFACT_ORIGINS = ("https://files.pythonhosted.org/", "https://pypi.org/")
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
        version = version if PYPI_VERSION.fullmatch(version) else ""
        artifacts = (entry.get("sdist", {}), *entry.get("wheels", ()))
        issue = "" if version else "missing or invalid PyPI version"
        if len(source) != 1 or not PYPI_REGISTRY.fullmatch(source.get("registry", "")):
            issue = f"unsupported uv source ({kind})"
        elif any(not item["url"].lower().startswith(PYPI_ARTIFACT_ORIGINS) for item in artifacts if "url" in item):
            issue = "unsupported uv artifact URL"
        yield Package("pypi", name, version, issue)


def _bun_packages(text: str, path: Path) -> Iterator[Package]:
    stripped = JSONC_COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else " ", text)
    data = json.loads(JSONC_COMMAS.sub(lambda m: m[0] if m[0].startswith('"') else "", stripped))
    for alias, entry in data["packages"].items():
        if not isinstance(entry, list):
            msg = "expected a Bun package array"
            raise TypeError(msg)
        ref = entry[0]
        name, sep, version = ref.partition("@workspace:") if "@workspace:" in ref else ref.rpartition("@")
        if ref.startswith("workspace:") or (sep == "@workspace:" and NPM_NAME.fullmatch(name)):
            workspace = ref.removeprefix("workspace:") if ref.startswith("workspace:") else version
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


def _legacy_id(name: str, match: re.Match[str]) -> str:
    groups = match.groupdict()
    if not (version := groups.get("version") or groups.get("short")):
        return name
    suffix = "-or-later" if groups.get("later") else groups.get("plus") or ""
    return f"{name}-{version if '.' in version else version + '.0'}{suffix}"


def _normalize(text: str) -> str:
    text = " ".join(text.split())
    for pattern, name in ALIASES:
        text = pattern.sub(lambda match, name=name: _legacy_id(name, match), text)
    text = re.sub(SPACED_VERSION, lambda match: _legacy_id(match[1], match), text)
    # Legacy “GPLv2 or later” is one declaration, not a choice of GPL or an ID named “later”.
    return re.sub(rf"(?i)\b((?:a?gpl|lgpl)(?:v|-)?[\d.]*){LATER}", r"\1-or-later", text)


def _family(token: str) -> str:
    return re.split(r"-(?=\d)|V(?=\d)|(?<=GPL)(?=\d)", token.upper().removesuffix("+"), maxsplit=1)[0]


def _classify(token: str) -> int:
    identifier = token.removesuffix("+").rsplit(":", 1)[-1]
    name = identifier.removeprefix("LICENSEREF-")
    # BSL-1.0 is the permissive Boost Software License, not the Business Source License.
    if identifier in PLACEHOLDERS or (name != "BSL-1.0" and DENIED.fullmatch(name)):
        return DISALLOWED
    if identifier in NEUTRAL_NAMES or identifier.startswith(("LICENSEREF-", "DOCUMENTREF-")):
        return NEUTRAL
    return ALLOWED


def _parse(tokens: deque[str], minimum: int = 1) -> int:
    base = tokens.popleft()
    if base == "(":
        result = _parse(tokens)
        if tokens.popleft() != ")":
            raise ValueError
    elif IDENTIFIER.fullmatch(base):
        result = _classify(base)
        if tokens and tokens[0] == "WITH":
            tokens.popleft()
            exception = tokens.popleft()
            if exception.endswith("+") or not IDENTIFIER.fullmatch(exception):
                raise ValueError
            if exception not in ALLOWED_EXCEPTIONS:
                result = DISALLOWED
    else:
        raise ValueError
    # Consume both operands. Only a confirmed allowed OR branch can rescue a denied one.
    while tokens and (precedence := PRECEDENCE.get(tokens[0], 0)) >= minimum:
        operator = tokens.popleft()
        right = _parse(tokens, precedence + 1)
        result = ALLOWED if operator == "OR" and ALLOWED in (result, right) else min(result, right)
    return result


def _evaluate(text: str) -> bool | None:
    if text.isascii():
        tokens = deque(TOKENS.findall(text.upper()))
        with suppress(ValueError, IndexError, RecursionError):
            result = _parse(tokens)
            return None if tokens else result >= NEUTRAL
    return None  # Malformed, not merely prohibited.


def license_allowed(expression: str) -> bool:
    """Parse the whole expression before accepting any permitted branch."""
    return _evaluate(_normalize(expression)) is True


def _combined(terms: list[str]) -> str:
    unique = list(dict.fromkeys(terms))
    if len(unique) <= 1:
        return next(iter(unique), "")
    # Preserve every declaration even if one is malformed; braces prevent repairing it by accident.
    return " AND ".join(f"{{{term}}}" if _evaluate(term) is None else f"({term})" for term in unique)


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
    if re.search(r"""(?im)^[ \t]*["'\u201c\u201d\u2018\u2019]?(?:the )?commons clause\b""", text):
        headers.append("Commons-Clause")
    if re.match(rf"(?i)(?:\(|\S+ {OPERATOR})", heading) or re.match(rf"(?i)\s*(?:\(|{OPERATOR})", body):
        return [declaration]  # Don't discard part of an apparent expression.
    # Read recognizable titles and boilerplate, not incidental GPL mentions in their prose.
    first_token = heading.partition(" ")[0].rstrip(",").upper()
    named_heading = IDENTIFIER.fullmatch(heading) and heading != first.strip()
    if _classify(first_token) == DISALLOWED or (body and named_heading):
        declaration = heading
    elif BSD_TEXT.search(text):
        declaration = "BSD"
    elif MIT_TEXT.match(text) or MIT_TEXT.match(heading):
        declaration = "MIT"
    elif headers and (HEADER.match(text) or len(first.split()) >= 3):
        return headers  # A prose preamble before a bundle's component license headers.
    return [declaration, *headers]


def _families(text: str) -> set[str]:
    tokens = ["", *TOKENS.findall(text.upper())]
    return {_family(tok) for prev, tok in pairwise(tokens) if prev != "WITH" and IDENTIFIER.fullmatch(tok)}


def _classifier_title(title: str) -> str:
    title = _normalize(title)
    if (match := re.fullmatch(r"(.+) \(([^()]*)\)", title)) and IDENTIFIER.fullmatch(match[2]):
        # A parenthetical can clarify the title, but cannot erase a disallowed term in it.
        denied = any(_classify(tok.rstrip(",;")) == DISALLOWED for tok in TOKENS.findall(match[1].upper()))
        return match[1] if denied else match[2]
    return title


def _pypi_license(info: RegistryMetadata) -> str:
    if expression := _text(info.get("license_expression")):
        return _normalize(expression)
    legacy = _text(info.get("license"))
    terms = _legacy_declarations(legacy)
    families = {family for term in terms for family in _families(term)}
    classifiers = info.get("classifiers")
    for label in classifiers if isinstance(classifiers, list) else ():
        if isinstance(label, str) and label.startswith("License :: "):
            term = _classifier_title(label.rsplit(" :: ", 1)[-1])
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


def _registry_metadata(data: object, package: Package) -> RegistryMetadata:
    pypi = package.ecosystem == "pypi"
    info = (data.get("info") if pypi else data) if isinstance(data, dict) and "error" not in data else None
    if not isinstance(info, dict) or "error" in info:
        msg = "unexpected registry metadata response"
        raise ValueError(msg)
    name, version = info.get("name"), info.get("version")
    if isinstance(name, str) and isinstance(version, str):
        actual = (_normalize_pypi_name(name), version.strip()) if pypi else (name.lower(), version)
        if actual == (package.name, package.version):
            return {field: info[field] for field in METADATA_FIELDS[package.ecosystem] if field in info}
    msg = f"registry response identity does not match {package.key} (name={name!r}, version={version!r})"
    raise ValueError(msg)


def fetch_metadata(package: Package) -> RegistryMetadata:
    """Fetch only the raw license fields for a pinned registry release."""
    name, version = quote(package.name, safe="@"), quote(package.version, safe="")
    pypi = package.ecosystem == "pypi"
    url = f"https://pypi.org/pypi/{name}/{version}/json" if pypi else f"https://registry.npmjs.org/{name}/{version}"
    headers = {"User-Agent": "mindroom-dependency-license-check/1.0", "Accept": "application/json"}
    request = Request(url, headers=headers)  # noqa: S310 -- Fixed HTTPS registry origins.

    def lookup() -> RegistryMetadata:
        with urlopen(request, timeout=15) as response:  # noqa: S310
            return _registry_metadata(json.load(response), package)

    for backoff in (0.5, 1.0, 2.0):
        try:
            return lookup()
        except HTTPError as exc:
            header = exc.headers.get("Retry-After", "").strip()
            delay = max(backoff, float(header)) if header.isdecimal() else backoff
            if (exc.code != 429 and not 500 <= exc.code < 600) or delay > 60:
                raise
        except (OSError, http.client.HTTPException, ValueError):
            delay = backoff
        time.sleep(delay)
    return lookup()


def _read_cache(path: Path) -> Cache:
    with suppress(OSError, ValueError):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == CACHE_SCHEMA and isinstance(data.get("entries"), dict):
            return {key: value for key, value in data["entries"].items() if isinstance(value, dict)}
    return {}


def _write_cache(path: Path, entries: Cache) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema": CACHE_SCHEMA, "entries": entries}, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        print(f"Warning: could not write metadata cache: {exc}", file=sys.stderr)


def _collect(paths: list[Path]) -> tuple[References, list[str]]:
    readers = {"uv.lock": _uv_packages, "bun.lock": _bun_packages}
    references: References = {}
    errors = []
    for path in paths:
        try:
            for package in readers[path.name](path.read_text(encoding="utf-8"), path):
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
            expression = extract(entries[package.key])
            if not expression:
                undeclared += 1
                continue
            if _evaluate(expression):
                continue
            reviewed = ALLOWLIST.get((package.ecosystem, package.name))
            if reviewed and TOKENS.findall(reviewed.upper()) == TOKENS.findall(expression.upper()):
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
        print(*errors, sep="\n", file=sys.stderr)
        return 1

    pypi_count = sum(package.ecosystem == "pypi" for package in references)
    print(
        f"OK: {len(paths)} lockfiles, {pypi_count} unique PyPI and {len(references) - pypi_count} unique npm releases; "
        f"cache {len(entries) - misses} hits / {misses} misses; {len(exceptions)} allowlisted, {undeclared} undeclared.",
    )
    if exceptions:
        print(f"Allowlist: {', '.join(package.key for package in exceptions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
