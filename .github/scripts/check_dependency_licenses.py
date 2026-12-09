#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = ["boolean-py==5.0", "license-expression==30.4.4"]
# ///
"""Check the repository's locked dependencies against the SPDX license policy."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import license_expression as le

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

# Exceptions are tied to reviewed declarations; sha256: pins a long declaration byte-for-byte.
ALLOWLIST: dict[tuple[str, str], str] = {
    ("pypi", "docutils"): "(BSD) AND (GPL) AND (Public-Domain)",  # GPL covers the rst.el editor mode.
    # PSF-derived license terms and bundled component notices as published on PyPI.
    ("pypi", "matplotlib"): "sha256:f5b9d39c398a485c2386192b6b549a35146cd59140608a27699ff0e093563571",
    ("pypi", "pyinstaller"): "GPLv2-or-later with a special exception which allows to use PyInstaller "
    "to build and distribute non-free programs (including commercial ones)",
    # The runtime hooks shipped in executables are Apache-2.0; GPL covers the build-time collection.
    ("pypi", "pyinstaller-hooks-contrib"): "(Apache-2.0) AND (GPL-2.0)",
    # SciPy is BSD; its bundled GCC runtime libraries carry the GCC runtime exception.
    ("pypi", "scipy"): "(BSD) AND (BSD-3-Clause) AND (BSD-3-Clause-Open-MPI) AND "
    "(GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later)",
}

VERSION = r"(?:,? (?:version |v)?(?P<version>\d+(?:\.\d+)*))?"
LATER = r"(?: \(or later\)| or (?:any )?later(?: version)?\b)"
COPYLEFT_VERSION = rf"{VERSION}(?P<later>{LATER})?"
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
    "PSF-2.0": r"(?:python software foundation|psfl?)(?: license)?(?: (?:version |v)?2(?:\.0)?)?",
    "Unlicense": r"the unlicense(?: \(unlicense\))?",
    "HPND": r"historical permission notice and disclaimer(?: \(hpnd\))?",
    "bakoma-fonts-1995": r"bakoma[ -]fonts[ -]licen[cs]e",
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
# Unambiguous PyPI OSI titles not already recognized by the legacy parser.
OSI_CLASSIFIER_IDS = {
    "Attribution Assurance License": "AAL",
    "Common Public License": "CPL-1.0",
    "European Union Public Licence 1.0 (EUPL 1.0)": "EUPL-1.0",
    "European Union Public Licence 1.1 (EUPL 1.1)": "EUPL-1.1",
    "European Union Public Licence 1.2 (EUPL 1.2)": "EUPL-1.2",
    "IBM Public License": "IPL-1.0",
    "Motosoto License": "Motosoto",
    "Nethack General Public License": "NGPL",
    "Nokia Open Source License": "Nokia",
    "Open Group Test Suite License": "OGTSL",
    "Python License (CNRI Python License)": "CNRI-Python",
    "Ricoh Source Code Public License": "RSCPL",
    "Sleepycat License": "Sleepycat",
    "Sun Public License": "SPL-1.0",
    "University of Illinois/NCSA Open Source License": "NCSA",
    "Vovida Software License 1.0": "VSL-1.0",
}
DISALLOWED, NEUTRAL, ALLOWED = -1, 0, 1
PLACEHOLDERS = {"unknown", "none", "n/a", "null", "other", "unspecified", "see-license", "custom", "unlicensed"}
INVALID_TERMS = PLACEHOLDERS | {"and", "or", "with"}
BENIGN_EXCEPTIONS = {"Permissive", "Copyleft Limited"}
CATEGORY_RESULT = dict.fromkeys(BENIGN_EXCEPTIONS | {"Public Domain", "Patent License"}, ALLOWED)
CATEGORY_RESULT.update({"Proprietary Free": NEUTRAL, "Commercial": NEUTRAL})
# ScanCode flags these deprecated composites and MPL-2.0-no-copyleft-exception as exceptions.
COPYLEFT_COMPOSITES = {"ecos", "gpl-3.0-autoconf", "gpl-3.0-gcc"} | {
    f"gpl-2.0-{suffix}" for suffix in ("autoconf", "classpath", "font", "gcc")
}
LICENSE_ROLE_OVERRIDES = COPYLEFT_COMPOSITES | {"mpl-2.0-no-copyleft-exception"}
CATEGORY_OVERRIDES: dict[str, str] = {
    **dict.fromkeys(
        COPYLEFT_COMPOSITES | {"cecill-1.1", "cecill-2.0", "cecill-2.0-fr", "cecill-2.1", "cecill-2.1-fr"},
        "Copyleft",
    ),
    "cecill-c": "Copyleft Limited",
    "polyform-strict-1.0.0": "Source-available",
    "prosperity-1.0.1": "Source-available",
}
LICENSE_INDEX = le.get_license_index()
SPDX = le.build_spdx_licensing(LICENSE_INDEX)
# SPDX keys take precedence over ScanCode keys (BSL-1.0 is Boost, not Business Source).
LICENSES = {row["license_key"]: row for row in LICENSE_INDEX}
for row in LICENSE_INDEX:
    LICENSES.update({key.lower(): row for key in (row["spdx_license_key"], *row["other_spdx_license_keys"]) if key})
LICENSE_CATEGORIES = {key: CATEGORY_OVERRIDES.get(row["license_key"], row["category"]) for key, row in LICENSES.items()}
EXCEPTIONS = {
    key: LICENSE_CATEGORIES[key] in BENIGN_EXCEPTIONS
    for key, row in LICENSES.items()
    if row["is_exception"] and row["license_key"] not in LICENSE_ROLE_OVERRIDES
}
LICENSE_RESULTS = {key: CATEGORY_RESULT.get(category, DISALLOWED) for key, category in LICENSE_CATEGORIES.items()}
LICENSE_RESULTS.update(dict.fromkeys(EXCEPTIONS, DISALLOWED))
LICENSE_RESULTS.update(dict.fromkeys(("bsd", "mpl", "artistic", "zpl", "lgpl", "upl", "afl"), ALLOWED))
LICENSE_RESULTS.update(dict.fromkeys(("commercial", "proprietary", "closed", "private"), NEUTRAL))
NON_EXCEPTIONS = LICENSE_RESULTS.keys() - EXCEPTIONS.keys()
REF = re.compile(r"(?:documentref-[a-z0-9.-]+:)?licenseref-([a-z0-9.-]+)")
LICENSE_ID = re.compile(rf"{REF.pattern}|(?!licenseref-|documentref-)[a-z0-9][a-z0-9.-]*\+?")
# boolean.py can accept trailing operators or adjacent operands after a closing parenthesis.
INVALID_OPERATORS = re.compile(r"(?ai)\)\s*(?!(?:AND|OR)(?=\s|\(|$))[^)\s]|(?:^|[\s)])(?:AND|OR)\s*$")
OPERATOR = r"(?:AND|OR|WITH)\b"
HEADER_PREFIX = r"(?:license|spdx-license-identifier):[ \t]*"
# PyPI can flatten component headers into a line of prose. Keep any ambiguous suffix for review.
HEADER = re.compile(rf"(?i)(?<![\w-]){HEADER_PREFIX}([^\n]*(?:\n[^\S\n]*{OPERATOR}[^\n]*)*)")
BSD_TEXT = re.compile(
    r"(?im)^\s*(?:copyright [^\n]+(?:\s+all rights reserved\.)?\s+redistribution and use in source and binary forms|"
    r"BSD license \(see license\.[a-z]+ for details\), copyright)",
)
MIT_TEXT = re.compile(r"(?is)^(?:MIT\s+)?(?:copyright .{1,400}?\s+)?permission is hereby granted, free of charge")
NPM_NAME = re.compile(r"(?:@[a-z0-9_~][a-z0-9_~.-]*/)?[a-z0-9_~][a-z0-9_~.-]*", re.IGNORECASE | re.ASCII)
NPM_VERSION = re.compile(r"\d+\.\d+\.\d+(?:-[a-z0-9.-]+)?(?:\+[a-z0-9.-]+)?", re.IGNORECASE | re.ASCII)
PYPI_REGISTRY = re.compile(r"https://pypi\.org(?::443)?(?:/simple)?/?", re.IGNORECASE | re.ASCII)
PYPI_ARTIFACT_ORIGINS = ("https://files.pythonhosted.org/", "https://pypi.org/")
PYPI_NAME_SEPARATORS = re.compile(r"[-_.]+")
PYPI_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
PYPI_VERSION = re.compile(r"v?\d[a-z0-9.!+_-]*", re.IGNORECASE | re.ASCII)
# Protect whole JSON strings before matching comments; then remove trailing commas the same way.
JSON_STRING = r'"(?:[^"\\]|\\.)*"'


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


def _uv_packages(text: str, path: Path) -> Iterator[Package]:
    for entry in tomllib.loads(text)["package"]:
        source = entry["source"]
        kind = next(iter(source), "unknown")
        if len(source) == 1 and kind in {"editable", "directory", "virtual"} and _local_path(source[kind], path):
            continue
        name = PYPI_NAME_SEPARATORS.sub("-", entry["name"]).lower()
        if not PYPI_NAME.fullmatch(name):
            msg = "invalid PyPI package name"
            raise ValueError(msg)
        version = value if PYPI_VERSION.fullmatch(value := entry.get("version", "")) else ""
        issue = "" if version else "missing or invalid PyPI version"
        artifacts = (entry.get("sdist", {}), *entry.get("wheels", ()))
        if len(source) != 1 or not PYPI_REGISTRY.fullmatch(source.get("registry", "")):
            issue = f"unsupported uv source ({kind})"
        elif any(not item["url"].lower().startswith(PYPI_ARTIFACT_ORIGINS) for item in artifacts if "url" in item):
            issue = "unsupported uv artifact URL"
        yield Package("pypi", name, version, issue)


def _bun_packages(text: str, path: Path) -> Iterator[Package]:
    for syntax, replacement in ((r"//[^\r\n]*|/\*[\s\S]*?\*/", " "), (r",(?=\s*[}\]])", "")):
        token = rf"{JSON_STRING}|{syntax}"
        text = re.sub(token, lambda m, subst=replacement: m[0] if m[0].startswith('"') else subst, text)
    for alias, entry in json.loads(text)["packages"].items():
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
        if not NPM_VERSION.fullmatch(version):
            yield Package("npm", name.lower(), "", "unsupported Bun source")
        else:
            issue = "unsupported Bun tarball override" if len(entry) > 1 and entry[1] else ""
            yield Package("npm", name.lower(), version, issue)


def _legacy_id(name: str, match: re.Match[str]) -> str:
    groups = match.groupdict()
    version = groups.get("version") or groups.get("short")
    suffix = "-or-later" if groups.get("later") else groups.get("plus") or ""
    return f"{name}-{version if '.' in version else version + '.0'}{suffix}" if version else name


def _normalize(text: str) -> str:
    if not text.isascii():
        return text
    text = " ".join(text.split())
    for name, pattern in LEGACY_NAMES.items():
        text = re.sub(rf"(?ai)(?<![\w.:/-])(?:{pattern})(?![\w:/-])", lambda m, name=name: _legacy_id(name, m), text)
    spaced = r"(?ai)(?<![\w.:/-])(LGPL|A?GPL|MPL|EPL|BSD|BSL|BUSL|SSPL) v?(?P<version>\d+(?:\.\d+)*)(?P<plus>\+)?(?![\w./+-])"
    text = re.sub(spaced, lambda match: _legacy_id(match[1], match), text)
    # Legacy “GPLv2 or later” is one declaration, not a choice of GPL or an ID named “later”.
    return re.sub(rf"(?ai)\b((?:a?gpl|lgpl)(?:v|-)?[\d.]*){LATER}", r"\1-or-later", text)


def _family(key: str) -> str:
    return re.split(r"-v?(?=\d)|v(?=\d)|(?<=gpl)(?=\d)", key.lower().removesuffix("+"), maxsplit=1)[0]


# Only infer restrictions from families with no positively classified variant.
RESTRICTED_FAMILIES = (
    {_family(key) for key, result in LICENSE_RESULTS.items() if result == DISALLOWED}
    - {_family(key) for key, result in LICENSE_RESULTS.items() if result != DISALLOWED}
) | {"bsl", "polyform"}


def _classify(key: str) -> int:
    key = key.lower().removesuffix("+")
    if (result := LICENSE_RESULTS.get(key)) is not None:
        return result
    if not (ref := REF.fullmatch(key)):
        return ALLOWED if re.fullmatch(r"lgplv?[23](?:-or-later)?", key) else DISALLOWED
    # An unregistered reference cannot prove permission, but can name a restriction.
    name = ref[1]
    if (result := LICENSE_RESULTS.get(f"licenseref-{name}", LICENSE_RESULTS.get(name))) is not None:
        return min(NEUTRAL, result)
    return DISALLOWED if _family(name.removeprefix("scancode-")) in RESTRICTED_FAMILIES else NEUTRAL


type Expression = le.AND | le.OR | le.LicenseSymbol | le.LicenseWithExceptionSymbol


def _expression(text: str) -> Expression | None:
    if not text.isascii() or INVALID_OPERATORS.search(text):
        return None
    # boolean.py may raise IndexError or AssertionError for invalid parenthesized operands.
    with suppress(le.ExpressionError, IndexError, AssertionError, RecursionError):
        ast = SPDX.parse(text, strict=False)  # Validate roles against the corrected index below.
        for symbol in SPDX.license_symbols(ast, decompose=False):
            keys = [part.key.lower() for part in symbol.decompose()]
            # Unknown exceptions deny their branch; known IDs in the wrong role invalidate the expression.
            if keys[0].removesuffix("+") in EXCEPTIONS:
                return None
            if len(keys) == 2 and (keys[1].endswith("+") or keys[1] in NON_EXCEPTIONS):
                return None
            if any(key.removesuffix("+") in INVALID_TERMS or not LICENSE_ID.fullmatch(key) for key in keys):
                return None
        return ast
    return None


def _evaluate(ast: Expression) -> int:
    if isinstance(ast, (le.AND, le.OR)):
        results = [_evaluate(child) for child in ast.args]
        # A neutral declaration passes alone but cannot rescue a disallowed alternative.
        return ALLOWED if isinstance(ast, le.OR) and ALLOWED in results else min(results)
    if isinstance(ast, le.LicenseWithExceptionSymbol):
        return _classify(ast.license_symbol.key) if EXCEPTIONS.get(ast.exception_symbol.key.lower()) else DISALLOWED
    return _classify(ast.key)


def _license_result(expression: str) -> int | None:
    with suppress(RecursionError):
        return _evaluate(ast) if (ast := _expression(expression)) is not None else None
    return None


def license_allowed(expression: str) -> bool:
    """Parse the whole expression before accepting any permitted branch."""
    return _license_result(expression) in (NEUTRAL, ALLOWED)


def _combined(terms: list[str]) -> str:
    unique = dict.fromkeys(terms)
    # Preserve every declaration even if one is malformed; braces prevent repairing it by accident.
    if len(unique) <= 1:
        return next(iter(unique), "")
    return " AND ".join(f"{{{term}}}" if _expression(term) is None else f"({term})" for term in unique)


def _text(value: object) -> str:
    return value.strip(" \t\r\n") if isinstance(value, str) else ""


def _restrictive_heading(text: str) -> bool:
    first = text.partition(" ")[0].rstrip(",;").lower()
    return first in PLACEHOLDERS or LICENSE_RESULTS.get(first) == DISALLOWED or _family(first) in RESTRICTED_FAMILIES


def _legacy_declarations(text: str) -> list[str]:
    if not text or text.lower() in {"unknown", "dual license", "n/a"}:
        return []
    # Try the whole declaration first, including expressions wrapped across lines.
    unlabelled = re.sub(rf"(?i)^{HEADER_PREFIX}", "", text)
    declaration = _normalize(unlabelled)
    if _expression(declaration) is not None:
        return [declaration]

    first, _, body = unlabelled.partition("\n")
    heading = _normalize(first)
    if re.match(rf"(?i)(?:\(|\S+ {OPERATOR})", heading) or re.match(rf"(?i)\s*(?:\(|{OPERATOR})", body):
        return [declaration]  # Don't discard part of an apparent expression.
    headers = [_normalize(m[1]) for m in HEADER.finditer(text) if m[1].strip()]
    if re.search(r"""(?im)^[ \t]*["'\u201c\u201d\u2018\u2019]?(?:the )?commons clause\b""", text):
        headers.append("Commons-Clause")
    # A later BSD notice in a bundle may describe a component rather than the primary license.
    if _restrictive_heading(heading) or (body and _expression(heading) is not None):
        declaration = heading
    elif (bsd := BSD_TEXT.search(text)) and (not headers or bsd.start() == 0):
        declaration = "BSD"
    elif MIT_TEXT.match(text) or MIT_TEXT.match(heading):
        declaration = "MIT"
    return [declaration, *headers]


def _families(text: str) -> set[tuple[str, int]]:
    if symbols := SPDX.license_symbols(_expression(text), decompose=False):
        return {(_family(next(symbol.decompose()).key), _evaluate(symbol)) for symbol in symbols}
    # A legacy grant in prose can still name its base license.
    return {(_family(match[1]), _classify(match[1]))} if (match := re.match(r"(?i)^(\S+) WITH ", text)) else set()


def _classifier_license(label: str) -> str:
    if license_id := OSI_CLASSIFIER_IDS.get(label.removeprefix("License :: OSI Approved :: ")):
        return license_id
    title = _normalize(label.rsplit(" :: ", 1)[-1])
    if (match := re.fullmatch(r"(.+) \(([^()]*)\)", title)) and _expression(match[2]) is not None:
        # A parenthetical can clarify a prose title, but cannot replace a declared license term.
        prefix = match[1]
        return prefix if _restrictive_heading(prefix) or _expression(prefix) is not None else match[2]
    return title


def _pypi_license(info: RegistryMetadata) -> str:
    if expression := _text(info.get("license_expression")):
        return expression if _expression(expression) is not None else _normalize(expression)
    legacy = _text(info.get("license"))
    terms = _legacy_declarations(legacy)
    families = {family for term in terms for family in _families(term)}
    classifiers = info.get("classifiers")
    for label in classifiers if isinstance(classifiers, list) else ():
        if isinstance(label, str) and label.startswith("License :: "):
            term = _classifier_license(label)
            if term and term not in {"OSI Approved", "DFSG approved"} and not (set() < _families(term) <= families):
                terms.append(term)
    # A legacy missing-field marker can defer to actual classifiers, but can't grant permission itself.
    return _combined(terms) or (legacy if legacy.lower() in PLACEHOLDERS else "")


def _npm_license(info: RegistryMetadata) -> str:
    license_value = info.get("license")
    if direct := _text(license_value.get("type") if isinstance(license_value, dict) else license_value):
        return _normalize(direct)
    # npm's deprecated licenses array does not specify alternatives; conservatively combine with AND.
    if not isinstance(licenses := info.get("licenses"), list):
        return ""
    terms = [_text(item.get("type")) for item in licenses if isinstance(item, dict)]
    return _combined([_normalize(term) for term in terms if term])


def fetch_metadata(package: Package) -> RegistryMetadata:
    """Fetch only the raw license fields for a pinned registry release."""
    pypi = package.ecosystem == "pypi"
    release = f"{quote(package.name, safe='@')}/{quote(package.version, safe='')}"
    # PyPI release JSON is a metadata snapshot, not inspection of individual wheels or sdists.
    url = f"https://pypi.org/pypi/{release}/json" if pypi else f"https://registry.npmjs.org/{release}"
    headers = {"User-Agent": "mindroom-dependency-license-check/1.0", "Accept": "application/json"}
    request = Request(url, headers=headers)  # noqa: S310 -- Fixed HTTPS registry origins.

    def lookup() -> RegistryMetadata:
        with urlopen(request, timeout=15) as response:  # noqa: S310
            info = json.load(response)
        if pypi and isinstance(info, dict) and "error" not in info:
            info = info.get("info")
        if not isinstance(info, dict) or "error" in info:
            msg = "unexpected registry metadata response"
            raise ValueError(msg)
        name, version = info.get("name"), info.get("version")
        if isinstance(name, str) and isinstance(version, str):
            actual = (PYPI_NAME_SEPARATORS.sub("-", name).lower(), version.strip()) if pypi else (name.lower(), version)
            if actual == (package.name, package.version):
                fields = ("license_expression", "license", "classifiers") if pypi else ("license", "licenses")
                return {field: info[field] for field in fields if field in info}
        msg = f"registry response identity does not match {package.key} (name={name!r}, version={version!r})"
        raise ValueError(msg)

    for backoff in (0.5, 1.0, 2.0):
        try:
            return lookup()
        except (OSError, http.client.HTTPException, ValueError) as exc:
            delay = backoff
            if isinstance(exc, HTTPError):
                header = exc.headers.get("Retry-After", "").strip()
                delay = max(delay, float(header)) if header.isdecimal() else delay
                if (exc.code != 429 and not 500 <= exc.code < 600) or delay > 60:
                    raise
            time.sleep(delay)
    return lookup()


def _read_cache(path: Path) -> Cache:
    with suppress(OSError, ValueError):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == CACHE_SCHEMA and isinstance(data.get("entries"), dict):
            return {key: value for key, value in data["entries"].items() if isinstance(value, dict)}
    return {}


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


def _matches_reviewed(expression: str, reviewed: str) -> bool:
    if reviewed.startswith("sha256:"):
        return reviewed.removeprefix("sha256:") == sha256(expression.encode(errors="surrogatepass")).hexdigest()
    return expression.isascii() and reviewed.lower() == expression.lower()


def _check(references: References, cache: Cache) -> tuple[Cache, list[str], list[str], list[str], int, int]:
    entries, errors, exceptions, neutral, undeclared = {}, [], [], [], 0
    missing = (pkg for pkg in references if not pkg.source_issue and pkg.key not in cache)
    with ThreadPoolExecutor(max_workers=20) as executor:
        pending = {pkg: executor.submit(fetch_metadata, pkg) for pkg in missing}
        for package, paths in sorted(references.items()):
            key, issue, expression = package.key, package.source_issue, ""
            if not issue:
                try:
                    entries[key] = metadata = pending[package].result() if package in pending else cache[key]
                except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
                    issue = f"registry lookup failed: {exc}"
                else:
                    extract = _pypi_license if package.ecosystem == "pypi" else _npm_license
                    expression = extract(metadata)
                    if not expression:
                        undeclared += 1
                        continue
                    if (result := _license_result(expression)) in (NEUTRAL, ALLOWED):
                        if result == NEUTRAL:
                            neutral.append(key)
                        continue
                    reviewed = ALLOWLIST.get((package.ecosystem, package.name), "")
                    if _matches_reviewed(expression, reviewed):
                        exceptions.append(key)
                        continue
                    issue = "malformed license declaration" if result is None else "license not permitted by policy"
            errors.append(f"{key} [{', '.join(map(str, sorted(paths)))}]: {issue}; license: {expression[:300]!r}")
    return entries, errors, exceptions, neutral, undeclared, len(pending)


def main(argv: list[str] | None = None) -> int:
    """Check the default lockfiles, or explicitly supplied files, and report all violations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lockfiles", nargs="*", type=Path, help="lockfiles to check instead of the repository defaults")
    parser.add_argument("--cache-file", type=Path, help="use and update this JSON metadata cache")
    args = parser.parse_args(argv)
    paths = args.lockfiles or [REPO_ROOT / path for path in LOCKFILES]
    references, errors = _collect(paths)
    cache = _read_cache(path) if (path := args.cache_file) else {}
    entries, violations, exceptions, neutral, undeclared, misses = _check(references, cache)
    if path:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"schema": CACHE_SCHEMA, "entries": entries}, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            print(f"Warning: could not write metadata cache: {exc}", file=sys.stderr)
    if errors or violations:
        print(*errors, *violations, sep="\n", file=sys.stderr)
        return 1

    pypi_count = sum(package.ecosystem == "pypi" for package in references)
    print(
        f"OK: {len(paths)} lockfiles, {pypi_count} unique PyPI and {len(references) - pypi_count} unique npm releases; "
        f"cache {len(entries) - misses} hits / {misses} misses; "
        f"{len(exceptions)} allowlisted, {undeclared} undeclared, {len(neutral)} neutral/proprietary.",
    )
    for label, releases in (("Allowlist", exceptions), ("Neutral/proprietary", neutral)):
        if releases:
            print(f"{label}: {', '.join(releases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
