"""Normalize Copilot runtime failures without carrying host diagnostics into replies."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from copilot.session_events import SessionErrorData

from mindroom.llm.errors import (
    DLP_BLOCKED,
    QUOTA_EXHAUSTED,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelSafeguardRefusal,
    ProviderError,
    RateLimited,
)
from mindroom.providers.errors import SAFEGUARD_CODES, classify_provider_error

if TYPE_CHECKING:
    from copilot import JsonRpcError

    from mindroom.providers.github_copilot.prompt import Documents

__all__ = ["classify_copilot_error"]

_AUTH_HINT = "GitHub Copilot did not authorize the request. Check the configured account's sign-in and model access."
_QUOTA_HINT = "GitHub Copilot's account quota is exhausted."
_GENERIC_HINT = "GitHub Copilot could not complete the request."
_PUBLIC_REFUSAL_CODES = SAFEGUARD_CODES | {"misalignment_policy_violation"}
_PUBLIC_HINTS: dict[type[ProviderError], str] = {
    AuthenticationFailed: _AUTH_HINT,
    ContextWindowExceeded: "The request exceeded GitHub Copilot's context window. Compact the thread or start a new one.",
    InvalidRequest: "GitHub Copilot rejected an invalid request. Check the selected model and its settings.",
    RateLimited: "GitHub Copilot is rate limited. Try again shortly.",
}


def classify_copilot_error(  # noqa: C901 - keep refusal and rejection precedence together
    error: JsonRpcError | SessionErrorData,
    provider: str,
    *,
    documents: Documents | None = None,
    route: str | None = None,
    undelivered: frozenset[str] | None = None,
) -> ProviderError:
    """Classify an SDK rejection, attributing files without leaking the private diagnostic."""
    message = error.message
    if isinstance(error, SessionErrorData):
        code, provider_code = error.error_code, error.provider_error_code
        error_type, provider_error_type = error.error_type, error.provider_error_type
        status_code, dlp_block = error.status_code, error.dlp_block is not None
    else:
        code, provider_code = str(error.code), None
        error_type = provider_error_type = None
        status_code, dlp_block = (error.code if 400 <= error.code <= 599 else None), False
    codes = tuple(value.casefold() for value in (provider_code, code) if value)
    error_types = tuple(value.casefold() for value in (provider_error_type, error_type) if value)
    refusal_detail = " ".join((*codes, *error_types, message)).casefold().replace("_", " ")
    if dlp_block or re.search(r"\b(?:dlp[ -]block(?:ed)?|inline[ -]restricted|data loss prevention)\b", refusal_detail):
        hint = "GitHub Copilot blocked the request under its data loss prevention policy. Remove restricted content."
        return ProviderError(hint, provider=provider, status_code=status_code, code=DLP_BLOCKED)
    policy_code = next(
        (
            value
            for value in (provider_code, code)
            if value and any(token in value.casefold() for token in SAFEGUARD_CODES)
        ),
        None,
    )
    if policy_code is not None or "policy" in error_types:
        return _policy_refusal(provider, status_code, policy_code)

    code = codes[0] if codes else None
    error_type = provider_error_type or error_type
    diagnostic = " ".join(filter(None, (code, error_type, message)))
    detail = diagnostic.casefold().replace("_", " ")
    if status_code == 402 or re.search(r"\b(?:402|quota)\b", detail):
        status_code = 402
    elif status_code == 403 or re.search(r"\b(?:403|forbidden|entitlements?)\b", detail):
        return AuthenticationFailed(_AUTH_HINT, provider=provider, status_code=403)
    elif status_code == 401 or re.search(
        r"\b(?:401|auth|authentication(?:failed)?|authorization|unauthenticated|unauthorized"
        r"|not (?:authorized|authenticated))\b",
        detail,
    ):
        return AuthenticationFailed(_AUTH_HINT, provider=provider, status_code=401)
    elif status_code == 429 or re.search(r"\b(?:429|rate[ -]?limit(?:ed|ing)?|too many requests)\b", detail):
        status_code = 429
    elif status_code is None and (
        code in {"-32600", "-32602"} or re.search(r"\b(?:invalid request|invalid params|bad request)\b", detail)
    ):
        status_code = 400

    failure = classify_provider_error(
        diagnostic,
        provider=provider,
        status_code=status_code,
        code=code,
        error_type=error_type,
    )
    if isinstance(failure, ModelSafeguardRefusal):
        return _policy_refusal(provider, status_code, failure.provider_code)
    hint = _QUOTA_HINT if failure.code == QUOTA_EXHAUSTED else _PUBLIC_HINTS.get(type(failure), _GENERIC_HINT)
    # Build the public error without the runtime-supplied provider_code.
    public = type(failure)(
        hint,
        provider=provider,
        status_code=failure.status_code,
        code=failure.code,
        explicit_rejection=failure.explicit_rejection,
    )
    if (
        documents
        and isinstance(public, InvalidRequest)
        and (rejected := _rejected_document_ids(message, public.status_code, codes, documents, undelivered))
    ):
        public.rejecting_files(rejected, route)
    return public


def _policy_refusal(provider: str, status_code: int | None, provider_code: str | None) -> ModelSafeguardRefusal:
    public_code = provider_code if provider_code and provider_code.casefold() in _PUBLIC_REFUSAL_CODES else None
    return ModelSafeguardRefusal(
        message="GitHub Copilot rejected the request under its policy.",
        provider=provider,
        status_code=status_code,
        provider_code=public_code,
        explicit_rejection=True,
    )


def _rejected_document_ids(
    message: str,
    status_code: int | None,
    codes: tuple[str, ...],
    documents: Documents,
    undelivered: frozenset[str] | None,
) -> frozenset[str]:
    diagnostic = message[:2000]
    detail = re.search(r"\b(?:invalid|malformed|corrupt(?:ed)?) (pdf|document)\b", diagnostic, re.IGNORECASE)
    corrupted_upload = status_code == 400 and re.search(
        r"\bthe file you uploaded is [^.!?\n]{0,60}\bor corrupted[.!]?\s+"
        r"please [\w-]+ the file and try again\b",
        diagnostic,
        re.IGNORECASE,
    )
    if not (detail or corrupted_upload or {"invalid_document", "invalid_pdf"}.intersection(codes)):
        return (undelivered or frozenset()) if status_code == 400 else frozenset()
    pdf_only = "invalid_pdf" in codes or (detail is not None and detail[1].casefold() == "pdf")
    ids = (mid for mid, mime in documents.values() if not pdf_only or mime == "application/pdf")
    return frozenset(ids).union(undelivered or ())
