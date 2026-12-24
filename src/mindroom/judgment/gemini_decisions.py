"""Gemini Decisions v1beta wire format for probability judgments."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from mindroom.judgment.client import (
    InvalidJudgmentResponseError,
    JudgmentWire,
    WireAnswer,
    WireChoice,
    exact_keys,
    probability,
    token_usage,
)
from mindroom.model_defaults import GEMINI_DECISIONS_MODEL

if TYPE_CHECKING:
    from mindroom.judgment.answers import TokenUsage

__all__ = ["GEMINI_DECISIONS"]


def _question(question: dict[str, Any], guidance: str) -> dict[str, object]:
    instructions = question["instructions"]
    if guidance:
        instructions += f"\nGuidance: {guidance}"
    criteria = question["criteria"]
    kind = question.get("type", "noul")
    if kind == "noul":
        criteria = {"true_description": criteria["true"], "false_description": criteria["false"]}
    return {"type": kind, "instructions": instructions, "criteria": criteria}


def _encode(payload: dict[str, Any]) -> dict[str, object]:
    questions = payload.get("questions") or [payload["question"]]
    return {
        "model": GEMINI_DECISIONS_MODEL,
        "input": json.dumps(payload["state"]["conversation"], ensure_ascii=False, separators=(",", ":")),
        # Trigger IDs contain a colon, which Gemini disallows in question keys.
        "questions": {f"q{i}": _question(question, payload["guidance"]) for i, question in enumerate(questions)},
    }


def _answers(root: object, count: int) -> tuple[TokenUsage, tuple[object, ...]]:
    if not isinstance(root, dict) or not isinstance(root.get("usage"), dict):
        msg = "response is missing token usage"
        raise InvalidJudgmentResponseError(msg)
    raw = cast("dict[str, object]", root["usage"])
    usage = token_usage(
        {"input_tokens": raw.get("total_input_tokens"), "output_tokens": raw.get("total_output_tokens")},
    )
    keys = tuple(f"q{i}" for i in range(count))
    answers = exact_keys(root.get("answers"), set(keys), "question map")
    return usage, tuple(answers[key] for key in keys)


def _noul(raw: object) -> float:
    answer = exact_keys(raw, {"type", "noul", "confidence"}, "noul answer")
    if answer["type"] != "noul":
        msg = "response answer type is not noul"
        raise InvalidJudgmentResponseError(msg)
    probability(answer["confidence"], "confidence")
    return probability(answer["noul"], "judgment probability")


def _decode_probabilities(root: object, question_ids: tuple[str, ...]) -> WireAnswer[tuple[float | None, ...]]:
    usage, answers = _answers(root, len(question_ids))
    return WireAnswer(GEMINI_DECISIONS_MODEL, usage, tuple(_noul(answer) for answer in answers))


def _decode_choice(root: object, _question_id: str) -> WireAnswer[WireChoice]:
    usage, (raw,) = _answers(root, 1)
    answer = exact_keys(raw, {"type", "choice", "confidence", "probabilities"}, "choice answer")
    choice, items = answer["choice"], answer["probabilities"]
    if answer["type"] != "choice" or not isinstance(choice, str) or not isinstance(items, dict):
        msg = "response choice is malformed"
        raise InvalidJudgmentResponseError(msg)
    probabilities = {
        key: probability(value, "choice probability") for key, value in cast("dict[str, object]", items).items()
    }
    return WireAnswer(
        GEMINI_DECISIONS_MODEL,
        usage,
        WireChoice(choice, probability(answer["confidence"], "confidence"), probabilities),
    )


GEMINI_DECISIONS = JudgmentWire(
    provider="gemini_decisions",
    endpoint="https://generativelanguage.googleapis.com/v1beta/decisions",
    auth_header=lambda key: {"x-goog-api-key": key},
    encode=_encode,
    decode_probabilities=_decode_probabilities,
    decode_choice=_decode_choice,
)
