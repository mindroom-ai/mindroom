"""Judgment backends rerank every candidate with one batched request."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from structlog.testing import capture_logs

import mindroom.judgment.rerank as judgment_rerank
import mindroom.knowledge.rerank as rerank_module
from mindroom.config.judgment import OpenAIDecisionsJudgmentConfig, TypeSafeJudgmentConfig
from mindroom.config.main import Config
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.judgment.answers import JudgmentError, JudgmentResult
from mindroom.judgment.client import JudgmentClient
from mindroom.judgment.evaluator import BatchEvaluator, _logged_evaluator, create_judgment_evaluator
from mindroom.judgment.openai_decisions import OPENAI_DECISIONS
from mindroom.judgment.rerank import _JudgmentReranker, create_judgment_reranker
from mindroom.judgment.state import (
    JudgmentMessage,
    JudgmentQuestion,
    JudgmentRequest,
    build_batch_request,
    build_judgment_request,
)
from mindroom.knowledge.retrieval import Candidate, Selection, retrieve
from mindroom.model_defaults import OPENAI_DECISIONS_MODEL
from mindroom.redaction import REDACTION_FAILED
from tests.judgment_helpers import install_judgment_post
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

_SECRET = "ghp_abcdefghijklmnopqrstuvwxyz0123456789AB"  # noqa: S105


def _answers(probabilities: dict[str, float | None]) -> Callable[[list[str]], list[dict[str, Any]]]:
    """Answer each posted question by name; ``None`` refuses it."""

    def answer(names: list[str]) -> list[dict[str, Any]]:
        return [
            {"type": "refusal", "name": name}
            if probabilities[name] is None
            else {"type": "predicate", "name": name, "probability": probabilities[name]}
            for name in names
        ]

    return answer


def _reranker(
    answer: Callable[[list[str]], list[dict[str, Any]]] | None,
    seen: list[httpx.Request],
    *,
    gate: bool = False,
) -> _JudgmentReranker:
    """A reranker on the real OpenAI Decisions wire; a ``None`` answer fails with HTTP 500."""

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        posted = json.loads(request.content)
        if answer is None:
            return httpx.Response(500)
        names = [question["name"] for question in posted["questions"]]
        usage = {"input_tokens": 10, "output_tokens": 0}
        return httpx.Response(200, json={"answers": answer(names), "model": OPENAI_DECISIONS_MODEL, "usage": usage})

    client = JudgmentClient(api_key="synthetic", wire=OPENAI_DECISIONS, transport=httpx.MockTransport(respond))
    batch = BatchEvaluator(
        evaluate=partial(client.judge_many, owner="root:rerank", allow_network=True),
        fits=client.batch_fits,
    )
    return _JudgmentReranker(batch, gate=gate)


@pytest.mark.asyncio
async def test_one_request_for_all_candidates() -> None:
    """Every candidate is one predicate of a single request about the query."""
    seen: list[httpx.Request] = []
    reranker = _reranker(_answers({"c0": 0.9, "c1": 0.2, "c2": 0.5}), seen)
    await reranker.ascore("Where do I park?", ["Park in lot B.", "Lunch is at noon.", "Lot B opens at 8."])

    assert len(seen) == 1
    posted = json.loads(seen[0].content)
    assert posted["input"] == [{"role": "user", "content": "user: Where do I park?"}]
    questions = posted["questions"]
    assert [question["name"] for question in questions] == ["c0", "c1", "c2"]
    instructions = questions[0]["instructions"]
    assert instructions.startswith("Passage: Park in lot B.\nWould this passage help reply to the user's message?")
    assert "True when: It states a fact, preference, decision or instruction the reply should use." in instructions
    assert "False when: It is unrelated, or only shares a topic or words with the message." in instructions


@pytest.mark.asyncio
async def test_scores_follow_document_order() -> None:
    """Scores line up with the documents even when the provider answers in another order."""
    shuffled = _reranker(lambda names: _answers({"c0": 0.1, "c1": 0.7, "c2": 0.4})(names)[::-1], [])
    scores = await shuffled.ascore("query", ["a", "b", "c"])
    assert scores == [0.1, 0.7, 0.4]


@pytest.mark.asyncio
async def test_refused_candidate_scores_zero() -> None:
    """A refused question scores 0.0 while the others keep their probabilities."""
    scores = await _reranker(_answers({"c0": 0.9, "c1": None, "c2": 0.6}), []).ascore("query", ["a", "b", "c"])
    assert scores == [0.9, 0.0, 0.6]


@pytest.mark.asyncio
async def test_secret_in_candidate_is_sent_redacted() -> None:
    """A credential in a candidate or the query never leaves; the redacted candidate is still judged."""
    seen: list[httpx.Request] = []
    reranker = _reranker(_answers({"c0": 0.7, "c1": 0.3}), seen)
    scores = await reranker.ascore(f"Is {_SECRET} still valid?", [f"The deploy token is {_SECRET}.", "Unrelated."])

    assert all(_SECRET not in request.content.decode() for request in seen)
    assert "redacted" in json.loads(seen[0].content)["questions"][0]["instructions"]
    assert scores == [0.7, 0.3]


def _straddling(offset: int) -> str:
    """A text over the clip length whose secret starts ``offset`` characters into it."""
    return "." * offset + f" {_SECRET} " + "." * (3_000 - offset)


def _secret_fragments(body: str) -> list[str]:
    """Every 8-character piece of the secret that appears in a posted body."""
    pieces = {_SECRET[start : start + 8] for start in range(len(_SECRET) - 7)}
    return sorted(piece for piece in pieces if piece in body)


# A 3,044-character text keeps [0, 1000) and [2044, 3044); offsets 990 and 2024 put the secret across each edge.
_CLIP_EDGES = [990, 2_024]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_query", [False, True])
@pytest.mark.parametrize("offset", _CLIP_EDGES)
async def test_secret_across_a_clip_edge_never_leaves(offset: int, in_query: bool) -> None:
    """A credential cut by the clip window of a candidate or the query is redacted before clipping, and still judged."""
    seen: list[httpx.Request] = []
    text = _straddling(offset)
    query, documents = (text, ["a"]) if in_query else ("query", [text])
    scores = await _reranker(_answers({"c0": 0.7}), seen).ascore(query, documents)

    assert _secret_fragments(seen[0].content.decode()) == []
    assert scores == [0.7]


@pytest.mark.asyncio
async def test_candidates_past_the_byte_cap_score_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """The most leading candidates one posted body holds are judged, found in few builds; the rest score 0.0.

    The query is sized so that one more candidate still fits the canonical request but not the posted wire body.
    """
    built: list[tuple[list[JudgmentQuestion], str]] = []

    def recording_build(questions: Sequence[JudgmentQuestion], message: str, *, instructions: str) -> JudgmentRequest:
        built.append((list(questions), message))
        return build_batch_request(questions, message, instructions=instructions)

    monkeypatch.setattr(judgment_rerank, "build_batch_request", recording_build)
    seen: list[httpx.Request] = []
    reranker = _reranker(lambda names: _answers(dict.fromkeys(names, 0.9))(names), seen)
    documents = [f"passage {index} " + "lorem ipsum dolor sit amet " * 80 for index in range(200)]
    scores = await reranker.ascore("query " + "q" * 1000, documents)

    judged = len(json.loads(seen[0].content)["questions"])
    assert 0 < judged < len(documents)
    assert len(seen[0].content) <= 128_000
    assert scores == [0.9] * judged + [0.0] * (len(documents) - judged)
    [(questions, message), *_] = built
    one_more = build_batch_request(questions[: judged + 1], message, instructions="")
    assert one_more.complete
    assert not reranker.batch.fits(one_more)
    assert len(built) <= 10


@pytest.mark.asyncio
async def test_query_redaction_cannot_read_raises_without_a_request() -> None:
    """A query too long for the redactor raises, so retrieval keeps the hybrid selection."""
    seen: list[httpx.Request] = []
    with pytest.raises(JudgmentError):
        await _reranker(_answers({"c0": 0.9}), seen).ascore("x" * 70_000, ["a"])
    assert seen == []


@pytest.mark.asyncio
async def test_candidate_redaction_cannot_read_is_not_sent_and_scores_zero() -> None:
    """A candidate too long for the redactor is left out of the request and scores 0.0; the others are judged."""
    seen: list[httpx.Request] = []
    reranker = _reranker(_answers({"c0": 0.9, "c2": 0.8}), seen)
    scores = await reranker.ascore("query", ["a", "y" * 70_000, "c"])

    posted = seen[0].content.decode()
    assert [question["name"] for question in json.loads(posted)["questions"]] == ["c0", "c2"]
    assert REDACTION_FAILED not in posted
    assert scores == [0.9, 0.0, 0.8]


@pytest.mark.asyncio
async def test_a_passage_that_ends_like_a_credential_key_is_left_out_alone() -> None:
    """A passage the redactor reads as clean, but whose question it would redact, is not sent and scores 0.0.

    Wrapped in its question, a passage ending in ``password:`` reads as that password's key followed by a value, so
    the question would fail the request's redaction check; the other candidates are still judged.
    """
    seen: list[httpx.Request] = []
    reranker = _reranker(_answers({"c0": 0.9, "c2": 0.8}), seen)
    scores = await reranker.ascore("query", ["a", "Remember the password:", "c"])

    assert [question["name"] for question in json.loads(seen[0].content)["questions"]] == ["c0", "c2"]
    assert scores == [0.9, 0.0, 0.8]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "documents",
    [["Remember the password:"], ["Remember the password:", "y" * 70_000]],
    ids=["single", "several"],
)
async def test_no_candidate_left_to_send_scores_all_zero_without_a_request(documents: list[str]) -> None:
    """When every candidate is left out, each scores 0.0, so the threshold drops them instead of keeping hybrid order."""
    seen: list[httpx.Request] = []
    scores = await _reranker(_answers({"c0": 0.9}), seen).ascore("query", documents)

    assert scores == [0.0] * len(documents)
    assert seen == []


@pytest.mark.asyncio
async def test_blank_query_raises_even_with_no_candidate_left_to_send() -> None:
    """An invalid query still raises when no candidate would have been sent."""
    with pytest.raises(JudgmentError):
        await _reranker(_answers({"c0": 0.9}), []).ascore("   ", ["Remember the password:"])


@pytest.mark.asyncio
async def test_backend_failure_raises() -> None:
    """A failed batch raises with its retryability, so retrieval falls back to the hybrid selection."""
    with pytest.raises(JudgmentError) as error:
        await _reranker(None, []).ascore("query", ["a", "b"])
    assert (error.value.failure, error.value.retryable) == ("http_error", True)


@pytest.mark.asyncio
async def test_blank_query_raises_without_a_request() -> None:
    """A request that cannot be built for a reason other than its size raises instead of dropping candidates."""
    seen: list[httpx.Request] = []
    with pytest.raises(JudgmentError):
        await _reranker(_answers({"c0": 0.9}), seen).ascore("   ", ["a"])
    assert seen == []


@pytest.mark.asyncio
async def test_gate_caps_every_score() -> None:
    """With the gate, every candidate scores at most the gate question's probability, asked in the same request."""
    seen: list[httpx.Request] = []
    reranker = _reranker(_answers({"c0": 0.9, "c1": 0.1, "g": 0.2}), seen, gate=True)
    scores = await reranker.ascore("query", ["a", "b"])

    assert len(seen) == 1
    assert [question["name"] for question in json.loads(seen[0].content)["questions"]] == ["c0", "c1", "g"]
    assert scores == [0.2, 0.1]


def test_missing_credential_builds_no_reranker(tmp_path: Path) -> None:
    """Without an API key neither judgment provider builds a reranker, and a configured one fails to build."""
    paths = test_runtime_paths(tmp_path)
    for provider in ("typesafe", "openai_decisions"):
        settings = Config.model_validate({"reranker": {"provider": provider}}).reranker
        assert isinstance(settings, (TypeSafeJudgmentConfig, OpenAIDecisionsJudgmentConfig))
        assert create_judgment_reranker(settings, paths) is None
        with pytest.raises(RuntimeError, match=provider):
            rerank_module._create_reranker(settings, paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("recall_threshold", [None, 0.55])
async def test_reranker_threshold_is_independent_of_the_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recall_threshold: float | None,
) -> None:
    """The same probability provider can score recall on its own threshold without changing a registered judge."""
    config = Config.model_validate(
        {
            "reranker": {
                "provider": "openai_decisions",
                **({"threshold": recall_threshold} if recall_threshold is not None else {}),
            },
            "judgments": {"default": {"provider": "openai_decisions"}},
        },
    )
    assert isinstance(config.reranker, OpenAIDecisionsJudgmentConfig)
    expected = 0.3 if recall_threshold is None else recall_threshold
    assert config.reranker.threshold == expected
    assert "threshold" not in config.judgments["default"].model_dump()

    async def post(_self: JudgmentClient, body: bytes) -> bytes:
        names = [question["name"] for question in json.loads(body)["questions"]]
        return json.dumps(
            {
                "answers": _answers(dict.fromkeys(names, 0.61))(names),
                "model": OPENAI_DECISIONS_MODEL,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        ).encode()

    install_judgment_post(monkeypatch, post)
    paths = test_runtime_paths(tmp_path)
    get_runtime_shared_credentials_manager(paths).save_credentials("openai", {"api_key": "stored-openai-key"})
    reranker = rerank_module._create_reranker(config.reranker, paths)
    assert isinstance(reranker, _JudgmentReranker)
    question = JudgmentQuestion(
        id="reply",
        instructions="Should the assistant reply?",
        when_true="Yes",
        when_false="No",
    )
    evaluate = create_judgment_evaluator(
        config.judgments["default"],
        config,
        paths,
        owner="agent",
        question_id=question.id,
        threshold=0.8,
    )
    assert evaluate is not None
    request = build_judgment_request(question, (JudgmentMessage("user", "Hello"),), instructions="")

    with capture_logs() as logs:
        assert await reranker.ascore("Where do I park?", ["Lot B."]) == [0.61]
        assert (await evaluate(request)).decision is False

    assert [entry["threshold"] for entry in logs if entry["event"] == "Judgment evaluated"] == [expected, 0.8]


@pytest.mark.asyncio
async def test_outer_deadline_cancellation_logs_both_judgment_and_retrieval() -> None:
    """An outer retrieval deadline cancels the judgment evaluator and logs both the cancelled evaluation and fallback."""
    settings = OpenAIDecisionsJudgmentConfig(provider="openai_decisions")

    async def stall(_request: JudgmentRequest) -> JudgmentResult[tuple[float | None, ...]]:
        await asyncio.Event().wait()
        msg = "unreachable"
        raise AssertionError(msg)

    batch = BatchEvaluator(
        evaluate=_logged_evaluator(stall, settings, question_id="batch", threshold=0.3, kind="batch"),
        fits=lambda _request: True,
    )
    reranker = _JudgmentReranker(batch)
    candidates = [
        Candidate("a", "First passage.", 0.9),
        Candidate("b", "Second passage.", 0.8),
        Candidate("c", "Third passage.", 0.5),
    ]

    with capture_logs() as logs:
        kept = await retrieve(
            "Where do I park?",
            candidates,
            Selection(limit=2),
            reranker=reranker,
            deadline_seconds=0.02,
        )

    assert kept == candidates[:2]
    [evaluated] = [entry for entry in logs if entry["event"] == "Judgment evaluated"]
    assert evaluated["question"] == "batch"
    assert evaluated["backend"] == "openai_decisions"
    assert evaluated["failure"] == "cancelled"
    assert evaluated["model"] is None
    assert evaluated["model_alias"] is None
    assert evaluated["decision"] is None
    assert evaluated["probability"] is None
    assert evaluated["threshold"] == 0.3
    assert evaluated["input_tokens"] is None
    assert evaluated["output_tokens"] is None
    assert evaluated["state_bytes"] > 0
    assert evaluated["incomplete_reason"] is None
    assert isinstance(evaluated["latency_ms"], int)
    assert evaluated["latency_ms"] >= 0

    [warning] = [entry for entry in logs if entry["event"] == "Reranking failed; keeping search order"]
    assert warning["error"] == "TimeoutError"
    assert isinstance(warning["latency_ms"], int)
    assert warning["latency_ms"] >= 0
    assert warning["candidate_count"] == len(candidates)
    assert warning["deadline_seconds"] == 0.02
