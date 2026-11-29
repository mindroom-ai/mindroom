"""The retrieval stage every search shares: rerank its candidates when a reranker is set, then keep the leading ones."""

from __future__ import annotations

import asyncio
import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING

from mindroom.hooks.execution import tool_judgment_observer
from mindroom.judgment.answers import JudgmentError
from mindroom.judgment.observation import bind_judgment_observer
from mindroom.logging_config import get_logger
from mindroom.token_counting.counts import count
from mindroom.token_counting.families import o200k_counter
from mindroom.tool_system.context_scope import get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.knowledge.rerank import Reranker

logger = get_logger(__name__)


class _InvalidScoresError(ValueError):
    """The reranker returned a wrong number of scores, or one the selection cannot read."""


# Absorbs float rounding, so a hit exactly ``hybrid_score_gap`` below the top hit is kept.
_SCORE_GAP_TOLERANCE = 1e-9
_O200K_COUNTER = o200k_counter()


@dataclass(frozen=True)
class Candidate[T]:
    """One search result on its way through retrieval."""

    item: T
    #: What a reranker reads and the token budget counts.
    text: str
    #: The hybrid score going in, the reranker's score coming out of a reranked retrieval.
    score: float


@dataclass(frozen=True)
class Selection:
    """Which leading candidates a retrieval keeps; the first candidate that fails a rule ends the selection."""

    limit: int
    #: The o200k tokens the kept texts may take in total.
    token_budget: int | None = None
    #: Without reranking, keep candidates whose hybrid score is within this of the best one's.
    hybrid_score_gap: float | None = None
    #: After reranking, keep candidates the reranker scored at or above this.
    min_rerank_score: float | None = None


def o200k_tokens(text: str) -> int:
    """Return the o200k tokens of ``text``: exact once the encoder has loaded, a quarter per character before.

    Never waits for the tokenizer, which loads in the background.
    """
    return count(_O200K_COUNTER, text)


async def retrieve[T](
    query: str,
    candidates: Sequence[Candidate[T]],
    selection: Selection,
    *,
    reranker: Reranker | None = None,
    deadline_seconds: float | None = None,
) -> list[Candidate[T]]:
    """Return the leading candidates ``selection`` keeps, in the reranker's order when one is set.

    A reranker that raises, passes ``deadline_seconds``, or does not return one score per candidate, each finite or
    ``-inf`` (its mark for a candidate it could not judge, which ranks last and passes no threshold), leaves the
    candidates in their given order, selected by their hybrid scores; so does a finite score outside [0, 1] when
    ``min_rerank_score`` reads the scores on that scale.
    """
    if reranker is None or not candidates:
        return _select(candidates, selection, reranked=False)
    started = perf_counter()
    try:
        tool_context = get_tool_runtime_context()
        observation = (
            nullcontext() if tool_context is None else bind_judgment_observer(tool_judgment_observer(tool_context))
        )
        with observation:
            scores = await asyncio.wait_for(reranker.ascore(query, [c.text for c in candidates]), deadline_seconds)
        # A threshold reads the scores on the [0, 1] scale; an order alone reads any finite scale.
        unit_interval = selection.min_rerank_score is not None
        if len(scores) != len(candidates) or not all(_valid(score, unit_interval=unit_interval) for score in scores):
            msg = f"reranker returned {len(scores)} scores for {len(candidates)} candidates, or an invalid one"
            raise _InvalidScoresError(msg)  # noqa: TRY301 - one fallback for every way reranking fails
    except (JudgmentError, TimeoutError, _InvalidScoresError) as exc:
        # Known failures can repeat every turn, such as a lasting outage; their cause needs no traceback.
        detail = str(exc)
        logger.warning(
            "Reranking failed; keeping search order",
            error=f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__,
            latency_ms=max(0, round((perf_counter() - started) * 1000)),
            candidate_count=len(candidates),
            deadline_seconds=deadline_seconds,
        )
        return _select(candidates, selection, reranked=False)
    except Exception:
        logger.warning(
            "Reranking failed; keeping search order",
            latency_ms=max(0, round((perf_counter() - started) * 1000)),
            candidate_count=len(candidates),
            deadline_seconds=deadline_seconds,
            exc_info=True,
        )
        return _select(candidates, selection, reranked=False)
    rescored = [replace(candidate, score=score) for candidate, score in zip(candidates, scores, strict=True)]
    return _select(sorted(rescored, key=lambda candidate: -candidate.score), selection, reranked=True)


def _valid(score: float, *, unit_interval: bool) -> bool:
    """Return whether ``score`` is ``-inf`` (unjudged) or on the scale the selection reads; NaN and +inf never are."""
    if score == -math.inf:
        return True
    return 0.0 <= score <= 1.0 if unit_interval else math.isfinite(score)


def _select[T](ranked: Sequence[Candidate[T]], selection: Selection, *, reranked: bool) -> list[Candidate[T]]:
    """Return the leading ``ranked`` candidates that pass every rule of ``selection``, up to the first that fails."""
    kept: list[Candidate[T]] = []
    tokens = 0
    for candidate in ranked[: max(selection.limit, 0)]:
        if reranked:
            threshold = selection.min_rerank_score
            if threshold is not None and candidate.score < threshold:
                break
        elif (
            selection.hybrid_score_gap is not None
            and ranked[0].score - candidate.score > selection.hybrid_score_gap + _SCORE_GAP_TOLERANCE
        ):
            break
        if selection.token_budget is not None:
            tokens += o200k_tokens(candidate.text)
            if tokens > selection.token_budget:
                break
        kept.append(candidate)
    return kept
