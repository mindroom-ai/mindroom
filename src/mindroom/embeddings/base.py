"""The embedder interface every MindRoom semantic index embeds through."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from mindroom.room_model_policy import RoomModelPolicyViolation, active_lock_policy, policy_allows_embedder

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config

#: Why a text is embedded; models such as EmbeddingGemma 2 embed queries and documents with different prompts.
EmbeddingPurpose = Literal["query", "document"]


class Embedder(Protocol):
    """Embed texts for one purpose.

    Implementations return exactly one non-empty vector per text, in input order, and raise
    ``EmbedderRequestError`` instead of returning an empty or partial result; a provider failure's error comes from
    ``embedder_request_error``, so it says whether a retry may succeed.
    """

    @property
    def sends_batches(self) -> bool:
        """Return whether one provider request can carry several texts."""
        ...

    def embed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text."""
        ...

    async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text without blocking the event loop."""
        ...


class EmbedderPolicy:
    """A configured embedder checks the active scope each time it is used."""

    policy_config: Config

    def check_policy(self) -> None:
        """Reject a direct embedding call that would bypass a room's lock."""
        if not policy_allows_embedder(self.policy_config, active_lock_policy()):
            msg = "The configured embedder is not permitted by the room model lock"
            raise RoomModelPolicyViolation(msg)


def embedding_allowed(embedder: Embedder) -> bool:
    """Whether the current room scope permits embedding with this index's client."""
    policy = active_lock_policy()
    return policy is None or (
        isinstance(embedder, EmbedderPolicy) and policy_allows_embedder(embedder.policy_config, policy)
    )
