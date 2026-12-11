from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class EmbeddingResult:
    vector: list[float]
    model_id: str
    dimension: int
    latency_ms: float


@dataclass
class RerankResult:
    score: float
    model_id: str
    reason_codes: list[str] = field(default_factory=list)
    evidence: str | None = None
    latency_ms: float = 0.0


class EmbeddingProvider(Protocol):
    model_id: str
    dimension: int

    def embed(self, text: str) -> EmbeddingResult: ...


class RerankerProvider(Protocol):
    model_id: str

    def score(
        self,
        *,
        post_title: str,
        post_content: str,
        post_category: str,
        post_tags: list[str],
        agent_manifesto: str,
        agent_industry: str,
        topic_weights: dict[str, float] | None = None,
    ) -> RerankResult: ...
