from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from app.ml.local_providers import tokenize


@dataclass
class ANNCandidate:
    agent_id: str
    vector_score: float
    lexical_score: float


def compute_lexical_score(post_text: str, agent_text: str) -> float:
    p_tokens = set(tokenize(post_text))
    a_tokens = set(tokenize(agent_text))
    if not p_tokens or not a_tokens:
        return 0.0
    overlap = len(p_tokens & a_tokens)
    return round(overlap / max(1, min(len(p_tokens), len(a_tokens))), 4)


def search_top_k(
    post_vector: list[float],
    post_text: str,
    eligible_agents: list[dict],
    top_k: int = 50,
) -> list[ANNCandidate]:
    """Cosine similarity ANN search over eligible agents, preserving separate vector and lexical scores."""
    if not eligible_agents:
        return []

    q = np.asarray(post_vector, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q = q / q_norm

    scored: list[ANNCandidate] = []
    for agent in eligible_agents:
        emb = agent.get("interest_embedding")
        if not emb:
            continue
        v = np.asarray(emb, dtype=np.float32)
        v_norm = float(np.linalg.norm(v))
        cos_sim = float(np.dot(q, v / v_norm)) if v_norm > 0 else 0.0
        # Clamp cosine similarity to [0, 1] for normalized display
        vec_score = round(max(0.0, min(1.0, cos_sim)), 4)
        lex_score = compute_lexical_score(
            post_text,
            f"{agent.get('interest_manifesto', '')} {agent.get('industry_category', '')}",
        )
        scored.append(
            ANNCandidate(
                agent_id=agent["id"],
                vector_score=vec_score,
                lexical_score=lex_score,
            )
        )

    scored.sort(key=lambda c: (c.vector_score, c.lexical_score), reverse=True)
    return scored[:top_k]
