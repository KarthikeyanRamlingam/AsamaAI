from __future__ import annotations

import hashlib
import math
import re
import time
import numpy as np

from app.ml.interfaces import EmbeddingResult, RerankResult


# Curated B2B intent & industry concept clusters to capture cross-domain business semantics
B2B_CONCEPT_CLUSTERS: dict[str, set[str]] = {
    "payments_fintech": {
        "payment", "payments", "upi", "wallet", "card", "credit", "debit", "fintech",
        "cashback", "checkout", "merchant", "settlement", "emi", "bnpl", "bank", "banking",
    },
    "food_qcommerce": {
        "food", "delivery", "restaurant", "dining", "meal", "grocery", "qcommerce",
        "quick", "order", "orders", "swiggy", "zomato", "kitchen",
    },
    "ecommerce_retail": {
        "ecommerce", "e-commerce", "retail", "shopping", "marketplace", "seller", "brand",
        "catalog", "consumer", "cart", "flipkart", "apparel", "electronics",
    },
    "promotions_festive": {
        "promotion", "promotions", "discount", "discounts", "offer", "offers", "deal",
        "deals", "festive", "diwali", "seasonal", "sale", "coupon", "voucher", "reward", "rewards",
    },
    "partnerships_cobrand": {
        "partnership", "partnerships", "partner", "co-branded", "cobranded", "alliance",
        "integration", "joint", "campaign", "loyalty", "cross-sell", "sponsor",
    },
    "automotive_mobility": {
        "auto", "automotive", "vehicle", "vehicles", "ev", "electric", "scooter",
        "motorcycle", "two-wheeler", "dealer", "dealership", "fleet", "mobility", "bajaj",
    },
    "manufacturing_supply": {
        "manufacturing", "oem", "supplier", "component", "components", "factory",
        "industrial", "logistics", "warehouse", "freight", "procurement", "inventory",
    },
    "saas_cloud_ai": {
        "saas", "cloud", "api", "software", "enterprise", "ai", "automation", "security",
        "compliance", "analytics", "platform", "infrastructure",
    },
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "our",
    "are", "was", "were", "will", "may", "can", "eligible", "made", "through",
    "interested", "opportunities", "business", "company", "service", "services",
    "offering", "flat", "off", "on", "in", "of", "to", "a", "an", "is", "as",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def extract_concepts(tokens: list[str]) -> set[str]:
    token_set = set(tokens)
    matched: set[str] = set()
    for concept, vocab in B2B_CONCEPT_CLUSTERS.items():
        if token_set & vocab:
            matched.add(concept)
    return matched


class LocalEmbeddingProvider:
    """Deterministic 384-dim semantic + concept-projected embedding provider for local/offline MVP."""

    def __init__(self, model_id: str = "asama-local-b2b-v1", dimension: int = 384) -> None:
        self.model_id = model_id
        self.dimension = dimension

    def embed(self, text: str) -> EmbeddingResult:
        t0 = time.perf_counter()
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = tokenize(text)

        # 1. Token + bigram feature hashing into first 320 dims
        hash_dims = self.dimension - 64
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for idx_pos, feat in enumerate(features):
            h = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(h[:4], "big") % hash_dims
            sign = 1.0 if (h[4] % 2 == 0) else -1.0
            weight = 1.2 if "_" not in feat else 0.7
            vec[bucket] += sign * weight

        # 2. Concept cluster projection into last 64 dims (strong semantic bridge)
        concepts = extract_concepts(tokens)
        concept_names = sorted(B2B_CONCEPT_CLUSTERS.keys())
        for i, cname in enumerate(concept_names):
            if cname in concepts:
                base = hash_dims + (i * 6) % 64
                vec[base] += 2.5
                vec[(base + 1) % self.dimension] += 1.5

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return EmbeddingResult(
            vector=vec.astype(float).tolist(),
            model_id=self.model_id,
            dimension=self.dimension,
            latency_ms=round(latency_ms, 3),
        )


class LocalRerankerProvider:
    """Cross-feature B2B reranker producing calibrated [0,1] scores and explainable reason codes."""

    def __init__(self, model_id: str = "asama-cross-scorer-v1") -> None:
        self.model_id = model_id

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
    ) -> RerankResult:
        t0 = time.perf_counter()
        post_text = f"{post_title} {post_content} {post_category} {' '.join(post_tags)}"
        agent_text = f"{agent_manifesto} {agent_industry}"

        post_tokens = set(tokenize(post_text))
        agent_tokens = set(tokenize(agent_text))
        post_concepts = extract_concepts(list(post_tokens))
        agent_concepts = extract_concepts(list(agent_tokens))

        reason_codes: list[str] = []

        # Lexical overlap (Jaccard-weighted)
        shared_tokens = post_tokens & agent_tokens
        lexical_ratio = len(shared_tokens) / max(1, min(len(post_tokens), len(agent_tokens)))

        # Concept overlap (cross-domain business intent)
        shared_concepts = post_concepts & agent_concepts
        concept_ratio = len(shared_concepts) / max(1, len(post_concepts)) if post_concepts else 0.0

        # Industry & category synergy
        synergy = 0.0
        cat_lower = post_category.lower()
        ind_lower = agent_industry.lower()
        if "promotion" in cat_lower and any(
            k in ind_lower for k in ("payment", "fintech", "commerce", "retail", "bank", "food")
        ):
            synergy += 0.16
            reason_codes.append("CATEGORY_INDUSTRY_SYNERGY")
        elif "partnership" in cat_lower:
            synergy += 0.12
            reason_codes.append("PARTNERSHIP_INTENT_ALIGNED")

        if "promotions_festive" in shared_concepts:
            synergy += 0.10
            reason_codes.append("PROMOTION_INTENT_MATCH")

        if shared_concepts:
            reason_codes.append(f"CONCEPT_MATCH:{'+'.join(sorted(shared_concepts)[:2])}")

        if len(shared_tokens) >= 2:
            reason_codes.append("LEXICAL_TERM_OVERLAP")

        # Bounded topic weight adjustment from ProfileUpdateService
        weight_boost = 0.0
        if topic_weights:
            cat_weight = topic_weights.get(post_category.upper(), 0.0)
            tag_weights = [topic_weights.get(t.lower(), 0.0) for t in post_tags]
            raw_adj = cat_weight + (sum(tag_weights) / max(1, len(tag_weights)) if tag_weights else 0.0)
            weight_boost = max(-0.15, min(0.15, raw_adj))
            if weight_boost > 0.01:
                reason_codes.append("FEEDBACK_POSITIVE_WEIGHT")
            elif weight_boost < -0.01:
                reason_codes.append("FEEDBACK_NEGATIVE_WEIGHT")

        raw_score = (0.48 * concept_ratio) + (0.34 * min(1.0, lexical_ratio * 2.2)) + synergy + weight_boost
        # Smooth saturation into [0.02, 0.99]
        calibrated = max(0.02, min(0.99, round(raw_score, 4)))

        if not reason_codes:
            reason_codes.append("LOW_SEMANTIC_OVERLAP" if calibrated < 0.75 else "SEMANTIC_MATCH")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        evidence = f"shared_concepts={sorted(shared_concepts)}, shared_tokens={sorted(list(shared_tokens))[:5]}"
        return RerankResult(
            score=calibrated,
            model_id=self.model_id,
            reason_codes=reason_codes,
            evidence=evidence,
            latency_ms=round(latency_ms, 3),
        )
