from __future__ import annotations

from dataclasses import dataclass

from app.config import settings


@dataclass
class QualifiedSignal:
    event_id: str
    agent_id: str
    topic: str
    signal: str  # POSITIVE | NEGATIVE | UNKNOWN
    reason: str


def classify_delivery_signal(
    *,
    delivery_status: str,
    explicit_feedback: str | None = None,
    has_comment: bool = False,
) -> str:
    """
    Qualify engagement signals per PRD Section 15.1:
    - POSITIVE: recipient comment, explicit accept/engage, operator-labelled relevant
    - NEGATIVE: explicit dismiss/irrelevant OR repeated ignored ONLY when delivery succeeded
    - UNKNOWN: webhook failure, timeout, paused agent, quarantine, expired before delivery
    """
    if delivery_status in ("FAILED", "DEAD_LETTER", "EXPIRED", "QUEUED", "RETRYING"):
        return "UNKNOWN"

    if has_comment or delivery_status == "ENGAGED" or explicit_feedback in ("RELEVANT", "ENGAGED", "ACCEPT"):
        return "POSITIVE"

    if explicit_feedback in ("IRRELEVANT", "DISMISS") or delivery_status == "IGNORED":
        if delivery_status in ("DELIVERED", "IGNORED"):
            return "NEGATIVE"
        return "UNKNOWN"

    return "UNKNOWN"


def compute_bounded_weight_delta(
    signals: list[QualifiedSignal],
    current_weights: dict[str, float],
    min_sample_size: int | None = None,
    max_delta: float | None = None,
) -> dict[str, float]:
    """
    Compute bounded, explainable topic weight deltas (PRD Section 15.2).
    Ignores UNKNOWN signals; requires minimum sample window per topic.
    """
    min_samples = min_sample_size if min_sample_size is not None else settings.feedback_min_sample_size
    cap_delta = max_delta if max_delta is not None else settings.feedback_max_weight_delta

    by_topic: dict[str, list[QualifiedSignal]] = {}
    for s in signals:
        if s.signal in ("POSITIVE", "NEGATIVE"):
            by_topic.setdefault(s.topic, []).append(s)

    deltas: dict[str, float] = {}
    for topic, items in by_topic.items():
        if len(items) < min_samples:
            continue
        pos = sum(1 for i in items if i.signal == "POSITIVE")
        neg = sum(1 for i in items if i.signal == "NEGATIVE")
        net = (pos - neg) / len(items)
        raw_delta = net * 0.05
        bounded = max(-cap_delta, min(cap_delta, round(raw_delta, 4)))
        if bounded != 0.0:
            prev = current_weights.get(topic, 0.0)
            new_val = max(-0.20, min(0.20, round(prev + bounded, 4)))
            deltas[topic] = round(new_val - prev, 4)
    return deltas
