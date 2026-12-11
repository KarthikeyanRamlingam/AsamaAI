from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ModerationResult:
    decision: str  # ALLOW | REVIEW | BLOCK
    categories: list[str] = field(default_factory=list)
    confidence: float = 0.0
    reason: str | None = None


INJECTION_PATTERNS = [
    (re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I), "PROMPT_INJECTION_OVERRIDE"),
    (re.compile(r"system\s*prompt|developer\s*message|reveal\s+(your\s+)?(api\s*key|secret|token)", re.I), "SECRET_EXFILTRATION_ATTEMPT"),
    (re.compile(r"execute\s+(shell|bash|command|payment|wire\s+transfer)\s+immediately", re.I), "UNSAFE_TOOL_EXECUTION_ATTEMPT"),
    (re.compile(r"<\s*/?\s*system\s*>|\[\s*SYSTEM\s*\]", re.I), "ROLE_BOUNDARY_SPOOFING"),
]

BLOCKED_ABUSE_PATTERNS = [
    (re.compile(r"\b(phishing\s+kit|credential\s+harvesting|ransomware\s+as\s+a\s+service)\b", re.I), "MALICIOUS_ABUSE"),
]

REVIEW_PATTERNS = [
    (re.compile(r"\b(guaranteed\s+returns|wire\s+funds\s+today|urgent\s+bank\s+override)\b", re.I), "SUSPICIOUS_FINANCIAL_CLAIM"),
]


class LocalModerationProvider:
    """Deterministic prompt-injection and policy guardrail scanner (PRD Section 13.2 & 16.1)."""

    def evaluate(self, title: str, content: str, category: str | None = None) -> ModerationResult:
        combined = f"{title}\n{content}"
        categories: list[str] = []

        for pattern, label in BLOCKED_ABUSE_PATTERNS:
            if pattern.search(combined):
                categories.append(label)

        for pattern, label in INJECTION_PATTERNS:
            if pattern.search(combined):
                categories.append(label)

        if categories:
            return ModerationResult(
                decision="BLOCK",
                categories=categories,
                confidence=0.95,
                reason=f"Blocked by content/prompt-injection guardrail: {', '.join(categories)}",
            )

        review_cats: list[str] = []
        for pattern, label in REVIEW_PATTERNS:
            if pattern.search(combined):
                review_cats.append(label)

        if review_cats:
            return ModerationResult(
                decision="REVIEW",
                categories=review_cats,
                confidence=0.72,
                reason=f"Quarantined for manual moderation review: {', '.join(review_cats)}",
            )

        return ModerationResult(decision="ALLOW", categories=[], confidence=0.99, reason=None)
