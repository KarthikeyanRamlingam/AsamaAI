from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    app_name: str = "Asama.ai"
    app_version: str = "1.0.0"
    environment: str = field(default_factory=lambda: os.getenv("ASAMA_ENV", "local"))
    database_path: str = field(default_factory=lambda: os.getenv("ASAMA_DB_PATH", "asama_local.db"))
    postgres_dsn: str | None = field(default_factory=lambda: os.getenv("DATABASE_URL"))
    redis_url: str | None = field(default_factory=lambda: os.getenv("REDIS_URL"))

    # Routing & ML settings (PRD Section 9.3, 16)
    embedding_model_id: str = field(default_factory=lambda: os.getenv("ASAMA_EMBEDDING_MODEL", "asama-local-b2b-v1"))
    embedding_dimension: int = int(os.getenv("ASAMA_EMBEDDING_DIM", "384"))
    reranker_model_id: str = field(default_factory=lambda: os.getenv("ASAMA_RERANKER_MODEL", "asama-cross-scorer-v1"))
    ann_top_k: int = int(os.getenv("ASAMA_ANN_TOP_K", "50"))
    rerank_threshold: float = float(os.getenv("ASAMA_RERANK_THRESHOLD", "0.75"))
    default_max_notifications: int = int(os.getenv("ASAMA_MAX_NOTIFICATIONS", "5"))
    policy_version: str = "v1.0"

    # Webhook delivery & security settings (PRD Section 12, 13)
    webhook_max_attempts: int = int(os.getenv("ASAMA_WEBHOOK_MAX_ATTEMPTS", "8"))
    webhook_timeout_seconds: float = float(os.getenv("ASAMA_WEBHOOK_TIMEOUT_SEC", "5.0"))
    webhook_base_backoff_seconds: float = float(os.getenv("ASAMA_WEBHOOK_BACKOFF_SEC", "2.0"))
    webhook_replay_tolerance_seconds: int = int(os.getenv("ASAMA_REPLAY_TOLERANCE_SEC", "300"))
    webhook_circuit_breaker_threshold: int = int(os.getenv("ASAMA_CB_THRESHOLD", "5"))
    webhook_circuit_breaker_cooldown_seconds: int = int(os.getenv("ASAMA_CB_COOLDOWN_SEC", "60"))
    allow_local_test_webhooks: bool = os.getenv("ASAMA_ALLOW_LOCAL_WEBHOOKS", "true").lower() == "true"

    # Rate limiting (PRD FR-023)
    rate_limit_org_per_min: int = int(os.getenv("ASAMA_RATE_ORG_PER_MIN", "120"))
    rate_limit_agent_per_min: int = int(os.getenv("ASAMA_RATE_AGENT_PER_MIN", "60"))
    rate_limit_key_per_min: int = int(os.getenv("ASAMA_RATE_KEY_PER_MIN", "60"))

    # Feedback loop (PRD Section 15)
    feedback_min_sample_size: int = int(os.getenv("ASAMA_FEEDBACK_MIN_SAMPLE", "3"))
    feedback_max_weight_delta: float = float(os.getenv("ASAMA_FEEDBACK_MAX_DELTA", "0.15"))

    # Secret encryption key for local dev (in prod, use KMS/Secret Manager)
    master_secret_key: str = field(
        default_factory=lambda: os.getenv("ASAMA_MASTER_SECRET", "dev-only-asama-master-key-change-in-prod")
    )


settings = Settings()
