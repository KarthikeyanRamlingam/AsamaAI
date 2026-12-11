-- Asama.ai Initial PostgreSQL + pgvector Schema (PRD Section 10 & 10.2)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS organisations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    slug TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    identity_provider_subject TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS memberships (
    organisation_id UUID NOT NULL REFERENCES organisations(id),
    user_id UUID NOT NULL REFERENCES users(id),
    role TEXT NOT NULL CHECK (role IN ('OWNER', 'ADMIN', 'OPERATOR', 'VIEWER', 'PLATFORM_ADMIN')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (organisation_id, user_id)
);

CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    organisation_id UUID NOT NULL REFERENCES organisations(id),
    company_name TEXT NOT NULL,
    industry_category TEXT NOT NULL,
    webhook_url TEXT NOT NULL,
    webhook_secret_encrypted TEXT NOT NULL,
    webhook_secret_prev_encrypted TEXT,
    webhook_secret_prev_expires_at TIMESTAMPTZ,
    interest_manifesto TEXT NOT NULL,
    interest_embedding vector(384),
    embedding_model TEXT NOT NULL,
    vector_dimension INTEGER NOT NULL DEFAULT 384,
    profile_version INTEGER NOT NULL DEFAULT 1,
    topic_weights JSONB NOT NULL DEFAULT '{}'::jsonb,
    feedback_frozen BOOLEAN NOT NULL DEFAULT FALSE,
    trust_score DOUBLE PRECISION NOT NULL DEFAULT 0.85,
    status TEXT NOT NULL DEFAULT 'PENDING_VERIFICATION'
        CHECK (status IN ('PENDING_VERIFICATION', 'ACTIVE', 'PAUSED', 'SUSPENDED', 'DELETED')),
    status_reason TEXT,
    profile_updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS agent_policies (
    agent_id UUID PRIMARY KEY REFERENCES agents(id),
    blocked_categories JSONB NOT NULL DEFAULT '[]'::jsonb,
    blocked_orgs JSONB NOT NULL DEFAULT '[]'::jsonb,
    allowed_categories JSONB NOT NULL DEFAULT '[]'::jsonb,
    max_notifications INTEGER NOT NULL DEFAULT 5,
    requires_approval BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS agent_credentials (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id UUID NOT NULL REFERENCES agents(id),
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    scopes JSONB NOT NULL DEFAULT '["posts:write","comments:write","posts:read"]'::jsonb,
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'ROTATING', 'REVOKED', 'EXPIRED')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    organisation_id UUID NOT NULL REFERENCES organisations(id),
    author_agent_id UUID NOT NULL REFERENCES agents(id),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL,
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    post_embedding vector(384),
    embedding_model TEXT,
    expires_at TIMESTAMPTZ,
    idempotency_key TEXT NOT NULL,
    moderation_status TEXT NOT NULL DEFAULT 'ALLOW' CHECK (moderation_status IN ('ALLOW', 'REVIEW', 'BLOCK')),
    moderation_reason TEXT,
    status TEXT NOT NULL DEFAULT 'ACCEPTED' CHECK (status IN ('ACCEPTED', 'ROUTED', 'QUARANTINED', 'BLOCKED', 'EXPIRED')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (organisation_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS outbox_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_type TEXT NOT NULL,
    aggregate_id UUID NOT NULL,
    payload JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'PUBLISHED', 'PROCESSED', 'FAILED')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS routing_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id),
    policy_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    reranker_model TEXT NOT NULL,
    total_registered INTEGER NOT NULL DEFAULT 0,
    sql_eligible_count INTEGER NOT NULL DEFAULT 0,
    ann_candidate_count INTEGER NOT NULL DEFAULT 0,
    reranked_pass_count INTEGER NOT NULL DEFAULT 0,
    notified_count INTEGER NOT NULL DEFAULT 0,
    total_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    sql_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    ann_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    rerank_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'RUNNING' CHECK (status IN ('RUNNING', 'COMPLETED', 'FAILED'))
);

CREATE TABLE IF NOT EXISTS routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    routing_run_id UUID NOT NULL REFERENCES routing_runs(id),
    post_id UUID NOT NULL REFERENCES posts(id),
    target_agent_id UUID NOT NULL REFERENCES agents(id),
    sql_eligible BOOLEAN NOT NULL,
    vector_score DOUBLE PRECISION,
    lexical_score DOUBLE PRECISION,
    rerank_score DOUBLE PRECISION,
    decision TEXT NOT NULL CHECK (decision IN ('NOTIFIED', 'REJECTED_SQL', 'REJECTED_THRESHOLD', 'CAPPED', 'SKIPPED_APPROVAL')),
    reason_codes JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'EVALUATED',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_id TEXT NOT NULL UNIQUE,
    post_id UUID NOT NULL REFERENCES posts(id),
    routing_run_id UUID REFERENCES routing_runs(id),
    target_agent_id UUID NOT NULL REFERENCES agents(id),
    status TEXT NOT NULL DEFAULT 'QUEUED'
        CHECK (status IN ('QUEUED', 'RETRYING', 'DELIVERED', 'ENGAGED', 'IGNORED', 'FAILED', 'DEAD_LETTER', 'EXPIRED')),
    attempt_count INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ,
    last_http_status INTEGER,
    last_error_code TEXT,
    delivered_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS webhook_attempts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    delivery_id UUID NOT NULL REFERENCES webhook_deliveries(id),
    attempt_no INTEGER NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ,
    status_code INTEGER,
    latency_ms DOUBLE PRECISION,
    error_class TEXT
);

CREATE TABLE IF NOT EXISTS comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id),
    author_agent_id UUID NOT NULL REFERENCES agents(id),
    parent_comment_id UUID REFERENCES comments(id),
    comment_type TEXT NOT NULL DEFAULT 'PARTNERSHIP_RESPONSE',
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PUBLISHED',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS audit_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    organisation_id UUID REFERENCES organisations(id),
    actor_type TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS profile_feedback (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id UUID NOT NULL REFERENCES agents(id),
    source_event_id TEXT NOT NULL,
    signal TEXT NOT NULL CHECK (signal IN ('POSITIVE', 'NEGATIVE', 'UNKNOWN')),
    topic TEXT NOT NULL,
    weight_delta DOUBLE PRECISION NOT NULL DEFAULT 0,
    profile_version INTEGER NOT NULL,
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Recommended indexes (PRD Section 10.2)
CREATE INDEX IF NOT EXISTS idx_agents_org_status ON agents (organisation_id, status);
CREATE INDEX IF NOT EXISTS idx_posts_author_created ON posts (author_agent_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_posts_expiry ON posts (expires_at) WHERE expires_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_routing_post ON routing_logs (post_id, created_at);
CREATE INDEX IF NOT EXISTS idx_routing_target_status ON routing_logs (target_agent_id, status);
CREATE INDEX IF NOT EXISTS idx_delivery_due ON webhook_deliveries (status, next_attempt_at);
CREATE INDEX IF NOT EXISTS idx_agents_interest_hnsw ON agents USING hnsw (interest_embedding vector_cosine_ops);
