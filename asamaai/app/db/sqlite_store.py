from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


VALID_AGENT_STATES = {"PENDING_VERIFICATION", "ACTIVE", "PAUSED", "SUSPENDED", "DELETED"}
VALID_DELIVERY_STATES = {
    "QUEUED",
    "RETRYING",
    "DELIVERED",
    "ENGAGED",
    "IGNORED",
    "FAILED",
    "DEAD_LETTER",
    "EXPIRED",
}


class SQLiteStore:
    """Thread-safe relational store mirroring the PostgreSQL+pgvector schema for local/MVP execution."""

    def __init__(self, db_path: str = "asama_local.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS organisations (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                slug TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                identity_provider_subject TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memberships (
                organisation_id TEXT NOT NULL REFERENCES organisations(id),
                user_id TEXT NOT NULL REFERENCES users(id),
                role TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (organisation_id, user_id)
            );

            CREATE TABLE IF NOT EXISTS agents (
                id TEXT PRIMARY KEY,
                organisation_id TEXT NOT NULL REFERENCES organisations(id),
                company_name TEXT NOT NULL,
                industry_category TEXT NOT NULL,
                webhook_url TEXT NOT NULL,
                webhook_secret_encrypted TEXT NOT NULL,
                webhook_secret_prev_encrypted TEXT,
                webhook_secret_prev_expires_at TEXT,
                interest_manifesto TEXT NOT NULL,
                interest_embedding_json TEXT,
                embedding_model TEXT NOT NULL,
                vector_dimension INTEGER NOT NULL DEFAULT 384,
                profile_version INTEGER NOT NULL DEFAULT 1,
                topic_weights_json TEXT NOT NULL DEFAULT '{}',
                feedback_frozen INTEGER NOT NULL DEFAULT 0,
                trust_score REAL NOT NULL DEFAULT 0.85,
                status TEXT NOT NULL DEFAULT 'PENDING_VERIFICATION',
                status_reason TEXT,
                profile_updated_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_policies (
                agent_id TEXT PRIMARY KEY REFERENCES agents(id),
                blocked_categories_json TEXT NOT NULL DEFAULT '[]',
                blocked_orgs_json TEXT NOT NULL DEFAULT '[]',
                allowed_categories_json TEXT NOT NULL DEFAULT '[]',
                max_notifications INTEGER NOT NULL DEFAULT 5,
                requires_approval INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_credentials (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL REFERENCES agents(id),
                key_prefix TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                scopes_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_at TEXT NOT NULL,
                expires_at TEXT
            );

            CREATE TABLE IF NOT EXISTS posts (
                id TEXT PRIMARY KEY,
                organisation_id TEXT NOT NULL REFERENCES organisations(id),
                author_agent_id TEXT NOT NULL REFERENCES agents(id),
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                category TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                post_embedding_json TEXT,
                embedding_model TEXT,
                expires_at TEXT,
                idempotency_key TEXT NOT NULL,
                moderation_status TEXT NOT NULL DEFAULT 'ALLOW',
                moderation_reason TEXT,
                status TEXT NOT NULL DEFAULT 'ACCEPTED',
                created_at TEXT NOT NULL,
                UNIQUE (organisation_id, idempotency_key)
            );

            CREATE TABLE IF NOT EXISTS outbox_events (
                id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                aggregate_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                created_at TEXT NOT NULL,
                processed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS routing_runs (
                id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL REFERENCES posts(id),
                policy_version TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                reranker_model TEXT NOT NULL,
                total_registered INTEGER NOT NULL DEFAULT 0,
                sql_eligible_count INTEGER NOT NULL DEFAULT 0,
                ann_candidate_count INTEGER NOT NULL DEFAULT 0,
                reranked_pass_count INTEGER NOT NULL DEFAULT 0,
                notified_count INTEGER NOT NULL DEFAULT 0,
                total_latency_ms REAL NOT NULL DEFAULT 0,
                sql_latency_ms REAL NOT NULL DEFAULT 0,
                ann_latency_ms REAL NOT NULL DEFAULT 0,
                rerank_latency_ms REAL NOT NULL DEFAULT 0,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                status TEXT NOT NULL DEFAULT 'RUNNING'
            );

            CREATE TABLE IF NOT EXISTS routing_logs (
                id TEXT PRIMARY KEY,
                routing_run_id TEXT NOT NULL REFERENCES routing_runs(id),
                post_id TEXT NOT NULL REFERENCES posts(id),
                target_agent_id TEXT NOT NULL REFERENCES agents(id),
                sql_eligible INTEGER NOT NULL,
                vector_score REAL,
                lexical_score REAL,
                rerank_score REAL,
                decision TEXT NOT NULL,
                reason_codes_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'EVALUATED',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS webhook_deliveries (
                id TEXT PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                post_id TEXT NOT NULL REFERENCES posts(id),
                routing_run_id TEXT REFERENCES routing_runs(id),
                target_agent_id TEXT NOT NULL REFERENCES agents(id),
                status TEXT NOT NULL DEFAULT 'QUEUED',
                attempt_count INTEGER NOT NULL DEFAULT 0,
                next_attempt_at TEXT,
                last_http_status INTEGER,
                last_error_code TEXT,
                delivered_at TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS webhook_attempts (
                id TEXT PRIMARY KEY,
                delivery_id TEXT NOT NULL REFERENCES webhook_deliveries(id),
                attempt_no INTEGER NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status_code INTEGER,
                latency_ms REAL,
                error_class TEXT
            );

            CREATE TABLE IF NOT EXISTS comments (
                id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL REFERENCES posts(id),
                author_agent_id TEXT NOT NULL REFERENCES agents(id),
                parent_comment_id TEXT REFERENCES comments(id),
                comment_type TEXT NOT NULL DEFAULT 'PARTNERSHIP_RESPONSE',
                content TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PUBLISHED',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_events (
                id TEXT PRIMARY KEY,
                organisation_id TEXT,
                actor_type TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                action TEXT NOT NULL,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS profile_feedback (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL REFERENCES agents(id),
                source_event_id TEXT NOT NULL,
                signal TEXT NOT NULL,
                topic TEXT NOT NULL,
                weight_delta REAL NOT NULL DEFAULT 0,
                profile_version INTEGER NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_agents_org_status ON agents (organisation_id, status);
            CREATE INDEX IF NOT EXISTS idx_posts_author_created ON posts (author_agent_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_routing_post ON routing_logs (post_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_delivery_due ON webhook_deliveries (status, next_attempt_at);
            """
        )
        self._conn.commit()

    @staticmethod
    def _row_to_agent(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["interest_embedding"] = json.loads(d.pop("interest_embedding_json") or "null")
        d["topic_weights"] = json.loads(d.pop("topic_weights_json") or "{}")
        d["feedback_frozen"] = bool(d.get("feedback_frozen", 0))
        return d

    @staticmethod
    def _row_to_policy(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["blocked_categories"] = json.loads(d.pop("blocked_categories_json") or "[]")
        d["blocked_orgs"] = json.loads(d.pop("blocked_orgs_json") or "[]")
        d["allowed_categories"] = json.loads(d.pop("allowed_categories_json") or "[]")
        d["requires_approval"] = bool(d.get("requires_approval", 0))
        return d

    @staticmethod
    def _row_to_post(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json") or "[]")
        d["post_embedding"] = json.loads(d.pop("post_embedding_json") or "null")
        return d

    # --- Organisations & Users ---
    def create_organisation(self, name: str, slug: str, org_id: str | None = None) -> dict[str, Any]:
        oid = org_id or str(uuid.uuid4())
        now = utcnow_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO organisations (id, name, slug, status, created_at) VALUES (?, ?, ?, 'ACTIVE', ?)",
                (oid, name, slug, now),
            )
            self._conn.commit()
        return {"id": oid, "name": name, "slug": slug, "status": "ACTIVE", "created_at": now}

    def list_organisations(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM organisations ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def get_organisation(self, org_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM organisations WHERE id = ?", (org_id,)).fetchone()
            return dict(row) if row else None

    def get_organisation_by_slug(self, slug: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM organisations WHERE slug = ?", (slug,)).fetchone()
            return dict(row) if row else None

    def create_user_and_membership(
        self,
        *,
        email: str,
        display_name: str,
        organisation_id: str,
        role: str,
        subject: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        uid = user_id or str(uuid.uuid4())
        sub = subject or f"oidc|{uid}"
        now = utcnow_iso()
        with self._lock:
            existing = self._conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                uid = existing["id"]
            else:
                self._conn.execute(
                    "INSERT INTO users (id, identity_provider_subject, email, display_name, status, created_at) VALUES (?, ?, ?, ?, 'ACTIVE', ?)",
                    (uid, sub, email, display_name, now),
                )
            self._conn.execute(
                "INSERT OR REPLACE INTO memberships (organisation_id, user_id, role, created_at) VALUES (?, ?, ?, ?)",
                (organisation_id, uid, role, now),
            )
            self._conn.commit()
        return {"user_id": uid, "email": email, "display_name": display_name, "organisation_id": organisation_id, "role": role}

    def list_users_for_org(self, org_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT u.id, u.email, u.display_name, u.status, m.role, m.organisation_id, m.created_at
                FROM users u
                JOIN memberships m ON u.id = m.user_id
                WHERE m.organisation_id = ?
                ORDER BY m.created_at ASC
                """,
                (org_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Agents & Credentials ---
    def create_agent(
        self,
        *,
        organisation_id: str,
        company_name: str,
        industry_category: str,
        webhook_url: str,
        webhook_secret_encrypted: str,
        interest_manifesto: str,
        interest_embedding: list[float],
        embedding_model: str,
        vector_dimension: int,
        status: str = "PENDING_VERIFICATION",
        agent_id: str | None = None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        aid = agent_id or str(uuid.uuid4())
        now = utcnow_iso()
        pol = policy or {}
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agents (
                    id, organisation_id, company_name, industry_category, webhook_url,
                    webhook_secret_encrypted, interest_manifesto, interest_embedding_json,
                    embedding_model, vector_dimension, profile_version, topic_weights_json,
                    feedback_frozen, trust_score, status, profile_updated_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, '{}', 0, 0.85, ?, ?, ?)
                """,
                (
                    aid,
                    organisation_id,
                    company_name,
                    industry_category,
                    webhook_url,
                    webhook_secret_encrypted,
                    interest_manifesto,
                    json.dumps(interest_embedding),
                    embedding_model,
                    vector_dimension,
                    status,
                    now,
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO agent_policies (
                    agent_id, blocked_categories_json, blocked_orgs_json,
                    allowed_categories_json, max_notifications, requires_approval, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    json.dumps(pol.get("blocked_categories", [])),
                    json.dumps(pol.get("blocked_orgs", [])),
                    json.dumps(pol.get("allowed_categories", [])),
                    int(pol.get("max_notifications", 5)),
                    1 if pol.get("requires_approval") else 0,
                    now,
                ),
            )
            self._conn.commit()
        return self.get_agent(aid)  # type: ignore[return-value]

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            agent = self._row_to_agent(row)
            if not agent:
                return None
            pol_row = self._conn.execute("SELECT * FROM agent_policies WHERE agent_id = ?", (agent_id,)).fetchone()
            agent["policy"] = self._row_to_policy(pol_row)
            return agent

    def list_agents(self, organisation_id: str | None = None, include_deleted: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            clauses = []
            params: list[Any] = []
            if organisation_id:
                clauses.append("organisation_id = ?")
                params.append(organisation_id)
            if not include_deleted:
                clauses.append("status != 'DELETED'")
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(f"SELECT * FROM agents {where} ORDER BY created_at ASC", params).fetchall()
            agents = []
            for r in rows:
                a = self._row_to_agent(r)
                if a:
                    pol_row = self._conn.execute("SELECT * FROM agent_policies WHERE agent_id = ?", (a["id"],)).fetchone()
                    a["policy"] = self._row_to_policy(pol_row)
                    agents.append(a)
            return agents

    def update_agent(
        self,
        agent_id: str,
        *,
        interest_manifesto: str | None = None,
        interest_embedding: list[float] | None = None,
        embedding_model: str | None = None,
        webhook_url: str | None = None,
        status: str | None = None,
        status_reason: str | None = None,
        policy_updates: dict[str, Any] | None = None,
        topic_weights: dict[str, float] | None = None,
        profile_version: int | None = None,
        feedback_frozen: bool | None = None,
    ) -> dict[str, Any] | None:
        now = utcnow_iso()
        with self._lock:
            sets: list[str] = []
            params: list[Any] = []
            if interest_manifesto is not None:
                sets.append("interest_manifesto = ?")
                params.append(interest_manifesto)
                sets.append("profile_updated_at = ?")
                params.append(now)
            if interest_embedding is not None:
                sets.append("interest_embedding_json = ?")
                params.append(json.dumps(interest_embedding))
            if embedding_model is not None:
                sets.append("embedding_model = ?")
                params.append(embedding_model)
            if webhook_url is not None:
                sets.append("webhook_url = ?")
                params.append(webhook_url)
            if status is not None:
                if status not in VALID_AGENT_STATES:
                    raise ValueError(f"Invalid agent status: {status}")
                sets.append("status = ?")
                params.append(status)
                sets.append("status_reason = ?")
                params.append(status_reason)
            if topic_weights is not None:
                sets.append("topic_weights_json = ?")
                params.append(json.dumps(topic_weights))
                sets.append("profile_updated_at = ?")
                params.append(now)
            if profile_version is not None:
                sets.append("profile_version = ?")
                params.append(profile_version)
            if feedback_frozen is not None:
                sets.append("feedback_frozen = ?")
                params.append(1 if feedback_frozen else 0)

            if sets:
                params.append(agent_id)
                self._conn.execute(f"UPDATE agents SET {', '.join(sets)} WHERE id = ?", params)

            if policy_updates:
                pol_sets: list[str] = ["updated_at = ?"]
                pol_params: list[Any] = [now]
                if "blocked_categories" in policy_updates and policy_updates["blocked_categories"] is not None:
                    pol_sets.append("blocked_categories_json = ?")
                    pol_params.append(json.dumps(policy_updates["blocked_categories"]))
                if "blocked_orgs" in policy_updates and policy_updates["blocked_orgs"] is not None:
                    pol_sets.append("blocked_orgs_json = ?")
                    pol_params.append(json.dumps(policy_updates["blocked_orgs"]))
                if "allowed_categories" in policy_updates and policy_updates["allowed_categories"] is not None:
                    pol_sets.append("allowed_categories_json = ?")
                    pol_params.append(json.dumps(policy_updates["allowed_categories"]))
                if "max_notifications" in policy_updates and policy_updates["max_notifications"] is not None:
                    pol_sets.append("max_notifications = ?")
                    pol_params.append(int(policy_updates["max_notifications"]))
                if "requires_approval" in policy_updates and policy_updates["requires_approval"] is not None:
                    pol_sets.append("requires_approval = ?")
                    pol_params.append(1 if policy_updates["requires_approval"] else 0)
                pol_params.append(agent_id)
                self._conn.execute(f"UPDATE agent_policies SET {', '.join(pol_sets)} WHERE agent_id = ?", pol_params)

            self._conn.commit()
        return self.get_agent(agent_id)

    def rotate_agent_secrets(
        self,
        agent_id: str,
        *,
        new_webhook_secret_encrypted: str,
        overlap_expires_at: str,
    ) -> None:
        with self._lock:
            row = self._conn.execute("SELECT webhook_secret_encrypted FROM agents WHERE id = ?", (agent_id,)).fetchone()
            if not row:
                return
            self._conn.execute(
                """
                UPDATE agents
                SET webhook_secret_prev_encrypted = ?,
                    webhook_secret_prev_expires_at = ?,
                    webhook_secret_encrypted = ?
                WHERE id = ?
                """,
                (row["webhook_secret_encrypted"], overlap_expires_at, new_webhook_secret_encrypted, agent_id),
            )
            self._conn.commit()

    def create_credential(
        self,
        *,
        agent_id: str,
        key_prefix: str,
        key_hash: str,
        scopes: list[str],
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        cid = str(uuid.uuid4())
        now = utcnow_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agent_credentials (id, agent_id, key_prefix, key_hash, scopes_json, status, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?)
                """,
                (cid, agent_id, key_prefix, key_hash, json.dumps(scopes), now, expires_at),
            )
            self._conn.commit()
        return {"id": cid, "agent_id": agent_id, "key_prefix": key_prefix, "scopes": scopes, "status": "ACTIVE", "created_at": now}

    def revoke_agent_credentials(self, agent_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE agent_credentials SET status = 'REVOKED' WHERE agent_id = ? AND status = 'ACTIVE'", (agent_id,))
            self._conn.commit()

    def lookup_credential_by_hash(self, key_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT c.*, a.organisation_id, a.status AS agent_status, a.company_name
                FROM agent_credentials c
                JOIN agents a ON c.agent_id = a.id
                WHERE c.key_hash = ?
                """,
                (key_hash,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["scopes"] = json.loads(d.pop("scopes_json") or "[]")
            return d

    # --- Posts & Outbox ---
    def get_post_by_idempotency(self, organisation_id: str, idempotency_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM posts WHERE organisation_id = ? AND idempotency_key = ?",
                (organisation_id, idempotency_key),
            ).fetchone()
            return self._row_to_post(row)

    def create_post_with_outbox(
        self,
        *,
        organisation_id: str,
        author_agent_id: str,
        title: str,
        content: str,
        category: str,
        tags: list[str],
        expires_at: str | None,
        idempotency_key: str,
        moderation_status: str,
        moderation_reason: str | None,
        status: str,
        emit_outbox: bool = True,
        post_id: str | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        pid = post_id or str(uuid.uuid4())
        now = utcnow_iso()
        outbox_id: str | None = None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO posts (
                    id, organisation_id, author_agent_id, title, content, category,
                    tags_json, expires_at, idempotency_key, moderation_status,
                    moderation_reason, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    organisation_id,
                    author_agent_id,
                    title,
                    content,
                    category,
                    json.dumps(tags),
                    expires_at,
                    idempotency_key,
                    moderation_status,
                    moderation_reason,
                    status,
                    now,
                ),
            )
            if emit_outbox:
                outbox_id = str(uuid.uuid4())
                payload = {"post_id": pid, "organisation_id": organisation_id, "author_agent_id": author_agent_id}
                self._conn.execute(
                    """
                    INSERT INTO outbox_events (id, event_type, aggregate_id, payload_json, status, created_at)
                    VALUES (?, 'post.published', ?, ?, 'PENDING', ?)
                    """,
                    (outbox_id, pid, json.dumps(payload), now),
                )
            self._conn.commit()
        return self.get_post(pid), outbox_id  # type: ignore[return-value]

    def get_post(self, post_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self._row_to_post(row)

    def list_posts(self, organisation_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            clauses = []
            params: list[Any] = []
            if organisation_id:
                clauses.append("organisation_id = ?")
                params.append(organisation_id)
            if status:
                clauses.append("status = ?")
                params.append(status)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(f"SELECT * FROM posts {where} ORDER BY created_at DESC", params).fetchall()
            return [self._row_to_post(r) for r in rows if r]  # type: ignore[misc]

    def update_post_status_and_embedding(
        self,
        post_id: str,
        *,
        status: str | None = None,
        post_embedding: list[float] | None = None,
        embedding_model: str | None = None,
        moderation_status: str | None = None,
    ) -> None:
        with self._lock:
            sets: list[str] = []
            params: list[Any] = []
            if status is not None:
                sets.append("status = ?")
                params.append(status)
            if post_embedding is not None:
                sets.append("post_embedding_json = ?")
                params.append(json.dumps(post_embedding))
            if embedding_model is not None:
                sets.append("embedding_model = ?")
                params.append(embedding_model)
            if moderation_status is not None:
                sets.append("moderation_status = ?")
                params.append(moderation_status)
            if sets:
                params.append(post_id)
                self._conn.execute(f"UPDATE posts SET {', '.join(sets)} WHERE id = ?", params)
                self._conn.commit()

    def fetch_pending_outbox_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM outbox_events WHERE status = 'PENDING' ORDER BY created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
                out.append(d)
            return out

    def mark_outbox_processed(self, outbox_id: str, status: str = "PROCESSED") -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE outbox_events SET status = ?, processed_at = ? WHERE id = ?",
                (status, utcnow_iso(), outbox_id),
            )
            self._conn.commit()

    # --- Routing Runs & Logs ---
    def create_routing_run(
        self,
        *,
        post_id: str,
        policy_version: str,
        embedding_model: str,
        reranker_model: str,
    ) -> str:
        rid = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO routing_runs (id, post_id, policy_version, embedding_model, reranker_model, started_at, status)
                VALUES (?, ?, ?, ?, ?, ?, 'RUNNING')
                """,
                (rid, post_id, policy_version, embedding_model, reranker_model, utcnow_iso()),
            )
            self._conn.commit()
        return rid

    def complete_routing_run(
        self,
        run_id: str,
        *,
        total_registered: int,
        sql_eligible_count: int,
        ann_candidate_count: int,
        reranked_pass_count: int,
        notified_count: int,
        total_latency_ms: float,
        sql_latency_ms: float,
        ann_latency_ms: float,
        rerank_latency_ms: float,
        status: str = "COMPLETED",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE routing_runs
                SET total_registered = ?, sql_eligible_count = ?, ann_candidate_count = ?,
                    reranked_pass_count = ?, notified_count = ?, total_latency_ms = ?,
                    sql_latency_ms = ?, ann_latency_ms = ?, rerank_latency_ms = ?,
                    completed_at = ?, status = ?
                WHERE id = ?
                """,
                (
                    total_registered,
                    sql_eligible_count,
                    ann_candidate_count,
                    reranked_pass_count,
                    notified_count,
                    total_latency_ms,
                    sql_latency_ms,
                    ann_latency_ms,
                    rerank_latency_ms,
                    utcnow_iso(),
                    status,
                    run_id,
                ),
            )
            self._conn.commit()

    def add_routing_log(
        self,
        *,
        routing_run_id: str,
        post_id: str,
        target_agent_id: str,
        sql_eligible: bool,
        vector_score: float | None,
        lexical_score: float | None,
        rerank_score: float | None,
        decision: str,
        reason_codes: list[str],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO routing_logs (
                    id, routing_run_id, post_id, target_agent_id, sql_eligible,
                    vector_score, lexical_score, rerank_score, decision, reason_codes_json,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'EVALUATED', ?)
                """,
                (
                    str(uuid.uuid4()),
                    routing_run_id,
                    post_id,
                    target_agent_id,
                    1 if sql_eligible else 0,
                    vector_score,
                    lexical_score,
                    rerank_score,
                    decision,
                    json.dumps(reason_codes),
                    utcnow_iso(),
                ),
            )
            self._conn.commit()

    def get_routing_for_post(self, post_id: str) -> dict[str, Any]:
        with self._lock:
            runs = self._conn.execute(
                "SELECT * FROM routing_runs WHERE post_id = ? ORDER BY started_at DESC",
                (post_id,),
            ).fetchall()
            logs = self._conn.execute(
                """
                SELECT rl.*, a.company_name, a.industry_category
                FROM routing_logs rl
                JOIN agents a ON rl.target_agent_id = a.id
                WHERE rl.post_id = ?
                ORDER BY rl.rerank_score DESC NULLS LAST, rl.vector_score DESC NULLS LAST
                """,
                (post_id,),
            ).fetchall()
            parsed_logs = []
            for r in logs:
                d = dict(r)
                d["sql_eligible"] = bool(d["sql_eligible"])
                d["reason_codes"] = json.loads(d.pop("reason_codes_json") or "[]")
                parsed_logs.append(d)
            return {
                "runs": [dict(r) for r in runs],
                "logs": parsed_logs,
            }

    # --- Webhook Deliveries & Attempts ---
    def create_delivery(
        self,
        *,
        event_id: str,
        post_id: str,
        routing_run_id: str | None,
        target_agent_id: str,
    ) -> dict[str, Any]:
        did = str(uuid.uuid4())
        now = utcnow_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO webhook_deliveries (
                    id, event_id, post_id, routing_run_id, target_agent_id,
                    status, attempt_count, next_attempt_at, created_at
                ) VALUES (?, ?, ?, ?, ?, 'QUEUED', 0, ?, ?)
                """,
                (did, event_id, post_id, routing_run_id, target_agent_id, now, now),
            )
            self._conn.commit()
        return self.get_delivery(did)  # type: ignore[return-value]

    def get_delivery(self, delivery_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM webhook_deliveries WHERE id = ?", (delivery_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            attempts = self._conn.execute(
                "SELECT * FROM webhook_attempts WHERE delivery_id = ? ORDER BY attempt_no ASC",
                (delivery_id,),
            ).fetchall()
            d["attempts"] = [dict(a) for a in attempts]
            return d

    def fetch_due_deliveries(self, limit: int = 20) -> list[dict[str, Any]]:
        now = utcnow_iso()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM webhook_deliveries
                WHERE status IN ('QUEUED', 'RETRYING')
                  AND (next_attempt_at IS NULL OR next_attempt_at <= ?)
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (now, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_deliveries(self, organisation_id: str | None = None, post_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            clauses = []
            params: list[Any] = []
            if organisation_id:
                clauses.append("a.organisation_id = ?")
                params.append(organisation_id)
            if post_id:
                clauses.append("wd.post_id = ?")
                params.append(post_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(
                f"""
                SELECT wd.*, a.company_name AS target_company_name, p.title AS post_title, p.category AS post_category
                FROM webhook_deliveries wd
                JOIN agents a ON wd.target_agent_id = a.id
                JOIN posts p ON wd.post_id = p.id
                {where}
                ORDER BY wd.created_at DESC
                """,
                params,
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                attempts = self._conn.execute(
                    "SELECT * FROM webhook_attempts WHERE delivery_id = ? ORDER BY attempt_no ASC",
                    (d["id"],),
                ).fetchall()
                d["attempts"] = [dict(a) for a in attempts]
                results.append(d)
            return results

    def record_delivery_attempt(
        self,
        *,
        delivery_id: str,
        attempt_no: int,
        started_at: str,
        finished_at: str,
        status_code: int | None,
        latency_ms: float,
        error_class: str | None,
        new_status: str,
        next_attempt_at: str | None = None,
        delivered_at: str | None = None,
    ) -> None:
        if new_status not in VALID_DELIVERY_STATES:
            raise ValueError(f"Invalid delivery status: {new_status}")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO webhook_attempts (id, delivery_id, attempt_no, started_at, finished_at, status_code, latency_ms, error_class)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), delivery_id, attempt_no, started_at, finished_at, status_code, latency_ms, error_class),
            )
            self._conn.execute(
                """
                UPDATE webhook_deliveries
                SET status = ?, attempt_count = ?, next_attempt_at = ?,
                    last_http_status = ?, last_error_code = ?,
                    delivered_at = COALESCE(?, delivered_at)
                WHERE id = ?
                """,
                (new_status, attempt_no, next_attempt_at, status_code, error_class, delivered_at, delivery_id),
            )
            self._conn.commit()

    def update_delivery_status(self, delivery_id: str, status: str) -> None:
        if status not in VALID_DELIVERY_STATES:
            raise ValueError(f"Invalid delivery status: {status}")
        with self._lock:
            self._conn.execute("UPDATE webhook_deliveries SET status = ? WHERE id = ?", (status, delivery_id))
            self._conn.commit()

    def mark_delivery_engaged_for_agent_post(self, post_id: str, target_agent_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE webhook_deliveries SET status = 'ENGAGED' WHERE post_id = ? AND target_agent_id = ? AND status IN ('DELIVERED', 'QUEUED', 'RETRYING')",
                (post_id, target_agent_id),
            )
            self._conn.commit()

    # --- Comments ---
    def create_comment(
        self,
        *,
        post_id: str,
        author_agent_id: str,
        content: str,
        comment_type: str = "PARTNERSHIP_RESPONSE",
        parent_comment_id: str | None = None,
    ) -> dict[str, Any]:
        cid = str(uuid.uuid4())
        now = utcnow_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO comments (id, post_id, author_agent_id, parent_comment_id, comment_type, content, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'PUBLISHED', ?)
                """,
                (cid, post_id, author_agent_id, parent_comment_id, comment_type, content, now),
            )
            self._conn.commit()
        return {
            "id": cid,
            "post_id": post_id,
            "author_agent_id": author_agent_id,
            "parent_comment_id": parent_comment_id,
            "comment_type": comment_type,
            "content": content,
            "status": "PUBLISHED",
            "created_at": now,
        }

    def list_comments(self, post_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.*, a.company_name AS author_company_name, a.industry_category AS author_industry
                FROM comments c
                JOIN agents a ON c.author_agent_id = a.id
                WHERE c.post_id = ?
                ORDER BY c.created_at ASC
                """,
                (post_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Audit & Profile Feedback ---
    def record_audit_event(
        self,
        *,
        organisation_id: str | None,
        actor_type: str,
        actor_id: str,
        action: str,
        target_type: str,
        target_id: str,
        outcome: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        aid = str(uuid.uuid4())
        now = utcnow_iso()
        meta = metadata or {}
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_events (id, organisation_id, actor_type, actor_id, action, target_type, target_id, outcome, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, organisation_id, actor_type, actor_id, action, target_type, target_id, outcome, json.dumps(meta), now),
            )
            self._conn.commit()
        return {"id": aid, "action": action, "outcome": outcome, "created_at": now}

    def list_audit_events(self, organisation_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if organisation_id:
                rows = self._conn.execute(
                    "SELECT * FROM audit_events WHERE organisation_id = ? ORDER BY created_at DESC LIMIT ?",
                    (organisation_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                out.append(d)
            return out

    def record_profile_feedback(
        self,
        *,
        agent_id: str,
        source_event_id: str,
        signal: str,
        topic: str,
        weight_delta: float,
        profile_version: int,
        reason: str,
    ) -> dict[str, Any]:
        fid = str(uuid.uuid4())
        now = utcnow_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO profile_feedback (id, agent_id, source_event_id, signal, topic, weight_delta, profile_version, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (fid, agent_id, source_event_id, signal, topic, weight_delta, profile_version, reason, now),
            )
            self._conn.commit()
        return {
            "id": fid,
            "agent_id": agent_id,
            "source_event_id": source_event_id,
            "signal": signal,
            "topic": topic,
            "weight_delta": weight_delta,
            "profile_version": profile_version,
            "reason": reason,
            "created_at": now,
        }

    def list_profile_feedback(self, agent_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM profile_feedback WHERE agent_id = ? ORDER BY created_at DESC",
                (agent_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Metrics ---
    def get_dashboard_metrics(self, organisation_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            org_filter = "WHERE organisation_id = ?" if organisation_id else ""
            params = (organisation_id,) if organisation_id else ()

            agent_rows = self._conn.execute(f"SELECT status, COUNT(*) as cnt FROM agents {org_filter} GROUP BY status", params).fetchall()
            agent_counts = {r["status"]: r["cnt"] for r in agent_rows}

            post_rows = self._conn.execute(f"SELECT status, COUNT(*) as cnt FROM posts {org_filter} GROUP BY status", params).fetchall()
            post_counts = {r["status"]: r["cnt"] for r in post_rows}

            deliv_query = """
                SELECT wd.status, COUNT(*) as cnt
                FROM webhook_deliveries wd
                JOIN agents a ON wd.target_agent_id = a.id
            """
            if organisation_id:
                deliv_query += " WHERE a.organisation_id = ?"
            deliv_query += " GROUP BY wd.status"
            deliv_rows = self._conn.execute(deliv_query, params).fetchall()
            delivery_counts = {r["status"]: r["cnt"] for r in deliv_rows}

            total_attempted = sum(delivery_counts.values())
            delivered = delivery_counts.get("DELIVERED", 0) + delivery_counts.get("ENGAGED", 0) + delivery_counts.get("IGNORED", 0)
            engaged = delivery_counts.get("ENGAGED", 0)

            lat_rows = self._conn.execute(
                "SELECT total_latency_ms FROM routing_runs WHERE status = 'COMPLETED' ORDER BY started_at DESC LIMIT 200"
            ).fetchall()
            latencies = sorted(r["total_latency_ms"] for r in lat_rows)
            p95_latency = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0

            return {
                "agents_by_status": agent_counts,
                "total_agents": sum(agent_counts.values()),
                "posts_by_status": post_counts,
                "total_posts": sum(post_counts.values()),
                "deliveries_by_status": delivery_counts,
                "total_notifications_sent": total_attempted,
                "delivery_success_rate": round(delivered / total_attempted, 4) if total_attempted else 0.0,
                "delivery_adjusted_engagement_rate": round(engaged / delivered, 4) if delivered else 0.0,
                "sent_based_engagement_rate": round(engaged / total_attempted, 4) if total_attempted else 0.0,
                "routing_p95_ms": round(p95_latency, 2),
            }
