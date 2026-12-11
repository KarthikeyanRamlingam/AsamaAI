from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from app.config import settings
from app.db.sqlite_store import SQLiteStore
from app.ml.interfaces import EmbeddingProvider, RerankerProvider
from app.ml.vector_index import search_top_k


def _is_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        return dt <= datetime.now(timezone.utc)
    except ValueError:
        return False


class RoutingWorker:
    """Three-stage relevance router + policy cap (PRD Section 9.3)."""

    def __init__(
        self,
        store: SQLiteStore,
        embedder: EmbeddingProvider,
        reranker: RerankerProvider,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def route_post(self, post_id: str) -> dict | None:
        post = self.store.get_post(post_id)
        if not post:
            return None

        if post["status"] in ("BLOCKED", "QUARANTINED"):
            return None

        if _is_expired(post.get("expires_at")):
            self.store.update_post_status_and_embedding(post_id, status="EXPIRED")
            return None

        t_start = time.perf_counter()
        run_id = self.store.create_routing_run(
            post_id=post_id,
            policy_version=settings.policy_version,
            embedding_model=self.embedder.model_id,
            reranker_model=self.reranker.model_id,
        )

        # --- Stage A: SQL Guardrails ---
        t_sql0 = time.perf_counter()
        all_agents = self.store.list_agents(include_deleted=False)
        total_registered = len(all_agents)
        eligible_agents: list[dict] = []
        post_cat = post["category"].upper()
        post_org = post["organisation_id"]

        for agent in all_agents:
            reasons: list[str] = []
            if agent["id"] == post["author_agent_id"]:
                reasons.append("SELF_EXCLUDED")
            if agent["status"] != "ACTIVE":
                reasons.append(f"AGENT_STATUS_{agent['status']}")

            policy = agent.get("policy") or {}
            blocked_orgs = set(policy.get("blocked_orgs", []))
            blocked_cats = {c.upper() for c in policy.get("blocked_categories", [])}
            allowed_cats = {c.upper() for c in policy.get("allowed_categories", [])}

            if post_org in blocked_orgs:
                reasons.append("ORG_BLOCKED")
            if post_cat in blocked_cats:
                reasons.append("CATEGORY_BLOCKED")
            if allowed_cats and post_cat not in allowed_cats:
                reasons.append("CATEGORY_NOT_ALLOWED")

            if reasons:
                self.store.add_routing_log(
                    routing_run_id=run_id,
                    post_id=post_id,
                    target_agent_id=agent["id"],
                    sql_eligible=False,
                    vector_score=None,
                    lexical_score=None,
                    rerank_score=None,
                    decision="REJECTED_SQL",
                    reason_codes=reasons,
                )
            else:
                eligible_agents.append(agent)

        sql_latency_ms = (time.perf_counter() - t_sql0) * 1000.0

        # --- Stage B: Embedding + Vector ANN Retrieval ---
        t_ann0 = time.perf_counter()
        post_text = f"{post['title']}\n{post['content']}\n{post['category']} {' '.join(post.get('tags', []))}"
        emb_res = self.embedder.embed(post_text)
        self.store.update_post_status_and_embedding(
            post_id,
            post_embedding=emb_res.vector,
            embedding_model=emb_res.model_id,
        )
        ann_candidates = search_top_k(
            emb_res.vector,
            post_text,
            eligible_agents,
            top_k=settings.ann_top_k,
        )
        ann_latency_ms = (time.perf_counter() - t_ann0) * 1000.0

        # --- Stage C: Cross-Encoder / LLM Reranking ---
        t_rerank0 = time.perf_counter()
        agent_map = {a["id"]: a for a in eligible_agents}
        passed_candidates: list[tuple[dict, float, float, float, list[str]]] = []

        for cand in ann_candidates:
            agent = agent_map[cand.agent_id]
            rr = self.reranker.score(
                post_title=post["title"],
                post_content=post["content"],
                post_category=post["category"],
                post_tags=post.get("tags", []),
                agent_manifesto=agent["interest_manifesto"],
                agent_industry=agent["industry_category"],
                topic_weights=agent.get("topic_weights"),
            )
            if rr.score >= settings.rerank_threshold:
                passed_candidates.append((agent, cand.vector_score, cand.lexical_score, rr.score, rr.reason_codes))
            else:
                self.store.add_routing_log(
                    routing_run_id=run_id,
                    post_id=post_id,
                    target_agent_id=agent["id"],
                    sql_eligible=True,
                    vector_score=cand.vector_score,
                    lexical_score=cand.lexical_score,
                    rerank_score=rr.score,
                    decision="REJECTED_THRESHOLD",
                    reason_codes=rr.reason_codes + ["BELOW_THRESHOLD"],
                )

        rerank_latency_ms = (time.perf_counter() - t_rerank0) * 1000.0

        # Sort passing candidates by rerank_score descending
        passed_candidates.sort(key=lambda item: item[3], reverse=True)

        # --- Stage D: Policy & Notification Cap ---
        notified_count = 0
        cap = settings.default_max_notifications
        for agent, vec_score, lex_score, rr_score, reason_codes in passed_candidates:
            policy = agent.get("policy") or {}
            if notified_count >= cap:
                self.store.add_routing_log(
                    routing_run_id=run_id,
                    post_id=post_id,
                    target_agent_id=agent["id"],
                    sql_eligible=True,
                    vector_score=vec_score,
                    lexical_score=lex_score,
                    rerank_score=rr_score,
                    decision="CAPPED",
                    reason_codes=reason_codes + ["NOTIFICATION_CAP_REACHED"],
                )
                continue

            if policy.get("requires_approval"):
                self.store.add_routing_log(
                    routing_run_id=run_id,
                    post_id=post_id,
                    target_agent_id=agent["id"],
                    sql_eligible=True,
                    vector_score=vec_score,
                    lexical_score=lex_score,
                    rerank_score=rr_score,
                    decision="SKIPPED_APPROVAL",
                    reason_codes=reason_codes + ["HUMAN_APPROVAL_REQUIRED"],
                )
                continue

            self.store.add_routing_log(
                routing_run_id=run_id,
                post_id=post_id,
                target_agent_id=agent["id"],
                sql_eligible=True,
                vector_score=vec_score,
                lexical_score=lex_score,
                rerank_score=rr_score,
                decision="NOTIFIED",
                reason_codes=reason_codes + ["THRESHOLD_PASSED"],
            )
            self.store.create_delivery(
                event_id=f"evt_{uuid.uuid4().hex}",
                post_id=post_id,
                routing_run_id=run_id,
                target_agent_id=agent["id"],
            )
            notified_count += 1

        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        self.store.complete_routing_run(
            run_id,
            total_registered=total_registered,
            sql_eligible_count=len(eligible_agents),
            ann_candidate_count=len(ann_candidates),
            reranked_pass_count=len(passed_candidates),
            notified_count=notified_count,
            total_latency_ms=round(total_latency_ms, 2),
            sql_latency_ms=round(sql_latency_ms, 2),
            ann_latency_ms=round(ann_latency_ms, 2),
            rerank_latency_ms=round(rerank_latency_ms, 2),
        )
        self.store.update_post_status_and_embedding(post_id, status="ROUTED")
        return {
            "routing_run_id": run_id,
            "post_id": post_id,
            "total_registered": total_registered,
            "sql_eligible_count": len(eligible_agents),
            "ann_candidate_count": len(ann_candidates),
            "reranked_pass_count": len(passed_candidates),
            "notified_count": notified_count,
            "total_latency_ms": round(total_latency_ms, 2),
        }
