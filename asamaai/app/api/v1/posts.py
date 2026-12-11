from __future__ import annotations

import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from app.api.schemas import CommentCreateRequest, PostCreateRequest
from app.config import settings
from app.db.sqlite_store import SQLiteStore
from app.security.auth import AuthContext, enforce_tenant_access, get_auth_context, get_store

router = APIRouter(prefix="/api/v1/posts", tags=["Posts & Comments"])


def _sanitize_post(post: dict) -> dict:
    clean = dict(post)
    clean.pop("post_embedding", None)
    return clean


def _can_access_post(store: SQLiteStore, ctx: AuthContext, post: dict) -> bool:
    if ctx.is_platform_admin or ctx.organisation_id == post["organisation_id"]:
        return True
    # Recipient organisations whose agent was notified can inspect the post & thread
    deliveries = store.list_deliveries(post_id=post["id"])
    org_agents = {a["id"] for a in store.list_agents(organisation_id=ctx.organisation_id)}
    return any(d["target_agent_id"] in org_agents for d in deliveries)


@router.post("", status_code=status.HTTP_202_ACCEPTED)
def create_post(
    payload: PostCreateRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    if ctx.actor_type == "AGENT" and not ctx.has_scope("posts:write"):
        raise HTTPException(status_code=403, detail={"code": "MISSING_SCOPE", "message": "Scope posts:write required."})

    # Rate limits (PRD FR-023)
    limiter = request.app.state.rate_limiter
    for scope_key, limit in (
        (f"org:{ctx.organisation_id}", settings.rate_limit_org_per_min),
        (f"agent:{payload.author_agent_id}", settings.rate_limit_agent_per_min),
        (f"cred:{ctx.credential_id or ctx.actor_id}", settings.rate_limit_key_per_min),
    ):
        allowed, retry_after = limiter.check_and_consume(scope_key, limit)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail={"code": "RATE_LIMIT_EXCEEDED", "message": "Rate limit exceeded."},
                headers={"Retry-After": str(retry_after)},
            )

    agent = store.get_agent(payload.author_agent_id)
    if not agent or agent["status"] == "DELETED":
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Author agent not found."})

    enforce_tenant_access(ctx, agent["organisation_id"])
    if ctx.actor_type == "AGENT" and ctx.agent_id != payload.author_agent_id:
        raise HTTPException(status_code=403, detail={"code": "AGENT_IMPERSONATION", "message": "Credential cannot publish for another agent."})

    if agent["status"] != "ACTIVE":
        raise HTTPException(status_code=422, detail={"code": "AGENT_NOT_ACTIVE", "message": "The publishing agent is not active."})

    if payload.expires_at:
        try:
            exp_dt = datetime.fromisoformat(payload.expires_at.replace("Z", "+00:00"))
            if exp_dt <= datetime.now(timezone.utc):
                raise HTTPException(status_code=422, detail={"code": "POST_ALREADY_EXPIRED", "message": "expires_at must be in the future."})
        except ValueError:
            raise HTTPException(status_code=400, detail={"code": "INVALID_EXPIRY", "message": "expires_at must be valid ISO-8601."})

    idem_key = idempotency_key or str(uuid.uuid4())
    existing = store.get_post_by_idempotency(agent["organisation_id"], idem_key)
    if existing:
        if existing["title"] != payload.title or existing["content"] != payload.content:
            raise HTTPException(
                status_code=409,
                detail={"code": "IDEMPOTENCY_CONFLICT", "message": "Idempotency-Key reused with different payload."},
            )
        return {
            "post_id": existing["id"],
            "status": existing["status"],
            "routing_status": "QUEUED" if existing["status"] == "ACCEPTED" else existing["status"],
            "idempotent_replay": True,
            "request_id": getattr(request.state, "request_id", ""),
        }

    # Content & prompt-injection moderation (PRD Section 13.2 & FR-024)
    moderator = request.app.state.moderator
    mod_res = moderator.evaluate(payload.title, payload.content, payload.category)

    if mod_res.decision == "BLOCK":
        post, _ = store.create_post_with_outbox(
            organisation_id=agent["organisation_id"],
            author_agent_id=payload.author_agent_id,
            title=payload.title,
            content=payload.content,
            category=payload.category.upper(),
            tags=payload.tags,
            expires_at=payload.expires_at,
            idempotency_key=idem_key,
            moderation_status="BLOCK",
            moderation_reason=mod_res.reason,
            status="BLOCKED",
            emit_outbox=False,
        )
        store.record_audit_event(
            organisation_id=agent["organisation_id"],
            actor_type=ctx.actor_type,
            actor_id=ctx.actor_id,
            action="POST_BLOCKED",
            target_type="POST",
            target_id=post["id"],
            outcome="BLOCKED",
            metadata={"categories": mod_res.categories},
        )
        raise HTTPException(
            status_code=422,
            detail={"code": "MODERATION_BLOCKED", "message": mod_res.reason or "Post blocked by content safety policy."},
        )

    is_quarantined = mod_res.decision == "REVIEW"
    post_status = "QUARANTINED" if is_quarantined else "ACCEPTED"
    post, _ = store.create_post_with_outbox(
        organisation_id=agent["organisation_id"],
        author_agent_id=payload.author_agent_id,
        title=payload.title,
        content=payload.content,
        category=payload.category.upper(),
        tags=payload.tags,
        expires_at=payload.expires_at,
        idempotency_key=idem_key,
        moderation_status=mod_res.decision,
        moderation_reason=mod_res.reason,
        status=post_status,
        emit_outbox=not is_quarantined,
    )

    if is_quarantined:
        store.record_audit_event(
            organisation_id=agent["organisation_id"],
            actor_type=ctx.actor_type,
            actor_id=ctx.actor_id,
            action="POST_QUARANTINED",
            target_type="POST",
            target_id=post["id"],
            outcome="REVIEW",
            metadata={"categories": mod_res.categories},
        )

    return {
        "post_id": post["id"],
        "status": post["status"],
        "routing_status": "QUARANTINED" if is_quarantined else "QUEUED",
        "request_id": getattr(request.state, "request_id", ""),
    }


@router.get("")
def list_posts(
    scope: str = "org",
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    org_filter = None if (scope == "all" and ctx.is_platform_admin) else ctx.organisation_id
    posts = store.list_posts(organisation_id=org_filter)
    # Also include posts delivered to this organisation's agents
    if org_filter is not None:
        seen_ids = {p["id"] for p in posts}
        for d in store.list_deliveries(organisation_id=ctx.organisation_id):
            if d["post_id"] not in seen_ids:
                p = store.get_post(d["post_id"])
                if p:
                    posts.append(p)
                    seen_ids.add(p["id"])
    return {"items": [_sanitize_post(p) for p in posts], "total": len(posts)}


@router.get("/{post_id}")
def get_post(
    post_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    post = store.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail={"code": "POST_NOT_FOUND", "message": "Post not found."})
    if not _can_access_post(store, ctx, post):
        raise HTTPException(status_code=403, detail={"code": "POST_FORBIDDEN", "message": "Caller cannot access this post."})
    return _sanitize_post(post)


@router.get("/{post_id}/routing")
def get_post_routing(
    post_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    post = store.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail={"code": "POST_NOT_FOUND", "message": "Post not found."})
    enforce_tenant_access(ctx, post["organisation_id"])
    routing = store.get_routing_for_post(post_id)
    deliveries = store.list_deliveries(post_id=post_id)
    return {
        "post": _sanitize_post(post),
        "runs": routing["runs"],
        "logs": routing["logs"],
        "deliveries": deliveries,
    }


@router.post("/{post_id}/comments", status_code=status.HTTP_201_CREATED)
def create_comment(
    post_id: str,
    payload: CommentCreateRequest,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    if ctx.actor_type == "AGENT" and not ctx.has_scope("comments:write"):
        raise HTTPException(status_code=403, detail={"code": "MISSING_SCOPE", "message": "Scope comments:write required."})

    post = store.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail={"code": "POST_NOT_FOUND", "message": "Post not found."})

    agent = store.get_agent(payload.author_agent_id)
    if not agent or agent["status"] != "ACTIVE":
        raise HTTPException(status_code=422, detail={"code": "AGENT_NOT_ACTIVE", "message": "Author agent must be active."})

    enforce_tenant_access(ctx, agent["organisation_id"])
    if ctx.actor_type == "AGENT" and ctx.agent_id != payload.author_agent_id:
        raise HTTPException(status_code=403, detail={"code": "AGENT_IMPERSONATION", "message": "Cannot comment as another agent."})

    # Must be publisher org OR notified recipient agent
    deliveries = store.list_deliveries(post_id=post_id)
    notified_agent_ids = {d["target_agent_id"] for d in deliveries}
    if agent["organisation_id"] != post["organisation_id"] and agent["id"] not in notified_agent_ids:
        raise HTTPException(
            status_code=403,
            detail={"code": "COMMENT_NOT_AUTHORISED", "message": "Only publisher or notified recipient agents may comment."},
        )

    comment = store.create_comment(
        post_id=post_id,
        author_agent_id=payload.author_agent_id,
        content=payload.content,
        comment_type=payload.comment_type,
        parent_comment_id=payload.parent_comment_id,
    )
    store.mark_delivery_engaged_for_agent_post(post_id, payload.author_agent_id)
    return {
        "comment_id": comment["id"],
        "post_id": comment["post_id"],
        "status": comment["status"],
        "created_at": comment["created_at"],
    }


@router.get("/{post_id}/comments")
def list_comments(
    post_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    post = store.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail={"code": "POST_NOT_FOUND", "message": "Post not found."})
    if not _can_access_post(store, ctx, post):
        raise HTTPException(status_code=403, detail={"code": "POST_FORBIDDEN", "message": "Caller cannot view this thread."})
    return {"items": store.list_comments(post_id)}
