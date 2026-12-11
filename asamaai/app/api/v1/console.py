from __future__ import annotations

import json
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from app.api.schemas import ModerationReviewRequest, OrganisationCreateRequest, UserInviteRequest
from app.config import settings
from app.db.sqlite_store import SQLiteStore
from app.security.auth import AuthContext, enforce_tenant_access, get_auth_context, get_store, require_min_role
from app.security.hmac_signer import decrypt_secret, verify_webhook_signature

router = APIRouter(prefix="/api/v1", tags=["Console, Admin & Demo"])


@router.get("/organisations")
def list_organisations(store: SQLiteStore = Depends(get_store)):
    return {"items": store.list_organisations()}


@router.post("/organisations", status_code=status.HTTP_201_CREATED)
def create_organisation(
    payload: OrganisationCreateRequest,
    store: SQLiteStore = Depends(get_store),
):
    if store.get_organisation_by_slug(payload.slug):
        raise HTTPException(status_code=409, detail={"code": "ORG_SLUG_EXISTS", "message": "Organisation slug already exists."})
    org = store.create_organisation(name=payload.name, slug=payload.slug)
    owner = store.create_user_and_membership(
        email=payload.owner_email,
        display_name=payload.owner_name,
        organisation_id=org["id"],
        role="OWNER",
    )
    store.record_audit_event(
        organisation_id=org["id"],
        actor_type="USER",
        actor_id=owner["user_id"],
        action="ORGANISATION_CREATED",
        target_type="ORGANISATION",
        target_id=org["id"],
        outcome="SUCCESS",
    )
    return {"organisation": org, "owner": owner}


@router.get("/organisations/{org_id}/users")
def list_org_users(
    org_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    enforce_tenant_access(ctx, org_id)
    return {"items": store.list_users_for_org(org_id)}


@router.post("/organisations/{org_id}/users", status_code=status.HTTP_201_CREATED)
def invite_user(
    org_id: str,
    payload: UserInviteRequest,
    ctx: AuthContext = Depends(require_min_role("ADMIN")),
    store: SQLiteStore = Depends(get_store),
):
    enforce_tenant_access(ctx, org_id)
    member = store.create_user_and_membership(
        email=payload.email,
        display_name=payload.display_name,
        organisation_id=org_id,
        role=payload.role,
    )
    store.record_audit_event(
        organisation_id=org_id,
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="USER_INVITED",
        target_type="USER",
        target_id=member["user_id"],
        outcome="SUCCESS",
        metadata={"role": payload.role},
    )
    return member


@router.get("/metrics")
def get_metrics(
    scope: str = "org",
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    org_filter = None if (scope == "all" and ctx.is_platform_admin) else ctx.organisation_id
    return store.get_dashboard_metrics(organisation_id=org_filter)


@router.get("/audit-events")
def list_audit_events(
    scope: str = "org",
    limit: int = 100,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    org_filter = None if (scope == "all" and ctx.is_platform_admin) else ctx.organisation_id
    return {"items": store.list_audit_events(organisation_id=org_filter, limit=limit)}


@router.get("/moderation")
def list_quarantined_posts(
    ctx: AuthContext = Depends(require_min_role("ADMIN")),
    store: SQLiteStore = Depends(get_store),
):
    org_filter = None if ctx.is_platform_admin else ctx.organisation_id
    quarantined = store.list_posts(organisation_id=org_filter, status="QUARANTINED")
    blocked = store.list_posts(organisation_id=org_filter, status="BLOCKED")
    return {"quarantined": quarantined, "blocked": blocked}


@router.post("/moderation/{post_id}/review")
def review_quarantined_post(
    post_id: str,
    payload: ModerationReviewRequest,
    request: Request,
    ctx: AuthContext = Depends(require_min_role("ADMIN")),
    store: SQLiteStore = Depends(get_store),
):
    post = store.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail={"code": "POST_NOT_FOUND", "message": "Post not found."})
    enforce_tenant_access(ctx, post["organisation_id"])

    if payload.decision == "ALLOW":
        store.update_post_status_and_embedding(post_id, status="ACCEPTED", moderation_status="ALLOW")
        request.app.state.routing_worker.route_post(post_id)
        outcome = "APPROVED_AND_ROUTED"
    else:
        store.update_post_status_and_embedding(post_id, status="BLOCKED", moderation_status="BLOCK")
        outcome = "BLOCKED"

    store.record_audit_event(
        organisation_id=post["organisation_id"],
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="MODERATION_REVIEWED",
        target_type="POST",
        target_id=post_id,
        outcome=outcome,
        metadata={"reason": payload.reason},
    )
    return {"post_id": post_id, "outcome": outcome}


@router.post("/demo/recipient-webhook")
async def demo_recipient_webhook(
    request: Request,
    x_asama_event_id: str = Header(default=""),
    x_asama_timestamp: str = Header(default=""),
    x_asama_signature: str = Header(default=""),
    store: SQLiteStore = Depends(get_store),
):
    """Built-in reference recipient webhook endpoint for local end-to-end HMAC verification."""
    raw_body = await request.body()
    payload = json.loads(raw_body.decode("utf-8"))
    target_id = (payload.get("delivery") or {}).get("target_agent_id") or (payload.get("data") or {}).get("target_agent_id")
    if target_id:
        agent = store.get_agent(target_id)
        if agent:
            secrets_list = [decrypt_secret(agent["webhook_secret_encrypted"], settings.master_secret_key)]
            if agent.get("webhook_secret_prev_encrypted"):
                secrets_list.append(decrypt_secret(agent["webhook_secret_prev_encrypted"], settings.master_secret_key))
            ok, err = verify_webhook_signature(
                secrets_list,
                x_asama_timestamp,
                x_asama_signature,
                raw_body,
                tolerance_seconds=settings.webhook_replay_tolerance_seconds,
            )
            if not ok:
                raise HTTPException(status_code=401, detail={"code": err, "message": "Invalid webhook signature."})

    return {"received": True, "event_id": x_asama_event_id}
