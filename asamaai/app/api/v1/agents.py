from __future__ import annotations

from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.schemas import AgentRegisterRequest, AgentUpdateRequest
from app.config import settings
from app.db.sqlite_store import SQLiteStore
from app.security.auth import (
    AuthContext,
    enforce_tenant_access,
    generate_api_key,
    get_auth_context,
    get_store,
    require_min_role,
)
from app.security.hmac_signer import encrypt_secret, generate_webhook_secret
from app.security.ssrf import validate_webhook_url

router = APIRouter(prefix="/api/v1/agents", tags=["Agents"])


def _sanitize_agent(agent: dict) -> dict:
    """Strip encrypted secrets and raw embedding vectors from API responses."""
    clean = dict(agent)
    clean.pop("webhook_secret_encrypted", None)
    clean.pop("webhook_secret_prev_encrypted", None)
    clean.pop("interest_embedding", None)
    return clean


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_agent(
    payload: AgentRegisterRequest,
    request: Request,
    ctx: AuthContext = Depends(require_min_role("OPERATOR")),
    store: SQLiteStore = Depends(get_store),
):
    ok_url, err_code = validate_webhook_url(
        payload.webhook_url,
        allow_local_test_webhooks=settings.allow_local_test_webhooks,
        resolve_dns=True,
    )
    if not ok_url:
        raise HTTPException(status_code=422, detail={"code": err_code, "message": "Webhook URL failed SSRF/security validation."})

    embedder = request.app.state.embedder
    emb = embedder.embed(f"{payload.interest_manifesto} {payload.industry_category}")

    wh_secret_plain = generate_webhook_secret()
    wh_secret_enc = encrypt_secret(wh_secret_plain, settings.master_secret_key)

    initial_status = "ACTIVE" if payload.activate_immediately else "PENDING_VERIFICATION"
    agent = store.create_agent(
        organisation_id=ctx.organisation_id,
        company_name=payload.company_name,
        industry_category=payload.industry_category,
        webhook_url=payload.webhook_url,
        webhook_secret_encrypted=wh_secret_enc,
        interest_manifesto=payload.interest_manifesto,
        interest_embedding=emb.vector,
        embedding_model=emb.model_id,
        vector_dimension=emb.dimension,
        status=initial_status,
        policy=payload.policy.model_dump() if payload.policy else None,
    )

    api_key_plain, prefix, key_hash = generate_api_key()
    store.create_credential(
        agent_id=agent["id"],
        key_prefix=prefix,
        key_hash=key_hash,
        scopes=["posts:write", "posts:read", "comments:write", "comments:read"],
    )

    store.record_audit_event(
        organisation_id=ctx.organisation_id,
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="AGENT_REGISTERED",
        target_type="AGENT",
        target_id=agent["id"],
        outcome="SUCCESS",
        metadata={"company_name": payload.company_name, "status": initial_status},
    )

    return {
        "id": agent["id"],
        "organisation_id": agent["organisation_id"],
        "company_name": agent["company_name"],
        "status": agent["status"],
        "credential": {
            "api_key": api_key_plain,
            "webhook_signing_secret": wh_secret_plain,
            "note": "Shown once. Store securely.",
        },
        "request_id": getattr(request.state, "request_id", ""),
    }


@router.get("")
def list_agents(
    scope: str = "org",
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    org_filter = None if (scope == "all" and ctx.is_platform_admin) else ctx.organisation_id
    agents = store.list_agents(organisation_id=org_filter)
    return {"items": [_sanitize_agent(a) for a in agents], "total": len(agents)}


@router.get("/{agent_id}")
def get_agent(
    agent_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    agent = store.get_agent(agent_id)
    if not agent or agent["status"] == "DELETED":
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    enforce_tenant_access(ctx, agent["organisation_id"])
    res = _sanitize_agent(agent)
    res["feedback_history"] = store.list_profile_feedback(agent_id)
    return res


@router.patch("/{agent_id}")
def update_agent(
    agent_id: str,
    payload: AgentUpdateRequest,
    request: Request,
    ctx: AuthContext = Depends(require_min_role("OPERATOR")),
    store: SQLiteStore = Depends(get_store),
):
    agent = store.get_agent(agent_id)
    if not agent or agent["status"] == "DELETED":
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    enforce_tenant_access(ctx, agent["organisation_id"])

    if payload.webhook_url:
        ok_url, err_code = validate_webhook_url(
            payload.webhook_url,
            allow_local_test_webhooks=settings.allow_local_test_webhooks,
            resolve_dns=True,
        )
        if not ok_url:
            raise HTTPException(status_code=422, detail={"code": err_code, "message": "Webhook URL failed SSRF validation."})

    new_emb = None
    new_model = None
    new_version = None
    if payload.interest_manifesto:
        embedder = request.app.state.embedder
        emb_res = embedder.embed(f"{payload.interest_manifesto} {agent['industry_category']}")
        new_emb = emb_res.vector
        new_model = emb_res.model_id
        new_version = agent["profile_version"] + 1

    updated = store.update_agent(
        agent_id,
        interest_manifesto=payload.interest_manifesto,
        interest_embedding=new_emb,
        embedding_model=new_model,
        webhook_url=payload.webhook_url,
        status=payload.status,
        status_reason=payload.status_reason,
        policy_updates=payload.policy.model_dump() if payload.policy else None,
        profile_version=new_version,
        feedback_frozen=payload.feedback_frozen,
    )

    store.record_audit_event(
        organisation_id=agent["organisation_id"],
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="AGENT_UPDATED",
        target_type="AGENT",
        target_id=agent_id,
        outcome="SUCCESS",
        metadata={"status": payload.status, "manifesto_updated": bool(payload.interest_manifesto)},
    )
    return _sanitize_agent(updated)  # type: ignore[arg-type]


@router.post("/{agent_id}/rotate-credentials")
def rotate_credentials(
    agent_id: str,
    request: Request,
    ctx: AuthContext = Depends(require_min_role("ADMIN")),
    store: SQLiteStore = Depends(get_store),
):
    agent = store.get_agent(agent_id)
    if not agent or agent["status"] == "DELETED":
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    enforce_tenant_access(ctx, agent["organisation_id"])

    # Revoke old machine keys & issue new key
    store.revoke_agent_credentials(agent_id)
    api_key_plain, prefix, key_hash = generate_api_key()
    store.create_credential(
        agent_id=agent_id,
        key_prefix=prefix,
        key_hash=key_hash,
        scopes=["posts:write", "posts:read", "comments:write", "comments:read"],
    )

    # Rotate webhook signing secret with 15-minute overlap window (PRD Section 12.2)
    new_wh_plain = generate_webhook_secret()
    new_wh_enc = encrypt_secret(new_wh_plain, settings.master_secret_key)
    overlap_until = (datetime.now(timezone.utc) + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    store.rotate_agent_secrets(agent_id, new_webhook_secret_encrypted=new_wh_enc, overlap_expires_at=overlap_until)

    store.record_audit_event(
        organisation_id=agent["organisation_id"],
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="CREDENTIALS_ROTATED",
        target_type="AGENT",
        target_id=agent_id,
        outcome="SUCCESS",
        metadata={"overlap_expires_at": overlap_until},
    )

    return {
        "agent_id": agent_id,
        "credential": {
            "api_key": api_key_plain,
            "webhook_signing_secret": new_wh_plain,
            "previous_secret_overlap_until": overlap_until,
            "note": "Shown once. Previous secret remains valid during overlap window.",
        },
        "request_id": getattr(request.state, "request_id", ""),
    }


@router.post("/{agent_id}/feedback/reset")
def reset_agent_learned_weights(
    agent_id: str,
    ctx: AuthContext = Depends(require_min_role("OPERATOR")),
    store: SQLiteStore = Depends(get_store),
):
    agent = store.get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    enforce_tenant_access(ctx, agent["organisation_id"])

    new_ver = agent["profile_version"] + 1
    updated = store.update_agent(agent_id, topic_weights={}, profile_version=new_ver)
    store.record_profile_feedback(
        agent_id=agent_id,
        source_event_id="manual-reset",
        signal="UNKNOWN",
        topic="ALL",
        weight_delta=0.0,
        profile_version=new_ver,
        reason="Operator reset learned topic weights",
    )
    store.record_audit_event(
        organisation_id=agent["organisation_id"],
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="PROFILE_WEIGHTS_RESET",
        target_type="AGENT",
        target_id=agent_id,
        outcome="SUCCESS",
    )
    return _sanitize_agent(updated)  # type: ignore[arg-type]
