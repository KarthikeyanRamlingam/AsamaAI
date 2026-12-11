from __future__ import annotations

import json
import time
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request
import httpx

from app.api.schemas import DeliveryFeedbackRequest, WebhookTestRequest
from app.config import settings
from app.db.sqlite_store import SQLiteStore, utcnow_iso
from app.ml.feedback import QualifiedSignal, classify_delivery_signal, compute_bounded_weight_delta
from app.security.auth import AuthContext, enforce_tenant_access, get_auth_context, get_store, require_min_role
from app.security.hmac_signer import build_webhook_headers, decrypt_secret
from app.security.ssrf import validate_webhook_url

router = APIRouter(prefix="/api/v1", tags=["Webhooks & Deliveries"])


@router.post("/webhooks/test")
async def test_webhook(
    payload: WebhookTestRequest,
    request: Request,
    ctx: AuthContext = Depends(require_min_role("OPERATOR")),
    store: SQLiteStore = Depends(get_store),
):
    agent = store.get_agent(payload.agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    enforce_tenant_access(ctx, agent["organisation_id"])

    ok_url, err_url = validate_webhook_url(
        agent["webhook_url"],
        allow_local_test_webhooks=settings.allow_local_test_webhooks,
        resolve_dns=True,
    )
    if not ok_url:
        raise HTTPException(status_code=422, detail={"code": err_url, "message": "Webhook URL failed SSRF validation."})

    event_id = f"evt_test_{uuid.uuid4().hex[:12]}"
    delivery_id = f"dlv_test_{uuid.uuid4().hex[:12]}"
    test_body = {
        "id": event_id,
        "type": "webhook.test",
        "version": "1.0",
        "created_at": utcnow_iso(),
        "data": {"title": payload.sample_title, "target_agent_id": agent["id"]},
    }
    raw_body = json.dumps(test_body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    secret = decrypt_secret(agent["webhook_secret_encrypted"], settings.master_secret_key)
    headers = build_webhook_headers(event_id, delivery_id, secret, raw_body)

    t0 = time.perf_counter()
    status_code = None
    error_class = None

    if "demo/recipient-webhook" in agent["webhook_url"]:
        demo_handler = getattr(request.app.state, "demo_webhook_handler", None)
        if demo_handler:
            status_code = await demo_handler(test_body, headers)
        else:
            status_code = 200
    else:
        try:
            async with httpx.AsyncClient(timeout=settings.webhook_timeout_seconds, follow_redirects=False) as client:
                resp = await client.post(agent["webhook_url"], content=raw_body, headers=headers)
                status_code = resp.status_code
        except httpx.RequestError as exc:
            error_class = type(exc).__name__

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    store.record_audit_event(
        organisation_id=agent["organisation_id"],
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="WEBHOOK_TEST_SENT",
        target_type="AGENT",
        target_id=agent["id"],
        outcome="SUCCESS" if status_code and 200 <= status_code < 300 else "FAILED",
        metadata={"status_code": status_code, "latency_ms": latency_ms, "error_class": error_class},
    )
    return {
        "event_id": event_id,
        "delivery_id": delivery_id,
        "status_code": status_code,
        "latency_ms": latency_ms,
        "error_class": error_class,
        "verified": bool(status_code and 200 <= status_code < 300),
    }


@router.get("/deliveries")
def list_deliveries(
    scope: str = "org",
    post_id: str | None = None,
    ctx: AuthContext = Depends(get_auth_context),
    store: SQLiteStore = Depends(get_store),
):
    org_filter = None if (scope == "all" and ctx.is_platform_admin) else ctx.organisation_id
    items = store.list_deliveries(organisation_id=org_filter, post_id=post_id)
    return {"items": items, "total": len(items)}


@router.post("/deliveries/{delivery_id}/replay")
async def replay_delivery(
    delivery_id: str,
    request: Request,
    ctx: AuthContext = Depends(require_min_role("OPERATOR")),
    store: SQLiteStore = Depends(get_store),
):
    delivery = store.get_delivery(delivery_id)
    if not delivery:
        raise HTTPException(status_code=404, detail={"code": "DELIVERY_NOT_FOUND", "message": "Delivery not found."})
    agent = store.get_agent(delivery["target_agent_id"])
    if not agent:
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Target agent not found."})
    enforce_tenant_access(ctx, agent["organisation_id"])

    delivery_worker = request.app.state.delivery_worker
    new_status = await delivery_worker.deliver_one(delivery)
    store.record_audit_event(
        organisation_id=agent["organisation_id"],
        actor_type=ctx.actor_type,
        actor_id=ctx.actor_id,
        action="DELIVERY_REPLAYED",
        target_type="DELIVERY",
        target_id=delivery_id,
        outcome=new_status,
    )
    return {"delivery_id": delivery_id, "status": new_status}


@router.post("/deliveries/{delivery_id}/feedback")
def submit_delivery_feedback(
    delivery_id: str,
    payload: DeliveryFeedbackRequest,
    ctx: AuthContext = Depends(require_min_role("OPERATOR")),
    store: SQLiteStore = Depends(get_store),
):
    delivery = store.get_delivery(delivery_id)
    if not delivery:
        raise HTTPException(status_code=404, detail={"code": "DELIVERY_NOT_FOUND", "message": "Delivery not found."})
    agent = store.get_agent(delivery["target_agent_id"])
    post = store.get_post(delivery["post_id"])
    if not agent or not post:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Associated agent or post missing."})
    enforce_tenant_access(ctx, agent["organisation_id"])

    qualified = classify_delivery_signal(
        delivery_status=delivery["status"],
        explicit_feedback=payload.signal,
        has_comment=False,
    )
    if qualified == "UNKNOWN":
        return {
            "qualified_signal": "UNKNOWN",
            "applied": False,
            "reason": "Transport failure or non-delivered event cannot shift agent interest profile.",
        }

    if payload.signal in ("RELEVANT", "ENGAGED"):
        store.update_delivery_status(delivery_id, "ENGAGED")
    elif payload.signal in ("IRRELEVANT", "DISMISS"):
        store.update_delivery_status(delivery_id, "IGNORED")

    topic = post["category"].upper()
    new_ver = agent["profile_version"]
    delta_applied = 0.0

    # Record signal
    store.record_profile_feedback(
        agent_id=agent["id"],
        source_event_id=delivery["event_id"],
        signal=qualified,
        topic=topic,
        weight_delta=0.0,
        profile_version=new_ver,
        reason=payload.reason or f"Operator feedback: {payload.signal}",
    )

    if payload.apply_profile_update and not agent["feedback_frozen"]:
        history = store.list_profile_feedback(agent["id"])
        signals = [
            QualifiedSignal(
                event_id=h["source_event_id"],
                agent_id=h["agent_id"],
                topic=h["topic"],
                signal=h["signal"],
                reason=h.get("reason") or "",
            )
            for h in history
        ]
        current_weights = dict(agent.get("topic_weights") or {})
        deltas = compute_bounded_weight_delta(signals, current_weights)
        if topic in deltas:
            delta_applied = deltas[topic]
            current_weights[topic] = round(current_weights.get(topic, 0.0) + delta_applied, 4)
            new_ver += 1
            store.update_agent(agent["id"], topic_weights=current_weights, profile_version=new_ver)
            store.record_profile_feedback(
                agent_id=agent["id"],
                source_event_id=delivery["event_id"],
                signal=qualified,
                topic=topic,
                weight_delta=delta_applied,
                profile_version=new_ver,
                reason=f"Bounded profile weight update ({delta_applied:+.4f}) after meeting minimum sample threshold",
            )

    return {
        "qualified_signal": qualified,
        "topic": topic,
        "weight_delta": delta_applied,
        "profile_version": new_ver,
    }
