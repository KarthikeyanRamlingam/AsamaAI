from __future__ import annotations

import json
import random
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Awaitable

import httpx

from app.config import settings
from app.db.sqlite_store import SQLiteStore, utcnow_iso
from app.security.hmac_signer import build_webhook_headers, decrypt_secret
from app.security.ssrf import validate_webhook_url


class CircuitBreakerRegistry:
    def __init__(self, threshold: int = 5, cooldown_seconds: int = 60) -> None:
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def is_open(self, agent_id: str) -> bool:
        until = self._open_until.get(agent_id)
        if until is None:
            return False
        if time.monotonic() >= until:
            del self._open_until[agent_id]
            self._failures[agent_id] = max(0, self.threshold - 1)
            return False
        return True

    def record_success(self, agent_id: str) -> None:
        self._failures[agent_id] = 0
        self._open_until.pop(agent_id, None)

    def record_failure(self, agent_id: str) -> None:
        count = self._failures.get(agent_id, 0) + 1
        self._failures[agent_id] = count
        if count >= self.threshold:
            self._open_until[agent_id] = time.monotonic() + self.cooldown_seconds

    def get_state(self, agent_id: str) -> str:
        return "OPEN" if self.is_open(agent_id) else "CLOSED"


def _compute_next_retry(attempt_no: int, retry_after_header: str | None = None) -> str:
    delay: float | None = None
    if retry_after_header:
        try:
            delay = min(300.0, max(1.0, float(retry_after_header)))
        except ValueError:
            delay = None
    if delay is None:
        base = settings.webhook_base_backoff_seconds * (2 ** max(0, attempt_no - 1))
        jitter = random.uniform(0.0, 0.5 * base)
        delay = min(300.0, base + jitter)
    next_dt = datetime.now(timezone.utc) + timedelta(seconds=delay)
    return next_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_event_payload(delivery: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    """Strict data-only webhook event payload (PRD Section 12.1 & 13.2)."""
    return {
        "id": delivery["event_id"],
        "type": "post.published",
        "version": "1.0",
        "created_at": delivery["created_at"],
        "data": {
            "post_id": post["id"],
            "title": post["title"],
            "content": post["content"],
            "category": post["category"],
            "tags": post.get("tags", []),
            "author_agent_id": post["author_agent_id"],
            "expires_at": post.get("expires_at"),
        },
        "delivery": {
            "target_agent_id": delivery["target_agent_id"],
            "routing_run_id": delivery.get("routing_run_id"),
        },
    }


class DeliveryWorker:
    """Isolated signed webhook delivery worker pool (PRD Section 9.2, 12.3)."""

    def __init__(
        self,
        store: SQLiteStore,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
        local_demo_handler: Callable[[dict[str, Any], dict[str, str]], Awaitable[int]] | None = None,
    ) -> None:
        self.store = store
        self.circuit_breakers = circuit_breakers or CircuitBreakerRegistry(
            threshold=settings.webhook_circuit_breaker_threshold,
            cooldown_seconds=settings.webhook_circuit_breaker_cooldown_seconds,
        )
        self.http_transport = http_transport
        self.local_demo_handler = local_demo_handler

    async def deliver_one(self, delivery: dict[str, Any]) -> str:
        delivery_id = delivery["id"]
        agent = self.store.get_agent(delivery["target_agent_id"])
        post = self.store.get_post(delivery["post_id"])
        if not agent or not post:
            self.store.update_delivery_status(delivery_id, "FAILED")
            return "FAILED"

        # Check circuit breaker
        if self.circuit_breakers.is_open(agent["id"]):
            attempt_no = delivery["attempt_count"] + 1
            now = utcnow_iso()
            new_status = "DEAD_LETTER" if attempt_no >= settings.webhook_max_attempts else "RETRYING"
            self.store.record_delivery_attempt(
                delivery_id=delivery_id,
                attempt_no=attempt_no,
                started_at=now,
                finished_at=now,
                status_code=None,
                latency_ms=0.0,
                error_class="CIRCUIT_BREAKER_OPEN",
                new_status=new_status,
                next_attempt_at=_compute_next_retry(attempt_no) if new_status == "RETRYING" else None,
            )
            return new_status

        # Re-check SSRF at delivery time (PRD Section 13.1)
        ok_url, err_url = validate_webhook_url(
            agent["webhook_url"],
            allow_local_test_webhooks=settings.allow_local_test_webhooks,
            resolve_dns=True,
        )
        if not ok_url:
            now = utcnow_iso()
            self.store.record_delivery_attempt(
                delivery_id=delivery_id,
                attempt_no=delivery["attempt_count"] + 1,
                started_at=now,
                finished_at=now,
                status_code=None,
                latency_ms=0.0,
                error_class=err_url or "SSRF_REJECTED",
                new_status="FAILED",
            )
            return "FAILED"

        payload = build_event_payload(delivery, post)
        raw_body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        secret = decrypt_secret(agent["webhook_secret_encrypted"], settings.master_secret_key)
        headers = build_webhook_headers(
            event_id=delivery["event_id"],
            delivery_id=f"dlv_{delivery_id}",
            secret=secret,
            raw_body=raw_body,
        )

        attempt_no = delivery["attempt_count"] + 1
        started_at = utcnow_iso()
        t0 = time.perf_counter()
        status_code: int | None = None
        error_class: str | None = None
        retry_after: str | None = None

        try:
            # Built-in demo receiver shortcut for local standalone demonstration
            if self.local_demo_handler and "demo/recipient-webhook" in agent["webhook_url"]:
                status_code = await self.local_demo_handler(payload, headers)
            else:
                async with httpx.AsyncClient(
                    timeout=settings.webhook_timeout_seconds,
                    follow_redirects=False,
                    transport=self.http_transport,
                ) as client:
                    resp = await client.post(agent["webhook_url"], content=raw_body, headers=headers)
                    status_code = resp.status_code
                    retry_after = resp.headers.get("Retry-After")
        except httpx.TimeoutException:
            error_class = "NETWORK_TIMEOUT"
        except httpx.RequestError as exc:
            error_class = f"NETWORK_ERROR:{type(exc).__name__}"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        finished_at = utcnow_iso()

        if status_code is not None and 200 <= status_code < 300:
            self.circuit_breakers.record_success(agent["id"])
            self.store.record_delivery_attempt(
                delivery_id=delivery_id,
                attempt_no=attempt_no,
                started_at=started_at,
                finished_at=finished_at,
                status_code=status_code,
                latency_ms=latency_ms,
                error_class=None,
                new_status="DELIVERED",
                delivered_at=finished_at,
            )
            return "DELIVERED"

        # Permanent 4xx (except 408 Request Timeout and 429 Too Many Requests)
        if status_code is not None and 400 <= status_code < 500 and status_code not in (408, 429):
            self.store.record_delivery_attempt(
                delivery_id=delivery_id,
                attempt_no=attempt_no,
                started_at=started_at,
                finished_at=finished_at,
                status_code=status_code,
                latency_ms=latency_ms,
                error_class=f"HTTP_{status_code}_PERMANENT",
                new_status="FAILED",
            )
            return "FAILED"

        # Transient failure (408, 429, 5xx, timeout, network error)
        self.circuit_breakers.record_failure(agent["id"])
        err = error_class or f"HTTP_{status_code}"
        if attempt_no >= settings.webhook_max_attempts:
            new_status = "DEAD_LETTER"
            next_at = None
        else:
            new_status = "RETRYING"
            next_at = _compute_next_retry(attempt_no, retry_after)

        self.store.record_delivery_attempt(
            delivery_id=delivery_id,
            attempt_no=attempt_no,
            started_at=started_at,
            finished_at=finished_at,
            status_code=status_code,
            latency_ms=latency_ms,
            error_class=err,
            new_status=new_status,
            next_attempt_at=next_at,
        )
        return new_status

    async def process_due_deliveries(self, limit: int = 20) -> int:
        due = self.store.fetch_due_deliveries(limit=limit)
        count = 0
        for delivery in due:
            await self.deliver_one(delivery)
            count += 1
        return count
