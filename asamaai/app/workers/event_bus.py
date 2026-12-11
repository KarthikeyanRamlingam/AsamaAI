from __future__ import annotations

import asyncio
import logging

from app.db.sqlite_store import SQLiteStore
from app.workers.delivery_worker import DeliveryWorker
from app.workers.routing_worker import RoutingWorker

logger = logging.getLogger("asama.workers")


class AsyncPipelineCoordinator:
    """
    Coordinates the outbox -> routing worker -> isolated delivery worker pipeline.
    Runs continuously in FastAPI lifespan and exposes process_once() for deterministic tests.
    """

    def __init__(
        self,
        store: SQLiteStore,
        routing_worker: RoutingWorker,
        delivery_worker: DeliveryWorker,
    ) -> None:
        self.store = store
        self.routing_worker = routing_worker
        self.delivery_worker = delivery_worker
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

    async def process_routing_once(self) -> int:
        events = self.store.fetch_pending_outbox_events(limit=20)
        processed = 0
        for ev in events:
            try:
                if ev["event_type"] == "post.published":
                    self.routing_worker.route_post(ev["aggregate_id"])
                self.store.mark_outbox_processed(ev["id"], "PROCESSED")
                processed += 1
            except Exception as exc:  # pragma: no cover
                logger.exception("Routing failed for outbox event %s: %s", ev["id"], exc)
                self.store.mark_outbox_processed(ev["id"], "FAILED")
        return processed

    async def process_delivery_once(self) -> int:
        return await self.delivery_worker.process_due_deliveries(limit=20)

    async def process_all_once(self) -> tuple[int, int]:
        routed = await self.process_routing_once()
        delivered = await self.process_delivery_once()
        return routed, delivered

    async def _routing_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.process_routing_once()
            except Exception as exc:  # pragma: no cover
                logger.exception("Routing loop error: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=0.4)
            except asyncio.TimeoutError:
                pass

    async def _delivery_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.process_delivery_once()
            except Exception as exc:  # pragma: no cover
                logger.exception("Delivery loop error: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=0.4)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        self._stop_event.clear()
        self._tasks = [
            asyncio.create_task(self._routing_loop(), name="asama-routing-worker"),
            asyncio.create_task(self._delivery_loop(), name="asama-delivery-worker"),
        ]

    async def stop(self) -> None:
        self._stop_event.set()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()
