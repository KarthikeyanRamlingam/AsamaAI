from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_consume(self, key: str, limit: int, now: float | None = None) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self.window_seconds - (ts - q[0])))
                return False, retry_after
            q.append(ts)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
