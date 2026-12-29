"""
In-process token-bucket rate limiter.

Each client gets ``burst`` tokens that refill at ``per_minute / 60`` per second;
a request costs one token. The client table is a bounded LRU so a flood of
spoofed identities cannot grow memory without limit.

Scope: the limiter is **per process**. With N Gunicorn workers a client can use
up to N× the configured rate. That is fine as an abuse brake; if you need an
exact global limit, enforce it at the gateway/ingress or back this class with
Redis (same ``check()`` signature).
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Callable, Tuple


class TokenBucketLimiter:
    def __init__(
        self,
        per_minute: int,
        burst: int,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ):
        if per_minute <= 0 or burst <= 0:
            raise ValueError("per_minute and burst must be positive")
        self.rate_per_second = per_minute / 60.0
        self.burst = float(burst)
        self.max_clients = max_clients
        self._clock = clock
        self._lock = threading.Lock()
        # key -> (tokens, last_refill_time)
        self._buckets: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()

    def check(self, key: str) -> Tuple[bool, float]:
        """Consume a token. Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate_per_second)

            if tokens >= 1.0:
                allowed, retry_after = True, 0.0
                tokens -= 1.0
            else:
                allowed = False
                retry_after = (1.0 - tokens) / self.rate_per_second

            self._buckets[key] = (tokens, now)
            self._buckets.move_to_end(key)
            while len(self._buckets) > self.max_clients:
                self._buckets.popitem(last=False)
            return allowed, retry_after

    def __len__(self) -> int:
        return len(self._buckets)
