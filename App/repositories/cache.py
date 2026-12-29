"""
In-process TTL cache used to avoid re-running expensive ML inference
(embeddings, intent classification, vector search) for repeated requests.

This is intentionally dependency-free (no Redis) so it works out of the box
in every environment. Swap for a Redis-backed implementation behind the same
interface if the service is ever scaled to multiple nodes and a shared cache
becomes worthwhile.

Thread-safe: Gunicorn's default sync worker is single-threaded per process,
but the lock keeps this safe if --threads > 1 or a threaded worker class is
used, and avoids surprises under future refactors.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple


class TTLCache:
    """A small, bounded, thread-safe TTL + LRU cache."""

    def __init__(self, max_size: int = 512, ttl_seconds: int = 300):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None

            expires_at, value = entry
            if expires_at < time.monotonic():
                del self._store[key]
                return None

            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = (time.monotonic() + self.ttl_seconds, value)
            self._store.move_to_end(key)

            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


def make_cache_key(*parts: Any) -> str:
    """
    Build a stable cache key from arbitrary (JSON-serializable) parts.
    Using a hash keeps keys short and avoids leaking raw query text into
    log lines/metrics that print cache keys.
    """
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# Shared, process-local caches. Each Gunicorn worker gets its own instance,
# which is fine: it still eliminates repeat model inference within a worker's
# lifetime, and worker recycling (see gunicorn_conf.py) keeps memory bounded.
from App.config.base import BaseConfig  # noqa: E402

semantic_search_cache = TTLCache(
    max_size=BaseConfig.SEARCH_CACHE_SIZE, ttl_seconds=BaseConfig.SEARCH_CACHE_TTL_SECONDS
)
embedding_cache = TTLCache(max_size=2 * BaseConfig.SEARCH_CACHE_SIZE, ttl_seconds=900)
