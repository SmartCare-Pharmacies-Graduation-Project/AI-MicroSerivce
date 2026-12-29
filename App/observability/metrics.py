"""
Prometheus metrics.

Works in both deployment shapes:

* **Gunicorn (multi-process)** — set ``PROMETHEUS_MULTIPROC_DIR`` to an empty,
  writable directory *before* the process starts (the Docker entrypoint does).
  Every worker writes its samples there and ``/metrics`` aggregates them.
  ``gunicorn_conf.child_exit`` tidies up after dead workers.
* **Single process (gRPC server, dev server, tests)** — default registry.

Metric names are deliberately low-cardinality: REST endpoints are labelled with
the *route template* (``/api/v1/semantic-search``), never the raw URL.

Drift/quality signals (see Docs/11-mlops.md):
    smartcare_intent_decisions_total{decision}   share of rejected queries
    smartcare_search_top_score                   distribution of best-match score
    smartcare_cache_events_total{cache,event}    cache hit ratio
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Iterator

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
_SCORE_BUCKETS = (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)

HTTP_REQUESTS = Counter(
    "smartcare_http_requests_total", "REST requests", ["method", "endpoint", "status"]
)
HTTP_LATENCY = Histogram(
    "smartcare_http_request_duration_seconds", "REST request latency",
    ["method", "endpoint"], buckets=_LATENCY_BUCKETS,
)
HTTP_IN_PROGRESS = Gauge(
    "smartcare_http_requests_in_progress", "REST requests being served",
    multiprocess_mode="livesum",
)

GRPC_REQUESTS = Counter(
    "smartcare_grpc_requests_total", "gRPC requests", ["method", "code"]
)
GRPC_LATENCY = Histogram(
    "smartcare_grpc_request_duration_seconds", "gRPC request latency",
    ["method"], buckets=_LATENCY_BUCKETS,
)

INFERENCE_LATENCY = Histogram(
    "smartcare_ml_inference_seconds", "Time spent inside an ML model",
    ["model"], buckets=_LATENCY_BUCKETS,
)
CACHE_EVENTS = Counter(
    "smartcare_cache_events_total", "Cache lookups", ["cache", "event"]
)
INTENT_DECISIONS = Counter(
    "smartcare_intent_decisions_total", "Intent-classifier outcomes", ["decision"]
)
SEARCH_TOP_SCORE = Histogram(
    "smartcare_search_top_score", "Similarity score of the best search hit",
    buckets=_SCORE_BUCKETS,
)
RATE_LIMITED = Counter("smartcare_rate_limited_total", "Requests rejected by the rate limiter", ["transport"])
AUTH_FAILURES = Counter("smartcare_auth_failures_total", "Rejected credentials", ["transport"])

SYNC_RUNS = Counter("smartcare_sync_runs_total", "Vector sync runs", ["result"])
SYNC_ITEMS = Counter("smartcare_sync_items_total", "Products handled by sync", ["outcome"])
SYNC_LAST_SUCCESS = Gauge(
    "smartcare_sync_last_success_timestamp_seconds", "Unix time of the last good sync",
    multiprocess_mode="max",
)
BUILD_INFO = Gauge(
    "smartcare_build_info", "Constant 1, labelled with the running build",
    ["version", "git_sha"], multiprocess_mode="max",
)


def set_build_info(version: str, git_sha: str) -> None:
    BUILD_INFO.labels(version=version, git_sha=git_sha).set(1)


@contextmanager
def track_inference(model: str) -> Iterator[None]:
    """Time a model call:  ``with track_inference("embedding"): ...``"""
    start = time.perf_counter()
    try:
        yield
    finally:
        INFERENCE_LATENCY.labels(model=model).observe(time.perf_counter() - start)


def cache_event(cache: str, hit: bool) -> None:
    CACHE_EVENTS.labels(cache=cache, event="hit" if hit else "miss").inc()


def render_metrics() -> tuple[bytes, str]:
    """Body + content-type for the /metrics endpoint."""
    if os.getenv("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(), CONTENT_TYPE_LATEST


def mark_process_dead(pid: int) -> None:
    """Called from gunicorn's child_exit hook."""
    if os.getenv("PROMETHEUS_MULTIPROC_DIR"):
        multiprocess.mark_process_dead(pid)
