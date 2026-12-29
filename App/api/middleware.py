"""
Cross-cutting REST concerns, installed once by ``create_app``:

    request id  →  auth  →  rate limit  →  (route)  →  metrics + access log + headers

Auth, rate limiting and metrics are each behind a feature flag that is checked
*per request*, so they can be switched with the flag file without a restart.
Public paths (health probes, /metrics) bypass auth and rate limiting so
orchestrators and Prometheus keep working.
"""
from __future__ import annotations

import time
import uuid

from flask import Flask, Response, g, jsonify, request

from App.config.feature_flags import FeatureFlags
from App.observability import metrics
from App.observability.logger import get_logger, request_id_var
from App.security.auth import ApiKeyAuthenticator, extract_api_key
from App.security.rate_limit import TokenBucketLimiter

logger = get_logger(__name__)

_PUBLIC_PREFIXES = ("/api/v1/health", "/metrics")


def _is_public(path: str) -> bool:
    return path.startswith(_PUBLIC_PREFIXES)


def _client_ip(trust_proxy: bool) -> str:
    if trust_proxy:
        forwarded = request.headers.get("X-Forwarded-For", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


def init_request_pipeline(app: Flask) -> None:
    authenticator = ApiKeyAuthenticator(app.config.get("API_KEYS") or [])
    limiter = TokenBucketLimiter(
        per_minute=int(app.config.get("RATE_LIMIT_PER_MINUTE", 120)),
        burst=int(app.config.get("RATE_LIMIT_BURST", 30)),
    )
    trust_proxy = bool(app.config.get("TRUST_PROXY_HEADERS", False))

    if FeatureFlags.is_enabled("api_auth") and not authenticator.configured:
        logger.error("Feature `api_auth` is ON but API_KEYS is empty — every request will be rejected")

    # Exposed for tests / introspection.
    app.extensions["authenticator"] = authenticator
    app.extensions["rate_limiter"] = limiter

    @app.before_request
    def _begin_request():
        g.request_id = (request.headers.get("X-Request-ID") or uuid.uuid4().hex)[:64]
        g.request_token = request_id_var.set(g.request_id)
        g.started = time.perf_counter()
        g.client_id = None
        if FeatureFlags.is_enabled("metrics"):
            metrics.HTTP_IN_PROGRESS.inc()
            g.counted_in_progress = True

        # Reject oversized bodies up front. Relying on Werkzeug alone doesn't work:
        # it raises 413 while a route reads request.files, where the route's own
        # `except Exception` turns it into a 500.
        limit = app.config.get("MAX_CONTENT_LENGTH")
        if limit and request.content_length and request.content_length > limit:
            resp = jsonify({"error": "Payload Too Large",
                            "message": f"Request body exceeds the {limit // (1024 * 1024) or 1} MB limit"})
            resp.status_code = 413
            return resp

        if _is_public(request.path):
            return None

        if FeatureFlags.is_enabled("api_auth"):
            client = authenticator.authenticate(extract_api_key(request.headers))
            if client is None:
                metrics.AUTH_FAILURES.labels(transport="rest").inc()
                logger.warning("Rejected request with missing/invalid API key path=%s", request.path)
                resp = jsonify({"error": "Unauthorized", "message": "A valid API key is required"})
                resp.status_code = 401
                resp.headers["WWW-Authenticate"] = 'Bearer realm="smartcare-ai"'
                return resp
            g.client_id = client

        if FeatureFlags.is_enabled("rate_limiting"):
            key = g.client_id or f"ip:{_client_ip(trust_proxy)}"
            allowed, retry_after = limiter.check(key)
            if not allowed:
                metrics.RATE_LIMITED.labels(transport="rest").inc()
                resp = jsonify({"error": "Too Many Requests", "message": "Rate limit exceeded"})
                resp.status_code = 429
                resp.headers["Retry-After"] = str(max(1, int(retry_after + 0.999)))
                return resp
        return None

    @app.after_request
    def _finish_request(response: Response) -> Response:
        duration = time.perf_counter() - getattr(g, "started", time.perf_counter())
        endpoint = request.url_rule.rule if request.url_rule else "unmatched"

        if FeatureFlags.is_enabled("metrics"):
            metrics.HTTP_REQUESTS.labels(request.method, endpoint, response.status_code).inc()
            metrics.HTTP_LATENCY.labels(request.method, endpoint).observe(duration)

        response.headers["X-Request-ID"] = getattr(g, "request_id", "-")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Cache-Control", "no-store")

        if not request.path.startswith("/api/v1/health") and request.path != "/metrics":
            logger.info(
                "request completed",
                extra={
                    "method": request.method,
                    "path": request.path,
                    "status": response.status_code,
                    "duration_ms": round(duration * 1000, 2),
                    "client": getattr(g, "client_id", None),
                },
            )
        return response

    @app.teardown_request
    def _end_request(_exc):
        if getattr(g, "counted_in_progress", False):
            metrics.HTTP_IN_PROGRESS.dec()
        token = getattr(g, "request_token", None)
        if token is not None:
            try:
                request_id_var.reset(token)
            except ValueError:
                pass
