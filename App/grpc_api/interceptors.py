"""
Server interceptor: request id, API-key auth, rate limiting, metrics, access log.

It is the gRPC twin of App/api/middleware.py and uses the same authenticator,
limiter, flags and metrics, so both transports behave identically.
Health-check and reflection calls bypass auth and rate limiting.
"""
from __future__ import annotations

import time
import uuid

import grpc

from App.config.feature_flags import FeatureFlags
from App.observability import metrics
from App.observability.logger import get_logger, request_id_var
from App.security.auth import ApiKeyAuthenticator, extract_api_key
from App.security.rate_limit import TokenBucketLimiter

logger = get_logger(__name__)

_PUBLIC_PREFIXES = ("/grpc.health.v1.Health/", "/grpc.reflection.")


def _peer_host(peer: str) -> str:
    """'ipv4:10.0.0.5:51234' -> '10.0.0.5' (ports change per connection)."""
    peer = peer.split(":", 1)[-1] if peer.startswith(("ipv4:", "ipv6:")) else peer
    return peer.rsplit(":", 1)[0] if peer.count(":") >= 1 else peer


class RequestInterceptor(grpc.ServerInterceptor):
    def __init__(self, authenticator: ApiKeyAuthenticator, limiter: TokenBucketLimiter):
        self._auth = authenticator
        self._limiter = limiter

    def intercept_service(self, continuation, handler_call_details):
        handler = continuation(handler_call_details)
        method = handler_call_details.method
        if handler is None or handler.unary_unary is None or method.startswith(_PUBLIC_PREFIXES):
            return handler

        inner = handler.unary_unary
        short = method.rsplit("/", 1)[-1]

        def wrapper(request, context):
            md = {k.lower(): v for k, v in context.invocation_metadata()}
            rid = (md.get("x-request-id") or uuid.uuid4().hex)[:64]
            token = request_id_var.set(rid)
            context.set_trailing_metadata((("x-request-id", rid),))
            started = time.perf_counter()
            client = None
            code = grpc.StatusCode.OK
            try:
                if FeatureFlags.is_enabled("api_auth"):
                    client = self._auth.authenticate(extract_api_key(md))
                    if client is None:
                        metrics.AUTH_FAILURES.labels(transport="grpc").inc()
                        logger.warning("Rejected gRPC call with missing/invalid API key method=%s", short)
                        context.abort(grpc.StatusCode.UNAUTHENTICATED, "A valid API key is required")

                if FeatureFlags.is_enabled("rate_limiting"):
                    allowed, retry_after = self._limiter.check(client or f"ip:{_peer_host(context.peer())}")
                    if not allowed:
                        metrics.RATE_LIMITED.labels(transport="grpc").inc()
                        context.abort(
                            grpc.StatusCode.RESOURCE_EXHAUSTED,
                            f"Rate limit exceeded; retry in {max(1, int(retry_after + 0.999))}s",
                        )
                return inner(request, context)
            except BaseException:
                code = context.code() or grpc.StatusCode.UNKNOWN
                raise
            finally:
                duration = time.perf_counter() - started
                if FeatureFlags.is_enabled("metrics"):
                    metrics.GRPC_REQUESTS.labels(short, code.name).inc()
                    metrics.GRPC_LATENCY.labels(short).observe(duration)
                logger.info(
                    "grpc call completed",
                    extra={"method": short, "code": code.name,
                           "duration_ms": round(duration * 1000, 2), "client": client},
                )
                request_id_var.reset(token)

        return grpc.unary_unary_rpc_method_handler(
            wrapper,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
