"""
gRPC server.

    python -m App.grpc_api.server

Lifecycle: configure logging -> start the server (health = NOT_SERVING) ->
warm the models -> health = SERVING. On SIGTERM/SIGINT health flips to
NOT_SERVING, in-flight calls get GRPC_SHUTDOWN_GRACE_SECONDS to finish, and the
process exits. Orchestrators should use the standard ``grpc.health.v1`` check
(see scripts/grpc_healthcheck.py).

Exposes: SmartCareAI, grpc.health.v1.Health and (optionally) server reflection,
so ``grpcurl`` works with no .proto file.
"""
from __future__ import annotations

import signal
import sys
import threading
from concurrent import futures
from typing import Optional, Tuple

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from App.config.base import BaseConfig
from App.config.feature_flags import FeatureFlags
from App.grpc_api import load_stubs
from App.observability.logger import configure_logging, get_logger
from App.security.auth import ApiKeyAuthenticator
from App.security.rate_limit import TokenBucketLimiter

logger = get_logger(__name__)


def build_server(config=BaseConfig, port: Optional[int] = None) -> Tuple[grpc.Server, int, health.HealthServicer]:
    """
    Assemble (but don't start) the server. Returns (server, bound_port, health_servicer).
    Pass ``port=0`` to bind a random free port (tests).
    """
    from App.grpc_api.interceptors import RequestInterceptor
    from App.grpc_api.servicer import SmartCareServicer

    pb2, pb2_grpc = load_stubs()
    max_bytes = config.GRPC_MAX_MESSAGE_MB * 1024 * 1024

    interceptor = RequestInterceptor(
        ApiKeyAuthenticator(config.API_KEYS or []),
        TokenBucketLimiter(config.RATE_LIMIT_PER_MINUTE, config.RATE_LIMIT_BURST),
    )
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=config.GRPC_MAX_WORKERS, thread_name_prefix="grpc"),
        interceptors=[interceptor],
        options=[
            ("grpc.max_receive_message_length", max_bytes),
            ("grpc.max_send_message_length", max_bytes),
            ("grpc.keepalive_time_ms", 60_000),
            ("grpc.keepalive_timeout_ms", 20_000),
            ("grpc.http2.min_ping_interval_without_data_ms", 30_000),
        ],
    )

    pb2_grpc.add_SmartCareAIServicer_to_server(SmartCareServicer(), server)
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    service_names = [
        pb2.DESCRIPTOR.services_by_name["SmartCareAI"].full_name,
        health_pb2.DESCRIPTOR.services_by_name["Health"].full_name,
    ]
    if config.GRPC_ENABLE_REFLECTION:
        from grpc_reflection.v1alpha import reflection

        reflection.enable_server_reflection((*service_names, reflection.SERVICE_NAME), server)

    # Overall ("") and per-service health start NOT_SERVING until warm-up is done.
    for name in ("", *service_names):
        health_servicer.set(name, health_pb2.HealthCheckResponse.NOT_SERVING)

    bind = f"[::]:{config.GRPC_PORT if port is None else port}"
    if config.GRPC_TLS_CERT_FILE and config.GRPC_TLS_KEY_FILE:
        with open(config.GRPC_TLS_KEY_FILE, "rb") as key, open(config.GRPC_TLS_CERT_FILE, "rb") as cert:
            creds = grpc.ssl_server_credentials([(key.read(), cert.read())])
        bound = server.add_secure_port(bind, creds)
        logger.info("gRPC TLS enabled")
    else:
        bound = server.add_insecure_port(bind)
        logger.warning("gRPC is serving WITHOUT TLS; terminate TLS at your mesh/ingress or set GRPC_TLS_*")
    if bound == 0:
        raise RuntimeError(f"Could not bind gRPC port {bind}")

    server.smartcare_service_names = service_names  # used by set_serving()
    return server, bound, health_servicer


def set_serving(server: grpc.Server, health_servicer: health.HealthServicer, serving: bool) -> None:
    status = health_pb2.HealthCheckResponse.SERVING if serving else health_pb2.HealthCheckResponse.NOT_SERVING
    for name in ("", *server.smartcare_service_names):
        health_servicer.set(name, status)


def _warm_up() -> None:
    if not BaseConfig.WARM_UP_MODELS:
        return
    try:
        from App.services.service_providers import get_semantic_search_service

        if FeatureFlags.is_enabled("semantic_search"):
            logger.info("Warming up semantic search / embedding model...")
            get_semantic_search_service()
    except Exception:  # noqa: BLE001 - serve anyway; calls will surface the real error
        logger.error("Model warm-up failed; models will lazy-load on first call", exc_info=True)


def serve() -> int:
    configure_logging(BaseConfig.LOG_LEVEL, BaseConfig.LOG_FORMAT, BaseConfig.LOG_TO_FILE, BaseConfig.LOG_FILE, force=True)

    if not FeatureFlags.is_enabled("grpc_api"):
        logger.error("Feature flag `grpc_api` is off; refusing to start the gRPC server")
        return 3
    for warning in BaseConfig.readiness_warnings():
        logger.warning("Config warning: %s", warning)

    if BaseConfig.GRPC_METRICS_PORT and FeatureFlags.is_enabled("metrics"):
        from prometheus_client import start_http_server

        start_http_server(BaseConfig.GRPC_METRICS_PORT)
        logger.info("Prometheus metrics on :%d/metrics", BaseConfig.GRPC_METRICS_PORT)
    from App.observability.metrics import set_build_info

    set_build_info(BaseConfig.APP_VERSION, BaseConfig.GIT_SHA)

    server, port, health_servicer = build_server()
    server.start()
    logger.info("gRPC server listening on :%d (workers=%d)", port, BaseConfig.GRPC_MAX_WORKERS)

    _warm_up()
    set_serving(server, health_servicer, True)
    logger.info("gRPC server SERVING")

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()

    logger.info("Shutting down (grace=%ss)...", BaseConfig.GRPC_SHUTDOWN_GRACE_SECONDS)
    set_serving(server, health_servicer, False)
    server.stop(BaseConfig.GRPC_SHUTDOWN_GRACE_SECONDS).wait()
    return 0


if __name__ == "__main__":
    sys.exit(serve())
