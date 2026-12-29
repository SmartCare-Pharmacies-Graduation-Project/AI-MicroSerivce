"""
Health, readiness and operational endpoints.

    GET /api/v1/health          liveness + build info + feature flags (kept for backward compatibility)
    GET /api/v1/health/live     liveness only      -> 200 while the process is up
    GET /api/v1/health/ready    readiness          -> 503 until models are loaded & the vector DB answers
    GET /api/v1/models          model registry (+ integrity with ?verify=true)
    GET /api/v1/features        every feature flag with its source and description

Health endpoints are public (no API key) so probes and load balancers work.
"""
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request

from App.config.feature_flags import FeatureFlags
from App.observability.logger import get_logger
from App.observability.readiness import readiness_report

logger = get_logger(__name__)

bp = Blueprint("health", __name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@bp.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": current_app.config.get("APP_NAME", "SmartCare-AI"),
        "timestamp": _now(),
        "version": current_app.config.get("APP_VERSION"),
        "git_sha": current_app.config.get("GIT_SHA"),
        "features": FeatureFlags.get_all(),
    }), 200


@bp.route("/health/live", methods=["GET"])
def liveness():
    return jsonify({"status": "alive", "timestamp": _now()}), 200


@bp.route("/health/ready", methods=["GET"])
def readiness():
    ready, body = readiness_report(current_app.config)
    body["timestamp"] = _now()
    return jsonify(body), (200 if ready else 503)


@bp.route("/models", methods=["GET"])
def models():
    from App.mlops.registry import get_registry

    verify = request.args.get("verify", "false").lower() == "true"
    registry = get_registry(current_app.config.get("MODEL_REGISTRY_PATH"))
    return jsonify({"models": registry.describe(verify=verify)}), 200


@bp.route("/features", methods=["GET"])
def features():
    return jsonify({"features": FeatureFlags.describe()}), 200
