"""
Manual vector-sync trigger.

    POST /api/v1/sync   body (optional): {"full": true}

Disabled unless the ``manual_sync`` feature flag is on, and — like every
non-health endpoint — protected by the API key when ``api_auth`` is on. The sync
runs in a background thread: the call returns 202 immediately and a second call
while one is running returns 409. Progress shows up in the logs and in the
``smartcare_sync_*`` metrics.
"""
from flask import Blueprint, jsonify, request

from App.config.feature_flags import FeatureFlags
from App.observability.logger import get_logger

logger = get_logger(__name__)

bp = Blueprint("sync", __name__)


@bp.route("/sync", methods=["POST"])
def sync():
    if not FeatureFlags.is_enabled("manual_sync"):
        return jsonify({
            "error": "Feature disabled",
            "message": "Manual sync is disabled (enable the `manual_sync` feature flag)",
        }), 503

    payload = request.get_json(silent=True) or {}
    full = bool(payload.get("full", False))

    from App.services.Sync_vector_Db.runner import sync_runner

    outcome = sync_runner.trigger(full=full)
    if outcome == "already_running":
        return jsonify({"status": "already_running", "message": "A sync is already in progress"}), 409

    logger.info("Manual sync started (full=%s)", full)
    return jsonify({"status": "started", "full": full}), 202
