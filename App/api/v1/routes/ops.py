"""Un-versioned operational endpoints, registered on the app root."""
from flask import Blueprint, Response

from App.config.feature_flags import FeatureFlags
from App.observability.metrics import render_metrics

bp = Blueprint("ops", __name__)


@bp.route("/metrics", methods=["GET"])
def prometheus_metrics():
    """
    Prometheus scrape target. Not authenticated (Prometheus can't send an app
    API key) — keep it off the public internet: scrape over the internal
    network and don't route /metrics through your public gateway.
    """
    if not FeatureFlags.is_enabled("metrics"):
        return Response("metrics disabled\n", status=404, mimetype="text/plain")
    body, content_type = render_metrics()
    return Response(body, mimetype=content_type)
