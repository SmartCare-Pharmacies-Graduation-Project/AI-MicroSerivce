"""
SmartCare-AI Flask application factory.

Importing ``App`` is deliberately cheap: routes (and through them the ML
libraries) are imported inside ``create_app``, not at package import time. That
lets ``App.config``, ``App.mlops`` etc. be used by scripts, the gRPC server and
unit tests without booting Flask or loading PyTorch.
"""
from flask import Flask, jsonify

from App.config import get_config
from App.observability.logger import setup_logger


def create_app(config_class=None) -> Flask:
    app = Flask(__name__)

    if config_class is None:
        config_class = get_config()
    app.config.from_object(config_class)

    # Logging first, so everything below is captured in the configured format.
    from App.observability.logger import configure_logging

    configure_logging(
        level=app.config.get("LOG_LEVEL"),
        fmt=app.config.get("LOG_FORMAT"),
        to_file=app.config.get("LOG_TO_FILE"),
        log_file=app.config.get("LOG_FILE"),
        force=True,
    )
    logger = setup_logger("smartcare", app.config.get("LOG_LEVEL"))
    logger.info(
        "Starting %s v%s (%s) in %s mode",
        app.config.get("APP_NAME"), app.config.get("APP_VERSION"),
        app.config.get("GIT_SHA"), app.config.get("ENV"),
    )
    for warning in config_class.readiness_warnings():
        logger.warning("Config warning: %s", warning)

    from App.observability.metrics import set_build_info

    set_build_info(app.config.get("APP_VERSION"), app.config.get("GIT_SHA"))

    # Request pipeline (request-id, auth, rate limiting, metrics) then routes.
    from App.api.middleware import init_request_pipeline
    from App.api.v1.routes import register_v1_blueprints

    init_request_pipeline(app)
    register_v1_blueprints(app)
    _register_error_handlers(app, logger)

    _warm_up_models(app, logger)

    logger.info("SmartCare-AI application initialized successfully")
    return app


def _register_error_handlers(app: Flask, logger) -> None:
    from App.utils.exceptions import SmartCareException

    def _err(status: int, error: str, message: str):
        return jsonify({"error": error, "message": message}), status

    @app.errorhandler(400)
    def bad_request(_e):
        return _err(400, "Bad Request", "The request could not be understood")

    @app.errorhandler(404)
    def not_found(_e):
        return jsonify({"error": "Not Found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(_e):
        return _err(405, "Method Not Allowed", "This method is not supported on this endpoint")

    @app.errorhandler(413)
    def too_large(_e):
        limit_mb = app.config.get("MAX_CONTENT_LENGTH", 0) // (1024 * 1024)
        return _err(413, "Payload Too Large", f"Request body exceeds the {limit_mb} MB limit")

    @app.errorhandler(500)
    def internal_error(error):
        logger.error(error, exc_info=True)
        return jsonify({"error": "Internal Server Error"}), 500

    @app.errorhandler(SmartCareException)
    def handle_smartcare_exception(error):
        return jsonify({"error": error.message}), error.status_code


def _warm_up_models(app: Flask, logger) -> None:
    """
    Eagerly load ML-backed services during startup instead of on the first
    request.

    With Gunicorn's ``preload_app = True`` this runs ONCE in the master process
    before forking; workers then share the loaded model pages copy-on-write, so
    every worker is ready immediately and no unlucky first caller pays the
    multi-second model-load cost after each deploy/restart/worker recycle.

    Skipped when ``TESTING`` or ``WARM_UP_MODELS=false``.
    """
    if app.config.get("TESTING") or not app.config.get("WARM_UP_MODELS", True):
        logger.info("Skipping model warm-up")
        return

    from App.config.feature_flags import FeatureFlags
    from App.observability.readiness import mark_warm, run_startup_checks

    try:
        run_startup_checks(app.config, logger)

        from App.services.service_providers import get_semantic_search_service

        if FeatureFlags.is_enabled("semantic_search"):
            logger.info("Warming up semantic search / embedding model...")
            get_semantic_search_service()
            logger.info("Semantic search model warm-up complete")
        mark_warm()
    except Exception:
        # Never crash boot over warm-up: the service falls back to lazy loading
        # and /health/ready reports not-ready until it succeeds.
        logger.error("Model warm-up failed; falling back to lazy load", exc_info=True)
