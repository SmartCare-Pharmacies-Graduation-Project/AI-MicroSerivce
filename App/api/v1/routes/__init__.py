"""Route registration."""
from flask import Blueprint


def register_v1_blueprints(app):
    """Register the versioned API (/api/v1/...) and the root ops endpoints (/metrics)."""
    # Imported here (not at module top) to avoid circular imports and so that
    # importing this package stays cheap.
    from App.api.v1.routes import (
        chat, contradictions, drug_extraction, health, ops,
        semantic_search, similarity, sync, voice_search,
    )

    v1_bp = Blueprint("api_v1", __name__, url_prefix="/api/v1")
    v1_bp.register_blueprint(health.bp)
    v1_bp.register_blueprint(semantic_search.bp)
    v1_bp.register_blueprint(contradictions.bp_contradictions)
    v1_bp.register_blueprint(similarity.bp_similarity)
    v1_bp.register_blueprint(sync.bp)
    v1_bp.register_blueprint(voice_search.bp)
    v1_bp.register_blueprint(chat.bp)
    v1_bp.register_blueprint(drug_extraction.bp)

    app.register_blueprint(v1_bp)
    app.register_blueprint(ops.bp)
