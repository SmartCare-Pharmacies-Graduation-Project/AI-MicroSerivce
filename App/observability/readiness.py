"""
Liveness vs readiness.

* **Liveness**  (`/api/v1/health/live`)  — "the process is up". Always cheap.
  Orchestrators restart the container if this fails.
* **Readiness** (`/api/v1/health/ready`) — "send me traffic". Fails (503) while
  models are still loading or a critical dependency (the vector DB) is down.
  Orchestrators stop routing to the instance but do NOT restart it.

DDI (drug-interaction) model availability is reported but never blocks
readiness: the service is designed to degrade that one feature to 503 rather
than go down (see App/ML/ai_models/DDI/ddi_factory.py).
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Tuple

from App.config.feature_flags import FeatureFlags
from App.observability.logger import get_logger

logger = get_logger(__name__)

_warm = threading.Event()


def mark_warm() -> None:
    _warm.set()


def is_warm() -> bool:
    return _warm.is_set()


def reset_warm() -> None:
    _warm.clear()


def run_startup_checks(config, log=logger) -> None:
    """Boot-time model integrity check (opt-in via `model_checksum_verification`)."""
    from App.mlops.registry import get_registry

    registry = get_registry(config.get("MODEL_REGISTRY_PATH")) if hasattr(config, "get") else get_registry()
    results = registry.verify_all()
    for r in results:
        level = log.info if r.ok else log.error
        level("Model integrity | %s: %s %s", r.name, r.status, r.detail)

    if FeatureFlags.is_enabled("model_checksum_verification"):
        failed = [r for r in results if not r.ok]
        if failed:
            from App.mlops.registry import ModelIntegrityError

            raise ModelIntegrityError(
                "Model integrity check failed: " + ", ".join(f"{r.name}={r.status}" for r in failed)
            )


def _check_vector_db() -> Dict[str, Any]:
    try:
        from App.repositories.vector.repository_factory import get_repo

        return {"name": "vector_db", "ok": bool(get_repo().ping()), "detail": ""}
    except Exception as exc:  # noqa: BLE001 — report, don't raise
        logger.warning("Readiness: vector DB check failed: %s", exc)
        return {"name": "vector_db", "ok": False, "detail": type(exc).__name__}


def _ddi_status() -> str:
    from App.services import service_providers as sp

    if sp.get_contradiction_service.cache_info().currsize == 0:
        return "not_initialized"
    predictor = getattr(sp.get_contradiction_service(), "predictor", None)
    return "loaded" if predictor is not None else "unavailable"


def readiness_report(config) -> Tuple[bool, Dict[str, Any]]:
    """Return (ready, body)."""
    checks = []

    warm_required = bool(config.get("WARM_UP_MODELS", True)) and not config.get("TESTING")
    warm_ok = is_warm() or not warm_required
    checks.append({"name": "model_warm_up", "ok": warm_ok, "critical": True,
                   "detail": "" if warm_ok else "models still loading"})

    needs_vectors = any(
        FeatureFlags.is_enabled(f) for f in ("semantic_search", "drug_intelligence", "contraindications")
    )
    if needs_vectors:
        check = _check_vector_db()
        check["critical"] = True
        checks.append(check)

    ready = all(c["ok"] for c in checks if c["critical"])
    body = {
        "status": "ready" if ready else "not_ready",
        "checks": checks,
        "ddi_model": _ddi_status(),
    }
    return ready, body
