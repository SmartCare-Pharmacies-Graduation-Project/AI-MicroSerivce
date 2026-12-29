"""
Drug-drug contradiction (interaction) endpoint.
Depends ONLY on IContradictionService — never on ContradictionService directly.
"""
from typing import List

from flask import Blueprint, jsonify, request
from pydantic import BaseModel, Field, ValidationError as PydanticValidationError

from App.services.ContradictionService.IContradictionService import IContradictionService
from App.services.service_providers import get_contradiction_service
from App.config.feature_flags import FeatureFlags
from App.observability.logger import get_logger
from App.utils.exceptions import SmartCareException, ValidationError, internal_error_response

logger = get_logger(__name__)
bp_contradictions = Blueprint("contradictions", __name__)


class ContradictionRequest(BaseModel):
    product_id: str = Field(..., min_length=1)
    candidate_ids: List[str] = Field(..., min_length=1, max_length=200)
    probability_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Minimum predicted interaction probability to report as a contradiction",
    )
    exclude_self: bool = Field(default=True)

    class Config:
        json_schema_extra = {
            "example": {
                "product_id": "prod_warfarin",
                "candidate_ids": ["prod_aspirin", "prod_ibuprofen", "prod_paracetamol"],
                "probability_threshold": 0.5,
                "exclude_self": True,
            }
        }


class ContradictionResultItem(BaseModel):
    id: str
    score: float
    probability: float
    confidence: str


class ContradictionResponse(BaseModel):
    product_id: str
    candidates_checked: int
    probability_threshold: float
    contradictions: List[ContradictionResultItem]
    total: int


@bp_contradictions.route("/contradictions/check", methods=["POST"])
def check_contradictions():
    """
    Find all products predicted (by the MR-GNN drug-drug interaction model)
    to interact with a reference product.

    Results are sorted from strongest contradiction (most negative score,
    i.e. highest interaction probability) first. Candidates with no SMILES
    on record are silently skipped (logged, not reported as an error) since
    they simply can't be scored yet.

    Request body (JSON):
        product_id             str         required
        candidate_ids          List[str]   required (1-200 items)
        probability_threshold  float       default 0.5  (0.0 - 1.0)
        exclude_self            bool        default true

    Responses:
        200  ContradictionResponse
        400  Validation error
        503  Feature disabled, or DDI model not loaded
        500  Unexpected server error
    """
    logger.info("Contradiction check requested")

    if not FeatureFlags.is_enabled("contraindications"):
        logger.warning("Contradictions feature is disabled")
        return jsonify({
            "error": "Feature disabled",
            "message": "Contradiction checking is currently disabled",
        }), 503

    try:
        data = request.get_json(silent=True)
        if not data:
            raise ValidationError("Request body is required")

        req = ContradictionRequest(**data)
        logger.info(
            "Contradictions | product=%s candidates=%d threshold=%s",
            req.product_id, len(req.candidate_ids), req.probability_threshold,
        )

        service: IContradictionService = get_contradiction_service()

        raw = service.find_all_contradictions(
            product_id=req.product_id,
            candidate_ids=req.candidate_ids,
            probability_threshold=req.probability_threshold,
            exclude_self=req.exclude_self,
        )

        items = [ContradictionResultItem(**r) for r in raw]
        resp = ContradictionResponse(
            product_id=req.product_id,
            candidates_checked=len(req.candidate_ids),
            probability_threshold=req.probability_threshold,
            contradictions=items,
            total=len(items),
        )
        return jsonify(resp.model_dump()), 200

    except PydanticValidationError as e:
        logger.warning("Pydantic validation: %s", e)
        raise ValidationError(f"Invalid request: {e.errors()}")
    except ValidationError as e:
        logger.warning("Validation error: %s", e.message)
        return jsonify({"error": "Validation Error", "message": e.message}), e.status_code
    except SmartCareException as e:
        # Covers ModelUnavailableError (503) and any other domain exception
        # that isn't a plain validation error.
        logger.warning("%s: %s", type(e).__name__, e.message)
        return jsonify({"error": type(e).__name__, "message": e.message}), e.status_code
    except Exception as e:
        body, status = internal_error_response(logger, "contradiction check", e)
        return jsonify(body), status
