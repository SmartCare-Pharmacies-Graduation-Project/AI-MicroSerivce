"""
SmartCareAI servicer: thin protobuf <-> service-layer translation.

Business logic is NOT here — each RPC validates its input with the same Pydantic
models the REST routes use, calls the same service (via service_providers), and
maps the result to protobuf. Errors are raised as domain exceptions and turned
into gRPC status codes in one place (``_rpc``), so a handler can never leak a
stack trace.
"""
from __future__ import annotations

import functools
import json
from typing import Any, Callable, Dict, List, Optional

import grpc
from google.protobuf import json_format
from pydantic import ValidationError as PydanticValidationError

from App.api.v1.routes.chat import ChatRequest as ChatModel
from App.api.v1.routes.contradictions import ContradictionRequest as ContradictionModel
from App.api.v1.routes.semantic_search import SemanticSearchRequest as SearchModel
from App.api.v1.routes.similarity import SimilarityRequest as SimilarityModel
from App.config.feature_flags import FeatureFlags
from App.grpc_api import load_stubs
from App.grpc_api.uploads import BytesUpload
from App.observability.logger import get_logger
from App.services import service_providers as providers
from App.utils.exceptions import SmartCareException, ValidationError, internal_error_response

logger = get_logger(__name__)
pb2, pb2_grpc = load_stubs()

_NON_MEDICAL_DEFAULT = "Search is only allowed for medical purposes"


def _status_for(exc: SmartCareException) -> grpc.StatusCode:
    if exc.status_code == 503:
        return grpc.StatusCode.UNAVAILABLE
    if 400 <= exc.status_code < 500:
        return grpc.StatusCode.INVALID_ARGUMENT
    return grpc.StatusCode.INTERNAL


def _rpc(name: str, feature: Optional[str] = None) -> Callable:
    """Wrap a handler with feature-flag gating and uniform error mapping."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(self, request, context):
            if feature and not FeatureFlags.is_enabled(feature):
                context.abort(grpc.StatusCode.UNAVAILABLE, f"Feature '{feature}' is currently disabled")

            try:
                return fn(self, request, context)
            except PydanticValidationError as exc:
                code, message = grpc.StatusCode.INVALID_ARGUMENT, _pydantic_message(exc)
            except SmartCareException as exc:
                code, message = _status_for(exc), exc.message
            except Exception as exc:  # noqa: BLE001
                body, _ = internal_error_response(logger, f"gRPC {name}", exc)
                code, message = grpc.StatusCode.INTERNAL, f"{body['message']} (error_id={body['error_id']})"
            # abort() raises, so it must stay outside the try block above.
            context.abort(code, message)

        return wrapper

    return decorator


def _pydantic_message(exc: PydanticValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors()
    )


def _json_safe(value: Any) -> Dict[str, Any]:
    """Make store metadata acceptable to protobuf Struct (JSON types only)."""
    return json.loads(json.dumps(value or {}, default=str))


def _hit(raw: Dict[str, Any], with_vectors: bool):
    hit = pb2.SearchHit(id=str(raw["id"]), score=float(raw["score"]))
    meta = raw.get("metadata")
    if meta:
        json_format.ParseDict(_json_safe(meta), hit.metadata)
    if with_vectors and raw.get("vector") is not None:
        hit.vector.extend(float(x) for x in raw["vector"])
    return hit


def _search_response(query: str, top_k: int, raw: Any, with_vectors: bool):
    if isinstance(raw, dict) and not raw.get("success", True):
        raise ValidationError(raw.get("error") or _NON_MEDICAL_DEFAULT)
    hits: List = [_hit(r, with_vectors) for r in raw]
    return pb2.SearchResponse(query=query, top_k=top_k, results=hits, total=len(hits))


class SmartCareServicer(pb2_grpc.SmartCareAIServicer):

    @_rpc("SemanticSearch", feature="semantic_search")
    def SemanticSearch(self, request, context):
        req = SearchModel(query=request.query, top_k=request.top_k or 10, with_vectors=request.with_vectors)
        raw = providers.get_semantic_search_service().search(
            query=req.query, top_k=req.top_k, with_vectors=req.with_vectors
        )
        return _search_response(req.query, req.top_k, raw, req.with_vectors)

    @_rpc("VoiceSearch", feature="voice_search")
    def VoiceSearch(self, request, context):
        if not request.audio:
            raise ValidationError("audio is required")
        top_k = request.top_k or 10
        if not 1 <= top_k <= 100:
            raise ValidationError("top_k must be between 1 and 100")
        raw = providers.get_voice_search_service().search(
            audio_file=BytesUpload(request.audio, request.filename),
            top_k=top_k, with_vectors=request.with_vectors,
        )
        return _search_response("", top_k, raw, request.with_vectors)

    @_rpc("FindSimilar")
    def FindSimilar(self, request, context):
        req = SimilarityModel(
            product_id=request.product_id,
            top_k=request.top_k or 10,
            score_threshold=request.score_threshold if request.HasField("score_threshold") else None,
            exclude_self=request.exclude_self if request.HasField("exclude_self") else True,
        )
        raw = providers.get_similarity_service().find_similar_by_id(
            product_id=req.product_id, top_k=req.top_k,
            score_threshold=req.score_threshold, exclude_self=req.exclude_self,
        )
        results = [pb2.SimilarProduct(id=str(r["id"]), score=float(r["score"])) for r in raw]
        return pb2.FindSimilarResponse(
            product_id=req.product_id, top_k=req.top_k, results=results, total=len(results)
        )

    @_rpc("CheckContradictions", feature="contraindications")
    def CheckContradictions(self, request, context):
        req = ContradictionModel(
            product_id=request.product_id,
            candidate_ids=list(request.candidate_ids),
            probability_threshold=(
                request.probability_threshold if request.HasField("probability_threshold") else 0.5
            ),
            exclude_self=request.exclude_self if request.HasField("exclude_self") else True,
        )
        raw = providers.get_contradiction_service().find_all_contradictions(
            product_id=req.product_id, candidate_ids=req.candidate_ids,
            probability_threshold=req.probability_threshold, exclude_self=req.exclude_self,
        )
        items = [
            pb2.Contradiction(
                id=str(r["id"]), score=float(r["score"]),
                probability=float(r["probability"]), confidence=str(r["confidence"]),
            )
            for r in raw
        ]
        return pb2.CheckContradictionsResponse(
            product_id=req.product_id, candidates_checked=len(req.candidate_ids),
            probability_threshold=req.probability_threshold, contradictions=items, total=len(items),
        )

    @_rpc("Chat", feature="chat")
    def Chat(self, request, context):
        question = request.question if request.HasField("question") else None
        ingredients = list(request.ingredients)
        audio = BytesUpload(request.audio, request.audio_filename) if request.audio else None

        if audio is None:  # same rule as REST: need a question or ingredients
            validated = ChatModel(question=question, ingredients=ingredients or None)
            question, ingredients = validated.question, validated.ingredients or []

        answer = providers.get_chat_service().ask(
            question=question, ingredients=ingredients, audio_file=audio
        )
        return pb2.ChatResponse(question=question or "", ingredients=ingredients, answer=answer)

    @_rpc("ExtractDrug", feature="drug_extraction")
    def ExtractDrug(self, request, context):
        if not request.image:
            raise ValidationError("image is required")
        result = providers.get_drug_name_extraction_service().extract(BytesUpload(request.image, "image"))
        detections = [
            pb2.Detection(bbox=[int(v) for v in d["bbox"]], confidence=float(d["confidence"]))
            for d in result.get("detections", [])
        ]
        return pb2.ExtractDrugResponse(
            detections=detections, active_ingredients=list(result.get("active_ingredients", []))
        )

    @_rpc("GetFeatureFlags")
    def GetFeatureFlags(self, request, context):
        flags = [
            pb2.FeatureFlag(
                name=name, enabled=info["enabled"], source=info["source"],
                restart_required=info["restart_required"], description=info["description"],
            )
            for name, info in FeatureFlags.describe().items()
        ]
        return pb2.GetFeatureFlagsResponse(flags=flags)
