"""
Dependency-injection container — the ONLY place that imports concrete services.

Routes and gRPC handlers call ``get_*_service()`` and receive the interface
type. Swap implementations here (or patch these functions in tests) without
touching any endpoint.

Concrete classes are imported *inside* each provider, on first use. Importing
this module therefore stays cheap and side-effect free: it does not pull in
PyTorch, Ultralytics, faster-whisper, etc., and it does not need API keys. A
deployment with a feature disabled never pays for that feature's imports.
"""
from functools import lru_cache

# Interfaces are light (pure ABCs) and re-exported for the routes.
from App.services.Chat.IChatService import IChatService
from App.services.ContradictionService.IContradictionService import IContradictionService
from App.services.DrugNameExtraction.IDrugNameExtractionService import IDrugNameExtractionService
from App.services.SemanticSearchService.ISemanticSearchService import ISemanticSearchService
from App.services.SimilarityService.ISimilarityService import ISimilarityService
from App.services.VoiceSearch.IVoiceSearchService import IVoiceSearchService

__all__ = [
    "IChatService", "IContradictionService", "IDrugNameExtractionService",
    "ISemanticSearchService", "ISimilarityService", "IVoiceSearchService",
    "get_similarity_service", "get_semantic_search_service", "get_contradiction_service",
    "get_voice_search_service", "get_chat_service", "get_drug_name_extraction_service",
]


@lru_cache(maxsize=1)
def get_similarity_service() -> ISimilarityService:
    from App.services.SimilarityService.drug_similars_service import SimilarityService
    return SimilarityService()


@lru_cache(maxsize=1)
def get_semantic_search_service() -> ISemanticSearchService:
    from App.services.SemanticSearchService.semantic_search_service import SemanticSearchService
    return SemanticSearchService()


@lru_cache(maxsize=1)
def get_contradiction_service() -> IContradictionService:
    from App.services.ContradictionService.drug_Contradiction_service import ContradictionService
    return ContradictionService()


@lru_cache(maxsize=1)
def get_voice_search_service() -> IVoiceSearchService:
    from App.services.VoiceSearch.Voice_search_service import VoiceSearchService
    return VoiceSearchService(get_semantic_search_service())


@lru_cache(maxsize=1)
def get_chat_service() -> IChatService:
    from App.services.Chat.ChatService import ChatService
    return ChatService()


@lru_cache(maxsize=1)
def get_drug_name_extraction_service() -> IDrugNameExtractionService:
    from App.services.DrugNameExtraction.DrugNameExtractionService import DrugNameExtractionService
    return DrugNameExtractionService()


def clear_service_cache() -> None:
    """Drop every cached service (used by tests and hot-reload tooling)."""
    for fn in (
        get_similarity_service, get_semantic_search_service, get_contradiction_service,
        get_voice_search_service, get_chat_service, get_drug_name_extraction_service,
    ):
        fn.cache_clear()
