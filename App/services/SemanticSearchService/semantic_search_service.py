"""Medical semantic search: clean -> cache -> embed once -> intent gate -> vector search."""

from typing import List, Dict, Any

import numpy as np

from App.services.EmbeddingService.embedding_service import EmbeddingService
from App.repositories.vector.repository_factory import get_repo
from App.repositories.cache import semantic_search_cache, make_cache_key
from App.ML.preprocessing.text_cleaner import Cleaner
from App.ML.preprocessing.language_detector import LanguageDetector
from App.ML.ai_models.LogisticRegression.intent_factory import get_intent_model
from App.config.feature_flags import FeatureFlags
from App.observability import metrics
from App.observability.logger import get_logger
from App.services.SemanticSearchService.ISemanticSearchService import ISemanticSearchService

logger = get_logger(__name__)


class SemanticSearchService(ISemanticSearchService):

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_repo = get_repo()
        self.cleaner = Cleaner()
        self.lang_detector = LanguageDetector()

        # ML Intent Model
        self.intent_model = get_intent_model()

        logger.info("SemanticSearchService initialized with ML intent model")

    # ---------------------------------------------------------
    #  ML-based intent classification (REPLACED OLD RULE SYSTEM)
    # ---------------------------------------------------------
    def is_medical_query(self, query_embedding: np.ndarray) -> bool:
        """
        Uses the trained ML intent model on an *already computed* embedding.

        Takes the embedding as input (instead of raw text) so callers don't
        pay for a second forward pass through the embedding model when they
        already have the vector from the main search pipeline.
        """
        try:
            if query_embedding is None or len(query_embedding) == 0:
                return False

            pred = self.intent_model.predict(np.array(query_embedding))
            logger.info(f"Intent prediction result: {pred}")
            return pred == 1

        except Exception as e:
            logger.error(f"Intent classification failed: {str(e)}")
            return False

    # ---------------------------------------------------------
    #  Similarity helper
    # ---------------------------------------------------------
    def _similarity(self, v1, v2):
        return self.vector_repo.similarity(v1, v2)

    # ---------------------------------------------------------
    # MAIN SEARCH PIPELINE
    # ---------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 10,
        with_vectors: bool = False
    ) -> List[Dict[str, Any]]:

        if not query:
            logger.warning("Empty search query received")
            return []

        # Clean input
        cleaned_query = self.cleaner.clean_text(query)

        # Detect language
        lang = self.lang_detector.detect_language(cleaned_query)
        logger.info(f"Detected language: {lang}")

        # Serve repeated queries from cache without touching the model at all.
        use_cache = FeatureFlags.is_enabled("response_cache")
        cache_key = make_cache_key("semantic_search", cleaned_query, top_k, with_vectors)
        if use_cache:
            cached = semantic_search_cache.get(cache_key)
            metrics.cache_event("semantic_search", cached is not None)
            if cached is not None:
                logger.info("SemanticSearch cache hit")
                return cached

        # Embed ONCE and reuse the same vector for both intent filtering and
        # the actual vector search (previously this ran the embedding model
        # twice per request, roughly doubling inference latency).
        query_embedding = self.embedding_service.embed_text(cleaned_query, 'query')

        if query_embedding is None or len(query_embedding) == 0:
            logger.error("Failed to generate embedding")
            return []

        query_vector = (
            query_embedding[0]
            if isinstance(query_embedding, list)
            else query_embedding[0].tolist()
        )

        # Intent filtering (reuses the vector computed above)
        is_medical = self.is_medical_query(query_vector)
        metrics.INTENT_DECISIONS.labels(decision="accepted" if is_medical else "rejected").inc()
        if not is_medical:
            logger.warning("Rejected non-medical query by intent model")
            return {
                "success": False,
                "error": "Search is only allowed for medical purposes"
            }

        # Vector DB search
        results = self.vector_repo.search(
            query_vector=query_vector,
            top_k=top_k,
            with_vectors=with_vectors
        )

        if results:
            metrics.SEARCH_TOP_SCORE.observe(float(results[0]["score"]))
        if use_cache:
            semantic_search_cache.set(cache_key, results)
        return results
