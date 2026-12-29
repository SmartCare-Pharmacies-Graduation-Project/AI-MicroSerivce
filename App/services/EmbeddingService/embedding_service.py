"""Embeds queries (cached) and passages (bulk) using the shared embedding model."""

from typing import List

import numpy as np

from App.ML.ai_models.Embeddings.embedding_factory import get_embedding_model
from App.observability import metrics
from App.observability.logger import get_logger
from App.repositories.cache import embedding_cache, make_cache_key

logger = get_logger(__name__)


class EmbeddingService:
    def __init__(self):
        self.model = get_embedding_model()

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed passages (no caching: used by the bulk sync job)."""
        logger.debug("Embedding %d texts", len(texts))
        return self.model.embed(texts)

    def embed_text(self, text: str, prefix: str = "query") -> np.ndarray:
        """Embed one text -> shape (1, dim). Repeated texts are served from cache."""
        key = make_cache_key("embedding", prefix, text)
        cached = embedding_cache.get(key)
        if cached is not None:
            metrics.cache_event("embedding", True)
            return cached
        metrics.cache_event("embedding", False)
        vector = self.model.embed([text], prefix)
        embedding_cache.set(key, vector)
        return vector
