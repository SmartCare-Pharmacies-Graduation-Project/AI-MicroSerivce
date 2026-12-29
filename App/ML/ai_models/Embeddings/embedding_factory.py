"""get_embedding_model(): the one cached embedding model per process."""

from functools import lru_cache

from App.ML.ai_models.Embeddings.BaseEmbeddingModel import BaseEmbeddingModel


@lru_cache(maxsize=1)
def get_embedding_model() -> BaseEmbeddingModel:
    """
    Central place to choose the embedding provider.

    Cached: this used to build a NEW model on every call, and three services
    (search, voice search, sync) each called it — so the same weights sat in
    memory several times over and every service paid its own load time.
    """
    from App.ML.ai_models.Embeddings.embedding_model import HuggingFaceEmbeddingService

    return HuggingFaceEmbeddingService()
