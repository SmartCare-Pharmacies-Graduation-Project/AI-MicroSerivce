"""
Vector repository selection.

`get_repo()` returns ONE shared instance per process. Previously every service
(search, similarity, contradiction, voice, sync) built its own repository, so
with FAISS each held a separate copy of the index and with Qdrant each opened
its own client. Backends are imported lazily so e.g. a Qdrant-only deployment
never imports `faiss` (and vice-versa).
"""
from functools import lru_cache

from App.config.base import BaseConfig
from App.observability.logger import get_logger
from App.repositories.vector.base import VectorRepository

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_repo() -> VectorRepository:
    """Central place to choose the vector repository."""
    vector_type = BaseConfig.VECTOR_DB_TYPE.lower()
    dim = BaseConfig.EMBEDDING_DIM

    if vector_type == "faiss":
        from App.repositories.vector.faiss_repo import FAISSRepository

        repo: VectorRepository = FAISSRepository(dim)
    elif vector_type == "qdrant":
        from App.repositories.vector.qdrant_repo import QdrantRepository

        repo = QdrantRepository(dim)
    else:
        raise ValueError(f"Unsupported vector DB type: {vector_type}")

    repo.initialize()
    logger.info("Using %s for vector search (dim=%d)", vector_type, dim)
    return repo
