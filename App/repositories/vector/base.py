"""Abstract vector-store interface implemented by FAISS and Qdrant."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np


class VectorRepository(ABC):
    """Abstract interface for vector database operations."""

    @abstractmethod
    def add(
        self,
        vectors: List[List[float]],
        metadata: List[Dict[str, Any]],
        ids: List[str],
    ) -> bool:
        """Upsert vectors. Adding an existing id replaces it."""

    @abstractmethod
    def get_vector(self, product_id: str) -> Optional[List[float]]:
        """Return the stored vector for a product id, or None."""

    @abstractmethod
    def search(
        self, query_vector: List[float], top_k: int = 10, with_vectors: bool = False
    ) -> List[Dict[str, Any]]:
        """Return the top_k nearest vectors, best first."""

    @abstractmethod
    def delete(self, ids: List[str]) -> bool:
        """Delete vectors by id."""

    @abstractmethod
    def initialize(self) -> None:
        """Create / load the underlying index or collection."""

    @abstractmethod
    def get_product_text(self, product_id: str) -> str:
        """Return descriptive text stored with a product (may be empty)."""

    @abstractmethod
    def get_product_smiles(self, product_id: str) -> Optional[str]:
        """Return the stored SMILES string, or None if absent/not backfilled."""

    def ping(self) -> bool:
        """Cheap liveness probe used by /health/ready. Override where possible."""
        return True

    @staticmethod
    def similarity(v1, v2) -> float:
        a, b = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
        n1, n2 = np.linalg.norm(a), np.linalg.norm(b)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.dot(a, b) / (n1 * n2))
