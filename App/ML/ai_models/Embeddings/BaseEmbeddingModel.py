"""Interface every embedding backend implements: embed(texts, prefix) -> L2-normalised matrix."""

from abc import ABC, abstractmethod
from typing import List, Union

import numpy as np


class BaseEmbeddingModel(ABC):
    """Interface for all embedding models. Any implementation MUST follow it."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding vector dimension."""

    @abstractmethod
    def embed(self, texts: Union[str, List[str]], prefix: str = "passage") -> np.ndarray:
        """
        Convert text(s) into L2-normalised embeddings.

        Returns an ``np.ndarray`` of shape ``(len(texts), dim)``.
        """
