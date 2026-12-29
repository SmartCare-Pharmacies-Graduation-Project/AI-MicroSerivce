
"""Interface for the drug-interaction service."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

class IContradictionService(ABC):

    @abstractmethod
    def find_all_contradictions(
        self,
        product_id: str,
        candidate_ids: List[str],
        probability_threshold: float = 0.5,
        exclude_self: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Return candidates whose predicted interaction probability with
        product_id meets probability_threshold, sorted by score ascending
        (most negative / most confident interaction first — score is the
        negated interaction probability, consistent with the service's
        previous similarity-based scoring convention).
        """
        ...
