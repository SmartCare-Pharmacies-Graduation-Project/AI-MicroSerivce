# App/services/ContradictionService/drug_Contradiction_service.py
"""
Drug-drug contradiction (interaction) checking.

Uses the MR-GNN model (App/ML/ai_models/DDI) — a graph neural network trained
directly on drug structure (SMILES), rather than the previous text-similarity
+ keyword-opposite-pairs heuristic. The GNN reasons about the actual chemical
structures involved, which the old approach (cosine similarity between
description embeddings + a hardcoded list of "opposite effect" word pairs
like "increase"/"decrease") could not do.
"""
from typing import Any, Dict, List, Tuple

from App.ML.ai_models.DDI.ddi_factory import get_ddi_predictor
from App.repositories.vector.repository_factory import get_repo
from App.observability.logger import get_logger
from App.services.ContradictionService.IContradictionService import IContradictionService
from App.utils.exceptions import ModelUnavailableError

logger = get_logger(__name__)


class ContradictionService(IContradictionService):

    def __init__(self):
        self.vector_repo = get_repo()
        self.predictor = get_ddi_predictor()

        if self.predictor is None:
            logger.warning(
                "ContradictionService initialized WITHOUT a DDI model "
                "(checkpoint missing/failed to load) — "
                "find_all_contradictions() will raise ModelUnavailableError."
            )
        else:
            logger.info("ContradictionService initialized with MR-GNN DDI model")

    def find_all_contradictions(
        self,
        product_id: str,
        candidate_ids: List[str],
        probability_threshold: float = 0.5,
        exclude_self: bool = True,
    ) -> List[Dict[str, Any]]:

        if self.predictor is None:
            raise ModelUnavailableError(
                "Drug interaction checking is currently unavailable "
                "(DDI model not loaded)."
            )

        query_smiles = self.vector_repo.get_product_smiles(product_id)
        if not query_smiles:
            logger.warning(f"No SMILES found for product {product_id}")
            return []

        # Resolve candidate SMILES up front so we can score everything in a
        # single batched GNN forward pass instead of one model call per
        # candidate — this is the same "don't pay for N separate model calls
        # when one batched call will do" principle used in the semantic
        # search fix.
        pairs: List[Tuple[str, str, str, str]] = []
        skipped: List[str] = []

        for cid in candidate_ids:
            if exclude_self and cid == product_id:
                continue

            candidate_smiles = self.vector_repo.get_product_smiles(cid)
            if not candidate_smiles:
                skipped.append(cid)
                continue

            pairs.append((query_smiles, candidate_smiles, product_id, cid))

        if skipped:
            logger.info(
                f"Skipped {len(skipped)} candidate(s) with no SMILES on record: {skipped}"
            )

        if not pairs:
            return []

        raw_results = self.predictor.predict_batch(pairs)

        contradictions = []
        for result in raw_results:
            if result.get("error"):
                logger.warning(
                    f"DDI prediction skipped for {result.get('drug_2')}: {result['error']}"
                )
                continue

            probability = result["probability"]
            if probability is None or probability < probability_threshold:
                continue

            candidate_id = pairs[result["index"]][3]

            # Negative score keeps the existing "most negative = strongest
            # contradiction" sort convention from the previous similarity
            # -based implementation, so downstream consumers/API contracts
            # don't need to change.
            contradictions.append({
                "id": candidate_id,
                "score": -probability,
                "probability": probability,
                "confidence": result["confidence"],
            })

            logger.info(
                f"Interaction predicted between {product_id} and {candidate_id} "
                f"(probability={probability}, confidence={result['confidence']})"
            )

        contradictions.sort(key=lambda x: x["score"])
        return contradictions
