import pytest
from unittest.mock import MagicMock, patch

from App.services.ContradictionService.drug_Contradiction_service import ContradictionService
from App.utils.exceptions import ModelUnavailableError


SMILES = {
    "warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "unrelated": "CCO",
}


class TestContradictionService:
    @pytest.fixture(autouse=True)
    def setup(self):
        with patch(
            'App.services.ContradictionService.drug_Contradiction_service.get_repo'
        ) as self.mock_get_repo, patch(
            'App.services.ContradictionService.drug_Contradiction_service.get_ddi_predictor'
        ) as self.mock_get_predictor:

            self.mock_repo_instance = self.mock_get_repo.return_value
            self.mock_predictor_instance = MagicMock()
            self.mock_get_predictor.return_value = self.mock_predictor_instance
            yield

    def test_find_all_contradictions_success(self):
        product_id = "warfarin"
        candidate_ids = ["aspirin", "unrelated"]

        self.mock_repo_instance.get_product_smiles.side_effect = lambda pid: SMILES.get(pid)

        # aspirin interacts (high probability), unrelated does not
        self.mock_predictor_instance.predict_batch.return_value = [
            {"index": 0, "drug_1": product_id, "drug_2": "aspirin",
             "interaction": True, "probability": 0.91, "confidence": "high", "label": 1, "error": None},
            {"index": 1, "drug_1": product_id, "drug_2": "unrelated",
             "interaction": False, "probability": 0.12, "confidence": "high", "label": 0, "error": None},
        ]

        service = ContradictionService()
        results = service.find_all_contradictions(product_id, candidate_ids)

        assert len(results) == 1
        assert results[0]["id"] == "aspirin"
        assert results[0]["score"] == -0.91
        assert results[0]["probability"] == 0.91

        self.mock_predictor_instance.predict_batch.assert_called_once()

    def test_find_all_contradictions_no_smiles_for_query(self):
        self.mock_repo_instance.get_product_smiles.return_value = None

        service = ContradictionService()
        results = service.find_all_contradictions("warfarin", ["aspirin"])

        assert results == []
        self.mock_predictor_instance.predict_batch.assert_not_called()

    def test_find_all_contradictions_skips_candidates_without_smiles(self):
        # Query has SMILES, but the only candidate doesn't -> nothing to score.
        self.mock_repo_instance.get_product_smiles.side_effect = lambda pid: (
            SMILES["warfarin"] if pid == "warfarin" else None
        )

        service = ContradictionService()
        results = service.find_all_contradictions("warfarin", ["no_smiles_candidate"])

        assert results == []
        self.mock_predictor_instance.predict_batch.assert_not_called()

    def test_raises_when_model_unavailable(self):
        self.mock_get_predictor.return_value = None

        service = ContradictionService()
        with pytest.raises(ModelUnavailableError):
            service.find_all_contradictions("warfarin", ["aspirin"])
