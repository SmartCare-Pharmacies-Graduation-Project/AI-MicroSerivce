"""MR-GNN with a real (random-weight) checkpoint: exercises RDKit parsing, batching and loading."""
import pytest
import torch

from App.ML.ai_models.DDI import ddi_factory
from App.ML.ai_models.DDI.inference import DDIPredictor, _confidence
from App.ML.ai_models.DDI.model import MRGNN, smiles_to_graph

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
ETHANOL = "CCO"
CFG = dict(conv_dim=16, graph_dim=8, hidden_dim=16, num_layers=2)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    model = MRGNN(**CFG)
    path = tmp_path_factory.mktemp("ddi") / "ddi.pt"
    torch.save({"model": model.state_dict(), "cfg": CFG, "epoch": 3, "valid_auc": 0.9}, path)
    return path


@pytest.fixture(scope="module")
def predictor(checkpoint):
    return DDIPredictor(checkpoint, device="cpu", threshold=0.5)


def test_smiles_parsing():
    assert smiles_to_graph(ASPIRIN) is not None
    assert smiles_to_graph("this is not smiles") is None


def test_single_prediction_shape(predictor):
    r = predictor.predict(ASPIRIN, WARFARIN, "aspirin", "warfarin")
    assert 0.0 <= r["probability"] <= 1.0 and r["error"] is None
    assert r["interaction"] == (r["probability"] >= 0.5) and r["confidence"] in {"low", "medium", "high"}


def test_prediction_is_deterministic(predictor):
    assert predictor.predict(ASPIRIN, WARFARIN)["probability"] == predictor.predict(ASPIRIN, WARFARIN)["probability"]


def test_batch_matches_single_and_keeps_order(predictor):
    pairs = [(ASPIRIN, WARFARIN, "a", "w"), (ETHANOL, ASPIRIN, "e", "a"), (WARFARIN, ETHANOL, "w", "e")]
    batch = predictor.predict_batch(pairs)
    assert [r["index"] for r in batch] == [0, 1, 2]
    for (s1, s2, n1, n2), r in zip(pairs, batch):
        assert r["probability"] == pytest.approx(predictor.predict(s1, s2)["probability"], abs=1e-3)
        assert (r["drug_1"], r["drug_2"]) == (n1, n2)


def test_invalid_smiles_is_reported_not_raised(predictor):
    single = predictor.predict("garbage", ASPIRIN, "bad", "good")
    assert single["probability"] is None and "bad" in single["error"] and "good" not in single["error"]
    batch = predictor.predict_batch([(ASPIRIN, "garbage", "a", "g"), (ASPIRIN, WARFARIN, "a", "w")])
    assert batch[0]["error"] and batch[1]["error"] is None and batch[1]["index"] == 1


def test_all_invalid_batch(predictor):
    assert all(r["error"] for r in predictor.predict_batch([("x", "y", "a", "b")]))


def test_threshold_controls_label(checkpoint):
    always = DDIPredictor(checkpoint, device="cpu", threshold=0.0).predict(ASPIRIN, WARFARIN)
    never = DDIPredictor(checkpoint, device="cpu", threshold=1.01).predict(ASPIRIN, WARFARIN)
    assert always["interaction"] is True and never["interaction"] is False


def test_legacy_and_bare_checkpoint_formats(tmp_path):
    model = MRGNN()   # defaults, matching what a checkpoint without cfg implies
    legacy, bare = tmp_path / "legacy.pt", tmp_path / "bare.pt"
    torch.save({"model_state_dict": model.state_dict(), "best_val_auc": 0.8}, legacy)
    torch.save(model.state_dict(), bare)
    for path in (legacy, bare):
        assert DDIPredictor(path, device="cpu").predict(ASPIRIN, WARFARIN)["error"] is None


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DDIPredictor(tmp_path / "nope.pt", device="cpu")


@pytest.mark.parametrize("p,label", [(0.95, "high"), (0.05, "high"), (0.75, "medium"), (0.25, "medium"), (0.5, "low")])
def test_confidence_bands(p, label):
    assert _confidence(p) == label


class TestFactory:
    def test_missing_checkpoint_degrades_to_none(self, tmp_path, monkeypatch):
        from App.config.base import BaseConfig
        monkeypatch.setattr(BaseConfig, "DDI_CHECKPOINT_PATH", str(tmp_path / "absent.pt"))
        assert ddi_factory.get_ddi_predictor() is None

    def test_corrupt_checkpoint_degrades_to_none(self, tmp_path, monkeypatch):
        from App.config.base import BaseConfig
        bad = tmp_path / "bad.pt"
        bad.write_bytes(b"not a checkpoint")
        monkeypatch.setattr(BaseConfig, "DDI_CHECKPOINT_PATH", str(bad))
        assert ddi_factory.get_ddi_predictor() is None

    def test_loads_good_checkpoint(self, checkpoint, monkeypatch):
        from App.config.base import BaseConfig
        monkeypatch.setattr(BaseConfig, "DDI_CHECKPOINT_PATH", str(checkpoint))
        assert isinstance(ddi_factory.get_ddi_predictor(), DDIPredictor)
