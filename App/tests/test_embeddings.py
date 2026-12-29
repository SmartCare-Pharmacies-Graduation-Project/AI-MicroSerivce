"""Embedding model + service against a tiny real BERT (random weights, local, offline)."""
import numpy as np
import pytest

from App.ML.ai_models.Embeddings import embedding_model as em
from App.tests.helpers import build_tiny_encoder

TEXTS = ["headache medicine", "paracetamol dose for child", "how to bake a cake", "aspirin"]


@pytest.fixture
def make_service(tmp_path, monkeypatch):
    tokenizer, model = build_tiny_encoder(tmp_path)
    monkeypatch.setattr(em.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(em.AutoModel, "from_pretrained", lambda *a, **k: model)
    return lambda **kw: em.HuggingFaceEmbeddingService(device="cpu", **kw)


def test_shape_dtype_and_unit_norm(make_service):
    svc = make_service(quantize=False)
    out = svc.embed(TEXTS)
    assert out.shape == (4, svc.dim == 32 and 32) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_order_is_preserved_despite_length_sorting(make_service):
    svc = make_service(quantize=False)
    together = svc.embed(TEXTS)
    alone = np.vstack([svc.embed([t]) for t in TEXTS])
    assert np.allclose(together, alone, atol=1e-5)


def test_micro_batching_gives_identical_results(make_service):
    big = make_service(quantize=False, batch_size=64).embed(TEXTS * 3)
    small = make_service(quantize=False, batch_size=2).embed(TEXTS * 3)
    assert np.allclose(big, small, atol=1e-5)


def test_prefix_changes_the_vector(make_service):
    svc = make_service(quantize=False)
    assert not np.allclose(svc.embed(["aspirin"], "query"), svc.embed(["aspirin"], "passage"))


def test_accepts_str_and_empty(make_service):
    svc = make_service(quantize=False)
    assert svc.embed("aspirin").shape == (1, 32)
    assert svc.embed([]).shape == (0, 32)


def test_int8_quantization_runs_and_stays_close(make_service):
    fp32 = make_service(quantize=False)
    fresh = make_service(quantize=True)
    assert fresh.quantized is True and fp32.quantized is False
    assert any("quantized" in type(m).__module__ for m in fresh.model.modules())
    a, b = fp32.embed(TEXTS), fresh.embed(TEXTS)
    assert b.shape == a.shape and np.allclose(np.linalg.norm(b, axis=1), 1.0, atol=1e-5)
    assert (a * b).sum(axis=1).min() > 0.9


def test_quantization_follows_the_feature_flag(make_service, monkeypatch):
    assert make_service().quantized is False
    monkeypatch.setenv("FEATURE_EMBEDDING_QUANTIZATION", "true")
    assert make_service().quantized is True


def test_inference_is_recorded_in_metrics(make_service):
    from prometheus_client import generate_latest
    make_service(quantize=False).embed(["aspirin"])
    assert b'smartcare_ml_inference_seconds_count{model="embedding"}' in generate_latest()


def test_embedding_service_caches_queries(make_service, monkeypatch):
    from App.ML.ai_models.Embeddings import embedding_factory
    from App.services.EmbeddingService.embedding_service import EmbeddingService
    model = make_service(quantize=False)
    calls = []
    original = model.embed
    model.embed = lambda *a, **k: calls.append(1) or original(*a, **k)
    monkeypatch.setattr(embedding_factory, "get_embedding_model", lambda: model)
    monkeypatch.setattr("App.services.EmbeddingService.embedding_service.get_embedding_model", lambda: model)

    svc = EmbeddingService()
    first, second = svc.embed_text("headache", "query"), svc.embed_text("headache", "query")
    assert len(calls) == 1 and np.array_equal(first, second)
    svc.embed_text("headache", "passage")                       # different prefix -> different key
    assert len(calls) == 2
    svc.embed_texts(["a", "b"])                                  # bulk path is not cached
    svc.embed_texts(["a", "b"])
    assert len(calls) == 4


def test_factory_returns_one_shared_instance(make_service, monkeypatch):
    from App.ML.ai_models.Embeddings import embedding_factory
    embedding_factory.get_embedding_model.cache_clear()
    monkeypatch.setattr(em, "HuggingFaceEmbeddingService", lambda: object())
    assert embedding_factory.get_embedding_model() is embedding_factory.get_embedding_model()
    embedding_factory.get_embedding_model.cache_clear()
