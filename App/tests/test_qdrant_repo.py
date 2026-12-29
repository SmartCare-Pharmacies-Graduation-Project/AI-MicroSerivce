from types import SimpleNamespace
from unittest.mock import patch

import pytest

from App.repositories.vector.qdrant_repo import QdrantRepository
from App.utils.exceptions import ConfigurationError


@pytest.fixture
def repo(monkeypatch):
    from App.config.base import BaseConfig
    monkeypatch.setattr(BaseConfig, "QDRANT_URL", "https://q.example.com:6333")
    monkeypatch.setattr(BaseConfig, "QDRANT_COLLECTION", "products")
    with patch("App.repositories.vector.qdrant_repo.QdrantClient") as client_cls:
        r = QdrantRepository(4)
        r.client = client_cls.return_value
        r._client_cls = client_cls
        yield r


def test_https_url_port_is_stripped(repo):
    assert repo._client_cls.call_args.kwargs["url"] == "https://q.example.com"


def test_missing_url_is_a_clear_error(monkeypatch):
    from App.config.base import BaseConfig
    monkeypatch.setattr(BaseConfig, "QDRANT_URL", None)
    with pytest.raises(ConfigurationError):
        QdrantRepository(4)


def test_initialize_creates_missing_collection(repo):
    repo.client.get_collection.side_effect = RuntimeError("not found")
    repo.initialize()
    repo.client.create_collection.assert_called_once()


def test_initialize_keeps_matching_collection(repo):
    repo.client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors={repo.VECTOR_NAME: SimpleNamespace(size=4)}))
    )
    repo.initialize()
    repo.client.create_collection.assert_not_called()
    repo.client.delete_collection.assert_not_called()


def test_initialize_recreates_on_dimension_mismatch(repo):
    repo.client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors={repo.VECTOR_NAME: SimpleNamespace(size=999)}))
    )
    repo.initialize()
    repo.client.delete_collection.assert_called_once_with("products")
    repo.client.create_collection.assert_called_once()


def test_add_upserts_named_vectors(repo):
    assert repo.add([[0.1] * 4], [{"k": "v"}], ["id-1"]) is True
    kwargs = repo.client.upsert.call_args.kwargs
    point = kwargs["points"][0]
    assert kwargs["collection_name"] == "products" and point.id == "id-1"
    assert point.vector == {repo.VECTOR_NAME: [0.1] * 4} and point.payload == {"k": "v"}


def test_search_maps_hits(repo):
    hit = SimpleNamespace(id="p1", score=0.9, payload={"a": 1}, vector={repo.VECTOR_NAME: [1, 2, 3, 4]})
    repo.client.query_points.return_value = SimpleNamespace(points=[hit])
    out = repo.search([0.1] * 4, top_k=3, with_vectors=True)
    assert out == [{"id": "p1", "score": 0.9, "metadata": {"a": 1}, "vector": [1, 2, 3, 4]}]
    assert repo.client.query_points.call_args.kwargs["limit"] == 3


def test_search_errors_propagate(repo):
    repo.client.query_points.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        repo.search([0.1] * 4)


def test_get_vector_variants(repo):
    repo.client.retrieve.return_value = []
    assert repo.get_vector("x") is None
    repo.client.retrieve.return_value = [SimpleNamespace(vector={repo.VECTOR_NAME: [1.0]})]
    assert repo.get_vector("x") == [1.0]
    repo.client.retrieve.side_effect = RuntimeError("net")
    assert repo.get_vector("x") is None                     # swallowed by design


def test_smiles_and_text(repo):
    repo.client.retrieve.return_value = [SimpleNamespace(payload={"smiles": "CCO", "name": "N", "description": "D"})]
    assert repo.get_product_smiles("x") == "CCO"
    assert "N" in repo.get_product_text("x")
    repo.client.retrieve.return_value = [SimpleNamespace(payload={})]
    assert repo.get_product_smiles("x") is None
    repo.client.retrieve.return_value = []
    assert repo.get_product_smiles("x") is None and repo.get_product_text("x") == ""


def test_delete_and_ping(repo):
    assert repo.delete(["a", "b"]) is True
    assert repo.ping() is True
    repo.client.get_collection.side_effect = RuntimeError("down")
    assert repo.ping() is False


def test_factory_is_lazy_singleton_and_rejects_unknown(monkeypatch):
    from App.config.base import BaseConfig
    from App.repositories.vector import repository_factory as rf
    rf.get_repo.cache_clear()
    monkeypatch.setattr(BaseConfig, "VECTOR_DB_TYPE", "faiss")
    monkeypatch.setattr(BaseConfig, "FAISS_INDEX_PATH", ":memory:")
    assert rf.get_repo() is rf.get_repo()
    rf.get_repo.cache_clear()
    monkeypatch.setattr(BaseConfig, "VECTOR_DB_TYPE", "pinecone")
    with pytest.raises(ValueError):
        rf.get_repo()
    rf.get_repo.cache_clear()
