"""Real FAISS (no mocks) in a temp dir."""
import numpy as np
import pytest

from App.repositories.vector.faiss_repo import FAISSRepository

DIM = 8
A, B, C = ("11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222",
           "33333333-3333-3333-3333-333333333333")


def vec(*head):
    v = np.zeros(DIM, dtype="float32")
    v[: len(head)] = head
    return v.tolist()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from App.config.base import BaseConfig
    monkeypatch.setattr(BaseConfig, "FAISS_INDEX_PATH", str(tmp_path / "idx"))
    r = FAISSRepository(DIM)
    r.initialize()
    return r


def test_search_ranks_by_cosine(repo):
    repo.add([vec(1, 0), vec(0, 1), vec(1, 1)], [{"n": "a"}, {"n": "b"}, {"n": "c"}], [A, B, C])
    hits = repo.search(vec(1, 0.1), top_k=3)
    assert [h["id"] for h in hits] == [A, C, B]
    assert hits[0]["score"] > hits[1]["score"] > hits[2]["score"]
    assert hits[0]["metadata"]["n"] == "a"


def test_top_k_larger_than_index_is_fine(repo):
    repo.add([vec(1)], [{}], [A])
    assert len(repo.search(vec(1), top_k=50)) == 1


def test_upsert_replaces_instead_of_duplicating(repo):
    """Regression: add_with_ids() appends, so re-syncing a product used to return it twice."""
    repo.add([vec(1, 0)], [{"v": 1}], [A])
    repo.add([vec(0, 1)], [{"v": 2}], [A])
    hits = repo.search(vec(0, 1), top_k=10)
    assert [h["id"] for h in hits] == [A]
    assert hits[0]["metadata"]["v"] == 2
    assert repo.index.ntotal == 1


def test_with_vectors_and_get_vector(repo):
    repo.add([vec(1, 2)], [{}], [A])
    assert repo.search(vec(1, 2), top_k=1, with_vectors=True)[0]["vector"] == vec(1, 2)
    assert repo.get_vector(A) == vec(1, 2)
    assert repo.get_vector(B) is None


def test_delete(repo):
    repo.add([vec(1), vec(0, 1)], [{}, {}], [A, B])
    repo.delete([A])
    assert [h["id"] for h in repo.search(vec(1), top_k=5)] == [B]
    assert repo.get_vector(A) is None


def test_smiles_lookup(repo):
    repo.add([vec(1), vec(0, 1)], [{"smiles": "CCO"}, {"smiles": None}], [A, B])
    assert repo.get_product_smiles(A) == "CCO"
    assert repo.get_product_smiles(B) is None
    assert repo.get_product_smiles(C) is None


def test_persists_across_instances(tmp_path, monkeypatch):
    from App.config.base import BaseConfig
    monkeypatch.setattr(BaseConfig, "FAISS_INDEX_PATH", str(tmp_path / "idx"))
    first = FAISSRepository(DIM)
    first.initialize()
    first.add([vec(1, 0)], [{"n": "kept"}], [A])

    second = FAISSRepository(DIM)
    second.initialize()
    hit = second.search(vec(1, 0), top_k=1)[0]
    assert hit["id"] == A and hit["metadata"]["n"] == "kept"
    assert not list((tmp_path / "idx").glob("*.tmp"))          # atomic writes leave no temp files


def test_non_hex_ids_are_supported_and_stable(repo):
    """Used to raise ValueError for ids such as 'prod_abc'."""
    repo.add([vec(1)], [{}], ["prod_abc"])
    assert repo.search(vec(1), top_k=1)[0]["id"] == "prod_abc"
    assert repo._to_faiss_id("prod_abc") == repo._to_faiss_id("prod_abc")
    assert repo._to_faiss_id("123") == int("123", 16)          # hex ids keep their old mapping


def test_validation_errors(repo):
    with pytest.raises(ValueError):
        repo.add([vec(1)], [{}], [A, B])
    with pytest.raises(ValueError):
        repo.add([[1.0, 2.0]], [{}], [A])                      # wrong dimension
    assert repo.add([], [], []) is False


def test_in_memory_mode_touches_no_disk(tmp_path, monkeypatch):
    from App.config.base import BaseConfig
    monkeypatch.setattr(BaseConfig, "FAISS_INDEX_PATH", ":memory:")
    monkeypatch.chdir(tmp_path)
    r = FAISSRepository(DIM)
    r.initialize()
    r.add([vec(1)], [{}], [A])
    assert r.ping() and not list(tmp_path.iterdir())


def test_similarity_helper():
    from App.repositories.vector.base import VectorRepository
    assert VectorRepository.similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert VectorRepository.similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert VectorRepository.similarity([0, 0], [1, 1]) == 0.0
