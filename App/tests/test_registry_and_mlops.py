from pathlib import Path

import numpy as np
import pytest
import yaml

from App.mlops.benchmark import cosine_agreement, latency_stats, topk_overlap
from App.mlops.evaluation import evaluate_classifier, load_golden_set
from App.mlops.registry import ModelIntegrityError, ModelRegistry, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def _registry(tmp_path, entries):
    manifest = tmp_path / "registry.yaml"
    manifest.write_text(yaml.safe_dump({"models": entries}))
    return ModelRegistry.from_file(manifest, root=tmp_path)


class TestRegistry:
    def test_ok_mismatch_missing_unpinned_remote(self, tmp_path):
        (tmp_path / "good.bin").write_bytes(b"hello")
        (tmp_path / "other.bin").write_bytes(b"hello")
        reg = _registry(tmp_path, {
            "good": {"kind": "x", "path": "good.bin", "sha256": sha256_file(tmp_path / "good.bin")},
            "tampered": {"kind": "x", "path": "other.bin", "sha256": "0" * 64},
            "gone": {"kind": "x", "path": "gone.bin", "sha256": "a" * 64},
            "gone_optional": {"kind": "x", "path": "gone2.bin", "required": False},
            "unpinned": {"kind": "x", "path": "good.bin"},
            "hub": {"kind": "hf", "source": "org/model", "revision": "abc123"},
        })
        status = {r.name: r for r in reg.verify_all()}
        assert status["good"].status == "ok" and status["good"].ok
        assert status["tampered"].status == "mismatch" and not status["tampered"].ok
        assert status["gone"].status == "missing" and not status["gone"].ok
        assert status["gone_optional"].status == "missing" and status["gone_optional"].ok
        assert status["unpinned"].status == "unpinned" and status["unpinned"].ok
        assert status["hub"].status == "remote" and "not pinned" not in status["hub"].detail

    def test_unpinned_hub_revision_is_called_out(self, tmp_path):
        reg = _registry(tmp_path, {"hub": {"kind": "hf", "source": "org/m", "revision": "main"}})
        assert "not pinned" in reg.verify("hub").detail

    def test_verify_or_raise(self, tmp_path):
        (tmp_path / "f.bin").write_bytes(b"data")
        reg = _registry(tmp_path, {
            "bad": {"kind": "x", "path": "f.bin", "sha256": "0" * 64},
            "missing": {"kind": "x", "path": "nope.bin"},
            "fine": {"kind": "x", "path": "f.bin", "sha256": sha256_file(tmp_path / "f.bin")},
        })
        with pytest.raises(ModelIntegrityError):
            reg.verify_or_raise("bad")
        with pytest.raises(ModelIntegrityError):
            reg.verify_or_raise("missing")
        assert reg.verify_or_raise("fine").ok

    def test_unquoted_numeric_hash_is_not_silently_disabled(self, tmp_path):
        """YAML reads an unquoted 000...0 as the int 0, which used to mean 'unpinned'."""
        (tmp_path / "f.bin").write_bytes(b"data")
        manifest = tmp_path / "r.yaml"
        manifest.write_text(f"models:\n  m:\n    kind: x\n    path: f.bin\n    sha256: {'0' * 64}\n")
        reg = ModelRegistry.from_file(manifest, root=tmp_path)
        assert reg.entries["m"].sha256 == "0" * 64 and reg.verify("m").status == "mismatch"

    def test_describe_extra_keys_become_metadata(self, tmp_path):
        reg = _registry(tmp_path, {"m": {"kind": "x", "version": "1", "dim": 384}})
        row = reg.describe()[0]
        assert row["metadata"] == {"dim": 384} and row["version"] == "1"

    def test_shipped_manifest_matches_files_in_the_repo(self):
        """Fails when someone replaces a model file but forgets to re-pin its hash."""
        reg = ModelRegistry.from_file("models/registry.yaml", root=ROOT)
        bad = [r for r in reg.verify_all() if not r.ok]
        assert not bad, [(r.name, r.status, r.detail) for r in bad]
        assert reg.verify("intent_classifier").status == "ok"
        assert reg.verify("drug_detector").status == "ok"


class _FakeClassifier:
    """Predicts 1 when the first embedding component is positive."""
    def predict(self, X):
        return (X[:, 0] > 0).astype(int)


class TestEvaluation:
    def test_metrics(self):
        rows = [("a", 1), ("b", 1), ("c", 0), ("d", 0), ("e", 1)]
        signal = {"a": 1.0, "b": -1.0, "c": -1.0, "d": 1.0, "e": 1.0}   # b->FN, d->FP
        embed = lambda texts: np.array([[signal[t], 0.0] for t in texts])  # noqa: E731
        r = evaluate_classifier(_FakeClassifier(), embed, rows)
        assert (r.tp, r.fp, r.tn, r.fn) == (2, 1, 1, 1)
        assert r.accuracy == pytest.approx(0.6)
        assert r.precision == pytest.approx(2 / 3) and r.recall == pytest.approx(2 / 3)
        assert {e[0] for e in r.errors} == {"b", "d"}
        assert r.as_dict()["errors"][0].keys() == {"text", "expected", "predicted"}

    def test_degenerate_cases_do_not_divide_by_zero(self):
        r = evaluate_classifier(_FakeClassifier(), lambda t: np.full((len(t), 2), -1.0), [("a", 0), ("b", 0)])
        assert r.precision == 0.0 and r.recall == 0.0 and r.f1 == 0.0 and r.accuracy == 1.0

    def test_golden_set_is_well_formed(self):
        rows = load_golden_set(ROOT / "mlops/eval/intent_golden.csv")
        labels = [y for _, y in rows]
        assert set(labels) == {0, 1} and len(rows) >= 50
        assert abs(sum(labels) - len(labels) / 2) <= 5          # roughly balanced
        assert len({t for t, _ in rows}) == len(rows)           # no duplicates

    def test_empty_golden_set_rejected(self, tmp_path):
        f = tmp_path / "g.csv"
        f.write_text("text,label\n")
        with pytest.raises(ValueError):
            load_golden_set(f)


class TestBenchmarkHelpers:
    def test_latency_stats_ordering(self):
        s = latency_stats(lambda: sum(range(1000)), runs=20, warmup=1)
        assert s["p50_ms"] <= s["p95_ms"] <= s["p99_ms"] and s["runs"] == 20

    def test_cosine_agreement(self):
        a = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert cosine_agreement(a, a)["mean_cosine"] == pytest.approx(1.0)
        assert cosine_agreement(a, -a)["min_cosine"] == pytest.approx(-1.0)
        with pytest.raises(ValueError):
            cosine_agreement(a, a[:1])

    def test_topk_overlap(self):
        rng = np.random.default_rng(0)
        corpus = rng.normal(size=(50, 8))
        assert topk_overlap(corpus[:5], corpus[:5], corpus, k=3) == 1.0
        assert topk_overlap(corpus[:5], -corpus[:5], corpus, k=3) < 1.0
