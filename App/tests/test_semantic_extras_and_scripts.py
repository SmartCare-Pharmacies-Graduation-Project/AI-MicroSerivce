"""Semantic-search flags/metrics, app warm-up, and the CLI scripts."""
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from prometheus_client import generate_latest

from App.repositories.cache import semantic_search_cache
from App.tests.conftest import make_app

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def service():
    import numpy as np
    with patch("App.services.SemanticSearchService.semantic_search_service.EmbeddingService") as emb, \
         patch("App.services.SemanticSearchService.semantic_search_service.get_repo") as repo, \
         patch("App.services.SemanticSearchService.semantic_search_service.get_intent_model") as intent:
        emb.return_value.embed_text.return_value = np.ones((1, 4), dtype="float32")
        repo.return_value.search.return_value = [{"id": "1", "score": 0.93}]
        intent.return_value.predict.return_value = 1
        from App.services.SemanticSearchService.semantic_search_service import SemanticSearchService
        svc = SemanticSearchService()
        svc._repo, svc._intent, svc._emb = repo.return_value, intent.return_value, emb.return_value
        yield svc


def test_repeat_queries_hit_the_cache(service):
    service.search("headache"); service.search("headache")
    assert service._repo.search.call_count == 1 and service._emb.embed_text.call_count == 1


def test_cache_can_be_switched_off_with_the_flag(service, monkeypatch):
    monkeypatch.setenv("FEATURE_RESPONSE_CACHE", "false")
    service.search("headache"); service.search("headache")
    assert service._repo.search.call_count == 2 and len(semantic_search_cache) == 0


def test_cache_key_includes_top_k(service):
    service.search("headache", top_k=5); service.search("headache", top_k=7)
    assert service._repo.search.call_count == 2


def test_quality_signals_are_exported(service):
    service.search("headache")
    service._intent.predict.return_value = 0
    service.search("bake a cake")
    text = generate_latest().decode()
    assert 'smartcare_intent_decisions_total{decision="accepted"}' in text
    assert 'smartcare_intent_decisions_total{decision="rejected"}' in text
    assert "smartcare_search_top_score_bucket" in text and 'smartcare_cache_events_total{cache="semantic_search"' in text


def test_rejected_queries_are_not_cached(service):
    service._intent.predict.return_value = 0
    assert service.search("bake a cake")["success"] is False
    assert len(semantic_search_cache) == 0


class TestWarmUp:
    def test_warm_up_marks_ready_and_runs_integrity_check(self):
        from App.observability.readiness import is_warm
        with patch("App.services.service_providers.get_semantic_search_service") as svc:
            make_app(TESTING=False, WARM_UP_MODELS=True)
        svc.assert_called_once()
        assert is_warm()

    def test_failed_warm_up_does_not_crash_boot_and_stays_not_ready(self):
        from App.observability.readiness import is_warm
        with patch("App.services.service_providers.get_semantic_search_service", side_effect=RuntimeError("no model")):
            app = make_app(TESTING=False, WARM_UP_MODELS=True)
        assert app.test_client().get("/api/v1/health/live").status_code == 200 and not is_warm()

    def test_warm_up_skipped_when_feature_off(self, monkeypatch):
        monkeypatch.setenv("FEATURE_SEMANTIC_SEARCH", "false")
        with patch("App.services.service_providers.get_semantic_search_service") as svc:
            make_app(TESTING=False, WARM_UP_MODELS=True)
        svc.assert_not_called()

    def test_checksum_verification_fails_boot_when_enabled(self, monkeypatch, tmp_path):
        """A tampered model must be reported at boot, and refuse to load when the flag is on."""
        from App.mlops.registry import ModelIntegrityError
        from App.observability.readiness import run_startup_checks
        model = tmp_path / "m.bin"
        model.write_bytes(b"x")
        manifest = tmp_path / "r.yaml"
        manifest.write_text(f"models:\n  m:\n    kind: x\n    path: {model}\n    sha256: '{'0' * 64}'\n")
        config = {"MODEL_REGISTRY_PATH": str(manifest)}
        run_startup_checks(config)                                   # flag off: logs the problem only
        monkeypatch.setenv("FEATURE_MODEL_CHECKSUM_VERIFICATION", "true")
        with pytest.raises(ModelIntegrityError):
            run_startup_checks(config)

    def test_intent_factory_verifies_when_flag_on(self, monkeypatch):
        from App.ML.ai_models.LogisticRegression.intent_factory import get_intent_model
        monkeypatch.setenv("FEATURE_MODEL_CHECKSUM_VERIFICATION", "true")
        assert get_intent_model() is not None                        # the shipped file matches its pinned hash
        with patch("App.mlops.registry.ModelRegistry.verify_or_raise", side_effect=RuntimeError("tampered")):
            with pytest.raises(RuntimeError):
                get_intent_model()


class TestScripts:
    def run(self, *args):
        return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)

    def test_verify_models_passes_on_the_repo(self):
        r = self.run("scripts/verify_models.py")
        assert r.returncode == 0 and "intent_classifier" in r.stdout

    def test_verify_models_strict_flags_unpinned_files(self, tmp_path):
        (tmp_path / "m.bin").write_bytes(b"x")
        reg = tmp_path / "r.yaml"
        reg.write_text("models:\n  m:\n    kind: x\n    path: m.bin\n")
        # the script resolves paths relative to the repo root, so point at an absolute path
        reg.write_text(f"models:\n  m:\n    kind: x\n    path: {tmp_path / 'm.bin'}\n")
        assert self.run("scripts/verify_models.py", "--registry", str(reg)).returncode == 0
        assert self.run("scripts/verify_models.py", "--registry", str(reg), "--strict").returncode == 1

    def test_verify_models_fails_on_mismatch(self, tmp_path):
        (tmp_path / "m.bin").write_bytes(b"x")
        reg = tmp_path / "r.yaml"
        reg.write_text(f"models:\n  m:\n    kind: x\n    path: {tmp_path / 'm.bin'}\n    sha256: '{'0' * 64}'\n")
        r = self.run("scripts/verify_models.py", "--registry", str(reg))
        assert r.returncode == 1 and "FAIL" in r.stdout

    def test_print_hashes(self):
        r = self.run("scripts/verify_models.py", "--print-hashes")
        assert "68376ed3e4220ddc57429fac7a70aa4259d52d08f1e537158ac8d9d97772096a" in r.stdout

    def test_gen_proto_check_detects_stale_output(self):
        import os
        import time
        proto = ROOT / "proto/smartcare/ai/v1/smartcare.proto"
        stat = proto.stat()
        try:
            assert self.run("scripts/gen_proto.py").returncode == 0
            assert self.run("scripts/gen_proto.py", "--check").returncode == 0
            os.utime(proto, (time.time() + 100, time.time() + 100))     # "edited" after generation
            assert self.run("scripts/gen_proto.py", "--check").returncode == 1
        finally:
            os.utime(proto, (stat.st_atime, stat.st_mtime))             # leave no trace
            self.run("scripts/gen_proto.py")

    def test_repo_map_is_current(self):
        """Regression guard for the AI-agent context: new/changed modules must be reflected in repo-map.md."""
        r = self.run("scripts/gen_repo_map.py", "--check")
        assert r.returncode == 0, r.stderr

    def test_proto_and_stubs_are_in_sync(self):
        """Fails if someone edits the .proto without regenerating (or breaks generation)."""
        from App.grpc_api import load_stubs
        pb2, _ = load_stubs()
        rpcs = {m.name for m in pb2.DESCRIPTOR.services_by_name["SmartCareAI"].methods}
        assert rpcs == {"SemanticSearch", "VoiceSearch", "FindSimilar", "CheckContradictions", "Chat", "ExtractDrug", "GetFeatureFlags"}
