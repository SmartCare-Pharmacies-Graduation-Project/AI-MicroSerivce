"""Small units: preprocessing, exceptions, logging, config, caches, Whisper, transcription factory."""
import io
import json
import logging
import time
from unittest.mock import MagicMock

import pytest

from App.ML.preprocessing.chunker import Chunker
from App.ML.preprocessing.language_detector import LanguageDetector
from App.ML.preprocessing.text_cleaner import Cleaner
from App.repositories.cache import TTLCache, make_cache_key
from App.utils.exceptions import (ConfigurationError, ModelUnavailableError, SmartCareException,
                                  ValidationError, VectorStoreError, internal_error_response)


class TestPreprocessing:
    def test_cleaner(self):
        assert Cleaner().clean_text("  <b>Aspirin</b>,  500mg!!  ") == "aspirin , 500mg"
        assert Cleaner().clean_text("") == "" and Cleaner().clean_text(None) == ""

    def test_chunker_overlap_and_coverage(self):
        words = [f"w{i}" for i in range(100)]
        chunks = Chunker(chunk_size=40, overlap=10).chunk_text(" ".join(words))
        assert chunks[0].split()[-10:] == chunks[1].split()[:10]
        assert set(" ".join(chunks).split()) == set(words)
        assert Chunker().chunk_text("") == []

    def test_language_detection(self):
        d = LanguageDetector()
        assert d.detect_language("what medicine should I take for a headache and fever") == "en"
        assert d.detect_language("") == "unknown" and d.detect_language("1234 !!!") == "unknown"


class TestExceptions:
    def test_status_codes(self):
        assert ValidationError("x").status_code == 400
        assert ModelUnavailableError("x").status_code == 503
        assert VectorStoreError("x").status_code == 500 and ConfigurationError("x").status_code == 500
        assert isinstance(ValidationError("x"), SmartCareException)

    def test_internal_error_response_hides_details_and_logs_them(self, caplog):
        with caplog.at_level(logging.ERROR):
            body, status = internal_error_response(logging.getLogger("t"), "ctx", RuntimeError("secret-dsn"))
        assert status == 500 and "secret-dsn" not in json.dumps(body)
        assert len(body["error_id"]) == 12 and body["error_id"] in caplog.text and "secret-dsn" in caplog.text


class TestLogging:
    def test_json_format_has_request_id_extras_and_exception(self, capsys):
        from App.observability.logger import configure_logging, get_logger, request_id_var
        configure_logging(level="INFO", fmt="json", to_file=False, force=True)
        token = request_id_var.set("req-7")
        try:
            log = get_logger("t.json")
            log.info("hello %s", "world", extra={"status": 200})
            try:
                raise ValueError("bad")
            except ValueError:
                log.exception("failed")
        finally:
            request_id_var.reset(token)
        lines = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith("{")]
        assert lines[0]["message"] == "hello world" and lines[0]["request_id"] == "req-7" and lines[0]["status"] == 200
        assert lines[0]["level"] == "INFO" and "ValueError" in lines[1]["exception"]
        configure_logging(level="INFO", fmt="text", to_file=False, force=True)

    def test_configured_once_no_duplicate_handlers(self):
        from App.observability.logger import configure_logging, get_logger
        configure_logging(to_file=False, force=True)
        before = len(logging.getLogger().handlers)
        get_logger("a"), get_logger("b"), configure_logging(to_file=False)
        assert len(logging.getLogger().handlers) == before == 1

    def test_unwritable_log_file_never_breaks_boot(self, tmp_path):
        from App.observability.logger import configure_logging
        blocker = tmp_path / "file"
        blocker.write_text("x")
        configure_logging(to_file=True, log_file=str(blocker / "sub" / "app.log"), force=True)  # parent is a file
        configure_logging(to_file=False, force=True)


class TestConfig:
    def test_get_config_by_env(self, monkeypatch):
        from App.config import get_config
        from App.config.dev import DevConfig
        from App.config.prod import ProdConfig
        from App.config.test import TestConfig
        for env, cls in (("production", ProdConfig), ("testing", TestConfig), ("test", TestConfig), ("development", DevConfig)):
            monkeypatch.setenv("ENV", env)
            assert get_config() is cls

    def test_prod_warnings(self, monkeypatch):
        from App.config.prod import ProdConfig
        monkeypatch.setattr(ProdConfig, "SECRET_KEY", "dev-secret-key-change-in-production")
        monkeypatch.setattr(ProdConfig, "VECTOR_DB_TYPE", "faiss")
        monkeypatch.setattr(ProdConfig, "API_KEYS", [])
        text = " | ".join(ProdConfig.readiness_warnings())
        assert "SECRET_KEY" in text and "faiss" in text and "API_KEYS" in text
        monkeypatch.setattr(ProdConfig, "VECTOR_DB_TYPE", "qdrant")
        monkeypatch.setattr(ProdConfig, "QDRANT_URL", None)
        assert "QDRANT_URL" in " ".join(ProdConfig.readiness_warnings())

    def test_dev_has_no_warnings(self):
        from App.config.dev import DevConfig
        assert DevConfig.readiness_warnings() == []

    def test_prod_secret_key_is_a_string_not_a_property(self):
        """Regression: it used to be a @property, which Flask read off the class as a property object."""
        from App.config.prod import ProdConfig
        assert isinstance(ProdConfig.SECRET_KEY, str)

    def test_env_parsing_helpers(self, monkeypatch):
        from App.config.base import _bool, _float, _int, _list
        monkeypatch.setenv("X_B", "Yes"); monkeypatch.setenv("X_I", "abc"); monkeypatch.setenv("X_F", "1.5"); monkeypatch.setenv("X_L", " a, b ,,c ")
        assert _bool("X_B") is True and _bool("MISSING", True) is True
        assert _int("X_I", 7) == 7 and _float("X_F", 0) == 1.5 and _list("X_L") == ["a", "b", "c"]


class TestCache:
    def test_ttl_expiry(self, monkeypatch):
        cache = TTLCache(max_size=10, ttl_seconds=100)
        now = [1000.0]
        monkeypatch.setattr(time, "monotonic", lambda: now[0])
        cache.set("k", "v")
        assert cache.get("k") == "v"
        now[0] += 101
        assert cache.get("k") is None and len(cache) == 0

    def test_lru_eviction_prefers_recently_used(self):
        cache = TTLCache(max_size=2, ttl_seconds=100)
        cache.set("a", 1); cache.set("b", 2)
        cache.get("a")
        cache.set("c", 3)
        assert cache.get("b") is None and cache.get("a") == 1 and cache.get("c") == 3

    def test_keys_are_stable_and_distinct(self):
        assert make_cache_key("a", 1, {"x": 1, "y": 2}) == make_cache_key("a", 1, {"y": 2, "x": 1})
        assert make_cache_key("a", 1) != make_cache_key("a", 2) and len(make_cache_key("q")) == 64


class TestWhisper:
    def test_requires_api_key_at_construction_not_import(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from App.ML.ai_models.Transcription.WhisperAPI import WhisperAPIService
        with pytest.raises(ConfigurationError):
            WhisperAPIService()

    def test_sends_named_bytes_to_openai(self):
        from App.ML.ai_models.Transcription.WhisperAPI import WhisperAPIService
        client = MagicMock()
        client.audio.transcriptions.create.return_value.text = "headache medicine"
        upload = MagicMock(); upload.stream = io.BytesIO(b"audio-bytes"); upload.filename = "voice.m4a"
        assert WhisperAPIService(client=client).transcribe(upload) == "headache medicine"
        name, handle = client.audio.transcriptions.create.call_args.kwargs["file"]
        assert name == "voice.m4a" and handle.read() == b"audio-bytes"

    def test_nameless_audio_gets_an_extension_and_empty_audio_short_circuits(self):
        from App.ML.ai_models.Transcription.WhisperAPI import WhisperAPIService
        client = MagicMock()
        client.audio.transcriptions.create.return_value.text = "x"
        svc = WhisperAPIService(client=client)
        svc.transcribe(io.BytesIO(b"abc"))
        assert client.audio.transcriptions.create.call_args.kwargs["file"][0] == "audio.wav"
        client.reset_mock()
        assert svc.transcribe(io.BytesIO(b"")) == "" and not client.audio.transcriptions.create.called

    def test_provider_factory_picks_api_by_default(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        monkeypatch.delenv("TRANSCRIPTION_PROVIDER", raising=False)
        from App.ML.ai_models.Transcription.transcription_provider_factory import get_transcription_provider
        from App.ML.ai_models.Transcription.WhisperAPI import WhisperAPIService
        assert isinstance(get_transcription_provider(), WhisperAPIService)


class TestVoiceSearchService:
    def test_non_medical_transcript_becomes_validation_error(self, monkeypatch):
        """Regression: the rejection dict used to be treated as a result list and crash the route."""
        from unittest.mock import patch
        with patch("App.services.VoiceSearch.Voice_search_service.get_transcription_provider") as tp, \
             patch("App.services.VoiceSearch.Voice_search_service.EmbeddingService"), \
             patch("App.services.VoiceSearch.Voice_search_service.get_repo"):
            from App.services.VoiceSearch.Voice_search_service import VoiceSearchService
            tp.return_value.transcribe.return_value = "bake a cake"
            semantic = MagicMock()
            semantic.search.return_value = {"success": False, "error": "Search is only allowed for medical purposes"}
            with pytest.raises(ValidationError):
                VoiceSearchService(semantic).search(MagicMock())

    def test_transcription_outage_is_not_hidden_as_no_results(self):
        from unittest.mock import patch
        with patch("App.services.VoiceSearch.Voice_search_service.get_transcription_provider") as tp, \
             patch("App.services.VoiceSearch.Voice_search_service.EmbeddingService"), \
             patch("App.services.VoiceSearch.Voice_search_service.get_repo"):
            from App.services.VoiceSearch.Voice_search_service import VoiceSearchService
            tp.return_value.transcribe.side_effect = RuntimeError("provider down")
            with pytest.raises(RuntimeError):
                VoiceSearchService(MagicMock()).search(MagicMock())

    def test_route_returns_400_for_non_medical_speech(self, client):
        from unittest.mock import patch
        svc = MagicMock(); svc.search.side_effect = ValidationError("Search is only allowed for medical purposes")
        with patch("App.api.v1.routes.voice_search.get_voice_search_service", return_value=svc):
            r = client.post("/api/v1/voice-search", data={"file": (io.BytesIO(b"a"), "a.wav")}, content_type="multipart/form-data")
        assert r.status_code == 400
