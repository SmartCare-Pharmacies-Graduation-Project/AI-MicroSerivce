"""Real gRPC server + real client over a local socket; only the ML services are faked."""
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import grpc
import pytest
from google.protobuf import json_format
from grpc_health.v1 import health_pb2, health_pb2_grpc

from App.config.test import TestConfig
from App.grpc_api import load_stubs
from App.grpc_api.server import build_server, set_serving
from App.services import service_providers as providers
from App.utils.exceptions import ModelUnavailableError

pb2, pb2_grpc = load_stubs()


class Cfg(TestConfig):
    GRPC_ENABLE_REFLECTION = True
    GRPC_MAX_WORKERS = 4
    GRPC_PORT = 0


class Harness:
    def __init__(self, config=Cfg, credentials=None, target_host="localhost"):
        self.server, self.port, self.health = build_server(config, port=0)
        self.server.start()
        set_serving(self.server, self.health, True)
        address = f"{target_host}:{self.port}"
        self.channel = (grpc.secure_channel(address, credentials) if credentials
                        else grpc.insecure_channel(address))
        self.stub = pb2_grpc.SmartCareAIStub(self.channel)

    def close(self):
        self.channel.close()
        self.server.stop(0)


@pytest.fixture
def grpc_env():
    harness = Harness()
    yield harness
    harness.close()


@pytest.fixture
def fakes(monkeypatch):
    f = SimpleNamespace(search=MagicMock(), voice=MagicMock(), sim=MagicMock(),
                        ddi=MagicMock(), chat=MagicMock(), extract=MagicMock())
    monkeypatch.setattr(providers, "get_semantic_search_service", lambda: f.search)
    monkeypatch.setattr(providers, "get_voice_search_service", lambda: f.voice)
    monkeypatch.setattr(providers, "get_similarity_service", lambda: f.sim)
    monkeypatch.setattr(providers, "get_contradiction_service", lambda: f.ddi)
    monkeypatch.setattr(providers, "get_chat_service", lambda: f.chat)
    monkeypatch.setattr(providers, "get_drug_name_extraction_service", lambda: f.extract)
    return f


def code_of(excinfo):
    return excinfo.value.code()


# ── RPCs ──────────────────────────────────────────────────────────────────────

class TestSemanticSearch:
    def test_success_maps_hits_and_metadata(self, grpc_env, fakes):
        fakes.search.search.return_value = [
            {"id": "p1", "score": 0.91, "metadata": {"price": 9.5, "tags": ["a"], "smiles": None}, "vector": [0.1, 0.2]},
            {"id": "p2", "score": 0.5},
        ]
        reply = grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query="headache", top_k=2, with_vectors=True))
        assert reply.total == 2 and reply.top_k == 2 and reply.query == "headache"
        first = reply.results[0]
        assert first.id == "p1" and first.score == pytest.approx(0.91)
        assert json_format.MessageToDict(first.metadata)["price"] == 9.5
        assert list(first.vector) == pytest.approx([0.1, 0.2])
        fakes.search.search.assert_called_once_with(query="headache", top_k=2, with_vectors=True)

    def test_top_k_defaults_to_10(self, grpc_env, fakes):
        fakes.search.search.return_value = []
        grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query="x"))
        assert fakes.search.search.call_args.kwargs["top_k"] == 10

    def test_non_json_metadata_does_not_crash(self, grpc_env, fakes):
        from datetime import datetime
        fakes.search.search.return_value = [{"id": "p", "score": 1.0, "metadata": {"when": datetime(2026, 1, 1)}}]
        assert grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query="x")).total == 1

    @pytest.mark.parametrize("request_kwargs", [{"query": ""}, {"query": "x" * 501}, {"query": "ok", "top_k": 101}, {"query": "ok", "top_k": -1}])
    def test_validation_is_invalid_argument(self, grpc_env, fakes, request_kwargs):
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(**request_kwargs))
        assert code_of(e) == grpc.StatusCode.INVALID_ARGUMENT
        fakes.search.search.assert_not_called()

    def test_non_medical_query_is_invalid_argument(self, grpc_env, fakes):
        fakes.search.search.return_value = {"success": False, "error": "Search is only allowed for medical purposes"}
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query="bake a cake"))
        assert code_of(e) == grpc.StatusCode.INVALID_ARGUMENT and "medical" in e.value.details()

    def test_feature_disabled_is_unavailable(self, grpc_env, fakes, monkeypatch):
        monkeypatch.setenv("FEATURE_SEMANTIC_SEARCH", "false")
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query="x"))
        assert code_of(e) == grpc.StatusCode.UNAVAILABLE and "disabled" in e.value.details()

    def test_internal_error_does_not_leak(self, grpc_env, fakes):
        fakes.search.search.side_effect = RuntimeError("password=hunter2 /srv/secret")
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query="x"))
        assert code_of(e) == grpc.StatusCode.INTERNAL
        assert "hunter2" not in e.value.details() and "error_id=" in e.value.details()


def test_voice_search_passes_bytes_as_a_named_upload(grpc_env, fakes):
    fakes.voice.search.return_value = [{"id": "p1", "score": 0.7}]
    reply = grpc_env.stub.VoiceSearch(pb2.VoiceSearchRequest(audio=b"RIFFdata", filename="q.wav", top_k=3))
    assert reply.total == 1
    upload = fakes.voice.search.call_args.kwargs["audio_file"]
    assert upload.read() == b"RIFFdata" and upload.filename == "q.wav" and upload.stream.getvalue() == b"RIFFdata"


def test_voice_search_requires_audio_and_valid_top_k(grpc_env, fakes):
    for req in (pb2.VoiceSearchRequest(), pb2.VoiceSearchRequest(audio=b"x", top_k=500)):
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.VoiceSearch(req)
        assert code_of(e) == grpc.StatusCode.INVALID_ARGUMENT


class TestFindSimilar:
    def test_success_with_optional_fields(self, grpc_env, fakes):
        fakes.sim.find_similar_by_id.return_value = [{"id": "b", "score": 0.8}]
        reply = grpc_env.stub.FindSimilar(pb2.FindSimilarRequest(
            product_id="a", top_k=5, score_threshold=0.5, exclude_self=False))
        assert reply.total == 1 and reply.results[0].id == "b"
        fakes.sim.find_similar_by_id.assert_called_once_with(
            product_id="a", top_k=5, score_threshold=pytest.approx(0.5), exclude_self=False)

    def test_unset_optionals_use_rest_defaults(self, grpc_env, fakes):
        fakes.sim.find_similar_by_id.return_value = []
        grpc_env.stub.FindSimilar(pb2.FindSimilarRequest(product_id="a"))
        kwargs = fakes.sim.find_similar_by_id.call_args.kwargs
        assert kwargs["score_threshold"] is None and kwargs["exclude_self"] is True and kwargs["top_k"] == 10

    def test_threshold_out_of_range(self, grpc_env, fakes):
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.FindSimilar(pb2.FindSimilarRequest(product_id="a", score_threshold=2.0))
        assert code_of(e) == grpc.StatusCode.INVALID_ARGUMENT


class TestContradictions:
    def test_success(self, grpc_env, fakes):
        fakes.ddi.find_all_contradictions.return_value = [
            {"id": "asp", "score": -0.91, "probability": 0.91, "confidence": "high"}]
        reply = grpc_env.stub.CheckContradictions(pb2.CheckContradictionsRequest(
            product_id="warf", candidate_ids=["asp", "ibu"], probability_threshold=0.7))
        assert reply.total == 1 and reply.candidates_checked == 2
        assert reply.contradictions[0].confidence == "high"
        assert reply.contradictions[0].probability == pytest.approx(0.91)
        assert fakes.ddi.find_all_contradictions.call_args.kwargs["probability_threshold"] == pytest.approx(0.7)

    def test_defaults(self, grpc_env, fakes):
        fakes.ddi.find_all_contradictions.return_value = []
        grpc_env.stub.CheckContradictions(pb2.CheckContradictionsRequest(product_id="a", candidate_ids=["b"]))
        kwargs = fakes.ddi.find_all_contradictions.call_args.kwargs
        assert kwargs["probability_threshold"] == 0.5 and kwargs["exclude_self"] is True

    def test_model_not_loaded_is_unavailable(self, grpc_env, fakes):
        fakes.ddi.find_all_contradictions.side_effect = ModelUnavailableError("DDI model not loaded")
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.CheckContradictions(pb2.CheckContradictionsRequest(product_id="a", candidate_ids=["b"]))
        assert code_of(e) == grpc.StatusCode.UNAVAILABLE and "DDI" in e.value.details()

    def test_empty_and_oversized_candidate_lists(self, grpc_env, fakes):
        for ids in ([], [f"c{i}" for i in range(201)]):
            with pytest.raises(grpc.RpcError) as e:
                grpc_env.stub.CheckContradictions(pb2.CheckContradictionsRequest(product_id="a", candidate_ids=ids))
            assert code_of(e) == grpc.StatusCode.INVALID_ARGUMENT

    def test_feature_flag(self, grpc_env, fakes, monkeypatch):
        monkeypatch.setenv("FEATURE_CONTRAINDICATIONS", "false")
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.CheckContradictions(pb2.CheckContradictionsRequest(product_id="a", candidate_ids=["b"]))
        assert code_of(e) == grpc.StatusCode.UNAVAILABLE


class TestChat:
    def test_question_and_ingredients(self, grpc_env, fakes):
        fakes.chat.ask.return_value = "Aspirin relieves pain."
        reply = grpc_env.stub.Chat(pb2.ChatRequest(question="What is it?", ingredients=["aspirin"]))
        assert reply.answer == "Aspirin relieves pain." and list(reply.ingredients) == ["aspirin"]
        assert fakes.chat.ask.call_args.kwargs["audio_file"] is None

    def test_ingredients_only(self, grpc_env, fakes):
        fakes.chat.ask.return_value = "ok"
        assert grpc_env.stub.Chat(pb2.ChatRequest(ingredients=["aspirin"])).answer == "ok"

    def test_audio_only(self, grpc_env, fakes):
        fakes.chat.ask.return_value = "ok"
        grpc_env.stub.Chat(pb2.ChatRequest(audio=b"abc", audio_filename="q.mp3"))
        assert fakes.chat.ask.call_args.kwargs["audio_file"].filename == "q.mp3"

    def test_nothing_provided_is_invalid(self, grpc_env, fakes):
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.Chat(pb2.ChatRequest())
        assert code_of(e) == grpc.StatusCode.INVALID_ARGUMENT
        fakes.chat.ask.assert_not_called()


class TestExtractDrug:
    def test_success(self, grpc_env, fakes):
        fakes.extract.extract.return_value = {
            "detections": [{"bbox": [1, 2, 30, 40], "confidence": 0.88}], "active_ingredients": ["Aspirin"]}
        reply = grpc_env.stub.ExtractDrug(pb2.ExtractDrugRequest(image=b"\x89PNG..."))
        assert list(reply.detections[0].bbox) == [1, 2, 30, 40] and list(reply.active_ingredients) == ["Aspirin"]
        assert fakes.extract.extract.call_args.args[0].read() == b"\x89PNG..."

    def test_missing_image(self, grpc_env, fakes):
        with pytest.raises(grpc.RpcError) as e:
            grpc_env.stub.ExtractDrug(pb2.ExtractDrugRequest())
        assert code_of(e) == grpc.StatusCode.INVALID_ARGUMENT


def test_get_feature_flags(grpc_env, monkeypatch):
    monkeypatch.setenv("FEATURE_CHAT", "false")
    flags = {f.name: f for f in grpc_env.stub.GetFeatureFlags(pb2.GetFeatureFlagsRequest()).flags}
    assert flags["chat"].enabled is False and flags["chat"].source == "env"
    assert flags["semantic_search"].enabled is True and flags["embedding_quantization"].restart_required


# ── cross-cutting: auth, rate limit, request id, health, reflection ──────────

class TestAuthAndLimits:
    @pytest.fixture
    def secured(self, monkeypatch):
        monkeypatch.setenv("FEATURE_API_AUTH", "true")

        class Secured(Cfg):
            API_KEYS = ["web:k1"]
        h = Harness(Secured)
        yield h
        h.close()

    def test_missing_and_wrong_key_unauthenticated(self, secured, fakes):
        for md in ((), (("x-api-key", "bad"),)):
            with pytest.raises(grpc.RpcError) as e:
                secured.stub.GetFeatureFlags(pb2.GetFeatureFlagsRequest(), metadata=md)
            assert code_of(e) == grpc.StatusCode.UNAUTHENTICATED

    def test_valid_key_in_either_header_form(self, secured, fakes):
        fakes.search.search.return_value = []
        for md in ((("x-api-key", "k1"),), (("authorization", "Bearer k1"),)):
            assert secured.stub.SemanticSearch(pb2.SemanticSearchRequest(query="x"), metadata=md).total == 0

    def test_health_check_needs_no_key(self, secured):
        stub = health_pb2_grpc.HealthStub(secured.channel)
        assert stub.Check(health_pb2.HealthCheckRequest()).status == health_pb2.HealthCheckResponse.SERVING

    def test_rate_limit_is_resource_exhausted(self, monkeypatch):
        monkeypatch.setenv("FEATURE_RATE_LIMITING", "true")

        class Limited(Cfg):
            RATE_LIMIT_PER_MINUTE = 60
            RATE_LIMIT_BURST = 2
        h = Harness(Limited)
        try:
            req = pb2.GetFeatureFlagsRequest()
            h.stub.GetFeatureFlags(req)
            h.stub.GetFeatureFlags(req)
            with pytest.raises(grpc.RpcError) as e:
                h.stub.GetFeatureFlags(req)
            assert code_of(e) == grpc.StatusCode.RESOURCE_EXHAUSTED and "retry" in e.value.details()
        finally:
            h.close()


def test_request_id_is_returned_in_trailing_metadata(grpc_env):
    _, call = grpc_env.stub.GetFeatureFlags.with_call(pb2.GetFeatureFlagsRequest(), metadata=(("x-request-id", "trace-42"),))
    assert dict(call.trailing_metadata())["x-request-id"] == "trace-42"
    _, call = grpc_env.stub.GetFeatureFlags.with_call(pb2.GetFeatureFlagsRequest())
    assert len(dict(call.trailing_metadata())["x-request-id"]) >= 16


def test_calls_are_counted_in_metrics(grpc_env, fakes):
    from prometheus_client import generate_latest
    fakes.search.search.return_value = []
    grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query="x"))
    with pytest.raises(grpc.RpcError):
        grpc_env.stub.SemanticSearch(pb2.SemanticSearchRequest(query=""))
    text = generate_latest().decode()
    assert 'smartcare_grpc_requests_total{code="OK",method="SemanticSearch"}' in text
    assert 'smartcare_grpc_requests_total{code="INVALID_ARGUMENT",method="SemanticSearch"}' in text


def test_health_serving_and_not_serving(grpc_env):
    stub = health_pb2_grpc.HealthStub(grpc_env.channel)
    service = "smartcare.ai.v1.SmartCareAI"
    assert stub.Check(health_pb2.HealthCheckRequest(service=service)).status == health_pb2.HealthCheckResponse.SERVING
    set_serving(grpc_env.server, grpc_env.health, False)
    assert stub.Check(health_pb2.HealthCheckRequest()).status == health_pb2.HealthCheckResponse.NOT_SERVING


def test_reflection_lists_the_service(grpc_env):
    from grpc_reflection.v1alpha import reflection_pb2, reflection_pb2_grpc
    stub = reflection_pb2_grpc.ServerReflectionStub(grpc_env.channel)
    reply = next(stub.ServerReflectionInfo(iter([reflection_pb2.ServerReflectionRequest(list_services="")])))
    assert "smartcare.ai.v1.SmartCareAI" in {s.name for s in reply.list_services_response.service}


def test_reflection_can_be_disabled():
    class NoReflection(Cfg):
        GRPC_ENABLE_REFLECTION = False
    h = Harness(NoReflection)
    try:
        from grpc_reflection.v1alpha import reflection_pb2, reflection_pb2_grpc
        stub = reflection_pb2_grpc.ServerReflectionStub(h.channel)
        with pytest.raises(grpc.RpcError):
            list(stub.ServerReflectionInfo(iter([reflection_pb2.ServerReflectionRequest(list_services="")])))
    finally:
        h.close()


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl not installed")
def test_tls_server(tmp_path):
    key, cert = tmp_path / "k.pem", tmp_path / "c.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
         "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"],
        check=True, capture_output=True)

    class Tls(Cfg):
        GRPC_TLS_CERT_FILE = str(cert)
        GRPC_TLS_KEY_FILE = str(key)
    h = Harness(Tls, credentials=grpc.ssl_channel_credentials(cert.read_bytes()))
    try:
        assert len(h.stub.GetFeatureFlags(pb2.GetFeatureFlagsRequest(), timeout=10).flags) > 5
    finally:
        h.close()
    plain = grpc.insecure_channel(f"localhost:{h.port}")                 # plaintext must be refused
    with pytest.raises(grpc.RpcError):
        pb2_grpc.SmartCareAIStub(plain).GetFeatureFlags(pb2.GetFeatureFlagsRequest(), timeout=2)


def test_serve_refuses_to_start_when_flag_off(monkeypatch):
    from App.grpc_api import server
    monkeypatch.setenv("FEATURE_GRPC_API", "false")
    assert server.serve() == 3


def test_stubs_are_generated_on_demand(tmp_path, monkeypatch):
    import App.grpc_api as pkg
    monkeypatch.setattr(pkg, "_STUB", tmp_path / "missing" / "smartcare_pb2.py")
    called = []
    monkeypatch.setattr(pkg.subprocess, "check_call", lambda cmd: called.append(cmd))
    pkg.ensure_generated()
    assert called and called[0][1].endswith("gen_proto.py")
