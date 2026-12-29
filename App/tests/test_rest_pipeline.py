"""Auth, rate limiting, request ids, error shapes and metrics on the REST side."""
import io
import json
from unittest.mock import MagicMock, patch

from App.tests.conftest import make_app

BODY = json.dumps({"query": "pain relief"})
JSON = {"content_type": "application/json"}


def _search_service():
    svc = MagicMock()
    svc.search.return_value = [{"id": "1", "score": 0.9}]
    return svc


class TestAuth:
    def test_auth_off_by_default(self):
        with patch("App.api.v1.routes.semantic_search.get_semantic_search_service", return_value=_search_service()):
            assert make_app().test_client().post("/api/v1/semantic-search", data=BODY, **JSON).status_code == 200

    def test_missing_key_is_401(self, monkeypatch):
        monkeypatch.setenv("FEATURE_API_AUTH", "true")
        client = make_app(API_KEYS=["web:k1"]).test_client()
        r = client.post("/api/v1/semantic-search", data=BODY, **JSON)
        assert r.status_code == 401
        assert r.headers["WWW-Authenticate"].startswith("Bearer")
        assert r.get_json()["error"] == "Unauthorized"

    def test_valid_header_and_bearer_accepted(self, monkeypatch):
        monkeypatch.setenv("FEATURE_API_AUTH", "true")
        client = make_app(API_KEYS=["web:k1"]).test_client()
        with patch("App.api.v1.routes.semantic_search.get_semantic_search_service", return_value=_search_service()):
            assert client.post("/api/v1/semantic-search", data=BODY, headers={"X-API-Key": "k1"}, **JSON).status_code == 200
            assert client.post("/api/v1/semantic-search", data=BODY, headers={"Authorization": "Bearer k1"}, **JSON).status_code == 200
            assert client.post("/api/v1/semantic-search", data=BODY, headers={"X-API-Key": "nope"}, **JSON).status_code == 401

    def test_health_and_metrics_stay_public(self, monkeypatch):
        monkeypatch.setenv("FEATURE_API_AUTH", "true")
        client = make_app(API_KEYS=["web:k1"]).test_client()
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/health/live").status_code == 200
        assert client.get("/metrics").status_code == 200

    def test_auth_on_without_keys_fails_closed(self, monkeypatch):
        monkeypatch.setenv("FEATURE_API_AUTH", "true")
        client = make_app(API_KEYS=[]).test_client()
        assert client.post("/api/v1/semantic-search", data=BODY, headers={"X-API-Key": "x"}, **JSON).status_code == 401

    def test_flag_can_be_flipped_at_runtime(self, monkeypatch):
        client = make_app(API_KEYS=["k"]).test_client()
        with patch("App.api.v1.routes.semantic_search.get_semantic_search_service", return_value=_search_service()):
            assert client.post("/api/v1/semantic-search", data=BODY, **JSON).status_code == 200
            monkeypatch.setenv("FEATURE_API_AUTH", "true")
            assert client.post("/api/v1/semantic-search", data=BODY, **JSON).status_code == 401


class TestRateLimit:
    def test_429_after_burst_with_retry_after(self, monkeypatch):
        monkeypatch.setenv("FEATURE_RATE_LIMITING", "true")
        client = make_app(RATE_LIMIT_PER_MINUTE=60, RATE_LIMIT_BURST=2).test_client()
        codes = [client.get("/api/v1/features").status_code for _ in range(4)]
        assert codes[:2] == [200, 200] and codes[2:] == [429, 429]
        r = client.get("/api/v1/features")
        assert int(r.headers["Retry-After"]) >= 1

    def test_health_is_exempt(self, monkeypatch):
        monkeypatch.setenv("FEATURE_RATE_LIMITING", "true")
        client = make_app(RATE_LIMIT_PER_MINUTE=60, RATE_LIMIT_BURST=1).test_client()
        assert all(client.get("/api/v1/health/live").status_code == 200 for _ in range(5))

    def test_limits_are_per_api_key(self, monkeypatch):
        monkeypatch.setenv("FEATURE_RATE_LIMITING", "true")
        monkeypatch.setenv("FEATURE_API_AUTH", "true")
        client = make_app(API_KEYS=["a:ka", "b:kb"], RATE_LIMIT_PER_MINUTE=60, RATE_LIMIT_BURST=1).test_client()
        assert client.get("/api/v1/features", headers={"X-API-Key": "ka"}).status_code == 200
        assert client.get("/api/v1/features", headers={"X-API-Key": "ka"}).status_code == 429
        assert client.get("/api/v1/features", headers={"X-API-Key": "kb"}).status_code == 200

    def test_forwarded_for_only_trusted_when_configured(self, monkeypatch):
        monkeypatch.setenv("FEATURE_RATE_LIMITING", "true")
        trusting = make_app(TRUST_PROXY_HEADERS=True, RATE_LIMIT_PER_MINUTE=60, RATE_LIMIT_BURST=1).test_client()
        assert trusting.get("/api/v1/features", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
        assert trusting.get("/api/v1/features", headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 200
        assert trusting.get("/api/v1/features", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 429
        ignoring = make_app(RATE_LIMIT_PER_MINUTE=60, RATE_LIMIT_BURST=1).test_client()
        assert ignoring.get("/api/v1/features", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
        assert ignoring.get("/api/v1/features", headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429


class TestRequestHandling:
    def test_request_id_generated_and_echoed(self, client):
        assert len(client.get("/api/v1/health/live").headers["X-Request-ID"]) >= 16
        assert client.get("/api/v1/health/live", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"

    def test_security_headers(self, client):
        r = client.get("/api/v1/health/live")
        assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["Cache-Control"] == "no-store"

    def test_json_error_shapes(self, client):
        assert client.get("/nope").get_json() == {"error": "Not Found"}
        r = client.get("/api/v1/semantic-search")
        assert r.status_code == 405 and r.get_json()["error"] == "Method Not Allowed"

    def test_oversized_upload_is_413(self):
        client = make_app(MAX_CONTENT_LENGTH=1024).test_client()
        r = client.post("/api/v1/extract-drug", data={"file": (io.BytesIO(b"x" * 5000), "big.png")},
                        content_type="multipart/form-data")
        assert r.status_code == 413 and r.get_json()["error"] == "Payload Too Large"

    def test_unexpected_error_does_not_leak_details(self, client):
        boom = MagicMock()
        boom.search.side_effect = RuntimeError("password=hunter2 at /srv/secret/path")
        with patch("App.api.v1.routes.semantic_search.get_semantic_search_service", return_value=boom):
            r = client.post("/api/v1/semantic-search", data=BODY, **JSON)
        assert r.status_code == 500
        assert "hunter2" not in r.get_data(as_text=True) and "error_id" in r.get_json()

    def test_non_medical_query_is_400(self, client):
        svc = MagicMock()
        svc.search.return_value = {"success": False, "error": "Search is only allowed for medical purposes"}
        with patch("App.api.v1.routes.semantic_search.get_semantic_search_service", return_value=svc):
            r = client.post("/api/v1/semantic-search", data=BODY, **JSON)
        assert r.status_code == 400


class TestMetricsEndpoint:
    def test_counts_requests_by_route_template(self, client):
        client.get("/api/v1/health/live")
        client.get("/definitely/not/a/route")
        text = client.get("/metrics").get_data(as_text=True)
        assert 'smartcare_http_requests_total{endpoint="/api/v1/health/live"' in text
        assert 'endpoint="unmatched"' in text           # raw URLs never become label values
        assert "/definitely/not/a/route" not in text
        assert "smartcare_http_request_duration_seconds_bucket" in text
        assert "smartcare_build_info" in text

    def test_metrics_flag_off_returns_404(self, client, monkeypatch):
        monkeypatch.setenv("FEATURE_METRICS", "false")
        assert client.get("/metrics").status_code == 404
