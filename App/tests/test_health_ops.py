from unittest.mock import MagicMock, patch


from App.observability.readiness import mark_warm
from App.tests.conftest import make_app


def _repo(ok=True):
    repo = MagicMock()
    repo.ping.return_value = ok
    return repo


class TestHealth:
    def test_health_has_version_and_flags(self, client):
        body = client.get("/api/v1/health").get_json()
        assert body["status"] == "healthy" and body["version"] and "semantic_search" in body["features"]

    def test_live(self, client):
        assert client.get("/api/v1/health/live").get_json()["status"] == "alive"

    def test_ready_when_vector_db_answers(self, client):
        with patch("App.repositories.vector.repository_factory.get_repo", return_value=_repo(True)):
            r = client.get("/api/v1/health/ready")
        assert r.status_code == 200 and r.get_json()["status"] == "ready"

    def test_not_ready_when_vector_db_down(self, client):
        with patch("App.repositories.vector.repository_factory.get_repo", return_value=_repo(False)):
            r = client.get("/api/v1/health/ready")
        body = r.get_json()
        assert r.status_code == 503 and body["status"] == "not_ready"
        assert any(c["name"] == "vector_db" and not c["ok"] for c in body["checks"])

    def test_not_ready_when_vector_db_raises(self, client):
        with patch("App.repositories.vector.repository_factory.get_repo", side_effect=ConnectionError("down")):
            assert client.get("/api/v1/health/ready").status_code == 503

    def test_vector_db_not_checked_when_no_feature_needs_it(self, client, monkeypatch):
        for f in ("SEMANTIC_SEARCH", "DRUG_INTELLIGENCE", "CONTRAINDICATIONS"):
            monkeypatch.setenv(f"FEATURE_{f}", "false")
        with patch("App.repositories.vector.repository_factory.get_repo", side_effect=AssertionError("must not be called")):
            assert client.get("/api/v1/health/ready").status_code == 200

    def test_not_ready_until_warm_when_warmup_enabled(self):
        client = make_app(TESTING=False, WARM_UP_MODELS=True).test_client()  # warm-up itself runs but is patched out below
        with patch("App.repositories.vector.repository_factory.get_repo", return_value=_repo(True)):
            assert client.get("/api/v1/health/ready").status_code == 503
            mark_warm()
            assert client.get("/api/v1/health/ready").status_code == 200


def test_models_endpoint_lists_registry(client):
    body = client.get("/api/v1/models").get_json()
    names = {m["name"] for m in body["models"]}
    assert {"embedding", "intent_classifier", "drug_detector", "ddi"} <= names


def test_models_endpoint_can_verify_integrity(client):
    body = client.get("/api/v1/models?verify=true").get_json()
    by_name = {m["name"]: m for m in body["models"]}
    assert by_name["intent_classifier"]["integrity"]["status"] == "ok"
    assert by_name["ddi"]["integrity"]["ok"] is True  # optional + absent is fine


def test_features_endpoint(client):
    flags = client.get("/api/v1/features").get_json()["features"]
    assert flags["semantic_search"]["enabled"] is True and "description" in flags["chat"]


class TestManualSync:
    def test_disabled_by_default(self, client):
        assert client.post("/api/v1/sync").status_code == 503

    def test_starts_and_reports_conflict(self, client, monkeypatch):
        monkeypatch.setenv("FEATURE_MANUAL_SYNC", "true")
        with patch("App.services.Sync_vector_Db.runner.sync_runner") as runner:
            runner.trigger.return_value = "started"
            r = client.post("/api/v1/sync", json={"full": True})
            assert r.status_code == 202 and r.get_json()["full"] is True
            runner.trigger.assert_called_once_with(full=True)
            runner.trigger.return_value = "already_running"
            assert client.post("/api/v1/sync").status_code == 409
