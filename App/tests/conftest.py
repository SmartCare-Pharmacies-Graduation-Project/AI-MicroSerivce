import os

import pytest

from App.config.feature_flags import FeatureFlags
from App.config.test import TestConfig


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    """Every test starts with default flags, empty caches and no multiprocess metrics."""
    for key in list(os.environ):
        if key.startswith("FEATURE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("FEATURE_FLAGS_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.setenv("ENV", "testing")
    FeatureFlags.reset_cache()

    from App.observability.readiness import reset_warm
    from App.repositories.cache import embedding_cache, semantic_search_cache
    from App.services.service_providers import clear_service_cache

    semantic_search_cache.clear()
    embedding_cache.clear()
    clear_service_cache()
    reset_warm()
    yield
    FeatureFlags.reset_cache()


def make_app(**config_overrides):
    """Create a Flask app from TestConfig with attribute overrides."""
    from App import create_app

    config = type("TestAppConfig", (TestConfig,), config_overrides) if config_overrides else TestConfig
    return create_app(config)


@pytest.fixture
def app():
    app = make_app()
    with app.app_context():
        yield app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def runner(app):
    return app.test_cli_runner()
