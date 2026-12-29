import json
import time

import pytest

from App.config.feature_flags import FLAG_DEFINITIONS, FeatureFlags


def test_defaults_match_definitions():
    for name, definition in FLAG_DEFINITIONS.items():
        assert FeatureFlags.is_enabled(name) is definition.default


def test_unknown_flag_is_off():
    assert FeatureFlags.is_enabled("does_not_exist") is False


def test_name_is_case_and_whitespace_insensitive():
    assert FeatureFlags.is_enabled("  Semantic_Search ") is True


@pytest.mark.parametrize("raw,expected", [("true", True), ("1", True), ("YES", True), ("off", False), ("false", False)])
def test_env_override(monkeypatch, raw, expected):
    monkeypatch.setenv("FEATURE_CHAT", raw)
    assert FeatureFlags.is_enabled("chat") is expected


def test_garbage_env_value_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("FEATURE_CHAT", "maybe")
    assert FeatureFlags.is_enabled("chat") is True


def test_env_is_read_at_call_time_not_import_time(monkeypatch):
    assert FeatureFlags.is_enabled("voice_search") is True
    monkeypatch.setenv("FEATURE_VOICE_SEARCH", "false")
    assert FeatureFlags.is_enabled("voice_search") is False


def _write(path, data):
    path.write_text(json.dumps(data))


def test_file_override_beats_env(monkeypatch, tmp_path):
    f = tmp_path / "flags.json"
    _write(f, {"chat": False})
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(f))
    monkeypatch.setenv("FEATURE_CHAT", "true")
    assert FeatureFlags.is_enabled("chat") is False


def test_file_changes_are_picked_up_without_restart(monkeypatch, tmp_path):
    f = tmp_path / "flags.json"
    _write(f, {"chat": False})
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(f))
    monkeypatch.setattr(FeatureFlags, "FLAG_REFRESH_SECONDS", 0.0)
    assert FeatureFlags.is_enabled("chat") is False

    _write(f, {"chat": True})
    future = time.time() + 5
    import os
    os.utime(f, (future, future))  # guarantee a distinct mtime
    assert FeatureFlags.is_enabled("chat") is True


def test_missing_file_means_no_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(tmp_path / "nope.json"))
    assert FeatureFlags.is_enabled("chat") is True


def test_malformed_file_keeps_last_good_copy(monkeypatch, tmp_path):
    f = tmp_path / "flags.json"
    _write(f, {"chat": False})
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(f))
    monkeypatch.setattr(FeatureFlags, "FLAG_REFRESH_SECONDS", 0.0)
    assert FeatureFlags.is_enabled("chat") is False

    f.write_text("{ not json")
    import os
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert FeatureFlags.is_enabled("chat") is False  # last good value retained


def test_rollout_is_sticky_per_key_and_roughly_proportional(monkeypatch, tmp_path):
    f = tmp_path / "flags.json"
    _write(f, {"chat": {"enabled": True, "rollout_percent": 30}})
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(f))

    first = {k: FeatureFlags.is_enabled("chat", key=k) for k in (f"user-{i}" for i in range(2000))}
    again = {k: FeatureFlags.is_enabled("chat", key=k) for k in first}
    assert first == again
    share = sum(first.values()) / len(first)
    assert 0.24 < share < 0.36


def test_rollout_without_key_fails_closed(monkeypatch, tmp_path):
    f = tmp_path / "flags.json"
    _write(f, {"chat": {"rollout_percent": 50}})
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(f))
    assert FeatureFlags.is_enabled("chat") is False


def test_rollout_extremes(monkeypatch, tmp_path):
    f = tmp_path / "flags.json"
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(f))
    _write(f, {"chat": {"rollout_percent": 100}})
    assert FeatureFlags.is_enabled("chat") is True
    FeatureFlags.reset_cache()
    _write(f, {"chat": {"rollout_percent": 0}})
    assert FeatureFlags.is_enabled("chat", key="anyone") is False
    FeatureFlags.reset_cache()
    _write(f, {"chat": {"enabled": False, "rollout_percent": 100}})
    assert FeatureFlags.is_enabled("chat", key="anyone") is False


def test_describe_reports_source_and_metadata(monkeypatch, tmp_path):
    f = tmp_path / "flags.json"
    _write(f, {"voice_search": False})
    monkeypatch.setenv("FEATURE_FLAGS_FILE", str(f))
    monkeypatch.setenv("FEATURE_CHAT", "false")
    info = FeatureFlags.describe()
    assert info["voice_search"]["source"] == "file" and info["voice_search"]["enabled"] is False
    assert info["chat"]["source"] == "env"
    assert info["semantic_search"]["source"] == "default"
    assert info["embedding_quantization"]["restart_required"] is True
    assert set(info) == set(FLAG_DEFINITIONS) == set(FeatureFlags.get_all())
