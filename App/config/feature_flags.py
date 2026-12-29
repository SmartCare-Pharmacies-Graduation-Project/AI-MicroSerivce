"""
Feature flags.

Two kinds of flag live here:

* **Product features** (`semantic_search`, `chat`, ...) — kill switches for a
  capability. A disabled feature answers 503 on REST / UNAVAILABLE on gRPC.
* **Operational switches** (`api_auth`, `rate_limiting`, `response_cache`,
  `embedding_quantization`, ...) — turn platform behaviour on/off.

Resolution order for every flag (first match wins):

1. **Override file** — JSON at ``$FEATURE_FLAGS_FILE``. Re-read automatically
   when its mtime changes (checked at most every ``FLAG_REFRESH_SECONDS``), so
   mounting a ConfigMap/volume lets you flip a flag on *every* worker and
   replica without a redeploy. Each value is either a bool or
   ``{"enabled": true, "rollout_percent": 25}`` for a gradual rollout.
2. **Environment variable** — ``FEATURE_<NAME>`` (e.g. ``FEATURE_CHAT=false``).
3. **Built-in default** from ``FLAG_DEFINITIONS`` below.

Flags marked ``restart_required`` are read once at start-up (e.g. model
quantization) — changing them in the override file has no effect until the
process restarts.

Percentage rollouts are *sticky*: ``is_enabled("x", key="user-42")`` hashes the
key into a stable 0-99 bucket, so a given caller keeps the same answer as the
percentage is raised.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class FlagDefinition:
    name: str
    default: bool
    description: str
    restart_required: bool = False

    @property
    def env_var(self) -> str:
        return f"FEATURE_{self.name.upper()}"


FLAG_DEFINITIONS: Dict[str, FlagDefinition] = {
    d.name: d
    for d in [
        # ── product features ────────────────────────────────────────────────
        FlagDefinition("semantic_search", True, "POST /semantic-search and the gRPC SemanticSearch RPC"),
        FlagDefinition("drug_intelligence", True, "Reserved umbrella flag for drug-intelligence features"),
        FlagDefinition("contraindications", True, "Drug-drug interaction (MR-GNN) checking"),
        FlagDefinition("voice_search", True, "Speech-to-text search"),
        FlagDefinition("chat", True, "LLM medical-question chat"),
        FlagDefinition("drug_extraction", True, "YOLO + OCR drug-package extraction"),
        FlagDefinition("manual_sync", False, "POST /sync — let an authenticated caller trigger a vector sync"),
        # ── operational switches ────────────────────────────────────────────
        FlagDefinition("grpc_api", True, "Serve the gRPC API (the server refuses to start when off)", True),
        FlagDefinition("api_auth", False, "Require an API key (X-API-Key / Bearer) on REST and gRPC"),
        FlagDefinition("rate_limiting", False, "Per-client token-bucket rate limiting"),
        FlagDefinition("metrics", True, "Record and expose Prometheus metrics (/metrics)"),
        FlagDefinition("response_cache", True, "In-process TTL cache for semantic-search results"),
        FlagDefinition("embedding_quantization", False, "int8 dynamic quantization of the embedding model (CPU)", True),
        FlagDefinition("model_checksum_verification", False, "Verify model files against models/registry.yaml at boot", True),
    ]
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class FeatureFlags:
    """Process-wide, thread-safe flag evaluator (all state is class-level)."""

    FLAG_REFRESH_SECONDS = 2.0

    _lock = threading.Lock()
    _file_cache: Dict[str, Any] = {}
    _file_mtime: Optional[float] = None
    _file_path_loaded: Optional[str] = None
    _last_check: float = 0.0

    # ── override file ────────────────────────────────────────────────────────
    @classmethod
    def _overrides(cls) -> Dict[str, Any]:
        path = os.getenv("FEATURE_FLAGS_FILE")
        if not path:
            return {}

        now = time.monotonic()
        with cls._lock:
            if path == cls._file_path_loaded and now - cls._last_check < cls.FLAG_REFRESH_SECONDS:
                return cls._file_cache
            cls._last_check = now

            try:
                mtime = os.stat(path).st_mtime
            except OSError:
                # Missing file == no overrides. Don't crash a running service.
                cls._file_cache, cls._file_mtime, cls._file_path_loaded = {}, None, path
                return cls._file_cache

            if path == cls._file_path_loaded and mtime == cls._file_mtime:
                return cls._file_cache

            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, dict):
                    raise ValueError("flag file must contain a JSON object")
                cls._file_cache = data
            except (OSError, ValueError):
                # Malformed file: keep serving the last good copy.
                pass
            cls._file_mtime, cls._file_path_loaded = mtime, path
            return cls._file_cache

    @classmethod
    def reset_cache(cls) -> None:
        """Forget cached file state (used by tests)."""
        with cls._lock:
            cls._file_cache, cls._file_mtime = {}, None
            cls._file_path_loaded, cls._last_check = None, 0.0

    # ── evaluation ───────────────────────────────────────────────────────────
    @staticmethod
    def _bucket(flag: str, key: str) -> int:
        digest = hashlib.sha256(f"{flag}:{key}".encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % 100

    @classmethod
    def is_enabled(cls, feature: str, key: Optional[str] = None) -> bool:
        """
        Is `feature` on? Unknown flags are off.

        `key` (user id, client id...) is only used for percentage rollouts; when
        a rollout applies but no key is given, the flag is treated as *off* for
        the call (fail closed) so a partial rollout is never accidentally
        everyone.
        """
        name = feature.lower().strip()
        definition = FLAG_DEFINITIONS.get(name)
        if definition is None:
            return False

        overrides = cls._overrides()
        if name in overrides:
            value = overrides[name]
            if isinstance(value, bool):
                return value
            if isinstance(value, dict):
                if not value.get("enabled", True):
                    return False
                pct = value.get("rollout_percent")
                if pct is None:
                    return True
                try:
                    pct = max(0, min(100, int(pct)))
                except (TypeError, ValueError):
                    return False
                if pct >= 100:
                    return True
                if key is None:
                    return False
                return cls._bucket(name, str(key)) < pct

        raw = os.getenv(definition.env_var)
        if raw is not None:
            low = raw.strip().lower()
            if low in _TRUE:
                return True
            if low in _FALSE:
                return False
        return definition.default

    @classmethod
    def get_all(cls) -> Dict[str, bool]:
        """name → on/off (ignores rollout percentages; see describe())."""
        return {name: cls.is_enabled(name) for name in FLAG_DEFINITIONS}

    @classmethod
    def describe(cls) -> Dict[str, Dict[str, Any]]:
        """Rich view for the /features endpoint and docs."""
        overrides = cls._overrides()
        out = {}
        for name, d in FLAG_DEFINITIONS.items():
            override = overrides.get(name)
            rollout = override.get("rollout_percent") if isinstance(override, dict) else None
            source = "default"
            if os.getenv(d.env_var) is not None:
                source = "env"
            if name in overrides:
                source = "file"
            out[name] = {
                "enabled": cls.is_enabled(name),
                "default": d.default,
                "source": source,
                "rollout_percent": rollout,
                "restart_required": d.restart_required,
                "description": d.description,
            }
        return out
