"""
Base configuration.

Everything is read from environment variables (12-factor). Values are read
once, when this module is first imported, and exposed as class attributes so
Flask's ``app.config.from_object`` and the rest of the codebase can use them.

Runtime-toggleable behaviour (kill switches, gradual rollouts) does NOT live
here — see ``App/config/feature_flags.py``.
"""
import os

from dotenv import load_dotenv

from App.version import __version__

load_dotenv()


# ── env helpers ──────────────────────────────────────────────────────────────

def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _list(name: str) -> list:
    return [p.strip() for p in os.getenv(name, "").split(",") if p.strip()]


class BaseConfig:
    """Base configuration with common settings."""

    # ── Identity ─────────────────────────────────────────────────────────────
    APP_NAME: str = "SmartCare-AI"
    APP_VERSION: str = os.getenv("APP_VERSION", __version__)
    GIT_SHA: str = os.getenv("GIT_SHA", "unknown")

    # ── Flask ────────────────────────────────────────────────────────────────
    SECRET_KEY: str = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG: bool = _bool("DEBUG", False)
    ENV: str = os.getenv("ENV", "development")
    API_V1_PREFIX: str = "/api/v1"
    # Reject request bodies larger than this (audio/image uploads). 413 on excess.
    MAX_CONTENT_LENGTH: int = _int("MAX_UPLOAD_MB", 25) * 1024 * 1024

    # ── Logging ──────────────────────────────────────────────────────────────
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = os.getenv("LOG_FORMAT", "text").lower()  # text | json
    LOG_TO_FILE: bool = _bool("LOG_TO_FILE", True)
    LOG_FILE: str = os.getenv("LOG_FILE", "logs/app.log")

    # ── Vector database ──────────────────────────────────────────────────────
    VECTOR_DB_TYPE: str = os.getenv("VECTOR_DB_TYPE", "faiss").lower()
    FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "./faiss_index")
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "smartcare_products")

    # ── MSSQL (system of record) ─────────────────────────────────────────────
    MSSQL_CONNECTION_STRING = os.getenv("MSSQL_CONNECTION_STRING")

    # ── Embedding model ──────────────────────────────────────────────────────
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "intfloat/e5-small")
    # Pin to a commit hash in production for reproducible deployments.
    EMBEDDING_MODEL_REVISION: str = os.getenv("EMBEDDING_MODEL_REVISION", "main")
    EMBEDDING_DIM: int = _int("EMBEDDING_DIM", 384)
    EMBEDDING_BATCH_SIZE: int = _int("EMBEDDING_BATCH_SIZE", 32)
    TORCH_NUM_THREADS: int = _int("TORCH_NUM_THREADS", 0)  # 0 = torch default

    # ── AI / external providers ──────────────────────────────────────────────
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    HuggingFace_API_KEY = os.getenv("HuggingFace_API_KEY")
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    CHAT_MODEL: str = os.getenv("CHAT_MODEL", "openai/gpt-5.1-chat")
    CHAT_MAX_TOKENS: int = _int("CHAT_MAX_TOKENS", 500)
    CHAT_TIMEOUT_SECONDS: float = _float("CHAT_TIMEOUT_SECONDS", 30.0)
    OCR_API_KEY = os.getenv("OCR_API_KEY")
    OCR_SPACE_URL: str = "https://api.ocr.space/parse/image"

    # ── Local models ─────────────────────────────────────────────────────────
    YOLO_WEIGHTS: str = os.getenv("YOLO_WEIGHTS", "models/drug_detector_yolo.pt")
    WHISPER_MODEL: str = "tiny"
    DEVICE: str = os.getenv("DEVICE", "cpu")
    DDI_CHECKPOINT_PATH: str = os.getenv("DDI_CHECKPOINT_PATH", "models/ddi_mrgnn.pt")
    DDI_THRESHOLD: float = _float("DDI_THRESHOLD", 0.5)

    # ── MLOps ────────────────────────────────────────────────────────────────
    MODEL_REGISTRY_PATH: str = os.getenv("MODEL_REGISTRY_PATH", "models/registry.yaml")
    # Warm-up (load models at boot) – disable only for debugging.
    WARM_UP_MODELS: bool = _bool("WARM_UP_MODELS", True)
    SEARCH_CACHE_SIZE: int = _int("SEARCH_CACHE_SIZE", 1000)
    SEARCH_CACHE_TTL_SECONDS: int = _int("SEARCH_CACHE_TTL_SECONDS", 300)

    # ── Security ─────────────────────────────────────────────────────────────
    # Auth + rate limiting are switched on/off by the `api_auth` and
    # `rate_limiting` feature flags; these are their settings.
    # Format: "name1:key1,name2:key2" or just "key1,key2". A key may be stored
    # as "sha256:<hexdigest>" so the plaintext never sits in the environment.
    API_KEYS: list = _list("API_KEYS")
    RATE_LIMIT_PER_MINUTE: int = _int("RATE_LIMIT_PER_MINUTE", 120)
    RATE_LIMIT_BURST: int = _int("RATE_LIMIT_BURST", 30)
    TRUST_PROXY_HEADERS: bool = _bool("TRUST_PROXY_HEADERS", False)

    # ── Observability ────────────────────────────────────────────────────────
    PROMETHEUS_MULTIPROC_DIR = os.getenv("PROMETHEUS_MULTIPROC_DIR")

    # ── gRPC ─────────────────────────────────────────────────────────────────
    GRPC_PORT: int = _int("GRPC_PORT", 50051)
    GRPC_MAX_WORKERS: int = _int("GRPC_MAX_WORKERS", 8)
    GRPC_MAX_MESSAGE_MB: int = _int("GRPC_MAX_MESSAGE_MB", 25)
    GRPC_ENABLE_REFLECTION: bool = _bool("GRPC_ENABLE_REFLECTION", True)
    GRPC_TLS_CERT_FILE = os.getenv("GRPC_TLS_CERT_FILE")
    GRPC_TLS_KEY_FILE = os.getenv("GRPC_TLS_KEY_FILE")
    GRPC_SHUTDOWN_GRACE_SECONDS: int = _int("GRPC_SHUTDOWN_GRACE_SECONDS", 20)
    # The gRPC server is a separate process, so it serves its own Prometheus
    # endpoint (plain HTTP) on this port. 0 disables it.
    GRPC_METRICS_PORT: int = _int("GRPC_METRICS_PORT", 9100)

    # ── Background sync (MSSQL → vector DB) ──────────────────────────────────
    SYNC_SCHEDULER_ENABLED: bool = _bool("SYNC_SCHEDULER_ENABLED", True)
    SYNC_RUN_ON_STARTUP: bool = _bool("SYNC_RUN_ON_STARTUP", True)
    SYNC_CRON_HOUR: int = _int("SYNC_CRON_HOUR", 2)
    SYNC_CRON_MINUTE: int = _int("SYNC_CRON_MINUTE", 0)

    # ── Production readiness self-check ──────────────────────────────────────
    @classmethod
    def readiness_warnings(cls) -> list:
        """Human-readable problems worth shouting about at boot. Never raises."""
        warnings = []
        if cls.ENV == "production":
            if cls.SECRET_KEY == "dev-secret-key-change-in-production":
                warnings.append("SECRET_KEY is the insecure development default")
            if cls.VECTOR_DB_TYPE == "faiss":
                warnings.append(
                    "VECTOR_DB_TYPE=faiss in production: the index is per-process "
                    "local state and is not shared between replicas; use qdrant"
                )
            if cls.VECTOR_DB_TYPE == "qdrant" and not cls.QDRANT_URL:
                warnings.append("VECTOR_DB_TYPE=qdrant but QDRANT_URL is not set")
            if not cls.API_KEYS:
                warnings.append(
                    "API_KEYS is empty: enable the `api_auth` flag and set API_KEYS "
                    "unless the service is only reachable from a trusted network"
                )
        return warnings
