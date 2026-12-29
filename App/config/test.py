"""Testing configuration."""
from .base import BaseConfig


class TestConfig(BaseConfig):
    __test__ = False  # stop pytest from trying to collect this class

    ENV = "testing"
    TESTING = True
    DEBUG = True
    LOG_TO_FILE = False
    WARM_UP_MODELS = False
    SYNC_SCHEDULER_ENABLED = False

    VECTOR_DB_TYPE = "faiss"
    FAISS_INDEX_PATH = ":memory:"

    API_KEYS = []
    RATE_LIMIT_PER_MINUTE = 600
    RATE_LIMIT_BURST = 100

    OPENAI_API_KEY = "mock-key"
    HuggingFace_API_KEY = "mock-key"
    OCR_API_KEY = "mock-key"
    OPENROUTER_API_KEY = "mock-key"
